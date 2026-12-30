"""Unit tests for foodchain.operation.exporter (CSV metrics and NPZ replay)."""

import csv
from pathlib import Path

import numpy as np

from foodchain.operation.config_loader import apply_cli_overrides, load_config
from foodchain.operation.engine import run_simulation
from foodchain.operation.exporter import (
    export_metrics_csv,
    export_replay_npz,
    export_session_data,
)


class TestExporterV2:
    """Unit tests for v2 metrics CSV and compact NPZ replay exports."""

    def test_export_metrics_csv_contains_species_counts_and_traits(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """export_metrics_csv should emit rows for every epoch with species & trait cols."""
        # GIVEN a 3-step simulation result
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(base, steps=3, seed=42)
        result, _, _ = run_simulation(cfg)
        csv_path = tmp_path / "metrics.csv"

        # WHEN exporting metrics to CSV
        written = export_metrics_csv(result, csv_path)

        # THEN CSV has 4 data rows (steps 0..3) and core + trait evolution columns
        assert written == csv_path
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 4
        assert rows[0]["step"] == "0"
        assert int(rows[0]["lion"]) == 6
        assert int(rows[0]["rabbit"]) == 20
        assert "lion_mean_base_speed" in rows[0]
        assert "rabbit_mean_body_mass" in rows[0]

    def test_export_replay_npz_and_session_data_flags(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """export_session_data should honor export_csv and export_replay toggles."""
        # GIVEN a 2-step simulation with both CSV and replay enabled
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg_on = apply_cli_overrides(
            base,
            output_dir=tmp_path,
            steps=2,
            seed=11,
            export_csv=True,
            export_replay=True,
        )
        cfg_off = apply_cli_overrides(base, output_dir=tmp_path, steps=2, seed=11)
        result, _, replay = run_simulation(cfg_on)
        assert replay is not None

        # WHEN calling export_session_data with disabled vs enabled flags
        none_written = export_session_data(result, replay, cfg_off.render)
        written = export_session_data(result, replay, cfg_on.render)

        # THEN disabled writes nothing and enabled writes readable CSV + NPZ archive
        assert none_written == []
        assert len(written) == 2
        npz_path = tmp_path / "test_sim_replay.npz"
        assert npz_path in written
        with np.load(npz_path) as archive:
            assert "pos_x" in archive
            assert "step_offsets" in archive

        direct_npz = export_replay_npz(replay, tmp_path / "direct.npz")
        assert direct_npz.is_file()
