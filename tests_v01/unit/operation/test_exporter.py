"""Unit tests for foodchain.operation.exporter."""

import csv
from pathlib import Path

from foodchain_v01.operation.config_loader import apply_cli_overrides, load_config
from foodchain_v01.operation.engine import run_simulation
from foodchain_v01.operation.exporter import (
    export_animal_states_csv,
    export_population_csv,
    export_session_csvs,
)


class TestCsvExporters:
    """Unit tests for population and animal state CSV exports."""

    def test_export_population_csv_writes_all_steps_and_columns(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """export_population_csv should emit one row per snapshot with species totals."""
        # GIVEN a 3-step simulation result
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(base, steps=3, seed=11)
        result, _ = run_simulation(config)
        output_path = tmp_path / "pop.csv"

        # WHEN exporting population history to CSV
        written = export_population_csv(result, output_path)

        # THEN file exists with header + 4 rows (steps 0..3) and matching counts
        assert written == output_path
        with output_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 4
        assert rows[0]["step"] == "0"
        assert int(rows[0]["lion"]) == 4
        assert int(rows[0]["rabbit"]) == 12
        assert int(rows[0]["total_animals"]) == 16
        assert float(rows[0]["total_nutrition"]) > 0.0

    def test_export_animal_states_csv_writes_coordinates_per_step(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """export_animal_states_csv should write coordinates for every living animal."""
        # GIVEN a 1-step simulation result
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(base, steps=1, seed=11)
        result, _ = run_simulation(config)
        output_path = tmp_path / "animals.csv"

        # WHEN exporting individual animal states
        written = export_animal_states_csv(result, output_path)

        # THEN row count equals total animals across step 0 and step 1
        assert written == output_path
        with output_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        expected_rows = sum(len(snap.animal_species) for snap in result.snapshots)
        assert len(rows) == expected_rows
        assert set(rows[0].keys()) == {"step", "species", "color", "x", "y"}

    def test_export_session_csvs_respects_export_flag(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """export_session_csvs should skip writing when render.export_csv is False."""
        # GIVEN a simulation result with export_csv=False and then export_csv=True
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg_disabled = apply_cli_overrides(base, output_dir=tmp_path, steps=1)
        cfg_enabled = apply_cli_overrides(
            base, output_dir=tmp_path, steps=1, export_csv=True
        )
        result, _ = run_simulation(cfg_disabled)

        # WHEN calling export_session_csvs with disabled and enabled configs
        none_written = export_session_csvs(result, cfg_disabled.render)
        files_written = export_session_csvs(result, cfg_enabled.render)

        # THEN disabled writes nothing while enabled writes population and animals CSVs
        assert none_written == []
        assert len(files_written) == 2
        assert all(path.is_file() for path in files_written)
