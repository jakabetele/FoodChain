"""Unit tests for foodchain.operation.config_loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from foodchain.operation.config_loader import (
    apply_cli_overrides,
    get_default_config_path,
    load_config,
)
from foodchain.schema.simulation import BackendType, PolicyType, RunMode, VideoFormat
from foodchain.schema.terrain import MapSourceType


class TestConfigLoaderV2:
    """Unit tests for v2 YAML loading and CLI override validation."""

    def test_loads_bundled_default_v2_config(self) -> None:
        """Loading default config should validate all 5 species and interactions."""
        # GIVEN the bundled v2 default YAML file
        default_path = get_default_config_path()

        # WHEN loading with no path argument
        config = load_config()

        # THEN all five savannah species and predation/competition rules load cleanly
        assert default_path.is_file()
        names = {entry.name for entry in config.populations}
        assert names == {"lion", "cheetah", "zebra", "gazelle", "rabbit"}
        assert len(config.interactions) >= 6

    def test_missing_or_malformed_yaml_raises(self, tmp_path: Path) -> None:
        """Missing files or non-mapping YAML roots should fail fast."""
        # GIVEN a missing path and a list-rooted YAML file
        missing = tmp_path / "missing.yaml"
        bad_yaml = tmp_path / "list.yaml"
        bad_yaml.write_text("- a\n- b\n", encoding="utf-8")

        # WHEN / THEN loading raises FileNotFoundError and ValueError respectively
        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            load_config(missing)
        with pytest.raises(ValueError, match="top-level YAML mapping"):
            load_config(bad_yaml)

    def test_apply_cli_overrides_updates_all_fields_immutably(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """apply_cli_overrides should apply overrides without mutating base config."""
        # GIVEN the minimal test configuration
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        map_v02 = repo_root / "src" / "foodchain" / "config" / "png" / "map_v02.png"

        # WHEN applying CLI overrides
        updated = apply_cli_overrides(
            base,
            map_path=map_v02,
            output_dir=tmp_path,
            steps=15,
            run_mode=RunMode.ENDLESS,
            seed=999,
            backend=BackendType.CPU_NUMBA,
            policy=PolicyType.UTILITY,
            video_format=VideoFormat.GIF,
            also_export_gif=True,
            render_stride=2,
            disable_video=False,
            disable_dashboard=True,
            export_csv=True,
            export_replay=True,
        )

        # THEN updated config matches overrides and base stays untouched
        assert updated.map.source == MapSourceType.IMAGE
        assert updated.map.image_path == map_v02
        assert updated.simulation.max_steps == 15
        assert updated.simulation.run_mode == RunMode.ENDLESS
        assert updated.simulation.seed == 999
        assert updated.render.output_dir == tmp_path
        assert updated.render.render_stride == 2
        assert updated.render.analytics_dashboard is False
        assert updated.render.export_csv is True
        assert updated.render.export_replay is True
        assert base.simulation.max_steps == 6

    def test_invalid_override_raises_validation_error(self, repo_root: Path) -> None:
        """Passing invalid render_stride=0 should fail Pydantic re-validation."""
        # GIVEN a valid base config
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )

        # WHEN / THEN overriding render_stride=0 raises ValidationError
        with pytest.raises(ValidationError):
            apply_cli_overrides(base, render_stride=0)
