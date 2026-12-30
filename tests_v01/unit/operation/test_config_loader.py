"""Unit tests for foodchain.operation.config_loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from foodchain_v01.operation.config_loader import (
    apply_cli_overrides,
    get_default_config_path,
    load_config,
)
from foodchain_v01.schema.simulation import RunMode, VideoFormat
from foodchain_v01.schema.terrain import MapSourceType


class TestLoadConfig:
    """Unit tests for load_config and default configuration loading."""

    def test_loads_bundled_default_config(self) -> None:
        """Loading with no path should validate the bundled default YAML."""
        # GIVEN the bundled default configuration file
        default_path = get_default_config_path()

        # WHEN loading the configuration without explicit arguments
        config = load_config()

        # THEN default_path exists and the parsed config contains all five species
        assert default_path.is_file()
        species_names = {entry.species.name for entry in config.populations}
        assert species_names == {"lion", "cheetah", "zebra", "gazelle", "rabbit"}

    def test_loads_custom_yaml_file(self, repo_root: Path) -> None:
        """Loading an explicit YAML file should return a validated FoodChainConfig."""
        # GIVEN the minimal test YAML configuration file
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"

        # WHEN loading the custom config file
        config = load_config(config_path)

        # THEN fields match the minimal YAML settings
        assert config.map.source == MapSourceType.UNIFORM
        assert config.simulation.max_steps == 5
        assert config.simulation.seed == 123

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        """A non-existent config path should raise FileNotFoundError."""
        # GIVEN a path to a missing configuration file
        missing_path = tmp_path / "does_not_exist.yaml"

        # WHEN / THEN loading raises FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            load_config(missing_path)

    def test_non_mapping_yaml_raises_value_error(self, tmp_path: Path) -> None:
        """A YAML file whose root is not a mapping should raise ValueError."""
        # GIVEN a YAML file containing a top-level list instead of a mapping
        bad_yaml = tmp_path / "list_root.yaml"
        bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")

        # WHEN / THEN loading raises ValueError
        with pytest.raises(ValueError, match="top-level YAML mapping"):
            load_config(bad_yaml)

    def test_invalid_schema_yaml_raises_validation_error(self, tmp_path: Path) -> None:
        """A YAML mapping missing required schema keys should raise ValidationError."""
        # GIVEN an incomplete YAML mapping
        incomplete_yaml = tmp_path / "incomplete.yaml"
        incomplete_yaml.write_text("simulation:\n  max_steps: 5\n", encoding="utf-8")

        # WHEN / THEN loading raises ValidationError
        with pytest.raises(ValidationError):
            load_config(incomplete_yaml)

    def test_resolves_relative_image_path_against_config_directory(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """Relative image paths next to a custom YAML should resolve automatically."""
        # GIVEN a custom YAML file alongside a relative PNG map file in tmp_path
        sample_png = (repo_root / "data" / "map_v00.png").read_bytes()
        local_map = tmp_path / "local_map.png"
        local_map.write_bytes(sample_png)

        base_yaml = (
            repo_root / "src" / "foodchain" / "config" / "yaml" / "default.yaml"
        ).read_text(encoding="utf-8")
        custom_yaml = tmp_path / "custom.yaml"
        custom_yaml.write_text(
            base_yaml.replace("data/map_v02.png", "local_map.png"),
            encoding="utf-8",
        )

        # WHEN loading the custom YAML config
        config = load_config(custom_yaml)

        # THEN image_path resolves to local_map.png inside tmp_path
        assert config.map.image_path == local_map.resolve()


class TestApplyCliOverrides:
    """Unit tests for apply_cli_overrides."""

    def test_overrides_map_steps_seed_and_render_flags(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """CLI overrides should return an updated validated config without mutating input."""
        # GIVEN a loaded base configuration
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        custom_map = repo_root / "data" / "map_v01.png"

        # WHEN applying CLI overrides
        updated = apply_cli_overrides(
            base,
            map_path=custom_map,
            output_dir=tmp_path,
            steps=12,
            run_mode=RunMode.ENDLESS,
            seed=999,
            video_format=VideoFormat.GIF,
            also_export_gif=True,
            export_csv=True,
            disable_video=False,
        )

        # THEN updated config reflects overrides while base stays unchanged
        assert updated.map.source == MapSourceType.IMAGE
        assert updated.map.image_path == custom_map
        assert updated.simulation.max_steps == 12
        assert updated.simulation.run_mode == RunMode.ENDLESS
        assert updated.simulation.seed == 999
        assert updated.render.output_dir == tmp_path
        assert updated.render.video_format == VideoFormat.GIF
        assert updated.render.also_export_gif is True
        assert updated.render.export_csv is True
        assert base.simulation.max_steps == 5
        assert base.map.source == MapSourceType.UNIFORM

    def test_disable_video_sets_render_enabled_false(self, repo_root: Path) -> None:
        """Setting disable_video=True should disable video rendering."""
        # GIVEN a base configuration with render.enabled=True
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )

        # WHEN applying disable_video=True
        updated = apply_cli_overrides(base, disable_video=True)

        # THEN render.enabled is False
        assert updated.render.enabled is False

    def test_invalid_steps_override_raises_validation_error(self, repo_root: Path) -> None:
        """An invalid non-positive steps override should fail validation immediately."""
        # GIVEN a valid base configuration
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )

        # WHEN / THEN overriding steps with 0 raises ValidationError
        with pytest.raises(ValidationError):
            apply_cli_overrides(base, steps=0)
