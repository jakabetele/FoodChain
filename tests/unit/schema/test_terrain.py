"""Unit tests for foodchain.schema.terrain."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from foodchain.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec


class TestTerrainSchemaV2:
    """Unit tests for v2 TerrainCellSpec and MapConfig contracts."""

    def test_valid_terrain_cell_spec(self) -> None:
        """Valid terrain cell attributes should instantiate TerrainCellSpec."""
        # GIVEN valid forest terrain attributes

        # WHEN instantiating TerrainCellSpec
        spec = TerrainCellSpec(
            name="  Forest ",
            rgb=(0, 90, 0),
            initial_biomass=8.0,
            max_biomass=10.0,
            regeneration_rate=0.08,
            seed_regrowth=0.02,
            base_speed_mult=0.75,
            base_energy_mult=1.3,
            cover=0.7,
            is_water=False,
        )

        # THEN fields are normalized and preserved
        assert spec.name == "forest"
        assert spec.cover == 0.7

    def test_initial_biomass_above_max_raises(self) -> None:
        """initial_biomass exceeding max_biomass should raise ValidationError."""
        # GIVEN initial_biomass > max_biomass

        # WHEN / THEN instantiating TerrainCellSpec raises ValidationError
        with pytest.raises(ValidationError, match="initial_biomass"):
            TerrainCellSpec(
                name="grass",
                rgb=(0, 128, 0),
                initial_biomass=20.0,
                max_biomass=10.0,
                regeneration_rate=0.1,
                base_speed_mult=1.0,
            )

    def test_uniform_and_image_map_config_validation(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """MapConfig should validate mode-specific requirements cleanly."""
        # GIVEN valid terrain specifications
        terrains = [TerrainCellSpec(**item) for item in sample_terrains_payload]

        # WHEN instantiating valid uniform and image configs
        uniform_cfg = MapConfig(
            source=MapSourceType.UNIFORM,
            width=64,
            height=48,
            default_terrain="grass",
            terrains=terrains,
        )
        image_cfg = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=Path("data/map_v02.png"),
            terrains=terrains,
        )

        # THEN both validate cleanly
        assert (uniform_cfg.width, uniform_cfg.height) == (64, 48)
        assert image_cfg.image_path == Path("data/map_v02.png")

    def test_image_mode_missing_path_raises(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Image mode without image_path should raise ValidationError."""
        # GIVEN terrains with source=image and image_path=None
        terrains = [TerrainCellSpec(**item) for item in sample_terrains_payload]

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError, match="image_path"):
            MapConfig(source=MapSourceType.IMAGE, image_path=None, terrains=terrains)
