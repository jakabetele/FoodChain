"""Unit tests for foodchain.schema.terrain."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from foodchain_v01.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec


class TestTerrainCellSpec:
    """Unit tests for the TerrainCellSpec schema."""

    def test_valid_terrain_spec_normalizes_name(self) -> None:
        """TerrainCellSpec should normalize the terrain name to lowercase."""
        # GIVEN a valid terrain payload with uppercase padded name

        # WHEN instantiating TerrainCellSpec
        spec = TerrainCellSpec(
            name="  GRASS ",
            rgb=(0, 128, 0),
            initial_nutrition=0.1,
            max_nutrition=0.15,
            regeneration_rate=0.01,
            mobility_factor=1.0,
        )

        # THEN the terrain name is stripped and lowercased
        assert spec.name == "grass"
        assert spec.rgb == (0, 128, 0)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("name", "  "),
            ("rgb", (-1, 0, 0)),
            ("rgb", (0, 256, 0)),
            ("initial_nutrition", -0.1),
            ("max_nutrition", -0.1),
            ("regeneration_rate", -0.01),
            ("mobility_factor", -0.1),
            ("mobility_factor", 1.1),
        ],
    )
    def test_invalid_fields_raise(self, field: str, value: Any) -> None:
        """Out-of-range TerrainCellSpec fields should raise ValidationError."""
        # GIVEN a terrain payload with one invalid field
        payload: dict[str, Any] = {
            "name": "grass",
            "rgb": (0, 128, 0),
            "initial_nutrition": 0.1,
            "max_nutrition": 0.15,
            "regeneration_rate": 0.01,
            "mobility_factor": 1.0,
        }
        payload[field] = value

        # WHEN / THEN instantiating TerrainCellSpec raises ValidationError
        with pytest.raises(ValidationError):
            TerrainCellSpec(**payload)

    def test_initial_nutrition_exceeding_max_raises(self) -> None:
        """Initial nutrition above max_nutrition should raise ValidationError."""
        # GIVEN initial_nutrition greater than max_nutrition

        # WHEN / THEN instantiating TerrainCellSpec raises ValidationError
        with pytest.raises(ValidationError, match="initial_nutrition"):
            TerrainCellSpec(
                name="grass",
                rgb=(0, 128, 0),
                initial_nutrition=0.5,
                max_nutrition=0.2,
                regeneration_rate=0.01,
                mobility_factor=1.0,
            )


class TestMapConfig:
    """Unit tests for the MapConfig schema."""

    def test_valid_image_map_config(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Image MapConfig should validate with image_path and unique terrains."""
        # GIVEN a valid image map configuration

        # WHEN instantiating MapConfig
        config = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=Path("data/map_v02.png"),
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # THEN source and path are configured properly
        assert config.source == MapSourceType.IMAGE
        assert config.image_path == Path("data/map_v02.png")

    def test_valid_uniform_map_config(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Uniform MapConfig should validate with positive width, height, and terrain."""
        # GIVEN a valid uniform map configuration

        # WHEN instantiating MapConfig
        config = MapConfig(
            source=MapSourceType.UNIFORM,
            width=40,
            height=30,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # THEN dimensions and default terrain are stored
        assert (config.width, config.height) == (40, 30)
        assert config.default_terrain == "grass"

    def test_image_mode_without_image_path_raises(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Image mode without image_path should raise ValidationError."""
        # GIVEN an image MapConfig missing image_path

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError, match="image_path"):
            MapConfig(
                source=MapSourceType.IMAGE,
                image_path=None,
                terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
            )

    @pytest.mark.parametrize(("width", "height"), [(None, 20), (20, None), (0, 20), (20, -1)])
    def test_uniform_mode_invalid_dimensions_raise(
        self,
        sample_terrains_payload: list[dict[str, Any]],
        width: int | None,
        height: int | None,
    ) -> None:
        """Uniform mode with missing or non-positive dimensions should raise."""
        # GIVEN invalid uniform grid dimensions

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError):
            MapConfig(
                source=MapSourceType.UNIFORM,
                width=width,
                height=height,
                default_terrain="grass",
                terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
            )

    def test_uniform_mode_unknown_default_terrain_raises(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Uniform mode referencing an unknown default_terrain should raise."""
        # GIVEN a default_terrain name absent from terrains

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError, match="default_terrain"):
            MapConfig(
                source=MapSourceType.UNIFORM,
                width=20,
                height=20,
                default_terrain="desert",
                terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
            )

    def test_duplicate_terrain_names_raise(self) -> None:
        """Duplicate terrain names should raise ValidationError."""
        # GIVEN two terrains with the same name
        t1 = TerrainCellSpec(
            name="grass",
            rgb=(0, 128, 0),
            initial_nutrition=0.1,
            max_nutrition=0.15,
            regeneration_rate=0.01,
            mobility_factor=1.0,
        )
        t2 = TerrainCellSpec(
            name="grass",
            rgb=(0, 200, 0),
            initial_nutrition=0.1,
            max_nutrition=0.15,
            regeneration_rate=0.01,
            mobility_factor=1.0,
        )

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError, match="Duplicate terrain name"):
            MapConfig(source=MapSourceType.UNIFORM, width=10, height=10, terrains=[t1, t2])

    def test_duplicate_rgb_in_image_mode_raises(self) -> None:
        """Duplicate RGB entries in image mode should raise ValidationError."""
        # GIVEN two terrains sharing identical RGB colors
        t1 = TerrainCellSpec(
            name="grass",
            rgb=(0, 128, 0),
            initial_nutrition=0.1,
            max_nutrition=0.15,
            regeneration_rate=0.01,
            mobility_factor=1.0,
        )
        t2 = TerrainCellSpec(
            name="forest",
            rgb=(0, 128, 0),
            initial_nutrition=0.1,
            max_nutrition=0.15,
            regeneration_rate=0.01,
            mobility_factor=0.8,
        )

        # WHEN / THEN instantiating MapConfig raises ValidationError
        with pytest.raises(ValidationError, match="Duplicate terrain RGB"):
            MapConfig(
                source=MapSourceType.IMAGE,
                image_path=Path("data/map_v00.png"),
                terrains=[t1, t2],
            )
