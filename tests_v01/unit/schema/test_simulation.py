"""Unit tests for foodchain.schema.simulation."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from foodchain_v01.schema.simulation import (
    FoodChainConfig,
    RenderConfig,
    RunMode,
    SimulationSettings,
    VideoFormat,
)


class TestRenderConfig:
    """Unit tests for the RenderConfig schema."""

    def test_defaults(self) -> None:
        """RenderConfig should provide sensible MP4 defaults."""
        # GIVEN default RenderConfig arguments

        # WHEN instantiating RenderConfig
        cfg = RenderConfig()

        # THEN MP4 format and positive rendering defaults are set
        assert cfg.enabled is True
        assert cfg.video_format == VideoFormat.MP4
        assert cfg.fps > 0.0
        assert cfg.dpi > 0

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("fps", 0.0),
            ("fps", -2.0),
            ("dpi", 0),
            ("figsize", (0.0, 10.0)),
            ("figsize", (10.0, -5.0)),
            ("filename_stem", "  "),
            ("filename_stem", "nested/name"),
        ],
    )
    def test_invalid_render_fields_raise(self, field: str, value: Any) -> None:
        """Invalid RenderConfig values should raise ValidationError."""
        # GIVEN an invalid field value for RenderConfig

        # WHEN / THEN instantiating RenderConfig raises ValidationError
        with pytest.raises(ValidationError):
            RenderConfig(**{field: value})


class TestSimulationSettings:
    """Unit tests for the SimulationSettings schema."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_steps", 0),
            ("min_species", 0),
            ("max_move_attempts", 0),
            ("run_mode", "invalid_mode"),
        ],
    )
    def test_invalid_settings_raise(self, field: str, value: Any) -> None:
        """Invalid SimulationSettings values should raise ValidationError."""
        # GIVEN an invalid simulation setting

        # WHEN / THEN instantiating SimulationSettings raises ValidationError
        with pytest.raises(ValidationError):
            SimulationSettings(**{field: value})


class TestFoodChainConfig:
    """Unit tests for the top-level FoodChainConfig schema."""

    def _build_valid_payload(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Build a complete valid FoodChainConfig dictionary payload.

        Args:
            sample_predator_payload (dict[str, Any]): Valid lion species dictionary.
            sample_species_payload (dict[str, Any]): Valid rabbit species dictionary.
            sample_terrains_payload (list[dict[str, Any]]): Valid terrain definitions.

        Returns:
            dict[str, Any]: Complete FoodChainConfig input payload.
        """
        return {
            "map": {
                "source": "uniform",
                "width": 50,
                "height": 50,
                "default_terrain": "grass",
                "terrains": sample_terrains_payload,
            },
            "food_web": {
                "lion": ["rabbit"],
                "rabbit": ["grass"],
            },
            "populations": [
                {"count": 5, "species": sample_predator_payload},
                {"count": 20, "species": sample_species_payload},
            ],
            "simulation": {
                "run_mode": "limited",
                "max_steps": 10,
                "min_species": 1,
                "seed": 42,
            },
            "render": {
                "enabled": True,
                "video_format": "mp4",
                "output_dir": Path("outputs"),
            },
        }

    def test_valid_full_config(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """A complete consistent payload should instantiate FoodChainConfig."""
        # GIVEN a consistent full configuration payload
        payload = self._build_valid_payload(
            sample_predator_payload,
            sample_species_payload,
            sample_terrains_payload,
        )

        # WHEN instantiating FoodChainConfig
        config = FoodChainConfig(**payload)

        # THEN all sections validate and match expected values
        assert config.simulation.run_mode == RunMode.LIMITED
        assert config.simulation.seed == 42
        assert set(config.food_web.keys()) == {"lion", "rabbit"}

    def test_unknown_predator_in_food_web_raises(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Food web entries referencing an unknown predator should raise."""
        # GIVEN a food_web key not declared in populations
        payload = self._build_valid_payload(
            sample_predator_payload,
            sample_species_payload,
            sample_terrains_payload,
        )
        payload["food_web"]["dragon"] = ["rabbit"]

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="Unknown predator"):
            FoodChainConfig(**payload)

    def test_unknown_prey_in_food_web_raises(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Food web targets unknown to both species and terrains should raise."""
        # GIVEN a prey target neither in populations nor map terrains
        payload = self._build_valid_payload(
            sample_predator_payload,
            sample_species_payload,
            sample_terrains_payload,
        )
        payload["food_web"]["lion"] = ["unicorn"]

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="Unknown food target"):
            FoodChainConfig(**payload)

    def test_missing_species_from_food_web_raises(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Every declared species must have an entry in food_web."""
        # GIVEN populations containing a species omitted from food_web
        payload = self._build_valid_payload(
            sample_predator_payload,
            sample_species_payload,
            sample_terrains_payload,
        )
        del payload["food_web"]["rabbit"]

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="missing from 'food_web'"):
            FoodChainConfig(**payload)

    def test_duplicate_population_species_raises(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Duplicate species entries in populations should raise ValidationError."""
        # GIVEN duplicate rabbit entries in populations
        payload = self._build_valid_payload(
            sample_predator_payload,
            sample_species_payload,
            sample_terrains_payload,
        )
        payload["populations"].append({"count": 5, "species": sample_species_payload})

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="Duplicate species"):
            FoodChainConfig(**payload)
