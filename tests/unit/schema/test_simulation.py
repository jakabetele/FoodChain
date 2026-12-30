"""Unit tests for foodchain.schema.simulation."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from foodchain.schema.simulation import (
    BackendType,
    FoodChainConfig,
    PolicyType,
    RenderConfig,
    RunMode,
    SimulationSettings,
    VideoFormat,
)


class TestFoodChainConfigV2:
    """Unit tests for top-level v2 FoodChainConfig cross-validation."""

    def _build_payload(
        self,
        sample_carnivore_payload: dict[str, Any],
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Build a valid complete v2 FoodChainConfig dictionary payload.

        Args:
            sample_carnivore_payload (dict[str, Any]): Valid lion species payload.
            sample_herbivore_payload (dict[str, Any]): Valid rabbit species payload.
            sample_terrains_payload (list[dict[str, Any]]): Valid terrain definitions.

        Returns:
            dict[str, Any]: Complete FoodChainConfig input payload.
        """
        return {
            "map": {
                "source": "uniform",
                "width": 40,
                "height": 40,
                "default_terrain": "grass",
                "terrains": sample_terrains_payload,
            },
            "populations": [
                {"name": "lion", "count": 6, "attributes": sample_carnivore_payload},
                {"name": "rabbit", "count": 24, "attributes": sample_herbivore_payload},
            ],
            "interactions": [
                {
                    "actor": "lion",
                    "target": "rabbit",
                    "kind": "predation",
                    "efficiency": 0.85,
                },
            ],
            "simulation": {
                "run_mode": "limited",
                "max_steps": 10,
                "min_species": 2,
                "seed": 42,
                "backend": "cpu_numba",
                "policy": "utility",
            },
            "render": {
                "enabled": True,
                "video_format": "mp4",
                "output_dir": Path("outputs"),
            },
        }

    def test_valid_full_config_instantiates(
        self,
        sample_carnivore_payload: dict[str, Any],
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """A consistent full v2 payload should instantiate FoodChainConfig."""
        # GIVEN a complete valid v2 configuration payload
        payload = self._build_payload(
            sample_carnivore_payload,
            sample_herbivore_payload,
            sample_terrains_payload,
        )

        # WHEN instantiating FoodChainConfig
        cfg = FoodChainConfig(**payload)

        # THEN defaults and enums match expectations
        assert cfg.simulation.run_mode == RunMode.LIMITED
        assert cfg.simulation.backend == BackendType.CPU_NUMBA
        assert cfg.simulation.policy == PolicyType.UTILITY
        assert cfg.render.video_format == VideoFormat.MP4

    def test_unknown_interaction_species_raises(
        self,
        sample_carnivore_payload: dict[str, Any],
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Interaction referencing an undeclared species should raise ValidationError."""
        # GIVEN an interaction referencing an unknown species 'dragon'
        payload = self._build_payload(
            sample_carnivore_payload,
            sample_herbivore_payload,
            sample_terrains_payload,
        )
        payload["interactions"].append(
            {"actor": "dragon", "target": "rabbit", "kind": "predation"}
        )

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="Unknown species"):
            FoodChainConfig(**payload)

    def test_unknown_edible_terrain_raises(
        self,
        sample_carnivore_payload: dict[str, Any],
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """An edible_terrains entry absent from map.terrains should raise."""
        # GIVEN rabbit referencing non-existent terrain 'kelp'
        payload = self._build_payload(
            sample_carnivore_payload,
            sample_herbivore_payload,
            sample_terrains_payload,
        )
        payload["populations"][1]["attributes"]["edible_terrains"] = ["kelp"]

        # WHEN / THEN instantiating FoodChainConfig raises ValidationError
        with pytest.raises(ValidationError, match="Unknown terrain"):
            FoodChainConfig(**payload)

    def test_invalid_render_and_settings_raise(self) -> None:
        """Invalid render stride, fps, or stem should raise ValidationError."""
        # GIVEN invalid render and simulation setting values

        # WHEN / THEN validation fails fast
        with pytest.raises(ValidationError):
            RenderConfig(render_stride=0)
        with pytest.raises(ValidationError):
            RenderConfig(filename_stem="bad/name")
        with pytest.raises(ValidationError):
            SimulationSettings(max_steps=0)
