"""Shared pytest fixtures for the FoodChain v2 test suite."""

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def repo_root() -> Path:
    """
    Return the repository root directory path.

    Returns:
        Path: Absolute path to the repository root.
    """
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_genome_payload() -> dict[str, Any]:
    """
    Provide a valid SpeciesGenomeSpec dictionary payload for schema tests.

    Returns:
        dict[str, Any]: Valid 12-gene trait distribution specification.
    """
    return {
        "body_mass": {"mean": 4.0, "std": 0.4, "min_val": 1.0, "max_val": 10.0},
        "lifespan": {"mean": 40.0, "std": 5.0, "min_val": 10.0, "max_val": 80.0},
        "maturity_age": {"mean": 6.0, "std": 1.0, "min_val": 2.0, "max_val": 15.0},
        "litter_size": {"mean": 2.5, "std": 0.5, "min_val": 1.0, "max_val": 6.0},
        "base_speed": {"mean": 4.0, "std": 0.5, "min_val": 1.0, "max_val": 10.0},
        "vision_range": {"mean": 14.0, "std": 2.0, "min_val": 4.0, "max_val": 35.0},
        "stealth": {"mean": 0.35, "std": 0.05, "min_val": 0.0, "max_val": 1.0},
        "base_combat": {"mean": 8.0, "std": 1.0, "min_val": 1.0, "max_val": 25.0},
        "gregariousness": {"mean": 0.5, "std": 0.1, "min_val": -1.0, "max_val": 1.0},
        "risk_tolerance": {"mean": 0.3, "std": 0.05, "min_val": 0.0, "max_val": 1.0},
        "parental_investment": {"mean": 0.5, "std": 0.05, "min_val": 0.1, "max_val": 1.0},
        "breeding_cooldown": {"mean": 5.0, "std": 1.0, "min_val": 1.0, "max_val": 15.0},
    }


@pytest.fixture
def sample_herbivore_payload(sample_genome_payload: dict[str, Any]) -> dict[str, Any]:
    """
    Provide a valid herbivore AttributesConfig dictionary payload.

    Args:
        sample_genome_payload (dict[str, Any]): Valid genome specification payload.

    Returns:
        dict[str, Any]: Complete rabbit herbivore species dictionary.
    """
    return {
        "name": "rabbit",
        "guild": "herbivore",
        "color_rgb": (170, 170, 170),
        "attack_range": 1.5,
        "mating_range": 3.0,
        "social_radius": 12.0,
        "initial_energy_ratio": 0.8,
        "initial_hydration_ratio": 0.85,
        "min_breed_energy_ratio": 0.45,
        "min_breed_hydration_ratio": 0.35,
        "conception_probability": 0.55,
        "grazing_rate": 3.0,
        "drinking_rate": 4.0,
        "edible_terrains": ["grass"],
        "genome": sample_genome_payload,
    }


@pytest.fixture
def sample_carnivore_payload(sample_genome_payload: dict[str, Any]) -> dict[str, Any]:
    """
    Provide a valid carnivore AttributesConfig dictionary payload.

    Args:
        sample_genome_payload (dict[str, Any]): Valid genome specification payload.

    Returns:
        dict[str, Any]: Complete lion carnivore species dictionary.
    """
    pred_genome = dict(sample_genome_payload)
    pred_genome["body_mass"] = {"mean": 18.0, "std": 2.0, "min_val": 8.0, "max_val": 35.0}
    pred_genome["base_combat"] = {"mean": 28.0, "std": 3.0, "min_val": 10.0, "max_val": 60.0}
    pred_genome["vision_range"] = {"mean": 24.0, "std": 3.0, "min_val": 8.0, "max_val": 50.0}
    return {
        "name": "lion",
        "guild": "carnivore",
        "color_rgb": (255, 140, 0),
        "attack_range": 2.5,
        "mating_range": 4.0,
        "social_radius": 16.0,
        "initial_energy_ratio": 0.8,
        "initial_hydration_ratio": 0.85,
        "min_breed_energy_ratio": 0.5,
        "min_breed_hydration_ratio": 0.4,
        "conception_probability": 0.4,
        "grazing_rate": 0.0,
        "drinking_rate": 6.0,
        "edible_terrains": [],
        "genome": pred_genome,
    }


@pytest.fixture
def sample_terrains_payload() -> list[dict[str, Any]]:
    """
    Provide valid grass, water, and rock terrain specifications for tests.

    Returns:
        list[dict[str, Any]]: Terrain cell definitions matching bundled PNG palettes.
    """
    return [
        {
            "name": "grass",
            "rgb": (0, 128, 0),
            "initial_biomass": 12.0,
            "max_biomass": 15.0,
            "regeneration_rate": 0.12,
            "seed_regrowth": 0.05,
            "base_speed_mult": 1.0,
            "base_energy_mult": 1.0,
            "cover": 0.1,
            "is_water": False,
        },
        {
            "name": "water",
            "rgb": (0, 0, 255),
            "initial_biomass": 0.0,
            "max_biomass": 0.0,
            "regeneration_rate": 0.0,
            "seed_regrowth": 0.0,
            "base_speed_mult": 0.3,
            "base_energy_mult": 2.5,
            "cover": 0.0,
            "is_water": True,
        },
        {
            "name": "rock",
            "rgb": (128, 128, 128),
            "initial_biomass": 0.0,
            "max_biomass": 0.0,
            "regeneration_rate": 0.0,
            "seed_regrowth": 0.0,
            "base_speed_mult": 0.0,
            "base_energy_mult": 4.0,
            "cover": 0.4,
            "is_water": False,
        },
    ]
