"""Shared pytest fixtures for the FoodChain test suite."""

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def sample_species_payload() -> dict[str, Any]:
    """
    Provide a valid species configuration payload for schema and biology tests.

    Returns:
        dict[str, Any]: Dictionary representing a valid rabbit species config.
    """
    return {
        "name": "rabbit",
        "color": "gray",
        "initial_energy": 0.5,
        "nutrition_value": 0.25,
        "feed_range": 1.0,
        "life_expectancy": {"mean": 8.0, "std": 2.0},
        "maturity": {"mean": 3, "half_width": 2},
        "fertility": {
            "probability": 0.3,
            "offspring_mean": 3.0,
            "offspring_std": 1.0,
        },
        "min_energy_to_breed": 0.1,
        "breeding_cost_per_offspring": 0.02,
        "mobility": {"mean": 5.0, "std": 1.0},
        "unit_energy_consumption": 0.02,
        "fight_stat": {"mean": 10.0, "std": 1.0},
        "fight_cost": 0.05,
    }


@pytest.fixture
def sample_predator_payload() -> dict[str, Any]:
    """
    Provide a valid predator species configuration payload for tests.

    Returns:
        dict[str, Any]: Dictionary representing a valid lion species config.
    """
    return {
        "name": "lion",
        "color": "orange",
        "initial_energy": 0.8,
        "nutrition_value": 0.8,
        "feed_range": 10.0,
        "life_expectancy": {"mean": 25.0, "std": 3.0},
        "maturity": {"mean": 15, "half_width": 5},
        "fertility": {
            "probability": 0.2,
            "offspring_mean": 2.0,
            "offspring_std": 0.33,
        },
        "min_energy_to_breed": 0.1,
        "breeding_cost_per_offspring": 0.01,
        "mobility": {"mean": 10.0, "std": 3.0},
        "unit_energy_consumption": 0.01,
        "fight_stat": {"mean": 25.0, "std": 3.0},
        "fight_cost": 0.1,
    }


@pytest.fixture
def sample_terrains_payload() -> list[dict[str, Any]]:
    """
    Provide a valid list of terrain cell specifications for map tests.

    Returns:
        list[dict[str, Any]]: Terrain specifications for grass, water, and rock.
    """
    return [
        {
            "name": "grass",
            "rgb": (0, 128, 0),
            "initial_nutrition": 0.15,
            "max_nutrition": 0.15,
            "regeneration_rate": 0.01,
            "mobility_factor": 1.0,
        },
        {
            "name": "water",
            "rgb": (0, 0, 255),
            "initial_nutrition": 0.0,
            "max_nutrition": 0.0,
            "regeneration_rate": 0.0,
            "mobility_factor": 0.25,
        },
        {
            "name": "rock",
            "rgb": (128, 128, 128),
            "initial_nutrition": 0.0,
            "max_nutrition": 0.0,
            "regeneration_rate": 0.0,
            "mobility_factor": 0.0,
        },
    ]


@pytest.fixture
def repo_root() -> Path:
    """
    Return the repository root directory path.

    Returns:
        Path: Absolute path to the repository root.
    """
    return Path(__file__).resolve().parent.parent
