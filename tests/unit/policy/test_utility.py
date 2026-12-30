"""Unit tests for foodchain.policy (protocol, utility steering, and registry)."""

import math

import numpy as np
import pytest

from foodchain.policy.registry import get_policy_backend
from foodchain.schema.genetics import NUM_GENES, GenomeIndex
from foodchain.schema.population import (
    NUM_ACTIONS,
    NUM_OBSERVATIONS,
    ActionIndex,
    ObservationIndex,
)
from foodchain.schema.simulation import PolicyType
from foodchain.utils.rng import create_rng


class TestUtilitySteeringPolicy:
    """Unit tests for Tier-1 Utility Steering + Correlated Random Walk policy."""

    def test_outputs_bounded_action_tensor_shape(self) -> None:
        """Policy decide() should emit float32 (N, 3) actions in valid bounds."""
        # GIVEN 16 animals with neutral normalized observations and headings
        policy = get_policy_backend(PolicyType.UTILITY)
        obs = np.zeros((16, NUM_OBSERVATIONS), dtype=np.float32)
        obs[:, ObservationIndex.ENERGY_RATIO] = 0.7
        obs[:, ObservationIndex.HYDRATION_RATIO] = 0.8
        headings = np.zeros(16, dtype=np.float32)
        species_ids = np.zeros(16, dtype=np.int16)
        genome = np.zeros((16, NUM_GENES), dtype=np.float32)
        genome[:, GenomeIndex.RISK_TOLERANCE] = 0.3

        # WHEN computing actions
        actions = policy.decide(obs, headings, species_ids, genome, create_rng(42))

        # THEN action tensor has shape (16, 3) with valid angle, throttle, and intent
        assert actions.shape == (16, NUM_ACTIONS)
        assert actions.dtype == np.float32
        assert np.all(np.abs(actions[:, ActionIndex.DELTA_HEADING]) <= math.pi + 1e-5)
        assert np.all(actions[:, ActionIndex.SPEED_THROTTLE] >= 0.0)
        assert np.all(actions[:, ActionIndex.SPEED_THROTTLE] <= 1.0)
        assert np.all(actions[:, ActionIndex.INTENT] >= 0.0)
        assert np.all(actions[:, ActionIndex.INTENT] <= 1.0)

    def test_predator_detection_steers_prey_away_at_high_throttle(self) -> None:
        """When a predator appears directly ahead, low-risk prey should turn away fast."""
        # GIVEN a prey facing east (+x) with a predator directly east (+1, 0)
        policy = get_policy_backend(PolicyType.UTILITY)
        obs = np.zeros((1, NUM_OBSERVATIONS), dtype=np.float32)
        obs[0, ObservationIndex.ENERGY_RATIO] = 0.8
        obs[0, ObservationIndex.HYDRATION_RATIO] = 0.8
        obs[0, ObservationIndex.PRED_DIR_X] = 1.0
        obs[0, ObservationIndex.PRED_DIR_Y] = 0.0
        headings = np.array([0.0], dtype=np.float32)
        species_ids = np.array([0], dtype=np.int16)
        genome = np.zeros((1, NUM_GENES), dtype=np.float32)
        genome[0, GenomeIndex.RISK_TOLERANCE] = 0.1

        # WHEN deciding movement action
        actions = policy.decide(obs, headings, species_ids, genome, create_rng(7))

        # THEN prey turns roughly 180 degrees away (|delta| > pi/2) at high speed
        assert abs(float(actions[0, ActionIndex.DELTA_HEADING])) > (math.pi * 0.5)
        assert float(actions[0, ActionIndex.SPEED_THROTTLE]) >= 0.8

    def test_thirsty_animal_steers_along_water_flow_vector(self) -> None:
        """Severely dehydrated animals should align toward the water flow vector."""
        # GIVEN a dehydrated animal facing east with water flow pointing north (0, +1)
        policy = get_policy_backend(PolicyType.UTILITY)
        obs = np.zeros((1, NUM_OBSERVATIONS), dtype=np.float32)
        obs[0, ObservationIndex.ENERGY_RATIO] = 0.8
        obs[0, ObservationIndex.HYDRATION_RATIO] = 0.05
        obs[0, ObservationIndex.WATER_DIR_X] = 0.0
        obs[0, ObservationIndex.WATER_DIR_Y] = 1.0
        headings = np.array([0.0], dtype=np.float32)
        species_ids = np.array([0], dtype=np.int16)
        genome = np.zeros((1, NUM_GENES), dtype=np.float32)

        # WHEN deciding movement action
        actions = policy.decide(obs, headings, species_ids, genome, create_rng(3))

        # THEN delta_heading turns positively toward +pi/2 (north)
        delta = float(actions[0, ActionIndex.DELTA_HEADING])
        assert 0.5 < delta < 2.2

    def test_unknown_policy_raises_value_error(self) -> None:
        """Requesting an unregistered PolicyType should raise ValueError."""
        # GIVEN an invalid policy key

        # WHEN / THEN lookup raises ValueError
        with pytest.raises(ValueError, match="Unsupported policy"):
            get_policy_backend("nonexistent_policy")  # type: ignore[arg-type]
