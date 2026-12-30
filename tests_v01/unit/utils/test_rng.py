"""Unit tests for foodchain.utils.rng."""

import random

import pytest

from foodchain_v01.utils.rng import create_rng, sample_gaussian


class TestCreateRng:
    """Unit tests for create_rng."""

    def test_seeded_rng_is_deterministic(self) -> None:
        """Two RNGs created with the same seed should produce identical sequences."""
        # GIVEN two RNG instances initialized with identical seeds
        rng_a = create_rng(seed=99)
        rng_b = create_rng(seed=99)

        # WHEN sampling random floats from each generator
        seq_a = [rng_a.random() for _ in range(5)]
        seq_b = [rng_b.random() for _ in range(5)]

        # THEN both sequences are bit-for-bit identical
        assert seq_a == seq_b

    def test_unseeded_rng_returns_random_instance(self) -> None:
        """Calling create_rng without a seed should still return a Random instance."""
        # GIVEN no explicit seed

        # WHEN creating the RNG
        rng = create_rng(seed=None)

        # THEN a valid random.Random instance is returned
        assert isinstance(rng, random.Random)


class TestSampleGaussian:
    """Unit tests for sample_gaussian."""

    def test_zero_std_returns_exact_mean(self) -> None:
        """Sampling with std=0 should deterministically return the exact mean."""
        # GIVEN a seeded RNG and zero standard deviation
        rng = create_rng(seed=1)

        # WHEN sampling from the Gaussian distribution
        value = sample_gaussian(rng, mean=12.5, std=0.0)

        # THEN the returned value equals the exact mean
        assert value == pytest.approx(12.5)

    def test_uses_standard_deviation_not_variance(self) -> None:
        """Sampled values should reflect std rather than legacy std**2 variance."""
        # GIVEN a seeded RNG and std=3.0 (variance would be 9.0, 3x wider)
        rng = create_rng(seed=42)

        # WHEN drawing a large sample
        samples = [sample_gaussian(rng, mean=20.0, std=3.0) for _ in range(5000)]
        empirical_mean = sum(samples) / len(samples)
        empirical_std = (
            sum((x - empirical_mean) ** 2 for x in samples) / len(samples)
        ) ** 0.5

        # THEN empirical std is close to 3.0 and far from 9.0
        assert 2.8 <= empirical_std <= 3.2

    def test_clamps_to_minimum_value(self) -> None:
        """Optional min_value should clamp negative draws to the floor."""
        # GIVEN a seeded RNG and a low mean with high spread
        rng = create_rng(seed=7)

        # WHEN sampling repeatedly with min_value=0.0
        samples = [
            sample_gaussian(rng, mean=0.5, std=5.0, min_value=0.0) for _ in range(200)
        ]

        # THEN no sample falls below min_value
        assert min(samples) >= 0.0

    def test_negative_std_raises_value_error(self) -> None:
        """A negative std argument should raise ValueError."""
        # GIVEN a seeded RNG and negative std
        rng = create_rng(seed=1)

        # WHEN / THEN calling sample_gaussian raises ValueError
        with pytest.raises(ValueError, match="non-negative"):
            sample_gaussian(rng, mean=5.0, std=-1.0)
