"""Unit tests for foodchain.utils.rng."""

import numpy as np
import pytest

from foodchain.utils.rng import (
    create_rng,
    sample_beta_clamped,
    sample_lognormal_clamped,
    sample_normal_clamped,
    sample_poisson,
)


class TestRngSampling:
    """Unit tests for seeded NumPy RNG and proper ecological distributions."""

    def test_seeded_rng_produces_identical_sequences(self) -> None:
        """Two generators created with the same seed should match bit-for-bit."""
        # GIVEN two RNG instances initialized with seed=77
        rng_a = create_rng(77)
        rng_b = create_rng(77)

        # WHEN drawing uniform vectors
        seq_a = rng_a.random(8)
        seq_b = rng_b.random(8)

        # THEN both sequences are identical
        assert np.array_equal(seq_a, seq_b)

    def test_lognormal_samples_are_strictly_positive_and_clamped(self) -> None:
        """Log-normal samples should stay strictly positive within [min_val, max_val]."""
        # GIVEN a seeded RNG and positive trait stats
        rng = create_rng(42)

        # WHEN sampling 2000 log-normal draws
        samples = sample_lognormal_clamped(
            rng, mean=10.0, std=2.5, min_val=2.0, max_val=25.0, size=2000
        )

        # THEN all samples are strictly positive, clamped, and centered near mean
        assert samples.dtype == np.float32
        assert float(samples.min()) >= 2.0
        assert float(samples.max()) <= 25.0
        assert 9.3 <= float(samples.mean()) <= 10.7

    def test_zero_std_returns_constant_mean(self) -> None:
        """Zero std should deterministically return the exact mean for all samplers."""
        # GIVEN a seeded RNG
        rng = create_rng(1)

        # WHEN sampling with std=0.0
        ln_vals = sample_lognormal_clamped(rng, 8.0, 0.0, 1.0, 20.0, size=5)
        beta_vals = sample_beta_clamped(rng, 0.4, 0.0, 0.0, 1.0, size=5)
        norm_vals = sample_normal_clamped(rng, -0.3, 0.0, -1.0, 1.0, size=5)

        # THEN every array equals its exact mean
        assert np.allclose(ln_vals, 8.0)
        assert np.allclose(beta_vals, 0.4)
        assert np.allclose(norm_vals, -0.3)

    def test_beta_samples_respect_unit_interval_and_bounds(self) -> None:
        """Beta sampler should produce bounded float32 values within [min_val, max_val]."""
        # GIVEN a seeded RNG
        rng = create_rng(9)

        # WHEN drawing 1500 beta samples
        samples = sample_beta_clamped(
            rng, mean=0.35, std=0.08, min_val=0.1, max_val=0.8, size=1500
        )

        # THEN values stay inside bounds with empirical mean near 0.35
        assert samples.dtype == np.float32
        assert float(samples.min()) >= 0.1
        assert float(samples.max()) <= 0.8
        assert 0.32 <= float(samples.mean()) <= 0.38

    def test_poisson_samples_are_non_negative_integers(self) -> None:
        """Poisson sampler should emit non-negative int32 litter sizes."""
        # GIVEN a seeded RNG and lambda=2.5
        rng = create_rng(5)

        # WHEN drawing 500 Poisson samples
        counts = sample_poisson(rng, lam=2.5, size=500)

        # THEN all counts are int32 >= 0 with mean near 2.5
        assert counts.dtype == np.int32
        assert int(counts.min()) >= 0
        assert 2.1 <= float(counts.mean()) <= 2.9

    def test_invalid_negative_std_raises(self) -> None:
        """Negative standard deviation should raise ValueError."""
        # GIVEN a seeded RNG and negative std
        rng = create_rng(1)

        # WHEN / THEN calling lognormal sampler raises ValueError
        with pytest.raises(ValueError, match="non-negative"):
            sample_lognormal_clamped(rng, 5.0, -1.0, 1.0, 10.0, size=4)
