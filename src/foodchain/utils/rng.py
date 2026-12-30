"""Seeded NumPy RNG and ecological probability distribution sampling utilities."""

import math

import numpy as np

from foodchain.utils.custom_logging import get_logger

logger = get_logger()


def create_rng(seed: int | None = None) -> np.random.Generator:
    """
    Create an isolated NumPy PCG64 generator with an optional integer seed.

    Args:
        seed (int | None): Optional deterministic seed for reproducible runs.

    Returns:
        np.random.Generator: Dedicated NumPy pseudo-random generator.
    """
    logger.debug("Created NumPy RNG generator (seed=%s).", seed)
    return np.random.default_rng(seed)


def _validate_sampler_args(
    mean: float,
    std: float,
    min_val: float,
    max_val: float,
    size: int,
) -> None:
    """
    Validate common statistical sampler arguments and fail fast on invalid input.

    Args:
        mean (float): Target distribution mean.
        std (float): Non-negative standard deviation.
        min_val (float): Lower clamp bound.
        max_val (float): Upper clamp bound.
        size (int): Number of samples to draw.

    Returns:
        None.
    """
    if std < 0.0:
        raise ValueError(f"'std' must be non-negative, got {std}.")
    if min_val > max_val:
        raise ValueError(f"'min_val' ({min_val}) must be <= 'max_val' ({max_val}).")
    if size < 0:
        raise ValueError(f"'size' must be non-negative, got {size}.")


def sample_lognormal_clamped(
    rng: np.random.Generator,
    mean: float,
    std: float,
    min_val: float,
    max_val: float,
    size: int,
) -> np.ndarray:
    """
    Sample strictly positive values from a Log-Normal distribution clamped to bounds.

    Converts intuitive linear-space (mean, std) into log-space (mu, sigma) parameters
    so YAML configurations remain human-readable while samples never turn negative.

    Args:
        rng (np.random.Generator): NumPy random generator instance.
        mean (float): Positive linear-space expected mean.
        std (float): Non-negative linear-space standard deviation.
        min_val (float): Inclusive positive lower bound.
        max_val (float): Inclusive upper bound.
        size (int): Number of float32 samples to generate.

    Returns:
        np.ndarray: Clamped float32 array of shape (size,).
    """
    _validate_sampler_args(mean, std, min_val, max_val, size)
    if mean <= 0.0:
        raise ValueError(f"Log-normal 'mean' must be strictly positive, got {mean}.")
    if size == 0:
        return np.empty(0, dtype=np.float32)
    if std == 0.0:
        return np.full(size, np.clip(mean, min_val, max_val), dtype=np.float32)

    variance_ratio = (std * std) / (mean * mean)
    sigma_sq = math.log(1.0 + variance_ratio)
    mu = math.log(mean) - 0.5 * sigma_sq
    sigma = math.sqrt(sigma_sq)
    raw = rng.lognormal(mean=mu, sigma=sigma, size=size)
    return np.clip(raw, min_val, max_val).astype(np.float32)


def sample_normal_clamped(
    rng: np.random.Generator,
    mean: float,
    std: float,
    min_val: float,
    max_val: float,
    size: int,
) -> np.ndarray:
    """
    Sample values from a Gaussian distribution clamped to [min_val, max_val].

    Args:
        rng (np.random.Generator): NumPy random generator instance.
        mean (float): Expected mean of the normal distribution.
        std (float): Non-negative standard deviation.
        min_val (float): Inclusive lower bound.
        max_val (float): Inclusive upper bound.
        size (int): Number of float32 samples to generate.

    Returns:
        np.ndarray: Clamped float32 array of shape (size,).
    """
    _validate_sampler_args(mean, std, min_val, max_val, size)
    if size == 0:
        return np.empty(0, dtype=np.float32)
    if std == 0.0:
        return np.full(size, np.clip(mean, min_val, max_val), dtype=np.float32)

    raw = rng.normal(loc=mean, scale=std, size=size)
    return np.clip(raw, min_val, max_val).astype(np.float32)


def sample_beta_clamped(
    rng: np.random.Generator,
    mean: float,
    std: float,
    min_val: float,
    max_val: float,
    size: int,
) -> np.ndarray:
    """
    Sample bounded [0, 1] ratios from a Beta distribution parameterized by mean and std.

    Falls back cleanly to clamped normal sampling if mean lies on {0, 1} or variance
    exceeds the theoretical maximum mean * (1 - mean).

    Args:
        rng (np.random.Generator): NumPy random generator instance.
        mean (float): Target mean inside [0.0, 1.0].
        std (float): Non-negative standard deviation.
        min_val (float): Inclusive lower clamp inside [0.0, 1.0].
        max_val (float): Inclusive upper clamp inside [0.0, 1.0].
        size (int): Number of float32 samples to generate.

    Returns:
        np.ndarray: Clamped float32 array of shape (size,).
    """
    _validate_sampler_args(mean, std, min_val, max_val, size)
    if size == 0:
        return np.empty(0, dtype=np.float32)
    if std == 0.0:
        return np.full(size, np.clip(mean, min_val, max_val), dtype=np.float32)

    max_var = mean * (1.0 - mean)
    var = std * std
    if 0.0 < mean < 1.0 and 0.0 < var < max_var:
        concentration = (max_var / var) - 1.0
        alpha = mean * concentration
        beta = (1.0 - mean) * concentration
        raw = rng.beta(alpha, beta, size=size)
        return np.clip(raw, min_val, max_val).astype(np.float32)

    return sample_normal_clamped(rng, mean, std, min_val, max_val, size)


def sample_poisson(
    rng: np.random.Generator,
    lam: float,
    size: int,
) -> np.ndarray:
    """
    Sample non-negative discrete counts from a Poisson distribution.

    Args:
        rng (np.random.Generator): NumPy random generator instance.
        lam (float): Non-negative expected count parameter lambda.
        size (int): Number of int32 samples to draw.

    Returns:
        np.ndarray: Non-negative int32 array of shape (size,).
    """
    if lam < 0.0:
        raise ValueError(f"Poisson rate 'lam' must be non-negative, got {lam}.")
    if size == 0:
        return np.empty(0, dtype=np.int32)
    if lam == 0.0:
        return np.zeros(size, dtype=np.int32)
    return rng.poisson(lam=lam, size=size).astype(np.int32)
