"""Seeded pseudo-random number generator and distribution sampling helpers."""

import random

from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def create_rng(seed: int | None = None) -> random.Random:
    """
    Create an isolated random number generator with an optional fixed seed.

    Args:
        seed (int | None): Optional integer seed for reproducible simulations.

    Returns:
        random.Random: Dedicated pseudo-random number generator instance.
    """
    logger.debug("Created RNG instance (seed=%s).", seed)
    return random.Random(seed)


def sample_gaussian(
    rng: random.Random,
    mean: float,
    std: float,
    min_value: float | None = None,
) -> float:
    """
    Sample a value from a Gaussian distribution using true standard deviation.

    Args:
        rng (random.Random): Pseudo-random number generator instance.
        mean (float): Expected mean of the normal distribution.
        std (float): Non-negative standard deviation (not variance).
        min_value (float | None): Optional inclusive lower clamp for the sample.

    Returns:
        float: Sampled floating-point value, clamped if min_value is specified.
    """
    if std < 0.0:
        raise ValueError(f"'std' must be non-negative, got {std}.")

    value = mean if std == 0.0 else rng.gauss(mean, std)
    if min_value is not None and value < min_value:
        return min_value
    return value
