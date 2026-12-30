"""Unit tests for foodchain.schema.genetics."""

import pytest
from pydantic import ValidationError

from foodchain.schema.genetics import (
    NUM_GENES,
    GeneticsConfig,
    GenomeIndex,
    MetabolismConfig,
    TraitDistribution,
)


class TestTraitDistribution:
    """Unit tests for TraitDistribution validation."""

    def test_valid_trait_distribution(self) -> None:
        """Mean within [min_val, max_val] with non-negative std should validate."""
        # GIVEN valid trait bounds and mean

        # WHEN instantiating TraitDistribution
        trait = TraitDistribution(mean=5.0, std=1.0, min_val=1.0, max_val=10.0)

        # THEN fields match inputs
        assert trait.mean == 5.0
        assert trait.min_val == 1.0
        assert trait.max_val == 10.0

    @pytest.mark.parametrize(
        ("mean", "std", "min_val", "max_val"),
        [
            (0.5, 0.1, 1.0, 5.0),
            (6.0, 0.1, 1.0, 5.0),
            (3.0, -0.5, 1.0, 5.0),
            (3.0, 0.1, 5.0, 1.0),
        ],
    )
    def test_invalid_bounds_or_std_raise(
        self, mean: float, std: float, min_val: float, max_val: float
    ) -> None:
        """Mean outside [min_val, max_val] or negative std should raise."""
        # GIVEN inconsistent bounds or negative std

        # WHEN / THEN instantiating TraitDistribution raises ValidationError
        with pytest.raises(ValidationError):
            TraitDistribution(mean=mean, std=std, min_val=min_val, max_val=max_val)


class TestGeneticsAndMetabolismConfigs:
    """Unit tests for GenomeIndex, GeneticsConfig, and MetabolismConfig."""

    def test_genome_index_has_twelve_contiguous_columns(self) -> None:
        """GenomeIndex columns should span 0..NUM_GENES-1 contiguously."""
        # GIVEN the GenomeIndex enum

        # WHEN listing integer values
        indices = [int(member) for member in GenomeIndex]

        # THEN values are contiguous starting at 0
        assert NUM_GENES == 12
        assert indices == list(range(NUM_GENES))

    @pytest.mark.parametrize("bad_rate", [-0.1, 1.1])
    def test_invalid_mutation_rate_raises(self, bad_rate: float) -> None:
        """Mutation rate outside [0, 1] should raise ValidationError."""
        # GIVEN an out-of-range mutation rate

        # WHEN / THEN instantiating GeneticsConfig raises ValidationError
        with pytest.raises(ValidationError):
            GeneticsConfig(mutation_rate=bad_rate)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("energy_per_mass", 0.0),
            ("hydration_per_mass", -1.0),
            ("basal_energy_coeff", -0.01),
            ("carcass_decay_rate", 1.5),
        ],
    )
    def test_invalid_metabolism_fields_raise(self, field: str, value: float) -> None:
        """Invalid metabolism trade-off coefficients should raise ValidationError."""
        # GIVEN an out-of-range metabolism field

        # WHEN / THEN instantiating MetabolismConfig raises ValidationError
        with pytest.raises(ValidationError):
            MetabolismConfig(**{field: value})
