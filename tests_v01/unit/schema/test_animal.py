"""Unit tests for foodchain.schema.animal."""

from typing import Any

import pytest
from pydantic import ValidationError

from foodchain_v01.schema.animal import (
    AnimalState,
    FertilityConfig,
    GaussianStat,
    Gender,
    MaturityWindow,
    PopulationEntry,
    AttributesConfig,
)


class TestGaussianStat:
    """Unit tests for the GaussianStat schema."""

    @pytest.mark.parametrize(
        ("mean", "std"),
        [
            (0.0, 0.0),
            (10.0, 2.5),
            (25.0, 0.0),
        ],
    )
    def test_valid_instantiation(self, mean: float, std: float) -> None:
        """Valid mean and std values should instantiate GaussianStat."""
        # GIVEN valid non-negative mean and std values

        # WHEN instantiating GaussianStat
        stat = GaussianStat(mean=mean, std=std)

        # THEN fields match the provided values
        assert stat.mean == mean
        assert stat.std == std

    @pytest.mark.parametrize(
        ("mean", "std"),
        [
            (-1.0, 1.0),
            (5.0, -0.1),
        ],
    )
    def test_negative_values_raise(self, mean: float, std: float) -> None:
        """Negative mean or std should raise ValidationError."""
        # GIVEN negative mean or std input

        # WHEN / THEN instantiating GaussianStat raises ValidationError
        with pytest.raises(ValidationError):
            GaussianStat(mean=mean, std=std)


class TestMaturityWindow:
    """Unit tests for the MaturityWindow schema."""

    @pytest.mark.parametrize(
        ("mean", "half_width", "expected_min", "expected_max"),
        [
            (10, 5, 5, 15),
            (3, 5, 0, 8),
            (0, 0, 0, 0),
        ],
    )
    def test_age_bounds(
        self,
        mean: int,
        half_width: int,
        expected_min: int,
        expected_max: int,
    ) -> None:
        """MaturityWindow should expose clamped min_age and max_age bounds."""
        # GIVEN maturity mean and half-width values

        # WHEN instantiating MaturityWindow
        window = MaturityWindow(mean=mean, half_width=half_width)

        # THEN min_age is clamped at zero and max_age is mean plus half_width
        assert window.min_age == expected_min
        assert window.max_age == expected_max

    @pytest.mark.parametrize(("mean", "half_width"), [(-1, 2), (5, -1)])
    def test_negative_bounds_raise(self, mean: int, half_width: int) -> None:
        """Negative maturity parameters should raise ValidationError."""
        # GIVEN negative maturity mean or half_width

        # WHEN / THEN instantiating MaturityWindow raises ValidationError
        with pytest.raises(ValidationError):
            MaturityWindow(mean=mean, half_width=half_width)


class TestFertilityConfig:
    """Unit tests for the FertilityConfig schema."""

    @pytest.mark.parametrize("invalid_prob", [-0.01, 1.01, 2.0])
    def test_probability_out_of_range_raises(self, invalid_prob: float) -> None:
        """Fertility probability outside [0, 1] should raise ValidationError."""
        # GIVEN a probability outside [0.0, 1.0]

        # WHEN / THEN instantiating FertilityConfig raises ValidationError
        with pytest.raises(ValidationError):
            FertilityConfig(
                probability=invalid_prob,
                offspring_mean=2.0,
                offspring_std=0.5,
            )


class TestAttributesConfig:
    """Unit tests for the AttributesConfig schema."""

    def test_valid_species_normalizes_name_and_color(
        self, sample_species_payload: dict[str, Any]
    ) -> None:
        """AttributesConfig should trim and normalize species name to lowercase."""
        # GIVEN a valid species payload with padded mixed-case name
        payload = dict(sample_species_payload)
        payload["name"] = "  RaBbIt  "
        payload["color"] = "  gray "

        # WHEN instantiating AttributesConfig
        species = AttributesConfig(**payload)

        # THEN name is trimmed lowercase and color is trimmed
        assert species.name == "rabbit"
        assert species.color == "gray"

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("name", "   "),
            ("color", ""),
            ("initial_energy", 0.0),
            ("initial_energy", 1.5),
            ("nutrition_value", 0.0),
            ("feed_range", -1.0),
            ("life_expectancy", {"mean": 0.0, "std": 1.0}),
            ("min_energy_to_breed", -0.1),
            ("min_energy_to_breed", 1.1),
            ("breeding_cost_per_offspring", 0.0),
            ("unit_energy_consumption", 0.0),
            ("fight_cost", -0.05),
        ],
    )
    def test_invalid_species_fields_raise(
        self,
        sample_species_payload: dict[str, Any],
        field: str,
        value: Any,
    ) -> None:
        """Invalid species configuration values should raise ValidationError."""
        # GIVEN a species payload with one invalid field
        payload = dict(sample_species_payload)
        payload[field] = value

        # WHEN / THEN instantiating AttributesConfig raises ValidationError
        with pytest.raises(ValidationError):
            AttributesConfig(**payload)


class TestPopulationEntryAndAnimalState:
    """Unit tests for PopulationEntry and AnimalState schemas."""

    def test_population_entry_rejects_negative_count(
        self, sample_species_payload: dict[str, Any]
    ) -> None:
        """Negative population count should raise ValidationError."""
        # GIVEN a valid species and a negative initial count

        # WHEN / THEN instantiating PopulationEntry raises ValidationError
        with pytest.raises(ValidationError):
            PopulationEntry(count=-1, species=AttributesConfig(**sample_species_payload))

    def test_animal_state_valid_instantiation(self) -> None:
        """Valid runtime fields should instantiate AnimalState with defaults."""
        # GIVEN valid animal state parameters

        # WHEN instantiating AnimalState
        animal = AnimalState(
            species="lion",
            color="orange",
            energy=0.8,
            death_time=20,
            gender=Gender.FEMALE,
            x=10,
            y=15,
        )

        # THEN defaults and coordinates are preserved
        assert animal.age == 0
        assert animal.alive is True
        assert animal.gender == Gender.FEMALE
        assert (animal.x, animal.y) == (10, 15)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("energy", -0.1),
            ("energy", 1.2),
            ("death_time", 0),
            ("x", -1),
            ("y", -1),
        ],
    )
    def test_animal_state_invalid_fields_raise(self, field: str, value: Any) -> None:
        """Out-of-bounds AnimalState fields should raise ValidationError."""
        # GIVEN an animal state payload with an invalid field
        payload: dict[str, Any] = {
            "species": "lion",
            "color": "orange",
            "energy": 0.5,
            "death_time": 10,
            "gender": Gender.MALE,
            "x": 0,
            "y": 0,
        }
        payload[field] = value

        # WHEN / THEN instantiating AnimalState raises ValidationError
        with pytest.raises(ValidationError):
            AnimalState(**payload)
