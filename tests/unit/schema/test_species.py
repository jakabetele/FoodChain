"""Unit tests for foodchain.schema.attributes."""

from typing import Any

import pytest
from pydantic import ValidationError

from foodchain.schema.species import (
    InteractionKind,
    PopulationEntry,
    AttributesConfig,
    SpeciesInteraction,
    TrophicGuild,
)


class TestAttributesConfigAndInteraction:
    """Unit tests for AttributesConfig, SpeciesInteraction, and PopulationEntry."""

    def test_valid_species_normalizes_identifiers(
        self, sample_herbivore_payload: dict[str, Any]
    ) -> None:
        """AttributesConfig should normalize species name and edible terrains to lowercase."""
        # GIVEN a valid herbivore payload with mixed-case name and terrain
        payload = dict(sample_herbivore_payload)
        payload["name"] = "  RaBbIt "
        payload["edible_terrains"] = ["  GrAsS "]

        # WHEN instantiating AttributesConfig
        species = AttributesConfig(**payload)

        # THEN name, guild, and edible_terrains are normalized
        assert species.name == "rabbit"
        assert species.guild == TrophicGuild.HERBIVORE
        assert species.edible_terrains == ["grass"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("name", "  "),
            ("color_rgb", (300, 0, 0)),
            ("attack_range", 0.0),
            ("mating_range", -1.0),
            ("conception_probability", 1.2),
            ("initial_energy_ratio", 0.0),
        ],
    )
    def test_invalid_species_fields_raise(
        self,
        sample_herbivore_payload: dict[str, Any],
        field: str,
        value: Any,
    ) -> None:
        """Invalid species parameters should raise ValidationError."""
        # GIVEN a species payload with one invalid parameter
        payload = dict(sample_herbivore_payload)
        payload[field] = value

        # WHEN / THEN instantiating AttributesConfig raises ValidationError
        with pytest.raises(ValidationError):
            AttributesConfig(**payload)

    def test_maturity_exceeding_lifespan_raises(
        self, sample_herbivore_payload: dict[str, Any]
    ) -> None:
        """Maturity mean greater than or equal to lifespan mean should raise."""
        # GIVEN a genome whose maturity_age.mean exceeds lifespan.mean
        payload = dict(sample_herbivore_payload)
        payload["genome"] = dict(payload["genome"])
        payload["genome"]["maturity_age"] = {
            "mean": 50.0,
            "std": 1.0,
            "min_val": 40.0,
            "max_val": 60.0,
        }

        # WHEN / THEN instantiating AttributesConfig raises ValidationError
        with pytest.raises(ValidationError, match="maturity_age"):
            AttributesConfig(**payload)

    def test_self_interaction_raises(self) -> None:
        """SpeciesInteraction with identical actor and target should raise."""
        # GIVEN a self-referential interaction

        # WHEN / THEN instantiating SpeciesInteraction raises ValidationError
        with pytest.raises(ValidationError, match="distinct"):
            SpeciesInteraction(
                actor="lion",
                target="lion",
                kind=InteractionKind.PREDATION,
            )

    def test_population_entry_requires_exactly_one_sizing_mode(
        self, sample_herbivore_payload: dict[str, Any]
    ) -> None:
        """PopulationEntry must provide either count or density_per_10k_cells, not both."""
        # GIVEN a valid AttributesConfig
        species = AttributesConfig(**sample_herbivore_payload)

        # WHEN / THEN providing neither or both raises ValidationError
        with pytest.raises(ValidationError, match="exactly one"):
            PopulationEntry(species=species)

        with pytest.raises(ValidationError, match="exactly one"):
            PopulationEntry(count=10, density_per_10k_cells=5.0, species=species)

        by_density = PopulationEntry(density_per_10k_cells=12.5, species=species)
        assert by_density.density_per_10k_cells == 12.5
