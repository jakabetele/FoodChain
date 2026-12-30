"""Unit tests for foodchain.schema.attributes."""

from typing import Any

import pytest
from pydantic import ValidationError

from foodchain.schema.species import (
    AttributesConfig,
    InteractionKind,
    PopulationEntry,
    SpeciesInteraction,
    TrophicGuild,
)


class TestAttributesConfigAndInteraction:
    """Unit tests for AttributesConfig, SpeciesInteraction, and PopulationEntry."""

    def test_valid_species_normalizes_identifiers(
        self, sample_herbivore_payload: dict[str, Any]
    ) -> None:
        """PopulationEntry and AttributesConfig should normalize names and terrains."""
        # GIVEN a valid herbivore payload with mixed-case name and terrain
        payload = dict(sample_herbivore_payload)
        payload["edible_terrains"] = ["  GrAsS "]

        # WHEN instantiating AttributesConfig and PopulationEntry
        attrs = AttributesConfig(**payload)
        entry = PopulationEntry(name="  RaBbIt ", count=5, attributes=attrs)

        # THEN name, guild, and edible_terrains are normalized
        assert entry.name == "rabbit"
        assert entry.attributes.guild == TrophicGuild.HERBIVORE
        assert entry.attributes.edible_terrains == ["grass"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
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
        """Invalid attribute parameters should raise ValidationError."""
        # GIVEN an attributes payload with one invalid parameter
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
        attrs = AttributesConfig(**sample_herbivore_payload)

        # WHEN / THEN blank name, neither sizing mode, or both raise ValidationError
        with pytest.raises(ValidationError):
            PopulationEntry(name="  ", count=5, attributes=attrs)

        with pytest.raises(ValidationError, match="exactly one"):
            PopulationEntry(name="rabbit", attributes=attrs)

        with pytest.raises(ValidationError, match="exactly one"):
            PopulationEntry(
                name="rabbit", count=10, density_per_10k_cells=5.0, attributes=attrs
            )

        by_density = PopulationEntry(
            name="rabbit", density_per_10k_cells=12.5, attributes=attrs
        )
        assert by_density.density_per_10k_cells == 12.5
