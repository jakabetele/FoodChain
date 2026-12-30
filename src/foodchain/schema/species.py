"""Pydantic contracts for species profiles, interactions, and spawn entries."""

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator

from foodchain.schema.genetics import TraitDistribution


class TrophicGuild(StrEnum):
    """Primary ecological feeding classification of a species."""

    HERBIVORE = "herbivore"
    CARNIVORE = "carnivore"
    OMNIVORE = "omnivore"


class InteractionKind(StrEnum):
    """Typed ecological relationship between an actor and target species."""

    NEUTRAL = "neutral"
    PREDATION = "predation"
    COMPETITION = "competition"


class SpeciesInteraction(BaseModel):
    """Directed interaction rule between two distinct species."""

    actor: str = Field(description="Initiating species name (predator or competitor).")
    target: str = Field(description="Target species name (prey or rival).")
    kind: InteractionKind = Field(description="Ecological interaction category.")
    efficiency: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Assimilation efficiency for predation or contest weight.",
    )

    @field_validator("actor", "target")
    @classmethod
    def validate_species_name(cls, value: str) -> str:
        """
        Normalize species names to trimmed lowercase non-empty strings.

        Args:
            value (str): Raw species identifier string.

        Returns:
            str: Trimmed lowercase species identifier.
        """
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("Interaction species names must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_distinct_species(self) -> "SpeciesInteraction":
        """
        Ensure inter-species interactions connect two distinct species.

        Returns:
            SpeciesInteraction: Validated species interaction contract.
        """
        if self.actor == self.target:
            raise ValueError("'actor' and 'target' must be distinct species.")
        return self


class SpeciesGenomeSpec(BaseModel):
    """Complete 12-gene statistical specification for a species."""

    body_mass: TraitDistribution
    lifespan: TraitDistribution
    maturity_age: TraitDistribution
    litter_size: TraitDistribution
    base_speed: TraitDistribution
    vision_range: TraitDistribution
    stealth: TraitDistribution
    base_combat: TraitDistribution
    gregariousness: TraitDistribution
    risk_tolerance: TraitDistribution
    parental_investment: TraitDistribution
    breeding_cooldown: TraitDistribution

    @model_validator(mode="after")
    def validate_biological_invariants(self) -> "SpeciesGenomeSpec":
        """
        Verify biophysical domain constraints across all twelve genome traits.

        Returns:
            SpeciesGenomeSpec: Validated species genome specification.
        """
        if self.body_mass.min_val <= 0.0:
            raise ValueError("'body_mass.min_val' must be strictly positive.")
        if self.lifespan.min_val < 2.0:
            raise ValueError("'lifespan.min_val' must be at least 2 turns.")
        if self.maturity_age.min_val < 1.0:
            raise ValueError("'maturity_age.min_val' must be at least 1 turn.")
        if self.maturity_age.mean >= self.lifespan.mean:
            raise ValueError("'maturity_age.mean' must be less than 'lifespan.mean'.")
        if self.litter_size.min_val < 0.0:
            raise ValueError("'litter_size.min_val' must be non-negative.")
        if self.base_speed.min_val < 0.0:
            raise ValueError("'base_speed.min_val' must be non-negative.")
        if self.vision_range.min_val < 0.0:
            raise ValueError("'vision_range.min_val' must be non-negative.")
        if self.stealth.min_val < 0.0 or self.stealth.max_val > 1.0:
            raise ValueError("'stealth' bounds must lie inside [0.0, 1.0].")
        if self.base_combat.min_val <= 0.0:
            raise ValueError("'base_combat.min_val' must be strictly positive.")
        if self.gregariousness.min_val < -1.0 or self.gregariousness.max_val > 1.0:
            raise ValueError("'gregariousness' bounds must lie inside [-1.0, 1.0].")
        if self.risk_tolerance.min_val < 0.0 or self.risk_tolerance.max_val > 1.0:
            raise ValueError("'risk_tolerance' bounds must lie inside [0.0, 1.0].")
        if (
            self.parental_investment.min_val <= 0.0
            or self.parental_investment.max_val > 1.0
        ):
            raise ValueError("'parental_investment' bounds must lie inside (0.0, 1.0].")
        if self.breeding_cooldown.min_val < 1.0:
            raise ValueError("'breeding_cooldown.min_val' must be at least 1 turn.")
        return self


class AttributesConfig(BaseModel):
    """Profile defining static species ecology, rendering, and genome priors."""

    guild: TrophicGuild = Field(description="Ecological trophic guild.")
    color_rgb: tuple[int, int, int] = Field(
        description="RGB color tuple in [0, 255] for direct framebuffer rendering.",
    )
    attack_range: float = Field(
        default=2.0,
        gt=0.0,
        description="Contact radius in cells required to resolve hunting or contests.",
    )
    mating_range: float = Field(
        default=4.0,
        gt=0.0,
        description="Maximum distance in cells for pair-encounter sexual mating.",
    )
    social_radius: float = Field(
        default=16.0,
        gt=0.0,
        description="Neighborhood radius in cells for herding, packs, and spacing.",
    )
    initial_energy_ratio: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Starting normalized energy fraction at initial spawn.",
    )
    initial_hydration_ratio: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        description="Starting normalized hydration fraction at initial spawn.",
    )
    min_breed_energy_ratio: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum normalized energy required for mating eligibility.",
    )
    min_breed_hydration_ratio: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Minimum normalized hydration required for mating eligibility.",
    )
    conception_probability: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Probability of successful conception upon eligible mate encounter.",
    )
    grazing_rate: float = Field(
        default=0.0,
        ge=0.0,
        description="Maximum plant biomass energy grazed per turn.",
    )
    drinking_rate: float = Field(
        default=15.0,
        ge=0.0,
        description="Maximum hydration replenished per turn on a drinkable shore cell.",
    )
    edible_terrains: list[str] = Field(
        default_factory=list,
        description="Terrain names that this species can graze for energy.",
    )
    terrain_speed_affinities: dict[str, float] = Field(
        default_factory=dict,
        description="Optional per-terrain speed multiplier overrides in [0.0, 1.0].",
    )
    terrain_energy_affinities: dict[str, float] = Field(
        default_factory=dict,
        description="Optional per-terrain movement energy multiplier overrides (> 0).",
    )
    genome: SpeciesGenomeSpec = Field(
        description="Statistical priors and bounds for all twelve evolvable genes.",
    )

    @field_validator("color_rgb")
    @classmethod
    def validate_color_rgb(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """
        Ensure all RGB channels are integers in [0, 255].

        Args:
            value (tuple[int, int, int]): RGB color triplet.

        Returns:
            tuple[int, int, int]: Validated RGB color triplet.
        """
        for channel in value:
            if channel < 0 or channel > 255:
                raise ValueError("'color_rgb' channels must lie in [0, 255].")
        return value

    @field_validator("edible_terrains")
    @classmethod
    def normalize_edible_terrains(cls, value: list[str]) -> list[str]:
        """
        Normalize edible terrain identifiers to trimmed lowercase.

        Args:
            value (list[str]): Raw list of terrain names.

        Returns:
            list[str]: Normalized lowercase terrain names.
        """
        return [item.strip().lower() for item in value if item.strip()]

    @field_validator("terrain_speed_affinities")
    @classmethod
    def validate_speed_affinities(cls, value: dict[str, float]) -> dict[str, float]:
        """
        Normalize keys and validate speed affinity multipliers lie in [0.0, 1.0].

        Args:
            value (dict[str, float]): Per-terrain speed override mapping.

        Returns:
            dict[str, float]: Validated lowercase terrain speed affinities.
        """
        normalized: dict[str, float] = {}
        for key, mult in value.items():
            if not (0.0 <= mult <= 1.0):
                raise ValueError(
                    f"Speed affinity for '{key}' must lie in [0.0, 1.0], got {mult}."
                )
            normalized[key.strip().lower()] = mult
        return normalized

    @field_validator("terrain_energy_affinities")
    @classmethod
    def validate_energy_affinities(cls, value: dict[str, float]) -> dict[str, float]:
        """
        Normalize keys and validate energy affinity multipliers are strictly positive.

        Args:
            value (dict[str, float]): Per-terrain movement energy override mapping.

        Returns:
            dict[str, float]: Validated lowercase terrain energy affinities.
        """
        normalized: dict[str, float] = {}
        for key, mult in value.items():
            if mult <= 0.0:
                raise ValueError(
                    f"Energy affinity for '{key}' must be > 0.0, got {mult}."
                )
            normalized[key.strip().lower()] = mult
        return normalized


class PopulationEntry(BaseModel):
    """Initial population specification via exact count or map-scale density."""
    name: str = Field(description="Unique species identifier.")
    count: int | None = Field(
        default=None,
        ge=0,
        description="Absolute initial number of animals to spawn.",
    )
    density_per_10k_cells: float | None = Field(
        default=None,
        ge=0.0,
        description="Alternative map-scale spawn density per 10,000 passable cells.",
    )
    attributes: AttributesConfig = Field(
        description="Species profile for spawned individuals.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """
        Validate and normalize the species name to trimmed lowercase.

        Args:
            value (str): Raw species name string.

        Returns:
            str: Trimmed lowercase species identifier.
        """
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("'name' must be a non-empty species identifier.")
        return cleaned

    @model_validator(mode="after")
    def validate_sizing_mode(self) -> "PopulationEntry":
        """
        Ensure exactly one of count or density_per_10k_cells is specified.

        Returns:
            PopulationEntry: Validated population spawn specification.
        """
        has_count = self.count is not None
        has_density = self.density_per_10k_cells is not None
        if has_count == has_density:
            raise ValueError(
                "PopulationEntry must specify exactly one of "
                "'count' or 'density_per_10k_cells'."
            )
        return self
