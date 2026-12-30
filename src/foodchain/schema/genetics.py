"""Pydantic contracts for genome indexing, trait distributions, and metabolism."""

from enum import IntEnum

from pydantic import BaseModel, Field, model_validator


class GenomeIndex(IntEnum):
    """Fixed column indices for the contiguous float32 individual genome tensor."""

    BODY_MASS = 0
    LIFESPAN = 1
    MATURITY_AGE = 2
    LITTER_SIZE = 3
    BASE_SPEED = 4
    VISION_RANGE = 5
    STEALTH = 6
    BASE_COMBAT = 7
    GREGARIOUSNESS = 8
    RISK_TOLERANCE = 9
    PARENTAL_INVESTMENT = 10
    BREEDING_COOLDOWN = 11


NUM_GENES: int = len(GenomeIndex)


class TraitDistribution(BaseModel):
    """Bounded statistical prior for sampling and clamping an evolvable trait."""

    mean: float = Field(description="Initial expected mean value for the trait.")
    std: float = Field(
        default=0.0,
        ge=0.0,
        description="Initial standard deviation around the trait mean.",
    )
    min_val: float = Field(description="Inclusive lower biophysical clamp for the trait.")
    max_val: float = Field(description="Inclusive upper biophysical clamp for the trait.")

    @model_validator(mode="after")
    def validate_bounds(self) -> "TraitDistribution":
        """
        Ensure min_val <= mean <= max_val so sampling and mutation bounds stay valid.

        Returns:
            TraitDistribution: Validated trait distribution specification.
        """
        if self.min_val > self.max_val:
            raise ValueError("'min_val' must be less than or equal to 'max_val'.")
        if not (self.min_val <= self.mean <= self.max_val):
            raise ValueError("'mean' must lie within ['min_val', 'max_val'].")
        return self


class GeneticsConfig(BaseModel):
    """Configuration controlling crossover and mutation between parents and offspring."""

    enabled: bool = Field(
        default=True,
        description="Whether offspring inherit mutated traits from both parents.",
    )
    mutation_rate: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Per-gene probability of applying Gaussian mutation at birth.",
    )
    mutation_sigma_ratio: float = Field(
        default=0.08,
        ge=0.0,
        description="Mutation standard deviation as a fraction of trait span.",
    )
    crossover_alpha_std: float = Field(
        default=0.2,
        ge=0.0,
        le=0.5,
        description="Spread of blended maternal/paternal crossover weight around 0.5.",
    )


class MetabolismConfig(BaseModel):
    """Biophysical trade-off coefficients coupling genome traits to energy/water costs."""

    energy_per_mass: float = Field(
        default=10.0,
        gt=0.0,
        description="Maximum energy capacity (EU) per unit body_mass.",
    )
    hydration_per_mass: float = Field(
        default=12.0,
        gt=0.0,
        description="Maximum hydration capacity (HU) per unit body_mass.",
    )
    nutrition_per_mass: float = Field(
        default=8.5,
        gt=0.0,
        description="Predator nutrition yield (EU) per unit prey body_mass.",
    )
    basal_energy_coeff: float = Field(
        default=0.22,
        ge=0.0,
        description="Kleiber metabolic coefficient applied to body_mass**0.75 per turn.",
    )
    vision_energy_coeff: float = Field(
        default=0.015,
        ge=0.0,
        description="Per-turn neural metabolic cost per cell of vision_range.",
    )
    move_energy_coeff: float = Field(
        default=0.03,
        ge=0.0,
        description="Base movement energy cost per unit body_mass and distance.",
    )
    speed_drag_coeff: float = Field(
        default=0.06,
        ge=0.0,
        description="Superlinear drag multiplier scaling energy cost with speed.",
    )
    hydration_drain_coeff: float = Field(
        default=0.25,
        ge=0.0,
        description="Per-turn hydration drain coefficient applied to body_mass**0.75.",
    )
    carcass_decay_rate: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Fraction of unconsumed carcass nutrition decaying each turn.",
    )
