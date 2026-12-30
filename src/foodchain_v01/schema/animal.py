"""Pydantic data contracts for animal species and runtime animal state."""

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Gender(StrEnum):
    """Biological sex classification for simulated animals."""

    MALE = "male"
    FEMALE = "female"


class GaussianStat(BaseModel):
    """Mean and standard deviation pair for a stochastic trait."""

    mean: float = Field(ge=0.0, description="Expected mean value for the trait.")
    std: float = Field(ge=0.0, description="Non-negative standard deviation for the trait.")


class MaturityWindow(BaseModel):
    """Reproductive age window defined by a center age and half-width."""

    mean: int = Field(ge=0, description="Center age at which reproduction peaks.")
    half_width: int = Field(ge=0, description="Symmetric half-width around the center age.")

    @property
    def min_age(self) -> int:
        """
        Compute the inclusive minimum reproductive age clamped at zero.

        Returns:
            int: Minimum age at which reproduction is allowed.
        """
        return max(0, self.mean - self.half_width)

    @property
    def max_age(self) -> int:
        """
        Compute the inclusive maximum reproductive age.

        Returns:
            int: Maximum age at which reproduction is allowed.
        """
        return self.mean + self.half_width


class FertilityConfig(BaseModel):
    """Stochastic reproduction parameters for a mature female animal."""

    probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Per-turn probability of reproducing when eligible.",
    )
    offspring_mean: float = Field(
        ge=0.0,
        description="Expected number of offspring per successful birth.",
    )
    offspring_std: float = Field(
        ge=0.0,
        description="Standard deviation of offspring count per birth.",
    )


class AttributesConfig(BaseModel):
    """Configuration defining biological and behavioral traits of a species."""

    name: str = Field(description="Unique species identifier.")
    color: str = Field(description="Matplotlib color name or hex code for rendering.")
    initial_energy: float = Field(
        gt=0.0,
        le=1.0,
        description="Starting normalized energy level in (0.0, 1.0].",
    )
    nutrition_value: float = Field(
        gt=0.0,
        description="Energy gained by a predator upon consuming this species.",
    )
    feed_range: float = Field(
        ge=0.0,
        description="Euclidean radius within which hunting interactions occur.",
    )
    life_expectancy: GaussianStat = Field(
        description="Gaussian distribution parameters for natural lifespan in turns.",
    )
    maturity: MaturityWindow = Field(
        description="Age interval during which females are able to breed.",
    )
    fertility: FertilityConfig = Field(
        description="Reproduction probability and litter size distribution.",
    )
    min_energy_to_breed: float = Field(
        ge=0.0,
        le=1.0,
        description="Minimum energy required before a female can reproduce.",
    )
    breeding_cost_per_offspring: float = Field(
        gt=0.0,
        description="Energy spent by the mother for each surviving offspring.",
    )
    mobility: GaussianStat = Field(
        description="Gaussian distribution of movement distance per turn.",
    )
    unit_energy_consumption: float = Field(
        gt=0.0,
        description="Energy consumed per unit distance traveled in a turn.",
    )
    fight_stat: GaussianStat = Field(
        description="Gaussian distribution of combat strength during hunting.",
    )
    fight_cost: float = Field(
        ge=0.0,
        description="Energy expended by an animal participating in a fight.",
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

    @field_validator("color")
    @classmethod
    def validate_color(cls, value: str) -> str:
        """
        Validate that the species rendering color is non-empty.

        Args:
            value (str): Raw color specification string.

        Returns:
            str: Trimmed color string.
        """
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("'color' must be a non-empty color string.")
        return cleaned

    @field_validator("life_expectancy")
    @classmethod
    def validate_life_expectancy(cls, value: GaussianStat) -> GaussianStat:
        """
        Ensure species life expectancy has a strictly positive mean.

        Args:
            value (GaussianStat): Life expectancy distribution settings.

        Returns:
            GaussianStat: Validated life expectancy distribution.
        """
        if value.mean <= 0.0:
            raise ValueError("'life_expectancy.mean' must be strictly positive.")
        return value


class PopulationEntry(BaseModel):
    """Initial spawn count paired with a species configuration."""

    count: int = Field(ge=0, description="Initial number of animals to spawn.")
    species: AttributesConfig = Field(description="Species traits for the spawned animals.")


class AnimalState(BaseModel):
    """Mutable runtime state for a single simulated animal instance."""

    species: str = Field(min_length=1, description="Species identifier of the animal.")
    color: str = Field(min_length=1, description="Rendering color for the animal.")
    energy: float = Field(
        ge=0.0,
        le=1.0,
        description="Current normalized energy level in [0.0, 1.0].",
    )
    age: int = Field(default=0, ge=0, description="Elapsed lifetime in simulation turns.")
    death_time: int = Field(
        ge=1,
        description="Turn age at which the animal dies of natural causes.",
    )
    gender: Gender = Field(description="Biological sex of the animal.")
    x: int = Field(ge=0, description="Horizontal grid coordinate in [0, width).")
    y: int = Field(ge=0, description="Vertical grid coordinate in [0, height).")
    alive: bool = Field(default=True, description="Whether the animal is currently alive.")
