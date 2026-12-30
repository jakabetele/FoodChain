"""Protocol and dense lookup table contracts for CPU/GPU-swappable compute backends."""

from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from foodchain.schema.genetics import GeneticsConfig, MetabolismConfig
from foodchain.schema.population import PopulationSoA
from foodchain.schema.simulation import CombatConfig
from foodchain.schema.terrain import WorldFields


class SpatialHash(BaseModel):
    """Contiguous cell-sorted spatial hash table for O(1) 3x3 neighborhood queries."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bucket_size: int = Field(ge=1, description="Edge length of each square hash bucket.")
    grid_w: int = Field(ge=1, description="Number of hash buckets along x-axis.")
    grid_h: int = Field(ge=1, description="Number of hash buckets along y-axis.")
    sorted_indices: np.ndarray = Field(
        description="Int32 animal indices sorted by spatial bucket id.",
    )
    cell_start: np.ndarray = Field(
        description="Int32 start offset into sorted_indices per bucket.",
    )
    cell_end: np.ndarray = Field(
        description="Int32 exclusive end offset into sorted_indices per bucket.",
    )


class SpeciesTables(BaseModel):
    """Dense numeric lookup tables derived from config for zero-overhead kernel access."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    num_species: int = Field(ge=1, description="Number of configured species.")
    interaction_kind: np.ndarray = Field(
        description="Int8 (S, S) matrix: 0=neutral, 1=predation, 2=competition.",
    )
    interaction_eff: np.ndarray = Field(
        description="Float32 (S, S) efficiency/weight matrix.",
    )
    edible_terrain_mask: np.ndarray = Field(
        description="Bool (S, T) mask marking terrains edible by each species.",
    )
    attack_range: np.ndarray = Field(description="Float32 (S,) contact attack radii.")
    mating_range: np.ndarray = Field(description="Float32 (S,) mate encounter radii.")
    social_radius: np.ndarray = Field(description="Float32 (S,) social neighborhood radii.")
    min_breed_energy_ratio: np.ndarray = Field(
        description="Float32 (S,) minimum energy ratios for mating.",
    )
    min_breed_hydration_ratio: np.ndarray = Field(
        description="Float32 (S,) minimum hydration ratios for mating.",
    )
    conception_prob: np.ndarray = Field(
        description="Float32 (S,) conception probability upon mate encounter.",
    )
    grazing_rate: np.ndarray = Field(
        description="Float32 (S,) maximum biomass consumed per turn.",
    )
    drinking_rate: np.ndarray = Field(
        description="Float32 (S,) maximum hydration restored per turn at shore.",
    )
    is_scavenger: np.ndarray = Field(
        description="Bool (S,) flag enabling carcass scavenging for carnivores/omnivores.",
    )
    min_genome_bounds: np.ndarray = Field(
        description="Float32 (S, NUM_GENES) lower trait bounds.",
    )
    max_genome_bounds: np.ndarray = Field(
        description="Float32 (S, NUM_GENES) upper trait bounds.",
    )


class InteractionStats(BaseModel):
    """Per-turn tally of predation kills and competitor/territorial contests."""

    kills: int = Field(default=0, ge=0, description="Predation kills resolved this turn.")
    contests: int = Field(
        default=0, ge=0, description="Competitor or territorial clashes resolved."
    )


class ComputeBackend(Protocol):
    """Backend-agnostic SoA simulation kernel interface (CPU Numba or future GPU)."""

    def build_spatial_hash(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        bucket_size: int,
    ) -> SpatialHash:
        """
        Build a cell-sorted spatial hash over all active animals.

        Args:
            pop (PopulationSoA): Current contiguous population SoA buffer.
            world (WorldFields): Environment grid defining dimensions.
            bucket_size (int): Bucket edge size in map cells.

        Returns:
            SpatialHash: Contiguous bucket index structure for 3x3 queries.
        """
        ...

    def compute_observations(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        spatial: SpatialHash,
        tables: SpeciesTables,
    ) -> np.ndarray:
        """
        Compute normalized observation tensors for all active animals.

        Args:
            pop (PopulationSoA): Current population SoA state.
            world (WorldFields): Environment channels and navigation fields.
            spatial (SpatialHash): Spatial hash index built for this turn.
            tables (SpeciesTables): Dense species interaction and range lookups.

        Returns:
            np.ndarray: Float32 observation matrix of shape (pop.count, NUM_OBSERVATIONS).
        """
        ...

    def step_movement(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        actions: np.ndarray,
        metabolism: MetabolismConfig,
        sub_step_size: float,
    ) -> None:
        """
        Advance animal positions via wall-sliding sub-steps and deduct motion costs.

        Args:
            pop (PopulationSoA): Mutable population SoA state.
            world (WorldFields): Precomputed mobility and obstacle SDF fields.
            actions (np.ndarray): Float32 action tensor of shape (pop.count, NUM_ACTIONS).
            metabolism (MetabolismConfig): Movement energy and hydration trade-off rules.
            sub_step_size (float): Maximum displacement per kinematic sub-step in cells.

        Returns:
            None.
        """
        ...

    def resolve_interactions(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        spatial: SpatialHash,
        tables: SpeciesTables,
        combat: CombatConfig,
        metabolism: MetabolismConfig,
        rng: np.random.Generator,
    ) -> InteractionStats:
        """
        Resolve predation hunts and Hawk-Dove competitor/territorial contests.

        Args:
            pop (PopulationSoA): Mutable population SoA state.
            world (WorldFields): Mutable terrain fields (carcass & kill heatmap).
            spatial (SpatialHash): Post-movement spatial hash index.
            tables (SpeciesTables): Dense species interaction and combat lookups.
            combat (CombatConfig): Multiplicative combat and retreat parameters.
            metabolism (MetabolismConfig): Nutrition yield scaling parameters.
            rng (np.random.Generator): NumPy random generator instance.

        Returns:
            InteractionStats: Counts of kills and contests resolved this turn.
        """
        ...

    def resolve_consumption(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        tables: SpeciesTables,
    ) -> None:
        """
        Resolve race-free proportional grazing, carcass scavenging, and shore drinking.

        Args:
            pop (PopulationSoA): Mutable population SoA state.
            world (WorldFields): Mutable biomass, carcass, and drinkable masks.
            tables (SpeciesTables): Species grazing, drinking, and diet tables.

        Returns:
            None.
        """
        ...

    def resolve_reproduction(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        spatial: SpatialHash,
        tables: SpeciesTables,
        genetics: GeneticsConfig,
        metabolism: MetabolismConfig,
        rng: np.random.Generator,
    ) -> int:
        """
        Resolve sexual pair-encounter mating, energy conservation, and genetic births.

        Args:
            pop (PopulationSoA): Mutable population SoA state.
            world (WorldFields): World bounds for clamping offspring positions.
            spatial (SpatialHash): Post-movement spatial hash index.
            tables (SpeciesTables): Mating range, eligibility, and genome bound tables.
            genetics (GeneticsConfig): Crossover and mutation configuration.
            metabolism (MetabolismConfig): Offspring capacity scaling configuration.
            rng (np.random.Generator): NumPy random generator instance.

        Returns:
            int: Total number of newborn offspring spawned during this turn.
        """
        ...

    def step_environment_and_aging(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        metabolism: MetabolismConfig,
        rng: np.random.Generator,
    ) -> None:
        """
        Apply logistic regrowth, carcass decay, basal burn, senescence, and compaction.

        Args:
            pop (PopulationSoA): Mutable population SoA state to age and compact.
            world (WorldFields): Mutable biomass and carcass arrays.
            metabolism (MetabolismConfig): Basal metabolism and carcass decay settings.
            rng (np.random.Generator): NumPy random generator for senescence rolls.

        Returns:
            None.
        """
        ...
