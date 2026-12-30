"""Compute backend dispatch registry and dense SpeciesTables builder."""

from collections.abc import Callable

import numpy as np

from foodchain.backend.cpu_kernels import CpuNumbaBackend
from foodchain.backend.protocol import ComputeBackend, SpeciesTables
from foodchain.operation.genetics import genome_bounds_arrays
from foodchain.schema.simulation import BackendType, FoodChainConfig
from foodchain.schema.species import InteractionKind, TrophicGuild
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger

logger = get_logger()

_BACKEND_CATALOG: dict[BackendType, Callable[[], ComputeBackend]] = {
    BackendType.CPU_NUMBA: CpuNumbaBackend,
}

_KIND_TO_CODE: dict[InteractionKind, int] = {
    InteractionKind.NEUTRAL: 0,
    InteractionKind.PREDATION: 1,
    InteractionKind.COMPETITION: 2,
}


def get_compute_backend(backend_type: BackendType) -> ComputeBackend:
    """
    Instantiate the configured compute backend from the dispatch catalog.

    Args:
        backend_type (BackendType): Selected backend identifier (e.g., cpu_numba).

    Returns:
        ComputeBackend: Ready compute backend implementation.
    """
    factory = _BACKEND_CATALOG.get(backend_type)
    if factory is None:
        supported = ", ".join(sorted(b.value for b in _BACKEND_CATALOG))
        raise ValueError(
            f"Unsupported compute backend '{backend_type}'. Supported: {supported}."
        )
    logger.debug("Instantiated compute backend '%s'.", backend_type.value)
    return factory()


def build_species_tables(
    config: FoodChainConfig,
    world: WorldFields,
) -> SpeciesTables:
    """
    Compile Pydantic species and interaction configs into dense SoA lookup arrays.

    Args:
        config (FoodChainConfig): Validated top-level simulation configuration.
        world (WorldFields): Precomputed terrain fields supplying terrain names.

    Returns:
        SpeciesTables: Dense numeric lookup arrays consumed by compute kernels.
    """
    num_species = len(config.populations)
    num_terrains = len(world.terrain_names)
    species_to_idx = {
        entry.species.name: idx for idx, entry in enumerate(config.populations)
    }
    terrain_to_idx = {name: idx for idx, name in enumerate(world.terrain_names)}

    interaction_kind = np.zeros((num_species, num_species), dtype=np.int8)
    interaction_eff = np.ones((num_species, num_species), dtype=np.float32)

    for rule in config.interactions:
        a_idx = species_to_idx[rule.actor]
        t_idx = species_to_idx[rule.target]
        interaction_kind[a_idx, t_idx] = np.int8(_KIND_TO_CODE[rule.kind])
        interaction_eff[a_idx, t_idx] = np.float32(rule.efficiency)

    edible_mask = np.zeros((num_species, num_terrains), dtype=np.bool_)
    attack_range = np.empty(num_species, dtype=np.float32)
    mating_range = np.empty(num_species, dtype=np.float32)
    social_radius = np.empty(num_species, dtype=np.float32)
    min_breed_e = np.empty(num_species, dtype=np.float32)
    min_breed_h = np.empty(num_species, dtype=np.float32)
    conception_prob = np.empty(num_species, dtype=np.float32)
    grazing_rate = np.empty(num_species, dtype=np.float32)
    drinking_rate = np.empty(num_species, dtype=np.float32)
    is_scavenger = np.zeros(num_species, dtype=np.bool_)

    for s_idx, entry in enumerate(config.populations):
        sp = entry.species
        for t_name in sp.edible_terrains:
            edible_mask[s_idx, terrain_to_idx[t_name]] = True
        attack_range[s_idx] = sp.attack_range
        mating_range[s_idx] = sp.mating_range
        social_radius[s_idx] = sp.social_radius
        min_breed_e[s_idx] = sp.min_breed_energy_ratio
        min_breed_h[s_idx] = sp.min_breed_hydration_ratio
        conception_prob[s_idx] = sp.conception_probability
        grazing_rate[s_idx] = sp.grazing_rate
        drinking_rate[s_idx] = sp.drinking_rate
        is_scavenger[s_idx] = sp.guild != TrophicGuild.HERBIVORE

    min_bounds, max_bounds = genome_bounds_arrays(config.populations)

    return SpeciesTables(
        num_species=num_species,
        interaction_kind=interaction_kind,
        interaction_eff=interaction_eff,
        edible_terrain_mask=edible_mask,
        attack_range=attack_range,
        mating_range=mating_range,
        social_radius=social_radius,
        min_breed_energy_ratio=min_breed_e,
        min_breed_hydration_ratio=min_breed_h,
        conception_prob=conception_prob,
        grazing_rate=grazing_rate,
        drinking_rate=drinking_rate,
        is_scavenger=is_scavenger,
        min_genome_bounds=min_bounds,
        max_genome_bounds=max_bounds,
    )
