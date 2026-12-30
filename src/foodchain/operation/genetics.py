"""Genetic trait sampling, sexual crossover/mutation, metabolism, and spawning."""

import math

import numpy as np

from foodchain.schema.genetics import (
    NUM_GENES,
    GeneticsConfig,
    GenomeIndex,
    MetabolismConfig,
    TraitDistribution,
)
from foodchain.schema.population import PopulationSoA, Sex
from foodchain.schema.simulation import FoodChainConfig
from foodchain.schema.species import AttributesConfig, PopulationEntry
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger
from foodchain.utils.rng import (
    sample_beta_clamped,
    sample_lognormal_clamped,
    sample_normal_clamped,
)

logger = get_logger()

_GENE_FIELD_ORDER: tuple[str, ...] = (
    "body_mass",
    "lifespan",
    "maturity_age",
    "litter_size",
    "base_speed",
    "vision_range",
    "stealth",
    "base_combat",
    "gregariousness",
    "risk_tolerance",
    "parental_investment",
    "breeding_cooldown",
)

_UNIT_INTERVAL_GENES: frozenset[GenomeIndex] = frozenset(
    {
        GenomeIndex.STEALTH,
        GenomeIndex.RISK_TOLERANCE,
        GenomeIndex.PARENTAL_INVESTMENT,
    }
)

_BIPOLAR_GENES: frozenset[GenomeIndex] = frozenset({GenomeIndex.GREGARIOUSNESS})


def genome_bounds_arrays(
    populations: list[PopulationEntry],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract dense (S, NUM_GENES) lower and upper biophysical clamp matrices.

    Args:
        populations (list[PopulationEntry]): Configured species population entries.

    Returns:
        tuple[np.ndarray, np.ndarray]: (min_bounds, max_bounds) float32 arrays.
    """
    num_species = len(populations)
    min_bounds = np.empty((num_species, NUM_GENES), dtype=np.float32)
    max_bounds = np.empty((num_species, NUM_GENES), dtype=np.float32)

    for s_idx, entry in enumerate(populations):
        spec = entry.attributes.genome
        for g_idx, field_name in enumerate(_GENE_FIELD_ORDER):
            dist: TraitDistribution = getattr(spec, field_name)
            min_bounds[s_idx, g_idx] = dist.min_val
            max_bounds[s_idx, g_idx] = dist.max_val

    return min_bounds, max_bounds


def sample_initial_genomes(
    species: AttributesConfig,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample initial individual genome vectors using proper per-trait distributions.

    Uses Beta sampling for [0, 1] ratios, clamped Normal for [-1, 1] gregariousness,
    and strictly positive Log-Normal sampling for physical/time/count traits.

    Args:
        species (AttributesConfig): Species profile containing genome priors and bounds.
        count (int): Number of individual genomes to sample.
        rng (np.random.Generator): NumPy random generator instance.

    Returns:
        np.ndarray: Float32 genome matrix of shape (count, NUM_GENES).
    """
    genomes = np.empty((count, NUM_GENES), dtype=np.float32)
    if count == 0:
        return genomes

    spec = species.genome
    for g_idx, field_name in enumerate(_GENE_FIELD_ORDER):
        trait: TraitDistribution = getattr(spec, field_name)
        gene_enum = GenomeIndex(g_idx)

        if gene_enum in _UNIT_INTERVAL_GENES:
            col = sample_beta_clamped(
                rng, trait.mean, trait.std, trait.min_val, trait.max_val, count
            )
        elif gene_enum in _BIPOLAR_GENES or trait.mean <= 0.0:
            col = sample_normal_clamped(
                rng, trait.mean, trait.std, trait.min_val, trait.max_val, count
            )
        else:
            col = sample_lognormal_clamped(
                rng, trait.mean, trait.std, trait.min_val, trait.max_val, count
            )
        genomes[:, g_idx] = col

    # Guarantee maturity_age stays strictly below lifespan for every sampled individual.
    max_mat = np.maximum(1.0, genomes[:, GenomeIndex.LIFESPAN] - 1.0)
    genomes[:, GenomeIndex.MATURITY_AGE] = np.minimum(
        genomes[:, GenomeIndex.MATURITY_AGE], max_mat
    )
    return genomes


def crossover_and_mutate(
    mother_genome: np.ndarray,
    father_genome: np.ndarray,
    min_bounds: np.ndarray,
    max_bounds: np.ndarray,
    genetics_cfg: GeneticsConfig,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    """
    Produce offspring genomes via blended sexual crossover and bounded Gaussian mutation.

    Args:
        mother_genome (np.ndarray): Float32 maternal genome vector of shape (NUM_GENES,).
        father_genome (np.ndarray): Float32 paternal genome vector of shape (NUM_GENES,).
        min_bounds (np.ndarray): Per-gene inclusive lower clamp vector (NUM_GENES,).
        max_bounds (np.ndarray): Per-gene inclusive upper clamp vector (NUM_GENES,).
        genetics_cfg (GeneticsConfig): Crossover and mutation rate configuration.
        rng (np.random.Generator): NumPy random generator instance.
        count (int): Number of offspring genomes to generate.

    Returns:
        np.ndarray: Float32 offspring genome matrix of shape (count, NUM_GENES).
    """
    if count <= 0:
        return np.empty((0, NUM_GENES), dtype=np.float32)

    if not genetics_cfg.enabled:
        cloned: np.ndarray = np.broadcast_to(
            mother_genome, (count, NUM_GENES)
        ).astype(np.float32, copy=True)
        return cloned

    if genetics_cfg.crossover_alpha_std > 0.0:
        alpha = np.clip(
            rng.normal(0.5, genetics_cfg.crossover_alpha_std, size=(count, NUM_GENES)),
            0.0,
            1.0,
        ).astype(np.float32)
    else:
        alpha = np.full((count, NUM_GENES), 0.5, dtype=np.float32)

    children = (alpha * mother_genome + (1.0 - alpha) * father_genome).astype(np.float32)

    if genetics_cfg.mutation_rate > 0.0 and genetics_cfg.mutation_sigma_ratio > 0.0:
        spans = np.maximum(max_bounds - min_bounds, 1e-4)
        sigmas = spans * np.float32(genetics_cfg.mutation_sigma_ratio)
        mutate_mask = rng.random((count, NUM_GENES)) < genetics_cfg.mutation_rate
        noise = rng.normal(0.0, 1.0, size=(count, NUM_GENES)).astype(np.float32) * sigmas
        children = np.where(mutate_mask, children + noise, children).astype(np.float32)

    np.clip(children, min_bounds, max_bounds, out=children)
    max_mat = np.maximum(1.0, children[:, GenomeIndex.LIFESPAN] - 1.0)
    children[:, GenomeIndex.MATURITY_AGE] = np.minimum(
        children[:, GenomeIndex.MATURITY_AGE], max_mat
    )
    result: np.ndarray = children
    return result


def compute_capacities(
    body_mass: np.ndarray,
    metabolism: MetabolismConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute physical max_energy (EU) and max_hydration (HU) reserves from body_mass.

    Args:
        body_mass (np.ndarray): Float32 array of individual body_mass values.
        metabolism (MetabolismConfig): Biophysical capacity scaling coefficients.

    Returns:
        tuple[np.ndarray, np.ndarray]: (max_energy, max_hydration) float32 arrays.
    """
    max_energy = (body_mass * np.float32(metabolism.energy_per_mass)).astype(np.float32)
    max_hydration = (
        body_mass * np.float32(metabolism.hydration_per_mass)
    ).astype(np.float32)
    return max_energy, max_hydration


def compute_basal_costs(
    body_mass: np.ndarray,
    vision_range: np.ndarray,
    metabolism: MetabolismConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-turn resting energy and hydration burn with Kleiber & vision trade-offs.

    Enforces biophysical trade-offs so larger mass and longer vision_range incur real
    metabolic overhead every turn.

    Args:
        body_mass (np.ndarray): Float32 array of individual body_mass values.
        vision_range (np.ndarray): Float32 array of individual vision radii.
        metabolism (MetabolismConfig): Biophysical trade-off scaling parameters.

    Returns:
        tuple[np.ndarray, np.ndarray]: (basal_energy, basal_hydration) float32 arrays.
    """
    kleiber = np.power(np.maximum(body_mass, 1e-4), 0.75).astype(np.float32)
    basal_energy = (
        np.float32(metabolism.basal_energy_coeff) * kleiber
        + np.float32(metabolism.vision_energy_coeff) * vision_range
    ).astype(np.float32)
    basal_hydration = (
        np.float32(metabolism.hydration_drain_coeff) * kleiber
    ).astype(np.float32)
    return basal_energy, basal_hydration


def ensure_capacity(pop: PopulationSoA, required: int) -> None:
    """
    Grow PopulationSoA backing buffers geometrically when required slots exceed capacity.

    Args:
        pop (PopulationSoA): Mutable population SoA container to resize in place.
        required (int): Minimum required total slot capacity.

    Returns:
        None.
    """
    if required <= pop.capacity:
        return

    new_cap = pop.capacity
    while new_cap < required:
        new_cap *= 2

    def _grow_1d(arr: np.ndarray, fill: float | int | bool = 0) -> np.ndarray:
        grown = np.full(new_cap, fill, dtype=arr.dtype)
        grown[: pop.count] = arr[: pop.count]
        return grown

    pop.pos_x = _grow_1d(pop.pos_x, 0.0)
    pop.pos_y = _grow_1d(pop.pos_y, 0.0)
    pop.heading = _grow_1d(pop.heading, 0.0)
    pop.species_id = _grow_1d(pop.species_id, 0)
    pop.sex = _grow_1d(pop.sex, 0)
    pop.alive = _grow_1d(pop.alive, False)
    pop.age = _grow_1d(pop.age, 0)
    pop.cooldown = _grow_1d(pop.cooldown, 0)
    pop.energy = _grow_1d(pop.energy, 0.0)
    pop.max_energy = _grow_1d(pop.max_energy, 1.0)
    pop.hydration = _grow_1d(pop.hydration, 0.0)
    pop.max_hydration = _grow_1d(pop.max_hydration, 1.0)
    pop.health = _grow_1d(pop.health, 1.0)
    pop.experience = _grow_1d(pop.experience, 0.0)

    new_genome = np.zeros((new_cap, NUM_GENES), dtype=np.float32)
    new_genome[: pop.count] = pop.genome[: pop.count]
    pop.genome = new_genome
    pop.capacity = new_cap


def spawn_initial_population(
    config: FoodChainConfig,
    world: WorldFields,
    rng: np.random.Generator,
) -> PopulationSoA:
    """
    Spawn initial SoA population across passable cells for all configured species.

    Supports both absolute count and map-scale density_per_10k_cells entries.

    Args:
        config (FoodChainConfig): Validated top-level simulation configuration.
        world (WorldFields): Precomputed terrain fields defining per-species passability.
        rng (np.random.Generator): NumPy random generator instance.

    Returns:
        PopulationSoA: Populated contiguous SoA buffer ready for simulation.
    """
    spawn_counts: list[int] = []
    passable_coords: list[tuple[np.ndarray, np.ndarray]] = []

    for s_idx, entry in enumerate(config.populations):
        py, px = np.nonzero(world.speed_mult[s_idx] > 0.0)
        num_passable = len(px)
        if num_passable == 0:
            raise ValueError(
                f"Terrain grid has no passable cells for species '{entry.name}'."
            )
        passable_coords.append((px, py))

        if entry.count is not None:
            cnt = entry.count
        else:
            density = entry.density_per_10k_cells or 0.0
            cnt = round(num_passable * density / 10_000.0)
        spawn_counts.append(cnt)

    total = sum(spawn_counts)
    pop = PopulationSoA.allocate(capacity=max(64, total * 2))
    metabolism = config.simulation.metabolism

    cursor = 0
    for s_idx, (entry, cnt) in enumerate(
        zip(config.populations, spawn_counts, strict=True)
    ):
        if cnt <= 0:
            continue

        sp = entry.attributes
        px, py = passable_coords[s_idx]
        chosen = rng.integers(0, len(px), size=cnt)
        end = cursor + cnt

        genomes = sample_initial_genomes(sp, cnt, rng)
        max_e, max_h = compute_capacities(genomes[:, GenomeIndex.BODY_MASS], metabolism)

        pop.pos_x[cursor:end] = px[chosen].astype(np.float32) + rng.random(
            cnt, dtype=np.float32
        ) * np.float32(0.99)
        pop.pos_y[cursor:end] = py[chosen].astype(np.float32) + rng.random(
            cnt, dtype=np.float32
        ) * np.float32(0.99)
        pop.heading[cursor:end] = rng.uniform(0.0, 2.0 * math.pi, size=cnt).astype(
            np.float32
        )
        pop.species_id[cursor:end] = np.int16(s_idx)
        pop.sex[cursor:end] = rng.integers(
            int(Sex.MALE), int(Sex.FEMALE) + 1, size=cnt, dtype=np.uint8
        )
        pop.alive[cursor:end] = True
        # Start adults across a gentle initial age spread so reproduction begins naturally.
        init_mat = genomes[:, GenomeIndex.MATURITY_AGE]
        pop.age[cursor:end] = (
            rng.uniform(0.0, 1.0, size=cnt) * init_mat * 1.2
        ).astype(np.int32)
        pop.cooldown[cursor:end] = 0
        pop.max_energy[cursor:end] = max_e
        pop.energy[cursor:end] = max_e * np.float32(sp.initial_energy_ratio)
        pop.max_hydration[cursor:end] = max_h
        pop.hydration[cursor:end] = max_h * np.float32(sp.initial_hydration_ratio)
        pop.health[cursor:end] = np.float32(1.0)
        pop.experience[cursor:end] = np.float32(0.0)
        pop.genome[cursor:end] = genomes
        cursor = end

    pop.count = cursor
    logger.info(
        "Spawned %d animals across %d species (buffer capacity=%d).",
        pop.count,
        len(config.populations),
        pop.capacity,
    )
    return pop
