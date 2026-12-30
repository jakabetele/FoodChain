"""Multi-turn ecosystem simulation orchestrator and spatial interaction engine."""

import math
import random
import time
from collections import defaultdict

import numpy as np

from foodchain_v01.operation.biology import (
    age_and_breed,
    attempt_hunt,
    graze_cell,
    is_animal_alive,
    move_animal,
    spawn_population,
)
from foodchain_v01.operation.map_builder import (
    build_terrain_grid,
    compute_alpha_grid,
    regenerate_terrain,
)
from foodchain_v01.schema.animal import AnimalState, AttributesConfig
from foodchain_v01.schema.simulation import (
    FoodChainConfig,
    RunMode,
    SimulationResult,
    StepSnapshot,
    StopReason,
)
from foodchain_v01.schema.terrain import TerrainGrid
from foodchain_v01.utils.custom_logging import get_logger
from foodchain_v01.utils.rng import create_rng

logger = get_logger()


def build_spatial_index(
    animals: list[AnimalState],
    bucket_size: int,
) -> dict[tuple[int, int], list[AnimalState]]:
    """
    Partition living animals into coarse spatial grid buckets for fast range queries.

    Args:
        animals (list[AnimalState]): Current population of animals.
        bucket_size (int): Edge length of each square spatial bucket in grid cells.

    Returns:
        dict[tuple[int, int], list[AnimalState]]: Mapping from bucket coordinates to animals.
    """
    buckets: dict[tuple[int, int], list[AnimalState]] = defaultdict(list)
    effective_size = max(1, bucket_size)
    for animal in animals:
        if is_animal_alive(animal):
            key = (animal.x // effective_size, animal.y // effective_size)
            buckets[key].append(animal)
    return buckets


def _resolve_pair_interaction(
    animal_a: AnimalState,
    animal_b: AnimalState,
    species_map: dict[str, AttributesConfig],
    food_web_sets: dict[str, set[str]],
    rng: random.Random,
) -> None:
    """
    Trigger a hunt when either animal belongs to the other's configured prey set.

    Args:
        animal_a (AnimalState): First interacting animal.
        animal_b (AnimalState): Second interacting animal.
        species_map (dict[str, AttributesConfig]): Lookup of species configs by name.
        food_web_sets (dict[str, set[str]]): Precomputed predator-to-prey sets.
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        None.
    """
    if animal_a is animal_b or not animal_a.alive or not animal_b.alive:
        return

    if animal_b.attributes in food_web_sets[animal_a.attributes]:
        attempt_hunt(
            animal_a,
            animal_b,
            species_map[animal_a.attributes],
            species_map[animal_b.attributes],
            rng,
        )
    elif animal_a.attributes in food_web_sets[animal_b.attributes]:
        attempt_hunt(
            animal_b,
            animal_a,
            species_map[animal_b.attributes],
            species_map[animal_a.attributes],
            rng,
        )


def resolve_predation(
    animals: list[AnimalState],
    species_map: dict[str, AttributesConfig],
    food_web_sets: dict[str, set[str]],
    rng: random.Random,
) -> None:
    """
    Resolve nearest-first predator-prey interactions within each animal's feed range.

    Args:
        animals (list[AnimalState]): Shuffled living animal population for the turn.
        species_map (dict[str, AttributesConfig]): Lookup of species configs by name.
        food_web_sets (dict[str, set[str]]): Precomputed predator-to-prey sets.
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        None.
    """
    max_range = max((spec.feed_range for spec in species_map.values()), default=1.0)
    bucket_size = max(1, math.ceil(max_range))
    spatial_index = build_spatial_index(animals, bucket_size)

    for animal in animals:
        if not is_animal_alive(animal):
            continue

        feed_range = species_map[animal.attributes].feed_range
        if feed_range <= 0.0:
            continue

        range_sq = feed_range * feed_range
        bx = animal.x // bucket_size
        by = animal.y // bucket_size

        nearby: list[tuple[float, AnimalState]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                candidates = spatial_index.get((bx + dx, by + dy))
                if not candidates:
                    continue
                for other in candidates:
                    if other is animal or not other.alive:
                        continue
                    dist_sq = float((other.x - animal.x) ** 2 + (other.y - animal.y) ** 2)
                    if dist_sq <= range_sq:
                        nearby.append((dist_sq, other))

        nearby.sort(key=lambda item: item[0])
        for _, other in nearby:
            if not animal.alive:
                break
            _resolve_pair_interaction(animal, other, species_map, food_web_sets, rng)


def capture_snapshot(
    step: int,
    animals: list[AnimalState],
    grid: TerrainGrid,
    configured_species: list[str],
) -> StepSnapshot:
    """
    Record a compact, memory-efficient snapshot of animals and terrain at a turn.

    Args:
        step (int): Zero-indexed simulation step number.
        animals (list[AnimalState]): Current living animals to snapshot.
        grid (TerrainGrid): Current terrain grid state.
        configured_species (list[str]): Ordered list of all configured species names.

    Returns:
        StepSnapshot: Snapshot containing coordinates, counts, and terrain opacity.
    """
    alive_animals = [animal for animal in animals if animal.alive]
    counts = dict.fromkeys(configured_species, 0)
    for animal in alive_animals:
        counts[animal.attributes] = counts.get(animal.attributes, 0) + 1

    return StepSnapshot(
        step=step,
        animal_species=[animal.attributes for animal in alive_animals],
        animal_colors=[animal.color for animal in alive_animals],
        animal_x=np.array([animal.x for animal in alive_animals], dtype=np.int32),
        animal_y=np.array([animal.y for animal in alive_animals], dtype=np.int32),
        species_counts=counts,
        alpha_grid=compute_alpha_grid(grid),
        total_nutrition=float(np.sum(grid.nutrition_grid, dtype=np.float64)),
    )


def execute_step(
    animals: list[AnimalState],
    grid: TerrainGrid,
    species_map: dict[str, AttributesConfig],
    food_web_sets: dict[str, set[str]],
    rng: random.Random,
    max_move_attempts: int,
) -> list[AnimalState]:
    """
    Execute a single complete ecosystem simulation turn in deterministic order.

    Phases: movement, predator-prey hunting, ground grazing, terrain regeneration,
    and aging/reproduction.

    Args:
        animals (list[AnimalState]): Animals alive at the start of the turn.
        grid (TerrainGrid): Mutable simulation terrain grid.
        species_map (dict[str, AttributesConfig]): Lookup of species configs by name.
        food_web_sets (dict[str, set[str]]): Precomputed predator-to-prey sets.
        rng (random.Random): Pseudo-random number generator instance.
        max_move_attempts (int): Maximum directional attempts per move.

    Returns:
        list[AnimalState]: Surviving animals plus newborns entering the next turn.
    """
    rng.shuffle(animals)

    for animal in animals:
        move_animal(
            animal,
            species_map[animal.attributes],
            grid,
            rng,
            max_attempts=max_move_attempts,
        )

    resolve_predation(animals, species_map, food_web_sets, rng)

    for animal in animals:
        graze_cell(animal, grid, food_web_sets[animal.attributes])

    regenerate_terrain(grid)

    next_generation: list[AnimalState] = []
    for animal in animals:
        offspring = age_and_breed(animal, species_map[animal.attributes], rng)
        if is_animal_alive(animal):
            next_generation.append(animal)
        next_generation.extend(offspring)

    return next_generation


def run_simulation(
    config: FoodChainConfig,
    grid: TerrainGrid | None = None,
) -> tuple[SimulationResult, TerrainGrid]:
    """
    Run the full multi-turn food chain simulation according to validated config.

    Args:
        config (FoodChainConfig): Top-level validated simulation configuration.
        grid (TerrainGrid | None): Optional prebuilt terrain grid for injection/testing.

    Returns:
        tuple[SimulationResult, TerrainGrid]: Final simulation result and terrain grid.
    """
    terrain_grid = grid if grid is not None else build_terrain_grid(config.map)
    rng = create_rng(config.simulation.seed)

    species_map = {entry.name: entry.attributes for entry in config.populations}
    configured_species = [entry.name for entry in config.populations]
    species_colors = {
        entry.name: entry.attributes.color for entry in config.populations
    }
    food_web_sets = {
        predator: set(targets) for predator, targets in config.food_web.items()
    }

    animals = spawn_population(config.populations, terrain_grid, rng)
    snapshots = [capture_snapshot(0, animals, terrain_grid, configured_species)]

    stop_reason = StopReason.MAX_STEPS
    steps_executed = 0

    for step in range(1, config.simulation.max_steps + 1):
        turn_start = time.perf_counter()
        logger.info(
            "Turn %d / %d started | alive=%d",
            step,
            config.simulation.max_steps,
            len(animals),
        )

        animals = execute_step(
            animals=animals,
            grid=terrain_grid,
            species_map=species_map,
            food_web_sets=food_web_sets,
            rng=rng,
            max_move_attempts=config.simulation.max_move_attempts,
        )
        steps_executed = step
        snapshot = capture_snapshot(step, animals, terrain_grid, configured_species)
        snapshots.append(snapshot)

        living_species = sum(
            1 for count in snapshot.species_counts.values() if count > 0
        )
        elapsed = time.perf_counter() - turn_start
        logger.info(
            "Turn %d / %d finished in %.3fs | alive=%d | surviving_species=%d | counts=%s",
            step,
            config.simulation.max_steps,
            elapsed,
            len(animals),
            living_species,
            snapshot.species_counts,
        )

        if not animals:
            stop_reason = StopReason.GLOBAL_EXTINCTION
            logger.info("Global extinction reached at step %d.", step)
            break

        if (
            config.simulation.run_mode == RunMode.ENDLESS
            and living_species < config.simulation.min_species
        ):
            stop_reason = StopReason.MIN_SPECIES_REACHED
            logger.info(
                "Minimum species threshold (%d) breached at step %d (remaining=%d).",
                config.simulation.min_species,
                step,
                living_species,
            )
            break

    result = SimulationResult(
        snapshots=snapshots,
        species_colors=species_colors,
        steps_executed=steps_executed,
        stop_reason=stop_reason,
        final_species_counts=snapshots[-1].species_counts,
    )
    return result, terrain_grid
