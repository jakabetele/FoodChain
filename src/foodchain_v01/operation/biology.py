"""Pure biological behaviors for spawning, movement, hunting, grazing, and breeding."""

import math
import random

import numpy as np

from foodchain_v01.schema.animal import AnimalState, Gender, PopulationEntry, AttributesConfig
from foodchain_v01.schema.terrain import TerrainGrid
from foodchain_v01.utils.custom_logging import get_logger
from foodchain_v01.utils.rng import sample_gaussian

logger = get_logger()


def is_animal_alive(animal: AnimalState) -> bool:
    """
    Evaluate whether an animal is alive, marking starved animals dead.

    Args:
        animal (AnimalState): Runtime state of the animal to inspect.

    Returns:
        bool: True when the animal is alive with strictly positive energy.
    """
    if animal.energy <= 0.0:
        animal.alive = False
        return False
    return animal.alive


def spawn_animal(
    species: AttributesConfig,
    x: int,
    y: int,
    rng: random.Random,
) -> AnimalState:
    """
    Create a single newly spawned animal at the given grid coordinates.

    Args:
        species (AttributesConfig): Biological traits for the species.
        x (int): Horizontal spawn coordinate in [0, width).
        y (int): Vertical spawn coordinate in [0, height).
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        AnimalState: Initialized runtime state for the newborn animal.
    """
    raw_lifespan = sample_gaussian(
        rng,
        species.life_expectancy.mean,
        species.life_expectancy.std,
        min_value=1.0,
    )
    death_time = max(1, round(raw_lifespan))
    gender = rng.choice((Gender.MALE, Gender.FEMALE))

    return AnimalState(
        species=species.name,
        color=species.color,
        energy=species.initial_energy,
        age=0,
        death_time=death_time,
        gender=gender,
        x=x,
        y=y,
        alive=True,
    )


def spawn_population(
    populations: list[PopulationEntry],
    grid: TerrainGrid,
    rng: random.Random,
) -> list[AnimalState]:
    """
    Spawn initial animal populations uniformly across passable terrain cells.

    Args:
        populations (list[PopulationEntry]): Species definitions and initial counts.
        grid (TerrainGrid): Terrain grid whose mobility_grid defines passability.
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        list[AnimalState]: List of all spawned animals across configured species.
    """
    passable_y, passable_x = np.nonzero(grid.mobility_grid > 0.0)
    num_passable = len(passable_x)
    if num_passable == 0:
        raise ValueError("Terrain grid has no passable cells for spawning animals.")

    animals: list[AnimalState] = []
    for entry in populations:
        for _ in range(entry.count):
            cell_idx = rng.randrange(num_passable)
            x_coord = int(passable_x[cell_idx])
            y_coord = int(passable_y[cell_idx])
            animals.append(spawn_animal(entry.attributes, x_coord, y_coord, rng))

    logger.info(
        "Spawned %d animals across %d configured species.",
        len(animals),
        len(populations),
    )
    return animals


def _is_path_passable(
    grid: TerrainGrid,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> bool:
    """
    Check that the destination is in bounds and no tile along the path is impassable.

    Args:
        grid (TerrainGrid): Terrain grid defining bounds and mobility factors.
        x0 (int): Starting horizontal coordinate.
        y0 (int): Starting vertical coordinate.
        x1 (int): Candidate destination horizontal coordinate.
        y1 (int): Candidate destination vertical coordinate.

    Returns:
        bool: True when destination is inside bounds and path avoids rock obstacles.
    """
    if not (0 <= x1 < grid.width and 0 <= y1 < grid.height):
        return False

    steps = max(abs(x1 - x0), abs(y1 - y0))
    if steps == 0:
        return bool(grid.mobility_grid[y1, x1] > 0.0)

    for step_idx in range(1, steps + 1):
        ratio = step_idx / steps
        sample_x = round(x0 + (x1 - x0) * ratio)
        sample_y = round(y0 + (y1 - y0) * ratio)
        if grid.mobility_grid[sample_y, sample_x] <= 0.0:
            return False

    return True


def move_animal(
    animal: AnimalState,
    species: AttributesConfig,
    grid: TerrainGrid,
    rng: random.Random,
    max_attempts: int = 72,
) -> bool:
    """
    Move an animal one turn respecting energy budget, bounds, and terrain mobility.

    Args:
        animal (AnimalState): Mutable animal state to move.
        species (AttributesConfig): Species mobility and energy consumption parameters.
        grid (TerrainGrid): Terrain grid providing bounds and mobility multipliers.
        rng (random.Random): Pseudo-random number generator instance.
        max_attempts (int): Number of candidate angles tested per distance scale.

    Returns:
        bool: True if the animal moved to a new valid cell, False otherwise.
    """
    if not is_animal_alive(animal):
        return False

    raw_distance = sample_gaussian(
        rng,
        species.mobility.mean,
        species.mobility.std,
        min_value=0.0,
    )
    terrain_factor = float(grid.mobility_grid[animal.y, animal.x])
    effective_distance = raw_distance * terrain_factor
    max_affordable = animal.energy / species.unit_energy_consumption
    target_distance = round(min(effective_distance, max_affordable))

    if target_distance <= 0:
        return False

    angle_step = (2.0 * math.pi) / max_attempts
    distance = target_distance

    while distance >= 1:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        rotation_dir = rng.choice((-1, 1))

        for _ in range(max_attempts):
            cand_x = round(animal.x + distance * math.cos(angle))
            cand_y = round(animal.y + distance * math.sin(angle))

            if (cand_x != animal.x or cand_y != animal.y) and _is_path_passable(
                grid, animal.x, animal.y, cand_x, cand_y
            ):
                animal.x = cand_x
                animal.y = cand_y
                energy_cost = distance * species.unit_energy_consumption
                animal.energy = max(0.0, animal.energy - energy_cost)
                if animal.energy <= 0.0:
                    animal.alive = False
                return True

            angle += rotation_dir * angle_step

        distance //= 2

    return False


def attempt_hunt(
    predator: AnimalState,
    prey: AnimalState,
    predator_spec: AttributesConfig,
    prey_spec: AttributesConfig,
    rng: random.Random,
) -> bool:
    """
    Resolve a single predator-prey hunting encounter using hunger and combat stats.

    Args:
        predator (AnimalState): Hunting animal state.
        prey (AnimalState): Target prey animal state.
        predator_spec (AttributesConfig): Species traits of the predator.
        prey_spec (AttributesConfig): Species traits of the prey.
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        bool: True if a hunt combat occurred, False if skipped due to satiation or death.
    """
    if (
        predator is prey
        or not is_animal_alive(predator)
        or not is_animal_alive(prey)
    ):
        return False

    hunger_roll = rng.random()
    if hunger_roll > (1.0 - predator.energy):
        return False

    predator_power = sample_gaussian(
        rng,
        predator_spec.fight_stat.mean,
        predator_spec.fight_stat.std,
    )
    prey_power = sample_gaussian(
        rng,
        prey_spec.fight_stat.mean,
        prey_spec.fight_stat.std,
    )

    if predator_power > prey_power:
        updated_energy = predator.energy + prey_spec.nutrition_value - predator_spec.fight_cost
        predator.energy = min(1.0, max(0.0, updated_energy))
        prey.alive = False
    else:
        predator.energy = max(0.0, predator.energy - predator_spec.fight_cost)
        prey.energy = max(0.0, prey.energy - prey_spec.fight_cost)

    is_animal_alive(predator)
    is_animal_alive(prey)
    return True


def graze_cell(
    animal: AnimalState,
    grid: TerrainGrid,
    edible_terrains: set[str],
) -> float:
    """
    Feed an animal from its current terrain cell if the terrain is in its diet.

    Updates cell nutrition in place immediately so multiple herbivores sharing a tile
    never drive cell nutrition below zero.

    Args:
        animal (AnimalState): Grazing animal state.
        grid (TerrainGrid): Mutable terrain grid holding cell nutrition values.
        edible_terrains (set[str]): Terrain names the animal species can consume.

    Returns:
        float: Amount of nutrition consumed by the animal during this turn.
    """
    if not is_animal_alive(animal):
        return 0.0

    terrain_idx = int(grid.type_grid[animal.y, animal.x])
    terrain_name = grid.terrain_names[terrain_idx]
    if terrain_name not in edible_terrains:
        return 0.0

    available = float(grid.nutrition_grid[animal.y, animal.x])
    needed = max(0.0, 1.0 - animal.energy)
    consumed = min(available, needed)
    if consumed <= 0.0:
        return 0.0

    animal.energy = min(1.0, animal.energy + consumed)
    grid.nutrition_grid[animal.y, animal.x] = np.float32(max(0.0, available - consumed))
    return consumed


def age_and_breed(
    animal: AnimalState,
    species: AttributesConfig,
    rng: random.Random,
) -> list[AnimalState]:
    """
    Advance animal age by one turn, apply natural death, and resolve reproduction.

    Args:
        animal (AnimalState): Mutable animal state to age and potentially breed.
        species (AttributesConfig): Species maturity and fertility rules.
        rng (random.Random): Pseudo-random number generator instance.

    Returns:
        list[AnimalState]: Newly birthed offspring spawned at the mother's coordinates.
    """
    if not is_animal_alive(animal):
        return []

    animal.age += 1
    if animal.age >= animal.death_time:
        animal.alive = False
        return []

    if animal.gender != Gender.FEMALE:
        return []

    if not (species.maturity.min_age <= animal.age <= species.maturity.max_age):
        return []

    if animal.energy < species.min_energy_to_breed:
        return []

    if rng.random() > species.fertility.probability:
        return []

    raw_offspring = sample_gaussian(
        rng,
        species.fertility.offspring_mean,
        species.fertility.offspring_std,
        min_value=0.0,
    )
    desired_count = max(0, round(raw_offspring))
    max_affordable = int(animal.energy // species.breeding_cost_per_offspring)
    offspring_count = min(desired_count, max_affordable)

    if offspring_count <= 0:
        return []

    energy_cost = offspring_count * species.breeding_cost_per_offspring
    animal.energy = max(0.0, animal.energy - energy_cost)
    is_animal_alive(animal)

    return [
        spawn_animal(species, animal.x, animal.y, rng) for _ in range(offspring_count)
    ]
