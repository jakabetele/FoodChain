"""Unit tests for foodchain.operation.biology."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from foodchain_v01.operation.biology import (
    age_and_breed,
    attempt_hunt,
    graze_cell,
    is_animal_alive,
    move_animal,
    spawn_animal,
    spawn_population,
)
from foodchain_v01.operation.map_builder import build_terrain_grid
from foodchain_v01.schema.animal import AnimalState, Gender, PopulationEntry, AttributesConfig
from foodchain_v01.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec
from foodchain_v01.utils.rng import create_rng


def _build_grid_from_pixels(
    tmp_path: Path,
    pixels: np.ndarray,
    sample_terrains_payload: list[dict[str, Any]],
) -> Any:
    """
    Create a TerrainGrid from a small synthetic RGB pixel matrix.

    Args:
        tmp_path (Path): Pytest temporary directory path.
        pixels (np.ndarray): RGB uint8 array of shape (height, width, 3).
        sample_terrains_payload (list[dict[str, Any]]): Terrain specifications.

    Returns:
        TerrainGrid: Constructed terrain grid matching the pixel matrix.
    """
    img_path = tmp_path / "synthetic_map.png"
    Image.fromarray(pixels).save(img_path)
    map_config = MapConfig(
        source=MapSourceType.IMAGE,
        image_path=img_path,
        terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
    )
    return build_terrain_grid(map_config)


class TestSpawningAndLiveness:
    """Unit tests for spawn_animal, spawn_population, and is_animal_alive."""

    def test_spawn_population_only_places_animals_on_passable_cells(
        self,
        tmp_path: Path,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Spawned animals should never be placed on impassable rock tiles."""
        # GIVEN a 3x3 map with only one grass cell and eight rock cells
        pixels = np.full((3, 3, 3), fill_value=[128, 128, 128], dtype=np.uint8)
        pixels[2, 1] = [0, 128, 0]  # bottom row (y=0 after flip), x=1
        grid = _build_grid_from_pixels(tmp_path, pixels, sample_terrains_payload)
        species = AttributesConfig(**sample_species_payload)
        rng = create_rng(seed=7)

        # WHEN spawning 10 animals onto the grid
        animals = spawn_population([PopulationEntry(count=10, species=species)], grid, rng)

        # THEN every animal spawns on the lone passable cell (x=1, y=0)
        assert len(animals) == 10
        assert all((a.x, a.y) == (1, 0) for a in animals)
        assert all(a.death_time >= 1 for a in animals)

    def test_spawn_population_all_impassable_raises(
        self,
        tmp_path: Path,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Spawning onto a map with zero passable cells should raise ValueError."""
        # GIVEN a 2x2 all-rock terrain grid
        pixels = np.full((2, 2, 3), fill_value=[128, 128, 128], dtype=np.uint8)
        grid = _build_grid_from_pixels(tmp_path, pixels, sample_terrains_payload)
        species = AttributesConfig(**sample_species_payload)

        # WHEN / THEN spawning raises ValueError
        with pytest.raises(ValueError, match="no passable cells"):
            spawn_population(
                [PopulationEntry(count=1, species=species)],
                grid,
                create_rng(seed=1),
            )

    def test_zero_energy_marks_animal_dead(self) -> None:
        """An animal with zero energy should be marked dead by is_animal_alive."""
        # GIVEN a living animal whose energy has dropped to 0.0
        animal = AnimalState(
            species="rabbit",
            color="gray",
            energy=0.0,
            death_time=10,
            gender=Gender.MALE,
            x=0,
            y=0,
            alive=True,
        )

        # WHEN checking liveness
        alive = is_animal_alive(animal)

        # THEN liveness is False and animal.alive is updated to False
        assert alive is False
        assert animal.alive is False


class TestMovement:
    """Unit tests for move_animal including bounds and terrain mobility rules."""

    def test_move_stays_strictly_within_grid_bounds(
        self,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Moving repeatedly on a small grid should never exceed [0, size)."""
        # GIVEN a 6x5 uniform grass grid and a fast-moving animal
        map_config = MapConfig(
            source=MapSourceType.UNIFORM,
            width=6,
            height=5,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )
        grid = build_terrain_grid(map_config)
        species = AttributesConfig(**sample_species_payload)
        rng = create_rng(seed=42)
        animal = spawn_animal(species, x=0, y=0, rng=rng)

        # WHEN moving 25 times with refreshed energy
        for _ in range(25):
            animal.energy = 1.0
            animal.alive = True
            move_animal(animal, species, grid, rng, max_attempts=36)

            # THEN coordinates always stay strictly inside [0, width) x [0, height)
            assert 0 <= animal.x < grid.width
            assert 0 <= animal.y < grid.height

    def test_water_mobility_factor_slows_movement_distance(
        self,
        tmp_path: Path,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """An animal starting in water (mobility=0.25) should move 1/4 as far."""
        # GIVEN a 30x30 all-water grid and a deterministic mobility=(8.0, 0.0) species
        pixels = np.full((30, 30, 3), fill_value=[0, 0, 255], dtype=np.uint8)
        grid = _build_grid_from_pixels(tmp_path, pixels, sample_terrains_payload)
        payload = dict(sample_species_payload)
        payload["mobility"] = {"mean": 8.0, "std": 0.0}
        payload["unit_energy_consumption"] = 0.01
        species = AttributesConfig(**payload)
        rng = create_rng(seed=3)
        animal = spawn_animal(species, x=15, y=15, rng=rng)
        animal.energy = 1.0

        # WHEN the animal moves one turn starting from water (8.0 * 0.25 = 2.0)
        moved = move_animal(animal, species, grid, rng, max_attempts=72)

        # THEN Euclidean step distance is ~2 and energy cost matches distance 2
        assert moved is True
        dist = ((animal.x - 15) ** 2 + (animal.y - 15) ** 2) ** 0.5
        assert dist <= 2.5
        assert animal.energy == pytest.approx(1.0 - 2 * 0.01)

    def test_boxed_in_by_rock_terminates_without_moving(
        self,
        tmp_path: Path,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """An animal completely surrounded by rock should stay put without hanging."""
        # GIVEN a 3x3 rock map with a single grass tile in the center (1, 1)
        pixels = np.full((3, 3, 3), fill_value=[128, 128, 128], dtype=np.uint8)
        pixels[1, 1] = [0, 128, 0]
        grid = _build_grid_from_pixels(tmp_path, pixels, sample_terrains_payload)
        species = AttributesConfig(**sample_species_payload)
        rng = create_rng(seed=5)
        animal = spawn_animal(species, x=1, y=1, rng=rng)
        initial_energy = animal.energy

        # WHEN attempting to move out of the rock enclosure
        moved = move_animal(animal, species, grid, rng, max_attempts=16)

        # THEN movement returns False, position is unchanged, and no energy is lost
        assert moved is False
        assert (animal.x, animal.y) == (1, 1)
        assert animal.energy == pytest.approx(initial_energy)


class TestHuntingAndGrazing:
    """Unit tests for attempt_hunt and graze_cell."""

    def test_strong_hungry_predator_kills_prey_and_gains_capped_energy(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
    ) -> None:
        """A victorious hungry predator should kill prey and cap energy at 1.0."""
        # GIVEN a hungry lion with deterministic high fight_stat and a weak rabbit
        pred_payload = dict(sample_predator_payload)
        pred_payload["fight_stat"] = {"mean": 50.0, "std": 0.0}
        pred_payload["fight_cost"] = 0.1
        prey_payload = dict(sample_species_payload)
        prey_payload["fight_stat"] = {"mean": 5.0, "std": 0.0}
        prey_payload["nutrition_value"] = 0.5

        pred_spec = AttributesConfig(**pred_payload)
        prey_spec = AttributesConfig(**prey_payload)
        rng = create_rng(seed=10)

        predator = spawn_animal(pred_spec, x=5, y=5, rng=rng)
        predator.energy = 0.2  # 80% hunt probability
        prey = spawn_animal(prey_spec, x=5, y=5, rng=rng)

        # WHEN predator hunts with a low random draw (seed=10 has first draw ~0.57 < 0.8)
        fought = attempt_hunt(predator, prey, pred_spec, prey_spec, create_rng(seed=10))

        # THEN fight occurs, prey dies, and predator gains (0.5 - 0.1) energy
        assert fought is True
        assert prey.alive is False
        assert predator.alive is True
        assert predator.energy == pytest.approx(0.6)

    def test_failed_hunt_penalizes_both_animals_without_killing_prey(
        self,
        sample_predator_payload: dict[str, Any],
        sample_species_payload: dict[str, Any],
    ) -> None:
        """When prey wins the fight, both animals pay fight_cost and stay alive."""
        # GIVEN a weak predator and a stronger prey with deterministic fight stats
        pred_payload = dict(sample_predator_payload)
        pred_payload["fight_stat"] = {"mean": 5.0, "std": 0.0}
        pred_payload["fight_cost"] = 0.1
        prey_payload = dict(sample_species_payload)
        prey_payload["fight_stat"] = {"mean": 30.0, "std": 0.0}
        prey_payload["fight_cost"] = 0.05

        pred_spec = AttributesConfig(**pred_payload)
        prey_spec = AttributesConfig(**prey_payload)
        predator = spawn_animal(pred_spec, x=1, y=1, rng=create_rng(seed=1))
        predator.energy = 0.3
        prey = spawn_animal(prey_spec, x=1, y=1, rng=create_rng(seed=2))
        prey.energy = 0.5

        # WHEN hunting occurs (random draw 0.134 < 0.7 for seed=1)
        fought = attempt_hunt(predator, prey, pred_spec, prey_spec, create_rng(seed=1))

        # THEN both survive and pay their respective fight costs
        assert fought is True
        assert predator.alive is True
        assert prey.alive is True
        assert predator.energy == pytest.approx(0.2)
        assert prey.energy == pytest.approx(0.45)

    def test_multiple_herbivores_on_same_cell_never_drive_nutrition_negative(
        self,
        sample_species_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Sequential grazing on one cell should deplete nutrition to 0 without negative."""
        # GIVEN a 3x3 grass grid (nutrition=0.15) and two hungry rabbits on (1, 1)
        map_config = MapConfig(
            source=MapSourceType.UNIFORM,
            width=3,
            height=3,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )
        grid = build_terrain_grid(map_config)
        species = AttributesConfig(**sample_species_payload)
        rng = create_rng(seed=1)

        r1 = spawn_animal(species, x=1, y=1, rng=rng)
        r2 = spawn_animal(species, x=1, y=1, rng=rng)
        r1.energy = 0.5
        r2.energy = 0.5

        # WHEN both rabbits graze sequentially on the same grass cell
        c1 = graze_cell(r1, grid, {"grass"})
        c2 = graze_cell(r2, grid, {"grass"})

        # THEN first consumes all 0.15, second consumes 0.0, and cell nutrition is 0.0
        assert c1 == pytest.approx(0.15)
        assert c2 == pytest.approx(0.0)
        assert grid.nutrition_grid[1, 1] == pytest.approx(0.0)
        assert r1.energy == pytest.approx(0.65)
        assert r2.energy == pytest.approx(0.5)


class TestAgingAndBreeding:
    """Unit tests for age_and_breed."""

    def test_mature_female_produces_independent_offspring_and_pays_energy(
        self, sample_species_payload: dict[str, Any]
    ) -> None:
        """An eligible female should birth offspring with independent coordinates."""
        # GIVEN a deterministic fertile female entering maturity window
        payload = dict(sample_species_payload)
        payload["maturity"] = {"mean": 3, "half_width": 1}
        payload["fertility"] = {
            "probability": 1.0,
            "offspring_mean": 3.0,
            "offspring_std": 0.0,
        }
        payload["breeding_cost_per_offspring"] = 0.1
        payload["min_energy_to_breed"] = 0.2
        species = AttributesConfig(**payload)

        mother = AnimalState(
            species="rabbit",
            color="gray",
            energy=0.5,
            age=2,
            death_time=20,
            gender=Gender.FEMALE,
            x=4,
            y=7,
            alive=True,
        )

        # WHEN aging one turn (age becomes 3, inside [2, 4])
        offspring = age_and_breed(mother, species, create_rng(seed=9))

        # THEN three offspring spawn at (4, 7), mother pays 0.3, and coords are decoupled
        assert len(offspring) == 3
        assert mother.age == 3
        assert mother.energy == pytest.approx(0.2)
        assert all((child.x, child.y) == (4, 7) for child in offspring)
        mother.x = 99
        assert all(child.x == 4 for child in offspring)

    def test_breeding_caps_offspring_by_available_energy(
        self, sample_species_payload: dict[str, Any]
    ) -> None:
        """Litter size should be capped by what the mother's energy can afford."""
        # GIVEN a female wanting 5 offspring at cost 0.1 each, but only 0.25 energy
        payload = dict(sample_species_payload)
        payload["maturity"] = {"mean": 3, "half_width": 1}
        payload["fertility"] = {
            "probability": 1.0,
            "offspring_mean": 5.0,
            "offspring_std": 0.0,
        }
        payload["breeding_cost_per_offspring"] = 0.1
        payload["min_energy_to_breed"] = 0.1
        species = AttributesConfig(**payload)

        mother = AnimalState(
            species="rabbit",
            color="gray",
            energy=0.25,
            age=2,
            death_time=20,
            gender=Gender.FEMALE,
            x=2,
            y=3,
            alive=True,
        )

        # WHEN aging and breeding
        offspring = age_and_breed(mother, species, create_rng(seed=9))

        # THEN only 2 affordable offspring are born and mother keeps 0.05 energy
        assert len(offspring) == 2
        assert mother.energy == pytest.approx(0.05)

    def test_reaching_death_time_kills_animal_without_breeding(
        self, sample_species_payload: dict[str, Any]
    ) -> None:
        """An animal reaching death_time should die and produce zero offspring."""
        # GIVEN a female one turn away from natural death_time
        payload = dict(sample_species_payload)
        payload["fertility"] = {
            "probability": 1.0,
            "offspring_mean": 2.0,
            "offspring_std": 0.0,
        }
        species = AttributesConfig(**payload)
        animal = AnimalState(
            species="rabbit",
            color="gray",
            energy=0.9,
            age=4,
            death_time=5,
            gender=Gender.FEMALE,
            x=1,
            y=1,
            alive=True,
        )

        # WHEN aging one turn
        offspring = age_and_breed(animal, species, create_rng(seed=1))

        # THEN animal dies and spawns no offspring
        assert animal.alive is False
        assert offspring == []
