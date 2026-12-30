"""Unit tests for foodchain.backend (CpuNumbaBackend and SpeciesTables)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from foodchain.backend.cpu_kernels import (
    _compute_observations_kernel,
    _propose_interactions_kernel,
    _step_movement_kernel,
)
from foodchain.backend.registry import build_species_tables, get_compute_backend
from foodchain.operation.config_loader import load_config
from foodchain.operation.genetics import spawn_initial_population
from foodchain.operation.world_builder import build_world_fields
from foodchain.schema.genetics import GenomeIndex
from foodchain.schema.population import (
    NUM_ACTIONS,
    NUM_OBSERVATIONS,
    ActionIndex,
    ObservationIndex,
    PopulationSoA,
    Sex,
)
from foodchain.schema.simulation import BackendType
from foodchain.schema.species import AttributesConfig, PopulationEntry
from foodchain.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec
from foodchain.utils.rng import create_rng


class TestCpuNumbaBackend:
    """Unit tests verifying race-free SoA kernels on the CPU Numba backend."""

    def test_spatial_hash_and_observations_detect_nearby_prey_and_predator(
        self, repo_root: Path
    ) -> None:
        """Observations should detect prey for lion and predator for adjacent rabbit."""
        # GIVEN a lion at (10, 10) and a rabbit at (15, 10) within vision_range
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(4)
        pop.count = 2
        pop.alive[:2] = True
        pop.species_id[0] = 0  # lion
        pop.species_id[1] = 1  # rabbit
        pop.pos_x[:2] = [10.0, 15.0]
        pop.pos_y[:2] = [10.0, 10.0]
        pop.energy[:2] = [80.0, 20.0]
        pop.max_energy[:2] = [160.0, 35.0]
        pop.hydration[:2] = [100.0, 30.0]
        pop.max_hydration[:2] = [192.0, 42.0]
        pop.genome[0, GenomeIndex.VISION_RANGE] = 20.0
        pop.genome[1, GenomeIndex.VISION_RANGE] = 20.0
        pop.genome[0, GenomeIndex.LIFESPAN] = 50.0
        pop.genome[1, GenomeIndex.LIFESPAN] = 30.0

        # WHEN building spatial hash and computing observations
        spatial = backend.build_spatial_hash(pop, world, bucket_size=16)
        obs = backend.compute_observations(pop, world, spatial, tables)

        # THEN lion sees prey east (+1, 0) and rabbit sees predator west (-1, 0)
        assert obs.shape == (2, NUM_OBSERVATIONS)
        assert obs[0, ObservationIndex.PREY_DIR_X] == pytest.approx(1.0, abs=1e-4)
        assert obs[1, ObservationIndex.PRED_DIR_X] == pytest.approx(-1.0, abs=1e-4)

    def test_movement_slides_around_rock_and_never_enters_impassable_cells(
        self,
        tmp_path: Path,
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
        repo_root: Path,
    ) -> None:
        """Continuous sub-stepped motion should stay in bounds and avoid rock walls."""
        # GIVEN a 10x10 PNG with a solid vertical rock wall at x=5
        pixels = np.full((10, 10, 3), fill_value=[0, 128, 0], dtype=np.uint8)
        pixels[:, 5] = [128, 128, 128]
        img_path = tmp_path / "wall.png"
        Image.fromarray(pixels).save(img_path)

        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        map_cfg = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=img_path,
            terrains=[TerrainCellSpec(**t) for t in sample_terrains_payload],
        )
        pops = [
            PopulationEntry(
                name="rabbit",
                count=1,
                attributes=AttributesConfig(**sample_herbivore_payload),
            )
        ]
        world = build_world_fields(map_cfg, pops)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(2)
        pop.count = 1
        pop.alive[0] = True
        pop.species_id[0] = 0
        pop.pos_x[0] = 3.5
        pop.pos_y[0] = 5.0
        pop.heading[0] = 0.0  # pointing directly east into the rock wall at x=5
        pop.energy[0] = 50.0
        pop.max_energy[0] = 50.0
        pop.hydration[0] = 50.0
        pop.max_hydration[0] = 50.0
        pop.genome[0, GenomeIndex.BODY_MASS] = 4.0
        pop.genome[0, GenomeIndex.BASE_SPEED] = 6.0
        pop.genome[0, GenomeIndex.LIFESPAN] = 40.0
        pop.genome[0, GenomeIndex.MATURITY_AGE] = 5.0

        actions = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
        actions[0, ActionIndex.SPEED_THROTTLE] = 1.0

        # WHEN stepping movement directly toward the rock wall
        backend.step_movement(
            pop, world, actions, cfg.simulation.metabolism, sub_step_size=0.5
        )

        # THEN animal remains strictly on passable terrain and cannot tunnel past x=5
        xi = int(pop.pos_x[0])
        yi = int(pop.pos_y[0])
        assert 0 <= xi < world.width and 0 <= yi < world.height
        assert world.speed_mult[0, yi, xi] > 0.0
        assert pop.pos_x[0] < 5.0

    def test_proportional_grazing_never_drives_biomass_negative(
        self, repo_root: Path
    ) -> None:
        """Multiple herbivores on one cell should split biomass proportionally."""
        # GIVEN 4 hungry rabbits standing on cell (5, 5) with only 2.0 biomass left
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        world.biomass[5, 5] = 2.0
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(4)
        pop.count = 4
        pop.alive[:4] = True
        pop.species_id[:4] = 1  # rabbit (grazing_rate=4.5)
        pop.pos_x[:4] = 5.2
        pop.pos_y[:4] = 5.2
        pop.energy[:4] = 5.0
        pop.max_energy[:4] = 35.0
        pop.hydration[:4] = 20.0
        pop.max_hydration[:4] = 42.0

        # WHEN resolving consumption
        backend.resolve_consumption(pop, world, tables)

        # THEN each rabbit receives exactly 0.5 EU and biomass hits 0.0 without going negative
        assert world.biomass[5, 5] == pytest.approx(0.0, abs=1e-5)
        assert np.allclose(pop.energy[:4], 5.5, atol=1e-4)
        assert world.grazing_heatmap[5, 5] == pytest.approx(2.0, abs=1e-4)

    def test_propose_resolve_predation_kills_prey_and_drops_carcass_overflow(
        self, repo_root: Path
    ) -> None:
        """A strong hungry lion adjacent to a weak rabbit should kill it and gain XP."""
        # GIVEN a very strong lion and weak rabbit at the same location
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(4)
        pop.count = 2
        pop.alive[:2] = True
        pop.species_id[0] = 0  # lion
        pop.species_id[1] = 1  # rabbit
        pop.pos_x[:2] = [10.0, 10.5]
        pop.pos_y[:2] = [10.0, 10.5]
        pop.age[:2] = [12, 6]
        pop.energy[:2] = [90.0, 20.0]  # hungry lion; large prey triggers carcass overflow
        pop.max_energy[:2] = [160.0, 35.0]
        pop.hydration[:2] = [180.0, 35.0]
        pop.max_hydration[:2] = [192.0, 42.0]
        pop.genome[0, GenomeIndex.BODY_MASS] = 20.0
        pop.genome[0, GenomeIndex.BASE_COMBAT] = 120.0
        pop.genome[0, GenomeIndex.LIFESPAN] = 50.0
        pop.genome[0, GenomeIndex.MATURITY_AGE] = 8.0
        pop.genome[1, GenomeIndex.BODY_MASS] = 15.0
        pop.genome[1, GenomeIndex.BASE_COMBAT] = 1.0
        pop.genome[1, GenomeIndex.LIFESPAN] = 30.0
        pop.genome[1, GenomeIndex.MATURITY_AGE] = 4.0

        spatial = backend.build_spatial_hash(pop, world, bucket_size=8)

        # WHEN resolving interactions
        stats = backend.resolve_interactions(
            pop,
            world,
            spatial,
            tables,
            cfg.simulation.combat,
            cfg.simulation.metabolism,
            create_rng(1),
        )

        # THEN rabbit dies, lion caps energy, gains experience, and leaves carcass overflow
        assert stats.kills == 1
        assert bool(pop.alive[1]) is False
        assert bool(pop.alive[0]) is True
        assert pop.experience[0] >= 1.0
        assert world.carcass[10, 10] > 0.0
        assert world.kill_heatmap[10, 10] == pytest.approx(1.0)

    def test_sexual_pair_reproduction_conserves_energy_and_creates_offspring(
        self, repo_root: Path
    ) -> None:
        """Adjacent mature female and male should produce mutated offspring and cool down."""
        # GIVEN a mature male and female rabbit on the same tile with 100% conception
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["populations"][1]["attributes"]["conception_probability"] = 1.0
        cfg = base.__class__.model_validate(payload)
        world = build_world_fields(cfg.map, cfg.populations)
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = spawn_initial_population(cfg, world, create_rng(42))
        # Isolate to 2 rabbits: 1 male + 1 female at (12, 12)
        pop.count = 2
        pop.alive[:2] = True
        pop.species_id[:2] = 1
        pop.sex[0] = int(Sex.FEMALE)
        pop.sex[1] = int(Sex.MALE)
        pop.pos_x[:2] = [12.0, 12.2]
        pop.pos_y[:2] = [12.0, 12.2]
        pop.age[:2] = [10, 10]
        pop.cooldown[:2] = [0, 0]
        pop.energy[:2] = pop.max_energy[:2] * 0.95
        pop.hydration[:2] = pop.max_hydration[:2] * 0.95
        pop.genome[:2, GenomeIndex.LITTER_SIZE] = 3.0
        mother_energy_before = float(pop.energy[0])

        spatial = backend.build_spatial_hash(pop, world, bucket_size=8)

        # WHEN resolving reproduction
        births = backend.resolve_reproduction(
            pop,
            world,
            spatial,
            tables,
            cfg.simulation.genetics,
            cfg.simulation.metabolism,
            create_rng(7),
        )

        # THEN offspring are appended, mother spends energy, and cooldown is set
        assert births >= 1
        assert pop.count == 2 + births
        assert float(pop.energy[0]) < mother_energy_before
        assert int(pop.cooldown[0]) >= 1

    def test_logistic_regrowth_aging_and_compaction(self, repo_root: Path) -> None:
        """Environment step should regrow grass logistically and compact dead slots."""
        # GIVEN depleted biomass, decaying carcass, and one starved animal among two
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        world.biomass[2, 2] = 4.0
        world.carcass[2, 2] = 10.0
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = spawn_initial_population(cfg, world, create_rng(42))
        pop.count = 2
        pop.energy[0] = 0.0  # will die of starvation
        pop.energy[1] = pop.max_energy[1]
        pop.hydration[1] = pop.max_hydration[1]
        pop.age[1] = 5

        # WHEN stepping environment and aging
        backend.step_environment_and_aging(
            pop, world, cfg.simulation.metabolism, create_rng(1)
        )

        # THEN dead animal is compacted away, survivor aged, biomass grew, carcass decayed
        assert pop.count == 1
        assert int(pop.age[0]) == 6
        assert world.biomass[2, 2] > 4.0
        assert world.carcass[2, 2] == pytest.approx(
            10.0 * (1.0 - cfg.simulation.metabolism.carcass_decay_rate)
        )

    def test_numba_kernels_match_python_reference_parity(
        self, repo_root: Path
    ) -> None:
        """Compiled Numba observation, motion, and proposal kernels should match Python."""
        # GIVEN a small spawned population and prebuilt spatial hash
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)
        pop = spawn_initial_population(cfg, world, create_rng(42))
        spatial = backend.build_spatial_hash(pop, world, bucket_size=12)

        # WHEN comparing JIT vs pure-Python observation and proposal kernels
        obs_jit = _compute_observations_kernel(
            pop.count, pop.pos_x, pop.pos_y, pop.species_id, pop.sex, pop.alive,
            pop.age, pop.cooldown, pop.energy, pop.max_energy, pop.hydration,
            pop.max_hydration, pop.health, pop.genome, world.biomass,
            world.max_biomass, world.cover, world.water_dir_x, world.water_dir_y,
            world.obs_grad_x, world.obs_grad_y, spatial.sorted_indices,
            spatial.cell_start, spatial.cell_end, spatial.bucket_size,
            spatial.grid_w, spatial.grid_h, tables.interaction_kind,
            tables.social_radius, tables.min_breed_energy_ratio,
            tables.min_breed_hydration_ratio,
        )
        obs_py = _compute_observations_kernel.py_func(
            pop.count, pop.pos_x, pop.pos_y, pop.species_id, pop.sex, pop.alive,
            pop.age, pop.cooldown, pop.energy, pop.max_energy, pop.hydration,
            pop.max_hydration, pop.health, pop.genome, world.biomass,
            world.max_biomass, world.cover, world.water_dir_x, world.water_dir_y,
            world.obs_grad_x, world.obs_grad_y, spatial.sorted_indices,
            spatial.cell_start, spatial.cell_end, spatial.bucket_size,
            spatial.grid_w, spatial.grid_h, tables.interaction_kind,
            tables.social_radius, tables.min_breed_energy_ratio,
            tables.min_breed_hydration_ratio,
        )
        prop_jit = _propose_interactions_kernel(
            pop.count, pop.pos_x, pop.pos_y, pop.species_id, pop.alive,
            spatial.sorted_indices, spatial.cell_start, spatial.cell_end,
            spatial.bucket_size, spatial.grid_w, spatial.grid_h,
            tables.interaction_kind, tables.attack_range,
        )
        prop_py = _propose_interactions_kernel.py_func(
            pop.count, pop.pos_x, pop.pos_y, pop.species_id, pop.alive,
            spatial.sorted_indices, spatial.cell_start, spatial.cell_end,
            spatial.bucket_size, spatial.grid_w, spatial.grid_h,
            tables.interaction_kind, tables.attack_range,
        )

        # Also exercise pure-Python movement kernel on a cloned copy
        actions = np.full((pop.count, NUM_ACTIONS), 0.5, dtype=np.float32)
        actions[:, ActionIndex.DELTA_HEADING] = 0.1
        pos_x_copy = pop.pos_x.copy()
        pos_y_copy = pop.pos_y.copy()
        heading_copy = pop.heading.copy()
        alive_copy = pop.alive.copy()
        energy_copy = pop.energy.copy()
        hyd_copy = pop.hydration.copy()
        _step_movement_kernel(
            pop.count, pop.pos_x, pop.pos_y, pop.heading, pop.species_id, pop.alive,
            pop.age, pop.energy, pop.max_energy, pop.hydration, pop.max_hydration,
            pop.genome, actions, world.speed_mult, world.energy_mult,
            world.obs_grad_x, world.obs_grad_y,
            cfg.simulation.metabolism.move_energy_coeff,
            cfg.simulation.metabolism.speed_drag_coeff,
            cfg.simulation.metabolism.hydration_drain_coeff,
            cfg.simulation.sub_step_size,
        )
        _step_movement_kernel.py_func(
            pop.count, pos_x_copy, pos_y_copy, heading_copy, pop.species_id, alive_copy,
            pop.age, energy_copy, pop.max_energy, hyd_copy, pop.max_hydration,
            pop.genome, actions, world.speed_mult, world.energy_mult,
            world.obs_grad_x, world.obs_grad_y,
            cfg.simulation.metabolism.move_energy_coeff,
            cfg.simulation.metabolism.speed_drag_coeff,
            cfg.simulation.metabolism.hydration_drain_coeff,
            cfg.simulation.sub_step_size,
        )

        # THEN JIT and pure-Python reference kernels match identically
        assert np.allclose(obs_jit, obs_py, atol=1e-5)
        assert np.array_equal(prop_jit[0], prop_py[0])
        assert np.allclose(pop.pos_x[: pop.count], pos_x_copy[: pop.count], atol=1e-4)
        assert np.allclose(pop.pos_y[: pop.count], pos_y_copy[: pop.count], atol=1e-4)

    def test_hawk_dove_competitor_contest_and_retreat(self, repo_root: Path) -> None:
        """Competitor rules should trigger retreat for mismatched pairs and clash if close."""
        # GIVEN the default 5-species config (lion <-> cheetah competition)
        cfg = load_config()
        world = build_world_fields(cfg.map, cfg.populations)
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(4)
        pop.count = 2
        pop.alive[:2] = True
        pop.species_id[0] = 0  # lion
        pop.species_id[1] = 1  # cheetah
        pop.pos_x[:2] = [250.0, 250.5]
        pop.pos_y[:2] = [250.0, 250.5]
        pop.age[:2] = [20, 20]
        pop.energy[:2] = [150.0, 100.0]
        pop.max_energy[:2] = [180.0, 110.0]
        pop.hydration[:2] = [180.0, 100.0]
        pop.max_hydration[:2] = [216.0, 132.0]
        pop.genome[0, GenomeIndex.BODY_MASS] = 18.0
        pop.genome[0, GenomeIndex.BASE_COMBAT] = 30.0
        pop.genome[0, GenomeIndex.LIFESPAN] = 60.0
        pop.genome[0, GenomeIndex.MATURITY_AGE] = 10.0
        pop.genome[1, GenomeIndex.BODY_MASS] = 18.0
        pop.genome[1, GenomeIndex.BASE_COMBAT] = 29.0  # closely matched -> clash!
        pop.genome[1, GenomeIndex.LIFESPAN] = 60.0
        pop.genome[1, GenomeIndex.MATURITY_AGE] = 10.0

        spatial = backend.build_spatial_hash(pop, world, bucket_size=16)

        # WHEN closely matched competitors interact
        clash_stats = backend.resolve_interactions(
            pop, world, spatial, tables, cfg.simulation.combat,
            cfg.simulation.metabolism, create_rng(1),
        )
        # AND when weaker competitor is severely outmatched
        pop.genome[1, GenomeIndex.BASE_COMBAT] = 5.0
        retreat_stats = backend.resolve_interactions(
            pop, world, spatial, tables, cfg.simulation.combat,
            cfg.simulation.metabolism, create_rng(2),
        )

        # THEN close pair records a contest while mismatched pair retreats cleanly
        assert clash_stats.contests == 1
        assert retreat_stats.contests == 0
        assert bool(pop.alive[1]) is True

    def test_carcass_scavenging_and_shore_drinking_restore_reserves(
        self, tmp_path: Path, sample_terrains_payload: list[dict[str, Any]], repo_root: Path
    ) -> None:
        """Carnivores on a carcass+shore tile should scavenge energy and drink hydration."""
        # GIVEN a 4x4 map with water at x=0 and grass shore at x=1 containing a carcass
        pixels = np.full((4, 4, 3), fill_value=[0, 128, 0], dtype=np.uint8)
        pixels[:, 0] = [0, 0, 255]
        img_path = tmp_path / "shore.png"
        Image.fromarray(pixels).save(img_path)

        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["map"] = {
            "source": "image",
            "image_path": img_path,
            "water_shore_radius": 1,
            "terrains": sample_terrains_payload,
        }
        cfg = base.__class__.model_validate(payload)
        world = build_world_fields(cfg.map, cfg.populations)
        world.carcass[2, 1] = 30.0
        tables = build_species_tables(cfg, world)
        backend = get_compute_backend(BackendType.CPU_NUMBA)

        pop = PopulationSoA.allocate(2)
        pop.count = 1
        pop.alive[0] = True
        pop.species_id[0] = 0  # lion carnivore
        pop.pos_x[0] = 1.2
        pop.pos_y[0] = 2.2
        pop.energy[0] = 50.0
        pop.max_energy[0] = 160.0
        pop.hydration[0] = 40.0
        pop.max_hydration[0] = 192.0

        # WHEN resolving consumption
        backend.resolve_consumption(pop, world, tables)

        # THEN lion consumes all 30 EU from carcass and replenishes hydration at the shore
        assert pop.energy[0] == pytest.approx(80.0, abs=1e-4)
        assert world.carcass[2, 1] == pytest.approx(0.0, abs=1e-5)
        assert pop.hydration[0] == pytest.approx(60.0, abs=1e-4)
