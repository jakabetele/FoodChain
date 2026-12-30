"""Unit tests for foodchain.operation.genetics."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from foodchain.operation.config_loader import load_config
from foodchain.operation.genetics import (
    compute_basal_costs,
    compute_capacities,
    crossover_and_mutate,
    ensure_capacity,
    genome_bounds_arrays,
    sample_initial_genomes,
    spawn_initial_population,
)
from foodchain.operation.world_builder import build_world_fields
from foodchain.schema.genetics import (
    NUM_GENES,
    GeneticsConfig,
    GenomeIndex,
    MetabolismConfig,
)
from foodchain.schema.species import AttributesConfig
from foodchain.utils.rng import create_rng


class TestGeneticsAndSpawning:
    """Unit tests for genome sampling, crossover/mutation, metabolism, and spawning."""

    def test_sample_initial_genomes_respects_bounds_and_maturity_invariant(
        self, sample_herbivore_payload: dict[str, Any]
    ) -> None:
        """Sampled genomes should stay inside bounds with maturity_age < lifespan."""
        # GIVEN a valid AttributesConfig and seeded RNG
        species = AttributesConfig(**sample_herbivore_payload)
        rng = create_rng(42)

        # WHEN sampling 200 individual genomes
        genomes = sample_initial_genomes(species, count=200, rng=rng)

        # THEN shape is (200, NUM_GENES), positive traits > 0, maturity < lifespan
        assert genomes.shape == (200, NUM_GENES)
        assert genomes.dtype == np.float32
        assert np.all(genomes[:, GenomeIndex.BODY_MASS] >= 1.0)
        assert np.all(genomes[:, GenomeIndex.BODY_MASS] <= 10.0)
        assert np.all(
            genomes[:, GenomeIndex.MATURITY_AGE] < genomes[:, GenomeIndex.LIFESPAN]
        )

    def test_crossover_and_mutate_respects_bounds_and_mutation_toggle(
        self, repo_root: Path
    ) -> None:
        """Zero mutation should produce bounded parental blends; mutation adds variation."""
        # GIVEN parent genomes and species bounds from minimal config
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        min_bounds, max_bounds = genome_bounds_arrays(cfg.populations)
        mother = np.array(
            [10.0, 40.0, 6.0, 2.0, 4.0, 12.0, 0.2, 20.0, -0.5, 0.2, 0.4, 4.0],
            dtype=np.float32,
        )
        father = np.array(
            [20.0, 60.0, 10.0, 3.0, 8.0, 20.0, 0.8, 40.0, 0.5, 0.8, 0.8, 8.0],
            dtype=np.float32,
        )

        # WHEN crossing over with mutation disabled vs. enabled
        no_mut = GeneticsConfig(enabled=True, mutation_rate=0.0, crossover_alpha_std=0.0)
        with_mut = GeneticsConfig(enabled=True, mutation_rate=1.0, mutation_sigma_ratio=0.15)
        exact_mid = crossover_and_mutate(
            mother, father, min_bounds[0], max_bounds[0], no_mut, create_rng(1), count=4
        )
        mutated = crossover_and_mutate(
            mother, father, min_bounds[0], max_bounds[0], with_mut, create_rng(2), count=20
        )

        # THEN exact_mid equals the midpoint while mutated stays strictly inside bounds
        expected_mid = 0.5 * (mother + father)
        assert np.allclose(exact_mid[0], expected_mid)
        assert np.all(mutated >= min_bounds[0])
        assert np.all(mutated <= max_bounds[0])
        assert not np.allclose(mutated[0], expected_mid)

    def test_biophysical_metabolism_tradeoffs_scale_with_mass_and_vision(self) -> None:
        """Larger mass and wider vision should raise capacities and basal metabolic costs."""
        # GIVEN two animals: small low-vision vs. large high-vision
        metabolism = MetabolismConfig()
        mass = np.array([2.0, 20.0], dtype=np.float32)
        vision = np.array([10.0, 40.0], dtype=np.float32)

        # WHEN computing capacities and basal costs
        max_e, max_h = compute_capacities(mass, metabolism)
        basal_e, basal_h = compute_basal_costs(mass, vision, metabolism)

        # THEN larger animal has greater reserves AND strictly higher metabolic drain
        assert max_e[1] > max_e[0]
        assert max_h[1] > max_h[0]
        assert basal_e[1] > basal_e[0]
        assert basal_h[1] > basal_h[0]

    def test_spawn_initial_population_supports_count_and_density(
        self, repo_root: Path
    ) -> None:
        """spawn_initial_population should allocate valid SoA state on passable tiles."""
        # GIVEN the minimal config modified to use density_per_10k_cells for rabbits
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["populations"][1]["count"] = None
        payload["populations"][1]["density_per_10k_cells"] = 100.0  # 1920 cells -> ~19
        cfg = base.__class__.model_validate(payload)
        world = build_world_fields(cfg.map, cfg.populations)

        # WHEN spawning initial population
        pop = spawn_initial_population(cfg, world, create_rng(42))

        # THEN expected count spawns, all alive with positive energy/hydration in bounds
        assert pop.count == 6 + round(1920 * 100.0 / 10_000.0)
        assert pop.alive[: pop.count].all()
        assert float(pop.pos_x[: pop.count].min()) >= 0.0
        assert float(pop.pos_x[: pop.count].max()) < world.width
        assert float(pop.energy[: pop.count].min()) > 0.0
        assert float(pop.hydration[: pop.count].min()) > 0.0

    def test_spawn_on_impassable_map_raises(self, repo_root: Path) -> None:
        """Spawning when a species has zero passable tiles should fail fast."""
        # GIVEN a uniform rock map (speed_mult = 0 everywhere)
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["map"]["default_terrain"] = "rock"
        cfg = base.__class__.model_validate(payload)
        world = build_world_fields(cfg.map, cfg.populations)

        # WHEN / THEN spawning raises ValueError
        with pytest.raises(ValueError, match="no passable cells"):
            spawn_initial_population(cfg, world, create_rng(1))

    def test_ensure_capacity_doubles_buffers_and_preserves_data(
        self, repo_root: Path
    ) -> None:
        """ensure_capacity should grow SoA buffers without losing active animal values."""
        # GIVEN a small spawned PopulationSoA and a disabled-genetics clone check
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        pop = spawn_initial_population(cfg, world, create_rng(42))
        orig_x = pop.pos_x[: pop.count].copy()
        orig_cap = pop.capacity

        # WHEN growing capacity past current limit and testing disabled genetics
        ensure_capacity(pop, orig_cap + 10)
        min_b, max_b = genome_bounds_arrays(cfg.populations)
        cloned = crossover_and_mutate(
            pop.genome[0],
            pop.genome[1],
            min_b[0],
            max_b[0],
            GeneticsConfig(enabled=False),
            create_rng(1),
            count=2,
        )

        # THEN capacity doubled, existing coordinates stayed intact, and clone equals mother
        assert pop.capacity >= orig_cap * 2
        assert np.allclose(pop.pos_x[: pop.count], orig_x)
        assert np.allclose(cloned[0], pop.genome[0])
