"""FoodChain v2 SoA multi-turn simulation orchestrator with streaming hooks."""

import math
import time
from collections.abc import Callable

import numpy as np

from foodchain.backend.protocol import ComputeBackend
from foodchain.backend.registry import build_species_tables, get_compute_backend
from foodchain.operation.genetics import spawn_initial_population
from foodchain.operation.world_builder import build_world_fields
from foodchain.policy.protocol import PolicyBackend
from foodchain.policy.registry import get_policy_backend
from foodchain.schema.genetics import GenomeIndex
from foodchain.schema.population import PopulationSoA
from foodchain.schema.simulation import (
    EpochMetrics,
    FoodChainConfig,
    RunMode,
    SimulationResult,
    StopReason,
)
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger
from foodchain.utils.rng import create_rng

logger = get_logger()

FrameCallback = Callable[[int, PopulationSoA, WorldFields, EpochMetrics], None]

_TRACKED_TRAITS: tuple[tuple[str, GenomeIndex], ...] = (
    ("body_mass", GenomeIndex.BODY_MASS),
    ("base_speed", GenomeIndex.BASE_SPEED),
    ("vision_range", GenomeIndex.VISION_RANGE),
    ("gregariousness", GenomeIndex.GREGARIOUSNESS),
)


def compute_epoch_metrics(
    step: int,
    pop: PopulationSoA,
    world: WorldFields,
    species_names: list[str],
    kills: int,
    births: int,
    contests: int,
) -> EpochMetrics:
    """
    Summarize living species counts, biomass, events, and mean evolved traits.

    Args:
        step (int): Zero-indexed simulation epoch number.
        pop (PopulationSoA): Current compacted population SoA container.
        world (WorldFields): Current environment rasters.
        species_names (list[str]): Ordered list of configured species identifiers.
        kills (int): Predation kills recorded during this turn.
        births (int): Offspring born during this turn.
        contests (int): Competitor clashes recorded during this turn.

    Returns:
        EpochMetrics: Validated epoch metrics snapshot.
    """
    n = pop.count
    species_counts: dict[str, int] = dict.fromkeys(species_names, 0)
    mean_traits: dict[str, dict[str, float]] = {}

    if n > 0:
        alive_mask = pop.alive[:n]
        alive_species = pop.species_id[:n][alive_mask]
        alive_genome = pop.genome[:n][alive_mask]
        total_animals = len(alive_species)

        for s_idx, sp_name in enumerate(species_names):
            sp_mask = alive_species == s_idx
            cnt = int(sp_mask.sum())
            species_counts[sp_name] = cnt
            if cnt > 0:
                sp_genomes = alive_genome[sp_mask]
                mean_traits[sp_name] = {
                    trait_name: round(float(sp_genomes[:, int(gene_idx)].mean()), 4)
                    for trait_name, gene_idx in _TRACKED_TRAITS
                }
    else:
        total_animals = 0

    return EpochMetrics(
        step=step,
        species_counts=species_counts,
        total_animals=total_animals,
        total_biomass=float(np.sum(world.biomass, dtype=np.float64)),
        total_carcass=float(np.sum(world.carcass, dtype=np.float64)),
        kills=kills,
        births=births,
        contests=contests,
        mean_traits=mean_traits,
    )


def _append_replay_slice(
    replay_chunks: dict[str, list[np.ndarray]],
    step_offsets: list[int],
    pop: PopulationSoA,
) -> None:
    """
    Append compact living animal coordinates and species ids to replay buffers.

    Args:
        replay_chunks (dict[str, list[np.ndarray]]): Mutable chunk lists per array.
        step_offsets (list[int]): Prefix offset array indexing each recorded epoch.
        pop (PopulationSoA): Current population SoA container.

    Returns:
        None.
    """
    n = pop.count
    if n > 0:
        mask = pop.alive[:n]
        xs = pop.pos_x[:n][mask].copy()
        ys = pop.pos_y[:n][mask].copy()
        sps = pop.species_id[:n][mask].copy()
    else:
        xs = np.empty(0, dtype=np.float32)
        ys = np.empty(0, dtype=np.float32)
        sps = np.empty(0, dtype=np.int16)

    replay_chunks["pos_x"].append(xs)
    replay_chunks["pos_y"].append(ys)
    replay_chunks["species_id"].append(sps)
    step_offsets.append(step_offsets[-1] + len(xs))


def run_simulation(
    config: FoodChainConfig,
    *,
    world: WorldFields | None = None,
    backend: ComputeBackend | None = None,
    policy: PolicyBackend | None = None,
    on_render_epoch: FrameCallback | None = None,
) -> tuple[SimulationResult, WorldFields, dict[str, np.ndarray] | None]:
    """
    Execute the multi-turn FoodChain v2 simulation loop with pluggable backends.

    Streams frames via on_render_epoch without retaining full raster histories in RAM
    and logs both the start and end of every executed turn.

    Args:
        config (FoodChainConfig): Validated top-level FoodChain v2 configuration.
        world (WorldFields | None): Optional prebuilt WorldFields for injection.
        backend (ComputeBackend | None): Optional ComputeBackend override.
        policy (PolicyBackend | None): Optional PolicyBackend override.
        on_render_epoch (FrameCallback | None): Optional per-rendered-epoch callback.

    Returns:
        tuple[SimulationResult, WorldFields, dict[str, np.ndarray] | None]:
            Summary result, final world state, and optional compact replay arrays.
    """
    world_fields = (
        world if world is not None else build_world_fields(config.map, config.populations)
    )
    compute = (
        backend
        if backend is not None
        else get_compute_backend(config.simulation.backend)
    )
    agent_policy = (
        policy if policy is not None else get_policy_backend(config.simulation.policy)
    )
    tables = build_species_tables(config, world_fields)
    rng = create_rng(config.simulation.seed)

    species_names = [entry.species.name for entry in config.populations]
    species_colors = {
        entry.species.name: entry.species.color_rgb for entry in config.populations
    }

    pop = spawn_initial_population(config, world_fields, rng)

    max_vision = max(
        (entry.species.genome.vision_range.max_val for entry in config.populations),
        default=16.0,
    )
    sense_bucket = max(4, math.ceil(max_vision * 0.5))
    max_interact = max(
        (
            max(entry.species.attack_range, entry.species.mating_range)
            for entry in config.populations
        ),
        default=4.0,
    )
    interact_bucket = max(2, math.ceil(max_interact))

    metrics_history: list[EpochMetrics] = []
    m0 = compute_epoch_metrics(0, pop, world_fields, species_names, 0, 0, 0)
    metrics_history.append(m0)

    replay_chunks: dict[str, list[np.ndarray]] | None = None
    step_offsets: list[int] = [0]
    if config.render.export_replay:
        replay_chunks = {"pos_x": [], "pos_y": [], "species_id": []}
        _append_replay_slice(replay_chunks, step_offsets, pop)

    if on_render_epoch is not None:
        on_render_epoch(0, pop, world_fields, m0)

    stop_reason = StopReason.MAX_STEPS
    steps_executed = 0
    render_stride = config.render.render_stride
    max_steps = config.simulation.max_steps

    for step in range(1, max_steps + 1):
        turn_start = time.perf_counter()
        logger.info("Turn %d / %d started | alive=%d", step, max_steps, pop.count)

        # 1. Sense environment and nearby agents -> Policy decision -> Continuous motion.
        spatial_sense = compute.build_spatial_hash(pop, world_fields, sense_bucket)
        observations = compute.compute_observations(
            pop, world_fields, spatial_sense, tables
        )
        actions = agent_policy.decide(
            observations,
            pop.heading[: pop.count],
            pop.species_id[: pop.count],
            pop.genome[: pop.count],
            rng,
        )
        compute.step_movement(
            pop,
            world_fields,
            actions,
            config.simulation.metabolism,
            config.simulation.sub_step_size,
        )

        # 2. Post-movement interactions, consumption, reproduction, and ecology update.
        spatial_act = compute.build_spatial_hash(pop, world_fields, interact_bucket)
        inter_stats = compute.resolve_interactions(
            pop,
            world_fields,
            spatial_act,
            tables,
            config.simulation.combat,
            config.simulation.metabolism,
            rng,
        )
        compute.resolve_consumption(pop, world_fields, tables)
        births = compute.resolve_reproduction(
            pop,
            world_fields,
            spatial_act,
            tables,
            config.simulation.genetics,
            config.simulation.metabolism,
            rng,
        )
        compute.step_environment_and_aging(
            pop, world_fields, config.simulation.metabolism, rng
        )

        steps_executed = step
        epoch_metrics = compute_epoch_metrics(
            step,
            pop,
            world_fields,
            species_names,
            inter_stats.kills,
            births,
            inter_stats.contests,
        )
        metrics_history.append(epoch_metrics)

        if replay_chunks is not None:
            _append_replay_slice(replay_chunks, step_offsets, pop)

        living_species = sum(
            1 for cnt in epoch_metrics.species_counts.values() if cnt > 0
        )
        elapsed = time.perf_counter() - turn_start
        logger.info(
            "Turn %d / %d finished in %.3fs | alive=%d | kills=%d | births=%d | counts=%s",
            step,
            max_steps,
            elapsed,
            epoch_metrics.total_animals,
            inter_stats.kills,
            births,
            epoch_metrics.species_counts,
        )

        is_final = step == max_steps
        if epoch_metrics.total_animals == 0:
            stop_reason = StopReason.GLOBAL_EXTINCTION
            logger.info("Global extinction reached at turn %d.", step)
            is_final = True
        elif (
            config.simulation.run_mode == RunMode.ENDLESS
            and living_species < config.simulation.min_species
        ):
            stop_reason = StopReason.MIN_SPECIES_REACHED
            logger.info(
                "Minimum species threshold (%d) breached at turn %d (remaining=%d).",
                config.simulation.min_species,
                step,
                living_species,
            )
            is_final = True

        if on_render_epoch is not None and (step % render_stride == 0 or is_final):
            on_render_epoch(step, pop, world_fields, epoch_metrics)

        if is_final:
            break

    replay_archive: dict[str, np.ndarray] | None = None
    if replay_chunks is not None:
        replay_archive = {
            "pos_x": np.concatenate(replay_chunks["pos_x"]).astype(np.float32),
            "pos_y": np.concatenate(replay_chunks["pos_y"]).astype(np.float32),
            "species_id": np.concatenate(replay_chunks["species_id"]).astype(np.int16),
            "step_offsets": np.array(step_offsets, dtype=np.int32),
            "steps": np.array([m.step for m in metrics_history], dtype=np.int32),
        }

    result = SimulationResult(
        metrics=metrics_history,
        species_colors=species_colors,
        steps_executed=steps_executed,
        stop_reason=stop_reason,
        final_species_counts=metrics_history[-1].species_counts,
    )
    return result, world_fields, replay_archive
