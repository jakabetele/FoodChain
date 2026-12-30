"""CPU Numba + NumPy SoA compute backend with race-free parallel simulation kernels."""

import math

import numpy as np
from numba import njit, prange

from foodchain.backend.protocol import InteractionStats, SpatialHash, SpeciesTables
from foodchain.operation.genetics import (
    compute_basal_costs,
    compute_capacities,
    crossover_and_mutate,
    ensure_capacity,
)
from foodchain.schema.genetics import (
    GeneticsConfig,
    GenomeIndex,
    MetabolismConfig,
)
from foodchain.schema.population import (
    NUM_OBSERVATIONS,
    PopulationSoA,
    Sex,
)
from foodchain.schema.simulation import CombatConfig
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger
from foodchain.utils.rng import sample_poisson

logger = get_logger()

_INTERACTION_PREDATION: int = 1
_INTERACTION_COMPETITION: int = 2


@njit(cache=True)
def _age_performance_factor(age: float, maturity: float, lifespan: float) -> float:
    """
    Compute piecewise trapezoid performance multiplier across life stages.

    Args:
        age (float): Current individual age in turns.
        maturity (float): Maturity threshold age.
        lifespan (float): Expected natural lifespan.

    Returns:
        float: Performance multiplier in [0.3, 1.0].
    """
    if age < maturity:
        ratio = age / max(maturity, 1.0)
        return 0.35 + 0.65 * ratio
    senescence_start = 0.75 * lifespan
    if age <= senescence_start:
        return 1.0
    decline_span = max(0.5 * lifespan, 1.0)
    frac = min(1.0, (age - senescence_start) / decline_span)
    return max(0.45, 1.0 - 0.55 * frac)


@njit(parallel=True, cache=True)
def _compute_observations_kernel(
    n: int,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    species_id: np.ndarray,
    sex: np.ndarray,
    alive: np.ndarray,
    age: np.ndarray,
    cooldown: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    hydration: np.ndarray,
    max_hydration: np.ndarray,
    health: np.ndarray,
    genome: np.ndarray,
    biomass: np.ndarray,
    max_biomass: np.ndarray,
    cover: np.ndarray,
    water_dir_x: np.ndarray,
    water_dir_y: np.ndarray,
    obs_grad_x: np.ndarray,
    obs_grad_y: np.ndarray,
    sorted_indices: np.ndarray,
    cell_start: np.ndarray,
    cell_end: np.ndarray,
    bucket_size: int,
    grid_w: int,
    grid_h: int,
    interaction_kind: np.ndarray,
    social_radius: np.ndarray,
    min_breed_e: np.ndarray,
    min_breed_h: np.ndarray,
) -> np.ndarray:
    """
    Compute 19-feature normalized observation vectors in parallel via spatial hash.

    Args:
        n (int): Number of active animals in [0:n].
        pos_x (np.ndarray): Float32 x coordinates.
        pos_y (np.ndarray): Float32 y coordinates.
        species_id (np.ndarray): Int16 species indices.
        sex (np.ndarray): Uint8 sex flags.
        alive (np.ndarray): Bool liveness mask.
        age (np.ndarray): Int32 ages.
        cooldown (np.ndarray): Int32 breeding cooldowns.
        energy (np.ndarray): Float32 current energy.
        max_energy (np.ndarray): Float32 max energy capacities.
        hydration (np.ndarray): Float32 current hydration.
        max_hydration (np.ndarray): Float32 max hydration capacities.
        health (np.ndarray): Float32 health values.
        genome (np.ndarray): Float32 genome matrix (C, NUM_GENES).
        biomass (np.ndarray): Float32 biomass raster (H, W).
        max_biomass (np.ndarray): Float32 carrying capacity raster (H, W).
        cover (np.ndarray): Float32 terrain cover raster (H, W).
        water_dir_x (np.ndarray): Float32 geodesic water x flow (S, H, W).
        water_dir_y (np.ndarray): Float32 geodesic water y flow (S, H, W).
        obs_grad_x (np.ndarray): Float32 obstacle x normal (S, H, W).
        obs_grad_y (np.ndarray): Float32 obstacle y normal (S, H, W).
        sorted_indices (np.ndarray): Spatial hash animal indices.
        cell_start (np.ndarray): Spatial hash start offsets.
        cell_end (np.ndarray): Spatial hash end offsets.
        bucket_size (int): Spatial hash bucket size.
        grid_w (int): Number of horizontal buckets.
        grid_h (int): Number of vertical buckets.
        interaction_kind (np.ndarray): Int8 (S, S) interaction matrix.
        social_radius (np.ndarray): Float32 (S,) social radii.
        min_breed_e (np.ndarray): Float32 (S,) breeding energy thresholds.
        min_breed_h (np.ndarray): Float32 (S,) breeding hydration thresholds.

    Returns:
        np.ndarray: Float32 observation tensor of shape (n, NUM_OBSERVATIONS).
    """
    obs = np.zeros((n, 19), dtype=np.float32)
    map_h, map_w = biomass.shape

    for i in prange(n):
        if not alive[i]:
            continue

        sp = species_id[i]
        x = pos_x[i]
        y = pos_y[i]
        xi = min(max(int(x), 0), map_w - 1)
        yi = min(max(int(y), 0), map_h - 1)

        e_ratio = min(1.0, max(0.0, energy[i] / max(max_energy[i], 1e-6)))
        h_ratio = min(1.0, max(0.0, hydration[i] / max(max_hydration[i], 1e-6)))
        lifespan = max(genome[i, 1], 1.0)

        obs[i, 0] = e_ratio
        obs[i, 1] = h_ratio
        obs[i, 2] = health[i]
        obs[i, 3] = min(1.5, age[i] / lifespan)

        local_k = max_biomass[yi, xi]
        obs[i, 4] = biomass[yi, xi] / local_k if local_k > 1e-6 else 0.0

        # Local plant biomass gradient via clamped 1-cell central differences.
        xl = max(xi - 1, 0)
        xr = min(xi + 1, map_w - 1)
        yd = max(yi - 1, 0)
        yu = min(yi + 1, map_h - 1)
        bgx = biomass[yi, xr] - biomass[yi, xl]
        bgy = biomass[yu, xi] - biomass[yd, xi]
        bnorm = math.hypot(bgx, bgy)
        if bnorm > 1e-6:
            obs[i, 5] = bgx / bnorm
            obs[i, 6] = bgy / bnorm

        obs[i, 7] = water_dir_x[sp, yi, xi]
        obs[i, 8] = water_dir_y[sp, yi, xi]
        obs[i, 17] = obs_grad_x[sp, yi, xi]
        obs[i, 18] = obs_grad_y[sp, yi, xi]

        vision = genome[i, 5]
        soc_rad = social_radius[sp]
        scan_r = max(vision, soc_rad)
        b_rad = min(2, max(1, math.ceil(scan_r / max(bucket_size, 1))))

        bx = min(max(xi // bucket_size, 0), grid_w - 1)
        by = min(max(yi // bucket_size, 0), grid_h - 1)

        best_prey_d2 = 1e18
        prey_dx = 0.0
        prey_dy = 0.0

        best_pred_d2 = 1e18
        pred_dx = 0.0
        pred_dy = 0.0

        best_mate_d2 = 1e18
        mate_dx = 0.0
        mate_dy = 0.0

        soc_sum_x = 0.0
        soc_sum_y = 0.0
        soc_cnt = 0

        self_can_mate = (
            age[i] >= genome[i, 2]
            and cooldown[i] <= 0
            and e_ratio >= min_breed_e[sp]
            and h_ratio >= min_breed_h[sp]
        )
        soc_rad_sq = soc_rad * soc_rad

        for dy_b in range(-b_rad, b_rad + 1):
            ny_b = by + dy_b
            if ny_b < 0 or ny_b >= grid_h:
                continue
            for dx_b in range(-b_rad, b_rad + 1):
                nx_b = bx + dx_b
                if nx_b < 0 or nx_b >= grid_w:
                    continue

                b_id = ny_b * grid_w + nx_b
                start = cell_start[b_id]
                end = cell_end[b_id]

                for ptr in range(start, end):
                    j = sorted_indices[ptr]
                    if j == i or not alive[j]:
                        continue

                    dx = pos_x[j] - x
                    dy = pos_y[j] - y
                    d2 = dx * dx + dy * dy
                    if d2 <= 1e-8:
                        continue

                    sp_j = species_id[j]
                    xj = min(max(int(pos_x[j]), 0), map_w - 1)
                    yj = min(max(int(pos_y[j]), 0), map_h - 1)
                    vis_eff = vision * (1.0 - 0.45 * genome[j, 6]) * (
                        1.0 - 0.35 * cover[yj, xj]
                    )
                    vis_sq = vis_eff * vis_eff

                    # Predator-prey detection
                    if (
                        interaction_kind[sp, sp_j] == 1
                        and d2 <= vis_sq
                        and d2 < best_prey_d2
                    ):
                        best_prey_d2 = d2
                        prey_dx = dx
                        prey_dy = dy
                    elif (
                        interaction_kind[sp_j, sp] == 1
                        and d2 <= vis_sq
                        and d2 < best_pred_d2
                    ):
                        best_pred_d2 = d2
                        pred_dx = dx
                        pred_dy = dy

                    # Conspecific herding and mate search
                    if sp_j == sp:
                        if d2 <= soc_rad_sq:
                            soc_sum_x += dx
                            soc_sum_y += dy
                            soc_cnt += 1

                        if (
                            self_can_mate
                            and sex[j] != sex[i]
                            and d2 <= vis_sq
                            and age[j] >= genome[j, 2]
                            and cooldown[j] <= 0
                            and d2 < best_mate_d2
                        ):
                            best_mate_d2 = d2
                            mate_dx = dx
                            mate_dy = dy

        if best_prey_d2 < 1e17:
            inv_d = 1.0 / math.sqrt(best_prey_d2)
            obs[i, 9] = prey_dx * inv_d
            obs[i, 10] = prey_dy * inv_d
        if best_pred_d2 < 1e17:
            inv_d = 1.0 / math.sqrt(best_pred_d2)
            obs[i, 11] = pred_dx * inv_d
            obs[i, 12] = pred_dy * inv_d
        if best_mate_d2 < 1e17:
            inv_d = 1.0 / math.sqrt(best_mate_d2)
            obs[i, 13] = mate_dx * inv_d
            obs[i, 14] = mate_dy * inv_d
        if soc_cnt > 0:
            snorm = math.hypot(soc_sum_x, soc_sum_y)
            if snorm > 1e-6:
                obs[i, 15] = soc_sum_x / snorm
                obs[i, 16] = soc_sum_y / snorm

    return obs


@njit(parallel=True, cache=True)
def _step_movement_kernel(
    n: int,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    heading: np.ndarray,
    species_id: np.ndarray,
    alive: np.ndarray,
    age: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    hydration: np.ndarray,
    max_hydration: np.ndarray,
    genome: np.ndarray,
    actions: np.ndarray,
    speed_mult: np.ndarray,
    energy_mult: np.ndarray,
    obs_grad_x: np.ndarray,
    obs_grad_y: np.ndarray,
    move_energy_coeff: float,
    speed_drag_coeff: float,
    hydration_drain_coeff: float,
    sub_step_size: float,
) -> None:
    """
    Advance animals via continuous wall-sliding micro-steps and apply metabolic burn.

    Args:
        n (int): Number of active animals in [0:n].
        pos_x (np.ndarray): Mutable float32 x coordinates.
        pos_y (np.ndarray): Mutable float32 y coordinates.
        heading (np.ndarray): Mutable float32 heading angles.
        species_id (np.ndarray): Int16 species indices.
        alive (np.ndarray): Mutable bool liveness mask.
        age (np.ndarray): Int32 individual ages.
        energy (np.ndarray): Mutable float32 energy reserves.
        max_energy (np.ndarray): Float32 max energy capacities.
        hydration (np.ndarray): Mutable float32 hydration reserves.
        max_hydration (np.ndarray): Float32 max hydration capacities.
        genome (np.ndarray): Float32 genome matrix (C, NUM_GENES).
        actions (np.ndarray): Float32 action tensor (n, 3).
        speed_mult (np.ndarray): Precomputed (S, H, W) speed multipliers.
        energy_mult (np.ndarray): Precomputed (S, H, W) energy multipliers.
        obs_grad_x (np.ndarray): Precomputed (S, H, W) obstacle normal x.
        obs_grad_y (np.ndarray): Precomputed (S, H, W) obstacle normal y.
        move_energy_coeff (float): Base movement energy coefficient.
        speed_drag_coeff (float): Superlinear drag multiplier for speed.
        hydration_drain_coeff (float): Exertion thirst scaling coefficient.
        sub_step_size (float): Maximum distance per kinematic micro-step.

    Returns:
        None.
    """
    map_h = speed_mult.shape[1]
    map_w = speed_mult.shape[2]
    max_x = float(map_w) - 1e-3
    max_y = float(map_h) - 1e-3

    for i in prange(n):
        if not alive[i]:
            continue

        sp = species_id[i]
        theta = heading[i] + actions[i, 0]
        # Wrap angle cleanly into [0, 2*pi)
        two_pi = 2.0 * math.pi
        theta = theta % two_pi
        if theta < 0.0:
            theta += two_pi
        heading[i] = theta

        throttle = min(1.0, max(0.0, float(actions[i, 1])))
        if throttle <= 1e-5:
            continue

        x = float(pos_x[i])
        y = float(pos_y[i])
        xi = min(max(int(x), 0), map_w - 1)
        yi = min(max(int(y), 0), map_h - 1)

        local_sm = float(speed_mult[sp, yi, xi])
        if local_sm <= 0.0:
            continue

        e_ratio = min(1.0, max(0.0, float(energy[i]) / max(float(max_energy[i]), 1e-6)))
        h_ratio = min(
            1.0, max(0.0, float(hydration[i]) / max(float(max_hydration[i]), 1e-6))
        )
        vitality = 0.35 + 0.65 * math.sqrt(e_ratio * h_ratio)
        age_f = _age_performance_factor(
            float(age[i]), float(genome[i, 2]), float(genome[i, 1])
        )
        base_speed = float(genome[i, 4])
        desired_dist = base_speed * throttle * local_sm * vitality * age_f
        if desired_dist <= 1e-4:
            continue

        num_steps = max(1, math.ceil(desired_dist / max(sub_step_size, 0.25)))
        step_len = desired_dist / num_steps
        vx = math.cos(theta)
        vy = math.sin(theta)
        traveled = 0.0
        weighted_energy_effort = 0.0

        for _ in range(num_steps):
            cx = x + vx * step_len
            cy = y + vy * step_len
            in_bounds = 0.0 <= cx <= max_x and 0.0 <= cy <= max_y
            can_enter = False
            if in_bounds:
                cxi = min(max(int(cx), 0), map_w - 1)
                cyi = min(max(int(cy), 0), map_h - 1)
                can_enter = speed_mult[sp, cyi, cxi] > 0.0

            if can_enter:
                x = cx
                y = cy
                xi = min(max(int(x), 0), map_w - 1)
                yi = min(max(int(y), 0), map_h - 1)
                traveled += step_len
                weighted_energy_effort += step_len * float(energy_mult[sp, yi, xi])
            else:
                # Smooth wall-sliding along tangent of obstacle SDF normal.
                nx = float(obs_grad_x[sp, yi, xi])
                ny = float(obs_grad_y[sp, yi, xi])
                dot = vx * nx + vy * ny
                sx = vx - dot * nx
                sy = vy - dot * ny
                snorm = math.hypot(sx, sy)
                if snorm > 1e-5:
                    sx /= snorm
                    sy /= snorm
                else:
                    sx, sy = nx, ny

                tx = min(max(x + sx * step_len, 0.0), max_x)
                ty = min(max(y + sy * step_len, 0.0), max_y)
                txi = min(max(int(tx), 0), map_w - 1)
                tyi = min(max(int(ty), 0), map_h - 1)
                if speed_mult[sp, tyi, txi] > 0.0:
                    x = tx
                    y = ty
                    xi, yi = txi, tyi
                    vx, vy = sx, sy
                    heading[i] = math.atan2(vy, vx) % two_pi
                    traveled += step_len
                    weighted_energy_effort += step_len * float(energy_mult[sp, yi, xi])
                else:
                    break

        pos_x[i] = np.float32(x)
        pos_y[i] = np.float32(y)

        if traveled > 0.0:
            mass = float(genome[i, 0])
            drag = 1.0 + speed_drag_coeff * (base_speed * throttle)
            e_cost = move_energy_coeff * mass * drag * weighted_energy_effort
            h_cost = (
                0.35
                * hydration_drain_coeff
                * (max(mass, 1e-4) ** 0.75)
                * throttle
                * (traveled / max(base_speed, 1.0))
            )
            energy[i] = np.float32(max(0.0, float(energy[i]) - e_cost))
            hydration[i] = np.float32(max(0.0, float(hydration[i]) - h_cost))
            if energy[i] <= 0.0 or hydration[i] <= 0.0:
                alive[i] = False


@njit(parallel=True, cache=True)
def _propose_interactions_kernel(
    n: int,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    species_id: np.ndarray,
    alive: np.ndarray,
    sorted_indices: np.ndarray,
    cell_start: np.ndarray,
    cell_end: np.ndarray,
    bucket_size: int,
    grid_w: int,
    grid_h: int,
    interaction_kind: np.ndarray,
    attack_range: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase-1 parallel proposal: each actor picks its closest valid prey or competitor.

    Args:
        n (int): Number of active animals in [0:n].
        pos_x (np.ndarray): Float32 x coordinates.
        pos_y (np.ndarray): Float32 y coordinates.
        species_id (np.ndarray): Int16 species indices.
        alive (np.ndarray): Bool liveness mask.
        sorted_indices (np.ndarray): Spatial hash animal indices.
        cell_start (np.ndarray): Bucket start offsets.
        cell_end (np.ndarray): Bucket end offsets.
        bucket_size (int): Bucket edge length in cells.
        grid_w (int): Bucket count along x.
        grid_h (int): Bucket count along y.
        interaction_kind (np.ndarray): Int8 (S, S) interaction kind matrix.
        attack_range (np.ndarray): Float32 (S,) engagement radii.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (target_id, kind, dist_sq) arrays.
    """
    proposed_target = np.full(n, -1, dtype=np.int32)
    proposed_kind = np.zeros(n, dtype=np.int8)
    proposed_d2 = np.full(n, 1e18, dtype=np.float32)

    for i in prange(n):
        if not alive[i]:
            continue

        sp = species_id[i]
        atk_r = float(attack_range[sp])
        atk_sq = atk_r * atk_r
        bx = min(max(int(pos_x[i]) // bucket_size, 0), grid_w - 1)
        by = min(max(int(pos_y[i]) // bucket_size, 0), grid_h - 1)

        best_target = -1
        best_kind = np.int8(0)
        best_d2 = 1e18

        for dy_b in range(-1, 2):
            ny_b = by + dy_b
            if ny_b < 0 or ny_b >= grid_h:
                continue
            for dx_b in range(-1, 2):
                nx_b = bx + dx_b
                if nx_b < 0 or nx_b >= grid_w:
                    continue
                b_id = ny_b * grid_w + nx_b
                for ptr in range(cell_start[b_id], cell_end[b_id]):
                    j = sorted_indices[ptr]
                    if j == i or not alive[j]:
                        continue
                    kind = interaction_kind[sp, species_id[j]]
                    if kind == 0:
                        continue
                    # For symmetric competition, only lower index proposes to avoid double.
                    if kind == 2 and i > j:
                        continue
                    dx = float(pos_x[j] - pos_x[i])
                    dy = float(pos_y[j] - pos_y[i])
                    d2 = dx * dx + dy * dy
                    if d2 <= atk_sq and d2 < best_d2:
                        # Prefer predation over competition when equidistant.
                        best_d2 = d2
                        best_target = j
                        best_kind = kind

        proposed_target[i] = best_target
        proposed_kind[i] = best_kind
        proposed_d2[i] = np.float32(best_d2)

    return proposed_target, proposed_kind, proposed_d2


def _effective_power(
    idx: int,
    pop: PopulationSoA,
    world: WorldFields,
    combat: CombatConfig,
    ally_count: int,
) -> float:
    """
    Compute multiplicative effective combat power from biological state and context.

    Args:
        idx (int): Individual index in PopulationSoA.
        pop (PopulationSoA): Population tensor container.
        world (WorldFields): Terrain fields providing species mobility advantage.
        combat (CombatConfig): Combat scaling coefficients.
        ally_count (int): Number of nearby conspecific allies for cooperative species.

    Returns:
        float: Strictly positive effective combat power score.
    """
    sp = int(pop.species_id[idx])
    xi = min(max(int(pop.pos_x[idx]), 0), world.width - 1)
    yi = min(max(int(pop.pos_y[idx]), 0), world.height - 1)

    base = float(pop.genome[idx, GenomeIndex.BASE_COMBAT])
    mass = float(pop.genome[idx, GenomeIndex.BODY_MASS])
    age_f = _age_performance_factor(
        float(pop.age[idx]),
        float(pop.genome[idx, GenomeIndex.MATURITY_AGE]),
        float(pop.genome[idx, GenomeIndex.LIFESPAN]),
    )
    e_ratio = min(
        1.0, max(0.0, float(pop.energy[idx]) / max(float(pop.max_energy[idx]), 1e-6))
    )
    h_ratio = min(
        1.0,
        max(0.0, float(pop.hydration[idx]) / max(float(pop.max_hydration[idx]), 1e-6)),
    )
    vitality = 0.3 + 0.7 * math.sqrt(e_ratio * h_ratio)
    exp = float(pop.experience[idx])
    exp_f = 1.0 + combat.experience_max_bonus * (exp / (exp + combat.experience_half_sat))
    terrain_f = 0.5 + 0.5 * float(world.speed_mult[sp, yi, xi])
    greg = float(pop.genome[idx, GenomeIndex.GREGARIOUSNESS])
    group_f = (
        1.0 + combat.pack_bonus_coeff * math.log1p(ally_count)
        if greg > 0.0 and ally_count > 0
        else 1.0
    )
    mass_f = math.pow(max(mass, 0.5), 0.25)
    return max(1e-4, base * mass_f * age_f * vitality * exp_f * terrain_f * group_f)


def _count_nearby_allies(
    idx: int,
    pop: PopulationSoA,
    spatial: SpatialHash,
    radius: float,
) -> int:
    """
    Count living conspecific allies within support radius for pack/herd combat bonuses.

    Args:
        idx (int): Focal individual index.
        pop (PopulationSoA): Population tensor container.
        spatial (SpatialHash): Spatial hash index.
        radius (float): Support search radius in cells.

    Returns:
        int: Count of nearby living allies of the same species.
    """
    sp = int(pop.species_id[idx])
    r_sq = radius * radius
    bx = min(max(int(pop.pos_x[idx]) // spatial.bucket_size, 0), spatial.grid_w - 1)
    by = min(max(int(pop.pos_y[idx]) // spatial.bucket_size, 0), spatial.grid_h - 1)
    allies = 0

    for dy_b in (-1, 0, 1):
        ny_b = by + dy_b
        if ny_b < 0 or ny_b >= spatial.grid_h:
            continue
        for dx_b in (-1, 0, 1):
            nx_b = bx + dx_b
            if nx_b < 0 or nx_b >= spatial.grid_w:
                continue
            b_id = ny_b * spatial.grid_w + nx_b
            start = int(spatial.cell_start[b_id])
            end = int(spatial.cell_end[b_id])
            for ptr in range(start, end):
                j = int(spatial.sorted_indices[ptr])
                if j == idx or not pop.alive[j] or int(pop.species_id[j]) != sp:
                    continue
                dx = float(pop.pos_x[j] - pop.pos_x[idx])
                dy = float(pop.pos_y[j] - pop.pos_y[idx])
                if dx * dx + dy * dy <= r_sq:
                    allies += 1
    return allies


def _compact_population(pop: PopulationSoA) -> None:
    """
    Compact active living animals into a dense [0:new_count] contiguous prefix.

    Args:
        pop (PopulationSoA): Mutable population SoA container.

    Returns:
        None.
    """
    n = pop.count
    if n == 0:
        return

    alive_mask = pop.alive[:n]
    new_count = int(alive_mask.sum())
    if new_count == n:
        return

    keep_idx = np.nonzero(alive_mask)[0]
    pop.pos_x[:new_count] = pop.pos_x[keep_idx]
    pop.pos_y[:new_count] = pop.pos_y[keep_idx]
    pop.heading[:new_count] = pop.heading[keep_idx]
    pop.species_id[:new_count] = pop.species_id[keep_idx]
    pop.sex[:new_count] = pop.sex[keep_idx]
    pop.alive[:new_count] = True
    pop.alive[new_count:n] = False
    pop.age[:new_count] = pop.age[keep_idx]
    pop.cooldown[:new_count] = pop.cooldown[keep_idx]
    pop.energy[:new_count] = pop.energy[keep_idx]
    pop.max_energy[:new_count] = pop.max_energy[keep_idx]
    pop.hydration[:new_count] = pop.hydration[keep_idx]
    pop.max_hydration[:new_count] = pop.max_hydration[keep_idx]
    pop.health[:new_count] = pop.health[keep_idx]
    pop.experience[:new_count] = pop.experience[keep_idx]
    pop.genome[:new_count] = pop.genome[keep_idx]
    pop.count = new_count


class CpuNumbaBackend:
    """Portable multi-core CPU ComputeBackend powered by NumPy SoA and Numba."""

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
            world (WorldFields): World grid defining width and height.
            bucket_size (int): Bucket edge size in map cells.

        Returns:
            SpatialHash: Contiguous bucket index structure for O(1) 3x3 queries.
        """
        eff_bucket = max(1, int(bucket_size))
        grid_w = max(1, math.ceil(world.width / eff_bucket))
        grid_h = max(1, math.ceil(world.height / eff_bucket))
        num_buckets = grid_w * grid_h
        n = pop.count

        if n == 0:
            return SpatialHash(
                bucket_size=eff_bucket,
                grid_w=grid_w,
                grid_h=grid_h,
                sorted_indices=np.empty(0, dtype=np.int32),
                cell_start=np.zeros(num_buckets, dtype=np.int32),
                cell_end=np.zeros(num_buckets, dtype=np.int32),
            )

        bx = np.clip(pop.pos_x[:n].astype(np.int32) // eff_bucket, 0, grid_w - 1)
        by = np.clip(pop.pos_y[:n].astype(np.int32) // eff_bucket, 0, grid_h - 1)
        cell_ids = by * grid_w + bx

        sorted_indices = np.argsort(cell_ids, kind="stable").astype(np.int32)
        sorted_cells = cell_ids[sorted_indices]
        counts = np.bincount(sorted_cells, minlength=num_buckets).astype(np.int32)
        cell_end = np.cumsum(counts, dtype=np.int32)
        cell_start = cell_end - counts

        return SpatialHash(
            bucket_size=eff_bucket,
            grid_w=grid_w,
            grid_h=grid_h,
            sorted_indices=sorted_indices,
            cell_start=cell_start,
            cell_end=cell_end,
        )

    def compute_observations(
        self,
        pop: PopulationSoA,
        world: WorldFields,
        spatial: SpatialHash,
        tables: SpeciesTables,
    ) -> np.ndarray:
        """
        Compute normalized observation tensors for all active animals in parallel.

        Args:
            pop (PopulationSoA): Current population SoA state.
            world (WorldFields): Environment channels and precomputed navigation fields.
            spatial (SpatialHash): Spatial hash built for this turn.
            tables (SpeciesTables): Dense species interaction and range lookups.

        Returns:
            np.ndarray: Float32 observation matrix of shape (pop.count, NUM_OBSERVATIONS).
        """
        if pop.count == 0:
            return np.empty((0, NUM_OBSERVATIONS), dtype=np.float32)

        obs: np.ndarray = _compute_observations_kernel(
            pop.count,
            pop.pos_x,
            pop.pos_y,
            pop.species_id,
            pop.sex,
            pop.alive,
            pop.age,
            pop.cooldown,
            pop.energy,
            pop.max_energy,
            pop.hydration,
            pop.max_hydration,
            pop.health,
            pop.genome,
            world.biomass,
            world.max_biomass,
            world.cover,
            world.water_dir_x,
            world.water_dir_y,
            world.obs_grad_x,
            world.obs_grad_y,
            spatial.sorted_indices,
            spatial.cell_start,
            spatial.cell_end,
            spatial.bucket_size,
            spatial.grid_w,
            spatial.grid_h,
            tables.interaction_kind,
            tables.social_radius,
            tables.min_breed_energy_ratio,
            tables.min_breed_hydration_ratio,
        )
        return obs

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
        if pop.count == 0:
            return

        _step_movement_kernel(
            pop.count,
            pop.pos_x,
            pop.pos_y,
            pop.heading,
            pop.species_id,
            pop.alive,
            pop.age,
            pop.energy,
            pop.max_energy,
            pop.hydration,
            pop.max_hydration,
            pop.genome,
            actions,
            world.speed_mult,
            world.energy_mult,
            world.obs_grad_x,
            world.obs_grad_y,
            float(metabolism.move_energy_coeff),
            float(metabolism.speed_drag_coeff),
            float(metabolism.hydration_drain_coeff),
            float(sub_step_size),
        )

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
        Resolve two-phase propose-resolve predation and Hawk-Dove competitor contests.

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
        n = pop.count
        if n == 0:
            return InteractionStats()

        targets, kinds, dists_sq = _propose_interactions_kernel(
            n,
            pop.pos_x,
            pop.pos_y,
            pop.species_id,
            pop.alive,
            spatial.sorted_indices,
            spatial.cell_start,
            spatial.cell_end,
            spatial.bucket_size,
            spatial.grid_w,
            spatial.grid_h,
            tables.interaction_kind,
            tables.attack_range,
        )

        # Phase 2: resolve proposals so each target accepts at most one closest actor.
        proposers = np.nonzero(targets >= 0)[0]
        if len(proposers) == 0:
            return InteractionStats()

        best_actor_for_target: dict[int, tuple[float, int, int]] = {}
        for actor_idx in proposers.tolist():
            tgt = int(targets[actor_idx])
            d2 = float(dists_sq[actor_idx])
            kind = int(kinds[actor_idx])
            existing = best_actor_for_target.get(tgt)
            if existing is None or d2 < existing[0]:
                best_actor_for_target[tgt] = (d2, actor_idx, kind)

        kills = 0
        contests = 0
        for tgt, (_, actor, kind) in best_actor_for_target.items():
            if not pop.alive[actor] or not pop.alive[tgt]:
                continue

            sp_a = int(pop.species_id[actor])
            sp_b = int(pop.species_id[tgt])
            e_ratio_a = float(pop.energy[actor]) / max(float(pop.max_energy[actor]), 1e-6)

            if kind == _INTERACTION_PREDATION:
                # Satiated predators hunt less frequently, hungry predators almost always.
                hunt_prob = min(1.0, max(0.15, 1.15 - e_ratio_a))
                if rng.random() > hunt_prob:
                    continue

                allies_a = _count_nearby_allies(
                    actor, pop, spatial, float(tables.social_radius[sp_a]) * 0.5
                )
                allies_b = _count_nearby_allies(
                    tgt, pop, spatial, float(tables.social_radius[sp_b]) * 0.5
                )
                p_a = _effective_power(actor, pop, world, combat, allies_a)
                p_b = _effective_power(tgt, pop, world, combat, allies_b)
                logit = combat.logistic_steepness * (p_a - p_b) / (p_a + p_b)
                win_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                closeness = 1.0 - abs(win_prob - 0.5) * 2.0
                fight_cost_a = (
                    combat.base_fight_energy_fraction
                    * float(pop.max_energy[actor])
                    * (0.4 + 0.6 * closeness)
                )

                if rng.random() < win_prob:
                    pop.alive[tgt] = False
                    kills += 1
                    prey_mass = float(pop.genome[tgt, GenomeIndex.BODY_MASS])
                    eff = float(tables.interaction_eff[sp_a, sp_b])
                    yield_e = prey_mass * metabolism.nutrition_per_mass * eff
                    room = max(0.0, float(pop.max_energy[actor]) - float(pop.energy[actor]))
                    eaten = min(yield_e, room)
                    overflow = max(0.0, yield_e - eaten)

                    pop.energy[actor] = np.float32(
                        min(
                            float(pop.max_energy[actor]),
                            max(0.0, float(pop.energy[actor]) + eaten - fight_cost_a),
                        )
                    )
                    pop.experience[actor] += np.float32(1.0)
                    txi = min(max(int(pop.pos_x[tgt]), 0), world.width - 1)
                    tyi = min(max(int(pop.pos_y[tgt]), 0), world.height - 1)
                    world.carcass[tyi, txi] += np.float32(overflow)
                    world.kill_heatmap[tyi, txi] += np.float32(1.0)
                else:
                    fight_cost_b = (
                        combat.base_fight_energy_fraction
                        * float(pop.max_energy[tgt])
                        * (0.3 + 0.5 * closeness)
                    )
                    pop.energy[actor] = np.float32(
                        max(0.0, float(pop.energy[actor]) - fight_cost_a)
                    )
                    pop.energy[tgt] = np.float32(
                        max(0.0, float(pop.energy[tgt]) - fight_cost_b)
                    )
                    pop.experience[tgt] += np.float32(0.75)
                    if pop.energy[actor] <= 0.0:
                        pop.alive[actor] = False
                    if pop.energy[tgt] <= 0.0:
                        pop.alive[tgt] = False

            elif kind == _INTERACTION_COMPETITION:
                p_a = _effective_power(actor, pop, world, combat, 0)
                p_b = _effective_power(tgt, pop, world, combat, 0)
                ratio = min(p_a, p_b) / max(p_a, p_b)
                if ratio < combat.competitor_retreat_ratio:
                    # Hawk-Dove: weaker competitor retreats without lethal battle.
                    loser = actor if p_a < p_b else tgt
                    winner = tgt if loser == actor else actor
                    away_angle = math.atan2(
                        float(pop.pos_y[loser] - pop.pos_y[winner]),
                        float(pop.pos_x[loser] - pop.pos_x[winner]),
                    )
                    pop.heading[loser] = np.float32(away_angle % (2.0 * math.pi))
                    pop.energy[loser] = np.float32(
                        max(0.0, float(pop.energy[loser]) - 0.03 * pop.max_energy[loser])
                    )
                else:
                    contests += 1
                    cost_a = 0.08 * float(pop.max_energy[actor])
                    cost_b = 0.08 * float(pop.max_energy[tgt])
                    pop.energy[actor] = np.float32(max(0.0, float(pop.energy[actor]) - cost_a))
                    pop.energy[tgt] = np.float32(max(0.0, float(pop.energy[tgt]) - cost_b))
                    pop.experience[actor] += np.float32(0.5)
                    pop.experience[tgt] += np.float32(0.5)
                    if pop.energy[actor] <= 0.0:
                        pop.alive[actor] = False
                    if pop.energy[tgt] <= 0.0:
                        pop.alive[tgt] = False

        return InteractionStats(kills=kills, contests=contests)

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
        n = pop.count
        if n == 0:
            return

        alive_idx = np.nonzero(pop.alive[:n])[0]
        if len(alive_idx) == 0:
            return

        xi = np.clip(pop.pos_x[alive_idx].astype(np.int32), 0, world.width - 1)
        yi = np.clip(pop.pos_y[alive_idx].astype(np.int32), 0, world.height - 1)
        sp = pop.species_id[alive_idx]
        t_id = world.terrain_id[yi, xi]

        # 1. Two-pass proportional plant grazing (100% order-independent, never negative).
        can_graze = tables.edible_terrain_mask[sp, t_id]
        room = np.maximum(0.0, pop.max_energy[alive_idx] - pop.energy[alive_idx])
        graze_demand = np.where(
            can_graze,
            np.minimum(tables.grazing_rate[sp], room),
            np.float32(0.0),
        ).astype(np.float32)

        if float(graze_demand.sum()) > 0.0:
            cell_demand = np.zeros_like(world.biomass)
            np.add.at(cell_demand, (yi, xi), graze_demand)
            nonzero = cell_demand > 1e-6
            scale = np.zeros_like(world.biomass)
            scale[nonzero] = np.minimum(
                1.0, world.biomass[nonzero] / cell_demand[nonzero]
            )
            awarded = graze_demand * scale[yi, xi]
            pop.energy[alive_idx] = np.minimum(
                pop.max_energy[alive_idx], pop.energy[alive_idx] + awarded
            )
            taken = np.minimum(world.biomass, cell_demand)
            world.biomass = np.maximum(0.0, world.biomass - taken).astype(np.float32)
            world.grazing_heatmap += taken

        # 2. Two-pass proportional carcass scavenging for carnivores/omnivores.
        can_scavenge = tables.is_scavenger[sp] & (world.carcass[yi, xi] > 1e-5)
        if can_scavenge.any():
            room_scav = np.maximum(0.0, pop.max_energy[alive_idx] - pop.energy[alive_idx])
            scav_demand = np.where(can_scavenge, room_scav, np.float32(0.0)).astype(
                np.float32
            )
            cell_scav = np.zeros_like(world.carcass)
            np.add.at(cell_scav, (yi, xi), scav_demand)
            nz_scav = cell_scav > 1e-6
            scav_scale = np.zeros_like(world.carcass)
            scav_scale[nz_scav] = np.minimum(
                1.0, world.carcass[nz_scav] / cell_scav[nz_scav]
            )
            scav_awarded = scav_demand * scav_scale[yi, xi]
            pop.energy[alive_idx] = np.minimum(
                pop.max_energy[alive_idx], pop.energy[alive_idx] + scav_awarded
            )
            world.carcass = np.maximum(
                0.0, world.carcass - np.minimum(world.carcass, cell_scav)
            ).astype(np.float32)

        # 3. Shore drinking on precomputed drinkable_mask.
        on_shore = world.drinkable_mask[yi, xi]
        if on_shore.any():
            drink_idx = alive_idx[on_shore]
            drink_sp = pop.species_id[drink_idx]
            pop.hydration[drink_idx] = np.minimum(
                pop.max_hydration[drink_idx],
                pop.hydration[drink_idx] + tables.drinking_rate[drink_sp],
            )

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
        Resolve pair-encounter sexual mating with fitness selection and genetic births.

        Args:
            pop (PopulationSoA): Mutable population SoA state.
            world (WorldFields): World bounds for offspring placement.
            spatial (SpatialHash): Spatial hash index.
            tables (SpeciesTables): Mating range, thresholds, and genome bounds.
            genetics (GeneticsConfig): Crossover and mutation settings.
            metabolism (MetabolismConfig): Capacity scaling parameters.
            rng (np.random.Generator): NumPy random generator instance.

        Returns:
            int: Total number of newborn offspring appended to PopulationSoA.
        """
        n = pop.count
        if n == 0:
            return 0

        e_ratio = pop.energy[:n] / np.maximum(pop.max_energy[:n], 1e-6)
        h_ratio = pop.hydration[:n] / np.maximum(pop.max_hydration[:n], 1e-6)
        sp_all = pop.species_id[:n]
        eligible = (
            pop.alive[:n]
            & (pop.age[:n] >= pop.genome[:n, GenomeIndex.MATURITY_AGE])
            & (pop.cooldown[:n] <= 0)
            & (e_ratio >= tables.min_breed_energy_ratio[sp_all])
            & (h_ratio >= tables.min_breed_hydration_ratio[sp_all])
        )
        female_indices = np.nonzero(eligible & (pop.sex[:n] == int(Sex.FEMALE)))[0]
        if len(female_indices) == 0:
            return 0

        used_males: set[int] = set()
        newborn_rows: list[tuple[int, float, float, np.ndarray, float]] = []

        for f_idx in female_indices.tolist():
            sp = int(pop.species_id[f_idx])
            m_range = float(tables.mating_range[sp])
            m_sq = m_range * m_range
            bx = min(max(int(pop.pos_x[f_idx]) // spatial.bucket_size, 0), spatial.grid_w - 1)
            by = min(max(int(pop.pos_y[f_idx]) // spatial.bucket_size, 0), spatial.grid_h - 1)

            best_male = -1
            best_fitness = -1.0

            for dy_b in (-1, 0, 1):
                ny_b = by + dy_b
                if ny_b < 0 or ny_b >= spatial.grid_h:
                    continue
                for dx_b in (-1, 0, 1):
                    nx_b = bx + dx_b
                    if nx_b < 0 or nx_b >= spatial.grid_w:
                        continue
                    b_id = ny_b * spatial.grid_w + nx_b
                    for ptr in range(
                        int(spatial.cell_start[b_id]), int(spatial.cell_end[b_id])
                    ):
                        m_idx = int(spatial.sorted_indices[ptr])
                        if (
                            m_idx == f_idx
                            or m_idx in used_males
                            or not eligible[m_idx]
                            or int(pop.sex[m_idx]) != int(Sex.MALE)
                            or int(pop.species_id[m_idx]) != sp
                        ):
                            continue
                        dx = float(pop.pos_x[m_idx] - pop.pos_x[f_idx])
                        dy = float(pop.pos_y[m_idx] - pop.pos_y[f_idx])
                        if dx * dx + dy * dy <= m_sq:
                            fit = float(e_ratio[m_idx]) * float(
                                pop.genome[m_idx, GenomeIndex.BASE_COMBAT]
                            )
                            if fit > best_fitness:
                                best_fitness = fit
                                best_male = m_idx

            if best_male < 0:
                continue
            if rng.random() > float(tables.conception_prob[sp]):
                continue

            litter_lam = float(pop.genome[f_idx, GenomeIndex.LITTER_SIZE])
            desired = int(sample_poisson(rng, litter_lam, size=1)[0])
            if desired <= 0:
                continue

            # Energy conservation: mother transfers energy; keeps at least 25% reserve.
            invest_ratio = float(pop.genome[f_idx, GenomeIndex.PARENTAL_INVESTMENT])
            mother_reserve_floor = 0.25 * float(pop.max_energy[f_idx])
            available_for_birth = max(0.0, float(pop.energy[f_idx]) - mother_reserve_floor)
            child_genomes = crossover_and_mutate(
                pop.genome[f_idx],
                pop.genome[best_male],
                tables.min_genome_bounds[sp],
                tables.max_genome_bounds[sp],
                genetics,
                rng,
                count=desired,
            )
            child_max_e, _ = compute_capacities(
                child_genomes[:, GenomeIndex.BODY_MASS], metabolism
            )
            per_child_cost = child_max_e * np.float32(invest_ratio)
            affordable_count = 0
            spent = 0.0
            for c_i in range(desired):
                cost_i = float(per_child_cost[c_i])
                if spent + cost_i <= available_for_birth:
                    spent += cost_i
                    affordable_count += 1
                else:
                    break

            if affordable_count <= 0:
                continue

            pop.energy[f_idx] = np.float32(max(0.0, float(pop.energy[f_idx]) - spent))
            cd = max(1, round(float(pop.genome[f_idx, GenomeIndex.BREEDING_COOLDOWN])))
            pop.cooldown[f_idx] = np.int32(cd)
            pop.cooldown[best_male] = np.int32(max(1, cd // 2))
            used_males.add(best_male)

            for c_i in range(affordable_count):
                newborn_rows.append(
                    (
                        sp,
                        float(pop.pos_x[f_idx]),
                        float(pop.pos_y[f_idx]),
                        child_genomes[c_i],
                        float(per_child_cost[c_i]),
                    )
                )

        num_births = len(newborn_rows)
        if num_births == 0:
            return 0

        ensure_capacity(pop, pop.count + num_births)
        start = pop.count
        end = start + num_births

        new_genomes = np.stack([row[3] for row in newborn_rows], axis=0).astype(np.float32)
        new_max_e, new_max_h = compute_capacities(
            new_genomes[:, GenomeIndex.BODY_MASS], metabolism
        )

        pop.species_id[start:end] = np.array(
            [row[0] for row in newborn_rows], dtype=np.int16
        )
        pop.pos_x[start:end] = np.clip(
            np.array([row[1] for row in newborn_rows], dtype=np.float32),
            0.0,
            float(world.width) - 1e-3,
        )
        pop.pos_y[start:end] = np.clip(
            np.array([row[2] for row in newborn_rows], dtype=np.float32),
            0.0,
            float(world.height) - 1e-3,
        )
        pop.heading[start:end] = rng.uniform(0.0, 2.0 * math.pi, size=num_births).astype(
            np.float32
        )
        pop.sex[start:end] = rng.integers(
            int(Sex.MALE), int(Sex.FEMALE) + 1, size=num_births, dtype=np.uint8
        )
        pop.alive[start:end] = True
        pop.age[start:end] = 0
        pop.cooldown[start:end] = 0
        pop.max_energy[start:end] = new_max_e
        pop.energy[start:end] = np.minimum(
            new_max_e,
            np.array([row[4] for row in newborn_rows], dtype=np.float32),
        )
        pop.max_hydration[start:end] = new_max_h
        pop.hydration[start:end] = new_max_h * np.float32(0.85)
        pop.health[start:end] = np.float32(1.0)
        pop.experience[start:end] = np.float32(0.0)
        pop.genome[start:end] = new_genomes
        pop.count = end
        return num_births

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
            rng (np.random.Generator): NumPy random generator for senescence mortality.

        Returns:
            None.
        """
        # 1. Logistic plant regrowth with tiny seed-dispersal floor.
        has_cap = world.max_biomass > 1e-6
        if has_cap.any():
            b_cur = world.biomass[has_cap]
            k_cap = world.max_biomass[has_cap]
            r_rate = world.regen_rate[has_cap]
            s_floor = world.seed_regrowth[has_cap]
            delta = r_rate * b_cur * (1.0 - b_cur / k_cap) + s_floor
            world.biomass[has_cap] = np.clip(b_cur + delta, 0.0, k_cap).astype(np.float32)

        # 2. Carcass decay.
        if metabolism.carcass_decay_rate > 0.0:
            world.carcass *= np.float32(1.0 - metabolism.carcass_decay_rate)
            world.carcass[world.carcass < 1e-3] = np.float32(0.0)

        # 3. Basal metabolism, aging, and Weibull-like senescence mortality.
        n = pop.count
        if n == 0:
            return

        mass = pop.genome[:n, GenomeIndex.BODY_MASS]
        vision = pop.genome[:n, GenomeIndex.VISION_RANGE]
        lifespan = np.maximum(pop.genome[:n, GenomeIndex.LIFESPAN], 2.0)

        basal_e, basal_h = compute_basal_costs(mass, vision, metabolism)
        pop.energy[:n] = np.maximum(0.0, pop.energy[:n] - basal_e)
        pop.hydration[:n] = np.maximum(0.0, pop.hydration[:n] - basal_h)
        pop.age[:n] += 1
        pop.cooldown[:n] = np.maximum(0, pop.cooldown[:n] - 1)

        starved = (pop.energy[:n] <= 0.0) | (pop.hydration[:n] <= 0.0) | (
            pop.health[:n] <= 0.0
        )
        age_ratio = pop.age[:n].astype(np.float32) / lifespan
        senescent_hazard = np.where(
            age_ratio > 0.85,
            np.clip(np.square(age_ratio - 0.85) * 2.5, 0.0, 1.0),
            np.float32(0.0),
        )
        old_age_death = (age_ratio >= 1.5) | (rng.random(n) < senescent_hazard)
        pop.alive[:n] &= ~(starved | old_age_death)

        _compact_population(pop)
