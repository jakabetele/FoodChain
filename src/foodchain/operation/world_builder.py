"""Multi-channel raster world builder and precomputed mobility/navigation fields."""

from collections.abc import Callable

import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage

from foodchain.schema.species import PopulationEntry
from foodchain.schema.terrain import MapConfig, MapSourceType, WorldFields
from foodchain.utils.custom_logging import get_logger

logger = get_logger()


def _pack_rgb(rgb: tuple[int, int, int]) -> int:
    """
    Encode an 8-bit RGB triplet into a single 24-bit integer key.

    Args:
        rgb (tuple[int, int, int]): Red, green, and blue integers in [0, 255].

    Returns:
        int: Packed 24-bit color key.
    """
    return (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])


def _unpack_rgb(packed: int) -> tuple[int, int, int]:
    """
    Decode a 24-bit packed integer color key back into an RGB triplet.

    Args:
        packed (int): Packed 24-bit integer color value.

    Returns:
        tuple[int, int, int]: Unpacked (red, green, blue) tuple.
    """
    return ((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)


def _load_uniform_terrain_ids(map_config: MapConfig) -> np.ndarray:
    """
    Build a uniform int16 terrain index grid filled with default_terrain.

    Args:
        map_config (MapConfig): Validated uniform map configuration.

    Returns:
        np.ndarray: Int16 array of shape (height, width).
    """
    if map_config.width is None or map_config.height is None:
        raise ValueError("Uniform map construction requires positive width and height.")

    terrain_idx = next(
        idx
        for idx, spec in enumerate(map_config.terrains)
        if spec.name == map_config.default_terrain
    )
    return np.full(
        (map_config.height, map_config.width),
        fill_value=terrain_idx,
        dtype=np.int16,
    )


def _load_image_terrain_ids(map_config: MapConfig) -> np.ndarray:
    """
    Build an int16 terrain index grid from an RGB PNG image (flipped for y=0 bottom).

    Args:
        map_config (MapConfig): Validated image map configuration.

    Returns:
        np.ndarray: Int16 array of shape (height, width).
    """
    if map_config.image_path is None or not map_config.image_path.is_file():
        raise FileNotFoundError(
            f"Map image file not found: '{map_config.image_path}'."
        )

    with Image.open(map_config.image_path) as image:
        rgb_array = np.asarray(image.convert("RGB"), dtype=np.int32)

    flipped = np.flipud(rgb_array)
    packed = (flipped[:, :, 0] << 16) | (flipped[:, :, 1] << 8) | flipped[:, :, 2]

    color_to_idx = {
        _pack_rgb(spec.rgb): idx for idx, spec in enumerate(map_config.terrains)
    }
    unique_codes = np.unique(packed)
    unmapped = [
        _unpack_rgb(int(code))
        for code in unique_codes
        if int(code) not in color_to_idx
    ]
    if unmapped:
        formatted = ", ".join(str(rgb) for rgb in unmapped[:5])
        raise ValueError(
            f"Unmapped RGB color(s) found in '{map_config.image_path}': {formatted}."
        )

    terrain_id = np.empty(packed.shape, dtype=np.int16)
    for code, idx in color_to_idx.items():
        terrain_id[packed == code] = idx
    return terrain_id


_MAP_SOURCE_CATALOG: dict[MapSourceType, Callable[[MapConfig], np.ndarray]] = {
    MapSourceType.UNIFORM: _load_uniform_terrain_ids,
    MapSourceType.IMAGE: _load_image_terrain_ids,
}


@njit(cache=True)
def _bfs_geodesic_water_flow(
    passable: np.ndarray,
    drinkable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 8-connected geodesic distance and unit steering flow toward drinkable cells.

    Args:
        passable (np.ndarray): Bool mask of shape (H, W) marking traversable cells.
        drinkable (np.ndarray): Bool mask of shape (H, W) marking water-shore targets.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (dist, dir_x, dir_y) float32 grids.
    """
    height, width = passable.shape
    inf_val = np.float32(1e9)
    dist = np.full((height, width), inf_val, dtype=np.float32)
    dir_x = np.zeros((height, width), dtype=np.float32)
    dir_y = np.zeros((height, width), dtype=np.float32)

    queue_x = np.empty(height * width, dtype=np.int32)
    queue_y = np.empty(height * width, dtype=np.int32)
    head = 0
    tail = 0

    for y in range(height):
        for x in range(width):
            if passable[y, x] and drinkable[y, x]:
                dist[y, x] = 0.0
                queue_x[tail] = x
                queue_y[tail] = y
                tail += 1

    if tail == 0:
        dist[:, :] = np.float32(np.inf)
        return dist, dir_x, dir_y

    offsets_x = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    offsets_y = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    step_costs = np.array(
        [1.4142135, 1.0, 1.4142135, 1.0, 1.0, 1.4142135, 1.0, 1.4142135],
        dtype=np.float32,
    )

    while head < tail:
        cx = queue_x[head]
        cy = queue_y[head]
        head += 1
        base_d = dist[cy, cx]

        for k in range(8):
            nx = cx + offsets_x[k]
            ny = cy + offsets_y[k]
            if 0 <= nx < width and 0 <= ny < height and passable[ny, nx]:
                cand = base_d + step_costs[k]
                if dist[ny, nx] >= inf_val:
                    dist[ny, nx] = cand
                    queue_x[tail] = nx
                    queue_y[tail] = ny
                    tail += 1

    for y in range(height):
        for x in range(width):
            if not passable[y, x] or dist[y, x] >= inf_val:
                dist[y, x] = np.float32(np.inf)
                continue
            if dist[y, x] == 0.0:
                continue

            best_d = dist[y, x]
            best_dx = np.float32(0.0)
            best_dy = np.float32(0.0)
            for k in range(8):
                nx = x + offsets_x[k]
                ny = y + offsets_y[k]
                if 0 <= nx < width and 0 <= ny < height and dist[ny, nx] < best_d:
                    best_d = dist[ny, nx]
                    best_dx = np.float32(offsets_x[k])
                    best_dy = np.float32(offsets_y[k])

            norm = np.float32(np.hypot(best_dx, best_dy))
            if norm > 0.0:
                dir_x[y, x] = best_dx / norm
                dir_y[y, x] = best_dy / norm

    return dist, dir_x, dir_y


def _compute_obstacle_sdf(
    passable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Euclidean obstacle distance field and unit avoidance normal gradient.

    Pads the passable mask with a 1-cell border so map edges also generate gentle
    inward-pointing boundary normals alongside interior rock/water obstacles.

    Args:
        passable (np.ndarray): Bool mask of shape (H, W) marking traversable cells.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (obs_dist, grad_x, grad_y) float32.
    """
    padded = np.pad(passable, pad_width=1, mode="constant", constant_values=False)
    obs_dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1].astype(np.float32)

    grad_y, grad_x = np.gradient(obs_dist)
    norm = np.hypot(grad_x, grad_y).astype(np.float32)
    safe_norm = np.where(norm > 1e-6, norm, 1.0).astype(np.float32)
    # Apply avoidance normal only within 6 cells of a wall/edge so open plains stay free.
    near_wall = (obs_dist <= 6.0) & (norm > 1e-6)
    strength = np.clip((6.0 - obs_dist) / 6.0, 0.0, 1.0).astype(np.float32)
    unit_x = np.where(near_wall, (grad_x / safe_norm) * strength, 0.0).astype(np.float32)
    unit_y = np.where(near_wall, (grad_y / safe_norm) * strength, 0.0).astype(np.float32)
    return obs_dist, unit_x, unit_y


def build_world_fields(
    map_config: MapConfig,
    populations: list[PopulationEntry],
) -> WorldFields:
    """
    Build multi-channel terrain rasters and precomputed per-species mobility fields.

    Precomputes per-species speed multipliers, energy cost multipliers, obstacle SDF
    avoidance gradients, shore-dilated drinkable masks, and geodesic water flow fields.

    Args:
        map_config (MapConfig): Validated terrain palette and map source configuration.
        populations (list[PopulationEntry]): Configured species defining terrain affinities.

    Returns:
        WorldFields: Fully initialized multi-channel world and navigation tensors.
    """
    loader = _MAP_SOURCE_CATALOG.get(map_config.source)
    if loader is None:
        raise ValueError(f"Unsupported map source type: '{map_config.source}'.")

    terrain_id = loader(map_config)
    height, width = terrain_id.shape
    terrains = map_config.terrains
    num_species = len(populations)

    terrain_names = [spec.name for spec in terrains]
    terrain_rgb = np.array([spec.rgb for spec in terrains], dtype=np.uint8)

    init_bio_lut = np.array([spec.initial_biomass for spec in terrains], dtype=np.float32)
    max_bio_lut = np.array([spec.max_biomass for spec in terrains], dtype=np.float32)
    regen_lut = np.array([spec.regeneration_rate for spec in terrains], dtype=np.float32)
    seed_lut = np.array([spec.seed_regrowth for spec in terrains], dtype=np.float32)
    cover_lut = np.array([spec.cover for spec in terrains], dtype=np.float32)
    water_lut = np.array([spec.is_water for spec in terrains], dtype=np.bool_)

    biomass = init_bio_lut[terrain_id].copy()
    max_biomass = max_bio_lut[terrain_id].copy()
    regen_rate = regen_lut[terrain_id].copy()
    seed_regrowth = seed_lut[terrain_id].copy()
    cover = cover_lut[terrain_id].copy()
    water_mask = water_lut[terrain_id].copy()

    # Shore dilation allows animals to drink along waterbanks without wading deep.
    if water_mask.any():
        radius = map_config.water_shore_radius
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disk_struct = (xx * xx + yy * yy) <= (radius * radius)
        dilated_water = ndimage.binary_dilation(water_mask, structure=disk_struct)
    else:
        dilated_water = np.zeros((height, width), dtype=np.bool_)

    speed_mult = np.empty((num_species, height, width), dtype=np.float32)
    energy_mult = np.empty((num_species, height, width), dtype=np.float32)
    obs_dist = np.empty((num_species, height, width), dtype=np.float32)
    obs_grad_x = np.empty((num_species, height, width), dtype=np.float32)
    obs_grad_y = np.empty((num_species, height, width), dtype=np.float32)
    water_dist = np.empty((num_species, height, width), dtype=np.float32)
    water_dir_x = np.empty((num_species, height, width), dtype=np.float32)
    water_dir_y = np.empty((num_species, height, width), dtype=np.float32)

    any_passable = np.zeros((height, width), dtype=np.bool_)

    for s_idx, entry in enumerate(populations):
        sp = entry.attributes
        sp_speed_lut = np.array(
            [
                sp.terrain_speed_affinities.get(spec.name, spec.base_speed_mult)
                for spec in terrains
            ],
            dtype=np.float32,
        )
        sp_energy_lut = np.array(
            [
                sp.terrain_energy_affinities.get(spec.name, spec.base_energy_mult)
                for spec in terrains
            ],
            dtype=np.float32,
        )

        sp_speed = sp_speed_lut[terrain_id]
        sp_energy = sp_energy_lut[terrain_id]
        passable = sp_speed > 0.0
        any_passable |= passable

        speed_mult[s_idx] = sp_speed
        energy_mult[s_idx] = sp_energy

        o_dist, ogx, ogy = _compute_obstacle_sdf(passable)
        obs_dist[s_idx] = o_dist
        obs_grad_x[s_idx] = ogx
        obs_grad_y[s_idx] = ogy

        sp_drinkable = dilated_water & passable
        w_dist, wdx, wdy = _bfs_geodesic_water_flow(passable, sp_drinkable)
        water_dist[s_idx] = w_dist
        water_dir_x[s_idx] = wdx
        water_dir_y[s_idx] = wdy

    drinkable_mask = dilated_water & any_passable

    logger.info(
        "Built %s world fields (%dx%d, species=%d, drinkable_cells=%d).",
        map_config.source.value,
        width,
        height,
        num_species,
        int(drinkable_mask.sum()),
    )

    return WorldFields(
        width=width,
        height=height,
        num_species=num_species,
        terrain_names=terrain_names,
        terrain_rgb=terrain_rgb,
        terrain_id=terrain_id,
        biomass=biomass,
        max_biomass=max_biomass,
        regen_rate=regen_rate,
        seed_regrowth=seed_regrowth,
        cover=cover,
        carcass=np.zeros((height, width), dtype=np.float32),
        water_mask=water_mask,
        drinkable_mask=drinkable_mask,
        speed_mult=speed_mult,
        energy_mult=energy_mult,
        obs_dist=obs_dist,
        obs_grad_x=obs_grad_x,
        obs_grad_y=obs_grad_y,
        water_dist=water_dist,
        water_dir_x=water_dir_x,
        water_dir_y=water_dir_y,
        kill_heatmap=np.zeros((height, width), dtype=np.float32),
        grazing_heatmap=np.zeros((height, width), dtype=np.float32),
    )
