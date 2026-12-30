"""Terrain grid construction from PNG images or uniform configs and regeneration."""

from collections.abc import Callable

import numpy as np
from PIL import Image

from foodchain_v01.schema.terrain import (
    MapConfig,
    MapSourceType,
    TerrainCellSpec,
    TerrainGrid,
)
from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def _pack_rgb(rgb: tuple[int, int, int]) -> int:
    """
    Encode an 8-bit RGB triplet into a single 24-bit integer key.

    Args:
        rgb (tuple[int, int, int]): Red, green, and blue channel integers in [0, 255].

    Returns:
        int: Packed 24-bit integer key for vectorized pixel lookup.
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


def _assemble_terrain_grid(
    type_grid: np.ndarray,
    terrains: list[TerrainCellSpec],
) -> TerrainGrid:
    """
    Populate vectorized nutrition, regeneration, and mobility grids from terrain indices.

    Args:
        type_grid (np.ndarray): Int16 array of shape (height, width) holding terrain ids.
        terrains (list[TerrainCellSpec]): Ordered terrain specifications matching ids.

    Returns:
        TerrainGrid: Fully populated vectorized terrain grid indexed as [y, x].
    """
    height, width = type_grid.shape
    terrain_names = [spec.name for spec in terrains]
    terrain_rgb = np.array(
        [[c / 255.0 for c in spec.rgb] for spec in terrains],
        dtype=np.float32,
    )

    init_nut_lut = np.array([spec.initial_nutrition for spec in terrains], dtype=np.float32)
    max_nut_lut = np.array([spec.max_nutrition for spec in terrains], dtype=np.float32)
    regen_lut = np.array([spec.regeneration_rate for spec in terrains], dtype=np.float32)
    mob_lut = np.array([spec.mobility_factor for spec in terrains], dtype=np.float32)

    return TerrainGrid(
        width=int(width),
        height=int(height),
        terrain_names=terrain_names,
        terrain_rgb=terrain_rgb,
        type_grid=type_grid,
        nutrition_grid=init_nut_lut[type_grid].copy(),
        max_nutrition_grid=max_nut_lut[type_grid].copy(),
        regeneration_grid=regen_lut[type_grid].copy(),
        mobility_grid=mob_lut[type_grid].copy(),
    )


def build_uniform_grid(map_config: MapConfig) -> TerrainGrid:
    """
    Build a uniform terrain grid filled with the configured default terrain.

    Args:
        map_config (MapConfig): Validated map configuration with uniform source.

    Returns:
        TerrainGrid: Uniform terrain grid of shape (height, width).
    """
    if map_config.width is None or map_config.height is None:
        raise ValueError("Uniform map construction requires positive width and height.")

    terrain_index = next(
        (
            idx
            for idx, spec in enumerate(map_config.terrains)
            if spec.name == map_config.default_terrain
        ),
        None,
    )
    if terrain_index is None:
        raise ValueError(
            f"Default terrain '{map_config.default_terrain}' was not found in terrains."
        )

    type_grid = np.full(
        (map_config.height, map_config.width),
        fill_value=terrain_index,
        dtype=np.int16,
    )
    return _assemble_terrain_grid(type_grid, map_config.terrains)


def build_grid_from_image(map_config: MapConfig) -> TerrainGrid:
    """
    Build a terrain grid by mapping RGB pixels of a PNG image to terrain specs.

    The image is vertically flipped on load so y=0 corresponds to the bottom edge
    and matplotlib origin='lower' renders the map right-side up.

    Args:
        map_config (MapConfig): Validated map configuration pointing to a PNG file.

    Returns:
        TerrainGrid: Terrain grid matching the image dimensions and RGB palette.
    """
    if map_config.image_path is None or not map_config.image_path.is_file():
        raise FileNotFoundError(
            f"Map image file not found: '{map_config.image_path}'."
        )

    with Image.open(map_config.image_path) as image:
        rgb_array = np.asarray(image.convert("RGB"), dtype=np.int32)

    flipped_rgb = np.flipud(rgb_array)
    packed_pixels = (
        (flipped_rgb[:, :, 0] << 16)
        | (flipped_rgb[:, :, 1] << 8)
        | flipped_rgb[:, :, 2]
    )

    color_to_index = {
        _pack_rgb(spec.rgb): idx for idx, spec in enumerate(map_config.terrains)
    }

    unique_packed = np.unique(packed_pixels)
    unmapped = [
        _unpack_rgb(int(code)) for code in unique_packed if int(code) not in color_to_index
    ]
    if unmapped:
        formatted = ", ".join(str(rgb) for rgb in unmapped[:5])
        raise ValueError(
            f"Unmapped RGB color(s) found in '{map_config.image_path}': {formatted}."
        )

    type_grid = np.empty(packed_pixels.shape, dtype=np.int16)
    for code, idx in color_to_index.items():
        type_grid[packed_pixels == code] = idx

    return _assemble_terrain_grid(type_grid, map_config.terrains)


MAP_BUILDER_CATALOG: dict[MapSourceType, Callable[[MapConfig], TerrainGrid]] = {
    MapSourceType.UNIFORM: build_uniform_grid,
    MapSourceType.IMAGE: build_grid_from_image,
}


def build_terrain_grid(map_config: MapConfig) -> TerrainGrid:
    """
    Dispatch terrain grid construction according to map_config.source.

    Args:
        map_config (MapConfig): Validated map configuration model.

    Returns:
        TerrainGrid: Constructed vectorized terrain grid ready for simulation.
    """
    builder = MAP_BUILDER_CATALOG.get(map_config.source)
    if builder is None:
        raise ValueError(f"Unsupported map source type: '{map_config.source}'.")
    grid = builder(map_config)
    logger.info(
        "Built %s terrain grid (%dx%d).",
        map_config.source.value,
        grid.width,
        grid.height,
    )
    return grid


def regenerate_terrain(grid: TerrainGrid) -> None:
    """
    Regenerate terrain nutrition in place, clamping each cell to its maximum capacity.

    Args:
        grid (TerrainGrid): Mutable simulation terrain grid to regenerate.

    Returns:
        None.
    """
    np.add(grid.nutrition_grid, grid.regeneration_grid, out=grid.nutrition_grid)
    np.minimum(grid.nutrition_grid, grid.max_nutrition_grid, out=grid.nutrition_grid)


def compute_alpha_grid(grid: TerrainGrid) -> np.ndarray:
    """
    Compute per-cell visual opacity from current-to-maximum nutrition ratio.

    Cells whose max_nutrition is zero (such as water or rock) receive opacity 1.0
    so they render solidly without division-by-zero NaN artifacts.

    Args:
        grid (TerrainGrid): Terrain grid whose nutrition levels are visualized.

    Returns:
        np.ndarray: Float32 opacity array of shape (height, width) clipped to [0, 1].
    """
    alpha = np.ones_like(grid.nutrition_grid, dtype=np.float32)
    nutritious_mask = grid.max_nutrition_grid > 0.0
    alpha[nutritious_mask] = (
        grid.nutrition_grid[nutritious_mask] / grid.max_nutrition_grid[nutritious_mask]
    )
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha
