"""Unit tests for foodchain.operation.map_builder."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from foodchain_v01.operation.map_builder import (
    build_terrain_grid,
    compute_alpha_grid,
    regenerate_terrain,
)
from foodchain_v01.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec


class TestBuildTerrainGrid:
    """Unit tests for build_terrain_grid."""

    def test_builds_uniform_grid_with_expected_shapes_and_values(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Uniform mode should build consistently indexed [y, x] grids."""
        # GIVEN a uniform non-square MapConfig (width=12, height=8)
        map_config = MapConfig(
            source=MapSourceType.UNIFORM,
            width=12,
            height=8,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # WHEN building the terrain grid
        grid = build_terrain_grid(map_config)

        # THEN shapes follow (height, width) and cell attributes match grass
        assert (grid.width, grid.height) == (12, 8)
        assert grid.type_grid.shape == (8, 12)
        assert grid.nutrition_grid.shape == (8, 12)
        assert grid.mobility_grid.shape == (8, 12)
        assert np.allclose(grid.nutrition_grid, 0.15)
        assert np.allclose(grid.mobility_grid, 1.0)

    def test_builds_grid_from_rgb_png_and_flips_y_axis(
        self,
        tmp_path: Path,
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Image mode should map RGB pixels to terrains with bottom row at y=0."""
        # GIVEN a 2x3 RGB PNG where top row is water and bottom row is rock/grass
        # Row 0 (top of image): water, water, grass
        # Row 1 (bottom of image): rock, grass, grass
        pixels = np.array(
            [
                [[0, 0, 255], [0, 0, 255], [0, 128, 0]],
                [[128, 128, 128], [0, 128, 0], [0, 128, 0]],
            ],
            dtype=np.uint8,
        )
        img_path = tmp_path / "mini_map.png"
        Image.fromarray(pixels).save(img_path)

        map_config = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=img_path,
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # WHEN building the terrain grid from the PNG
        grid = build_terrain_grid(map_config)

        # THEN bottom row maps to y=0 (rock at x=0) and top row maps to y=1 (water at x=0)
        assert (grid.width, grid.height) == (3, 2)
        assert grid.terrain_names[grid.type_grid[0, 0]] == "rock"
        assert grid.mobility_grid[0, 0] == pytest.approx(0.0)
        assert grid.terrain_names[grid.type_grid[1, 0]] == "water"
        assert grid.mobility_grid[1, 0] == pytest.approx(0.25)
        assert grid.terrain_names[grid.type_grid[0, 2]] == "grass"
        assert grid.mobility_grid[0, 2] == pytest.approx(1.0)

    def test_missing_image_raises_file_not_found(
        self,
        tmp_path: Path,
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Missing PNG image file should raise FileNotFoundError."""
        # GIVEN an image MapConfig pointing to a non-existent file
        map_config = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=tmp_path / "missing.png",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # WHEN / THEN building the grid raises FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Map image file not found"):
            build_terrain_grid(map_config)

    def test_unmapped_pixel_color_raises_value_error(
        self,
        tmp_path: Path,
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """An image containing an RGB pixel not in terrains should raise ValueError."""
        # GIVEN a 2x2 PNG containing an unconfigured magenta pixel (255, 0, 255)
        pixels = np.array(
            [
                [[0, 128, 0], [255, 0, 255]],
                [[0, 128, 0], [0, 128, 0]],
            ],
            dtype=np.uint8,
        )
        img_path = tmp_path / "bad_color.png"
        Image.fromarray(pixels).save(img_path)

        map_config = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=img_path,
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )

        # WHEN / THEN building the grid raises ValueError naming the unexpected color
        with pytest.raises(ValueError, match="Unmapped RGB color"):
            build_terrain_grid(map_config)


class TestRegenerateAndAlpha:
    """Unit tests for regenerate_terrain and compute_alpha_grid."""

    def test_regeneration_increases_nutrition_up_to_cap(
        self, sample_terrains_payload: list[dict[str, Any]]
    ) -> None:
        """Regeneration should restore nutrition without exceeding max_nutrition."""
        # GIVEN a uniform grass grid partially depleted at (0, 0) and full at (1, 0)
        map_config = MapConfig(
            source=MapSourceType.UNIFORM,
            width=2,
            height=2,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )
        grid = build_terrain_grid(map_config)
        grid.nutrition_grid[0, 0] = 0.05
        grid.nutrition_grid[0, 1] = 0.145

        # WHEN regenerating terrain for one turn (+0.01 capped at 0.15)
        regenerate_terrain(grid)

        # THEN depleted cell gains 0.01 and near-full cell caps at 0.15
        assert grid.nutrition_grid[0, 0] == pytest.approx(0.06)
        assert grid.nutrition_grid[0, 1] == pytest.approx(0.15)

    def test_compute_alpha_grid_handles_zero_max_nutrition_without_nan(
        self,
        tmp_path: Path,
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Cells with max_nutrition=0 should receive opacity 1.0 instead of NaN."""
        # GIVEN a 1x2 PNG with grass (max=0.15) and rock (max=0.0)
        pixels = np.array([[[0, 128, 0], [128, 128, 128]]], dtype=np.uint8)
        img_path = tmp_path / "grass_rock.png"
        Image.fromarray(pixels).save(img_path)

        map_config = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=img_path,
            terrains=[TerrainCellSpec(**item) for item in sample_terrains_payload],
        )
        grid = build_terrain_grid(map_config)
        grid.nutrition_grid[0, 0] = 0.075  # half of 0.15

        # WHEN computing the visual alpha grid
        alpha = compute_alpha_grid(grid)

        # THEN grass has alpha=0.5, rock has alpha=1.0, and no NaNs appear
        assert not np.isnan(alpha).any()
        assert alpha[0, 0] == pytest.approx(0.5)
        assert alpha[0, 1] == pytest.approx(1.0)
