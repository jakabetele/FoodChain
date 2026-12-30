"""Unit tests for foodchain.operation.world_builder."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from foodchain.operation.world_builder import (
    _bfs_geodesic_water_flow,
    build_world_fields,
)
from foodchain.schema.species import AttributesConfig, PopulationEntry
from foodchain.schema.terrain import MapConfig, MapSourceType, TerrainCellSpec


class TestWorldBuilder:
    """Unit tests for multi-channel raster world and precomputed navigation fields."""

    def test_builds_uniform_world_fields_with_correct_shapes(
        self,
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Uniform map should produce (S, H, W) mobility and navigation tensors."""
        # GIVEN a uniform 16x12 grass map and one species
        map_cfg = MapConfig(
            source=MapSourceType.UNIFORM,
            width=16,
            height=12,
            default_terrain="grass",
            terrains=[TerrainCellSpec(**t) for t in sample_terrains_payload],
        )
        pop = [
            PopulationEntry(
                name="rabbit",
                count=5,
                attributes=AttributesConfig(**sample_herbivore_payload),
            )
        ]

        # WHEN building WorldFields
        world = build_world_fields(map_cfg, pop)

        # THEN tensor shapes and grass biomass/mobility values match expectations
        assert (world.width, world.height, world.num_species) == (16, 12, 1)
        assert world.biomass.shape == (12, 16)
        assert world.speed_mult.shape == (1, 12, 16)
        assert np.allclose(world.biomass, 12.0)
        assert np.allclose(world.speed_mult, 1.0)
        assert not world.water_mask.any()
        assert np.allclose(world.water_dir_x, 0.0)

    def test_precomputes_shore_drinkable_mask_obstacle_sdf_and_water_flow(
        self,
        tmp_path: Path,
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """PNG map with water and rock wall should yield geodesic water flow around rock."""
        # GIVEN a 9x9 RGB map: left col water, vertical rock wall at x=4 with gap at y=0
        # Remember build_world_fields flips image vertically so row 8 -> y=0 (bottom).
        pixels = np.full((9, 9, 3), fill_value=[0, 128, 0], dtype=np.uint8)
        pixels[:, 0] = [0, 0, 255]  # water on x=0
        pixels[0:7, 4] = [128, 128, 128]  # rock wall at x=4, leaving gap at bottom y=0..1
        img_path = tmp_path / "barrier_map.png"
        Image.fromarray(pixels).save(img_path)

        map_cfg = MapConfig(
            source=MapSourceType.IMAGE,
            image_path=img_path,
            water_shore_radius=1,
            terrains=[TerrainCellSpec(**t) for t in sample_terrains_payload],
        )
        pop = [
            PopulationEntry(
                name="rabbit",
                count=2,
                attributes=AttributesConfig(**sample_herbivore_payload),
            )
        ]

        # WHEN building WorldFields
        world = build_world_fields(map_cfg, pop)

        # THEN shore at x=1 is drinkable, rock at (y=5, x=4) has speed=0,
        # and cell (y=5, x=6) behind the rock wall has finite geodesic water distance
        # with flow pointing downward toward the gap rather than straight into rock
        assert world.drinkable_mask[4, 1]
        assert world.speed_mult[0, 5, 4] == pytest.approx(0.0)
        assert world.obs_dist[0, 5, 4] == pytest.approx(0.0)
        assert world.obs_dist[0, 5, 6] > 0.0
        assert np.isfinite(world.water_dist[0, 5, 6])
        assert world.water_dir_y[0, 5, 6] < 0.0

    def test_species_affinity_override_changes_per_species_speed_mult(
        self,
        tmp_path: Path,
        sample_herbivore_payload: dict[str, Any],
        sample_carnivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Per-species terrain_speed_affinities should override default terrain speeds."""
        # GIVEN a 4x4 all-water PNG where carnivore has water affinity 0.9
        pixels = np.full((4, 4, 3), fill_value=[0, 0, 255], dtype=np.uint8)
        img_path = tmp_path / "water_map.png"
        Image.fromarray(pixels).save(img_path)

        amphib = dict(sample_carnivore_payload)
        amphib["terrain_speed_affinities"] = {"water": 0.9}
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
            ),
            PopulationEntry(
                name="lion",
                count=1,
                attributes=AttributesConfig(**amphib),
            ),
        ]

        # WHEN building WorldFields
        world = build_world_fields(map_cfg, pops)

        # THEN species 0 gets default water speed 0.3 while species 1 gets 0.9
        assert world.speed_mult[0, 0, 0] == pytest.approx(0.3)
        assert world.speed_mult[1, 0, 0] == pytest.approx(0.9)

    def test_unmapped_color_raises_value_error(
        self,
        tmp_path: Path,
        sample_herbivore_payload: dict[str, Any],
        sample_terrains_payload: list[dict[str, Any]],
    ) -> None:
        """Unexpected pixel colors in a PNG map should fail fast with ValueError."""
        # GIVEN a 2x2 PNG containing an unmapped magenta pixel
        pixels = np.full((2, 2, 3), fill_value=[0, 128, 0], dtype=np.uint8)
        pixels[0, 0] = [255, 0, 255]
        img_path = tmp_path / "bad_rgb.png"
        Image.fromarray(pixels).save(img_path)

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

        # WHEN / THEN building WorldFields raises ValueError
        with pytest.raises(ValueError, match="Unmapped RGB color"):
            build_world_fields(map_cfg, pops)

    def test_bfs_water_flow_jit_matches_python_reference(self) -> None:
        """Compiled Numba BFS kernel should match pure-Python reference bit-for-bit."""
        # GIVEN a small passable grid with a rock obstacle and water target
        passable = np.ones((6, 6), dtype=np.bool_)
        passable[1:5, 3] = False
        drinkable = np.zeros((6, 6), dtype=np.bool_)
        drinkable[:, 0] = True
        empty_drink = np.zeros((6, 6), dtype=np.bool_)

        # WHEN running both JIT and pure-Python reference kernels
        jit_res = _bfs_geodesic_water_flow(passable, drinkable)
        py_res = _bfs_geodesic_water_flow.py_func(passable, drinkable)
        py_empty = _bfs_geodesic_water_flow.py_func(passable, empty_drink)

        # THEN JIT and Python outputs match identically and empty targets yield inf
        for arr_jit, arr_py in zip(jit_res, py_res, strict=True):
            assert np.allclose(arr_jit, arr_py, equal_nan=True)
        assert np.isinf(py_empty[0]).all()
