"""Integration tests across YAML loading, real PNG maps, engine, renderer, and CSV."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from foodchain_v01.main import run
from foodchain_v01.operation.config_loader import apply_cli_overrides, load_config
from foodchain_v01.operation.engine import run_simulation
from foodchain_v01.operation.map_builder import build_terrain_grid


class TestSimulationPipelineIntegration:
    """Integration tests exercising the full pipeline with real repository assets."""

    @pytest.mark.parametrize("map_filename", ["map_v00.png", "map_v01.png", "map_v02.png"])
    def test_bundled_png_maps_load_and_respect_terrain_invariants(
        self,
        repo_root: Path,
        map_filename: str,
    ) -> None:
        """All bundled sample maps should load cleanly and keep animals off rock tiles."""
        # GIVEN the default YAML config pointed at one of the bundled sample PNG maps
        base_config = load_config()
        config = apply_cli_overrides(
            base_config,
            map_path=repo_root / "data" / map_filename,
            steps=4,
            seed=42,
            disable_video=True,
        )

        # WHEN building the terrain grid and running 4 turns
        grid = build_terrain_grid(config.map)
        result, final_grid = run_simulation(config, grid=grid)

        # THEN grid is 500x500, nutrition never drops below zero, and no animal is on rock
        assert (final_grid.width, final_grid.height) == (500, 500)
        assert float(np.min(final_grid.nutrition_grid)) >= 0.0
        for snap in result.snapshots:
            for x_coord, y_coord in zip(
                snap.animal_x.tolist(), snap.animal_y.tolist(), strict=True
            ):
                assert 0 <= x_coord < final_grid.width
                assert 0 <= y_coord < final_grid.height
                assert final_grid.mobility_grid[y_coord, x_coord] > 0.0

    def test_full_run_pipeline_emits_mp4_gif_and_csv_artifacts(
        self,
        repo_root: Path,
        integration_output_dir: Path,
    ) -> None:
        """main.run() should execute simulation and emit valid MP4, GIF, and CSV outputs."""
        # GIVEN the minimal YAML config with MP4, GIF, and CSV all enabled
        base_config = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(
            base_config,
            output_dir=integration_output_dir,
            steps=3,
            seed=99,
            also_export_gif=True,
            export_csv=True,
        )

        # WHEN running the full session orchestrator
        result, artifacts = run(config)

        # THEN four artifacts exist (mp4, gif, population csv, animals csv) and video reads
        assert result.steps_executed == 3
        assert len(artifacts) == 4
        assert all(path.is_file() and path.stat().st_size > 0 for path in artifacts)

        mp4_path = integration_output_dir / "test_sim.mp4"
        frames = list(iio.imiter(mp4_path))
        assert len(frames) == 4  # step 0..3
