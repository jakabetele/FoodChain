"""Integration tests across YAML configs, real PNG maps, SoA engine, and rendering."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from PIL import Image

from foodchain.main import run
from foodchain.operation.config_loader import apply_cli_overrides, load_config
from foodchain.operation.engine import run_simulation
from foodchain.operation.world_builder import build_world_fields


class TestFoodChainV2Integration:
    """Integration tests exercising the complete v2 stack with real repository assets."""

    @pytest.mark.parametrize("map_filename", ["map_v00.png", "map_v01.png", "map_v02.png"])
    def test_real_png_maps_preserve_terrain_and_passability_invariants(
        self,
        repo_root: Path,
        map_filename: str,
    ) -> None:
        """All bundled 500x500 PNG maps should run cleanly without entering rock tiles."""
        # GIVEN the default v2 config pointed at a bundled PNG map
        base_cfg = load_config()
        map_dir = repo_root / "src" / "foodchain" / "config" / "png"
        cfg = apply_cli_overrides(
            base_cfg,
            map_path=map_dir / map_filename,
            steps=5,
            seed=42,
            disable_video=True,
            disable_dashboard=True,
            export_replay=True,
        )

        # WHEN building WorldFields and executing 5 turns
        world = build_world_fields(cfg.map, cfg.populations)
        result, final_world, replay = run_simulation(cfg, world=world)

        # THEN biomass stays >= 0 and every recorded animal stays on passable tiles
        assert (final_world.width, final_world.height) == (500, 500)
        assert float(np.min(final_world.biomass)) >= 0.0
        assert result.steps_executed == 5
        assert replay is not None

        xs = np.clip(replay["pos_x"].astype(np.int32), 0, final_world.width - 1)
        ys = np.clip(replay["pos_y"].astype(np.int32), 0, final_world.height - 1)
        sps = replay["species_id"]
        assert np.all(final_world.speed_mult[sps, ys, xs] > 0.0)

    def test_full_v2_session_emits_mp4_gif_dashboard_csv_and_replay(
        self,
        repo_root: Path,
        integration_output_dir: Path,
    ) -> None:
        """main.run() should stream MP4/GIF, build analytics PNG, and save CSV/NPZ."""
        # GIVEN minimal v2 config with all artifact outputs enabled
        base_cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(
            base_cfg,
            output_dir=integration_output_dir,
            steps=4,
            seed=42,
            also_export_gif=True,
            export_csv=True,
            export_replay=True,
        )

        # WHEN executing the full streaming session
        result, artifacts = run(cfg)

        # THEN all five artifacts exist and decode cleanly
        assert result.steps_executed == 4
        assert len(artifacts) == 5
        assert all(p.is_file() and p.stat().st_size > 0 for p in artifacts)

        mp4_path = integration_output_dir / "test_sim.mp4"
        dash_path = integration_output_dir / "test_sim_dashboard.png"
        assert len(list(iio.imiter(mp4_path))) == 5  # step 0..4
        with Image.open(dash_path) as img:
            assert img.width >= 800
