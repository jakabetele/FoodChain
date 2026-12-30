"""Unit tests for foodchain.operation.framebuffer (compositor, spool, and writer)."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from foodchain.operation.config_loader import load_config
from foodchain.operation.engine import compute_epoch_metrics
from foodchain.operation.framebuffer import (
    AsyncVideoWriter,
    FrameSpool,
    compose_frame,
    compose_frame_from_map,
    compose_map_frame,
    compute_fixed_axis_limits,
)
from foodchain.operation.genetics import spawn_initial_population
from foodchain.operation.world_builder import build_world_fields
from foodchain.schema.population import PopulationSoA, Sex
from foodchain.schema.simulation import EpochMetrics, VideoFormat
from foodchain.utils.rng import create_rng


class TestFramebufferAndAsyncWriter:
    """Unit tests for direct pixel framebuffer composition and async video streaming."""

    def test_compose_frame_returns_even_uint8_rgb_with_hud(
        self, repo_root: Path
    ) -> None:
        """compose_frame should render map + bottom HUD as even-dimensioned uint8 RGB."""
        # GIVEN a minimal world, spawned population, and step 0 metrics
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        world = build_world_fields(cfg.map, cfg.populations)
        pop = spawn_initial_population(cfg, world, create_rng(42))
        species_names = [entry.name for entry in cfg.populations]
        species_colors = {
            entry.name: entry.attributes.color_rgb for entry in cfg.populations
        }
        m0 = compute_epoch_metrics(0, pop, world, species_names, 0, 0, 0)

        # WHEN composing a framebuffer image with explicit fixed y_max
        frame = compose_frame(
            world=world,
            pop=pop,
            metrics_history=[m0],
            species_colors=species_colors,
            total_steps=6,
            hud_height=160,
            marker_radius=2,
            y_max=50,
        )

        # THEN output is a uint8 RGB image with even dimensions and HUD height included
        assert frame.ndim == 3
        assert frame.shape[2] == 3
        assert frame.dtype == np.uint8
        assert frame.shape[0] % 2 == 0
        assert frame.shape[1] % 2 == 0
        assert frame.shape[0] >= world.height + 160

    def test_female_renders_as_circle_and_male_renders_as_diamond(
        self, repo_root: Path
    ) -> None:
        """Females should splat as circles ('o') and males as diamonds ('D')."""
        # GIVEN a 360x100 grass world with 1 female at (80, 50) and 1 male at (240, 50)
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["map"]["width"] = 360
        payload["map"]["height"] = 100
        cfg = base.__class__.model_validate(payload)
        world = build_world_fields(cfg.map, cfg.populations)

        pop = PopulationSoA.allocate(2)
        pop.count = 2
        pop.alive[:2] = True
        pop.species_id[:2] = 0
        pop.sex[0] = int(Sex.FEMALE)
        pop.sex[1] = int(Sex.MALE)
        pop.pos_x[:2] = [80.0, 240.0]
        pop.pos_y[:2] = [50.0, 50.0]

        lion_rgb = np.array([255, 140, 0], dtype=np.uint8)
        species_colors = {"lion": (255, 140, 0), "rabbit": (220, 220, 225)}

        # WHEN composing the map frame with marker_radius=2
        map_rgb = compose_map_frame(world, pop, species_colors, marker_radius=2)

        # THEN in flipped image coordinates (cy = 100 - 1 - 50 = 49):
        # - Female circle ('o') has core color at (dx=2, dy=1) and NOT at tip (dx=3, dy=0)
        # - Male diamond ('D') has sharp tip core color at (dx=3, dy=0) and NOT at (2, 2)
        cy = world.height - 1 - 50
        assert np.array_equal(map_rgb[cy + 1, 80 + 2], lion_rgb)
        assert not np.array_equal(map_rgb[cy, 80 + 3], lion_rgb)

        assert np.array_equal(map_rgb[cy, 240 + 3], lion_rgb)
        assert not np.array_equal(map_rgb[cy + 2, 240 + 2], lion_rgb)

    def test_compute_fixed_axis_limits_uses_global_species_peak_and_epochs(
        self,
    ) -> None:
        """Axis limits should fix x_max to steps_executed and y_max to global peak."""
        # GIVEN metrics where rabbit peaks at 142 on step 4 then drops to 90 on step 7
        metrics = [
            EpochMetrics(
                step=0,
                species_counts={"lion": 10, "rabbit": 40},
                total_animals=50,
                total_biomass=100.0,
                total_carcass=0.0,
            ),
            EpochMetrics(
                step=4,
                species_counts={"lion": 12, "rabbit": 142},
                total_animals=154,
                total_biomass=90.0,
                total_carcass=0.0,
            ),
            EpochMetrics(
                step=7,
                species_counts={"lion": 15, "rabbit": 90},
                total_animals=105,
                total_biomass=95.0,
                total_carcass=0.0,
            ),
        ]

        # WHEN computing fixed axis limits
        x_max, y_max = compute_fixed_axis_limits(metrics, steps_executed=7)

        # THEN x_max is 7 and y_max is exact single-species global peak 142
        assert (x_max, y_max) == (7, 142)

    def test_frame_spool_round_trips_lossless_map_frames(self) -> None:
        """FrameSpool should stream raw map frames to temp disk and read back cleanly."""
        # GIVEN two synthetic RGB map frames and matching EpochMetrics
        f0 = np.full((64, 320, 3), fill_value=(10, 120, 20), dtype=np.uint8)
        f1 = np.full((64, 320, 3), fill_value=(40, 100, 50), dtype=np.uint8)
        m0 = EpochMetrics(
            step=0,
            species_counts={"lion": 5},
            total_animals=5,
            total_biomass=10.0,
            total_carcass=0.0,
        )
        m1 = EpochMetrics(
            step=1,
            species_counts={"lion": 8},
            total_animals=8,
            total_biomass=10.0,
            total_carcass=0.0,
        )

        # WHEN appending frames and iterating back inside FrameSpool
        with FrameSpool() as spool:
            spool.append(f0, m0)
            spool.append(f1, m1)
            replayed = list(spool.iter_frames())

        # THEN frames and step indices round-trip identically
        assert len(replayed) == 2
        assert replayed[0][1] == 0
        assert replayed[1][1] == 1
        assert np.array_equal(replayed[0][0], f0)
        assert np.array_equal(replayed[1][0], f1)

        # AND compose_frame_from_map stacks with fixed x_max/y_max cleanly
        stacked = compose_frame_from_map(
            map_rgb=f0,
            metrics_history=[m0, m1],
            species_colors={"lion": (255, 140, 0)},
            x_max=10,
            y_max=100,
            hud_height=160,
        )
        assert stacked.shape == (64 + 160, 320, 3)

    def test_async_video_writer_streams_mp4_and_optional_gif(
        self, tmp_path: Path
    ) -> None:
        """AsyncVideoWriter should encode streamed frames to readable MP4 and GIF."""
        # GIVEN three synthetic even-sized RGB frames
        frames = [
            np.full((64, 80, 3), fill_value=(i * 70, 120, 40), dtype=np.uint8)
            for i in range(3)
        ]

        # WHEN streaming frames through AsyncVideoWriter with MP4 + GIF enabled
        with AsyncVideoWriter(
            output_dir=tmp_path,
            filename_stem="stream_test",
            video_format=VideoFormat.MP4,
            fps=6.0,
            also_export_gif=True,
            queue_size=4,
        ) as writer:
            for frame in frames:
                writer.submit(frame)
        written_paths = writer.output_paths

        # THEN both MP4 and GIF exist and decode to exactly 3 frames
        mp4_path = tmp_path / "stream_test.mp4"
        gif_path = tmp_path / "stream_test.gif"
        assert written_paths == [mp4_path, gif_path]
        assert mp4_path.stat().st_size > 0
        assert gif_path.stat().st_size > 0
        assert len(list(iio.imiter(mp4_path))) == 3
        assert len(list(iio.imiter(gif_path))) == 3

    def test_async_writer_without_frames_emits_no_files(self, tmp_path: Path) -> None:
        """Closing AsyncVideoWriter without submitting frames should succeed cleanly."""
        # GIVEN an AsyncVideoWriter that receives zero frames
        with AsyncVideoWriter(
            output_dir=tmp_path,
            filename_stem="empty",
            video_format=VideoFormat.MP4,
            fps=6.0,
        ) as writer:
            pass

        # THEN no corrupt video files are left on disk
        assert writer.output_paths == []
        assert list(tmp_path.iterdir()) == []

    def test_submit_after_close_raises_runtime_error(self, tmp_path: Path) -> None:
        """Submitting a frame after writer closure should raise RuntimeError."""
        # GIVEN a closed AsyncVideoWriter
        writer = AsyncVideoWriter(
            output_dir=tmp_path,
            filename_stem="closed",
            video_format=VideoFormat.MP4,
            fps=6.0,
        )
        writer.close()

        # WHEN / THEN submitting raises RuntimeError
        with pytest.raises(RuntimeError, match="closed"):
            writer.submit(np.zeros((32, 32, 3), dtype=np.uint8))
