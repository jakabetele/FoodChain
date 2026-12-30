"""Unit tests for foodchain.operation.framebuffer (compositor and AsyncVideoWriter)."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from foodchain.operation.config_loader import load_config
from foodchain.operation.engine import compute_epoch_metrics
from foodchain.operation.framebuffer import AsyncVideoWriter, compose_frame
from foodchain.operation.genetics import spawn_initial_population
from foodchain.operation.world_builder import build_world_fields
from foodchain.schema.simulation import VideoFormat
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
        species_names = [entry.species.name for entry in cfg.populations]
        species_colors = {
            entry.species.name: entry.species.color_rgb for entry in cfg.populations
        }
        m0 = compute_epoch_metrics(0, pop, world, species_names, 0, 0, 0)

        # WHEN composing a framebuffer image
        frame = compose_frame(
            world=world,
            pop=pop,
            metrics_history=[m0],
            species_colors=species_colors,
            total_steps=6,
            hud_height=160,
            marker_radius=2,
        )

        # THEN output is a uint8 RGB image with even dimensions and HUD height included
        assert frame.ndim == 3
        assert frame.shape[2] == 3
        assert frame.dtype == np.uint8
        assert frame.shape[0] % 2 == 0
        assert frame.shape[1] % 2 == 0
        assert frame.shape[0] >= world.height + 160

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
