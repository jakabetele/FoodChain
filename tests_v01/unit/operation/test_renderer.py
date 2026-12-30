"""Unit tests for foodchain.operation.renderer."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from foodchain_v01.operation.config_loader import apply_cli_overrides, load_config
from foodchain_v01.operation.engine import run_simulation
from foodchain_v01.operation.renderer import (
    build_terrain_rgba,
    render_frame,
    render_simulation,
    write_video,
)
from foodchain_v01.schema.simulation import RenderConfig, VideoFormat


class TestTerrainRgbaAndFrameRendering:
    """Unit tests for build_terrain_rgba and render_frame."""

    def test_build_terrain_rgba_combines_palette_and_alpha(
        self, repo_root: Path
    ) -> None:
        """build_terrain_rgba should return a (height, width, 4) float32 RGBA array."""
        # GIVEN a simulation result on a small uniform grass grid
        config = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        result, grid = run_simulation(config)
        snap = result.snapshots[0]

        # WHEN building the RGBA terrain texture
        rgba = build_terrain_rgba(grid, snap.alpha_grid)

        # THEN dimensions and RGBA values match grass RGB and full alpha
        assert rgba.shape == (grid.height, grid.width, 4)
        assert rgba.dtype == np.float32
        assert rgba[0, 0, 1] == pytest.approx(128.0 / 255.0)
        assert rgba[0, 0, 3] == pytest.approx(1.0)

    def test_render_frame_returns_even_sized_rgb_array(self, repo_root: Path) -> None:
        """Rendered frame should be a uint8 RGB image with even width and height."""
        # GIVEN a single step snapshot and history series
        config = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        result, grid = run_simulation(config)
        snap = result.snapshots[0]
        history_counts = {sp: [cnt] for sp, cnt in snap.species_counts.items()}

        # WHEN rendering a frame with odd pixel target (e.g., 3.01 in * 50 dpi = 150)
        frame = render_frame(
            snapshot=snap,
            grid=grid,
            history_steps=[0],
            history_counts=history_counts,
            species_colors=result.species_colors,
            total_steps=5,
            max_population=20,
            figsize=(3.5, 4.5),
            dpi=51,
        )

        # THEN output is a valid RGB uint8 frame with even dimensions for H.264
        assert frame.ndim == 3
        assert frame.shape[2] == 3
        assert frame.dtype == np.uint8
        assert frame.shape[0] % 2 == 0
        assert frame.shape[1] % 2 == 0


class TestVideoWritingAndRenderSimulation:
    """Unit tests for write_video and render_simulation."""

    def test_write_video_empty_frames_raises(self, tmp_path: Path) -> None:
        """Attempting to write a video with zero frames should raise ValueError."""
        # GIVEN an empty frame sequence

        # WHEN / THEN calling write_video raises ValueError
        with pytest.raises(ValueError, match="zero frames"):
            write_video([], tmp_path / "empty.mp4", VideoFormat.MP4, fps=4.0)

    def test_render_simulation_disabled_returns_empty(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """Disabled render config should emit no files and return an empty list."""
        # GIVEN a completed simulation and RenderConfig(enabled=False)
        config = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        result, grid = run_simulation(config)
        render_cfg = RenderConfig(enabled=False, output_dir=tmp_path)

        # WHEN invoking render_simulation
        outputs = render_simulation(result, grid, render_cfg)

        # THEN no artifacts are written
        assert outputs == []
        assert list(tmp_path.iterdir()) == []

    def test_render_simulation_creates_readable_mp4_and_optional_gif(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """Rendering with MP4 and also_export_gif should produce both readable videos."""
        # GIVEN a 2-step minimal simulation configured for MP4 + GIF output
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(
            base,
            output_dir=tmp_path,
            steps=2,
            also_export_gif=True,
        )
        result, grid = run_simulation(config)

        # WHEN rendering the simulation session
        outputs = render_simulation(result, grid, config.render)

        # THEN both MP4 and GIF files exist, are non-empty, and contain 3 frames
        mp4_path = tmp_path / "test_sim.mp4"
        gif_path = tmp_path / "test_sim.gif"
        assert outputs == [mp4_path, gif_path]
        assert mp4_path.stat().st_size > 0
        assert gif_path.stat().st_size > 0

        mp4_frames = list(iio.imiter(mp4_path))
        gif_frames = list(iio.imiter(gif_path))
        assert len(mp4_frames) == 3
        assert len(gif_frames) == 3
