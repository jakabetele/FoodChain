"""Headless two-panel Matplotlib rendering and MP4/GIF video encoding."""

from collections.abc import Callable
from pathlib import Path

import imageio.v2 as imageio_v2
import imageio.v3 as imageio_v3
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from foodchain_v01.schema.simulation import (
    RenderConfig,
    SimulationResult,
    StepSnapshot,
    VideoFormat,
)
from foodchain_v01.schema.terrain import TerrainGrid
from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def build_terrain_rgba(grid: TerrainGrid, alpha_grid: np.ndarray) -> np.ndarray:
    """
    Build a float32 RGBA image combining terrain RGB colors with nutrition opacity.

    Args:
        grid (TerrainGrid): Terrain grid containing color palette and type indices.
        alpha_grid (np.ndarray): Float32 opacity grid of shape (height, width) in [0, 1].

    Returns:
        np.ndarray: Float32 RGBA image array of shape (height, width, 4).
    """
    rgb = grid.terrain_rgb[grid.type_grid]
    rgba = np.empty((grid.height, grid.width, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = alpha_grid
    return rgba


def _ensure_even_rgb(frame: np.ndarray) -> np.ndarray:
    """
    Pad an RGB frame by at most one pixel so width and height are even for H.264.

    Args:
        frame (np.ndarray): Uint8 RGB image array of shape (height, width, 3).

    Returns:
        np.ndarray: Uint8 RGB array guaranteed to have even height and width.
    """
    height, width, _ = frame.shape
    pad_h = height % 2
    pad_w = width % 2
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(
        frame,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=255,
    )


def _draw_two_panel_frame(
    ax_map: Axes,
    ax_pop: Axes,
    snapshot: StepSnapshot,
    grid: TerrainGrid,
    history_steps: list[int],
    history_counts: dict[str, list[int]],
    species_colors: dict[str, str],
    total_steps: int,
    max_population: int,
) -> None:
    """
    Draw the terrain map scatter plot and species population curve onto two axes.

    Args:
        ax_map (Axes): Top Matplotlib axes for the 2D terrain map and animals.
        ax_pop (Axes): Bottom Matplotlib axes for species population history curves.
        snapshot (StepSnapshot): Current turn snapshot to render.
        grid (TerrainGrid): Terrain grid defining map dimensions and palette.
        history_steps (list[int]): Step numbers recorded up to the current turn.
        history_counts (dict[str, list[int]]): Per-species count series up to current turn.
        species_colors (dict[str, str]): Mapping from species name to plot color.
        total_steps (int): Total step horizon used to stabilize the x-axis.
        max_population (int): Peak species count across the run to stabilize the y-axis.

    Returns:
        None.
    """
    ax_map.clear()
    ax_pop.clear()

    rgba = build_terrain_rgba(grid, snapshot.alpha_grid)
    ax_map.imshow(rgba, origin="lower", interpolation="nearest")

    if len(snapshot.animal_x) > 0:
        ax_map.scatter(
            x=snapshot.animal_x,
            y=snapshot.animal_y,
            c=snapshot.animal_colors,
            s=18,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )

    ax_map.set_xlim(-0.5, grid.width - 0.5)
    ax_map.set_ylim(-0.5, grid.height - 0.5)
    ax_map.set_aspect("equal")
    ax_map.grid(True, alpha=0.25, linewidth=0.5)
    total_alive = len(snapshot.animal_species)
    ax_map.set_title(
        f"FoodChain Simulation — Step {snapshot.step} / {total_steps} "
        f"(Alive: {total_alive})"
    )

    x_margin = max(0.5, total_steps * 0.02)
    y_upper = max(2, int(max_population * 1.1) + 1)
    ax_pop.set_xlim(-x_margin, max(1, total_steps) + x_margin)
    ax_pop.set_ylim(0, y_upper)
    ax_pop.grid(True, alpha=0.3, linewidth=0.5)
    ax_pop.set_xlabel("Turn")
    ax_pop.set_ylabel("Population")

    for species, color in species_colors.items():
        series = history_counts.get(species, [])
        current_count = series[-1] if series else 0
        ax_pop.plot(
            history_steps,
            series,
            color=color,
            linewidth=2.0,
            label=f"{species}: {current_count}",
        )

    ax_pop.legend(loc="upper left", framealpha=0.85, fontsize="small")


def render_frame(
    snapshot: StepSnapshot,
    grid: TerrainGrid,
    history_steps: list[int],
    history_counts: dict[str, list[int]],
    species_colors: dict[str, str],
    total_steps: int,
    max_population: int,
    figsize: tuple[float, float],
    dpi: int,
) -> np.ndarray:
    """
    Render a single two-panel simulation turn into an even-sized RGB uint8 image.

    Args:
        snapshot (StepSnapshot): Current turn snapshot to draw.
        grid (TerrainGrid): Terrain grid defining map geometry and colors.
        history_steps (list[int]): Ordered step indices up to the current snapshot.
        history_counts (dict[str, list[int]]): Population curves up to current snapshot.
        species_colors (dict[str, str]): Mapping from species name to color string.
        total_steps (int): Total steps across the simulation for fixed x-limits.
        max_population (int): Maximum single-species count for fixed y-limits.
        figsize (tuple[float, float]): Matplotlib figure dimensions in inches.
        dpi (int): Output resolution in dots per inch.

    Returns:
        np.ndarray: Even-dimensioned uint8 RGB frame array of shape (height, width, 3).
    """
    fig = Figure(figsize=figsize, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]})
    _draw_two_panel_frame(
        ax_map=axes[0],
        ax_pop=axes[1],
        snapshot=snapshot,
        grid=grid,
        history_steps=history_steps,
        history_counts=history_counts,
        species_colors=species_colors,
        total_steps=total_steps,
        max_population=max_population,
    )
    fig.tight_layout()
    canvas.draw()
    rgba_buf = np.asarray(canvas.buffer_rgba())
    rgb_frame = np.array(rgba_buf[:, :, :3], dtype=np.uint8, copy=True)
    fig.clear()
    return _ensure_even_rgb(rgb_frame)


def _write_mp4(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    """
    Encode RGB frames to an H.264 MP4 video using the bundled ffmpeg binary.

    Args:
        frames (list[np.ndarray]): Sequence of even-sized uint8 RGB image arrays.
        output_path (Path): Destination .mp4 file path.
        fps (float): Playback frame rate in frames per second.

    Returns:
        None.
    """
    with imageio_v2.get_writer(
        str(output_path),
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def _write_gif(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    """
    Encode RGB frames to a looping animated GIF using Pillow via imageio.

    Args:
        frames (list[np.ndarray]): Sequence of uint8 RGB image arrays.
        output_path (Path): Destination .gif file path.
        fps (float): Playback frame rate in frames per second.

    Returns:
        None.
    """
    duration_ms = 1000.0 / fps
    imageio_v3.imwrite(
        output_path,
        frames,
        extension=".gif",
        duration=duration_ms,
        loop=0,
    )


_VIDEO_WRITER_CATALOG: dict[
    VideoFormat, Callable[[list[np.ndarray], Path, float], None]
] = {
    VideoFormat.MP4: _write_mp4,
    VideoFormat.GIF: _write_gif,
}


def write_video(
    frames: list[np.ndarray],
    output_path: Path,
    video_format: VideoFormat,
    fps: float,
) -> Path:
    """
    Write rendered RGB frames to disk in the requested video format.

    Args:
        frames (list[np.ndarray]): Non-empty list of uint8 RGB frames.
        output_path (Path): Destination file path for the video artifact.
        video_format (VideoFormat): Target container format (MP4 or GIF).
        fps (float): Output playback frame rate in frames per second.

    Returns:
        Path: Path to the written video file.
    """
    if not frames:
        raise ValueError("Cannot write video with zero frames.")

    writer = _VIDEO_WRITER_CATALOG.get(video_format)
    if writer is None:
        raise ValueError(f"Unsupported video format: '{video_format}'.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer(frames, output_path, fps)
    return output_path


def render_simulation(
    result: SimulationResult,
    grid: TerrainGrid,
    render_config: RenderConfig,
) -> list[Path]:
    """
    Render all recorded simulation snapshots into MP4 and/or GIF video files.

    Reuses a single headless Matplotlib Figure across turns to prevent memory leaks
    and maximize rendering throughput.

    Args:
        result (SimulationResult): Completed simulation snapshots and metadata.
        grid (TerrainGrid): Terrain grid used during the simulation.
        render_config (RenderConfig): Output format, resolution, and path configuration.

    Returns:
        list[Path]: Paths of all generated video artifacts.
    """
    if not render_config.enabled or not result.snapshots:
        return []

    logger.info("Rendering %d frames for simulation video.", len(result.snapshots))
    total_steps = result.snapshots[-1].step
    max_population = max(
        (
            count
            for snap in result.snapshots
            for count in snap.species_counts.values()
        ),
        default=1,
    )

    history_steps: list[int] = []
    history_counts: dict[str, list[int]] = {
        species: [] for species in result.species_colors
    }
    frames: list[np.ndarray] = []

    fig = Figure(figsize=render_config.figsize, dpi=render_config.dpi)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]})

    try:
        for snapshot in result.snapshots:
            history_steps.append(snapshot.step)
            for species in result.species_colors:
                history_counts[species].append(snapshot.species_counts.get(species, 0))

            _draw_two_panel_frame(
                ax_map=axes[0],
                ax_pop=axes[1],
                snapshot=snapshot,
                grid=grid,
                history_steps=history_steps,
                history_counts=history_counts,
                species_colors=result.species_colors,
                total_steps=total_steps,
                max_population=max_population,
            )
            fig.tight_layout()
            canvas.draw()
            rgba_buf = np.asarray(canvas.buffer_rgba())
            rgb_frame = np.array(rgba_buf[:, :, :3], dtype=np.uint8, copy=True)
            frames.append(_ensure_even_rgb(rgb_frame))
    finally:
        fig.clear()

    outputs: list[Path] = []
    primary_ext = render_config.video_format.value
    primary_path = render_config.output_dir / f"{render_config.filename_stem}.{primary_ext}"
    write_video(frames, primary_path, render_config.video_format, render_config.fps)
    outputs.append(primary_path)
    logger.info("Saved %s video to '%s'.", primary_ext.upper(), primary_path)

    if (
        render_config.video_format == VideoFormat.MP4
        and render_config.also_export_gif
    ):
        gif_path = render_config.output_dir / f"{render_config.filename_stem}.gif"
        write_video(frames, gif_path, VideoFormat.GIF, render_config.fps)
        outputs.append(gif_path)
        logger.info("Saved GIF video to '%s'.", gif_path)

    return outputs
