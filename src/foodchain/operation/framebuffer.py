"""High-speed direct uint8 framebuffer compositor, frame spool, and async video writer."""

import contextlib
import queue
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import imageio.v2 as imageio_v2
import imageio.v3 as imageio_v3
import numpy as np
from PIL import Image, ImageDraw

from foodchain.schema.population import PopulationSoA, Sex
from foodchain.schema.simulation import EpochMetrics, VideoFormat
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger

logger = get_logger()

_HUD_BG: tuple[int, int, int] = (18, 22, 30)
_HUD_BORDER: tuple[int, int, int] = (64, 76, 98)
_HUD_GRID: tuple[int, int, int] = (38, 46, 60)
_HUD_TEXT: tuple[int, int, int] = (232, 238, 246)
_HUD_MUTED: tuple[int, int, int] = (150, 162, 180)
_OUTLINE_RGB: tuple[int, int, int] = (245, 248, 252)


def _render_terrain_rgb(world: WorldFields) -> np.ndarray:
    """
    Compose the top map RGB image from terrain palette, biomass shading, and carcasses.

    Args:
        world (WorldFields): Current multi-channel world fields.

    Returns:
        np.ndarray: Right-side-up uint8 RGB array of shape (height, width, 3).
    """
    base = world.terrain_rgb[world.terrain_id].astype(np.float32)

    plant_mask = world.max_biomass > 1e-6
    if plant_mask.any():
        ratio = np.clip(
            world.biomass[plant_mask] / world.max_biomass[plant_mask], 0.0, 1.0
        )
        soil = np.array([155.0, 145.0, 95.0], dtype=np.float32)
        base[plant_mask] = (
            soil * (1.0 - ratio[:, None]) + base[plant_mask] * ratio[:, None]
        )

    carcass_mask = world.carcass > 0.5
    if carcass_mask.any():
        blend = np.clip(world.carcass[carcass_mask] / 40.0, 0.25, 0.85)[:, None]
        meat = np.array([195.0, 58.0, 48.0], dtype=np.float32)
        base[carcass_mask] = base[carcass_mask] * (1.0 - blend) + meat * blend

    flipped: np.ndarray = np.flipud(np.clip(base, 0.0, 255.0).astype(np.uint8)).copy()
    return flipped


def _splat_circle_group(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    colors: np.ndarray,
    radius: int,
) -> None:
    """
    Splat circular ('o') markers with a white border for female individuals.

    Args:
        canvas (np.ndarray): Mutable uint8 RGB canvas of shape (H, W, 3).
        xs (np.ndarray): Int32 horizontal pixel centers.
        ys (np.ndarray): Int32 vertical pixel centers (flipped image coordinates).
        colors (np.ndarray): Uint8 RGB core colors of shape (K, 3).
        radius (int): Core circle radius in pixels.

    Returns:
        None.
    """
    if len(xs) == 0:
        return

    height, width, _ = canvas.shape
    outer_r = radius + 1
    outer_thresh = outer_r * outer_r + 1
    core_thresh = radius * radius + 1

    for dy in range(-outer_r, outer_r + 1):
        for dx in range(-outer_r, outer_r + 1):
            if dx * dx + dy * dy > outer_thresh:
                continue
            py = np.clip(ys + dy, 0, height - 1)
            px = np.clip(xs + dx, 0, width - 1)
            canvas[py, px] = _OUTLINE_RGB

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > core_thresh:
                continue
            py = np.clip(ys + dy, 0, height - 1)
            px = np.clip(xs + dx, 0, width - 1)
            canvas[py, px] = colors


def _splat_diamond_group(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    colors: np.ndarray,
    radius: int,
) -> None:
    """
    Splat diamond ('D') markers with a white border for male individuals.

    Uses Manhattan distance (|dx| + |dy|) with core half-diagonal radius + 1 so
    pointed 45-degree diamond tips stay clearly distinct from circular markers.

    Args:
        canvas (np.ndarray): Mutable uint8 RGB canvas of shape (H, W, 3).
        xs (np.ndarray): Int32 horizontal pixel centers.
        ys (np.ndarray): Int32 vertical pixel centers (flipped image coordinates).
        colors (np.ndarray): Uint8 RGB core colors of shape (K, 3).
        radius (int): Base marker radius controlling diamond half-diagonal.

    Returns:
        None.
    """
    if len(xs) == 0:
        return

    height, width, _ = canvas.shape
    core_r = radius + 1
    outer_r = radius + 2

    for dy in range(-outer_r, outer_r + 1):
        rem = outer_r - abs(dy)
        for dx in range(-rem, rem + 1):
            py = np.clip(ys + dy, 0, height - 1)
            px = np.clip(xs + dx, 0, width - 1)
            canvas[py, px] = _OUTLINE_RGB

    for dy in range(-core_r, core_r + 1):
        rem = core_r - abs(dy)
        for dx in range(-rem, rem + 1):
            py = np.clip(ys + dy, 0, height - 1)
            px = np.clip(xs + dx, 0, width - 1)
            canvas[py, px] = colors


def _splat_animals(
    canvas: np.ndarray,
    pop: PopulationSoA,
    species_palette: np.ndarray,
    marker_radius: int,
) -> None:
    """
    Splat living animals onto the map: circles ('o') for females, diamonds ('D') for males.

    Args:
        canvas (np.ndarray): Mutable uint8 RGB map image of shape (H, W, 3).
        pop (PopulationSoA): Current population SoA container.
        species_palette (np.ndarray): Uint8 RGB array of shape (num_species, 3).
        marker_radius (int): Core marker radius in pixels.

    Returns:
        None.
    """
    n = pop.count
    if n == 0:
        return

    alive_mask = pop.alive[:n]
    if not alive_mask.any():
        return

    height, width, _ = canvas.shape
    xs = np.clip(pop.pos_x[:n][alive_mask].astype(np.int32), 0, width - 1)
    ys = height - 1 - np.clip(pop.pos_y[:n][alive_mask].astype(np.int32), 0, height - 1)
    colors = species_palette[pop.species_id[:n][alive_mask]]
    sexes = pop.sex[:n][alive_mask]

    female_mask = sexes == int(Sex.FEMALE)
    male_mask = ~female_mask

    _splat_circle_group(
        canvas,
        xs[female_mask],
        ys[female_mask],
        colors[female_mask],
        radius=marker_radius,
    )
    _splat_diamond_group(
        canvas,
        xs[male_mask],
        ys[male_mask],
        colors[male_mask],
        radius=marker_radius,
    )


def compose_map_frame(
    world: WorldFields,
    pop: PopulationSoA,
    species_colors: dict[str, tuple[int, int, int]],
    marker_radius: int = 2,
) -> np.ndarray:
    """
    Compose the top uint8 RGB map frame with terrain shading and gendered animal shapes.

    Args:
        world (WorldFields): Current multi-channel world fields.
        pop (PopulationSoA): Current population SoA state.
        species_colors (dict[str, tuple[int, int, int]]): RGB color per species.
        marker_radius (int): Base marker radius in pixels.

    Returns:
        np.ndarray: Uint8 RGB map image of width >= 320 ready for HUD stacking.
    """
    map_rgb = _render_terrain_rgb(world)
    palette = np.array(list(species_colors.values()), dtype=np.uint8)
    _splat_animals(map_rgb, pop, palette, marker_radius=marker_radius)

    target_w = max(map_rgb.shape[1], 320)
    if target_w > map_rgb.shape[1]:
        scale = target_w / map_rgb.shape[1]
        target_h = max(map_rgb.shape[0], round(map_rgb.shape[0] * scale))
        resized = Image.fromarray(map_rgb).resize(
            (target_w, target_h), resample=Image.Resampling.NEAREST
        )
        map_rgb = np.asarray(resized, dtype=np.uint8)

    return map_rgb


def compute_fixed_axis_limits(
    metrics: list[EpochMetrics],
    steps_executed: int,
) -> tuple[int, int]:
    """
    Compute fixed global x-axis and y-axis maxima across the entire simulation.

    x_max is fixed to the total executed epochs; y_max is fixed to the highest single-
    species individual count observed at any epoch across the entire run.

    Args:
        metrics (list[EpochMetrics]): Full ordered list of per-epoch metrics.
        steps_executed (int): Total simulation turns executed.

    Returns:
        tuple[int, int]: Fixed (x_max, y_max) axis upper limits, each >= 1.
    """
    x_max = max(1, int(steps_executed))
    global_peak = max(
        (cnt for m in metrics for cnt in m.species_counts.values()),
        default=1,
    )
    y_max = max(1, int(global_peak))
    return x_max, y_max


def _render_hud_panel(
    width: int,
    hud_height: int,
    metrics_history: list[EpochMetrics],
    species_colors: dict[str, tuple[int, int, int]],
    x_max: int,
    y_max: int,
) -> np.ndarray:
    """
    Draw the bottom HUD with gender shape key, species counts, and fixed-axis graph.

    Args:
        width (int): Target HUD width in pixels matching the map canvas.
        hud_height (int): Height of the HUD panel in pixels.
        metrics_history (list[EpochMetrics]): Recorded epoch metrics up to current turn.
        species_colors (dict[str, tuple[int, int, int]]): RGB colors per species.
        x_max (int): Fixed x-axis upper limit (total epochs in the simulation).
        y_max (int): Fixed y-axis upper limit (global max single-species count).

    Returns:
        np.ndarray: Uint8 RGB HUD array of shape (hud_height, width, 3).
    """
    hud_img = Image.new("RGB", (width, hud_height), color=_HUD_BG)
    draw = ImageDraw.Draw(hud_img)
    draw.line([(0, 0), (width, 0)], fill=_HUD_BORDER, width=2)

    latest = metrics_history[-1]
    safe_x_max = max(1, int(x_max))
    safe_y_max = max(1, int(y_max))
    header = (
        f"FoodChain v2 | Step {latest.step}/{safe_x_max} | "
        f"Alive: {latest.total_animals} | Kills: {latest.kills} | "
        f"Births: {latest.births}"
    )
    draw.text((10, 8), header, fill=_HUD_TEXT)

    # Left legend column: species color swatches + live counts + gender marker key.
    legend_w = min(165, max(105, int(width * 0.28)))
    y_cursor = 28
    max_legend_y = hud_height - 26
    row_step = max(
        15, min(22, (max_legend_y - y_cursor) // max(1, len(species_colors)))
    )
    for sp_name, rgb in species_colors.items():
        if y_cursor + 12 > max_legend_y:
            break
        draw.rectangle(
            [10, y_cursor + 2, 20, y_cursor + 12], fill=rgb, outline=_HUD_TEXT
        )
        cnt = latest.species_counts.get(sp_name, 0)
        draw.text((26, y_cursor), f"{sp_name}: {cnt}", fill=_HUD_TEXT)
        y_cursor += row_step

    # Gender marker key: circle ('o') = Female, diamond ('D') = Male.
    key_y = hud_height - 19
    draw.ellipse([10, key_y + 1, 19, key_y + 10], fill=_HUD_TEXT, outline=_OUTLINE_RGB)
    draw.text((23, key_y), "Female", fill=_HUD_MUTED)
    dx0 = 72
    draw.polygon(
        [(dx0, key_y + 1), (dx0 + 5, key_y + 6), (dx0, key_y + 11), (dx0 - 5, key_y + 6)],
        fill=_HUD_TEXT,
        outline=_OUTLINE_RGB,
    )
    draw.text((dx0 + 9, key_y), "Male", fill=_HUD_MUTED)

    # Right time-series graph with FIXED x-axis [0, x_max] and FIXED y-axis [0, y_max].
    plot_x0 = legend_w + 10
    plot_x1 = width - 16
    plot_y0 = 28
    plot_y1 = hud_height - 22
    if plot_x1 - plot_x0 >= 36 and plot_y1 - plot_y0 >= 30:
        draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], outline=_HUD_BORDER, width=1)
        for frac in (0.25, 0.5, 0.75):
            gy = int(plot_y0 + frac * (plot_y1 - plot_y0))
            draw.line([(plot_x0 + 1, gy), (plot_x1 - 1, gy)], fill=_HUD_GRID, width=1)

        # Fixed axis bound labels.
        draw.text((plot_x0 + 4, plot_y0 + 2), f"{safe_y_max}", fill=_HUD_MUTED)
        draw.text((plot_x0 + 4, plot_y1 - 12), "0", fill=_HUD_MUTED)
        draw.text((plot_x0, plot_y1 + 4), "0", fill=_HUD_MUTED)
        x_label = f"Epoch {safe_x_max}"
        x_label_pos = max(plot_x0 + 24, plot_x1 - len(x_label) * 6)
        draw.text((x_label_pos, plot_y1 + 4), x_label, fill=_HUD_MUTED)

        inner_top = plot_y0 + 2
        inner_h = max(1, plot_y1 - inner_top)
        plot_w = max(1, plot_x1 - plot_x0)

        for sp_name, rgb in species_colors.items():
            pts: list[tuple[int, int]] = []
            for m in metrics_history:
                px = int(plot_x0 + min(1.0, m.step / safe_x_max) * plot_w)
                val = m.species_counts.get(sp_name, 0)
                py = int(plot_y1 - min(1.0, val / safe_y_max) * inner_h)
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=rgb, width=2)
            elif len(pts) == 1:
                cx, cy = pts[0]
                draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=rgb)

    return np.asarray(hud_img, dtype=np.uint8)


def compose_frame_from_map(
    map_rgb: np.ndarray,
    metrics_history: list[EpochMetrics],
    species_colors: dict[str, tuple[int, int, int]],
    x_max: int,
    y_max: int,
    hud_height: int = 220,
) -> np.ndarray:
    """
    Stack a pre-rendered map image with the fixed-axis HUD into an even-sized frame.

    Args:
        map_rgb (np.ndarray): Pre-rendered uint8 RGB map image of shape (H, W, 3).
        metrics_history (list[EpochMetrics]): Metrics recorded up to the frame's epoch.
        species_colors (dict[str, tuple[int, int, int]]): RGB color per species.
        x_max (int): Fixed x-axis upper limit (total simulation epochs).
        y_max (int): Fixed y-axis upper limit (global peak single-species count).
        hud_height (int): Pixel height of the bottom HUD panel.

    Returns:
        np.ndarray: Even-dimensioned uint8 RGB frame ready for H.264/GIF encoding.
    """
    hud_rgb = _render_hud_panel(
        width=map_rgb.shape[1],
        hud_height=hud_height,
        metrics_history=metrics_history,
        species_colors=species_colors,
        x_max=x_max,
        y_max=y_max,
    )
    frame = np.vstack((map_rgb, hud_rgb))

    pad_h = frame.shape[0] % 2
    pad_w = frame.shape[1] % 2
    if pad_h or pad_w:
        frame = np.pad(
            frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=18
        )
    return frame


def compose_frame(
    world: WorldFields,
    pop: PopulationSoA,
    metrics_history: list[EpochMetrics],
    species_colors: dict[str, tuple[int, int, int]],
    total_steps: int,
    hud_height: int = 220,
    marker_radius: int = 2,
    y_max: int | None = None,
) -> np.ndarray:
    """
    Compose a complete even-sized uint8 RGB video frame directly without Matplotlib.

    Args:
        world (WorldFields): Current environment rasters.
        pop (PopulationSoA): Current population SoA state.
        metrics_history (list[EpochMetrics]): Recorded epoch metrics up to current turn.
        species_colors (dict[str, tuple[int, int, int]]): RGB colors per species.
        total_steps (int): Fixed x-axis upper limit (total epochs in simulation).
        hud_height (int): Pixel height of the bottom HUD strip.
        marker_radius (int): Base pixel radius for animal markers.
        y_max (int | None): Optional fixed global y-axis ceiling; defaults to history peak.

    Returns:
        np.ndarray: Even-dimensioned uint8 RGB frame ready for H.264/GIF encoding.
    """
    map_rgb = compose_map_frame(
        world=world,
        pop=pop,
        species_colors=species_colors,
        marker_radius=marker_radius,
    )
    resolved_x_max, auto_y_max = compute_fixed_axis_limits(metrics_history, total_steps)
    resolved_y_max = max(1, int(y_max)) if y_max is not None else auto_y_max
    return compose_frame_from_map(
        map_rgb=map_rgb,
        metrics_history=metrics_history,
        species_colors=species_colors,
        x_max=resolved_x_max,
        y_max=resolved_y_max,
        hud_height=hud_height,
    )


class FrameSpool:
    """Constant-RAM lossless temporary disk spool for rendered map frames."""

    def __init__(self) -> None:
        """
        Initialize an unlinked temporary binary spool for lossless map frames.

        Returns:
            None.
        """
        self._stack = contextlib.ExitStack()
        self._file: IO[bytes] = self._stack.enter_context(
            tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115
        )
        self._shape: tuple[int, int, int] | None = None
        self._steps: list[int] = []
        self._closed = False

    def append(self, map_rgb: np.ndarray, metrics: EpochMetrics) -> None:
        """
        Write a lossless uint8 map frame to the temporary spool file.

        Args:
            map_rgb (np.ndarray): Contiguous uint8 RGB map image of shape (H, W, 3).
            metrics (EpochMetrics): Epoch metrics associated with this rendered frame.

        Returns:
            None.
        """
        if self._closed:
            raise RuntimeError("Cannot append frames to a closed FrameSpool.")
        contiguous = np.ascontiguousarray(map_rgb, dtype=np.uint8)
        shape = (contiguous.shape[0], contiguous.shape[1], contiguous.shape[2])
        if self._shape is None:
            self._shape = shape
        elif self._shape != shape:
            raise ValueError(
                f"Inconsistent map frame shape {shape}; expected {self._shape}."
            )
        self._file.write(contiguous.tobytes())
        self._steps.append(metrics.step)

    def iter_frames(self) -> Iterator[tuple[np.ndarray, int]]:
        """
        Stream spooled map frames sequentially back from disk in O(1) RAM.

        Yields:
            tuple[np.ndarray, int]: Pair of (map_rgb, step_number) per spooled epoch.
        """
        if self._shape is None or not self._steps:
            return
        frame_bytes = self._shape[0] * self._shape[1] * self._shape[2]
        self._file.flush()
        self._file.seek(0)
        for step in self._steps:
            raw = self._file.read(frame_bytes)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(self._shape).copy()
            yield arr, step

    def close(self) -> None:
        """
        Close and automatically delete the underlying temporary spool file.

        Returns:
            None.
        """
        if not self._closed:
            self._closed = True
            self._stack.close()

    def __enter__(self) -> "FrameSpool":
        """
        Enter the context manager returning the active FrameSpool.

        Returns:
            FrameSpool: Active frame spool ready to store map frames.
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Guarantee temporary spool cleanup on context exit.

        Args:
            exc_type (Any): Optional exception class raised inside the context.
            exc_val (Any): Optional exception instance.
            exc_tb (Any): Optional traceback.

        Returns:
            None.
        """
        self.close()


class AsyncVideoWriter:
    """Asynchronous background worker streaming RGB frames to FFmpeg MP4 and/or GIF."""

    def __init__(
        self,
        output_dir: Path,
        filename_stem: str,
        video_format: VideoFormat = VideoFormat.MP4,
        fps: float = 8.0,
        also_export_gif: bool = False,
        queue_size: int = 8,
    ) -> None:
        """
        Initialize the bounded frame queue and launch the background encoder thread.

        Args:
            output_dir (Path): Directory where generated video files will be saved.
            filename_stem (str): Base filename without file extension.
            video_format (VideoFormat): Primary container format (MP4 or GIF).
            fps (float): Playback frame rate in frames per second.
            also_export_gif (bool): Also write a looping GIF when primary format is MP4.
            queue_size (int): Bounded queue capacity for backpressure control.

        Returns:
            None.
        """
        self._output_dir = output_dir
        self._stem = filename_stem
        self._video_format = video_format
        self._fps = fps
        self._also_export_gif = also_export_gif
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(
            maxsize=max(1, queue_size)
        )
        self._closed = False
        self._error: BaseException | None = None
        self._output_paths: list[Path] = []
        self._frames_written = 0
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="foodchain-video-encoder",
            daemon=True,
        )
        self._thread.start()

    @property
    def output_paths(self) -> list[Path]:
        """
        Return the list of video artifact paths created by this writer.

        Returns:
            list[Path]: Generated MP4 and/or GIF output paths.
        """
        return list(self._output_paths)

    def _worker_loop(self) -> None:
        """
        Consume RGB frames from the queue and stream them to FFmpeg/GIF writers.

        Returns:
            None.
        """
        mp4_writer: Any = None
        mp4_path: Path | None = None
        gif_frames: list[np.ndarray] = []
        want_mp4 = self._video_format == VideoFormat.MP4
        want_gif = self._video_format == VideoFormat.GIF or self._also_export_gif

        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break

                if self._frames_written == 0:
                    self._output_dir.mkdir(parents=True, exist_ok=True)
                    if want_mp4:
                        mp4_path = self._output_dir / f"{self._stem}.mp4"
                        mp4_writer = imageio_v2.get_writer(
                            str(mp4_path),
                            format="FFMPEG",
                            mode="I",
                            fps=self._fps,
                            codec="libx264",
                            macro_block_size=1,
                        )

                if mp4_writer is not None:
                    mp4_writer.append_data(frame)
                if want_gif:
                    gif_frames.append(frame)
                self._frames_written += 1

            if mp4_writer is not None:
                mp4_writer.close()
                mp4_writer = None
                if mp4_path is not None:
                    self._output_paths.append(mp4_path)
                    logger.info(
                        "Encoded %d frames to MP4 '%s'.",
                        self._frames_written,
                        mp4_path,
                    )

            if want_gif and gif_frames:
                gif_path = self._output_dir / f"{self._stem}.gif"
                imageio_v3.imwrite(
                    gif_path,
                    gif_frames,
                    extension=".gif",
                    duration=1000.0 / self._fps,
                    loop=0,
                )
                self._output_paths.append(gif_path)
                logger.info(
                    "Encoded %d frames to GIF '%s'.",
                    len(gif_frames),
                    gif_path,
                )
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            logger.error("AsyncVideoWriter background thread failed: %s", exc)
        finally:
            if mp4_writer is not None:
                mp4_writer.close()

    def submit(self, frame: np.ndarray) -> None:
        """
        Enqueue an RGB frame for asynchronous encoding, applying backpressure if full.

        Args:
            frame (np.ndarray): Even-sized uint8 RGB image array.

        Returns:
            None.
        """
        if self._closed:
            raise RuntimeError("Cannot submit frames to a closed AsyncVideoWriter.")
        if self._error is not None:
            raise RuntimeError(
                f"AsyncVideoWriter failed while encoding: {self._error}"
            ) from self._error
        self._queue.put(frame)

    def close(self) -> list[Path]:
        """
        Drain pending frames, finalize video containers, and join the encoder thread.

        Returns:
            list[Path]: Final list of written video artifact paths.
        """
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()
        if self._error is not None:
            raise RuntimeError(
                f"AsyncVideoWriter failed while finalizing: {self._error}"
            ) from self._error
        return self.output_paths

    def __enter__(self) -> "AsyncVideoWriter":
        """
        Enter the context manager returning the active AsyncVideoWriter instance.

        Returns:
            AsyncVideoWriter: Active writer ready to accept submitted frames.
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Guarantee background encoder drain and clean file closure on context exit.

        Args:
            exc_type (Any): Optional exception class raised inside the context block.
            exc_val (Any): Optional exception instance.
            exc_tb (Any): Optional traceback.

        Returns:
            None.
        """
        self.close()
