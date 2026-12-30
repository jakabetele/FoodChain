"""CLI entry point and streaming session orchestrator for FoodChain v2."""

import argparse
import logging
from pathlib import Path

from pydantic import ValidationError

from foodchain.operation.config_loader import apply_cli_overrides, load_config
from foodchain.operation.dashboard import generate_analytics_dashboard
from foodchain.operation.engine import run_simulation
from foodchain.operation.exporter import export_session_data
from foodchain.operation.framebuffer import (
    AsyncVideoWriter,
    FrameSpool,
    compose_frame_from_map,
    compose_map_frame,
    compute_fixed_axis_limits,
)
from foodchain.schema.population import PopulationSoA
from foodchain.schema.simulation import (
    BackendType,
    EpochMetrics,
    FoodChainConfig,
    PolicyType,
    RunMode,
    SimulationResult,
    VideoFormat,
)
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger

logger = get_logger()


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser for the FoodChain v2 CLI executable.

    Returns:
        argparse.ArgumentParser: Configured CLI parser with simulation and output flags.
    """
    parser = argparse.ArgumentParser(
        prog="foodchain",
        description=(
            "Run a SoA-vectorized multi-turn food chain ecosystem simulation with "
            "genetic inheritance, precomputed terrain fields, and async video output."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML configuration file (defaults to bundled v2 config).",
    )
    parser.add_argument(
        "--map",
        dest="map_path",
        type=Path,
        default=None,
        help="Override terrain map with an RGB PNG image (e.g., data/map_v02.png).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where video, analytics dashboard, and exports are written.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Maximum number of simulation epochs to execute.",
    )
    parser.add_argument(
        "--mode",
        type=RunMode,
        choices=list(RunMode),
        default=None,
        help="Simulation termination policy: 'limited' or 'endless'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Integer RNG seed for reproducible trajectories.",
    )
    parser.add_argument(
        "--backend",
        type=BackendType,
        choices=list(BackendType),
        default=None,
        help="Compute backend implementation (default: cpu_numba).",
    )
    parser.add_argument(
        "--policy",
        type=PolicyType,
        choices=list(PolicyType),
        default=None,
        help="Agent movement/decision policy backend (default: utility).",
    )
    parser.add_argument(
        "--format",
        dest="video_format",
        type=VideoFormat,
        choices=list(VideoFormat),
        default=None,
        help="Primary video format ('mp4' or 'gif').",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Also export an animated GIF alongside primary MP4 output.",
    )
    parser.add_argument(
        "--render-stride",
        type=int,
        default=None,
        help="Render one video frame every N epochs (default: 1).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Disable video encoding for fast parameter sweeps.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable the end-of-run Matplotlib analytics PNG dashboard.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Export per-epoch population and trait evolution metrics CSV.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Export compact compressed .npz replay archive for offline rendering.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level (default: INFO).",
    )
    return parser


def run(config: FoodChainConfig) -> tuple[SimulationResult, list[Path]]:
    """
    Run a complete FoodChain v2 session with async streaming video and analytics.

    Streams framebuffer images directly to AsyncVideoWriter during simulation turns
    so FFmpeg encodes in parallel, then generates the analytics dashboard and exports.

    Args:
        config (FoodChainConfig): Validated top-level FoodChain v2 configuration.

    Returns:
        tuple[SimulationResult, list[Path]]: Simulation result and all artifact paths.
    """
    logger.info(
        "Starting FoodChain v2 | mode=%s | max_steps=%d | backend=%s | policy=%s | seed=%s",
        config.simulation.run_mode.value,
        config.simulation.max_steps,
        config.simulation.backend.value,
        config.simulation.policy.value,
        config.simulation.seed,
    )

    species_colors = {
        entry.name: entry.attributes.color_rgb for entry in config.populations
    }
    artifacts: list[Path] = []

    if config.render.enabled:
        with FrameSpool() as spool:

            def _capture_map_frame(
                _step: int,
                pop: PopulationSoA,
                world: WorldFields,
                metrics: EpochMetrics,
            ) -> None:
                map_rgb = compose_map_frame(
                    world=world,
                    pop=pop,
                    species_colors=species_colors,
                    marker_radius=config.render.animal_marker_radius,
                )
                spool.append(map_rgb, metrics)

            result, final_world, replay_data = run_simulation(
                config, on_render_epoch=_capture_map_frame
            )

            fixed_x_max, fixed_y_max = compute_fixed_axis_limits(
                result.metrics, result.steps_executed
            )
            with AsyncVideoWriter(
                output_dir=config.render.output_dir,
                filename_stem=config.render.filename_stem,
                video_format=config.render.video_format,
                fps=config.render.fps,
                also_export_gif=config.render.also_export_gif,
                queue_size=config.render.queue_size,
            ) as writer:
                for map_rgb, frame_step in spool.iter_frames():
                    history_slice = [m for m in result.metrics if m.step <= frame_step]
                    frame = compose_frame_from_map(
                        map_rgb=map_rgb,
                        metrics_history=history_slice,
                        species_colors=species_colors,
                        x_max=fixed_x_max,
                        y_max=fixed_y_max,
                        hud_height=config.render.hud_height,
                    )
                    writer.submit(frame)
            artifacts.extend(writer.output_paths)
    else:
        result, final_world, replay_data = run_simulation(config)

    if config.render.analytics_dashboard:
        dash_path = (
            config.render.output_dir
            / f"{config.render.filename_stem}_dashboard.png"
        )
        artifacts.append(
            generate_analytics_dashboard(result, final_world, dash_path)
        )

    artifacts.extend(export_session_data(result, replay_data, config.render))

    logger.info(
        "Completed %d turns (%s) | final_counts=%s",
        result.steps_executed,
        result.stop_reason.value,
        result.final_species_counts,
    )
    return result, artifacts


def main(argv: list[str] | None = None) -> int:
    """
    Parse CLI arguments, validate configuration, and run a FoodChain v2 session.

    Args:
        argv (list[str] | None): Optional argument vector; defaults to sys.argv[1:].

    Returns:
        int: Process exit code (0 on success, 1 on configuration or runtime failure).
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    log_level = logging.getLevelNamesMapping()[args.log_level]
    get_logger(level=log_level)

    try:
        base_config = load_config(args.config)
        effective_config = apply_cli_overrides(
            base_config,
            map_path=args.map_path,
            output_dir=args.output_dir,
            steps=args.steps,
            run_mode=args.mode,
            seed=args.seed,
            backend=args.backend,
            policy=args.policy,
            video_format=args.video_format,
            also_export_gif=args.gif,
            render_stride=args.render_stride,
            disable_video=args.no_video,
            disable_dashboard=args.no_dashboard,
            export_csv=args.csv,
            export_replay=args.replay,
        )
        _, artifacts = run(effective_config)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        logger.error("Simulation failed: %s", exc)
        return 1

    for artifact in artifacts:
        logger.info("Artifact generated: %s", artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
