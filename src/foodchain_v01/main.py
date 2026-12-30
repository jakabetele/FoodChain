"""CLI entry point and session orchestrator for the FoodChain simulator."""

import argparse
import logging
from pathlib import Path

from pydantic import ValidationError

from foodchain_v01.operation.config_loader import apply_cli_overrides, load_config
from foodchain_v01.operation.engine import run_simulation
from foodchain_v01.operation.exporter import export_session_csvs
from foodchain_v01.operation.renderer import render_simulation
from foodchain_v01.schema.simulation import (
    FoodChainConfig,
    RunMode,
    SimulationResult,
    VideoFormat,
)
from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser for the foodchain executable.

    Returns:
        argparse.ArgumentParser: Configured CLI parser with simulation and output flags.
    """
    parser = argparse.ArgumentParser(
        prog="foodchain",
        description=(
            "Run a config-driven multi-turn food chain ecosystem simulation "
            "and generate a video of the population dynamics."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML simulation configuration file (defaults to bundled config).",
    )
    parser.add_argument(
        "--map",
        dest="map_path",
        type=Path,
        default=None,
        help="Override terrain map with a PNG image file (e.g., data/map_v02.png).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where the rendered video and optional CSV files are saved.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Maximum number of simulation turns to execute.",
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
        help="Integer RNG seed for deterministic, reproducible simulation runs.",
    )
    parser.add_argument(
        "--format",
        dest="video_format",
        type=VideoFormat,
        choices=list(VideoFormat),
        default=None,
        help="Primary video format to generate ('mp4' or 'gif').",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Also generate an animated GIF alongside the primary MP4 video.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also export per-step population and animal coordinate CSV summaries.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Run the simulation without rendering video output.",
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
    Execute a full FoodChain simulation session including rendering and exports.

    Args:
        config (FoodChainConfig): Validated top-level simulation configuration.

    Returns:
        tuple[SimulationResult, list[Path]]: Simulation result and all generated paths.
    """
    logger.info(
        "Starting FoodChain simulation | mode=%s | max_steps=%d | seed=%s",
        config.simulation.run_mode.value,
        config.simulation.max_steps,
        config.simulation.seed,
    )

    result, grid = run_simulation(config)
    artifacts: list[Path] = []
    artifacts.extend(render_simulation(result, grid, config.render))
    artifacts.extend(export_session_csvs(result, config.render))

    logger.info(
        "Completed %d turns (%s) | final_counts=%s",
        result.steps_executed,
        result.stop_reason.value,
        result.final_species_counts,
    )
    return result, artifacts


def main(argv: list[str] | None = None) -> int:
    """
    Parse CLI arguments, validate configuration, and execute a simulation session.

    Args:
        argv (list[str] | None): Optional CLI arguments; defaults to sys.argv[1:].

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
            video_format=args.video_format,
            also_export_gif=args.gif,
            export_csv=args.csv,
            disable_video=args.no_video,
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
