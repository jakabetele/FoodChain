"""YAML configuration loading and CLI override resolution for FoodChain."""

from pathlib import Path
from typing import Any

import yaml

from foodchain_v01.schema.simulation import FoodChainConfig, RunMode, VideoFormat
from foodchain_v01.schema.terrain import MapSourceType
from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def get_default_config_path() -> Path:
    """
    Return the path to the bundled default simulation YAML configuration.

    Returns:
        Path: Absolute path to src/foodchain/config/yaml/default.yaml.
    """
    return Path(__file__).resolve().parent.parent / "config" / "yaml" / "default.yaml"


def _resolve_relative_image_path(
    raw_data: dict[str, Any],
    config_dir: Path,
) -> dict[str, Any]:
    """
    Resolve a relative map image path if it exists alongside the config file.

    Args:
        raw_data (dict[str, Any]): Raw parsed YAML configuration dictionary.
        config_dir (Path): Directory containing the loaded YAML file.

    Returns:
        dict[str, Any]: Configuration dictionary with resolved image_path when found.
    """
    map_section = raw_data.get("map")
    if not isinstance(map_section, dict):
        return raw_data

    raw_image_path = map_section.get("image_path")
    if not isinstance(raw_image_path, str):
        return raw_data

    candidate = Path(raw_image_path)
    if candidate.is_absolute() or candidate.exists():
        return raw_data

    relative_to_config = config_dir / candidate
    if relative_to_config.exists():
        updated_map = dict(map_section)
        updated_map["image_path"] = str(relative_to_config)
        updated_root = dict(raw_data)
        updated_root["map"] = updated_map
        return updated_root

    return raw_data


def load_config(config_path: Path | None = None) -> FoodChainConfig:
    """
    Load and validate a FoodChainConfig model from a YAML configuration file.

    Args:
        config_path (Path | None): Optional YAML path; defaults to bundled config.

    Returns:
        FoodChainConfig: Validated top-level simulation configuration model.
    """
    resolved_path = config_path if config_path is not None else get_default_config_path()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: '{resolved_path}'.")

    logger.info("Loading simulation configuration from '%s'.", resolved_path)

    raw_text = resolved_path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text)
    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Configuration file '{resolved_path}' must contain a top-level YAML mapping."
        )

    prepared_data = _resolve_relative_image_path(raw_data, resolved_path.resolve().parent)
    return FoodChainConfig.model_validate(prepared_data)


def apply_cli_overrides(
    config: FoodChainConfig,
    *,
    map_path: Path | None = None,
    output_dir: Path | None = None,
    steps: int | None = None,
    run_mode: RunMode | None = None,
    seed: int | None = None,
    video_format: VideoFormat | None = None,
    also_export_gif: bool = False,
    export_csv: bool = False,
    disable_video: bool = False,
) -> FoodChainConfig:
    """
    Apply CLI argument overrides onto a base config and re-validate all boundaries.

    Args:
        config (FoodChainConfig): Base validated configuration loaded from YAML.
        map_path (Path | None): Optional PNG map path switching source to image.
        output_dir (Path | None): Optional directory for output video and CSV files.
        steps (int | None): Optional maximum step count override.
        run_mode (RunMode | None): Optional limited or endless mode override.
        seed (int | None): Optional deterministic RNG seed override.
        video_format (VideoFormat | None): Optional primary video format override.
        also_export_gif (bool): Whether to additionally export an animated GIF.
        export_csv (bool): Whether to export tabular CSV simulation summaries.
        disable_video (bool): Whether to suppress video artifact rendering.

    Returns:
        FoodChainConfig: Freshly validated configuration incorporating CLI overrides.
    """
    payload = config.model_dump()

    if map_path is not None:
        payload["map"]["source"] = MapSourceType.IMAGE
        payload["map"]["image_path"] = map_path

    if output_dir is not None:
        payload["render"]["output_dir"] = output_dir

    if steps is not None:
        payload["simulation"]["max_steps"] = steps

    if run_mode is not None:
        payload["simulation"]["run_mode"] = run_mode

    if seed is not None:
        payload["simulation"]["seed"] = seed

    if video_format is not None:
        payload["render"]["video_format"] = video_format

    if also_export_gif:
        payload["render"]["also_export_gif"] = True

    if export_csv:
        payload["render"]["export_csv"] = True

    if disable_video:
        payload["render"]["enabled"] = False

    logger.debug("Applying CLI overrides to base simulation configuration.")
    return FoodChainConfig.model_validate(payload)
