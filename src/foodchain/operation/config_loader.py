"""YAML configuration loading and CLI override resolution for FoodChain v2."""

from pathlib import Path
from typing import Any

import yaml

from foodchain.schema.simulation import (
    BackendType,
    FoodChainConfig,
    PolicyType,
    RunMode,
    VideoFormat,
)
from foodchain.schema.terrain import MapSourceType
from foodchain.utils.custom_logging import get_logger

logger = get_logger()


def get_default_config_path() -> Path:
    """
    Return the path to the bundled v2 default simulation YAML configuration.

    Returns:
        Path: Absolute path to src/foodchain/config/yaml/default.yaml.
    """
    return Path(__file__).resolve().parent.parent / "config" / "yaml" / "default.yaml"


def _resolve_relative_image_path(
    raw_data: dict[str, Any],
    config_dir: Path,
) -> dict[str, Any]:
    """
    Resolve a relative map image_path against the config directory if not in CWD.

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
    Load and validate a FoodChainConfig model from a YAML file.

    Args:
        config_path (Path | None): Optional YAML path; defaults to bundled config.

    Returns:
        FoodChainConfig: Validated top-level FoodChain v2 configuration model.
    """
    resolved_path = config_path if config_path is not None else get_default_config_path()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: '{resolved_path}'.")

    logger.info("Loading v2 simulation configuration from '%s'.", resolved_path)
    raw_text = resolved_path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text)
    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Configuration file '{resolved_path}' must contain a top-level YAML mapping."
        )

    prepared = _resolve_relative_image_path(raw_data, resolved_path.resolve().parent)
    return FoodChainConfig.model_validate(prepared)


def apply_cli_overrides(
    config: FoodChainConfig,
    *,
    map_path: Path | None = None,
    output_dir: Path | None = None,
    steps: int | None = None,
    run_mode: RunMode | None = None,
    seed: int | None = None,
    backend: BackendType | None = None,
    policy: PolicyType | None = None,
    video_format: VideoFormat | None = None,
    also_export_gif: bool = False,
    render_stride: int | None = None,
    disable_video: bool = False,
    disable_dashboard: bool = False,
    export_csv: bool = False,
    export_replay: bool = False,
) -> FoodChainConfig:
    """
    Apply CLI overrides onto a base config and re-validate all schema boundaries.

    Args:
        config (FoodChainConfig): Base validated configuration loaded from YAML.
        map_path (Path | None): Optional PNG map path switching source to image.
        output_dir (Path | None): Optional artifact output directory override.
        steps (int | None): Optional maximum step count override.
        run_mode (RunMode | None): Optional limited or endless mode override.
        seed (int | None): Optional deterministic RNG seed override.
        backend (BackendType | None): Optional compute backend override.
        policy (PolicyType | None): Optional decision policy override.
        video_format (VideoFormat | None): Optional primary video format override.
        also_export_gif (bool): Whether to additionally export an animated GIF.
        render_stride (int | None): Optional frame sampling stride override.
        disable_video (bool): Whether to suppress video artifact rendering.
        disable_dashboard (bool): Whether to suppress analytics PNG dashboard.
        export_csv (bool): Whether to export CSV epoch metrics.
        export_replay (bool): Whether to export compressed .npz replay archive.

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
    if backend is not None:
        payload["simulation"]["backend"] = backend
    if policy is not None:
        payload["simulation"]["policy"] = policy
    if video_format is not None:
        payload["render"]["video_format"] = video_format
    if also_export_gif:
        payload["render"]["also_export_gif"] = True
    if render_stride is not None:
        payload["render"]["render_stride"] = render_stride
    if disable_video:
        payload["render"]["enabled"] = False
    if disable_dashboard:
        payload["render"]["analytics_dashboard"] = False
    if export_csv:
        payload["render"]["export_csv"] = True
    if export_replay:
        payload["render"]["export_replay"] = True

    logger.debug("Applied CLI overrides to FoodChain v2 configuration.")
    return FoodChainConfig.model_validate(payload)
