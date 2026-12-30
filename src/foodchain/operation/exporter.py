"""CSV epoch metric and compact compressed NPZ replay exporters for FoodChain v2."""

import csv
from pathlib import Path

import numpy as np

from foodchain.schema.simulation import RenderConfig, SimulationResult
from foodchain.utils.custom_logging import get_logger

logger = get_logger()

_EXPORTED_TRAITS: tuple[str, ...] = (
    "body_mass",
    "base_speed",
    "vision_range",
    "gregariousness",
)


def export_metrics_csv(result: SimulationResult, output_path: Path) -> Path:
    """
    Export per-epoch population counts, ecology events, and evolved mean traits to CSV.

    Args:
        result (SimulationResult): Completed simulation result containing epoch metrics.
        output_path (Path): Destination CSV file path.

    Returns:
        Path: Path to the written epoch metrics CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    species_names = list(result.species_colors.keys())
    trait_cols = [
        f"{sp}_mean_{trait}"
        for sp in species_names
        for trait in _EXPORTED_TRAITS
    ]
    fieldnames = [
        "step",
        *species_names,
        "total_animals",
        "total_biomass",
        "total_carcass",
        "kills",
        "births",
        "contests",
        *trait_cols,
    ]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for m in result.metrics:
            row: dict[str, int | float | str] = {
                "step": m.step,
                "total_animals": m.total_animals,
                "total_biomass": round(m.total_biomass, 4),
                "total_carcass": round(m.total_carcass, 4),
                "kills": m.kills,
                "births": m.births,
                "contests": m.contests,
            }
            for sp in species_names:
                row[sp] = m.species_counts.get(sp, 0)
                sp_traits = m.mean_traits.get(sp, {})
                for trait in _EXPORTED_TRAITS:
                    row[f"{sp}_mean_{trait}"] = sp_traits.get(trait, "")
            writer.writerow(row)

    logger.info("Saved epoch metrics CSV to '%s'.", output_path)
    return output_path


def export_replay_npz(
    replay_data: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """
    Persist compact per-epoch coordinate and species arrays to a compressed NPZ file.

    Args:
        replay_data (dict[str, np.ndarray]): Compact SoA replay dictionary from engine.
        output_path (Path): Destination .npz archive path.

    Returns:
        Path: Path to the written compressed NPZ archive.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output_path), **replay_data)  # type: ignore[arg-type]
    logger.info("Saved compact replay archive to '%s'.", output_path)
    return output_path


def export_session_data(
    result: SimulationResult,
    replay_data: dict[str, np.ndarray] | None,
    render_config: RenderConfig,
) -> list[Path]:
    """
    Export optional CSV metrics and NPZ replay files according to render_config flags.

    Args:
        result (SimulationResult): Completed simulation summary and metrics.
        replay_data (dict[str, np.ndarray] | None): Optional captured replay arrays.
        render_config (RenderConfig): Output path and export flag settings.

    Returns:
        list[Path]: List of all generated tabular/replay artifact paths.
    """
    outputs: list[Path] = []
    if render_config.export_csv:
        csv_path = render_config.output_dir / f"{render_config.filename_stem}_metrics.csv"
        outputs.append(export_metrics_csv(result, csv_path))

    if render_config.export_replay and replay_data is not None:
        npz_path = render_config.output_dir / f"{render_config.filename_stem}_replay.npz"
        outputs.append(export_replay_npz(replay_data, npz_path))

    return outputs
