"""Tabular CSV export utilities for FoodChain simulation history."""

import csv
from pathlib import Path

from foodchain_v01.schema.simulation import RenderConfig, SimulationResult
from foodchain_v01.utils.custom_logging import get_logger

logger = get_logger()


def export_population_csv(result: SimulationResult, output_path: Path) -> Path:
    """
    Export per-turn species population counts and total nutrition to a CSV file.

    Args:
        result (SimulationResult): Completed simulation result with snapshots.
        output_path (Path): Destination CSV file path.

    Returns:
        Path: Path to the written population history CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    species_names = list(result.species_colors.keys())
    fieldnames = ["step", *species_names, "total_animals", "total_nutrition"]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for snap in result.snapshots:
            row: dict[str, int | float] = {"step": snap.step}
            total_animals = 0
            for name in species_names:
                count = snap.species_counts.get(name, 0)
                row[name] = count
                total_animals += count
            row["total_animals"] = total_animals
            row["total_nutrition"] = round(snap.total_nutrition, 6)
            writer.writerow(row)

    return output_path


def export_animal_states_csv(result: SimulationResult, output_path: Path) -> Path:
    """
    Export per-turn animal coordinates and species attributes to a CSV file.

    Args:
        result (SimulationResult): Completed simulation result with snapshots.
        output_path (Path): Destination CSV file path.

    Returns:
        Path: Path to the written animal states CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["step", "species", "color", "x", "y"]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        for snap in result.snapshots:
            for species, color, x_coord, y_coord in zip(
                snap.animal_species,
                snap.animal_colors,
                snap.animal_x.tolist(),
                snap.animal_y.tolist(),
                strict=True,
            ):
                writer.writerow([snap.step, species, color, x_coord, y_coord])

    return output_path


def export_session_csvs(
    result: SimulationResult,
    render_config: RenderConfig,
) -> list[Path]:
    """
    Export population and animal state CSV files when enabled in render_config.

    Args:
        result (SimulationResult): Completed simulation result with snapshots.
        render_config (RenderConfig): Render/export settings including output paths.

    Returns:
        list[Path]: List of created CSV file paths, or empty list when disabled.
    """
    if not render_config.export_csv:
        return []

    pop_path = render_config.output_dir / f"{render_config.filename_stem}_population.csv"
    animals_path = render_config.output_dir / f"{render_config.filename_stem}_animals.csv"

    export_population_csv(result, pop_path)
    export_animal_states_csv(result, animals_path)
    logger.info("Saved CSV exports to '%s' and '%s'.", pop_path, animals_path)
    return [pop_path, animals_path]
