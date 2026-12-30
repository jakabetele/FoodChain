"""End-of-run Matplotlib analytics dashboard for population, genetics, and heatmaps."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy import ndimage

from foodchain.schema.simulation import SimulationResult
from foodchain.schema.terrain import WorldFields
from foodchain.utils.custom_logging import get_logger

logger = get_logger()


def _rgb_to_mpl(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """
    Convert an 8-bit RGB triplet into Matplotlib normalized [0, 1] floats.

    Args:
        rgb (tuple[int, int, int]): 8-bit RGB channel values.

    Returns:
        tuple[float, float, float]: Normalized RGB triplet for Matplotlib plots.
    """
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def generate_analytics_dashboard(
    result: SimulationResult,
    world: WorldFields,
    output_path: Path,
) -> Path:
    """
    Render a four-panel post-simulation Matplotlib analytics dashboard to PNG.

    Panels display: (1) species populations & total biomass, (2) genetic trait drift,
    (3) spatial predation kill hotspots, and (4) spatial grazing pressure.

    Args:
        result (SimulationResult): Completed simulation metrics and species colors.
        world (WorldFields): Final world state holding cumulative heatmaps.
        output_path (Path): Destination PNG path for the analytics dashboard.

    Returns:
        Path: Path to the saved dashboard PNG image.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [m.step for m in result.metrics]
    terrain_bg = world.terrain_rgb[world.terrain_id].astype(np.float32) / 255.0

    fig = Figure(figsize=(14.0, 10.0), dpi=120)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    try:
        # Panel 1: Population dynamics & total plant biomass with fixed simulation axes.
        ax_pop = axes[0, 0]
        global_peak = max(
            (cnt for m in result.metrics for cnt in m.species_counts.values()),
            default=1,
        )
        for sp_name, rgb in result.species_colors.items():
            counts = [m.species_counts.get(sp_name, 0) for m in result.metrics]
            ax_pop.plot(
                steps,
                counts,
                color=_rgb_to_mpl(rgb),
                linewidth=2.0,
                label=f"{sp_name} ({counts[-1] if counts else 0})",
            )
        ax_pop.set_xlim(0, max(1, result.steps_executed))
        ax_pop.set_ylim(0, max(1, global_peak))
        ax_pop.set_title("Population Trajectories & Biomass")
        ax_pop.set_xlabel("Epoch")
        ax_pop.set_ylabel("Individuals")
        ax_pop.grid(True, alpha=0.3)
        ax_pop.legend(loc="upper left", fontsize="small")

        ax_bio = ax_pop.twinx()
        biomass_series = [m.total_biomass for m in result.metrics]
        ax_bio.plot(
            steps,
            biomass_series,
            color="#2e8b57",
            linestyle="--",
            alpha=0.65,
            linewidth=1.5,
            label="Total Biomass",
        )
        ax_bio.set_ylabel("Total Plant Biomass (EU)", color="#2e8b57")

        # Panel 2: Within-species genetic trait evolution (% drift vs. epoch 0).
        ax_gen = axes[0, 1]
        traits_to_plot = [
            ("body_mass", "#d95f02"),
            ("base_speed", "#1b9e77"),
            ("vision_range", "#7570b3"),
            ("gregariousness", "#e7298a"),
        ]
        initial_traits = result.metrics[0].mean_traits if result.metrics else {}
        for trait_name, line_color in traits_to_plot:
            drift_vals: list[float] = []
            for m in result.metrics:
                per_sp_drifts: list[float] = []
                for sp_name, vals in m.mean_traits.items():
                    base_sp = initial_traits.get(sp_name, {})
                    if trait_name in vals and trait_name in base_sp:
                        denom = max(abs(base_sp[trait_name]), 0.1)
                        per_sp_drifts.append(
                            100.0 * (vals[trait_name] - base_sp[trait_name]) / denom
                        )
                drift_vals.append(float(np.mean(per_sp_drifts)) if per_sp_drifts else 0.0)
            ax_gen.plot(
                steps,
                drift_vals,
                color=line_color,
                linewidth=2.0,
                label=trait_name,
            )
        ax_gen.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax_gen.set_title("Genetic Trait Drift (% Change vs. Epoch 0)")
        ax_gen.set_xlabel("Epoch")
        ax_gen.set_ylabel("Mean Trait Drift (%)")
        ax_gen.grid(True, alpha=0.3)
        ax_gen.legend(loc="best", fontsize="small")

        # Panel 3: Spatial predation hotspot heatmap.
        ax_kill = axes[1, 0]
        ax_kill.imshow(terrain_bg, origin="lower", alpha=0.55)
        smooth_kills = ndimage.gaussian_filter(world.kill_heatmap, sigma=3.0)
        if float(smooth_kills.max()) > 0.0:
            ax_kill.imshow(
                smooth_kills,
                origin="lower",
                cmap="inferno",
                alpha=0.65,
            )
        total_kills = int(sum(m.kills for m in result.metrics))
        ax_kill.set_title(f"Spatial Predation Hotspots (Total Kills: {total_kills})")
        ax_kill.set_aspect("equal")

        # Panel 4: Spatial grazing pressure heatmap.
        ax_graze = axes[1, 1]
        ax_graze.imshow(terrain_bg, origin="lower", alpha=0.55)
        smooth_graze = ndimage.gaussian_filter(world.grazing_heatmap, sigma=2.5)
        if float(smooth_graze.max()) > 0.0:
            ax_graze.imshow(
                smooth_graze,
                origin="lower",
                cmap="YlOrRd",
                alpha=0.65,
            )
        ax_graze.set_title("Spatial Grazing Pressure Heatmap")
        ax_graze.set_aspect("equal")

        fig.suptitle(
            f"FoodChain v2 Analytics Dashboard — {result.steps_executed} Turns "
            f"({result.stop_reason.value})",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(output_path, format="png")
    finally:
        fig.clear()

    logger.info("Saved end-of-run analytics dashboard to '%s'.", output_path)
    return output_path
