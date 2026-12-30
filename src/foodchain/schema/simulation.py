"""Pydantic contracts for top-level v2 simulation config, metrics, and results."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from foodchain.schema.genetics import GeneticsConfig, MetabolismConfig
from foodchain.schema.species import PopulationEntry, SpeciesInteraction
from foodchain.schema.terrain import MapConfig


class BackendType(StrEnum):
    """Supported compute backend implementations (extensible to GPU backends)."""

    CPU_NUMBA = "cpu_numba"


class PolicyType(StrEnum):
    """Supported movement/decision policy backends (extensible to MLP/MARL)."""

    UTILITY = "utility"


class RunMode(StrEnum):
    """Stopping policy for multi-turn ecosystem simulation."""

    LIMITED = "limited"
    ENDLESS = "endless"


class VideoFormat(StrEnum):
    """Primary video container emitted by the async framebuffer renderer."""

    MP4 = "mp4"
    GIF = "gif"


class StopReason(StrEnum):
    """Deterministic reason why a simulation run terminated."""

    MAX_STEPS = "max_steps"
    GLOBAL_EXTINCTION = "global_extinction"
    MIN_SPECIES_REACHED = "min_species_reached"


class CombatConfig(BaseModel):
    """Parameters governing multiplicative effective-power contests and retreat."""

    logistic_steepness: float = Field(
        default=3.0,
        gt=0.0,
        description="Steepness beta of the logistic combat win probability curve.",
    )
    experience_max_bonus: float = Field(
        default=0.35,
        ge=0.0,
        description="Asymptotic combat power bonus from accumulated experience.",
    )
    experience_half_sat: float = Field(
        default=8.0,
        gt=0.0,
        description="Experience value achieving half of experience_max_bonus.",
    )
    pack_bonus_coeff: float = Field(
        default=0.25,
        ge=0.0,
        description="Logarithmic combat bonus multiplier from nearby allies.",
    )
    base_fight_energy_fraction: float = Field(
        default=0.12,
        ge=0.0,
        le=1.0,
        description="Fraction of max_energy spent in a close combat engagement.",
    )
    competitor_retreat_ratio: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description="Power ratio below which a weaker competitor retreats (Hawk-Dove).",
    )


class SimulationSettings(BaseModel):
    """Runtime execution, genetics, metabolism, and combat settings."""

    run_mode: RunMode = Field(
        default=RunMode.LIMITED,
        description="Simulation termination mode: limited or endless.",
    )
    max_steps: int = Field(
        default=80,
        ge=1,
        description="Turn limit in limited mode, or safety ceiling in endless mode.",
    )
    min_species: int = Field(
        default=2,
        ge=1,
        description="Minimum surviving species required to continue endless mode.",
    )
    seed: int | None = Field(
        default=None,
        description="Optional RNG seed for reproducible simulation trajectories.",
    )
    backend: BackendType = Field(
        default=BackendType.CPU_NUMBA,
        description="Compute backend identifier (CPU Numba; extensible to GPU).",
    )
    policy: PolicyType = Field(
        default=PolicyType.UTILITY,
        description="Agent decision policy identifier (utility steering; extensible).",
    )
    sub_step_size: float = Field(
        default=1.0,
        gt=0.0,
        description="Maximum continuous displacement per kinematic sub-step in cells.",
    )
    genetics: GeneticsConfig = Field(
        default_factory=GeneticsConfig,
        description="Genetic inheritance and mutation parameters.",
    )
    metabolism: MetabolismConfig = Field(
        default_factory=MetabolismConfig,
        description="Biophysical trade-off metabolism and decay parameters.",
    )
    combat: CombatConfig = Field(
        default_factory=CombatConfig,
        description="Predation and competitor contest resolution parameters.",
    )


class RenderConfig(BaseModel):
    """Configuration for high-speed framebuffer video, analytics dashboard, and exports."""

    enabled: bool = Field(
        default=True,
        description="Whether to stream simulation frames to a video file.",
    )
    video_format: VideoFormat = Field(
        default=VideoFormat.MP4,
        description="Primary output video container: mp4 or gif.",
    )
    also_export_gif: bool = Field(
        default=False,
        description="Whether to also save an animated GIF alongside MP4 output.",
    )
    analytics_dashboard: bool = Field(
        default=True,
        description="Whether to generate the end-of-run Matplotlib analytics PNG.",
    )
    export_csv: bool = Field(
        default=False,
        description="Whether to export epoch population and trait evolution CSVs.",
    )
    export_replay: bool = Field(
        default=False,
        description="Whether to save a compact compressed .npz replay archive.",
    )
    render_stride: int = Field(
        default=1,
        ge=1,
        description="Render one video frame every N turns to control clip length.",
    )
    fps: float = Field(
        default=8.0,
        gt=0.0,
        description="Playback frames per second for encoded video output.",
    )
    hud_height: int = Field(
        default=220,
        ge=120,
        description="Pixel height of the bottom population sparkline and HUD panel.",
    )
    animal_marker_radius: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Pixel radius of splatted animal markers on the framebuffer.",
    )
    queue_size: int = Field(
        default=8,
        ge=1,
        description="Bounded frame queue depth for the async FFmpeg writer thread.",
    )
    output_dir: Path = Field(
        default=Path("outputs"),
        description="Directory where video, dashboard, and data exports are written.",
    )
    filename_stem: str = Field(
        default="simulation",
        description="Base filename without extension for generated artifacts.",
    )

    @field_validator("filename_stem")
    @classmethod
    def validate_filename_stem(cls, value: str) -> str:
        """
        Validate that filename_stem is non-empty and contains no path separators.

        Args:
            value (str): Proposed base filename without extension.

        Returns:
            str: Trimmed valid filename stem.
        """
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("'filename_stem' must not be empty.")
        if "/" in cleaned or "\\" in cleaned:
            raise ValueError("'filename_stem' must not contain path separators.")
        return cleaned


class FoodChainConfig(BaseModel):
    """Top-level validated configuration for a FoodChain v2 simulation session."""

    map: MapConfig = Field(description="Terrain map and environmental channel settings.")
    populations: list[PopulationEntry] = Field(
        min_length=1,
        description="Configured species profiles and initial spawn sizing.",
    )
    interactions: list[SpeciesInteraction] = Field(
        default_factory=list,
        description="Directed predation and competition interactions between species.",
    )
    simulation: SimulationSettings = Field(
        default_factory=SimulationSettings,
        description="Execution controls, backend/policy selection, and biology physics.",
    )
    render: RenderConfig = Field(
        default_factory=RenderConfig,
        description="Framebuffer video streaming, analytics dashboard, and exports.",
    )

    @model_validator(mode="after")
    def validate_cross_references(self) -> "FoodChainConfig":
        """
        Verify unique species, valid interaction targets, and known terrain names.

        Returns:
            FoodChainConfig: Validated top-level configuration model.
        """
        species_names: set[str] = set()
        terrain_names = {terrain.name for terrain in self.map.terrains}

        for entry in self.populations:
            name = entry.name
            if name in species_names:
                raise ValueError(f"Duplicate species '{name}' in 'populations'.")
            species_names.add(name)

            referenced_terrains = (
                set(entry.attributes.edible_terrains)
                | set(entry.attributes.terrain_speed_affinities.keys())
                | set(entry.attributes.terrain_energy_affinities.keys())
            )
            unknown_terrains = sorted(referenced_terrains - terrain_names)
            if unknown_terrains:
                raise ValueError(
                    f"Unknown terrain(s) referenced by '{name}': "
                    f"{', '.join(unknown_terrains)}."
                )

        seen_pairs: set[tuple[str, str]] = set()
        for rule in self.interactions:
            for sp_name in (rule.actor, rule.target):
                if sp_name not in species_names:
                    raise ValueError(
                        f"Unknown species '{sp_name}' referenced in 'interactions'."
                    )
            pair = (rule.actor, rule.target)
            if pair in seen_pairs:
                raise ValueError(
                    f"Duplicate interaction rule for pair ({rule.actor}, {rule.target})."
                )
            seen_pairs.add(pair)

        return self


class EpochMetrics(BaseModel):
    """Per-epoch summary metrics recorded for HUD rendering, CSV, and analytics."""

    step: int = Field(ge=0, description="Zero-indexed simulation epoch number.")
    species_counts: dict[str, int] = Field(
        description="Living population count per configured species.",
    )
    total_animals: int = Field(ge=0, description="Total living animals across species.")
    total_biomass: float = Field(ge=0.0, description="Sum of plant biomass on the map.")
    total_carcass: float = Field(ge=0.0, description="Sum of carcass nutrition on map.")
    kills: int = Field(default=0, ge=0, description="Predation kills during this turn.")
    births: int = Field(default=0, ge=0, description="Offspring born during this turn.")
    contests: int = Field(
        default=0, ge=0, description="Competitor or territorial clashes this turn."
    )
    mean_traits: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Mean evolvable trait values per living species at this epoch.",
    )


class SimulationResult(BaseModel):
    """Aggregate summary returned after a FoodChain v2 simulation session completes."""

    metrics: list[EpochMetrics] = Field(
        description="Ordered sequence of per-epoch metrics starting at step 0.",
    )
    species_colors: dict[str, tuple[int, int, int]] = Field(
        description="Mapping from species name to RGB color triplet.",
    )
    steps_executed: int = Field(ge=0, description="Total simulation turns executed.")
    stop_reason: StopReason = Field(description="Reason the simulation loop terminated.")
    final_species_counts: dict[str, int] = Field(
        description="Species counts recorded at the final simulation epoch.",
    )
