"""Pydantic data contracts for simulation configuration, snapshots, and results."""

from enum import StrEnum
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from foodchain_v01.schema.animal import PopulationEntry
from foodchain_v01.schema.terrain import MapConfig


class RunMode(StrEnum):
    """Stopping policy for multi-turn ecosystem simulation."""

    LIMITED = "limited"
    ENDLESS = "endless"


class VideoFormat(StrEnum):
    """Primary video artifact format emitted by a simulation session."""

    MP4 = "mp4"
    GIF = "gif"


class StopReason(StrEnum):
    """Deterministic reason why a simulation run terminated."""

    MAX_STEPS = "max_steps"
    GLOBAL_EXTINCTION = "global_extinction"
    MIN_SPECIES_REACHED = "min_species_reached"


class RenderConfig(BaseModel):
    """Configuration for video rendering and optional data exports."""

    enabled: bool = Field(
        default=True,
        description="Whether to render a video file at the end of the session.",
    )
    video_format: VideoFormat = Field(
        default=VideoFormat.MP4,
        description="Primary video format: mp4 or gif.",
    )
    also_export_gif: bool = Field(
        default=False,
        description="Whether to also save an animated GIF alongside MP4 output.",
    )
    export_csv: bool = Field(
        default=False,
        description="Whether to export population and animal history CSV files.",
    )
    fps: float = Field(
        default=4.0,
        gt=0.0,
        description="Output playback frames per second.",
    )
    figsize: tuple[float, float] = Field(
        default=(10.0, 12.0),
        description="Matplotlib figure width and height in inches.",
    )
    dpi: int = Field(
        default=100,
        gt=0,
        description="Rendered figure resolution in dots per inch.",
    )
    output_dir: Path = Field(
        default=Path("outputs"),
        description="Directory where video and optional CSV artifacts are written.",
    )
    filename_stem: str = Field(
        default="simulation",
        description="Base filename without extension for generated output artifacts.",
    )

    @field_validator("figsize")
    @classmethod
    def validate_figsize(cls, value: tuple[float, float]) -> tuple[float, float]:
        """
        Ensure both figure width and height are strictly positive.

        Args:
            value (tuple[float, float]): Figure dimensions in inches.

        Returns:
            tuple[float, float]: Validated figure dimensions.
        """
        if value[0] <= 0.0 or value[1] <= 0.0:
            raise ValueError("'figsize' width and height must both be positive.")
        return value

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


class SimulationSettings(BaseModel):
    """Runtime execution controls for multi-turn simulation."""

    run_mode: RunMode = Field(
        default=RunMode.LIMITED,
        description="Simulation termination mode: limited or endless.",
    )
    max_steps: int = Field(
        default=50,
        ge=1,
        description="Step limit in limited mode, or safety ceiling in endless mode.",
    )
    min_species: int = Field(
        default=2,
        ge=1,
        description="Minimum surviving species required to continue endless mode.",
    )
    seed: int | None = Field(
        default=None,
        description="Optional RNG seed for reproducible simulation runs.",
    )
    max_move_attempts: int = Field(
        default=72,
        ge=1,
        description="Maximum angular search attempts per turn before shrinking step.",
    )


class FoodChainConfig(BaseModel):
    """Top-level validated configuration for a FoodChain simulation session."""

    map: MapConfig = Field(description="Terrain map and cell property configuration.")
    food_web: dict[str, list[str]] = Field(
        description="Mapping from species name to edible prey species or terrain names.",
    )
    populations: list[PopulationEntry] = Field(
        min_length=1,
        description="Initial species definitions and spawn counts.",
    )
    simulation: SimulationSettings = Field(
        default_factory=SimulationSettings,
        description="Turn limits, stopping criteria, and RNG seed settings.",
    )
    render: RenderConfig = Field(
        default_factory=RenderConfig,
        description="Video rendering and optional artifact export settings.",
    )

    @field_validator("food_web")
    @classmethod
    def normalize_food_web(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        """
        Normalize all predator keys and prey targets to trimmed lowercase.

        Args:
            value (dict[str, list[str]]): Raw food web adjacency mapping.

        Returns:
            dict[str, list[str]]: Normalized lowercase food web dictionary.
        """
        normalized: dict[str, list[str]] = {}
        for predator, targets in value.items():
            pred_clean = predator.strip().lower()
            normalized[pred_clean] = [target.strip().lower() for target in targets]
        return normalized

    @model_validator(mode="after")
    def validate_food_web_references(self) -> "FoodChainConfig":
        """
        Ensure unique populations and consistent species/terrain references in food_web.

        Returns:
            FoodChainConfig: Validated top-level configuration model.
        """
        species_names: set[str] = set()
        for entry in self.populations:
            name = entry.species.name
            if name in species_names:
                raise ValueError(f"Duplicate species '{name}' in 'populations'.")
            species_names.add(name)

        terrain_names = {terrain.name for terrain in self.map.terrains}
        valid_targets = species_names | terrain_names

        for predator, targets in self.food_web.items():
            if predator not in species_names:
                raise ValueError(
                    f"Unknown predator '{predator}' in 'food_web' not declared in populations."
                )
            for target in targets:
                if target not in valid_targets:
                    raise ValueError(
                        f"Unknown food target '{target}' for predator '{predator}'."
                    )

        missing_species = sorted(species_names - set(self.food_web.keys()))
        if missing_species:
            raise ValueError(
                f"Configured species missing from 'food_web': {', '.join(missing_species)}."
            )

        return self


class StepSnapshot(BaseModel):
    """Compact state snapshot recorded at the end of each simulation turn."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    step: int = Field(ge=0, description="Zero-indexed simulation turn number.")
    animal_species: list[str] = Field(description="Species name of each living animal.")
    animal_colors: list[str] = Field(description="Render color of each living animal.")
    animal_x: np.ndarray = Field(description="Int32 array of living animal x-coordinates.")
    animal_y: np.ndarray = Field(description="Int32 array of living animal y-coordinates.")
    species_counts: dict[str, int] = Field(
        description="Population count per configured species at this turn.",
    )
    alpha_grid: np.ndarray = Field(
        description="Float32 cell opacity grid of shape (height, width) in [0.0, 1.0].",
    )
    total_nutrition: float = Field(
        ge=0.0,
        description="Sum of nutrition across all map cells at this turn.",
    )


class SimulationResult(BaseModel):
    """Aggregate output returned after a simulation session completes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    snapshots: list[StepSnapshot] = Field(
        description="Ordered sequence of per-turn snapshots starting from step 0.",
    )
    species_colors: dict[str, str] = Field(
        description="Mapping from configured species name to matplotlib color.",
    )
    steps_executed: int = Field(
        ge=0,
        description="Total number of simulation turns executed.",
    )
    stop_reason: StopReason = Field(
        description="Reason the simulation loop terminated.",
    )
    final_species_counts: dict[str, int] = Field(
        description="Population counts at the final recorded step.",
    )
