"""Pydantic contracts for v2 multi-channel terrain specs, maps, and precomputed fields."""

from enum import StrEnum
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MapSourceType(StrEnum):
    """Supported sources for constructing the multi-channel world grid."""

    IMAGE = "image"
    UNIFORM = "uniform"


class TerrainCellSpec(BaseModel):
    """Configuration defining food, water, mobility, and stealth of a terrain type."""

    name: str = Field(description="Unique terrain identifier (e.g., grass, water, rock).")
    rgb: tuple[int, int, int] = Field(
        description="RGB pixel tuple in [0, 255] mapped to this terrain.",
    )
    initial_biomass: float = Field(
        ge=0.0,
        description="Initial plant biomass energy (EU) available on this terrain.",
    )
    max_biomass: float = Field(
        ge=0.0,
        description="Carrying capacity K for logistic plant biomass regrowth.",
    )
    regeneration_rate: float = Field(
        ge=0.0,
        description="Intrinsic logistic regrowth rate r per turn.",
    )
    seed_regrowth: float = Field(
        default=0.002,
        ge=0.0,
        description="Small dispersal regrowth floor preventing permanent barren lock.",
    )
    base_speed_mult: float = Field(
        ge=0.0,
        le=1.0,
        description="Default speed multiplier in [0, 1]; 0.0 marks impassable obstacles.",
    )
    base_energy_mult: float = Field(
        default=1.0,
        gt=0.0,
        description="Default movement energy cost multiplier (> 0).",
    )
    cover: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Terrain stealth cover factor reducing detection range.",
    )
    is_water: bool = Field(
        default=False,
        description="Whether this terrain acts as a drinkable water source.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """
        Validate and normalize the terrain identifier to trimmed lowercase.

        Args:
            value (str): Raw terrain name string.

        Returns:
            str: Trimmed lowercase terrain name.
        """
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("'name' must be a non-empty terrain identifier.")
        return cleaned

    @field_validator("rgb")
    @classmethod
    def validate_rgb(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """
        Ensure each RGB color channel lies in [0, 255].

        Args:
            value (tuple[int, int, int]): RGB channel triplet.

        Returns:
            tuple[int, int, int]: Validated RGB triplet.
        """
        for channel in value:
            if channel < 0 or channel > 255:
                raise ValueError("'rgb' channels must lie in [0, 255].")
        return value

    @model_validator(mode="after")
    def validate_biomass_bounds(self) -> "TerrainCellSpec":
        """
        Ensure initial_biomass does not exceed max_biomass.

        Returns:
            TerrainCellSpec: Validated terrain cell specification.
        """
        if self.initial_biomass > self.max_biomass:
            raise ValueError(
                "'initial_biomass' must be less than or equal to 'max_biomass'."
            )
        return self


class MapConfig(BaseModel):
    """Map configuration supporting RGB PNG palettes and uniform grids."""

    source: MapSourceType = Field(
        default=MapSourceType.IMAGE,
        description="Map construction strategy: image or uniform.",
    )
    image_path: Path | None = Field(
        default=None,
        description="Path to an RGB PNG map image when source is 'image'.",
    )
    width: int | None = Field(
        default=None,
        description="Grid width in cells when source is 'uniform'.",
    )
    height: int | None = Field(
        default=None,
        description="Grid height in cells when source is 'uniform'.",
    )
    default_terrain: str = Field(
        default="grass",
        description="Terrain name used to fill a uniform grid.",
    )
    water_shore_radius: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Dilation radius around water tiles defining drinkable shorelines.",
    )
    terrains: list[TerrainCellSpec] = Field(
        min_length=1,
        description="Available terrain cell specifications.",
    )

    @field_validator("default_terrain")
    @classmethod
    def validate_default_terrain(cls, value: str) -> str:
        """
        Normalize default_terrain to trimmed lowercase.

        Args:
            value (str): Raw default terrain name.

        Returns:
            str: Trimmed lowercase terrain name.
        """
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("'default_terrain' must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_map_consistency(self) -> "MapConfig":
        """
        Verify terrain uniqueness and mode-specific map configuration fields.

        Returns:
            MapConfig: Validated map configuration model.
        """
        seen_names: set[str] = set()
        seen_rgbs: set[tuple[int, int, int]] = set()

        for terrain in self.terrains:
            if terrain.name in seen_names:
                raise ValueError(f"Duplicate terrain name '{terrain.name}' in map config.")
            seen_names.add(terrain.name)

            if self.source == MapSourceType.IMAGE:
                if terrain.rgb in seen_rgbs:
                    raise ValueError(
                        f"Duplicate terrain RGB {terrain.rgb} for '{terrain.name}'."
                    )
                seen_rgbs.add(terrain.rgb)

        if self.source == MapSourceType.IMAGE and self.image_path is None:
            raise ValueError("'image_path' is required when map source is 'image'.")

        if self.source == MapSourceType.UNIFORM:
            if self.width is None or self.width < 1:
                raise ValueError("'width' must be >= 1 when map source is 'uniform'.")
            if self.height is None or self.height < 1:
                raise ValueError("'height' must be >= 1 when map source is 'uniform'.")
            if self.default_terrain not in seen_names:
                raise ValueError(
                    f"'default_terrain' '{self.default_terrain}' is not in terrains."
                )

        return self


class WorldFields(BaseModel):
    """Multi-channel raster environment and precomputed mobility/navigation fields."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    width: int = Field(ge=1, description="World grid width along x-axis.")
    height: int = Field(ge=1, description="World grid height along y-axis.")
    num_species: int = Field(ge=1, description="Number of configured species layers.")
    terrain_names: list[str] = Field(description="Index-to-name terrain lookup table.")
    terrain_rgb: np.ndarray = Field(
        description="Uint8 RGB palette of shape (num_terrains, 3).",
    )
    terrain_id: np.ndarray = Field(
        description="Int16 terrain index grid of shape (height, width).",
    )
    biomass: np.ndarray = Field(
        description="Float32 dynamic plant biomass grid of shape (height, width).",
    )
    max_biomass: np.ndarray = Field(
        description="Float32 carrying capacity K grid of shape (height, width).",
    )
    regen_rate: np.ndarray = Field(
        description="Float32 logistic regrowth rate grid of shape (height, width).",
    )
    seed_regrowth: np.ndarray = Field(
        description="Float32 seed-dispersal floor grid of shape (height, width).",
    )
    cover: np.ndarray = Field(
        description="Float32 stealth cover grid of shape (height, width) in [0, 1].",
    )
    carcass: np.ndarray = Field(
        description="Float32 decaying carcass nutrition grid of shape (height, width).",
    )
    water_mask: np.ndarray = Field(
        description="Bool grid marking water source tiles of shape (height, width).",
    )
    drinkable_mask: np.ndarray = Field(
        description="Bool grid marking passable shoreline tiles where animals can drink.",
    )
    speed_mult: np.ndarray = Field(
        description="Precomputed float32 speed multiplier of shape (S, height, width).",
    )
    energy_mult: np.ndarray = Field(
        description="Precomputed float32 movement effort of shape (S, height, width).",
    )
    obs_dist: np.ndarray = Field(
        description="Precomputed float32 distance to nearest obstacle (S, height, width).",
    )
    obs_grad_x: np.ndarray = Field(
        description="Precomputed float32 x-normal pointing away from obstacles.",
    )
    obs_grad_y: np.ndarray = Field(
        description="Precomputed float32 y-normal pointing away from obstacles.",
    )
    water_dist: np.ndarray = Field(
        description="Precomputed float32 geodesic distance to drinkable shore (S, H, W).",
    )
    water_dir_x: np.ndarray = Field(
        description="Precomputed float32 x-flow unit vector toward nearest shore.",
    )
    water_dir_y: np.ndarray = Field(
        description="Precomputed float32 y-flow unit vector toward nearest shore.",
    )
    kill_heatmap: np.ndarray = Field(
        description="Cumulative float32 predation kill density grid of shape (H, W).",
    )
    grazing_heatmap: np.ndarray = Field(
        description="Cumulative float32 grazing intensity grid of shape (H, W).",
    )
