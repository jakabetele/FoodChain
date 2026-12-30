"""Pydantic data contracts for terrain definitions, map configs, and terrain grids."""

from enum import StrEnum
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MapSourceType(StrEnum):
    """Supported sources for constructing the simulation terrain grid."""

    IMAGE = "image"
    UNIFORM = "uniform"


class TerrainCellSpec(BaseModel):
    """Configuration defining visual and ecological properties of a terrain type."""

    name: str = Field(description="Unique terrain identifier such as grass, water, or rock.")
    rgb: tuple[int, int, int] = Field(
        description="RGB pixel tuple in [0, 255] mapped to this terrain.",
    )
    initial_nutrition: float = Field(
        ge=0.0,
        description="Starting cell nutrition available to grazing herbivores.",
    )
    max_nutrition: float = Field(
        ge=0.0,
        description="Maximum nutrition capacity for cells of this terrain.",
    )
    regeneration_rate: float = Field(
        ge=0.0,
        description="Nutrition regenerated per turn up to max_nutrition.",
    )
    mobility_factor: float = Field(
        ge=0.0,
        le=1.0,
        description="Movement speed multiplier; 0.0 marks impassable obstacles.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """
        Validate and normalize the terrain name to trimmed lowercase.

        Args:
            value (str): Raw terrain identifier.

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
        Ensure each RGB color channel lies within [0, 255].

        Args:
            value (tuple[int, int, int]): RGB channel triplet.

        Returns:
            tuple[int, int, int]: Validated RGB triplet.
        """
        for channel in value:
            if channel < 0 or channel > 255:
                raise ValueError("'rgb' channels must be integers in [0, 255].")
        return value

    @model_validator(mode="after")
    def validate_nutrition_bounds(self) -> "TerrainCellSpec":
        """
        Ensure initial_nutrition does not exceed max_nutrition.

        Returns:
            TerrainCellSpec: Validated terrain cell specification.
        """
        if self.initial_nutrition > self.max_nutrition:
            raise ValueError(
                "'initial_nutrition' must be less than or equal to 'max_nutrition'."
            )
        return self


class MapConfig(BaseModel):
    """Map configuration supporting PNG image palettes and uniform grids."""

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
    terrains: list[TerrainCellSpec] = Field(
        min_length=1,
        description="Available terrain definitions for the map.",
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
                    f"'default_terrain' '{self.default_terrain}' is not defined in terrains."
                )

        return self


class TerrainGrid(BaseModel):
    """Runtime vectorized 2D terrain grid indexed consistently as [y, x]."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    width: int = Field(ge=1, description="Grid width along the horizontal x-axis.")
    height: int = Field(ge=1, description="Grid height along the vertical y-axis.")
    terrain_names: list[str] = Field(description="Index-to-name terrain lookup table.")
    terrain_rgb: np.ndarray = Field(
        description="Float32 RGB palette of shape (num_terrains, 3) in [0.0, 1.0].",
    )
    type_grid: np.ndarray = Field(
        description="Int16 terrain index grid of shape (height, width).",
    )
    nutrition_grid: np.ndarray = Field(
        description="Float32 current nutrition grid of shape (height, width).",
    )
    max_nutrition_grid: np.ndarray = Field(
        description="Float32 maximum nutrition grid of shape (height, width).",
    )
    regeneration_grid: np.ndarray = Field(
        description="Float32 per-turn regeneration grid of shape (height, width).",
    )
    mobility_grid: np.ndarray = Field(
        description="Float32 movement multiplier grid of shape (height, width).",
    )
