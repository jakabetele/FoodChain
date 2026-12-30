"""Pydantic contracts for SoA population tensors and fixed policy I/O indices."""

from enum import IntEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from foodchain.schema.genetics import NUM_GENES


class Sex(IntEnum):
    """Compact integer biological sex encoding for SoA population arrays."""

    MALE = 0
    FEMALE = 1


class ObservationIndex(IntEnum):
    """Fixed 19-feature normalized observation tensor columns for policies."""

    ENERGY_RATIO = 0
    HYDRATION_RATIO = 1
    HEALTH = 2
    AGE_RATIO = 3
    LOCAL_BIOMASS = 4
    BIOMASS_GRAD_X = 5
    BIOMASS_GRAD_Y = 6
    WATER_DIR_X = 7
    WATER_DIR_Y = 8
    PREY_DIR_X = 9
    PREY_DIR_Y = 10
    PRED_DIR_X = 11
    PRED_DIR_Y = 12
    MATE_DIR_X = 13
    MATE_DIR_Y = 14
    SOCIAL_DIR_X = 15
    SOCIAL_DIR_Y = 16
    OBS_GRAD_X = 17
    OBS_GRAD_Y = 18


NUM_OBSERVATIONS: int = len(ObservationIndex)


class ActionIndex(IntEnum):
    """Fixed 3-column continuous action tensor emitted by any PolicyBackend."""

    DELTA_HEADING = 0
    SPEED_THROTTLE = 1
    INTENT = 2


NUM_ACTIONS: int = len(ActionIndex)


class PopulationSoA(BaseModel):
    """Contiguous Structure-of-Arrays (SoA) container for all simulated animals."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    count: int = Field(default=0, ge=0, description="Number of active slots [0:count].")
    capacity: int = Field(ge=1, description="Allocated buffer capacity across all arrays.")
    pos_x: np.ndarray = Field(description="Float32 continuous x-coordinates of shape (C,).")
    pos_y: np.ndarray = Field(description="Float32 continuous y-coordinates of shape (C,).")
    heading: np.ndarray = Field(description="Float32 heading radians of shape (C,).")
    species_id: np.ndarray = Field(description="Int16 species indices of shape (C,).")
    sex: np.ndarray = Field(description="Uint8 biological sex codes of shape (C,).")
    alive: np.ndarray = Field(description="Bool liveness mask of shape (C,).")
    age: np.ndarray = Field(description="Int32 age in turns of shape (C,).")
    cooldown: np.ndarray = Field(description="Int32 remaining breeding cooldown (C,).")
    energy: np.ndarray = Field(description="Float32 current energy (EU) of shape (C,).")
    max_energy: np.ndarray = Field(description="Float32 max energy capacity (C,).")
    hydration: np.ndarray = Field(description="Float32 current hydration (HU) (C,).")
    max_hydration: np.ndarray = Field(description="Float32 max hydration capacity (C,).")
    health: np.ndarray = Field(description="Float32 normalized health in [0, 1] (C,).")
    experience: np.ndarray = Field(description="Float32 accumulated life experience (C,).")
    genome: np.ndarray = Field(
        description="Float32 heritable gene matrix of shape (C, NUM_GENES).",
    )

    @classmethod
    def allocate(cls, capacity: int) -> "PopulationSoA":
        """
        Allocate an empty, zero-initialized PopulationSoA buffer of given capacity.

        Args:
            capacity (int): Initial slot capacity (>= 1) for all SoA arrays.

        Returns:
            PopulationSoA: Pre-allocated contiguous population tensor container.
        """
        alloc_cap = max(1, int(capacity))
        return cls(
            count=0,
            capacity=alloc_cap,
            pos_x=np.zeros(alloc_cap, dtype=np.float32),
            pos_y=np.zeros(alloc_cap, dtype=np.float32),
            heading=np.zeros(alloc_cap, dtype=np.float32),
            species_id=np.zeros(alloc_cap, dtype=np.int16),
            sex=np.zeros(alloc_cap, dtype=np.uint8),
            alive=np.zeros(alloc_cap, dtype=np.bool_),
            age=np.zeros(alloc_cap, dtype=np.int32),
            cooldown=np.zeros(alloc_cap, dtype=np.int32),
            energy=np.zeros(alloc_cap, dtype=np.float32),
            max_energy=np.ones(alloc_cap, dtype=np.float32),
            hydration=np.zeros(alloc_cap, dtype=np.float32),
            max_hydration=np.ones(alloc_cap, dtype=np.float32),
            health=np.ones(alloc_cap, dtype=np.float32),
            experience=np.zeros(alloc_cap, dtype=np.float32),
            genome=np.zeros((alloc_cap, NUM_GENES), dtype=np.float32),
        )
