"""Protocol contract for pluggable agent decision policies (Utility, NeuroEvo, MARL)."""

from typing import Protocol

import numpy as np


class PolicyBackend(Protocol):
    """Contract mapping normalized observations to continuous steering actions."""

    def decide(
        self,
        observations: np.ndarray,
        headings: np.ndarray,
        species_ids: np.ndarray,
        genome: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Compute continuous movement and engagement actions for all active animals.

        Args:
            observations (np.ndarray): Float32 array of shape (N, NUM_OBSERVATIONS).
            headings (np.ndarray): Current float32 headings in radians of shape (N,).
            species_ids (np.ndarray): Int16 species indices of shape (N,).
            genome (np.ndarray): Float32 genome matrix of shape (N, NUM_GENES).
            rng (np.random.Generator): NumPy random generator for exploration noise.

        Returns:
            np.ndarray: Float32 action tensor of shape (N, NUM_ACTIONS).
        """
        ...
