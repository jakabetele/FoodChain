"""Tier-1 vectorized Utility Steering and Correlated Random Walk policy backend."""

import numpy as np

from foodchain.schema.genetics import GenomeIndex
from foodchain.schema.population import (
    NUM_ACTIONS,
    ActionIndex,
    ObservationIndex,
)
from foodchain.utils.custom_logging import get_logger

logger = get_logger()


class UtilitySteeringPolicy:
    """State-weighted steering policy combining CRW exploration with ecological drives."""

    def decide(
        self,
        observations: np.ndarray,
        headings: np.ndarray,
        species_ids: np.ndarray,
        genome: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Compute vectorized steering, throttle, and intent actions from observations.

        Args:
            observations (np.ndarray): Float32 array of shape (N, NUM_OBSERVATIONS).
            headings (np.ndarray): Current float32 headings in radians of shape (N,).
            species_ids (np.ndarray): Int16 species indices of shape (N,).
            genome (np.ndarray): Float32 genome matrix of shape (N, NUM_GENES).
            rng (np.random.Generator): NumPy random generator for CRW heading noise.

        Returns:
            np.ndarray: Float32 action tensor of shape (N, NUM_ACTIONS).
        """
        del species_ids
        num_agents = observations.shape[0]
        actions = np.zeros((num_agents, NUM_ACTIONS), dtype=np.float32)
        if num_agents == 0:
            return actions

        energy_ratio = observations[:, ObservationIndex.ENERGY_RATIO]
        hydration_ratio = observations[:, ObservationIndex.HYDRATION_RATIO]
        bio_gx = observations[:, ObservationIndex.BIOMASS_GRAD_X]
        bio_gy = observations[:, ObservationIndex.BIOMASS_GRAD_Y]
        water_x = observations[:, ObservationIndex.WATER_DIR_X]
        water_y = observations[:, ObservationIndex.WATER_DIR_Y]
        prey_x = observations[:, ObservationIndex.PREY_DIR_X]
        prey_y = observations[:, ObservationIndex.PREY_DIR_Y]
        pred_x = observations[:, ObservationIndex.PRED_DIR_X]
        pred_y = observations[:, ObservationIndex.PRED_DIR_Y]
        mate_x = observations[:, ObservationIndex.MATE_DIR_X]
        mate_y = observations[:, ObservationIndex.MATE_DIR_Y]
        social_x = observations[:, ObservationIndex.SOCIAL_DIR_X]
        social_y = observations[:, ObservationIndex.SOCIAL_DIR_Y]
        obs_x = observations[:, ObservationIndex.OBS_GRAD_X]
        obs_y = observations[:, ObservationIndex.OBS_GRAD_Y]

        gregariousness = genome[:, GenomeIndex.GREGARIOUSNESS]
        risk_tolerance = genome[:, GenomeIndex.RISK_TOLERANCE]

        # Correlated random walk baseline preserves momentum with smooth angular noise.
        crw_noise = np.asarray(
            rng.normal(0.0, 0.35, size=num_agents), dtype=np.float32
        )
        crw_angle = headings + crw_noise
        vx = np.float32(0.85) * np.cos(crw_angle)
        vy = np.float32(0.85) * np.sin(crw_angle)

        # Physiological urgencies smoothly ramp up as reserves deplete.
        thirst_w = np.square(1.0 - hydration_ratio) * np.float32(4.0)
        hunger_w = np.power(np.maximum(0.0, 1.0 - energy_ratio), 1.5) * np.float32(3.2)
        fear_w = (np.float32(1.25) - risk_tolerance) * np.float32(4.8)
        mate_w = np.where(
            (energy_ratio > 0.45) & (hydration_ratio > 0.4),
            np.float32(1.5),
            np.float32(0.0),
        )
        social_w = gregariousness * np.float32(1.1)

        vx = (
            vx
            + thirst_w * water_x
            + hunger_w * (np.float32(1.6) * prey_x + np.float32(1.1) * bio_gx)
            - fear_w * pred_x
            + mate_w * mate_x
            + social_w * social_x
            + np.float32(2.2) * obs_x
        )
        vy = (
            vy
            + thirst_w * water_y
            + hunger_w * (np.float32(1.6) * prey_y + np.float32(1.1) * bio_gy)
            - fear_w * pred_y
            + mate_w * mate_y
            + social_w * social_y
            + np.float32(2.2) * obs_y
        )

        target_heading = np.arctan2(vy, vx).astype(np.float32)
        raw_delta = target_heading - headings
        delta_heading = np.arctan2(np.sin(raw_delta), np.cos(raw_delta)).astype(
            np.float32
        )

        # Sprint when fleeing predators, chasing prey, or severely dehydrated/starving.
        pred_present = (np.abs(pred_x) + np.abs(pred_y)) > 1e-4
        prey_present = (np.abs(prey_x) + np.abs(prey_y)) > 1e-4
        throttle = np.full(num_agents, 0.48, dtype=np.float32)
        throttle = np.maximum(throttle, np.clip(thirst_w * 0.3, 0.0, 0.92))
        throttle = np.maximum(throttle, np.clip(hunger_w * 0.28, 0.0, 0.9))
        throttle = np.where(prey_present, np.maximum(throttle, 0.85), throttle)
        throttle = np.where(pred_present, np.maximum(throttle, 0.95), throttle)

        intent = np.clip(
            np.float32(0.35) + np.float32(0.65) * (1.0 - energy_ratio),
            0.0,
            1.0,
        ).astype(np.float32)

        actions[:, ActionIndex.DELTA_HEADING] = delta_heading
        actions[:, ActionIndex.SPEED_THROTTLE] = np.clip(throttle, 0.0, 1.0)
        actions[:, ActionIndex.INTENT] = intent
        return actions
