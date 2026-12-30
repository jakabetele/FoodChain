"""Unit tests for foodchain.schema.population."""

import numpy as np

from foodchain.schema.genetics import NUM_GENES
from foodchain.schema.population import (
    NUM_ACTIONS,
    NUM_OBSERVATIONS,
    ActionIndex,
    ObservationIndex,
    PopulationSoA,
    Sex,
)


class TestPopulationSoASchema:
    """Unit tests for PopulationSoA and fixed tensor index enums."""

    def test_enum_dimensions_are_contiguous(self) -> None:
        """ObservationIndex, ActionIndex, and Sex should have contiguous indices."""
        # GIVEN the fixed tensor column enums

        # WHEN extracting integer indices
        obs_ids = [int(col) for col in ObservationIndex]
        act_ids = [int(col) for col in ActionIndex]

        # THEN observation and action enums are contiguous and match constants
        assert obs_ids == list(range(NUM_OBSERVATIONS))
        assert act_ids == list(range(NUM_ACTIONS))
        assert int(Sex.MALE) == 0
        assert int(Sex.FEMALE) == 1

    def test_allocate_empty_population_soa(self) -> None:
        """PopulationSoA.allocate should create aligned contiguous typed arrays."""
        # GIVEN an initial capacity of 32 slots

        # WHEN allocating an empty SoA buffer
        pop = PopulationSoA.allocate(capacity=32)

        # THEN arrays have expected shapes and dtypes
        assert pop.count == 0
        assert pop.capacity == 32
        assert pop.pos_x.shape == (32,)
        assert pop.pos_x.dtype == np.float32
        assert pop.species_id.dtype == np.int16
        assert pop.alive.dtype == np.bool_
        assert pop.genome.shape == (32, NUM_GENES)
        assert pop.genome.dtype == np.float32
