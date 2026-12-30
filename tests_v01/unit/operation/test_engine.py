"""Unit tests for foodchain.operation.engine."""

import logging
from pathlib import Path

from pytest_mock import MockerFixture

import foodchain_v01.operation.engine as engine_module
from foodchain_v01.operation.config_loader import apply_cli_overrides, load_config
from foodchain_v01.operation.engine import run_simulation
from foodchain_v01.schema.simulation import RunMode, StopReason


class TestRunSimulation:
    """Unit tests for the multi-turn run_simulation orchestrator."""

    def test_seeded_limited_simulation_is_reproducible(self, repo_root: Path) -> None:
        """Two runs with the same config and seed should produce identical trajectories."""
        # GIVEN the minimal test configuration with fixed seed=123 and 5 steps
        config = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )

        # WHEN executing run_simulation twice
        result_a, _ = run_simulation(config)
        result_b, _ = run_simulation(config)

        # THEN snapshots, counts, and animal coordinates match identically
        assert result_a.steps_executed == 5
        assert result_a.stop_reason == StopReason.MAX_STEPS
        assert len(result_a.snapshots) == 6  # step 0 through step 5
        assert result_a.final_species_counts == result_b.final_species_counts
        for snap_a, snap_b in zip(result_a.snapshots, result_b.snapshots, strict=True):
            assert snap_a.species_counts == snap_b.species_counts
            assert snap_a.animal_x.tolist() == snap_b.animal_x.tolist()
            assert snap_a.animal_y.tolist() == snap_b.animal_y.tolist()

    def test_global_extinction_stops_early(self, repo_root: Path) -> None:
        """Simulation should stop early with GLOBAL_EXTINCTION when all animals die."""
        # GIVEN a config where all animals have life_expectancy mean=1, std=0
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        for pop in payload["populations"]:
            pop["species"]["life_expectancy"] = {"mean": 1.0, "std": 0.0}
            pop["species"]["fertility"]["probability"] = 0.0
        payload["simulation"]["max_steps"] = 10
        config = base.__class__.model_validate(payload)

        # WHEN running the simulation
        result, _ = run_simulation(config)

        # THEN it terminates on step 1 due to global extinction
        assert result.stop_reason == StopReason.GLOBAL_EXTINCTION
        assert result.steps_executed == 1
        assert all(count == 0 for count in result.final_species_counts.values())

    def test_endless_mode_stops_when_species_drop_below_threshold(
        self, repo_root: Path
    ) -> None:
        """Endless mode should stop with MIN_SPECIES_REACHED when diversity drops."""
        # GIVEN endless mode with min_species=2 where lions die after 1 turn
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        for pop in payload["populations"]:
            if pop["species"]["name"] == "lion":
                pop["species"]["life_expectancy"] = {"mean": 1.0, "std": 0.0}
                pop["species"]["fertility"]["probability"] = 0.0
            else:
                pop["species"]["life_expectancy"] = {"mean": 20.0, "std": 0.0}
        payload["simulation"]["run_mode"] = RunMode.ENDLESS
        payload["simulation"]["min_species"] = 2
        payload["simulation"]["max_steps"] = 15
        config = base.__class__.model_validate(payload)

        # WHEN running the simulation in endless mode
        result, _ = run_simulation(config)

        # THEN simulation stops early once lions go extinct leaving 1 species
        assert result.stop_reason == StopReason.MIN_SPECIES_REACHED
        assert result.steps_executed == 1
        assert result.final_species_counts["lion"] == 0
        assert result.final_species_counts["rabbit"] > 0

    def test_endless_mode_respects_max_steps_ceiling(self, repo_root: Path) -> None:
        """Endless mode should honor max_steps as a safety cap if diversity stays high."""
        # GIVEN endless mode with min_species=1 and long-lived animals, capped at 3 steps
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(
            base,
            run_mode=RunMode.ENDLESS,
            steps=3,
            seed=42,
        )
        payload = config.model_dump()
        payload["simulation"]["min_species"] = 1
        for pop in payload["populations"]:
            pop["species"]["life_expectancy"] = {"mean": 50.0, "std": 0.0}
        config = base.__class__.model_validate(payload)

        # WHEN running the simulation
        result, _ = run_simulation(config)

        # THEN it stops cleanly at step 3 with MAX_STEPS
        assert result.steps_executed == 3
        assert result.stop_reason == StopReason.MAX_STEPS

    def test_logs_start_and_end_of_every_turn(
        self,
        repo_root: Path,
        mocker: MockerFixture,
    ) -> None:
        """run_simulation should emit INFO logs for the start and end of every turn."""
        # GIVEN a 3-step minimal config and a spy on engine_module.logger.info
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        config = apply_cli_overrides(base, steps=3, seed=42)
        info_spy = mocker.spy(engine_module.logger, "info")

        # WHEN running the 3-turn simulation
        run_simulation(config)

        # THEN INFO logs contain both start and end entries for turns 1, 2, and 3
        messages = [
            call.args[0] % call.args[1:] if len(call.args) > 1 else str(call.args[0])
            for call in info_spy.call_args_list
        ]
        for turn in (1, 2, 3):
            assert any(
                f"Turn {turn}" in msg and "started" in msg.lower() for msg in messages
            )
            assert any(
                f"Turn {turn}" in msg and "finished" in msg.lower() for msg in messages
            )
        assert isinstance(engine_module.logger, logging.Logger)
