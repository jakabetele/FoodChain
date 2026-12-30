"""Unit tests for foodchain.operation.engine (v2 SoA multi-turn orchestrator)."""

import logging
from pathlib import Path

from pytest_mock import MockerFixture

import foodchain.operation.engine as engine_module
from foodchain.operation.config_loader import apply_cli_overrides, load_config
from foodchain.operation.engine import run_simulation
from foodchain.schema.simulation import RunMode, StopReason


class TestSimulationEngineV2:
    """Unit tests for the v2 run_simulation orchestrator."""

    def test_seeded_run_is_reproducible_and_tracks_trait_metrics(
        self, repo_root: Path
    ) -> None:
        """Two runs with the same seed should emit identical epoch metrics and traits."""
        # GIVEN the minimal v2 YAML config with fixed seed=123
        cfg = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )

        # WHEN executing run_simulation twice
        res_a, _, _ = run_simulation(cfg)
        res_b, _, _ = run_simulation(cfg)

        # THEN step count, stop reason, counts, and mean traits match bit-for-bit
        assert res_a.steps_executed == 6
        assert res_a.stop_reason == StopReason.MAX_STEPS
        assert len(res_a.metrics) == 7
        assert res_a.final_species_counts == res_b.final_species_counts
        for m_a, m_b in zip(res_a.metrics, res_b.metrics, strict=True):
            assert m_a.species_counts == m_b.species_counts
            assert m_a.mean_traits == m_b.mean_traits

    def test_streaming_render_callback_honors_render_stride_and_final_turn(
        self, repo_root: Path
    ) -> None:
        """on_render_epoch should fire at step 0, multiples of stride, and final step."""
        # GIVEN a 5-step config with render_stride=2
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(base, steps=5, render_stride=2, seed=7)
        captured_steps: list[int] = []

        # WHEN running with a streaming render callback
        run_simulation(
            cfg,
            on_render_epoch=lambda step, _p, _w, _m: captured_steps.append(step),
        )

        # THEN callback received step 0, 2, 4, and final step 5
        assert captured_steps == [0, 2, 4, 5]

    def test_logs_start_and_end_of_every_turn_via_custom_logging(
        self,
        repo_root: Path,
        mocker: MockerFixture,
    ) -> None:
        """run_simulation should emit INFO logs for the start and end of every turn."""
        # GIVEN a 3-step config and a spy on engine_module.logger.info
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(base, steps=3, seed=42)
        info_spy = mocker.spy(engine_module.logger, "info")

        # WHEN running 3 turns
        run_simulation(cfg)

        # THEN start and end INFO messages appear for turns 1, 2, and 3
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

    def test_endless_mode_stops_on_species_collapse_or_global_extinction(
        self, repo_root: Path
    ) -> None:
        """Simulation should stop early when severe metabolic drain wipes out species."""
        # GIVEN an endless-mode config with extreme basal burn so all species starve fast
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        payload = base.model_dump()
        payload["simulation"]["run_mode"] = RunMode.ENDLESS
        payload["simulation"]["max_steps"] = 20
        payload["simulation"]["min_species"] = 2
        payload["simulation"]["metabolism"]["basal_energy_coeff"] = 500.0
        cfg = base.__class__.model_validate(payload)

        # WHEN running the simulation
        result, _, _ = run_simulation(cfg)

        # THEN it terminates on turn 1 with GLOBAL_EXTINCTION
        assert result.steps_executed == 1
        assert result.stop_reason == StopReason.GLOBAL_EXTINCTION
        assert all(cnt == 0 for cnt in result.final_species_counts.values())

    def test_replay_capture_returns_compact_numpy_archive_when_enabled(
        self, repo_root: Path
    ) -> None:
        """Enabling export_replay should collect step-indexed position/species arrays."""
        # GIVEN a 3-step config with export_replay=True
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(base, steps=3, export_replay=True, seed=11)

        # WHEN executing run_simulation
        _, _, replay = run_simulation(cfg)

        # THEN replay dict contains compact arrays for all 4 recorded steps
        assert replay is not None
        assert "step_offsets" in replay
        assert "pos_x" in replay
        assert "pos_y" in replay
        assert "species_id" in replay
        assert len(replay["step_offsets"]) == 5  # 4 steps -> 5 prefix offsets
