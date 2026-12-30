"""Unit tests for foodchain.main v2 CLI entry point."""

import logging
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

import foodchain.main as main_module
from foodchain.schema.simulation import FoodChainConfig, SimulationResult, StopReason
from foodchain.utils.custom_logging import get_logger


class TestCliMainV2:
    """Unit tests for v2 CLI parsing, overrides, and exit codes."""

    def test_main_passes_overridden_v2_config_to_run(
        self,
        repo_root: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        """main() should forward CLI overrides to run() and return exit code 0."""
        # GIVEN a spy substituted for main_module.run via monkeypatch
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        fake_res = SimulationResult(
            metrics=[],
            species_colors={"lion": (255, 140, 0)},
            steps_executed=4,
            stop_reason=StopReason.MAX_STEPS,
            final_species_counts={"lion": 6},
        )
        run_spy = mocker.Mock(return_value=(fake_res, [tmp_path / "test_sim.mp4"]))
        monkeypatch.setattr(main_module, "run", run_spy)

        # WHEN invoking main() with v2 CLI flags
        try:
            code = main_module.main(
                [
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(tmp_path),
                    "--steps",
                    "4",
                    "--seed",
                    "99",
                    "--render-stride",
                    "2",
                    "--gif",
                    "--csv",
                    "--replay",
                    "--no-dashboard",
                    "--log-level",
                    "WARNING",
                ]
            )
        finally:
            get_logger(level=logging.INFO)

        # THEN exit code is 0 and run() received all parsed overrides
        assert code == 0
        assert run_spy.call_count == 1
        passed: FoodChainConfig = run_spy.call_args.args[0]
        assert passed.simulation.max_steps == 4
        assert passed.simulation.seed == 99
        assert passed.render.render_stride == 2
        assert passed.render.also_export_gif is True
        assert passed.render.export_csv is True
        assert passed.render.export_replay is True
        assert passed.render.analytics_dashboard is False

    def test_main_returns_exit_code_one_on_missing_config(self, tmp_path: Path) -> None:
        """Missing YAML path should log an error and return exit code 1."""
        # GIVEN a missing YAML config path
        missing = tmp_path / "missing.yaml"

        # WHEN invoking main()
        code = main_module.main(["--config", str(missing)])

        # THEN exit code is 1
        assert code == 1

    def test_main_returns_exit_code_one_on_validation_error(
        self, repo_root: Path
    ) -> None:
        """Invalid --steps 0 override should fail validation and return exit code 1."""
        # GIVEN a valid YAML path with invalid --steps 0
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"

        # WHEN invoking main()
        code = main_module.main(["--config", str(config_path), "--steps", "0"])

        # THEN exit code is 1
        assert code == 1
