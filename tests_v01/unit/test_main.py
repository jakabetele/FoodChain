"""Unit tests for foodchain.main CLI entry point."""

import logging
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

import foodchain_v01.main as main_module
from foodchain_v01.schema.simulation import FoodChainConfig, SimulationResult, StopReason
from foodchain_v01.utils.custom_logging import get_logger


class TestCliParserAndMain:
    """Unit tests for CLI argument parsing and main() execution."""

    def test_main_invokes_run_with_cli_overrides(
        self,
        repo_root: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        """main() should parse CLI flags, apply overrides, and return exit code 0."""
        # GIVEN a spy substituted for main_module.run via monkeypatch
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        fake_result = SimulationResult(
            snapshots=[],
            species_colors={"lion": "orange"},
            steps_executed=3,
            stop_reason=StopReason.MAX_STEPS,
            final_species_counts={"lion": 4},
        )
        run_spy = mocker.Mock(
            return_value=(fake_result, [tmp_path / "test_sim.mp4"])
        )
        monkeypatch.setattr(main_module, "run", run_spy)

        # WHEN invoking main() with CLI arguments
        try:
            exit_code = main_module.main(
                [
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(tmp_path),
                    "--steps",
                    "3",
                    "--seed",
                    "77",
                    "--csv",
                    "--gif",
                    "--log-level",
                    "WARNING",
                ]
            )
        finally:
            get_logger(level=logging.INFO)

        # THEN exit code is 0 and run() received the overridden config
        assert exit_code == 0
        assert run_spy.call_count == 1
        passed_config: FoodChainConfig = run_spy.call_args.args[0]
        assert passed_config.simulation.max_steps == 3
        assert passed_config.simulation.seed == 77
        assert passed_config.render.output_dir == tmp_path
        assert passed_config.render.export_csv is True
        assert passed_config.render.also_export_gif is True

    def test_main_returns_nonzero_when_config_missing(self, tmp_path: Path) -> None:
        """main() should return exit code 1 when the config file does not exist."""
        # GIVEN a non-existent configuration path
        missing = tmp_path / "nope.yaml"

        # WHEN invoking main()
        exit_code = main_module.main(["--config", str(missing)])

        # THEN main returns exit code 1 without raising an uncaught exception
        assert exit_code == 1

    def test_main_returns_nonzero_on_invalid_steps_override(
        self, repo_root: Path
    ) -> None:
        """main() should return exit code 1 when --steps violates schema validation."""
        # GIVEN a valid config path paired with invalid --steps 0
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"

        # WHEN invoking main()
        exit_code = main_module.main(["--config", str(config_path), "--steps", "0"])

        # THEN main returns exit code 1
        assert exit_code == 1

    def test_main_propagates_argparse_error_on_unknown_flag(self) -> None:
        """Unknown CLI flags should trigger argparse SystemExit with status 2."""
        # GIVEN an unsupported CLI argument

        # WHEN / THEN parsing raises SystemExit with code 2
        with pytest.raises(SystemExit) as exc_info:
            main_module.main(["--definitely-not-a-flag"])
        assert exc_info.value.code == 2
