"""End-to-end subprocess tests for the installed FoodChain v2 CLI command."""

import subprocess
from pathlib import Path

import imageio.v3 as iio


class TestFoodChainV2CliE2E:
    """End-to-end CLI verification using the installed .venv executable."""

    def test_cli_generates_mp4_dashboard_csv_and_replay(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Running foodchain CLI should emit MP4, analytics PNG, CSV, NPZ, and turn logs."""
        # GIVEN the minimal test config and isolated output directory
        config_path = repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"

        # WHEN invoking the installed foodchain CLI executable
        completed = subprocess.run(
            [
                str(cli_executable),
                "--config",
                str(config_path),
                "--output-dir",
                str(tmp_path),
                "--steps",
                "4",
                "--seed",
                "42",
                "--csv",
                "--replay",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )

        # THEN CLI exits 0, logs start/end of turns, and writes all requested artifacts
        assert completed.returncode == 0, completed.stderr
        assert "Turn 1 / 4 started" in completed.stdout
        assert "Turn 4 / 4 finished" in completed.stdout
        mp4_path = tmp_path / "test_sim.mp4"
        dash_path = tmp_path / "test_sim_dashboard.png"
        csv_path = tmp_path / "test_sim_metrics.csv"
        npz_path = tmp_path / "test_sim_replay.npz"
        assert mp4_path.is_file()
        assert dash_path.is_file()
        assert csv_path.is_file()
        assert npz_path.is_file()
        assert len(list(iio.imiter(mp4_path))) == 5

    def test_cli_runs_default_config_on_map_v02(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Default v2 config on data/map_v02.png should emit a readable MP4 and dashboard."""
        # GIVEN default bundled v2 config and multi-terrain map_v02.png

        # WHEN running a 4-step session with render_stride=2
        map_v02 = repo_root / "src" / "foodchain" / "config" / "png" / "map_v02.png"
        completed = subprocess.run(
            [
                str(cli_executable),
                "--map",
                str(map_v02),
                "--output-dir",
                str(tmp_path),
                "--steps",
                "4",
                "--render-stride",
                "2",
                "--seed",
                "7",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

        # THEN CLI exits 0 and emits 3 frames (steps 0, 2, 4) plus dashboard PNG
        assert completed.returncode == 0, completed.stderr
        mp4_path = tmp_path / "simulation.mp4"
        dash_path = tmp_path / "simulation_dashboard.png"
        assert mp4_path.is_file()
        assert dash_path.is_file()
        assert len(list(iio.imiter(mp4_path))) == 3

    def test_cli_returns_nonzero_for_missing_config(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Missing YAML path should exit with code 1 and log an informative message."""
        # GIVEN a missing config path
        missing = tmp_path / "nope.yaml"

        # WHEN invoking the CLI
        completed = subprocess.run(
            [str(cli_executable), "--config", str(missing)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        # THEN exit code is 1 and stdout logs the missing file error
        assert completed.returncode == 1
        assert "Configuration file not found" in completed.stdout
