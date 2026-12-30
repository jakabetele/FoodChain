"""End-to-end subprocess tests for the installed foodchain CLI command."""

import subprocess
from pathlib import Path

import imageio.v3 as iio


class TestFoodChainCliE2E:
    """End-to-end CLI verification using the installed .venv executable."""

    def test_cli_generates_mp4_video_and_csv_from_yaml(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Running foodchain in a subprocess should exit 0 and emit a readable MP4."""
        # GIVEN the minimal test YAML config and an isolated output directory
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
                "3",
                "--seed",
                "42",
                "--csv",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        # THEN CLI exits 0, logs start/end of turns, and emits MP4 + CSVs
        assert completed.returncode == 0, completed.stderr
        assert "Turn 1 / 3 started" in completed.stdout
        assert "Turn 3 / 3 finished" in completed.stdout
        mp4_path = tmp_path / "test_sim.mp4"
        pop_csv = tmp_path / "test_sim_population.csv"
        animals_csv = tmp_path / "test_sim_animals.csv"
        assert mp4_path.is_file()
        assert pop_csv.is_file()
        assert animals_csv.is_file()
        assert len(list(iio.imiter(mp4_path))) == 4

    def test_cli_runs_with_bundled_default_config_and_map_v02(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Running foodchain with default config on map_v02.png should emit a video."""
        # GIVEN the default bundled config and real multi-terrain map_v02.png

        # WHEN running a 2-step CLI session into tmp_path
        completed = subprocess.run(
            [
                str(cli_executable),
                "--map",
                str(repo_root / "data" / "map_v02.png"),
                "--output-dir",
                str(tmp_path),
                "--steps",
                "2",
                "--seed",
                "7",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )

        # THEN CLI exits 0 and writes a readable 3-frame simulation.mp4
        assert completed.returncode == 0, completed.stderr
        mp4_path = tmp_path / "simulation.mp4"
        assert mp4_path.is_file()
        assert len(list(iio.imiter(mp4_path))) == 3

    def test_cli_returns_nonzero_for_missing_config(
        self,
        cli_executable: Path,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """Passing a missing config path to foodchain should exit non-zero cleanly."""
        # GIVEN a path to a missing YAML file
        missing_config = tmp_path / "missing.yaml"

        # WHEN running the CLI
        completed = subprocess.run(
            [str(cli_executable), "--config", str(missing_config)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        # THEN process exits with code 1 and logs a clear error message
        assert completed.returncode == 1
        assert "Configuration file not found" in completed.stdout
