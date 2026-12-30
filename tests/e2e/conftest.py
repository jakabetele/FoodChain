"""End-to-end CLI test fixtures for FoodChain v2."""

import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def cli_executable() -> Path:
    """
    Locate the installed foodchain console script inside the active virtual environment.

    Returns:
        Path: Path to the installed foodchain CLI executable.
    """
    scripts_dir = Path(sys.executable).resolve().parent
    for candidate in (scripts_dir / "foodchain.exe", scripts_dir / "foodchain"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Installed 'foodchain' executable not found under '{scripts_dir}'."
    )
