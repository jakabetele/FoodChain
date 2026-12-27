"""End-to-end CLI test fixtures."""

import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def cli_executable() -> Path:
    """
    Locate the installed foodchain console script inside the active virtual environment.

    Returns:
        Path: Path to the foodchain CLI executable in the current Python environment.
    """
    scripts_dir = Path(sys.executable).resolve().parent
    candidates = [scripts_dir / "foodchain.exe", scripts_dir / "foodchain"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Installed 'foodchain' executable not found under '{scripts_dir}'."
    )
