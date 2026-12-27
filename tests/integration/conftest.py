"""Integration test fixtures with deterministic teardown."""

import shutil
from collections.abc import Generator
from pathlib import Path

import pytest


@pytest.fixture
def integration_output_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[Path, None, None]:
    """
    Provide an isolated integration output directory with guaranteed cleanup.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Yields:
        Path: Temporary output directory cleaned up after the test finishes.
    """
    out_dir = tmp_path_factory.mktemp("foodchain_integration")
    try:
        yield out_dir
    finally:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
