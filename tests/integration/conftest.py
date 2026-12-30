"""Integration test fixtures with deterministic teardown for FoodChain v2."""

import shutil
from collections.abc import Generator
from pathlib import Path

import pytest


@pytest.fixture
def integration_output_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[Path, None, None]:
    """
    Create an isolated output directory and guarantee cleanup after each test.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Yields:
        Path: Temporary output directory cleaned up on teardown.
    """
    out_dir = tmp_path_factory.mktemp("foodchain_v2_integration")
    try:
        yield out_dir
    finally:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
