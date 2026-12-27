"""Integration fixtures with deterministic teardown."""

from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def integration_context(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[dict[str, Any], None, None]:
    """
    Create an isolated integration context and clean up resources on exit.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Yields:
        dict[str, Any]: Context dictionary with workspace paths and handles.
    """
    work_dir: Path = tmp_path_factory.mktemp("integration_run")

    try:
        yield {"work_dir": work_dir}
    finally:
        # Clean up any external tables, remote artifacts, or side-effect files here.
        pass
