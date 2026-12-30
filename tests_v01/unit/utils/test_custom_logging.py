"""Unit tests for foodchain.utils.custom_logging and foodchain.utils.schema."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from foodchain_v01.utils.custom_logging import get_logger, reset_logger
from foodchain_v01.utils.schema import LoggerConfig, LoggerSchema, TracerConfig, TracerSchema


class TestCustomLogging:
    """Unit tests for get_logger and reset_logger."""

    def test_creates_stdout_and_file_handlers_without_duplication(
        self, tmp_path: Path
    ) -> None:
        """Repeated get_logger calls for the same dir should not duplicate handlers."""
        # GIVEN a unique logger name and isolated temporary log directory
        logger_name = "test_foodchain_custom_logger"
        try:
            # WHEN retrieving the logger twice for the same directory
            first = get_logger(
                logger_dir=tmp_path,
                logger_name=logger_name,
                level=logging.INFO,
            )
            second = get_logger(
                logger_dir=tmp_path,
                logger_name=logger_name,
                level=logging.DEBUG,
            )

            # THEN both return the same logger with 1 stdout + 1 file handler updated to DEBUG
            assert first is second
            assert len(first.handlers) == 2
            assert first.level == logging.DEBUG
            assert all(h.level == logging.DEBUG for h in first.handlers)
            log_files = list(tmp_path.glob(f"{logger_name}_*.log"))
            assert len(log_files) == 1
        finally:
            reset_logger(logger_name)

    def test_rotating_file_handler_attached_when_rotate_true(
        self, tmp_path: Path
    ) -> None:
        """Passing rotate=True should attach a RotatingFileHandler."""
        # GIVEN a unique logger name and rotate=True
        logger_name = "test_foodchain_rotating_logger"
        try:
            # WHEN initializing the logger with rotation enabled
            logger = get_logger(
                logger_dir=tmp_path,
                logger_name=logger_name,
                rotate=True,
                stdout=False,
            )

            # THEN a single RotatingFileHandler is attached
            assert len(logger.handlers) == 1
            assert isinstance(logger.handlers[0], RotatingFileHandler)
        finally:
            reset_logger(logger_name)

    def test_databricks_environment_uses_stream_handler_without_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When DATABRICKS_RUNTIME_VERSION is set, no local log file should be created."""
        # GIVEN a simulated Databricks runtime environment
        logger_name = "test_foodchain_databricks_logger"
        monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
        try:
            # WHEN requesting a logger with stdout=False
            logger = get_logger(
                logger_dir=tmp_path,
                logger_name=logger_name,
                stdout=False,
            )

            # THEN a stream handler is attached and no local log files are written
            assert len(logger.handlers) == 1
            assert isinstance(logger.handlers[0], logging.StreamHandler)
            assert list(tmp_path.glob("*.log")) == []
        finally:
            reset_logger(logger_name)

    def test_reset_logger_closes_and_removes_handlers(self, tmp_path: Path) -> None:
        """reset_logger should detach handlers and remove the logger from the manager."""
        # GIVEN an initialized logger with active handlers
        logger_name = "test_foodchain_reset_logger"
        logger = get_logger(logger_dir=tmp_path, logger_name=logger_name)
        assert len(logger.handlers) >= 1

        # WHEN resetting the logger
        result = reset_logger(logger_name)

        # THEN reset succeeds, handlers are cleared, and loggerDict entry is removed
        assert result is True
        assert logger.handlers == []
        assert logger_name not in logging.Logger.manager.loggerDict


class TestLoggingAndTracingSchemas:
    """Unit tests for LoggerConfig, LoggerSchema, TracerConfig, and TracerSchema."""

    def test_logger_config_validates_existing_and_missing_dirs(
        self, tmp_path: Path
    ) -> None:
        """LoggerConfig should preserve an existing directory and return a Path."""
        # GIVEN an existing directory path
        existing_dir = tmp_path / "custom_logs"
        existing_dir.mkdir()

        # WHEN instantiating LoggerConfig with str path and None
        cfg_existing = LoggerConfig(logger_dir=str(existing_dir))
        cfg_default = LoggerConfig(logger_dir=None)

        # THEN existing path is returned as Path and None resolves to default logs dir
        assert cfg_existing.logger_dir == existing_dir
        assert isinstance(cfg_default.logger_dir, Path)
        assert LoggerSchema.get_logger_dir().is_dir()

    def test_tracer_config_creates_custom_directory(self, tmp_path: Path) -> None:
        """TracerConfig should create a custom tracer_dir when it does not exist yet."""
        # GIVEN a non-existent custom trace directory path
        custom_traces = tmp_path / "custom_traces"

        # WHEN instantiating TracerConfig
        cfg = TracerConfig(tracer_dir=str(custom_traces))

        # THEN directory is created on disk and returned as a Path
        assert cfg.tracer_dir == custom_traces
        assert custom_traces.is_dir()
        assert TracerSchema.csv_header.startswith("timestamp,")
