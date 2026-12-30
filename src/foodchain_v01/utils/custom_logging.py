import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from foodchain_v01.utils.schema import LoggerSchema


def reset_logger(logger_name: str) -> bool:
    """
    Drop all handlers for a given logger object.

    Args:
        logger_name(str): Name of the logger object.

    Returns:
        bool: True in case of succesfull decompisiton.
    """

    logger = logging.getLogger(logger_name)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logging.Logger.manager.loggerDict.pop(logger_name, None)

    return True


def get_logger(
    logger_dir: str | Path | None = None,
    logger_name: str | None = None,
    level: int = logging.INFO,
    rotate: bool = False,
    stdout: bool = True,
    max_bytes: int = 10_000_000,
    backup_count: int = 5,
) -> logging.Logger:
    """
    Configures and retrieves a logger for the application.

    This function sets up a singleton logger instance. The behavior of the logger
    depends on the execution environment:
    - In a Databricks environment (detected by `DATABRICKS_RUNTIME_VERSION` env var),
      it logs to the standard stream to be captured by Databricks job logs.
    - In a local environment, it logs to a timestamped file in the specified
      log directory, with optional log rotation.

    If a logger with the given name has already been configured, this function
    returns the existing instance without reconfiguring it.

    Args:
        name: The name of the logger.
        logger_dir: The directory to store log files for local execution. If None,
            a default directory is used.
        level: The logging level (e.g., `logging.INFO`).
        rotate: If True, enables rotating file handlers for local logging.
        stdout: If True, prints logged messages to standard output as well.
        max_bytes: The maximum size of a log file in bytes before rotation.
        backup_count: The number of backup log files to keep.

    Returns:
        The configured logger instance.
    """
    logger_name = logger_name or LoggerSchema.logger_name
    logger_dir = logger_dir or LoggerSchema.get_logger_dir()

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(
        LoggerSchema.logger_format, datefmt=LoggerSchema.date_format
    )

    # 1. Ensure stdout handler exists if requested
    if stdout and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        handler_stdout = logging.StreamHandler(sys.stdout)
        handler_stdout.setLevel(level)
        handler_stdout.setFormatter(fmt)
        logger.addHandler(handler_stdout)

    # 2. Databricks vs Local execution
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
            handler = logging.StreamHandler()
            handler.setLevel(level)
            handler.setFormatter(fmt)
            logger.addHandler(handler)
            logger.info("Logger '%s' initialized for Databricks job.", logger_name)
    else:
        if not isinstance(logger_dir, Path):
            logger_dir = Path(logger_dir)

        # Explicitly create the custom directory if it does not exist yet
        logger_dir.mkdir(parents=True, exist_ok=True)

        # 3. Check if we already have a file handler writing to this exact directory
        has_target_handler = any(
            isinstance(h, (logging.FileHandler, RotatingFileHandler))
            and Path(h.baseFilename).parent.resolve() == logger_dir.resolve()
            for h in logger.handlers
        )

        if not has_target_handler:
            timestamp = datetime.now().strftime(LoggerSchema.date_format)
            logger_path = logger_dir / f"{logger_name}_{timestamp}.log"

            file_handler: logging.Handler
            if rotate:
                file_handler = RotatingFileHandler(
                    filename=logger_path,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding="utf-8",
                )
            else:
                file_handler = logging.FileHandler(filename=logger_path, encoding="utf-8")

            file_handler.setLevel(level)
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)

            logger.info(f"Logger '{logger_name}' file handler attached")
            logger.info(f"Writing to {logger_path}")

    for existing_handler in logger.handlers:
        existing_handler.setLevel(level)

    return logger
