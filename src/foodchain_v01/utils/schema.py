import os
from pathlib import Path

from pydantic import BaseModel, field_validator


class LoggerSchema:
    date_format = "%Y-%m-%d %H'%M''%S"
    logger_name = "log"
    logger_format = (
        "%(asctime)s - %(process)d - %(levelname)s - %(module)s - "
        "line: %(lineno)d - [%(filename)s/%(funcName)s] - %(message)s"
    )
    logger_dir = Path.cwd() / "logs"

    @classmethod
    def get_logger_dir(cls) -> Path:
        """Ensures the log directory exists on disk without overwriting custom paths."""
        cls.logger_dir.mkdir(parents=True, exist_ok=True)

        return cls.logger_dir


class LoggerConfig(BaseModel):
    date_format: str | None = "%Y-%m-%d %H'%M''%S"
    logger_name: str | None = "log"
    logger_format: str | None = (
        "%(asctime)s - %(process)d - %(levelname)s - %(module)s - "
        "line: %(lineno)d - [%(filename)s/%(funcName)s] - %(message)s"
    )
    logger_dir: str | Path | None = None

    @field_validator("logger_dir")
    @classmethod
    def validate_root(cls, value: str | Path | None) -> Path:
        """Validate that the 'logger_dir' to set it to a valid path."""

        if value is None or not os.path.exists(value):
            resolved = Path.cwd() / ".logs"
            if not resolved.exists():
                resolved.mkdir(parents=True, exist_ok=True)
            return resolved

        return Path(value)


class TracerSchema:
    date_format = "%Y-%m-%d %H'%M''%S"
    tracer_name = "trace"
    tracer_dir = Path.cwd() / "traces"
    csv_header = (
        "timestamp,filename,func_name,lineno,ram_used_mb,ram_percent,"
        "gpu_allocated_mb,gpu_reserved_mb,label"
    )

    @classmethod
    def get_tracer_dir(cls) -> Path:
        """Ensures the trace directory exists on disk without overwriting custom paths."""
        cls.tracer_dir.mkdir(parents=True, exist_ok=True)

        return cls.tracer_dir


class TracerConfig(BaseModel):
    date_format: str | None = "%Y-%m-%d %H'%M''%S"
    tracer_name: str | None = "trace"
    tracer_dir: str | Path | None = None
    live_plot: bool = False

    @field_validator("tracer_dir")
    @classmethod
    def validate_root(cls, value: str | Path | None) -> Path:
        """Validate and ensure 'tracer_dir' exists without overwriting custom paths."""
        if value is None:
            value = Path.cwd() / ".traces"
        elif not isinstance(value, Path):
            value = Path(value)

        if not value.exists():
            value.mkdir(parents=True, exist_ok=True)

        return value
