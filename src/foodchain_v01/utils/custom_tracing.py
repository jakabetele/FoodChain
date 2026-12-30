import inspect
import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import psutil

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from foodchain_v01.utils.schema import TracerSchema


def reset_tracer(tracer_name: str) -> bool:
    """
    Drop all handlers for a given logger object.

    Args:
        tracer_name(str): Name of the logger object.

    Returns:
        bool: True in case of succesfull decompisiton.
    """

    logger = logging.getLogger(tracer_name)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logging.Logger.manager.loggerDict.pop(tracer_name, None)

    return True


class MemoryTracer:
    """
    A dedicated memory tracing engine recording RAM and VRAM stats into CSV files
    and providing real-time interactive plotting during execution.
    """

    def __init__(self, logger: logging.Logger, live_plot: bool = False) -> None:
        self.logger = logger
        self.live_plot = live_plot
        self.history: dict[str, list[Any]] = {
            "timestamps": [],
            "ram_used": [],
            "gpu_allocated": [],
            "gpu_reserved": [],
        }

        self.fig: Any = None
        self.ax1: Any = None
        self.ax2: Any = None
        if self.live_plot:
            self._init_live_plot()

    def _init_live_plot(self) -> None:
        """Initialize an interactive matplotlib window for real-time memory tracing."""
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True
        )
        self.fig.suptitle("Real-Time Memory Tracing Dashboard", fontsize=14)

        self.ax1.set_ylabel("RAM Used (MB)", color="tab:blue")
        self.ax1.grid(True, linestyle="--", alpha=0.5)

        self.ax2.set_ylabel("GPU VRAM (MB)", color="tab:red")
        self.ax2.set_xlabel("Trace Steps")
        self.ax2.grid(True, linestyle="--", alpha=0.5)

        plt.show(block=False)

    def _get_stats(self) -> dict:
        """Collects system RAM and GPU VRAM metrics."""
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        ram_used_mb = round(mem_info.rss / (1024 * 1024), 2)
        ram_percent = round(psutil.virtual_memory().percent, 2)

        gpu_allocated_mb, gpu_reserved_mb = 0.0, 0.0
        if HAS_TORCH and torch.cuda.is_available():
            gpu_allocated_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            gpu_reserved_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)

        return {
            "ram_used_mb": ram_used_mb,
            "ram_percent": ram_percent,
            "gpu_allocated_mb": gpu_allocated_mb,
            "gpu_reserved_mb": gpu_reserved_mb,
        }

    def info(self, label: str = "") -> dict:
        """
        Triggers an asynchronous memory registration. Captures caller metadata, logs to CSV,
        and updates active visual plots.
        """
        # 1. Introspect the caller frame (the script calling tracer.info())
        current_frame = inspect.currentframe()
        caller_frame = current_frame.f_back if current_frame is not None else None
        if caller_frame is not None:
            frame_info = inspect.getframeinfo(caller_frame)
            filename = Path(frame_info.filename).name
            func_name = frame_info.function
            lineno = frame_info.lineno
        else:
            filename = "unknown"
            func_name = "unknown"
            lineno = 0

        # 2. Collect hardware metrics
        stats = self._get_stats()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 3. Format as CSV row and dispatch to logger
        csv_row = (
            f"{timestamp},{filename},{func_name},{lineno},"
            f"{stats['ram_used_mb']},{stats['ram_percent']},"
            f"{stats['gpu_allocated_mb']},{stats['gpu_reserved_mb']},{label}"
        )
        self.logger.info(csv_row)

        # 4. Update in-memory history
        self.history["timestamps"].append(timestamp)
        self.history["ram_used"].append(stats["ram_used_mb"])
        self.history["gpu_allocated"].append(stats["gpu_allocated_mb"])
        self.history["gpu_reserved"].append(stats["gpu_reserved_mb"])

        # 5. Refresh live visualization if enabled
        if self.live_plot and self.fig is not None:
            self._update_live_plot()

        return stats

    def _update_live_plot(self) -> None:
        """Redraws the matplotlib curves without interrupting main script execution."""
        steps = range(1, len(self.history["timestamps"]) + 1)

        self.ax1.clear()
        self.ax1.plot(
            steps,
            self.history["ram_used"],
            marker="o",
            color="tab:blue",
            label="RAM Used (MB)",
        )
        self.ax1.set_ylabel("RAM (MB)")
        self.ax1.legend(loc="upper left")
        self.ax1.grid(True, linestyle="--", alpha=0.5)

        self.ax2.clear()
        self.ax2.plot(
            steps,
            self.history["gpu_allocated"],
            marker="s",
            color="tab:red",
            label="GPU Allocated (MB)",
        )
        self.ax2.plot(
            steps,
            self.history["gpu_reserved"],
            marker="^",
            color="tab:orange",
            linestyle="--",
            label="GPU Reserved (MB)",
        )
        self.ax2.set_ylabel("VRAM (MB)")
        self.ax2.set_xlabel("Trace Steps")
        self.ax2.legend(loc="upper left")
        self.ax2.grid(True, linestyle="--", alpha=0.5)

        plt.draw()
        plt.pause(0.001)

    def plot_history(
        self, save_path: str | Path | None = None, show: bool = True
    ) -> None:
        """
        Generates a comprehensive summary chart at the end of the process.
        Can save directly to disk alongside the CSV trace file.
        """
        if not self.history["timestamps"]:
            print("No memory trace history available to plot.")
            return

        steps = range(1, len(self.history["timestamps"]) + 1)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig.suptitle(
            "Final Memory Trace Execution History", fontsize=16, fontweight="bold"
        )

        ax1.plot(
            steps,
            self.history["ram_used"],
            marker="o",
            color="tab:blue",
            linewidth=2,
            label="System RAM Used",
        )
        ax1.set_ylabel("Memory (MB)", fontsize=12)
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend(loc="upper left")

        ax2.plot(
            steps,
            self.history["gpu_allocated"],
            marker="s",
            color="tab:red",
            linewidth=2,
            label="GPU VRAM Allocated",
        )
        ax2.plot(
            steps,
            self.history["gpu_reserved"],
            marker="^",
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
            label="GPU VRAM Reserved",
        )
        ax2.set_ylabel("VRAM (MB)", fontsize=12)
        ax2.set_xlabel("Trace Execution Steps", fontsize=12)
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend(loc="upper left")

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            print(f"Memory trace plot successfully saved to: {save_path}")

        if show:
            plt.show(block=True)
        else:
            plt.close(fig)


def get_tracer(
    tracer_dir: str | Path | None = None,
    tracer_name: str | None = None,
    rotate: bool = False,
    stdout: bool = False,
    max_bytes: int = 10_000_000,
    backup_count: int = 5,
    live_plot: bool = False,
) -> MemoryTracer:
    """
    Configures and retrieves a tracer for the application.

    This function sets up a singleton tracer instance. The behavior of the tracer
    depends on the execution environment:
    - In a Databricks environment (detected by `DATABRICKS_RUNTIME_VERSION` env var),
      it logs to the standard stream to be captured by Databricks job logs.
    - In a local environment, it logs to a timestamped file in the specified
      log directory, with optional log rotation.

    If a tracer with the given name has already been configured, this function
    returns the existing instance without reconfiguring it.

    Args:
        name: The name of the tracer.
        tracer_dir: The directory to store log files for local execution. If None,
            a default directory is used.
        level: The logging level (e.g., `logging.INFO`).
        rotate: If True, enables rotating file handlers for local logging.
        stdout: If True, prints logged messages to standard output as well.
        max_bytes: The maximum size of a log file in bytes before rotation.
        backup_count: The number of backup log files to keep.

    Returns:
        The configured tracer instance.
    """
    tracer_name = tracer_name or TracerSchema.tracer_name
    tracer_dir = tracer_dir or TracerSchema.get_tracer_dir()

    logger = logging.getLogger(tracer_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Raw formatter since formatting is handled as structured CSV strings inside MemoryTracer
    fmt = logging.Formatter("%(message)s")

    # Attach stdout stream if requested
    if stdout and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        handler_stdout = logging.StreamHandler(sys.stdout)
        handler_stdout.setLevel(logging.INFO)
        handler_stdout.setFormatter(fmt)
        logger.addHandler(handler_stdout)

    if not isinstance(tracer_dir, Path):
        tracer_dir = Path(tracer_dir)

    # Explicitly create the custom directory if it does not exist yet
    tracer_dir.mkdir(parents=True, exist_ok=True)

    # Attach CSV FileHandler if not already registered
    has_target_handler = any(
        isinstance(h, (logging.FileHandler, RotatingFileHandler))
        and Path(h.baseFilename).parent.resolve() == tracer_dir.resolve()
        for h in logger.handlers
    )

    if not has_target_handler:
        timestamp = datetime.now().strftime(TracerSchema.date_format)
        tracer_path = tracer_dir / f"{tracer_name}_{timestamp}.csv"
        is_new_file = not tracer_path.exists()

        file_handler: logging.Handler
        if rotate:
            file_handler = RotatingFileHandler(
                filename=tracer_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
        else:
            file_handler = logging.FileHandler(filename=tracer_path, encoding="utf-8")

        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

        if is_new_file:
            logger.info(TracerSchema.csv_header)

    return MemoryTracer(logger=logger, live_plot=live_plot)
