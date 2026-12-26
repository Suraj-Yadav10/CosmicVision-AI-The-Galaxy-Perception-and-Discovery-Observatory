"""Central configuration module for COSMICVISION AI.

Defines relative project paths, dataset defaults, CPU-only execution settings,
memory-safe batch configurations, logging setup, and directory utilities.
No absolute paths are hardcoded.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Project root resolved dynamically from this file: <root>/src/config.py
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """Read a positive integer environment variable with safe fallback."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
        return max(minimum, value)
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    """Read a non-negative float environment variable with safe fallback."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
        return max(minimum, value)
    except ValueError:
        return default


@dataclass(frozen=True)
class PathConfig:
    """Relative directory layout anchored at PROJECT_ROOT."""

    root: Path = PROJECT_ROOT

    # Data directories
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    data_raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    data_processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    data_metadata_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "metadata")
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "cache")

    # Feature cache directories
    features_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "features")
    colour_features_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "features" / "colour")
    hog_features_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "features" / "hog")
    cnn_features_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "features" / "cnn")

    # Output directories
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    figures_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "figures")
    experiment_results_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "outputs" / "experiment_results"
    )
    exports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "exports")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "logs")

    # Additional project folders
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    experiments_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "experiments")
    notebooks_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "notebooks")
    apps_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "apps")
    tests_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "tests")

    def all_managed_dirs(self) -> tuple[Path, ...]:
        """Return all directories that should exist before running pipelines."""
        return (
            self.data_raw_dir,
            self.data_processed_dir,
            self.data_metadata_dir,
            self.cache_dir,
            self.colour_features_dir,
            self.hog_features_dir,
            self.cnn_features_dir,
            self.figures_dir,
            self.experiment_results_dir,
            self.exports_dir,
            self.logs_dir,
            self.reports_dir,
            self.experiments_dir,
            self.notebooks_dir,
            self.apps_dir,
            self.tests_dir,
        )

    def to_relative_dict(self) -> dict[str, str]:
        """Serialize paths relative to PROJECT_ROOT for portable logs/JSON."""
        result: dict[str, str] = {}
        for key, value in asdict(self).items():
            if isinstance(value, Path):
                try:
                    rel = value.relative_to(self.root)
                    result[key] = "." if str(rel) == "." else rel.as_posix()
                except ValueError:
                    result[key] = value.as_posix()
        return result


@dataclass(frozen=True)
class BatchConfig:
    """Configurable batch sizes tuned for CPU-only, 8 GB RAM laptops."""

    processing_batch_size: int = field(
        default_factory=lambda: _env_int("COSMICVISION_BATCH_SIZE", 64)
    )
    cnn_batch_size: int = field(
        default_factory=lambda: _env_int("COSMICVISION_CNN_BATCH_SIZE", 16)
    )
    colour_batch_size: int = field(
        default_factory=lambda: _env_int("COSMICVISION_COLOUR_BATCH_SIZE", 64)
    )
    hog_batch_size: int = field(
        default_factory=lambda: _env_int("COSMICVISION_HOG_BATCH_SIZE", 32)
    )
    low_ram_warning_gb: float = field(
        default_factory=lambda: _env_float("COSMICVISION_LOW_RAM_GB", 1.5)
    )


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration container for COSMICVISION AI."""

    # Project identity
    project_name: str = "COSMICVISION AI"
    project_subtitle: str = "The Galaxy Perception & Discovery Observatory"

    # Required Hugging Face dataset (exact identifier)
    dataset_id: str = "HITS-AIN/IllustrisTNG_SKIRT_SDSS"

    # Expected image properties (defaults only — verified in Module 1)
    expected_image_height: int = 128
    expected_image_width: int = 128
    expected_image_channels: int = 3

    # Execution environment (strictly CPU-only)
    device: str = "cpu"
    torch_num_threads: int = field(
        default_factory=lambda: _env_int("COSMICVISION_TORCH_THREADS", 4)
    )

    # Similarity & reproducibility settings
    default_num_neighbours: int = field(
        default_factory=lambda: _env_int("COSMICVISION_TOP_K", 10)
    )
    random_seed: int = field(
        default_factory=lambda: _env_int("COSMICVISION_SEED", 42, minimum=0)
    )

    # Feature defaults (used in Modules 3–5)
    colour_hist_bins: int = 32
    cnn_model_name: str = "resnet18"

    # Nested configs
    paths: PathConfig = field(default_factory=PathConfig)
    batches: BatchConfig = field(default_factory=BatchConfig)

    # Logging
    log_level: str = field(
        default_factory=lambda: os.getenv("COSMICVISION_LOG_LEVEL", "INFO").upper()
    )
    log_filename: str = "cosmicvision.log"

    @property
    def image_size(self) -> tuple[int, int]:
        """Expected (height, width) image resolution."""
        return (self.expected_image_height, self.expected_image_width)

    @property
    def log_file(self) -> Path:
        """Full path to the project log file."""
        return self.paths.logs_dir / self.log_filename

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary using relative paths."""
        return {
            "project_name": self.project_name,
            "project_subtitle": self.project_subtitle,
            "dataset_id": self.dataset_id,
            "expected_image_size": list(self.image_size),
            "expected_image_channels": self.expected_image_channels,
            "device": self.device,
            "torch_num_threads": self.torch_num_threads,
            "default_num_neighbours": self.default_num_neighbours,
            "random_seed": self.random_seed,
            "colour_hist_bins": self.colour_hist_bins,
            "cnn_model_name": self.cnn_model_name,
            "batches": asdict(self.batches),
            "paths": self.paths.to_relative_dict(),
            "log_level": self.log_level,
        }


# Shared default configuration instance
CONFIG = ProjectConfig()


def ensure_directories(config: ProjectConfig = CONFIG) -> list[Path]:
    """Create all managed project directories if they do not exist.

    Returns:
        List of directories verified/created.
    """
    created_or_verified: list[Path] = []
    for directory in config.paths.all_managed_dirs():
        directory.mkdir(parents=True, exist_ok=True)
        created_or_verified.append(directory)
    return created_or_verified


def configure_cpu_execution(config: ProjectConfig = CONFIG) -> str:
    """Configure environment variables for deterministic CPU-only execution.

    Returns:
        The configured device string ('cpu').
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", str(config.torch_num_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(config.torch_num_threads))

    try:
        import torch  # noqa: PLC0415

        torch.set_num_threads(config.torch_num_threads)
    except ImportError:
        pass

    return config.device


def setup_logging(
    name: str = "cosmicvision",
    config: ProjectConfig = CONFIG,
    log_to_file: bool = True,
) -> logging.Logger:
    """Configure and return a project logger with console and optional file output.

    Avoids attaching duplicate handlers if called multiple times.
    """
    logger = logging.getLogger(name)
    level = getattr(logging, config.log_level, logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_to_file:
        config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(config.log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
