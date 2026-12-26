"""Reusable image-processing pipeline and lazy galaxy image store (Module 2).

Provides:
- Non-destructive image decoding, RGB conversion, resizing, normalisation,
  validation, and thumbnail generation.
- `GalaxyImageStore`: lazy metadata-to-image lookup backed by the official
  Parquet shard(s) with a bounded LRU cache (never loads all 42,998 images
  into RAM and never duplicates raw images on disk).
- Streaming batch image-quality inspection and scientific exploration plots
  (RGB histograms, brightness distribution, channel analysis, and stratified
  galaxy gallery).

Transformation Summary
----------------------
1. Decoding:       Convert raw embedded PNG bytes -> PIL.Image in memory.
2. RGB conversion: Ensure 3-channel (R, G, B) uint8 layout without overwriting
                   source data.
3. Resizing:       Optional bicubic/bilinear resize (`PIL.Image.Resampling`)
                   when downstream models (e.g., ResNet18) require a different
                   input size.
4. Normalisation:  - `scale_01`: float32 mapping [0, 255] -> [0.0, 1.0].
                   - `imagenet`: channel-wise standardisation using ImageNet
                     mean/std (reserved for Module 5 ResNet18 inference).
                   - `zscore`: per-image zero-mean, unit-std normalisation.
5. Thumbnails:     Aspect-preserving downscale for responsive UI galleries.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

from src.config import CONFIG, ProjectConfig, configure_cpu_execution, ensure_directories, setup_logging
from src.data_validator import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_EMERALD,
    ACCENT_ROSE,
    ACCENT_VIOLET,
    DARK_BG,
    MUTED_TEXT,
    PANEL_BG,
    TEXT_COLOR,
    _apply_dark_style,
)
from src.dataset_loader import DatasetHandle, iter_batches, load_cosmicvision_dataset
from src.metadata_manager import load_metadata_csv

logger = logging.getLogger("cosmicvision.image_processor")

# Standard ImageNet statistics (used when preparing tensors for pretrained ResNet18)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Core stateless image transformations (non-destructive)
# ---------------------------------------------------------------------------

def decode_image(payload: bytes | Image.Image | dict[str, Any]) -> Image.Image:
    """Decode raw PNG bytes, HF image dict, or PIL Image into an in-memory copy."""
    if isinstance(payload, Image.Image):
        return payload.copy()
    if isinstance(payload, dict):
        raw = payload.get("bytes")
        if not raw:
            raise ValueError("Image dict payload does not contain non-empty 'bytes'.")
        payload = raw
    if isinstance(payload, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(payload)) as im:
            im.load()
            return im.copy()
    raise TypeError(f"Unsupported image payload type: {type(payload).__name__}")


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Return an RGB copy of a PIL image without mutating the original."""
    if image.mode == "RGB":
        return image.copy()
    return image.convert("RGB")


def validate_image(
    image: Image.Image,
    expected_size: tuple[int, int] | None = (128, 128),
    require_rgb: bool = True,
) -> tuple[bool, list[str]]:
    """Validate a decoded PIL image against expected dimensions and mode.

    Returns:
        (is_valid, list_of_issues)
    """
    issues: list[str] = []
    w, h = image.size
    if w <= 0 or h <= 0:
        issues.append(f"non_positive_size:{w}x{h}")
    if expected_size is not None and (w, h) != expected_size:
        issues.append(f"size_mismatch:{w}x{h}!={expected_size[0]}x{expected_size[1]}")
    if require_rgb and image.mode != "RGB":
        issues.append(f"mode_mismatch:{image.mode}!=RGB")

    arr = np.asarray(image)
    if arr.size == 0:
        issues.append("empty_array")
    elif not np.isfinite(arr).all():
        issues.append("non_finite_pixels")

    return (len(issues) == 0), issues


def resize_image(
    image: Image.Image,
    target_size: tuple[int, int],
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Resize a copy of the image to (width, height) if dimensions differ."""
    if image.size == target_size:
        return image.copy()
    return image.resize(target_size, resample=resample)


def normalize_image(
    image: Image.Image | np.ndarray,
    method: str = "scale_01",
) -> np.ndarray:
    """Convert an RGB image into a normalised float32 NumPy array (H, W, 3).

    Args:
        image: PIL Image or uint8/float array.
        method: One of:
            - "scale_01": divide uint8 values by 255.0 -> [0, 1].
            - "imagenet": scale to [0, 1], then subtract ImageNet mean & divide by std.
            - "zscore":   scale to [0, 1], then standardise per image (eps=1e-6).
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.max() > 1.0 or (isinstance(image, Image.Image) and image.mode in {"RGB", "L"}):
        arr = arr / 255.0

    if method == "scale_01":
        return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
    if method == "imagenet":
        return ((arr - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32, copy=False)
    if method == "zscore":
        mean = float(arr.mean())
        std = float(arr.std())
        return ((arr - mean) / max(std, 1e-6)).astype(np.float32, copy=False)
    raise ValueError(f"Unknown normalisation method '{method}'. Choose from: scale_01, imagenet, zscore.")


def make_thumbnail(
    image: Image.Image,
    max_size: tuple[int, int] = (96, 96),
) -> Image.Image:
    """Create an aspect-preserving RGB thumbnail copy for UI galleries."""
    thumb = ensure_rgb(image)
    thumb.thumbnail(max_size, resample=Image.Resampling.LANCZOS)
    return thumb


# ---------------------------------------------------------------------------
# Lazy Metadata-to-Image Lookup Store with Bounded LRU Cache
# ---------------------------------------------------------------------------

class GalaxyImageStore:
    """Lazy, bounded-memory image store linking metadata IDs to Parquet rows.

    Caches only open `ParquetFile` shard readers (tiny metadata handles) and at
    most `cache_size` decoded PIL images using an LRU eviction policy.
    """

    def __init__(
        self,
        handle: DatasetHandle | None = None,
        metadata_df: pd.DataFrame | None = None,
        cache_size: int = 256,
        config: ProjectConfig = CONFIG,
    ) -> None:
        self.config = config
        self.handle = handle or load_cosmicvision_dataset(
            config=config, try_primary_first=False, allow_network=False
        )
        self.metadata = (
            metadata_df.copy()
            if metadata_df is not None
            else load_metadata_csv(config=config)
        )
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[int, Image.Image] = OrderedDict()
        self._pf_handles: dict[Path, pq.ParquetFile] = {}
        self._id_to_row: dict[str, int] = {
            str(gid): int(ridx)
            for gid, ridx in zip(self.metadata["galaxy_id"], self.metadata["row_index"])
        }
        self._row_to_pos: dict[int, int] = {
            int(ridx): pos for pos, ridx in enumerate(self.metadata["row_index"])
        }
        self.cache_hits = 0
        self.cache_misses = 0

    def __len__(self) -> int:
        return len(self.metadata)

    def _get_parquet_file(self, pq_path: Path) -> pq.ParquetFile:
        if pq_path not in self._pf_handles:
            self._pf_handles[pq_path] = pq.ParquetFile(pq_path)
        return self._pf_handles[pq_path]

    def resolve_row_index(
        self,
        galaxy_id: str | None = None,
        row_index: int | None = None,
        simulation: str | None = None,
        snapshot: int | None = None,
        subhalo_id: int | None = None,
    ) -> int:
        """Resolve a galaxy identifier specification into its 0-based row_index."""
        if row_index is not None:
            r = int(row_index)
            if r not in self._row_to_pos:
                raise IndexError(f"row_index {r} not found in metadata.")
            return r
        if galaxy_id is not None:
            key = str(galaxy_id)
            if key not in self._id_to_row:
                raise KeyError(f"galaxy_id '{key}' not found in metadata.")
            return self._id_to_row[key]
        if simulation is not None and snapshot is not None and subhalo_id is not None:
            key = f"{simulation}_s{int(snapshot):03d}_id{int(subhalo_id)}"
            if key not in self._id_to_row:
                raise KeyError(f"Galaxy '{key}' not found in metadata.")
            return self._id_to_row[key]
        raise ValueError("Provide row_index, galaxy_id, or (simulation, snapshot, subhalo_id).")

    def _read_raw_image(self, row_index: int) -> Image.Image:
        if self.handle.load_method == "hf_load_dataset" and self.handle.hf_dataset is not None:
            split = self.handle.splits[0]
            ds_split = (
                self.handle.hf_dataset[split]
                if hasattr(self.handle.hf_dataset, "keys")
                else self.handle.hf_dataset
            )
            return ensure_rgb(decode_image(ds_split[row_index]["image"]))

        for pq_path, rg_idx, start, end in self.handle._row_group_offsets:
            if start <= row_index < end:
                pf = self._get_parquet_file(pq_path)
                rg_table = pf.read_row_group(rg_idx, columns=["image"])
                cell = rg_table.column("image")[row_index - start].as_py()
                return ensure_rgb(decode_image(cell))
        raise IndexError(f"row_index {row_index} outside Parquet row-group offsets.")

    def get_image(
        self,
        row_index: int | None = None,
        galaxy_id: str | None = None,
        target_size: tuple[int, int] | None = None,
        as_thumbnail: bool = False,
        thumbnail_size: tuple[int, int] = (96, 96),
    ) -> Image.Image:
        """Fetch a decoded RGB galaxy image lazily with bounded LRU caching."""
        idx = self.resolve_row_index(galaxy_id=galaxy_id, row_index=row_index)
        if idx in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(idx)
            im = self._cache[idx].copy()
        else:
            self.cache_misses += 1
            im = self._read_raw_image(idx)
            if self.cache_size > 0:
                self._cache[idx] = im.copy()
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)

        if as_thumbnail:
            return make_thumbnail(im, max_size=thumbnail_size)
        if target_size is not None:
            return resize_image(im, target_size=target_size)
        return im

    def get_record(
        self,
        galaxy_id: str | None = None,
        row_index: int | None = None,
        simulation: str | None = None,
        snapshot: int | None = None,
        subhalo_id: int | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Look up both the RGB image and full metadata dict for a galaxy."""
        idx = self.resolve_row_index(
            galaxy_id=galaxy_id,
            row_index=row_index,
            simulation=simulation,
            snapshot=snapshot,
            subhalo_id=subhalo_id,
        )
        im = self.get_image(row_index=idx)
        meta = self.metadata.iloc[self._row_to_pos[idx]].to_dict()
        return im, meta

    def get_cache_stats(self) -> dict[str, int]:
        """Return current LRU cache utilization statistics."""
        return {
            "cache_size_limit": self.cache_size,
            "cached_images": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }

    def clear_cache(self) -> None:
        """Release all cached PIL images from RAM."""
        self._cache.clear()


# ---------------------------------------------------------------------------
# Full-Dataset Streaming Image-Quality & Channel Exploration
# ---------------------------------------------------------------------------

def compute_dataset_image_statistics(
    handle: DatasetHandle,
    batch_size: int | None = None,
    config: ProjectConfig = CONFIG,
) -> dict[str, Any]:
    """Stream all galaxy images in bounded batches to compute pixel/RGB/quality stats.

    Computes exact aggregate RGB histograms (256 bins per channel), per-image
    brightness/contrast/saturation metrics, and anomaly counts without keeping
    images in memory.
    """
    eff_batch = batch_size or config.batches.processing_batch_size
    n_total = handle.total_rows
    total_batches = (n_total + eff_batch - 1) // eff_batch

    # Exact global 256-bin histograms across all pixels in all images
    rgb_hist = np.zeros((3, 256), dtype=np.int64)
    lum_hist = np.zeros(256, dtype=np.int64)

    # Per-image lightweight float32 summaries (~42,998 * 10 * 4 bytes < 2 MB total!)
    mean_lum = np.empty(n_total, dtype=np.float32)
    std_lum = np.empty(n_total, dtype=np.float32)
    max_val = np.empty(n_total, dtype=np.uint8)
    frac_zero = np.empty(n_total, dtype=np.float32)
    frac_sat = np.empty(n_total, dtype=np.float32)
    ch_mean = np.empty((n_total, 3), dtype=np.float32)
    ch_std = np.empty((n_total, 3), dtype=np.float32)

    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    pos = 0
    logger.info("Computing streaming RGB & image-quality stats over %d images (batch=%d)...", n_total, eff_batch)
    pbar = tqdm(
        iter_batches(handle, batch_size=eff_batch, columns=["image"]),
        total=total_batches,
        desc="Analyzing images",
        unit="batch",
    )
    for batch in pbar:
        arrays = [np.asarray(ensure_rgb(decode_image(item)), dtype=np.uint8) for item in batch["image"]]
        arr_batch = np.stack(arrays, axis=0)  # (B, H, W, 3)
        b_size = arr_batch.shape[0]
        arr_f = arr_batch.astype(np.float32)

        # Accumulate global RGB histograms via fast bincount
        for c in range(3):
            rgb_hist[c] += np.bincount(arr_batch[..., c].ravel(), minlength=256)

        # Perceived luminance (ITU-R BT.601 weights)
        lum = 0.299 * arr_f[..., 0] + 0.587 * arr_f[..., 1] + 0.114 * arr_f[..., 2]
        lum_u8 = np.clip(np.rint(lum), 0, 255).astype(np.uint8)
        lum_hist += np.bincount(lum_u8.ravel(), minlength=256)

        # Per-image summaries
        mean_lum[pos : pos + b_size] = lum.mean(axis=(1, 2))
        std_lum[pos : pos + b_size] = lum.std(axis=(1, 2))
        max_val[pos : pos + b_size] = arr_batch.max(axis=(1, 2, 3))
        # Near-black pixel: max(R, G, B) <= 5 (sky background)
        frac_zero[pos : pos + b_size] = (arr_batch.max(axis=3) <= 5).mean(axis=(1, 2))
        # Saturated pixel: any channel == 255
        frac_sat[pos : pos + b_size] = (arr_batch.max(axis=3) == 255).mean(axis=(1, 2))
        ch_mean[pos : pos + b_size] = arr_f.mean(axis=(1, 2))
        ch_std[pos : pos + b_size] = arr_f.std(axis=(1, 2))

        pos += b_size
        rss_mb = proc.memory_info().rss / (1024**2)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb
        pbar.set_postfix(rss_mb=f"{rss_mb:.0f}")

    # Image quality anomaly masks (flagged for awareness — never deleted!)
    near_blank_idx = np.where(std_lum < 2.0)[0]
    low_contrast_idx = np.where(std_lum < 10.0)[0]
    saturated_idx = np.where(frac_sat > 0.01)[0]
    any_sat_idx = np.where(frac_sat > 0.0)[0]
    very_bright_idx = np.where(mean_lum > float(np.percentile(mean_lum, 99.5)))[0]

    # Sample RGB channel correlations across per-image channel means
    ch_corr = np.corrcoef(ch_mean.T)

    stats = {
        "total_images_analyzed": int(pos),
        "batch_size_used": eff_batch,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "global_luminance": {
            "mean_of_image_means": round(float(mean_lum.mean()), 4),
            "median_of_image_means": round(float(np.median(mean_lum)), 4),
            "std_of_image_means": round(float(mean_lum.std()), 4),
            "min_image_mean": round(float(mean_lum.min()), 4),
            "max_image_mean": round(float(mean_lum.max()), 4),
            "mean_background_frac_max_le_5": round(float(frac_zero.mean()), 4),
            "median_background_frac_max_le_5": round(float(np.median(frac_zero)), 4),
        },
        "rgb_channels": {
            ch: {
                "mean_intensity": round(float(ch_mean[:, i].mean()), 4),
                "median_intensity": round(float(np.median(ch_mean[:, i])), 4),
                "std_across_images": round(float(ch_mean[:, i].std()), 4),
                "mean_within_image_std": round(float(ch_std[:, i].mean()), 4),
            }
            for i, ch in enumerate(["R", "G", "B"])
        },
        "channel_mean_correlation": {
            "R_G": round(float(ch_corr[0, 1]), 4),
            "R_B": round(float(ch_corr[0, 2]), 4),
            "G_B": round(float(ch_corr[1, 2]), 4),
        },
        "quality_flags": {
            "near_blank_std_lt_2": int(len(near_blank_idx)),
            "low_contrast_std_lt_10": int(len(low_contrast_idx)),
            "images_with_any_saturated_pixel_255": int(len(any_sat_idx)),
            "images_with_gt_1pct_saturated_pixels": int(len(saturated_idx)),
            "top_0_5pct_brightest_count": int(len(very_bright_idx)),
            "example_saturated_indices": [int(i) for i in np.argsort(-frac_sat)[:5]],
            "example_dimmest_indices": [int(i) for i in np.argsort(mean_lum)[:5]],
            "example_brightest_indices": [int(i) for i in np.argsort(-mean_lum)[:5]],
            "example_lowest_contrast_indices": [int(i) for i in np.argsort(std_lum)[:5]],
        },
        "_arrays": {
            "rgb_hist": rgb_hist,
            "lum_hist": lum_hist,
            "mean_lum": mean_lum,
            "std_lum": std_lum,
            "frac_zero": frac_zero,
            "frac_sat": frac_sat,
            "ch_mean": ch_mean,
        },
    }
    logger.info(
        "Image stats done: mean_lum=%.2f, bg_frac=%.2f%%, any_sat=%d, near_blank=%d, peak_rss=%.1f MB",
        stats["global_luminance"]["mean_of_image_means"],
        100.0 * stats["global_luminance"]["mean_background_frac_max_le_5"],
        stats["quality_flags"]["images_with_any_saturated_pixel_255"],
        stats["quality_flags"]["near_blank_std_lt_2"],
        peak_rss_mb,
    )
    return stats


def generate_exploration_plots(
    store: GalaxyImageStore,
    stats: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> dict[str, str]:
    """Generate the five Module 2 image-processing and exploration figures."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    arr = stats["_arrays"]

    # 1. Global RGB Intensity Histograms (Linear & Log scale)
    x_bins = np.arange(256)
    ch_colors = [("#F87171", "Red (R)"), ("#34D399", "Green (G)"), ("#60A5FA", "Blue (B)")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), facecolor=DARK_BG)
    fig.suptitle(
        "Global RGB Pixel Intensity Histograms (All 42,998 Galaxies)",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.99,
    )
    for c, (col_hex, label) in enumerate(ch_colors):
        total_pix = max(arr["rgb_hist"][c].sum(), 1)
        freq = arr["rgb_hist"][c] / total_pix
        axes[0].plot(x_bins, freq, color=col_hex, linewidth=1.6, label=label)
        axes[1].plot(x_bins, np.maximum(freq, 1e-9), color=col_hex, linewidth=1.6, label=label)
    axes[0].set_title("Linear Scale (Dominated by Dark Sky Background)")
    axes[0].set_xlabel("Pixel Intensity (0–255)")
    axes[0].set_ylabel("Fraction of Pixels")
    axes[0].set_xlim(0, 60)
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR)
    _apply_dark_style(axes[0])

    axes[1].set_yscale("log")
    axes[1].set_title("Log Scale (Full Dynamic Range: 0–255)")
    axes[1].set_xlabel("Pixel Intensity (0–255)")
    axes[1].set_ylabel("Fraction of Pixels (log10)")
    axes[1].set_xlim(0, 255)
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR)
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = fig_dir / "mod02_rgb_histograms.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["rgb_histograms"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Brightness & Sky-Background Distribution
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        "Galaxy Brightness, Contrast & Sky-Background Distributions",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.99,
    )
    axes[0].hist(arr["mean_lum"], bins=60, color=ACCENT_BLUE, alpha=0.82)
    axes[0].axvline(np.median(arr["mean_lum"]), color=TEXT_COLOR, linestyle="--", linewidth=1.2,
                    label=f"Median: {np.median(arr['mean_lum']):.1f}")
    axes[0].set_title("Mean Luminance per Galaxy")
    axes[0].set_xlabel("Mean Intensity (0–255)")
    axes[0].set_ylabel("Galaxy Count")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[0])

    axes[1].hist(arr["std_lum"], bins=60, color=ACCENT_VIOLET, alpha=0.82)
    axes[1].axvline(np.median(arr["std_lum"]), color=TEXT_COLOR, linestyle="--", linewidth=1.2,
                    label=f"Median: {np.median(arr['std_lum']):.1f}")
    axes[1].set_title("Luminance Std Dev (Contrast)")
    axes[1].set_xlabel("Within-Image Std (0–255)")
    axes[1].set_ylabel("Galaxy Count")
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[1])

    axes[2].hist(arr["frac_zero"] * 100.0, bins=60, color=ACCENT_AMBER, alpha=0.82)
    axes[2].axvline(np.median(arr["frac_zero"]) * 100.0, color=TEXT_COLOR, linestyle="--", linewidth=1.2,
                    label=f"Median: {np.median(arr['frac_zero'])*100:.1f}%")
    axes[2].set_title("Near-Black Sky Fraction (max RGB ≤ 5)")
    axes[2].set_xlabel("Percentage of Pixels (%)")
    axes[2].set_ylabel("Galaxy Count")
    axes[2].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod02_brightness_distribution.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["brightness_distribution"] = p2.relative_to(config.paths.root).as_posix()

    # 3. RGB Channel Analysis (per-channel means & R-B colour index scatter)
    rng = np.random.default_rng(config.random_seed)
    sub_idx = rng.choice(len(arr["ch_mean"]), size=min(6000, len(arr["ch_mean"])), replace=False)
    cm = arr["ch_mean"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        "RGB Channel Analysis Across Galaxies",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.99,
    )
    for c, (col_hex, label) in enumerate(ch_colors):
        axes[0].hist(cm[:, c], bins=60, color=col_hex, alpha=0.45, label=f"{label} (μ={cm[:, c].mean():.1f})")
    axes[0].set_title("Per-Galaxy Channel Mean Distributions")
    axes[0].set_xlabel("Channel Mean Intensity (0–255)")
    axes[0].set_ylabel("Galaxy Count")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[0])

    rb_diff = cm[:, 0] - cm[:, 2]
    axes[1].hist(rb_diff, bins=60, color=ACCENT_ROSE, alpha=0.82)
    axes[1].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.1)
    axes[1].set_title("Visual Colour Balance (Mean R − Mean B)")
    axes[1].set_xlabel("R − B (Positive = Redder, Negative = Bluer)")
    axes[1].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[1])

    sc = axes[2].scatter(cm[sub_idx, 0], cm[sub_idx, 2], c=arr["mean_lum"][sub_idx],
                         s=6, alpha=0.45, cmap="plasma")
    axes[2].plot([0, cm[sub_idx, 0].max()], [0, cm[sub_idx, 0].max()], color=TEXT_COLOR, linestyle="--", linewidth=0.9)
    axes[2].set_title("Red vs. Blue Channel Mean (n=6,000 sample)")
    axes[2].set_xlabel("Mean Red (R)")
    axes[2].set_ylabel("Mean Blue (B)")
    cbar = fig.colorbar(sc, ax=axes[2])
    cbar.set_label("Mean Luminance", color=TEXT_COLOR, fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod02_rgb_channel_analysis.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["rgb_channel_analysis"] = p3.relative_to(config.paths.root).as_posix()

    # 4. Stratified Sample Galaxy Gallery (4 rows × 5 cols)
    df = store.metadata
    clean = df[
        (df["flag_sersic_i"] == 0)
        & (df["flag_sersic_g"] == 0)
        & (df["sersic_n_i"] > 0)
        & (df["sersic_n_g"] > 0)
    ]
    rows_spec: list[tuple[str, np.ndarray]] = [
        ("Low Sérsic (n_i < 0.7 — flat/disky)", rng.choice(clean.loc[clean["sersic_n_i"] < 0.7, "row_index"].to_numpy(), 5, replace=False)),
        ("Mid Sérsic (0.9 ≤ n_i ≤ 1.2 — exponential)", rng.choice(clean.loc[(clean["sersic_n_i"] >= 0.9) & (clean["sersic_n_i"] <= 1.2), "row_index"].to_numpy(), 5, replace=False)),
        ("High Sérsic (n_i ≥ 3.0 — concentrated/elliptical)", rng.choice(clean.loc[clean["sersic_n_i"] >= 3.0, "row_index"].to_numpy(), 5, replace=False)),
        ("Flagged / Sentinel Fits (flag_sersic_i = 1)", rng.choice(df.loc[df["flag_sersic_i"] == 1, "row_index"].to_numpy(), 5, replace=False)),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(14, 11.8), facecolor=DARK_BG)
    fig.suptitle(
        "COSMICVISION AI — Stratified Galaxy Gallery (Sérsic Regime & Quality Flags)",
        color=TEXT_COLOR, fontsize=14.5, fontweight="bold", y=0.985,
    )
    for r_idx, (row_label, idxs) in enumerate(rows_spec):
        for c_idx, r_row in enumerate(idxs):
            ax = axes[r_idx, c_idx]
            im, meta = store.get_record(row_index=int(r_row))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#2B3B5E")
            if c_idx == 0:
                ax.set_ylabel(row_label, color=ACCENT_BLUE, fontsize=8.8, fontweight="bold", labelpad=6)
            ax.set_title(
                f"{meta['simulation']} s{meta['snapshot']} #{meta['subhalo_id']}\n"
                f"n_g={meta['sersic_n_g']:.2f} | n_i={meta['sersic_n_i']:.2f} | S/N_i={meta['sn_per_pixel_i']:.1f}",
                color=TEXT_COLOR, fontsize=7.6, pad=3,
            )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p4 = fig_dir / "mod02_galaxy_gallery_by_morphology.png"
    fig.savefig(p4, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["galaxy_gallery_by_morphology"] = p4.relative_to(config.paths.root).as_posix()

    # 5. Image-Quality Inspection Extremes (dimmest, brightest, lowest contrast, most saturated)
    qf = stats["quality_flags"]
    extreme_rows = [
        ("Dimmest", qf["example_dimmest_indices"]),
        ("Brightest", qf["example_brightest_indices"]),
        ("Lowest Contrast", qf["example_lowest_contrast_indices"]),
        ("Most Saturated", qf["example_saturated_indices"]),
    ]
    fig, axes = plt.subplots(4, 5, figsize=(14, 11.4), facecolor=DARK_BG)
    fig.suptitle(
        "Image-Quality Inspection — Extreme Pixel Statistics (Preserved in Dataset)",
        color=TEXT_COLOR, fontsize=14.5, fontweight="bold", y=0.985,
    )
    for r_idx, (label, idxs) in enumerate(extreme_rows):
        for c_idx, r_row in enumerate(idxs):
            ax = axes[r_idx, c_idx]
            im, meta = store.get_record(row_index=int(r_row))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#2B3B5E")
            if c_idx == 0:
                ax.set_ylabel(label, color=ACCENT_AMBER, fontsize=9.5, fontweight="bold", labelpad=6)
            ax.set_title(
                f"#{meta['row_index']} | μ={arr['mean_lum'][r_row]:.1f} | σ={arr['std_lum'][r_row]:.1f}\n"
                f"sat={arr['frac_sat'][r_row]*100:.2f}% | flag_i={meta['flag_i']}",
                color=TEXT_COLOR, fontsize=7.6, pad=3,
            )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p5 = fig_dir / "mod02_image_quality_inspection.png"
    fig.savefig(p5, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["image_quality_inspection"] = p5.relative_to(config.paths.root).as_posix()

    return saved


def save_image_quality_stats_and_report(
    stats: dict[str, Any],
    plot_paths: dict[str, str],
    config: ProjectConfig = CONFIG,
) -> tuple[Path, Path]:
    """Persist Module 2 image-quality JSON stats and Markdown exploration report."""
    clean_stats = {k: v for k, v in stats.items() if not k.startswith("_")}
    clean_stats["plots"] = plot_paths

    json_path = config.paths.data_metadata_dir / "image_quality_stats.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(clean_stats, indent=2), encoding="utf-8")

    lum = clean_stats["global_luminance"]
    rgb = clean_stats["rgb_channels"]
    corr = clean_stats["channel_mean_correlation"]
    qf = clean_stats["quality_flags"]

    lines = [
        "# Module 2 — Image Processing & Data Exploration Report",
        "",
        "## Pipeline Transformations",
        "",
        "| Stage | Function | Description | Source Data Preserved? |",
        "| :--- | :--- | :--- | :--- |",
        "| Decode | `decode_image()` | Raw embedded PNG bytes → in-memory PIL Image copy | Yes |",
        "| RGB Convert | `ensure_rgb()` | Ensures 3-channel `(R, G, B)` uint8 layout | Yes |",
        "| Validate | `validate_image()` | Checks dimensions, RGB mode, non-empty & finite pixels | Yes |",
        "| Resize | `resize_image()` | Optional bicubic resize for CNN/model inputs | Yes |",
        "| Normalise | `normalize_image()` | `scale_01`, `imagenet`, or `zscore` float32 output | Yes |",
        "| Thumbnail | `make_thumbnail()` | Aspect-preserving Lanczos downscale for UI galleries | Yes |",
        "| Lazy Lookup | `GalaxyImageStore` | Maps `galaxy_id` / `row_index` / `(sim, snap, subhalo)` with bounded LRU cache | Yes |",
        "",
        "## Full-Dataset Streaming Image Statistics",
        "",
        f"- **Images analyzed:** `{clean_stats['total_images_analyzed']:,}`",
        f"- **Batch size:** `{clean_stats['batch_size_used']}`",
        f"- **Peak process RSS:** `{clean_stats['peak_process_rss_mb']:.2f} MB`",
        f"- **Mean image luminance (0–255):** `{lum['mean_of_image_means']:.2f}` (median `{lum['median_of_image_means']:.2f}`, range `{lum['min_image_mean']:.2f}` – `{lum['max_image_mean']:.2f}`)",
        f"- **Near-black sky background fraction (`max RGB ≤ 5`):** mean `{lum['mean_background_frac_max_le_5']*100:.2f}%`, median `{lum['median_background_frac_max_le_5']*100:.2f}%`",
        "",
        "### RGB Channel Summary",
        "",
        "| Channel | Mean Intensity | Median Intensity | Std Across Galaxies | Mean Within-Image Std |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Red (R) | {rgb['R']['mean_intensity']:.2f} | {rgb['R']['median_intensity']:.2f} | {rgb['R']['std_across_images']:.2f} | {rgb['R']['mean_within_image_std']:.2f} |",
        f"| Green (G) | {rgb['G']['mean_intensity']:.2f} | {rgb['G']['median_intensity']:.2f} | {rgb['G']['std_across_images']:.2f} | {rgb['G']['mean_within_image_std']:.2f} |",
        f"| Blue (B) | {rgb['B']['mean_intensity']:.2f} | {rgb['B']['median_intensity']:.2f} | {rgb['B']['std_across_images']:.2f} | {rgb['B']['mean_within_image_std']:.2f} |",
        "",
        f"- **Per-galaxy channel-mean correlations:** `r(R, G) = {corr['R_G']:.4f}`, `r(R, B) = {corr['R_B']:.4f}`, `r(G, B) = {corr['G_B']:.4f}`",
        "",
        "## Image-Quality Inspection (No Records Deleted)",
        "",
        f"- **Near-blank images (`std_lum < 2.0`):** `{qf['near_blank_std_lt_2']:,}`",
        f"- **Low-contrast images (`std_lum < 10.0`):** `{qf['low_contrast_std_lt_10']:,}`",
        f"- **Images with any saturated pixel (`= 255`):** `{qf['images_with_any_saturated_pixel_255']:,}`",
        f"- **Images with `> 1%` saturated pixels:** `{qf['images_with_gt_1pct_saturated_pixels']:,}`",
        "",
        "## Scientific Takeaway for Feature Extraction (Modules 3–5)",
        "",
        "Galaxy images are **strongly dominated by near-black sky background pixels** (`max RGB ≤ 5`). In Module 3 (colour histograms), we must be mindful of this dark-background spike so histograms capture the galaxy's luminous pixels rather than being dominated by black sky.",
        "",
        "## Generated Visualisations",
        "",
    ]
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_02_image_processing_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Module 2 image processing and exploration.")
    parser.add_argument("--batch-size", type=int, default=CONFIG.batches.processing_batch_size)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 2: Image Processing & Data Exploration ===")
    store = GalaxyImageStore(cache_size=256, config=CONFIG)

    # Verify transforms & lookup on a single sample galaxy
    sample_id = str(store.metadata.iloc[0]["galaxy_id"])
    im, meta = store.get_record(galaxy_id=sample_id)
    ok, issues = validate_image(im, expected_size=CONFIG.image_size, require_rgb=True)
    norm_01 = normalize_image(im, method="scale_01")
    norm_in = normalize_image(im, method="imagenet")
    thumb = make_thumbnail(im, max_size=(64, 64))
    _ = store.get_image(galaxy_id=sample_id)  # Verify cache hit
    print(f"Lookup OK: {sample_id} -> mode={im.mode}, size={im.size}, valid={ok}, issues={issues}")
    print(f"Normalise OK: scale_01={norm_01.shape} [{norm_01.min():.3f}, {norm_01.max():.3f}], "
          f"imagenet=[{norm_in.min():.3f}, {norm_in.max():.3f}], thumb={thumb.size}")
    print(f"LRU Cache test: {store.get_cache_stats()}")

    # Full-dataset streaming statistics
    stats = compute_dataset_image_statistics(store.handle, batch_size=args.batch_size, config=CONFIG)

    # Generate all 5 exploration figures
    plot_paths = generate_exploration_plots(store, stats, config=CONFIG)
    json_path, report_path = save_image_quality_stats_and_report(stats, plot_paths, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 2 COMPLETE")
    print("=" * 70)
    print(f"Analyzed images:   {stats['total_images_analyzed']:,}")
    print(f"Peak RAM (RSS):    {stats['peak_process_rss_mb']:.2f} MB")
    print(f"Mean luminance:    {stats['global_luminance']['mean_of_image_means']:.2f}")
    print(f"Sky bg (<=5):      {stats['global_luminance']['mean_background_frac_max_le_5']*100:.2f}%")
    print(f"Channel corr:      {stats['channel_mean_correlation']}")
    print(f"Quality flags:     blank={stats['quality_flags']['near_blank_std_lt_2']}, "
          f"low_contrast={stats['quality_flags']['low_contrast_std_lt_10']}, "
          f"any_sat={stats['quality_flags']['images_with_any_saturated_pixel_255']}, "
          f"sat>1%={stats['quality_flags']['images_with_gt_1pct_saturated_pixels']}")
    print(f"Stats JSON:        {json_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
