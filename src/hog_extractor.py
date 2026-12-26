"""HOG structural feature extraction using scikit-image (Module 4).

Extracts Histogram of Oriented Gradients (HOG) structural descriptors from
consistent grayscale galaxy luminance images, along with explicit gradient
magnitude and orientation utilities for inspection and visualisation.

Design choices for galaxy morphology on CPU / 8 GB RAM:
- Grayscale luminance: ITU-R BT.601 via `normalize_image(..., "scale_01")`.
- `transform_sqrt=True`: power-law (gamma=0.5) compression boosts faint outer
  spiral arms relative to the bright galactic core.
- `orientations=8`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`,
  `block_norm="L2-Hys"` on full 128×128 images -> 7×7×4×8 = 1,568 dims
  (~257 MB float32 across 42,998 galaxies).
- Uses `np.lib.format.open_memmap` during extraction and `mmap_mode="r"` on
  reload so peak RAM stays well within the 8 GB budget.
- Final per-galaxy vector is L2-normalised so dot product == cosine similarity.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from numpy.lib.format import open_memmap
from PIL import Image
from skimage.feature import hog
from tqdm import tqdm

from src.config import CONFIG, ProjectConfig, configure_cpu_execution, ensure_directories, setup_logging
from src.data_validator import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_EMERALD,
    ACCENT_VIOLET,
    DARK_BG,
    MUTED_TEXT,
    PANEL_BG,
    TEXT_COLOR,
    _apply_dark_style,
)
from src.dataset_loader import DatasetHandle, iter_batches, load_cosmicvision_dataset
from src.image_processor import GalaxyImageStore, decode_image, ensure_rgb, normalize_image
from src.metadata_manager import load_metadata_csv

logger = logging.getLogger("cosmicvision.hog_extractor")

FEATURES_FILENAME = "hog_features.npy"
META_FILENAME = "hog_features_meta.json"


def _to_luminance(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert an RGB image to float32 grayscale luminance in [0.0, 1.0]."""
    arr = normalize_image(ensure_rgb(image) if isinstance(image, Image.Image) else image, method="scale_01")
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return np.clip(lum, 0.0, 1.0).astype(np.float32, copy=False)


def _l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return an L2-normalised float32 copy of a 1D vector."""
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def compute_gradients(
    image: Image.Image | np.ndarray,
    apply_sqrt: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute grayscale image, gradient magnitude, and unsigned orientation [0, 180°)."""
    gray = _to_luminance(image)
    if apply_sqrt:
        gray = np.sqrt(np.maximum(gray, 0.0)).astype(np.float32, copy=False)
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy).astype(np.float32, copy=False)
    orientation_deg = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32, copy=False)
    return gray, magnitude, orientation_deg


def extract_hog_vector(
    image: Image.Image | np.ndarray,
    orientations: int = 8,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    block_norm: str = "L2-Hys",
    transform_sqrt: bool = True,
    visualize: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract an L2-normalised HOG feature vector for a single galaxy image."""
    gray = _to_luminance(image)
    if visualize:
        feat, hog_img = hog(
            gray,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm=block_norm,
            transform_sqrt=transform_sqrt,
            visualize=True,
            feature_vector=True,
        )
        return _l2_normalize(feat.astype(np.float32, copy=False)), hog_img.astype(np.float32, copy=False)

    feat = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
        visualize=False,
        feature_vector=True,
    )
    return _l2_normalize(feat.astype(np.float32, copy=False))


def validate_hog_features(
    features: np.ndarray,
    expected_rows: int | None = None,
    chunk_size: int = 4096,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Validate a (possibly memory-mapped) HOG matrix in bounded chunks."""
    if features.ndim != 2:
        raise ValueError(f"Expected 2D HOG matrix, got shape {features.shape}")

    n_rows, n_dims = features.shape
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Row mismatch: HOG has {n_rows}, expected {expected_rows}")

    non_finite = 0
    zero_rows = 0
    max_norm_err = 0.0
    norm_sum = 0.0
    min_val = np.inf
    max_val = -np.inf
    exact_zeros = 0

    for start in range(0, n_rows, chunk_size):
        chunk = np.asarray(features[start : start + chunk_size], dtype=np.float32)
        non_finite += int((~np.isfinite(chunk)).sum())
        norms = np.linalg.norm(chunk, axis=1)
        zero_rows += int((norms <= 1e-8).sum())
        norm_sum += float(norms.sum())
        if norms.size:
            max_norm_err = max(max_norm_err, float(np.max(np.abs(norms - 1.0))))
            min_val = min(min_val, float(chunk.min()))
            max_val = max(max_val, float(chunk.max()))
        exact_zeros += int((chunk == 0.0).sum())

    if non_finite > 0:
        raise ValueError(f"Found {non_finite} non-finite values in HOG features.")
    if zero_rows > 0:
        raise ValueError(f"Found {zero_rows} zero-norm rows in HOG features.")
    if max_norm_err > tol:
        raise ValueError(f"HOG vectors are not unit L2-normalised (max err={max_norm_err:.6f}).")

    n_bytes = int(n_rows) * int(n_dims) * np.dtype(features.dtype).itemsize
    return {
        "shape": [int(n_rows), int(n_dims)],
        "dtype": str(features.dtype),
        "file_size_mb": round(n_bytes / (1024**2), 2),
        "non_finite_count": non_finite,
        "zero_norm_rows": zero_rows,
        "min_value": round(float(min_val), 6),
        "max_value": round(float(max_val), 6),
        "mean_l2_norm": round(norm_sum / max(n_rows, 1), 6),
        "max_unit_norm_error": round(max_norm_err, 8),
        "unit_norm_ok": True,
        "sparsity_exact_zero_pct": round(100.0 * exact_zeros / max(n_rows * n_dims, 1), 2),
    }


def extract_and_cache_hog_features(
    handle: DatasetHandle | None = None,
    orientations: int = 8,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    block_norm: str = "L2-Hys",
    transform_sqrt: bool = True,
    batch_size: int | None = None,
    force: bool = False,
    config: ProjectConfig = CONFIG,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract HOG features into a disk-backed memmap `.npy` and cache metadata."""
    out_dir = config.paths.hog_features_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / FEATURES_FILENAME
    meta_path = out_dir / META_FILENAME

    params = {
        "orientations": int(orientations),
        "pixels_per_cell": list(pixels_per_cell),
        "cells_per_block": list(cells_per_block),
        "block_norm": str(block_norm),
        "transform_sqrt": bool(transform_sqrt),
        "grayscale_formula": "0.299*R + 0.587*G + 0.114*B (scale_01)",
        "normalization": "skimage_block_norm_then_vector_l2",
    }

    if not force and feat_path.is_file() and meta_path.is_file():
        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached_meta.get("params") == params:
            logger.info("Loading cached HOG features (mmap) from %s", feat_path)
            arr = np.load(feat_path, mmap_mode="r")
            return arr, cached_meta

    ds_handle = handle or load_cosmicvision_dataset(
        config=config, try_primary_first=False, allow_network=False
    )
    eff_batch = batch_size or config.batches.hog_batch_size
    n_total = ds_handle.total_rows
    total_batches = (n_total + eff_batch - 1) // eff_batch

    # Determine exact vector dimension from a dummy 128x128 (or configured) image
    h, w = config.image_size
    probe = np.zeros((h, w, 3), dtype=np.uint8)
    probe_vec = extract_hog_vector(
        probe,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
    )
    n_dims = int(probe_vec.shape[0])

    # Write directly to disk-backed .npy memmap to keep RAM usage minimal
    mm = open_memmap(feat_path, mode="w+", dtype=np.float32, shape=(n_total, n_dims))
    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    logger.info(
        "Extracting HOG features: n=%d, dims=%d (ori=%d, ppc=%s, cpb=%s, norm=%s, sqrt=%s, batch=%d)",
        n_total, n_dims, orientations, pixels_per_cell, cells_per_block, block_norm, transform_sqrt, eff_batch,
    )

    pos = 0
    pbar = tqdm(
        iter_batches(ds_handle, batch_size=eff_batch, columns=["image"]),
        total=total_batches,
        desc="Extracting HOG features",
        unit="batch",
    )
    for batch in pbar:
        items = batch["image"]
        buf = np.empty((len(items), n_dims), dtype=np.float32)
        for i, item in enumerate(items):
            im = ensure_rgb(decode_image(item))
            buf[i] = extract_hog_vector(
                im,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                block_norm=block_norm,
                transform_sqrt=transform_sqrt,
            )
        mm[pos : pos + len(items)] = buf
        pos += len(items)
        if pos % (eff_batch * 16) == 0:
            mm.flush()
        rss_mb = proc.memory_info().rss / (1024**2)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb
        pbar.set_postfix(rss_mb=f"{rss_mb:.0f}")

    mm.flush()
    del mm  # Close writer before reopening read-only

    arr = np.load(feat_path, mmap_mode="r")
    validation = validate_hog_features(arr, expected_rows=n_total)

    meta = {
        "module": "Module 4 - HOG Structural Feature Extraction",
        "feature_file": feat_path.relative_to(config.paths.root).as_posix(),
        "params": params,
        "batch_size_used": eff_batch,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "validation": validation,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Saved HOG features to %s (shape=%s, %.2f MB, peak_rss=%.1f MB)",
        feat_path, arr.shape, validation["file_size_mb"], peak_rss_mb,
    )
    return arr, meta


def load_hog_features(
    config: ProjectConfig = CONFIG,
    mmap_mode: str | None = "r",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load cached HOG feature matrix (memory-mapped by default) and metadata."""
    feat_path = config.paths.hog_features_dir / FEATURES_FILENAME
    meta_path = config.paths.hog_features_dir / META_FILENAME
    if not feat_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Cached HOG features not found in '{config.paths.hog_features_dir}'. "
            "Run `python -m src.hog_extractor` first."
        )
    features = np.load(feat_path, mmap_mode=mmap_mode)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return features, meta


# ---------------------------------------------------------------------------
# Visualisations & Report
# ---------------------------------------------------------------------------

def generate_hog_plots(
    store: GalaxyImageStore,
    features: np.ndarray,
    meta: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> tuple[dict[str, str], dict[str, float]]:
    """Generate three Module 4 HOG structural visualisations."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    p = meta["params"]
    ori = p["orientations"]
    ppc = tuple(p["pixels_per_cell"])
    cpb = tuple(p["cells_per_block"])
    bnorm = p["block_norm"]
    tsqrt = p["transform_sqrt"]

    df = store.metadata
    clean = df[
        (df["flag_sersic_i"] == 0)
        & (df["flag_sersic_g"] == 0)
        & (df["sersic_n_i"] > 0)
        & (df["sersic_n_g"] > 0)
    ]
    rng = np.random.default_rng(config.random_seed)

    examples = [
        ("Low Sérsic Disk", int(rng.choice(clean.loc[clean["sersic_n_i"] < 0.6, "row_index"].to_numpy()))),
        ("Mid Sérsic Spiral", int(rng.choice(clean.loc[(clean["sersic_n_i"] >= 0.9) & (clean["sersic_n_i"] <= 1.2), "row_index"].to_numpy()))),
        ("High Sérsic Bulge", int(rng.choice(clean.loc[clean["sersic_n_i"] >= 3.5, "row_index"].to_numpy()))),
        ("Flagged Cutout", int(rng.choice(df.loc[df["flag_sersic_i"] == 1, "row_index"].to_numpy()))),
    ]

    # 1. Structural decomposition: RGB | sqrt-Gray | Grad Magnitude | Grad Orientation | HOG Viz
    fig, axes = plt.subplots(len(examples), 5, figsize=(16.5, 12.2), facecolor=DARK_BG)
    fig.suptitle(
        f"HOG Structural Feature Decomposition (ori={ori}, cell={ppc}, block={cpb}, {bnorm})",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.985,
    )
    ori_profiles: list[tuple[str, np.ndarray, np.ndarray]] = []
    for r_idx, (role, row_idx) in enumerate(examples):
        im, gmeta = store.get_record(row_index=row_idx)
        gray_sqrt, mag, ang = compute_gradients(im, apply_sqrt=tsqrt)
        _, hog_img = extract_hog_vector(
            im, orientations=ori, pixels_per_cell=ppc, cells_per_block=cpb,
            block_norm=bnorm, transform_sqrt=tsqrt, visualize=True,
        )
        ori_profiles.append((role, mag, ang))

        panels = [
            (im, None, f"{gmeta['simulation']} s{gmeta['snapshot']} #{gmeta['subhalo_id']}\nn_g={gmeta['sersic_n_g']:.2f} | n_i={gmeta['sersic_n_i']:.2f}"),
            (gray_sqrt, "inferno", "√-Luminance" if r_idx == 0 else ""),
            (mag, "magma", "Gradient Magnitude" if r_idx == 0 else ""),
            (ang, "twilight", "Orientation (0–180°)" if r_idx == 0 else ""),
            (hog_img, "viridis", "HOG Cells" if r_idx == 0 else ""),
        ]
        for c_idx, (data, cmap, title) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(data, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#2B3B5E")
            if title:
                ax.set_title(title, color=TEXT_COLOR, fontsize=8.8, pad=4)
            if c_idx == 0:
                ax.set_ylabel(role, color=ACCENT_BLUE, fontsize=9.2, fontweight="bold", labelpad=6)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "mod04_hog_structure_comparison.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["hog_structure_comparison"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Gradient orientation histograms (weighted by magnitude) for the 4 examples
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        "Gradient Magnitude & Orientation Profiles Across Galaxy Types",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    palette = [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_AMBER, ACCENT_VIOLET]
    for (role, mag, ang), col_hex in zip(ori_profiles, palette):
        hist_ang, edges = np.histogram(ang.ravel(), bins=18, range=(0, 180), weights=mag.ravel())
        if hist_ang.sum() > 0:
            hist_ang = hist_ang / hist_ang.sum()
        centers = 0.5 * (edges[:-1] + edges[1:])
        axes[0].plot(centers, hist_ang, marker="o", markersize=3.5, linewidth=1.6, color=col_hex, label=role)

        mag_pos = mag[mag > 0.01]
        axes[1].hist(mag_pos, bins=40, histtype="step", linewidth=1.6, density=True, color=col_hex, label=role)

    axes[0].set_title("Magnitude-Weighted Orientation Histogram")
    axes[0].set_xlabel("Gradient Angle (degrees, unsigned 0–180°)")
    axes[0].set_ylabel("Weighted Fraction")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[0])

    axes[1].set_title("Non-Zero Gradient Magnitude Density (> 0.01)")
    axes[1].set_xlabel("Gradient Magnitude")
    axes[1].set_ylabel("Density")
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod04_gradient_orientation_profiles.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["gradient_orientation_profiles"] = p2.relative_to(config.paths.root).as_posix()

    # 3. HOG feature matrix summary (sample of 2,000 for speed/low RAM + cosine sim on 400)
    sub_stat_idx = np.sort(rng.choice(len(features), size=min(2000, len(features)), replace=False))
    sub_feats = np.asarray(features[sub_stat_idx], dtype=np.float32)
    feat_mean = sub_feats.mean(axis=0)
    feat_std = sub_feats.std(axis=0)
    norms = np.linalg.norm(sub_feats, axis=1)

    sim_idx = np.sort(rng.choice(len(features), size=min(400, len(features)), replace=False))
    sim_vecs = np.asarray(features[sim_idx], dtype=np.float32)
    tri = np.triu_indices(len(sim_idx), k=1)
    pair_sim = (sim_vecs @ sim_vecs.T)[tri]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        f"HOG Feature Matrix Summary — Shape {features.shape[0]:,} × {features.shape[1]:,}",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    dims = np.arange(features.shape[1])
    axes[0].plot(dims, feat_mean, color=ACCENT_BLUE, linewidth=0.6, alpha=0.9, label="Mean")
    axes[0].fill_between(dims, np.maximum(feat_mean - feat_std, 0.0), feat_mean + feat_std,
                         color=ACCENT_VIOLET, alpha=0.25, label="±1 Std")
    axes[0].set_title("Mean & Spread per Dimension (n=2,000 sample)")
    axes[0].set_xlabel("HOG Feature Index")
    axes[0].set_ylabel("Normalised Value")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[0])

    norm_err = norms.astype(np.float64) - 1.0
    max_abs_err = float(np.max(np.abs(norm_err)))
    span = max(max_abs_err * 1.2, 1e-6)
    axes[1].hist(norm_err, bins=30, range=(-span, span), color=ACCENT_EMERALD, alpha=0.82)
    axes[1].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.2)
    axes[1].set_title(f"L2 Norm Error (max |err| = {max_abs_err:.2e})")
    axes[1].set_xlabel("L2 Norm − 1.0")
    axes[1].set_ylabel("Galaxy Count (sample)")
    _apply_dark_style(axes[1])

    axes[2].hist(pair_sim, bins=50, color=ACCENT_AMBER, alpha=0.82)
    axes[2].axvline(pair_sim.mean(), color=TEXT_COLOR, linestyle="--", linewidth=1.2,
                    label=f"μ={pair_sim.mean():.3f}, σ={pair_sim.std():.3f}")
    axes[2].set_title("Pairwise Cosine Similarity (n=400 sample)")
    axes[2].set_xlabel("Cosine Similarity")
    axes[2].set_ylabel("Pair Count")
    axes[2].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod04_hog_feature_summary.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["hog_feature_summary"] = p3.relative_to(config.paths.root).as_posix()

    return saved, {
        "hog_pairwise_sim_mean": round(float(pair_sim.mean()), 4),
        "hog_pairwise_sim_std": round(float(pair_sim.std()), 4),
    }


def write_hog_report(
    meta: dict[str, Any],
    plot_paths: dict[str, str],
    sim_stats: dict[str, float],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Write reports/module_04_hog_features_report.md."""
    p = meta["params"]
    val = meta["validation"]
    lines = [
        "# Module 4 — HOG Structural Feature Extraction Report",
        "",
        "## HOG Parameters & Configuration",
        "",
        f"- **Cached array:** `{meta['feature_file']}`",
        f"- **Shape / dtype:** `{val['shape']}`, `{val['dtype']}` (`{val['file_size_mb']:.2f} MB`, memory-mapped)",
        f"- **Orientations:** `{p['orientations']}`",
        f"- **Pixels per cell:** `{p['pixels_per_cell']}` (8×8 cell grid on 128×128 images)",
        f"- **Cells per block:** `{p['cells_per_block']}` (7×7 overlapping blocks)",
        f"- **Block norm:** `{p['block_norm']}`",
        f"- **Power-law compression (`transform_sqrt`):** `{p['transform_sqrt']}`",
        f"- **Grayscale preprocessing:** `{p['grayscale_formula']}`",
        f"- **Batch size / Peak RAM:** `{meta['batch_size_used']}` / `{meta['peak_process_rss_mb']:.2f} MB`",
        "",
        "## Numerical Validation",
        "",
        f"- **Non-finite values:** `{val['non_finite_count']}`",
        f"- **Zero-norm rows:** `{val['zero_norm_rows']}`",
        f"- **Value range:** `[{val['min_value']:.6f}, {val['max_value']:.6f}]`",
        f"- **Mean L2 norm:** `{val['mean_l2_norm']:.6f}` (max deviation from 1.0: `{val['max_unit_norm_error']:.2e}`)",
        f"- **Exact-zero sparsity:** `{val['sparsity_exact_zero_pct']:.2f}%`",
        "",
        "## Similarity Distribution Preview (n=400 Random Sample)",
        "",
        f"- **Mean pairwise cosine similarity:** `{sim_stats['hog_pairwise_sim_mean']:.4f}`",
        f"- **Std dev (discrimination spread):** `{sim_stats['hog_pairwise_sim_std']:.4f}`",
        "",
        "*(Note: HOG is sensitive to spatial orientation and galaxy position angle/size on the cutout; this structural sensitivity creates informative disagreements with rotation-invariant colour histograms in Module 7 GSDA.)*",
        "",
        "## Generated Visualisations",
        "",
    ]
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_04_hog_features_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and cache Module 4 HOG features.")
    parser.add_argument("--orientations", type=int, default=8)
    parser.add_argument("--cell-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--no-sqrt", action="store_true")
    parser.add_argument("--batch-size", type=int, default=CONFIG.batches.hog_batch_size)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 4: HOG Structural Feature Extraction ===")
    handle = load_cosmicvision_dataset(config=CONFIG, try_primary_first=False, allow_network=False)
    features, meta = extract_and_cache_hog_features(
        handle=handle,
        orientations=args.orientations,
        pixels_per_cell=(args.cell_size, args.cell_size),
        cells_per_block=(args.block_size, args.block_size),
        transform_sqrt=not args.no_sqrt,
        batch_size=args.batch_size,
        force=args.force,
        config=CONFIG,
    )

    store = GalaxyImageStore(handle=handle, metadata_df=load_metadata_csv(config=CONFIG), cache_size=256, config=CONFIG)
    plot_paths, sim_stats = generate_hog_plots(store, features, meta, config=CONFIG)
    report_path = write_hog_report(meta, plot_paths, sim_stats, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 4 COMPLETE")
    print("=" * 70)
    print(f"Feature file:      {meta['feature_file']}")
    print(f"Shape / dtype:     {meta['validation']['shape']} / {meta['validation']['dtype']} ({meta['validation']['file_size_mb']:.2f} MB)")
    print(f"Unit L2 norm OK:   {meta['validation']['unit_norm_ok']} (max err={meta['validation']['max_unit_norm_error']:.2e})")
    print(f"Peak RAM (RSS):    {meta['peak_process_rss_mb']:.2f} MB")
    print(f"Pairwise sim:      {sim_stats['hog_pairwise_sim_mean']:.4f} ± {sim_stats['hog_pairwise_sim_std']:.4f}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
