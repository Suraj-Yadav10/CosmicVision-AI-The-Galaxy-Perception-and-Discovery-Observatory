"""Traditional colour histogram feature extraction (Module 3).

Extracts normalised RGB (and optional HSV) colour histogram vectors for every
galaxy image using bounded batch streaming, saves them as a compact float32
NumPy array (`features/colour/colour_features.npy`) with metadata JSON, and
generates comparison visualisations.

Why foreground masking matters (from Module 2):
On average, 57.39% of pixels per image are near-black sky background
(`max RGB <= 5`). Without masking, bin 0 dominates the histogram and inflates
cosine similarity between morphologically unrelated galaxies. By default this
module masks dark sky pixels (`max RGB > bg_threshold`) when building colour
histograms, with safe fallback to all pixels if fewer than `min_fg_pixels`
foreground pixels are present.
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
import pandas as pd
import psutil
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
from src.image_processor import GalaxyImageStore, decode_image, ensure_rgb
from src.metadata_manager import load_metadata_csv

logger = logging.getLogger("cosmicvision.colour_extractor")

FEATURES_FILENAME = "colour_features.npy"
META_FILENAME = "colour_features_meta.json"


def _l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return an L2-normalised float32 copy of a 1D vector."""
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def _channel_hist_normalized(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    """Compute a probability-normalised 1D histogram (sum == 1.0)."""
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    hist_f = hist.astype(np.float32)
    total = float(hist_f.sum())
    if total > 0.0:
        hist_f /= total
    return hist_f


def extract_colour_vector(
    image: Image.Image | np.ndarray,
    rgb_bins: int = 32,
    include_hsv: bool = True,
    hsv_bins: int = 16,
    bg_threshold: int = 5,
    min_fg_pixels: int = 16,
) -> np.ndarray:
    """Extract a single L2-normalised colour histogram vector from an RGB galaxy image.

    Layout:
        - `[0 : 3 * rgb_bins]` : Per-channel R, G, B histograms (each sums to 1,
          then the RGB block is L2-normalised).
        - Optional `[3 * rgb_bins : 3 * rgb_bins + 3 * hsv_bins]` : Per-channel
          H, S, V histograms computed from uint8 PIL HSV conversion (each sums to 1,
          then the HSV block is L2-normalised).
        - Final concatenated vector is L2-normalised so dot product == cosine similarity.
    """
    if isinstance(image, Image.Image):
        pil_rgb = ensure_rgb(image)
        arr_rgb = np.asarray(pil_rgb, dtype=np.uint8)
    else:
        arr_rgb = np.asarray(image, dtype=np.uint8)
        if arr_rgb.ndim != 3 or arr_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB array (H, W, 3), got shape {arr_rgb.shape}")
        pil_rgb = Image.fromarray(arr_rgb, mode="RGB")

    # Optional sky-background masking so black sky does not dominate colour histograms
    if bg_threshold >= 0:
        fg_mask = arr_rgb.max(axis=2) > bg_threshold
        use_mask = int(fg_mask.sum()) >= min_fg_pixels
    else:
        fg_mask = None
        use_mask = False

    rgb_parts: list[np.ndarray] = []
    for c in range(3):
        pix = arr_rgb[..., c][fg_mask] if use_mask and fg_mask is not None else arr_rgb[..., c].ravel()
        rgb_parts.append(_channel_hist_normalized(pix, bins=rgb_bins, value_range=(0.0, 256.0)))
    rgb_block = _l2_normalize(np.concatenate(rgb_parts, axis=0))

    if not include_hsv:
        return rgb_block

    arr_hsv = np.asarray(pil_rgb.convert("HSV"), dtype=np.uint8)
    hsv_parts: list[np.ndarray] = []
    for c in range(3):
        pix = arr_hsv[..., c][fg_mask] if use_mask and fg_mask is not None else arr_hsv[..., c].ravel()
        hsv_parts.append(_channel_hist_normalized(pix, bins=hsv_bins, value_range=(0.0, 256.0)))
    hsv_block = _l2_normalize(np.concatenate(hsv_parts, axis=0))

    return _l2_normalize(np.concatenate([rgb_block, hsv_block], axis=0))


def validate_colour_features(
    features: np.ndarray,
    expected_rows: int | None = None,
    check_unit_norm: bool = True,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Validate numerical integrity, shape, sparsity, and L2 norms of feature array."""
    if features.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {features.shape}")

    n_rows, n_dims = features.shape
    non_finite = int((~np.isfinite(features)).sum())
    norms = np.linalg.norm(features, axis=1)
    zero_rows = int((norms <= 1e-8).sum())

    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Row count mismatch: features has {n_rows}, expected {expected_rows}")
    if non_finite > 0:
        raise ValueError(f"Found {non_finite} non-finite values in colour features.")
    if zero_rows > 0:
        raise ValueError(f"Found {zero_rows} all-zero vectors in colour features.")

    max_norm_err = float(np.max(np.abs(norms - 1.0))) if n_rows > 0 else 0.0
    unit_norm_ok = max_norm_err <= tol
    if check_unit_norm and not unit_norm_ok:
        raise ValueError(f"Feature vectors are not unit L2-normalised (max error={max_norm_err:.6f}).")

    report = {
        "shape": [int(n_rows), int(n_dims)],
        "dtype": str(features.dtype),
        "memory_mb": round(float(features.nbytes) / (1024**2), 2),
        "non_finite_count": non_finite,
        "zero_norm_rows": zero_rows,
        "min_value": round(float(features.min()), 6),
        "max_value": round(float(features.max()), 6),
        "mean_l2_norm": round(float(norms.mean()), 6),
        "max_unit_norm_error": round(max_norm_err, 8),
        "unit_norm_ok": bool(unit_norm_ok),
        "sparsity_exact_zero_pct": round(float((features == 0.0).mean() * 100.0), 2),
    }
    return report


def extract_and_cache_colour_features(
    handle: DatasetHandle | None = None,
    rgb_bins: int = CONFIG.colour_hist_bins,
    include_hsv: bool = True,
    hsv_bins: int = 16,
    bg_threshold: int = 5,
    batch_size: int | None = None,
    force: bool = False,
    config: ProjectConfig = CONFIG,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract colour histogram features for all galaxies and cache to disk.

    Reuses cached `features/colour/colour_features.npy` if parameters match and
    `force=False`.
    """
    out_dir = config.paths.colour_features_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / FEATURES_FILENAME
    meta_path = out_dir / META_FILENAME

    params = {
        "rgb_bins": int(rgb_bins),
        "include_hsv": bool(include_hsv),
        "hsv_bins": int(hsv_bins) if include_hsv else 0,
        "bg_threshold": int(bg_threshold),
        "normalization": "per_channel_prob_then_block_l2_then_joint_l2",
    }

    if not force and feat_path.is_file() and meta_path.is_file():
        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached_meta.get("params") == params:
            logger.info("Loading cached colour features from %s", feat_path)
            arr = np.load(feat_path)
            return arr, cached_meta

    ds_handle = handle or load_cosmicvision_dataset(
        config=config, try_primary_first=False, allow_network=False
    )
    eff_batch = batch_size or config.batches.colour_batch_size
    n_total = ds_handle.total_rows
    n_dims = 3 * rgb_bins + (3 * hsv_bins if include_hsv else 0)
    total_batches = (n_total + eff_batch - 1) // eff_batch

    features = np.empty((n_total, n_dims), dtype=np.float32)
    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    logger.info(
        "Extracting colour features: n=%d, dims=%d (rgb_bins=%d, hsv=%s, hsv_bins=%d, bg_thr=%d, batch=%d)",
        n_total, n_dims, rgb_bins, include_hsv, hsv_bins, bg_threshold, eff_batch,
    )

    pos = 0
    pbar = tqdm(
        iter_batches(ds_handle, batch_size=eff_batch, columns=["image"]),
        total=total_batches,
        desc="Extracting colour features",
        unit="batch",
    )
    for batch in pbar:
        for item in batch["image"]:
            im = ensure_rgb(decode_image(item))
            features[pos] = extract_colour_vector(
                im,
                rgb_bins=rgb_bins,
                include_hsv=include_hsv,
                hsv_bins=hsv_bins,
                bg_threshold=bg_threshold,
            )
            pos += 1
        rss_mb = proc.memory_info().rss / (1024**2)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb
        pbar.set_postfix(rss_mb=f"{rss_mb:.0f}")

    validation = validate_colour_features(features, expected_rows=n_total)

    np.save(feat_path, features)
    meta = {
        "module": "Module 3 - Traditional Colour Feature Extraction",
        "feature_file": feat_path.relative_to(config.paths.root).as_posix(),
        "params": params,
        "layout": {
            "rgb_slice": [0, 3 * rgb_bins],
            "r_slice": [0, rgb_bins],
            "g_slice": [rgb_bins, 2 * rgb_bins],
            "b_slice": [2 * rgb_bins, 3 * rgb_bins],
            "hsv_slice": [3 * rgb_bins, n_dims] if include_hsv else None,
            "h_slice": [3 * rgb_bins, 3 * rgb_bins + hsv_bins] if include_hsv else None,
            "s_slice": [3 * rgb_bins + hsv_bins, 3 * rgb_bins + 2 * hsv_bins] if include_hsv else None,
            "v_slice": [3 * rgb_bins + 2 * hsv_bins, n_dims] if include_hsv else None,
        },
        "batch_size_used": eff_batch,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "validation": validation,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Saved colour features to %s (shape=%s, %.2f MB, peak_rss=%.1f MB)",
        feat_path, features.shape, validation["memory_mb"], peak_rss_mb,
    )
    return features, meta


def load_colour_features(
    config: ProjectConfig = CONFIG,
    mmap_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load cached colour feature matrix and metadata JSON."""
    feat_path = config.paths.colour_features_dir / FEATURES_FILENAME
    meta_path = config.paths.colour_features_dir / META_FILENAME
    if not feat_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Cached colour features not found in '{config.paths.colour_features_dir}'. "
            "Run `python -m src.colour_extractor` first."
        )
    features = np.load(feat_path, mmap_mode=mmap_mode)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return features, meta


# ---------------------------------------------------------------------------
# Visualisations & Scientific Report
# ---------------------------------------------------------------------------

def generate_colour_plots(
    store: GalaxyImageStore,
    features: np.ndarray,
    meta: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> tuple[dict[str, str], dict[str, float]]:
    """Generate three Module 3 colour-representation visualisations."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    df = store.metadata
    clean = df[
        (df["flag_sersic_i"] == 0)
        & (df["flag_sersic_g"] == 0)
        & (df["sersic_n_i"] > 0)
        & (df["sersic_n_g"] > 0)
    ]
    rng = np.random.default_rng(config.random_seed)

    # Pick 4 contrasting example galaxies
    examples = [
        ("Low Sérsic Disk", int(rng.choice(clean.loc[clean["sersic_n_i"] < 0.6, "row_index"].to_numpy()))),
        ("Mid Sérsic Spiral", int(rng.choice(clean.loc[(clean["sersic_n_i"] >= 0.9) & (clean["sersic_n_i"] <= 1.2), "row_index"].to_numpy()))),
        ("High Sérsic Bulge", int(rng.choice(clean.loc[clean["sersic_n_i"] >= 3.5, "row_index"].to_numpy()))),
        ("Flagged Cutout", int(rng.choice(df.loc[df["flag_sersic_i"] == 1, "row_index"].to_numpy()))),
    ]

    rgb_bins = meta["params"]["rgb_bins"]
    include_hsv = meta["params"]["include_hsv"]
    hsv_bins = meta["params"]["hsv_bins"]
    bg_thr = meta["params"]["bg_threshold"]

    # 1. Sample galaxy colour representation comparison (raw vs masked RGB + HSV)
    n_cols = 4 if include_hsv else 3
    fig, axes = plt.subplots(len(examples), n_cols, figsize=(3.9 * n_cols, 3.0 * len(examples) + 0.8), facecolor=DARK_BG)
    fig.suptitle(
        f"Colour Representation Comparison — Raw vs. Sky-Masked (max RGB > {bg_thr})",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.99,
    )
    x_rgb = np.arange(rgb_bins)
    x_hsv = np.arange(hsv_bins)
    for r_idx, (role, row_idx) in enumerate(examples):
        im, gmeta = store.get_record(row_index=row_idx)
        vec_raw = extract_colour_vector(im, rgb_bins=rgb_bins, include_hsv=include_hsv, hsv_bins=hsv_bins, bg_threshold=-1)
        vec_msk = features[row_idx]

        axes[r_idx, 0].imshow(im)
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])
        axes[r_idx, 0].set_ylabel(role, color=ACCENT_BLUE, fontsize=9.2, fontweight="bold", labelpad=6)
        axes[r_idx, 0].set_title(
            f"{gmeta['simulation']} s{gmeta['snapshot']} #{gmeta['subhalo_id']}\n"
            f"n_g={gmeta['sersic_n_g']:.2f} | n_i={gmeta['sersic_n_i']:.2f}",
            color=TEXT_COLOR, fontsize=8,
        )
        for sp in axes[r_idx, 0].spines.values():
            sp.set_color("#2B3B5E")

        # Raw RGB (includes black sky spike)
        for c, col_hex in enumerate(["#F87171", "#34D399", "#60A5FA"]):
            axes[r_idx, 1].plot(x_rgb, vec_raw[c * rgb_bins : (c + 1) * rgb_bins], color=col_hex, linewidth=1.4)
        axes[r_idx, 1].set_title("Raw RGB Hist (incl. sky)" if r_idx == 0 else "", fontsize=9.5)
        axes[r_idx, 1].set_xlabel("Bin" if r_idx == len(examples) - 1 else "")
        _apply_dark_style(axes[r_idx, 1])

        # Masked RGB (galaxy signal)
        for c, col_hex in enumerate(["#F87171", "#34D399", "#60A5FA"]):
            axes[r_idx, 2].plot(x_rgb, vec_msk[c * rgb_bins : (c + 1) * rgb_bins], color=col_hex, linewidth=1.4)
        axes[r_idx, 2].set_title(f"Masked RGB Hist (> {bg_thr})" if r_idx == 0 else "", fontsize=9.5)
        axes[r_idx, 2].set_xlabel("Bin" if r_idx == len(examples) - 1 else "")
        _apply_dark_style(axes[r_idx, 2])

        if include_hsv:
            base = 3 * rgb_bins
            for c, (col_hex, lbl) in enumerate([("#FBBF24", "H"), ("#F472B6", "S"), ("#CBD5E1", "V")]):
                axes[r_idx, 3].plot(x_hsv, vec_msk[base + c * hsv_bins : base + (c + 1) * hsv_bins],
                                    color=col_hex, linewidth=1.5, label=lbl)
            axes[r_idx, 3].set_title(f"Masked HSV Hist ({hsv_bins} bins)" if r_idx == 0 else "", fontsize=9.5)
            axes[r_idx, 3].set_xlabel("Bin" if r_idx == len(examples) - 1 else "")
            if r_idx == 0:
                axes[r_idx, 3].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=7.5, ncol=3)
            _apply_dark_style(axes[r_idx, 3])

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "mod03_colour_feature_comparison.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["colour_feature_comparison"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Pairwise cosine similarity: Raw vs Sky-Masked (n=400 random sample)
    sample_idx = rng.choice(len(features), size=min(400, len(features)), replace=False)
    raw_vecs = np.stack(
        [
            extract_colour_vector(
                store.get_image(row_index=int(i)),
                rgb_bins=rgb_bins,
                include_hsv=include_hsv,
                hsv_bins=hsv_bins,
                bg_threshold=-1,
            )
            for i in sample_idx
        ],
        axis=0,
    )
    msk_vecs = features[sample_idx]
    tri = np.triu_indices(len(sample_idx), k=1)
    sim_raw = (raw_vecs @ raw_vecs.T)[tri]
    sim_msk = (msk_vecs @ msk_vecs.T)[tri]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        "Effect of Sky-Background Masking on Pairwise Cosine Similarity (n=400 Galaxies)",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    axes[0].hist(sim_raw, bins=50, color=ACCENT_ROSE, alpha=0.72, label=f"Raw (μ={sim_raw.mean():.3f}, σ={sim_raw.std():.3f})")
    axes[0].hist(sim_msk, bins=50, color=ACCENT_BLUE, alpha=0.72, label=f"Sky-masked (μ={sim_msk.mean():.3f}, σ={sim_msk.std():.3f})")
    axes[0].set_title("Distribution of Pairwise Cosine Similarities")
    axes[0].set_xlabel("Cosine Similarity")
    axes[0].set_ylabel("Pair Count")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[0])

    hb = axes[1].hexbin(sim_raw, sim_msk, gridsize=35, cmap="magma", mincnt=1)
    axes[1].plot([0, 1], [0, 1], color=TEXT_COLOR, linestyle="--", linewidth=1.0)
    axes[1].set_title("Raw vs. Masked Pairwise Similarity")
    axes[1].set_xlabel("Raw Cosine Similarity (incl. black sky)")
    axes[1].set_ylabel(f"Masked Cosine Similarity (max RGB > {bg_thr})")
    cb = fig.colorbar(hb, ax=axes[1])
    cb.set_label("Pair Density", color=TEXT_COLOR, fontsize=8.5)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod03_raw_vs_masked_cosine_similarity.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["raw_vs_masked_cosine_similarity"] = p2.relative_to(config.paths.root).as_posix()

    # 3. Feature matrix summary (mean & std across dataset + L2 norm check)
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0)
    dims = np.arange(features.shape[1])
    norms = np.linalg.norm(features, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        f"Colour Feature Matrix Summary — Shape {features.shape[0]:,} × {features.shape[1]}",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    axes[0].plot(dims, feat_mean, color=ACCENT_BLUE, linewidth=1.5, label="Mean")
    axes[0].fill_between(dims, np.maximum(feat_mean - feat_std, 0.0), feat_mean + feat_std,
                         color=ACCENT_VIOLET, alpha=0.30, label="±1 Std")
    for boundary in [rgb_bins, 2 * rgb_bins, 3 * rgb_bins]:
        axes[0].axvline(boundary - 0.5, color="#64748B", linestyle=":", linewidth=0.9)
    if include_hsv:
        for boundary in [3 * rgb_bins + hsv_bins, 3 * rgb_bins + 2 * hsv_bins]:
            axes[0].axvline(boundary - 0.5, color="#64748B", linestyle=":", linewidth=0.9)
    axes[0].set_title("Mean & Spread per Feature Dimension (R | G | B" + (" | H | S | V)" if include_hsv else ")"))
    axes[0].set_xlabel("Feature Index")
    axes[0].set_ylabel("Normalised Value")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[0])

    norm_err = norms.astype(np.float64) - 1.0
    max_abs_err = float(np.max(np.abs(norm_err)))
    span = max(max_abs_err * 1.2, 1e-6)
    axes[1].hist(norm_err, bins=30, range=(-span, span), color=ACCENT_EMERALD, alpha=0.82)
    axes[1].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.2)
    axes[1].set_title(f"L2 Norm Error (||v|| − 1, max |err| = {max_abs_err:.2e})")
    axes[1].set_xlabel("L2 Norm − 1.0")
    axes[1].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod03_feature_space_summary.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["feature_space_summary"] = p3.relative_to(config.paths.root).as_posix()

    return saved, {
        "raw_pairwise_sim_mean": round(float(sim_raw.mean()), 4),
        "raw_pairwise_sim_std": round(float(sim_raw.std()), 4),
        "masked_pairwise_sim_mean": round(float(sim_msk.mean()), 4),
        "masked_pairwise_sim_std": round(float(sim_msk.std()), 4),
    }


def write_colour_report(
    meta: dict[str, Any],
    plot_paths: dict[str, str],
    sim_comparison: dict[str, float],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Write reports/module_03_colour_features_report.md."""
    p = meta["params"]
    val = meta["validation"]
    lines = [
        "# Module 3 — Traditional Colour Feature Extraction Report",
        "",
        "## Configuration & Feature Design",
        "",
        f"- **Cached array:** `{meta['feature_file']}`",
        f"- **Shape / dtype:** `{val['shape']}`, `{val['dtype']}` (`{val['memory_mb']:.2f} MB`)",
        f"- **RGB bins per channel:** `{p['rgb_bins']}` (`{3 * p['rgb_bins']}` RGB dims)",
        f"- **Include HSV:** `{p['include_hsv']}` (bins per channel: `{p['hsv_bins']}`, `{3 * p['hsv_bins']}` HSV dims)",
        f"- **Sky-background mask:** `max(R, G, B) > {p['bg_threshold']}` (fallback to all pixels if fewer than 16 foreground pixels)",
        f"- **Normalisation:** `{p['normalization']}` (unit L2 norm for cosine similarity)",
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
        "## Why Sky-Background Masking Was Evaluated (n=400 Random Sample)",
        "",
        "| Mode | Mean Pairwise Cosine Similarity | Std Dev (Discrimination Spread) |",
        "| :--- | ---: | ---: |",
        f"| Raw (including black sky) | {sim_comparison['raw_pairwise_sim_mean']:.4f} | {sim_comparison['raw_pairwise_sim_std']:.4f} |",
        f"| Sky-masked (`max RGB > {p['bg_threshold']}`) | {sim_comparison['masked_pairwise_sim_mean']:.4f} | {sim_comparison['masked_pairwise_sim_std']:.4f} |",
        "",
        "Masking out the dominant near-black sky pixels (`57.39%` average area identified in Module 2) prevents bin 0 from inflating baseline similarity across unrelated galaxies.",
        "",
        "## Generated Visualisations",
        "",
    ]
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_03_colour_features_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and cache Module 3 colour histogram features.")
    parser.add_argument("--bins", type=int, default=CONFIG.colour_hist_bins)
    parser.add_argument("--hsv-bins", type=int, default=16)
    parser.add_argument("--no-hsv", action="store_true")
    parser.add_argument("--bg-threshold", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batches.colour_batch_size)
    parser.add_argument("--force", action="store_true", help="Recompute even if cache exists.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 3: Traditional Colour Feature Extraction ===")
    handle = load_cosmicvision_dataset(config=CONFIG, try_primary_first=False, allow_network=False)
    features, meta = extract_and_cache_colour_features(
        handle=handle,
        rgb_bins=args.bins,
        include_hsv=not args.no_hsv,
        hsv_bins=args.hsv_bins,
        bg_threshold=args.bg_threshold,
        batch_size=args.batch_size,
        force=args.force,
        config=CONFIG,
    )

    # Confirm reload via mmap works cleanly
    reloaded, _ = load_colour_features(config=CONFIG, mmap_mode="r")
    assert reloaded.shape == features.shape

    store = GalaxyImageStore(handle=handle, metadata_df=load_metadata_csv(config=CONFIG), cache_size=256, config=CONFIG)
    plot_paths, sim_comp = generate_colour_plots(store, features, meta, config=CONFIG)
    report_path = write_colour_report(meta, plot_paths, sim_comp, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 3 COMPLETE")
    print("=" * 70)
    print(f"Feature file:      {meta['feature_file']}")
    print(f"Shape / dtype:     {meta['validation']['shape']} / {meta['validation']['dtype']} ({meta['validation']['memory_mb']:.2f} MB)")
    print(f"Unit L2 norm OK:   {meta['validation']['unit_norm_ok']} (max err={meta['validation']['max_unit_norm_error']:.2e})")
    print(f"Peak RAM (RSS):    {meta['peak_process_rss_mb']:.2f} MB")
    print(f"Raw vs Masked sim: raw={sim_comp['raw_pairwise_sim_mean']:.4f}±{sim_comp['raw_pairwise_sim_std']:.4f} "
          f"vs masked={sim_comp['masked_pairwise_sim_mean']:.4f}±{sim_comp['masked_pairwise_sim_std']:.4f}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
