"""Pretrained ResNet18 CPU feature extractor (Module 5).

Extracts 512-dimensional L2-normalised visual embeddings for all galaxy images
using `torchvision.models.resnet18` in CPU-only evaluation mode with gradients
disabled and the ImageNet classification head removed.

Engineering safeguards for CPU / 8 GB RAM:
- Strictly CPU-only (`device = "cpu"`, `torch.inference_mode()`).
- Small configurable batches (`batch_size=16` by default).
- Processes images at native 128×128 resolution (ResNet18 uses
  AdaptiveAvgPool2d((1, 1)), so no unnecessary upsampling blur and ~3× faster
  CPU inference; configurable via `--image-size 224` if desired).
- Streams directly into a disk-backed `.npy` memmap (`84 MB` total) with
  periodic checkpointing so long CPU runs can safely resume if interrupted.
- Uses ImageNet mean/std normalisation from `src/image_processor.py`.

Scientific scope & limitations:
- ResNet18 is pretrained on natural terrestrial photographs (ImageNet-1K), not
  astronomical images. Its embeddings capture generic mid/high-level texture,
  contrast, contour, and colour patterns rather than calibrated physical galaxy
  properties. This domain shift is a central reason to compare CNN rankings
  against colour and HOG representations in Module 7 (GSDA).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn as nn
from numpy.lib.format import open_memmap
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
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
from src.image_processor import (
    GalaxyImageStore,
    decode_image,
    ensure_rgb,
    normalize_image,
    resize_image,
)
from src.metadata_manager import load_metadata_csv

logger = logging.getLogger("cosmicvision.cnn_extractor")

FEATURES_FILENAME = "cnn_embeddings.npy"
META_FILENAME = "cnn_embeddings_meta.json"
PROGRESS_FILENAME = "cnn_progress.json"
EMBEDDING_DIM = 512


def build_resnet18_feature_extractor(device: str = "cpu") -> tuple[nn.Module, str]:
    """Load pretrained ResNet18 on CPU with its classification head removed.

    Returns:
        (model, weights_description)
    """
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    # Replace the 1000-class linear head with identity -> 512-d pooled embedding
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    return model, str(weights)


def _preprocess_batch(
    items: list[Any],
    image_size: int = 128,
) -> torch.Tensor:
    """Decode, RGB-convert, optionally resize, and ImageNet-normalise a batch."""
    batch_np = np.empty((len(items), 3, image_size, image_size), dtype=np.float32)
    for i, item in enumerate(items):
        im = ensure_rgb(decode_image(item))
        if im.size != (image_size, image_size):
            im = resize_image(im, target_size=(image_size, image_size))
        arr = normalize_image(im, method="imagenet")  # (H, W, 3) float32
        batch_np[i] = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(batch_np)


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise each row of a 2D float32 array in place."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = (mat / safe_norms).astype(np.float32, copy=False)
    out[(norms.ravel() <= eps)] = 0.0
    return out


def validate_cnn_embeddings(
    features: np.ndarray,
    expected_rows: int | None = None,
    expected_dim: int = EMBEDDING_DIM,
    chunk_size: int = 4096,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Validate numerical integrity, shape, variance, and unit L2 norms."""
    if features.ndim != 2:
        raise ValueError(f"Expected 2D CNN embeddings, got shape {features.shape}")
    n_rows, n_dims = features.shape
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Row mismatch: embeddings has {n_rows}, expected {expected_rows}")
    if n_dims != expected_dim:
        raise ValueError(f"Dim mismatch: embeddings has {n_dims}, expected {expected_dim}")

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
        raise ValueError(f"Found {non_finite} non-finite values in CNN embeddings.")
    if zero_rows > 0:
        raise ValueError(f"Found {zero_rows} zero-norm rows in CNN embeddings.")
    if max_norm_err > tol:
        raise ValueError(f"CNN embeddings not unit L2-normalised (max err={max_norm_err:.6f}).")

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


def extract_and_cache_cnn_embeddings(
    handle: DatasetHandle | None = None,
    image_size: int = 128,
    batch_size: int | None = None,
    force: bool = False,
    config: ProjectConfig = CONFIG,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract pretrained ResNet18 CPU embeddings with memmap & resume support."""
    out_dir = config.paths.cnn_features_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / FEATURES_FILENAME
    meta_path = out_dir / META_FILENAME
    prog_path = out_dir / PROGRESS_FILENAME

    params = {
        "model": "resnet18",
        "weights": "ResNet18_Weights.DEFAULT",
        "layer": "global_avg_pool (fc replaced by Identity)",
        "embedding_dim": EMBEDDING_DIM,
        "image_size": int(image_size),
        "preprocessing": "RGB -> ImageNet mean/std normalization",
        "normalization": "row_l2",
        "device": "cpu",
    }

    if not force and feat_path.is_file() and meta_path.is_file():
        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached_meta.get("params") == params:
            logger.info("Loading cached CNN embeddings (mmap) from %s", feat_path)
            arr = np.load(feat_path, mmap_mode="r")
            return arr, cached_meta

    ds_handle = handle or load_cosmicvision_dataset(
        config=config, try_primary_first=False, allow_network=False
    )
    eff_batch = batch_size or config.batches.cnn_batch_size
    n_total = ds_handle.total_rows
    total_batches = (n_total + eff_batch - 1) // eff_batch

    # Resume check
    start_row = 0
    if not force and feat_path.is_file() and prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        if prog.get("params") == params and 0 < prog.get("completed_rows", 0) < n_total:
            start_row = int(prog["completed_rows"])
            logger.info("Resuming CNN extraction from row %d / %d", start_row, n_total)

    if start_row > 0:
        mm = open_memmap(feat_path, mode="r+")
    else:
        mm = open_memmap(feat_path, mode="w+", dtype=np.float32, shape=(n_total, EMBEDDING_DIM))

    configure_cpu_execution(config)
    model, weights_desc = build_resnet18_feature_extractor(device="cpu")
    logger.info(
        "Loaded %s (%s) on CPU | n=%d, image_size=%d, batch_size=%d",
        params["model"], weights_desc, n_total, image_size, eff_batch,
    )

    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024**2)
    t0 = time.perf_counter()

    pos = 0
    pbar = tqdm(
        iter_batches(ds_handle, batch_size=eff_batch, columns=["image"]),
        total=total_batches,
        desc="Extracting ResNet18 embeddings (CPU)",
        unit="batch",
    )
    with torch.inference_mode():
        for batch_idx, batch in enumerate(pbar):
            items = batch["image"]
            b_len = len(items)
            if pos + b_len <= start_row:
                pos += b_len
                continue

            # Partial skip if resuming mid-batch
            skip = max(0, start_row - pos)
            sub_items = items[skip:] if skip > 0 else items
            tensor = _preprocess_batch(sub_items, image_size=image_size)
            emb = model(tensor).cpu().numpy().astype(np.float32, copy=False)
            emb = _l2_normalize_rows(emb)

            write_start = pos + skip
            mm[write_start : write_start + len(sub_items)] = emb
            pos += b_len

            if (batch_idx + 1) % 50 == 0 or pos == n_total:
                mm.flush()
                prog_path.write_text(
                    json.dumps({"params": params, "completed_rows": pos}),
                    encoding="utf-8",
                )

            rss_mb = proc.memory_info().rss / (1024**2)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb
            pbar.set_postfix(rss_mb=f"{rss_mb:.0f}")

    elapsed_s = time.perf_counter() - t0
    mm.flush()
    del mm

    arr = np.load(feat_path, mmap_mode="r")
    validation = validate_cnn_embeddings(arr, expected_rows=n_total)

    # Clean up temporary progress checkpoint on successful completion
    if prog_path.is_file():
        prog_path.unlink()

    meta = {
        "module": "Module 5 - CNN Feature Extraction (ResNet18 CPU)",
        "feature_file": feat_path.relative_to(config.paths.root).as_posix(),
        "params": params,
        "batch_size_used": eff_batch,
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "validation": validation,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Saved CNN embeddings to %s (shape=%s, %.2f MB, elapsed=%.1fs, peak_rss=%.1f MB)",
        feat_path, arr.shape, validation["file_size_mb"], elapsed_s, peak_rss_mb,
    )
    return arr, meta


def load_cnn_embeddings(
    config: ProjectConfig = CONFIG,
    mmap_mode: str | None = "r",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load cached CNN embedding matrix (memory-mapped by default) and metadata."""
    feat_path = config.paths.cnn_features_dir / FEATURES_FILENAME
    meta_path = config.paths.cnn_features_dir / META_FILENAME
    if not feat_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Cached CNN embeddings not found in '{config.paths.cnn_features_dir}'. "
            "Run `python -m src.cnn_extractor` first."
        )
    features = np.load(feat_path, mmap_mode=mmap_mode)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return features, meta


# ---------------------------------------------------------------------------
# Visualisations & Report
# ---------------------------------------------------------------------------

def generate_cnn_plots(
    store: GalaxyImageStore,
    features: np.ndarray,
    config: ProjectConfig = CONFIG,
) -> tuple[dict[str, str], dict[str, float]]:
    """Generate Module 5 embedding summary and example activation plots."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    rng = np.random.default_rng(config.random_seed)
    stat_idx = np.sort(rng.choice(len(features), size=min(2000, len(features)), replace=False))
    sub = np.asarray(features[stat_idx], dtype=np.float32)
    feat_mean = sub.mean(axis=0)
    feat_std = sub.std(axis=0)
    norms = np.linalg.norm(sub, axis=1)

    sim_idx = np.sort(rng.choice(len(features), size=min(400, len(features)), replace=False))
    sim_vecs = np.asarray(features[sim_idx], dtype=np.float32)
    tri = np.triu_indices(len(sim_idx), k=1)
    pair_sim = (sim_vecs @ sim_vecs.T)[tri]

    # 1. Summary plot: dim mean/std, L2 norm error, cosine similarity distribution
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        f"ResNet18 CPU Embedding Summary — Shape {features.shape[0]:,} × {features.shape[1]}",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    dims = np.arange(features.shape[1])
    axes[0].plot(dims, feat_mean, color=ACCENT_BLUE, linewidth=0.9, label="Mean")
    axes[0].fill_between(dims, np.maximum(feat_mean - feat_std, 0.0), feat_mean + feat_std,
                         color=ACCENT_VIOLET, alpha=0.30, label="±1 Std")
    axes[0].set_title("Mean & Spread per Embedding Dim (n=2,000)")
    axes[0].set_xlabel("Embedding Dimension (0–511)")
    axes[0].set_ylabel("L2-Normalised Activation")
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
    p1 = fig_dir / "mod05_cnn_embedding_summary.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["cnn_embedding_summary"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Example galaxy embedding activation profiles & 4x4 similarity matrix
    df = store.metadata
    clean = df[
        (df["flag_sersic_i"] == 0)
        & (df["flag_sersic_g"] == 0)
        & (df["sersic_n_i"] > 0)
        & (df["sersic_n_g"] > 0)
    ]
    examples = [
        ("Low-n Disk", int(rng.choice(clean.loc[clean["sersic_n_i"] < 0.6, "row_index"].to_numpy()))),
        ("Mid-n Spiral", int(rng.choice(clean.loc[(clean["sersic_n_i"] >= 0.9) & (clean["sersic_n_i"] <= 1.2), "row_index"].to_numpy()))),
        ("High-n Bulge", int(rng.choice(clean.loc[clean["sersic_n_i"] >= 3.5, "row_index"].to_numpy()))),
        ("Flagged", int(rng.choice(df.loc[df["flag_sersic_i"] == 1, "row_index"].to_numpy()))),
    ]
    ex_vecs = np.stack([np.asarray(features[i], dtype=np.float32) for _, i in examples], axis=0)
    ex_sim = ex_vecs @ ex_vecs.T

    fig = plt.figure(figsize=(14.5, 5.2), facecolor=DARK_BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0])
    fig.suptitle(
        "ResNet18 Embedding Activation Comparison (First 64 Dims & Cosine Matrix)",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.98,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    palette = [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_AMBER, ACCENT_VIOLET]
    for k, (role, _) in enumerate(examples):
        ax0.plot(np.arange(64), ex_vecs[k, :64], color=palette[k], linewidth=1.35, alpha=0.9, label=role)
    ax0.set_title("Sampled Embedding Activations (dims 0–63 of 512)")
    ax0.set_xlabel("Embedding Dimension")
    ax0.set_ylabel("L2-Normalised Value")
    ax0.legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5, ncol=2)
    _apply_dark_style(ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    im_hm = ax1.imshow(ex_sim, cmap="magma", vmin=0.5, vmax=1.0)
    labels = [r for r, _ in examples]
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(labels, rotation=18, ha="right", color=MUTED_TEXT, fontsize=8.8)
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(labels, color=MUTED_TEXT, fontsize=8.8)
    ax1.set_title("4×4 Cosine Similarity Matrix", color=TEXT_COLOR)
    for r in range(4):
        for c in range(4):
            ax1.text(c, r, f"{ex_sim[r, c]:.3f}", ha="center", va="center",
                     color="black" if ex_sim[r, c] > 0.85 else TEXT_COLOR, fontsize=9, fontweight="bold")
    cb = fig.colorbar(im_hm, ax=ax1, fraction=0.046)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    for sp in ax1.spines.values():
        sp.set_color("#243252")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = fig_dir / "mod05_cnn_activation_profiles.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["cnn_activation_profiles"] = p2.relative_to(config.paths.root).as_posix()

    return saved, {
        "cnn_pairwise_sim_mean": round(float(pair_sim.mean()), 4),
        "cnn_pairwise_sim_std": round(float(pair_sim.std()), 4),
    }


def write_cnn_report(
    meta: dict[str, Any],
    plot_paths: dict[str, str],
    sim_stats: dict[str, float],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Write reports/module_05_cnn_features_report.md."""
    p = meta["params"]
    val = meta["validation"]
    lines = [
        "# Module 5 — CNN Feature Extraction Report (ResNet18 CPU)",
        "",
        "## Model & Extraction Configuration",
        "",
        f"- **Cached array:** `{meta['feature_file']}`",
        f"- **Shape / dtype:** `{val['shape']}`, `{val['dtype']}` (`{val['file_size_mb']:.2f} MB`, memory-mapped)",
        f"- **Backbone:** `{p['model']}` (`{p['weights']}`, `eval()` mode, `torch.inference_mode()`)",
        f"- **Feature layer:** `{p['layer']}` -> `{p['embedding_dim']}` dims",
        f"- **Input resolution:** `{p['image_size']}×{p['image_size']}` (native resolution; avoids upsampling blur and accelerates CPU inference)",
        f"- **Preprocessing:** `{p['preprocessing']}`",
        f"- **Device / Batch size:** `{p['device']}` / `{meta['batch_size_used']}`",
        f"- **Runtime / Peak RAM:** `{meta['elapsed_seconds']:.1f}s` / `{meta['peak_process_rss_mb']:.2f} MB`",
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
        f"- **Mean pairwise cosine similarity:** `{sim_stats['cnn_pairwise_sim_mean']:.4f}`",
        f"- **Std dev (discrimination spread):** `{sim_stats['cnn_pairwise_sim_std']:.4f}`",
        "",
        "## What These Embeddings Represent & Key Limitations",
        "",
        "- **Representation:** Each 512-d vector is the global-average-pooled response of ResNet18's final convolutional block (`layer4`), summarising multi-scale textures, central brightness gradients, contour shapes, and colour-spatial cues learned from natural scenes.",
        "- **Domain shift:** ImageNet-1K contains terrestrial photographs rather than synthetic SDSS galaxy cutouts. ResNet18 was **not** fine-tuned on galaxies, so embeddings can respond strongly to cutout artifacts, background padding, PSF blur, or orientation.",
        "- **Research role:** Rather than treating CNN embeddings as ground-truth astrophysical labels, Module 7 (GSDA) measures *where and when* CNN, HOG, and colour rankings disagree—and tests whether those disagreements relate to measured Sérsic structure.",
        "",
        "## Generated Visualisations",
        "",
    ]
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_05_cnn_features_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract pretrained ResNet18 CPU embeddings (Module 5).")
    parser.add_argument("--image-size", type=int, default=128, choices=[128, 224])
    parser.add_argument("--batch-size", type=int, default=CONFIG.batches.cnn_batch_size)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 5: CNN Feature Extraction (ResNet18 CPU) ===")
    handle = load_cosmicvision_dataset(config=CONFIG, try_primary_first=False, allow_network=False)
    features, meta = extract_and_cache_cnn_embeddings(
        handle=handle,
        image_size=args.image_size,
        batch_size=args.batch_size,
        force=args.force,
        config=CONFIG,
    )

    store = GalaxyImageStore(handle=handle, metadata_df=load_metadata_csv(config=CONFIG), cache_size=256, config=CONFIG)
    plot_paths, sim_stats = generate_cnn_plots(store, features, config=CONFIG)
    report_path = write_cnn_report(meta, plot_paths, sim_stats, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 5 COMPLETE")
    print("=" * 70)
    print(f"Feature file:      {meta['feature_file']}")
    print(f"Shape / dtype:     {meta['validation']['shape']} / {meta['validation']['dtype']} ({meta['validation']['file_size_mb']:.2f} MB)")
    print(f"Unit L2 norm OK:   {meta['validation']['unit_norm_ok']} (max err={meta['validation']['max_unit_norm_error']:.2e})")
    print(f"Runtime / PeakRSS: {meta['elapsed_seconds']:.1f}s / {meta['peak_process_rss_mb']:.2f} MB")
    print(f"Pairwise sim:      {sim_stats['cnn_pairwise_sim_mean']:.4f} ± {sim_stats['cnn_pairwise_sim_std']:.4f}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
