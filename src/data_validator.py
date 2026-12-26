"""Batch image validation, initial scientific plots, and quality reporting.

Streams images in bounded batches to respect the 8 GB RAM / CPU-only budget
and never converts the full dataset into duplicate image files on disk.
"""

from __future__ import annotations

import io
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from PIL import Image
from tqdm import tqdm

from src.config import CONFIG, ProjectConfig
from src.dataset_loader import DatasetHandle, iter_batches, read_image_by_index

logger = logging.getLogger("cosmicvision.data_validator")

# Dark astronomical figure styling consistent across CosmicVision AI
DARK_BG = "#070B18"
PANEL_BG = "#0E162B"
TEXT_COLOR = "#E6ECF7"
MUTED_TEXT = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_VIOLET = "#A78BFA"
ACCENT_AMBER = "#FBBF24"
ACCENT_ROSE = "#FB7185"
ACCENT_EMERALD = "#34D399"


def _apply_dark_style(ax: plt.Axes) -> None:
    """Apply consistent dark astronomy styling to a Matplotlib axis."""
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED_TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color("#243252")
    ax.grid(True, linestyle="--", alpha=0.22, color="#64748B")


def validate_images_in_batches(
    handle: DatasetHandle,
    batch_size: int | None = None,
    config: ProjectConfig = CONFIG,
    image_column: str = "image",
) -> dict[str, Any]:
    """Validate every galaxy image in memory-safe batches.

    Checks image decoding, dimensions, colour mode, file format, and byte size.
    Does not keep decoded images in memory.
    """
    eff_batch = batch_size or config.batches.processing_batch_size
    expected_w, expected_h = config.expected_image_width, config.expected_image_height

    dim_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    invalid_records: list[dict[str, Any]] = []
    unexpected_dim_indices: list[int] = []
    unexpected_mode_indices: list[int] = []
    byte_sizes: list[int] = []

    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    valid_count = 0
    global_idx = 0
    total_batches = (handle.total_rows + eff_batch - 1) // eff_batch

    logger.info(
        "Validating %d images in batches of %d (expected %dx%d RGB)...",
        handle.total_rows,
        eff_batch,
        expected_w,
        expected_h,
    )

    pbar = tqdm(
        iter_batches(handle, batch_size=eff_batch, columns=[image_column]),
        total=total_batches,
        desc="Validating images",
        unit="batch",
    )
    for batch in pbar:
        items = batch[image_column]
        for item in items:
            try:
                if isinstance(item, Image.Image):
                    im = item
                    raw_len = 0
                    im_format = im.format or "PIL"
                    im_mode = im.mode
                    w, h = im.size
                elif isinstance(item, dict) and item.get("bytes"):
                    raw_bytes = item["bytes"]
                    raw_len = len(raw_bytes)
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im.load()
                        im_format = im.format or "UNKNOWN"
                        im_mode = im.mode
                        w, h = im.size
                else:
                    raise ValueError(f"Empty or unsupported image payload: {type(item).__name__}")

                dim_str = f"{w}x{h}"
                dim_counts[dim_str] += 1
                mode_counts[im_mode] += 1
                format_counts[im_format] += 1
                if raw_len > 0:
                    byte_sizes.append(raw_len)

                if (w, h) != (expected_w, expected_h):
                    if len(unexpected_dim_indices) < 50:
                        unexpected_dim_indices.append(global_idx)
                if im_mode != "RGB":
                    if len(unexpected_mode_indices) < 50:
                        unexpected_mode_indices.append(global_idx)

                valid_count += 1
            except Exception as exc:  # noqa: BLE001
                invalid_records.append(
                    {"row_index": global_idx, "error": f"{type(exc).__name__}: {exc}"}
                )
            global_idx += 1

        rss_mb = proc.memory_info().rss / (1024**2)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb
        pbar.set_postfix(rss_mb=f"{rss_mb:.0f}", invalid=len(invalid_records))

    byte_arr = np.asarray(byte_sizes, dtype=np.int64) if byte_sizes else np.array([], dtype=np.int64)
    byte_stats = (
        {
            "min_bytes": int(byte_arr.min()),
            "median_bytes": int(np.median(byte_arr)),
            "mean_bytes": round(float(byte_arr.mean()), 2),
            "p95_bytes": int(np.percentile(byte_arr, 95)),
            "max_bytes": int(byte_arr.max()),
        }
        if byte_arr.size > 0
        else {}
    )

    result = {
        "total_checked": global_idx,
        "valid_images": valid_count,
        "invalid_images": len(invalid_records),
        "invalid_records_sample": invalid_records[:25],
        "expected_dimensions": f"{expected_w}x{expected_h}",
        "dimension_counts": dict(dim_counts.most_common()),
        "all_expected_dimensions": (
            len(dim_counts) == 1 and f"{expected_w}x{expected_h}" in dim_counts
        ),
        "unexpected_dim_indices_sample": unexpected_dim_indices,
        "mode_counts": dict(mode_counts.most_common()),
        "all_rgb": len(mode_counts) == 1 and "RGB" in mode_counts,
        "unexpected_mode_indices_sample": unexpected_mode_indices,
        "format_counts": dict(format_counts.most_common()),
        "encoded_byte_stats": byte_stats,
        "batch_size_used": eff_batch,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "_byte_sizes_for_plot": byte_sizes,
    }
    logger.info(
        "Image validation done: valid=%d/%d, invalid=%d, dims=%s, modes=%s, peak_rss=%.1f MB",
        valid_count,
        global_idx,
        len(invalid_records),
        dict(dim_counts),
        dict(mode_counts),
        peak_rss_mb,
    )
    return result


def generate_initial_plots(
    handle: DatasetHandle,
    metadata_df: pd.DataFrame,
    metadata_quality: dict[str, Any],
    image_validation: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> dict[str, str]:
    """Generate the five Module 1 scientific inspection plots."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # 1. Random galaxy sample grid (4 x 5)
    rng = np.random.default_rng(config.random_seed)
    n_samples = min(20, len(metadata_df))
    sample_indices = rng.choice(len(metadata_df), size=n_samples, replace=False)

    fig, axes = plt.subplots(4, 5, figsize=(14, 11.5), facecolor=DARK_BG)
    fig.suptitle(
        "COSMICVISION AI — Random Galaxy Sample Grid (Seed = 42)",
        color=TEXT_COLOR,
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    for ax, idx in zip(axes.flat, sample_indices):
        row = metadata_df.iloc[int(idx)]
        im = read_image_by_index(handle, int(row["row_index"]))
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#2B3B5E")
        ng = row.get("sersic_n_g", np.nan)
        ni = row.get("sersic_n_i", np.nan)
        ng_str = f"{ng:.2f}" if pd.notna(ng) else "NaN"
        ni_str = f"{ni:.2f}" if pd.notna(ni) else "NaN"
        ax.set_title(
            f"{row.get('simulation', '?')} s{row.get('snapshot', '?')} #{row.get('subhalo_id', '?')}\n"
            f"n_g={ng_str} | n_i={ni_str}",
            color=TEXT_COLOR,
            fontsize=8.2,
            pad=4,
        )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p1 = fig_dir / "mod01_random_galaxy_sample_grid.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["random_galaxy_sample_grid"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Image dimension, mode, format & encoded PNG size summary
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=DARK_BG)
    fig.suptitle(
        "Dataset Image Validation Summary",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    dim_counts = image_validation["dimension_counts"]
    axes[0].bar(list(dim_counts.keys()), list(dim_counts.values()), color=ACCENT_BLUE, width=0.55)
    axes[0].set_title("Image Dimensions (W×H)")
    axes[0].set_ylabel("Galaxy Count")
    for i, v in enumerate(dim_counts.values()):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    _apply_dark_style(axes[0])

    mode_fmt_labels = [f"Mode: {k}" for k in image_validation["mode_counts"]] + [
        f"Fmt: {k}" for k in image_validation["format_counts"]
    ]
    mode_fmt_vals = list(image_validation["mode_counts"].values()) + list(
        image_validation["format_counts"].values()
    )
    axes[1].bar(mode_fmt_labels, mode_fmt_vals, color=[ACCENT_VIOLET, ACCENT_EMERALD][: len(mode_fmt_vals)], width=0.55)
    axes[1].set_title("Colour Mode & File Format")
    axes[1].set_ylabel("Galaxy Count")
    for i, v in enumerate(mode_fmt_vals):
        axes[1].text(i, v, f"{v:,}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    _apply_dark_style(axes[1])

    byte_sizes = np.asarray(image_validation.get("_byte_sizes_for_plot", []), dtype=np.float64)
    if byte_sizes.size > 0:
        kb = byte_sizes / 1024.0
        axes[2].hist(kb, bins=50, color=ACCENT_AMBER, alpha=0.85, edgecolor=DARK_BG)
        axes[2].axvline(np.median(kb), color=TEXT_COLOR, linestyle="--", linewidth=1.2, label=f"Median: {np.median(kb):.1f} KB")
        axes[2].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    axes[2].set_title("Encoded PNG Size Distribution")
    axes[2].set_xlabel("Size per Image (KB)")
    axes[2].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod01_image_dimension_summary.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["image_dimension_summary"] = p2.relative_to(config.paths.root).as_posix()

    # 3. Sérsic index distributions (g-band, i-band, and n_i - n_g)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=DARK_BG)
    fig.suptitle(
        "Sérsic Index Distributions (Raw Finite vs. Unflagged Fits)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    if "sersic_n_g" in metadata_df.columns:
        ng_all = metadata_df["sersic_n_g"].dropna().to_numpy(dtype=np.float64)
        ng_all = ng_all[np.isfinite(ng_all)]
        clip_hi = float(np.percentile(ng_all, 99.5)) if ng_all.size else 8.0
        axes[0].hist(ng_all[(ng_all >= 0) & (ng_all <= clip_hi)], bins=60, color=ACCENT_BLUE, alpha=0.65, label=f"All finite (n={ng_all.size:,})")
        if "flag_sersic_g" in metadata_df.columns:
            ng_ok = metadata_df.loc[metadata_df["flag_sersic_g"] == 0, "sersic_n_g"].dropna().to_numpy(dtype=np.float64)
            ng_ok = ng_ok[np.isfinite(ng_ok)]
            axes[0].hist(ng_ok[(ng_ok >= 0) & (ng_ok <= clip_hi)], bins=60, histtype="step", color=ACCENT_EMERALD, linewidth=1.4, label=f"flag_sersic_g=0 (n={ng_ok.size:,})")
        axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8)
        axes[0].set_xlabel("sersic_n_g (clipped at 99.5th pct for display)")
    axes[0].set_title("g-band Sérsic Index (n_g)")
    axes[0].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[0])

    if "sersic_n_i" in metadata_df.columns:
        ni_all = metadata_df["sersic_n_i"].dropna().to_numpy(dtype=np.float64)
        ni_all = ni_all[np.isfinite(ni_all)]
        clip_hi = float(np.percentile(ni_all, 99.5)) if ni_all.size else 8.0
        axes[1].hist(ni_all[(ni_all >= 0) & (ni_all <= clip_hi)], bins=60, color=ACCENT_VIOLET, alpha=0.65, label=f"All finite (n={ni_all.size:,})")
        if "flag_sersic_i" in metadata_df.columns:
            ni_ok = metadata_df.loc[metadata_df["flag_sersic_i"] == 0, "sersic_n_i"].dropna().to_numpy(dtype=np.float64)
            ni_ok = ni_ok[np.isfinite(ni_ok)]
            axes[1].hist(ni_ok[(ni_ok >= 0) & (ni_ok <= clip_hi)], bins=60, histtype="step", color=ACCENT_EMERALD, linewidth=1.4, label=f"flag_sersic_i=0 (n={ni_ok.size:,})")
        axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8)
        axes[1].set_xlabel("sersic_n_i (clipped at 99.5th pct for display)")
    axes[1].set_title("i-band Sérsic Index (n_i)")
    axes[1].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[1])

    if {"sersic_n_i", "sersic_n_g"}.issubset(metadata_df.columns):
        diff = (metadata_df["sersic_n_i"] - metadata_df["sersic_n_g"]).dropna().to_numpy(dtype=np.float64)
        diff = diff[np.isfinite(diff)]
        lo, hi = np.percentile(diff, [1, 99]) if diff.size else (-2.0, 2.0)
        axes[2].hist(diff[(diff >= lo) & (diff <= hi)], bins=60, color=ACCENT_AMBER, alpha=0.8)
        axes[2].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.2)
        axes[2].set_xlabel("Δn = n_i − n_g (1st–99th pct display window)")
    axes[2].set_title("Band Difference (n_i − n_g)")
    axes[2].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod01_sersic_distributions.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["sersic_distributions"] = p3.relative_to(config.paths.root).as_posix()

    # 4. Missing values & scientific flag report
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), facecolor=DARK_BG)
    fig.suptitle(
        "Missing Metadata vs. Scientifically Flagged Measurements",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    miss_items = metadata_quality["missing_values"]
    cols = list(miss_items.keys())
    miss_counts = [miss_items[c]["non_finite_total"] for c in cols]
    axes[0].barh(cols, miss_counts, color=ACCENT_ROSE, alpha=0.85)
    axes[0].invert_yaxis()
    axes[0].set_title("Non-Finite / Missing Values per Column")
    axes[0].set_xlabel("Count of Null / NaN / Inf Records")
    max_miss = max(miss_counts) if miss_counts else 1
    axes[0].set_xlim(0, max(max_miss * 1.18, 10))
    for i, v in enumerate(miss_counts):
        axes[0].text(v, i, f" {v:,}", va="center", color=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[0])

    flag_items = metadata_quality["scientific_flags"]
    if flag_items:
        f_cols = list(flag_items.keys())
        f_zero = [flag_items[c]["zero_count"] for c in f_cols]
        f_nonzero = [flag_items[c]["nonzero_count"] for c in f_cols]
        x = np.arange(len(f_cols))
        axes[1].bar(x - 0.18, f_zero, width=0.35, color=ACCENT_EMERALD, label="Flag = 0 (clean)")
        axes[1].bar(x + 0.18, f_nonzero, width=0.35, color=ACCENT_AMBER, label="Flag ≠ 0 (flagged)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(f_cols, rotation=15, ha="right")
        axes[1].set_ylabel("Galaxy Count")
        axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
        for i, v in enumerate(f_nonzero):
            axes[1].text(i + 0.18, v, f"{v:,}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)
    axes[1].set_title("Scientific Fitting & Image Flags")
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p4 = fig_dir / "mod01_missing_and_flag_report.png"
    fig.savefig(p4, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["missing_and_flag_report"] = p4.relative_to(config.paths.root).as_posix()

    # 5. Metadata statistics: simulation counts & S/N per pixel distributions
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        "Metadata Statistics — Simulations & Signal-to-Noise",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    sim_counts = metadata_quality["simulation_counts"]
    axes[0].bar(list(sim_counts.keys()), list(sim_counts.values()), color=[ACCENT_BLUE, ACCENT_VIOLET, ACCENT_EMERALD][: len(sim_counts)], width=0.55)
    axes[0].set_title("Records by Simulation")
    axes[0].set_ylabel("Galaxy Count")
    for i, v in enumerate(sim_counts.values()):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    _apply_dark_style(axes[0])

    if "sn_per_pixel_g" in metadata_df.columns:
        sng = metadata_df["sn_per_pixel_g"].dropna().to_numpy(dtype=np.float64)
        sng = sng[np.isfinite(sng)]
        hi = float(np.percentile(sng, 99)) if sng.size else 100.0
        axes[1].hist(sng[sng <= hi], bins=60, color=ACCENT_BLUE, alpha=0.8)
        axes[1].set_xlabel("sn_per_pixel_g (≤ 99th pct)")
    axes[1].set_title("g-band S/N per Pixel")
    axes[1].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[1])

    if "sn_per_pixel_i" in metadata_df.columns:
        sni = metadata_df["sn_per_pixel_i"].dropna().to_numpy(dtype=np.float64)
        sni = sni[np.isfinite(sni)]
        hi = float(np.percentile(sni, 99)) if sni.size else 100.0
        axes[2].hist(sni[sni <= hi], bins=60, color=ACCENT_VIOLET, alpha=0.8)
        axes[2].set_xlabel("sn_per_pixel_i (≤ 99th pct)")
    axes[2].set_title("i-band S/N per Pixel")
    axes[2].set_ylabel("Galaxy Count")
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p5 = fig_dir / "mod01_metadata_statistics.png"
    fig.savefig(p5, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["metadata_statistics"] = p5.relative_to(config.paths.root).as_posix()

    return saved


def save_dataset_summary_json(
    summary: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Write data/metadata/dataset_summary.json."""
    config.paths.data_metadata_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.paths.data_metadata_dir / "dataset_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved dataset summary JSON to %s", out_path)
    return out_path


def write_quality_report_md(
    summary: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Generate a human-readable Markdown dataset quality report."""
    config.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.paths.reports_dir / "module_01_dataset_quality_report.md"

    ds_info = summary["dataset"]
    ids = summary["identifiers"]
    imgs = summary["image_validation"]
    meta_q = summary["metadata_quality"]

    lines: list[str] = [
        "# Module 1 — Dataset Quality Report",
        "",
        f"**Dataset:** `{ds_info['dataset_id']}`  ",
        f"**Load Method:** `{ds_info['load_method']}`  ",
        f"**Fallback Used:** `{ds_info['fallback_used']}`  ",
        f"**Total Records:** `{ds_info['total_rows']:,}`  ",
        f"**Dataset Size on Disk:** `{ds_info['total_size_mb']:.2f} MB`  ",
        f"**Splits:** `{ds_info['splits']}`  ",
        "",
    ]

    if ds_info.get("fallback_used"):
        lines.extend(
            [
                "## Primary Loader Diagnostic & Fallback Justification",
                "",
                f"- **Primary call attempted:** `load_dataset(\"{ds_info['dataset_id']}\")`",
                f"- **Root cause:** {ds_info['fallback_reason']}",
                f"- **Observed error (truncated):** `{str(ds_info.get('primary_error', ''))[:400]}`",
                "- **Data integrity note:** Reading the official cached Parquet shard via PyArrow preserves the exact source records and all 12 columns without modification or duplication.",
                "",
            ]
        )

    lines.extend(
        [
            "## Verified Schema",
            "",
            "| Column | Arrow Data Type | Null / Non-Finite Count | % Missing |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    for col, dtype in ds_info["schema_fields"].items():
        mv = meta_q["missing_values"].get(col, {})
        lines.append(
            f"| `{col}` | `{dtype}` | {mv.get('non_finite_total', 0):,} | {mv.get('pct_missing', 0.0):.4f}% |"
        )

    lines.extend(
        [
            "",
            "## Stable Galaxy Identifiers",
            "",
            f"- **Strategy:** `{ids['id_strategy']}`",
            f"- **Columns used:** `{ids['id_columns_used']}`",
            f"- **Unique `(simulation, snapshot, subhalo_id)` keys:** `{ids['unique_subhalo_keys']:,}`",
            f"- **Duplicate subhalo-key rows (e.g., multi-view):** `{ids['duplicate_subhalo_key_rows']:,}`",
            f"- **Unique `galaxy_id` values:** `{ids['unique_galaxy_ids']:,}` (all unique: `{ids['all_galaxy_ids_unique']}`)",
            "",
            "## Image Validation (Bounded Batch Streaming)",
            "",
            f"- **Batch size used:** `{imgs['batch_size_used']}`",
            f"- **Peak process RSS:** `{imgs['peak_process_rss_mb']:.2f} MB`",
            f"- **Valid decoded images:** `{imgs['valid_images']:,} / {imgs['total_checked']:,}`",
            f"- **Invalid / unreadable images:** `{imgs['invalid_images']:,}`",
            f"- **Dimensions observed:** `{imgs['dimension_counts']}`",
            f"- **Colour modes observed:** `{imgs['mode_counts']}`",
            f"- **Formats observed:** `{imgs['format_counts']}`",
            f"- **Encoded PNG byte stats:** `{imgs['encoded_byte_stats']}`",
            "",
            "## Scientific Fitting & Image Flags",
            "",
            "> Records with non-zero flags or missing scientific measurements are **preserved** in `metadata.csv` and are distinguished from corrupt images.",
            "",
            "| Flag Column | Flag = 0 | Flag ≠ 0 | % Flagged | Breakdown |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for col, info in meta_q["scientific_flags"].items():
        lines.append(
            f"| `{col}` | {info['zero_count']:,} | {info['nonzero_count']:,} | "
            f"{info['pct_nonzero']:.2f}% | `{info['value_counts']}` |"
        )

    lines.extend(
        [
            "",
            "## Numeric Metadata Summary (Finite Values)",
            "",
            "| Column | Finite Count | Mean | Std | Min | Median | Max |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col, st in meta_q["numeric_statistics"].items():
        if st.get("count_finite", 0) == 0:
            continue
        lines.append(
            f"| `{col}` | {st['count_finite']:,} | {st['mean']:.4f} | {st['std']:.4f} | "
            f"{st['min']:.4f} | {st['median']:.4f} | {st['max']:.4f} |"
        )

    if summary.get("plots"):
        lines.extend(["", "## Generated Initial Visualisations", ""])
        for name, rel_path in summary["plots"].items():
            lines.append(f"- **{name}:** `{rel_path}`")

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Module 1 quality report to %s", out_path)
    return out_path
