"""Metadata management and stable galaxy identifier generation.

Preserves every dataset record without silently dropping rows with missing
scientific measurements or non-zero fitting flags.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CONFIG, ProjectConfig
from src.dataset_loader import DatasetHandle, get_non_image_table

logger = logging.getLogger("cosmicvision.metadata_manager")

METADATA_FILENAME = "metadata.csv"


def _build_stable_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create deterministic galaxy identifiers from available physical ID columns.

    Uses `simulation`, `snapshot`, and `subhalo_id` when present.
    If the same (simulation, snapshot, subhalo_id) appears multiple times
    (for example, multiple camera projections), preserves the shared
    `subhalo_key` and assigns a deterministic occurrence suffix to `galaxy_id`
    so every row has a strictly unique, reproducible identifier across runs.
    """
    out = df.copy()
    out.insert(0, "row_index", np.arange(len(out), dtype=np.int64))

    id_cols = [c for c in ("simulation", "snapshot", "subhalo_id") if c in out.columns]
    has_full_key = set(("simulation", "snapshot", "subhalo_id")).issubset(out.columns)

    if has_full_key:
        subhalo_keys = (
            out["simulation"].astype(str)
            + "_s"
            + out["snapshot"].astype(int).astype(str).str.zfill(3)
            + "_id"
            + out["subhalo_id"].astype(int).astype(str)
        )
    elif id_cols:
        subhalo_keys = out[id_cols].astype(str).agg("_".join, axis=1)
    else:
        subhalo_keys = "row_" + out["row_index"].astype(str).str.zfill(6)

    out.insert(1, "subhalo_key", subhalo_keys)

    key_counts = out.groupby("subhalo_key")["subhalo_key"].transform("size")
    occ_idx = out.groupby("subhalo_key").cumcount()
    n_duplicate_keys = int((out["subhalo_key"].duplicated()).sum())
    n_unique_keys = int(out["subhalo_key"].nunique())

    if n_duplicate_keys > 0:
        galaxy_ids = np.where(
            key_counts > 1,
            out["subhalo_key"] + "_v" + occ_idx.astype(str).str.zfill(2),
            out["subhalo_key"],
        )
        id_strategy = "simulation_snapshot_subhalo_with_deterministic_view_suffix"
    else:
        galaxy_ids = out["subhalo_key"].to_numpy()
        id_strategy = "simulation_snapshot_subhalo_exact"

    out.insert(1, "galaxy_id", galaxy_ids)
    if n_duplicate_keys > 0:
        out["view_index"] = occ_idx.astype(np.int32)
        out["subhalo_occurrence_count"] = key_counts.astype(np.int32)

    id_report = {
        "id_columns_used": id_cols,
        "id_strategy": id_strategy,
        "total_records": int(len(out)),
        "unique_subhalo_keys": n_unique_keys,
        "duplicate_subhalo_key_rows": n_duplicate_keys,
        "unique_galaxy_ids": int(out["galaxy_id"].nunique()),
        "all_galaxy_ids_unique": bool(out["galaxy_id"].is_unique),
    }
    return out, id_report


def build_metadata_dataframe(handle: DatasetHandle) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract metadata columns (excluding raw image bytes) and attach stable IDs."""
    table = get_non_image_table(handle, image_column="image")
    df = table.to_pandas()
    df_with_ids, id_report = _build_stable_ids(df)
    logger.info(
        "Built metadata DataFrame: rows=%d, cols=%d, unique_galaxy_ids=%d (dup_subhalo_rows=%d)",
        len(df_with_ids),
        len(df_with_ids.columns),
        id_report["unique_galaxy_ids"],
        id_report["duplicate_subhalo_key_rows"],
    )
    return df_with_ids, id_report


def save_metadata_csv(
    df: pd.DataFrame,
    config: ProjectConfig = CONFIG,
    filename: str = METADATA_FILENAME,
) -> Path:
    """Persist metadata table to data/metadata/metadata.csv."""
    config.paths.data_metadata_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.paths.data_metadata_dir / filename
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved metadata CSV to %s (%.2f MB)", out_path, out_path.stat().st_size / (1024**2))
    return out_path


def load_metadata_csv(
    config: ProjectConfig = CONFIG,
    filename: str = METADATA_FILENAME,
) -> pd.DataFrame:
    """Load cached metadata.csv from data/metadata/."""
    path = config.paths.data_metadata_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found at '{path}'. Run Module 1 (download_dataset.py) first."
        )
    return pd.read_csv(path, encoding="utf-8")


def analyze_metadata_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Compute missing-value, scientific flag, simulation, and numeric statistics.

    Explicitly separates missing metadata (null/NaN/inf) from scientifically
    flagged measurements (non-zero flag columns).
    """
    n_rows = int(len(df))
    missing_report: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        inf_count = 0
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64, na_value=np.nan)
            inf_count = int(np.isinf(vals).sum())
        missing_report[col] = {
            "dtype": str(series.dtype),
            "null_count": null_count,
            "inf_count": inf_count,
            "non_finite_total": null_count + inf_count,
            "pct_missing": round(100.0 * (null_count + inf_count) / max(n_rows, 1), 4),
        }

    # Scientific flags (e.g., flag_i, flag_g, flag_sersic_i, flag_sersic_g)
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    flag_report: dict[str, dict[str, Any]] = {}
    for col in flag_cols:
        vc = df[col].value_counts(dropna=False).sort_index()
        nonzero = int((df[col].fillna(-1) != 0).sum())
        flag_report[col] = {
            "zero_count": int((df[col] == 0).sum()),
            "nonzero_count": nonzero,
            "pct_nonzero": round(100.0 * nonzero / max(n_rows, 1), 4),
            "value_counts": {str(k): int(v) for k, v in vc.items()},
        }

    # Categorical breakdown for simulations & snapshots
    sim_counts = (
        {str(k): int(v) for k, v in df["simulation"].value_counts(dropna=False).items()}
        if "simulation" in df.columns
        else {}
    )
    snap_counts: dict[str, dict[str, int]] = {}
    if {"simulation", "snapshot"}.issubset(df.columns):
        grouped = df.groupby(["simulation", "snapshot"], dropna=False).size()
        for (sim, snap), count in grouped.items():
            snap_counts.setdefault(str(sim), {})[str(snap)] = int(count)

    # Numeric measurement statistics (excluding IDs and flags)
    exclude_stats = {"row_index", "subhalo_id", "snapshot", "view_index", "subhalo_occurrence_count"}
    numeric_stats: dict[str, dict[str, float | int | None]] = {}
    for col in df.columns:
        if col in exclude_stats or col.startswith("flag_"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            vals = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                numeric_stats[col] = {"count_finite": 0}
                continue
            q05, q25, q50, q75, q95 = np.percentile(finite, [5, 25, 50, 75, 95])
            numeric_stats[col] = {
                "count_finite": int(len(finite)),
                "mean": round(float(np.mean(finite)), 6),
                "std": round(float(np.std(finite, ddof=1)), 6),
                "min": round(float(np.min(finite)), 6),
                "p05": round(float(q05), 6),
                "q25": round(float(q25), 6),
                "median": round(float(q50), 6),
                "q75": round(float(q75), 6),
                "p95": round(float(q95), 6),
                "max": round(float(np.max(finite)), 6),
            }

    # Exact duplicate metadata rows (excluding row_index / galaxy_id / view_index)
    data_cols = [
        c for c in df.columns if c not in {"row_index", "galaxy_id", "view_index", "subhalo_occurrence_count"}
    ]
    exact_dup_rows = int(df.duplicated(subset=data_cols).sum())

    return {
        "total_records": n_rows,
        "missing_values": missing_report,
        "scientific_flags": flag_report,
        "simulation_counts": sim_counts,
        "simulation_snapshot_counts": snap_counts,
        "numeric_statistics": numeric_stats,
        "exact_duplicate_metadata_rows": exact_dup_rows,
    }
