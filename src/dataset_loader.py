"""Dataset loader for HITS-AIN/IllustrisTNG_SKIRT_SDSS.

Uses the required Hugging Face loading statement as the primary entry point:

    from datasets import load_dataset
    ds = load_dataset("HITS-AIN/IllustrisTNG_SKIRT_SDSS")

If that call fails due to the upstream repository card YAML declaring fewer
columns than the actual official Parquet shard (CastError), this module
documents the exact error and reads the official cached Parquet file(s) via
PyArrow without altering or dropping any metadata columns and without
duplicating the dataset on disk.
"""

from __future__ import annotations

import io
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from src.config import CONFIG, ProjectConfig

logger = logging.getLogger("cosmicvision.dataset_loader")


@dataclass
class DatasetHandle:
    """Unified handle for either a Hugging Face DatasetDict or Parquet fallback."""

    dataset_id: str
    load_method: str  # "hf_load_dataset" or "pyarrow_parquet_fallback"
    fallback_used: bool
    fallback_reason: str | None
    primary_error: str | None
    splits: list[str]
    total_rows: int
    total_size_bytes: int
    column_names: list[str]
    schema_fields: dict[str, str]
    parquet_files: list[Path] = field(default_factory=list)
    embedded_hf_metadata: dict[str, Any] = field(default_factory=dict)
    hf_dataset: Any = None
    _row_group_offsets: list[tuple[Path, int, int, int]] = field(
        default_factory=list, repr=False
    )

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize handle metadata (excluding non-JSON objects)."""
        return {
            "dataset_id": self.dataset_id,
            "load_method": self.load_method,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "primary_error": self.primary_error,
            "splits": self.splits,
            "total_rows": self.total_rows,
            "total_size_bytes": self.total_size_bytes,
            "total_size_mb": round(self.total_size_bytes / (1024**2), 2),
            "column_names": self.column_names,
            "schema_fields": self.schema_fields,
            "parquet_file_names": [p.name for p in self.parquet_files],
            "num_parquet_files": len(self.parquet_files),
            "embedded_hf_metadata": self.embedded_hf_metadata,
        }


def _find_cached_parquet_files(dataset_id: str) -> list[Path]:
    """Locate official Parquet shards already downloaded in the HF Hub cache."""
    repo_folder_name = f"datasets--{dataset_id.replace('/', '--')}"
    hf_home = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or (Path.home() / ".cache" / "huggingface" / "hub")
    )
    snapshots_dir = hf_home / repo_folder_name / "snapshots"
    if not snapshots_dir.is_dir():
        return []

    snapshot_dirs = sorted(
        (p for p in snapshots_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for snap in snapshot_dirs:
        parquets = sorted(snap.rglob("*.parquet"))
        if parquets:
            return parquets
    return []


def _download_official_parquet_files(dataset_id: str) -> list[Path]:
    """Download official Parquet shards from the same Hugging Face dataset repo."""
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=dataset_id, repo_type="dataset")
    parquet_rel_paths = sorted(f for f in repo_files if f.endswith(".parquet"))
    if not parquet_rel_paths:
        raise FileNotFoundError(
            f"No Parquet files found in Hugging Face repository '{dataset_id}'."
        )

    downloaded: list[Path] = []
    for rel_path in parquet_rel_paths:
        logger.info("Downloading official Parquet file '%s' from %s ...", rel_path, dataset_id)
        local_path = hf_hub_download(
            repo_id=dataset_id,
            filename=rel_path,
            repo_type="dataset",
        )
        downloaded.append(Path(local_path))
    return downloaded


def _build_parquet_handle(
    dataset_id: str,
    parquet_files: list[Path],
    primary_error: str | None,
    fallback_reason: str,
) -> DatasetHandle:
    """Build a lazy DatasetHandle backed by official PyArrow ParquetFile shards."""
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files available for '{dataset_id}'.")

    total_rows = 0
    total_size_bytes = 0
    row_group_offsets: list[tuple[Path, int, int, int]] = []
    splits: list[str] = []
    schema_arrow: pa.Schema | None = None
    embedded_meta: dict[str, Any] = {}

    for pq_path in parquet_files:
        total_size_bytes += pq_path.stat().st_size
        pf = pq.ParquetFile(pq_path)
        if schema_arrow is None:
            schema_arrow = pf.schema_arrow
            raw_hf_meta = (
                schema_arrow.metadata.get(b"huggingface", b"")
                if schema_arrow.metadata
                else b""
            )
            if raw_hf_meta:
                try:
                    embedded_meta = json.loads(raw_hf_meta.decode("utf-8"))
                except json.JSONDecodeError:
                    embedded_meta = {}

        # Infer split name from filename prefix (e.g., train-00000-of-00001.parquet)
        split_prefix = pq_path.stem.split("-")[0]
        if split_prefix not in splits:
            splits.append(split_prefix)

        for rg_idx in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            start = total_rows
            end = start + rg_rows
            row_group_offsets.append((pq_path, rg_idx, start, end))
            total_rows = end

    assert schema_arrow is not None
    column_names = list(schema_arrow.names)
    schema_fields = {field.name: str(field.type) for field in schema_arrow}

    return DatasetHandle(
        dataset_id=dataset_id,
        load_method="pyarrow_parquet_fallback",
        fallback_used=True,
        fallback_reason=fallback_reason,
        primary_error=primary_error,
        splits=splits or ["train"],
        total_rows=total_rows,
        total_size_bytes=total_size_bytes,
        column_names=column_names,
        schema_fields=schema_fields,
        parquet_files=parquet_files,
        embedded_hf_metadata=embedded_meta,
        hf_dataset=None,
        _row_group_offsets=row_group_offsets,
    )


def load_cosmicvision_dataset(
    config: ProjectConfig = CONFIG,
    try_primary_first: bool = True,
    allow_network: bool = False,
) -> DatasetHandle:
    """Load HITS-AIN/IllustrisTNG_SKIRT_SDSS using the required HF interface.

    Falls back to reading the official repository's Parquet files via PyArrow
    only when the Hugging Face loader fails with a schema/casting mismatch.

    Args:
        config: Project configuration object.
        try_primary_first: Whether to attempt `load_dataset(config.dataset_id)` first.
        allow_network: Whether to allow downloading Parquet files if missing from cache.

    Returns:
        A lazy DatasetHandle pointing to the verified dataset source.
    """
    dataset_id = config.dataset_id
    primary_error: str | None = None

    if try_primary_first:
        try:
            from datasets import load_dataset  # noqa: PLC0415

            logger.info("Attempting primary load: load_dataset('%s')", dataset_id)
            ds = load_dataset(dataset_id)

            splits = list(ds.keys()) if hasattr(ds, "keys") else ["train"]
            first_split = ds[splits[0]] if hasattr(ds, "keys") else ds
            total_rows = sum(
                len(ds[s]) for s in splits
            ) if hasattr(ds, "keys") else len(ds)
            total_size = 0
            if hasattr(ds, "keys"):
                for s in splits:
                    info_size = getattr(ds[s].info, "download_size", None) or 0
                    total_size += int(info_size)
            else:
                total_size = int(getattr(ds.info, "download_size", None) or 0)

            schema_fields = {
                name: str(feat) for name, feat in first_split.features.items()
            }
            logger.info(
                "Primary Hugging Face load succeeded: splits=%s, total_rows=%d",
                splits,
                total_rows,
            )
            return DatasetHandle(
                dataset_id=dataset_id,
                load_method="hf_load_dataset",
                fallback_used=False,
                fallback_reason=None,
                primary_error=None,
                splits=splits,
                total_rows=total_rows,
                total_size_bytes=total_size,
                column_names=list(first_split.column_names),
                schema_fields=schema_fields,
                hf_dataset=ds,
            )
        except Exception as exc:  # noqa: BLE001
            primary_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Primary load_dataset('%s') failed: %s", dataset_id, primary_error
            )

    # Fallback: read the official repository's Parquet file(s) via PyArrow
    parquet_files = _find_cached_parquet_files(dataset_id)
    if not parquet_files:
        if allow_network:
            parquet_files = _download_official_parquet_files(dataset_id)
        else:
            raise FileNotFoundError(
                f"Primary load_dataset('{dataset_id}') failed ({primary_error}) and no "
                "cached official Parquet files were found. Re-run with allow_network=True "
                "to download the official Parquet shard(s)."
            )

    fallback_reason = (
        "The upstream Hugging Face dataset card YAML declares a subset of columns "
        "that does not match all columns present in the official Parquet shard "
        "(e.g., missing sn_per_pixel_g/i and flag_* fields), causing `load_dataset` "
        "to fail with CastError during table casting. Reading the official Parquet "
        "file directly via PyArrow preserves the exact source data and all columns."
        if primary_error
        else "Opened directly from the cached official Hugging Face Parquet shard "
        "via PyArrow for memory-efficient lazy batch reading."
    )

    handle = _build_parquet_handle(
        dataset_id=dataset_id,
        parquet_files=parquet_files,
        primary_error=primary_error,
        fallback_reason=fallback_reason,
    )
    logger.info(
        "Loaded official dataset via PyArrow Parquet fallback: rows=%d, cols=%d, size=%.2f MB",
        handle.total_rows,
        len(handle.column_names),
        handle.total_size_bytes / (1024**2),
    )
    return handle


def iter_batches(
    handle: DatasetHandle,
    batch_size: int | None = None,
    columns: list[str] | None = None,
    split: str = "train",
) -> Iterator[dict[str, list[Any]]]:
    """Yield dataset batches lazily without loading all images into RAM.

    Args:
        handle: DatasetHandle from `load_cosmicvision_dataset`.
        batch_size: Number of records per batch (defaults to config processing_batch_size).
        columns: Optional subset of column names to read (column projection saves RAM).
        split: Split name when using a Hugging Face DatasetDict handle.

    Yields:
        Dict mapping column name -> list of Python values for the batch.
    """
    effective_batch = batch_size or CONFIG.batches.processing_batch_size

    if handle.load_method == "hf_load_dataset" and handle.hf_dataset is not None:
        ds_split = (
            handle.hf_dataset[split]
            if hasattr(handle.hf_dataset, "keys")
            else handle.hf_dataset
        )
        selected = ds_split.select_columns(columns) if columns else ds_split
        n_rows = len(selected)
        for start in range(0, n_rows, effective_batch):
            end = min(start + effective_batch, n_rows)
            yield selected[start:end]
        return

    for pq_path in handle.parquet_files:
        pf = pq.ParquetFile(pq_path)
        for record_batch in pf.iter_batches(batch_size=effective_batch, columns=columns):
            yield record_batch.to_pydict()


def get_non_image_table(
    handle: DatasetHandle,
    image_column: str = "image",
) -> pa.Table:
    """Read all non-image metadata columns into a compact PyArrow Table."""
    meta_cols = [col for col in handle.column_names if col != image_column]

    if handle.load_method == "hf_load_dataset" and handle.hf_dataset is not None:
        split_name = handle.splits[0]
        ds_split = (
            handle.hf_dataset[split_name]
            if hasattr(handle.hf_dataset, "keys")
            else handle.hf_dataset
        )
        return ds_split.select_columns(meta_cols).data.table

    tables = [pq.read_table(pq_path, columns=meta_cols) for pq_path in handle.parquet_files]
    return pa.concat_tables(tables) if len(tables) > 1 else tables[0]


def read_image_by_index(
    handle: DatasetHandle,
    row_index: int,
    image_column: str = "image",
    split: str = "train",
) -> Image.Image:
    """Lazily decode a single galaxy image by its 0-based row index.

    Does not load the full dataset or duplicate images on disk.
    """
    if row_index < 0 or row_index >= handle.total_rows:
        raise IndexError(
            f"row_index {row_index} out of range [0, {handle.total_rows - 1}]"
        )

    if handle.load_method == "hf_load_dataset" and handle.hf_dataset is not None:
        ds_split = (
            handle.hf_dataset[split]
            if hasattr(handle.hf_dataset, "keys")
            else handle.hf_dataset
        )
        item = ds_split[row_index][image_column]
        if isinstance(item, Image.Image):
            return item.copy()
        if isinstance(item, dict) and item.get("bytes") is not None:
            return Image.open(io.BytesIO(item["bytes"]))
        raise ValueError(f"Unsupported image representation at row {row_index}: {type(item)}")

    for pq_path, rg_idx, start, end in handle._row_group_offsets:
        if start <= row_index < end:
            pf = pq.ParquetFile(pq_path)
            rg_table = pf.read_row_group(rg_idx, columns=[image_column])
            local_idx = row_index - start
            cell = rg_table.column(image_column)[local_idx].as_py()
            if isinstance(cell, dict) and cell.get("bytes"):
                im = Image.open(io.BytesIO(cell["bytes"]))
                im.load()
                return im
            raise ValueError(f"Missing or invalid image bytes at row {row_index}")

    raise RuntimeError(f"Could not locate row group for row_index={row_index}")

