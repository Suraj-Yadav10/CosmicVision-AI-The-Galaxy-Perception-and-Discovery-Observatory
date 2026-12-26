"""Module 1 entry point: download, load, validate, and summarize the galaxy dataset.

Usage (PowerShell):
    python download_dataset.py
    python download_dataset.py --batch-size 32
"""

from __future__ import annotations

import argparse
import sys

from src.config import CONFIG, configure_cpu_execution, ensure_directories, setup_logging
from src.data_validator import (
    generate_initial_plots,
    save_dataset_summary_json,
    validate_images_in_batches,
    write_quality_report_md,
)
from src.dataset_loader import load_cosmicvision_dataset
from src.metadata_manager import (
    analyze_metadata_quality,
    build_metadata_dataframe,
    save_metadata_csv,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Module 1 dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Download, load, validate, and summarize HITS-AIN/IllustrisTNG_SKIRT_SDSS."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=CONFIG.batches.processing_batch_size,
        help="Batch size for image validation streaming (default: %(default)s).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating initial scientific plots.",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow downloading Parquet shards if not already cached locally.",
    )
    parser.add_argument(
        "--skip-primary-retry",
        action="store_true",
        help="Open cached official Parquet shard directly without re-running failing load_dataset().",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the full Module 1 pipeline."""
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 1: Dataset Loading, Validation & Verification ===")
    handle = load_cosmicvision_dataset(
        config=CONFIG,
        try_primary_first=not args.skip_primary_retry,
        allow_network=args.allow_network,
    )

    # 1. Build and persist metadata table with stable IDs (preserves all records)
    metadata_df, id_report = build_metadata_dataframe(handle)
    metadata_csv_path = save_metadata_csv(metadata_df, config=CONFIG)
    metadata_quality = analyze_metadata_quality(metadata_df)

    # 2. Stream-validate every image in bounded batches
    image_validation = validate_images_in_batches(
        handle=handle,
        batch_size=args.batch_size,
        config=CONFIG,
    )

    # 3. Generate initial scientific visualisations
    plot_paths: dict[str, str] = {}
    if not args.skip_plots:
        plot_paths = generate_initial_plots(
            handle=handle,
            metadata_df=metadata_df,
            metadata_quality=metadata_quality,
            image_validation=image_validation,
            config=CONFIG,
        )

    # Remove transient plot payload before JSON serialization
    image_val_clean = {
        k: v for k, v in image_validation.items() if not k.startswith("_")
    }

    summary = {
        "module": "Module 1 - Dataset Download, Loading and Verification",
        "config": CONFIG.to_summary_dict(),
        "dataset": handle.to_summary_dict(),
        "identifiers": id_report,
        "metadata_csv": metadata_csv_path.relative_to(CONFIG.paths.root).as_posix(),
        "image_validation": image_val_clean,
        "metadata_quality": metadata_quality,
        "plots": plot_paths,
    }

    summary_path = save_dataset_summary_json(summary, config=CONFIG)
    report_path = write_quality_report_md(summary, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 1 COMPLETE")
    print("=" * 70)
    print(f"Dataset ID:       {handle.dataset_id}")
    print(f"Load method:      {handle.load_method}")
    print(f"Fallback used:    {handle.fallback_used}")
    print(f"Total records:    {handle.total_rows:,}")
    print(f"Columns ({len(handle.column_names)}):   {handle.column_names}")
    print(f"Unique IDs:       {id_report['unique_galaxy_ids']:,} (all unique: {id_report['all_galaxy_ids_unique']})")
    print(f"Dup subhalo rows: {id_report['duplicate_subhalo_key_rows']:,}")
    print(f"Valid images:     {image_val_clean['valid_images']:,} / {image_val_clean['total_checked']:,}")
    print(f"Invalid images:   {image_val_clean['invalid_images']:,}")
    print(f"Dimensions:       {image_val_clean['dimension_counts']}")
    print(f"Modes:            {image_val_clean['mode_counts']}")
    print(f"Peak RAM (RSS):   {image_val_clean['peak_process_rss_mb']:.2f} MB")
    print(f"metadata.csv:     {metadata_csv_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"summary.json:     {summary_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Quality report:   {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:  {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
