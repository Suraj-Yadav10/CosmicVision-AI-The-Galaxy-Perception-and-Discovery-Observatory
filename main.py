"""Unified CLI entry point for COSMICVISION AI.

Usage (PowerShell):
    python main.py status        # Show project & cache readiness
    python main.py verify        # Run Module 0 environment verification
    python main.py download      # Run Module 1 dataset validation pipeline
    python main.py features      # Run Modules 3–5 (skips cached outputs)
    python main.py analyze       # Run Modules 6–10 (uses cached features)
    python main.py experiments   # Run Module 11 (all 6 experiments)
    python main.py test          # Run Module 14 pytest suite
    python main.py gradio        # Launch Module 12 Gradio app
    python main.py streamlit     # Launch Module 13 Streamlit app
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import CONFIG


def _run_cmd(args: list[str]) -> int:
    return subprocess.call(args, cwd=str(CONFIG.paths.root))


def show_status() -> int:
    """Print readiness status of cached artifacts, reports, and apps."""
    checks = [
        ("metadata.csv", CONFIG.paths.data_metadata_dir / "metadata.csv"),
        ("dataset_summary.json", CONFIG.paths.data_metadata_dir / "dataset_summary.json"),
        ("image_quality_stats.json", CONFIG.paths.data_metadata_dir / "image_quality_stats.json"),
        ("colour_features.npy", CONFIG.paths.colour_features_dir / "colour_features.npy"),
        ("hog_features.npy", CONFIG.paths.hog_features_dir / "hog_features.npy"),
        ("cnn_embeddings.npy", CONFIG.paths.cnn_features_dir / "cnn_embeddings.npy"),
        ("gsds_scores.csv", CONFIG.paths.data_metadata_dir / "gsds_scores.csv"),
        ("clustering_sample.csv", CONFIG.paths.data_metadata_dir / "clustering_sample.csv"),
        ("mod10_physics_summary.json", CONFIG.paths.experiment_results_dir / "mod10_physics_summary.json"),
        ("gradio_app.py", CONFIG.paths.apps_dir / "gradio_app.py"),
        ("streamlit_app.py", CONFIG.paths.apps_dir / "streamlit_app.py"),
        ("final_report.md", CONFIG.paths.reports_dir / "COSMICVISION_AI_FINAL_REPORT.md"),
    ]
    print("=" * 64)
    print(f"{CONFIG.project_name} — {CONFIG.project_subtitle}")
    print("=" * 64)
    for label, path in checks:
        status = "READY" if path.is_file() else "MISSING"
        size_str = f"{path.stat().st_size / (1024**2):6.2f} MB" if path.is_file() else "        -"
        print(f"  [{status:<7}] {label:<30} {size_str}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="COSMICVISION AI unified command-line entry point."
    )
    parser.add_argument(
        "command",
        choices=["status", "verify", "download", "features", "analyze", "experiments", "test", "gradio", "streamlit"],
        help="Pipeline stage or app to run.",
    )
    args = parser.parse_args()
    py = sys.executable

    if args.command == "status":
        return show_status()
    if args.command == "verify":
        return _run_cmd([py, "verify_environment.py"])
    if args.command == "download":
        return _run_cmd([py, "download_dataset.py"])
    if args.command == "features":
        for mod in ("src.colour_extractor", "src.hog_extractor", "src.cnn_extractor"):
            rc = _run_cmd([py, "-m", mod])
            if rc != 0:
                return rc
        return 0
    if args.command == "analyze":
        for mod in ("src.similarity_engine", "src.disagreement_atlas", "src.grid_generator", "src.clustering_engine", "src.physics_analysis"):
            rc = _run_cmd([py, "-m", mod])
            if rc != 0:
                return rc
        return 0
    if args.command == "experiments":
        return _run_cmd([py, "-m", "experiments.run_all"])
    if args.command == "test":
        return _run_cmd([py, "-m", "pytest", "-v"])
    if args.command == "gradio":
        return _run_cmd([py, "-m", "apps.gradio_app"])
    if args.command == "streamlit":
        return _run_cmd([py, "-m", "streamlit", "run", "apps/streamlit_app.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
