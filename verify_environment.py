"""Module 0 environment verification script for COSMICVISION AI.

Checks:
1. Project directory structure (relative paths only).
2. Central configuration loading and CPU-only setup.
3. System CPU / RAM availability.
4. Core and upcoming module dependency availability.
5. Logging initialization.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

# Prevent Numba/pynndescent threading stalls when importing umap on Windows CPU
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "cosmicvision_numba_cache")
)

from src.config import CONFIG, configure_cpu_execution, ensure_directories, setup_logging

# Packages grouped by whether they are needed right now vs. later modules
CORE_IMPORTS: list[tuple[str, str]] = [
    ("numpy", "NumPy (arrays & numeric ops)"),
    ("pandas", "Pandas (metadata tables)"),
    ("scipy", "SciPy (statistics & Kendall tau)"),
    ("PIL", "Pillow (image decoding)"),
    ("tqdm", "tqdm (progress bars)"),
    ("psutil", "psutil (memory monitoring)"),
]

LATER_MODULE_IMPORTS: list[tuple[str, str, str]] = [
    ("datasets", "Hugging Face datasets", "Module 1"),
    ("pyarrow", "PyArrow (Parquet fallback)", "Module 1"),
    ("huggingface_hub", "Hugging Face Hub", "Module 1"),
    ("skimage", "scikit-image (HOG)", "Module 4"),
    ("sklearn", "scikit-learn (clustering/PCA/NN)", "Modules 6 & 9"),
    ("torch", "PyTorch (ResNet18 CPU)", "Module 5"),
    ("torchvision", "TorchVision (ResNet18 weights)", "Module 5"),
    ("matplotlib", "Matplotlib (plots)", "Modules 1+"),
    ("seaborn", "Seaborn (statistical plots)", "Modules 1+"),
    ("plotly", "Plotly (interactive charts)", "Modules 9–13"),
    ("statsmodels", "Statsmodels (inference/CI)", "Module 10"),
    ("umap", "umap-learn (UMAP projection)", "Module 9"),
    ("gradio", "Gradio (web app)", "Module 12"),
    ("streamlit", "Streamlit (dashboard app)", "Module 13"),
    ("pytest", "pytest (unit tests)", "Module 14"),
]


def _check_import(module_name: str) -> tuple[bool, str]:
    """Try importing a module and return (ok, version_or_error)."""
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "installed")
        return True, str(version)
    except Exception as exc:  # noqa: BLE001
        return False, f"MISSING ({type(exc).__name__}: {exc})"


def main() -> int:
    """Run Module 0 verification checks and print a structured report."""
    # 1. Ensure directory structure and initialize logging
    dirs = ensure_directories(CONFIG)
    device = configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("Starting Module 0 environment verification.")
    print("=" * 70)
    print(f"{CONFIG.project_name} — {CONFIG.project_subtitle}")
    print("Module 0: Environment & Configuration Verification")
    print("=" * 70)

    # 2. System and Python info
    print("\n[1] System & Python")
    print(f"  OS:               {platform.platform()}")
    print(f"  Python:           {sys.version.split()[0]}")
    print(f"  Configured dev:   {device}")
    print(f"  Logical CPUs:     {os.cpu_count()}")

    try:
        import psutil  # noqa: PLC0415

        vm = psutil.virtual_memory()
        total_gb = vm.total / (1024**3)
        avail_gb = vm.available / (1024**3)
        print(f"  RAM Total/Avail:  {total_gb:.2f} GiB / {avail_gb:.2f} GiB")
        if avail_gb < CONFIG.batches.low_ram_warning_gb:
            logger.warning(
                "Available RAM (%.2f GiB) is below warning threshold (%.2f GiB). "
                "Consider closing unused apps and using smaller batch sizes.",
                avail_gb,
                CONFIG.batches.low_ram_warning_gb,
            )
            print(
                f"  [WARN] Available RAM is low (< {CONFIG.batches.low_ram_warning_gb:.2f} GiB). "
                "Keep batch sizes small."
            )
    except ImportError:
        print("  [WARN] psutil not installed; RAM check skipped.")

    try:
        import torch  # noqa: PLC0415

        print(f"  CUDA available:   {torch.cuda.is_available()} (CPU-only mode enforced)")
        print(f"  Torch threads:    {torch.get_num_threads()}")
    except ImportError:
        print("  PyTorch:          not installed yet (needed in Module 5)")

    # 3. Directory check
    print(f"\n[2] Managed Directories ({len(dirs)} verified)")
    missing_dirs = [d for d in dirs if not d.is_dir()]
    if missing_dirs:
        logger.error("Missing directories: %s", missing_dirs)
        print(f"  [FAIL] Missing directories: {missing_dirs}")
        return 1
    print("  [OK] All project directories exist.")

    # 4. Configuration summary
    print("\n[3] Configuration Summary (relative paths)")
    summary = CONFIG.to_summary_dict()
    print(json.dumps(summary, indent=2))

    # 5. Core dependencies
    print("\n[4] Core Module 0 Dependencies")
    core_ok = True
    for mod_name, label in CORE_IMPORTS:
        ok, detail = _check_import(mod_name)
        status = "OK  " if ok else "FAIL"
        print(f"  [{status}] {label:<34} {detail}")
        if not ok:
            core_ok = False

    # 6. Later-module dependencies (informational)
    print("\n[5] Upcoming Module Dependencies (informational)")
    missing_later: list[tuple[str, str]] = []
    for mod_name, label, needed_in in LATER_MODULE_IMPORTS:
        ok, detail = _check_import(mod_name)
        status = "OK  " if ok else "MISS"
        print(f"  [{status}] {label:<34} {needed_in:<14} {detail}")
        if not ok:
            missing_later.append((mod_name, needed_in))

    print("\n" + "=" * 70)
    if core_ok:
        logger.info(
            "Module 0 verification PASSED. Missing upcoming packages: %s",
            [m for m, _ in missing_later],
        )
        print("RESULT: Module 0 core verification PASSED.")
        if missing_later:
            print("Note: The following packages are not installed yet and will be")
            print("installed when their corresponding module begins:")
            for mod_name, needed_in in missing_later:
                print(f"  - {mod_name} ({needed_in})")
        return 0

    logger.error("Module 0 verification FAILED due to missing core packages.")
    print("RESULT: Module 0 core verification FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
