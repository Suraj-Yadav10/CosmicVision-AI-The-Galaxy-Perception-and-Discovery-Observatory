"""Run all six Module 11 scientific experiments and compile the master summary."""

from __future__ import annotations

from experiments import (
    experiment_01,
    experiment_02,
    experiment_03,
    experiment_04,
    experiment_05,
    experiment_06,
)
from src.config import CONFIG, configure_cpu_execution, ensure_directories, setup_logging
from src.experiment_manager import write_master_experiments_report


def main() -> int:
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)
    logger.info("=== MODULE 11: Running All 6 Scientific Experiments ===")

    records = []
    for mod in (
        experiment_01,
        experiment_02,
        experiment_03,
        experiment_04,
        experiment_05,
        experiment_06,
    ):
        logger.info("Running %s ...", mod.__name__)
        rec = mod.run()
        records.append(rec)
        print(f"\n[{rec.experiment_id.upper()}] {rec.title}\n  -> {rec.conclusion}")

    report_path = write_master_experiments_report(records, config=CONFIG)
    print("\n" + "=" * 70)
    print("MODULE 11 COMPLETE — All 6 Experiments Finished")
    print("=" * 70)
    print(f"Master report: {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
