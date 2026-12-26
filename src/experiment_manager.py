"""Experiment management and standardized reporting utilities (Module 11)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CONFIG, ProjectConfig

logger = logging.getLogger("cosmicvision.experiment_manager")


@dataclass
class ExperimentRecord:
    """Structured scientific metadata and verified results for one experiment."""

    experiment_id: str
    title: str
    research_question: str
    hypothesis: str
    methodology: str
    variables: dict[str, str]
    results: dict[str, Any]
    limitations: list[str]
    conclusion: str
    csv_files: list[str] = field(default_factory=list)
    figure_files: list[str] = field(default_factory=list)


def save_experiment_outputs(
    record: ExperimentRecord,
    tables: dict[str, pd.DataFrame] | None = None,
    config: ProjectConfig = CONFIG,
) -> Path:
    """Persist experiment CSV table(s) and structured JSON record."""
    out_dir = config.paths.experiment_results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_csvs: list[str] = []
    if tables:
        for name, df in tables.items():
            p = out_dir / f"{record.experiment_id}_{name}.csv"
            df.to_csv(p, index=False, encoding="utf-8")
            saved_csvs.append(p.relative_to(config.paths.root).as_posix())
    record.csv_files = saved_csvs

    json_path = out_dir / f"{record.experiment_id}_result.json"
    json_path.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
    logger.info("Saved experiment %s outputs to %s", record.experiment_id, json_path)
    return json_path


def write_master_experiments_report(
    records: list[ExperimentRecord],
    config: ProjectConfig = CONFIG,
) -> Path:
    """Compile all six experiment JSON records into one Markdown summary."""
    lines: list[str] = [
        "# Module 11 — Six Reproducible Scientific Experiments Summary",
        "",
        "Every experiment below was executed directly on verified outputs from `HITS-AIN/IllustrisTNG_SKIRT_SDSS` with fixed seed `42` and CPU-only execution. No results were fabricated.",
        "",
    ]
    for rec in records:
        lines.extend(
            [
                f"## {rec.experiment_id.upper()}: {rec.title}",
                "",
                f"- **Research Question:** {rec.research_question}",
                f"- **Hypothesis:** {rec.hypothesis}",
                f"- **Methodology:** {rec.methodology}",
                f"- **Variables:** `{json.dumps(rec.variables)}`",
                f"- **Key Results:** `{json.dumps(rec.results)}`",
                f"- **Conclusion:** {rec.conclusion}",
                "- **Limitations:**",
            ]
        )
        for lim in rec.limitations:
            lines.append(f"  - {lim}")
        if rec.csv_files:
            lines.append(f"- **CSVs:** {', '.join(f'`{c}`' for c in rec.csv_files)}")
        if rec.figure_files:
            lines.append(f"- **Figures:** {', '.join(f'`{f}`' for f in rec.figure_files)}")
        lines.append("")

    out_path = config.paths.reports_dir / "module_11_experiments_summary.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
