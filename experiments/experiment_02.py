"""Experiment 02: Do unsupervised visual clusters correspond to Sérsic differences?"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG, configure_cpu_execution, setup_logging
from src.data_validator import ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET, DARK_BG, TEXT_COLOR, _apply_dark_style
from src.experiment_manager import ExperimentRecord, save_experiment_outputs
from src.similarity_engine import METHOD_LABELS, VALID_METHODS
from src.statistical_analysis import compare_multiple_groups


def run() -> ExperimentRecord:
    configure_cpu_execution(CONFIG)
    setup_logging(config=CONFIG)
    cl_df = pd.read_csv(CONFIG.paths.data_metadata_dir / "clustering_sample.csv")
    clean = cl_df[cl_df["clean_sersic"]].copy()

    rows: list[dict] = []
    summary_stats: dict = {}
    for m in VALID_METHODS:
        col = f"cluster_{m}"
        ni_groups = {f"C{int(c)}": g["sersic_n_i"].to_numpy() for c, g in clean.groupby(col)}
        ng_groups = {f"C{int(c)}": g["sersic_n_g"].to_numpy() for c, g in clean.groupby(col)}
        kw_ni = compare_multiple_groups(ni_groups)
        kw_ng = compare_multiple_groups(ng_groups)
        summary_stats[m] = {
            "kruskal_H_n_i": kw_ni["kruskal_H"], "p_n_i": kw_ni["p_value"], "eps_sq_n_i": kw_ni["epsilon_squared"],
            "kruskal_H_n_g": kw_ng["kruskal_H"], "p_n_g": kw_ng["p_value"], "eps_sq_n_g": kw_ng["epsilon_squared"],
        }
        for c_lbl in sorted(ni_groups.keys()):
            rows.append({
                "method": m,
                "cluster": c_lbl,
                "n_clean": kw_ni["n_per_group"][c_lbl],
                "median_n_i": kw_ni["medians"][c_lbl],
                "iqr_n_i": kw_ni["iqrs"][c_lbl],
                "median_n_g": kw_ng["medians"][c_lbl],
            })
    df_out = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    fig.suptitle(f"Experiment 02 — Unsupervised Clusters vs. Sérsic Index (Clean n={len(clean):,})", color=TEXT_COLOR, fontsize=13.5, fontweight="bold")
    eps_ni = [summary_stats[m]["eps_sq_n_i"] for m in VALID_METHODS]
    eps_ng = [summary_stats[m]["eps_sq_n_g"] for m in VALID_METHODS]
    x = np.arange(3)
    axes[0].bar(x - 0.17, eps_ni, width=0.33, color=ACCENT_VIOLET, label="sersic_n_i")
    axes[0].bar(x + 0.17, eps_ng, width=0.33, color=ACCENT_BLUE, label="sersic_n_g")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([METHOD_LABELS[m] for m in VALID_METHODS])
    axes[0].set_ylabel("Kruskal-Wallis ε² Effect Size")
    axes[0].set_title("Effect Size of Cluster Separation in Sérsic Index")
    axes[0].legend(facecolor="#0E162B", edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[0])

    for m, hc in zip(VALID_METHODS, [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET]):
        sub = df_out[df_out["method"] == m].sort_values("median_n_i")
        axes[1].plot(range(len(sub)), sub["median_n_i"], marker="o", linewidth=1.8, color=hc, label=METHOD_LABELS[m])
    axes[1].set_title("Sorted Cluster Median sersic_n_i (K=6)")
    axes[1].set_xlabel("Cluster Rank (sorted by median n_i)")
    axes[1].set_ylabel("Median sersic_n_i")
    axes[1].legend(facecolor="#0E162B", edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.5)
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = CONFIG.paths.figures_dir / "exp02_clusters_vs_sersic.png"
    fig.savefig(fig_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    rec = ExperimentRecord(
        experiment_id="exp02",
        title="Unsupervised Visual Clusters vs. Sérsic Measurements",
        research_question="Do K-Means clusters learned purely from visual features exhibit statistically distinct Sérsic index distributions?",
        hypothesis="At least one visual representation (especially Colour and CNN) yields clusters with significantly different sersic_n_i and sersic_n_g medians.",
        methodology="Reused Module 9 K=6 K-Means assignments (n=3,000 sample, excluding sentinel -99.0 and non-zero flag_sersic_*). Applied Kruskal-Wallis H tests and epsilon-squared effect sizes.",
        variables={"independent": "Visual cluster ID (C0–C5) per method", "dependent": "sersic_n_i, sersic_n_g"},
        results=summary_stats,
        limitations=[
            "Evaluated on the n=3,000 clustering sample with fixed K=6.",
            "Clusters partition a continuous manifold and should not be labelled as discrete Hubble types.",
        ],
        conclusion=(
            f"All three representations produce clusters with highly significant Sérsic differences (p ≤ {max(v['p_n_i'] for v in summary_stats.values()):.2e}). "
            f"Colour achieves the largest effect size (ε²={summary_stats['colour']['eps_sq_n_i']:.3f}), followed by CNN (ε²={summary_stats['cnn']['eps_sq_n_i']:.3f}) "
            f"and HOG (ε²={summary_stats['hog']['eps_sq_n_i']:.3f}), reflecting the strong colour–morphology sequence in galaxy populations."
        ),
        figure_files=[fig_path.relative_to(CONFIG.paths.root).as_posix()],
    )
    save_experiment_outputs(rec, {"cluster_sersic_medians": df_out}, config=CONFIG)
    return rec


if __name__ == "__main__":
    print(run().conclusion)
