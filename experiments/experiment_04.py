"""Experiment 04: Does high GSDS correspond to large |n_i - n_g| differences?"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG, configure_cpu_execution, setup_logging
from src.data_validator import ACCENT_AMBER, ACCENT_BLUE, ACCENT_EMERALD, ACCENT_ROSE, DARK_BG, TEXT_COLOR, _apply_dark_style
from src.experiment_manager import ExperimentRecord, save_experiment_outputs
from src.statistical_analysis import compare_two_groups, correlation_with_ci


def run() -> ExperimentRecord:
    configure_cpu_execution(CONFIG)
    setup_logging(config=CONFIG)
    df = pd.read_csv(CONFIG.paths.data_metadata_dir / "gsds_scores.csv")
    clean = df[df["clean_sersic"]].copy()

    # Quartiles of GSDS (shared pool — unbiased global ranking)
    clean["gsds_quartile"] = pd.qcut(clean["gsds_pool"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    q1 = clean.loc[clean["gsds_quartile"] == "Q1 (Lowest)"]
    q4 = clean.loc[clean["gsds_quartile"] == "Q4 (Highest)"]

    mw_dn = compare_two_groups(q4["abs_delta_n"].to_numpy(), q1["abs_delta_n"].to_numpy(), "Q4 High GSDS", "Q1 Low GSDS")
    mw_ni = compare_two_groups(q4["sersic_n_i"].to_numpy(), q1["sersic_n_i"].to_numpy(), "Q4 High GSDS", "Q1 Low GSDS")
    corr_dn = correlation_with_ci(clean["gsds_pool"], clean["abs_delta_n"], "spearman")
    corr_ni = correlation_with_ci(clean["gsds_pool"], clean["sersic_n_i"], "spearman")
    corr_dn_union = correlation_with_ci(clean["gsds_union"], clean["abs_delta_n"], "spearman")

    q_summary = clean.groupby("gsds_quartile", observed=False).agg(
        count=("row_index", "size"),
        median_gsds_pool=("gsds_pool", "median"),
        median_abs_delta_n=("abs_delta_n", "median"),
        median_sersic_n_i=("sersic_n_i", "median"),
        median_sn_i=("sn_per_pixel_i", "median"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    fig.suptitle(f"Experiment 04 — High vs. Low GSDS Quartiles (Clean n={len(clean):,})", color=TEXT_COLOR, fontsize=13.5, fontweight="bold")
    x = np.arange(4)
    axes[0].bar(x, q_summary["median_abs_delta_n"], color=ACCENT_AMBER, width=0.55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(q_summary["gsds_quartile"], rotation=12)
    axes[0].set_ylabel("Median |n_i − n_g|")
    axes[0].set_title(f"|n_i − n_g| Across GSDS Quartiles (Q4 vs Q1 p={mw_dn['mannwhitney_p']:.2e})")
    _apply_dark_style(axes[0])

    axes[1].bar(x, q_summary["median_sersic_n_i"], color=[ACCENT_EMERALD, ACCENT_BLUE, ACCENT_AMBER, ACCENT_ROSE], width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(q_summary["gsds_quartile"], rotation=12)
    axes[1].set_ylabel("Median sersic_n_i")
    axes[1].set_title(f"sersic_n_i Across GSDS Quartiles (Q4 vs Q1 p={mw_ni['mannwhitney_p']:.2e})")
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = CONFIG.paths.figures_dir / "exp04_gsds_quartiles_physics.png"
    fig.savefig(fig_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    rec = ExperimentRecord(
        experiment_id="exp04",
        title="GSDS Association with |n_i − n_g| vs. Absolute Sérsic Index",
        research_question="Are high GSDS values associated with large differences between g-band and i-band Sérsic indices (|n_i − n_g|)?",
        hypothesis="Galaxies with stronger band-dependent structural differences (|n_i − n_g|) exhibit higher cross-representation GSDS.",
        methodology="Split clean GSDS atlas galaxies (n=1,452) into quartiles by shared-pool GSDS and compared |n_i − n_g| and sersic_n_i (Q4 vs. Q1 Mann-Whitney U + Spearman correlations).",
        variables={"independent": "GSDS quartile (Q1–Q4), continuous GSDS", "dependent": "|n_i − n_g|, sersic_n_i"},
        results={
            "pool_gsds_vs_abs_delta_n": corr_dn,
            "union_gsds_vs_abs_delta_n": corr_dn_union,
            "pool_gsds_vs_sersic_n_i": corr_ni,
            "q4_vs_q1_abs_delta_n": mw_dn,
            "q4_vs_q1_sersic_n_i": mw_ni,
        },
        limitations=[
            "Analysis covers 1,452 clean galaxies from the Module 7 atlas sample.",
            "Band difference |n_i − n_g| is correlated with fitting uncertainty at low S/N.",
        ],
        conclusion=(
            f"Hypothesis NOT strongly supported for |n_i − n_g|: shared-pool GSDS shows no significant monotonic link with |n_i − n_g| "
            f"(ρ={corr_dn['estimate']:.4f}, p={corr_dn['p_value']:.2e}; Q4 vs Q1 median diff={mw_dn['median_diff_a_minus_b']:+.4f}, p={mw_dn['mannwhitney_p']:.2e}). "
            f"In contrast, GSDS correlates strongly and negatively with absolute sersic_n_i (ρ={corr_ni['estimate']:.4f}, p={corr_ni['p_value']:.2e}; Q4 vs Q1 p={mw_ni['mannwhitney_p']:.2e}): "
            "disagreement is driven far more by disk-like vs. bulge-like morphology than by band-to-band Sérsic mismatch."
        ),
        figure_files=[fig_path.relative_to(CONFIG.paths.root).as_posix()],
    )
    save_experiment_outputs(rec, {"gsds_quartiles": q_summary}, config=CONFIG)
    return rec


if __name__ == "__main__":
    print(run().conclusion)
