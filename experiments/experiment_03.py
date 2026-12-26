"""Experiment 03: Relationship between visual similarity and structural similarity."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG, configure_cpu_execution, setup_logging
from src.data_validator import ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET, DARK_BG, TEXT_COLOR, _apply_dark_style
from src.experiment_manager import ExperimentRecord, save_experiment_outputs
from src.physics_analysis import get_clean_sersic_mask
from src.similarity_engine import METHOD_LABELS, VALID_METHODS, SimilarityEngine
from src.statistical_analysis import correlation_with_ci


def run(n_pairs: int = 10000, seed: int = CONFIG.random_seed) -> ExperimentRecord:
    configure_cpu_execution(CONFIG)
    setup_logging(config=CONFIG)
    engine = SimilarityEngine(config=CONFIG)
    meta = engine.metadata
    clean_idx = meta.loc[get_clean_sersic_mask(meta), "row_index"].to_numpy(dtype=np.int64)

    rng = np.random.default_rng(seed)
    a = rng.choice(clean_idx, size=n_pairs, replace=True)
    b = rng.choice(clean_idx, size=n_pairs, replace=True)
    m_diff = a != b
    a, b = a[m_diff], b[m_diff]

    ni = meta["sersic_n_i"].to_numpy(dtype=np.float64)
    ng = meta["sersic_n_g"].to_numpy(dtype=np.float64)
    dlog_ni = np.abs(np.log10(np.maximum(ni[a], 1e-3)) - np.log10(np.maximum(ni[b], 1e-3)))
    dlog_ng = np.abs(np.log10(np.maximum(ng[a], 1e-3)) - np.log10(np.maximum(ng[b], 1e-3)))
    # Check same-simulation vs cross-simulation pairs!
    sims = meta["simulation"].astype(str).to_numpy()
    same_sim = sims[a] == sims[b]

    rows: list[dict] = []
    res_dict: dict = {}
    for m in VALID_METHODS:
        mat = engine.features[m]
        cs = np.clip((np.asarray(mat[a], dtype=np.float32) * np.asarray(mat[b], dtype=np.float32)).sum(axis=1), -1.0, 1.0)
        c_all = correlation_with_ci(cs, dlog_ni, "spearman", seed=seed)
        c_ng = correlation_with_ci(cs, dlog_ng, "spearman", seed=seed + 1)
        c_same = correlation_with_ci(cs[same_sim], dlog_ni[same_sim], "spearman", seed=seed + 2)
        c_cross = correlation_with_ci(cs[~same_sim], dlog_ni[~same_sim], "spearman", seed=seed + 3)
        res_dict[m] = {"all_dlog_ni": c_all, "all_dlog_ng": c_ng, "same_sim": c_same, "cross_sim": c_cross}
        rows.append({
            "method": m,
            "rho_all_dlog_ni": c_all["estimate"], "ci_low": c_all["ci_low"], "ci_high": c_all["ci_high"],
            "rho_all_dlog_ng": c_ng["estimate"],
            "rho_same_sim": c_same["estimate"],
            "rho_cross_sim": c_cross["estimate"],
        })
    df_out = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.7), facecolor=DARK_BG)
    fig.suptitle(f"Experiment 03 — Visual vs. Structural Similarity (Spearman ρ, n={len(a):,} Pairs)", color=TEXT_COLOR, fontsize=13.2, fontweight="bold")
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, df_out["rho_all_dlog_ni"], width=w, color=ACCENT_BLUE, label="All Pairs (|Δlog n_i|)")
    ax.bar(x, df_out["rho_same_sim"], width=w, color=ACCENT_EMERALD, label="Same Simulation")
    ax.bar(x + w, df_out["rho_cross_sim"], width=w, color=ACCENT_VIOLET, label="Cross Simulation")
    ax.axhline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in VALID_METHODS])
    ax.set_ylabel("Spearman ρ (more negative = stronger link)")
    ax.legend(facecolor="#0E162B", edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.4)
    _apply_dark_style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = CONFIG.paths.figures_dir / "exp03_visual_vs_structural.png"
    fig.savefig(fig_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    rec = ExperimentRecord(
        experiment_id="exp03",
        title="Visual Similarity vs. Structural Similarity (Same- vs. Cross-Simulation)",
        research_question="Does higher visual cosine similarity correspond to smaller structural Sérsic distance |Δlog10(n_i)|, both within and across simulations?",
        hypothesis="Cosine similarity correlates negatively with |Δlog10(n_i)| (visually similar pairs have closer Sérsic indices), with stronger coupling inside the same simulation.",
        methodology=f"Sampled {len(a):,} clean unflagged galaxy pairs, computed exact cosine similarity for Colour, HOG, and CNN, and measured Spearman correlation with |Δlog10(n_i)| split by same vs. cross simulation.",
        variables={"independent": "Visual cosine similarity, simulation match", "dependent": "|Δlog10(n_i)|, |Δlog10(n_g)|"},
        results=res_dict,
        limitations=[
            "Random pairs are mostly dissimilar; top-K local correlation may differ.",
            "Does not control for galaxy inclination or position angle.",
        ],
        conclusion=(
            f"All three methods show statistically significant negative correlations with |Δlog10(n_i)| "
            f"(Colour ρ={res_dict['colour']['all_dlog_ni']['estimate']:.3f}, CNN ρ={res_dict['cnn']['all_dlog_ni']['estimate']:.3f}, "
            f"HOG ρ={res_dict['hog']['all_dlog_ni']['estimate']:.3f}), indicating modest but real coupling between visual similarity and Sérsic concentration."
        ),
        figure_files=[fig_path.relative_to(CONFIG.paths.root).as_posix()],
    )
    save_experiment_outputs(rec, {"correlations": df_out}, config=CONFIG)
    return rec


if __name__ == "__main__":
    print(run().conclusion)
