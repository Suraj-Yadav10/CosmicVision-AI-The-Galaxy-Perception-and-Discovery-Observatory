"""Experiment 06: Does combining feature representations improve similarity consistency?"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.config import CONFIG, configure_cpu_execution, setup_logging
from src.data_validator import ACCENT_AMBER, ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET, DARK_BG, TEXT_COLOR, _apply_dark_style
from src.experiment_manager import ExperimentRecord, save_experiment_outputs
from src.physics_analysis import get_clean_sersic_mask
from src.similarity_engine import VALID_METHODS, SimilarityEngine
from src.statistical_analysis import correlation_with_ci


def _fused_similarity(sim_mats: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Compute weighted average similarity matrix (normalised weights sum to 1)."""
    total_w = sum(weights.values())
    out = np.zeros_like(next(iter(sim_mats.values())), dtype=np.float32)
    for m, w in weights.items():
        out += (w / total_w) * sim_mats[m]
    return out


def run(n_sample: int = 500, seed: int = CONFIG.random_seed) -> ExperimentRecord:
    configure_cpu_execution(CONFIG)
    setup_logging(config=CONFIG)
    engine = SimilarityEngine(config=CONFIG)
    meta = engine.metadata
    clean_idx = meta.loc[get_clean_sersic_mask(meta), "row_index"].to_numpy(dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(clean_idx, size=n_sample, replace=False))
    sim_mats = {
        m: (np.asarray(engine.features[m][idx], dtype=np.float32) @ np.asarray(engine.features[m][idx], dtype=np.float32).T)
        for m in VALID_METHODS
    }

    configs: list[tuple[str, dict[str, float]]] = [
        ("Colour only", {"colour": 1.0}),
        ("HOG only", {"hog": 1.0}),
        ("CNN only", {"cnn": 1.0}),
        ("Colour + HOG", {"colour": 0.5, "hog": 0.5}),
        ("Colour + CNN", {"colour": 0.5, "cnn": 0.5}),
        ("HOG + CNN", {"hog": 0.5, "cnn": 0.5}),
        ("Fusion (C+H+CNN)", {"colour": 1.0, "hog": 1.0, "cnn": 1.0}),
    ]

    ni = meta["sersic_n_i"].to_numpy(dtype=np.float64)[idx]
    log_ni = np.log10(np.maximum(ni, 1e-3))
    tri = np.triu_indices(n_sample, k=1)
    dlog_ni = np.abs(log_ni[tri[0]] - log_ni[tri[1]])

    rows: list[dict] = []
    for name, w in configs:
        smat = _fused_similarity(sim_mats, w)
        # Mean Kendall tau-b against all 3 individual methods across a 120-query subset
        tau_to_base: dict[str, list[float]] = {m: [] for m in VALID_METHODS}
        for i in range(0, n_sample, 4):
            mask = np.ones(n_sample, dtype=bool)
            mask[i] = False
            sc = smat[i, mask]
            for m in VALID_METHODS:
                t, _ = kendalltau(sc, sim_mats[m][i, mask], variant="b")
                if np.isfinite(t):
                    tau_to_base[m].append(float(t))
        mean_tau_all = float(np.mean([np.mean(tau_to_base[m]) for m in VALID_METHODS]))
        # Also test structural alignment on upper triangle (capped 12,000 pairs for fast bootstrap)
        pair_sim = smat[tri]
        sub_p = rng.choice(len(pair_sim), size=min(10000, len(pair_sim)), replace=False)
        corr_struct = correlation_with_ci(pair_sim[sub_p], dlog_ni[sub_p], "spearman", n_boot=300, seed=seed)

        rows.append({
            "representation": name,
            "mean_tau_vs_all_3": round(mean_tau_all, 4),
            "tau_vs_colour": round(float(np.mean(tau_to_base["colour"])), 4),
            "tau_vs_hog": round(float(np.mean(tau_to_base["hog"])), 4),
            "tau_vs_cnn": round(float(np.mean(tau_to_base["cnn"])), 4),
            "spearman_vs_dlog_ni": corr_struct["estimate"],
            "dlog_ni_ci_low": corr_struct["ci_low"],
            "dlog_ni_ci_high": corr_struct["ci_high"],
        })
    df_out = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), facecolor=DARK_BG)
    fig.suptitle(f"Experiment 06 — Single vs. Fused Feature Consistency (n={n_sample} Clean Galaxies)", color=TEXT_COLOR, fontsize=13.5, fontweight="bold")
    y = np.arange(len(df_out))
    bar_cols = [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET, "#64748B", "#64748B", "#64748B", ACCENT_AMBER]
    axes[0].barh(y, df_out["mean_tau_vs_all_3"], color=bar_cols)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_out["representation"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Kendall τ_b to All 3 Base Methods")
    axes[0].set_title("Cross-Representation Consensus (Higher = More Consistent)")
    _apply_dark_style(axes[0])

    axes[1].barh(y, -df_out["spearman_vs_dlog_ni"], color=bar_cols)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(df_out["representation"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("−Spearman ρ with |Δlog10(n_i)| (Higher = Better Alignment)")
    axes[1].set_title("Structural Sérsic Alignment")
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = CONFIG.paths.figures_dir / "exp06_feature_fusion_consistency.png"
    fig.savefig(fig_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    best_cons = df_out.loc[df_out["mean_tau_vs_all_3"].idxmax()]
    best_struct = df_out.loc[df_out["spearman_vs_dlog_ni"].idxmin()]
    rec = ExperimentRecord(
        experiment_id="exp06",
        title="Feature Fusion & Multi-Representation Consistency",
        research_question="Does combining Colour, HOG, and CNN similarities improve cross-method consistency and structural Sérsic alignment?",
        hypothesis="Equal-weight 3-way fusion achieves the highest average rank consensus across base methods and equals or improves alignment with |Δlog10(n_i)|.",
        methodology=f"Evaluated 3 single methods, 3 pairwise fusions, and 1 equal-weight 3-way fusion on {n_sample} clean galaxies. Measured mean Kendall tau-b against all 3 base rankings and Spearman correlation with |Δlog10(n_i)|.",
        variables={"independent": "Feature combination weights", "dependent": "Mean Kendall tau-b consensus, Spearman ρ vs |Δlog10(n_i)|"},
        results={"table": df_out.to_dict(orient="records")},
        limitations=[
            "Tested equal weights only; learned/task-tuned weights may shift structural alignment.",
            f"Evaluated on a {n_sample}-galaxy clean subset.",
        ],
        conclusion=(
            f"Highest consensus is achieved by **{best_cons['representation']}** (mean τ_b={best_cons['mean_tau_vs_all_3']:.4f}). "
            f"Strongest structural alignment with |Δlog10(n_i)| is achieved by **{best_struct['representation']}** "
            f"(ρ={best_struct['spearman_vs_dlog_ni']:.4f}, 95% CI [{best_struct['dlog_ni_ci_low']:.3f}, {best_struct['dlog_ni_ci_high']:.3f}])."
        ),
        figure_files=[fig_path.relative_to(CONFIG.paths.root).as_posix()],
    )
    save_experiment_outputs(rec, {"fusion_comparison": df_out}, config=CONFIG)
    return rec


if __name__ == "__main__":
    print(run().conclusion)
