"""Galaxy Similarity Disagreement Atlas — GSDA (Module 7).

Original analytical framework proposed and evaluated within CosmicVision AI
to quantify cross-representation disagreement between Colour, HOG, and CNN
similarity rankings using Kendall's rank correlation (tau-b).

Proposed Metric
---------------
    GSDS(i) = (1 / 3) * sum_{(a, b)} (1 - tau_ab(i))

where:
    - i is the query galaxy (strictly excluded from the candidate set C_i).
    - (a, b) ranges over the three distinct pairs:
      (colour, hog), (colour, cnn), (hog, cnn).
    - tau_ab(i) is Kendall's tau-b rank correlation between method a's and
      method b's similarity scores evaluated over the EXACT SAME candidate set C_i.

Mathematical Bounds & Tie Handling
----------------------------------
- Pairwise disagreement `d_ab = 1 - tau_ab` lies in [0, 2].
- By positive semi-definiteness of the Kendall correlation matrix, for strict
  rankings `tau_ch + tau_cc + tau_hc >= -1`, so exact 3-method GSDS lies in
  `[0.0, 4/3]` (~1.3333), within the wider nominal range `[0.0, 2.0]`.
  - GSDS = 0.0 -> perfect agreement across all three methods.
  - GSDS = 1.0 -> uncorrelated (orthogonal) average rankings.
  - GSDS = 4/3 -> maximum possible 3-way conflict (e.g., two identical, one reversed).
- Ties are handled using `scipy.stats.kendalltau(..., variant="b")`.
- Constant score vectors (undefined tau -> NaN) are explicitly flagged rather
  than silently coerced to zero.

Two Complementary Evaluation Modes
----------------------------------
1. `union_top_k`: C_i = union of Top-K neighbours from Colour, HOG, and CNN
   (excluding query i). Evaluates local neighbourhood ranking disagreement
   with zero missing candidates.
2. `shared_pool`: C_i = fixed reproducible random pool of candidate galaxies
   (excluding query i). Evaluates global ranking disagreement without Top-K
   selection effects.

Scientific honesty note: High GSDS measures *representational disagreement*
between visual feature extractors; it does NOT automatically prove physical
abnormality or uniqueness without independent validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.stats import kendalltau, pearsonr, spearmanr
from tqdm import tqdm

from src.config import CONFIG, ProjectConfig, configure_cpu_execution, ensure_directories, setup_logging
from src.data_validator import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_EMERALD,
    ACCENT_ROSE,
    ACCENT_VIOLET,
    DARK_BG,
    MUTED_TEXT,
    PANEL_BG,
    TEXT_COLOR,
    _apply_dark_style,
)
from src.image_processor import GalaxyImageStore
from src.similarity_engine import METHOD_LABELS, VALID_METHODS, SimilarityEngine

logger = logging.getLogger("cosmicvision.disagreement_atlas")

METHOD_PAIRS: tuple[tuple[str, str], ...] = (
    ("colour", "hog"),
    ("colour", "cnn"),
    ("hog", "cnn"),
)
GSDS_SCORES_FILENAME = "gsds_scores.csv"


def compute_gsds_from_scores(
    scores_by_method: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute GSDS and the 3×3 Kendall tau-b agreement matrix from aligned scores.

    Args:
        scores_by_method: Dict mapping "colour", "hog", "cnn" -> 1D float arrays
            of identical length evaluated over the exact same candidate galaxies.
    """
    lengths = {m: len(scores_by_method[m]) for m in VALID_METHODS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Aligned candidate score lengths must match across methods, got {lengths}")
    n_candidates = next(iter(lengths.values()))
    if n_candidates < 2:
        raise ValueError(f"Need at least 2 candidates to compute Kendall tau, got {n_candidates}")

    tau_matrix = np.eye(3, dtype=np.float64)
    idx_map = {m: i for i, m in enumerate(VALID_METHODS)}
    pairwise_tau: dict[str, float] = {}
    pairwise_disagreement: dict[str, float] = {}
    has_undefined = False

    for a, b in METHOD_PAIRS:
        sa = np.asarray(scores_by_method[a], dtype=np.float64)
        sb = np.asarray(scores_by_method[b], dtype=np.float64)
        tau_val, p_val = kendalltau(sa, sb, variant="b", nan_policy="omit")
        if np.isnan(tau_val):
            has_undefined = True
            pairwise_tau[f"{a}_{b}"] = float("nan")
            pairwise_disagreement[f"{a}_{b}"] = float("nan")
            tau_matrix[idx_map[a], idx_map[b]] = np.nan
            tau_matrix[idx_map[b], idx_map[a]] = np.nan
        else:
            t = float(np.clip(tau_val, -1.0, 1.0))
            pairwise_tau[f"{a}_{b}"] = t
            pairwise_disagreement[f"{a}_{b}"] = 1.0 - t
            tau_matrix[idx_map[a], idx_map[b]] = t
            tau_matrix[idx_map[b], idx_map[a]] = t

    if has_undefined:
        gsds = float("nan")
    else:
        gsds = float(np.mean([pairwise_disagreement[f"{a}_{b}"] for a, b in METHOD_PAIRS]))

    return {
        "n_candidates": int(n_candidates),
        "gsds": gsds,
        "pairwise_tau": pairwise_tau,
        "pairwise_disagreement": pairwise_disagreement,
        "tau_matrix": tau_matrix.tolist(),
        "constant_ranking_flag": bool(has_undefined),
    }


def compute_gsds_for_galaxy(
    engine: SimilarityEngine,
    query: int | str,
    mode: str = "union_top_k",
    top_k: int = 25,
    pool_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare Colour, HOG, and CNN rankings for a single query galaxy.

    Args:
        engine: Initialised SimilarityEngine.
        query: galaxy_id (str) or row_index (int).
        mode: "union_top_k" or "shared_pool".
        top_k: K used to build union candidate set (and neighbour overlap stats).
        pool_indices: Candidate indices required when mode == "shared_pool".
    """
    q_pos = engine.resolve_index(query)

    if mode == "union_top_k":
        all_matches = engine.query_all_methods(q_pos, top_k=top_k)
        union_set: set[int] = set()
        method_sets: dict[str, set[int]] = {}
        for m in VALID_METHODS:
            ids_m = {item.row_index for item in all_matches[m]}
            ids_m.discard(q_pos)
            method_sets[m] = ids_m
            union_set.update(ids_m)
        cand_indices = np.array(sorted(union_set), dtype=np.int64)
        overlap_info = {
            "common_ch": len(method_sets["colour"] & method_sets["hog"]),
            "common_cc": len(method_sets["colour"] & method_sets["cnn"]),
            "common_hc": len(method_sets["hog"] & method_sets["cnn"]),
            "common_all3": len(method_sets["colour"] & method_sets["hog"] & method_sets["cnn"]),
            "unique_colour": len(method_sets["colour"] - method_sets["hog"] - method_sets["cnn"]),
            "unique_hog": len(method_sets["hog"] - method_sets["colour"] - method_sets["cnn"]),
            "unique_cnn": len(method_sets["cnn"] - method_sets["colour"] - method_sets["hog"]),
        }
    elif mode == "shared_pool":
        if pool_indices is None:
            raise ValueError("pool_indices must be provided when mode='shared_pool'")
        cand_indices = np.asarray(pool_indices, dtype=np.int64)
        cand_indices = cand_indices[cand_indices != q_pos]
        overlap_info = {}
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'union_top_k' or 'shared_pool'.")

    # Strict invariant: query galaxy itself must never be in candidate set
    assert q_pos not in cand_indices, f"Query index {q_pos} leaked into candidate set!"

    scores_by_method = {
        m: engine.compute_similarity_scores(q_pos, method=m, candidate_indices=cand_indices)
        for m in VALID_METHODS
    }
    gsds_res = compute_gsds_from_scores(scores_by_method)
    gsds_res["query_row_index"] = int(q_pos)
    gsds_res["query_galaxy_id"] = str(engine.metadata.iloc[q_pos]["galaxy_id"])
    gsds_res["mode"] = mode
    gsds_res["overlap"] = overlap_info
    gsds_res["candidate_indices"] = cand_indices.tolist()
    return gsds_res


def run_synthetic_gsds_tests() -> dict[str, Any]:
    """Validate GSDS mathematics on artificial rankings with known ground truth."""
    n = 30
    asc = np.linspace(0.0, 1.0, n)
    desc = asc[::-1]

    # 1. Identical rankings -> GSDS == 0.0
    r_same = compute_gsds_from_scores({"colour": asc, "hog": asc, "cnn": asc})
    assert abs(r_same["gsds"] - 0.0) < 1e-12, f"Expected 0.0, got {r_same['gsds']}"

    # 2. Max 3-way conflict (2 identical, 1 reversed) -> GSDS == 4/3
    r_rev = compute_gsds_from_scores({"colour": asc, "hog": asc, "cnn": desc})
    assert abs(r_rev["gsds"] - (4.0 / 3.0)) < 1e-12, f"Expected 4/3, got {r_rev['gsds']}"
    assert abs(r_rev["pairwise_tau"]["colour_cnn"] - (-1.0)) < 1e-12
    assert r_rev["gsds"] > r_same["gsds"]

    # 3. Independent random permutations -> mean GSDS ~ 1.0 and within [0, 4/3]
    rng = np.random.default_rng(123)
    rand_scores: list[float] = []
    for _ in range(100):
        res = compute_gsds_from_scores(
            {
                "colour": rng.permutation(n).astype(float),
                "hog": rng.permutation(n).astype(float),
                "cnn": rng.permutation(n).astype(float),
            }
        )
        assert 0.0 <= res["gsds"] <= (4.0 / 3.0) + 1e-9
        rand_scores.append(res["gsds"])
    rand_mean = float(np.mean(rand_scores))
    assert 0.85 <= rand_mean <= 1.15, f"Unexpected random mean GSDS={rand_mean:.4f}"

    # 4. Ties: partial ties handled cleanly by Kendall tau-b
    tied_a = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    tied_b = np.array([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0])
    r_tie = compute_gsds_from_scores({"colour": tied_a, "hog": tied_a, "cnn": tied_b})
    assert 0.0 <= r_tie["gsds"] <= 2.0 and not r_tie["constant_ranking_flag"]

    # 5. Constant vector -> NaN + explicit flag (never silently coerced to 0)
    const_v = np.ones(10)
    r_const = compute_gsds_from_scores({"colour": const_v, "hog": np.arange(10.0), "cnn": np.arange(10.0)})
    assert np.isnan(r_const["gsds"]) and r_const["constant_ranking_flag"]

    return {
        "all_passed": True,
        "identical_gsds": round(r_same["gsds"], 12),
        "two_same_one_reversed_gsds": round(r_rev["gsds"], 6),
        "random_perm_mean_gsds_100": round(rand_mean, 4),
        "partial_tie_gsds": round(r_tie["gsds"], 4),
        "constant_vector_flagged": bool(r_const["constant_ranking_flag"]),
    }


def build_disagreement_atlas(
    engine: SimilarityEngine,
    n_queries: int = 1500,
    top_k: int = 25,
    pool_size: int = 500,
    seed: int = CONFIG.random_seed,
    config: ProjectConfig = CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute GSDS across a reproducible sample of galaxies in both modes."""
    rng = np.random.default_rng(seed)
    n_q = min(n_queries, engine.n_items)
    query_indices = np.sort(rng.choice(engine.n_items, size=n_q, replace=False))
    pool_indices = np.sort(rng.choice(engine.n_items, size=min(pool_size, engine.n_items), replace=False))

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    pbar = tqdm(query_indices, desc="Computing GSDA atlas", unit="galaxy")
    for q in pbar:
        q_int = int(q)
        r_union = compute_gsds_for_galaxy(engine, q_int, mode="union_top_k", top_k=top_k)
        r_pool = compute_gsds_for_galaxy(engine, q_int, mode="shared_pool", pool_indices=pool_indices)
        meta_row = engine.metadata.iloc[q_int]

        n_g = float(meta_row["sersic_n_g"])
        n_i = float(meta_row["sersic_n_i"])
        flag_g = int(meta_row["flag_sersic_g"])
        flag_i = int(meta_row["flag_sersic_i"])
        clean_sersic = (flag_g == 0) and (flag_i == 0) and (n_g > 0) and (n_i > 0) and np.isfinite(n_g) and np.isfinite(n_i)
        delta_n = (n_i - n_g) if clean_sersic else np.nan
        abs_delta_n = abs(delta_n) if clean_sersic else np.nan

        ov = r_union["overlap"]
        rows.append(
            {
                "row_index": int(meta_row["row_index"]),
                "galaxy_id": str(meta_row["galaxy_id"]),
                "simulation": str(meta_row["simulation"]),
                "snapshot": int(meta_row["snapshot"]),
                "subhalo_id": int(meta_row["subhalo_id"]),
                "sersic_n_g": n_g,
                "sersic_n_i": n_i,
                "sn_per_pixel_g": float(meta_row["sn_per_pixel_g"]),
                "sn_per_pixel_i": float(meta_row["sn_per_pixel_i"]),
                "flag_sersic_g": flag_g,
                "flag_sersic_i": flag_i,
                "clean_sersic": bool(clean_sersic),
                "delta_n": delta_n,
                "abs_delta_n": abs_delta_n,
                "gsds_union": r_union["gsds"],
                "union_size": r_union["n_candidates"],
                "tau_ch_union": r_union["pairwise_tau"]["colour_hog"],
                "tau_cc_union": r_union["pairwise_tau"]["colour_cnn"],
                "tau_hc_union": r_union["pairwise_tau"]["hog_cnn"],
                "common_ch": ov["common_ch"],
                "common_cc": ov["common_cc"],
                "common_hc": ov["common_hc"],
                "common_all3": ov["common_all3"],
                "gsds_pool": r_pool["gsds"],
                "pool_size": r_pool["n_candidates"],
                "tau_ch_pool": r_pool["pairwise_tau"]["colour_hog"],
                "tau_cc_pool": r_pool["pairwise_tau"]["colour_cnn"],
                "tau_hc_pool": r_pool["pairwise_tau"]["hog_cnn"],
            }
        )

    elapsed_s = time.perf_counter() - t0
    atlas_df = pd.DataFrame(rows)

    # Save GSDS table
    csv_path = config.paths.data_metadata_dir / GSDS_SCORES_FILENAME
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    atlas_df.to_csv(csv_path, index=False, encoding="utf-8")

    # Initial correlation: GSDS vs |n_i - n_g| (clean unflagged fits only, no -99 sentinels!)
    clean_df = atlas_df[atlas_df["clean_sersic"]].dropna(subset=["abs_delta_n", "gsds_union", "gsds_pool"])
    rho_u, p_u = spearmanr(clean_df["gsds_union"], clean_df["abs_delta_n"])
    pr_u, pp_u = pearsonr(clean_df["gsds_union"], clean_df["abs_delta_n"])
    rho_p, p_p = spearmanr(clean_df["gsds_pool"], clean_df["abs_delta_n"])
    pr_p, pp_p = pearsonr(clean_df["gsds_pool"], clean_df["abs_delta_n"])
    rho_modes, p_modes = spearmanr(atlas_df["gsds_union"], atlas_df["gsds_pool"])

    # Mean 3x3 Kendall tau matrices
    mean_tau_union = [
        [1.0, float(atlas_df["tau_ch_union"].mean()), float(atlas_df["tau_cc_union"].mean())],
        [float(atlas_df["tau_ch_union"].mean()), 1.0, float(atlas_df["tau_hc_union"].mean())],
        [float(atlas_df["tau_cc_union"].mean()), float(atlas_df["tau_hc_union"].mean()), 1.0],
    ]
    mean_tau_pool = [
        [1.0, float(atlas_df["tau_ch_pool"].mean()), float(atlas_df["tau_cc_pool"].mean())],
        [float(atlas_df["tau_ch_pool"].mean()), 1.0, float(atlas_df["tau_hc_pool"].mean())],
        [float(atlas_df["tau_cc_pool"].mean()), float(atlas_df["tau_hc_pool"].mean()), 1.0],
    ]

    summary = {
        "n_galaxies_scored": int(len(atlas_df)),
        "top_k_union": int(top_k),
        "shared_pool_size": int(pool_size),
        "seed": int(seed),
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_process_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 2),
        "gsds_scores_csv": csv_path.relative_to(config.paths.root).as_posix(),
        "union_stats": {
            "mean": round(float(atlas_df["gsds_union"].mean()), 4),
            "std": round(float(atlas_df["gsds_union"].std()), 4),
            "min": round(float(atlas_df["gsds_union"].min()), 4),
            "median": round(float(atlas_df["gsds_union"].median()), 4),
            "max": round(float(atlas_df["gsds_union"].max()), 4),
            "mean_tau_matrix": [[round(v, 4) for v in row] for row in mean_tau_union],
            "mean_tau_pairs": {
                "colour_hog": round(float(atlas_df["tau_ch_union"].mean()), 4),
                "colour_cnn": round(float(atlas_df["tau_cc_union"].mean()), 4),
                "hog_cnn": round(float(atlas_df["tau_hc_union"].mean()), 4),
            },
        },
        "pool_stats": {
            "mean": round(float(atlas_df["gsds_pool"].mean()), 4),
            "std": round(float(atlas_df["gsds_pool"].std()), 4),
            "min": round(float(atlas_df["gsds_pool"].min()), 4),
            "median": round(float(atlas_df["gsds_pool"].median()), 4),
            "max": round(float(atlas_df["gsds_pool"].max()), 4),
            "mean_tau_matrix": [[round(v, 4) for v in row] for row in mean_tau_pool],
            "mean_tau_pairs": {
                "colour_hog": round(float(atlas_df["tau_ch_pool"].mean()), 4),
                "colour_cnn": round(float(atlas_df["tau_cc_pool"].mean()), 4),
                "hog_cnn": round(float(atlas_df["tau_hc_pool"].mean()), 4),
            },
        },
        "mode_agreement_spearman": {
            "rho": round(float(rho_modes), 4),
            "p_value": float(f"{p_modes:.3e}"),
        },
        "sersic_diff_correlation_clean": {
            "n_clean_galaxies": int(len(clean_df)),
            "union_spearman_rho": round(float(rho_u), 4),
            "union_spearman_p": float(f"{p_u:.3e}"),
            "union_pearson_r": round(float(pr_u), 4),
            "union_pearson_p": float(f"{pp_u:.3e}"),
            "pool_spearman_rho": round(float(rho_p), 4),
            "pool_spearman_p": float(f"{p_p:.3e}"),
            "pool_pearson_r": round(float(pr_p), 4),
            "pool_pearson_p": float(f"{pp_p:.3e}"),
        },
        "highest_gsds_pool": atlas_df.nlargest(5, "gsds_pool")[
            ["row_index", "galaxy_id", "gsds_pool", "gsds_union", "sersic_n_g", "sersic_n_i", "abs_delta_n", "clean_sersic"]
        ].to_dict(orient="records"),
        "lowest_gsds_pool": atlas_df.nsmallest(5, "gsds_pool")[
            ["row_index", "galaxy_id", "gsds_pool", "gsds_union", "sersic_n_g", "sersic_n_i", "abs_delta_n", "clean_sersic"]
        ].to_dict(orient="records"),
    }
    return atlas_df, summary


def generate_gsda_plots(
    engine: SimilarityEngine,
    store: GalaxyImageStore,
    atlas_df: pd.DataFrame,
    summary: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> dict[str, str]:
    """Generate the three core Module 7 GSDA visualisations."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # 1. GSDS distributions + pairwise tau-b + mean 3×3 agreement matrices
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), facecolor=DARK_BG)
    fig.suptitle(
        f"Galaxy Similarity Disagreement Atlas (GSDA) — n={len(atlas_df):,} Galaxies",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.99,
    )
    axes[0].hist(atlas_df["gsds_union"], bins=45, color=ACCENT_ROSE, alpha=0.68,
                 label=f"Union Top-{summary['top_k_union']} (μ={summary['union_stats']['mean']:.3f})")
    axes[0].hist(atlas_df["gsds_pool"], bins=45, color=ACCENT_BLUE, alpha=0.68,
                 label=f"Shared Pool {summary['shared_pool_size']} (μ={summary['pool_stats']['mean']:.3f})")
    axes[0].axvline(1.0, color=TEXT_COLOR, linestyle="--", linewidth=1.1, label="Uncorrelated (1.0)")
    axes[0].axvline(4.0 / 3.0, color=ACCENT_AMBER, linestyle=":", linewidth=1.2, label="Max 3-way (1.33)")
    axes[0].set_title("GSDS Distribution Across Modes")
    axes[0].set_xlabel("GSDS = (1/3) Σ (1 − τ_ab)")
    axes[0].set_ylabel("Galaxy Count")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=7.6)
    _apply_dark_style(axes[0])

    # Pairwise tau distributions (shared pool — unbiased global view)
    for col, lbl, hex_c in [
        ("tau_ch_pool", f"Colour–HOG (μ={summary['pool_stats']['mean_tau_pairs']['colour_hog']:.3f})", ACCENT_BLUE),
        ("tau_cc_pool", f"Colour–CNN (μ={summary['pool_stats']['mean_tau_pairs']['colour_cnn']:.3f})", ACCENT_VIOLET),
        ("tau_hc_pool", f"HOG–CNN (μ={summary['pool_stats']['mean_tau_pairs']['hog_cnn']:.3f})", ACCENT_EMERALD),
    ]:
        axes[1].hist(atlas_df[col], bins=45, histtype="step", linewidth=1.7, color=hex_c, label=lbl)
    axes[1].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.0)
    axes[1].set_title(f"Pairwise Kendall τ_b (Shared Pool n={summary['shared_pool_size']})")
    axes[1].set_xlabel("Kendall τ_b (−1 opposite, 0 independent, +1 identical)")
    axes[1].set_ylabel("Galaxy Count")
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=7.8)
    _apply_dark_style(axes[1])

    # Mean 3x3 tau matrix (shared pool)
    mat = np.asarray(summary["pool_stats"]["mean_tau_matrix"], dtype=np.float64)
    im_hm = axes[2].imshow(mat, cmap="magma", vmin=-0.1, vmax=1.0)
    labels = ["Colour", "HOG", "CNN"]
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(labels, color=MUTED_TEXT, fontsize=9.5)
    axes[2].set_yticks(range(3))
    axes[2].set_yticklabels(labels, color=MUTED_TEXT, fontsize=9.5)
    axes[2].set_title("Mean 3×3 Ranking Agreement Matrix (τ_b)", color=TEXT_COLOR)
    for r in range(3):
        for c in range(3):
            axes[2].text(c, r, f"{mat[r, c]:.3f}", ha="center", va="center",
                         color="black" if mat[r, c] > 0.65 else TEXT_COLOR, fontsize=10, fontweight="bold")
    cb = fig.colorbar(im_hm, ax=axes[2], fraction=0.046)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    for sp in axes[2].spines.values():
        sp.set_color("#243252")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = fig_dir / "mod07_gsds_distributions_and_tau_matrix.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["gsds_distributions_and_tau_matrix"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Highest-GSDS vs Lowest-GSDS galaxy neighbour comparison (top 2 highest + top 2 lowest)
    hi_rows = atlas_df.nlargest(2, "gsds_pool").to_dict(orient="records")
    lo_rows = atlas_df.nsmallest(2, "gsds_pool").to_dict(orient="records")
    showcase = [("HIGH GSDS", r) for r in hi_rows] + [("LOW GSDS", r) for r in lo_rows]

    top_k_vis = 3
    fig, axes = plt.subplots(len(showcase), 1 + 3 * top_k_vis, figsize=(17.2, 8.8), facecolor=DARK_BG)
    fig.suptitle(
        "High-Disagreement vs. Low-Disagreement Galaxies — Query | Colour Top-3 | HOG Top-3 | CNN Top-3",
        color=TEXT_COLOR, fontsize=13.8, fontweight="bold", y=0.985,
    )
    for r_idx, (tag, rec) in enumerate(showcase):
        q_idx = int(rec["row_index"])
        q_im = store.get_image(row_index=q_idx)
        tag_col = ACCENT_ROSE if "HIGH" in tag else ACCENT_EMERALD

        ax_q = axes[r_idx, 0]
        ax_q.imshow(q_im)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for sp in ax_q.spines.values():
            sp.set_color(tag_col)
            sp.set_linewidth(2.0)
        ax_q.set_ylabel(tag, color=tag_col, fontsize=8.8, fontweight="bold", labelpad=4)
        ax_q.set_title(
            f"#{q_idx} GSDS={rec['gsds_pool']:.3f}\nn_g={rec['sersic_n_g']:.2f} | n_i={rec['sersic_n_i']:.2f}",
            color=TEXT_COLOR, fontsize=7.0, pad=2,
        )

        all_m = engine.query_all_methods(q_idx, top_k=top_k_vis)
        col_ptr = 1
        border_cols = {"colour": ACCENT_BLUE, "hog": ACCENT_EMERALD, "cnn": ACCENT_VIOLET}
        for m in VALID_METHODS:
            for rank_i, match in enumerate(all_m[m], start=1):
                ax = axes[r_idx, col_ptr]
                ax.imshow(store.get_image(row_index=match.row_index))
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(border_cols[m])
                    sp.set_linewidth(1.1)
                prefix = f"{m.upper()} #{rank_i}" if r_idx == 0 else f"#{rank_i}"
                ax.set_title(f"{prefix} ({match.similarity:.2f})", color=TEXT_COLOR, fontsize=6.7, pad=2)
                col_ptr += 1

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p2 = fig_dir / "mod07_high_vs_low_disagreement_galaxies.png"
    fig.savefig(p2, dpi=145, facecolor=DARK_BG)
    plt.close(fig)
    saved["high_vs_low_disagreement_galaxies"] = p2.relative_to(config.paths.root).as_posix()

    # 3. GSDS vs |n_i - n_g| (clean unflagged fits only)
    clean_df = atlas_df[atlas_df["clean_sersic"]].dropna(subset=["abs_delta_n", "gsds_pool", "gsds_union"])
    corr_info = summary["sersic_diff_correlation_clean"]
    hi_dn = float(np.percentile(clean_df["abs_delta_n"], 98))

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9), facecolor=DARK_BG)
    fig.suptitle(
        f"GSDS vs. Sérsic Band Difference |n_i − n_g| (Clean Unflagged Fits, n={len(clean_df):,})",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    for ax, col_name, title_tag, rho_val, p_val, hex_c in [
        (
            axes[0], "gsds_pool", f"Shared Pool (n={summary['shared_pool_size']})",
            corr_info["pool_spearman_rho"], corr_info["pool_spearman_p"], ACCENT_BLUE,
        ),
        (
            axes[1], "gsds_union", f"Union Top-{summary['top_k_union']}",
            corr_info["union_spearman_rho"], corr_info["union_spearman_p"], ACCENT_VIOLET,
        ),
    ]:
        sub = clean_df[clean_df["abs_delta_n"] <= hi_dn]
        ax.scatter(sub["abs_delta_n"], sub[col_name], s=8, alpha=0.35, color=hex_c, edgecolors="none")
        # Binned median curve (deciles)
        try:
            bins = pd.qcut(sub["abs_delta_n"], q=8, duplicates="drop")
            grp = sub.groupby(bins, observed=False).agg(
                x_med=("abs_delta_n", "median"),
                y_med=(col_name, "median"),
                y_q25=(col_name, lambda s: np.percentile(s, 25)),
                y_q75=(col_name, lambda s: np.percentile(s, 75)),
            )
            ax.plot(grp["x_med"], grp["y_med"], color=ACCENT_AMBER, marker="o", linewidth=2.0, markersize=4.5, label="Binned Median (IQR)")
            ax.fill_between(grp["x_med"], grp["y_q25"], grp["y_q75"], color=ACCENT_AMBER, alpha=0.18)
        except Exception:
            pass
        ax.set_title(f"{title_tag} | Spearman ρ={rho_val:.4f} (p={p_val:.2e})")
        ax.set_xlabel("|n_i − n_g| (displayed ≤ 98th pct)")
        ax.set_ylabel("GSDS")
        ax.legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
        _apply_dark_style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod07_gsds_vs_sersic_diff.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["gsds_vs_sersic_diff"] = p3.relative_to(config.paths.root).as_posix()

    return saved


def write_gsda_outputs(
    synth_tests: dict[str, Any],
    summary: dict[str, Any],
    plot_paths: dict[str, str],
    config: ProjectConfig = CONFIG,
) -> tuple[Path, Path]:
    """Save Module 7 summary JSON and Markdown report."""
    full_summary = {
        "module": "Module 7 - Galaxy Similarity Disagreement Atlas (GSDA)",
        "synthetic_tests": synth_tests,
        "atlas": summary,
        "plots": plot_paths,
    }
    json_path = config.paths.experiment_results_dir / "mod07_gsda_summary.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    us = summary["union_stats"]
    ps = summary["pool_stats"]
    sc = summary["sersic_diff_correlation_clean"]

    lines = [
        "# Module 7 — Galaxy Similarity Disagreement Atlas (GSDA) Report",
        "",
        "> **Contribution framing:** GSDA and GSDS are analytical tools proposed and evaluated within this project. They measure representational disagreement between Colour, HOG, and ResNet18 similarity rankings—high disagreement does **not** automatically imply physical abnormality.",
        "",
        "## Mathematical Definition",
        "",
        "$$\\mathrm{GSDS}(i) = \\frac{1}{3} \\sum_{(a,b)} \\bigl(1 - \\tau_{ab}(i)\\bigr)$$",
        "",
        "- **Pairs:** `(colour, hog)`, `(colour, cnn)`, `(hog, cnn)`",
        "- **Rank correlation:** Kendall's $\\tau_b$ (`scipy.stats.kendalltau(..., variant=\"b\")`), adjusting for ties",
        "- **Shared candidate set:** Query galaxy $i$ is strictly excluded; all three methods score the **exact same candidate list**",
        "- **Theoretical bounds:** Pairwise `1 - τ` ∈ `[0, 2]`; exact 3-way strict-ranking `GSDS` ∈ `[0, 4/3]` (`≈ 1.3333`) due to positive semi-definiteness of the Kendall correlation matrix (`τ_ch + τ_cc + τ_hc ≥ −1`).",
        "",
        "## Synthetic Metric Validation Tests",
        "",
        f"- **All passed:** `{synth_tests['all_passed']}`",
        f"- **Identical rankings:** `GSDS = {synth_tests['identical_gsds']}` (expected `0.0`)",
        f"- **Two identical, one reversed:** `GSDS = {synth_tests['two_same_one_reversed_gsds']}` (expected `4/3 ≈ 1.3333`)",
        f"- **100 random permutations:** mean `GSDS = {synth_tests['random_perm_mean_gsds_100']}` (expected `≈ 1.0`)",
        f"- **Partial ties test:** `GSDS = {synth_tests['partial_tie_gsds']}` (valid, finite)",
        f"- **Constant score vector flagged (NaN, not coerced to 0):** `{synth_tests['constant_vector_flagged']}`",
        "",
        f"## Empirical Atlas Summary (n={summary['n_galaxies_scored']:,} Galaxies)",
        "",
        "| Mode | Mean GSDS | Std | Min | Median | Max | Mean τ(C,H) | Mean τ(C,CNN) | Mean τ(H,CNN) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Union Top-{summary['top_k_union']} (local) | {us['mean']:.4f} | {us['std']:.4f} | {us['min']:.4f} | {us['median']:.4f} | {us['max']:.4f} | {us['mean_tau_pairs']['colour_hog']:.4f} | {us['mean_tau_pairs']['colour_cnn']:.4f} | {us['mean_tau_pairs']['hog_cnn']:.4f} |",
        f"| Shared Pool n={summary['shared_pool_size']} (global) | {ps['mean']:.4f} | {ps['std']:.4f} | {ps['min']:.4f} | {ps['median']:.4f} | {ps['max']:.4f} | {ps['mean_tau_pairs']['colour_hog']:.4f} | {ps['mean_tau_pairs']['colour_cnn']:.4f} | {ps['mean_tau_pairs']['hog_cnn']:.4f} |",
        "",
        f"- **Agreement between Union and Shared-Pool GSDS (Spearman):** `ρ = {summary['mode_agreement_spearman']['rho']:.4f}` (`p = {summary['mode_agreement_spearman']['p_value']:.2e}`)",
        f"- **Runtime / Peak RAM:** `{summary['elapsed_seconds']:.1f}s` / `{summary['peak_process_rss_mb']:.2f} MB`",
        "",
        f"## Relationship with Sérsic Band Difference |n_i − n_g| (Clean Unflagged Fits, n={sc['n_clean_galaxies']:,})",
        "",
        "> Sentinel `-99.0` values and non-zero `flag_sersic_g` / `flag_sersic_i` rows were excluded from this correlation check (still preserved in `gsds_scores.csv`).",
        "",
        "| GSDS Mode | Spearman ρ | p-value | Pearson r | p-value |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Shared Pool (`n={summary['shared_pool_size']}`) | {sc['pool_spearman_rho']:.4f} | {sc['pool_spearman_p']:.2e} | {sc['pool_pearson_r']:.4f} | {sc['pool_pearson_p']:.2e} |",
        f"| Union Top-{summary['top_k_union']} | {sc['union_spearman_rho']:.4f} | {sc['union_spearman_p']:.2e} | {sc['union_pearson_r']:.4f} | {sc['union_pearson_p']:.2e} |",
        "",
        "## Generated Visualisations",
        "",
    ]
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_07_gsda_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and evaluate Module 7 GSDA Atlas.")
    parser.add_argument("--n-queries", type=int, default=1500)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--pool-size", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 7: Galaxy Similarity Disagreement Atlas (GSDA) ===")
    synth_tests = run_synthetic_gsds_tests()
    print(f"Synthetic GSDS math tests PASSED: {synth_tests}")

    engine = SimilarityEngine(config=CONFIG)
    atlas_df, summary = build_disagreement_atlas(
        engine=engine,
        n_queries=args.n_queries,
        top_k=args.top_k,
        pool_size=args.pool_size,
        config=CONFIG,
    )
    store = GalaxyImageStore(metadata_df=engine.metadata, cache_size=256, config=CONFIG)
    plot_paths = generate_gsda_plots(engine, store, atlas_df, summary, config=CONFIG)
    json_path, report_path = write_gsda_outputs(synth_tests, summary, plot_paths, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 7 COMPLETE")
    print("=" * 70)
    print(f"Galaxies scored:   {summary['n_galaxies_scored']:,}")
    print(f"Union GSDS:        mean={summary['union_stats']['mean']:.4f} ± {summary['union_stats']['std']:.4f}")
    print(f"Pool GSDS:         mean={summary['pool_stats']['mean']:.4f} ± {summary['pool_stats']['std']:.4f}")
    print(f"Pool τ_b pairs:    {summary['pool_stats']['mean_tau_pairs']}")
    print(f"GSDS vs |Δn|:      {summary['sersic_diff_correlation_clean']}")
    print(f"GSDS CSV:          {summary['gsds_scores_csv']}")
    print(f"Summary JSON:      {json_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
