"""Astrophysical Sérsic profile & statistical relationship analysis (Module 10).

Investigates ONLY verified variables present in HITS-AIN/IllustrisTNG_SKIRT_SDSS:
    - sersic_n_g, sersic_n_i
    - sn_per_pixel_g, sn_per_pixel_i
    - flag_g, flag_i, flag_sersic_g, flag_sersic_i
    - simulation, snapshot, subhalo_id

Does NOT invent redshift, stellar mass, stellar age, or star-formation rate.

Sérsic Surface Brightness Profile
---------------------------------
    I(r) = I_e * exp( -b_n * [ (r / R_e)^(1/n) - 1 ] )

where b_n is solved numerically from the exact incomplete-gamma condition
`gammainc(2n, b_n) = 0.5` via `scipy.special.gammaincinv(2 * n, 0.5)`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaincinv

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
from src.metadata_manager import load_metadata_csv
from src.similarity_engine import METHOD_LABELS, VALID_METHODS, SimilarityEngine
from src.statistical_analysis import (
    benjamini_hochberg_fdr,
    compare_multiple_groups,
    compare_two_groups,
    correlation_with_ci,
)

logger = logging.getLogger("cosmicvision.physics_analysis")


def sersic_b_n(n: float | np.ndarray) -> float | np.ndarray:
    """Exact Sérsic normalisation constant b_n satisfying P(2n, b_n) = 0.5."""
    return gammaincinv(2.0 * np.asarray(n, dtype=np.float64), 0.5)


def sersic_intensity(
    r_over_re: np.ndarray,
    n: float,
    i_e: float = 1.0,
) -> np.ndarray:
    """Evaluate I(r) = I_e * exp(-b_n * [(r/R_e)^(1/n) - 1])."""
    x = np.maximum(np.asarray(r_over_re, dtype=np.float64), 0.0)
    bn = float(sersic_b_n(n))
    return i_e * np.exp(-bn * (np.power(x, 1.0 / n) - 1.0))


def get_clean_sersic_mask(df: pd.DataFrame) -> pd.Series:
    """Identify records with unflagged, positive, finite g- and i-band Sérsic fits.

    Excludes the -99.0 astrophysics sentinel code and non-zero fitting flags
    without deleting any rows from the underlying dataset.
    """
    return (
        (df["flag_sersic_g"] == 0)
        & (df["flag_sersic_i"] == 0)
        & np.isfinite(df["sersic_n_g"])
        & np.isfinite(df["sersic_n_i"])
        & (df["sersic_n_g"] > 0.0)
        & (df["sersic_n_i"] > 0.0)
    )


def analyze_visual_vs_structural_similarity(
    engine: SimilarityEngine,
    clean_df: pd.DataFrame,
    n_pairs: int = 8000,
    seed: int = CONFIG.random_seed,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare pairwise visual cosine similarity against structural Sérsic distance."""
    rng = np.random.default_rng(seed)
    pool = clean_df["row_index"].to_numpy(dtype=np.int64)
    idx_a = rng.choice(pool, size=n_pairs, replace=True)
    idx_b = rng.choice(pool, size=n_pairs, replace=True)
    diff_mask = idx_a != idx_b
    idx_a, idx_b = idx_a[diff_mask], idx_b[diff_mask]

    ni = engine.metadata["sersic_n_i"].to_numpy(dtype=np.float64)
    ng = engine.metadata["sersic_n_g"].to_numpy(dtype=np.float64)
    # Log-scale structural distance prevents extreme n>20 tails from dominating
    abs_dlog_ni = np.abs(np.log10(np.maximum(ni[idx_a], 1e-3)) - np.log10(np.maximum(ni[idx_b], 1e-3)))
    abs_dlog_ng = np.abs(np.log10(np.maximum(ng[idx_a], 1e-3)) - np.log10(np.maximum(ng[idx_b], 1e-3)))
    abs_dn_i = np.abs(ni[idx_a] - ni[idx_b])

    pair_df = pd.DataFrame(
        {
            "idx_a": idx_a,
            "idx_b": idx_b,
            "abs_dlog_ni": abs_dlog_ni,
            "abs_dlog_ng": abs_dlog_ng,
            "abs_dn_i": abs_dn_i,
        }
    )

    corrs: dict[str, Any] = {}
    for m in VALID_METHODS:
        mat = engine.features[m]
        va = np.asarray(mat[idx_a], dtype=np.float32)
        vb = np.asarray(mat[idx_b], dtype=np.float32)
        cos_sim = np.clip((va * vb).sum(axis=1), -1.0, 1.0)
        pair_df[f"sim_{m}"] = cos_sim
        corrs[m] = {
            "vs_abs_dlog_ni_spearman": correlation_with_ci(cos_sim, abs_dlog_ni, "spearman", seed=seed),
            "vs_abs_dlog_ng_spearman": correlation_with_ci(cos_sim, abs_dlog_ng, "spearman", seed=seed + 1),
            "vs_abs_dn_i_spearman": correlation_with_ci(cos_sim, abs_dn_i, "spearman", seed=seed + 2),
        }

    return corrs, pair_df


def run_physics_analysis(
    config: ProjectConfig = CONFIG,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Execute all Module 10 physics and statistical analyses and generate 4 plots."""
    meta = load_metadata_csv(config=config)
    n_total = len(meta)
    clean_mask = get_clean_sersic_mask(meta)
    clean_df = meta.loc[clean_mask].copy()
    clean_df["delta_n"] = clean_df["sersic_n_i"] - clean_df["sersic_n_g"]
    clean_df["abs_delta_n"] = clean_df["delta_n"].abs()
    clean_df["log10_n_i"] = np.log10(np.maximum(clean_df["sersic_n_i"], 1e-3))
    clean_df["log10_n_g"] = np.log10(np.maximum(clean_df["sersic_n_g"], 1e-3))
    clean_df["sn_valid"] = (clean_df["sn_per_pixel_g"] > 0) & (clean_df["sn_per_pixel_i"] > 0)

    # 1. Exact theoretical b_n constants
    canonical_n = [0.5, 1.0, 2.0, 4.0]
    b_n_table = {str(n): round(float(sersic_b_n(n)), 6) for n in canonical_n}

    # 2. g-band vs i-band & Δn statistics
    corr_ng_ni_sp = correlation_with_ci(clean_df["sersic_n_g"], clean_df["sersic_n_i"], "spearman")
    corr_ng_ni_pr = correlation_with_ci(
        clean_df["log10_n_g"], clean_df["log10_n_i"], "pearson"
    )
    dn = clean_df["delta_n"].to_numpy()
    pair_gi_test = compare_two_groups(
        clean_df["sersic_n_i"].to_numpy(),
        clean_df["sersic_n_g"].to_numpy(),
        name_a="sersic_n_i",
        name_b="sersic_n_g",
    )

    # 3. Simulation comparisons (Illustris-1 vs TNG100-1 vs TNG50-1)
    sim_groups_ni = {
        sim: grp["sersic_n_i"].to_numpy()
        for sim, grp in clean_df.groupby("simulation")
    }
    sim_groups_dn = {
        sim: grp["abs_delta_n"].to_numpy()
        for sim, grp in clean_df.groupby("simulation")
    }
    sim_kw_ni = compare_multiple_groups(sim_groups_ni)
    sim_kw_dn = compare_multiple_groups(sim_groups_dn)

    # 4. Signal-to-noise vs |n_i - n_g| (clean S/N > 0)
    sn_df = clean_df[clean_df["sn_valid"]]
    corr_sni_dn = correlation_with_ci(sn_df["sn_per_pixel_i"], sn_df["abs_delta_n"], "spearman")
    corr_sng_dn = correlation_with_ci(sn_df["sn_per_pixel_g"], sn_df["abs_delta_n"], "spearman")

    # 5. Visual similarity vs structural similarity
    engine = SimilarityEngine(metadata_df=meta, config=config)
    vis_vs_struct, pair_df = analyze_visual_vs_structural_similarity(engine, clean_df, n_pairs=8000)

    # 6. GSDS vs physical variables (loads Module 7 gsds_scores.csv)
    gsds_csv = config.paths.data_metadata_dir / "gsds_scores.csv"
    gsds_physics: dict[str, Any] = {}
    gsds_clean = pd.DataFrame()
    if gsds_csv.is_file():
        gsds_df = pd.read_csv(gsds_csv)
        gsds_clean = gsds_df[gsds_df["clean_sersic"]].copy()
        gsds_clean["log10_n_i"] = np.log10(np.maximum(gsds_clean["sersic_n_i"], 1e-3))
        gsds_clean["log10_n_g"] = np.log10(np.maximum(gsds_clean["sersic_n_g"], 1e-3))
        gsds_clean["regime"] = np.where(
            gsds_clean["sersic_n_i"] < 1.5,
            "Disk-like (n_i < 1.5)",
            np.where(gsds_clean["sersic_n_i"] >= 2.5, "Bulge-like (n_i ≥ 2.5)", "Intermediate"),
        )

        # Correlations with GSDS (shared pool — unbiased global ranking)
        tests_list = {
            "gsds_pool_vs_abs_delta_n": correlation_with_ci(gsds_clean["gsds_pool"], gsds_clean["abs_delta_n"], "spearman"),
            "gsds_pool_vs_sersic_n_i": correlation_with_ci(gsds_clean["gsds_pool"], gsds_clean["sersic_n_i"], "spearman"),
            "gsds_pool_vs_sersic_n_g": correlation_with_ci(gsds_clean["gsds_pool"], gsds_clean["sersic_n_g"], "spearman"),
            "gsds_pool_vs_sn_i": correlation_with_ci(
                gsds_clean.loc[gsds_clean["sn_per_pixel_i"] > 0, "gsds_pool"],
                gsds_clean.loc[gsds_clean["sn_per_pixel_i"] > 0, "sn_per_pixel_i"],
                "spearman",
            ),
            "gsds_pool_vs_sn_g": correlation_with_ci(
                gsds_clean.loc[gsds_clean["sn_per_pixel_g"] > 0, "gsds_pool"],
                gsds_clean.loc[gsds_clean["sn_per_pixel_g"] > 0, "sn_per_pixel_g"],
                "spearman",
            ),
            "gsds_union_vs_abs_delta_n": correlation_with_ci(gsds_clean["gsds_union"], gsds_clean["abs_delta_n"], "spearman"),
            "gsds_union_vs_sersic_n_i": correlation_with_ci(gsds_clean["gsds_union"], gsds_clean["sersic_n_i"], "spearman"),
        }
        disk_vals = gsds_clean.loc[gsds_clean["sersic_n_i"] < 1.5, "gsds_pool"].to_numpy()
        bulge_vals = gsds_clean.loc[gsds_clean["sersic_n_i"] >= 2.5, "gsds_pool"].to_numpy()
        disk_vs_bulge = compare_two_groups(disk_vals, bulge_vals, name_a="Disk-like (n_i<1.5)", name_b="Bulge-like (n_i≥2.5)")
        sim_gsds_kw = compare_multiple_groups(
            {s: g["gsds_pool"].to_numpy() for s, g in gsds_clean.groupby("simulation")}
        )
        gsds_physics = {
            "n_clean": int(len(gsds_clean)),
            "correlations": tests_list,
            "disk_vs_bulge_gsds_pool": disk_vs_bulge,
            "simulation_gsds_pool_kw": sim_gsds_kw,
        }

    # 7. FDR correction across primary hypothesis tests
    raw_p_items: list[tuple[str, float]] = [
        ("n_g vs n_i (Spearman)", float(corr_ng_ni_sp["p_value"])),
        ("S/N_i vs |Δn|", float(corr_sni_dn["p_value"])),
        ("S/N_g vs |Δn|", float(corr_sng_dn["p_value"])),
        ("Simulation effect on n_i", float(sim_kw_ni["p_value"])),
        ("Colour sim vs |Δlog n_i|", float(vis_vs_struct["colour"]["vs_abs_dlog_ni_spearman"]["p_value"])),
        ("HOG sim vs |Δlog n_i|", float(vis_vs_struct["hog"]["vs_abs_dlog_ni_spearman"]["p_value"])),
        ("CNN sim vs |Δlog n_i|", float(vis_vs_struct["cnn"]["vs_abs_dlog_ni_spearman"]["p_value"])),
    ]
    if gsds_physics:
        raw_p_items.extend([
            ("GSDS(pool) vs |Δn|", float(gsds_physics["correlations"]["gsds_pool_vs_abs_delta_n"]["p_value"])),
            ("GSDS(pool) vs n_i", float(gsds_physics["correlations"]["gsds_pool_vs_sersic_n_i"]["p_value"])),
            ("GSDS(pool) vs S/N_i", float(gsds_physics["correlations"]["gsds_pool_vs_sn_i"]["p_value"])),
            ("GSDS(pool): Disk vs Bulge", float(gsds_physics["disk_vs_bulge_gsds_pool"]["mannwhitney_p"])),
        ])
    q_vals = benjamini_hochberg_fdr([p for _, p in raw_p_items])
    fdr_table = [
        {"test": label, "raw_p": float(f"{p:.3e}"), "fdr_q": q, "significant_0_05": bool(q < 0.05)}
        for (label, p), q in zip(raw_p_items, q_vals)
    ]

    # --- Generate 4 publication-grade scientific plots ---
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_paths: dict[str, str] = {}

    # Plot 1: Exact theoretical Sérsic profiles
    r = np.linspace(0.02, 5.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        "Theoretical Sérsic Surface Brightness Profiles: I(r) = I_e exp{−b_n [(r/R_e)^(1/n) − 1]}",
        color=TEXT_COLOR, fontsize=13.2, fontweight="bold", y=0.99,
    )
    prof_specs = [
        (0.5, "n = 0.5 (Gaussian)", ACCENT_BLUE),
        (1.0, "n = 1.0 (Exponential disk)", ACCENT_EMERALD),
        (2.0, "n = 2.0 (Intermediate)", ACCENT_AMBER),
        (4.0, "n = 4.0 (de Vaucouleurs elliptical)", ACCENT_ROSE),
    ]
    for n_val, lbl, col in prof_specs:
        prof = sersic_intensity(r, n_val)
        bn = float(sersic_b_n(n_val))
        axes[0].plot(r, prof, linewidth=2.0, color=col, label=f"{lbl}, b_n={bn:.3f}")
        axes[1].plot(r, prof, linewidth=2.0, color=col, label=f"n = {n_val} (b_n={bn:.3f})")
    axes[0].axvline(1.0, color=TEXT_COLOR, linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].set_ylim(0, 6.0)
    axes[0].set_title("Linear Scale (r / R_e ∈ [0, 5])")
    axes[0].set_xlabel("Normalised Radius (r / R_e)")
    axes[0].set_ylabel("I(r) / I_e")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=7.9)
    _apply_dark_style(axes[0])

    axes[1].set_yscale("log")
    axes[1].axvline(1.0, color=TEXT_COLOR, linestyle="--", linewidth=0.9, alpha=0.6)
    axes[1].set_title("Logarithmic Surface Brightness Scale")
    axes[1].set_xlabel("Normalised Radius (r / R_e)")
    axes[1].set_ylabel("log10 [ I(r) / I_e ]")
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.0)
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = fig_dir / "mod10_sersic_profiles_theory.png"
    fig.savefig(p1, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    plot_paths["sersic_profiles_theory"] = p1.relative_to(config.paths.root).as_posix()

    # Plot 2: g-band vs i-band, Δn, and simulation distributions
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), facecolor=DARK_BG)
    fig.suptitle(
        f"Sérsic Index Physics — g vs. i Band & Simulation Comparison (Clean n={len(clean_df):,})",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    sub_mask = (clean_df["sersic_n_g"] <= 8.0) & (clean_df["sersic_n_i"] <= 8.0)
    sub_gi = clean_df[sub_mask]
    hb = axes[0].hexbin(sub_gi["sersic_n_g"], sub_gi["sersic_n_i"], gridsize=45, cmap="magma", mincnt=1, bins="log")
    axes[0].plot([0, 8], [0, 8], color=ACCENT_BLUE, linestyle="--", linewidth=1.2)
    axes[0].set_title(f"n_g vs. n_i (Spearman ρ={corr_ng_ni_sp['estimate']:.3f})")
    axes[0].set_xlabel("sersic_n_g (≤ 8)")
    axes[0].set_ylabel("sersic_n_i (≤ 8)")
    cb = fig.colorbar(hb, ax=axes[0])
    cb.set_label("log10(Count)", color=TEXT_COLOR, fontsize=8)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    _apply_dark_style(axes[0])

    dn_lo, dn_hi = np.percentile(dn, [1, 99])
    axes[1].hist(dn[(dn >= dn_lo) & (dn <= dn_hi)], bins=60, color=ACCENT_AMBER, alpha=0.82)
    axes[1].axvline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=1.1)
    axes[1].axvline(float(np.median(dn)), color=ACCENT_EMERALD, linestyle="-", linewidth=1.5,
                    label=f"Median Δn={np.median(dn):+.3f}")
    axes[1].set_title("Band Difference: Δn = n_i − n_g (1–99th pct)")
    axes[1].set_xlabel("Δn = n_i − n_g")
    axes[1].set_ylabel("Galaxy Count")
    axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.3)
    _apply_dark_style(axes[1])

    for sim, col in [("Illustris-1", ACCENT_BLUE), ("TNG100-1", ACCENT_VIOLET), ("TNG50-1", ACCENT_EMERALD)]:
        vals = sim_groups_ni.get(sim, np.array([]))
        vals = vals[vals <= 6.0]
        axes[2].hist(vals, bins=50, histtype="step", density=True, linewidth=1.8, color=col,
                     label=f"{sim} (med={np.median(sim_groups_ni[sim]):.2f})")
    axes[2].set_title(f"n_i Density by Simulation (KW H={sim_kw_ni['kruskal_H']:.1f})")
    axes[2].set_xlabel("sersic_n_i (≤ 6)")
    axes[2].set_ylabel("Probability Density")
    axes[2].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.0)
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod10_sersic_g_vs_i_analysis.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    plot_paths["sersic_g_vs_i_analysis"] = p2.relative_to(config.paths.root).as_posix()

    # Plot 3: Visual similarity vs structural distance |Δ log10(n_i)|
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        f"Visual Cosine Similarity vs. Structural Distance |Δ log10(n_i)| (n={len(pair_df):,} Pairs)",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    for ax, m, hex_c in zip(axes, VALID_METHODS, [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET]):
        rho_m = vis_vs_struct[m]["vs_abs_dlog_ni_spearman"]["estimate"]
        p_m = vis_vs_struct[m]["vs_abs_dlog_ni_spearman"]["p_value"]
        ax.scatter(pair_df["abs_dlog_ni"], pair_df[f"sim_{m}"], s=5, alpha=0.18, color=hex_c, edgecolors="none")
        bins = pd.qcut(pair_df["abs_dlog_ni"], q=10, duplicates="drop")
        grp = pair_df.groupby(bins, observed=False).agg(
            x=("abs_dlog_ni", "median"),
            y=(f"sim_{m}", "median"),
        )
        ax.plot(grp["x"], grp["y"], color=ACCENT_AMBER, marker="o", linewidth=2.0, markersize=4.5, label="Binned Median")
        ax.set_title(f"{METHOD_LABELS[m]}\nSpearman ρ = {rho_m:.4f} (p={p_m:.2e})")
        ax.set_xlabel("|log10(n_i,A) − log10(n_i,B)|")
        ax.set_ylabel("Cosine Similarity")
        ax.set_xlim(0, min(1.5, float(np.percentile(pair_df["abs_dlog_ni"], 99))))
        ax.legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.0)
        _apply_dark_style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod10_visual_vs_structural_similarity.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    plot_paths["visual_vs_structural_similarity"] = p3.relative_to(config.paths.root).as_posix()

    # Plot 4: What drives GSDS? (log10 n_i, S/N_i, and Disk-like vs Bulge-like)
    if not gsds_clean.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), facecolor=DARK_BG)
        fig.suptitle(
            f"Physical Correlates of Global Disagreement GSDS (Shared Pool, Clean n={len(gsds_clean):,})",
            color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
        )
        r_ni = gsds_physics["correlations"]["gsds_pool_vs_sersic_n_i"]
        axes[0].scatter(gsds_clean["log10_n_i"], gsds_clean["gsds_pool"], s=9, alpha=0.38, color=ACCENT_VIOLET, edgecolors="none")
        bins0 = pd.qcut(gsds_clean["log10_n_i"], q=8, duplicates="drop")
        g0 = gsds_clean.groupby(bins0, observed=False).agg(x=("log10_n_i", "median"), y=("gsds_pool", "median"))
        axes[0].plot(g0["x"], g0["y"], color=ACCENT_AMBER, marker="o", linewidth=2.0, markersize=4.5, label="Binned Median")
        axes[0].set_title(f"GSDS vs. log10(n_i)\nρ = {r_ni['estimate']:.4f} [{r_ni['ci_low']:.3f}, {r_ni['ci_high']:.3f}]")
        axes[0].set_xlabel("log10(sersic_n_i)")
        axes[0].set_ylabel("GSDS (Shared Pool)")
        axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.0)
        _apply_dark_style(axes[0])

        sn_ok = gsds_clean[gsds_clean["sn_per_pixel_i"] > 0]
        r_sn = gsds_physics["correlations"]["gsds_pool_vs_sn_i"]
        hi_sn = float(np.percentile(sn_ok["sn_per_pixel_i"], 98))
        sn_sub = sn_ok[sn_ok["sn_per_pixel_i"] <= hi_sn]
        axes[1].scatter(sn_sub["sn_per_pixel_i"], sn_sub["gsds_pool"], s=9, alpha=0.38, color=ACCENT_BLUE, edgecolors="none")
        bins1 = pd.qcut(sn_sub["sn_per_pixel_i"], q=8, duplicates="drop")
        g1 = sn_sub.groupby(bins1, observed=False).agg(x=("sn_per_pixel_i", "median"), y=("gsds_pool", "median"))
        axes[1].plot(g1["x"], g1["y"], color=ACCENT_AMBER, marker="o", linewidth=2.0, markersize=4.5, label="Binned Median")
        axes[1].set_title(f"GSDS vs. S/N per Pixel (i-band)\nρ = {r_sn['estimate']:.4f} [{r_sn['ci_low']:.3f}, {r_sn['ci_high']:.3f}]")
        axes[1].set_xlabel("sn_per_pixel_i (≤98th pct)")
        axes[1].set_ylabel("GSDS (Shared Pool)")
        axes[1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.0)
        _apply_dark_style(axes[1])

        regimes = ["Disk-like (n_i < 1.5)", "Intermediate", "Bulge-like (n_i ≥ 2.5)"]
        box_data = [gsds_clean.loc[gsds_clean["regime"] == rg, "gsds_pool"].to_numpy() for rg in regimes]
        bp = axes[2].boxplot(box_data, patch_artist=True, tick_labels=["Disk-like\n(n_i<1.5)", "Interm.\n(1.5–2.5)", "Bulge-like\n(n_i≥2.5)"], showfliers=False)
        for patch, col in zip(bp["boxes"], [ACCENT_BLUE, ACCENT_VIOLET, ACCENT_EMERALD]):
            patch.set_facecolor(col)
            patch.set_alpha(0.68)
            patch.set_edgecolor(TEXT_COLOR)
        for med in bp["medians"]:
            med.set_color(ACCENT_AMBER)
            med.set_linewidth(2.0)
        for elem in ["whiskers", "caps"]:
            for line in bp[elem]:
                line.set_color(MUTED_TEXT)
        dvb = gsds_physics["disk_vs_bulge_gsds_pool"]
        axes[2].set_title(f"GSDS by Sérsic Regime\nMW p={dvb['mannwhitney_p']:.2e}, r={dvb['rank_biserial_r']:.3f}")
        axes[2].set_ylabel("GSDS (Shared Pool)")
        _apply_dark_style(axes[2])

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p4 = fig_dir / "mod10_gsds_physics_correlations.png"
        fig.savefig(p4, dpi=150, facecolor=DARK_BG)
        plt.close(fig)
        plot_paths["gsds_physics_correlations"] = p4.relative_to(config.paths.root).as_posix()

    summary = {
        "module": "Module 10 - Physics and Statistical Analysis",
        "dataset_records_total": int(n_total),
        "clean_sersic_records": int(len(clean_df)),
        "excluded_flagged_or_sentinel": int(n_total - len(clean_df)),
        "sersic_bn_constants": b_n_table,
        "sersic_g_vs_i": {
            "spearman_ng_ni": corr_ng_ni_sp,
            "pearson_log_ng_ni": corr_ng_ni_pr,
            "delta_n_median": round(float(np.median(dn)), 4),
            "delta_n_mean": round(float(np.mean(dn)), 4),
            "delta_n_iqr": round(float(np.percentile(dn, 75) - np.percentile(dn, 25)), 4),
            "abs_delta_n_median": round(float(np.median(np.abs(dn))), 4),
            "i_vs_g_group_test": pair_gi_test,
        },
        "simulation_comparisons": {
            "sersic_n_i_kw": sim_kw_ni,
            "abs_delta_n_kw": sim_kw_dn,
        },
        "sn_vs_abs_delta_n": {
            "sn_i": corr_sni_dn,
            "sn_g": corr_sng_dn,
        },
        "visual_vs_structural_similarity": vis_vs_struct,
        "gsds_physics": gsds_physics,
        "fdr_hypothesis_table": fdr_table,
        "limitations": [
            "Only verified metadata columns from HITS-AIN/IllustrisTNG_SKIRT_SDSS were analyzed (no fabricated redshift, mass, age, or SFR).",
            "Synthetic SDSS cutouts use per-galaxy intensity scaling and 128×128 resolution, which influence both CNN/HOG features and apparent morphology.",
            "204 sentinel -99.0 rows and non-zero flag_sersic_* rows were excluded from clean physics correlations while remaining preserved in metadata.csv.",
            "Correlation between visual similarity and Sérsic difference does not prove causation.",
        ],
        "plots": plot_paths,
    }
    return summary, plot_paths


def write_physics_outputs(
    summary: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> tuple[Path, Path]:
    """Save Module 10 JSON summary and Markdown scientific report."""
    json_path = config.paths.experiment_results_dir / "mod10_physics_summary.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sgi = summary["sersic_g_vs_i"]
    vvs = summary["visual_vs_structural_similarity"]
    lines = [
        "# Module 10 — Physics & Statistical Analysis Report",
        "",
        "## Sérsic Surface Brightness Profile",
        "",
        "$$I(r) = I_e \\exp\\left\\{-b_n\\left[\\left(\\frac{r}{R_e}\\right)^{1/n} - 1\\right]\\right\\}$$",
        "",
        f"Exact $b_n$ values solved via `scipy.special.gammaincinv(2n, 0.5)`: `{summary['sersic_bn_constants']}`",
        "",
        "## Sample Integrity & Filtering",
        "",
        f"- **Total dataset records:** `{summary['dataset_records_total']:,}`",
        f"- **Clean unflagged positive Sérsic fits:** `{summary['clean_sersic_records']:,}`",
        f"- **Excluded from physics tests (sentinel `-99.0` or non-zero `flag_sersic_*`):** `{summary['excluded_flagged_or_sentinel']:,}` (preserved in `metadata.csv`)",
        "",
        "## Key Findings",
        "",
        "### 1. g-band vs. i-band Sérsic Indices",
        f"- Spearman `ρ(n_g, n_i) = {sgi['spearman_ng_ni']['estimate']:.4f}` (95% CI `[{sgi['spearman_ng_ni']['ci_low']:.4f}, {sgi['spearman_ng_ni']['ci_high']:.4f}]`, `p = {sgi['spearman_ng_ni']['p_value']:.2e}`)",
        f"- Pearson `r(log10 n_g, log10 n_i) = {sgi['pearson_log_ng_ni']['estimate']:.4f}` (95% CI `[{sgi['pearson_log_ng_ni']['ci_low']:.4f}, {sgi['pearson_log_ng_ni']['ci_high']:.4f}]`)",
        f"- Median `Δn = n_i − n_g = {sgi['delta_n_median']:+.4f}` (IQR `{sgi['delta_n_iqr']:.4f}`, median `|Δn| = {sgi['abs_delta_n_median']:.4f}`)",
        "",
        "### 2. Visual Cosine Similarity vs. Structural Distance |Δ log10(n_i)| (n=8,000 Pairs)",
        "",
        "| Feature Method | Spearman ρ | 95% Bootstrap CI | p-value |",
        "| :--- | ---: | :---: | ---: |",
    ]
    for m in VALID_METHODS:
        c = vvs[m]["vs_abs_dlog_ni_spearman"]
        lines.append(
            f"| {METHOD_LABELS[m]} | {c['estimate']:.4f} | `[{c['ci_low']:.4f}, {c['ci_high']:.4f}]` | {c['p_value']:.2e} |"
        )

    if summary.get("gsds_physics"):
        gp = summary["gsds_physics"]
        dvb = gp["disk_vs_bulge_gsds_pool"]
        lines.extend(
            [
                "",
                f"### 3. Physical Correlates of GSDS (Shared Pool, Clean n={gp['n_clean']:,})",
                "",
                "| Variable | Spearman ρ | 95% CI | p-value |",
                "| :--- | ---: | :---: | ---: |",
                f"| `|n_i − n_g|` | {gp['correlations']['gsds_pool_vs_abs_delta_n']['estimate']:.4f} | `[{gp['correlations']['gsds_pool_vs_abs_delta_n']['ci_low']:.4f}, {gp['correlations']['gsds_pool_vs_abs_delta_n']['ci_high']:.4f}]` | {gp['correlations']['gsds_pool_vs_abs_delta_n']['p_value']:.2e} |",
                f"| `sersic_n_i` | {gp['correlations']['gsds_pool_vs_sersic_n_i']['estimate']:.4f} | `[{gp['correlations']['gsds_pool_vs_sersic_n_i']['ci_low']:.4f}, {gp['correlations']['gsds_pool_vs_sersic_n_i']['ci_high']:.4f}]` | {gp['correlations']['gsds_pool_vs_sersic_n_i']['p_value']:.2e} |",
                f"| `sn_per_pixel_i` | {gp['correlations']['gsds_pool_vs_sn_i']['estimate']:.4f} | `[{gp['correlations']['gsds_pool_vs_sn_i']['ci_low']:.4f}, {gp['correlations']['gsds_pool_vs_sn_i']['ci_high']:.4f}]` | {gp['correlations']['gsds_pool_vs_sn_i']['p_value']:.2e} |",
                "",
                f"- **Disk-like (`n_i < 1.5`) vs. Bulge-like (`n_i ≥ 2.5`) median GSDS:** `{dvb['median_a']:.4f}` vs. `{dvb['median_b']:.4f}` (diff `{dvb['median_diff_a_minus_b']:+.4f}`, Mann-Whitney `p = {dvb['mannwhitney_p']:.2e}`, rank-biserial `r = {dvb['rank_biserial_r']:.4f}`)",
            ]
        )

    lines.extend(
        [
            "",
            "## Benjamini-Hochberg FDR Hypothesis Table",
            "",
            "| Test | Raw p-value | FDR q-value | q < 0.05 |",
            "| :--- | ---: | ---: | :---: |",
        ]
    )
    for row in summary["fdr_hypothesis_table"]:
        lines.append(
            f"| {row['test']} | {row['raw_p']:.2e} | {row['fdr_q']:.2e} | {'Yes' if row['significant_0_05'] else 'No'} |"
        )

    lines.extend(["", "## Limitations", ""])
    for lim in summary["limitations"]:
        lines.append(f"- {lim}")

    lines.extend(["", "## Generated Visualisations", ""])
    for name, rel in summary["plots"].items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_10_physics_analysis_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path


def main() -> int:
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)
    logger.info("=== MODULE 10: Physics & Statistical Analysis ===")

    summary, plot_paths = run_physics_analysis(config=CONFIG)
    json_path, report_path = write_physics_outputs(summary, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 10 COMPLETE")
    print("=" * 70)
    print(f"Clean Sérsic rows: {summary['clean_sersic_records']:,} / {summary['dataset_records_total']:,}")
    print(f"ρ(n_g, n_i):       {summary['sersic_g_vs_i']['spearman_ng_ni']}")
    print(f"Median Δn (i-g):   {summary['sersic_g_vs_i']['delta_n_median']:+.4f}")
    for m in VALID_METHODS:
        print(f"Vis vs |Δlog n_i| ({m:<6}): {summary['visual_vs_structural_similarity'][m]['vs_abs_dlog_ni_spearman']}")
    if summary.get("gsds_physics"):
        print(f"GSDS vs n_i:       {summary['gsds_physics']['correlations']['gsds_pool_vs_sersic_n_i']}")
        print(f"GSDS vs S/N_i:     {summary['gsds_physics']['correlations']['gsds_pool_vs_sn_i']}")
        print(f"Disk vs Bulge:     {summary['gsds_physics']['disk_vs_bulge_gsds_pool']}")
    print(f"Summary JSON:      {json_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
