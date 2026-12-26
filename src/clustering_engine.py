"""Clustering and dimensionality reduction engine (Module 9).

Performs PCA, UMAP, and K-Means clustering on memory-efficient samples from
each cached representation (`colour`, `hog`, `cnn`), evaluates cluster quality
with silhouette score across K, and tests whether visual clusters correspond to
differences in measured Sérsic indices (using Kruskal-Wallis H tests on clean
unflagged fits only).

Scientific caution:
Unsupervised visual clusters group galaxies that look similar in a chosen
feature space. They are NOT definitive astrophysical galaxy classes (e.g.,
Hubble types), and K-Means imposes roughly spherical partitions on continuous
morphological manifolds.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

# Prevent Numba/pynndescent threading stalls on Windows CPU environments
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "cosmicvision_numba_cache")
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import psutil
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.cnn_extractor import load_cnn_embeddings
from src.colour_extractor import load_colour_features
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
from src.hog_extractor import load_hog_features
from src.metadata_manager import load_metadata_csv
from src.similarity_engine import METHOD_LABELS, VALID_METHODS

logger = logging.getLogger("cosmicvision.clustering_engine")

CLUSTERING_CSV_FILENAME = "clustering_sample.csv"
FULL_CNN_CLUSTERS_FILENAME = "kmeans_labels_cnn_full.npy"


def _load_sample_matrix(method: str, sample_indices: np.ndarray, config: ProjectConfig = CONFIG) -> np.ndarray:
    """Slice only the requested rows from a memory-mapped feature matrix."""
    if method == "colour":
        mat, _ = load_colour_features(config=config, mmap_mode="r")
    elif method == "hog":
        mat, _ = load_hog_features(config=config, mmap_mode="r")
    elif method == "cnn":
        mat, _ = load_cnn_embeddings(config=config, mmap_mode="r")
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from: {VALID_METHODS}")
    return np.asarray(mat[sample_indices], dtype=np.float32)


def run_pca_umap_kmeans(
    X: np.ndarray,
    method: str,
    n_clusters: int = 6,
    k_sweep: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
    seed: int = CONFIG.random_seed,
    umap_pca_dims: int = 50,
) -> dict[str, Any]:
    """Run PCA, K-Means silhouette sweep, final K-Means, and UMAP on one representation."""
    import umap  # noqa: PLC0415

    t0 = time.perf_counter()
    # PCA (retain up to min(umap_pca_dims, n_features) components)
    max_comp = min(umap_pca_dims, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=max_comp, random_state=seed)
    X_pca = pca.fit_transform(X)
    evr = pca.explained_variance_ratio_

    # Sweep K-Means silhouette scores (on PCA-reduced representation for speed/stability on high-dim HOG)
    X_cluster = X_pca if X.shape[1] > umap_pca_dims else X
    sil_scores: dict[int, float] = {}
    inertias: dict[int, float] = {}
    final_labels: np.ndarray | None = None
    final_sil = float("nan")

    for k in k_sweep:
        km = KMeans(n_clusters=int(k), random_state=seed, n_init=10)
        labels = km.fit_predict(X_cluster)
        sil = float(silhouette_score(X_cluster, labels, sample_size=min(2500, len(X_cluster)), random_state=seed))
        sil_scores[int(k)] = round(sil, 4)
        inertias[int(k)] = round(float(km.inertia_), 2)
        if int(k) == int(n_clusters):
            final_labels = labels
            final_sil = sil

    if final_labels is None:
        km = KMeans(n_clusters=int(n_clusters), random_state=seed, n_init=10)
        final_labels = km.fit_predict(X_cluster)
        final_sil = float(silhouette_score(X_cluster, final_labels, sample_size=min(2500, len(X_cluster)), random_state=seed))
        sil_scores[int(n_clusters)] = round(final_sil, 4)

    # UMAP 2D embedding (cosine metric fits L2-normalised feature vectors well)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=20,
        min_dist=0.15,
        metric="cosine",
        random_state=seed,
        n_jobs=1,  # Deterministic & gentle on CPU/RAM
    )
    X_umap = reducer.fit_transform(X_cluster).astype(np.float32)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Clustering '%s' complete: n=%d, K=%d, sil=%.4f, pca2_var=%.2f%%, time=%.1fs",
        method, len(X), n_clusters, final_sil, 100.0 * float(evr[:2].sum()), elapsed,
    )
    return {
        "method": method,
        "pca_2d": X_pca[:, :2].astype(np.float32),
        "pca_var_2d": round(float(evr[:2].sum()), 4),
        "pca_var_top": round(float(evr.sum()), 4),
        "pca_var_ratio_first10": [round(float(v), 5) for v in evr[:10]],
        "umap_2d": X_umap,
        "labels": final_labels.astype(np.int32),
        "n_clusters": int(n_clusters),
        "silhouette_final": round(float(final_sil), 4),
        "silhouette_sweep": {str(k): v for k, v in sil_scores.items()},
        "inertia_sweep": {str(k): v for k, v in inertias.items()},
        "cluster_sizes": {
            str(c): int((final_labels == c).sum()) for c in range(int(n_clusters))
        },
        "elapsed_seconds": round(elapsed, 2),
    }


def analyze_cluster_sersic(
    sample_df: pd.DataFrame,
    label_col: str,
) -> dict[str, Any]:
    """Compare clean unflagged Sérsic indices across K-Means clusters."""
    clean = sample_df[sample_df["clean_sersic"]].copy()
    clusters = sorted(int(c) for c in clean[label_col].unique())
    groups_ni = [clean.loc[clean[label_col] == c, "sersic_n_i"].to_numpy() for c in clusters]
    groups_ng = [clean.loc[clean[label_col] == c, "sersic_n_g"].to_numpy() for c in clusters]

    h_ni, p_ni = kruskal(*groups_ni)
    h_ng, p_ng = kruskal(*groups_ng)

    per_cluster: dict[str, dict[str, float | int]] = {}
    for c in clusters:
        sub = clean[clean[label_col] == c]
        per_cluster[str(c)] = {
            "count_total": int((sample_df[label_col] == c).sum()),
            "count_clean": int(len(sub)),
            "median_n_i": round(float(sub["sersic_n_i"].median()), 3),
            "iqr_n_i": round(float(np.percentile(sub["sersic_n_i"], 75) - np.percentile(sub["sersic_n_i"], 25)), 3),
            "median_n_g": round(float(sub["sersic_n_g"].median()), 3),
            "median_sn_i": round(float(sub["sn_per_pixel_i"].median()), 2),
        }

    return {
        "n_clean": int(len(clean)),
        "kruskal_n_i": {"H": round(float(h_ni), 2), "p_value": float(f"{p_ni:.3e}")},
        "kruskal_n_g": {"H": round(float(h_ng), 2), "p_value": float(f"{p_ng:.3e}")},
        "per_cluster": per_cluster,
    }


def generate_clustering_plots(
    sample_df: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    config: ProjectConfig = CONFIG,
) -> tuple[dict[str, str], str]:
    """Generate static dark-astronomy figures and interactive Plotly HTML export."""
    fig_dir = config.paths.figures_dir
    exp_dir = config.paths.exports_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    cmap_cl = matplotlib.colormaps["tab10"]

    # 1. PCA & UMAP comparison coloured by K-Means clusters (3 methods × 2 projections)
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 14.5), facecolor=DARK_BG)
    fig.suptitle(
        f"PCA & UMAP Projections Coloured by K-Means Clusters (n={len(sample_df):,} Galaxies)",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.985,
    )
    for r_idx, m in enumerate(VALID_METHODS):
        res = results[m]
        labels = sample_df[f"cluster_{m}"].to_numpy()
        ax_pca = axes[r_idx, 0]
        ax_umap = axes[r_idx, 1]

        ax_pca.scatter(
            sample_df[f"pca1_{m}"], sample_df[f"pca2_{m}"],
            c=labels, cmap=cmap_cl, s=7, alpha=0.65, edgecolors="none",
        )
        ax_pca.set_title(
            f"{METHOD_LABELS[m]} — PCA ({res['pca_var_2d']*100:.1f}% var in 2D)"
        )
        ax_pca.set_xlabel("PC1")
        ax_pca.set_ylabel("PC2")
        _apply_dark_style(ax_pca)

        ax_umap.scatter(
            sample_df[f"umap1_{m}"], sample_df[f"umap2_{m}"],
            c=labels, cmap=cmap_cl, s=7, alpha=0.65, edgecolors="none",
        )
        ax_umap.set_title(
            f"{METHOD_LABELS[m]} — UMAP (K={res['n_clusters']}, sil={res['silhouette_final']:.3f})"
        )
        ax_umap.set_xlabel("UMAP-1")
        ax_umap.set_ylabel("UMAP-2")
        _apply_dark_style(ax_umap)

    fig.tight_layout(rect=[0, 0, 1, 0.968])
    p1 = fig_dir / "mod09_pca_umap_comparison.png"
    fig.savefig(p1, dpi=145, facecolor=DARK_BG)
    plt.close(fig)
    saved["pca_umap_comparison"] = p1.relative_to(config.paths.root).as_posix()

    # 2. UMAP coloured by log10(sersic_n_i) (clean unflagged fits only)
    clean_df = sample_df[sample_df["clean_sersic"]].copy()
    log_ni = np.log10(np.clip(clean_df["sersic_n_i"].to_numpy(dtype=np.float64), 0.1, 20.0))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), facecolor=DARK_BG)
    fig.suptitle(
        f"UMAP Projections Coloured by log10(sersic_n_i) (Clean Fits, n={len(clean_df):,})",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    for ax, m in zip(axes, VALID_METHODS):
        sc = ax.scatter(
            clean_df[f"umap1_{m}"], clean_df[f"umap2_{m}"],
            c=log_ni, cmap="plasma", s=8, alpha=0.72, edgecolors="none",
        )
        ax.set_title(METHOD_LABELS[m])
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        _apply_dark_style(ax)
    cb = fig.colorbar(sc, ax=axes.tolist(), fraction=0.02, pad=0.02)
    cb.set_label("log10(sersic_n_i) [clipped 0.1–20]", color=TEXT_COLOR, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)

    fig.subplots_adjust(left=0.05, right=0.91, bottom=0.13, top=0.86, wspace=0.22)
    p2 = fig_dir / "mod09_umap_by_sersic.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["umap_by_sersic"] = p2.relative_to(config.paths.root).as_posix()

    # 3. Silhouette sweep, cluster sizes & cluster-to-Sérsic boxplots (CNN)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), facecolor=DARK_BG)
    fig.suptitle(
        "Clustering Evaluation — Silhouette Sweep, Sizes & Cluster-to-Sérsic Structure",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    for m, col_hex in zip(VALID_METHODS, [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET]):
        ks = [int(k) for k in results[m]["silhouette_sweep"].keys()]
        vals = list(results[m]["silhouette_sweep"].values())
        axes[0].plot(ks, vals, marker="o", linewidth=1.8, color=col_hex, label=METHOD_LABELS[m])
    axes[0].set_title("Silhouette Score vs. K")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[0])

    # Cluster sizes (CNN)
    cnn_sizes = results["cnn"]["cluster_sizes"]
    c_labels = [f"C{k}" for k in cnn_sizes.keys()]
    c_vals = list(cnn_sizes.values())
    axes[1].bar(c_labels, c_vals, color=ACCENT_VIOLET, width=0.58)
    for i, v in enumerate(c_vals):
        axes[1].text(i, v, f"{v}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8.5)
    axes[1].set_title(f"CNN Cluster Size Distribution (K={results['cnn']['n_clusters']})")
    axes[1].set_xlabel("Cluster ID")
    axes[1].set_ylabel("Galaxy Count (sample)")
    _apply_dark_style(axes[1])

    # Boxplot of sersic_n_i per CNN cluster (clipped display at 99th pct)
    ni_hi = float(np.percentile(clean_df["sersic_n_i"], 98))
    cl_ids = sorted(int(c) for c in clean_df["cluster_cnn"].unique())
    box_data = [
        np.clip(clean_df.loc[clean_df["cluster_cnn"] == c, "sersic_n_i"].to_numpy(), 0, ni_hi)
        for c in cl_ids
    ]
    bp = axes[2].boxplot(box_data, patch_artist=True, tick_labels=[f"C{c}" for c in cl_ids], showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(ACCENT_BLUE)
        patch.set_alpha(0.65)
        patch.set_edgecolor(TEXT_COLOR)
    for median in bp["medians"]:
        median.set_color(ACCENT_AMBER)
        median.set_linewidth(2.0)
    for elem in ["whiskers", "caps"]:
        for line in bp[elem]:
            line.set_color(MUTED_TEXT)
    axes[2].set_title("CNN Cluster vs. i-band Sérsic Index (n_i)")
    axes[2].set_xlabel("CNN Cluster ID")
    axes[2].set_ylabel("sersic_n_i (clean, ≤98th pct)")
    _apply_dark_style(axes[2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "mod09_cluster_sersic_analysis.png"
    fig.savefig(p3, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["cluster_sersic_analysis"] = p3.relative_to(config.paths.root).as_posix()

    # 4. Interactive Plotly HTML export (CNN UMAP)
    plot_df = sample_df.copy()
    plot_df["cluster_label"] = "C" + plot_df["cluster_cnn"].astype(str)
    fig_pl = px.scatter(
        plot_df,
        x="umap1_cnn",
        y="umap2_cnn",
        color="cluster_label",
        hover_data=["galaxy_id", "simulation", "snapshot", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i", "clean_sersic"],
        title=f"COSMICVISION AI — Interactive CNN UMAP Galaxy Atlas (n={len(plot_df):,})",
        template="plotly_dark",
        opacity=0.75,
    )
    fig_pl.update_traces(marker=dict(size=5))
    fig_pl.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG)
    html_path = exp_dir / "mod09_interactive_umap_cnn.html"
    fig_pl.write_html(str(html_path), include_plotlyjs="cdn")
    return saved, html_path.relative_to(config.paths.root).as_posix()


def write_clustering_outputs(
    sample_df: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    sersic_tests: dict[str, dict[str, Any]],
    ari_matrix: dict[str, float],
    plot_paths: dict[str, str],
    html_rel_path: str,
    config: ProjectConfig = CONFIG,
) -> tuple[Path, Path]:
    """Save summary JSON and Markdown report for Module 9."""
    compact_res = {
        m: {k: v for k, v in res.items() if k not in {"pca_2d", "umap_2d", "labels"}}
        for m, res in results.items()
    }
    summary = {
        "module": "Module 9 - Clustering and Dimensionality Reduction",
        "n_sample": int(len(sample_df)),
        "methods": compact_res,
        "cross_method_ari": ari_matrix,
        "cluster_sersic_tests": sersic_tests,
        "plots": plot_paths,
        "interactive_html": html_rel_path,
        "peak_process_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 2),
    }

    json_path = config.paths.experiment_results_dir / "mod09_clustering_summary.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Module 9 — Clustering & Dimensionality Reduction Report",
        "",
        "> **Interpretation note:** Unsupervised K-Means clusters and UMAP neighbourhoods represent similarities inside each visual feature space. They are **not** definitive astrophysical Hubble classes.",
        "",
        f"## Configuration (n={len(sample_df):,} Reproducible Sample)",
        "",
        "- **Algorithms:** PCA (up to 50 dims), K-Means (`K = 3..8` silhouette sweep, primary `K=6`), UMAP (`metric=\"cosine\"`, `n_neighbors=20`, `min_dist=0.15`)",
        f"- **Peak process RSS:** `{summary['peak_process_rss_mb']:.2f} MB`",
        "",
        "## Clustering Quality & PCA Variance Explained",
        "",
        "| Method | PCA 2D Var (%) | Top-50 PCA Var (%) | Silhouette (K=6) | Kruskal-Wallis H (`n_i`) | p-value (`n_i`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in VALID_METHODS:
        r = compact_res[m]
        st = sersic_tests[m]["kruskal_n_i"]
        lines.append(
            f"| {METHOD_LABELS[m]} | {r['pca_var_2d']*100:.2f}% | {r['pca_var_top']*100:.2f}% | "
            f"{r['silhouette_final']:.4f} | {st['H']:.2f} | {st['p_value']:.2e} |"
        )

    lines.extend(
        [
            "",
            "## Cross-Method Cluster Agreement (Adjusted Rand Index)",
            "",
            f"- **Colour vs. HOG:** `ARI = {ari_matrix['colour_vs_hog']:.4f}`",
            f"- **Colour vs. CNN:** `ARI = {ari_matrix['colour_vs_cnn']:.4f}`",
            f"- **HOG vs. CNN:** `ARI = {ari_matrix['hog_vs_cnn']:.4f}`",
            "",
            "## Generated Visualisations & Exports",
            "",
        ]
    )
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append(f"- **interactive_umap_cnn:** `{html_rel_path}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_09_clustering_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Module 9 PCA, UMAP, and K-Means analysis.")
    parser.add_argument("--sample-size", type=int, default=4000)
    parser.add_argument("--n-clusters", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)
    logger.info("=== MODULE 9: Clustering & Dimensionality Reduction ===")

    meta = load_metadata_csv(config=CONFIG)
    rng = np.random.default_rng(CONFIG.random_seed)
    n_s = min(args.sample_size, len(meta))
    sample_idx = np.sort(rng.choice(len(meta), size=n_s, replace=False))
    sample_df = meta.iloc[sample_idx].copy().reset_index(drop=True)
    sample_df["clean_sersic"] = (
        (sample_df["flag_sersic_g"] == 0)
        & (sample_df["flag_sersic_i"] == 0)
        & (sample_df["sersic_n_g"] > 0)
        & (sample_df["sersic_n_i"] > 0)
    )

    results: dict[str, dict[str, Any]] = {}
    sersic_tests: dict[str, dict[str, Any]] = {}
    for m in VALID_METHODS:
        X = _load_sample_matrix(m, sample_idx, config=CONFIG)
        res = run_pca_umap_kmeans(X, method=m, n_clusters=args.n_clusters, seed=CONFIG.random_seed)
        results[m] = res
        sample_df[f"pca1_{m}"] = res["pca_2d"][:, 0]
        sample_df[f"pca2_{m}"] = res["pca_2d"][:, 1]
        sample_df[f"umap1_{m}"] = res["umap_2d"][:, 0]
        sample_df[f"umap2_{m}"] = res["umap_2d"][:, 1]
        sample_df[f"cluster_{m}"] = res["labels"]
        sersic_tests[m] = analyze_cluster_sersic(sample_df, f"cluster_{m}")

    # Cross-method Adjusted Rand Index
    ari_matrix = {
        "colour_vs_hog": round(float(adjusted_rand_score(sample_df["cluster_colour"], sample_df["cluster_hog"])), 4),
        "colour_vs_cnn": round(float(adjusted_rand_score(sample_df["cluster_colour"], sample_df["cluster_cnn"])), 4),
        "hog_vs_cnn": round(float(adjusted_rand_score(sample_df["cluster_hog"], sample_df["cluster_cnn"])), 4),
    }

    csv_path = CONFIG.paths.data_metadata_dir / CLUSTERING_CSV_FILENAME
    sample_df.to_csv(csv_path, index=False, encoding="utf-8")

    plot_paths, html_rel = generate_clustering_plots(sample_df, results, config=CONFIG)
    json_path, report_path = write_clustering_outputs(
        sample_df, results, sersic_tests, ari_matrix, plot_paths, html_rel, config=CONFIG
    )

    print("\n" + "=" * 70)
    print("MODULE 9 COMPLETE")
    print("=" * 70)
    print(f"Sample size:       {n_s:,}")
    for m in VALID_METHODS:
        r = results[m]
        kw = sersic_tests[m]["kruskal_n_i"]
        print(f"  {m:<6}: PCA2={r['pca_var_2d']*100:.1f}%, sil(K={r['n_clusters']})={r['silhouette_final']:.4f}, KW H(n_i)={kw['H']:.1f} (p={kw['p_value']:.2e})")
    print(f"Cross-method ARI:  {ari_matrix}")
    print(f"Sample CSV:        {csv_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Interactive HTML:  {html_rel}")
    print(f"Summary JSON:      {json_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
