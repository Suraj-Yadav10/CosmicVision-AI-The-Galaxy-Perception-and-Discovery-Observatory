"""COSMICVISION AI — Interactive Gradio Application (Module 12).

The Galaxy Perception & Discovery Observatory.

Connects directly to the existing CosmicVision AI backend modules (`src/*`)
without duplicating analytical logic. Designed for CPU-only / 8 GB RAM laptops
using read-only memory-mapped feature arrays and lazy single-page image loading.

Launch (PowerShell):
    python -m apps.gradio_app
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

from src.colour_extractor import extract_colour_vector
from src.config import CONFIG, configure_cpu_execution, ensure_directories, setup_logging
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
from src.disagreement_atlas import compute_gsds_for_galaxy
from src.findings_narrator import build_research_findings, render_finding_markdown
from src.formatting import (
    format_dataframe_for_display,
    format_decimal,
    format_fdr_table_for_display,
    format_p_value,
    format_scientific,
)
from src.grid_generator import GalaxyGridGenerator, GridFilter
from src.hog_extractor import compute_gradients, extract_hog_vector
from src.physics_analysis import sersic_b_n, sersic_intensity
from src.similarity_engine import METHOD_LABELS, VALID_METHODS, SimilarityEngine

logger = logging.getLogger("cosmicvision.gradio_app")

# ---------------------------------------------------------------------------
# Dark Astronomy CSS (passed to launch() in Gradio 6)
# ---------------------------------------------------------------------------

DARK_ASTRO_CSS = """
.gradio-container {
    background: radial-gradient(circle at 15% 10%, #101936 0%, #050814 60%, #03050d 100%) !important;
    color: #E6ECF7 !important;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif !important;
}
#cv-banner {
    background: linear-gradient(120deg, rgba(56,189,248,0.14), rgba(167,139,250,0.14));
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 12px;
}
#cv-banner h1 {
    margin: 0;
    font-size: 1.8rem;
    letter-spacing: 0.04em;
    color: #F8FAFC;
}
#cv-banner p {
    margin: 4px 0 0 0;
    color: #94A3B8;
    font-size: 0.98rem;
}
.cv-kpi {
    background: rgba(14, 22, 43, 0.85);
    border: 1px solid #243252;
    border-radius: 10px;
    padding: 12px 14px;
}
"""


# ---------------------------------------------------------------------------
# Lazy Backend Container (shared singleton, low RAM)
# ---------------------------------------------------------------------------

class ObservatoryBackend:
    """Thin wrapper caching read-only backend objects across Gradio callbacks."""

    def __init__(self) -> None:
        ensure_directories(CONFIG)
        configure_cpu_execution(CONFIG)
        self.engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
        self.grid_gen = GalaxyGridGenerator(similarity_engine=self.engine, config=CONFIG)
        self.store = self.grid_gen.store
        self.metadata = self.engine.metadata

        # Fixed pool for live global GSDS queries (matches Module 7 reproducibility)
        rng = np.random.default_rng(CONFIG.random_seed)
        self.gsds_pool = np.sort(rng.choice(len(self.metadata), size=500, replace=False))

        # Load cached summaries if present
        self.dataset_summary = self._read_json(CONFIG.paths.data_metadata_dir / "dataset_summary.json")
        self.physics_summary = self._read_json(CONFIG.paths.experiment_results_dir / "mod10_physics_summary.json")
        self.gsda_summary = self._read_json(CONFIG.paths.experiment_results_dir / "mod07_gsda_summary.json")
        self.clustering_summary = self._read_json(CONFIG.paths.experiment_results_dir / "mod09_clustering_summary.json")

        gsds_path = CONFIG.paths.data_metadata_dir / "gsds_scores.csv"
        self.gsds_df = pd.read_csv(gsds_path) if gsds_path.is_file() else pd.DataFrame()

        cl_path = CONFIG.paths.data_metadata_dir / "clustering_sample.csv"
        self.clustering_df = pd.read_csv(cl_path) if cl_path.is_file() else pd.DataFrame()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}


_BACKEND: ObservatoryBackend | None = None


def get_backend() -> ObservatoryBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = ObservatoryBackend()
    return _BACKEND


# ---------------------------------------------------------------------------
# UI Callback Functions (all delegate to src/* backend)
# ---------------------------------------------------------------------------

def _safe_resolve(backend: ObservatoryBackend, query_text: str) -> tuple[int | None, str | None]:
    q = str(query_text or "").strip()
    if not q:
        return None, "Please enter a galaxy ID (e.g. `Illustris-1_s131_id533307`) or row index (e.g. `3899`)."
    try:
        return backend.engine.resolve_index(q), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Galaxy not found: {exc}"


def _fig_path_if_exists(rel_path: str) -> str | None:
    p = CONFIG.paths.root / rel_path
    return str(p) if p.is_file() else None


def cb_explore_grid(
    mode: str,
    seed: int,
    reference_id: str,
    sim_method: str,
    simulation: str,
    snapshot_str: str,
    n_i_min: float,
    n_i_max: float,
    clean_only: bool,
    page: int,
    page_size: int,
):
    backend = get_backend()
    sim_flt = (simulation,) if simulation and simulation != "All" else None
    snap_flt = (int(snapshot_str),) if snapshot_str and snapshot_str != "All" else None
    flt = GridFilter(
        simulations=sim_flt,
        snapshots=snap_flt,
        min_sersic_n_i=float(n_i_min) if not clean_only or n_i_min > 0 else 0.001,
        max_sersic_n_i=float(n_i_max),
        clean_sersic_only=bool(clean_only),
    )

    try:
        if mode == "Original":
            gp = backend.grid_gen.build_original_grid(page=int(page), page_size=int(page_size), filters=flt)
            title = f"ORIGINAL GRID | Page {gp.page}/{gp.total_pages} | Matching: {gp.total_items:,}"
        elif mode == "Random":
            gp = backend.grid_gen.build_random_grid(seed=int(seed), page=int(page), page_size=int(page_size), filters=flt)
            title = f"RANDOM GRID (seed={gp.seed}) | Page {gp.page}/{gp.total_pages} | Matching: {gp.total_items:,}"
        else:
            ref_pos, err = _safe_resolve(backend, reference_id)
            if err or ref_pos is None:
                return [], err or "Invalid reference galaxy."
            gp = backend.grid_gen.build_similarity_grid(
                reference=ref_pos, method=sim_method, page=int(page), page_size=int(page_size), filters=flt
            )
            title = f"SIMILARITY GRID ({METHOD_LABELS[sim_method]}) | Query: {gp.reference_galaxy_id} | Page {gp.page}/{gp.total_pages}"

        pairs = backend.grid_gen.load_page_images(gp)
        gallery_items = [(im, item.caption) for im, item in pairs]
        return gallery_items, f"**{title}**"
    except Exception as exc:  # noqa: BLE001
        return [], f"Error building grid: {exc}"


def cb_search_and_inspect(query_text: str):
    backend = get_backend()
    hits = backend.grid_gen.search_galaxy_ids(query_text, limit=15)
    if hits.empty:
        return None, "No matching galaxies found.", pd.DataFrame()
    first = hits.iloc[0]
    im, meta = backend.store.get_record(row_index=int(first["row_index"]))
    meta_md = "\n".join(f"- **{k}:** `{v}`" for k, v in meta.items())
    cols = [c for c in ["row_index", "galaxy_id", "simulation", "snapshot", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i", "flag_sersic_i"] if c in hits.columns]
    return im, f"### Selected Galaxy\n{meta_md}", hits[cols]


def cb_feature_lab(query_text: str):
    backend = get_backend()
    pos, err = _safe_resolve(backend, query_text)
    if err or pos is None:
        return None, err or "Invalid galaxy."

    im, meta = backend.store.get_record(row_index=pos)
    col_vec = backend.engine.features["colour"][pos]
    cnn_vec = backend.engine.features["cnn"][pos]
    gray_sqrt, mag, ang = compute_gradients(im, apply_sqrt=True)
    _, hog_img = extract_hog_vector(im, visualize=True)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), facecolor=DARK_BG)
    fig.suptitle(
        f"Feature Laboratory — {meta['galaxy_id']} (n_g={meta['sersic_n_g']:.2f}, n_i={meta['sersic_n_i']:.2f})",
        color=TEXT_COLOR, fontsize=13, fontweight="bold", y=0.98,
    )
    axes[0, 0].imshow(im)
    axes[0, 0].set_title("Original RGB (128×128)", color=TEXT_COLOR)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    axes[0, 1].imshow(mag, cmap="magma")
    axes[0, 1].set_title("Gradient Magnitude (√-Luminance)", color=TEXT_COLOR)
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    axes[0, 2].imshow(hog_img, cmap="viridis")
    axes[0, 2].set_title("HOG Structural Cells", color=TEXT_COLOR)
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])

    # RGB histogram slice (first 96 dims: 3×32)
    x_rgb = np.arange(32)
    for c, hex_c, lbl in [(0, "#F87171", "R"), (1, "#34D399", "G"), (2, "#60A5FA", "B")]:
        axes[1, 0].plot(x_rgb, col_vec[c * 32 : (c + 1) * 32], color=hex_c, linewidth=1.6, label=lbl)
    axes[1, 0].set_title("Sky-Masked RGB Histogram (96 dims)")
    axes[1, 0].set_xlabel("Bin"); axes[1, 0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, ncol=3, fontsize=8)
    _apply_dark_style(axes[1, 0])

    # HSV slice (dims 96:144: 3×16)
    x_hsv = np.arange(16)
    for c, hex_c, lbl in [(0, "#FBBF24", "H"), (1, "#F472B6", "S"), (2, "#CBD5E1", "V")]:
        axes[1, 1].plot(x_hsv, col_vec[96 + c * 16 : 96 + (c + 1) * 16], color=hex_c, linewidth=1.6, label=lbl)
    axes[1, 1].set_title("Sky-Masked HSV Histogram (48 dims)")
    axes[1, 1].set_xlabel("Bin"); axes[1, 1].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, ncol=3, fontsize=8)
    _apply_dark_style(axes[1, 1])

    # ResNet18 embedding activations (first 128 dims)
    axes[1, 2].bar(np.arange(128), cnn_vec[:128], color=ACCENT_VIOLET, width=1.0, alpha=0.85)
    axes[1, 2].set_title("ResNet18 Embedding (dims 0–127 of 512)")
    axes[1, 2].set_xlabel("Embedding Dimension")
    _apply_dark_style(axes[1, 2])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, f"Displayed cached Colour (144-d), live HOG decomposition (1,568-d), and cached ResNet18 embedding (512-d) for **`{meta['galaxy_id']}`**."


def cb_similarity_search(query_text: str, top_k: int):
    backend = get_backend()
    pos, err = _safe_resolve(backend, query_text)
    if err or pos is None:
        return [], [], [], err or "Invalid galaxy.", pd.DataFrame(), None

    k = int(top_k)
    all_matches = backend.engine.query_all_methods(pos, top_k=k)
    galleries: dict[str, list] = {}
    export_rows: list[dict[str, Any]] = []

    for m in VALID_METHODS:
        g_list = []
        for match in all_matches[m]:
            im = backend.store.get_image(row_index=match.row_index)
            g_list.append((im, f"#{match.rank} cos={match.similarity:.3f}\n{match.galaxy_id}\nn_i={match.sersic_n_i:.2f}"))
            export_rows.append({
                "query_galaxy_id": str(backend.metadata.iloc[pos]["galaxy_id"]),
                "method": m,
                "rank": match.rank,
                "neighbour_galaxy_id": match.galaxy_id,
                "row_index": match.row_index,
                "cosine_similarity": round(match.similarity, 6),
                "sersic_n_g": round(match.sersic_n_g, 4),
                "sersic_n_i": round(match.sersic_n_i, 4),
            })
        galleries[m] = g_list

    ov = backend.engine.analyze_neighbour_overlap(pos, top_k=k)
    summary_md = (
        f"**Query:** `{ov['query_galaxy_id']}` (Top-{k})  \n"
        f"- **Colour ∩ HOG:** `{ov['pairwise']['colour_vs_hog']['common_count']}` (Jaccard `{ov['pairwise']['colour_vs_hog']['jaccard']}`)  \n"
        f"- **Colour ∩ CNN:** `{ov['pairwise']['colour_vs_cnn']['common_count']}` (Jaccard `{ov['pairwise']['colour_vs_cnn']['jaccard']}`)  \n"
        f"- **HOG ∩ CNN:** `{ov['pairwise']['hog_vs_cnn']['common_count']}` (Jaccard `{ov['pairwise']['hog_vs_cnn']['jaccard']}`)  \n"
        f"- **Common to all 3:** `{ov['all_three_common_count']}`"
    )
    df_export = pd.DataFrame(export_rows)
    out_csv = CONFIG.paths.exports_dir / f"similarity_search_row{pos}_top{k}.csv"
    df_export.to_csv(out_csv, index=False, encoding="utf-8")

    return galleries["colour"], galleries["hog"], galleries["cnn"], summary_md, df_export.head(30), str(out_csv)


def cb_gsda_inspect(query_text: str, mode: str, top_k: int):
    backend = get_backend()
    pos, err = _safe_resolve(backend, query_text)
    if err or pos is None:
        return None, err or "Invalid galaxy.", pd.DataFrame()

    res = compute_gsds_for_galaxy(
        backend.engine,
        pos,
        mode=mode,
        top_k=int(top_k),
        pool_indices=backend.gsds_pool if mode == "shared_pool" else None,
    )
    mat = np.asarray(res["tau_matrix"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5.4, 4.4), facecolor=DARK_BG)
    im = ax.imshow(mat, cmap="magma", vmin=-0.5, vmax=1.0)
    labels = ["Colour", "HOG", "CNN"]
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, color=MUTED_TEXT)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, color=MUTED_TEXT)
    ax.set_title(f"Kendall τ_b Matrix | GSDS = {res['gsds']:.4f}", color=TEXT_COLOR, fontsize=11.5)
    for r in range(3):
        for c in range(3):
            ax.text(c, r, f"{mat[r, c]:.3f}", ha="center", va="center",
                    color="black" if mat[r, c] > 0.6 else TEXT_COLOR, fontsize=10, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    fig.tight_layout()

    meta_row = backend.metadata.iloc[pos]
    md = (
        f"### GSDS Result — `{res['query_galaxy_id']}`\n"
        f"- **Mode:** `{mode}` (`{res['n_candidates']}` shared candidates)\n"
        f"- **GSDS:** **`{format_decimal(res['gsds'], 3)}`** *(0 = perfect agreement, 1 = uncorrelated, 1.33 = max 3-way conflict; full precision: `{res['gsds']:.8f}`)*\n"
        f"- **τ(Colour, HOG):** `{format_decimal(res['pairwise_tau']['colour_hog'], 3)}`\n"
        f"- **τ(Colour, CNN):** `{format_decimal(res['pairwise_tau']['colour_cnn'], 3)}`\n"
        f"- **τ(HOG, CNN):** `{format_decimal(res['pairwise_tau']['hog_cnn'], 3)}`\n"
        f"- **Sérsic indices:** `n_g = {format_decimal(meta_row['sersic_n_g'], 2)}`, `n_i = {format_decimal(meta_row['sersic_n_i'], 2)}`, `S/N_i = {format_decimal(meta_row['sn_per_pixel_i'], 1)}`"
    )
    tbl = pd.DataFrame([
        {"Pair": "Colour vs HOG", "Kendall τ_b": format_decimal(res["pairwise_tau"]["colour_hog"], 3), "Disagreement (1-τ)": format_decimal(res["pairwise_disagreement"]["colour_hog"], 3)},
        {"Pair": "Colour vs CNN", "Kendall τ_b": format_decimal(res["pairwise_tau"]["colour_cnn"], 3), "Disagreement (1-τ)": format_decimal(res["pairwise_disagreement"]["colour_cnn"], 3)},
        {"Pair": "HOG vs CNN", "Kendall τ_b": format_decimal(res["pairwise_tau"]["hog_cnn"], 3), "Disagreement (1-τ)": format_decimal(res["pairwise_disagreement"]["hog_cnn"], 3)},
    ])
    return fig, md, tbl


def cb_clustering_plot(method: str, projection: str, colour_by: str):
    backend = get_backend()
    df = backend.clustering_df
    if df.empty:
        return None
    x_col = f"{projection}1_{method}"
    y_col = f"{projection}2_{method}"
    plot_df = df.copy()
    if colour_by == "Cluster":
        plot_df["color_val"] = "C" + plot_df[f"cluster_{method}"].astype(str)
    else:
        plot_df = plot_df[plot_df["clean_sersic"]].copy()
        plot_df["color_val"] = np.log10(np.clip(plot_df["sersic_n_i"], 0.1, 20.0))

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color="color_val",
        hover_data=["galaxy_id", "simulation", "snapshot", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i"],
        title=f"{METHOD_LABELS[method]} — {projection.upper()} coloured by {colour_by} (n={len(plot_df):,})",
        template="plotly_dark",
        opacity=0.75,
        color_continuous_scale="Plasma" if colour_by != "Cluster" else None,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, height=520)
    return fig


def cb_sersic_profile(n_value: float):
    r = np.linspace(0.02, 5.0, 400)
    bn = float(sersic_b_n(n_value))
    prof = sersic_intensity(r, n_value)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), facecolor=DARK_BG)
    fig.suptitle(f"Interactive Sérsic Profile — n = {n_value:.2f}, exact b_n = {bn:.4f}", color=TEXT_COLOR, fontsize=12.5, fontweight="bold")
    axes[0].plot(r, prof, color=ACCENT_BLUE, linewidth=2.2, label=f"n = {n_value:.2f}")
    axes[0].plot(r, sersic_intensity(r, 1.0), color=ACCENT_EMERALD, linestyle="--", linewidth=1.2, alpha=0.8, label="Ref: n=1.0 (Disk)")
    axes[0].plot(r, sersic_intensity(r, 4.0), color=ACCENT_ROSE, linestyle=":", linewidth=1.3, alpha=0.8, label="Ref: n=4.0 (Elliptical)")
    axes[0].set_ylim(0, 6.0); axes[0].set_xlabel("r / R_e"); axes[0].set_ylabel("I(r) / I_e")
    axes[0].set_title("Linear Scale"); axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8)
    _apply_dark_style(axes[0])

    axes[1].plot(r, prof, color=ACCENT_VIOLET, linewidth=2.2)
    axes[1].set_yscale("log"); axes[1].set_xlabel("r / R_e"); axes[1].set_ylabel("log10 [I(r)/I_e]")
    axes[1].set_title("Logarithmic Scale")
    _apply_dark_style(axes[1])
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def build_gradio_app() -> gr.Blocks:
    """Construct the complete 8-section COSMICVISION AI Gradio Blocks app."""
    backend = get_backend()
    sims = ["All"] + backend.grid_gen.available_simulations()
    snaps = ["All"] + [str(s) for s in backend.grid_gen.available_snapshots()]
    dec_map = {"gsds_pool": 3, "gsds_union": 3, "sersic_n_g": 2, "sersic_n_i": 2, "sn_per_pixel_i": 1}
    top_hi_df = (
        format_dataframe_for_display(
            backend.gsds_df.nlargest(10, "gsds_pool")[["row_index", "galaxy_id", "gsds_pool", "gsds_union", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i"]],
            decimal_cols=dec_map,
        )
        if not backend.gsds_df.empty
        else pd.DataFrame()
    )
    top_lo_df = (
        format_dataframe_for_display(
            backend.gsds_df.nsmallest(10, "gsds_pool")[["row_index", "galaxy_id", "gsds_pool", "gsds_union", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i"]],
            decimal_cols=dec_map,
        )
        if not backend.gsds_df.empty
        else pd.DataFrame()
    )
    fdr_display_df, fdr_raw_df = format_fdr_table_for_display(backend.physics_summary.get("fdr_hypothesis_table", []))
    findings_list = build_research_findings(CONFIG)
    findings_md = "\n\n---\n\n".join(render_finding_markdown(f) for f in findings_list)

    with gr.Blocks(title="COSMICVISION AI — The Galaxy Perception & Discovery Observatory") as demo:
        gr.HTML(
            """
            <div id="cv-banner">
                <h1>🌌 COSMICVISION AI</h1>
                <p>The Galaxy Perception &amp; Discovery Observatory — IllustrisTNG / SKIRT / SDSS (42,998 Galaxies • CPU-Only Research Platform)</p>
            </div>
            """
        )

        with gr.Tabs():
            # 1. DASHBOARD
            with gr.Tab("1. Dashboard"):
                gr.Markdown(
                    """
                    ### Central Research Question
                    > *Can different AI-based visual representations identify meaningful patterns in galaxy morphology, and how do disagreements between these representations relate to astrophysical structural measurements?*

                    | Metric | Verified Value |
                    | :--- | :--- |
                    | Dataset | `HITS-AIN/IllustrisTNG_SKIRT_SDSS` (`train` split, PyArrow Parquet fallback preserving all 12 columns) |
                    | Total Galaxies | **`42,998`** (100% `128×128` RGB PNG, `0` invalid images, `42,998` unique IDs) |
                    | Clean Unflagged Sérsic Fits | **`41,988`** (`1,010` flagged or `-99.0` sentinel rows preserved in `metadata.csv`) |
                    | Feature Caches | Colour (`144`-d, `23.6 MB`) • HOG (`1,568`-d, `257.2 MB`) • ResNet18 CPU (`512`-d, `84.0 MB`) |
                    | Global GSDS (Pool `n=500`) | Mean **`0.72 ± 0.151`** (`τ_CH=0.244`, `τ_CCNN=0.344`, `τ_HCNN=0.252`) |
                    | Headline Discovery | Disk-like (`n_i < 1.5`) median GSDS **`0.762`** vs. Bulge-like (`n_i ≥ 2.5`) **`0.623`** (`p = 3.38 × 10⁻¹³`) |
                    """
                )
                with gr.Row():
                    p = _fig_path_if_exists("outputs/figures/mod01_random_galaxy_sample_grid.png")
                    if p:
                        gr.Image(value=p, label="Dataset Sample Grid (Seed=42)", interactive=False)
                    p2 = _fig_path_if_exists("outputs/figures/mod07_high_vs_low_disagreement_galaxies.png")
                    if p2:
                        gr.Image(value=p2, label="High- vs. Low-Disagreement Galaxies (GSDA)", interactive=False)

            # 2. GALAXY EXPLORER
            with gr.Tab("2. Galaxy Explorer"):
                with gr.Row():
                    exp_mode = gr.Radio(["Original", "Random", "Similarity"], value="Original", label="Grid Arrangement")
                    exp_seed = gr.Number(value=42, precision=0, label="Random Seed")
                    exp_ref = gr.Textbox(value="3899", label="Reference Galaxy ID or Row Index (Similarity)")
                    exp_method = gr.Dropdown(list(VALID_METHODS), value="cnn", label="Similarity Method")
                with gr.Row():
                    exp_sim = gr.Dropdown(sims, value="All", label="Simulation")
                    exp_snap = gr.Dropdown(snaps, value="All", label="Snapshot")
                    exp_nmin = gr.Number(value=0.0, label="Min n_i")
                    exp_nmax = gr.Number(value=20.0, label="Max n_i")
                    exp_clean = gr.Checkbox(value=False, label="Clean Sérsic only")
                    exp_page = gr.Number(value=1, precision=0, label="Page")
                    exp_psize = gr.Slider(8, 30, value=20, step=4, label="Page Size")
                exp_btn = gr.Button("Render Grid", variant="primary")
                exp_status = gr.Markdown()
                exp_gallery = gr.Gallery(label="Galaxy Grid", columns=5, height=540, object_fit="contain")
                exp_btn.click(
                    cb_explore_grid,
                    inputs=[exp_mode, exp_seed, exp_ref, exp_method, exp_sim, exp_snap, exp_nmin, exp_nmax, exp_clean, exp_page, exp_psize],
                    outputs=[exp_gallery, exp_status],
                )
                gr.Markdown("### Search & Inspect Galaxy Metadata")
                with gr.Row():
                    srch_box = gr.Textbox(value="Illustris-1_s131_id533307", label="Search by galaxy_id, subhalo_id, or row_index")
                    srch_btn = gr.Button("Search & Inspect")
                with gr.Row():
                    srch_img = gr.Image(label="Selected Galaxy", height=220, interactive=False)
                    srch_meta = gr.Markdown()
                srch_tbl = gr.Dataframe(label="Matching Records", interactive=False)
                srch_btn.click(cb_search_and_inspect, inputs=[srch_box], outputs=[srch_img, srch_meta, srch_tbl])

            # 3. FEATURE LABORATORY
            with gr.Tab("3. Feature Laboratory"):
                gr.Markdown("Inspect Colour (sky-masked RGB+HSV), HOG structural gradients, and ResNet18 CPU embeddings for any galaxy.")
                with gr.Row():
                    fl_input = gr.Textbox(value="3899", label="Galaxy ID or Row Index")
                    fl_btn = gr.Button("Inspect Features", variant="primary")
                fl_status = gr.Markdown()
                fl_plot = gr.Plot(label="Multi-Modal Feature Decomposition")
                fl_btn.click(cb_feature_lab, inputs=[fl_input], outputs=[fl_plot, fl_status])

            # 4. SIMILARITY SEARCH
            with gr.Tab("4. Similarity Search"):
                with gr.Row():
                    ss_input = gr.Textbox(value="3899", label="Query Galaxy ID or Row Index")
                    ss_k = gr.Slider(4, 15, value=8, step=1, label="Top-K Neighbours")
                    ss_btn = gr.Button("Compare All 3 Methods", variant="primary")
                ss_summary = gr.Markdown()
                with gr.Row():
                    ss_col = gr.Gallery(label="Colour (RGB+HSV)", columns=4, height=300)
                    ss_hog = gr.Gallery(label="HOG Structure", columns=4, height=300)
                    ss_cnn = gr.Gallery(label="CNN (ResNet18)", columns=4, height=300)
                ss_file = gr.File(label="Exported Results CSV")
                ss_tbl = gr.Dataframe(label="Top Neighbours Preview", interactive=False)
                ss_btn.click(cb_similarity_search, inputs=[ss_input, ss_k], outputs=[ss_col, ss_hog, ss_cnn, ss_summary, ss_tbl, ss_file])

            # 5. DISAGREEMENT ATLAS (GSDA)
            with gr.Tab("5. Disagreement Atlas"):
                gr.Markdown("Compute live **GSDS(i) = (1/3) Σ (1 − τ_ab)** using Kendall's τ_b over a shared candidate set.")
                with gr.Row():
                    da_input = gr.Textbox(value="33758", label="Galaxy ID or Row Index (try 33758 = high GSDS, 18476 = low GSDS)")
                    da_mode = gr.Radio(["shared_pool", "union_top_k"], value="shared_pool", label="Comparison Mode")
                    da_k = gr.Slider(10, 40, value=25, step=5, label="K (for union_top_k)")
                    da_btn = gr.Button("Calculate GSDS", variant="primary")
                with gr.Row():
                    da_plot = gr.Plot(label="3×3 Kendall τ_b Agreement Matrix")
                    with gr.Column():
                        da_md = gr.Markdown()
                        da_tbl = gr.Dataframe(label="Pairwise Breakdown", interactive=False)
                da_btn.click(cb_gsda_inspect, inputs=[da_input, da_mode, da_k], outputs=[da_plot, da_md, da_tbl])
                with gr.Row():
                    gr.Dataframe(value=top_hi_df, label="Highest-GSDS Galaxies (Shared Pool, Module 7)", interactive=False)
                    gr.Dataframe(value=top_lo_df, label="Lowest-GSDS Galaxies (Shared Pool, Module 7)", interactive=False)
                p_gsda = _fig_path_if_exists("outputs/figures/mod07_gsds_distributions_and_tau_matrix.png")
                if p_gsda:
                    gr.Image(value=p_gsda, label="GSDA Distributions & Mean τ_b Matrix", interactive=False)

            # 6. CLUSTERING STUDIO
            with gr.Tab("6. Clustering Studio"):
                with gr.Row():
                    cl_method = gr.Dropdown(list(VALID_METHODS), value="cnn", label="Representation")
                    cl_proj = gr.Radio(["umap", "pca"], value="umap", label="Projection")
                    cl_color = gr.Radio(["Cluster", "log10(sersic_n_i)"], value="Cluster", label="Colour By")
                    cl_btn = gr.Button("Update Projection", variant="primary")
                cl_plot = gr.Plot(label="Interactive PCA / UMAP Explorer (n=3,000)")
                cl_btn.click(cb_clustering_plot, inputs=[cl_method, cl_proj, cl_color], outputs=[cl_plot])
                p_cl = _fig_path_if_exists("outputs/figures/mod09_cluster_sersic_analysis.png")
                if p_cl:
                    gr.Image(value=p_cl, label="Silhouette Sweep, Cluster Sizes & Sérsic Boxplots", interactive=False)

            # 7. PHYSICS LABORATORY
            with gr.Tab("7. Physics Laboratory"):
                gr.Markdown("### Interactive Sérsic Surface Brightness Profile: `I(r) = I_e exp{−b_n [(r/R_e)^(1/n) − 1]}`")
                ph_n = gr.Slider(0.3, 6.0, value=1.0, step=0.1, label="Sérsic Index (n)")
                ph_plot = gr.Plot(value=cb_sersic_profile(1.0), label="Theoretical Profile")
                ph_n.change(cb_sersic_profile, inputs=[ph_n], outputs=[ph_plot])
                with gr.Row():
                    pg1 = _fig_path_if_exists("outputs/figures/mod10_sersic_g_vs_i_analysis.png")
                    if pg1:
                        gr.Image(value=pg1, label="g- vs. i-band & Simulation Comparison", interactive=False)
                    pg2 = _fig_path_if_exists("outputs/figures/mod10_gsds_physics_correlations.png")
                    if pg2:
                        gr.Image(value=pg2, label="Physical Correlates of GSDS", interactive=False)
                if not fdr_display_df.empty:
                    gr.Markdown(
                        "**Note:** A **p-value** measures how surprising a result would be if there were truly no relationship. "
                        "Very small values (like `2.63 × 10⁻¹⁸`) provide strong statistical evidence against no relationship, not proof of causation. "
                        "**FDR-adjusted q-values** correct for running multiple tests at once to reduce false alarms."
                    )
                    gr.Dataframe(value=fdr_display_df, label="Benjamini-Hochberg FDR Hypothesis Tests (Scientific Notation)", interactive=False)
                    with gr.Accordion("View exact full-precision numerical values", open=False):
                        gr.Dataframe(value=fdr_raw_df, label="Raw Unformatted Values (Full Precision)", interactive=False)

            # 8. RESEARCH FINDINGS
            with gr.Tab("8. Research Findings"):
                gr.Markdown(
                    "### Research Findings\n\n---\n\n"
                    + findings_md
                )
                with gr.Row():
                    for rel in [
                        "outputs/figures/exp04_gsds_quartiles_physics.png",
                        "outputs/figures/exp05_downsampling_robustness.png",
                        "outputs/figures/exp06_feature_fusion_consistency.png",
                    ]:
                        fp = _fig_path_if_exists(rel)
                        if fp:
                            gr.Image(value=fp, label=Path(rel).name, interactive=False)

    return demo


def main() -> None:
    setup_logging(config=CONFIG)
    demo = build_gradio_app()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Base(),
        css=DARK_ASTRO_CSS,
    )


if __name__ == "__main__":
    main()
