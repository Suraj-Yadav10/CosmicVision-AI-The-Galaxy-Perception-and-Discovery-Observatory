"""COSMICVISION AI — Multi-Page Streamlit Dashboard (Module 13).

The Galaxy Perception & Discovery Observatory.

Reuses the exact same `src/*` backend modules as `apps/gradio_app.py` with
`@st.cache_resource` singleton caching, lazy single-page image loading, and
dark astronomical styling.

Launch (PowerShell):
    streamlit run apps/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run apps/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CONFIG, configure_cpu_execution, ensure_directories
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
from src.physics_analysis import sersic_b_n, sersic_intensity
from src.similarity_engine import METHOD_LABELS, VALID_METHODS, SimilarityEngine

# ---------------------------------------------------------------------------
# Page Config & Dark Astronomy Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="COSMICVISION AI — Galaxy Observatory",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_BG = "#070B18"
PANEL_BG = "#0E162B"

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 12% 8%, #101936 0%, #050814 58%, #03050d 100%);
        color: #E6ECF7;
    }
    section[data-testid="stSidebar"] {
        background-color: #080D1D;
        border-right: 1px solid #1E2942;
    }
    .cv-hero {
        background: linear-gradient(120deg, rgba(56,189,248,0.14), rgba(167,139,250,0.14));
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 16px;
    }
    .cv-hero h1 { margin: 0; font-size: 2.0rem; color: #F8FAFC; letter-spacing: 0.03em; }
    .cv-hero p { margin: 4px 0 0 0; color: #94A3B8; font-size: 1.0rem; }
    div[data-testid="stMetric"] {
        background: rgba(14, 22, 43, 0.85);
        border: 1px solid #243252;
        border-radius: 10px;
        padding: 12px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Backend Resources (shared logic with Gradio)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Initializing CosmicVision AI backend (memory-mapped)...")
def load_backend() -> dict[str, Any]:
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
    grid_gen = GalaxyGridGenerator(similarity_engine=engine, config=CONFIG)
    rng = np.random.default_rng(CONFIG.random_seed)
    gsds_pool = np.sort(rng.choice(len(engine.metadata), size=500, replace=False))
    return {
        "engine": engine,
        "grid_gen": grid_gen,
        "store": grid_gen.store,
        "metadata": engine.metadata,
        "gsds_pool": gsds_pool,
    }


@st.cache_data(show_spinner=False)
def load_json_cached(rel_path: str) -> dict[str, Any]:
    p = CONFIG.paths.root / rel_path
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


@st.cache_data(show_spinner=False)
def load_csv_cached(rel_path: str) -> pd.DataFrame:
    p = CONFIG.paths.root / rel_path
    if p.is_file():
        return pd.read_csv(p)
    return pd.DataFrame()


def show_figure(rel_path: str, caption: str) -> None:
    p = CONFIG.paths.root / rel_path
    if p.is_file():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure not found yet: `{rel_path}`")


def resolve_or_warn(engine: SimilarityEngine, raw_query: str) -> int | None:
    q = str(raw_query or "").strip()
    if not q:
        st.warning("Enter a galaxy ID (e.g., `Illustris-1_s131_id533307`) or row index (e.g., `3899`).")
        return None
    try:
        return engine.resolve_index(q)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Galaxy not found: {exc}")
        return None


def render_page_home() -> None:
    st.markdown(
        """
        <div class="cv-hero">
            <h1>🌌 COSMICVISION AI</h1>
            <p>The Galaxy Perception &amp; Discovery Observatory — Exploring how Colour, HOG &amp; ResNet18 perceive 42,998 galaxies</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    phys = load_json_cached("outputs/experiment_results/mod10_physics_summary.json")
    gsda = load_json_cached("outputs/experiment_results/mod07_gsda_summary.json")
    pool_mean = gsda.get("atlas", {}).get("pool_stats", {}).get("mean", 0.0)
    clean_n = phys.get("clean_sersic_records", 41988)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Galaxies", format_scientific(42998), "128×128 RGB PNG")
    c2.metric("Clean Sérsic Fits", format_scientific(clean_n), "1,010 flagged/-99 preserved")
    c3.metric("Simulations", "3", "Illustris-1 • TNG100-1 • TNG50-1")
    c4.metric("Mean Global GSDS", format_decimal(pool_mean, 3), "Shared pool n=500")

    st.markdown("### Central Research Question")
    st.info(
        "Can different AI-based visual representations identify meaningful patterns in galaxy morphology, "
        "and how do disagreements between these representations relate to astrophysical structural measurements?"
    )

    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("outputs/figures/mod01_random_galaxy_sample_grid.png", "Random Galaxy Sample Grid (Seed = 42)")
    with col_b:
        show_figure("outputs/figures/mod07_high_vs_low_disagreement_galaxies.png", "High- vs. Low-Disagreement Galaxies (GSDA)")


def render_page_explorer(backend: dict[str, Any]) -> None:
    st.title("🔭 Dataset Explorer & Mandatory Grids")
    grid_gen: GalaxyGridGenerator = backend["grid_gen"]
    store = backend["store"]
    engine: SimilarityEngine = backend["engine"]

    c1, c2, c3, c4 = st.columns([1.4, 1, 1.5, 1])
    mode = c1.radio("Grid Arrangement", ["Original", "Random", "Similarity"], horizontal=True)
    seed = int(c2.number_input("Random Seed", value=int(st.session_state.get("cv_seed", 42)), step=1))
    if mode == "Random" and c2.button("Reshuffle"):
        seed = int(np.random.default_rng().integers(0, 999999))
        st.session_state["cv_seed"] = seed
    ref_query = c3.text_input("Reference Galaxy (Similarity)", value="3899")
    sim_method = c4.selectbox("Method", list(VALID_METHODS), index=2, format_func=lambda m: METHOD_LABELS[m])

    with st.expander("Filters & Pagination", expanded=True):
        f1, f2, f3, f4, f5 = st.columns([1.2, 1.0, 1.0, 1.0, 1.0])
        sim_choice = f1.selectbox("Simulation", ["All"] + grid_gen.available_simulations())
        snap_choice = f2.selectbox("Snapshot", ["All"] + [str(s) for s in grid_gen.available_snapshots()])
        n_min = float(f3.number_input("Min n_i", value=0.0, step=0.2))
        n_max = float(f4.number_input("Max n_i", value=20.0, step=1.0))
        clean_only = f5.checkbox("Clean Sérsic only", value=False)
        p1, p2 = st.columns(2)
        page = int(p1.number_input("Page", min_value=1, value=1, step=1))
        page_size = int(p2.slider("Galaxies per page", min_value=10, max_value=30, value=20, step=5))

    flt = GridFilter(
        simulations=(sim_choice,) if sim_choice != "All" else None,
        snapshots=(int(snap_choice),) if snap_choice != "All" else None,
        min_sersic_n_i=n_min if not clean_only or n_min > 0 else 0.001,
        max_sersic_n_i=n_max,
        clean_sersic_only=clean_only,
    )

    if mode == "Original":
        gp = grid_gen.build_original_grid(page=page, page_size=page_size, filters=flt)
        st.caption(f"**ORIGINAL GRID** — Page {gp.page}/{gp.total_pages} | Matching galaxies: **{gp.total_items:,}**")
    elif mode == "Random":
        gp = grid_gen.build_random_grid(seed=seed, page=page, page_size=page_size, filters=flt)
        st.caption(f"**RANDOM GRID (seed={gp.seed})** — Page {gp.page}/{gp.total_pages} | Matching galaxies: **{gp.total_items:,}**")
    else:
        pos = resolve_or_warn(engine, ref_query)
        if pos is None:
            return
        gp = grid_gen.build_similarity_grid(reference=pos, method=sim_method, page=page, page_size=page_size, filters=flt)
        st.caption(f"**SIMILARITY GRID ({METHOD_LABELS[sim_method]})** — Query: `{gp.reference_galaxy_id}` | Page {gp.page}/{gp.total_pages}")

    pairs = grid_gen.load_page_images(gp)
    cols_per_row = 5
    for r_start in range(0, len(pairs), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for col_obj, (im, item) in zip(row_cols, pairs[r_start : r_start + cols_per_row]):
            col_obj.image(im, caption=item.caption, width="stretch")

    st.divider()
    st.subheader("Search & Inspect Galaxy Metadata")
    srch = st.text_input("Search by `galaxy_id`, `subhalo_id`, or `row_index`", value="Illustris-1_s131_id533307")
    if srch.strip():
        hits = grid_gen.search_galaxy_ids(srch, limit=15)
        if hits.empty:
            st.warning("No matching galaxies found.")
        else:
            first = hits.iloc[0]
            im_s, meta_s = store.get_record(row_index=int(first["row_index"]))
            sc1, sc2 = st.columns([1, 2.5])
            sc1.image(im_s, caption=str(meta_s["galaxy_id"]), width=220)
            sc2.json(meta_s)
            st.dataframe(hits.drop(columns=["subhalo_key"], errors="ignore"), width="stretch")


def render_page_similarity(backend: dict[str, Any]) -> None:
    st.title("🔎 Multi-Method Similarity Search")
    engine: SimilarityEngine = backend["engine"]
    store = backend["store"]

    c1, c2 = st.columns([2, 1])
    query_txt = c1.text_input("Query Galaxy ID or Row Index", value="3899")
    top_k = int(c2.slider("Top-K Neighbours", 4, 12, 8))
    pos = resolve_or_warn(engine, query_txt)
    if pos is None:
        return

    q_im, q_meta = store.get_record(row_index=pos)
    hc1, hc2 = st.columns([1, 3])
    hc1.image(q_im, caption=f"QUERY: {q_meta['galaxy_id']}", width=180)
    ov = engine.analyze_neighbour_overlap(pos, top_k=top_k)
    hc2.markdown(
        f"**Metadata:** `{q_meta['simulation']}` • Snapshot `{q_meta['snapshot']}` • "
        f"`n_g = {q_meta['sersic_n_g']:.2f}` • `n_i = {q_meta['sersic_n_i']:.2f}` • `S/N_i = {q_meta['sn_per_pixel_i']:.1f}`\n\n"
        f"**Top-{top_k} Overlap:** Colour∩HOG = `{ov['pairwise']['colour_vs_hog']['common_count']}` "
        f"| Colour∩CNN = `{ov['pairwise']['colour_vs_cnn']['common_count']}` "
        f"| HOG∩CNN = `{ov['pairwise']['hog_vs_cnn']['common_count']}` "
        f"| All 3 = `{ov['all_three_common_count']}`"
    )

    all_matches = engine.query_all_methods(pos, top_k=top_k)
    export_rows: list[dict[str, Any]] = []
    for m in VALID_METHODS:
        st.subheader(METHOD_LABELS[m])
        cols = st.columns(min(top_k, 4))
        for i, match in enumerate(all_matches[m]):
            im_m = store.get_image(row_index=match.row_index)
            cols[i % len(cols)].image(
                im_m,
                caption=f"#{match.rank} cos={match.similarity:.3f} | n_i={match.sersic_n_i:.2f}",
                width="stretch",
            )
            export_rows.append({
                "query_galaxy_id": str(q_meta["galaxy_id"]),
                "method": m,
                "rank": match.rank,
                "neighbour_galaxy_id": match.galaxy_id,
                "row_index": match.row_index,
                "cosine_similarity": round(match.similarity, 6),
                "sersic_n_g": round(match.sersic_n_g, 4),
                "sersic_n_i": round(match.sersic_n_i, 4),
            })

    df_exp = pd.DataFrame(export_rows)
    st.download_button(
        "Download Similarity Results CSV",
        data=df_exp.to_csv(index=False).encode("utf-8"),
        file_name=f"similarity_row{pos}_top{top_k}.csv",
        mime="text/csv",
    )


def render_page_disagreement(backend: dict[str, Any]) -> None:
    st.title("🧭 Galaxy Similarity Disagreement Atlas (GSDA)")
    st.caption("GSDS(i) = (1/3) Σ (1 − τ_ab) using Kendall's τ_b over a shared candidate set (0 = perfect agreement, 1.0 = uncorrelated, 1.333 = max 3-way conflict).")

    engine: SimilarityEngine = backend["engine"]
    store = backend["store"]
    gsds_df = load_csv_cached("data/metadata/gsds_scores.csv")

    c1, c2, c3 = st.columns([2, 1.2, 1])
    query_txt = c1.text_input("Galaxy ID or Row Index (try `33758` = high GSDS, `18476` = low GSDS)", value="33758")
    mode = c2.radio("Mode", ["shared_pool", "union_top_k"], horizontal=True)
    top_k = int(c3.slider("K (union_top_k)", 10, 40, 25, step=5))

    pos = resolve_or_warn(engine, query_txt)
    if pos is not None:
        res = compute_gsds_for_galaxy(
            engine,
            pos,
            mode=mode,
            top_k=top_k,
            pool_indices=backend["gsds_pool"] if mode == "shared_pool" else None,
        )
        im_q, meta_q = store.get_record(row_index=pos)
        l1, l2, l3 = st.columns([1, 1.8, 1.4])
        l1.image(im_q, caption=f"{res['query_galaxy_id']}\nn_g={meta_q['sersic_n_g']:.2f} | n_i={meta_q['sersic_n_i']:.2f}", width=200)
        mat = np.asarray(res["tau_matrix"], dtype=np.float64)
        fig = go.Figure(
            data=go.Heatmap(
                z=mat, x=["Colour", "HOG", "CNN"], y=["Colour", "HOG", "CNN"],
                colorscale="Magma", zmin=-0.5, zmax=1.0,
                text=np.round(mat, 3), texttemplate="%{text}",
            )
        )
        fig.update_layout(
            title=f"Kendall τ_b Matrix | GSDS = {res['gsds']:.4f}",
            template="plotly_dark", paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, height=340,
        )
        l2.plotly_chart(fig, width="stretch")
        l3.metric("GSDS Score", format_decimal(res["gsds"], 3), f"{res['n_candidates']} shared candidates")
        l3.dataframe(
            pd.DataFrame([
                {"Pair": "Colour–HOG", "τ_b": format_decimal(res["pairwise_tau"]["colour_hog"], 3), "1−τ_b": format_decimal(res["pairwise_disagreement"]["colour_hog"], 3)},
                {"Pair": "Colour–CNN", "τ_b": format_decimal(res["pairwise_tau"]["colour_cnn"], 3), "1−τ_b": format_decimal(res["pairwise_disagreement"]["colour_cnn"], 3)},
                {"Pair": "HOG–CNN", "τ_b": format_decimal(res["pairwise_tau"]["hog_cnn"], 3), "1−τ_b": format_decimal(res["pairwise_disagreement"]["hog_cnn"], 3)},
            ]),
            width="stretch",
        )

    if not gsds_df.empty:
        t1, t2 = st.columns(2)
        cols = ["row_index", "galaxy_id", "gsds_pool", "gsds_union", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i"]
        dec_map = {"gsds_pool": 3, "gsds_union": 3, "sersic_n_g": 2, "sersic_n_i": 2, "sn_per_pixel_i": 1}
        t1.subheader("Highest-GSDS Galaxies (Global Pool)")
        t1.dataframe(format_dataframe_for_display(gsds_df.nlargest(10, "gsds_pool")[cols], decimal_cols=dec_map), width="stretch")
        t2.subheader("Lowest-GSDS Galaxies (Global Pool)")
        t2.dataframe(format_dataframe_for_display(gsds_df.nsmallest(10, "gsds_pool")[cols], decimal_cols=dec_map), width="stretch")

    show_figure("outputs/figures/mod07_gsds_distributions_and_tau_matrix.png", "GSDS Distributions & Mean 3×3 τ_b Agreement Matrix")


def render_page_clustering() -> None:
    st.title("🪐 Clustering & Dimensionality Reduction")
    st.caption("Unsupervised visual clusters reflect feature-space proximity and are not definitive astrophysical Hubble classes.")

    cl_df = load_csv_cached("data/metadata/clustering_sample.csv")
    if cl_df.empty:
        st.warning("Run Module 9 (`python -m src.clustering_engine`) first.")
        return

    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Representation", list(VALID_METHODS), index=2, format_func=lambda m: METHOD_LABELS[m])
    proj = c2.radio("Projection", ["umap", "pca"], horizontal=True)
    colour_by = c3.radio("Colour By", ["Cluster", "log10(sersic_n_i)"], horizontal=True)

    plot_df = cl_df.copy()
    if colour_by == "Cluster":
        plot_df["color_val"] = "C" + plot_df[f"cluster_{method}"].astype(str)
    else:
        plot_df = plot_df[plot_df["clean_sersic"]].copy()
        plot_df["color_val"] = np.log10(np.clip(plot_df["sersic_n_i"], 0.1, 20.0))

    fig = px.scatter(
        plot_df,
        x=f"{proj}1_{method}",
        y=f"{proj}2_{method}",
        color="color_val",
        hover_data=["galaxy_id", "simulation", "snapshot", "sersic_n_g", "sersic_n_i", "sn_per_pixel_i"],
        title=f"{METHOD_LABELS[method]} — {proj.upper()} ({colour_by}, n={len(plot_df):,})",
        template="plotly_dark",
        opacity=0.75,
        color_continuous_scale="Plasma" if colour_by != "Cluster" else None,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, height=560)
    st.plotly_chart(fig, width="stretch")

    show_figure("outputs/figures/mod09_cluster_sersic_analysis.png", "Silhouette Sweep, Cluster Sizes & Cluster-to-Sérsic Boxplots")


def render_page_physics() -> None:
    st.title("⚛️ Astrophysical Sérsic & Statistical Analysis")
    st.latex(r"I(r) = I_e \exp\!\left\{-b_n \left[\left(\frac{r}{R_e}\right)^{1/n} - 1\right]\right\}")

    n_val = float(st.slider("Explore Sérsic Index (n)", 0.3, 6.0, 1.0, step=0.1))
    bn = float(sersic_b_n(n_val))
    st.caption(f"Exact numerically solved $b_n = {bn:.5f}$ (`scipy.special.gammaincinv(2n, 0.5)`).")

    r = np.linspace(0.02, 5.0, 300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r, y=sersic_intensity(r, n_val), mode="lines", name=f"Selected n={n_val:.1f}", line=dict(width=3, color="#38BDF8")))
    fig.add_trace(go.Scatter(x=r, y=sersic_intensity(r, 1.0), mode="lines", name="Exponential disk (n=1)", line=dict(dash="dash", color="#34D399")))
    fig.add_trace(go.Scatter(x=r, y=sersic_intensity(r, 4.0), mode="lines", name="de Vaucouleurs (n=4)", line=dict(dash="dot", color="#FB7185")))
    fig.update_layout(
        title="Theoretical Sérsic Surface Brightness Profile (Log Y-Scale)",
        xaxis_title="Normalised Radius (r / R_e)", yaxis_title="I(r) / I_e", yaxis_type="log",
        template="plotly_dark", paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, height=380,
    )
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        show_figure("outputs/figures/mod10_sersic_g_vs_i_analysis.png", "g- vs. i-band Sérsic & Simulation Comparison")
    with c2:
        show_figure("outputs/figures/mod10_gsds_physics_correlations.png", "Physical Correlates of Global GSDS")

    phys = load_json_cached("outputs/experiment_results/mod10_physics_summary.json")
    fdr = phys.get("fdr_hypothesis_table", [])
    if fdr:
        st.subheader("Benjamini-Hochberg FDR Hypothesis Tests")
        st.caption(
            "**Note:** A **p-value** measures how surprising a pattern would be if there were truly no relationship. "
            "Very small p-values (written in scientific notation like `2.63 × 10⁻¹⁸`) mean strong statistical evidence against no relationship, not proof of causation. "
            "Because we ran many tests at once, **FDR (False Discovery Rate)** adjusts the p-values into **q-values** to reduce the chance of false alarms."
        )
        display_fdr, raw_fdr = format_fdr_table_for_display(fdr)
        st.dataframe(display_fdr, width="stretch")
        with st.expander("View exact full-precision numerical values (unformatted)"):
            st.dataframe(raw_fdr, width="stretch")
            st.download_button(
                "Download Full-Precision FDR Table (CSV)",
                data=raw_fdr.to_csv(index=False).encode("utf-8"),
                file_name="cosmicvision_fdr_full_precision.csv",
                mime="text/csv",
            )


def render_page_findings() -> None:
    st.title("📑 Research Findings")

    findings = build_research_findings(CONFIG)
    for finding in findings:
        st.markdown(render_finding_markdown(finding))
        with st.expander(f"Exact underlying values — {finding.title}"):
            st.json(finding.raw_details)
        st.divider()

    c1, c2, c3 = st.columns(3)
    with c1:
        show_figure("outputs/figures/exp04_gsds_quartiles_physics.png", "EXP 04: GSDS Quartiles vs. Physics")
    with c2:
        show_figure("outputs/figures/exp05_downsampling_robustness.png", "EXP 05: Downsampling Robustness")
    with c3:
        show_figure("outputs/figures/exp06_feature_fusion_consistency.png", "EXP 06: Multi-Feature Fusion")

    st.subheader("Key Limitations")
    st.markdown(
        "- Only verified columns from `HITS-AIN/IllustrisTNG_SKIRT_SDSS` were analyzed (no fabricated redshift, mass, stellar age, or SFR).\n"
        "- Pretrained ImageNet-1K ResNet18 embeddings exhibit domain shift on synthetic dark-background galaxy cutouts.\n"
        "- GSDS measures representational disagreement, not confirmed physical abnormality."
    )


def main() -> None:
    backend = load_backend()
    st.sidebar.markdown("## 🌌 COSMICVISION AI")
    st.sidebar.caption("The Galaxy Perception & Discovery Observatory")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Home",
            "Dataset Explorer",
            "Similarity Search",
            "Disagreement Atlas",
            "Clustering",
            "Physics Analysis",
            "Research Findings",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption("Dataset: `HITS-AIN/IllustrisTNG_SKIRT_SDSS` (42,998 galaxies) • CPU-only • Lazy loaded")

    if page == "Home":
        render_page_home()
    elif page == "Dataset Explorer":
        render_page_explorer(backend)
    elif page == "Similarity Search":
        render_page_similarity(backend)
    elif page == "Disagreement Atlas":
        render_page_disagreement(backend)
    elif page == "Clustering":
        render_page_clustering()
    elif page == "Physics Analysis":
        render_page_physics()
    else:
        render_page_findings()


if __name__ == "__main__":
    main()
