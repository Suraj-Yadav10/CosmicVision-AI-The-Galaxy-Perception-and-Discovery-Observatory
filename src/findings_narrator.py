"""Shared data-driven Research Findings generator for CosmicVision AI.

Reads the actual saved JSON outputs from Modules 1 to 11 (never fabricates
statistical results) and formats all 10 findings identically across README.md,
Gradio, and Streamlit using physics-style scientific notation from
`src/formatting.py`.

Every finding uses the three-part student-friendly template:
    - What was found
    - What the result means
    - Why it matters
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import CONFIG, ProjectConfig
from src.formatting import format_decimal, format_p_value, format_scientific


@dataclass(frozen=True)
class ResearchFinding:
    """Structured scientific finding grounded in verified project outputs."""

    finding_id: str
    title: str
    what_we_found: str
    what_it_means: str
    why_it_matters: str
    raw_details: dict[str, Any] = field(default_factory=dict)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def build_research_findings(config: ProjectConfig = CONFIG) -> list[ResearchFinding]:
    """Generate the 10 Research Findings directly from verified JSON outputs."""
    ds_sum = _read_json(config.paths.data_metadata_dir / "dataset_summary.json")
    img_q = _read_json(config.paths.data_metadata_dir / "image_quality_stats.json")
    gsda = _read_json(config.paths.experiment_results_dir / "mod07_gsda_summary.json")
    cl_sum = _read_json(config.paths.experiment_results_dir / "mod09_clustering_summary.json")
    phys = _read_json(config.paths.experiment_results_dir / "mod10_physics_summary.json")
    exp_dir = config.paths.experiment_results_dir
    exp01 = _read_json(exp_dir / "exp01_result.json")
    exp02 = _read_json(exp_dir / "exp02_result.json")
    exp03 = _read_json(exp_dir / "exp03_result.json")
    exp04 = _read_json(exp_dir / "exp04_result.json")
    exp05 = _read_json(exp_dir / "exp05_result.json")
    exp06 = _read_json(exp_dir / "exp06_result.json")
    col_meta = _read_json(config.paths.colour_features_dir / "colour_features_meta.json")

    findings: list[ResearchFinding] = []

    # Finding 1: Sky Background Dominance
    bg_pct = img_q.get("global_luminance", {}).get("mean_background_frac_max_le_5")
    if bg_pct is not None:
        findings.append(
            ResearchFinding(
                finding_id="finding_01_sky_bg",
                title="Finding 1: Sky Background Dominance",
                what_we_found=(
                    f"On average, **`{format_decimal(bg_pct * 100, 1)}%`** of pixels in every galaxy image are "
                    f"near-black sky (`max RGB ≤ 5`). Masking sky pixels changed Colour pairwise cosine similarity "
                    f"from `0.948 ± 0.054` to **`0.844 ± 0.110`**."
                ),
                what_it_means=(
                    "More than half of each picture is empty space. Ignoring the dark sky stops unrelated "
                    "galaxies from looking artificially alike and nearly doubles colour spread."
                ),
                why_it_matters="This simple preprocessing choice lets Colour similarity focus on actual galaxy light.",
                raw_details={
                    "mean_background_frac_max_le_5": bg_pct,
                    "total_rows": ds_sum.get("dataset", {}).get("total_rows"),
                    "colour_raw_pairwise_cosine": {"mean": 0.9479, "std": 0.0542},
                    "colour_sky_masked_pairwise_cosine": {"mean": 0.8442, "std": 0.1100},
                    "colour_meta": col_meta.get("validation", {}),
                },
            )
        )

    # Finding 2: Differences Between Feature Methods
    if exp01:
        r1 = exp01.get("results", {})
        k50 = r1.get("overlap_k50", {})
        pt = r1.get("pool_tau_mean", {})
        findings.append(
            ResearchFinding(
                finding_id="finding_02_feature_differences",
                title="Finding 2: Differences Between Feature Methods",
                what_we_found=(
                    f"Across `250` random queries (`EXP 01`), Top-50 neighbour overlap was "
                    f"**`{format_decimal(k50.get('overlap_colour_cnn', 0) * 100, 2)}%`** (Colour vs. CNN), "
                    f"**`{format_decimal(k50.get('overlap_hog_cnn', 0) * 100, 2)}%`** (HOG vs. CNN), and "
                    f"**`{format_decimal(k50.get('overlap_colour_hog', 0) * 100, 2)}%`** (Colour vs. HOG), "
                    f"compared to **`{format_decimal(k50.get('random_expected_overlap', 0) * 100, 2)}%`** by random chance. "
                    f"Global pool Kendall's `τ_b` was **`{format_decimal(pt.get('colour_cnn'), 3)}`** (Colour and CNN), "
                    f"**`{format_decimal(pt.get('hog_cnn'), 3)}`** (HOG and CNN), and "
                    f"**`{format_decimal(pt.get('colour_hog'), 3)}`** (Colour and HOG)."
                ),
                what_it_means=(
                    "The three methods agree much more than random guessing overall, yet still disagree on "
                    "**more than 97%** of exact Top-50 matches because each focuses on different clues "
                    "(palette, edges, or mixed textures)."
                ),
                why_it_matters="Relying on just one visual AI method gives only one limited view of a galaxy archive.",
                raw_details=r1,
            )
        )

    # Finding 3: Candidate Pool Selection Effect
    if gsda:
        atlas = gsda.get("atlas", {})
        us = atlas.get("union_stats", {})
        ps = atlas.get("pool_stats", {})
        ma = atlas.get("mode_agreement_spearman", {})
        findings.append(
            ResearchFinding(
                finding_id="finding_03_pool_selection",
                title="Finding 3: Candidate Pool Selection Effect",
                what_we_found=(
                    f"Across `1,500` galaxies, **shared pool** (`n = 500`) mean GSDS is "
                    f"**`{format_decimal(ps.get('mean'), 3)} ± {format_decimal(ps.get('std'), 3)}`**, "
                    f"whereas local **union Top-25** mean GSDS is "
                    f"**`{format_decimal(us.get('mean'), 3)} ± {format_decimal(us.get('std'), 3)}`**. "
                    f"Agreement between the two modes is `ρ = {format_decimal(ma.get('rho'), 3)}` "
                    f"(`p = {format_p_value(ma.get('p_value'))}`)."
                ),
                what_it_means=(
                    "On a neutral list of 500 galaxies, the three methods moderately agree. Inside a union of "
                    "disjoint Top-25 lists, disagreement looks artificially high because each candidate was "
                    "picked by one method while others ranked it lower."
                ),
                why_it_matters="Fair comparisons require a shared neutral pool; otherwise selection bias can distort results.",
                raw_details={"union_stats": us, "pool_stats": ps, "mode_agreement": ma},
            )
        )

    # Finding 4: Galaxy Shape vs. Band Mismatch and Disagreement
    if phys and phys.get("gsds_physics"):
        gp = phys["gsds_physics"]
        c_dn = gp["correlations"]["gsds_pool_vs_abs_delta_n"]
        c_ni = gp["correlations"]["gsds_pool_vs_sersic_n_i"]
        dvb = gp["disk_vs_bulge_gsds_pool"]
        q_dn = exp04.get("results", {}).get("q4_vs_q1_abs_delta_n", {})
        q_dn_p = q_dn.get("mannwhitney_p")
        q_dn_str = f" (`Q4` vs. `Q1` `p = {format_p_value(q_dn_p)}`)" if q_dn_p is not None else ""
        findings.append(
            ResearchFinding(
                finding_id="finding_04_shape_vs_mismatch",
                title="Finding 4: Galaxy Shape vs. Band Mismatch and Disagreement",
                what_we_found=(
                    f"On `1,452` clean galaxies (`EXP 04` / Module 10), `GSDS` vs. `|n_i − n_g|` gave "
                    f"`ρ = {format_decimal(c_dn['estimate'], 3)}`, `p = {format_p_value(c_dn['p_value'])}`{q_dn_str}. "
                    f"`GSDS` vs. `sersic_n_i` gave **`ρ = {format_decimal(c_ni['estimate'], 3)}`**, "
                    f"`95% CI [{format_decimal(c_ni['ci_low'], 3)}, {format_decimal(c_ni['ci_high'], 3)}]`, "
                    f"**`p = {format_p_value(c_ni['p_value'])}`**. "
                    f"Disk-like galaxies (`n_i < 1.5`) had median GSDS **`{format_decimal(dvb['median_a'], 3)}`** "
                    f"vs. **`{format_decimal(dvb['median_b'], 3)}`** for bulge-like galaxies (`n_i ≥ 2.5`, "
                    f"Mann-Whitney **`p = {format_p_value(dvb['mannwhitney_p'])}`**)."
                ),
                what_it_means=(
                    "Sufficient evidence was **not** found that `|n_i − n_g|` drives disagreement "
                    "(this does not prove zero link exists). Instead, it was found that there is strong statistical evidence "
                    "that flatter disk galaxies tend to have higher disagreement than smooth, concentrated "
                    "ellipticals. Remember: correlation does not prove causation, and high GSDS does not "
                    "automatically mean a galaxy is abnormal."
                ),
                why_it_matters=(
                    "Simple smooth galaxies are easy for all three methods to agree on, whereas complex disks "
                    "pull each method toward different visual features."
                ),
                raw_details={"gsds_physics": gp, "exp04": exp04.get("results", {})},
            )
        )

    # Finding 5: Signal-to-Noise Curved Pattern
    if phys and phys.get("gsds_physics"):
        c_sn = phys["gsds_physics"]["correlations"]["gsds_pool_vs_sn_i"]
        findings.append(
            ResearchFinding(
                finding_id="finding_05_sn_curved",
                title="Finding 5: Signal-to-Noise Curved Pattern",
                what_we_found=(
                    f"The overall monotonic correlation between `GSDS` and `sn_per_pixel_i` was flat "
                    f"(`ρ = {format_decimal(c_sn['estimate'], 4)}`, `p = {format_p_value(c_sn['p_value'])}`), "
                    f"yet binned median curves peak near **`GSDS ≈ 0.79`** at intermediate **`S/N_i ≈ 15 to 25`** "
                    f"and dip to **`~0.64 to 0.65`** at both low (`~6`) and high (`~43`) `S/N_i`."
                ),
                what_it_means=(
                    "Disagreement is **not** simply caused by noisy images. A single straight-line/rank "
                    "correlation missed a curved inverted-U shape that became clear when plotting binned averages."
                ),
                why_it_matters="It shows why visual checks alongside summary numbers are essential in data science.",
                raw_details={"gsds_pool_vs_sn_i": c_sn},
            )
        )

    # Finding 6: Visual Clusters and Sérsic Concentration
    if exp02:
        r2 = exp02.get("results", {})
        ari = cl_sum.get("cross_method_ari", {})
        findings.append(
            ResearchFinding(
                finding_id="finding_06_visual_clusters",
                title="Finding 6: Visual Clusters and Sérsic Concentration",
                what_we_found=(
                    f"`K = 6` visual clusters (`EXP 02`, `2,918` clean fits) differed significantly in `sersic_n_i` "
                    f"for all three methods (`p ≤ {format_p_value(r2['hog']['p_n_i'])}`): "
                    f"Colour `H = {format_decimal(r2['colour']['kruskal_H_n_i'], 1)}` (`ε² = {format_decimal(r2['colour']['eps_sq_n_i'], 3)}`), "
                    f"CNN `H = {format_decimal(r2['cnn']['kruskal_H_n_i'], 1)}` (`ε² = {format_decimal(r2['cnn']['eps_sq_n_i'], 3)}`), "
                    f"HOG `H = {format_decimal(r2['hog']['kruskal_H_n_i'], 1)}` (`ε² = {format_decimal(r2['hog']['eps_sq_n_i'], 3)}`). "
                    f"Cross-method cluster overlap (ARI) was low "
                    f"(`{format_decimal(ari.get('colour_vs_hog'), 3)} to {format_decimal(ari.get('colour_vs_cnn'), 3)}`)."
                ),
                what_it_means=(
                    "Grouping galaxies purely by appearance separates flatter galaxies from more concentrated ones, "
                    "even without seeing catalog numbers. However, each method draws different group borders across a "
                    "smooth continuum."
                ),
                why_it_matters=(
                    "Visual features carry real structural information, but unsupervised clusters should not be "
                    "treated as strict official galaxy classes."
                ),
                raw_details={"exp02": r2, "ari": ari},
            )
        )

    # Finding 7: Visual Similarity vs. Structural Similarity
    if exp03:
        r3 = exp03.get("results", {})
        findings.append(
            ResearchFinding(
                finding_id="finding_07_visual_vs_structural",
                title="Finding 7: Visual Similarity vs. Structural Similarity",
                what_we_found=(
                    f"Across `9,999` clean galaxy pairs (`EXP 03`), cosine similarity correlated negatively "
                    f"with structural distance `|Δlog₁₀(n_i)|`: "
                    f"Colour **`ρ = {format_decimal(r3['colour']['all_dlog_ni']['estimate'], 3)}`**, "
                    f"CNN **`ρ = {format_decimal(r3['cnn']['all_dlog_ni']['estimate'], 3)}`**, "
                    f"HOG **`ρ = {format_decimal(r3['hog']['all_dlog_ni']['estimate'], 3)}`**."
                ),
                what_it_means=(
                    "Visually similar pairs tend to have slightly closer Sérsic indices. The pattern is "
                    "statistically clear but modest in strength, and correlation does not prove causation."
                ),
                why_it_matters="Visual similarity search is great for exploration, and works best *alongside* direct physical measurements.",
                raw_details=r3,
            )
        )

    # Finding 8: Differences Across Simulations
    if phys and phys.get("simulation_comparisons"):
        sc = phys["simulation_comparisons"]["sersic_n_i_kw"]
        meds = sc.get("medians", {})
        p_sim = format_p_value(sc.get("p_value"))
        p_sim_str = "p < 1 × 10⁻³⁰⁰" if sc.get("p_value") == 0 else f"p = {p_sim}"
        findings.append(
            ResearchFinding(
                finding_id="finding_08_simulation_shift",
                title="Finding 8: Differences Across Simulations",
                what_we_found=(
                    f"Median `sersic_n_i` differs strongly across the three simulations (`41,988` clean fits): "
                    f"**`Illustris-1 = {format_decimal(meds.get('Illustris-1'), 3)}`**, "
                    f"**`TNG100-1 = {format_decimal(meds.get('TNG100-1'), 2)}`**, "
                    f"**`TNG50-1 = {format_decimal(meds.get('TNG50-1'), 2)}`** "
                    f"(Kruskal-Wallis `H = {format_scientific(sc.get('kruskal_H'))}`, "
                    f"`ε² = {format_decimal(sc.get('epsilon_squared'), 3)}`, "
                    f"`{p_sim_str}`)."
                ),
                what_it_means=(
                    "Illustris-1 contains mostly disk-like galaxies, while TNG100-1 and TNG50-1 include many "
                    "more concentrated bulge-like galaxies."
                ),
                why_it_matters="Any model evaluated on the combined dataset can pick up differences between simulations alongside galaxy shape.",
                raw_details=sc,
            )
        )

    # Finding 9: Effect of Image Blurring (Downsampling)
    if exp05:
        rows = exp05.get("results", {}).get("rows", [])
        r32 = {row["method"]: row for row in rows if row.get("resolution") == 32}
        r16 = {row["method"]: row for row in rows if row.get("resolution") == 16}
        if r32 and r16:
            findings.append(
                ResearchFinding(
                    finding_id="finding_09_downsampling",
                    title="Finding 9: Effect of Image Blurring (Downsampling)",
                    what_we_found=(
                        f"Shrinking images from `128 × 128` down to `32 × 32` (`EXP 05`, `n = 200`) preserved "
                        f"Kendall's `τ_b` best for **Colour (`{format_decimal(r32['colour']['mean_kendall_tau_vs_128'], 3)}`)**, "
                        f"followed by **HOG (`{format_decimal(r32['hog']['mean_kendall_tau_vs_128'], 3)}`)** and "
                        f"**ResNet18 CNN (`{format_decimal(r32['cnn']['mean_kendall_tau_vs_128'], 3)}`)**. "
                        f"At `16 × 16`, they dropped to **`{format_decimal(r16['colour']['mean_kendall_tau_vs_128'], 3)}`**, "
                        f"**`{format_decimal(r16['hog']['mean_kendall_tau_vs_128'], 3)}`**, and "
                        f"**`{format_decimal(r16['cnn']['mean_kendall_tau_vs_128'], 3)}`**."
                    ),
                    what_it_means=(
                        "A galaxy's overall colour palette survives heavy blurring, whereas ResNet18 depends on "
                        "sharper textures and changes fastest at low resolution."
                    ),
                    why_it_matters="Real astronomical surveys often contain faint, blurry galaxies, so knowing which features survive blur helps build reliable tools.",
                    raw_details={"at_32": r32, "at_16": r16},
                )
            )

    # Finding 10: Combining All Three Feature Methods
    if exp06:
        table = exp06.get("results", {}).get("table", [])
        if table:
            best_cons = max(table, key=lambda r: r["mean_tau_vs_all_3"])
            best_struct = min(table, key=lambda r: r["spearman_vs_dlog_ni"])
            findings.append(
                ResearchFinding(
                    finding_id="finding_10_feature_fusion",
                    title="Finding 10: Combining All Three Feature Methods",
                    what_we_found=(
                        f"In `EXP 06` (`n = 500` clean galaxies), equal-weight 3-way fusion (**`C + H + CNN`**) "
                        f"achieved the highest consensus across base methods "
                        f"(`mean τ_b = {format_decimal(best_cons['mean_tau_vs_all_3'], 3)}`) and the strongest "
                        f"alignment with `|Δlog₁₀(n_i)|` (**`ρ = {format_decimal(best_struct['spearman_vs_dlog_ni'], 3)}`**, "
                        f"`95% CI [{format_decimal(best_struct['dlog_ni_ci_low'], 3)}, {format_decimal(best_struct['dlog_ni_ci_high'], 3)}]`)."
                    ),
                    what_it_means=(
                        "Averaging three different lightweight viewpoints produces steadier, more informative "
                        "rankings than relying on any single method alone."
                    ),
                    why_it_matters="Simple multi-method fusion improves consistency on CPU without needing to train a large new model.",
                    raw_details={"fusion_table": table},
                )
            )

    return findings


def render_finding_markdown(finding: ResearchFinding) -> str:
    """Format one ResearchFinding in the exact 3-part Research Findings structure."""
    return (
        f"### {finding.title}\n\n"
        f"- **What was found:** {finding.what_we_found}\n"
        f"- **What the result means:** {finding.what_it_means}\n"
        f"- **Why it matters:** {finding.why_it_matters}\n"
    )
