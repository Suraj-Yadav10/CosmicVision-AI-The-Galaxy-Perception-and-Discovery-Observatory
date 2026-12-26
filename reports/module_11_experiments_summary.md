# Module 11: Six Reproducible Scientific Experiments Summary

> **Related guide:** See [README.md, Section 16: Six Research Experiments](../README.md#16-six-research-experiments) and [Section 17: Research Findings](../README.md#17-research-findings).

Every experiment below was run directly on real outputs from **`HITS-AIN/IllustrisTNG_SKIRT_SDSS`** using fixed seed `42` on CPU (`python -m experiments.run_all`, total runtime `1m35s`). All structured CSV and JSON outputs remain untouched under `outputs/experiment_results/`.

---

## Experiment 01: Nearest-Neighbour Ranking Comparison

- **Research question:** How closely do Colour, HOG, and ResNet18 agree when finding similar galaxies?
- **Hypothesis:** They agree moderately above random chance globally, with Colour and CNN highest, yet return mostly different exact Top-`K` neighbours.
- **Data & procedure:** Queried `250` random galaxies against all `42,998` records at `K ∈ {5, 10, 20, 50}` and computed Kendall's `τ_b` on a fixed `400`-galaxy pool.

| Metric | Colour vs. HOG | Colour vs. CNN | HOG vs. CNN | Random Chance |
| :--- | ---: | ---: | ---: | ---: |
| **Top-10 Overlap** | `0.48%` | `0.72%` | `1.08%` | `0.023%` |
| **Top-50 Overlap** | `1.12%` | `2.40%` | `2.43%` | `0.12%` |
| **Global Pool `τ_b`** | `0.244` | **`0.364`** | `0.262` | `0` |

- **What it means:** All three methods agree far more than guessing overall, yet still disagree on **more than `97%` of exact Top-50 neighbours**. Each focuses on different visual clues (palette vs. edges vs. texture).
- **Limitation:** `250`-query sample; exact Top-`K` overlap is sensitive to dense regions with near-ties.
- **Files:** `exp01_overlap_by_k.csv`, `exp01_result.json`, `outputs/figures/exp01_ranking_comparison.png`.

---

## Experiment 02: Unsupervised Visual Clusters vs. Sérsic Index

- **Research question:** Do `K = 6` visual clusters (formed with zero physics inputs) differ in measured Sérsic light concentration?
- **Hypothesis:** At least Colour and CNN clusters will show different `sersic_n_i` and `sersic_n_g` medians.
- **Data & procedure:** Reused Module 9's `3,000`-galaxy sample (`2,918` clean unflagged fits) and applied Kruskal-Wallis `H` tests with `ε²` effect size.

| Method | Kruskal-Wallis `H` (`n_i`) | `ε²` Effect Size (`n_i`) | `p`-value (`n_i`) |
| :--- | ---: | ---: | ---: |
| **Colour (RGB+HSV)** | `547.1` | **`0.186`** | `5.43 × 10⁻¹¹⁶` |
| **CNN (ResNet18)** | `419.6` | `0.142` | `1.80 × 10⁻⁸⁸` |
| **HOG Structure** | `293.5` | `0.099` | `2.50 × 10⁻⁶¹` |

- **What it means:** Very small `p`-values give strong statistical evidence that visual clusters separate flatter disks from compact bulges. Colour shows the strongest separation (`ε² = 0.186`). However, low cross-method ARI (`0.109 to 0.167`) shows each method draws different boundaries.
- **Limitation:** Fixed `K = 6` partitions a smooth continuous manifold, not discrete official Hubble classes.
- **Files:** `exp02_cluster_sersic_medians.csv`, `exp02_result.json`, `outputs/figures/exp02_clusters_vs_sersic.png`.

---

## Experiment 03: Visual Similarity vs. Structural Similarity

- **Research question:** Do visually similar galaxy pairs also have closer Sérsic indices (`|Δlog₁₀(n_i)|`)?
- **Hypothesis:** Higher cosine similarity corresponds to smaller structural distance, stronger within the same simulation.
- **Data & procedure:** Sampled `9,999` clean galaxy pairs, splitting same-simulation vs. cross-simulation pairs.

| Method | Spearman `ρ` (All Pairs) | What It Means |
| :--- | ---: | :--- |
| **Colour (RGB+HSV)** | **`−0.160`** | Visually closer pairs tend to have slightly closer `n_i`. |
| **CNN (ResNet18)** | **`−0.171`** | Slightly strongest negative trend among single methods here. |
| **HOG Structure** | `−0.073` | Weakest global trend (likely due to rotation sensitivity). |

- **What it means:** There is a consistent, statistically clear, but modest, tendency for visually similar galaxies to share closer light concentration. **Correlation does not prove causation.**
- **Limitation:** Random pairs are mostly dissimilar; does not control for tilt angle.
- **Files:** `exp03_correlations.csv`, `exp03_result.json`, `outputs/figures/exp03_visual_vs_structural.png`.

---

## Experiment 04: High GSDS vs. `|n_i − n_g|` and Absolute `n_i`

- **Research question:** Are high GSDS values linked to large green-vs-infrared Sérsic differences (`|n_i − n_g|`)?
- **Hypothesis:** Galaxies with larger `|n_i − n_g|` will exhibit higher disagreement.
- **Data & procedure:** Split `1,452` clean atlas galaxies into quartiles (`Q1` lowest to `Q4` highest `shared_pool` GSDS) and ran Mann-Whitney U tests (`Q4` vs. `Q1`).

| Variable Tested | Spearman `ρ` | `p`-value | `Q4` vs. `Q1` `p`-value | Supported? |
| :--- | ---: | ---: | ---: | :---: |
| **`|n_i − n_g|`** | `−0.034` | `0.196` | `0.546` | **No** (insufficient evidence) |
| **`sersic_n_i`** | **`−0.226`** | **`2.63 × 10⁻¹⁸`** | **`1.38 × 10⁻¹⁶`** | **Yes** (strong negative trend) |

- **What it means:** Our initial hypothesis about `|n_i − n_g|` was **not supported**. Disagreement instead tracks **overall galaxy shape (disk vs. bulge)**: smooth high-Sérsic ellipticals agree across AI views, whereas complex disks disagree more.
- **Limitation:** `1,452`-galaxy atlas sample; unmeasured properties (mass, dust, redshift) cannot be tested.
- **Files:** `exp04_gsds_quartiles.csv`, `exp04_result.json`, `outputs/figures/exp04_gsds_quartiles_physics.png`.

---

## Experiment 05: Image Downsampling Robustness

- **Research question:** How strongly does lowering image resolution (`128 → 64 → 32 → 16`) alter similarity rankings?
- **Hypothesis:** Colour histograms stay most stable; gradient and CNN methods degrade faster as blur increases.
- **Data & procedure:** Downsampled `200` galaxies to `{64, 32, 16}`, resized back to `128 × 128`, and measured Kendall's `τ_b` vs. native `128 × 128`.

| Effective Resolution | Colour `τ_b` | HOG `τ_b` | ResNet18 CNN `τ_b` |
| :--- | ---: | ---: | ---: |
| **`32 × 32`** | **`0.913`** | `0.748` | `0.695` |
| **`16 × 16`** | **`0.839`** | `0.661` | `0.481` |

- **What it means:** Colour barely changes under blurring because the overall palette stays similar. Interestingly, **ResNet18 degraded fastest below `64 × 64`**, even faster than coarse `16 × 16`-cell HOG.
- **Limitation:** `200`-galaxy subset; bicubic resizing introduces smoothing.
- **Files:** `exp05_downsampling_metrics.csv`, `exp05_result.json`, `outputs/figures/exp05_downsampling_robustness.png`.

---

## Experiment 06: Multi-Representation Feature Fusion

- **Research question:** Does blending Colour, HOG, and ResNet18 improve consistency and structural alignment?
- **Hypothesis:** Equal-weight 3-way fusion outperforms any single representation.
- **Data & procedure:** Tested 3 single methods, 3 pairwise blends, and 1 equal-weight 3-way fusion on `500` clean galaxies.

- **Winner (consensus across all 3 base methods):** **`Fusion (C+H+CNN)`** with mean **`τ_b = 0.594`**.
- **Winner (alignment with `|Δlog₁₀(n_i)|`):** **`Fusion (C+H+CNN)`** with Spearman **`ρ = −0.138`** (`95% CI [−0.158, −0.119]`).
- **What it means:** Averaging three complementary, lightweight views produces steadier and more structurally grounded rankings than trusting any single method alone.
- **Limitation:** Only equal weights were tested on `500` clean galaxies.
- **Files:** `exp06_fusion_comparison.csv`, `exp06_result.json`, `outputs/figures/exp06_feature_fusion_consistency.png`.
