# CosmicVision AI: The Galaxy Perception and Discovery Observatory

**Author:** Suraj Yadav   
**Brief Report:** [REPORT.md](REPORT.md) | **Showcase Link:** [Youtue Link](https://youtu.be/krvIAf_buIY)  
**Dataset:** [HITS-AIN/IllustrisTNG_SKIRT_SDSS](https://huggingface.co/datasets/HITS-AIN/IllustrisTNG_SKIRT_SDSS) (`42,998` galaxies, `CC BY 4.0`)

**CosmicVision AI** is a Physics, Data Science, and Computer Vision project that explores **42,998** simulated galaxy images. It compares how three different AI methods decide which galaxies look similar, and tests how disagreements between those methods relate to measured galaxy structure. Everything runs locally on a Windows laptop with CPU processing and 8 GB of RAM.

---

## Table of Contents

1. [Project Introduction](#1-project-introduction)
2. [Project Objectives](#2-project-objectives)
3. [Main Research Question](#3-main-research-question)
4. [Dataset Description](#4-dataset-description)
5. [Why This Project Is Important](#5-why-this-project-is-important)
6. [Complete Project Workflow](#6-complete-project-workflow)
7. [Image Processing](#7-image-processing)
8. [Colour Histogram Features](#8-colour-histogram-features)
9. [HOG Features](#9-hog-features)
10. [CNN Features](#10-cnn-features)
11. [Similarity Search](#11-similarity-search)
12. [Galaxy Similarity Disagreement Atlas (GSDA)](#12-galaxy-similarity-disagreement-atlas-gsda)
13. [Galaxy Similarity Disagreement Score (GSDS)](#13-galaxy-similarity-disagreement-score-gsds)
14. [Physics Behind the Project](#14-physics-behind-the-project)
15. [Sérsic Index Explained](#15-sérsic-index-explained)
16. [Six Research Experiments](#16-six-research-experiments)
17. [Research Findings](#17-research-findings)
18. [Statistical Analysis](#18-statistical-analysis)
19. [Project Architecture](#19-project-architecture)
20. [Gradio Application](#20-gradio-application)
21. [Streamlit Application](#21-streamlit-application)
22. [Visual Outputs and Screenshots](#22-visual-outputs-and-screenshots)
23. [Installation and Setup](#23-installation-and-setup)
24. [How to Run the Project](#24-how-to-run-the-project)
25. [Limitations](#25-limitations)
26. [Conclusion](#26-conclusion)
27. [Possible Future Improvements](#27-possible-future-improvements)
- [AI Usage Disclosure](#ai-usage-disclosure)
- [Collaboration Disclosure](#collaboration-disclosure)
- [Citation and Attribution](#citation-and-attribution)

---

## 1. Project Introduction

Imagine showing thousands of galaxy pictures to three different observers:
- One observer notices **only colours** (blue, white, yellow, red).
- One observer notices **only outlines and edge directions**.
- One observer is a **deep learning model** trained on everyday photos that notices **mixed textures and patterns**.

All three observers look at the exact same galaxy, yet they often disagree about which other galaxies look most similar to it. **CosmicVision AI** turns that disagreement into something measurable and connects it back to real astrophysics measurements.

---

## 2. Project Objectives

1. Load, validate, and organise all `42,998` galaxy images with stable identifiers and verified metadata.
2. Build three CPU friendly image representations: **Colour histograms**, **HOG**, and pretrained **ResNet18 CNN**.
3. Create a fast, memory safe cosine similarity search engine with caching and deterministic tie breaking.
4. Build interactive **Original**, **Random**, and **Similarity** galaxy grids.
5. Propose and evaluate the **Galaxy Similarity Disagreement Score (GSDS)** inside the **Galaxy Similarity Disagreement Atlas (GSDA)**.
6. Compare AI similarity and disagreement against real **Sérsic index** physics measurements using careful statistics.
7. Run six reproducible scientific experiments and present results clearly in **Native Python**, **Gradio**, and **Streamlit**.

---

## 3. Main Research Question

> Can different AI based visual representations identify meaningful patterns in galaxy morphology, and how do disagreements between these representations relate to astrophysical structural measurements?

Instead of just sorting galaxies into fixed labels, this project asks *why* different AI views agree on some galaxies and clash on others.

---

## 4. Dataset Description

- **Hugging Face ID:** `HITS-AIN/IllustrisTNG_SKIRT_SDSS`
- **Source URL:** https://huggingface.co/datasets/HITS-AIN/IllustrisTNG_SKIRT_SDSS
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Version / Split:** `train` split, snapshot `74776d1788714b6a4537f74737e3debd84042c94`, single shard `train-00000-of-00001.parquet` (`453.71 MiB`)
- **Records:** **`42,998`** galaxies (every single record decoded cleanly with `0` invalid images)
- **Image Format:** `128 × 128` RGB PNG
- **Simulations:** `Illustris-1` (`25,319`), `TNG100-1` (`15,888`), and `TNG50-1` (`1,791`)

> **Important note:** These are **synthetic galaxy images** produced by running the SKIRT radiative transfer code on IllustrisTNG cosmological simulations, not direct telescope photographs.

### Upstream preprocessing (PEST pipeline)

Before publication on Hugging Face, the dataset creators combined four SDSS bands (`u, g, r, i`) with an arcsinh stretch, removed invalid or truncated objects, aligned each galaxy horizontally, kept near face on galaxies (axis ratio `≥ 0.5`), cropped to the centre `50%`, resized to `128 × 128`, applied a `3 × 3` Gaussian blur, applied a **circular mask**, and rescaled each image to `[0, 1]`.

### Verified metadata columns (all 12)

| Column | Type | Simple Meaning |
| :--- | :--- | :--- |
| `image` | PNG bytes | `128 × 128` RGB galaxy cutout |
| `simulation` | string | Simulation run (`Illustris-1`, `TNG100-1`, `TNG50-1`) |
| `snapshot` | int32 | Time step number inside the simulation |
| `subhalo_id` | int32 | Object ID inside that snapshot |
| `sersic_n_i` | float32 | Sérsic index in red/infrared `i` band |
| `sersic_n_g` | float32 | Sérsic index in green `g` band |
| `sn_per_pixel_i` | float32 | Signal to noise ratio in `i` band |
| `sn_per_pixel_g` | float32 | Signal to noise ratio in `g` band |
| `flag_i` | int32 | `i` band image quality flag (`0` = clean, `941` flagged) |
| `flag_g` | int32 | `g` band image quality flag (`0` = clean, `1,161` flagged) |
| `flag_sersic_i` | int32 | `i` band Sérsic fit flag (`0` = clean, `635` flagged) |
| `flag_sersic_g` | int32 | `g` band Sérsic fit flag (`0` = clean, `785` flagged) |

Every galaxy gets a stable ID combining simulation, snapshot, and subhalo ID (for example `Illustris-1_s131_id533307`), giving `42,998` unique IDs. The loader first calls `datasets.load_dataset("HITS-AIN/IllustrisTNG_SKIRT_SDSS")`, which hits a `CastError` because the upstream YAML declares only 6 columns instead of 12. It then falls back automatically to reading that exact cached official Parquet shard via PyArrow so all 12 columns are preserved without duplicating files.

### Data quality and redistribution

No rows were deleted. Although there are `0` formal `NaN` values, **`204` rows use `−99.0` as a missing value code** across the four scientific columns (all flagged with `flag_* == 1`). Physics tests filter strictly to the **`41,988`** clean, positive, unflagged fits. Raw dataset files are ignored in `.gitignore`; please download directly from Hugging Face using the instructions below.

---

## 5. Why This Project Is Important

Many machine learning tutorials treat one visual model as the only truth. In real scientific data analysis, different representations notice different things. Exploring where simple colour histograms, classical edge detectors, and deep neural networks *disagree* helps students understand both AI limitations and real galaxy physics. It also shows how much careful data cleaning, unbiased sampling, and visualisation choices matter before making claims.

---

## 6. Complete Project Workflow

```mermaid
flowchart LR
    A["Dataset<br/>42,998 Galaxies"] --> B["Image Processing<br/>Lazy Loading & Validation"]
    B --> C["3 Feature Extractors<br/>Colour / HOG / ResNet18"]
    C --> D["Cosine Similarity<br/>Chunked Top-K Search"]
    D --> E["GSDA & GSDS<br/>Disagreement Atlas"]
    D --> F["Grids & Clustering<br/>PCA / UMAP / K-Means"]
    E --> G["Physics & Statistics<br/>Sérsic, CI, FDR"]
    F --> G
    G --> H["6 Experiments<br/>Research Findings"]
    H --> I["Gradio, Streamlit<br/>& REPORT.md"]
```

1. **Dataset & Quality Check:** Verify schema, build stable IDs, spot `−99.0` sentinels, keep all rows.
2. **Image Processing:** Decode lazily in batches so all `42,998` images never fill RAM at once.
3. **Feature Extraction:** Convert each image into three compact numerical vectors and cache them as `float32` NumPy arrays.
4. **Similarity Search:** Find closest galaxies in chunked matrix math with cosine similarity.
5. **GSDA & GSDS:** Measure how strongly the three methods disagree when ranking the same candidate galaxies.
6. **Clustering & Physics:** Compare visual groups and disagreement scores against verified Sérsic measurements.
7. **Experiments & Apps:** Run six reproducible experiments and explore everything in **Gradio** and **Streamlit**.

---

## 7. Image Processing

Handled by `src/image_processor.py`, which loads images lazily straight from the cached Parquet shard without writing `42,998` duplicate PNG files to disk.

- **Validation:** confirms `128 × 128` RGB shape, pixel range, and valid decoding.
- **Sky background check:** measures how many pixels are near black (`max RGB ≤ 5`). Mean sky fraction is **`57.4%`** (largely due to the circular mask).
- **Channel correlations:** `r(R, G) = 0.947`, `r(G, B) = 0.936`, and `r(R, B) = 0.775`. Red and Blue vary most independently, separating bluer star forming disks from redder elliptical bulges.
- **Display stretch:** all `42,998` images contain at least one pixel scaled to `255` (due to per image min max normalisation). None have more than `1%` saturated pixels.
- **Original data preserved:** processing creates feature arrays and thumbnails on the fly without overwriting source pixels.

---

## 8. Colour Histogram Features

Implemented in `src/colour_extractor.py`, producing **`colour_features.npy`** (`42,998 × 144`, `float32`, **`23.62 MB`**).

- **What it is:** A count of how many galaxy pixels fall into each brightness bin across **RGB** (`3 × 32 = 96` values) and **HSV** (`3 × 16 = 48` values).
- **Why sky masking matters:** Before counting bins, pixels with `max RGB ≤ 5` are ignored. Without masking, bin `0` dominates every galaxy and makes unrelated galaxies look almost `95%` alike (`0.948 ± 0.054`). Masking widens the spread to **`0.844 ± 0.110`**, nearly doubling separation.
- **Normalisation:** Each vector is scaled to unit length (`L2 = 1`, max error `1.80 × 10⁻⁷`).
- **Strengths:** Fast (`4.18 ms/query`), tiny, rotation invariant, resilient to blur.
- **Limitation:** Ignores spatial layout, so a blue spiral and a blue blob can share nearly identical histograms.

---

## 9. HOG Features

Implemented in `src/hog_extractor.py` using `scikit-image`, producing **`hog_features.npy`** (`42,998 × 1,568`, `float32`, **`257.19 MB`**, memory mapped).

- **Full name:** Histogram of Oriented Gradients.
- **How it works:** Takes square root compressed grayscale luminance, splits the `128 × 128` image into `16 × 16` pixel cells, measures which direction brightness changes fastest inside each cell (`8` angle bins), and groups neighbouring cells into `2 × 2` blocks with `L2-Hys` normalisation.
- **Strengths:** Captures galaxy silhouette, tilt angle, elongation, and outer edges directly.
- **Limitation:** Sensitive to rotation and orientation, and slower to query (`23.43 ms/query`) than Colour.

---

## 10. CNN Features

Implemented in `src/cnn_extractor.py` using PyTorch on CPU, producing **`cnn_embeddings.npy`** (`42,998 × 512`, `float32`, **`83.98 MB`**, memory mapped).

- **What it is:** A pretrained **ResNet18** (`IMAGENET1K_V1`) network with its final classification layer removed. Running images in inference mode outputs a `512` number summary vector for each galaxy.
- **No training from scratch:** Keeps CPU extraction fast (`6m04s` total with batch size `16`) and repeatable on 8 GB RAM.
- **Domain shift limitation:** ResNet18 learned from everyday photographs (animals, cars, buildings), not astronomy cutouts. A read only diagnostic showed strong anisotropy (`‖μ‖₂ = 0.902`, `230/512` channels with `std < 0.01`, effective rank `16.96 / 512`). It is kept unchanged as an honest off the shelf baseline.

---

## 11. Similarity Search

Implemented in `src/similarity_engine.py`. Every feature vector has length `1`, so **cosine similarity** is simply their dot product:

$$\cos(\theta) = \mathbf{u} \cdot \mathbf{v}$$

- **`1.0`:** identical direction (most similar).
- **`0.0`:** perpendicular (unrelated).
- **Worked example:** `[0.8, 0.6] · [0.8, 0.6] = 1.0`, while `[0.8, 0.6] · [0.6, 0.8] = 0.96`.

To avoid building a `~7.4 GB` full similarity matrix, searches run in chunks of `8,192` rows, exclude the query galaxy itself, break ties deterministically, and cache repeated queries in memory (LRU cache).

### Grid arrangements

Both **Gradio** and **Streamlit** support all three required grid views in `src/grid_generator.py`:
- **Original grid:** keeps archive order with stable IDs and pagination.
- **Random grid:** shuffles with a reproducible seed so students can inspect fresh slices of the dataset.
- **Similarity grid:** places a chosen query galaxy first and orders matching galaxies by cosine similarity for any selected method (Colour, HOG, or ResNet18).

---

## 12. Galaxy Similarity Disagreement Atlas (GSDA)

**GSDA** is the project's analytical framework (`src/disagreement_atlas.py`) for comparing how Colour, HOG, and ResNet18 rank galaxies around each query.

For **`1,500`** sampled galaxies (`data/metadata/gsds_scores.csv`), GSDA compares two candidate pool modes:
1. **`shared_pool` (`n = 500` random neutral candidates):** Fair baseline used for physics correlations.
2. **`union_top_k` (union of each method's Top 25 favourites):** Tests local disagreement near the extreme similarity tail.

---

## 13. Galaxy Similarity Disagreement Score (GSDS)

Inside GSDA, this project proposes the **Galaxy Similarity Disagreement Score (GSDS)**:

$$\mathrm{GSDS}(i) = \frac{1}{3}\Bigl[\bigl(1 - \tau_{ch}(i)\bigr) + \bigl(1 - \tau_{cc}(i)\bigr) + \bigl(1 - \tau_{hc}(i)\bigr)\Bigr]$$

- **`i`:** query galaxy being analysed.
- **`τ_ab(i)`:** tie adjusted **Kendall's `τ_b`** rank correlation between methods `a` and `b` over the exact same candidate list (excluding query `i`).
- **Range:** Because three rankings cannot all be completely opposite at once, exact 3 way GSDS lies in **`[0, 4/3]` (`≈ 1.333`)**.
- **Worked example:** If all three methods rank candidates identically (`τ = 1, 1, 1`), `GSDS = 0`. If two agree and one is completely reversed (`τ = 1, −1, −1`), `GSDS = (0 + 2 + 2) / 3 = 1.333`. Random unrelated orders average near **`1.00`**.

> **Honest framing:** GSDS is a **proposed project metric**, not an established astrophysical measurement. A high GSDS means the three AI methods disagree, not that a galaxy is physically abnormal.

---

## 14. Physics Behind the Project

Galaxies come in many visual shapes: flat **disk galaxies** (often blue with spiral arms) and smooth round **elliptical galaxies** (often reddish with light tightly packed near the centre). Astronomers measure that brightness falloff using the **Sérsic profile**:

$$I(r) = I_e \exp\!\left\{ -b_n \left[ \left(\frac{r}{R_e}\right)^{1/n} - 1 \right] \right\}$$

- **`r`:** distance from the galaxy centre.
- **`R_e`:** **effective radius** enclosing half of the galaxy's total light.
- **`I_e`:** surface brightness at radius `R_e`.
- **`n`:** **Sérsic index** (controls how sharply brightness drops outward).
- **`b_n`:** exact scaling constant solved numerically using `scipy.special.gammaincinv(2n, 0.5)`.

---

## 15. Sérsic Index Explained

- **`n = 0.5` (`b_n = 0.693`):** Gaussian profile (very flat central peak, rapid outer cutoff).
- **`n = 1.0` (`b_n = 1.678`):** **Exponential disk** (typical spiral galaxy disk).
- **`n = 2.0` (`b_n = 3.672`):** Intermediate disk plus bulge.
- **`n = 4.0` (`b_n = 7.669`):** **de Vaucouleurs profile** (compact, smooth elliptical galaxy).

Across **`41,988`** clean unflagged fits, `n_g` (green light) and `n_i` (red/infrared light) correlate strongly (`ρ = 0.911`, `95% CI [0.906, 0.921]`), with median **`Δn = n_i − n_g = +0.055`** (redder light sits slightly closer to the centre).

---

## 16. Six Research Experiments

All six experiments run reproducibly with seed `42` (`python -m experiments.run_all`, `1m35s`).

| Exp | What It Tests | Key Verified Result | Why It Is Useful |
| :--- | :--- | :--- | :--- |
| **EXP 01** | Ranking agreement across Colour, HOG, CNN (`n = 250` queries) | Top 50 overlap: `2.40%` (`C∩CNN`), `2.43%` (`H∩CNN`), `1.12%` (`C∩H`) vs. `0.12%` random; pool `τ_b = 0.244 to 0.364` | Confirms the three methods see genuinely different clues. |
| **EXP 02** | Whether `K = 6` visual clusters differ in `sersic_n_i` (`n = 3,000`) | Kruskal-Wallis `p ≤ 2.5 × 10⁻⁶¹`; `ε²`: Colour `0.186` > CNN `0.142` > HOG `0.099` (ARI `0.109 to 0.167`) | Shows visual groups reflect real concentration differences. |
| **EXP 03** | Visual cosine similarity vs. `|Δlog₁₀ n_i|` (`n = 9,999` pairs) | Colour `ρ = −0.160`, CNN `−0.171`, HOG `−0.073` | Quantifies modest but clear visual and structural alignment. |
| **EXP 04** | Whether high GSDS tracks `|n_i − n_g|` vs. absolute `n_i` (`n = 1,452`) | `|n_i − n_g|`: `ρ = −0.034`, `p = 0.196` (no strong link). `n_i`: `ρ = −0.226`, **`p = 2.63 × 10⁻¹⁸`** | Tests and updates our core disagreement hypothesis honestly. |
| **EXP 05** | Downsampling robustness (`128 → 64 → 32 → 16`, `n = 200`) | At `32 × 32`, `τ_b`: Colour **`0.913`** > HOG `0.748` > CNN `0.695` (`16 × 16`: `0.839`, `0.661`, `0.481`) | Shows how blur affects each method. |
| **EXP 06** | Equal weight fusion (`C + H + CNN`, `n = 500` clean) | Best consensus (`τ_b = 0.594`) and best structural alignment (`ρ = −0.138`, `95% CI [−0.158, −0.119]`) | Shows blending simple views improves consistency. |

---

## 17. Research Findings

Every finding below is generated from verified project outputs and matches the **Research Findings** section in both **Gradio** and **Streamlit** (shared source: `src/findings_narrator.py`).

### Finding 1: Sky Background Dominance
- **What was found:** On average, **`57.4%`** of pixels in every galaxy image are near-black sky (`max RGB ≤ 5`). Masking sky pixels changed Colour pairwise cosine similarity from `0.948 ± 0.054` to **`0.844 ± 0.110`**.
- **What the result means:** More than half of each picture is empty space. Ignoring the dark sky stops unrelated galaxies from looking artificially alike and nearly doubles colour spread.
- **Why it matters:** This simple preprocessing choice lets Colour similarity focus on actual galaxy light.

### Finding 2: Differences Between Feature Methods
- **What was found:** Across `250` random queries (`EXP 01`), Top-50 neighbour overlap was **`2.40%`** (Colour vs. CNN), **`2.43%`** (HOG vs. CNN), and **`1.12%`** (Colour vs. HOG), compared to **`0.12%`** by random chance. Global pool Kendall's `τ_b` was **`0.364`** (Colour and CNN), **`0.262`** (HOG and CNN), and **`0.244`** (Colour and HOG).
- **What the result means:** The three methods agree much more than random guessing overall, yet still disagree on **more than 97%** of exact Top-50 matches because each focuses on different clues (palette, edges, or mixed textures).
- **Why it matters:** Relying on just one visual AI method gives only one limited view of a galaxy archive.

### Finding 3: Candidate Pool Selection Effect
- **What was found:** Across `1,500` galaxies, **shared pool** (`n = 500`) mean GSDS is **`0.720 ± 0.151`**, whereas local **union Top-25** mean GSDS is **`1.194 ± 0.026`**. Agreement between the two modes is `ρ = 0.153` (`p = 2.44 × 10⁻⁹`).
- **What the result means:** On a neutral list of 500 galaxies, the three methods moderately agree. Inside a union of disjoint Top-25 lists, disagreement looks artificially high because each candidate was picked by one method while others ranked it lower.
- **Why it matters:** Fair comparisons require a shared neutral pool; otherwise selection bias can distort results.

### Finding 4: Galaxy Shape vs. Band Mismatch and Disagreement
- **What was found:** On `1,452` clean galaxies (`EXP 04` / Module 10), `GSDS` vs. `|n_i − n_g|` gave `ρ = −0.034`, `p = 0.196` (`Q4` vs. `Q1` `p = 0.546`). `GSDS` vs. `sersic_n_i` gave **`ρ = −0.226`**, `95% CI [−0.274, −0.179]`, **`p = 2.63 × 10⁻¹⁸`**. Disk-like galaxies (`n_i < 1.5`) had median GSDS **`0.762`** vs. **`0.623`** for bulge-like galaxies (`n_i ≥ 2.5`, Mann-Whitney **`p = 3.38 × 10⁻¹³`**).
- **What the result means:** Sufficient evidence was **not** found that `|n_i − n_g|` drives disagreement (this does not prove zero link exists). Instead, it was found that there is strong statistical evidence that flatter disk galaxies tend to have higher disagreement than smooth, concentrated ellipticals. Remember: correlation does not prove causation, and high GSDS does not automatically mean a galaxy is abnormal.
- **Why it matters:** Simple smooth galaxies are easy for all three methods to agree on, whereas complex disks pull each method toward different visual features.

### Finding 5: Signal-to-Noise Curved Pattern
- **What was found:** The overall monotonic correlation between `GSDS` and `sn_per_pixel_i` was flat (`ρ = −0.0006`, `p = 0.981`), yet binned median curves peak near **`GSDS ≈ 0.79`** at intermediate **`S/N_i ≈ 15 to 25`** and dip to **`~0.64 to 0.65`** at both low (`~6`) and high (`~43`) `S/N_i`.
- **What the result means:** Disagreement is **not** simply caused by noisy images. A single straight-line/rank correlation missed a curved inverted-U shape that became clear when plotting binned averages.
- **Why it matters:** It shows why visual checks alongside summary numbers are essential in data science.

### Finding 6: Visual Clusters and Sérsic Concentration
- **What was found:** `K = 6` visual clusters (`EXP 02`, `2,918` clean fits) differed significantly in `sersic_n_i` for all three methods (`p ≤ 2.5 × 10⁻⁶¹`): Colour `H = 547.1` (`ε² = 0.186`), CNN `H = 419.6` (`ε² = 0.142`), HOG `H = 293.5` (`ε² = 0.099`). Cross-method cluster overlap (ARI) was low (`0.109 to 0.167`).
- **What the result means:** Grouping galaxies purely by appearance separates flatter galaxies from more concentrated ones, even without seeing catalog numbers. However, each method draws different group borders across a smooth continuum.
- **Why it matters:** Visual features carry real structural information, but unsupervised clusters should not be treated as strict official galaxy classes.

### Finding 7: Visual Similarity vs. Structural Similarity
- **What was found:** Across `9,999` clean galaxy pairs (`EXP 03`), cosine similarity correlated negatively with structural distance `|Δlog₁₀(n_i)|`: Colour **`ρ = −0.160`**, CNN **`ρ = −0.171`**, HOG **`ρ = −0.073`**.
- **What the result means:** Visually similar pairs tend to have slightly closer Sérsic indices. The pattern is statistically clear but modest in strength, and correlation does not prove causation.
- **Why it matters:** Visual similarity search is great for exploration, and works best *alongside* direct physical measurements.

### Finding 8: Differences Across Simulations
- **What was found:** Median `sersic_n_i` differs strongly across the three simulations (`41,988` clean fits): **`Illustris-1 = 0.714`**, **`TNG100-1 = 1.51`**, **`TNG50-1 = 2.13`** (Kruskal-Wallis `H = 1.7 × 10⁴`, `ε² = 0.406`, `p < 1 × 10⁻³⁰⁰`).
- **What the result means:** Illustris-1 contains mostly disk-like galaxies, while TNG100-1 and TNG50-1 include many more concentrated bulge-like galaxies.
- **Why it matters:** Any model evaluated on the combined dataset can pick up differences between simulations alongside galaxy shape.

### Finding 9: Effect of Image Blurring (Downsampling)
- **What was found:** Shrinking images from `128 × 128` down to `32 × 32` (`EXP 05`, `n = 200`) preserved Kendall's `τ_b` best for **Colour (`0.913`)**, followed by **HOG (`0.748`)** and **ResNet18 CNN (`0.695`)**. At `16 × 16`, they dropped to **`0.839`**, **`0.661`**, and **`0.481`**.
- **What the result means:** A galaxy's overall colour palette survives heavy blurring, whereas ResNet18 depends on sharper textures and changes fastest at low resolution.
- **Why it matters:** Real astronomical surveys often contain faint, blurry galaxies, so knowing which features survive blur helps build reliable tools.

### Finding 10: Combining All Three Feature Methods
- **What was found:** In `EXP 06` (`n = 500` clean galaxies), equal-weight 3-way fusion (**`C + H + CNN`**) achieved the highest consensus across base methods (`mean τ_b = 0.594`) and the strongest alignment with `|Δlog₁₀(n_i)|` (**`ρ = −0.138`**, `95% CI [−0.158, −0.119]`).
- **What the result means:** Averaging three different lightweight viewpoints produces steadier, more informative rankings than relying on any single method alone.
- **Why it matters:** Simple multi-method fusion improves consistency on CPU without needing to train a large new model.

---

## 18. Statistical Analysis

Implemented in `src/statistical_analysis.py` and `src/physics_analysis.py` (numbers formatted with `src/formatting.py` while keeping full precision in raw exports):

- **Spearman correlation (`ρ`):** checks whether two quantities tend to rise or fall together without assuming a straight line.
- **Kendall's `τ_b`:** compares how similarly two methods rank items while handling ties fairly.
- **Mann-Whitney U test:** compares medians between two groups (such as disk like vs. bulge like galaxies).
- **Kruskal-Wallis `H` test & `ε²`:** compares three or more groups (such as six clusters or three simulations).
- **Kolmogorov-Smirnov (KS) test:** checks whether two whole distributions differ in shape.
- **Bootstrap confidence intervals (95%):** resamples the data repeatedly to show uncertainty around estimates.
- **Benjamini-Hochberg FDR (`q` value):** adjusts raw `p` values when running multiple tests to cut down accidental false alarms.
- **Scientific notation:** tiny values like `0.00000000000000000263` are shown cleanly as **`2.63 × 10⁻¹⁸`**, while full raw precision remains untouched in backend exports.

---

## 19. Project Architecture

```text
VisualAI_MiniProject/
├── main.py                        # Unified CLI entry point (native Python workflow)
├── verify_environment.py          # Checks Python packages, RAM, CPU
├── download_dataset.py            # Module 1 dataset download & verification
├── requirements.txt               # Python dependencies
├── REPORT.md                      # Brief Visual Data Exploration Report
├── README.md                      # Main project guide (this file)
├── .gitignore                     # Excludes caches, venvs, raw data, secrets
│
├── src/
│   ├── config.py                  # Relative paths, seeds, CPU batch settings
│   ├── dataset_loader.py          # load_dataset() + PyArrow Parquet fallback
│   ├── metadata_manager.py        # Stable IDs, sentinel & flag audit
│   ├── data_validator.py          # Batch image validation & Module 1 plots
│   ├── image_processor.py         # Lazy image store, quality stats, thumbnails
│   ├── colour_extractor.py        # 144-d sky-masked RGB+HSV histograms
│   ├── hog_extractor.py           # 1,568-d HOG structural descriptors
│   ├── cnn_extractor.py           # 512-d pretrained ResNet18 CPU embeddings
│   ├── similarity_engine.py       # Chunked cosine search & LRU cache
│   ├── disagreement_atlas.py      # GSDA & GSDS (Kendall's τ_b)
│   ├── grid_generator.py          # Original, Random, Similarity grids
│   ├── clustering_engine.py       # PCA, UMAP, K-Means & silhouette sweep
│   ├── statistical_analysis.py    # Bootstrap CIs, Spearman, KW, MW, FDR
│   ├── physics_analysis.py        # Sérsic equations & physics correlations
│   ├── experiment_manager.py      # Shared JSON/CSV writer for EXP 01 to 06
│   ├── formatting.py              # Physics-style × 10⁻ⁿ display formatting
│   └── findings_narrator.py       # Shared Research Findings generator
│
├── experiments/                   # experiment_01.py through experiment_06.py + run_all.py
├── apps/
│   ├── gradio_app.py              # 8-tab Gradio observatory
│   └── streamlit_app.py           # 7-page Streamlit dashboard
├── tests/                         # 6 pytest suites (24 passing tests)
├── outputs/                       # figures/, experiment_results/, exports/
├── reports/                       # Module-level reports & final report
├── data/                          # Ignored local metadata & cache directories
├── features/                      # Ignored local .npy feature caches
└── notebooks/                     # Reserved for future exploration notebooks
```

---

## 20. Gradio Application

File: [apps/gradio_app.py](apps/gradio_app.py) (dark astronomy theme, 8 interactive tabs):
1. **Dashboard:** dataset overview, key metrics, and project summary.
2. **Galaxy Explorer:** Original, Random, and Similarity grids with filters, pagination, and ID search.
3. **Feature Laboratory:** side by side Colour, HOG, and ResNet18 visual breakdowns for any galaxy.
4. **Similarity Search:** Top K search with method selector and CSV export.
5. **Disagreement Atlas:** live GSDS calculator, pairwise `τ_b` breakdown, and common neighbour overlap.
6. **Clustering Studio:** interactive Plotly PCA/UMAP scatter plots coloured by cluster, simulation, or `n_i`.
7. **Physics Laboratory:** interactive Sérsic profile slider plus FDR hypothesis table (formatted and raw precision).
8. **Research Findings:** shared **Research Findings** generated directly from saved JSON outputs.

---

## 21. Streamlit Application

File: [apps/streamlit_app.py](apps/streamlit_app.py) (multi page dashboard powered by the exact same backend):
1. **Home:** project overview and verified metrics.
2. **Dataset Explorer:** Original, Random, and Similarity grids with filters and galaxy inspection.
3. **Similarity Search:** compare Colour, HOG, and ResNet18 neighbours side by side.
4. **Disagreement Atlas:** live GSDS explorer and extreme disagreement comparison.
5. **Clustering:** interactive PCA/UMAP charts and cluster to Sérsic summaries.
6. **Physics Analysis:** Sérsic plots, FDR table, and CSV download of full precision values.
7. **Research Findings:** identical **Research Findings** with expandable exact JSON values.

---

## 22. Visual Outputs and Screenshots

All visuals below were generated directly by the project code from **`HITS-AIN/IllustrisTNG_SKIRT_SDSS`**. Interactive browser UI screenshots of Gradio and Streamlit have not yet been captured and added separately.

| Original Grid | Similarity Grid (ResNet18) |
| :---: | :---: |
| ![Original Grid](outputs/figures/mod08_original_grid.png) | ![Similarity Grid](outputs/figures/mod08_similarity_grid.png) |

| Nearest Neighbour Comparison (Colour vs. HOG vs. ResNet18) |
| :---: |
| ![Nearest Neighbours Comparison](outputs/figures/mod06_nearest_neighbours_comparison.png) |

| Physical Correlates of GSDS | Downsampling Robustness (EXP 05) |
| :---: | :---: |
| ![GSDS Physics Correlations](outputs/figures/mod10_gsds_physics_correlations.png) | ![Downsampling Robustness](outputs/figures/exp05_downsampling_robustness.png) |

---

## 23. Installation and Setup

Tested on **Windows 11**, **Python 3.12.2** (compatible with Python 3.11+), **CPU only**, **8 GB RAM**.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch first (prevents pulling large CUDA wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install project dependencies
pip install -r requirements.txt

# 4. Verify your environment
python verify_environment.py
```

No private API keys or credentials are required. All cached files are stored locally under `data/` and `features/` (ignored by `.gitignore`). Note that `seaborn`, `statsmodels`, and `jupyter` are optional extras checked by `verify_environment.py` or reserved for notebook exploration.

---

## 24. How to Run the Project

### Check readiness (Native Python CLI)

```powershell
python main.py status
```

### Build caches from scratch (only needed once)

```powershell
# Module 1: download, validate, and build metadata.csv
python download_dataset.py --allow-network

# Modules 3 to 5: extract Colour, HOG, and ResNet18 features (skips existing caches)
python main.py features

# Modules 6 to 10: similarity benchmarks, GSDA atlas, grids, clustering, physics
python main.py analyze

# Module 11: run all 6 reproducible scientific experiments
python main.py experiments
```

### Run automated tests

```powershell
python main.py test
```

### Launch interactive applications

```powershell
# Gradio (opens on http://127.0.0.1:7860)
python main.py gradio

# Streamlit (opens on http://localhost:8501)
python main.py streamlit
```

---

## 25. Limitations

- **Synthetic images:** SKIRT simulations look cleaner than real telescope photos (no foreground stars or background clutter).
- **ImageNet domain shift:** Pretrained ResNet18 was not trained on galaxies, showing strong embedding anisotropy (`eff. rank = 16.96 / 512`).
- **Orientation sensitivity:** HOG changes when galaxies rotate or tilt differently.
- **Metadata scope:** Redshift, stellar mass, stellar age, and star formation rate are not in this dataset and were never invented.
- **GSDS meaning:** High GSDS marks AI disagreement, not automatically a rare or abnormal galaxy.
- **Subset sizes:** Atlas scoring (`n = 1,500`), clustering (`n = 3,000`), and downsampling (`n = 200`) use manageable samples for CPU and 8 GB RAM speed.

---

## 26. Conclusion

CosmicVision AI shows that **how** an AI looks at a galaxy changes what it considers similar. Colour, HOG, and ResNet18 agree far more than random guessing globally yet pick mostly different exact Top 50 neighbours. Across clean Sérsic fits, AI disagreement tracks **galaxy shape** (`sersic_n_i`, `ρ = −0.226`, `p = 2.63 × 10⁻¹⁸`) rather than band mismatch (`|n_i − n_g|`, `p = 0.196`), with smooth ellipticals producing stronger consensus than complex disks. Blending all three lightweight views (`C + H + CNN`) outperforms every single method on CPU without needing a large new model.

---

## 27. Possible Future Improvements

1. Benchmark self supervised encoders pretrained directly on astronomical survey images.
2. Add rotation invariant descriptors (radial profiles or Zernike moments) to reduce tilt effects in HOG.
3. Evaluate learned fusion weights and per simulation analyses (`Illustris-1`, `TNG100-1`, `TNG50-1`).
4. Scale GSDA beyond `1,500` galaxies using approximate nearest neighbours.
5. Add interactive walkthrough notebooks in `notebooks/`.
6. Capture live browser UI screenshots of Gradio and Streamlit and upload the three minute showcase link.

---

## AI Usage Disclosure

| Tool | How it was used | What was checked or modified |
| :--- | :--- | :--- |
| Google Gemini | Assisted with modular Python architecture, debugging the Hugging Face `CastError` fallback, to improve documentation consistency, and solve code errors. | Code reviewed, improved code comments, and visibility. |

## Collaboration Disclosure

- **Collaborators:** None (individual project).
- **My individual contribution:** Project direction, dataset choice, module by module approval, verification, and final review.

## Citation and Attribution

- **Dataset (`CC BY 4.0`):** `HITS-AIN/IllustrisTNG_SKIRT_SDSS` on Hugging Face Hub (https://huggingface.co/datasets/HITS-AIN/IllustrisTNG_SKIRT_SDSS).
- **IllustrisTNG:** Nelson et al. (2019), *Computational Astrophysics and Cosmology*, 6, 2 (`doi:10.1186/s40668-019-0028-x`).
- **SKIRT SDSS images:** Rodriguez-Gomez et al. (2019), *MNRAS*, 483(3), 4140 (`2019MNRAS.483.4140R`).
- **PEST / Spherinator:** Polsterer et al. (2024), *arXiv:2406.03810* (`doi:10.48550/arXiv.2406.03810`).
- **Methods:** Sérsic (1963), Dalal & Triggs (2005), He et al. (2016), Kendall (1938), McInnes et al. (2018), Benjamini & Hochberg (1995).
