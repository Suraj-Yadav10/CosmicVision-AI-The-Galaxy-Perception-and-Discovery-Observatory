# COSMICVISION AI: The Galaxy Perception & Discovery Observatory
### Quantifying Cross-Representation Disagreement in Galaxy Morphology Using the Galaxy Similarity Disagreement Atlas (GSDA)

> **Beginner companion guide:** See [README.md](../README.md) for analogies, worked examples, architecture diagrams, and Viva Q&As.

---

## Abstract

Visual similarity search helps astronomers explore large galaxy archives, yet different image-feature methods notice very different clues. Using **42,998** simulated SDSS galaxy images from `HITS-AIN/IllustrisTNG_SKIRT_SDSS` (`Illustris-1`, `TNG100-1`, and `TNG50-1`), **COSMICVISION AI** compares three CPU-friendly representations, sky-masked RGB+HSV colour histograms (`144`-d), Histogram of Oriented Gradients (`1,568`-d), and pretrained ResNet18 embeddings (`512`-d), and evaluates a proposed project metric called the **Galaxy Similarity Disagreement Score (GSDS)** based on Kendall's rank correlation $\tau_b$ over shared candidate sets.

Globally, the three methods show moderate agreement (mean `GSDS = 0.720 ± 0.151`, pairwise `τ_b = 0.244 to 0.344`), yet exact Top-50 neighbour lists overlap by only **`1.12% to 2.43%`**. Comparing GSDS against verified Sérsic light-concentration measurements (`n = 1,452` clean fits) reveals **no significant monotonic link** with band-to-band mismatch $|n_i - n_g|$ (`ρ = −0.034`, `p = 0.196`), but a **highly significant negative link** with absolute Sérsic index `sersic_n_i` (`ρ = −0.226`, `p = 2.63 × 10⁻¹⁸`): smooth, bulge-like ellipticals (`n_i ≥ 2.5`) produce stronger cross-model consensus (median `GSDS = 0.623`) than complex disk-like galaxies (`n_i < 1.5`, median `GSDS = 0.762`, Mann-Whitney `p = 3.38 × 10⁻¹³`). Equal-weight three-way fusion (`C+H+CNN`) outperforms every single and pairwise baseline on both consensus (`τ_b = 0.594`) and structural alignment (`ρ = −0.138`).

---

## 1. Introduction & Research Question

Different computer-vision algorithms summarise the same galaxy in different ways, just like three observers focusing on colour palette, silhouette outline, or surface texture. Our central research question asks:

> *Can different AI-based visual representations identify meaningful patterns in galaxy morphology, and how do disagreements between these representations relate to astrophysical structural measurements?*

Everything runs locally on a **CPU-only, 8 GB RAM Windows laptop** using modular Python scripts, memory-mapped caches, and both **Gradio** and **Streamlit** interactive observatories.

---

## 2. Dataset & Data-Quality Audit

- **Source:** `HITS-AIN/IllustrisTNG_SKIRT_SDSS` (`train` split, `42,998` records, `453.71 MiB` Parquet shard, `128 × 128` RGB PNGs). Note: these are **synthetic SKIRT-rendered simulation images**, not direct telescope photographs.
- **Loader diagnostic:** `load_dataset("HITS-AIN/IllustrisTNG_SKIRT_SDSS")` raised a `CastError` because the upstream card YAML lists only **6** columns while the official Parquet file contains **12**. Our loader tries `load_dataset(...)` first and falls back to reading that exact cached official Parquet shard via PyArrow, preserving all 12 columns with zero duplication.
- **Quality audit (zero rows deleted):**
  - `42,998 / 42,998` valid images (`0` invalid) and `42,998` unique `(simulation, snapshot, subhalo_id)` IDs.
  - `0` formal `NaN`/`null` entries, **but `204` records use the `−99.0` astrophysics sentinel code** across all four scientific columns (all simultaneously flagged `flag_* == 1`). Clean physics tests use **`41,988`** unflagged positive fits.
  - On average **`57.39%` of pixels per image** are near-black sky (`max RGB ≤ 5`), and all `42,998` images contain at least one pixel stretched to `255` (per-galaxy display scaling).

---

## 3. Feature Extraction & Similarity Engine

All three representations are unit L2-normalised (max error `≤ 1.80 × 10⁻⁷`) and stored as read-only memory-mapped `float32` caches:
1. **Colour (`144`-d, `23.62 MB`, `4.18 ms/query`):** Sky-masked (`max RGB > 5`) RGB (`3×32`) + HSV (`3×16`) histograms. Masking black sky nearly doubled pairwise cosine spread (`σ = 0.054 → 0.110`).
2. **HOG (`1,568`-d, `257.19 MB`, `23.43 ms/query`):** `scikit-image` HOG on `√`-compressed luminance (`orientations=8`, `cell=16×16`, `block=2×2`, `L2-Hys`).
3. **CNN (`512`-d, `83.98 MB`, `8.58 ms/query`):** Pretrained `ResNet18` (`IMAGENET1K_V1`, head removed, CPU `inference_mode()` at native `128 × 128`, `6m04s`). A read-only diagnostic confirmed strong domain-shift anisotropy (`‖μ‖₂ = 0.902`, `230/512` channels with `std < 0.01`, effective rank `16.96 / 512`), preserved intentionally as an honest off-the-shelf baseline.

Exact cosine search runs in memory-safe chunks (`chunk_size = 8,192`) with self-exclusion and deterministic tie-breaking, avoiding any `~7.4 GB` full similarity matrix.

---

## 4. Proposed Framework: GSDA & GSDS

Within this project we propose the **Galaxy Similarity Disagreement Score (GSDS)**:

$$\mathrm{GSDS}(i) = \frac{1}{3} \sum_{(a,b)} \bigl(1 - \tau_{ab}(i)\bigr)$$

using tie-adjusted **Kendall's $\tau_b$** over the exact same candidate set $C_i$ excluding query $i$. Because three rankings cannot all be simultaneously reversed ($\tau_{ch} + \tau_{cc} + \tau_{hc} \ge -1$), exact 3-way GSDS lies in **`[0, 4/3]` (`≈ 1.333`)**. Synthetic tests confirmed: identical → `0`, two identical + one reversed → `1.333`, 100 random permutations → mean `1.008`, constant vector → flagged `NaN`.

- **Local `union_top_k` (`K = 25`):** mean GSDS = **`1.194 ± 0.026`** (inflated by extreme-tail selection bias).
- **Global `shared_pool` (`n = 500`):** mean GSDS = **`0.720 ± 0.151`** (unbiased baseline used for physics correlations).

*GSDS measures representational disagreement between AI methods, it is **not** an established astrophysical metric, and high GSDS does not automatically mean a galaxy is physically abnormal.*

---

## 5. Physics Modeling & Six Experimental Findings

Using the **Sérsic surface-brightness profile** $I(r) = I_e \exp\{-b_n[(r/R_e)^{1/n} - 1]\}$ with exact numerical $b_n$ (`n=0.5 → 0.693`, `n=1 → 1.678`, `n=2 → 3.672`, `n=4 → 7.669`), `n_g` and `n_i` correlate strongly across `41,988` clean fits (`ρ = 0.911`, `95% CI [0.906, 0.921]`, median `Δn = n_i − n_g = +0.055`). Median `sersic_n_i` shifts sharply across simulations: **`Illustris-1 = 0.714`**, **`TNG100-1 = 1.51`**, **`TNG50-1 = 2.13`** (Kruskal-Wallis `H = 1.7 × 10⁴`).

| Exp | Verified Finding |
| :--- | :--- |
| **EXP 01** | At `K = 50`, overlap is `2.40%` (`C∩CNN`), `2.43%` (`H∩CNN`), `1.12%` (`C∩H`) vs. `0.12%` random; pool `τ_b = 0.244 to 0.364`. |
| **EXP 02** | `K = 6` visual clusters differ strongly in `sersic_n_i` (`p ≤ 2.5 × 10⁻⁶¹`); `ε²`: Colour `0.186` > CNN `0.142` > HOG `0.099` (ARI `0.11 to 0.17`). |
| **EXP 03** | Visual similarity correlates negatively with `|Δlog₁₀ n_i|` (`n = 9,999` pairs): Colour `−0.160`, CNN `−0.171`, HOG `−0.073`. |
| **EXP 04** | GSDS vs. `|n_i − n_g|`: `ρ = −0.034`, `p = 0.196` (insufficient evidence). GSDS vs. `sersic_n_i`: **`ρ = −0.226`, `p = 2.63 × 10⁻¹⁸`**. |
| **EXP 05** | At `32 × 32`, rank preservation `τ_b`: Colour **`0.913`** > HOG `0.748` > ResNet18 `0.695` (`16 × 16`: `0.839`, `0.661`, `0.481`). |
| **EXP 06** | Equal-weight 3-way fusion (`C+H+CNN`) beats every single/pairwise method on consensus (`τ_b = 0.594`) and structural alignment (`ρ = −0.138`). |

---

## 6. Key Reflections

### What did you discover?
AI disagreement is structured, not random. Smooth, high-Sérsic ellipticals (`n_i ≥ 2.5`) produce strong consensus across Colour, HOG, and ResNet18 (median GSDS `0.623`), whereas composite disk-like galaxies (`n_i < 1.5`) produce higher disagreement (median GSDS `0.762`) because competing cues (blue star-forming knots, red cores, broad disk geometry) pull each method in different directions.

### What changed when you visualised the data differently?
1. **Original → Similarity grids** instantly exposed how Colour matches palettes, HOG matches silhouettes, and CNN matches clumpy textures.
2. **Linear → log RGB histograms** revealed both the `57.4%` sky spike and the `252 to 255` display-stretch bump.
3. **Binned median curves** exposed an **inverted-U** in `GSDS vs. S/N_i` peaking near `0.79` at `S/N_i ≈ 15 to 25`, completely hidden behind `ρ = −0.0006`.
4. **UMAP coloured by `log₁₀(n_i)`** separated a red-sequence arm from the blue disk cloud in Colour space.

### What surprised you?
- Finding **`204` hidden `−99.0` sentinel rows** despite `0` formal `NaN`s.
- Seeing `union_top_k` flip positive global correlations (`τ ≈ +0.28`) into negative local correlations (`τ ≈ −0.19`).
- Discovering **HOG (`0.748`)** held up better than **ResNet18 (`0.695`)** at `32 × 32`.
- Finding the huge **Sérsic shift** across `Illustris-1` (`0.714`), `TNG100-1` (`1.51`), and `TNG50-1` (`2.13`).

### What did you learn?
Careful scientific data engineering, schema verification, sentinel detection, sky masking, unbiased candidate pools, bootstrap CIs, FDR correction, and CPU-safe memory mapping, is just as decisive as choosing a model architecture.

---

## 7. Limitations & Future Work

- **Unverified variables omitted:** Redshift, stellar mass, stellar age, and SFR are absent from the dataset and never invented.
- **ImageNet domain shift:** ResNet18 was not trained on galaxy images; testing astronomy-pretrained self-supervised encoders is natural future work.
- **Orientation sensitivity:** Adding rotation-invariant shape profiles would separate tilt angle from intrinsic morphology in HOG disagreements.

---

## 8. AI Usage Disclosure

AI-assisted software engineering and documentation (Antigravity / Gemini) were used iteratively under human supervision, with explicit approval at every stage. All code, tests, statistical analyses, and interactive apps were executed locally on real data and verified via **`pytest` (`24 passed, 0 failed`)**, Gradio live HTTP probe (`200 OK`), and Streamlit `AppTest` (all 7 pages passing). No scientific metrics or findings were fabricated.

---

## References

1. `HITS-AIN/IllustrisTNG_SKIRT_SDSS`, Synthetic SDSS-like galaxy images from Illustris-1, TNG100-1, and TNG50-1 (Hugging Face Hub).
2. Sérsic, J. L. (1963), *Boletín de la Asociación Argentina de Astronomía*.
3. Dalal, N. & Triggs, B. (2005), *Histograms of Oriented Gradients for Human Detection*, CVPR.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016), *Deep Residual Learning for Image Recognition*, CVPR.
5. Kendall, M. G. (1938), *A new measure of rank correlation*, Biometrika.
6. McInnes, L., Healy, J., & Melville, J. (2018), *UMAP*, JOSS.
7. Benjamini, Y. & Hochberg, Y. (1995), *Controlling the False Discovery Rate*, JRSS-B.
