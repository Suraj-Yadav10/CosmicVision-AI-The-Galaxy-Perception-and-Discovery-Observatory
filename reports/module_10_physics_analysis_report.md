# Module 10: Physics & Statistical Analysis Report

> **Related guide:** See [README.md, Section 14: Physics Behind the Project](../README.md#14-physics-behind-the-project), [Section 15: Sérsic Index Explained](../README.md#15-sérsic-index-explained), and [Section 18: Statistical Analysis](../README.md#18-statistical-analysis).

This module connects our AI similarity and GSDS measurements to **real, verified astrophysical numbers** from `HITS-AIN/IllustrisTNG_SKIRT_SDSS`. No unverified quantities (redshift, stellar mass, stellar age, or SFR) were invented.

---

## The Sérsic Surface-Brightness Profile

$$I(r) = I_e \exp\!\left\{ -b_n \left[ \left(\frac{r}{R_e}\right)^{1/n} - 1 \right] \right\}$$

- $r$: distance from centre; $R_e$: **effective radius** enclosing half the total light; $I_e$: brightness at $R_e$; $n$: **Sérsic index** (low `~1` = flat disk, high `~4` = compact elliptical).
- Exact $b_n$ constants solved numerically via `scipy.special.gammaincinv(2n, 0.5)`: **`n = 0.5 → 0.693`**, **`n = 1 → 1.678`**, **`n = 2 → 3.672`**, **`n = 4 → 7.669`**.

---

## Sample Integrity

- **Total records:** `42,998`
- **Clean unflagged positive Sérsic fits:** **`41,988`**
- **Excluded from physics tests:** `1,010` (`204` sentinel `−99.0` rows and non-zero `flag_sersic_*` rows; all preserved in `metadata.csv`).

---

## Research Findings

### 1. `g`-band vs. `i`-band Sérsic Indices (`n = 41,988`)
- **Spearman `ρ(n_g, n_i) = 0.911`** (`95% CI [0.906, 0.921]`, `p < 1 × 10⁻³⁰⁰` underflow).
- **Pearson `r(log₁₀ n_g, log₁₀ n_i) = 0.901`** (`95% CI [0.897, 0.916]`).
- **Median `Δn = n_i − n_g = +0.055`** (IQR `0.165`, median `|Δn| = 0.095`).
- *Meaning:* Galaxies have very similar light concentration in green and infrared light, with redder light slightly more concentrated in the centre (older bulge stars vs. broader blue star-forming disks).

### 2. Visual Cosine Similarity vs. Structural Distance `|Δlog₁₀(n_i)|` (`n = 8,000` Pairs)

| Feature Method | Spearman `ρ` | 95% Bootstrap CI | `p`-value |
| :--- | ---: | :---: | ---: |
| **Colour (RGB+HSV)** | `−0.160` | `[−0.181, −0.138]` | `3.10 × 10⁻⁴⁷` |
| **HOG Structure** | `−0.077` | `[−0.099, −0.057]` | `4.06 × 10⁻¹²` |
| **CNN (ResNet18)** | `−0.145` | `[−0.167, −0.125]` | `8.03 × 10⁻³⁹` |

- *Meaning:* Negative `ρ` means higher visual similarity tends to go with *smaller* structural gaps. The link is statistically strong but modest, correlation does not prove causation.

### 3. What Drives Global GSDS? (`shared_pool`, Clean `n = 1,452`)

| Variable | Spearman `ρ` | 95% CI | `p`-value | What It Means |
| :--- | ---: | :---: | ---: | :--- |
| **`|n_i − n_g|`** | `−0.034` | `[−0.083, 0.027]` | `0.196` | Insufficient evidence of a relationship (does *not* prove none exists). |
| **`sersic_n_i`** | **`−0.226`** | `[−0.274, −0.179]` | **`2.63 × 10⁻¹⁸`** | Strong evidence that higher-`n` galaxies tend to have *lower* disagreement. |
| **`sn_per_pixel_i`** | `−0.0006` | `[−0.055, 0.055]` | `0.981` | Monotonic correlation is flat, **yet binned medians show an inverted-U** peaking near `GSDS ≈ 0.79` at `S/N_i ≈ 15 to 25`! |

- **Disk-like (`n_i < 1.5`) vs. Bulge-like (`n_i ≥ 2.5`) median GSDS:** **`0.762`** vs. **`0.623`** (diff **`+0.139`**, Mann-Whitney **`p = 3.38 × 10⁻¹³`**, rank-biserial `r = −0.368`).

### 4. Simulation Domain Shift
Median `sersic_n_i` differs sharply across the three simulations: **`Illustris-1 = 0.714`**, **`TNG100-1 = 1.51`**, **`TNG50-1 = 2.13`** (Kruskal-Wallis `H = 1.7 × 10⁴`, `ε² = 0.406`, `p < 1 × 10⁻³⁰⁰`).

---

## Benjamini-Hochberg FDR Hypothesis Table

*When running many statistical tests at once, **FDR (False Discovery Rate)** adjusts raw `p`-values into `q`-values to reduce accidental false alarms.*

| Hypothesis Test | Raw `p`-value | FDR `q`-value | Significant (`q < 0.05`) |
| :--- | ---: | ---: | :---: |
| `n_g` vs. `n_i` (Spearman) | `< 1 × 10⁻³⁰⁰` | `< 1 × 10⁻³⁰⁰` | Yes |
| `S/N_i` vs. `|Δn|` | `9.43 × 10⁻⁶¹` | `3.46 × 10⁻⁶⁰` | Yes |
| `S/N_g` vs. `|Δn|` | `3.27 × 10⁻²⁸` | `6 × 10⁻²⁸` | Yes |
| Simulation effect on `n_i` | `< 1 × 10⁻³⁰⁰` | `< 1 × 10⁻³⁰⁰` | Yes |
| Colour sim vs. `|Δlog n_i|` | `3.1 × 10⁻⁴⁷` | `8.51 × 10⁻⁴⁷` | Yes |
| HOG sim vs. `|Δlog n_i|` | `4.06 × 10⁻¹²` | `4.96 × 10⁻¹²` | Yes |
| CNN sim vs. `|Δlog n_i|` | `8.03 × 10⁻³⁹` | `1.77 × 10⁻³⁸` | Yes |
| GSDS (pool) vs. `|Δn|` | `0.196` | `0.216` | No |
| GSDS (pool) vs. `n_i` | `2.63 × 10⁻¹⁸` | `4.13 × 10⁻¹⁸` | Yes |
| GSDS (pool) vs. `S/N_i` | `0.981` | `0.981` | No |
| GSDS (pool): Disk vs. Bulge | `3.38 × 10⁻¹³` | `4.64 × 10⁻¹³` | Yes |

---

## Limitations

- Uses only verified metadata columns from `HITS-AIN/IllustrisTNG_SKIRT_SDSS`.
- Synthetic SDSS cutouts use per-galaxy intensity scaling and fixed `128 × 128` resolution.
- `204` `−99.0` sentinel rows and non-zero flags are excluded from clean tests but preserved in `metadata.csv`.
- Very small `p`-values show strong statistical evidence against no relationship, never proof of causation.

---

## Generated Visualisations

- `outputs/figures/mod10_sersic_profiles_theory.png`
- `outputs/figures/mod10_sersic_g_vs_i_analysis.png`
- `outputs/figures/mod10_visual_vs_structural_similarity.png`
- `outputs/figures/mod10_gsds_physics_correlations.png`


