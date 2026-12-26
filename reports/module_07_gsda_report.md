# Module 7: Galaxy Similarity Disagreement Atlas (GSDA) Report

> **Related guide:** See [README.md, Section 12: GSDA](../README.md#12-galaxy-similarity-disagreement-atlas-gsda) and [Section 13: GSDS](../README.md#13-galaxy-similarity-disagreement-score-gsds) for a worked numerical example.  
> **Important framing:** GSDA and GSDS are **proposed analytical tools developed within this project**, not established astrophysical measurements. High GSDS means the three AI methods disagree, it does **not** automatically mean a galaxy is physically abnormal.

---

## The Metric Explained Simply

$$\mathrm{GSDS}(i) = \frac{1}{3} \sum_{(a,b)} \bigl(1 - \tau_{ab}(i)\bigr)$$

- **Pairs compared:** `(Colour, HOG)`, `(Colour, CNN)`, and `(HOG, CNN)`.
- **What is Kendall's $\tau_b$?** A rank correlation that asks: *"Do method A and method B put the same candidate galaxies in the same order from most similar to least similar?"* (`+1` = exact same order, `0` = unrelated, `−1` = exact opposite, adjusted for ties).
- **Same candidate set required:** The query galaxy $i$ is excluded, and all three methods rank the **exact same list** of candidates.
- **Exact range:** Although each pair's disagreement `(1 − τ_b)` lies in `[0, 2]`, three rankings cannot all be exact opposites of each other simultaneously ($\tau_{ch} + \tau_{cc} + \tau_{hc} \ge -1$). Therefore, exact 3-method **GSDS lies in `[0, 4/3]` (`≈ 1.333`)**:
  - **`0`** = perfect agreement
  - **`1`** = uncorrelated (random-like) average order
  - **`1.333`** = maximum possible 3-way conflict

---

## Synthetic Mathematical Validation Tests (`ALL PASSED`)

| Test Case | Expected | Measured | Meaning |
| :--- | :--- | :--- | :--- |
| Identical rankings | `0` | **`0`** | Zero disagreement when all 3 agree. |
| Two identical, one reversed | `1.333` (`4/3`) | **`1.333`** | Hits exact theoretical 3-way ceiling. |
| 100 random permutations | `≈ 1` | **`1.008`** | Random unrelated lists average near `1`. |
| Partial ties (`τ_b`) | Finite valid | **`0.222`** | Ties handled cleanly. |
| Constant score vector | Flagged `NaN` | **`True`** | Never silently turned into `0`. |

---

## Empirical Atlas Results (`n = 1,500` Galaxies, `57.4s`, Peak RSS `773.1 MB`)

| Mode | Mean GSDS | Std | Min | Median | Max | Mean `τ(C, H)` | Mean `τ(C, CNN)` | Mean `τ(H, CNN)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Union Top-25 (local)** | `1.194` | `0.026` | `0.827` | `1.196` | `1.253` | `−0.345` | `−0.079` | `−0.158` |
| **Shared Pool `n = 500` (global)** | **`0.720`** | `0.151` | `0.412` | `0.730` | `1.044` | **`0.244`** | **`0.344`** | **`0.252`** |

- **Agreement between modes (Spearman):** `ρ = 0.153` (`p = 2.44 × 10⁻⁹`).
- **Why are the two modes so different?** In `union_top_k`, a galaxy enters the pool *because one method picked it in its Top-25 while the others ranked it lower*, a **tail-selection effect** that pushes local correlations negative. The fixed **`shared_pool`** avoids that bias, so we use it as our main metric for physics tests.

---

## Initial Check: GSDS vs. `|n_i − n_g|` (`n = 1,452` Clean Unflagged Fits)

*(Sentinel `−99.0` values and non-zero `flag_sersic_*` rows excluded from this correlation, though preserved in `data/metadata/gsds_scores.csv`.)*

| GSDS Mode | Spearman `ρ` | `p`-value | Pearson `r` | `p`-value |
| :--- | ---: | ---: | ---: | ---: |
| **Shared Pool (`n = 500`)** | `−0.034` | `0.196` | `−0.045` | `0.088` |
| **Union Top-25** | `0.048` | `0.066` | `−0.012` | `0.642` |

**Honest takeaway:** Sufficient statistical evidence was **not** found to show that GSDS increases strongly with `|n_i − n_g|` (and remember: non-significance does not prove zero relationship exists). Visual inspection instead revealed a striking clue tested rigorously in Module 10: **lowest-GSDS** galaxies (`#18476`, `0.412`; `#21559`, `0.419`) are **smooth golden high-Sérsic ellipticals**, while **highest-GSDS** galaxies (`#33758`, `1.044`; `#10966`, `1.040`) are **composite blue disks with bright red cores**.

---

## Generated Visualisations

- `outputs/figures/mod07_gsds_distributions_and_tau_matrix.png`
- `outputs/figures/mod07_high_vs_low_disagreement_galaxies.png`
- `outputs/figures/mod07_gsds_vs_sersic_diff.png`

