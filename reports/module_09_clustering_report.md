# Module 9: Clustering & Dimensionality Reduction Report

> **Related guide:** See [README.md, Section 18: Statistical Analysis](../README.md#18-statistical-analysis) for clear definitions.  
> **Important caution:** Unsupervised clusters group galaxies that *look* similar inside one feature space, they are **not** official astrophysical Hubble classes.

---

## Methods Used (Explained Simply)

- **PCA (Principal Component Analysis):** Finds the straight-line directions capturing the most spread in high-dimensional vectors (up to `50` dimensions here).
- **UMAP (Uniform Manifold Approximation and Projection):** Squashes high-dimensional vectors down to a curved `2D` map while keeping nearby neighbours together (`metric="cosine"`, `n_neighbors=20`, `min_dist=0.15`).
- **K-Means clustering:** Partitions the `3,000`-galaxy sample into `K` groups (`K = 3..8` sweep; primary `K = 6`).
- **Silhouette score:** Measures how cleanly separated clusters are (`−1` = wrong group, `0` = overlapping, `+1` = tight isolated islands).
- **ARI (Adjusted Rand Index):** Measures how closely two clustering methods agree (`0` = random agreement, `1` = identical groups).
- **Kruskal-Wallis `H` test:** Checks whether the `6` clusters differ in measured `sersic_n_i` (`2,918` clean unflagged fits).

*(Performance: Peak RAM **`621.08 MB`**; runtime **`43s`** using cached Numba `workqueue` threading.)*

---

## Results (`n = 3,000` Sample, `K = 6`)

| Method | PCA 2D Var (%) | Top-50 PCA Var (%) | Silhouette (`K = 6`) | Kruskal-Wallis `H` (`n_i`) | `p`-value (`n_i`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Colour (RGB+HSV)** | `65.74%` | `99.66%` | `0.226` | `547.1` | `5.43 × 10⁻¹¹⁶` |
| **HOG Structure** | `20.55%` | `63.83%` | `0.061` | `293.5` | `2.50 × 10⁻⁶¹` |
| **CNN (ResNet18)** | `52.52%` | `92.78%` | `0.137` | `419.6` | `1.80 × 10⁻⁸⁸` |

- **Cross-method cluster agreement (ARI):** Colour vs. HOG = **`0.109`**, Colour vs. CNN = **`0.167`**, HOG vs. CNN = **`0.155`**.

### What Does This Mean in Simple English?
1. All three methods produce clusters with **very small p-values**, giving strong statistical evidence that visual clusters separate galaxies with different light concentrations (`n_i`).
2. Yet the low **ARI (`0.11 to 0.17`)** shows each method draws *different borders* across the galaxy population.
3. The modest **silhouette scores (`0.06 to 0.23`)** confirm that galaxies sit along a **smooth continuous spectrum**, not isolated boxes.

---

## Generated Visualisations & Exports

- `outputs/figures/mod09_pca_umap_comparison.png`
- `outputs/figures/mod09_umap_by_sersic.png`
- `outputs/figures/mod09_cluster_sersic_analysis.png`
- `outputs/exports/mod09_interactive_umap_cnn.html` (interactive hoverable Plotly map)

