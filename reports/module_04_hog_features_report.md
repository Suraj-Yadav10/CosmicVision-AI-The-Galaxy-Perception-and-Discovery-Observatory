# Module 4: HOG Structural Feature Extraction Report

> **Related guide:** See [README.md, Section 9: HOG Features](../README.md#9-hog-features) for how edge gradients work.

**HOG (Histogram of Oriented Gradients)** summarises galaxy *shape and edge directions* rather than colour. It divides each image into small tiles and records which way brightness changes inside each tile.

---

## Parameters & Configuration

- **Cached array:** `features/hog/hog_features.npy` (`42,998 × 1,568`, `float32`, **`257.19 MB`**, memory-mapped on disk)
- **Grayscale input:** Perceived luminance (`0.299R + 0.587G + 0.114B`, scaled to `[0, 1]`).
- **`transform_sqrt = True`:** Applies square-root compression before gradients. *Why?* It gently brightens faint outer spiral arms so gradients don't only notice the bright centre.
- **Orientations:** `8` direction bins (`0° to 180°`, unsigned).
- **Pixels per cell:** `16 × 16` (`8 × 8` grid of cells across a `128 × 128` image).
- **Cells per block:** `2 × 2` (`7 × 7` overlapping blocks → `7 × 7 × 4 × 8 = 1,568` numbers).
- **Block normalisation (`L2-Hys`):** Clips extreme gradient spikes so local contrast stays balanced, followed by final unit L2 normalisation per galaxy.
- **Performance:** Batch size `32` | Runtime `1m47s` | Peak RAM **`730.52 MB`**.

---

## Numerical Validation

- **Non-finite values (`NaN`/`inf`):** `0`
- **All-zero rows:** `0`
- **Value range:** `[0, 0.177]`
- **Mean L2 norm:** `1` (maximum deviation from `1`: **`1.20 × 10⁻⁷`**)
- **Exact-zero sparsity:** `22.15%`

---

## Similarity Preview & Key Observation (`n = 400` Sample)

- **Mean pairwise cosine similarity:** `0.794 ± 0.070`.
- **Orientation spikes:** Weighted orientation histograms show mild spikes near `0°`, `45°`, `90°`, and `135°` caused by discrete pixel-grid steps along faint outer galaxy boundaries.
- **Strength vs. limitation:** HOG captures spatial silhouette, extent, and disk elongation, **but it is not rotation-invariant**, meaning two identical galaxies tilted at different angles can score lower similarity. This contrast with rotation-invariant Colour histograms provides informative disagreement for GSDA (Module 7).

---

## Generated Visualisations

- `outputs/figures/mod04_hog_structure_comparison.png`
- `outputs/figures/mod04_gradient_orientation_profiles.png`
- `outputs/figures/mod04_hog_feature_summary.png`
