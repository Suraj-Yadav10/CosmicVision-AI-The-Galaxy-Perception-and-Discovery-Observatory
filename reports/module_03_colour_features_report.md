# Module 3: Traditional Colour Feature Extraction Report

> **Related guide:** See [README.md, Section 8: Colour Histogram Features](../README.md#8-colour-histogram-features) for conceptual details and analogies.

A **colour histogram** acts like a paint-palette summary of an image: it counts what fraction of pixels fall into different brightness/colour bins without tracking *where* those pixels sit.

---

## Configuration & Feature Design

- **Cached array:** `features/colour/colour_features.npy` (`42,998 × 144`, `float32`, **`23.62 MB`**)
- **RGB block (`96` dims):** `32` bins per channel (Red, Green, Blue).
- **HSV block (`48` dims):** `16` bins per channel (**Hue** = colour shade, **Saturation** = colour richness, **Value** = brightness).
- **Sky-background mask:** Computes histograms only over galaxy pixels (`max(R, G, B) > 5`), falling back to all pixels if fewer than `16` foreground pixels exist.
- **Normalisation:** Each channel histogram sums to `1`, each block (RGB, HSV) is L2-normalised (scaled to length `1`), and the combined vector is L2-normalised again. *Why?* So cosine similarity equals a simple dot product and neither block overwhelms the other.
- **Performance:** Batch size `64` | Peak RAM **`510.02 MB`**.

---

## Numerical Validation

- **Non-finite values (`NaN`/`inf`):** `0`
- **All-zero rows:** `0`
- **Value range:** `[0, 0.594]`
- **Mean L2 norm:** `1` (maximum deviation from `1`: **`1.80 × 10⁻⁷`**)
- **Exact-zero sparsity:** `11.37%`

---

## Why Sky-Background Masking Mattered (`n = 400` Sample)

| Mode | Mean Pairwise Cosine Similarity | Std Dev (Spread) | Effect |
| :--- | ---: | ---: | :--- |
| **Raw (including black sky)** | `0.948` | `0.054` | Bin `0` dominates; unrelated galaxies look falsely ~95% identical. |
| **Sky-masked (`max RGB > 5`)** | `0.844` | **`0.110`** | **~2× wider spread**, real galaxy colours stand out clearly. |

---

## Strengths & Limitations

- **Strength:** Fast (`4.18 ms/query`), compact (`23.62 MB`), and rotation-invariant.
- **Limitation:** Ignores spatial structure, cannot tell a blue spiral arm from a blue irregular blob with the same palette.

---

## Generated Visualisations

- `outputs/figures/mod03_colour_feature_comparison.png`
- `outputs/figures/mod03_raw_vs_masked_cosine_similarity.png`
- `outputs/figures/mod03_feature_space_summary.png`
