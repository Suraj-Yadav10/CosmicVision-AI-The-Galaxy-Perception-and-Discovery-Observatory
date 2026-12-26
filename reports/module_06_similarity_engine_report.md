# Module 6: Multi-Method Similarity Engine Report

> **Related guide:** See [README.md, Section 11: Similarity Search](../README.md#11-similarity-search) for a worked numerical example of cosine similarity.

This module answers a simple question: **“Given one galaxy, which other galaxies look the most similar?”** It runs three completely independent searches, one using **Colour**, one using **HOG**, and one using **ResNet18 CNN**, over all `42,998` galaxies.

---

## How It Works (Architecture & Safeguards)

- **Cosine similarity:** Measures the angle between two feature vectors (`+1` = identical direction, `0` = unrelated, `−1` = opposite). Because every cached vector is already L2-normalised (length `1`), cosine similarity equals a fast dot product.
- **No giant similarity matrix:** Storing all `42,998 × 42,998` pairs would need **`~7.4 GB` of RAM** and crash an 8 GB laptop. Instead, the engine streams memory-mapped chunks (`8,192` rows at a time).
- **Self-exclusion verified:** A galaxy can never appear as its own nearest neighbour.
- **Deterministic tie-breaking:** Ties are broken cleanly by descending similarity, then ascending `row_index`.
- **Query caching:** Stores up to `512` recent queries in an LRU cache for instant repeated UI lookups.
- **Peak RAM (RSS):** **`727 MB`**.

---

## Search Speed (Exact Search Over All `42,998` Galaxies on CPU)

| Method | Vector Length | Mean Latency (ms / query) |
| :--- | ---: | ---: |
| **Colour (RGB+HSV)** | `144` | **`4.18 ms`** |
| **CNN (ResNet18)** | `512` | **`8.58 ms`** |
| **HOG Structure** | `1,568` | **`23.43 ms`** |

---

## Cross-Method Neighbour Overlap (`n = 200` Random Queries)

*Overlap* is the percentage of Top-`K` neighbours shared by two methods. *Jaccard index* is `shared ÷ combined unique` (`0` = no overlap, `1` = identical sets).

| `K` | Colour ∩ HOG | Colour ∩ CNN | HOG ∩ CNN | All 3 Common | Jaccard (C, H) | Jaccard (C, CNN) | Jaccard (H, CNN) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10` | `0.35%` | `1.05%` | `0.90%` | `0%` | `0.002` | `0.006` | `0.005` |
| `20` | `0.60%` | `1.58%` | `1.48%` | `0.15%` | `0.003` | `0.008` | `0.008` |
| `50` | `1.16%` | `2.25%` | `2.25%` | `0.17%` | `0.006` | `0.012` | `0.012` |

### What Does This Mean in Simple English?
By pure random chance, two Top-50 lists out of `42,997` galaxies would overlap only **`0.12%`**. So the three methods agree **~10 to 20× more than guessing**, yet still pick **~98% different exact neighbours**. That proves each method pays attention to genuinely different visual cues (palette vs. outline vs. mixed texture) and directly motivates Module 7 (GSDA).

---

## Generated Visualisations

- `outputs/figures/mod06_nearest_neighbours_comparison.png`
- `outputs/figures/mod06_neighbour_overlap_summary.png`

