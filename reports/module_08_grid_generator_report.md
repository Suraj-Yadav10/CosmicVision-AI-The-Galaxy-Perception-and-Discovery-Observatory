# Module 8: Grid Generation & Visual Exploration Report

> **Related guide:** See [README.md, Section 20: Gradio Application](../README.md#20-gradio-application) and [Section 21: Streamlit Application](../README.md#21-streamlit-application) for how these grids appear in both apps.

How you arrange images changes what patterns your eyes notice. This module builds the reusable backend for **all three mandatory grid arrangements** (plus cluster grids for Module 9) while loading only **one page at a time** to protect 8 GB RAM.

---

## Implemented Grid Arrangements

| Arrangement | Function | Why It Matters |
| :--- | :--- | :--- |
| **A. Original Grid** | `build_original_grid()` | Preserves the exact dataset order (`row_index` ascending) so you can inspect the raw archive reproducibly. |
| **B. Random Grid** | `build_random_grid(seed=...)` | Shuffles galaxies with a repeatable seed, helps spot whether patterns are real or just accidental ordering effects. |
| **C. Similarity Grid** | `build_similarity_grid(reference, method=...)` | Places one reference galaxy first, followed by its closest matches sorted by descending cosine similarity (`colour`, `hog`, or `cnn`). |
| **D. Cluster Grid** | `build_cluster_grid(labels, cluster_id=...)` | Groups galaxies by unsupervised cluster assignments from Module 9. |

---

## Additional Backend Features

- **Composable filters (`GridFilter`):** Filter by `simulation`, `snapshot`, `sersic_n_i`/`sersic_n_g` range, `clean_sersic_only`, or `cluster_id`.
- **Galaxy ID search (`search_galaxy_ids()`):** Supports exact ID, substring (`TNG50-1`), `subhalo_id`, or `row_index`.
- **Lazy pagination (`load_page_images()`):** Decodes PNG bytes *only* for the active page (e.g., `20` images instead of all `42,998`).
- **Dark-astronomy montage renderer (`render_grid_montage()`):** Draws clean titled grids with highlighted amber borders for query galaxies.

---

## Automated Validation Results (`ALL PASSED`)

- Original grid pages 1 & 2 strictly ascending (`0 to 19`, `20 to 39`) and non-overlapping.
- Random grid reproducible for identical seed (`42`) and reshuffles for different seed (`99`).
- Similarity grid places reference first (`QUERY`), sorted monotonically descending with zero duplicates.
- Composable filter (`TNG50-1`, clean Sérsic, `n_i ≥ 1.5`) matched **`1,130`** galaxies accurately.
- Exact ID search and cluster grid verified.

---

## Rendered Proof Grids

- `outputs/figures/mod08_original_grid.png`
- `outputs/figures/mod08_random_grid.png`
- `outputs/figures/mod08_similarity_grid.png`

