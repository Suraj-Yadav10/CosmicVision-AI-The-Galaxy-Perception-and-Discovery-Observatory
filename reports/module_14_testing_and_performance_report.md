# Module 14: Testing & Performance Optimisation Report

> **Related guide:** See [README.md, Section 19: Project Architecture](../README.md#19-project-architecture) and [Section 24: How to Run the Project](../README.md#24-how-to-run-the-project).

This report verifies that CosmicVision AI produces numerically valid, reproducible results and stays safely within the limits of a **CPU-only, 8 GB RAM Windows laptop**.

---

## Automated Test Suite Results (`python -m pytest -v`)

- **Result:** **`24 passed, 0 failed`** in **`15.99s`** *(1 unrelated deprecation warning inside installed `anyio/pytest_plugin.py`, zero warnings from project code).*

| Test File | Tests | What Is Verified |
| :--- | :---: | :--- |
| `tests/test_dataset.py` | `5` | CPU-only config, relative paths, `metadata.csv` integrity (`42,998` rows, unique IDs, `204` `−99.0` sentinels), `dataset_summary.json`, lazy `GalaxyImageStore` LRU cache, `Original`/`Random`/`Similarity` grids & filters. |
| `tests/test_features.py` | `4` | Memory-mapped shapes, `float32` dtypes, finiteness, and unit L2 norms for Colour (`144`-d), HOG (`1,568`-d), CNN (`512`-d), plus synthetic extraction checks. |
| `tests/test_similarity.py` | `3` | Self-exclusion, monotonic cosine ranking, query cache hits, Jaccard bounds, and error handling for invalid IDs/methods. |
| `tests/test_disagreement.py` | `3` | Synthetic GSDS math (`0`, `4/3`, random `≈ 1`, partial ties, constant flag), live `union_top_k` & `shared_pool`, and `gsds_scores.csv` bounds. |
| `tests/test_physics.py` | `4` | Exact Sérsic `b_n` & profile monotonicity, clean mask (`41,988` rows), bootstrap CIs, Mann-Whitney U, Benjamini-Hochberg FDR, and `clustering_sample.csv`. |
| `tests/test_formatting_and_findings.py` | `5` | Exact zero, `NaN`/`±∞`, extremely small/large scientific notation (`× 10⁻ⁿ`), threshold boundaries (`0.001`, `10,000`), raw precision preservation, and structured Research Findings. |

### Interactive Application Checks
- **Gradio (`apps/gradio_app.py`):** All 8 callbacks passed + live HTTP probe **`http://127.0.0.1:7865/` → `status = 200`**, `229,743` bytes.
- **Streamlit (`apps/streamlit_app.py`):** Syntax OK + `AppTest` verified **all 7 pages** and `Original`/`Random`/`Similarity` grid switches with **zero exceptions and zero deprecation warnings**.

---

## Verified Hardware & Performance Profile (CPU-Only, 8 GB RAM)

| Pipeline Stage / Artifact | Disk Size | Peak RAM (RSS) | Runtime / Latency |
| :--- | ---: | ---: | ---: |
| Official Parquet cache (single read-only copy) | `453.71 MiB` | `691.43 MB` | `~26s` full validation |
| Image quality stats + `metadata.csv` | `5.11 MB` | `646.52 MB` | `2m23s` |
| Colour features (`42,998 × 144`, `float32`) | `23.62 MB` | `510.02 MB` | `1m16s` (`4.18 ms/query`) |
| HOG features (`42,998 × 1,568`, `float32`, memmap) | `257.19 MB` | `730.52 MB` | `1m37s` (`23.43 ms/query`) |
| CNN embeddings (`42,998 × 512`, `float32`, memmap) | `83.98 MB` | `664.96 MB` | `6m04s` (`8.58 ms/query`) |
| GSDA Atlas (`1,500` galaxies, 2 modes) | `0.44 MB` | `773.10 MB` | `57.4s` |
| Clustering (`n = 3,000`, PCA + UMAP + K-Means) | `0.76 MB` | `621.08 MB` | `43s` |
| Six experiments (`experiments/run_all.py`) | CSV + JSON + PNG | Bounded | `1m35s` |

---

## Optimisation Safeguards Confirmed

- **CPU-only:** Zero GPU requirement (`CUDA_VISIBLE_DEVICES=""`).
- **No full similarity matrix:** Chunked dot products avoid allocating `~7.4 GB` (`42,998²` floats).
- **No duplicated images:** Reads PNG bytes lazily from the single cached Parquet shard.
- **Memory-mapped caches (`mmap_mode="r"`):** Shared across both Gradio and Streamlit.
- **Bounded LRU caches:** Max `256` decoded images and `512` similarity queries in RAM.
- **Windows Numba stability:** `NUMBA_THREADING_LAYER=workqueue` + temp cache dir for reliable UMAP imports.
