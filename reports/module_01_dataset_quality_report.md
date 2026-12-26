# Module 1: Dataset Quality Report

> **Related guide:** See [README.md, Section 4: Dataset Description](../README.md#4-dataset-description) for the full beginner walkthrough.

This report checks whether our galaxy dataset loaded properly, whether every image can be decoded, and what quality issues exist in the catalog numbers, **without deleting any records**.

---

## Quick Summary

| Property | Verified Value | What This Means |
| :--- | :--- | :--- |
| **Dataset source** | `HITS-AIN/IllustrisTNG_SKIRT_SDSS` | Synthetic SDSS-like galaxy images from cosmological simulations rendered with SKIRT (not direct telescope photos). |
| **Load method** | `pyarrow_parquet_fallback` (`fallback_used: True`) | Read directly from the cached official Parquet file (explained below). |
| **Total records** | `42,998` (`train` split) | Every single row is preserved in `data/metadata/metadata.csv`. |
| **File size on disk** | `453.71 MiB` | Stored once in the Hugging Face cache (no duplicate image folder created). |
| **Valid images** | `42,998 / 42,998` (`0` invalid) | Every image decoded cleanly as `128 × 128` RGB PNG. |

---

## Why a Fallback Loader Was Required

1. Our code always tries the required Hugging Face call first:
   ```python
   from datasets import load_dataset
   ds = load_dataset("HITS-AIN/IllustrisTNG_SKIRT_SDSS")
   ```
2. On the online attempt, `datasets` raised a `CastError: Couldn't cast ... because column names don't match`.
3. **Root cause:** The repository's text card (YAML metadata) declares only **6** columns, while the actual official Parquet shard (`train-00000-of-00001.parquet`) contains **12** columns, adding `sn_per_pixel_i`, `sn_per_pixel_g`, `flag_i`, `flag_g`, `flag_sersic_i`, and `flag_sersic_g`.
4. **Solution:** Reading that exact cached official Parquet file directly via **PyArrow** keeps the original dataset untouched and preserves all 12 real columns.
5. *(Note: During the offline sandbox validation run, the fallback also triggered on `ConnectionError (OfflineModeIsEnabled)` because network access was disabled.)*

---

## Verified Schema & Column Meanings

| Column | Arrow Type | Null / Non-Finite | Simple Meaning |
| :--- | :--- | ---: | :--- |
| `image` | `struct<bytes, path>` | `0` (`0%`) | Embedded PNG bytes for each galaxy picture. |
| `simulation` | `string` | `0` (`0%`) | Simulation name (`Illustris-1`: `25,319`; `TNG100-1`: `15,888`; `TNG50-1`: `1,791`). |
| `snapshot` | `int32` | `0` (`0%`) | Simulation time-step ID (`95`, `99`, `131`, or `135`). |
| `subhalo_id` | `int32` | `0` (`0%`) | Catalog ID of that galaxy inside its simulation snapshot. |
| `sersic_n_i` | `float32` | `0` (`0%`) | Sérsic index in redder infrared (`i`) light, low = disk, high = compact bulge. |
| `sersic_n_g` | `float32` | `0` (`0%`) | Sérsic index in bluer/green (`g`) light. |
| `sn_per_pixel_i` | `float32` | `0` (`0%`) | Signal-to-noise ratio per pixel in `i` band (higher = clearer image). |
| `sn_per_pixel_g` | `float32` | `0` (`0%`) | Signal-to-noise ratio per pixel in `g` band. |
| `flag_i` / `flag_g` | `int32` | `0` (`0%`) | Image quality flags (`0` = clean, `1` = flagged). |
| `flag_sersic_i` / `flag_sersic_g` | `int32` | `0` (`0%`) | Sérsic curve-fitting flags (`0` = reliable fit, `1` = problematic fit). |

---

## Stable Galaxy Identifiers

- **Strategy:** `simulation_snapshot_subhalo_exact` (for example, `Illustris-1_s131_id533307`).
- **Unique keys:** `42,998` out of `42,998` (`0` duplicate subhalo rows).
- **Why this matters:** Every galaxy keeps the exact same ID across every run, feature file, experiment, and interactive app.

---

## Image Validation (Bounded Batch Streaming)

- **Batch size:** `64` images at a time | **Peak RAM (RSS):** `691.43 MB`
- **Valid / invalid:** `42,998` valid / `0` invalid
- **Observed dimensions:** `128 × 128` (`100%`)
- **Colour mode & format:** `RGB`, `PNG` (`100%`)
- **Encoded PNG sizes:** min `4,890` B, median `10,754` B, mean `11,030` B, 95th pct `15,329` B, max `22,252` B.

---

## Scientific Flags vs. Hidden `−99.0` Sentinel Values

> A **sentinel value** is a placeholder number (like `−99.0`) used by astronomy catalogs to mark missing/failed measurements without storing `NaN`.

| Flag Column | Flag = `0` (Clean) | Flag ≠ `0` (Flagged) | % Flagged | Breakdown |
| :--- | ---: | ---: | ---: | :--- |
| `flag_i` | `42,057` | `941` | `2.19%` | `{'0': 42057, '1': 941}` |
| `flag_g` | `41,837` | `1,161` | `2.70%` | `{'0': 41837, '1': 1161}` |
| `flag_sersic_i` | `42,363` | `635` | `1.48%` | `{'0': 42363, '1': 635}` |
| `flag_sersic_g` | `42,213` | `785` | `1.83%` | `{'0': 42213, '1': 785}` |

**Key discovery:** Although formal `NaN`/`null` count is `0`, exactly **`204` rows** store **`−99.0`** across all four scientific columns (`sersic_n_i`, `sersic_n_g`, `sn_per_pixel_i`, `sn_per_pixel_g`), and every one of those `204` rows has `flag_* == 1`. All rows remain preserved in `metadata.csv`, while clean physics tests explicitly exclude flagged and `−99.0` rows (`41,988` clean fits).

### Raw Numeric Summary (All `42,998` Rows Including Sentinels & Outliers)

| Column | Mean | Std | Min | Median | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `sersic_n_i` | `1.001` | `8.402` | `−99` | `0.925` | `774.08` |
| `sersic_n_g` | `0.878` | `8.731` | `−99` | `0.810` | `665.02` |
| `sn_per_pixel_i` | `21.22` | `18.51` | `−99` | `17.36` | `357.34` |
| `sn_per_pixel_g` | `16.78` | `13.01` | `−99` | `15.47` | `334.84` |

*(Extreme outliers preserved for inspection: `89` rows with `sersic_n_i > 20`, `68` rows with `sersic_n_g > 20`.)*

---

## Generated Initial Visualisations

- `outputs/figures/mod01_random_galaxy_sample_grid.png`
- `outputs/figures/mod01_image_dimension_summary.png`
- `outputs/figures/mod01_sersic_distributions.png`
- `outputs/figures/mod01_missing_and_flag_report.png`
- `outputs/figures/mod01_metadata_statistics.png`
