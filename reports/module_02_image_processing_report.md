# Module 2: Image Processing & Data Exploration Report

> **Related guide:** See [README.md, Section 6: Complete Project Workflow](../README.md#6-complete-project-workflow) and [Section 7: Image Processing](../README.md#7-image-processing).

This module builds a **non-destructive** image pipeline (original dataset images are never altered or duplicated) and measures pixel brightness, colours, and image-quality extremes across all `42,998` galaxies.

---

## Pipeline Transformations (Explained Simply)

| Stage | Function | What It Does | Source Altered? |
| :--- | :--- | :--- | :--- |
| Decode | `decode_image()` | Turns raw PNG bytes from Parquet into a viewable image in RAM. | No |
| RGB Convert | `ensure_rgb()` | Guarantees 3 colour channels (Red, Green, Blue). | No |
| Validate | `validate_image()` | Checks size (`128 × 128`), RGB mode, and finite pixel values. | No |
| Resize | `resize_image()` | Optional resizing when a model needs a different size. | No |
| Normalise | `normalize_image()` | Converts pixel integers (`0 to 255`) into floats: `scale_01` (`0 to 1`), `imagenet` (mean/std scaling for ResNet18), or `zscore`. | No |
| Thumbnail | `make_thumbnail()` | Creates small sharp previews for fast web-app galleries. | No |
| Lazy Lookup | `GalaxyImageStore` | Loads only the requested galaxy on demand with a bounded **LRU cache** (`256` images max). | No |

---

## Full-Dataset Streaming Image Statistics

- **Images analyzed:** `42,998` (batch size `64`, **peak RAM `646.52 MB`**)
- **Mean luminance (`0 to 255`):** `21.69` (median `21.33`, range `4.49 to 79.51`). *Luminance is perceived brightness combining Red, Green, and Blue (`0.299R + 0.587G + 0.114B`).*
- **Near-black sky fraction (`max RGB ≤ 5`):** mean **`57.39%`**, median **`59.52%`**.

### RGB Channel Summary

| Channel | Mean Intensity | Median Intensity | Std Across Galaxies | Mean Within-Image Std |
| :--- | ---: | ---: | ---: | ---: |
| Red (R) | `20.15` | `19.62` | `6.16` | `38.50` |
| Green (G) | `22.47` | `22.15` | `5.64` | `42.81` |
| Blue (B) | `21.65` | `21.24` | `5.13` | `42.13` |

- **Channel-mean correlations:** `r(R, G) = 0.947`, `r(G, B) = 0.936`, **`r(R, B) = 0.775`**.  
  *What it means:* Red and Blue vary more independently than Red and Green, capturing the physical contrast between **bluer star-forming disks** and **redder bulge-dominated galaxies** (visible as a bimodal `R − B` colour balance curve).

---

## Image-Quality Inspection (No Records Deleted)

- **Near-blank images (`std_lum < 2`):** `0`
- **Low-contrast images (`std_lum < 10`):** `0`
- **Images with any pixel at `255`:** **`42,998`** (`100%`)
- **Images with `> 1%` saturated pixels:** **`0`**

**What this tells us:** Every image has at least one peak pixel stretched to `255` (typical per-galaxy display scaling when creating RGB PNGs), which creates a tiny bump near `252 to 255` in the log histogram. Meanwhile, a few flagged outliers (such as `#34916`, `flag_i = 1`) are visibly pixelated cutouts.

---

## Key Takeaway for Next Modules

Because **`57.39%` of every image is near-black sky**, Module 3 (Colour Histograms) tests masking out dark sky pixels (`max RGB > 5`) so colour comparisons focus on galaxy light rather than empty space.

---

## Generated Visualisations

- `outputs/figures/mod02_rgb_histograms.png`
- `outputs/figures/mod02_brightness_distribution.png`
- `outputs/figures/mod02_rgb_channel_analysis.png`
- `outputs/figures/mod02_galaxy_gallery_by_morphology.png`
- `outputs/figures/mod02_image_quality_inspection.png`
