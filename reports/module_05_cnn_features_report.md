# Module 5: CNN Feature Extraction Report (ResNet18 CPU)

> **Related guide:** See [README.md, Section 10: CNN Features](../README.md#10-cnn-features) for a beginner-friendly explanation of CNNs and embeddings.

A **Convolutional Neural Network (CNN)** learns layered visual filters that detect edges, textures, and complex patterns. **ResNet18** is a compact, CPU-friendly 18-layer CNN pretrained on **ImageNet-1K** (everyday terrestrial photos).

---

## Model & Extraction Configuration

- **Cached array:** `features/cnn/cnn_embeddings.npy` (`42,998 × 512`, `float32`, **`83.98 MB`**, memory-mapped)
- **Backbone:** `resnet18` (`ResNet18_Weights.IMAGENET1K_V1`), `eval()` mode, `torch.inference_mode()` (no training/gradients).
- **Feature extraction:** Classification head replaced by `nn.Identity()`, returning the `512`-d global-average-pooled vector (**embedding**) from `layer4`.
- **Input size:** Native **`128 × 128`** (avoids artificial upsampling blur and runs ~3× faster on CPU than `224 × 224`).
- **Preprocessing:** RGB → `[0, 1]` → ImageNet mean/std normalisation (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
- **Device / Batch size:** `cpu` / `16` (with checkpoint/resume every 50 batches).
- **Performance:** **`363.9s` (~6m04s)** | Peak RAM **`664.96 MB`** (ending at `251 MB`).

---

## Numerical Validation

- **Non-finite values (`NaN`/`inf`):** `0`
- **All-zero rows:** `0`
- **Value range:** `[0, 0.553]`
- **Mean L2 norm:** `1` (maximum deviation from `1`: **`1.80 × 10⁻⁷`**)
- **Exact-zero sparsity:** `31.82%`
- **Pairwise cosine preview (`n = 400`):** `0.810 ± 0.099`.

---

## What These Embeddings Represent & Key Limitations

- **Representation:** Multi-scale textures, bright-core-to-halo contrast, contours, and colour cues learned from natural scenes.
- **ImageNet domain shift (verified read-only diagnostic, `n = 3,000`):**
  - Because `57.39%` of pixels are dark sky, normalised pixel means sit at `(−1.723, −1.581, −1.379)` rather than ImageNet's expected `0`.
  - Embeddings show strong **anisotropy** (`‖μ‖₂ = 0.902`): almost all galaxies point into a narrow cone dominated by a few channels (e.g., dims `273`, `147`, `96`, `401`).
  - `230 / 512` channels (`44.9%`) have `std < 0.01`, and effective rank is **`16.96 / 512`** (`3.3%` of nominal capacity).
- **Why kept as the baseline:** Preserving the standard pretrained ResNet18 baseline lets GSDA honestly evaluate how an off-the-shelf CNN behaves on synthetic galaxy images. No supervised fine-tuning on Sérsic indices was performed (to avoid circularity in GSDA).

---

## Generated Visualisations

- `outputs/figures/mod05_cnn_embedding_summary.png`
- `outputs/figures/mod05_cnn_activation_profiles.png`
