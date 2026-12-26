"""Feature cache integrity and extractor tests (Module 14)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.cnn_extractor import load_cnn_embeddings
from src.colour_extractor import extract_colour_vector, load_colour_features
from src.config import CONFIG
from src.hog_extractor import extract_hog_vector, load_hog_features


def _check_matrix_sample(mat: np.ndarray, expected_shape: tuple[int, int]) -> None:
    assert mat.shape == expected_shape
    assert mat.dtype == np.float32
    idx = np.linspace(0, mat.shape[0] - 1, 500, dtype=int)
    sub = np.asarray(mat[idx], dtype=np.float32)
    assert np.isfinite(sub).all()
    norms = np.linalg.norm(sub, axis=1)
    assert np.all(norms > 0.999) and np.all(norms < 1.001)


def test_cached_colour_features() -> None:
    mat, meta = load_colour_features(config=CONFIG, mmap_mode="r")
    _check_matrix_sample(mat, (42998, 144))
    assert meta["validation"]["unit_norm_ok"] is True


def test_cached_hog_features() -> None:
    mat, meta = load_hog_features(config=CONFIG, mmap_mode="r")
    _check_matrix_sample(mat, (42998, 1568))
    assert meta["validation"]["unit_norm_ok"] is True


def test_cached_cnn_embeddings() -> None:
    mat, meta = load_cnn_embeddings(config=CONFIG, mmap_mode="r")
    _check_matrix_sample(mat, (42998, 512))
    assert meta["validation"]["unit_norm_ok"] is True


def test_colour_and_hog_on_synthetic_image() -> None:
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[32:96, 32:96, 0] = 180
    arr[40:88, 40:88, 2] = 220
    im = Image.fromarray(arr, mode="RGB")

    cv = extract_colour_vector(im, rgb_bins=32, include_hsv=True, hsv_bins=16, bg_threshold=5)
    assert cv.shape == (144,)
    assert np.isfinite(cv).all()
    assert abs(float(np.linalg.norm(cv)) - 1.0) < 1e-4

    hv = extract_hog_vector(im, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    assert hv.shape == (1568,)
    assert np.isfinite(hv).all()
    assert abs(float(np.linalg.norm(hv)) - 1.0) < 1e-4
