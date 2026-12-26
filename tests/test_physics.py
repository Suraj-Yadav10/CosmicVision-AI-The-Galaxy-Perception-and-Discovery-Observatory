"""Physics, statistical analysis, and clustering tests (Module 14)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.metadata_manager import load_metadata_csv
from src.physics_analysis import get_clean_sersic_mask, sersic_b_n, sersic_intensity
from src.statistical_analysis import (
    benjamini_hochberg_fdr,
    compare_two_groups,
    correlation_with_ci,
)


def test_sersic_profile_mathematics() -> None:
    # Exact canonical b_n values
    assert abs(float(sersic_b_n(0.5)) - 0.693147) < 1e-5
    assert abs(float(sersic_b_n(1.0)) - 1.678347) < 1e-5
    assert abs(float(sersic_b_n(2.0)) - 3.672061) < 1e-5
    assert abs(float(sersic_b_n(4.0)) - 7.669249) < 1e-5

    r = np.array([0.5, 1.0, 2.0, 4.0])
    for n in (0.5, 1.0, 2.0, 4.0):
        prof = sersic_intensity(r, n=n, i_e=3.5)
        assert abs(float(prof[1]) - 3.5) < 1e-10
        assert np.all(np.diff(prof) < 0.0)


def test_clean_sersic_mask_excludes_sentinels_and_flags() -> None:
    df = load_metadata_csv(config=CONFIG)
    mask = get_clean_sersic_mask(df)
    clean = df.loc[mask]
    assert len(clean) == 41988
    assert (clean["sersic_n_i"] > 0).all()
    assert (clean["sersic_n_g"] > 0).all()
    assert (clean["flag_sersic_i"] == 0).all()
    assert (clean["flag_sersic_g"] == 0).all()


def test_statistical_helpers() -> None:
    rng = np.random.default_rng(7)
    x = np.linspace(0, 10, 200)
    y = 2.0 * x + rng.normal(0, 0.5, size=200)
    corr = correlation_with_ci(x, y, method="spearman", n_boot=200)
    assert corr["estimate"] > 0.95
    assert corr["ci_low"] <= corr["estimate"] <= corr["ci_high"]

    g = compare_two_groups(x + 5.0, x, n_boot=200)
    assert g["median_diff_a_minus_b"] > 4.0
    assert g["mannwhitney_p"] < 1e-10

    qvals = benjamini_hochberg_fdr([0.001, 0.02, 0.5])
    assert all(0.0 <= q <= 1.0 for q in qvals)
    assert qvals[0] <= qvals[1] <= qvals[2]


def test_clustering_sample_artifact() -> None:
    p = CONFIG.paths.data_metadata_dir / "clustering_sample.csv"
    assert p.is_file()
    df = pd.read_csv(p)
    assert len(df) == 3000
    for col in ("cluster_colour", "cluster_hog", "cluster_cnn"):
        assert col in df.columns
        assert df[col].nunique() == 6
