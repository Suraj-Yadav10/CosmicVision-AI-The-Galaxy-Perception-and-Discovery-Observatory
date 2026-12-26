"""Galaxy Similarity Disagreement Atlas (GSDA) tests (Module 14)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.disagreement_atlas import (
    compute_gsds_for_galaxy,
    run_synthetic_gsds_tests,
)
from src.similarity_engine import SimilarityEngine


def test_synthetic_gsds_mathematical_properties() -> None:
    res = run_synthetic_gsds_tests()
    assert res["all_passed"] is True
    assert res["identical_gsds"] == 0.0
    assert abs(res["two_same_one_reversed_gsds"] - (4.0 / 3.0)) < 1e-4
    assert 0.85 <= res["random_perm_mean_gsds_100"] <= 1.15
    assert res["constant_vector_flagged"] is True


def test_live_gsds_both_modes() -> None:
    engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
    pool = np.arange(0, 1000, 5, dtype=np.int64)

    r_union = compute_gsds_for_galaxy(engine, 33758, mode="union_top_k", top_k=15)
    assert 33758 not in r_union["candidate_indices"]
    assert 0.0 <= r_union["gsds"] <= (4.0 / 3.0) + 1e-6

    r_pool = compute_gsds_for_galaxy(engine, 33758, mode="shared_pool", pool_indices=pool)
    assert 33758 not in r_pool["candidate_indices"]
    assert 0.0 <= r_pool["gsds"] <= (4.0 / 3.0) + 1e-6


def test_cached_gsds_scores_csv() -> None:
    p = CONFIG.paths.data_metadata_dir / "gsds_scores.csv"
    assert p.is_file()
    df = pd.read_csv(p)
    assert len(df) == 1500
    assert df["gsds_pool"].between(0.0, (4.0 / 3.0) + 1e-5).all()
    assert df["gsds_union"].between(0.0, (4.0 / 3.0) + 1e-5).all()
