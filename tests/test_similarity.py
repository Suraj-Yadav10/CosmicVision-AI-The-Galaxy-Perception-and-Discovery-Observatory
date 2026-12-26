"""Similarity engine unit & integration tests (Module 14)."""

from __future__ import annotations

import pytest

from src.config import CONFIG
from src.similarity_engine import VALID_METHODS, SimilarityEngine


def test_similarity_self_exclusion_and_ordering() -> None:
    engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
    q = 3899
    for m in VALID_METHODS:
        matches = engine.query_similar(q, method=m, top_k=15)
        assert len(matches) == 15
        assert all(item.row_index != q for item in matches)
        sims = [item.similarity for item in matches]
        assert all(sims[i] >= sims[i + 1] - 1e-7 for i in range(len(sims) - 1))
        assert all(-1.0 <= s <= 1.0 for s in sims)


def test_similarity_cache_and_overlap() -> None:
    engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
    gid = str(engine.metadata.iloc[0]["galaxy_id"])
    r1 = engine.query_similar(gid, method="cnn", top_k=10)
    r2 = engine.query_similar(gid, method="cnn", top_k=10)
    assert [x.galaxy_id for x in r1] == [x.galaxy_id for x in r2]
    assert engine.get_cache_stats()["cache_hits"] >= 1

    ov = engine.analyze_neighbour_overlap(gid, top_k=10)
    assert ov["query_galaxy_id"] == gid
    for pair in ("colour_vs_hog", "colour_vs_cnn", "hog_vs_cnn"):
        assert 0.0 <= ov["pairwise"][pair]["jaccard"] <= 1.0


def test_invalid_inputs_raise() -> None:
    engine = SimilarityEngine(config=CONFIG, mmap_mode="r")
    with pytest.raises(KeyError):
        engine.query_similar("NON_EXISTENT_GALAXY_ID", method="cnn", top_k=5)
    with pytest.raises(ValueError):
        engine.query_similar(0, method="invalid_method", top_k=5)
