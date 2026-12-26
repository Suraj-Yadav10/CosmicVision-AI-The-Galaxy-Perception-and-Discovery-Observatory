"""Dataset, metadata, lazy image store, and grid tests (Module 14)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.grid_generator import GalaxyGridGenerator, GridFilter
from src.image_processor import GalaxyImageStore, normalize_image, validate_image
from src.metadata_manager import load_metadata_csv


def test_config_is_cpu_only_and_relative() -> None:
    assert CONFIG.device == "cpu"
    assert CONFIG.dataset_id == "HITS-AIN/IllustrisTNG_SKIRT_SDSS"
    summary = CONFIG.to_summary_dict()
    assert summary["paths"]["root"] == "."


def test_metadata_integrity() -> None:
    df = load_metadata_csv(config=CONFIG)
    assert len(df) == 42998
    assert df["galaxy_id"].is_unique
    assert df["subhalo_key"].is_unique
    assert int(df.isna().sum().sum()) == 0

    required_cols = {
        "row_index", "galaxy_id", "subhalo_key", "simulation", "snapshot",
        "subhalo_id", "sersic_n_i", "sersic_n_g", "sn_per_pixel_i",
        "sn_per_pixel_g", "flag_i", "flag_g", "flag_sersic_i", "flag_sersic_g",
    }
    assert required_cols.issubset(df.columns)
    # Verified sentinel -99.0 count preserved in metadata.csv
    assert int((df["sersic_n_i"] == -99.0).sum()) == 204
    assert int((df["sersic_n_g"] == -99.0).sum()) == 204


def test_dataset_summary_json() -> None:
    p = CONFIG.paths.data_metadata_dir / "dataset_summary.json"
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["dataset"]["total_rows"] == 42998
    assert data["image_validation"]["valid_images"] == 42998
    assert data["image_validation"]["invalid_images"] == 0
    assert data["image_validation"]["all_expected_dimensions"] is True


def test_lazy_image_store_and_transforms() -> None:
    store = GalaxyImageStore(cache_size=16, config=CONFIG)
    gid = str(store.metadata.iloc[0]["galaxy_id"])
    im, meta = store.get_record(galaxy_id=gid)
    ok, issues = validate_image(im, expected_size=(128, 128), require_rgb=True)
    assert ok and issues == []
    assert meta["galaxy_id"] == gid

    arr01 = normalize_image(im, method="scale_01")
    assert arr01.shape == (128, 128, 3)
    assert float(arr01.min()) >= 0.0 and float(arr01.max()) <= 1.0

    _ = store.get_image(galaxy_id=gid)
    assert store.get_cache_stats()["cache_hits"] >= 1


def test_grid_arrangements_and_filters() -> None:
    gen = GalaxyGridGenerator(config=CONFIG)
    orig1 = gen.build_original_grid(page=1, page_size=12)
    orig2 = gen.build_original_grid(page=2, page_size=12)
    assert [it.row_index for it in orig1.items] == list(range(12))
    assert [it.row_index for it in orig2.items] == list(range(12, 24))

    r1 = gen.build_random_grid(seed=42, page=1, page_size=12)
    r2 = gen.build_random_grid(seed=42, page=1, page_size=12)
    r3 = gen.build_random_grid(seed=99, page=1, page_size=12)
    assert [it.galaxy_id for it in r1.items] == [it.galaxy_id for it in r2.items]
    assert [it.galaxy_id for it in r1.items] != [it.galaxy_id for it in r3.items]

    sim = gen.build_similarity_grid(reference=3899, method="cnn", page=1, page_size=12)
    assert sim.items[0].is_query and sim.items[0].row_index == 3899
    scores = [it.similarity for it in sim.items[1:]]
    assert all(scores[i] >= scores[i + 1] - 1e-7 for i in range(len(scores) - 1))

    flt = GridFilter(simulations=("TNG50-1",), clean_sersic_only=True, min_sersic_n_i=1.5)
    fg = gen.build_original_grid(page=1, page_size=10, filters=flt)
    assert fg.total_items > 0
    assert all(it.simulation == "TNG50-1" and it.sersic_n_i >= 1.5 for it in fg.items)
