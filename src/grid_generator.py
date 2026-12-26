"""Interactive grid generator & paginated gallery backend (Module 8).

Implements the three mandatory CosmicVision AI grid arrangements plus an
optional cluster-based grid for Module 9:
    - A. `original`   : Exact original dataset order (`row_index` ascending).
    - B. `random`     : Reproducible seeded permutation (supports re-shuffling).
    - C. `similarity` : Reference galaxy + Top-K / paginated neighbours ranked
                        by descending cosine similarity (`colour`, `hog`, or `cnn`).
    - D. `cluster`    : Filtered/ordered by unsupervised cluster labels (Module 9).

Also provides composable metadata filtering, galaxy ID search, pagination,
lazy page image loading, neighbour highlighting metadata, and a dark-astronomy
PIL montage renderer shared by both Gradio (Module 12) and Streamlit (Module 13).
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.config import CONFIG, ProjectConfig, configure_cpu_execution, ensure_directories, setup_logging
from src.image_processor import GalaxyImageStore
from src.similarity_engine import METHOD_LABELS, SimilarityEngine

logger = logging.getLogger("cosmicvision.grid_generator")


@dataclass(frozen=True)
class GridFilter:
    """Composable metadata filters for paginated galaxy exploration."""

    simulations: tuple[str, ...] | None = None
    snapshots: tuple[int, ...] | None = None
    min_sersic_n_i: float | None = None
    max_sersic_n_i: float | None = None
    min_sersic_n_g: float | None = None
    max_sersic_n_g: float | None = None
    clean_sersic_only: bool = False
    cluster_id: int | None = None


@dataclass(frozen=True)
class GridItem:
    """Single item placed into a grid cell."""

    position_in_grid: int
    row_index: int
    galaxy_id: str
    simulation: str
    snapshot: int
    subhalo_id: int
    sersic_n_g: float
    sersic_n_i: float
    sn_per_pixel_g: float
    sn_per_pixel_i: float
    similarity: float | None = None
    is_query: bool = False
    is_highlighted: bool = False
    cluster_id: int | None = None
    caption: str = ""


@dataclass
class GridPage:
    """Paginated grid result containing metadata items for one page only."""

    mode: str
    page: int
    page_size: int
    total_items: int
    total_pages: int
    items: list[GridItem] = field(default_factory=list)
    seed: int | None = None
    method: str | None = None
    reference_galaxy_id: str | None = None


class GalaxyGridGenerator:
    """Backend powering Original, Random, Similarity, and Cluster galaxy grids."""

    def __init__(
        self,
        metadata_df: pd.DataFrame | None = None,
        similarity_engine: SimilarityEngine | None = None,
        image_store: GalaxyImageStore | None = None,
        config: ProjectConfig = CONFIG,
    ) -> None:
        self.config = config
        self.engine = similarity_engine or SimilarityEngine(metadata_df=metadata_df, config=config)
        self.metadata = self.engine.metadata
        self.store = image_store or GalaxyImageStore(
            metadata_df=self.metadata, cache_size=256, config=config
        )
        self._id_strings = self.metadata["galaxy_id"].astype(str)

    def available_simulations(self) -> list[str]:
        """Return sorted simulation names present in the dataset."""
        return sorted(self.metadata["simulation"].astype(str).unique().tolist())

    def available_snapshots(self, simulation: str | None = None) -> list[int]:
        """Return sorted snapshot integers (optionally scoped to a simulation)."""
        df = self.metadata
        if simulation and simulation != "All":
            df = df[df["simulation"] == simulation]
        return sorted(int(s) for s in df["snapshot"].unique().tolist())

    def filter_indices(
        self,
        filters: GridFilter | None = None,
        cluster_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply composable metadata filters and return matching row indices."""
        n = len(self.metadata)
        if filters is None:
            return np.arange(n, dtype=np.int64)

        mask = np.ones(n, dtype=bool)
        df = self.metadata

        if filters.simulations:
            mask &= df["simulation"].isin(filters.simulations).to_numpy()
        if filters.snapshots:
            mask &= df["snapshot"].isin(filters.snapshots).to_numpy()
        if filters.clean_sersic_only:
            mask &= (
                (df["flag_sersic_g"] == 0)
                & (df["flag_sersic_i"] == 0)
                & (df["sersic_n_g"] > 0)
                & (df["sersic_n_i"] > 0)
            ).to_numpy()
        if filters.min_sersic_n_i is not None:
            mask &= (df["sersic_n_i"] >= filters.min_sersic_n_i).to_numpy()
        if filters.max_sersic_n_i is not None:
            mask &= (df["sersic_n_i"] <= filters.max_sersic_n_i).to_numpy()
        if filters.min_sersic_n_g is not None:
            mask &= (df["sersic_n_g"] >= filters.min_sersic_n_g).to_numpy()
        if filters.max_sersic_n_g is not None:
            mask &= (df["sersic_n_g"] <= filters.max_sersic_n_g).to_numpy()
        if filters.cluster_id is not None and cluster_labels is not None:
            mask &= (np.asarray(cluster_labels) == int(filters.cluster_id))

        return np.flatnonzero(mask).astype(np.int64)

    def search_galaxy_ids(self, query_text: str, limit: int = 25) -> pd.DataFrame:
        """Search galaxies by exact or substring match on `galaxy_id` or `subhalo_id`."""
        q = str(query_text).strip()
        if not q:
            return self.metadata.iloc[0:0]
        mask = self._id_strings.str.contains(q, case=False, regex=False)
        if q.isdigit():
            mask = mask | (self.metadata["row_index"] == int(q)) | (self.metadata["subhalo_id"] == int(q))
        return self.metadata.loc[mask].head(limit).copy()

    def _row_to_item(
        self,
        pos_in_grid: int,
        row_index: int,
        similarity: float | None = None,
        is_query: bool = False,
        is_highlighted: bool = False,
        cluster_id: int | None = None,
    ) -> GridItem:
        row = self.metadata.iloc[int(row_index)]
        gid = str(row["galaxy_id"])
        n_g = float(row["sersic_n_g"])
        n_i = float(row["sersic_n_i"])
        if is_query:
            caption = f"QUERY | {gid}\nn_g={n_g:.2f} | n_i={n_i:.2f}"
        elif similarity is not None:
            caption = f"{gid}\ncos={similarity:.3f} | n_i={n_i:.2f}"
        elif cluster_id is not None:
            caption = f"C{cluster_id} | {gid}\nn_g={n_g:.2f} | n_i={n_i:.2f}"
        else:
            caption = f"#{int(row['row_index'])} | {gid}\nn_g={n_g:.2f} | n_i={n_i:.2f}"

        return GridItem(
            position_in_grid=pos_in_grid,
            row_index=int(row["row_index"]),
            galaxy_id=gid,
            simulation=str(row["simulation"]),
            snapshot=int(row["snapshot"]),
            subhalo_id=int(row["subhalo_id"]),
            sersic_n_g=n_g,
            sersic_n_i=n_i,
            sn_per_pixel_g=float(row["sn_per_pixel_g"]),
            sn_per_pixel_i=float(row["sn_per_pixel_i"]),
            similarity=similarity,
            is_query=is_query,
            is_highlighted=is_highlighted,
            cluster_id=cluster_id,
            caption=caption,
        )

    def _paginate(self, indices: np.ndarray, page: int, page_size: int) -> tuple[np.ndarray, int, int]:
        eff_size = max(1, int(page_size))
        total = int(len(indices))
        total_pages = max(1, math.ceil(total / eff_size)) if total > 0 else 1
        eff_page = min(max(1, int(page)), total_pages)
        start = (eff_page - 1) * eff_size
        end = min(start + eff_size, total)
        return indices[start:end], eff_page, total_pages

    def build_original_grid(
        self,
        page: int = 1,
        page_size: int = 20,
        filters: GridFilter | None = None,
        highlight_ids: set[str] | None = None,
    ) -> GridPage:
        """Arrangement A: exact original dataset order (`row_index` ascending)."""
        indices = self.filter_indices(filters)
        page_idx, eff_page, total_pages = self._paginate(indices, page, page_size)
        hl = highlight_ids or set()
        items = [
            self._row_to_item(
                i, int(ridx), is_highlighted=(str(self.metadata.iloc[int(ridx)]["galaxy_id"]) in hl)
            )
            for i, ridx in enumerate(page_idx)
        ]
        return GridPage(
            mode="original",
            page=eff_page,
            page_size=page_size,
            total_items=int(len(indices)),
            total_pages=total_pages,
            items=items,
        )

    def build_random_grid(
        self,
        seed: int = CONFIG.random_seed,
        page: int = 1,
        page_size: int = 20,
        filters: GridFilter | None = None,
        highlight_ids: set[str] | None = None,
    ) -> GridPage:
        """Arrangement B: reproducible seeded randomisation of galaxy ordering."""
        indices = self.filter_indices(filters)
        rng = np.random.default_rng(int(seed))
        shuffled = rng.permutation(indices)
        page_idx, eff_page, total_pages = self._paginate(shuffled, page, page_size)
        hl = highlight_ids or set()
        items = [
            self._row_to_item(
                i, int(ridx), is_highlighted=(str(self.metadata.iloc[int(ridx)]["galaxy_id"]) in hl)
            )
            for i, ridx in enumerate(page_idx)
        ]
        return GridPage(
            mode="random",
            page=eff_page,
            page_size=page_size,
            total_items=int(len(shuffled)),
            total_pages=total_pages,
            items=items,
            seed=int(seed),
        )

    def build_similarity_grid(
        self,
        reference: int | str,
        method: str = "cnn",
        page: int = 1,
        page_size: int = 20,
        filters: GridFilter | None = None,
        include_reference_first: bool = True,
    ) -> GridPage:
        """Arrangement C: reference galaxy followed by neighbours sorted by similarity."""
        ref_pos = self.engine.resolve_index(reference)
        ref_gid = str(self.metadata.iloc[ref_pos]["galaxy_id"])

        cand = self.filter_indices(filters)
        cand = cand[cand != ref_pos]
        if cand.size == 0:
            items = [self._row_to_item(0, ref_pos, similarity=1.0, is_query=True)] if include_reference_first else []
            return GridPage(
                mode="similarity", page=1, page_size=page_size, total_items=len(items),
                total_pages=1, items=items, method=method, reference_galaxy_id=ref_gid,
            )

        # Score candidate subset (memory-safe) and sort deterministically
        scores = self.engine.compute_similarity_scores(ref_pos, method=method, candidate_indices=cand)
        order = np.lexsort((cand, -scores))
        ranked_cand = cand[order]
        ranked_scores = scores[order]

        if include_reference_first:
            full_idx = np.concatenate([[ref_pos], ranked_cand])
            full_scores = np.concatenate([[1.0], ranked_scores])
        else:
            full_idx = ranked_cand
            full_scores = ranked_scores

        page_idx, eff_page, total_pages = self._paginate(full_idx, page, page_size)
        start = (eff_page - 1) * max(1, int(page_size))
        page_scores = full_scores[start : start + len(page_idx)]

        items: list[GridItem] = []
        for i, (ridx, sc) in enumerate(zip(page_idx, page_scores)):
            is_q = include_reference_first and int(ridx) == ref_pos and start + i == 0
            items.append(
                self._row_to_item(
                    i, int(ridx), similarity=float(sc), is_query=is_q, is_highlighted=is_q
                )
            )

        return GridPage(
            mode="similarity",
            page=eff_page,
            page_size=page_size,
            total_items=int(len(full_idx)),
            total_pages=total_pages,
            items=items,
            method=method,
            reference_galaxy_id=ref_gid,
        )

    def build_cluster_grid(
        self,
        cluster_labels: np.ndarray,
        cluster_id: int | None = None,
        page: int = 1,
        page_size: int = 20,
        filters: GridFilter | None = None,
    ) -> GridPage:
        """Arrangement D: group/filter galaxies by unsupervised cluster assignments."""
        labels = np.asarray(cluster_labels)
        if len(labels) != len(self.metadata):
            raise ValueError(f"cluster_labels length {len(labels)} != metadata {len(self.metadata)}")

        indices = self.filter_indices(filters, cluster_labels=labels)
        if cluster_id is not None:
            indices = indices[labels[indices] == int(cluster_id)]
        else:
            # Stable sort by cluster label then row_index
            order = np.lexsort((indices, labels[indices]))
            indices = indices[order]

        page_idx, eff_page, total_pages = self._paginate(indices, page, page_size)
        items = [
            self._row_to_item(i, int(ridx), cluster_id=int(labels[int(ridx)]))
            for i, ridx in enumerate(page_idx)
        ]
        return GridPage(
            mode="cluster",
            page=eff_page,
            page_size=page_size,
            total_items=int(len(indices)),
            total_pages=total_pages,
            items=items,
        )

    def load_page_images(
        self,
        grid_page: GridPage,
        thumbnail_size: tuple[int, int] | None = None,
    ) -> list[tuple[Image.Image, GridItem]]:
        """Lazily fetch images ONLY for the items present in a single GridPage."""
        pairs: list[tuple[Image.Image, GridItem]] = []
        for item in grid_page.items:
            im = self.store.get_image(
                row_index=item.row_index,
                as_thumbnail=(thumbnail_size is not None),
                thumbnail_size=thumbnail_size or (96, 96),
            )
            pairs.append((im, item))
        return pairs

    def render_grid_montage(
        self,
        grid_page: GridPage,
        cols: int = 5,
        tile_size: int = 128,
        padding: int = 10,
        title: str | None = None,
    ) -> Image.Image:
        """Render a dark-astronomy Pillow montage image for any GridPage."""
        n = len(grid_page.items)
        eff_cols = max(1, min(cols, max(n, 1)))
        eff_rows = max(1, math.ceil(n / eff_cols))
        caption_h = 34
        header_h = 38 if title else 10

        canvas_w = padding + eff_cols * (tile_size + padding)
        canvas_h = header_h + padding + eff_rows * (tile_size + caption_h + padding)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (7, 11, 24))
        draw = ImageDraw.Draw(canvas)

        if title:
            draw.text((padding, 11), title, fill=(230, 236, 247))

        pairs = self.load_page_images(grid_page)
        for idx, (im, item) in enumerate(pairs):
            r = idx // eff_cols
            c = idx % eff_cols
            x0 = padding + c * (tile_size + padding)
            y0 = header_h + padding + r * (tile_size + caption_h + padding)

            tile = im.resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            canvas.paste(tile, (x0, y0))

            if item.is_query:
                border = (251, 191, 36)  # Amber
                bw = 3
            elif item.is_highlighted:
                border = (56, 189, 248)  # Blue
                bw = 2
            else:
                border = (43, 59, 94)
                bw = 1
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile_size, y0 + tile_size], outline=border, width=bw)

            line1 = f"#{item.row_index} {item.simulation}"
            if item.is_query:
                line2 = f"QUERY | n_i={item.sersic_n_i:.2f}"
            elif item.similarity is not None:
                line2 = f"cos={item.similarity:.3f} | n_i={item.sersic_n_i:.2f}"
            else:
                line2 = f"n_g={item.sersic_n_g:.2f} | n_i={item.sersic_n_i:.2f}"

            draw.text((x0 + 1, y0 + tile_size + 4), line1[:22], fill=(148, 163, 184))
            draw.text((x0 + 1, y0 + tile_size + 18), line2[:22], fill=(230, 236, 247))

        return canvas


def run_grid_validation_tests(gen: GalaxyGridGenerator) -> dict[str, Any]:
    """Verify invariants of Original, Random, Similarity, Cluster, Search, and Filter grids."""
    # A. Original grid preserves exact ascending row_index
    orig_p1 = gen.build_original_grid(page=1, page_size=20)
    orig_p2 = gen.build_original_grid(page=2, page_size=20)
    assert [it.row_index for it in orig_p1.items] == list(range(20))
    assert [it.row_index for it in orig_p2.items] == list(range(20, 40))
    assert set(it.galaxy_id for it in orig_p1.items).isdisjoint(it.galaxy_id for it in orig_p2.items)

    # B. Random grid reproducibility + re-shuffling
    rand_a1 = gen.build_random_grid(seed=42, page=1, page_size=20)
    rand_a2 = gen.build_random_grid(seed=42, page=1, page_size=20)
    rand_b = gen.build_random_grid(seed=99, page=1, page_size=20)
    assert [it.galaxy_id for it in rand_a1.items] == [it.galaxy_id for it in rand_a2.items]
    assert [it.galaxy_id for it in rand_a1.items] != [it.galaxy_id for it in rand_b.items]

    # C. Similarity grid: reference first, strictly non-increasing cosine scores, no duplicates
    ref_id = str(gen.metadata.iloc[100]["galaxy_id"])
    sim_grid = gen.build_similarity_grid(reference=ref_id, method="cnn", page=1, page_size=20)
    assert sim_grid.items[0].is_query and sim_grid.items[0].galaxy_id == ref_id
    neigh_sims = [it.similarity for it in sim_grid.items[1:]]
    assert all(neigh_sims[i] >= neigh_sims[i + 1] - 1e-7 for i in range(len(neigh_sims) - 1))
    assert len({it.galaxy_id for it in sim_grid.items}) == len(sim_grid.items)

    # D. Composable filters
    flt = GridFilter(simulations=("TNG50-1",), clean_sersic_only=True, min_sersic_n_i=1.5)
    flt_grid = gen.build_original_grid(page=1, page_size=20, filters=flt)
    assert flt_grid.total_items > 0
    assert all(it.simulation == "TNG50-1" and it.sersic_n_i >= 1.5 for it in flt_grid.items)

    # E. Search by exact galaxy_id and substring
    hits_exact = gen.search_galaxy_ids(ref_id)
    assert len(hits_exact) == 1 and str(hits_exact.iloc[0]["galaxy_id"]) == ref_id
    hits_sub = gen.search_galaxy_ids("TNG50-1", limit=10)
    assert len(hits_sub) == 10

    # F. Cluster grid smoke test (synthetic labels)
    fake_labels = np.arange(len(gen.metadata)) % 5
    cl_grid = gen.build_cluster_grid(fake_labels, cluster_id=3, page=1, page_size=15)
    assert all(it.cluster_id == 3 for it in cl_grid.items)

    return {
        "all_passed": True,
        "original_grid_pages_disjoint": True,
        "random_seed_reproducible": True,
        "random_different_seed_changes_order": True,
        "similarity_grid_sorted_and_unique": True,
        "filtered_tng50_high_n_count": int(flt_grid.total_items),
        "exact_search_verified": True,
        "cluster_grid_verified": True,
    }


def main() -> int:
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)
    logger.info("=== MODULE 8: Grid Generation & Visual Exploration ===")

    gen = GalaxyGridGenerator(config=CONFIG)
    tests = run_grid_validation_tests(gen)
    print(f"Grid validation tests PASSED: {tests}")

    fig_dir = CONFIG.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Render all 3 mandatory grid arrangements
    g_orig = gen.build_original_grid(page=1, page_size=20)
    im_orig = gen.render_grid_montage(
        g_orig, cols=5, tile_size=128,
        title="COSMICVISION AI - A. ORIGINAL GRID (Dataset Rows 0-19, Page 1/2150)",
    )
    p_orig = fig_dir / "mod08_original_grid.png"
    im_orig.save(p_orig)

    g_rand = gen.build_random_grid(seed=CONFIG.random_seed, page=1, page_size=20)
    im_rand = gen.render_grid_montage(
        g_rand, cols=5, tile_size=128,
        title=f"COSMICVISION AI - B. RANDOM GRID (Seed={CONFIG.random_seed}, Page 1/2150)",
    )
    p_rand = fig_dir / "mod08_random_grid.png"
    im_rand.save(p_rand)

    ref_idx = 3899  # Low-n spiral disk from Module 6 example
    g_sim = gen.build_similarity_grid(reference=ref_idx, method="cnn", page=1, page_size=20)
    im_sim = gen.render_grid_montage(
        g_sim, cols=5, tile_size=128,
        title=f"COSMICVISION AI - C. SIMILARITY GRID ({METHOD_LABELS['cnn']}, Query={g_sim.reference_galaxy_id})",
    )
    p_sim = fig_dir / "mod08_similarity_grid.png"
    im_sim.save(p_sim)

    report_lines = [
        "# Module 8 — Grid Generation & Visual Exploration Report",
        "",
        "## Implemented Grid Arrangements",
        "",
        "| Arrangement | Method | Key Features |",
        "| :--- | :--- | :--- |",
        "| **A. Original Grid** | `build_original_grid()` | Exact dataset order (`row_index` ascending), stable `galaxy_id` |",
        "| **B. Random Grid** | `build_random_grid(seed=...)` | Reproducible seeded permutation, repeatable reshuffling |",
        "| **C. Similarity Grid** | `build_similarity_grid(reference, method=...)` | Reference galaxy + neighbours sorted by cosine similarity |",
        "| **D. Cluster Grid** | `build_cluster_grid(labels, cluster_id=...)` | Ready for Module 9 unsupervised clustering |",
        "",
        "## Additional Backend Capabilities",
        "",
        "- Composable `GridFilter` (`simulations`, `snapshots`, `sersic_n_i` / `sersic_n_g` bounds, `clean_sersic_only`, `cluster_id`).",
        "- Exact and substring `search_galaxy_ids()`.",
        "- Lazy single-page pagination (`load_page_images()` loads only the current page, never all 42,998 images).",
        "- Dark-astronomy PIL montage renderer (`render_grid_montage()`) with highlighted query/neighbour borders.",
        "",
        "## Automated Validation Tests",
        "",
        f"- **All passed:** `{tests['all_passed']}`",
        f"- **Filtered count (`TNG50-1`, clean Sérsic, `n_i ≥ 1.5`):** `{tests['filtered_tng50_high_n_count']:,}`",
        "",
        "## Rendered Proof Grids",
        "",
        f"- **Original:** `{p_orig.relative_to(CONFIG.paths.root).as_posix()}`",
        f"- **Random:** `{p_rand.relative_to(CONFIG.paths.root).as_posix()}`",
        f"- **Similarity:** `{p_sim.relative_to(CONFIG.paths.root).as_posix()}`",
        "",
    ]
    report_path = CONFIG.paths.reports_dir / "module_08_grid_generator_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n" + "=" * 70)
    print("MODULE 8 COMPLETE")
    print("=" * 70)
    print(f"Original grid:   {p_orig.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Random grid:     {p_rand.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Similarity grid: {p_sim.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:          {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"LRU cache stats: {gen.store.get_cache_stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
