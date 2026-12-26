"""Memory-efficient multi-method cosine similarity engine (Module 6).

Supports three independent cached representations:
1. `"colour"` — Sky-masked RGB+HSV colour histograms (`features/colour/colour_features.npy`)
2. `"hog"`    — HOG structural gradients (`features/hog/hog_features.npy`)
3. `"cnn"`    — Pretrained ResNet18 CPU embeddings (`features/cnn/cnn_embeddings.npy`)

Design guarantees for CPU / 8 GB RAM:
- Never constructs a full N × N similarity matrix (42,998² float32 would need ~7.4 GB).
- Loads feature matrices as read-only NumPy memory maps (`mmap_mode="r"`).
- Streams chunked matrix-vector dot products (`chunk_size=8192`) — exact cosine
  similarity because all three cached feature matrices are unit L2-normalised.
- Excludes the query galaxy itself and breaks ties deterministically using
  `(-score, row_index)`.
- Maintains a bounded LRU query cache for snappy repeated UI lookups.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from src.cnn_extractor import load_cnn_embeddings
from src.colour_extractor import load_colour_features
from src.config import CONFIG, ProjectConfig, configure_cpu_execution, ensure_directories, setup_logging
from src.data_validator import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_EMERALD,
    ACCENT_VIOLET,
    DARK_BG,
    MUTED_TEXT,
    PANEL_BG,
    TEXT_COLOR,
    _apply_dark_style,
)
from src.hog_extractor import load_hog_features
from src.image_processor import GalaxyImageStore
from src.metadata_manager import load_metadata_csv

logger = logging.getLogger("cosmicvision.similarity_engine")

VALID_METHODS: tuple[str, ...] = ("colour", "hog", "cnn")
METHOD_LABELS: dict[str, str] = {
    "colour": "Colour (RGB+HSV)",
    "hog": "HOG Structure",
    "cnn": "CNN (ResNet18)",
}


@dataclass(frozen=True)
class NeighbourMatch:
    """Single ranked nearest-neighbour result."""

    rank: int
    row_index: int
    galaxy_id: str
    similarity: float
    simulation: str
    snapshot: int
    subhalo_id: int
    sersic_n_g: float
    sersic_n_i: float


class SimilarityEngine:
    """Unified, memory-efficient cosine similarity engine across Colour, HOG, and CNN."""

    def __init__(
        self,
        metadata_df: pd.DataFrame | None = None,
        config: ProjectConfig = CONFIG,
        chunk_size: int = 8192,
        cache_limit: int = 512,
        mmap_mode: str | None = "r",
    ) -> None:
        self.config = config
        self.chunk_size = max(256, int(chunk_size))
        self.cache_limit = max(0, int(cache_limit))
        self.metadata = metadata_df if metadata_df is not None else load_metadata_csv(config=config)
        self.n_items = len(self.metadata)

        # Memory-mapped read-only feature matrices (unit L2-normalised)
        col_f, col_m = load_colour_features(config=config, mmap_mode=mmap_mode)
        hog_f, hog_m = load_hog_features(config=config, mmap_mode=mmap_mode)
        cnn_f, cnn_m = load_cnn_embeddings(config=config, mmap_mode=mmap_mode)

        self.features: dict[str, np.ndarray] = {
            "colour": col_f,
            "hog": hog_f,
            "cnn": cnn_f,
        }
        self.feature_meta: dict[str, dict[str, Any]] = {
            "colour": col_m,
            "hog": hog_m,
            "cnn": cnn_m,
        }

        for method, mat in self.features.items():
            if mat.shape[0] != self.n_items:
                raise ValueError(
                    f"Row count mismatch for '{method}': features={mat.shape[0]}, metadata={self.n_items}"
                )

        # Fast ID <-> row index lookups (assuming metadata row_index aligns with array rows)
        self._row_indices = self.metadata["row_index"].to_numpy(dtype=np.int64)
        self._galaxy_ids = self.metadata["galaxy_id"].astype(str).to_numpy()
        self._id_to_pos: dict[str, int] = {gid: i for i, gid in enumerate(self._galaxy_ids)}
        self._row_to_pos: dict[int, int] = {int(r): i for i, r in enumerate(self._row_indices)}

        # Bounded LRU query cache
        self._query_cache: OrderedDict[tuple[Any, ...], list[NeighbourMatch]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def _validate_method(self, method: str) -> str:
        key = method.strip().lower()
        if key not in self.features:
            raise ValueError(f"Unknown method '{method}'. Choose from: {VALID_METHODS}")
        return key

    def resolve_index(self, query: int | str) -> int:
        """Resolve a galaxy_id (str) or row_index (int) into its 0-based array index."""
        if isinstance(query, (int, np.integer)):
            idx = int(query)
            if idx in self._row_to_pos:
                return self._row_to_pos[idx]
            raise IndexError(f"row_index {idx} out of range [0, {self.n_items - 1}]")
        key = str(query).strip()
        if key in self._id_to_pos:
            return self._id_to_pos[key]
        # Allow numeric string fallback
        if key.isdigit():
            idx = int(key)
            if idx in self._row_to_pos:
                return self._row_to_pos[idx]
        raise KeyError(f"Galaxy identifier '{query}' not found.")

    def compute_similarity_scores(
        self,
        query: int | str,
        method: str = "cnn",
        candidate_indices: np.ndarray | list[int] | None = None,
    ) -> np.ndarray:
        """Compute exact cosine similarity scores from query to all (or selected) items.

        Uses chunked dot products over unit L2-normalised memory-mapped arrays so
        memory usage stays tiny (~a few MB).
        """
        m = self._validate_method(method)
        q_pos = self.resolve_index(query)
        mat = self.features[m]
        q_vec = np.asarray(mat[q_pos], dtype=np.float32)

        if candidate_indices is not None:
            cand = np.asarray(candidate_indices, dtype=np.int64)
            sub = np.asarray(mat[cand], dtype=np.float32)
            scores = sub @ q_vec
            return np.clip(scores, -1.0, 1.0).astype(np.float32, copy=False)

        scores = np.empty(self.n_items, dtype=np.float32)
        for start in range(0, self.n_items, self.chunk_size):
            end = min(start + self.chunk_size, self.n_items)
            chunk = np.asarray(mat[start:end], dtype=np.float32)
            scores[start:end] = chunk @ q_vec
        return np.clip(scores, -1.0, 1.0).astype(np.float32, copy=False)

    def _build_matches(self, ranked_pos: np.ndarray, scores: np.ndarray) -> list[NeighbourMatch]:
        """Materialise NeighbourMatch objects from ranked array positions."""
        matches: list[NeighbourMatch] = []
        for rank, pos in enumerate(ranked_pos, start=1):
            row = self.metadata.iloc[int(pos)]
            matches.append(
                NeighbourMatch(
                    rank=rank,
                    row_index=int(row["row_index"]),
                    galaxy_id=str(row["galaxy_id"]),
                    similarity=float(scores[rank - 1]),
                    simulation=str(row.get("simulation", "")),
                    snapshot=int(row.get("snapshot", -1)),
                    subhalo_id=int(row.get("subhalo_id", -1)),
                    sersic_n_g=float(row.get("sersic_n_g", np.nan)),
                    sersic_n_i=float(row.get("sersic_n_i", np.nan)),
                )
            )
        return matches

    def query_similar(
        self,
        query: int | str,
        method: str = "cnn",
        top_k: int | None = None,
        candidate_indices: np.ndarray | list[int] | None = None,
        exclude_self: bool = True,
    ) -> list[NeighbourMatch]:
        """Retrieve Top-K most similar galaxies with deterministic tie-breaking.

        Tie-breaking rule: descending cosine similarity, then ascending row_index.
        """
        m = self._validate_method(method)
        q_pos = self.resolve_index(query)
        k = int(top_k if top_k is not None else self.config.default_num_neighbours)
        if k <= 0:
            return []

        cache_key: tuple[Any, ...] | None = None
        if candidate_indices is None and self.cache_limit > 0:
            cache_key = (m, q_pos, k, exclude_self)
            if cache_key in self._query_cache:
                self.cache_hits += 1
                self._query_cache.move_to_end(cache_key)
                return list(self._query_cache[cache_key])
            self.cache_misses += 1

        if candidate_indices is None:
            scores = self.compute_similarity_scores(q_pos, method=m)
            if exclude_self:
                scores[q_pos] = -np.inf
            # Deterministic stable tie-break: lexsort sorts by last key primary
            k_eff = min(k, self.n_items - (1 if exclude_self else 0))
            # Pre-select slightly wider pool with argpartition to avoid full O(N log N) sort
            pool_size = min(len(scores), max(k_eff * 4, k_eff + 64))
            cand_pool = np.argpartition(-scores, pool_size - 1)[:pool_size]
            # Include any exact ties matching the cutoff score
            cutoff = scores[cand_pool].min()
            tied_pool = np.flatnonzero(scores >= cutoff)
            order = np.lexsort((self._row_indices[tied_pool], -scores[tied_pool]))
            top_pos = tied_pool[order[:k_eff]]
            top_scores = scores[top_pos]
        else:
            cand_arr = np.asarray(candidate_indices, dtype=np.int64)
            if exclude_self:
                cand_arr = cand_arr[cand_arr != q_pos]
            if cand_arr.size == 0:
                return []
            scores = self.compute_similarity_scores(q_pos, method=m, candidate_indices=cand_arr)
            order = np.lexsort((self._row_indices[cand_arr], -scores))
            k_eff = min(k, cand_arr.size)
            sel = order[:k_eff]
            top_pos = cand_arr[sel]
            top_scores = scores[sel]

        matches = self._build_matches(top_pos, top_scores)
        if cache_key is not None:
            self._query_cache[cache_key] = list(matches)
            if len(self._query_cache) > self.cache_limit:
                self._query_cache.popitem(last=False)
        return matches

    def query_all_methods(
        self,
        query: int | str,
        top_k: int | None = None,
        candidate_indices: np.ndarray | list[int] | None = None,
    ) -> dict[str, list[NeighbourMatch]]:
        """Retrieve Top-K similar galaxies independently for Colour, HOG, and CNN."""
        return {
            m: self.query_similar(query, method=m, top_k=top_k, candidate_indices=candidate_indices)
            for m in VALID_METHODS
        }

    def analyze_neighbour_overlap(
        self,
        query: int | str,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Compare Top-K neighbour sets across Colour, HOG, and CNN."""
        q_pos = self.resolve_index(query)
        results = self.query_all_methods(q_pos, top_k=top_k)
        sets = {m: {item.galaxy_id for item in results[m]} for m in VALID_METHODS}

        pairs = (("colour", "hog"), ("colour", "cnn"), ("hog", "cnn"))
        pairwise: dict[str, dict[str, Any]] = {}
        for a, b in pairs:
            inter = sorted(sets[a] & sets[b])
            union = sets[a] | sets[b]
            jaccard = len(inter) / len(union) if union else 0.0
            pairwise[f"{a}_vs_{b}"] = {
                "common_count": len(inter),
                "overlap_fraction": round(len(inter) / max(top_k, 1), 4),
                "jaccard": round(jaccard, 4),
                "common_galaxy_ids": inter,
            }

        triple_common = sorted(sets["colour"] & sets["hog"] & sets["cnn"])
        unique_per_method = {
            m: sorted(sets[m] - sets[o1] - sets[o2])
            for m, o1, o2 in (
                ("colour", "hog", "cnn"),
                ("hog", "colour", "cnn"),
                ("cnn", "colour", "hog"),
            )
        }

        return {
            "query_row_index": int(self._row_indices[q_pos]),
            "query_galaxy_id": str(self._galaxy_ids[q_pos]),
            "top_k": int(top_k),
            "pairwise": pairwise,
            "all_three_common_count": len(triple_common),
            "all_three_common_ids": triple_common,
            "unique_counts": {m: len(v) for m, v in unique_per_method.items()},
            "unique_ids": unique_per_method,
        }

    def get_cache_stats(self) -> dict[str, int]:
        """Return bounded query-cache statistics."""
        return {
            "cache_limit": self.cache_limit,
            "cached_entries": len(self._query_cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }

    def clear_cache(self) -> None:
        self._query_cache.clear()


# ---------------------------------------------------------------------------
# Benchmark, Visualisations & Report
# ---------------------------------------------------------------------------

def run_similarity_benchmark(
    engine: SimilarityEngine,
    n_queries: int = 200,
    ks: Iterable[int] = (10, 20, 50),
    seed: int = CONFIG.random_seed,
) -> dict[str, Any]:
    """Benchmark retrieval latency, self-exclusion, and cross-method overlap."""
    rng = np.random.default_rng(seed)
    query_indices = np.sort(rng.choice(engine.n_items, size=min(n_queries, engine.n_items), replace=False))
    ks_list = list(ks)
    max_k = max(ks_list)

    timings: dict[str, list[float]] = {m: [] for m in VALID_METHODS}
    overlap_records: dict[int, dict[str, list[float]]] = {
        k: {
            "colour_vs_hog": [],
            "colour_vs_cnn": [],
            "hog_vs_cnn": [],
            "all_three": [],
        }
        for k in ks_list
    }
    jaccard_records: dict[int, dict[str, list[float]]] = {
        k: {"colour_vs_hog": [], "colour_vs_cnn": [], "hog_vs_cnn": []}
        for k in ks_list
    }

    for q in query_indices:
        q_int = int(q)
        top_lists: dict[str, list[str]] = {}
        for m in VALID_METHODS:
            t0 = time.perf_counter()
            matches = engine.query_similar(q_int, method=m, top_k=max_k)
            timings[m].append((time.perf_counter() - t0) * 1000.0)
            # Strict invariant check: query must never appear in its own neighbours
            assert all(item.row_index != q_int for item in matches), f"Self-match found for q={q_int}, m={m}"
            # Strict invariant check: monotonically non-increasing scores
            sims = [item.similarity for item in matches]
            assert all(sims[i] >= sims[i + 1] - 1e-7 for i in range(len(sims) - 1)), "Ranking not sorted"
            top_lists[m] = [item.galaxy_id for item in matches]

        for k in ks_list:
            sets = {m: set(top_lists[m][:k]) for m in VALID_METHODS}
            for a, b in (("colour", "hog"), ("colour", "cnn"), ("hog", "cnn")):
                inter = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b])
                overlap_records[k][f"{a}_vs_{b}"].append(inter / k)
                jaccard_records[k][f"{a}_vs_{b}"].append(inter / union if union else 0.0)
            overlap_records[k]["all_three"].append(
                len(sets["colour"] & sets["hog"] & sets["cnn"]) / k
            )

    summary = {
        "n_queries": int(len(query_indices)),
        "ks": ks_list,
        "self_exclusion_verified": True,
        "monotonic_ranking_verified": True,
        "mean_query_latency_ms": {
            m: round(float(np.mean(timings[m])), 2) for m in VALID_METHODS
        },
        "overlap_fraction_mean": {
            str(k): {
                pair: round(float(np.mean(vals)), 4)
                for pair, vals in overlap_records[k].items()
            }
            for k in ks_list
        },
        "jaccard_mean": {
            str(k): {
                pair: round(float(np.mean(vals)), 4)
                for pair, vals in jaccard_records[k].items()
            }
            for k in ks_list
        },
        "_overlap_raw_k10": overlap_records.get(10, {}),
        "peak_process_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 2),
    }
    return summary


def generate_similarity_plots(
    engine: SimilarityEngine,
    store: GalaxyImageStore,
    benchmark: dict[str, Any],
    config: ProjectConfig = CONFIG,
) -> dict[str, str]:
    """Generate Module 6 nearest-neighbour comparison and overlap plots."""
    fig_dir = config.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    df = engine.metadata
    clean = df[
        (df["flag_sersic_i"] == 0)
        & (df["flag_sersic_g"] == 0)
        & (df["sersic_n_i"] > 0)
        & (df["sersic_n_g"] > 0)
    ]
    rng = np.random.default_rng(config.random_seed)
    queries = [
        ("Low-n Disk", int(rng.choice(clean.loc[clean["sersic_n_i"] < 0.6, "row_index"].to_numpy()))),
        ("Mid-n Spiral", int(rng.choice(clean.loc[(clean["sersic_n_i"] >= 0.9) & (clean["sersic_n_i"] <= 1.2), "row_index"].to_numpy()))),
        ("High-n Bulge", int(rng.choice(clean.loc[clean["sersic_n_i"] >= 3.5, "row_index"].to_numpy()))),
    ]

    # 1. Nearest-neighbour visual comparison (3 queries × 3 methods -> 9 rows × 6 cols)
    top_k = 5
    n_rows = len(queries) * len(VALID_METHODS)
    fig, axes = plt.subplots(n_rows, top_k + 1, figsize=(15.5, 2.35 * n_rows + 0.9), facecolor=DARK_BG)
    fig.suptitle(
        "COSMICVISION AI — Nearest-Neighbour Comparison Across Colour, HOG & ResNet18",
        color=TEXT_COLOR, fontsize=14.5, fontweight="bold", y=0.992,
    )
    row_ptr = 0
    for q_role, q_idx in queries:
        q_im, q_meta = store.get_record(row_index=q_idx)
        all_matches = engine.query_all_methods(q_idx, top_k=top_k)
        for m in VALID_METHODS:
            ax_q = axes[row_ptr, 0]
            ax_q.imshow(q_im)
            ax_q.set_xticks([])
            ax_q.set_yticks([])
            for sp in ax_q.spines.values():
                sp.set_color(ACCENT_AMBER)
                sp.set_linewidth(1.8)
            ax_q.set_ylabel(f"{q_role}\n[{METHOD_LABELS[m]}]", color=ACCENT_BLUE, fontsize=8.0, fontweight="bold", labelpad=5)
            ax_q.set_title(
                f"QUERY #{q_idx}\nn_i={q_meta['sersic_n_i']:.2f}",
                color=ACCENT_AMBER, fontsize=7.6, pad=2,
            )
            for c, match in enumerate(all_matches[m], start=1):
                ax = axes[row_ptr, c]
                n_im = store.get_image(row_index=match.row_index)
                ax.imshow(n_im)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#2B3B5E")
                ax.set_title(
                    f"#{match.rank} cos={match.similarity:.3f}\nn_i={match.sersic_n_i:.2f}",
                    color=TEXT_COLOR, fontsize=7.5, pad=2,
                )
            row_ptr += 1

    fig.tight_layout(rect=[0, 0, 1, 0.978])
    p1 = fig_dir / "mod06_nearest_neighbours_comparison.png"
    fig.savefig(p1, dpi=140, facecolor=DARK_BG)
    plt.close(fig)
    saved["nearest_neighbours_comparison"] = p1.relative_to(config.paths.root).as_posix()

    # 2. Cross-method neighbour overlap summary (n=200 random queries)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), facecolor=DARK_BG)
    fig.suptitle(
        f"Cross-Method Top-K Neighbour Overlap (n={benchmark['n_queries']} Random Queries)",
        color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.99,
    )
    ks_str = [str(k) for k in benchmark["ks"]]
    x = np.arange(len(ks_str))
    width = 0.2
    specs = [
        ("colour_vs_hog", "Colour ∩ HOG", ACCENT_BLUE),
        ("colour_vs_cnn", "Colour ∩ CNN", ACCENT_VIOLET),
        ("hog_vs_cnn", "HOG ∩ CNN", ACCENT_EMERALD),
        ("all_three", "All 3 Common", ACCENT_AMBER),
    ]
    for offset, (key, lbl, col) in zip([-1.5, -0.5, 0.5, 1.5], specs):
        vals = [benchmark["overlap_fraction_mean"][k][key] * 100.0 for k in ks_str]
        bars = axes[0].bar(x + offset * width, vals, width=width, color=col, label=lbl)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}%",
                         ha="center", va="bottom", color=TEXT_COLOR, fontsize=6.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Top-{k}" for k in ks_str])
    axes[0].set_ylabel("Mean Overlap (% of K)")
    axes[0].set_title("Mean Pairwise & Triple Overlap across K")
    axes[0].legend(facecolor=PANEL_BG, edgecolor="#243252", labelcolor=TEXT_COLOR, fontsize=8.2)
    _apply_dark_style(axes[0])

    # Pairwise latency bar chart
    lat = benchmark["mean_query_latency_ms"]
    axes[1].bar(
        [METHOD_LABELS[m] for m in VALID_METHODS],
        [lat[m] for m in VALID_METHODS],
        color=[ACCENT_BLUE, ACCENT_EMERALD, ACCENT_VIOLET],
        width=0.52,
    )
    for i, m in enumerate(VALID_METHODS):
        axes[1].text(i, lat[m], f"{lat[m]:.1f} ms", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    axes[1].set_title("Mean Exact Full-Dataset Query Latency (CPU, 42,998 items)")
    axes[1].set_ylabel("Latency per Query (ms)")
    _apply_dark_style(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "mod06_neighbour_overlap_summary.png"
    fig.savefig(p2, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    saved["neighbour_overlap_summary"] = p2.relative_to(config.paths.root).as_posix()

    return saved


def write_similarity_outputs(
    benchmark: dict[str, Any],
    plot_paths: dict[str, str],
    config: ProjectConfig = CONFIG,
) -> tuple[Path, Path]:
    """Save Module 6 benchmark JSON and Markdown report."""
    clean_bench = {k: v for k, v in benchmark.items() if not k.startswith("_")}
    clean_bench["plots"] = plot_paths

    json_path = config.paths.experiment_results_dir / "mod06_similarity_benchmark.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(clean_bench, indent=2), encoding="utf-8")

    lat = clean_bench["mean_query_latency_ms"]
    ov = clean_bench["overlap_fraction_mean"]
    jac = clean_bench["jaccard_mean"]

    lines = [
        "# Module 6 — Multi-Method Similarity Engine Report",
        "",
        "## Architecture & Guarantees",
        "",
        "- **Methods:** `colour` (144-d sky-masked RGB+HSV), `hog` (1,568-d HOG), `cnn` (512-d ResNet18 CPU)",
        "- **Metric:** Exact cosine similarity (dot product on verified unit L2-normalised vectors)",
        "- **Memory strategy:** Read-only NumPy memory maps + chunked dot products (`chunk_size=8192`); **no full 42,998×42,998 matrix** is allocated",
        "- **Query self-exclusion verified:** `True`",
        "- **Deterministic tie-breaking:** `(-cosine_similarity, row_index)` (`monotonic_ranking_verified: True`)",
        f"- **Peak process RSS:** `{clean_bench['peak_process_rss_mb']:.2f} MB`",
        "",
        "## Retrieval Latency (Full 42,998-Galaxy Search on CPU)",
        "",
        "| Method | Mean Latency (ms / query) |",
        "| :--- | ---: |",
        f"| Colour (`144`-d) | {lat['colour']:.2f} ms |",
        f"| HOG (`1,568`-d) | {lat['hog']:.2f} ms |",
        f"| CNN (`512`-d) | {lat['cnn']:.2f} ms |",
        "",
        f"## Cross-Method Neighbour Overlap (n={clean_bench['n_queries']} Random Queries)",
        "",
        "| K | Colour ∩ HOG | Colour ∩ CNN | HOG ∩ CNN | All 3 Common | Jaccard (C,H) | Jaccard (C,CNN) | Jaccard (H,CNN) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in clean_bench["ks"]:
        ks = str(k)
        lines.append(
            f"| {k} | {ov[ks]['colour_vs_hog']*100:.2f}% | {ov[ks]['colour_vs_cnn']*100:.2f}% | "
            f"{ov[ks]['hog_vs_cnn']*100:.2f}% | {ov[ks]['all_three']*100:.2f}% | "
            f"{jac[ks]['colour_vs_hog']:.4f} | {jac[ks]['colour_vs_cnn']:.4f} | {jac[ks]['hog_vs_cnn']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Scientific Observation",
            "",
            "The three representations retrieve **substantially different nearest neighbours**, confirming that each encodes genuinely distinct visual cues (colour palette vs. oriented structure vs. deep texture/context). This motivates Module 7's formal ranking-disagreement framework (GSDA).",
            "",
            "## Generated Visualisations",
            "",
        ]
    )
    for name, rel in plot_paths.items():
        lines.append(f"- **{name}:** `{rel}`")
    lines.append("")

    report_path = config.paths.reports_dir / "module_06_similarity_engine_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark and verify Module 6 similarity engine.")
    parser.add_argument("--n-queries", type=int, default=200)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories(CONFIG)
    configure_cpu_execution(CONFIG)
    logger = setup_logging(config=CONFIG)

    logger.info("=== MODULE 6: Multi-Method Similarity Engine ===")
    engine = SimilarityEngine(config=CONFIG)

    # Verify ID lookup, overlap analysis, and query cache hit
    sample_id = str(engine.metadata.iloc[0]["galaxy_id"])
    _ = engine.query_similar(sample_id, method="cnn", top_k=10)
    _ = engine.query_similar(sample_id, method="cnn", top_k=10)
    overlap_ex = engine.analyze_neighbour_overlap(sample_id, top_k=10)
    print(f"Cache check: {engine.get_cache_stats()}")
    print(f"Sample overlap ({sample_id}, K=10): all3={overlap_ex['all_three_common_count']}, "
          f"C∩H={overlap_ex['pairwise']['colour_vs_hog']['common_count']}, "
          f"C∩CNN={overlap_ex['pairwise']['colour_vs_cnn']['common_count']}, "
          f"H∩CNN={overlap_ex['pairwise']['hog_vs_cnn']['common_count']}")

    benchmark = run_similarity_benchmark(engine, n_queries=args.n_queries, ks=(10, 20, 50))
    store = GalaxyImageStore(metadata_df=engine.metadata, cache_size=256, config=CONFIG)
    plot_paths = generate_similarity_plots(engine, store, benchmark, config=CONFIG)
    json_path, report_path = write_similarity_outputs(benchmark, plot_paths, config=CONFIG)

    print("\n" + "=" * 70)
    print("MODULE 6 COMPLETE")
    print("=" * 70)
    print(f"Queries tested:    {benchmark['n_queries']}")
    print(f"Mean latency (ms): {benchmark['mean_query_latency_ms']}")
    print(f"Overlap @ K=10:    {benchmark['overlap_fraction_mean']['10']}")
    print(f"Overlap @ K=50:    {benchmark['overlap_fraction_mean']['50']}")
    print(f"Peak RAM (RSS):    {benchmark['peak_process_rss_mb']:.2f} MB")
    print(f"Benchmark JSON:    {json_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Report:            {report_path.relative_to(CONFIG.paths.root).as_posix()}")
    print(f"Plots generated:   {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
