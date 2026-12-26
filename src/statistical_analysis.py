"""Reusable statistical inference helpers (Module 10).

Provides non-parametric and parametric correlation estimates with bootstrap
95% confidence intervals, group comparison tests (Mann-Whitney U,
Kruskal-Wallis H, two-sample KS), effect sizes, and Benjamini-Hochberg FDR
multiple-testing correction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kendalltau, kruskal, ks_2samp, mannwhitneyu, pearsonr, spearmanr


def bootstrap_ci(
    x: np.ndarray,
    stat_fn: Any,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for a 1D statistic."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = arr.size
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(stat_fn(arr[idx]))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def correlation_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "spearman",
    n_boot: int = 600,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Compute Spearman, Pearson, or Kendall correlation with bootstrap 95% CI."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xv, yv = xa[mask], ya[mask]
    n = int(xv.size)
    if n < 5:
        return {
            "method": method, "n": n, "estimate": float("nan"),
            "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
        }

    if method == "spearman":
        est, p_val = spearmanr(xv, yv)
        fn = lambda a, b: spearmanr(a, b)[0]
    elif method == "pearson":
        est, p_val = pearsonr(xv, yv)
        fn = lambda a, b: pearsonr(a, b)[0]
    elif method == "kendall":
        est, p_val = kendalltau(xv, yv, variant="b")
        fn = lambda a, b: kendalltau(a, b, variant="b")[0]
    else:
        raise ValueError(f"Unsupported method '{method}'. Choose spearman, pearson, or kendall.")

    rng = np.random.default_rng(seed)
    # Subsample bootstrap only when n is huge to stay fast on CPU
    if n > 12000:
        sub_idx = rng.choice(n, size=12000, replace=False)
        xb, yb = xv[sub_idx], yv[sub_idx]
    else:
        xb, yb = xv, yv

    nb = xb.size
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, nb, size=nb)
        boots[i] = float(fn(xb[idx], yb[idx]))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "method": method,
        "n": n,
        "estimate": round(float(est), 4),
        "p_value": float(f"{p_val:.3e}"),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def compare_two_groups(
    group_a: np.ndarray,
    group_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    n_boot: int = 600,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two independent numeric samples (Mann-Whitney U, KS, medians, Cliff's delta)."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    u_stat, u_p = mannwhitneyu(a, b, alternative="two-sided")
    ks_stat, ks_p = ks_2samp(a, b)
    # Rank-biserial effect size derived from Mann-Whitney U: r = 1 - 2U / (n1*n2)
    rank_biserial = 1.0 - (2.0 * float(u_stat)) / float(a.size * b.size)
    med_a = float(np.median(a))
    med_b = float(np.median(b))
    ci_a = bootstrap_ci(a, np.median, n_boot=n_boot, seed=seed)
    ci_b = bootstrap_ci(b, np.median, n_boot=n_boot, seed=seed + 1)

    return {
        "group_a": name_a,
        "group_b": name_b,
        "n_a": int(a.size),
        "n_b": int(b.size),
        "median_a": round(med_a, 4),
        "median_a_ci95": [round(ci_a[0], 4), round(ci_a[1], 4)],
        "median_b": round(med_b, 4),
        "median_b_ci95": [round(ci_b[0], 4), round(ci_b[1], 4)],
        "median_diff_a_minus_b": round(med_a - med_b, 4),
        "mannwhitney_u": round(float(u_stat), 1),
        "mannwhitney_p": float(f"{u_p:.3e}"),
        "rank_biserial_r": round(rank_biserial, 4),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p": float(f"{ks_p:.3e}"),
    }


def compare_multiple_groups(
    groups: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Kruskal-Wallis H test across two or more groups with epsilon-squared effect size."""
    clean_groups = {
        k: np.asarray(v, dtype=np.float64)[np.isfinite(v)]
        for k, v in groups.items()
    }
    labels = list(clean_groups.keys())
    arrays = [clean_groups[k] for k in labels]
    h_stat, p_val = kruskal(*arrays)
    n_total = sum(a.size for a in arrays)
    k_groups = len(arrays)
    # Epsilon-squared effect size for Kruskal-Wallis: (H - k + 1) / (N - k)
    eps_sq = max(0.0, (float(h_stat) - k_groups + 1) / max(n_total - k_groups, 1))

    return {
        "groups": labels,
        "n_per_group": {k: int(clean_groups[k].size) for k in labels},
        "medians": {k: round(float(np.median(clean_groups[k])), 4) for k in labels},
        "iqrs": {
            k: round(
                float(np.percentile(clean_groups[k], 75) - np.percentile(clean_groups[k], 25)), 4
            )
            for k in labels
        },
        "kruskal_H": round(float(h_stat), 2),
        "p_value": float(f"{p_val:.3e}"),
        "epsilon_squared": round(eps_sq, 4),
    }


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    pv = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m, dtype=np.float64)
    adj[-1] = min(1.0, ranked[-1])
    for i in range(m - 2, -1, -1):
        rank = i + 1
        adj[i] = min(adj[i + 1], ranked[i] * m / rank)
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(f"{v:.3e}") for v in out]
