"""Reusable physics-style numerical formatting utilities for CosmicVision AI.

Formats numbers for *display only* without modifying underlying numeric arrays,
DataFrames, statistical calculations, or exported CSV/JSON files.

Rules:
- Uses the true multiplication symbol `×`, never the letter `x`.
- Uses Unicode superscript exponents (`⁰¹²³⁴⁵⁶⁷⁸⁹⁻`) for readability.
- Uses ~3 significant figures and strips unnecessary trailing zeros.
- Displays exact zero as `"0"`.
- Uses scientific notation when `0 < |value| < 0.001` or `|value| >= 10,000`.
- Displays values in `[0.001, 10,000)` as ordinary decimals.
- Uses the true minus sign `−` for negative values.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import pandas as pd

_SUPERSCRIPT_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_MINUS = "−"


def to_superscript(text: int | str) -> str:
    """Convert an integer exponent (e.g. -18) into Unicode superscripts (`⁻¹⁸`)."""
    return str(text).translate(_SUPERSCRIPT_MAP)


def _strip_trailing_zeros(num_str: str) -> str:
    """Remove redundant trailing decimal zeros and dangling decimal points."""
    if "." in num_str:
        num_str = num_str.rstrip("0").rstrip(".")
    return num_str


def format_scientific(
    value: Any,
    sig_figs: int = 3,
    small_threshold: float = 1e-3,
    large_threshold: float = 1e4,
    strip_zeros: bool = True,
) -> str:
    """Format a number in physics-style scientific notation when extreme, else decimal.

    Args:
        value: Numeric value (int, float, numpy scalar) or None.
        sig_figs: Approximate significant figures (default 3).
        small_threshold: Non-zero values strictly smaller in magnitude use sci notation.
        large_threshold: Values greater than or equal in magnitude use sci notation.
        strip_zeros: Remove unnecessary trailing zeros after the decimal point.

    Returns:
        Formatted display string. Does not mutate the input value.
    """
    if value is None:
        return "N/A"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)

    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return f"{_MINUS}∞" if x < 0 else "∞"
    if x == 0.0:
        return "0"

    sign = _MINUS if x < 0 else ""
    ax = abs(x)
    sf = max(1, int(sig_figs))

    # Scientific notation for |x| < 0.001 or |x| >= 10,000
    if ax < small_threshold or ax >= large_threshold:
        exp = math.floor(math.log10(ax))
        mantissa = ax / (10.0**exp)
        mantissa = round(mantissa, sf - 1)
        if mantissa >= 10.0:
            mantissa /= 10.0
            exp += 1
        m_str = f"{mantissa:.{sf - 1}f}"
        if strip_zeros:
            m_str = _strip_trailing_zeros(m_str)
        return f"{sign}{m_str} × 10{to_superscript(exp)}"

    # Ordinary decimal for 0.001 <= |x| < 10,000
    exp = math.floor(math.log10(ax))
    decimals = max(0, (sf - 1) - exp)
    rounded = round(ax, decimals)
    # Guard against rounding up to 10,000 (e.g. 9999.9 -> 10000 -> 1 × 10⁴)
    if rounded >= large_threshold:
        return format_scientific(
            (-rounded if x < 0 else rounded),
            sig_figs=sf,
            small_threshold=small_threshold,
            large_threshold=large_threshold,
            strip_zeros=strip_zeros,
        )
    out = f"{rounded:.{decimals}f}"
    if strip_zeros:
        out = _strip_trailing_zeros(out)
    return f"{sign}{out}"


def format_p_value(value: Any, sig_figs: int = 3, explain_underflow: bool = True) -> str:
    """Format a p-value or FDR q-value cleanly in physics-style scientific notation.

    Notes float64 underflow (`0.0`) transparently when `explain_underflow=True`.
    """
    if value is None:
        return "N/A"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "NaN"
    if x == 0.0:
        return "< 1 × 10⁻³⁰⁰ (underflow)" if explain_underflow else "0"
    return format_scientific(x, sig_figs=sig_figs)


def format_decimal(value: Any, decimals: int = 3, strip_zeros: bool = False) -> str:
    """Format ordinary bounded metrics (e.g. GSDS, cosine similarity) cleanly."""
    if value is None:
        return "N/A"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return f"{_MINUS}∞" if x < 0 else "∞"
    if x == 0.0:
        return "0"
    sign = _MINUS if x < 0 else ""
    s = f"{abs(x):.{max(0, decimals)}f}"
    if strip_zeros:
        s = _strip_trailing_zeros(s)
    return f"{sign}{s}"


def format_fdr_table_for_display(
    fdr_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build `(display_df, raw_df)` from Module 10 FDR hypothesis rows.

    `raw_df` keeps exact full-precision numeric values unchanged for export/inspection.
    `display_df` renders physics-style scientific notation for UI readability.
    """
    raw_df = pd.DataFrame(fdr_rows)
    if raw_df.empty:
        return raw_df.copy(), raw_df

    display_rows: list[dict[str, str]] = []
    for row in fdr_rows:
        sig = bool(row.get("significant_0_05", False))
        display_rows.append(
            {
                "Hypothesis Test": str(row.get("test", "")),
                "Raw p-value": format_p_value(row.get("raw_p")),
                "FDR-Adjusted q-value": format_p_value(row.get("fdr_q")),
                "Significant (q < 0.05)": "Yes — strong evidence" if sig else "No — insufficient evidence",
            }
        )
    return pd.DataFrame(display_rows), raw_df


def format_dataframe_for_display(
    df: pd.DataFrame,
    scientific_cols: Iterable[str] = (),
    decimal_cols: dict[str, int] | None = None,
    sig_figs: int = 3,
) -> pd.DataFrame:
    """Return a *display copy* of a DataFrame with selected columns formatted.

    The original numeric DataFrame is never modified.
    """
    out = df.copy()
    sci_set = set(scientific_cols)
    dec_map = decimal_cols or {}

    for col in out.columns:
        if col in sci_set:
            out[col] = out[col].map(lambda v: format_scientific(v, sig_figs=sig_figs))
        elif col in dec_map:
            d = dec_map[col]
            out[col] = out[col].map(lambda v, dec=d: format_decimal(v, decimals=dec, strip_zeros=True))
    return out
