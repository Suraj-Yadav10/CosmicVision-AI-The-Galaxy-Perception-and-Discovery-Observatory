"""Tests for physics-style scientific formatting and Research Findings."""

from __future__ import annotations

import pandas as pd

from src.config import CONFIG
from src.findings_narrator import build_research_findings, render_finding_markdown
from src.formatting import (
    format_dataframe_for_display,
    format_decimal,
    format_fdr_table_for_display,
    format_p_value,
    format_scientific,
)


def test_exact_zero_and_special_values() -> None:
    assert format_scientific(0) == "0"
    assert format_scientific(0.0) == "0"
    assert format_scientific(-0.0) == "0"
    assert format_scientific(float("nan")) == "NaN"
    assert format_scientific(float("inf")) == "∞"
    assert format_scientific(float("-inf")) == "−∞"
    assert format_scientific(None) == "N/A"


def test_extremely_small_and_large_values() -> None:
    assert format_scientific(0.0000000009) == "9 × 10⁻¹⁰"
    assert format_scientific(0.000000000000000003) == "3 × 10⁻¹⁸"
    assert format_scientific(2.63e-18) == "2.63 × 10⁻¹⁸"
    assert format_scientific(-4.13e-18) == "−4.13 × 10⁻¹⁸"
    assert format_scientific(9.433e-61) == "9.43 × 10⁻⁶¹"
    assert format_scientific(42998) == "4.3 × 10⁴"
    assert format_scientific(17046.08) == "1.7 × 10⁴"
    assert format_scientific(-10000) == "−1 × 10⁴"


def test_thresholds_and_ordinary_decimals() -> None:
    # Threshold 0.001 stays ordinary decimal
    assert format_scientific(0.001) == "0.001"
    # Just below 0.001 uses scientific notation
    assert "× 10⁻⁴" in format_scientific(0.000999)
    # Ordinary positive & negative decimals
    assert format_scientific(0.1962) == "0.196"
    assert format_scientific(-0.2262) == "−0.226"
    assert format_scientific(0.7202) == "0.72"
    # Exact 10,000 switches to scientific notation
    assert format_scientific(10000) == "1 × 10⁴"
    # Never uses letter 'x' for multiplication
    s = format_scientific(3.1e-47)
    assert "×" in s and "x" not in s


def test_p_value_underflow_and_precision_preservation() -> None:
    assert "underflow" in format_p_value(0.0)
    assert format_p_value(0.0, explain_underflow=False) == "0"
    assert format_p_value(3.376e-13) == "3.38 × 10⁻¹³"

    sample_rows = [
        {"test": "A", "raw_p": 2.63e-18, "fdr_q": 4.13e-18, "significant_0_05": True},
        {"test": "B", "raw_p": 0.1962, "fdr_q": 0.216, "significant_0_05": False},
    ]
    disp_df, raw_df = format_fdr_table_for_display(sample_rows)
    # Display copy formatted nicely
    assert disp_df.iloc[0]["Raw p-value"] == "2.63 × 10⁻¹⁸"
    assert disp_df.iloc[1]["Raw p-value"] == "0.196"
    # Raw numeric values completely preserved
    assert pd.api.types.is_float_dtype(raw_df["raw_p"])
    assert raw_df.iloc[0]["raw_p"] == 2.63e-18
    assert raw_df.iloc[1]["raw_p"] == 0.1962

    # Non-mutating DataFrame formatter
    orig = pd.DataFrame({"val": [0.7202, 0.0000009]})
    fmt = format_dataframe_for_display(orig, scientific_cols=["val"])
    assert pd.api.types.is_float_dtype(orig["val"])
    assert fmt.iloc[1]["val"] == "9 × 10⁻⁷"
    assert format_decimal(0.7618, 3) == "0.762"


def test_research_findings_structure_and_language() -> None:
    findings = build_research_findings(CONFIG)
    assert len(findings) == 10
    expected_prefixes = [f"Finding {i}: " for i in range(1, 11)]
    for f, prefix in zip(findings, expected_prefixes):
        assert f.title.startswith(prefix)
        assert f.what_we_found and f.what_it_means and f.why_it_matters
        md = render_finding_markdown(f)
        assert "- **What was found:**" in md
        assert "- **What the result means:**" in md
        assert "- **Why it matters:**" in md
        assert "plain-english" not in md.lower()
        assert "plain english" not in md.lower()
