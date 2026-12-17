"""Regression tests for multi-panel table validator fixes (p.12 & p.36)."""

from __future__ import annotations

from socr.tables.row_corroboration import is_column_index_row
from socr.tables.structure_check import (
    FINDING_DETACHED_LABEL,
    FINDING_RAGGED,
    check_grid,
    structural_gate_fires,
    table_truncated,
)


def test_is_column_index_row_accepts_repeated_quantile_runs_and_rejects_data() -> None:
    assert is_column_index_row(("1", "2", "3", "4", "5")) is True
    assert is_column_index_row(("1", "2", "3", "4", "5", "1", "2", "3", "4", "5")) is True
    assert is_column_index_row(("**1**", "**2**", "**3**", "**1**", "**2**", "**3**")) is True
    # Non-index / data rows stay False
    assert is_column_index_row(("1",)) is False
    assert is_column_index_row(("1", "1", "1", "1")) is False
    assert is_column_index_row(("1", "2", "3", "1", "2")) is False
    assert is_column_index_row(("1", "2", "4", "5")) is False
    assert is_column_index_row(("1.0", "2.0", "3.0")) is False


def test_table_truncated_ignores_repeated_quantile_headers_but_catches_dropped_rows() -> None:
    # Build synthetic native words: 4 repeated "Price Tercile 1 2 3 4 5 1 2 3 4 5"
    # sub-header bands + 15 numeric data rows (matching Greenwood p.12 Table III).
    words: list[tuple] = []
    y = 100.0
    for h in range(4):
        for col, tok in enumerate(
            ["Price", "Tercile", "1", "2", "3", "4", "5", "1", "2", "3", "4", "5"]
        ):
            x0 = 40.0 + col * 30.0
            words.append((x0, y, x0 + 20.0, y + 10.0, tok, 0, h, col))
        y += 14.0
    data_rows_md: list[str] = []
    for r in range(15):
        vals = [f"{r + 1}.{c}" for c in range(1, 11)]
        for col, tok in enumerate([f"Row{r + 1}", *vals]):
            x0 = 40.0 + col * 30.0
            words.append((x0, y, x0 + 20.0, y + 10.0, tok, 1, r, col))
        data_rows_md.append(f"| Row{r + 1} | " + " | ".join(vals) + " |")
        y += 14.0

    header = "| Price Tercile | 1 | 2 | 3 | 4 | 5 | 1 | 2 | 3 | 4 | 5 |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    full_md = "\n".join([header, sep, *data_rows_md])
    truncated_md = "\n".join([header, sep, *data_rows_md[:10]])

    assert table_truncated(full_md, words) is False
    assert table_truncated(truncated_md, words) is True


def test_check_grid_admits_multilevel_headers_but_keeps_severed_data_rows_failing() -> None:
    # Multi-level header (Greenwood p.36 Panel A shape): label-only horizon row
    # above pure-text sub-header and above repeated 1..5 quantile legend.
    good_grid = [
        ["Price Tercile", "1", "2", "3", "4", "5", "1", "2", "3", "4", "5"],
        ["One-Year Horizon", "", "", "", "", "", "", "", "", "", ""],
        ["", "Economic Decline Frequency", "", "", "", "", "Diff. from Median", "", "", "", ""],
        ["Debt Quintile", "", "", "", "", "", "", "", "", "", ""],
        ["", "1", "2", "3", "4", "5", "1", "2", "3", "4", "5"],
        ["1", "9.9", "4.9", "2.7", "10.6", "27.5", "8.7**", "3.7*", "1.6", "9.5*", "26.4**"],
        ["2", "1.2", "1.1", "1.1", "2.4", "4.5", "0.0", "-0.1", "0.0", "1.2", "3.3"],
    ]
    rep = check_grid(good_grid)
    assert rep.detached_label_rows == ()
    assert FINDING_DETACHED_LABEL not in rep.findings
    assert structural_gate_fires([rep]) is False

    # Severed numeric row MUST still fire FINDING_DETACHED_LABEL
    severed_num = [
        ["Variable", "Col1", "Col2"],
        ["R2", "", ""],
        ["", "0.45", "0.52"],
    ]
    rep_num = check_grid(severed_num)
    assert rep_num.detached_label_rows == (1,)
    assert FINDING_DETACHED_LABEL in rep_num.findings
    assert structural_gate_fires([rep_num]) is True

    # Severed categorical FE row MUST still fire FINDING_DETACHED_LABEL
    severed_cat = [
        ["Variable", "Col1", "Col2"],
        ["Country FE", "", ""],
        ["", "Yes", "No"],
    ]
    rep_cat = check_grid(severed_cat)
    assert rep_cat.detached_label_rows == (1,)
    assert FINDING_DETACHED_LABEL in rep_cat.findings
    assert structural_gate_fires([rep_cat]) is True

    # Ragged grid MUST still fire FINDING_RAGGED
    ragged_grid = [
        ["Variable", "Col1", "Col2"],
        ["Row1", "1.2"],
    ]
    rep_rag = check_grid(ragged_grid)
    assert FINDING_RAGGED in rep_rag.findings
    assert structural_gate_fires([rep_rag]) is True
