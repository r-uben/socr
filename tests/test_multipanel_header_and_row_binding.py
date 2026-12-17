"""Tests for 3-tier header_cut admission and multi-tier header row_binding guard."""

from __future__ import annotations

from socr.tables.header_attribution import HeaderVerdict
from socr.tables.header_cut import header_cut_verdict
from socr.tables.row_binding_check import RowVerdict, TableOutcome, check_row_binding


def _word(x0: float, y0: float, text: str, width: float = 20.0) -> tuple:
    return (x0, y0, x0 + width, y0 + 8.0, text, 0, 0, 0)


def test_header_cut_admits_four_tier_header_above_midrule():
    # Four-tier header between top rule (y=30) and midrule (y=82):
    #   Tier 1 (y=36): One-Year Horizon
    #   Tier 2 (y=48): Crisis Frequency | Diff from Median
    #   Tier 3 (y=60): Debt Quintile | Debt Quintile
    #   Tier 4 (y=72): 1 2 3 4 5 | 1 2 3 4 5
    # Data rows below y=82: y=92 and y=104
    xs = [80, 110, 140, 170, 200, 240, 270, 300, 330, 360]
    words = [
        _word(180, 36, "One-Year"),
        _word(230, 36, "Horizon"),
        _word(20, 48, "Price"),
        _word(45, 48, "Tercile"),
        _word(120, 48, "Crisis"),
        _word(150, 48, "Frequency"),
        _word(280, 48, "Diff."),
        _word(310, 48, "Median"),
        _word(120, 60, "Debt"),
        _word(150, 60, "Quintile"),
        _word(280, 60, "Debt"),
        _word(310, 60, "Quintile"),
        *[_word(x, 72, str((i % 5) + 1), 8.0) for i, x in enumerate(xs)],
        _word(20, 92, "1", 8.0),
        *[
            _word(x, 92, v, 16.0)
            for x, v in zip(
                xs, ["1.4", "2.4", "0.0", "3.5", "6.4", "-3.1", "-2.1", "-4.5", "-1.0", "1.9"]
            )
        ],
        _word(20, 104, "2", 8.0),
        *[
            _word(x, 104, v, 16.0)
            for x, v in zip(
                xs, ["2.4", "3.2", "4.5", "3.6", "11.9", "-2.2", "-1.4", "0.0", "-1.0", "7.4"]
            )
        ],
    ]
    rules = [(30.0, 15.0, 380.0), (82.0, 15.0, 380.0)]

    grid = [
        ["Price Tercile", "*Crisis Frequency*", "", "", "", "", "*Diff. Median*", "", "", "", ""],
        ["", "Debt Quintile", "", "", "", "", "Debt Quintile", "", "", "", ""],
        ["", "1", "2", "3", "4", "5", "1", "2", "3", "4", "5"],
        ["**One-Year Horizon**", "", "", "", "", "", "", "", "", "", ""],
        ["1", "1.4", "2.4", "0.0", "3.5", "6.4", "-3.1", "-2.1", "-4.5", "-1.0", "1.9"],
        ["2", "2.4", "3.2", "4.5", "3.6", "11.9", "-2.2", "-1.4", "0.0", "-1.0", "7.4"],
    ]
    assert header_cut_verdict(grid, words, rules) is HeaderVerdict.OK

    # Negative control: blank grid[0] (destroyed header) must still return HARD.
    destroyed = [["", "", "", "", "", "", "", "", "", "", ""], *grid[1:]]
    assert header_cut_verdict(destroyed, words, rules) is HeaderVerdict.HARD


def test_header_cut_admits_local_subheader_above_stacked_subpanel_anchor():
    # Sub-panel 1 has NO top rule (only midrule at y=62), so header_cut anchors
    # onto Sub-panel 2 (between rules y=110 and y=152) whose own header says
    # "Two-Year Horizon". That local sub-header sits at grid[4] right above the
    # anchor row grid[6], not in grid[0].
    xs = [80, 120, 160, 200]
    words = [
        _word(120, 40, "One-Year"),
        _word(160, 40, "Horizon"),
        *[_word(x, 52, str(i + 1), 8.0) for i, x in enumerate(xs)],
        _word(20, 72, "1", 8.0),
        *[_word(x, 72, v, 16.0) for x, v in zip(xs, ["1.4", "2.4", "0.0", "3.5"])],
        # Sub-panel 2 header band between y=110 and y=152
        _word(120, 120, "Two-Year"),
        _word(160, 120, "Horizon"),
        *[_word(x, 138, str(i + 1), 8.0) for i, x in enumerate(xs)],
        # Sub-panel 2 data rows below y=152
        _word(20, 164, "1", 8.0),
        *[_word(x, 164, v, 16.0) for x, v in zip(xs, ["4.2", "4.9", "4.1", "7.1"])],
        _word(20, 178, "2", 8.0),
        *[_word(x, 178, v, 16.0) for x, v in zip(xs, ["3.5", "5.3", "8.0", "9.5"])],
    ]
    rules = [(62.0, 15.0, 240.0), (110.0, 15.0, 240.0), (152.0, 15.0, 240.0)]
    grid = [
        ["Price Tercile", "One-Year Horizon", "", "", ""],
        ["", "1", "2", "3", "4"],
        ["1", "1.4", "2.4", "0.0", "3.5"],
        ["**Two-Year Horizon**", "", "", "", ""],
        ["", "1", "2", "3", "4"],
        ["1", "4.2", "4.9", "4.1", "7.1"],
        ["2", "3.5", "5.3", "8.0", "9.5"],
    ]
    assert header_cut_verdict(grid, words, rules) is HeaderVerdict.OK

    # Negative control: if Two-Year Horizon is genuinely missing, must return HARD.
    missing = [row for row in grid if "Two-Year" not in row[0]]
    assert header_cut_verdict(missing, words, rules) is HeaderVerdict.HARD


def test_row_binding_does_not_convict_multitier_header_above_column_index_line():
    xs = [100, 130, 160, 190, 220, 260, 290, 320, 350, 380]
    words = [
        # Line 0: pure-text sub-header
        _word(140, 40, "Debt"),
        _word(170, 40, "Quintile"),
        _word(300, 40, "Debt"),
        _word(330, 40, "Quintile"),
        # Line 1: wrapped "Price Tercile" label sitting on the 1..5 column-index line
        _word(20, 52, "Price"),
        _word(50, 52, "Tercile"),
        *[_word(x, 52, str((i % 5) + 1), 8.0) for i, x in enumerate(xs)],
        # Line 2: actual numeric data row
        _word(20, 66, "1", 8.0),
        *[
            _word(x, 66, v, 16.0)
            for x, v in zip(
                xs, ["2.6", "4.8", "4.8", "6.6", "19.6", "-0.7", "1.5", "1.4", "3.2", "16.2"]
            )
        ],
    ]
    md = (
        "| | **One-Year Horizon** | | | | | | | | | |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        "| **Price Tercile** | **Debt Quintile** | | | | | **Debt Quintile** | | | | |\n"
        "| | **1** | **2** | **3** | **4** | **5** | **1** | **2** | **3** | **4** | **5** |\n"
        "| **1** | 2.6 | 4.8 | 4.8 | 6.6 | 19.6 | -0.7 | 1.5 | 1.4 | 3.2 | 16.2 |\n"
    )
    res = check_row_binding(words, (0.0, 0.0, 420.0, 100.0), md)
    assert res.outcome is not TableOutcome.CONTRADICTED
    assert not any(r.verdict is RowVerdict.DISPLACED for r in res.rows)


def test_row_binding_still_convicts_displaced_numeric_data_row():
    words = [
        _word(20, 40, "Alpha"),
        _word(120, 40, "10.1"),
        _word(160, 40, "20.2"),
        _word(20, 54, "Beta"),
        _word(120, 54, "30.3"),
        _word(160, 54, "40.4"),
    ]
    md = (
        "| Series | (1) | (2) |\n"
        "| :--- | :--- | :--- |\n"
        "| Beta | 10.1 | 20.2 |\n"
        "| Alpha | 30.3 | 40.4 |\n"
    )
    res = check_row_binding(words, (0.0, 0.0, 220.0, 80.0), md)
    assert res.outcome is TableOutcome.CONTRADICTED
    assert any(r.verdict is RowVerdict.DISPLACED for r in res.rows)
