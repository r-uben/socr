"""P0-2 numeric verifier regression guards.

Pins three verifier blind spots from the Triforce audit:
1. ``is_numeric_cell`` recognizes Unicode minus (U+2212), en-dash (U+2013),
   leading decimals (``.014``, ``-.8``), and parenthesized negatives (``(-0.14)``),
   while rejecting unbalanced parentheses.
2. ``second_reader.row_numbers`` preserves leading signs and parentheses on
   fractions so ``1/2`` vs ``-1/2`` never falsely agrees.
3. ``escalation_canary.judge_escalation`` tracks native-backed multiplicity on
   ``lost`` so dropping repeated native values is caught without falsely
   penalizing a candidate that fixes incumbent row duplication.
"""

from __future__ import annotations

import fitz
import pytest

from socr.core.table_grid import is_numeric_cell
from socr.tables.escalation_canary import judge_escalation
from socr.tables.second_reader import compare_readings, row_numbers


@pytest.mark.parametrize(
    "cell",
    [
        "−3.3",
        "−0.14",
        "–0.14",
        ".014",
        "-.8",
        "−.8",
        "(-0.14)",
        "(−0.14)",
        "(.014)",
        "(0.014)***",
        "[−3.3](https://example.com/n)",
    ],
)
def test_is_numeric_cell_accepts_unicode_minus_leading_decimal_and_paren_negatives(
    cell: str,
) -> None:
    assert is_numeric_cell(cell) is True, f"expected numeric cell: {cell!r}"


@pytest.mark.parametrize("cell", ["(0.14", "0.14)", "GDP (2020)", "1.23 (0.45)", "Economic"])
def test_is_numeric_cell_rejects_unbalanced_parens_and_non_numeric_cells(cell: str) -> None:
    assert is_numeric_cell(cell) is False, f"expected non-numeric cell: {cell!r}"


def test_second_reader_preserves_fraction_sign_and_parens() -> None:
    assert row_numbers("1/2") == ("1/2",)
    assert row_numbers("-1/2") == ("-1/2",)
    assert row_numbers("−½") == ("-1/2",)
    assert row_numbers(r"-\frac{1}{2}") == ("-1/2",)
    assert row_numbers("(-1/2)") == ("(-1/2)",)
    assert row_numbers("(1/2)") == ("(1/2)",)

    pos_md = "| Row | Val |\n| --- | --- |\n| A | 1/2 |\n| B | 3.4 |"
    neg_md = "| Row | Val |\n| --- | --- |\n| A | -1/2 |\n| B | 3.4 |"
    verdict = compare_readings(pos_md, neg_md)
    assert verdict.outcome != "agree", f"1/2 vs -1/2 must not agree: {verdict}"


def _three_zero_table_page(tmp_path) -> tuple[fitz.Document, fitz.Page]:
    path = tmp_path / "three_zeros.pdf"
    doc = fitz.open()
    page = doc.new_page()
    rows = [
        ("Row A", ("0.00", "1.25", "10.1")),
        ("Row B", ("0.00", "2.50", "20.2")),
        ("Row C", ("0.00", "3.75", "30.3")),
        ("Row D", ("4.10", "5.00", "40.4")),
    ]
    y = 200.0
    for label, values in rows:
        page.insert_text((60.0, y), label, fontsize=9)
        for x, value in zip((300.0, 360.0, 420.0), values):
            page.insert_text((x, y), value, fontsize=9)
        y += 18.0
    page.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    page.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    doc.save(path)
    doc.close()
    opened = fitz.open(path)
    return opened, opened[0]


def test_escalation_canary_catches_dropped_repeated_native_value(tmp_path) -> None:
    doc, page = _three_zero_table_page(tmp_path)
    try:
        incumbent = (
            "| Label | Col1 | Col2 | Col3 |\n"
            "| --- | --- | --- | --- |\n"
            "| Row A | 0.00 | 1.25 | 10.1 |\n"
            "| Row B | 0.00 | 2.50 | 20.2 |\n"
            "| Row C | 0.00 | 3.75 | 30.3 |\n"
            "| Row D | 4.10 | 5.00 | 40.4 |"
        )
        dropped_two_zeros = (
            "| Label | Col1 | Col2 | Col3 |\n"
            "| --- | --- | --- | --- |\n"
            "| Row A | 0.00 | 1.25 | 10.1 |\n"
            "| Row B | — | 2.50 | 20.2 |\n"
            "| Row C | — | 3.75 | 30.3 |\n"
            "| Row D | 4.10 | 5.00 | 40.4 |"
        )
        verdict = judge_escalation(page, incumbent, dropped_two_zeros)
        assert verdict.usable is True
        assert verdict.accepted is False
        assert "0.00" in verdict.lost
    finally:
        doc.close()


def test_escalation_canary_allows_fixing_incumbent_duplication(tmp_path) -> None:
    doc, page = _three_zero_table_page(tmp_path)
    try:
        # Incumbent hallucinated 5 copies of 0.00 when PDF only has 3.
        duplicated_incumbent = (
            "| Label | Col1 | Col2 | Col3 |\n"
            "| --- | --- | --- | --- |\n"
            "| Row A | 0.00 | 1.25 | 10.1 |\n"
            "| Row B | 0.00 | 2.50 | 20.2 |\n"
            "| Row C | 0.00 | 3.75 | 30.3 |\n"
            "| Row C | 0.00 | 3.75 | 30.3 |\n"
            "| Row C | 0.00 | 3.75 | 30.3 |\n"
            "| Row D | 4.10 | 5.00 | 40.4 |"
        )
        clean_candidate = (
            "| Label | Col1 | Col2 | Col3 |\n"
            "| --- | --- | --- | --- |\n"
            "| Row A | 0.00 | 1.25 | 10.1 |\n"
            "| Row B | 0.00 | 2.50 | 20.2 |\n"
            "| Row C | 0.00 | 3.75 | 30.3 |\n"
            "| Row D | 4.10 | 5.00 | 40.4 |"
        )
        verdict = judge_escalation(page, duplicated_incumbent, clean_candidate)
        assert verdict.usable is True
        assert verdict.accepted is True
        assert verdict.lost == ()
    finally:
        doc.close()
