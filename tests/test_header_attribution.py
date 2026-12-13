"""Tests for the GH-200 header-attribution check.

Hermetic: synthetic fitz pages (pattern of ``tests/test_header_repair.py``:
``fitz.open()`` + ``page.insert_text``); no ollama/GPU/provider.

The underlying geometry chain (``header_repair.native_header_row``) only
recognises a native row as a table-header band when it carries a range/bin
marker or connector word (``%``, ``+/-``, ``<``, ``>``, ``to``, ``or``,
``more``, ``less`` — see ``header_repair._is_table_header_row``), so these
fixtures use ``%``-marked lane labels rather than plain words, matching the
same construction ``test_header_repair.py`` already relies on.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from socr.tables.header_attribution import (
    AttributionOutcome,
    HeaderVerdict,
    compare_header_structure,
    compare_single_table_header_structure,
    header_attribution,
)
from socr.tables.reconcile import find_table_blocks
from socr.tables.second_reader import Agreement, compare_readings
from socr.tables.structure_check import table_header_verdicts

_LABEL_X = 40.0
_DATA_XS = [150.0, 205.0, 260.0]
_HDR_Y = 100.0
_DATA_Y = 140.0


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    sep = "| " + " | ".join(["---"] * len(header)) + " |"
    lines = ["| " + " | ".join(header) + " |", sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _make_three_lane_page(header_tokens: list[str] | None = None) -> fitz.Page:
    """Label + 3-lane table; header words (if given) carry a ``%`` marker."""
    doc = fitz.open()
    page = doc.new_page(width=700, height=400)
    if header_tokens is not None:
        for x, tok in zip(_DATA_XS, header_tokens):
            page.insert_text((x, _HDR_Y), tok, fontsize=9)
    page.insert_text((_LABEL_X, _DATA_Y), "Row1", fontsize=9)
    for x, val in zip(_DATA_XS, ["1", "2", "3"]):
        page.insert_text((x, _DATA_Y), val, fontsize=9)
    return page


def _first_grid(md: str):
    return find_table_blocks(md)[0].grid


class TestHeaderAttribution:
    def test_missing_header_band_is_hard(self):
        """Native header words present over every data lane; candidate's
        header row is all-blank for those lanes -> HARD."""
        page = _make_three_lane_page(["Low%", "Mid%", "High%"])
        words = page.get_text("words")
        # Label survives (an all-blank header row is dropped by the parser's
        # own separator-row blind spot -- structure_check.py's module
        # docstring), the 3 data-lane cells are blank.
        md = _md_table(["Currency", "", "", ""], [["Row1", "1", "2", "3"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is HeaderVerdict.HARD

    def test_spacer_column_without_native_header_is_not_hard(self):
        """One data lane has NO native word above it, and the candidate's
        header cell for that lane is empty too -> not HARD (Gemini's named
        falsifier, a negative control)."""
        doc = fitz.open()
        page = doc.new_page(width=700, height=400)
        # Only lanes 0 and 2 get native header words; lane 1 (Mid) is a
        # legitimate spacer column with no header owed.
        page.insert_text((_DATA_XS[0], _HDR_Y), "Low%", fontsize=9)
        page.insert_text((_DATA_XS[2], _HDR_Y), "High%", fontsize=9)
        page.insert_text((_LABEL_X, _DATA_Y), "Row1", fontsize=9)
        for x, val in zip(_DATA_XS, ["1", "2", "3"]):
            page.insert_text((x, _DATA_Y), val, fontsize=9)
        words = page.get_text("words")
        md = _md_table(["", "Low%", "", "High%"], [["Row1", "1", "2", "3"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is not HeaderVerdict.HARD

    def test_spanning_merged_header_is_not_hard(self):
        """A single merged non-empty header cell ('Results%') spans all
        lanes with no leaf header row; body numerals correct. Documented
        MISS (not a false pass): only one lane's native cell is non-empty,
        so HARD cannot fire -- pins the resolved falsifier."""
        page = _make_three_lane_page(["Results%"])  # one word, lands in lane 0 only
        # Overwrite header words: single spanning token near the row centre.
        doc = fitz.open()
        page = doc.new_page(width=700, height=400)
        page.insert_text((_DATA_XS[1], _HDR_Y), "Results%", fontsize=9)
        page.insert_text((_LABEL_X, _DATA_Y), "Row1", fontsize=9)
        for x, val in zip(_DATA_XS, ["1", "2", "3"]):
            page.insert_text((x, _DATA_Y), val, fontsize=9)
        words = page.get_text("words")
        md = _md_table(["", "", "", ""], [["Row1", "1", "2", "3"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is not HeaderVerdict.HARD

    def test_headerless_two_column_index_abstains(self):
        """No lane-aligned header band at all (book back-matter index shape:
        short label lines + a trailing run of page numbers, no header row).
        ``native_header_row`` returns None -> UNVERIFIABLE."""
        page = _make_three_lane_page(header_tokens=None)
        words = page.get_text("words")
        md = _md_table(["", "", "", ""], [["Row1", "1", "2", "3"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is HeaderVerdict.UNVERIFIABLE

    def test_misplaced_header_token_is_soft_not_hard(self):
        """Header tokens present in grid[0] but shifted one column against
        the geometry lanes -> SOFT, not HARD."""
        page = _make_three_lane_page(["Low%", "Mid%", "High%"])
        words = page.get_text("words")
        # All 3 native tokens are present in the emitted header row (so HARD
        # cannot fire), but rotated into the wrong columns vs the geometry
        # lanes.
        md = _md_table(["", "High%", "Low%", "Mid%"], [["Row1", "1", "2", "3"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is HeaderVerdict.SOFT

    def test_leading_decimal_table_abstains_and_is_counted(self):
        """Values typeset '.034' (no leading zero) throughout -> fewer than
        2 numeric lanes derived by ``_NUM_TOKEN_RE`` -> UNVERIFIABLE, and the
        abstain is visible via ``table_header_verdicts`` (not silently
        swallowed) -- makes the #206/#207 notation gap measurable."""
        doc = fitz.open()
        page = doc.new_page(width=700, height=400)
        page.insert_text((_DATA_XS[0], _HDR_Y), "Low%", fontsize=9)
        page.insert_text((_DATA_XS[1], _HDR_Y), "Mid%", fontsize=9)
        page.insert_text((_LABEL_X, _DATA_Y), "Row1", fontsize=9)
        for x, val in zip(_DATA_XS[:2], [".034", ".012"]):
            page.insert_text((x, _DATA_Y), val, fontsize=9)
        words = page.get_text("words")
        md = _md_table(["", "", ""], [["Row1", ".034", ".012"]])
        grid = _first_grid(md)
        assert header_attribution(grid, words) is HeaderVerdict.UNVERIFIABLE
        verdicts = table_header_verdicts(md, words)
        assert verdicts == [HeaderVerdict.UNVERIFIABLE]


# --- cross-reader structural comparison (pure strings, no providers) ----------
#
# ``compare_header_structure`` compares RAW table structure between two
# readings. Both sides here are whole page readings (prose + tables); the
# module ignores prose, never normalizes spanning years away, and never
# compares data values -- only header text per column and which data cells
# are blank.

_MD_22_REPEATED = """\
| Item | 2020 | 2020 | 2021 | 2021 |
| --- | --- | --- | --- | --- |
| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"""

_MD_31_REPEATED = """\
| Item | 2020 | 2020 | 2020 | 2021 |
| --- | --- | --- | --- | --- |
| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"""

_MD_22_BLANK = """\
| Item | 2020 |  | 2021 |  |
| --- | --- | --- | --- | --- |
| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"""

_MD_31_BLANK = """\
| Item | 2020 |  |  | 2021 |
| --- | --- | --- | --- | --- |
| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"""

_HTML_22 = """\
<table><thead><tr><th>Item</th><th colspan="2">2020</th><th colspan="2">2021</th></tr></thead>\
<tr><td>Row1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td></tr></table>"""

_HTML_31 = """\
<table><thead><tr><th>Item</th><th colspan="3">2020</th><th colspan="1">2021</th></tr></thead>\
<tr><td>Row1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td></tr></table>"""

_MD_SLIDE_A = """\
| Item | Q1 | Q2 | Q3 |
| --- | --- | --- | --- |
| Row1 | 1.0 |  | 3.0 |"""

_MD_SLIDE_B = """\
| Item | Q1 | Q2 | Q3 |
| --- | --- | --- | --- |
| Row1 | 1.0 | 3.0 |  |"""

_MD_TWO_TIER = """\
| Item | 2020 | 2021 |
| --- | --- | --- |
|  | Q1 | Q2 |
| Row1 | 1.0 | 2.0 |"""

_MD_DROPPED_TIER = """\
| Item | Q1 | Q2 |
| --- | --- | --- |
| Row1 | 1.0 | 2.0 |"""

_MD_FLAT_JOINED = """\
| Item | 2020 Q1 | 2021 Q2 |
| --- | --- | --- |
| Row1 | 1.0 | 2.0 |"""


class TestCrossReaderHeaderAttribution:
    def test_shifted_spanning_year_repeated_markdown_is_contradict(self):
        verdict = compare_header_structure(_MD_22_REPEATED, _MD_31_REPEATED)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "table 1" in verdict.reason

    def test_shifted_spanning_year_blank_padded_markdown_is_contradict(self):
        verdict = compare_header_structure(_MD_22_BLANK, _MD_31_BLANK)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "table 1" in verdict.reason

    def test_shifted_spanning_year_html_colspan_is_contradict(self):
        verdict = compare_header_structure(_HTML_22, _HTML_31)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "table 1" in verdict.reason

    def test_value_slid_across_blank_cell_is_contradict(self):
        verdict = compare_header_structure(_MD_SLIDE_A, _MD_SLIDE_B)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "alignment" in verdict.reason

    def test_dropped_super_header_tier_is_contradict(self):
        verdict = compare_header_structure(_MD_TWO_TIER, _MD_DROPPED_TIER)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "tier" in verdict.reason

    def test_flattened_partner_joined_tiers_is_unverifiable(self):
        verdict = compare_header_structure(_MD_TWO_TIER, _MD_FLAT_JOINED)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "flattened" in verdict.reason

    def test_cross_format_aligned_grid_agrees(self):
        verdict = compare_header_structure(_HTML_22, _MD_22_BLANK)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_cross_format_repeated_span_agrees(self):
        verdict = compare_header_structure(_HTML_22, _MD_22_REPEATED)
        assert verdict.outcome is AttributionOutcome.AGREE
        shifted = compare_header_structure(_HTML_22, _MD_31_REPEATED)
        assert shifted.outcome is AttributionOutcome.CONTRADICT

    def test_html_colspan_agrees_with_repeated_year_cells_and_rejects_shift(self):
        spanned = (
            '<table><tr><th>Series</th><th colspan="2">2000</th></tr>'
            "<tr><th></th><th>Q1</th><th>Q2</th></tr>"
            "<tr><td>Row1</td><td>1.6</td><td>-0.1</td></tr></table>"
        )
        repeated = (
            "<table><tr><th>Series</th><th>2000</th><th>2000</th></tr>"
            "<tr><th></th><th>Q1</th><th>Q2</th></tr>"
            "<tr><td>Row1</td><td>1.6</td><td>-0.1</td></tr></table>"
        )
        assert compare_header_structure(spanned, repeated).outcome is AttributionOutcome.AGREE

        shifted_a = (
            '<table><tr><th>Ind</th><th colspan="3">2006</th></tr>'
            "<tr><th></th><th>Q4</th><th>Q1</th><th>Q2</th></tr>"
            "<tr><td>R</td><td>3.4</td><td>-4.6</td><td>1.2</td></tr></table>"
        )
        shifted_b = (
            '<table><tr><th>Ind</th><th>2006</th><th colspan="2">2007</th></tr>'
            "<tr><th></th><th>Q4</th><th>Q1</th><th>Q2</th></tr>"
            "<tr><td>R</td><td>3.4</td><td>-4.6</td><td>1.2</td></tr></table>"
        )
        assert (
            compare_header_structure(shifted_a, shifted_b).outcome is AttributionOutcome.CONTRADICT
        )

    def test_cross_format_missing_headers_is_unverifiable(self):
        values_only = """\
| Row1 | 1.0 | 2.0 |
| --- | --- | --- |
| Row2 | 3.0 | 4.0 |"""
        verdict = compare_header_structure(_HTML_22, values_only)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "header tiers" in verdict.reason

    def test_aligned_markdown_positive_control_agrees(self):
        verdict = compare_header_structure(_MD_22_REPEATED, _MD_22_REPEATED)
        assert verdict.outcome is AttributionOutcome.AGREE
        assert verdict.tables_compared == 1

    def test_aligned_html_positive_control_agrees(self):
        verdict = compare_header_structure(_HTML_22, _HTML_22)
        assert verdict.outcome is AttributionOutcome.AGREE
        assert verdict.tables_compared == 1

    def test_whitespace_case_and_inline_noise_still_agrees(self):
        noisy = _MD_SLIDE_A.replace("Q1", "  q1  ").replace("Row1", "<b>Row1</b>")
        verdict = compare_header_structure(_MD_SLIDE_A, noisy)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_separator_style_still_agrees(self):
        styled = _MD_22_REPEATED.replace("| --- |", "| :---: |")
        verdict = compare_header_structure(_MD_22_REPEATED, styled)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_prose_outside_tables_is_ignored(self):
        dressed = "Intro prose.\n\n" + _MD_22_REPEATED + "\n\nClosing prose."
        verdict = compare_header_structure(_MD_22_REPEATED, dressed)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_data_values_may_differ_while_structure_agrees(self):
        other_values = _MD_22_REPEATED.replace("1.0", "9.9").replace("4.0", "8.8")
        verdict = compare_header_structure(_MD_22_REPEATED, other_values)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_column_count_mismatch_is_contradict(self):
        narrow = """\
| Item | 2020 | 2021 |
| --- | --- | --- |
| Row1 | 1.0 | 2.0 |"""
        wide = """\
| Item | 2020 | 2021 | 2022 |
| --- | --- | --- | --- |
| Row1 | 1.0 | 2.0 | 3.0 |"""
        verdict = compare_header_structure(wide, narrow)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "column count" in verdict.reason

    def test_header_label_difference_is_contradict(self):
        other_label = _MD_SLIDE_A.replace("Q2", "Q3")
        verdict = compare_header_structure(_MD_SLIDE_A, other_label)
        assert verdict.outcome is AttributionOutcome.CONTRADICT

    def test_data_row_count_mismatch_is_contradict(self):
        extra_row = _MD_22_REPEATED + "\n| Row2 | 5.0 | 6.0 | 7.0 | 8.0 |"
        verdict = compare_header_structure(_MD_22_REPEATED, extra_row)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "row count" in verdict.reason

    def test_table_count_mismatch_is_unverifiable(self):
        two_tables = _MD_22_REPEATED + "\n\n" + _MD_SLIDE_A
        verdict = compare_header_structure(_MD_22_REPEATED, two_tables)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "table count" in verdict.reason

    def test_multi_table_second_table_contradicts(self):
        left = _MD_22_REPEATED + "\n\n" + _MD_SLIDE_A
        right = _MD_22_REPEATED + "\n\n" + _MD_SLIDE_B
        verdict = compare_header_structure(left, right)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "table 2" in verdict.reason

    def test_multi_table_all_agree(self):
        both = _MD_22_REPEATED + "\n\n" + _MD_SLIDE_A
        verdict = compare_header_structure(both, both)
        assert verdict.outcome is AttributionOutcome.AGREE
        assert verdict.tables_compared == 2

    @pytest.mark.parametrize(
        ("a", "b"),
        [("", _MD_22_REPEATED), (_MD_22_REPEATED, ""), ("   \n  ", _HTML_22)],
    )
    def test_empty_reading_is_unverifiable(self, a: str, b: str):
        assert compare_header_structure(a, b).outcome is AttributionOutcome.UNVERIFIABLE

    def test_no_tables_is_unverifiable(self):
        verdict = compare_header_structure("hello world", "another prose page")
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE

    def test_unclosed_markup_is_unverifiable(self):
        truncated = "<table><tr><th>Item</th><th>2020</th>"
        assert (
            compare_header_structure(_HTML_22, truncated).outcome is AttributionOutcome.UNVERIFIABLE
        )
        fenced = "```\n" + _MD_22_REPEATED
        assert (
            compare_header_structure(_MD_22_REPEATED, fenced).outcome
            is AttributionOutcome.UNVERIFIABLE
        )

    def test_no_header_tiers_is_unverifiable(self):
        values_only = """\
| Row1 | 1.0 | 2.0 |
| --- | --- | --- |
| Row2 | 3.0 | 4.0 |"""
        verdict = compare_header_structure(values_only, values_only)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (_MD_22_REPEATED, _MD_31_REPEATED),
            (_MD_22_BLANK, _MD_31_BLANK),
            (_HTML_22, _HTML_31),
            (_MD_SLIDE_A, _MD_SLIDE_B),
            (_MD_TWO_TIER, _MD_DROPPED_TIER),
            (_MD_22_REPEATED, _MD_22_REPEATED),
            (_HTML_22, _MD_22_BLANK),
        ],
    )
    def test_verdict_is_symmetric(self, a: str, b: str):
        forward = compare_header_structure(a, b)
        backward = compare_header_structure(b, a)
        assert forward.outcome is backward.outcome

    def test_reason_and_to_dict(self):
        verdict = compare_header_structure(_MD_22_BLANK, _MD_31_BLANK)
        assert verdict.reason
        payload = verdict.to_dict()
        assert payload["outcome"] == AttributionOutcome.CONTRADICT.value
        assert payload["tables_compared"] == 1
        assert payload["normalisation"]
        agree = compare_header_structure(_MD_22_REPEATED, _MD_22_REPEATED)
        assert agree.to_dict()["outcome"] == "agree"

    def test_structural_catches_what_second_reader_misses(self):
        """Blank-padded shifts and slides keep every number yet break binding.

        Both pairs keep the same numbers in the same rows, so the numeric
        ``second_reader`` check AGREEs on each; the structural check must
        CONTRADICT on each.
        """
        assert compare_readings(_MD_22_BLANK, _MD_31_BLANK).outcome is Agreement.AGREE
        assert (
            compare_header_structure(_MD_22_BLANK, _MD_31_BLANK).outcome
            is AttributionOutcome.CONTRADICT
        )
        assert compare_readings(_MD_SLIDE_A, _MD_SLIDE_B).outcome is Agreement.AGREE
        assert (
            compare_header_structure(_MD_SLIDE_A, _MD_SLIDE_B).outcome
            is AttributionOutcome.CONTRADICT
        )


# --- calibration: cosmetic folding keeps column shifts contradictory ---------

_HTML_PI_A = r"""<table><tr><th>Item</th><th>$\pi^*=1.5$</th></tr>\
<tr><td>Row1</td><td>1.0</td></tr></table>"""
_HTML_PI_B = """<table><tr><th>Item</th><th>π*=1.5</th></tr>\
<tr><td>Row1</td><td>1.0</td></tr></table>"""

_HTML_SUP_A = r"""<table><tr><th>Item</th><th>July$^e$</th></tr>\
<tr><td>Row1</td><td>1.0</td></tr></table>"""
_HTML_SUP_B = """<table><tr><th>Item</th><th>July<sup>e</sup></th></tr>\
<tr><td>Row1</td><td>1.0</td></tr></table>"""

_MD_BANNER_A = """\
| Item | ---Projected--- | Q1 |
| --- | --- | --- |
| Row1 | 1.0 | 2.0 |"""

_MD_BANNER_B = """\
| Item | Projected | Q1 |
| --- | --- | --- |
| Row1 | 1.0 | 2.0 |"""

_MD_EMPHASIS_A = """\
| Item | **March FOMC** |
| --- | --- |
| Row1 | 1.0 |"""

_MD_EMPHASIS_B = """\
| Item | March FOMC |
| --- | --- |
| Row1 | 1.0 |"""

_MD_WRAP_A = """\
| Item | 03Q4/ 02Q4 |
| --- | --- |
| Row1 | 1.0 |"""

_MD_WRAP_B = """\
| Item | 03Q4/02Q4 |
| --- | --- |
| Row1 | 1.0 |"""

_MD_WRAP_HYPHEN_A = """\
| Item | twelve-quarter- ahead |
| --- | --- |
| Row1 | 1.0 |"""

_MD_WRAP_HYPHEN_B = """\
| Item | twelve-quarter-ahead |
| --- | --- |
| Row1 | 1.0 |"""

_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "column_attribution"


def _fixture_readings(name: str) -> tuple[str, str]:
    payload = json.loads((_FIXTURE_DIR / name).read_text())
    readings = payload["readings"]
    keys = sorted(readings)
    return readings[keys[0]]["text"], readings[keys[-1]]["text"]


class TestCosmeticHeaderFolding:
    def test_latex_greek_agrees_with_unicode(self):
        verdict = compare_header_structure(_HTML_PI_A, _HTML_PI_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_latex_superscript_agrees_with_html(self):
        verdict = compare_header_structure(_HTML_SUP_A, _HTML_SUP_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_markdown_emphasis_agrees(self):
        verdict = compare_header_structure(_MD_EMPHASIS_A, _MD_EMPHASIS_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_banner_dashes_agree(self):
        verdict = compare_header_structure(_MD_BANNER_A, _MD_BANNER_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_wrap_spaces_around_slash_agree(self):
        verdict = compare_header_structure(_MD_WRAP_A, _MD_WRAP_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_wrap_spaces_around_hyphen_agree(self):
        verdict = compare_header_structure(_MD_WRAP_HYPHEN_A, _MD_WRAP_HYPHEN_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    @pytest.mark.parametrize(
        ("table_a", "table_b"),
        [
            (
                "| Item | Equities |\n| --- | --- |\n| Row1 | 1.0 |",
                "| Item | Equities percent change |\n| --- | --- |\n| Row1 | 1.0 |",
            ),
            (
                "| Item | Consumer1 price index |\n| --- | --- |\n| Row1 | 1.0 |",
                "| Item | Consumer price index1 |\n| --- | --- |\n| Row1 | 1.0 |",
            ),
            (
                "| Item | Q1 |\n| --- | --- |\n| Row1 | 1.0 |",
                "| Item | Q2 |\n| --- | --- |\n| Row1 | 1.0 |",
            ),
            (
                "<table><tr><th>Item</th><th>20023</th></tr>"
                "<tr><td>Row1</td><td>1.0</td></tr></table>",
                "<table><tr><th>Item</th><th>20023 Dec.</th></tr>"
                "<tr><td>Row1</td><td>1.0</td></tr></table>",
            ),
        ],
    )
    def test_substantive_header_differences_still_contradict(self, table_a, table_b):
        verdict = compare_header_structure(table_a, table_b)
        assert verdict.outcome is AttributionOutcome.CONTRADICT


class TestSingleTableMatching:
    def test_chart_stripped_matched_pair_agrees(self):
        chart = "| Chart | X | Y |\n| --- | --- | --- |\n| A | 1.0 | 2.0 |"
        real = "| Item | 2020 | 2021 |\n| --- | --- | --- |\n| Row1 | 1.0 | 2.0 |"
        whole = compare_header_structure(chart + "\n\n" + real, real)
        assert whole.outcome is AttributionOutcome.UNVERIFIABLE
        assert "table count" in whole.reason
        matched = compare_single_table_header_structure(real, real)
        assert matched.outcome is AttributionOutcome.AGREE
        assert matched.tables_compared == 1

    def test_matched_pair_still_contradicts_on_shift(self):
        verdict = compare_single_table_header_structure(_MD_22_BLANK, _MD_31_BLANK)
        assert verdict.outcome is AttributionOutcome.CONTRADICT

    def test_multiple_tables_are_unverifiable_for_single_entry(self):
        two = _MD_22_REPEATED + "\n\n" + _MD_SLIDE_A
        verdict = compare_single_table_header_structure(two, _MD_22_REPEATED)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "one parseable table" in verdict.reason

    def test_single_table_cross_format_agrees(self):
        verdict = compare_single_table_header_structure(_HTML_22, _MD_22_BLANK)
        assert verdict.outcome is AttributionOutcome.AGREE


class TestRaggedRegression:
    def test_identical_ragged_grids_agree_without_crashing(self):
        ragged = (
            "| H | 2020 | 2021 |\n"
            "| --- | --- | --- |\n"
            "|  | Q1 | Q2 |\n"
            "|  | H1 | H2 |\n"
            "| R | 1.0 | 2.0 | 3.0 |"
        )
        verdict = compare_header_structure(ragged, ragged)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_ragged_header_text_at_wide_column_contradicts(self):
        short = "| H | 2020 | 2021 |\n| --- | --- | --- |\n|  | Q1 | Q2 |\n| R | 1.0 | 2.0 | 3.0 |"
        long = (
            "| H | 2020 | 2021 | 2022 |\n"
            "| --- | --- | --- | --- |\n"
            "|  | Q1 | Q2 | Q3 |\n"
            "| R | 1.0 | 2.0 | 3.0 |"
        )
        verdict = compare_header_structure(long, short)
        assert verdict.outcome is AttributionOutcome.CONTRADICT


_HTML_TWO_TIER = (
    '<table><tr><th>Item</th><th colspan="2">2020</th><th colspan="2">2021</th></tr>'
    "<tr><th></th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td></tr></table>"
)

_HTML_PROJECTED = (
    '<table><tr><th>Item</th><th colspan="2">(Projected)</th>'
    '<th colspan="2">(Annual rate)</th></tr>'
    "<tr><th></th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td></tr></table>"
)

_MD_FLAT_REPEATED_YEAR = (
    "| Item | 2020 Q1 | 2020 Q2 | 2021 Q3 | 2021 Q4 |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"
)

_MD_FLAT_REPEATED_PROJECTED = (
    "| Item | (Projected) Q1 | (Projected) Q2 | (Annual rate) Q3 | (Annual rate) Q4 |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| Row1 | 1.0 | 2.0 | 3.0 | 4.0 |"
)


class TestCrossFormatFlattened:
    def test_flattened_repeated_years_is_unverifiable(self):
        verdict = compare_header_structure(_HTML_TWO_TIER, _MD_FLAT_REPEATED_YEAR)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "flattened" in verdict.reason

    def test_flattened_repeated_projected_is_unverifiable(self):
        verdict = compare_header_structure(_HTML_PROJECTED, _MD_FLAT_REPEATED_PROJECTED)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "flattened" in verdict.reason

    def test_flattened_single_table_entry_is_unverifiable(self):
        verdict = compare_single_table_header_structure(_HTML_TWO_TIER, _MD_FLAT_REPEATED_YEAR)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE


class TestCorpusFixturesHold:
    def test_gh1500_swapped_headers_still_contradict(self):
        ref, defective = _fixture_readings("gh1500_qwen3vl_swapped_headers.json")
        whole = compare_header_structure(ref, defective)
        assert whole.outcome is AttributionOutcome.CONTRADICT
        assert "column count" in whole.reason
        single = compare_single_table_header_structure(ref, defective)
        assert single.outcome is AttributionOutcome.CONTRADICT

    def test_gh1501_shifted_spanning_years_still_contradict(self):
        ref, defective = _fixture_readings("gh1501_lighton_shifted_spanning_years.json")
        whole = compare_header_structure(ref, defective)
        assert whole.outcome is AttributionOutcome.CONTRADICT
        assert "column count" in whole.reason
        single = compare_single_table_header_structure(ref, defective)
        assert single.outcome is AttributionOutcome.CONTRADICT


# --- big-trio review fixes -----------------------------------------------------

_HTML_OVERSIZED = (
    "<table><tr><th>Item</th><th>&#9999999999;</th></tr><tr><td>Row1</td><td>1.0</td></tr></table>"
)

_HTML_INEQUALITY_A = (
    "<table><tr><th>Item</th><th>p < alpha and z > 0</th></tr>"
    "<tr><td>Row1</td><td>1.0</td></tr></table>"
)

_HTML_INEQUALITY_B = (
    "<table><tr><th>Item</th><th>p and z > 0</th></tr><tr><td>Row1</td><td>1.0</td></tr></table>"
)

_HTML_UNITS = (
    "<table><tr><th>Item</th><th>2020</th><th>2021</th></tr>"
    "<tr><th>Units</th><th>($)</th><th>($)</th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td></tr></table>"
)

_MD_UNITS = (
    "| Item | 2020 | 2021 |\n| --- | --- | --- |\n| Units | ($) | ($) |\n| Row1 | 1.0 | 2.0 |"
)

_HTML_SECTION = (
    "<table><tr><th>Item</th><th>2020</th></tr>"
    "<tr><td>Section</td><td></td></tr>"
    "<tr><td>Row1</td><td>1.0</td></tr></table>"
)

_MD_SECTION = "| Item | 2020 |\n| --- | --- |\n| Section |  |\n| Row1 | 1.0 |"

_MD_PLACEHOLDER_A = "| Item | Q1 | Q2 |\n| --- | --- | --- |\n| Row1 | 1.0 | — |"
_MD_PLACEHOLDER_B = "| Item | Q1 | Q2 |\n| --- | --- | --- |\n| Row1 | 1.0 |  |"

_MD_SPACER_WIDE = "| Item | 2020 | 2021 |  |\n| --- | --- | --- | --- |\n| Row1 | 1.0 | 2.0 |  |"

_MD_IMPLICIT_A = "| Item | 2020 | Q1 |\n| --- | --- | --- |\n| Row1 | 1.0 | 2.0 |"
_MD_IMPLICIT_B = "| Item |  | Q1 |\n| --- | --- | --- |\n| Row1 | 1.0 | 2.0 |"

_HTML_ESCAPED_PIPE = (
    "<table><tr><th>Item</th><th>Q1 | Q2</th></tr><tr><td>Row1</td><td>1.0</td></tr></table>"
)

_MD_ESCAPED_PIPE = "| Item | Q1 \\| Q2 |\n| --- | --- |\n| Row1 | 1.0 |"


class TestReviewBlockers:
    def test_oversized_decimal_entity_never_raises(self):
        verdict = compare_header_structure(_HTML_OVERSIZED, _HTML_OVERSIZED)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_inequality_header_is_preserved(self):
        same = compare_header_structure(_HTML_INEQUALITY_A, _HTML_INEQUALITY_A)
        assert same.outcome is AttributionOutcome.AGREE
        dropped = compare_header_structure(_HTML_INEQUALITY_A, _HTML_INEQUALITY_B)
        assert dropped.outcome is AttributionOutcome.CONTRADICT

    def test_unit_row_tiers_consistent(self):
        verdict = compare_header_structure(_HTML_UNITS, _MD_UNITS)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_textual_section_row_is_not_a_header_tier(self):
        verdict = compare_header_structure(_HTML_SECTION, _MD_SECTION)
        assert verdict.outcome is AttributionOutcome.AGREE

    @pytest.mark.parametrize("token", ["—", "-", "n.a."])
    def test_placeholder_versus_blank_is_unverifiable(self, token):
        filled = _MD_PLACEHOLDER_A.replace("—", token)
        verdict = compare_header_structure(filled, _MD_PLACEHOLDER_B)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "placeholder" in verdict.reason

    def test_trailing_empty_spacer_column_is_unverifiable(self):
        narrow = "| Item | 2020 | 2021 |\n| --- | --- | --- |\n| Row1 | 1.0 | 2.0 |"
        verdict = compare_header_structure(_MD_SPACER_WIDE, narrow)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "spacer" in verdict.reason

    def test_implicit_markdown_blank_header_is_unverifiable(self):
        verdict = compare_header_structure(_MD_IMPLICIT_A, _MD_IMPLICIT_B)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "implicit" in verdict.reason

    def test_escaped_pipe_matches_literal_pipe(self):
        verdict = compare_header_structure(_HTML_ESCAPED_PIPE, _MD_ESCAPED_PIPE)
        assert verdict.outcome is AttributionOutcome.AGREE


# --- issue #1526 normalization gaps ------------------------------------------

_VALID_HTML = "<table><tr><th>Item</th><th>2020</th></tr><tr><td>Row1</td><td>1.0</td></tr></table>"

_HTML_YEAR_DATA = (
    "<table><tr><th>Item</th><th>Q1</th><th>Q2</th></tr>"
    "<tr><td>Row1</td><td>2020</td><td>2021</td></tr></table>"
)

_HTML_DECIMAL_DATA = (
    "<table><tr><th>Item</th><th>Q1</th><th>Q2</th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td></tr></table>"
)

_MD_ITALIC_Q1_A = "| Item | _Q1_ |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_ITALIC_Q1_B = "| Item | Q1 |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_ITALIC_WORDS_A = "| Item | _March FOMC_ |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_ITALIC_WORDS_B = "| Item | March FOMC |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_SNAKE_A = "| Item | _consumer_price_index_ |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_SNAKE_B = "| Item | consumer_price_index |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_SNAKE_JOINED = "| Item | foobar |\n| --- | --- |\n| Row1 | 1.0 |"
_MD_SNAKE_SPLIT = "| Item | foo_bar |\n| --- | --- |\n| Row1 | 1.0 |"

_HTML_TD_SUBHEADER_A = (
    '<table><tr><th>Ind</th><th colspan="3">2006</th></tr>'
    "<tr><td></td><td>Q4</td><td>Q1</td><td>Q2</td></tr>"
    "<tr><td>R</td><td>3.4</td><td>-4.6</td><td>1.2</td></tr></table>"
)

_HTML_TD_SUBHEADER_B = (
    '<table><tr><th>Ind</th><th colspan="3">2006</th></tr>'
    "<tr><td></td><td>Q1</td><td>Q4</td><td>Q2</td></tr>"
    "<tr><td>R</td><td>3.4</td><td>-4.6</td><td>1.2</td></tr></table>"
)

_HTML_YEAR_LABEL_DATA = (
    "<table><tr><th>Item</th><th>Q1</th><th>Q2</th></tr>"
    "<tr><td>2006</td><td>3.4</td><td>2.1</td></tr></table>"
)


class TestIssue1526NormalizationGaps:
    @pytest.mark.parametrize("tag", ["page_number", "watermark"])
    def test_unclosed_furniture_is_unverifiable(self, tag):
        truncated = f"<{tag}>12" + _VALID_HTML
        verdict = compare_header_structure(_VALID_HTML, truncated)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "unclosed" in verdict.reason

    def test_stray_furniture_close_is_unverifiable(self):
        stray = "</page_number>" + _VALID_HTML
        verdict = compare_header_structure(_VALID_HTML, stray)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "unclosed" in verdict.reason

    @pytest.mark.parametrize("tag", ["page_number", "watermark"])
    def test_closed_furniture_still_agrees(self, tag):
        closed = f"<{tag}>12</{tag}>" + _VALID_HTML
        verdict = compare_header_structure(_VALID_HTML, closed)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_single_underscore_italic_agrees(self):
        verdict = compare_header_structure(_MD_ITALIC_Q1_A, _MD_ITALIC_Q1_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_multiword_italic_agrees(self):
        verdict = compare_header_structure(_MD_ITALIC_WORDS_A, _MD_ITALIC_WORDS_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_italic_around_snake_case_agrees(self):
        verdict = compare_header_structure(_MD_SNAKE_A, _MD_SNAKE_B)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_snake_case_still_distinguishes(self):
        verdict = compare_header_structure(_MD_SNAKE_SPLIT, _MD_SNAKE_JOINED)
        assert verdict.outcome is AttributionOutcome.CONTRADICT

    def test_year_valued_td_data_row_is_not_a_header_tier(self):
        verdict = compare_header_structure(_HTML_YEAR_DATA, _HTML_DECIMAL_DATA)
        assert verdict.outcome is AttributionOutcome.AGREE
        assert compare_header_structure(_HTML_YEAR_DATA, _HTML_YEAR_DATA).outcome is (
            AttributionOutcome.AGREE
        )

    def test_year_label_data_row_is_not_a_header_tier(self):
        verdict = compare_header_structure(_HTML_YEAR_LABEL_DATA, _HTML_DECIMAL_DATA)
        assert verdict.outcome is AttributionOutcome.AGREE

    def test_td_period_subheader_swap_is_contradict(self):
        verdict = compare_header_structure(_HTML_TD_SUBHEADER_A, _HTML_TD_SUBHEADER_B)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
        assert "tier 2" in verdict.reason
        same = compare_header_structure(_HTML_TD_SUBHEADER_A, _HTML_TD_SUBHEADER_A)
        assert same.outcome is AttributionOutcome.AGREE

    def test_unclosed_fence_after_prose_is_unverifiable(self):
        """A single code fence opening after prose (odd count, ``fences[0] != 0``)
        is an unclosed fence -> UNVERIFIABLE, never a compared truncated table."""
        fenced = "Intro prose.\n\n```\n" + _MD_22_REPEATED
        verdict = compare_header_structure(_MD_22_REPEATED, fenced)
        assert verdict.outcome is AttributionOutcome.UNVERIFIABLE
        assert "unclosed code fence" in verdict.reason
        backward = compare_header_structure(fenced, _MD_22_REPEATED)
        assert backward.outcome is AttributionOutcome.UNVERIFIABLE


_HTML_LEADING_TD = (
    "<table><tr><td></td><td>Q1</td><td>Q2</td></tr>"
    "<tr><th>Revenue</th><th></th><th></th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td></tr></table>"
)

_HTML_LEADING_TH = (
    "<table><tr><th></th><th>Q1</th><th>Q2</th></tr>"
    "<tr><th>Revenue</th><th></th><th></th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td></tr></table>"
)

_HTML_LEADING_TD_SHIFTED = (
    "<table><tr><td></td><td>Q2</td><td>Q1</td></tr>"
    "<tr><th>Revenue</th><th></th><th></th></tr>"
    "<tr><td>Row1</td><td>1.0</td><td>2.0</td></tr></table>"
)


class TestLeadingTdHeaderRow:
    def test_leading_td_row_agrees_with_th_baseline(self):
        """A leading ``<td>`` header row with a later all-``<th>`` section row is a
        header tier, not rejected by the ``<td>``-subheader gate (``#1536``)."""
        verdict = compare_header_structure(_HTML_LEADING_TH, _HTML_LEADING_TD)
        assert verdict.outcome is AttributionOutcome.AGREE
        backward = compare_header_structure(_HTML_LEADING_TD, _HTML_LEADING_TH)
        assert backward.outcome is AttributionOutcome.AGREE

    def test_leading_td_shift_still_contradicts(self):
        verdict = compare_header_structure(_HTML_LEADING_TH, _HTML_LEADING_TD_SHIFTED)
        assert verdict.outcome is AttributionOutcome.CONTRADICT
