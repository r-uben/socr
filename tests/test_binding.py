"""Tests for the pure binding oracle (``socr.tables.binding``).

Hermetic: synthetic ``page.get_text("words")``-shaped tuples and literal
markdown strings only. No PDFs, no corpus, no provider.

The module does not exist on ``origin/main`` at all, so every test here would
fail with an ``ImportError`` there — that is not what makes these tests
meaningful. Each test also carries a comment stating the BEHAVIOURAL claim it
pins, so the non-vacuity case is that a body-swapped or logic-stripped
version of this same module (imports intact) fails the assertion, not merely
that the module is absent.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from socr.tables.binding import (
    BindingResult,
    _candidate_data_column_indices,
    _project_candidate_data_columns,
    bind,
    parse_grid,
)


def w(x0: float, y0: float, x1: float, y1: float, text: str) -> tuple:
    """One ``page.get_text("words")`` tuple: (x0, y0, x1, y1, text, block, line, word)."""
    return (x0, y0, x1, y1, text, 0, 0, 0)


def span(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    text: str,
    *,
    font: str = "Helvetica",
    size: float = 10.0,
    bold: bool = False,
) -> dict:
    """One ``page.get_text("dict")`` span dict, GH-624b font-evidence shape."""
    return {
        "bbox": (x0, y0, x1, y1),
        "text": text,
        "font": font + ("-Bold" if bold else ""),
        "size": size,
        "flags": (2**4) if bold else 0,
    }


def nums(markdown: str) -> list[str]:
    """All bare numeric-looking tokens in a markdown table, cell order irrelevant."""
    out = []
    for line in markdown.splitlines():
        if "|" not in line:
            continue
        for cell in line.strip().strip("|").split("|"):
            cell = cell.strip()
            if cell and cell.replace(".", "", 1).replace("-", "", 1).isdigit():
                out.append(cell)
    return out


def _assert_bidirectional_coverage(result, native_total: int, candidate_total: int) -> None:
    """I1 BIDIRECTIONALITY: every native data cell must be accounted for as
    matched, contradicted, native_unbound, or ambiguous -- and likewise
    every candidate data cell as matched, contradicted, model_unbound, or
    ambiguous. A cell that is neither bound NOR reported unbound (NOR
    ambiguous) has been dropped invisibly -- the exact defect shape
    BLOCKING 1 (round 1), HIGH 1, and HIGH 2 each independently turned out
    to be.

    Applies even to tables where `column_binding_unverifiable` is True (the
    lane/column-mismatch path HIGH 1's fix salvages): a lane/column the DP
    salvage maps to a counterpart is not claimed as a binding (never
    matched/contradicted -- the table stays column_binding_unverifiable
    regardless), but it is not left unreported either. It is counted as
    ambiguous, same as any other "known geometry, not confidently
    convictable either way" cell -- an earlier version of this helper
    excluded that branch from the invariant entirely, which was itself an
    unreported third state (bound, reported-unbound, or silently mapped)
    hiding behind the very branch I1 was written to fix."""
    matched = len(result.matched_cells)
    contradicted = len(result.contradicted_cells)
    native_seen = matched + contradicted + len(result.native_unbound) + result.ambiguous_count
    candidate_seen = matched + contradicted + len(result.model_unbound) + result.ambiguous_count
    assert native_seen == native_total, (
        f"native side: accounted for {native_seen}, expected {native_total} "
        f"(matched={matched} contradicted={contradicted} "
        f"native_unbound={len(result.native_unbound)} ambiguous={result.ambiguous_count})"
    )
    assert candidate_seen == candidate_total, (
        f"candidate side: accounted for {candidate_seen}, expected {candidate_total} "
        f"(matched={matched} contradicted={contradicted} "
        f"model_unbound={len(result.model_unbound)} ambiguous={result.ambiguous_count})"
    )


# ---------------------------------------------------------------------------
# 1. THE MULTISET-KILLER
# ---------------------------------------------------------------------------


def test_multiset_killer_separates_flattened_from_correct():
    """A multiset-based implementation cannot pass this test by construction:
    ``correct`` and ``flattened`` share an identical numeric multiset (proven
    first), yet the binder must agree with one and contradict the other,
    because the flattening swaps which COLUMN each Coef-row value sits in."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(50, 130, 90, 140, "SE"),
        w(150, 130, 180, 140, "0.05"),
        w(250, 130, 280, 140, "0.06"),
    ]
    correct = """
|      | OLS  | IV   |
|------|------|------|
| Coef | 1.10 | 1.11 |
| SE   | 0.05 | 0.06 |
"""
    flattened = """
|      | OLS  | IV   |
|------|------|------|
| Coef | 1.11 | 1.10 |
| SE   | 0.05 | 0.06 |
"""
    assert Counter(nums(correct)) == Counter(nums(flattened)), (
        "fixture is not honest: correct/flattened must share a multiset"
    )

    result_correct = bind(words, correct)
    result_flattened = bind(words, flattened)

    assert result_correct.structural_agreement is True
    assert result_correct.contradicted_cells == []

    assert result_flattened.structural_agreement is False
    assert len(result_flattened.contradicted_cells) == 2
    tokens = {(c.native_token, c.model_token) for c in result_flattened.contradicted_cells}
    assert tokens == {("1.10", "1.11"), ("1.11", "1.10")}


# ---------------------------------------------------------------------------
# 2. Empty cell is a slot, not an absence
# ---------------------------------------------------------------------------


def test_empty_cell_is_a_first_class_matched_slot():
    """An empty native lane bound to an empty candidate cell must be recorded
    as a matched (empty) slot, not silently dropped from the result the way
    ``LabeledRow.values`` would compact it away."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(50, 130, 90, 140, "Div"),
        w(150, 130, 180, 140, "0.02"),
        # no word at all in the IV lane for the Div row: a genuine empty cell
    ]
    md = """
|      | OLS  | IV   |
|------|------|------|
| Coef | 1.10 | 1.11 |
| Div  | 0.02 |      |
"""
    result = bind(words, md)
    assert result.structural_agreement is True
    empty_matches = [m for m in result.matched_cells if m.row_path[-1] == "Div" and m.value is None]
    assert len(empty_matches) == 1
    assert result.native_unbound == []
    assert result.model_unbound == []


# ---------------------------------------------------------------------------
# 3. Dropped digit surfaces as native-unbound
# ---------------------------------------------------------------------------


def test_dropped_digit_is_native_unbound():
    """A native number with no corresponding candidate value is C4's
    dropped-digit signal: it must land in ``native_unbound``, never silently
    treated as a match and never as an ordinary value contradiction."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(50, 130, 90, 140, "SE"),
        w(150, 130, 180, 140, "0.05"),
        w(250, 130, 280, 140, "0.03"),  # present natively...
    ]
    md = """
|      | OLS  | IV   |
|------|------|------|
| Coef | 1.10 | 1.11 |
| SE   | 0.05 |      |
"""
    # ...but dropped from the candidate's IV column for the SE row.
    result = bind(words, md)
    assert result.structural_agreement is False
    assert len(result.native_unbound) == 1
    dropped = result.native_unbound[0]
    assert dropped.token == "0.03"
    assert dropped.row_path[-1] == "SE"


# ---------------------------------------------------------------------------
# 4. Ambiguous geometry yields zero convictions
# ---------------------------------------------------------------------------


def test_ambiguous_lanes_never_convict():
    """Two numeric x-positions 10pt apart cluster as distinct lanes (> the
    6pt cluster tolerance) but are NOT well-separated (< the 18pt
    well-separated gap) — exactly the geometry C3 says must defer, not
    convict, even though the candidate's second value is wrong."""
    words = [
        w(50, 100, 90, 110, "X"),
        w(150, 100, 180, 110, "1.23"),
        w(160, 100, 190, 110, "4.56"),
    ]
    md = """
|   | A    | B    |
|---|------|------|
| X | 1.23 | 9.99 |
"""
    result = bind(words, md)
    assert result.contradicted_cells == []
    assert result.native_unbound == []
    assert result.model_unbound == []
    assert result.matched_cells == []
    assert result.ambiguous_count >= 1


# ---------------------------------------------------------------------------
# 5. Two "Total" rows on one page do not cross-bind
# ---------------------------------------------------------------------------


def test_two_total_rows_do_not_cross_bind():
    """Panel A's Total and Panel B's Total share a leaf label. Row paths
    prefixed by their panel keep them distinct, and a contradiction in one
    must report ITS OWN native value, never the other panel's."""
    words = [
        w(150, 70, 180, 80, "OLS"),
        w(250, 70, 280, 80, "IV"),
        w(50, 100, 100, 110, "Panel"),
        w(105, 100, 115, 110, "A"),
        w(50, 130, 90, 140, "Total"),
        w(150, 130, 180, 140, "10.0"),
        w(250, 130, 280, 140, "20.0"),
        w(50, 160, 100, 170, "Panel"),
        w(105, 160, 115, 170, "B"),
        w(50, 190, 90, 200, "Total"),
        w(150, 190, 180, 200, "30.0"),
        w(250, 190, 280, 200, "40.0"),
    ]
    md = """
|         | OLS  | IV   |
|---------|------|------|
| Panel A |      |      |
| Total   | 10.0 | 99.9 |
| Panel B |      |      |
| Total   | 30.0 | 40.0 |
"""
    result = bind(words, md)
    assert len(result.contradicted_cells) == 1
    bad = result.contradicted_cells[0]
    assert bad.row_path == ("Panel A", "Total")
    assert bad.native_token == "20.0"
    assert bad.model_token == "99.9"
    # Panel B's Total is untouched by Panel A's contradiction.
    panel_b_matches = [m for m in result.matched_cells if m.row_path[0] == "Panel B"]
    assert len(panel_b_matches) == 2
    assert not any(m.row_path[0] == "Panel B" for c in result.contradicted_cells for m in [c])


# ---------------------------------------------------------------------------
# 6. Spanning header paths expand with provenance
# ---------------------------------------------------------------------------


def test_spanning_header_expands_to_both_lanes_with_provenance():
    """A native header word whose bbox covers both lane intervals, confirmed
    by the candidate's matching (blank-followed) header cell, must appear in
    BOTH lanes' column paths with ``spans_lanes == 2`` recorded."""
    words = [
        # "Model" spans both lanes: x0=130..270 covers both 150 and 250 centres.
        w(130, 60, 270, 70, "Model"),
        w(140, 80, 170, 90, "OLS"),
        w(240, 80, 270, 90, "IV"),
        w(50, 110, 90, 120, "Coef"),
        w(150, 110, 180, 120, "1.10"),
        w(250, 110, 280, 120, "1.11"),
    ]
    md = """
|      | Model |      |
|      | OLS   | IV   |
|------|-------|------|
| Coef | 1.10  | 1.11 |
"""
    result = bind(words, md)
    paths = {chp.lane: chp for chp in result.column_header_paths}
    assert paths[0].path == ("Model", "OLS")
    assert paths[1].path == ("Model", "IV")
    assert paths[0].spans_lanes == 2
    assert paths[1].spans_lanes == 2
    assert paths[0].unverifiable is False
    assert paths[1].unverifiable is False


# ---------------------------------------------------------------------------
# A1 — strict grid parser: pipe-bearing prose is not a phantom table
# ---------------------------------------------------------------------------


def test_strict_parser_rejects_pipe_bearing_prose_without_a_real_separator():
    prose = """
Revenue growth | margin expansion | headcount reduction all contributed to
the quarter's result | which beat consensus | by a wide margin.
"""
    assert parse_grid(prose) is None


def test_strict_parser_accepts_a_real_table():
    md = """
| a | b |
|---|---|
| 1 | 2 |
"""
    grid = parse_grid(md)
    assert grid is not None
    assert grid.rows == (("1", "2"),)


def test_unparseable_or_empty_binding_fails_closed():
    """No evidence is not structural agreement. A malformed candidate must
    fail closed, and the public result's empty/default state must not be a
    pass if a future early-return path constructs one directly."""
    malformed = bind([], "not a markdown table")

    assert malformed.structural_agreement is False
    assert BindingResult().structural_agreement is False


# ---------------------------------------------------------------------------
# GH-273: numeric row anchors must verify the candidate row-label stub
# ---------------------------------------------------------------------------


def test_numeric_row_anchors_reject_shifted_row_labels():
    """GH-273: correct and shifted grids contain the exact same six numbers.
    Numeric row anchoring therefore maps each candidate row to the right native
    band in both cases; the candidate stub must then be checked against that
    anchored native row rather than being trusted or used as the anchor itself.
    """
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        # The coefficient row is genuinely unlabelled.
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(50, 130, 100, 140, "Large T"),
        w(150, 130, 180, 140, "0.05"),
        w(250, 130, 280, 140, "0.06"),
        w(50, 160, 100, 170, "Small T"),
        w(150, 160, 180, 170, "0.07"),
        w(250, 160, 280, 170, "0.08"),
    ]
    correct = """
|         | OLS  | IV   |
|---------|------|------|
|         | 1.10 | 1.11 |
| Large T | 0.05 | 0.06 |
| Small T | 0.07 | 0.08 |
"""
    shifted = """
|         | OLS  | IV   |
|---------|------|------|
| Large T | 1.10 | 1.11 |
|         | 0.05 | 0.06 |
| Small T | 0.07 | 0.08 |
"""
    assert Counter(nums(correct)) == Counter(nums(shifted))

    correct_result = bind(words, correct)
    shifted_result = bind(words, shifted)

    assert correct_result.structural_agreement is True
    assert correct_result.row_label_contradictions == []
    assert len(correct_result.matched_cells) == 6

    assert shifted_result.structural_agreement is False
    assert len(shifted_result.matched_cells) == 6
    assert [(m.row_path, m.candidate_label) for m in shifted_result.row_label_contradictions] == [
        (("",), "Large T"),
        (("Large T",), ""),
    ]


def test_symbolic_row_labels_fail_closed_as_unverifiable():
    """The shared prose-label normalizer cannot prove mathematical notation
    equivalent (native ``β`` versus model ``$\\beta$``). Do not falsely report
    a contradiction, but do not let an unchecked label pass either."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 90, 110, "β"),
        w(150, 100, 180, 110, "10.0"),
    ]
    candidate = r"""
|         | OLS  |
|---------|------|
| $\beta$ | 10.0 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.row_label_unverifiable is True
    assert result.structural_agreement is False


def test_gh585_sibling_latex_greek_and_word_command_labels_are_not_contradictions():
    """GH-585: a Greek-letter command (``\\Delta``) and a plain alphabetic
    word command (``\\log``) are sibling presentation classes to the GH-582
    ``\\text{}``/``^`` wrap — the ladder-corpus doc05 held pair. On ``main``
    (GH-582 fix only) this label is convicted as a shifted/invented label
    because ``\\Delta`` survives the shared normalizer as the spelled-out
    ASCII word ``delta``, which the native ``∆`` side never carries."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "∆log Comm. price (3m)"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                                          | OLS  |
|------------------------------------------|------|
| $\Delta \log \text{ Comm. price (3m)}$   | 0.95 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is True


def test_gh585_unsupported_word_command_does_not_falsely_agree_through_bind():
    """GH-585 review round 3: retaining the backslash at the
    ``strip_math_presentation`` helper is not, by itself, evidence that
    ``\\logx`` stays distinct through the actual binder compare --
    ``normalize_label`` strips any leftover backslash from every label
    unconditionally, so a naive fix could still let ``\\logx`` silently
    agree with the bare word ``logx`` (or, worse, with the real operator
    ``\\log`` on the shorter label). Neither must agree: the native row is
    a genuine contradiction in both cases."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "logx y"),
        w(150, 100, 180, 110, "0.95"),
    ]
    against_bare_word = r"""
|            | OLS  |
|------------|------|
| $\logx y$  | 0.95 |
"""
    against_real_operator = r"""
|           | OLS  |
|-----------|------|
| $\log y$  | 0.95 |
"""

    for candidate in (against_bare_word, against_real_operator):
        result = bind(words, candidate)
        assert len(result.row_label_contradictions) == 1
        assert result.row_label_unverifiable is False
        assert result.structural_agreement is False


def test_gh585_sentinel_string_from_an_earlier_round_does_not_falsely_agree_through_bind():
    """GH-585 review round 4: rounds 2/3 represented a Greek letter as an
    ordinary STRING folded into ``normalize_label``'s flat key
    (``"greekalpha"``), so a label that happens to spell that sentinel
    text out in prose would falsely agree with the real Greek letter.
    ``label_key``'s structured tuple can never collide with prose this
    way; the native row is a genuine contradiction against the typed
    sentinel word."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "α Coefficient"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                          | OLS  |
|--------------------------|------|
| greekalpha Coefficient   | 0.95 |
"""

    result = bind(words, candidate)

    assert len(result.row_label_contradictions) == 1
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is False


def test_gh585_variant_unicode_glyph_agrees_with_its_variant_command_through_bind():
    """GH-585 review round 4: a native PDF's text layer can emit the
    variant-glyph codepoint directly (``ϑ`` U+03D1) instead of the base
    letter; it must agree with its ``\\vartheta`` command counterpart
    through the full binder path, not be convicted as a shifted label."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "ϑ Coefficient"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                              | OLS  |
|------------------------------|------|
| $\vartheta$ Coefficient      | 0.95 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is True


def test_gh585_internal_chunk_before_a_greek_token_keeps_its_trailing_digit():
    """GH-585 review round 5: ``label_key`` normalizes each internal literal
    chunk without the whole-label trailing-footnote-suffix rule, so a real
    digit that is part of an internal word (``Model1`` before the Greek
    token, not the label's own end) survives and ``Model1 α``/``Model2 α``
    stay distinct rows -- the suffix rule applying INSIDE the label was a
    false agreement, not a footnote."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "Model1 α"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                    | OLS  |
|--------------------|------|
| Model2 $\alpha$    | 0.95 |
"""

    result = bind(words, candidate)

    assert len(result.row_label_contradictions) == 1
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is False


def test_gh585_trailing_footnote_digit_on_the_labels_own_end_still_folds():
    """GH-585 review round 5: the suffix rule must still apply to the FINAL
    chunk -- the one that reaches the label's true end -- so a genuine
    trailing footnote digit is unaffected by the round-5 fix."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "Coefficient1"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|              | OLS  |
|--------------|------|
| Coefficient  | 0.95 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is True


def test_gh585_internal_chunk_before_a_greek_token_keeps_its_footnote_marker_digit():
    """GH-585 review round 6: round 5 fixed the bare-digit suffix rule but
    ``normalize_label_chunk`` still ran the end-anchored footnote-MARKER
    regex (``<sup>1</sup>``, ``$^1$``, unicode superscripts) on internal
    chunks, so ``Model<sup>1</sup> α``/``Model<sup>2</sup> α`` still
    collapsed to the same key. Both end-of-label footnote rules must stay
    out of internal chunks, not just the suffix rule."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "Model<sup>1</sup> α"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                              | OLS  |
|------------------------------|------|
| Model<sup>2</sup> $\alpha$   | 0.95 |
"""

    result = bind(words, candidate)

    assert len(result.row_label_contradictions) == 1
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is False


def test_gh585_trailing_footnote_marker_on_the_labels_own_end_still_folds():
    """GH-585 review round 6: a genuine footnote MARKER (not a bare digit)
    on the label's own end -- the final chunk -- must still fold away
    exactly as ``normalize_label`` always did."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "Coefficient<sup>1</sup>"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|              | OLS  |
|--------------|------|
| Coefficient  | 0.95 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.row_label_unverifiable is False
    assert result.structural_agreement is True


# GH-582: inline-math wrapping is presentation, not a value/label change
# ---------------------------------------------------------------------------


def test_inline_math_wrapped_numeric_cells_bind_identically_to_plain():
    """GH-582: wrapping every numeric cell in ``$...$`` must not change a
    single matched/contradicted cell. Same native geometry, same candidate
    values, differing only in whether each cell carries inline-math
    delimiters -- the two ``BindingResult``s must be identical on the
    fields that record what was compared, and the wrapped run must convict
    zero cells."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 100, 110, "Large T"),
        w(150, 100, 180, 110, "0.05"),
        w(50, 130, 100, 140, "Small T"),
        w(150, 130, 180, 140, "0.07"),
    ]
    plain = """
|         | OLS  |
|---------|------|
| Large T | 0.05 |
| Small T | 0.07 |
"""
    wrapped = """
|         | OLS  |
|---------|------|
| Large T | $0.05$ |
| Small T | $0.07$ |
"""

    plain_result = bind(words, plain)
    wrapped_result = bind(words, wrapped)

    assert wrapped_result.contradicted_cells == []
    assert [(m.row_path, m.value) for m in plain_result.matched_cells] == [
        (m.row_path, m.value) for m in wrapped_result.matched_cells
    ]
    assert plain_result.contradicted_cells == wrapped_result.contradicted_cells
    assert plain_result.row_label_contradictions == wrapped_result.row_label_contradictions
    assert plain_result.structural_agreement == wrapped_result.structural_agreement is True


def test_inline_math_wrapped_numeric_cell_is_bound_then_compared_not_convicted():
    """GH-582: the previous fixture wraps every numeric cell, so with the
    three source edits reverted, ``_candidate_row_multiset`` sees no
    numeric candidate row at all and row anchoring fails before the cell
    walk ever runs -- it does not exercise the reported defect
    (``binding.py`` ~1572: an already-BOUND ``$-0.06$`` cell convicted as
    "not a numeric token at all"). Here the OLS lane is plain, so the row
    binds through it on both the reverted and the fixed source; only the
    IV lane is wrapped, so the cell walk reaches the actual comparison.
    Reverting the three source edits reproduces the issue's exact
    contradiction pair (``−0.06``, ``$-0.06$``); the fix clears it."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 100, 110, "Large T"),
        w(150, 100, 180, 110, "0.05"),
        w(250, 100, 280, 110, "−0.06"),
    ]
    candidate = """
|         | OLS  | IV      |
|---------|------|---------|
| Large T | 0.05 | $-0.06$ |
"""

    result = bind(words, candidate)

    assert not result.row_binding_unverifiable
    assert result.contradicted_cells == []
    assert [(m.row_path, m.value) for m in result.matched_cells] == [
        (("Large T",), "0.05"),
        (("Large T",), "−0.06"),
    ]
    assert result.structural_agreement is True


def test_text_wrapped_header_style_row_label_is_not_a_contradiction():
    """GH-582: a row label re-typeset as ``\\text{}``/``^`` math (the
    Pflueger-Rinaldi corpus shape: native ``Adjusted R2`` vs. model
    ``Adjusted $\\text{R}^2$``) must fold to the same key as its plain-text
    rendering, not convict as a shifted/invented label."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 140, 110, "Adjusted R2"),
        w(150, 100, 180, 110, "0.95"),
    ]
    candidate = r"""
|                        | OLS  |
|------------------------|------|
| Adjusted $\text{R}^2$  | 0.95 |
"""

    result = bind(words, candidate)

    assert result.row_label_contradictions == []
    assert result.contradicted_cells == []
    assert result.structural_agreement is True


# ---------------------------------------------------------------------------
# 7. A dropped NATIVE row must not vanish silently (BLOCKING 1)
# ---------------------------------------------------------------------------


def test_dropped_native_row_is_surfaced_not_silently_agreed():
    """Native has three rows (A, B, C); the candidate only carries A and C —
    row B was dropped entirely. The anchors either side of the gap (A, C)
    still line up fine, so a binder that only checks "did every CANDIDATE
    row get bound" sees nothing wrong. That is exactly the blind spot this
    module exists to close: B's values must surface as ``native_unbound``
    and the result must not claim ``structural_agreement``."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "3.0"),
        w(250, 130, 280, 140, "4.0"),
        w(50, 160, 90, 170, "C"),
        w(150, 160, 180, 170, "5.0"),
        w(250, 160, 280, 170, "6.0"),
    ]
    md = """
|   | OLS | IV  |
|---|-----|-----|
| A | 1.0 | 2.0 |
| C | 5.0 | 6.0 |
"""
    result = bind(words, md)
    assert result.structural_agreement is False
    assert result.row_binding_unverifiable is True
    dropped_tokens = {u.token for u in result.native_unbound}
    assert dropped_tokens == {"3.0", "4.0"}
    assert all(u.row_path[-1] == "B" for u in result.native_unbound)
    # A and C themselves are untouched: both still bind and match cleanly.
    assert result.contradicted_cells == []
    a_c_matches = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert a_c_matches == {("A", "1.0"), ("A", "2.0"), ("C", "5.0"), ("C", "6.0")}
    # I1: this is precisely the fixture round 1 shipped one-sided -- had the
    # bidirectionality invariant been checked here then, it would have
    # failed before the round-2/round-3 findings ever needed a reviewer.
    _assert_bidirectional_coverage(result, native_total=6, candidate_total=4)


# ---------------------------------------------------------------------------
# 8. A3 — decimal precision is not normalised away (MAJOR 3)
# ---------------------------------------------------------------------------


def test_trailing_zero_precision_is_a_contradiction_not_a_match():
    """Native '1.10' and candidate '1.1' are numerically equal but
    typographically distinct precision claims (A3): the binder must treat
    them as a CONTRADICTION, not silently normalise '1.10' down to '1.1'
    and call it a match."""
    words = [
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.10"),
    ]
    md = """
|      | OLS |
|------|-----|
| Coef | 1.1 |
"""
    result = bind(words, md)
    assert result.structural_agreement is False
    assert len(result.contradicted_cells) == 1
    bad = result.contradicted_cells[0]
    assert bad.native_token == "1.10"
    assert bad.model_token == "1.1"
    assert result.matched_cells == []


# ---------------------------------------------------------------------------
# 9. A numeric row-label stub does not inflate the lane count (MAJOR 4)
# ---------------------------------------------------------------------------


def test_numeric_row_label_is_not_mistaken_for_a_data_lane():
    """A year used as the row's own stub label ('2020', '2021') is numeric
    by ``is_numeric_token`` and would cluster into its own lane exactly like
    a genuine data column — but it is always the LEFTMOST word in its row,
    which a real data lane never is (the row's label text — even a numeric
    one — always precedes the data). The lane count must stay at 2 (OLS,
    IV), not 3, and the year itself must show up as the row's label, not be
    silently dropped from the native multiset used for row anchoring."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(240, 70, 270, 80, "IV"),
        w(50, 100, 90, 110, "2020"),
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(50, 130, 90, 140, "2021"),
        w(150, 130, 180, 140, "2.20"),
        w(250, 130, 280, 140, "2.21"),
    ]
    md = """
|      | OLS  | IV   |
|------|------|------|
| 2020 | 1.10 | 1.11 |
| 2021 | 2.20 | 2.21 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.row_binding_unverifiable is False
    assert result.structural_agreement is True
    matches = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert matches == {
        ("2020", "1.10"),
        ("2020", "1.11"),
        ("2021", "2.20"),
        ("2021", "2.21"),
    }


# ---------------------------------------------------------------------------
# 10. Decorated numerics (bold, significance stars, currency) still cluster
#     into lanes and bind normally — the lane predicate must match the row/
#     header predicate (is_numeric_token), not the raw undecorated regex.
# ---------------------------------------------------------------------------


def test_decorated_native_numerics_yield_a_non_zero_lane_count_and_bind():
    """Markdown bold (``**1.2**``) and a Unicode significance star
    (``0.05∗∗``) are the ordinary shape of a typeset econometrics table
    (GH-103, GH-206). If lane clustering uses a predicate that does not
    strip presentation the way row/header parsing does, every decorated
    native value fails to cluster into any lane, lane_count collapses to
    zero, and the whole table becomes ``column_binding_unverifiable`` —
    silently abstaining everywhere instead of binding normally."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "**1.2**"),
        w(50, 130, 90, 140, "SE"),
        w(150, 130, 180, 140, "0.05∗∗"),
    ]
    md = """
|      | OLS  |
|------|------|
| Coef | 1.2  |
| SE   | 0.05 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.structural_agreement is True
    matches = {(m.row_path[-1], m.value) for m in result.matched_cells}
    # The reported value is the native token AS PRINTED (evidence stays
    # verbatim); the comparison that decided it matched normalizes both
    # sides internally.
    assert matches == {("Coef", "**1.2**"), ("SE", "0.05∗∗")}


def test_decorated_native_numeric_contradicted_by_candidate_is_a_contradiction():
    """A decorated native value that disagrees with the candidate must
    produce a real CONTRADICTION, not a vacuous abstention. This is the
    test that proves the oracle actually works on the table shape it was
    built for, not just that it fails safe on it."""
    words = [
        w(140, 70, 170, 80, "OLS"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "$1.10"),
        w(50, 130, 90, 140, "SE"),
        w(150, 130, 180, 140, "0.05∗∗"),
    ]
    md = """
|      | OLS    |
|------|--------|
| Coef | 1.10   |
| SE   | 999.99 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.structural_agreement is False
    assert len(result.contradicted_cells) == 1
    bad = result.contradicted_cells[0]
    assert bad.row_path[-1] == "SE"
    assert bad.native_token == "0.05∗∗"
    assert bad.model_token == "999.99"
    # Coef's own decorated value still matches cleanly (value reported
    # verbatim, as printed natively, not normalized).
    assert any(m.row_path[-1] == "Coef" and m.value == "$1.10" for m in result.matched_cells)


# ---------------------------------------------------------------------------
# 11. A label-less data matrix must not have its first column mistaken for
#     a stub — "always leftmost in its row" alone is not sufficient
#     evidence (MAJOR 4 follow-up: caught by an independent reviewer's own
#     adversarial fixture while re-checking the stub-lane fix).
# ---------------------------------------------------------------------------


def test_unlabeled_data_matrix_keeps_its_first_column():
    """A pure numeric matrix with no row-label text at all makes its first
    (leftmost) data column trivially "always leftmost in its row" too —
    exactly the same shape a genuine numeric row-label stub has. Removing
    it as a stub would silently turn a fully verifiable table into a
    completely unverifiable one. Stub removal must only fire when the
    candidate's own column count confirms it is needed, not on the
    "always leftmost" geometry signal alone."""
    words = [
        w(150, 70, 180, 80, "OLS"),
        w(250, 70, 280, 80, "IV"),
        w(150, 100, 180, 110, "1.10"),
        w(250, 100, 280, 110, "1.11"),
        w(150, 130, 180, 140, "2.20"),
        w(250, 130, 280, 140, "2.21"),
    ]
    md = """
|   | OLS  | IV   |
|---|------|------|
|   | 1.10 | 1.11 |
|   | 2.20 | 2.21 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.structural_agreement is True
    assert result.contradicted_cells == []
    matches = {(m.col_path[-1], m.value) for m in result.matched_cells}
    assert matches == {("OLS", "1.10"), ("IV", "1.11"), ("OLS", "2.20"), ("IV", "2.21")}


# ---------------------------------------------------------------------------
# 12. I1 BIDIRECTIONALITY -- round-2 review: both fixes above still went in
#     one-sided. Round 1 fixed the native side (BLOCKING 1); the candidate
#     side was never implemented (HIGH 2), and the column-mismatch early
#     return dropped BOTH sides' cell signal for the whole table (HIGH 1).
#     MEDIUM 3 is a third instance of the same root cause: a row-level "no
#     candidate at all" fact getting demoted to vague in-row ambiguity.
# ---------------------------------------------------------------------------


def test_lane_column_mismatch_still_surfaces_invented_column_as_model_unbound():
    """HIGH 1: on a lane/column-count mismatch `bind` used to return
    immediately with ZERO cell signal for the whole table -- an invented
    candidate column vanished exactly as completely as a genuinely
    unknowable one. Reproduced with 1 native lane against 2 candidate
    columns, the second wholly invented: the invented value must surface as
    `model_unbound` even though the table stays `column_binding_unverifiable`
    (never claiming a binding for it, only refusing to hide it)."""
    words = [
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.23"),
    ]
    md = """
|      | Val  | Extra |
|------|------|-------|
| Coef | 1.23 | 5.55  |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    # The one native lane DOES have a plausible candidate counterpart (their
    # values agree), so it must not also be reported native_unbound.
    assert result.native_unbound == []
    unbound = {(u.row_path[-1], u.token) for u in result.model_unbound}
    assert unbound == {("Coef", "5.55")}
    # I1: the DP-mapped pair (lane 0 <-> Val) is not claimed as a binding,
    # but is not silently dropped either -- it must land in ambiguous_count,
    # or coverage below fails. native_total=1 ("1.23"); candidate_total=2
    # ("1.23" and "5.55").
    _assert_bidirectional_coverage(result, native_total=1, candidate_total=2)


def test_mapped_lane_disagreement_is_not_silently_dropped():
    """Coordinator follow-up to HIGH 1: a lane the DP salvage maps to a
    candidate column is never claimed as a binding (the table stays
    `column_binding_unverifiable`), but a REAL disagreement at that mapped
    position must not vanish with no signal at all either -- that would be
    the exact silent-third-state gap the coordinator flagged: neither bound,
    nor reported unbound, nor even counted as ambiguous.

    Native has one lane (A=1.0, B=2.0). Candidate has two columns: "Val"
    agrees with native for row A (1.0) but DISAGREES for row B (Val=9.0,
    native says 2.0) -- a genuine wrong-digit case hidden behind a
    lane/column-count mismatch. "Extra" never agrees with native at all, so
    the DP maps lane 0 -> Val (score 1) and leaves Extra unmapped (score 0),
    deterministically, not by tie-break.

    Row B's disagreement must not be silently eaten: it cannot be asserted
    `contradicted_cells` (the fix never claims a binding under a lane/column
    mismatch), but it must show up as `ambiguous_count`, not nothing."""
    words = [
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "1.0"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "2.0"),
    ]
    md = """
|   | Val | Extra |
|---|-----|-------|
| A | 1.0 | 5.0   |
| B | 9.0 | 5.0   |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    # Never a false conviction either way for the mapped (disagreeing) pair.
    assert result.matched_cells == []
    assert result.contradicted_cells == []
    assert result.native_unbound == []
    unbound = {(u.row_path[-1], u.token) for u in result.model_unbound}
    assert unbound == {("A", "5.0"), ("B", "5.0")}
    # One ambiguous cell per row for the mapped Val<->lane-0 pair -- this is
    # the count that would be 0 (i.e. the disagreement plain vanished) before
    # this fix.
    assert result.ambiguous_count == 2
    _assert_bidirectional_coverage(result, native_total=2, candidate_total=4)


def test_invented_candidate_row_surfaces_its_values_as_model_unbound():
    """HIGH 2: the candidate-side mirror of BLOCKING 1 (round 1's fix for a
    dropped NATIVE row). An invented candidate row that `_bind_rows` cannot
    anchor to anything used to never enter the per-cell walk at all, so its
    values vanished with nothing but `row_binding_unverifiable` to show for
    it -- C4's invented-digit signal, silently dropped instead of
    surfaced."""
    words = [
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "1.0"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "2.0"),
    ]
    md = """
|          | Val  |
|----------|------|
| A        | 1.0  |
| B        | 2.0  |
| Invented | 99.0 |
"""
    result = bind(words, md)
    assert result.row_binding_unverifiable is True
    unbound = {(u.row_path[-1], u.token) for u in result.model_unbound}
    assert unbound == {("Invented", "99.0")}
    assert result.native_unbound == []
    matched = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert matched == {("A", "1.0"), ("B", "2.0")}
    _assert_bidirectional_coverage(result, native_total=2, candidate_total=3)


def test_invented_digits_on_parent_heading_row_are_model_unbound():
    """A candidate row interpolated onto a native parent (a section heading
    such as "Panel A", carrying no numbers of its own) used to be present
    in ``row_binding`` — so HIGH 2 did not report it — and then skipped by
    both cell walks (``if native_row.is_parent: continue``). Invented
    digits on that row landed in no bucket and ``structural_agreement``
    stayed True. Those numbers are C4 invented-digit ``model_unbound``.

    Pin a difference, not only the bad case: the same native geometry with
    an empty Panel A heading still agrees. ``_assert_bidirectional_coverage``
    on the invented table is the invariant no parent-row fixture applied
    before — it would have been ``candidate_seen 2 vs 4`` on 8bba5ff."""
    words = [
        w(150, 70, 180, 80, "OLS"),
        w(250, 70, 280, 80, "IV"),
        w(50, 100, 100, 110, "Panel"),
        w(105, 100, 115, 110, "A"),
        w(50, 130, 90, 140, "Total"),
        w(150, 130, 180, 140, "10.0"),
        w(250, 130, 280, 140, "20.0"),
    ]
    honest = """
|         | OLS  | IV   |
|---------|------|------|
| Panel A |      |      |
| Total   | 10.0 | 20.0 |
"""
    invented = """
|         | OLS  | IV   |
|---------|------|------|
| Panel A | 9.9  | 8.8  |
| Total   | 10.0 | 20.0 |
"""
    result_honest = bind(words, honest)
    assert result_honest.structural_agreement is True
    assert result_honest.model_unbound == []
    _assert_bidirectional_coverage(result_honest, native_total=2, candidate_total=2)

    result = bind(words, invented)
    assert result.structural_agreement is False
    unbound = {(u.row_path[-1], u.token) for u in result.model_unbound}
    assert unbound == {("Panel A", "9.9"), ("Panel A", "8.8")}
    assert result.contradicted_cells == []
    matched = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert matched == {("Total", "10.0"), ("Total", "20.0")}
    _assert_bidirectional_coverage(result, native_total=2, candidate_total=4)


def test_invented_middle_row_interpolated_onto_parent_is_model_unbound():
    """Second shape of the same hole: a native parent sits BETWEEN two data
    rows. Equal-length interpolation binds an invented candidate row onto
    that parent, and both cell walks skip it, so the invented digits vanish
    even though every candidate row is 'bound'."""
    words = [
        w(150, 70, 180, 80, "OLS"),
        w(250, 70, 280, 80, "IV"),
        w(50, 100, 90, 110, "Coef"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
        w(50, 130, 100, 140, "Panel"),
        w(105, 130, 115, 140, "A"),
        w(50, 160, 90, 170, "Total"),
        w(150, 160, 180, 170, "10.0"),
        w(250, 160, 280, 170, "20.0"),
    ]
    md = """
|          | OLS  | IV   |
|----------|------|------|
| Coef     | 1.0  | 2.0  |
| Invented | 9.9  | 8.8  |
| Total    | 10.0 | 20.0 |
"""
    result = bind(words, md)
    assert result.structural_agreement is False
    unbound_tokens = {u.token for u in result.model_unbound}
    assert unbound_tokens == {"9.9", "8.8"}
    assert result.contradicted_cells == []
    matched = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert matched == {("Coef", "1.0"), ("Coef", "2.0"), ("Total", "10.0"), ("Total", "20.0")}
    _assert_bidirectional_coverage(result, native_total=4, candidate_total=6)


def test_parent_row_inventions_use_native_lane_headers_in_salvage_walk():
    """Salvage (lane_count != n_cand_cols) must not treat a candidate column
    index as a native lane index when attributing invented digits on a
    parent-bound row. Native has three lanes Alpha/Beta/Gamma; the
    candidate drops Alpha. DP maps Beta->col0, Gamma->col1, so 9.9 (under
    the candidate's Beta column) is ('Beta',) and 8.8 is ('Gamma',) -- not
    the off-by-one ('Alpha',)/('Beta',) you get from
    ``header_paths_by_lane.get(col_idx)``. Detection without the right
    header is the same defect a prior round already ruled out elsewhere
    in this file."""
    words = [
        w(150, 70, 180, 80, "Alpha"),
        w(250, 70, 280, 80, "Beta"),
        w(350, 70, 380, 80, "Gamma"),
        w(50, 100, 100, 110, "Panel"),
        w(105, 100, 115, 110, "A"),
        w(50, 130, 90, 140, "Total"),
        w(150, 130, 180, 140, "10.0"),
        w(250, 130, 280, 140, "20.0"),
        w(350, 130, 380, 140, "30.0"),
    ]
    md = """
|         | Beta | Gamma |
|---------|------|-------|
| Panel A | 9.9  | 8.8   |
| Total   | 20.0 | 30.0  |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    assert result.structural_agreement is False
    unbound = {(u.token, u.col_path) for u in result.model_unbound}
    assert unbound == {("9.9", ("Beta",)), ("8.8", ("Gamma",))}
    _assert_bidirectional_coverage(result, native_total=3, candidate_total=4)


def test_dropped_row_ambiguity_does_not_hide_behind_ambiguous_count():
    """MEDIUM 3: a native row with NO candidate counterpart at all is a
    STRONGER, more specific fact than in-row lane jitter -- the ambiguity
    gate exists to guard the per-cell walk (where a wrong lane assignment
    could misattribute a value to the wrong column), not to swallow a
    row that was never even reachable from the candidate side. Reproduced
    with a duplicated row 15pt from its twin (inside `_WELL_SEPARATED_GAP_PT`,
    so both copies are band-ambiguous): the duplication must surface as
    `native_unbound`, not vanish into `ambiguous_count`."""
    words = [
        w(50, 100, 90, 110, "X"),
        w(150, 100, 180, 110, "1.0"),
        w(50, 115, 90, 125, "X"),
        w(150, 115, 180, 125, "1.0"),
    ]
    md = """
|   | Val |
|---|-----|
| X | 1.0 |
"""
    result = bind(words, md)
    assert result.row_binding_unverifiable is True
    tokens = [u.token for u in result.native_unbound]
    assert tokens == ["1.0", "1.0"]
    _assert_bidirectional_coverage(result, native_total=2, candidate_total=1)


# ---------------------------------------------------------------------------
# 8. GH-270: diagonal-slide fabrication into genuinely empty native cells
# ---------------------------------------------------------------------------


def test_diagonal_slide_into_empty_cells_is_model_unbound_not_matched():
    """GH-270: the real-world defect this module exists to catch. On
    Nakamura-Steinsson page 42 the local VLM filled genuinely empty "Real"
    column cells with values borrowed from the NEXT row's "Nominal" column
    -- a diagonal slide -- and shipped the page SUCCESS. A plain
    value-multiset diff missed it: one value (1.04) disappearing from its
    real position while another (1.02) gains a spurious occurrence nets to
    zero, because the diff counts values, not positions.

    This is the hardest version of the fabrication class: every fabricated
    value IS genuine page content -- it's just the wrong row's Nominal
    value smeared into this row's blank Real cell. A naive "does this value
    appear anywhere on the page" check passes every fabricated cell. Only a
    check that binds by (row, lane) position, not by whole-table value
    membership, can catch it.

    Fixture: 3M/6M/1Y have a real Nominal estimate and a genuinely EMPTY
    Real cell (mirroring the paper page); a fourth "Baseline" row has both
    lanes filled, legitimately establishing the Real lane's geometry so
    ``lane_count == n_cand_cols`` (this exercises the direct per-cell walk,
    not the HIGH 1 lane-mismatch salvage path). The candidate fills each
    blank Real cell with the NEXT row's Nominal value -- 1.19 and 2.05 each
    legitimately appear once elsewhere in native geometry and now ALSO
    appear (fabricated) one row up, exactly the "value appears twice in
    adjacent rows" shape the coordinator's own diff missed."""
    words = [
        w(140, 70, 170, 80, "Nominal"),
        w(240, 70, 270, 80, "Real"),
        w(50, 100, 90, 110, "3M"),
        w(150, 100, 180, 110, "1.11"),
        # Real column for 3M is genuinely empty: no native word here at all.
        w(50, 130, 90, 140, "6M"),
        w(150, 130, 180, 140, "1.19"),
        # Real column for 6M is genuinely empty too.
        w(50, 160, 90, 170, "1Y"),
        w(150, 160, 180, 170, "2.05"),
        # Real column for 1Y is genuinely empty too.
        w(50, 190, 100, 200, "Baseline"),
        w(150, 190, 180, 200, "1.04"),
        w(250, 190, 280, 200, "0.88"),  # only this row's Real is real native content
    ]
    md = """
|          | Nominal | Real |
|----------|---------|------|
| 3M       | 1.11    | 1.19 |
| 6M       | 1.19    | 2.05 |
| 1Y       | 2.05    | 1.04 |
| Baseline | 1.04    | 0.88 |
"""
    result = bind(words, md)
    # Column geometry IS verifiable here (Baseline's Real establishes the
    # lane) -- this must go through the direct per-cell walk, not HIGH 1's
    # degraded salvage path, to prove the base mechanism alone catches this.
    assert result.column_binding_unverifiable is False
    assert result.row_binding_unverifiable is False
    assert result.row_label_contradictions == []

    fabricated = {(u.row_path[-1], u.token) for u in result.model_unbound}
    assert fabricated == {("3M", "1.19"), ("6M", "2.05"), ("1Y", "1.04")}
    # None of the diagonally-slid values are ever counted as a legitimate
    # match, even though each one IS a real value elsewhere on the page.
    matched = {(m.row_path[-1], m.value) for m in result.matched_cells}
    assert matched == {
        ("3M", "1.11"),
        ("6M", "1.19"),
        ("1Y", "2.05"),
        ("Baseline", "1.04"),
        ("Baseline", "0.88"),
    }
    assert result.contradicted_cells == []
    assert result.native_unbound == []
    _assert_bidirectional_coverage(result, native_total=5, candidate_total=8)


# ---------------------------------------------------------------------------
# 9. GH-330 Task 2: _assign_bands groups without chaining tight rows
# ---------------------------------------------------------------------------


def test_assign_bands_groups_by_round_y0_without_chaining_adjacent_rows():
    """GH-330 Task 2: _assign_bands must group by round(y0) and avoid fusing adjacent rows.

    Two numeric rows at 7 pt pitch (y0=100.0 and y0=107.0) must form 2 distinct
    bands rather than being collapsed by a 6 pt x-lane chaining heuristic.
    """
    from socr.tables.binding import _assign_bands

    words = [
        w(50, 100, 90, 106, "RowA"),
        w(150, 100, 180, 106, "1.0"),
        w(50, 107, 90, 113, "RowB"),
        w(150, 107, 180, 113, "2.0"),
    ]
    centers, _ = _assign_bands(words)
    assert len(centers) == 2

    md = """
|      | Val |
|------|-----|
| RowA | 1.0 |
| RowB | 2.0 |
"""
    result = bind(words, md)
    assert result.row_binding_unverifiable is False
    assert len(result.matched_cells) == 2


def test_superscript_same_line_marker_folds_into_numeric_group_using_metadata():
    """GH-330 Task 2: A displaced marker on the same line folds into its numeric row.

    A superscript marker '*' with identical block/line identity folds into Row B,
    yielding 2 bands. A marker with distinct line identity remains separate.
    """
    from socr.tables.binding import _assign_bands

    words_with_same_line_marker = [
        (50, 100, 90, 106, "RowA", 0, 0, 0),
        (150, 100, 180, 106, "1.0", 0, 0, 1),
        (50, 107, 90, 113, "RowB", 0, 1, 0),
        (150, 107, 180, 113, "2.0", 0, 1, 1),
        (185, 104, 190, 108, "*", 0, 1, 2),  # same line_no=1 as Row B
    ]
    words_clean = [
        (50, 100, 90, 106, "RowA", 0, 0, 0),
        (150, 100, 180, 106, "1.0", 0, 0, 1),
        (50, 107, 90, 113, "RowB", 0, 1, 0),
        (150, 107, 180, 113, "2.0", 0, 1, 1),
    ]
    centers_marker, _ = _assign_bands(words_with_same_line_marker)
    centers_clean, _ = _assign_bands(words_clean)

    assert len(centers_marker) == 2
    assert len(centers_clean) == 2

    md = """
|      | Val |
|------|-----|
| RowA | 1.0 |
| RowB | 2.0 |
"""
    result_marker = bind(words_with_same_line_marker, md)
    result_clean = bind(words_clean, md)
    assert result_marker.row_binding_unverifiable is False
    assert result_clean.row_binding_unverifiable is False
    assert len(result_marker.matched_cells) == len(result_clean.matched_cells)


def test_marker_with_distinct_line_identity_remains_separate_row():
    """GH-330 Task 2: A marker with distinct line identity must not be swallowed."""
    from socr.tables.binding import _assign_bands

    words_distinct_line = [
        (50, 100, 90, 106, "RowA", 0, 0, 0),
        (150, 100, 180, 106, "1.0", 0, 0, 1),
        (50, 104, 90, 108, "Note", 0, 99, 0),  # distinct line 99
        (50, 107, 90, 113, "RowB", 0, 1, 0),
        (150, 107, 180, 113, "2.0", 0, 1, 1),
    ]
    centers, _ = _assign_bands(words_distinct_line)
    assert len(centers) == 3


def _pre_gh600_assign_bands(words: list) -> dict:
    """The ``_assign_bands`` fold exactly as it existed before GH-600: only a
    NUMERIC-FREE group may fold, and only into a numeric-bearing group. Kept
    here as the control for ``test_gh600_...`` below -- the pre-fix behaviour
    this ticket measured and changed, not a guess at it.
    """
    from socr.tables.binding import _boxes_vertically_overlap, is_numeric_token

    rows_by_y: dict = {}
    for word in words:
        rows_by_y.setdefault(round(word[1]), []).append(word)
    if not rows_by_y:
        return {}
    numeric_y_keys = {
        y for y, rw in rows_by_y.items() if any(is_numeric_token(word[4]) for word in rw)
    }
    numeric_words_by_y = {
        y: [word for word in rows_by_y[y] if is_numeric_token(word[4])] for y in numeric_y_keys
    }
    line_to_numeric_groups: dict = {}
    for y in numeric_y_keys:
        for word in rows_by_y[y]:
            line_to_numeric_groups.setdefault((word[5], word[6]), set()).add(y)
    y_to_group = {y: y for y in rows_by_y}
    for y, row_words in rows_by_y.items():
        if y in numeric_y_keys:
            continue
        destinations = set()
        for word in row_words:
            for dest in line_to_numeric_groups.get((word[5], word[6]), ()):
                if any(
                    _boxes_vertically_overlap(word, numeric_word)
                    for numeric_word in numeric_words_by_y[dest]
                ):
                    destinations.add(dest)
        if len(destinations) == 1:
            y_to_group[y] = destinations.pop()
    return y_to_group


def test_gh600_line_key_split_torn_by_rounding_boundary_is_healed():
    """GH-600: a single printed line with a number on BOTH sides of the tear.

    Matched control pair, same content and PyMuPDF ``(block_no, line_no)``
    identity throughout: one copy has every word top EXACTLY aligned (no
    tear possible), the other has the SAME words with realistic sub-point
    jitter whose tops straddle a ``round()`` ``.5`` boundary (100.46 -> 100,
    100.54 -> 101). ``is_numeric_token`` is true on both sides of the tear
    ("3" in the 6-word majority clause, "2012" alone) -- the clean subset the
    old fold refused to touch (both groups numeric-bearing).

    The signal is only "about the defect" once it is shown NOT to fire on
    the aligned input too: the PRE-GH-600 fold (``_pre_gh600_assign_bands``)
    must AGREE (one band) on the aligned line and DISAGREE (two bands, torn)
    on the jittered one; the CURRENT ``_assign_bands`` must produce one band
    for both.
    """
    from socr.tables.binding import _assign_bands

    block, line = 4, 7
    aligned = [
        (50.0, 100.45, 68.0, 110.2, "rate", block, line, 0),
        (70.0, 100.45, 88.0, 110.2, "rose", block, line, 1),
        (90.0, 100.45, 100.0, 110.2, "to", block, line, 2),
        (102.0, 100.45, 108.0, 110.2, "3", block, line, 3),
        (110.0, 100.45, 148.0, 110.2, "percent", block, line, 4),
        (150.0, 100.45, 162.0, 110.2, "by", block, line, 5),
        (164.0, 100.45, 190.0, 110.2, "2012", block, line, 6),
    ]
    jittered = [
        (50.0, 100.46, 68.0, 110.21, "rate", block, line, 0),
        (70.0, 100.46, 88.0, 110.21, "rose", block, line, 1),
        (90.0, 100.46, 100.0, 110.21, "to", block, line, 2),
        (102.0, 100.46, 108.0, 110.21, "3", block, line, 3),
        (110.0, 100.46, 148.0, 110.21, "percent", block, line, 4),
        (150.0, 100.46, 162.0, 110.21, "by", block, line, 5),
        (164.0, 100.54, 190.0, 110.29, "2012", block, line, 6),  # straddles the .5 boundary
    ]

    pre_aligned = _pre_gh600_assign_bands(aligned)
    pre_jittered = _pre_gh600_assign_bands(jittered)
    assert len(set(pre_aligned.values())) == 1, "pre-fix must agree on the aligned control"
    assert len(set(pre_jittered.values())) == 2, (
        "pre-fix must actually tear the jittered line -- else this is not a control"
    )

    _centers_aligned, y_to_band_aligned = _assign_bands(aligned)
    _centers_jittered, y_to_band_jittered = _assign_bands(jittered)
    aligned_bands = {y_to_band_aligned[round(w[1])] for w in aligned}
    jittered_bands = {y_to_band_jittered[round(w[1])] for w in jittered}
    assert len(aligned_bands) == 1
    assert len(jittered_bands) == 1, "GH-600: the tear must be healed on the jittered line"


def test_gh600_equal_size_groups_sharing_line_identity_do_not_merge():
    """GH-600 safety: two round(y0) groups of EQUAL word count that share a
    (block_no, line_no) never fold into each other, even when uniqueness and
    bbox-overlap both hold -- this is the shape
    ``test_vertical_band_ambiguity_from_word_extents_not_lane_gap_constant``
    exercises: two real, differently-valued table rows that happen to carry
    identical metadata and whose boxes physically overlap in y. Requiring the
    destination to hold STRICTLY more words than the source is what keeps
    this tied case from merging.
    """
    from socr.tables.binding import _assign_bands

    words = [
        (50, 100, 90, 112, "RowA", 0, 0, 0),
        (150, 100, 180, 112, "1.0", 0, 0, 1),
        (50, 108, 90, 120, "RowB", 0, 0, 2),
        (150, 108, 180, 120, "2.0", 0, 0, 3),
    ]
    centers, _ = _assign_bands(words)
    assert len(centers) == 2


def test_gh600_unequal_size_stacked_rows_sharing_line_identity_do_not_merge():
    """GH-600 regression (found in review): two DISTINCT, unequal-size table
    rows sharing one (block_no, line_no) must not merge just because one
    group is strictly larger and both groups vertically overlap.

    RowA (3 words: label + two numeric lanes) and RowB (2 words: label + one
    numeric lane) share ``(block_no, line_no) = (0, 0)`` and their boxes
    overlap in y -- exactly the shape the word-count-majority guard alone
    lets through, since 3 > 2 satisfies "strictly more words" and both
    groups are numeric-bearing so the old numeric-free-only restriction
    never applied here either.

    The discriminator: RowA's label ("RowA", x in [50, 90]) and RowB's label
    ("RowB", x in [50, 90]) occupy the SAME x-range -- two stacked rows each
    with their own label/value lanes overlap in x. A torn printed line's two
    halves are disjoint in x by construction (see the matched control pair
    above). The x-overlap guard must refuse this fold.
    """
    from socr.tables.binding import _assign_bands

    words = [
        (50, 100, 90, 112, "RowA", 0, 0, 0),
        (95, 100, 130, 112, "1.0", 0, 0, 1),
        (135, 100, 170, 112, "2.0", 0, 0, 2),
        (50, 108, 90, 120, "RowB", 0, 0, 3),
        (95, 108, 130, 120, "3.0", 0, 0, 4),
    ]
    centers, y_to_band = _assign_bands(words)
    assert len(centers) == 2
    assert y_to_band[100] != y_to_band[108]


# ---------------------------------------------------------------------------
# 10. GH-330 Task 3: Vertical band ambiguity from word extents
# ---------------------------------------------------------------------------


def test_vertical_band_ambiguity_from_word_extents_not_lane_gap_constant():
    """GH-330 Task 3: Vertical band ambiguity uses adjacent word vertical overlap.

    1. Rows at 10 pt pitch with 8 pt tall non-overlapping boxes have ambiguous_count == 0.
    2. Rows with vertically overlapping bounding boxes have ambiguous_count > 0.
    """
    # Non-overlapping rows (pitch 10 pt, height 8 pt)
    words_non_overlapping = [
        w(150, 70, 180, 78, "Val"),
        w(50, 100, 90, 108, "RowA"),
        w(150, 100, 180, 108, "1.0"),
        w(50, 110, 90, 118, "RowB"),
        w(150, 110, 180, 118, "2.0"),
    ]
    md = """
|      | Val |
|------|-----|
| RowA | 1.0 |
| RowB | 2.0 |
"""
    result_clean = bind(words_non_overlapping, md)
    assert result_clean.ambiguous_count == 0
    assert result_clean.column_binding_unverifiable is False
    assert result_clean.row_binding_unverifiable is False

    # Overlapping rows (y spans [100, 112] and [108, 120] overlap by 4 pt)
    words_overlapping = [
        w(150, 70, 180, 78, "Val"),
        w(50, 100, 90, 112, "RowA"),
        w(150, 100, 180, 112, "1.0"),
        w(50, 108, 90, 120, "RowB"),
        w(150, 108, 180, 120, "2.0"),
    ]
    result_overlapping = bind(words_overlapping, md)
    assert result_overlapping.ambiguous_count > 0


# ---------------------------------------------------------------------------
# 11. GH-330 Task 4: Numeric vs value-less rows binding
# ---------------------------------------------------------------------------


def test_candidate_valueless_units_row_absorbed_in_header_preserves_numeric_row_binding():
    """GH-330 Task 4: Value-less candidate rows do not invalidate numeric row binding."""
    words = [
        w(150, 70, 180, 80, "Col1"),
        w(250, 70, 280, 80, "Col2"),
        w(50, 100, 90, 110, "Row1"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
        w(50, 130, 90, 140, "Row2"),
        w(150, 130, 180, 140, "3.0"),
        w(250, 130, 280, 140, "4.0"),
    ]
    md = """
|              | Col1 | Col2 |
|--------------|------|------|
| Row1         | 1.0  | 2.0  |
| ($ Millions) |      |      |
| Row2         | 3.0  | 4.0  |
"""
    result = bind(words, md)
    assert result.row_binding_unverifiable is False
    assert result.candidate_valueless_unbound == 1
    assert len(result.matched_cells) == 4


def test_unmatched_native_parent_row_reports_native_valueless_unbound():
    """GH-330 Task 4: Value-less native parent row surfaces without invalidating numeric binding."""
    words = [
        w(150, 70, 180, 80, "Col1"),
        w(250, 70, 280, 80, "Col2"),
        w(50, 100, 100, 110, "Panel A"),
        w(50, 130, 90, 140, "Row1"),
        w(150, 130, 180, 140, "1.0"),
        w(250, 130, 280, 140, "2.0"),
        w(50, 160, 90, 170, "Row2"),
        w(150, 160, 180, 170, "3.0"),
        w(250, 160, 280, 170, "4.0"),
    ]
    md = """
|      | Col1 | Col2 |
|------|------|------|
| Row1 | 1.0  | 2.0  |
| Row2 | 3.0  | 4.0  |
"""
    result = bind(words, md)
    assert result.row_binding_unverifiable is False
    assert result.native_valueless_unbound == 1
    assert len(result.matched_cells) == 4


def test_valueless_candidate_opposite_numeric_native_row_never_binds():
    """GH-330 Task 4: Value-less candidate opposite a numeric native row does not bind."""
    words = [
        w(150, 70, 180, 80, "Col1"),
        w(250, 70, 280, 80, "Col2"),
        w(50, 100, 90, 110, "Row1"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
        w(50, 130, 90, 140, "Row2"),
        w(150, 130, 180, 140, "3.0"),
        w(250, 130, 280, 140, "4.0"),
    ]
    md = """
|      | Col1 | Col2 |
|------|------|------|
| Row1 | 1.0  | 2.0  |
| Row2 |      |      |
"""
    result = bind(words, md)
    native_tokens = {u.token for u in result.native_unbound}
    assert native_tokens == {"3.0", "4.0"}
    assert result.row_binding_unverifiable is True


def test_bound_parent_row_increments_row_labels_checked():
    """GH-330 Task 4: A bound parent row verifies its label and increments row_labels_checked."""
    words = [
        w(150, 70, 180, 80, "Col1"),
        w(250, 70, 280, 80, "Col2"),
        w(50, 100, 100, 110, "Panel A"),
        w(50, 130, 90, 140, "Row1"),
        w(150, 130, 180, 140, "1.0"),
        w(250, 130, 280, 140, "2.0"),
    ]
    md = """
|         | Col1 | Col2 |
|---------|------|------|
| Panel A |      |      |
| Row1    | 1.0  | 2.0  |
"""
    result = bind(words, md)
    assert result.row_label_contradictions == []
    assert result.row_labels_checked >= 2


# ---------------------------------------------------------------------------
# 12. GH-330 Task 6: Reconcile binder data-lane geometry with rowizer columns
# ---------------------------------------------------------------------------


def test_numeric_stub_column_excluded_from_data_lanes_when_candidate_has_matching_data_cols():
    """GH-330 Task 6: Numeric stub column (e.g. Years) is not counted as a data lane."""
    words = [
        w(150, 70, 180, 80, "ColA"),
        w(250, 70, 280, 80, "ColB"),
        w(50, 100, 90, 110, "1990"),
        w(150, 100, 180, 110, "10.5"),
        w(250, 100, 280, 110, "20.5"),
        w(50, 130, 90, 140, "1991"),
        w(150, 130, 180, 140, "11.5"),
        w(250, 130, 280, 140, "21.5"),
    ]
    md = """
| Year | ColA | ColB |
|------|------|------|
| 1990 | 10.5 | 20.5 |
| 1991 | 11.5 | 21.5 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.row_binding_unverifiable is False
    assert len(result.matched_cells) == 4


@pytest.mark.xfail(
    strict=True,
    reason="GH-330 Task 6: label-free table geometry reconciliation not implemented. "
    "strict=True so this turns RED when it starts passing, instead of sitting green.",
)
def test_label_free_table_first_numeric_lane_not_dropped_as_stub():
    """GH-330 Task 6: In a table with no stub column, first data lane must not be dropped."""
    words = [
        w(50, 70, 80, 80, "ColA"),
        w(150, 70, 180, 80, "ColB"),
        w(50, 100, 80, 110, "1.0"),
        w(150, 100, 180, 110, "2.0"),
        w(50, 130, 80, 140, "3.0"),
        w(150, 130, 180, 140, "4.0"),
    ]
    md = """
| ColA | ColB |
|------|------|
| 1.0  | 2.0  |
| 3.0  | 4.0  |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert len(result.matched_cells) == 4


def test_raw_lane_outside_region_does_not_break_scoped_column_binding():
    """GH-330 Task 6: Words outside the table region do not pollute lane geometry."""
    words = [
        # Table region (0, 0, 300, 200)
        w(150, 70, 180, 80, "ColA"),
        w(250, 70, 280, 80, "ColB"),
        w(50, 100, 90, 110, "Row1"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
        # Extraneous numbers in prose outside table
        w(400, 100, 450, 110, "999.0"),
        w(400, 130, 450, 140, "888.0"),
    ]
    # Candidate emits flat header
    md = """
|      | ColA | ColB |
|------|------|------|
| Row1 | 1.0  | 2.0  |
"""
    result_scoped = bind(words, md, region=(0, 0, 300, 200))
    result_unscoped = bind(words, md)

    assert result_scoped.column_binding_unverifiable is False
    assert result_unscoped.column_binding_unverifiable is True


# ---------------------------------------------------------------------------
# 13. GH-330 Task 7: Zero false model_unbound on self-bind grids
# ---------------------------------------------------------------------------


def test_self_bind_header_depth_discrepancy_zero_model_unbound():
    """GH-330 Task 7: Self-bind with header depth difference reports zero model_unbound."""
    words = [
        w(150, 50, 280, 60, "Spanning Header"),
        w(150, 70, 180, 80, "ColA"),
        w(250, 70, 280, 80, "ColB"),
        w(50, 100, 90, 110, "Row1"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
    ]
    md = """
|      | ColA | ColB |
|------|------|------|
| Row1 | 1.0  | 2.0  |
"""
    result = bind(words, md)
    assert result.model_unbound == []


def test_self_bind_parent_row_labels_zero_model_unbound():
    """GH-330 Task 7: Self-bind with panel parent rows reports zero model_unbound."""
    words = [
        w(150, 70, 180, 80, "ColA"),
        w(250, 70, 280, 80, "ColB"),
        w(50, 100, 110, 110, "Panel Header"),
        w(50, 130, 90, 140, "Row1"),
        w(150, 130, 180, 140, "1.0"),
        w(250, 130, 280, 140, "2.0"),
    ]
    md = """
|              | ColA | ColB |
|--------------|------|------|
| Panel Header |      |      |
| Row1         | 1.0  | 2.0  |
"""
    result = bind(words, md)
    assert result.model_unbound == []


def test_genuine_invented_value_in_cell_still_convicted():
    """GH-330 Task 7: Genuine invented candidate rows remain detected in model_unbound."""
    words = [
        w(150, 70, 180, 80, "ColA"),
        w(250, 70, 280, 80, "ColB"),
        w(50, 100, 90, 110, "Row1"),
        w(150, 100, 180, 110, "1.0"),
        w(250, 100, 280, 110, "2.0"),
    ]
    md = """
|          | ColA | ColB |
|----------|------|------|
| Row1     | 1.0  | 2.0  |
| Invented | 99.9 | 88.8 |
"""
    result = bind(words, md)
    unbound_tokens = {u.token for u in result.model_unbound}
    assert unbound_tokens == {"99.9", "88.8"}


# ---------------------------------------------------------------------------
# VI-A2: binder row-label repair (GH-331 / #418 / #146)
# ---------------------------------------------------------------------------

_A2_CONTROLS = Path(__file__).parent / "fixtures" / "replay_binding" / "controls"


def _a2_words(payload: dict) -> list:
    return [tuple(word) for word in payload["words"]]


def _a2_load(name: str) -> dict:
    return json.loads((_A2_CONTROLS / name).read_text())


def test_region_edge_stub_is_kept_whether_or_not_x0_sits_just_outside():
    """VI-A2 shape 1. Measured drop is 8e-4–2e-3 pt of top-left overflow, not a
    missing stub column. Two word lists that differ only in whether ``3Y``'s
    x0 is on the region edge or 0.002 pt left of it must produce the SAME
    native label — the difference that used to exist is the bug."""
    from socr.tables.binding import _native_rows, _words_in_region

    region = (100.0, 50.0, 400.0, 200.0)
    header = [
        w(200, 70, 230, 80, "OLS"),
        w(300, 70, 330, 80, "IV"),
    ]
    rest = [
        w(120, 100, 180, 110, "Treasury"),
        w(200, 100, 230, 110, "0.50"),
        w(300, 100, 330, 110, "0.51"),
    ]
    on_edge = header + [w(100.0, 100, 112, 110, "3Y")] + rest
    just_out = header + [w(99.998, 100, 111.998, 110, "3Y")] + rest

    def _label(words):
        scoped = _words_in_region(words, region)
        rows, _, _ = _native_rows(scoped)
        data = [row for row in rows if not row.is_parent]
        assert data, "fixture produced no data row"
        return data[0].row_path[-1]

    assert _label(on_edge) == _label(just_out)
    assert _label(just_out) == "3Y Treasury"


def test_numeric_free_text_groups_are_not_folded_together():
    """Abstain: overlapping ``1t`` under ``Rotated PCs`` stays its own group.

    On the measured fixture no page-derived test separates a subscript from
    a short annotation, so overlapping vs parked-below must keep the same
    number of bands — the parent label is unchanged either way.
    """
    from socr.tables.binding import _assign_bands, _native_rows

    header = [
        w(200, 70, 230, 80, "3-M"),
        w(300, 70, 330, 80, "2-YR"),
    ]
    rotated = [
        (50, 100, 110, 111, "Rotated", 0, 0, 0),
        (115, 100, 145, 111, "PCs", 0, 0, 1),
    ]
    subscript_overlap = [
        (80, 107, 95, 115, "1t", 1, 0, 0),
    ]
    subscript_below = [
        (80, 130, 95, 138, "1t", 1, 0, 0),
    ]
    data = [
        w(50, 160, 90, 170, "Action"),
        w(200, 160, 230, 170, "1.48"),
        w(300, 160, 330, 170, "1.00"),
    ]

    n_overlap, _ = _assign_bands(header + rotated + subscript_overlap + data)
    n_below, _ = _assign_bands(header + rotated + subscript_below + data)
    assert len(n_overlap) == len(n_below)

    overlap_rows, _, _ = _native_rows(header + rotated + subscript_overlap + data)
    without_rows, _, _ = _native_rows(header + rotated + data)
    overlap_rotated = [row.row_path[-1] for row in overlap_rows if "Rotated" in row.row_path[-1]]
    without_rotated = [row.row_path[-1] for row in without_rows if "Rotated" in row.row_path[-1]]
    assert overlap_rotated == without_rotated
    assert any(row.row_path[-1].strip() == "1t" for row in overlap_rows)


def test_text_fold_does_not_hop_into_a_numeric_row():
    """A numeric-free marker already remapped onto a numeric row must not
    become a hop for a later text group. ``*`` shares RowB's line and
    folds into it; a shorter ``a`` under the star would follow that hop
    unless the resolved destination is required to be numeric-free."""
    from socr.tables.binding import _assign_bands

    words = [
        (50, 100, 90, 106, "RowA", 0, 0, 0),
        (150, 100, 180, 106, "1.0", 0, 0, 1),
        (50, 110, 90, 116, "RowB", 0, 1, 0),
        (150, 110, 180, 116, "2.0", 0, 1, 1),
        (185, 104, 190, 111, "*", 0, 1, 2),
        (186, 107, 189, 110, "a", 0, 99, 0),
    ]
    _centers, y_to_band = _assign_bands(words)
    assert y_to_band[round(104)] == y_to_band[round(110)]
    assert y_to_band[round(107)] != y_to_band[round(110)]


def test_annotation_under_label_is_not_folded():
    """Negative control: 'see note a' under a label. Native label with vs
    without the annotation is identical."""
    from socr.tables.binding import _native_rows, _words_in_region

    payload = _a2_load("annotation_under_label.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    annotation = {"see", "note", "a"}
    without = [word for word in words if word[4] not in annotation]

    def _label(word_list):
        rows, _, _ = _native_rows(_words_in_region(word_list, region))
        data = [row for row in rows if not row.is_parent]
        assert data
        return data[0].row_path[-1]

    assert _label(words) == _label(without)
    assert _label(words) == "Large T"
    assert "see" not in _label(words)
    assert "note" not in _label(words)


def test_short_annotation_under_numeric_free_parent_is_not_folded():
    """Negative control that actually reaches the text-band path: a pure
    label row (no numeric tokens) with a shorter ``(a)`` wholly contained
    under one parent word, y-boxes overlapping. Required: the annotation
    stays separate — parent label identical with vs without ``(a)``."""
    from socr.tables.binding import _assign_bands, _native_rows, _words_in_region
    from socr.tables.native_verifier import is_numeric_token

    payload = _a2_load("short_annotation_under_text_parent.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    parent_y = round(100.0)
    assert not any(is_numeric_token(word[4]) for word in words if round(word[1]) == parent_y), (
        "fixture parent row must be numeric-free or this control never hits the fold"
    )

    without = [word for word in words if word[4] != "(a)"]
    _centers, y_to_band = _assign_bands(_words_in_region(words, region))
    assert y_to_band[round(107.0)] != y_to_band[parent_y]

    def _rotated_label(word_list):
        rows, _, _ = _native_rows(_words_in_region(word_list, region))
        for row in rows:
            if row.row_path and "Rotated" in row.row_path[-1]:
                return row.row_path[-1]
        raise AssertionError(f"no Rotated row in {[row.row_path for row in rows]}")

    assert _rotated_label(words) == _rotated_label(without) == "Rotated"
    assert "(a)" not in _rotated_label(words)


def test_shape2_numeric_inside_label_is_not_swallowed_by_widening():
    """Autopsy shape 2 control: ``500`` at a data-lane x must stay a value.
    Pin the difference between a candidate that matches the cut native label
    and one that claims the printed ``500`` — the latter still contradicts."""
    payload = _a2_load("shape2_numeric_in_label.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    cut = """
|            | OLS  | IV   |
|------------|------|------|
| slope      | 1.10 | 1.11 |
| dlog S&P   | 0.50 | 0.51 |
| other      | 0.20 | 0.21 |
"""
    printed = """
|                   | OLS  | IV   |
|-------------------|------|------|
| slope             | 1.10 | 1.11 |
| dlog S&P 500 (3m) | 0.50 | 0.51 |
| other             | 0.20 | 0.21 |
"""
    cut_result = bind(words, cut, region=region)
    printed_result = bind(words, printed, region=region)
    cut_labels = [c.candidate_label for c in cut_result.row_label_contradictions]
    printed_labels = [c.candidate_label for c in printed_result.row_label_contradictions]
    assert cut_labels != printed_labels
    assert not any("500" in label for label in cut_labels)
    assert any("500" in label for label in printed_labels)


def test_shape3_nonnumeric_cells_stay_in_the_native_label():
    """Autopsy shape 3 control: date-range cells are not values. The native
    label with the date ranges present must differ from the same geometry
    with those cells deleted — they were absorbed, and A2 must not start
    treating them as a value lane."""
    from socr.tables.binding import _native_rows, _words_in_region

    payload = _a2_load("shape3_nonnumeric_values.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    without_dates = [word for word in words if ":" not in word[4]]

    def _sample_label(word_list):
        rows, _, _ = _native_rows(_words_in_region(word_list, region))
        for row in rows:
            if row.row_path and "Sample" in row.row_path[-1]:
                return row.row_path[-1]
        raise AssertionError(f"no Sample row in {[row.row_path for row in rows]}")

    with_dates = _sample_label(words)
    stripped = _sample_label(without_dates)
    assert with_dates != stripped
    assert "1988:1-2019:12" in with_dates
    assert stripped == "Sample"


def test_row_swap_control_still_contradicts():
    """VI-A2 must not pass by accepting swapped stubs. Correct vs swapped
    markdown on the same words: one agrees, the other contradicts."""
    payload = _a2_load("row_swap.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    correct = bind(words, payload["markdown_correct"], region=region)
    swapped = bind(words, payload["markdown_swapped"], region=region)
    assert correct.row_label_contradictions == []
    assert swapped.row_label_contradictions != []
    assert {c.candidate_label for c in swapped.row_label_contradictions} == {"Small", "Large"}


def test_neighbouring_label_outside_the_region_is_not_captured():
    """A neighbour stub whose centroid is outside the region must not
    enter the label. Same table with vs without that word: labels identical."""
    from socr.tables.binding import _native_rows, _words_in_region

    payload = _a2_load("neighbouring_label.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    without = [word for word in words if word[4] != "Neighbour"]

    def _label(word_list):
        rows, _, _ = _native_rows(_words_in_region(word_list, region))
        data = [row for row in rows if not row.is_parent]
        assert data
        return data[0].row_path[-1]

    assert _label(words) == _label(without)
    assert _label(words) == "Treasury"
    assert "Neighbour" not in _label(words)


def test_grazing_caption_and_footnote_are_excluded_as_on_main():
    """A caption box that dips a sub-point into the region from ABOVE and a
    footnote box from BELOW must stay out. Top-left containment (main)
    excludes the caption graze; centroid excludes both. Pin: with vs
    without those two words, the native label is identical — the
    difference is zero."""
    from socr.tables.binding import _native_rows, _words_in_region

    payload = _a2_load("grazing_caption_footnote.json")
    words = _a2_words(payload)
    region = tuple(payload["region"])
    grazers = {"Caption", "Footnote"}
    without = [word for word in words if word[4] not in grazers]
    grazer_words = [word for word in words if word[4] in grazers]
    scoped = _words_in_region(words, region)
    scoped_texts = {word[4] for word in scoped}
    assert grazers.isdisjoint(scoped_texts)

    def _top_left(word: tuple) -> bool:
        rx0, ry0, rx1, ry1 = region
        return rx0 <= word[0] <= rx1 and ry0 <= word[1] <= ry1

    def _intersects(word: tuple) -> bool:
        rx0, ry0, rx1, ry1 = region
        return min(word[2], rx1) > max(word[0], rx0) and min(word[3], ry1) > max(word[1], ry0)

    caption = next(word for word in words if word[4] == "Caption")
    assert _top_left(caption) is False
    assert all(_intersects(word) for word in grazer_words)

    def _label(word_list):
        rows, _, _ = _native_rows(_words_in_region(word_list, region))
        data = [row for row in rows if not row.is_parent]
        assert data
        return data[0].row_path[-1]

    assert _label(words) == _label(without)
    assert _label(words) == "Treasury"


# ---------------------------------------------------------------------------
# GH-609: VI-A2 round 2 — majority-overlap-area membership
# ---------------------------------------------------------------------------


def test_wide_deep_dipping_caption_is_excluded_by_area_but_was_admitted_by_centroid():
    """cubic P2's actual hole: a caption WIDER than the table that also dips
    more than half its own height into the region from above.

    Bilateral x-overflow (past both table edges) pulls the caption's own box
    area mostly outside the region without moving its centroid off the
    region's own x-center — so a pure centroid point test admits it (the
    bug: prose pollution) while majority-overlap-area, computed over the
    caption's own box, correctly excludes it. The shallow-graze fixture
    (``test_grazing_caption_and_footnote_are_excluded_as_on_main``) never
    exercised this: that caption's centroid stayed outside on both tests,
    so it could not tell centroid and area apart.
    """
    from socr.tables.binding import _word_majority_overlaps_region, _words_in_region

    region = (100.0, 60.0, 400.0, 200.0)
    # Region is [100,400]x[60,200]; the caption spans the whole page width
    # and dips well past the region's top edge.
    caption = (50.0, 40.0, 450.0, 90.0, "Caption", 1, 0, 0)

    def _centroid_in(word, box):
        rx0, ry0, rx1, ry1 = box
        cx, cy = (word[0] + word[2]) / 2.0, (word[1] + word[3]) / 2.0
        return rx0 <= cx <= rx1 and ry0 <= cy <= ry1

    assert _centroid_in(caption, region) is True, "fixture must land its centroid inside"
    assert _word_majority_overlaps_region(caption, region) is False, (
        "fixture must be majority-outside its own box area"
    )

    scoped = _words_in_region([caption], region)
    assert caption not in scoped


def test_grazer_that_only_touches_the_region_is_boundary_not_bound():
    """The y-straddle graze (minority overlap) stays out of binding and is
    recorded as a boundary word — visible, not silently absent."""
    from socr.tables.binding import _native_rows, _partition_words_by_region

    region = (100.0, 60.0, 400.0, 200.0)
    caption = (150.0, 59.4, 220.0, 60.2, "Caption", 1, 0, 0)
    treasury_row = [
        (140.0, 70.0, 170.0, 80.0, "OLS", 0, 0, 0),
        (240.0, 70.0, 270.0, 80.0, "IV", 0, 0, 1),
        (115.0, 100.0, 180.0, 110.0, "Treasury", 0, 1, 0),
        (200.0, 100.0, 230.0, 110.0, "0.50", 0, 1, 1),
        (300.0, 100.0, 330.0, 110.0, "0.51", 0, 1, 2),
    ]
    words = [caption, *treasury_row]

    kept, boundary, unresolved = _partition_words_by_region(words, region)
    assert caption not in kept
    assert caption in boundary
    assert caption not in unresolved, "a shallow single-axis graze is confidently external prose"

    rows, _, _ = _native_rows(kept)
    data = [row for row in rows if not row.is_parent]
    assert data
    assert "Caption" not in data[0].row_path[-1]


def test_fully_inside_and_fully_outside_words_are_unaffected():
    """Regression control: a word wholly inside and one wholly outside the
    region behave the same as before the predicate changed — no boundary
    entry, no change in membership."""
    from socr.tables.binding import _partition_words_by_region

    region = (100.0, 60.0, 400.0, 200.0)
    inside = (150.0, 100.0, 200.0, 110.0, "Inside", 0, 0, 0)
    outside = (10.0, 10.0, 40.0, 20.0, "Outside", 1, 0, 0)

    kept, boundary, unresolved = _partition_words_by_region([inside, outside], region)
    assert kept == [inside]
    assert boundary == []
    assert unresolved == []


def test_boundary_words_is_absent_on_main_and_populated_on_the_fix():
    """GH-609 (d): a rejected-but-touching word must be visible on the
    BindingResult, never silently dropped. ``boundary_words`` does not
    exist on main's BindingResult at all -- this assertion cannot pass
    there, only on the fix.
    """
    from socr.tables.binding import bind

    region = (100.0, 60.0, 400.0, 200.0)
    footnote = (150.0, 199.8, 220.0, 200.6, "Footnote", 2, 0, 0)
    words = [
        (140.0, 70.0, 170.0, 80.0, "OLS", 0, 0, 0),
        (240.0, 70.0, 270.0, 80.0, "IV", 0, 0, 1),
        (115.0, 100.0, 180.0, 110.0, "Treasury", 0, 1, 0),
        (200.0, 100.0, 230.0, 110.0, "0.50", 0, 1, 1),
        (300.0, 100.0, 330.0, 110.0, "0.51", 0, 1, 2),
        footnote,
    ]
    md = """
|          | OLS  | IV   |
|----------|------|------|
| Treasury | 0.50 | 0.51 |
"""
    result = bind(words, md, region=region)
    assert hasattr(result, "boundary_words"), "BindingResult has no boundary_words on main"
    assert footnote in result.boundary_words
    assert footnote not in result.unresolved_boundary_words, (
        "a shallow single-axis graze must not force an abstain"
    )
    assert result.row_label_contradictions == []


def test_overflowing_numeric_cell_is_rejected_and_forces_non_pass_disposition():
    """Astra round-2 review, requested case: a numeric last-column cell
    genuinely majority-outside the region (TL inside, box crosses the far
    edge by more than half its own width) is correctly excluded from the
    words the row/column geometry is built from. The dropped value must be
    visible on the result (``unresolved_boundary_words``) and the table
    must never read as a fully-checked PASS: with the model's markdown
    still claiming "0.51" for that cell and no native word bound to it, the
    C4 dropped-digit signal (``native_unbound``) makes this an honest
    CONTRADICT, not a silently-accepted PASS.
    """
    from socr.tables.binding import BindingEvidence, bind, classify_binding_evidence

    region = (100.0, 60.0, 400.0, 200.0)
    # "0.51" box: x0=390 (inside), x1=440 -- 50pt wide, only 10pt (20%)
    # inside the region on x; y fully inside. Overlap fraction 0.2 < 0.5.
    overflow_cell = (390.0, 100.0, 440.0, 110.0, "0.51", 0, 1, 2)
    words = [
        (140.0, 70.0, 170.0, 80.0, "OLS", 0, 0, 0),
        (240.0, 70.0, 270.0, 80.0, "IV", 0, 0, 1),
        (115.0, 100.0, 180.0, 110.0, "Treasury", 0, 1, 0),
        (200.0, 100.0, 230.0, 110.0, "0.50", 0, 1, 1),
        overflow_cell,
    ]
    md = """
|          | OLS  | IV   |
|----------|------|------|
| Treasury | 0.50 | 0.51 |
"""
    result = bind(words, md, region=region)
    assert overflow_cell in result.boundary_words
    assert overflow_cell in result.unresolved_boundary_words, (
        "a numeric token must never be classified as confidently external prose"
    )
    assert result.fully_checked is False
    assert classify_binding_evidence(result) is not BindingEvidence.PASS


def test_centroid_exactly_on_region_boundary_old_admits_new_rejects_and_flags_unresolved():
    """The exact half-and-half edge: old closed-interval centroid test
    admitted a word whose centroid sat exactly ON the region's edge;
    strict majority-overlap (``> 0.5``, not ``>=``) rejects it. This must
    not become a new silent drop -- it is flagged unresolved."""
    from socr.tables.binding import (
        _partition_words_by_region,
        _word_majority_overlaps_region,
    )

    region = (100.0, 60.0, 400.0, 200.0)
    # x-span [380, 420]: width 40, overlap [380,400] = 20 -> frac_x = 0.5
    # exactly. y fully inside -> frac_y = 1.0. Old centroid: cx = 400.0,
    # exactly on the closed interval's rx1 -> admitted under `<=`.
    edge_word = (380.0, 100.0, 420.0, 110.0, "Edge", 0, 1, 0)

    def _old_centroid_in(word, box):
        rx0, ry0, rx1, ry1 = box
        cx, cy = (word[0] + word[2]) / 2.0, (word[1] + word[3]) / 2.0
        return rx0 <= cx <= rx1 and ry0 <= cy <= ry1

    assert _old_centroid_in(edge_word, region) is True, "fixture must sit exactly on the old edge"
    assert _word_majority_overlaps_region(edge_word, region) is False

    kept, boundary, unresolved = _partition_words_by_region([edge_word], region)
    assert edge_word not in kept
    assert edge_word in boundary
    assert edge_word in unresolved, "exact half-and-half must not be silently classed as prose"


def test_simultaneous_xy_clipping_60_percent_each_axis_is_rejected_and_unresolved():
    """Astra round-2 review, second named geometry: a word clipped 60% on
    BOTH axes independently (36% area) has its centroid inside on both
    axes -- the old centroid test would have admitted it -- but majority
    area correctly excludes it, and it must be flagged unresolved rather
    than silently treated as confidently-external prose (it is not a pure
    single-axis graze: neither axis is fully contained)."""
    from socr.tables.binding import (
        _partition_words_by_region,
        _word_axis_overlap_fractions,
        _word_majority_overlaps_region,
    )

    region = (100.0, 60.0, 400.0, 200.0)
    # x-span [340, 440]: width 100, overlap with [100,400] is [340,400] = 60
    # -> frac_x = 0.6. y-span [140, 240]: height 100, overlap with [60,200]
    # is [140,200] = 60 -> frac_y = 0.6. Area = 0.6 * 0.6 = 0.36.
    clipped = (340.0, 140.0, 440.0, 240.0, "Label", 0, 1, 0)

    frac_x, frac_y = _word_axis_overlap_fractions(clipped, region)
    assert frac_x == pytest.approx(0.6)
    assert frac_y == pytest.approx(0.6)

    def _old_centroid_in(word, box):
        rx0, ry0, rx1, ry1 = box
        cx, cy = (word[0] + word[2]) / 2.0, (word[1] + word[3]) / 2.0
        return rx0 <= cx <= rx1 and ry0 <= cy <= ry1

    assert _old_centroid_in(clipped, region) is True, "centroid inside on both axes under old rule"
    assert _word_majority_overlaps_region(clipped, region) is False

    kept, boundary, unresolved = _partition_words_by_region([clipped], region)
    assert clipped not in kept
    assert clipped in unresolved


# ---------------------------------------------------------------------------
# #601 / #624 -- candidate-row normalisation before bind()
# ---------------------------------------------------------------------------


def test_gh601_empty_spacer_row_is_dropped_and_counted():
    """Owner ruling (#601, 2026-09-08): a candidate row whose label AND
    numeric multiset are both empty is layout (a printed blank gap), not
    data. ``bind()`` must drop it and count the drop -- silently changing
    the row count under the binder is exactly what #601 exists to make
    visible.

    ``parse_grid`` itself does NOT remove the row -- ``Grid.rows`` stays
    PHYSICAL-row-indexed (the shared parser is also read by
    ``table_verdict.resolve_cell_refs``, which indexes by the row number a
    judge cell ref names; see ``test_gh601_spacer_row_does_not_shift_a_cell_ref``).
    It only records which row is a spacer, via ``spacer_row_indices``."""
    markdown = (
        "| Item | A | B |\n"
        "| --- | --- | --- |\n"
        "| Yield | 1.5 | 2.5 |\n"
        "|  |  |  |\n"
        "| Forward | 3.5 | 4.5 |\n"
    )
    grid = parse_grid(markdown)
    assert grid is not None
    assert grid.rows == (("Yield", "1.5", "2.5"), ("", "", ""), ("Forward", "3.5", "4.5"))
    assert grid.spacer_row_indices == frozenset({1})
    assert grid.spacer_rows_dropped == 1

    result = bind(
        [
            w(100, 60, 140, 70, "1.5"),
            w(100, 140, 140, 150, "3.5"),
        ],
        markdown,
    )
    assert result.candidate_spacer_rows_dropped == 1
    assert result.candidate_row_labels == ("Yield", "Forward")


def test_gh601_spacer_row_does_not_shift_a_cell_ref():
    """Reviewer-demonstrated regression, fixed: dropping the spacer row
    inside ``parse_grid`` corrupted physical-row indexing for every OTHER
    shared-parser consumer -- ``table_verdict.resolve_cell_refs`` indexes
    ``grid.rows[ref.row - 1]`` by the PHYSICAL row number a judge cell ref
    names (the same coordinate ``prompts/cell_ref_grammar.md`` describes),
    not by a row count ``bind()`` has quietly changed. A ref naming
    physical row 3 (Beta, after a spacer at physical row 2) must resolve to
    Beta's own value -- identical to what it resolved to before #601 ever
    touched this parser -- never the next real row's (Gamma's)."""
    from socr.judge.table_verdict import resolve_cell_refs

    markdown = (
        "| Item | A |\n| --- | --- |\n| Alpha | 1.0 |\n|  |  |\n| Beta | 2.0 |\n| Gamma | 3.0 |\n"
    )
    resolved = resolve_cell_refs(markdown, ["R3C2"])
    assert resolved is not None
    (value,) = resolved.values()
    assert value == "2.0"  # Beta's own value, not Gamma's


def test_gh624b_wrapped_label_merge_does_not_leak_into_cell_ref_resolution():
    """#624b's wrapped-label merge is deliberately ``bind()``-internal only
    (it needs native word geometry to prove itself; ``parse_grid`` never
    sees native words -- see ``_wrapped_label_merge_plan``). A cell ref
    naming the physical row of a would-be-merged label-only row must still
    resolve to that row's own, unmerged cells: ``resolve_cell_refs`` goes
    through ``parse_grid`` directly and must never observe a merge bind()
    only ever applies to its own working copy."""
    from socr.judge.table_verdict import resolve_cell_refs

    markdown = (
        "| Item | A |\n| --- | --- |\n| Other authorized | |\n| European currencies | 1250.0 |\n"
    )
    resolved = resolve_cell_refs(markdown, ["R1C1", "R2C1"])
    assert resolved is not None
    values = {ref.row: token for ref, token in resolved.items()}
    assert values[1] == "Other authorized"
    assert values[2] == "European currencies"


def test_gh601_control_label_only_row_is_kept_not_dropped():
    """Control from the ruling: a row with a label and no values is NOT a
    spacer -- it is a group header (#624b territory), and must survive."""
    markdown = "| Item | A | B |\n| --- | --- | --- |\n| Panel: | | |\n| Yield | 1.5 | 2.5 |\n"
    grid = parse_grid(markdown)
    assert grid is not None
    assert grid.spacer_rows_dropped == 0
    assert grid.rows[0] == ("Panel:", "", "")


def test_gh601_control_values_only_row_is_kept_not_dropped():
    """Control from the ruling: a row with values and no label is NOT a
    spacer -- an empty label with real numbers is unlabeled data, not
    layout."""
    markdown = "| Item | A | B |\n| --- | --- | --- |\n|  | 1.5 | 2.5 |\n"
    grid = parse_grid(markdown)
    assert grid is not None
    assert grid.spacer_rows_dropped == 0
    assert grid.rows == (("", "1.5", "2.5"),)


def test_gh624a_html_entities_and_leading_nbsp_stripped_from_label():
    """Owner ruling (#624a, 2026-09-08): decode HTML entities and strip
    leading whitespace runs (incl. U+00A0) from label cells at parse time,
    so the shipped label is plain text -- ``&nbsp;&nbsp;&nbsp;&nbsp;Swiss
    francs`` must parse to the bare label ``Swiss francs``."""
    markdown = (
        "| Item | A | B |\n"
        "| --- | --- | --- |\n"
        "| &nbsp;&nbsp;&nbsp;&nbsp;Swiss francs | 600.0 | 12/04/89 |\n"
    )
    grid = parse_grid(markdown)
    assert grid is not None
    assert grid.rows == (("Swiss francs", "600.0", "12/04/89"),)


def test_gh624a_shipped_text_carries_the_plain_label_via_resolve_cell_refs():
    """Scope ruling (team lead, 2026-09-08): #624a is a safe cell-level TEXT
    rewrite (same row/column count, no physical coordinate moves), unlike
    #601's drop and #624b's merge -- so it is baked into the shared
    ``Grid`` every reader of the "emitted markdown table" gets, not kept
    ``bind()``-internal. ``table_verdict.resolve_cell_refs`` -- the judge's
    own read of "the final page text" for a table -- must return the plain
    label, never the raw entity run."""
    from socr.judge.table_verdict import resolve_cell_refs

    markdown = "| Item | A |\n| --- | --- |\n| &nbsp;&nbsp;&nbsp;&nbsp;Swiss francs | 600.0 |\n"
    resolved = resolve_cell_refs(markdown, ["R1C1"])
    assert resolved is not None
    (label,) = resolved.values()
    assert label == "Swiss francs"


def test_gh624a_binder_matches_nbsp_label_against_plain_native_label():
    """Pin (implementer brief): the binder now matches ``Swiss francs``
    against native even though the candidate markdown carries literal
    ``&nbsp;`` entities in the label cell -- because normalisation runs in
    the shared candidate parser, before ``bind()``, not at assembly."""
    words = [
        w(100, 60, 200, 70, "Swiss"),
        w(205, 60, 260, 70, "francs"),
        w(300, 60, 340, 70, "600.0"),
    ]
    markdown = "| Item | A |\n| --- | --- |\n| &nbsp;&nbsp;&nbsp;&nbsp;Swiss francs | 600.0 |\n"
    result = bind(words, markdown)
    assert result.row_label_contradictions == []
    assert result.candidate_row_labels == ("Swiss francs",)


def test_gh624b_control_group_header_with_trailing_dashes_is_not_merged():
    """Owner ruling control: 'Bank for International Settlements--' stays a
    header row -- the trailing '--' positively identifies it as a group
    header, so it must NOT merge onto the child row below it.

    The merge decision needs native geometry (``_wrapped_label_merge_plan``
    runs in ``bind()``, not ``parse_grid`` -- parse_grid never sees native
    words), so this is asserted through ``bind()``, not ``parse_grid``
    directly."""
    words = [
        w(100, 60, 140, 70, "Swiss"),
        w(145, 60, 195, 70, "francs"),
        w(300, 60, 340, 70, "600.0"),
    ]
    markdown = (
        "| Item | A |\n"
        "| --- | --- |\n"
        "| Bank for International Settlements-- | |\n"
        "| Swiss francs | 600.0 |\n"
    )
    result = bind(words, markdown)
    assert result.candidate_row_labels == (
        "Bank for International Settlements--",
        "Swiss francs",
    )
    assert result.candidate_wrapped_label_merges == ()


def test_gh624b_control_601_spacer_row_is_dropped_not_merged():
    """Owner ruling control: #601's empty spacer row must be dropped, not
    merged -- and the label-only row above it ('Panel:') must not be
    treated as a wrapped label either, since its trailing ':' positively
    identifies it as a group header."""
    words = [
        w(100, 60, 140, 70, "Yield"),
        w(300, 60, 340, 70, "1.5"),
    ]
    markdown = "| Item | A |\n| --- | --- |\n| Panel: | |\n|  |  |\n| Yield | 1.5 |\n"
    result = bind(words, markdown)
    assert result.candidate_spacer_rows_dropped == 1
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Panel:", "Yield")


def test_gh601_binding_result_carries_spacer_drop_count():
    """The count must reach ``BindingResult`` -- the orchestrator's page
    audit reads it from there, not from ``parse_grid`` directly."""
    words = [
        w(100, 60, 140, 70, "1.5"),
        w(100, 90, 140, 100, "3.5"),
    ]
    markdown = "| Item | A |\n| --- | --- |\n| Yield | 1.5 |\n|  |  |\n| Forward | 3.5 |\n"
    result = bind(words, markdown)
    assert result.candidate_spacer_rows_dropped == 1


def test_gh624b_binding_result_carries_wrapped_label_merges():
    """Owner ruling (#624b, 2026-09-08): a label-only row immediately
    followed by a data row is a wrapped label -- merge with a single space.
    'Other authorized' + 'European currencies' -> one merged row, and the
    merge is counted and reflected in the row-aligned outputs
    (``candidate_row_labels``, ``row_binding``) the merge is wired ahead of.

    On the native page the source line is one physical line ('Other
    authorized European currencies 1250.0') -- the candidate model is what
    wrapped it into two markdown table rows. Native evidence proves the
    merge: the trial binding matches the candidate's numeric row to this
    one native row, whose real label is longer than 'European currencies'
    alone."""
    words = [
        w(0, 60, 40, 70, "Other"),
        w(45, 60, 95, 70, "authorized"),
        w(100, 60, 160, 70, "European"),
        w(165, 60, 260, 70, "currencies"),
        w(300, 60, 340, 70, "1250.0"),
    ]
    markdown = (
        "| Item | A |\n| --- | --- |\n| Other authorized | |\n| European currencies | 1250.0 |\n"
    )
    result = bind(words, markdown)
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)
    assert result.candidate_row_labels == ("Other authorized European currencies",)


# ---------------------------------------------------------------------------
# GH-624b round 2: font evidence for the two-baseline (native-wrapped) case
# ---------------------------------------------------------------------------

# The #624 comment's parked fixture: native prints the label across TWO
# baselines (y0=60 and y0=90), unlike the single-baseline fixture above.
# Isomorphic to a legitimate section-heading fixture on every text/geometry
# signal (measured in the parked issue comment) -- font evidence is the
# only thing that can tell them apart.
_TWO_BASELINE_WORDS = [
    w(50, 60, 100, 70, "Other"),
    w(105, 60, 165, 70, "authorized"),
    w(50, 90, 110, 100, "European"),
    w(115, 90, 175, 100, "currencies"),
    w(300, 90, 340, 100, "1250.0"),
]
_TWO_BASELINE_MARKDOWN = (
    "| Item | A |\n| --- | --- |\n| Other authorized | |\n| European currencies | 1250.0 |\n"
)


def test_gh624b_two_baseline_label_merges_when_fonts_agree():
    """Font evidence proves the wrapped-label case: both printed lines are
    the same face/size/weight, so the widened merge fires."""
    spans = [
        span(50, 60, 165, 70, "Other authorized"),
        span(50, 90, 175, 100, "European currencies"),
    ]
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN, spans=spans)
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)
    assert result.candidate_row_labels == ("Other authorized European currencies",)
    # Astra P1 (round 4): the proven merge must not manufacture its own
    # label contradiction by comparing the merged text against the native
    # DATA row's own (shorter) leaf label.
    assert result.row_label_contradictions == []


def test_gh624b_missing_font_fields_are_not_positive_evidence():
    """Astra P2 (round 4): a span carrying text/bbox but no font/size/flags
    must abstain, not fall back to an invented ('', 0, False) signature that
    a second such incomplete span could spuriously 'agree' with."""
    spans = [
        {"bbox": (50, 60, 165, 70), "text": "Other authorized"},
        {"bbox": (50, 90, 175, 100), "text": "European currencies"},
    ]
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN, spans=spans)
    assert result.candidate_wrapped_label_merges == ()


def test_gh624b_two_baseline_label_does_not_merge_when_bold_differs():
    """Font evidence rejects the merge when the first line is bold: that is
    a section heading, not a wrapped label, even though the text and
    geometry are otherwise identical to the merging case above."""
    spans = [
        span(50, 60, 165, 70, "Other authorized", bold=True),
        span(50, 90, 175, 100, "European currencies", bold=False),
    ]
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN, spans=spans)
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")


def test_gh624b_two_baseline_label_does_not_merge_when_size_differs():
    """Same as above but the discriminator is size, not weight -- a larger
    heading font over a normal child row."""
    spans = [
        span(50, 60, 165, 70, "Other authorized", size=12.0),
        span(50, 90, 175, 100, "European currencies", size=10.0),
    ]
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN, spans=spans)
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")


def test_gh624b_two_baseline_label_does_not_merge_without_spans():
    """Opt-in: with no ``spans`` argument at all, behaviour is unchanged --
    the ambiguous two-baseline case stays unmerged (today's, i.e. da40561's,
    behaviour), proving the feature is strictly additive."""
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN)
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")


# ---------------------------------------------------------------------------
# GH-692: font equality alone is not sufficient for the widened merge -- a
# genuine section heading can reuse its child's exact typeface. Same words
# as ``_TWO_BASELINE_WORDS`` above (so the joined-``row_path`` proof still
# holds and font agreement still holds), except the second baseline's own
# label starts to the right of the first by a variable amount -- the
# discriminator is indentation, tolerant of a one-em (font point size) step
# to cover extraction jitter and an ordinary hanging indent without also
# tolerating a genuine nested child.
# ---------------------------------------------------------------------------

_INDENTED_LABEL_FONT_SIZE = 10.0  # matches ``span()``'s own default size


def _indented_second_line_words(delta: float) -> list:
    return [
        w(50, 60, 100, 70, "Other"),
        w(105, 60, 165, 70, "authorized"),
        w(50 + delta, 90, 110 + delta, 100, "European"),
        w(115 + delta, 90, 175 + delta, 100, "currencies"),
        w(300, 90, 340, 100, "1250.0"),
    ]


_INDENTED_MARKDOWN = (
    "| Item | A |\n| --- | --- |\n| Other authorized | |\n| European currencies | 1250.0 |\n"
)


def _indented_second_line_spans(delta: float, size: float = _INDENTED_LABEL_FONT_SIZE) -> list:
    return [
        span(50, 60, 165, 70, "Other authorized", size=size),
        span(
            50 + delta,
            90,
            175 + delta,
            100,
            "European currencies",
            size=size,
        ),
    ]


def test_gh692_same_font_heading_with_indented_child_does_not_merge():
    """The production caller (``bind()``, with ``spans`` the way
    ``flatten_page_spans`` always supplies them): a same-font, same-text-
    shape pair that ``_wrapped_label_merge_plan``'s font-only proof would
    have widened before GH-692 must NOT merge when the second row's own
    label is indented well beyond one em -- that is a section heading with
    a nested child, not a wrapped label re-using the same stub cell. A
    dropped heading is silent native-row loss (this repo's cardinal rule),
    so this must fail red if the indent guard reverts to bare font
    equality."""
    delta = 3 * _INDENTED_LABEL_FONT_SIZE  # a full indentation column, not a hanging indent
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta),
    )
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")


def test_gh692_same_font_wrapped_label_still_merges_when_not_indented():
    """Control for the guard above, run through the same production caller:
    when the second baseline's own label starts at the same (not deeper)
    left edge as the first -- the genuinely wrapped-label shape -- font
    agreement still proves the merge. Pins the OTHER direction: the GH-692
    guard must not degrade into "never merge" and re-open #624b."""
    spans = [
        span(50, 60, 165, 70, "Other authorized"),
        span(50, 90, 175, 100, "European currencies"),
    ]
    result = bind(_TWO_BASELINE_WORDS, _TWO_BASELINE_MARKDOWN, spans=spans)
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)
    assert result.candidate_row_labels == ("Other authorized European currencies",)
    assert result.row_label_contradictions == []


def test_gh692_wrapped_label_merges_despite_subpoint_extraction_jitter():
    """Round 2 (owner measured): real extracted continuation lines of the
    SAME cell routinely differ in x0 by a fraction of a point (glyph left
    side bearing, kerning, float rounding through the extraction path). An
    exact-equality guard would refuse this legitimate merge; the one-em
    tolerance must not."""
    delta = 0.01
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta),
    )
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)


def test_gh692_wrapped_label_merges_with_hanging_indent_at_exactly_one_em():
    """Boundary, inside edge: a hanging indent of exactly one em (the
    label's own font point size) -- a standard continuation-line
    convention -- still merges. Pins the tolerance's own value, not just
    its existence."""
    delta = _INDENTED_LABEL_FONT_SIZE
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta),
    )
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)


def test_gh692_heading_indent_just_over_one_em_does_not_merge():
    """Boundary, outside edge: one hundredth of a point past the one-em
    tolerance must NOT merge -- pins the tolerance is a real boundary, not
    a guard that always widens once fonts agree."""
    delta = _INDENTED_LABEL_FONT_SIZE + 0.01
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta),
    )
    assert result.candidate_wrapped_label_merges == ()


def test_gh692_p2_unrounded_size_used_for_tolerance_merges_below_true_size():
    """GH-692 P2 (Astra, source-trace; owner confirmed by execution). The
    tolerance must measure against the label's UNROUNDED font size, not
    ``_label_font_signature``'s ``round(size)`` bucket -- reusing that
    bucket is correct for font EQUALITY but wrong for a GEOMETRIC distance.
    At size=6.49 (which rounds to 6), a delta of 6.25 is a legitimate
    hanging indent strictly inside one true em (6.25 < 6.49) but strictly
    outside the rounded bucket (6.25 > 6) -- a tolerance built on the
    rounded value refuses this merge; the fix must not."""
    delta = 6.25
    size = 6.49
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta, size=size),
    )
    assert result.candidate_wrapped_label_merges == ("Other authorized European currencies",)


def test_gh692_p2_unrounded_size_used_for_tolerance_refuses_above_true_size():
    """GH-692 P2, other direction: at size=6.51 (which rounds to 7), a delta
    of 6.75 is a genuine nested child strictly outside one true em
    (6.75 > 6.51) but strictly inside the rounded bucket (6.75 < 7) -- a
    tolerance built on the rounded value would wrongly widen this merge and
    silently drop the heading row (this repo's cardinal rule); the fix must
    refuse it."""
    delta = 6.75
    size = 6.51
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta, size=size),
    )
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")


def test_gh692_open_fork_larger_hanging_indent_does_not_merge_pending_corpus_fact():
    """GH-692, OPEN FORK -- not resolved, pinned so the next person inherits
    the measurement instead of rediscovering it.

    One em is this guard's own choice of cutoff between "hanging indent /
    extraction jitter" (tolerated) and "genuine nested child" (refused).
    Whether one em is the RIGHT cutoff for this corpus is unknown: it is
    possible for a real hanging-indent convention to exceed one em, and
    possible for a real nesting level to be one em or less. Neither
    direction is corpus-verifiable from this worktree (no access to
    `fed-01` or any other document). At a delta of two ems -- comfortably
    past today's cutoff -- the guard currently refuses the merge:

        merged (flush)             row_labels: ('Other authorized European currencies',)
        NOT merged (this fixture)  row_labels: ('Other authorized', 'European currencies')

    Both outcomes are attribution errors, not content loss (contradictions
    stay empty either way), so the module's own "a dropped row is worse
    than a missing one" rule does not settle which is correct here -- see
    docs/log/2026-09-17_692-same-font-heading-merge.md for the full
    write-up and the two candidate fixes (a same-table nesting-step
    yardstick, or a different discriminator entirely) left for the owner.
    This test pins TODAY's behaviour; it is not a claim that today's
    behaviour is the intended final answer.

    The fork is not just about small deltas: the tolerance is proportional
    to the label's OWN font size with no ceiling, so a 24pt heading gets a
    24pt tolerance and MERGES through a 12pt indent step that would read as
    an obvious nested child at body-text sizes -- see the second case below.
    That is the same open fork, not a new regression: nothing in this guard
    (or the module) currently establishes what a "genuine nesting step"
    should be relative to a large font, only relative to one em of it."""
    delta = 2 * _INDENTED_LABEL_FONT_SIZE
    result = bind(
        _indented_second_line_words(delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(delta),
    )
    assert result.candidate_wrapped_label_merges == ()
    assert result.candidate_row_labels == ("Other authorized", "European currencies")
    assert result.row_label_contradictions == []

    # Large-font case named in the docstring above: a 24pt heading's own
    # one-em tolerance is 24pt, so a 12pt nesting step -- unambiguous at
    # body-text sizes -- merges instead of refusing. Same open fork, pinned
    # at the opposite end of the font-size axis.
    large_font_delta = 12.0
    large_font_size = 24.0
    large_font_result = bind(
        _indented_second_line_words(large_font_delta),
        _INDENTED_MARKDOWN,
        spans=_indented_second_line_spans(large_font_delta, size=large_font_size),
    )
    assert large_font_result.candidate_wrapped_label_merges == (
        "Other authorized European currencies",
    )


# ---------------------------------------------------------------------------
# GH-766: an entity-encoded candidate value must not read as a false
# contradiction against a native number it actually agrees with.
# ---------------------------------------------------------------------------


def test_gh766_entity_encoded_minus_matches_native_not_contradicted():
    """Native '-1.5' and candidate '&minus;1.5' are the same value -- the
    ONLY difference is that the model emitted the HTML entity for U+2212
    instead of ASCII '-'. Before the fix, `bind()`'s equal-lane-count walk
    ran `is_numeric_token` on the RAW cell, which fails on the undecoded
    entity, so this fell straight into the "not a numeric token at all"
    branch and was reported as a `ContradictedCell` even though the values
    agree. Must be a `MatchedCell`."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "-1.5"),
    ]
    md = """
|       | Val      |
|-------|----------|
| Yield | &minus;1.5 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.contradicted_cells == []
    assert len(result.matched_cells) == 1
    assert result.matched_cells[0].value == "-1.5"


def test_gh766_entity_encoded_nbsp_matches_native_not_contradicted():
    """Same defect, different entity: a leading `&nbsp;` decoration on an
    otherwise-agreeing value must not turn a match into a contradiction."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "1.5"),
    ]
    md = """
|       | Val         |
|-------|-------------|
| Yield | &nbsp;1.5   |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.contradicted_cells == []
    assert len(result.matched_cells) == 1
    assert result.matched_cells[0].value == "1.5"


def test_gh766_entity_encoded_candidate_still_contradicts_when_genuinely_different():
    """The fix must not turn off the contradiction gate: an
    entity-decoration difference is forgiven, a VALUE difference is not.
    Native '-1.5' vs candidate '&minus;9.5' decode to different numbers and
    must still contradict -- and `ContradictedCell.model_token` must carry
    the RAW candidate cell (what the model actually wrote), not the
    normalized form the comparison used internally, consistent with how
    `UnboundCell.token` already reports raw tokens elsewhere in this
    module."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "-1.5"),
    ]
    md = """
|       | Val        |
|-------|------------|
| Yield | &minus;9.5 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is False
    assert result.matched_cells == []
    assert len(result.contradicted_cells) == 1
    bad = result.contradicted_cells[0]
    assert bad.native_token == "-1.5"
    assert bad.model_token == "&minus;9.5"


def test_gh766_entity_encoded_value_wins_salvage_dp_column_mapping():
    """Salvage-DP counterpart of the two tests above (`_best_lane_column_map`,
    binding.py ~1587): under a lane/column-count mismatch, the DP maps the
    native lane to whichever candidate column scores the most agreements.
    'Val' carries the genuine match, entity-encoded twice (rows A, C:
    ``&minus;1.5``); 'Extra' is a decoy that only coincidentally agrees
    with row B's native value. Before the fix, the entity-encoded cells
    scored zero on their raw form (`&minus;1.5` fails `is_numeric_token`),
    so Val's true score of 2 collapsed to 0 and the decoy Extra (score 1,
    from its one coincidental plain-text agreement) won the mapping
    instead -- the DP picks the WRONG column, not merely an unclaimed one.
    With the fix Val correctly outscores Extra (2 vs 1) and wins, so the
    unmapped Extra decoys are what surface as unbound, not Val."""
    words = [
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "-1.5"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "9.9"),
        w(50, 160, 90, 170, "C"),
        w(150, 160, 180, 170, "-1.5"),
    ]
    md = """
|   | Val         | Extra |
|---|-------------|-------|
| A | &minus;1.5  | 3.3   |
| B | 2.2         | 9.9   |
| C | &minus;1.5  | 3.3   |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    assert result.native_unbound == []
    model_tokens = {u.token for u in result.model_unbound}
    # Val (the genuine match) is absorbed into the mapped-pair accounting;
    # only the Extra decoy surfaces as unbound.
    assert model_tokens == {"3.3", "9.9"}
    assert result.ambiguous_count == 3


def test_gh766_entity_encoded_invented_digit_on_parent_row_is_reported():
    """Salvage-DP counterpart of `_record_inventions_on_parent_row`
    (binding.py ~1653): a parent (heading) row has no native lane tokens,
    so any numeric candidate cell under it is an INVENTED digit that must
    surface as `model_unbound`. Before the fix, an entity-encoded invented
    value (`&minus;9.9`) failed the raw `is_numeric_token` gate and was
    silently dropped -- not just misclassified, but never reported at all.
    Mirrors `test_parent_row_inventions_use_native_lane_headers_in_salvage_walk`
    but with the invented value entity-encoded."""
    words = [
        w(150, 70, 180, 80, "Alpha"),
        w(250, 70, 280, 80, "Beta"),
        w(350, 70, 380, 80, "Gamma"),
        w(50, 100, 100, 110, "Panel"),
        w(105, 100, 115, 110, "A"),
        w(50, 130, 90, 140, "Total"),
        w(150, 130, 180, 140, "10.0"),
        w(250, 130, 280, 140, "20.0"),
        w(350, 130, 380, 140, "30.0"),
    ]
    md = """
|         | Beta        | Gamma |
|---------|-------------|-------|
| Panel A | &minus;9.9  | 8.8   |
| Total   | 20.0        | 30.0  |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    unbound = {(u.token, u.col_path) for u in result.model_unbound}
    assert unbound == {("&minus;9.9", ("Beta",)), ("8.8", ("Gamma",))}


# ---------------------------------------------------------------------------
# GH-770: an entity-encoded INVENTED value must still be surfaced as
# model_unbound -- the fabrication signal must not disappear just because
# the model wrote the HTML entity instead of ASCII.
# ---------------------------------------------------------------------------


def test_gh770_entity_encoded_invented_row_surfaces_as_model_unbound():
    """A 'Ghost' row has no native counterpart at all, so `_bind_rows` cannot
    anchor it to anything and it falls into the unbound-candidate-row walk
    (binding.py ~2085). Before the fix that site tested `is_numeric_token`
    on the RAW cell, so an entity-encoded invention (`&minus;7.7`) silently
    vanished instead of surfacing as `model_unbound` -- the worst case the
    project's 'wrong number is worse than missing' rule describes."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "1.5"),
    ]
    md = """
|       | Val         |
|-------|-------------|
| Yield | 1.5         |
| Ghost | &minus;7.7  |
"""
    result = bind(words, md)
    assert result.matched_cells and result.matched_cells[0].value == "1.5"
    unbound = {(u.row_path, u.token) for u in result.model_unbound}
    assert unbound == {(("Ghost",), "&minus;7.7")}


def test_gh770_entity_encoded_invented_unmapped_column_surfaces_as_model_unbound():
    """Column-mismatch counterpart: 'Extra' has no native lane at all, so
    under the salvage walk it is never a candidate for `lane_to_col` and
    falls into the unmapped-column walk (binding.py ~2179). Before the fix
    that site tested the raw cell, so the entity-encoded invention
    (`&minus;5.5` / `&minus;6.6`) never became an `UnboundCell` -- it was
    absent from every collection, not merely unclassified."""
    words = [
        w(150, 70, 180, 80, "Alpha"),
        w(250, 70, 280, 80, "Beta"),
        w(350, 70, 380, 80, "Gamma"),
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "1.1"),
        w(250, 100, 280, 110, "2.1"),
        w(350, 100, 380, 110, "3.1"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "1.2"),
        w(250, 130, 280, 140, "2.2"),
        w(350, 130, 380, 140, "3.2"),
    ]
    md = """
|   | Alpha | Beta | Gamma | Extra |
|---|-------|------|-------|-------|
| A | 1.1   | 2.1  | 3.1   | &minus;5.5 |
| B | 1.2   | 2.2  | 3.2   | &minus;6.6 |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    assert result.native_unbound == []
    unbound = {(u.row_path, u.token) for u in result.model_unbound}
    assert unbound == {(("A",), "&minus;5.5"), (("B",), "&minus;6.6")}


def test_gh770_entity_encoded_mapped_lane_still_counts_as_ambiguous():
    """The lower-severity site (binding.py ~2159): under the salvage walk, a
    mapped lane with no value in THIS row's native tokens is 'known
    geometry, not confidently convictable either way' when its candidate
    cell is numeric -- counted in `ambiguous_count`. Row A has no native
    word under 'Beta', so this is the exact shape the site guards. Before
    the fix the entity-encoded cell (`&minus;9.9`) failed the raw test and
    this uncertainty went uncounted instead of flagged."""
    words = [
        w(150, 70, 180, 80, "Alpha"),
        w(250, 70, 280, 80, "Beta"),
        w(350, 70, 380, 80, "Gamma"),
        w(50, 100, 90, 110, "A"),
        w(150, 100, 180, 110, "1.1"),
        w(350, 100, 380, 110, "3.1"),
        w(50, 130, 90, 140, "B"),
        w(150, 130, 180, 140, "1.2"),
        w(250, 130, 280, 140, "2.2"),
        w(350, 130, 380, 140, "3.2"),
    ]
    md = """
|   | Alpha | Beta        | Gamma | Extra |
|---|-------|-------------|-------|-------|
| A | 1.1   | &minus;9.9  | 3.1   | 5.5   |
| B | 1.2   | 2.2         | 3.2   | 6.6   |
"""
    result = bind(words, md)
    assert result.column_binding_unverifiable is True
    # Without the fix this is 5 -- the entity-encoded Beta cell in row A
    # fails the raw gate and contributes nothing to ambiguous_count.
    assert result.ambiguous_count == 6


def test_gh770_genuinely_nonnumeric_cell_still_not_reported_as_invention():
    """The fix must not make the detector trigger-happy: a candidate cell
    that is NOT a number even after decoding (plain prose) must not surface
    as model_unbound at any of the three GH-770 sites."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "1.5"),
    ]
    md = """
|       | Val   |
|-------|-------|
| Yield | 1.5   |
| Notes | &nbsp;see appendix |
"""
    result = bind(words, md)
    assert result.model_unbound == []


# ---------------------------------------------------------------------------
# GH-768: an all-entity-encoded candidate column must be recognised as data
# and reach `bind()`'s comparison, not be silently projected away before any
# check runs.
# ---------------------------------------------------------------------------


def test_gh768_entity_encoded_column_recognised_alongside_plain_numeric_column():
    """Mixed shape (the common, silent one): 'Val' is entity-encoded in
    every row while 'P' and 'Q' are plain numeric. Before the fix,
    `_candidate_data_column_indices` tested the raw cell, so 'Val' never
    scored width and `data_columns == (1, 2)` -- excluding it. The call-site
    empty-case fallback (binding.py ~1908) only fires when NO data column is
    found at all, so it does NOT rescue this shape: 'Val' is dropped from
    the projected grid before `bind()` compares anything. With the fix, all
    three columns reach comparison and match their native counterparts."""
    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 180, 110, "1.5"),
        w(250, 100, 280, 110, "9.9"),
        w(350, 100, 380, 110, "-2.5"),
        w(50, 130, 90, 140, "Forward"),
        w(150, 130, 180, 140, "3.5"),
        w(250, 130, 280, 140, "8.8"),
        w(350, 130, 380, 140, "-4.5"),
    ]
    md = """
| Item    | P   | Q   | Val         |
|---------|-----|-----|-------------|
| Yield   | 1.5 | 9.9 | &minus;2.5  |
| Forward | 3.5 | 8.8 | &minus;4.5  |
"""
    grid = parse_grid(md)
    assert _candidate_data_column_indices(grid) == (1, 2, 3)

    result = bind(words, md)
    matched_values = {m.value for m in result.matched_cells}
    assert matched_values == {"1.5", "9.9", "-2.5", "3.5", "8.8", "-4.5"}
    assert result.contradicted_cells == []
    assert result.model_unbound == []
    assert result.native_unbound == []


def test_gh768_single_entity_column_shape_unchanged_by_the_fix():
    """The other shape from the issue: the entity-encoded column is the
    ONLY candidate data column. Before the fix this hit the empty-case
    fallback (`data_columns == ()` -> unprojected `candidate_grid` used
    directly) and worked by accident. With the fix the column is directly
    recognised (`data_columns == (1,)`), and because it is the sole column
    the projection is a no-op -- so the projected rows are identical either
    way. Pinning both to guard against the fix changing this shape's
    observable behaviour."""
    md = """
| Item    | Val         |
|---------|-------------|
| Yield   | &minus;2.5  |
| Forward | &minus;4.5  |
"""
    grid = parse_grid(md)
    assert _candidate_data_column_indices(grid) == (1,)
    projected = _project_candidate_data_columns(grid)
    assert (
        projected.rows
        == grid.rows
        == (
            ("Yield", "&minus;2.5"),
            ("Forward", "&minus;4.5"),
        )
    )


def test_gh768_genuinely_nonnumeric_column_still_excluded():
    """The narrowing must not be turned off: a column of plain prose (not a
    number even once decoded) must still be excluded from the data columns,
    entity-decoding or not."""
    md = """
| Item    | P   | Note        |
|---------|-----|-------------|
| Yield   | 1.5 | see below   |
| Forward | 3.5 | flagged     |
"""
    grid = parse_grid(md)
    assert _candidate_data_column_indices(grid) == (1,)


def test_gh768_empty_case_fallback_still_reachable_after_the_fix():
    """The team lead asked whether the 1908 empty-case fallback is now dead
    code for every shape, since decoding rescues the single-entity-column
    case that used to be its only known trigger. It is not dead: a candidate
    table with NO numeric column in ANY row -- every column stays prose even
    once decoded -- still makes `_candidate_data_column_indices` return `()`,
    so `bind()`'s `if not candidate_data_columns:` branch still fires. Pinned
    at both layers: the helper directly, and a full `bind()` call that must
    not crash and must report no content on either side (there IS none)."""
    md = """
| Item    | Note        |
|---------|-------------|
| Yield   | see below   |
| Forward | flagged     |
"""
    grid = parse_grid(md)
    assert _candidate_data_column_indices(grid) == ()

    words = [
        w(50, 100, 90, 110, "Yield"),
        w(150, 100, 250, 110, "see below"),
        w(50, 130, 90, 140, "Forward"),
        w(150, 130, 250, 140, "flagged"),
    ]
    result = bind(words, md)
    assert result.matched_cells == []
    assert result.model_unbound == []
    assert result.native_unbound == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_gh862_rounding_tear_across_adjacent_keys_still_heals():
    """GH-862 control: the GH-600 fold must still DO something.

    Both guards added for GH-862 are refusals, so a test suite made only of
    refusals is satisfied by deleting the fold outright. This fixture is the
    shape the fold exists for -- a printed line whose trailing word was torn
    into the next integer band key by ``round(y0)``, x-disjoint from the
    rest of the line, and a strict minority of the line's words. It must end
    up in ONE band. Every refusal test below is only meaningful while this
    one passes.
    """
    from socr.tables.binding import _assign_bands

    line = [
        (50, 100, 90, 112, "Label", 0, 0, 0),
        (95, 100, 130, 112, "1.0", 0, 0, 1),
        (135, 100, 170, 112, "2.0", 0, 0, 2),
    ]
    torn_half = [(175, 101, 210, 113, "3.0", 0, 0, 3)]
    centers, y_to_band = _assign_bands(line + torn_half)
    assert len(centers) == 1
    assert y_to_band[100] == y_to_band[101]


@pytest.mark.parametrize("emission", ["tear-first", "row-first", "by-x"])
def test_gh862_union_composition_does_not_bridge_two_rows(emission):
    """GH-862 (1): the fold's x-guard was evaluated against the destination
    group as it STARTED, not as it had BECOME, so a third group could bridge
    two rows the pairwise guard refuses.

    RowA is three words in x [50, 170]. The torn half T is one word in
    x [175, 210] -- x-disjoint from RowA, so it folds in legitimately. RowB
    is two words in x [175, 250]: it x-OVERLAPS T but not RowA, and it is a
    strict minority against RowA's three words. Under the pre-GH-862 guard
    RowB was compared only against RowA's own three words, found disjoint,
    and unioned -- collapsing two numeric rows into one band through T.

    Three emission orders are exercised because the unions accumulate while
    the loop iterates: a guard that only inspects the destination's original
    words refuses whichever fold happens to come SECOND, which means the
    same page collapses either RowB or the tear depending on word order.
    Order must not decide which rows survive, so the partition has to come
    out the same however the extractor happened to emit the words.
    """
    from socr.tables.binding import _assign_bands

    row_a = [
        (50, 100, 90, 112, "RowA", 0, 0, 0),
        (95, 100, 130, 112, "1.0", 0, 0, 1),
        (135, 100, 170, 112, "2.0", 0, 0, 2),
    ]
    torn_half = [(175, 101, 210, 113, "3.0", 0, 0, 3)]
    row_b = [
        (175, 108, 210, 120, "4.0", 0, 0, 4),
        (215, 108, 250, 120, "5.0", 0, 0, 5),
    ]
    if emission == "tear-first":
        words = row_a + torn_half + row_b
    elif emission == "row-first":
        words = row_a + row_b + torn_half
    else:
        # Extraction order is not guaranteed to be either of the above;
        # sorting by x mixes the three groups together.
        words = sorted(row_a + torn_half + row_b, key=lambda w: w[0])

    centers, y_to_band = _assign_bands(words)

    # RowA and RowB are different printed rows and must stay apart ...
    assert y_to_band[100] != y_to_band[108]
    # ... while the torn half stays with the line it was torn from.
    assert y_to_band[101] == y_to_band[100]
    assert len(centers) == 2


def test_gh862_x_disjoint_unequal_stacked_rows_do_not_merge():
    """GH-862 (2): two stacked rows that happen NOT to overlap in x.

    The GH-600 guard rested on "two stacked table rows each have their own
    label lane and value lane and so overlap in x". That is an observation
    about the corpus, not an invariant: a row whose only content sits on the
    left and a row whose only content sits on the right are stacked rows
    that are x-disjoint. With shared line identity, a y-overlap and a word
    count of 3 against 2, every other guard passes and the two rows merge --
    a row collapse with no tear anywhere in the fixture.

    What refuses it is the band keys being 8 apart. ``round(y0)`` can only
    tear one printed line into ADJACENT integer keys, so a wider gap is two
    lines by construction.
    """
    from socr.tables.binding import _assign_bands

    words = [
        (50, 100, 90, 112, "RowA", 0, 0, 0),
        (95, 100, 130, 112, "1.0", 0, 0, 1),
        (135, 100, 170, 112, "2.0", 0, 0, 2),
        (175, 108, 210, 120, "3.0", 0, 0, 3),
        (215, 108, 250, 120, "4.0", 0, 0, 4),
    ]
    centers, y_to_band = _assign_bands(words)
    assert len(centers) == 2
    assert y_to_band[100] != y_to_band[108]


def test_gh862_equal_size_single_word_groups_x_disjoint_do_not_merge():
    """GH-862 soft: pin the word-count majority rule on its own.

    ``test_gh600_equal_size_groups_sharing_line_identity_do_not_merge`` uses
    a fixture whose groups x-OVERLAP, so the x-guard alone keeps them apart
    and the majority rule is never the thing being tested. Here the two
    groups are one word each and x-DISJOINT -- every other guard passes, and
    only "fold into a STRICTLY larger group" refuses the merge.

    Refusing is the intended behaviour even though a two-word line torn in
    half looks exactly like this: with neither side in the majority there is
    no evidence which group is the line and which is the fragment, and a
    wrong merge outranks a missed heal in this corpus.
    """
    from socr.tables.binding import _assign_bands

    words = [
        (50, 100, 90, 112, "Label", 0, 0, 0),
        (175, 108, 210, 120, "1.0", 0, 0, 1),
    ]
    centers, y_to_band = _assign_bands(words)
    assert len(centers) == 2
    assert y_to_band[100] != y_to_band[108]


def test_gh862_multi_word_span_tear_across_adjacent_keys_still_heals() -> None:
    """A styled run torn by round() heals even though the fragment is MULTI-word.

    PyMuPDF jitters tops per SPAN, not per word, so a rounding tear does not
    always leave a single stray word behind: a styled run straddling the ``.5``
    boundary tears whole. Restricting the fold to lone words (the first GH-862
    attempt) refused exactly this shape, losing a genuine GH-600 heal. The
    shipped rule lets a multi-word group fold across an ADJACENT key -- 1 being
    the quantum of ``round(y0)`` -- which is the widest span a rounding tear
    can produce.

    Control: the same words with the second half displaced by a real vertical
    gap instead of a rounding jitter must NOT fold, so this test cannot be
    satisfied by removing the adjacency restriction.
    """
    from socr.tables.binding import _assign_bands

    torn = [
        (50.0, 100.46, 68.0, 110.21, "Real", 4, 7, 0),
        (70.0, 100.46, 88.0, 110.21, "GDP", 4, 7, 1),
        (90.0, 100.46, 100.0, 110.21, "growth", 4, 7, 2),
        (102.0, 100.46, 108.0, 110.21, "3", 4, 7, 3),
        (110.0, 100.54, 148.0, 110.29, "percent", 4, 7, 4),
        (150.0, 100.54, 162.0, 110.29, "by", 4, 7, 5),
        (164.0, 100.54, 190.0, 110.29, "2012", 4, 7, 6),
    ]
    # Same words, but the second half sits a real row-gap lower: keys 100 and
    # 108, seven apart, which round() cannot produce from one printed line.
    stacked = [w if w[1] < 100.5 else (w[0], 107.6, w[2], 117.4, *w[4:]) for w in torn]

    centers_torn, _ = _assign_bands(torn)
    centers_stacked, _ = _assign_bands(stacked)

    assert len(centers_torn) == 1, f"a multi-word rounding tear was left torn: {centers_torn!r}"
    assert len(centers_stacked) == 2, (
        f"two rows a full gap apart were folded into one band: {centers_stacked!r}"
    )


def test_binding_reexports_split_implementations():
    from socr.tables import binding, binding_geometry, grid_parser, region_scope, row_column_align

    assert binding.Grid is grid_parser.Grid
    assert binding.parse_grid is grid_parser.parse_grid
    assert binding.build_column_header_paths is binding_geometry.build_column_header_paths
    assert binding._partition_words_by_region is region_scope._partition_words_by_region
    assert binding._best_lane_column_map is row_column_align._best_lane_column_map
