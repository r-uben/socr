"""A minus inside brackets must agree with the page's text layer.

Carhart (1997) p. 8 prints the t-statistic ``(0.84)``; qwen3-vl read ``(-0.84)``.  Brackets were
taken for a minus on both sides, so the two were equal and the row was BOUND."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fitz")

from test_gh1267_row_binding_check import build_page, md  # noqa: E402
from test_gh1267_row_binding_pipeline import (  # noqa: E402
    _assembled,
    _events,
    _fragment,
    _no_words_check,  # noqa: F401  (autouse: these stub readings carry only the table)
    _run,
    _sidecar,
)
from test_triforce2_table_verification import _run_ladder_accept  # noqa: E402

from socr.core.audit_kinds import TABLE_ROW_BINDING_UNVERIFIABLE_KIND  # noqa: E402
from socr.core.marks import UNVERIFIED_TABLE_MARK_RE  # noqa: E402
from socr.core.result import FailureMode  # noqa: E402
from socr.tables.row_binding_check import (  # noqa: E402
    BRACKET_SIGN_REASON,
    RowBindingResult,
    RowEvidence,
    RowVerdict,
    TableOutcome,
    check_page_row_binding,
    propose_page_point_repairs,
)


def _rows(first: str, second: str = "(-3.16)"):
    return [
        ("Market", ["0.93", "0.20", "-0.06"]),
        ("Net flow", [first, "(10.74)", second]),
        ("Momentum", ["0.89", "0.56", "-0.05"]),
        ("Size", ["1.11", "2.22", "3.33"]),
    ]


def _check(printed: str, read: str, rotation: int = 0):
    (result,), _ = check_page_row_binding(build_page(_rows(printed), rotation), md(_rows(read)))
    return result


def test_loaded_source_is_this_checkout():
    import socr

    assert Path(socr.__file__).is_relative_to(Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize(
    "printed, read",
    [
        ("(0.84)", "(-0.84)"),
        ("(-0.84)", "(0.84)"),
        ("(0.84)", "$(-0.84)$"),
        ("(0.84)", "(−0.84)**"),
    ],
)
def test_a_minus_on_one_side_only_marks_the_row(printed, read, rotation):
    assert _check(printed, printed, rotation).outcome is TableOutcome.BOUND
    result = _check(printed, read, rotation)
    assert result.outcome is TableOutcome.UNVERIFIABLE  # marked, never withheld
    (row,) = [r for r in result.rows if r.verdict is not RowVerdict.BOUND]
    assert row.shipped_label == "Net flow" and row.reason.startswith(BRACKET_SIGN_REASON)


@pytest.mark.parametrize(
    "printed, read",
    [
        ("(0.84)", "-0.84"),  # accounting negative: brackets on one side only are notation
        ("-0.84", "(0.84)"),
        ("(-0.84)", "-0.84"),
        ("(-0.84)", "(−0.84)"),  # another minus glyph
        ("(-0.84)", "(&minus;0.84)"),
        ("(-0.84)", "$(-0.84)$"),
    ],
)
def test_notation_still_binds(printed, read):
    assert _check(printed, read).outcome is TableOutcome.BOUND


def test_a_header_position_row_is_checked_too():
    rows = _rows("(0.84)")
    body = [rows[0], *rows[2:]]
    page = build_page([rows[1], *body], 0)
    good = "| Net flow | (0.84) | (10.74) | (-3.16) |"
    (same,), _ = check_page_row_binding(page, md(body, good))
    (wrong,), _ = check_page_row_binding(page, md(body, good.replace("(0.84)", "(-0.84)")))
    assert same.outcome is TableOutcome.BOUND
    assert wrong.outcome is TableOutcome.UNVERIFIABLE


def test_a_marked_row_does_not_let_a_repair_break_the_order():
    """A marked row is no longer BOUND, so it stops anchoring the reading order of a point repair;
    the repair of a row shipped on the wrong side of it must stay refused all the same."""
    printed = [
        ("Market", ["0.93", "0.20", "-0.06"]),
        ("Net flow", ["(0.84)", "(10.74)", "(-3.16)"]),
        ("Momentum", ["0.8", "0.56", "-0.05"]),
    ]
    broken = ("Momentum", ["8", "0.56", "-0.05"])
    page = build_page(printed, 0)
    for value in ("(0.84)", "(-0.84)"):
        flow = ("Net flow", [value, "(10.74)", "(-3.16)"])
        in_order = md([printed[0], flow, broken])
        assert propose_page_point_repairs(page, in_order)[1]
        out_of_order = md([printed[0], broken, flow])
        assert not propose_page_point_repairs(page, out_of_order)[1]


def test_the_shipped_table_is_marked_and_the_row_is_recorded(tmp_path):
    kw = dict(native=_rows("(0.84)"), classifier_refuses=True, spacing_alone=True)
    _, _, _, bad, _ = _run(tmp_path, _rows("(-0.84)"), 0, check_runs=True, out_name="bad", **kw)
    _, _, _, good, _ = _run(tmp_path, _rows("(0.84)"), 0, check_runs=True, out_name="good", **kw)
    for text in (_fragment, _assembled):
        assert UNVERIFIED_TABLE_MARK_RE.search(text(bad))
        assert not UNVERIFIED_TABLE_MARK_RE.search(text(good))
    assert "| Net flow | (-0.84) |" in _fragment(bad)  # the reading ships as it was read
    (row,) = _sidecar(bad)["row_binding"]["p1-t0"]["rows"]
    assert "(-0.84) read, (0.84) printed" in row["reason"]
    assert len(_events(bad, TABLE_ROW_BINDING_UNVERIFIABLE_KIND)) == 1
    assert not _events(good, TABLE_ROW_BINDING_UNVERIFIABLE_KIND)


@pytest.mark.parametrize("sign_differs", [False, True])
def test_the_ladder_s_acceptance_does_not_cover_a_wrong_sign(tmp_path, monkeypatch, sign_differs):
    pipeline, state, bo, _rung = _run_ladder_accept(tmp_path)
    reason = f"{BRACKET_SIGN_REASON}: x" if sign_differs else "no native line carries these values"
    row = RowEvidence(2, RowVerdict.UNVERIFIABLE, reason, "a", "a", ("(1)",), 1)
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **k: True)
    monkeypatch.setattr(
        "socr.tables.row_binding_check.check_page_row_binding",
        lambda *a, **k: ([RowBindingResult(TableOutcome.UNVERIFIABLE, (row,))], 0),
    )
    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)
    marked = state.pages[1].table_ladder_disposition is FailureMode.TABLE_UNVERIFIED
    assert marked is sign_differs
