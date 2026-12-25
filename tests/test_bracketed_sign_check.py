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
from test_triforce2_table_verification import (  # noqa: E402
    _bo,
    _make_pipeline,
    _make_state,
    _pass_verdict,
    _QueueRung,
)

from socr.core.audit_kinds import TABLE_ROW_BINDING_UNVERIFIABLE_KIND  # noqa: E402
from socr.core.marks import UNVERIFIED_TABLE_MARK_RE  # noqa: E402
from socr.core.result import FailureMode  # noqa: E402
from socr.judge.table_ladder import RungResult  # noqa: E402
from socr.tables.row_binding_check import (  # noqa: E402
    BRACKET_SIGN_REASON,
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
        ("(-0.84)", "[(0.84)](https://example.com/note-1)"),
        ("(0.84)", "&#40;-0.84&#41;"),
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
        ("(0.84)", "\\(-0.84\\)"),  # the brackets belong to the math delimiters
        ("(0.84)", "[-0.84](https://example.com/note)"),  # ... or to a link
        ("(0.84)", "[(0.84)](https://example.com/note-1)"),  # the dash is the link's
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
        (result,), _ = check_page_row_binding(page, in_order)
        marked = any(r.reason.startswith(BRACKET_SIGN_REASON) for r in result.rows)
        assert marked is (value != "(0.84)")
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


def _after_a_judge_accept(tmp_path, monkeypatch, printed, markdown):
    """The page state once a judge accepted the reading and the REAL row check ran after it."""
    pdf = tmp_path / "t.pdf"
    build_page(printed, 0).parent.save(str(pdf))
    pipeline, state, bo = _make_pipeline(), _make_state(pdf), _bo(markdown)
    rung = _QueueRung([RungResult(rung="fake1", ok=True, verdict=_pass_verdict("high"))])
    pipeline._run_table_judge_gate(state, 1, state.pages[1], bo, [rung])
    assert rung.calls and state.pages[1].table_ladder_disposition is None
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **k: True)
    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)
    return state.pages[1]


@pytest.mark.parametrize("case", ["bound", "starred_label", "wrapped_label", "header_row"])
def test_a_judge_s_accept_does_not_lift_the_mark(tmp_path, monkeypatch, case):
    """Except for "bound", the row is UNVERIFIABLE for its label as well, a doubt the judge's
    accept does settle: the wrong sign must not hide behind it."""

    def disposition(value: str):
        printed, read = _rows("(0.84)"), _rows(value)
        if case == "header_row":
            printed = [printed[1], printed[0], *printed[2:]]
            read = [read[1], read[0], *read[2:]]
        if case in ("starred_label", "header_row"):
            printed = [(f"{n}*" if n == "Net flow" else n, v) for n, v in printed]
        elif case == "wrapped_label":
            printed[1:2] = [("Net", []), ("flow", printed[1][1])]
        text = md(read)
        if case == "header_row":
            header, *body = read
            text = md(body, "| " + " | ".join([header[0], *header[1]]) + " |")
        out = tmp_path / value.strip("()")
        out.mkdir()
        return _after_a_judge_accept(out, monkeypatch, printed, text).table_ladder_disposition

    assert disposition("(0.84)") is None
    assert disposition("(-0.84)") is FailureMode.TABLE_UNVERIFIED


def test_lines_that_print_both_signs_are_ambiguous_not_a_contradiction():
    twin = ("Net flow", ["(-0.84)", "(10.74)", "(-3.16)"])
    page = build_page([*_rows("(0.84)")[:2], twin, *_rows("(0.84)")[2:]], 0)
    (result,), _ = check_page_row_binding(page, md(_rows("(0.84)")))
    assert result.outcome is TableOutcome.UNVERIFIABLE
    (row,) = [r for r in result.rows if r.verdict is not RowVerdict.BOUND]
    assert not row.reason.startswith(BRACKET_SIGN_REASON) and "different signs" in row.reason


def test_a_wrong_sign_never_softens_a_contradicted_table():
    """Both convicted rows carry a wrong sign, so nothing else keeps the table contradicted."""

    def table(first: str, second: str, swap: bool = False):
        flow, size = ("Net flow", [first, "(10.74)", "1.5"]), ("Size", [second, "(8.21)", "2.5"])
        if swap:
            flow, size = (size[0], flow[1]), (flow[0], size[1])
        return [("Market", ["0.93", "0.20", "-0.06"]), flow, size]

    page = build_page(table("(0.84)", "(0.37)"), 0)
    for first, second in (("(0.84)", "(0.37)"), ("(-0.84)", "(-0.37)")):
        (result,), _ = check_page_row_binding(page, md(table(first, second, swap=True)))
        assert result.outcome is TableOutcome.CONTRADICTED


def test_one_unlabelled_value_is_not_a_contradiction():
    printed = [*_rows("(0.84)"), ("Alpha", ["(1.99)"])]
    read = [*_rows("(0.84)"), ("Other", ["(-1.99)"])]
    (result,), _ = check_page_row_binding(build_page(printed, 0), md(read))
    (row,) = [r for r in result.rows if r.verdict is not RowVerdict.BOUND]
    assert not row.reason.startswith(BRACKET_SIGN_REASON)
