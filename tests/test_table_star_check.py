"""Significance stars of a model-read table against the page's text layer (``tables.star_check``).

The pipeline tests run the same document twice and assert the DIFFERENCE the check makes."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

pytest.importorskip("fitz")

import fitz  # noqa: E402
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
from socr.core.document import DocumentHandle  # noqa: E402
from socr.core.marks import UNVERIFIED_TABLE_MARK_RE, star_mismatch_table_mark  # noqa: E402
from socr.core.result import FailureMode, PageOutput, PageStatus  # noqa: E402
from socr.core.state import DocumentState  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402
from socr.tables.row_binding_check import (  # noqa: E402
    RowBindingResult,
    TableOutcome,
    check_page_row_binding,
)
from socr.tables.star_check import (  # noqa: E402
    block_star_mismatches,
    cell_numbers,
    layer_numbers,
    star_mismatches,
    table_numbers,
)

PRINTED = [
    ("Real GDP", ["1.1**", "2.2", "3.3*"]),
    ("Final sales", ["4.4***", "5.5", "6.6"]),
    ("Priv. dom. final purchases", ["7.7", "8.8", "9.9*"]),
    ("Net exports", ["-1.5", "2.5**", "3.5"]),
]


def _with(value: str, new: str):
    return [(label, [new if v == value else v for v in vals]) for label, vals in PRINTED]


def test_loaded_source_is_this_checkout():
    import socr

    assert Path(socr.__file__).is_relative_to(Path(__file__).resolve().parents[1])


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("5.3**", [("5.3", 2)]),
        ("6.4 **", [("6.4", 2)]),
        ("5.3\\*\\*", [("5.3", 2)]),
        ("$5.3^{***}$", [("5.3", 3)]),
        ("$5.3^{\\ast\\ast}$", [("5.3", 2)]),
        ("5.3<sup>*</sup>", [("5.3", 1)]),
        ("5.3\u2217\u2217", [("5.3", 2)]),
        ("**5.3**", [("5.3", 0)]),
        ("*5.3*", [("5.3", 0)]),
        ("**5.3***", [("5.3", 1)]),
        ("**5.3\\*\\***", [("5.3", 2)]),
        ("(0.5)**", [("-0.5", 2)]),
        ("5.3**<br>(2.1)", [("5.3", 2), ("-2.1", 0)]),
        ("0.745 **(0.349)**", []),  # emphasis or stars: undecidable
        ("Yes", []),
    ],
)
def test_cell_numbers(cell, expected):
    assert cell_numbers(cell) == expected


def test_the_label_column_is_not_a_value():
    assert table_numbers("| 1998* | 5.3* |\n|---|---|\n| 2** | 6.4 |") == [("5.3", 1), ("6.4", 0)]


def _w(x0, x1, text, y0=100.0, y1=110.0):
    return (x0, y0, x1, y1, text, 0, 0, 0)


def test_detached_stars_join_the_number_on_their_left_however_far():
    words = [_w(10, 30, "5.3"), _w(70, 80, "**"), _w(90, 110, "6.4"), _w(10, 30, "7.1", 112, 122)]
    assert layer_numbers(words) == [("5.3", 2), ("6.4", 0), ("7.1", 0)]


def test_stars_after_a_word_are_not_a_number_s():
    words = [_w(10, 30, "5.3"), _w(35, 60, "Model"), _w(61, 66, "*")]
    assert layer_numbers(words) == [("5.3", 0)]


def test_stars_cut_off_by_the_box_edge_still_count():
    words = [_w(10, 30, "5.3"), _w(31, 39, "**"), _w(10, 30, "9.9*", 300, 310)]
    assert layer_numbers(words, (0, 90, 30, 120)) == [("5.3", 2)]


def _pairs(found):
    return [(m.value, m.printed, m.shipped, m.native) for m in found]


@pytest.mark.parametrize(
    "shipped, native, expected",
    [
        ([("5.3", 3)], [("5.3", 2)], [("5.3", "5.3", (3,), (2,))]),  # inflated
        ([("6.4", 0)], [("6.4", 2)], [("6.4", "6.4", (0,), (2,))]),  # dropped
        ([("5.3", 2)], [("5.3", 2)], []),
        ([("5.3", 2)], [("5.3", 0), ("1.0", 1)], [("5.3", "5.3", (2,), (0,))]),  # invented
        ([("5.3", 2)], [("5.3", 0)], []),  # the layer shows no star at all: no evidence
        ([("5.3", 2)], [("5.4", 2)], []),  # a misread number is another check's finding
        ([("5.3", 0), ("5.3", 2)], [("5.3", 2)], []),  # more copies than printed: same
        ([("5.3", 0)], [("5.3", 0), ("5.3", 2)], []),  # an unstarred copy is printed
        # Greenwood et al. (2022) p. 33: the first star read as a digit
        ([("91.24", 2)], [("91.2", 3)], [("91.24", "91.2", (2,), (3,))]),
        ([("91.2", 3), ("91.24", 2)], [("91.2", 3)], []),  # the printed copy is accounted for
        ([("91.24", 2)], [("91.24", 2), ("91.2", 3)], []),  # the page prints it
        ([("124", 0)], [("12", 1)], []),  # whole numbers: not evidence
    ],
)
def test_star_mismatches(shipped, native, expected):
    assert _pairs(star_mismatches(shipped, native)) == expected


def test_blocks_without_their_own_box_are_compared_together_and_blamed_apart():
    blocks = ["| a | b |\n|---|---|\n| x | 5.3** |", "| a | b |\n|---|---|\n| y | 5.3*** |"]
    words = [_w(10, 30, "5.3**"), _w(10, 30, "5.3**", 200, 210)]
    first, second = block_star_mismatches(blocks, words, [], None)
    assert first == () and _pairs(second) == [("5.3", "5.3", (2, 3), (2, 2))]


@pytest.mark.parametrize("rotation", [0, 90])
def test_a_bound_table_with_wrong_stars_is_unverifiable(rotation):
    page = build_page(PRINTED, rotation)
    (clean,), _ = check_page_row_binding(page, md(PRINTED))
    (wrong,), rot = check_page_row_binding(page, md(_with("1.1**", "1.1***")))
    assert rot == rotation
    assert clean.outcome is TableOutcome.BOUND and clean.stars == ()
    assert wrong.outcome is TableOutcome.UNVERIFIABLE
    assert _pairs(wrong.stars) == [("1.1", "1.1", (3,), (2,))]


def test_wrong_stars_never_soften_a_contradicted_table():
    page = build_page(PRINTED, 0)
    rows = _with("1.1**", "1.1***")
    rows[1], rows[2] = (rows[2][0], rows[1][1]), (rows[1][0], rows[2][1])  # labels swapped
    (res,), _ = check_page_row_binding(page, md(rows))
    assert res.outcome is TableOutcome.CONTRADICTED and res.stars


MARK = star_mismatch_table_mark(
    1, [{"value": "1.1", "printed": "1.1", "shipped_stars": [3], "printed_stars": [2]}]
)


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("layer_judges_rows", [True, False])
def test_wrong_stars_mark_the_shipped_table_on_every_surface(tmp_path, rotation, layer_judges_rows):
    """*layer_judges_rows* False: the classifier doubts the layer's characters, so the row-label
    check may not run on it; the star comparison still does (Greenwood et al. 2022 p. 33)."""
    rows = _with("1.1**", "1.1***")
    kw = dict(native=PRINTED, classifier_refuses=True, spacing_alone=layer_judges_rows)
    _, _, _, on, pdf = _run(tmp_path, rows, rotation, check_runs=True, out_name="on", **kw)
    _, _, _, off, _ = _run(
        tmp_path, rows, rotation, check_runs=False, out_name="off", pdf=pdf, **kw
    )
    assert _fragment(on).count(MARK) == 1 and MARK not in _fragment(off)
    assert _assembled(on).count(MARK) == 1
    assert "| Real GDP | 1.1*** | 2.2 | 3.3* |" in _fragment(on)  # marked, never withheld
    side = _sidecar(on)
    assert side["winning_output"]["status"] == PageStatus.WARNING.value
    assert side["row_binding"]["p1-t0"]["stars"] == [
        {"value": "1.1", "printed": "1.1", "shipped_stars": [3], "printed_stars": [2]}
    ]
    (event,) = _events(on, TABLE_ROW_BINDING_UNVERIFIABLE_KIND)
    assert "significance stars" in event["detail"]
    (trace,) = [e for e in side["checks"] if e["check"] == "row_binding"]
    assert trace["result"] == "UNKNOWN" and "significance stars" in trace["reason"]


@pytest.mark.parametrize("layer_judges_rows", [True, False])
def test_right_stars_change_nothing(tmp_path, layer_judges_rows):
    kw = dict(native=PRINTED, classifier_refuses=True, spacing_alone=layer_judges_rows)
    _, _, _, on, pdf = _run(tmp_path, PRINTED, 0, check_runs=True, out_name="on", **kw)
    _, _, _, off, _ = _run(tmp_path, PRINTED, 0, check_runs=False, out_name="off", pdf=pdf, **kw)
    assert _fragment(on) == _fragment(off) and _assembled(on) == _assembled(off)
    assert bool(_sidecar(on).get("row_binding")) is layer_judges_rows


def test_the_mark_is_a_table_mark_and_survives_a_restore(tmp_path):
    kw = dict(native=PRINTED, classifier_refuses=True, spacing_alone=True)
    pipeline, _, state, out, pdf = _run(
        tmp_path, _with("2.5**", "2.5"), 0, check_runs=True, out_name="out", **kw
    )
    assert UNVERIFIED_TABLE_MARK_RE.search(MARK)
    resumed = DocumentState(handle=DocumentHandle(path=pdf, page_count=1))
    resumed.pages[1] = copy.deepcopy(state.pages[1])
    UnifiedPipeline.rollback_row_binding_page_state(resumed, 1, resumed.pages[1])
    assert pipeline._flush_page_sidecar(state, 1, out, terminal=True) is not None
    page = PageOutput(page_num=1, text="x", status=PageStatus.SUCCESS, engine="qwen")
    pipeline._restore_terminal_page_state(resumed, 1, page, out)
    ps = resumed.pages[1]
    assert ps.row_binding["p1-t0"]["stars"][0]["printed_stars"] == [2]
    assert ps.row_binding_unverifiable_tables == [0]


@pytest.mark.parametrize("stars_differ", [False, True])
def test_the_ladder_s_acceptance_does_not_cover_wrong_stars(tmp_path, monkeypatch, stars_differ):
    pipeline, state, bo, _rung = _run_ladder_accept(tmp_path)
    stars = tuple(star_mismatches([("5.3", 3)], [("5.3", 2)])) if stars_differ else ()
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **k: True)
    monkeypatch.setattr(
        "socr.tables.row_binding_check.check_page_row_binding",
        lambda *a, **k: ([RowBindingResult(TableOutcome.UNVERIFIABLE, (), stars)], 0),
    )
    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)
    marked = state.pages[1].table_ladder_disposition is FailureMode.TABLE_UNVERIFIED
    assert marked is stars_differ


def test_a_disputed_table_shows_its_star_errors_beside_the_dispute():
    from types import SimpleNamespace

    from socr.core.finalization import _apply_unverified_table_mark
    from socr.core.marks import DISPUTED_TABLE_MARK_RE
    from socr.tables.star_check import mismatch_dicts

    stars = mismatch_dicts(tuple(star_mismatches([("1.1", 3)], [("1.1", 2)])))

    def marked(record):
        page = SimpleNamespace(
            page_num=1,
            unchecked_table_kind="disputed",
            unchecked_table_values="1.1",
            row_binding={"p1-t0": record},
            row_binding_unverifiable_tables=[0],
            row_binding_table_count=1,
        )
        out = PageOutput(page_num=1, text=md(PRINTED), status=PageStatus.WARNING, engine="qwen")
        first = _apply_unverified_table_mark(out, page)
        assert _apply_unverified_table_mark(first, page).text == first.text
        assert len(DISPUTED_TABLE_MARK_RE.findall(first.text)) == 1
        return first.text

    assert MARK in marked({"table_index": 0, "stars": stars})
    assert MARK not in marked({"table_index": 0})


def test_overprinted_words_count_once():
    """Faux bold paints a word twice in place; both copies of the stars joined one number."""
    words = [_w(10, 30, "5.3"), _w(10, 30, "5.3"), _w(31, 39, "**"), _w(31.2, 39.2, "**")]
    assert layer_numbers(words) == [("5.3", 2)]


def test_wrong_stars_do_not_weaken_a_dispute(tmp_path, monkeypatch):
    """Through the real check: a disputed page keeps its stronger mark and gains the star mark."""
    from socr.core.finalization import _apply_unverified_table_mark
    from socr.core.marks import DISPUTED_TABLE_MARK_RE

    pipeline, state, bo, _rung = _run_ladder_accept(tmp_path)
    ps = state.pages[1]
    ps.unchecked_table_kind, ps.unchecked_table_values = "disputed", "5.3"
    stars = tuple(star_mismatches([("5.3", 3)], [("5.3", 2)]))
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda ps, out, page=None: page is None)
    monkeypatch.setattr(
        "socr.tables.row_binding_check.check_page_stars_only",
        lambda *a, **k: [RowBindingResult(TableOutcome.UNVERIFIABLE, (), stars)],
    )
    assert pipeline._run_row_binding_check(state, 1, ps, bo, bo)
    assert ps.unchecked_table_kind == "disputed"
    text = _apply_unverified_table_mark(bo, ps).text
    assert DISPUTED_TABLE_MARK_RE.search(text) and "significance stars" in text
