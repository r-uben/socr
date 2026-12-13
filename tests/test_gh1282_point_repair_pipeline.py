"""#1282 at ``process()``: the point-repair step's effect on a shipped page, as DIFFERENCES.

Every pair of arms runs the same pipeline on the same synthetic PDF with the same fake model
output; the control arm replaces ``UnifiedPipeline._repair_dropped_points`` with a no-op, so the
only thing that changes between arms is whether the step runs.  No absolute status is pinned:
provider-dependent machinery may legitimately move it (CLAUDE.md, the no-provider trap).  The
helper ``_run`` pins ``primary_engine``, ``local_engine`` and ``enabled_engines`` and patches
``_available_engines_for_agentic``.

The control-arm tests run in both provider states.  With the ladder, the arms differ exactly by
the repair.  With an EMPTY ladder (what CI would see if the patch were missing) no model reads the
page, the step has no model table to act on, and the arms must be identical.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fitz")

from test_gh1267_row_binding_check import LINE_PITCH, ROTATIONS, V0, build_page, md  # noqa: E402
from test_gh1267_row_binding_pipeline import (  # noqa: E402
    _assembled,
    _events,
    _fragment,
    _run,
    _sidecar,
)

from socr.core.born_digital import BornDigitalDetector  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402


KIND = "table_point_repaired"
NATIVE = [
    ("Real GDP", ["1.1", "2.2", "3.3"]),
    ("Net exports", ["-.7", "1.5", "2.5"]),
    ("Exports", ["2.1", "2.2", "2.3"]),
    ("Imports", ["3.1", "3.2", "3.3"]),
]
# the model dropped the point of -.7; the rest is faithful
DROPPED = [NATIVE[0], ("Net exports", ["-7", "1.5", "2.5"]), NATIVE[2], NATIVE[3]]
# the same page plus a label slip, so the page stays marked in BOTH arms
SLIPPED = [*DROPPED[:3], ("Imxorts", NATIVE[3][1])]
# the model displaced the values one label down AND dropped a point: CONTRADICTED
DISPLACED = [
    NATIVE[0],
    ("Net exports", []),
    ("Exports", ["-7", "1.5", "2.5"]),
    ("", NATIVE[2][1]),
    NATIVE[3],
]


def _noop(self, state, page_num, ps, bo):
    ps.point_repairs = {}
    return 0


# The control-arm tests run with the provider ladder and with an empty one (CLAUDE.md: pin a
# difference, parametrised over both provider states).
PROVIDER_STATES = pytest.mark.parametrize("providers", [True, False], ids=["ladder", "no_ladder"])


def _pair(tmp_path, rows, rotation, providers=True, **kw):
    kw = dict(kw, providers=providers)
    _, _, st_on, on, pdf = _run(
        tmp_path, rows, rotation, check_runs=True, out_name="on", native=NATIVE, **kw
    )
    with patch.object(UnifiedPipeline, "_repair_dropped_points", _noop):
        _, _, st_off, off, _ = _run(
            tmp_path, rows, rotation, check_runs=True, out_name="off", pdf=pdf, native=NATIVE, **kw
        )
    return (on, st_on), (off, st_off)


def _assert_identical_arms(on, off):
    """Empty ladder: no model reads the page, so the step has nothing to repair.  The two arms
    write the same files, every Markdown file byte-identical, the same sidecar apart from timings,
    and neither records a repair."""
    files_on = sorted(p.relative_to(on) for p in on.rglob("*") if p.is_file())
    files_off = sorted(p.relative_to(off) for p in off.rglob("*") if p.is_file())
    assert files_on == files_off
    for rel in files_on:
        if rel.suffix == ".md":
            assert (on / rel).read_bytes() == (off / rel).read_bytes(), rel
    side_on, side_off = _sidecar(on), _sidecar(off)
    side_on.pop("timings_s", None)
    side_off.pop("timings_s", None)
    assert side_on == side_off
    assert _events(on, KIND) == _events(off, KIND) == []


def _without_text_layer_marks(text: str) -> str:
    """*text* without the paragraphs of the NUMBER checks' page marks (``text_layer_numbers=``,
    ``text_layer_drops=``): the marks the repair itself removes.  The #1294 words mark is kept,
    so a difference in it between arms is a real defect, not noise."""
    blocks = text.split("\n\n")
    return "\n\n".join(
        b for b in blocks if "text_layer_numbers=" not in b and "text_layer_drops=" not in b
    )


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_step_changes_exactly_the_repaired_cell_and_adds_its_event(
    tmp_path, rotation, providers
):
    (on, st_on), (off, st_off) = _pair(tmp_path, SLIPPED, rotation, providers)
    if not providers:
        _assert_identical_arms(on, off)
        return
    frag_on, frag_off = _fragment(on), _fragment(off)
    assert "| -7 |" in frag_off and "| -7 |" not in frag_on
    assert "| -.7 |" in frag_on and "| -.7 |" not in frag_off
    # the difference is that cell and the two text-layer marks it caused, nothing else: the page
    # stays marked for its other (slipped) row in BOTH arms
    assert _without_text_layer_marks(frag_off).replace("| -7 |", "| -.7 |") == frag_on
    assert "text_layer_numbers=FAIL" in frag_off and "text_layer_numbers" not in frag_on
    assert "row binding not verified" in frag_on and "row binding not verified" in frag_off
    assert _without_text_layer_marks(_assembled(off)).replace("| -7 |", "| -.7 |") == _assembled(on)
    # the sidecar's winning output is the repaired text, so a resume replays the repaired bytes
    win_on = _sidecar(on)["winning_output"]["text"]
    win_off = _sidecar(off)["winning_output"]["text"]
    assert _without_text_layer_marks(win_off).replace("| -7 |", "| -.7 |") == win_on
    # the event: only in the enabled arm, with the evidence
    assert _events(off, KIND) == []
    (event,) = _events(on, KIND)
    assert event["data"]["table_id"] == "p1-t0"
    (row,) = event["data"]["rows"]
    assert (row["label"], row["old"], row["new"]) == ("Net exports", "-7", "-.7")
    # the sidecar's row-binding record carries the same evidence
    assert _sidecar(on)["row_binding"]["p1-t0"]["repairs"] == event["data"]["rows"]
    assert "repairs" not in _sidecar(off)["row_binding"]["p1-t0"]

    # and the repaired row is BOUND in the enabled arm, UNVERIFIABLE in the control
    def row_verdicts(out):
        rec = _sidecar(out)["row_binding"]["p1-t0"]
        return {r["shipped_label"]: r["verdict"] for r in rec["rows"]}

    assert "Net exports" in row_verdicts(off) and "Net exports" not in row_verdicts(on)


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_clean_page_is_untouched_by_the_step(tmp_path, rotation, providers):
    (on, _), (off, _) = _pair(tmp_path, NATIVE, rotation, providers)
    if not providers:
        _assert_identical_arms(on, off)
        return
    assert _fragment(on) == _fragment(off)
    assert _assembled(on) == _assembled(off)
    assert _events(on, KIND) == []
    assert "repairs" not in _sidecar(on).get("row_binding", {}).get("p1-t0", {})


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_contradicted_table_is_withheld_with_its_text_unrepaired(tmp_path, rotation, providers):
    """Owner ruling: nothing derived from the text layer reaches the re-read's input."""
    (on, _), (off, _) = _pair(tmp_path, DISPLACED, rotation, providers)
    if not providers:
        _assert_identical_arms(on, off)
        return
    assert _events(on, KIND) == []
    rec_on = _sidecar(on)["row_binding"]["p1-t0"]
    rec_off = _sidecar(off)["row_binding"]["p1-t0"]
    assert rec_on["outcome"] == rec_off["outcome"] == "contradicted"
    assert rec_on["withheld_markdown"] == rec_off["withheld_markdown"]
    assert "| -7 |" in rec_on["withheld_markdown"] and "-.7" not in rec_on["withheld_markdown"]
    assert "repairs" not in rec_on
    assert _fragment(on) == _fragment(off)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_second_run_reaches_the_page_ledger_and_reproduces_the_repaired_page(tmp_path, rotation):
    """The document-level gate would skip the whole document and the second run would never
    look at the page (the first version of this test was vacuous that way).  The root index is
    removed, so the page loop runs and the per-page ledger (`_load_terminal_page`) is consulted.

    A repaired page keeps its row-binding mark (no repair lifts one), so it is not SUCCESS and the
    ledger sends it back to be read again: the second run repairs it again.  What is pinned: the
    ledger was consulted, and the repair is deterministic and not doubled (same bytes, one event)."""
    from ocr_output_contract import RootIndex

    kw = dict(native=NATIVE)
    _, _, _, out, pdf = _run(tmp_path, DROPPED, rotation, check_runs=True, out_name="out", **kw)
    frag, doc, win = _fragment(out), _assembled(out), _sidecar(out)["winning_output"]["text"]
    ev = _events(out, KIND)
    assert len(ev) == 1 and "| -.7 |" in frag
    Path(RootIndex(out).path).unlink()
    ledger = {"calls": 0, "loaded": []}
    original = UnifiedPipeline._load_terminal_page

    def _spy(self, *a, **k):
        ledger["calls"] += 1
        got = original(self, *a, **k)
        ledger["loaded"].append(got is not None)
        return got

    with patch.object(UnifiedPipeline, "_load_terminal_page", _spy):
        _run(tmp_path, DROPPED, rotation, check_runs=True, out_name="out", pdf=pdf, **kw)
    assert ledger["calls"] > 0  # the second run really consulted the per-page ledger
    assert not any(ledger["loaded"])  # a marked page is read again, never skip-and-kept
    assert _fragment(out) == frag
    assert _assembled(out) == doc
    assert _sidecar(out)["winning_output"]["text"] == win
    assert _events(out, KIND) == ev


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_page_level_restore_replays_the_event_and_the_evidence(tmp_path, rotation):
    """`_restore_terminal_page_state` (what a resumed page goes through) brings back the
    `table_point_repaired` event exactly once, and the repair evidence in the row-binding record.
    The resumed page starts from a FRESH PageState, as a resume does: handing it the live run's
    state would already carry the evidence, and the restore would not be tested (review, 7a)."""
    from socr.core.document import DocumentHandle
    from socr.core.result import PageOutput, PageStatus
    from socr.core.state import DocumentState, PageState

    pipeline, _, state, out_dir, pdf = _run(
        tmp_path, DROPPED, rotation, check_runs=True, out_name="out", native=NATIVE
    )
    fragment = _fragment(out_dir)
    assert pipeline._flush_page_sidecar(state, 1, out_dir, terminal=True) is not None
    resumed = DocumentState(handle=DocumentHandle(path=pdf, page_count=1))
    resumed.pages[1] = PageState(page_num=1)
    assert not resumed.pages[1].row_binding  # nothing to find unless the restore brings it
    restored = PageOutput(
        page_num=1, text=fragment, status=PageStatus.SUCCESS, engine="qwen", audit_passed=True
    )
    pipeline._restore_terminal_page_state(resumed, 1, restored, out_dir)
    replayed = [e for e in resumed.events if e.page_num == 1 and e.kind == KIND]
    assert len(replayed) == 1
    assert replayed[0].data == _events(out_dir, KIND)[0]["data"]
    assert resumed.pages[1].row_binding["p1-t0"]["repairs"] == replayed[0].data["rows"]


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_suspect_layer_keeps_no_restored_row_binding(tmp_path, rotation):
    """Resume pin for the page_ledger gap: `_restore_terminal_page_state` reads
    ``page_ledger.layer_is_admissible_evidence`` (L2010-2070), not the
    orchestrator's copy -- so a fresh `_run` can never prove that patch live.
    Under a suspect layer the restored row-binding record and its event are
    withheld; removing this patch restores them."""
    from socr.core.document import DocumentHandle
    from socr.core.result import PageOutput, PageStatus
    from socr.core.state import DocumentState, PageState

    pipeline, _, state, out_dir, pdf = _run(
        tmp_path, DROPPED, rotation, check_runs=True, out_name="out", native=NATIVE
    )
    fragment = _fragment(out_dir)
    assert pipeline._flush_page_sidecar(state, 1, out_dir, terminal=True) is not None
    resumed = DocumentState(handle=DocumentHandle(path=pdf, page_count=1))
    resumed.pages[1] = PageState(page_num=1)
    restored = PageOutput(
        page_num=1, text=fragment, status=PageStatus.SUCCESS, engine="qwen", audit_passed=True
    )
    with patch("socr.pipeline.page_ledger.layer_is_admissible_evidence", lambda ps: False):
        pipeline._restore_terminal_page_state(resumed, 1, restored, out_dir)
    assert resumed.pages[1].row_binding == {}
    assert resumed.pages[1].native_cell_binding == {}


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_repair_lifts_no_mark_even_when_every_row_now_binds(tmp_path, rotation, providers):
    """Ruling 2: the ladder judged the unrepaired bytes, so the shipped text is not the judged
    text.  DROPPED binds completely after the repair; the page keeps its row-binding mark and status."""
    (on, st_on), (off, st_off) = _pair(tmp_path, DROPPED, rotation, providers)
    if not providers:
        _assert_identical_arms(on, off)
        return
    assert "| -.7 |" in _fragment(on) and "| -7 |" in _fragment(off)
    for out in (on, off):
        assert "row binding not verified" in _fragment(out)
        assert len(_events(out, "table_row_binding_unverifiable")) == 1
    side_on, side_off = _sidecar(on), _sidecar(off)
    for key in ("status", "failure_mode", "table_ladder_disposition"):
        assert side_on[key] == side_off[key], key
    rec = side_on["row_binding"]["p1-t0"]
    assert rec["outcome"] == side_off["row_binding"]["p1-t0"]["outcome"] == "unverifiable"
    assert (
        rec["rows"] == [] and rec["repairs"]
    )  # every row binds; the record still says unverifiable
    assert side_on["row_binding_unverifiable_tables"] == [0]


T1_NATIVE = [("Wages", ["5.1", "-.2", "5.3"]), ("Prices", ["6.1", "6.2", "6.3"])]
T1_SHIPPED = [("Wages", ["5.1", "-2", "5.3"]), ("Prices", ["6.1", "6.2", "6.3"])]


def _two_tables(tmp_path, rotation, t0_rows, name, providers=True, pdf=None):
    """Two boxed tables on one page: t0 as *t0_rows*, t1 carrying a dropped point.

    The synthetic page has no ruled boxes, so ``locate_tables`` finds none and both blocks would
    scan the whole page: the shared-region refusal (review fix B) then repairs nothing.  The
    repair is handed the regions the pipeline passes when ``locate_tables`` finds one box per
    table."""
    from test_gh1282_point_repair_review_fixes import one_box_per_table

    markdown = md(t0_rows) + "\nProse between the tables.\n\n" + md(T1_SHIPPED)
    bands = [(V0 - 10, V0 + 3.5 * LINE_PITCH), (V0 + 3.5 * LINE_PITCH, V0 + 6 * LINE_PITCH)]
    with one_box_per_table(rotation, bands):
        return _run(
            tmp_path,
            None,
            rotation,
            check_runs=True,
            out_name=name,
            native=[*NATIVE, *T1_NATIVE],
            markdown=markdown,
            providers=providers,
            pdf=pdf,
        )


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_repair_on_a_withheld_page_leaves_no_event_and_no_evidence(tmp_path, rotation, providers):
    """Shipping boundary: t0 is CONTRADICTED, so the row-binding policy withholds EVERY table on
    the page, t1's repaired cell included.  The arms differ in t0 only (displaced vs faithful).
    Withheld: the fragment carries neither reading of t1's cell, and no event or evidence says a
    repair happened.  Control: t1's repair ships, and its event and evidence are recorded."""
    _, _, _, held, pdf = _two_tables(tmp_path, rotation, DISPLACED, "held", providers)
    _, _, _, ctrl, _ = _two_tables(tmp_path, rotation, NATIVE, "ctrl", providers, pdf=pdf)
    if not providers:
        assert _events(held, KIND) == _events(ctrl, KIND) == []
        return
    # control: t0 binds, the repair of t1 ships and is recorded, by table, once
    assert "| -.2 |" in _fragment(ctrl)
    (event,) = _events(ctrl, KIND)
    assert event["data"]["table_id"] == "p1-t1"
    side = _sidecar(ctrl)["row_binding"]
    assert [(r["old"], r["new"]) for r in side["p1-t1"]["repairs"]] == [("-2", "-.2")]
    assert "repairs" not in side["p1-t0"]
    # withheld: t0 contradicted (its reading untouched), the page ships the failure marker
    side = _sidecar(held)["row_binding"]
    assert side["p1-t0"]["outcome"] == "contradicted"
    assert side["p1-t0"]["withheld_markdown"] == md(DISPLACED).rstrip("\n")
    assert "-.2" not in _fragment(held) and "| -2 |" not in _fragment(held)
    assert not [f for f in held.rglob("*.md") if "-.2" in f.read_text()]
    assert _events(held, KIND) == []
    assert all("repairs" not in rec for rec in side.values())
    # the shared-region refusal, at process(): with no box per table nothing is repaired at all
    _, _, _, shared, _ = _run(
        tmp_path,
        None,
        rotation,
        check_runs=True,
        out_name="shared",
        pdf=pdf,
        native=[*NATIVE, *T1_NATIVE],
        markdown=md(NATIVE) + "\nProse between the tables.\n\n" + md(T1_SHIPPED),
    )
    assert all("repairs" not in rec for rec in _sidecar(shared)["row_binding"].values())
    assert _events(shared, KIND) == []


@PROVIDER_STATES
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_page_whose_layer_may_not_judge_gets_no_repair_and_no_event(
    tmp_path, rotation, providers
):
    """The check's own guard: a layer refused for more than spacing is not evidence."""
    (on, _), (off, _) = _pair(
        tmp_path, SLIPPED, rotation, providers, classifier_refuses=True, spacing_alone=False
    )
    if not providers:
        _assert_identical_arms(on, off)
        return
    assert _fragment(on) == _fragment(off)
    assert _events(on, KIND) == []


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_suspect_prior_ocr_layer_gets_no_repair_and_no_event(tmp_path, rotation):
    from socr.core import state as state_mod

    with (
        patch.object(state_mod, "layer_is_admissible_evidence", lambda ps: False),
        patch("socr.pipeline.orchestrator.layer_is_admissible_evidence", lambda ps: False),
    ):
        _, _, _, out, _ = _run(
            tmp_path, SLIPPED, rotation, check_runs=True, out_name="out", native=NATIVE
        )
    assert _events(out, KIND) == []
    assert "| -7 |" in _fragment(out)


def test_the_repair_and_the_check_share_one_guard():
    """Drift guard: both steps call the one predicate (the repair must never touch a page the
    check would not judge)."""
    import inspect

    check = inspect.getsource(UnifiedPipeline._run_row_binding_check)
    repair = inspect.getsource(UnifiedPipeline._repair_dropped_points)
    assert check.count("self._row_binding_applies(") == 2
    assert repair.count("self._row_binding_applies(") == 2
    assert (
        "layer_is_admissible_evidence" not in check and "layer_is_admissible_evidence" not in repair
    )
