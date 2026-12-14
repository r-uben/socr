"""GH-560 / GH-563: a terminal that cannot be retried must not say it is retryable.

The 2026-09-03 live two-rung smoke found table ``p4-t0`` ending
``TABLE_UNVERIFIED`` with an EMPTY ``rung_trail`` and ``witness_scope: "none"``
-- no rung ever ran, because no witness could be prepared. The audit event, the
document note and the CLI summary all described it as "infra problem, retryable
on resume". Nothing retries it: the P1 latch correctly does not fire for a
no-witness terminal (there is no unavailable rung to wait for), so the document
is skipped on resume and the promise is empty.

Pinned as the DIFFERENCE #560 asks for -- a no-witness terminal against a
genuine rung outage -- because the two are only worth separating if they still
read differently.

One correction to the ticket's own pin. It says "empty ``rung_trail`` => that
wording". An empty trail is not sufficient: the witness located/none split is
what actually tells apart a table nobody could send (never retryable) from
one that was sent to an empty rung list.

Latch semantics are untouched, as the ticket requires, and so are the assemble
buckets and the page disposition -- this is wording, and a ``retryable: False``
marker so consumers need not re-derive it.

GH-581 correction: a witness that WAS located but handed an empty ``rungs``
list (``test_a_located_witness_with_no_rung_...``, below) produces no
``RungResult`` at all, so the P1 latch structurally cannot fire for it either
-- an empty ``rungs`` list is a configuration fact (strict_local, or no CLI
found), not a transient outage the next identical call would resolve. #560's
original docstring called this case "a genuine rung outage" and asserted it
keeps the retryable wording; #581 found that assumption was the SAME empty
promise #560 itself was filed against, just for a different non-latching
cause (GH-581's default-branch fix makes "retryable on resume" conditional
on the page's own latch, and this case never sets it). The test below is
renamed and re-pinned to the corrected behaviour: "not retryable", not
silently dropped from the note either -- see the ``not_retryable`` bucket in
``_unverified_wording_split``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

fitz = pytest.importorskip("fitz")

from socr.core.config import EngineType, PipelineConfig  # noqa: E402
from socr.core.document import DocumentHandle  # noqa: E402
from socr.core.result import FailureMode, PageOutput, PageStatus  # noqa: E402
from socr.core.state import DocumentState  # noqa: E402
from socr.judge.table_verdict import TABLE_LADDER_UNVERIFIED_KIND  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402
from socr.tables.witness import TableWitness, WitnessScope, WitnessStatus  # noqa: E402

_TABLE_MD = "| a | b |\n| --- | --- |\n| 1 | 2 |\n"


def _pipeline() -> UnifiedPipeline:
    return UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            quiet=True,
            table_judge_ladder=True,
        )
    )


def _borderless_pdf(tmp_path: Path) -> Path:
    """No ruled boxes, so witness location fails and no crop is produced."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pdf = tmp_path / "borderless.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for i in range(6):
        page.insert_text((72, 100 + i * 16), "a b 1 2 plain prose with no rules", fontsize=10)
    doc.save(str(pdf))
    doc.close()
    return pdf


def _ruled_pdf(tmp_path: Path) -> Path:
    """One ruled box, so a witness IS located and gets a crop."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pdf = tmp_path / "ruled.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(72, 100, 500, 260), color=(0, 0, 0), width=1.2)
    page.draw_line(fitz.Point(72, 140), fitz.Point(500, 140))
    page.draw_line(fitz.Point(280, 100), fitz.Point(280, 260))
    page.insert_text((90, 130), "a", fontsize=10)
    page.insert_text((300, 130), "b", fontsize=10)
    page.insert_text((90, 200), "1", fontsize=10)
    page.insert_text((300, 200), "2", fontsize=10)
    doc.save(str(pdf))
    doc.close()
    return pdf


def _state(pdf: Path) -> tuple[DocumentState, PageOutput]:
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    out = PageOutput(
        page_num=1,
        text=_TABLE_MD,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=True,
    )
    state.pages[1].attempts.append(out)
    state.pages[1].best_output = out
    return state, out


def _run(pdf: Path, rungs: list) -> DocumentState:
    pipeline = _pipeline()
    state, out = _state(pdf)
    pipeline._run_table_judge_gate(state, 1, state.pages[1], out, rungs)
    return state


class _StubWitnessCtx:
    def __init__(self, witnesses: list[TableWitness]) -> None:
        self._witnesses = witnesses

    def __enter__(self):
        return self._witnesses

    def __exit__(self, *a):
        return False


def _run_unwitnessed(tmp_path: Path, rungs: list) -> DocumentState:
    """Triforce #2: a borderless page is now judged on the page image, so
    it no longer makes a ``no_witness`` terminal. Stub a genuinely
    crop-less witness (MISSING + NONE, e.g. a failed page render) to keep
    measuring the no-witness wording."""
    pipeline = _pipeline()
    pdf_path = _ruled_pdf(tmp_path / "stubbed")
    state, out = _state(pdf_path)
    witnesses = [
        TableWitness(
            table_id="p1-t0",
            page_num=1,
            block_index=0,
            markdown=_TABLE_MD,
            status=WitnessStatus.MISSING,
            scope=WitnessScope.NONE,
        )
    ]
    with patch(
        "socr.tables.witness.prepare_table_witnesses",
        return_value=_StubWitnessCtx(witnesses),
    ):
        pipeline._run_table_judge_gate(state, 1, state.pages[1], out, rungs)
    return state


def _unverified_event(state: DocumentState):
    events = [e for e in state.events if getattr(e, "kind", "") == TABLE_LADDER_UNVERIFIED_KIND]
    assert len(events) == 1, f"expected one unverified terminal, got {events}"
    return events[0]


def test_a_witness_with_no_crop_is_not_called_retryable(tmp_path: Path) -> None:
    """The bug: no rung ran, no witness existed, and the record promised a retry."""
    state = _run_unwitnessed(tmp_path / "b", [])

    event = _unverified_event(state)
    assert event.data["rung_trail"] == [], "a rung ran; this is not the no-witness case"
    assert event.data["witness_scope"] == "none"
    assert "retryable on resume" not in event.detail, (
        f"the no-witness terminal still promises a retry: {event.detail}"
    )
    assert "no table witness could be prepared" in event.detail
    assert event.data.get("retryable") is False


def test_a_located_witness_with_no_rungs_is_not_retryable(tmp_path: Path) -> None:
    """The difference control, and the GH-581 correction to #560's stated pin.

    An empty ``rung_trail`` alone does NOT mean unwitnessed -- the witness IS
    located and gets a crop here, unlike the borderless case above. But handing
    the ladder an empty ``rungs`` list produces no ``RungResult`` at all, so the
    P1 latch structurally cannot fire for it: this is a configuration fact
    (strict_local, or no CLI found), not a transient outage a later run
    resolves on its own. #560's original pin called this "a genuine rung
    outage" and kept the retryable wording; GH-581 found that was the same
    empty promise #560 itself was filed against.
    """
    state = _run(_ruled_pdf(tmp_path / "r"), [])

    event = _unverified_event(state)
    assert event.data["rung_trail"] == [], "no rung ran; this is the empty-ladder case"
    assert event.data["witness_scope"] != "none", (
        "the witness was not located, so this test is measuring the no-witness "
        "case again rather than the empty-ladder case it claims to"
    )
    assert event.data["latched"] is False, "an empty rungs list must never latch"
    assert "retryable on resume" not in event.detail, (
        f"an unlatched terminal still promises a retry: {event.detail}"
    )
    assert event.data.get("retryable") is not False, (
        "this is the witnessed case, not the unwitnessed one"
    )


def test_the_document_note_separates_the_two(tmp_path: Path) -> None:
    """The note is what the CLI prints verbatim as ``result.error``, so an
    operator reads this sentence and decides whether to re-run."""
    pipeline = _pipeline()

    unwitnessed = _run_unwitnessed(tmp_path / "nb", [])
    note = pipeline._table_judge_ladder_note(unwitnessed)
    assert note is not None, "a TABLE_UNVERIFIED page produced no document note"
    assert "no table witness could be prepared" in note
    assert "retryable on resume" not in note, f"the note still promises a retry: {note}"

    # GH-581: an empty-ladder witnessed terminal never latches either, so the
    # note must name it "not retryable" -- and still name it, not drop it.
    unlatched = _run(_ruled_pdf(tmp_path / "nr"), [])
    unlatched_note = pipeline._table_judge_ladder_note(unlatched)
    assert unlatched_note is not None
    assert "retryable on resume" not in unlatched_note, (
        f"an unlatched terminal kept the retryable wording in the note: {unlatched_note}"
    )
    assert "not retryable" in unlatched_note, (
        f"the unlatched terminal vanished from the note instead of being named: {unlatched_note}"
    )


def test_a_page_holding_both_kinds_reports_both(tmp_path: Path) -> None:
    """cubic P2 on #562. A page can hold an unwitnessed table beside one whose
    rung was down. Reporting only the first would tell an operator not to bother
    re-running a page half of which a re-run repairs -- the same lie #560 is
    about, pointing the other way.

    The page is in BOTH sentences, because both are true of it.
    """
    from socr.core.audit_log import AuditEvent

    pipeline = _pipeline()
    state = _run_unwitnessed(tmp_path / "mb", [])
    event = _unverified_event(state)
    assert event.data.get("retryable") is False

    # The second table on the same page: located, its rung unavailable. That is
    # an unverified terminal with no `retryable` marker, exactly as the gate
    # writes one.
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_UNVERIFIED_KIND,
            engine="qwen",
            detail="table p1-t1 unverified by the judge ladder (infra problem, retryable on resume)",
            data={"table_id": "p1-t1", "rung_trail": [], "witness_scope": "located"},
        )
    )

    note = pipeline._table_judge_ladder_note(state)
    assert note is not None
    assert "no table witness could be prepared" in note, (
        f"the unwitnessed half vanished from the note: {note}"
    )
    assert "retryable on resume" in note, f"the retryable half vanished from the note: {note}"
    assert note.count("page(s) 1") == 2, (
        f"page 1 holds both kinds and must appear in both sentences: {note}"
    )


def test_the_disposition_and_the_latch_are_untouched(tmp_path: Path) -> None:
    """#560 asks for wording only. If this fix moved the page out of
    TABLE_UNVERIFIED, or started latching a no-witness terminal, it would be
    changing document status and resume behaviour under cover of a rewording."""
    unwitnessed = _run_unwitnessed(tmp_path / "db", [])
    ps = unwitnessed.pages[1]

    assert ps.table_ladder_disposition is FailureMode.TABLE_UNVERIFIED, (
        "the no-witness terminal changed disposition; document status moved"
    )
    assert not getattr(ps, "table_judge_retry_pending", False), (
        "a no-witness terminal now latches for retry -- the exact semantics "
        "#560 asked to keep unchanged"
    )


def test_the_wording_survives_a_resume(tmp_path: Path) -> None:
    """GH-563, the leftover from #562 and the reason the split moved off flags.

    #562 derived the split from two in-run PageState flags. The sidecar persists
    `table_ladder_incomplete` and not those, and `_restore_terminal_page_state`
    restores only that one -- so a SKIPPED no-witness page came back with empty
    flags, fell through to the default, and the note said "retryable on resume"
    again. The same empty promise #560 was filed against, re-told to the one
    operator least able to check it.

    The durable record is the audit event, which resume replays with its `data`
    intact. This drives the real restore path rather than re-asserting the flag
    the fix removed.
    """
    import json

    pipeline = _pipeline()
    first = _run_unwitnessed(tmp_path / "rb", [])
    original = pipeline._table_judge_ladder_note(first)
    assert original is not None and "no table witness could be prepared" in original

    # The sidecar payload a resumed run reads back, built from the real flush.
    out_dir = tmp_path / "out"
    pipeline._flush_page_sidecar(first, 1, out_dir)
    sidecar = next(out_dir.rglob("pages/00001.json"))
    meta = json.loads(sidecar.read_text())
    assert any(
        ev.get("kind") == TABLE_LADDER_UNVERIFIED_KIND for ev in meta.get("audit_events", [])
    ), "the terminal did not reach the sidecar, so the resume below restores nothing"

    # A fresh run over the same document, with nothing in memory. This is the
    # real restore entry point, reading the sidecar just flushed above.
    resumed, page_out = _state(first.handle.path)
    resumed.pages[1].attempts.clear()
    resumed.pages[1].best_output = None
    assert not resumed.events
    pipeline._restore_terminal_page_state(resumed, 1, page_out, out_dir)

    resumed_note = pipeline._table_judge_ladder_note(resumed)
    assert resumed_note is not None, (
        "the resumed page produced no note; the disposition was not restored and "
        "this test is not measuring the wording it claims to"
    )
    assert "no table witness could be prepared" in resumed_note, (
        f"the resumed note lost the unwitnessed wording: {resumed_note}"
    )
    assert "retryable on resume" not in resumed_note, (
        f"a resumed no-witness page promises a retry again: {resumed_note}"
    )
