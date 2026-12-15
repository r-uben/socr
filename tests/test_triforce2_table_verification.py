"""Triforce #2: table verification deadlock (0 verified despite ladder accepts).

Fix 1: text-layer ``row_binding == UNVERIFIABLE`` must not overwrite a VLM
``table_ladder_accepted`` verdict on the same shipped block (digest match).
``CONTRADICTED`` stays fail-closed.

Fix 2: when born-digital crop localization finds no box, the witness falls
back to ``witness_scope="page"`` and the ladder actually runs instead of
``CAUSE_NO_WITNESS`` with ``rung_trail=[]``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import fitz

from socr.core.audit_log import AuditEvent
from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import DocumentStatus, FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState
from socr.judge.table_verdict import (
    CAUSE_NO_WITNESS,
    TABLE_LADDER_ACCEPTED_KIND,
    TABLE_LADDER_REJECTED_KIND,
    TABLE_LADDER_UNVERIFIED_KIND,
    TABLE_LADDER_WITHHELD_KIND,
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
    RungResult,
    TableJudgeVerdict,
)
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.tables.binding import BindingEvidence
from socr.tables.row_binding_check import RowBindingResult, TableOutcome
from socr.tables.witness import WitnessScope, WitnessStatus, prepare_table_witnesses

_TABLE_MD = (
    "| c0 | c1 | c2 | c3 |\n"
    "| --- | --- | --- | --- |\n"
    "| 10 | 11 | 12 | 13 |\n"
    "| 20 | 21 | 22 | 23 |\n"
    "| 30 | 31 | 32 | 33 |\n"
)


def _ruled_pdf(tmp_path: Path, name: str = "doc.pdf") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    cols = [100, 220, 300, 380]
    rows = [100 + i * 22 for i in range(4)]
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            page.insert_text((x + 4, y + 12), f"{r}{c}", fontsize=9)
    for yy in rows:
        page.draw_line((100, yy), (460, yy))
    for xx in cols + [460]:
        page.draw_line((xx, rows[0]), (xx, rows[-1]))
    pdf_path = tmp_path / name
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _borderless_pdf(tmp_path: Path, name: str = "doc.pdf") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    cols = [100, 220, 300, 380]
    rows = [100 + i * 22 for i in range(4)]
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            page.insert_text((x + 4, y + 12), f"{r}{c}", fontsize=9)
    pdf_path = tmp_path / name
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _pass_verdict(confidence: str = "high") -> TableJudgeVerdict:
    return TableJudgeVerdict(verdict="PASS", confidence=confidence, findings=[])


class _QueueRung:
    def __init__(self, results: list[RungResult], rung_id: str = "fake") -> None:
        self._results = list(results)
        self.rung_id = rung_id
        self.calls: list[tuple] = []

    def __call__(self, crop_path, markdown, prior_findings):
        self.calls.append((crop_path, markdown, prior_findings))
        if not self._results:
            raise AssertionError(f"{self.rung_id} called more times than results provided")
        return self._results.pop(0)


def _make_pipeline() -> UnifiedPipeline:
    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN,
        agentic=True,
        judge_backend="heuristic",
        enabled_engines=[EngineType.QWEN],
        quiet=True,
        save_figures=False,
        write_manifest=False,
        table_judge_ladder=True,
    )
    pipeline = UnifiedPipeline(cfg)
    pipeline._binding_evidence_for_witness = lambda *a, **kw: (None, BindingEvidence.ABSTAIN)
    pipeline._build_table_cell_adjudicator = lambda: None
    return pipeline


def _make_state(pdf_path: Path) -> DocumentState:
    with patch.object(DocumentHandle, "__post_init__", lambda self: None):
        handle = DocumentHandle(path=pdf_path, page_count=1)
    return DocumentState(handle=handle)


def _bo(text: str) -> PageOutput:
    return PageOutput(
        page_num=1,
        text=text,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=True,
    )


def _events_of_kind(state: DocumentState, kind: str) -> list[AuditEvent]:
    return [e for e in state.events if e.kind == kind]


def _run_ladder_accept(
    tmp_path: Path, pdf_builder=_ruled_pdf
) -> tuple[UnifiedPipeline, DocumentState, PageOutput, _QueueRung]:
    pipeline = _make_pipeline()
    pdf_path = pdf_builder(tmp_path / "pdf")
    state = _make_state(pdf_path)
    bo = _bo(_TABLE_MD)
    rung = _QueueRung([RungResult(rung="fake1", ok=True, verdict=_pass_verdict("high"))])
    pipeline._run_table_judge_gate(state, 1, state.pages[1], bo, [rung])
    return pipeline, state, bo, rung


def _fake_row_binding(monkeypatch, outcome: TableOutcome) -> None:
    def _fake(page, markdown, regions=None):
        # limit to the one table block in the fixture text
        from socr.tables.reconcile import find_table_blocks

        n = len(find_table_blocks(markdown))
        return ([RowBindingResult(outcome=outcome, rows=()) for _ in range(n)], 0)

    monkeypatch.setattr("socr.tables.row_binding_check.check_page_row_binding", _fake)


def test_ladder_accepted_unverifiable_does_not_overwrite(tmp_path, monkeypatch) -> None:
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    # Ladder accepted: disposition stays None, acceptance carries a digest.
    assert rung.calls, "ladder did not run"
    accepted = _events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)
    assert len(accepted) == 1
    from socr.core.verdict import table_block_digest

    assert accepted[0].data["markdown_sha256"] == table_block_digest(_TABLE_MD, 0)
    assert state.pages[1].table_ladder_disposition is None

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    changed = pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    # The text layer could not settle labels, but the VLM already accepted
    # this exact shipped block: no TABLE_UNVERIFIED overwrite, no demotion.
    assert bo.status == PageStatus.SUCCESS
    assert state.pages[1].table_ladder_disposition is None
    assert bo.failure_mode is FailureMode.NONE
    assert state.pages[1].row_binding_unverifiable_tables == []
    assert _events_of_kind(state, TABLE_ROW_BINDING_UNVERIFIABLE_KIND) == []
    # The fact is still on the sidecar record.
    assert state.pages[1].row_binding["p1-t0"]["outcome"] == "unverifiable"
    assert changed is False


def test_ladder_accepted_contradicted_still_fails_closed(tmp_path, monkeypatch) -> None:
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    assert len(_events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)) == 1

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.CONTRADICTED)

    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_WITHHELD
    assert state.pages[1].row_binding_contradicted_tables == [0]


def test_unverifiable_without_acceptance_still_fails_closed(tmp_path, monkeypatch) -> None:
    pipeline = _make_pipeline()
    pdf_path = _ruled_pdf(tmp_path / "pdf")
    state = _make_state(pdf_path)
    bo = _bo(_TABLE_MD)
    # No ladder acceptance event at all: UNVERIFIABLE must demote as before.
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_UNVERIFIED
    assert bo.status == PageStatus.WARNING


def test_accepted_digest_mismatch_still_fails_closed(tmp_path, monkeypatch) -> None:
    """A different shipped block (digest differs) is not protected."""
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    assert len(_events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)) == 1
    # Ship different table bytes than the ladder judged.
    bo.text = "| x | y |\n| --- | --- |\n| 99 | 88 |\n"
    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_UNVERIFIED
    assert bo.status == PageStatus.WARNING


_CAPTION = "This caption introduces the quarterly results table for review."


def _born_digital_borderless_pdf(tmp_path: Path, name: str = "doc.pdf") -> Path:
    """Borderless grid plus caption prose: born-digital but 0 located boxes,
    so the text-layer check RUNS (real UNVERIFIABLE) while the ladder
    reaches the page-fallback witness."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    cols = [100, 220, 300, 380]
    rows = [100 + i * 22 for i in range(4)]
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            page.insert_text((x + 4, y + 12), f"{r}{c}", fontsize=9)
    page.insert_text((100, 70), _CAPTION, fontsize=10)
    pdf_path = tmp_path / name
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _route_page_returning(text: str, engine: str = "qwen"):
    def _fake_route(page_num, ladder, run_provider, judge, **kwargs):
        from socr.pipeline.agentic import PageDecision, ProviderAttempt

        out = PageOutput(
            page_num=page_num,
            text=text,
            status=PageStatus.SUCCESS,
            engine=engine,
            audit_passed=True,
        )
        prof = ladder[0]
        att = ProviderAttempt(
            engine=prof.engine,
            output=out,
            cost_usd=prof.cost_per_page_usd,
            accepted=True,
            reason="ok",
            provider_id=prof.id,
            model=prof.model,
            backend=prof.backend,
        )
        return PageDecision(page_num=page_num, final_output=out, attempts=[att], accepted=True)

    return _fake_route


def _make_process_pipeline() -> UnifiedPipeline:
    # native_first=False forces the model reading on this born-digital page;
    # otherwise the native lane ships and row binding is NOT_APPLICABLE, so
    # the real check never runs.
    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN,
        agentic=True,
        judge_backend="heuristic",
        enabled_engines=[EngineType.QWEN],
        quiet=True,
        save_figures=False,
        write_manifest=False,
        table_judge_ladder=True,
        native_first=False,
    )
    pipeline = UnifiedPipeline(cfg)
    pipeline._binding_evidence_for_witness = lambda *a, **kw: (None, BindingEvidence.ABSTAIN)
    pipeline._build_table_cell_adjudicator = lambda: None
    return pipeline


def test_missing_witness_falls_back_to_page_scope(tmp_path) -> None:
    pdf_path = _borderless_pdf(tmp_path / "pdf")
    with prepare_table_witnesses(pdf_path, page_num=1, markdown=_TABLE_MD) as witnesses:
        assert len(witnesses) == 1
        w = witnesses[0]
        assert w.status is WitnessStatus.MISSING
        assert w.scope is WitnessScope.PAGE
        assert w.crop_path is not None
        assert w.crop_path.exists()


def test_missing_witness_runs_ladder_instead_of_no_witness(tmp_path) -> None:
    pipeline = _make_pipeline()
    pdf_path = _borderless_pdf(tmp_path / "pdf")
    state = _make_state(pdf_path)
    bo = _bo(_TABLE_MD)
    rung = _QueueRung([RungResult(rung="fake1", ok=True, verdict=_pass_verdict("high"))])

    pipeline._run_table_judge_gate(state, 1, state.pages[1], bo, [rung])

    assert rung.calls, "ladder never ran: still abstaining on MISSING"
    assert state.pages[1].table_ladder_disposition is None
    unverified = _events_of_kind(state, TABLE_LADDER_UNVERIFIED_KIND)
    assert not any(e.data.get("cause") == CAUSE_NO_WITNESS for e in unverified)
    assert not any(e.data.get("rung_trail") == [] for e in unverified)
    accepted = _events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)
    assert len(accepted) == 1
    assert accepted[0].data.get("witness_scope") == "page"


def test_latest_terminal_unverified_overrides_acceptance(tmp_path, monkeypatch) -> None:
    """#1561: ACCEPTED then UNVERIFIED for the same table_id and same
    digest is NOT protected: the latest terminal decides."""
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    accepted = _events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)
    assert len(accepted) == 1
    sha = accepted[0].data["markdown_sha256"]
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_UNVERIFIED_KIND,
            engine="qwen",
            detail="later terminal",
            data={"table_id": "p1-t0", "markdown_sha256": sha},
        )
    )

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    changed = pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert changed is True
    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_UNVERIFIED
    assert bo.status == PageStatus.WARNING
    assert len(_events_of_kind(state, TABLE_ROW_BINDING_UNVERIFIABLE_KIND)) == 1


def test_latest_terminal_rejected_overrides_acceptance(tmp_path, monkeypatch) -> None:
    """#1561: ACCEPTED then REJECTED for the same table_id is NOT protected."""
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    accepted = _events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)
    assert len(accepted) == 1
    sha = accepted[0].data["markdown_sha256"]
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_REJECTED_KIND,
            engine="qwen",
            detail="later terminal",
            data={"table_id": "p1-t0", "markdown_sha256": sha},
        )
    )

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    changed = pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert changed is True
    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_UNVERIFIED
    assert bo.status == PageStatus.WARNING


def test_latest_terminal_withheld_overrides_acceptance(tmp_path, monkeypatch) -> None:
    """#1561: ACCEPTED then WITHHELD for the same table_id is NOT protected."""
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    accepted = _events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)
    assert len(accepted) == 1
    sha = accepted[0].data["markdown_sha256"]
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_WITHHELD_KIND,
            engine="qwen",
            detail="later terminal",
            data={"table_id": "p1-t0", "markdown_sha256": sha},
        )
    )

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)
    _fake_row_binding(monkeypatch, TableOutcome.UNVERIFIABLE)

    changed = pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert changed is True
    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_UNVERIFIED


def test_check_error_all_protected_stays_bound(tmp_path, monkeypatch) -> None:
    """#1561: check raises, every table ladder-protected -> worst BOUND,
    policy skipped. Reverting _any_unprotected demotes."""
    pipeline, state, bo, rung = _run_ladder_accept(tmp_path)
    assert len(_events_of_kind(state, TABLE_LADDER_ACCEPTED_KIND)) == 1

    monkeypatch.setattr(pipeline, "_row_binding_applies", lambda *a, **kw: True)

    def _boom(page, markdown, regions=None):
        raise RuntimeError("boom")

    monkeypatch.setattr("socr.tables.row_binding_check.check_page_row_binding", _boom)

    changed = pipeline._run_row_binding_check(state, 1, state.pages[1], bo, bo)

    assert changed is False
    assert bo.status == PageStatus.SUCCESS
    assert bo.failure_mode is FailureMode.NONE
    assert state.pages[1].table_ladder_disposition is None
    assert state.pages[1].row_binding_unverifiable_tables == []
    assert _events_of_kind(state, TABLE_ROW_BINDING_UNVERIFIABLE_KIND) == []
    # The check-error fact is still on the sidecar record.
    assert state.pages[1].row_binding["p1-t0"]["outcome"] == "unverifiable"
    assert state.pages[1].row_binding["p1-t0"]["error"] == "check_error:RuntimeError"


def test_process_borderless_ladder_accept_exempts_real_unverifiable(tmp_path) -> None:
    """#1561: real process() on a borderless born-digital page. The rung
    accepts on the page fallback and the REAL row binding returns
    UNVERIFIABLE (not stubbed); the page is not row-binding demoted and
    the digests agree. Goes red if the page fallback reverts (rung never
    runs) or if the digest exemption reverts (TABLE_UNVERIFIED)."""
    import json

    from socr.core.verdict import table_block_digest

    pdf_path = _born_digital_borderless_pdf(tmp_path / "pdf")
    shipped = _CAPTION + "\n\n" + _TABLE_MD
    pipeline = _make_process_pipeline()
    rung = _QueueRung([RungResult(rung="fake1", ok=True, verdict=_pass_verdict("high"))])

    with (
        patch(
            "socr.pipeline.orchestrator.route_page",
            side_effect=_route_page_returning(shipped),
        ),
        patch.object(pipeline, "_available_engines_for_agentic", return_value=[PROFILE_QWEN_LOCAL]),
        patch.object(pipeline, "_resolve_judge_model", return_value=""),
        patch.object(pipeline, "_build_table_judge_rungs", return_value=[rung]),
    ):
        result = pipeline.process(pdf_path, tmp_path / "out")

    assert len(rung.calls) == 1
    assert result.status in (DocumentStatus.SUCCESS, DocumentStatus.AUDIT_FAILED)
    sides = sorted((tmp_path / "out").rglob("pages/00001.json"))
    assert len(sides) == 1
    side = json.loads(sides[0].read_text())
    events = side.get("audit_events") or []
    accepted = [e for e in events if e.get("kind") == TABLE_LADDER_ACCEPTED_KIND]
    assert len(accepted) == 1
    expected = table_block_digest(_TABLE_MD, 0)
    assert accepted[0]["data"]["markdown_sha256"] == expected
    rb = (side.get("row_binding") or {}).get("p1-t0")
    assert rb is not None
    assert rb["outcome"] == "unverifiable"
    assert rb["table_sha"] == expected
    assert side.get("table_ladder_disposition") is None
    assert side.get("failure_mode") != FailureMode.TABLE_UNVERIFIED.value
    assert not [e for e in events if e.get("kind") == TABLE_ROW_BINDING_UNVERIFIABLE_KIND]
