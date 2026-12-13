"""GH-1500: standalone ``qwen3vl`` table lane must fail closed unless verified.

Regression fixture: ``fed-meetings-2002-08-13-greenbook-part2`` p. 64
(``Net Flows into Long-Term Mutual Funds``) where standalone ``qwen3vl``
swapped ``Assets June`` and ``July^e`` column headers while emitting identical
numeric cells and previously shipped as clean ``SUCCESS``.

#1506 item 2: the main-pipeline guard in ``core/finalization.py`` is
defence-in-depth only. Production records ``engine="qwen"`` with
``provider_id`` ``"qwen-local-instruct"``/``"qwen-cloud"``, so these tests
use synthetic ``engine="qwen3vl"`` and are not coverage for shipped ``qwen``
pages. Live shipped coverage for qwen winners is the refinalize
``winner_source == "qwen3vl"`` path (``tests/test_refinalize_tables.py``).

Hermetic: uses ``finalized_page_records`` / ``_select_and_finalize_page``,
``build_tables_trust``, ``UnifiedPipeline._phase_assemble``, and
``UnifiedPipeline._restore_terminal_page_state`` without ollama or network calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest

from socr.core.audit_kinds import (
    QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
    TABLE_LADDER_ACCEPTED_KIND,
)
from socr.core.audit_log import AuditEvent
from socr.core.config import EngineType, PipelineConfig
from socr.core.credential_admission import CREDENTIAL_BLOCKING_EVENT_KINDS
from socr.core.document import DocumentHandle
from socr.core.finalization import _has_independent_two_reader_table_verification
from socr.core.manifest import _select_and_finalize_page, finalized_page_records
from socr.core.marks import SCOPE_PAGE, Check, CheckResult
from socr.core.result import DocumentStatus, FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState, PageState
from socr.core.tables_trust import (
    NON_RESOLVABLE_DISTRUST_KINDS,
    TABLE_DISTRUST_KINDS,
    TABLE_TWO_READER_VERIFIED_KIND,
    build_tables_trust,
)
from socr.core.verdict import PageVerdict, VerdictClause, build_page_verdict
from socr.pipeline import notes as _notes
from socr.pipeline import orchestrator as orch
from socr.pipeline.orchestrator import UnifiedPipeline

P64_SWAPPED_TABLE = """\
Net Flows into Long-Term Mutual Funds
(Billions of dollars, monthly rates)

| Fund Type | 2000 | 2001 | May | July^e | Assets June |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -4.2 | 4,769.9 |
| Equity | 25.8 | 2.7 | 4.8 | -21.9 | 3,241.6 |
| Hybrid | -2.6 | 0.8 | 1.3 | -0.2 | 331.4 |
| Bond | -4.1 | 7.1 | 11.7 | 17.9 | 1,196.9 |
"""

PROSE_ONLY_PAGE = (
    "The Committee reviewed recent developments in domestic financial markets "
    "and mutual fund flows over the intermeeting period."
)


def _make_pdf(tmp_path: Path, name: str = "greenbook-p64.pdf") -> Path:
    pdf_path = tmp_path / name
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Scanned Greenbook page placeholder")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _pipeline(*, quiet: bool = False) -> UnifiedPipeline:
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            agentic=False,
            quiet=quiet,
            native_first=True,
            write_manifest=False,
        )
    )
    # Hermetic test: never probe a local Ollama daemon during sidecar fingerprinting.
    pipe._resolve_judge_model = lambda *a, **k: ""
    return pipe


def _state_with_output(
    tmp_path: Path,
    *,
    text: str,
    engine: str,
    provider_model: str = "",
    status: PageStatus = PageStatus.SUCCESS,
    audit_passed: bool = True,
    failure_mode: FailureMode = FailureMode.NONE,
    extra_events: list[AuditEvent] | None = None,
) -> DocumentState:
    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    if extra_events:
        state.events.extend(extra_events)
    out = PageOutput(
        page_num=1,
        text=text,
        status=status,
        engine=engine,
        provider_model=provider_model,
        audit_passed=audit_passed,
        failure_mode=failure_mode,
        confidence=0.95,
    )
    ps = PageState(page_num=1)
    ps.is_born_digital = False
    ps.has_tables = True
    ps.attempts = [out]
    ps.best_output = out
    state.pages[1] = ps
    return state


def test_qwen3vl_p64_swapped_headers_downgraded_and_surfaced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audited p. 64 fixture: preserve table text, demote to WARNING, emit distrust."""
    state = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    records = finalized_page_records(state)
    assert len(records) == 1
    rec = records[0]

    # Table text is preserved verbatim (no content loss).
    for expected_fragment in (
        "Net Flows into Long-Term Mutual Funds",
        "| Fund Type | 2000 | 2001 | May | July^e | Assets June |",
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -4.2 | 4,769.9 |",
        "| Bond | -4.1 | 7.1 | 11.7 | 17.9 | 1,196.9 |",
    ):
        assert expected_fragment in rec.output.text

    assert rec.output.status is PageStatus.WARNING
    assert rec.output.audit_passed is False
    assert rec.output.failure_mode is FailureMode.TABLE_UNVERIFIED
    assert rec.verdict is not None
    assert any(
        c.check is Check.TABLE_STRUCTURE
        and c.result is CheckResult.UNKNOWN
        and c.scope == "table:1"
        for c in rec.verdict.clauses
    )
    assert "table_structure=UNKNOWN; scope=table:1" in rec.output.text

    # Re-running finalization must not duplicate the audit event.
    _select_and_finalize_page(state, 1)
    qwen3vl_events = [ev for ev in state.events if ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND]
    assert len(qwen3vl_events) == 1

    trust = build_tables_trust("greenbook-p64.pdf", state.events)
    assert trust.untrusted_pages == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust.pages[1].reasons

    # Assemble end-to-end: tables_trust.json, metadata.json (partial + error note), CLI.
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = _pipeline(quiet=False)._phase_assemble(state, out_dir)
    assert result.status is DocumentStatus.AUDIT_FAILED

    doc_dir = out_dir / "greenbook-p64"
    trust_payload = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_payload["untrusted_pages"] == [1]
    assert trust_payload["counts_by_kind"][QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND] == 1

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in (meta.get("error") or "")
    assert "untrusted tables" in (meta.get("error") or "")
    assert meta["tables"]["unverified_text"] == 1
    assert meta["tables"]["verified_text"] == 0

    sidecar = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sidecar["status"] == "warning"
    assert sidecar["audit_passed"] is False
    assert sidecar["failure_mode"] == "table_unverified"
    assert sidecar["winning_output"]["audit_passed"] is False
    assert any(ev["kind"] == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in sidecar["audit_events"])

    cli_out = capsys.readouterr().out
    assert "qwen3vl" in cli_out
    assert "Table trust:" in cli_out


def test_clean_controls_non_qwen3vl_and_prose_only_stay_success(tmp_path: Path) -> None:
    """The qwen3vl guard does not fire on non-qwen3vl-lane pages; qwen3vl prose stays SUCCESS."""
    # Control 1: non-qwen3vl-lane ("ocria") with the exact same table never carries
    # the qwen3vl distrust -- but #1510's Fix 1 counts it as a model reading, so the
    # text-layer check applies and the page ships WARNING (numbers unchecked), never
    # the clean SUCCESS a pre-Fix-1 run wrote.
    (tmp_path / "ocria").mkdir(parents=True, exist_ok=True)
    state_ocria = _state_with_output(
        tmp_path / "ocria",
        text=P64_SWAPPED_TABLE,
        engine="ocria",
        provider_model="llamaindex/ocria-1:bf16",
        extra_events=[
            AuditEvent(
                page_num=1,
                kind=TABLE_LADDER_ACCEPTED_KIND,
                engine="ocria",
                detail="verified in fixture",
                data={"table_id": "p1-t0"},
            )
        ],
    )
    rec_ocria = finalized_page_records(state_ocria)[0]
    assert rec_ocria.output.status is PageStatus.WARNING
    assert rec_ocria.output.failure_mode is FailureMode.NUMBERS_UNCHECKED
    assert any(
        c.check is Check.TEXT_LAYER_NUMBERS
        and c.result is CheckResult.UNKNOWN
        and c.scope == SCOPE_PAGE
        for c in rec_ocria.verdict.clauses
    )
    assert rec_ocria.output.audit_passed is True  # internal acceptance; the PUBLISHED
    # sidecar label derives False on a WARNING page (published_audit_passed, #1244).
    assert not any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state_ocria.events)
    assert build_tables_trust("doc.pdf", state_ocria.events).untrusted_pages == []

    out_ocria = tmp_path / "out_ocria"
    out_ocria.mkdir()
    res_ocria = _pipeline(quiet=True)._phase_assemble(state_ocria, out_ocria)
    assert res_ocria.status is DocumentStatus.AUDIT_FAILED
    assert not (out_ocria / "greenbook-p64" / "tables_trust.json").exists()
    meta_ocria = json.loads((out_ocria / "greenbook-p64" / "metadata.json").read_text())
    assert meta_ocria["status"] == "partial"
    sc_ocria = json.loads((out_ocria / "greenbook-p64" / "pages" / "00001.json").read_text())
    assert sc_ocria["status"] == "warning"
    assert sc_ocria["audit_passed"] is False
    assert sc_ocria["failure_mode"] == FailureMode.NUMBERS_UNCHECKED.value

    # Control 2: qwen3vl prose-only page (no table) stays clean SUCCESS.
    (tmp_path / "prose").mkdir(parents=True, exist_ok=True)
    state_prose = _state_with_output(
        tmp_path / "prose",
        text=PROSE_ONLY_PAGE,
        engine="qwen3vl",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    rec_prose = finalized_page_records(state_prose)[0]
    assert rec_prose.output.status is PageStatus.SUCCESS
    assert rec_prose.output.audit_passed is True
    assert rec_prose.output.failure_mode is FailureMode.NONE
    assert not any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state_prose.events)
    assert build_tables_trust("doc.pdf", state_prose.events).untrusted_pages == []

    # Control 3 (#1506 item 2): production shape engine="qwen" does NOT trip
    # the defence-in-depth guard. This documents the dead lane, it is not
    # desired coverage for qwen pages. See test_dead_guard... below.
    (tmp_path / "qwen").mkdir(parents=True, exist_ok=True)
    state_qwen = _state_with_output(
        tmp_path / "qwen",
        text=P64_SWAPPED_TABLE,
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    _select_and_finalize_page(state_qwen, 1)
    assert not any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state_qwen.events)


def test_dead_guard_defence_in_depth_production_shape_misses_synthetic_hits() -> None:
    """#1506 item 2 pin: production ``engine="qwen"`` shapes miss while synthetic
    ``engine="qwen3vl"`` hits. Changing the guard to match production must
    update this test explicitly."""
    from socr.core.finalization import _is_standalone_qwen3vl_lane

    def _out(engine: str, provider_id: str = "", provider_model: str = "") -> PageOutput:
        return PageOutput(
            page_num=1,
            text=P64_SWAPPED_TABLE,
            status=PageStatus.SUCCESS,
            engine=engine,
            provider_id=provider_id,
            provider_model=provider_model,
        )

    assert not _is_standalone_qwen3vl_lane(
        _out("qwen", "qwen-local-instruct", "qwen3-vl:30b-a3b-instruct")
    )
    assert not _is_standalone_qwen3vl_lane(_out("qwen", "qwen-cloud", "qwen3.5:cloud"))
    assert not _is_standalone_qwen3vl_lane(_out("qwen"))
    assert _is_standalone_qwen3vl_lane(_out("qwen3vl"))
    assert _is_standalone_qwen3vl_lane(_out("", "qwen3vl"))


def test_value_only_two_reader_verification_never_clears_qwen3vl_header_guard(
    tmp_path: Path,
) -> None:
    """GH-1500 (gitty #2): value-only TABLE_TWO_READER_VERIFIED_KIND does not
    verify column headers, so it must NEVER clear the qwen3vl header guard
    (whether unanimous or dissenting)."""
    (tmp_path / "clean_2r").mkdir(parents=True, exist_ok=True)
    verified_ev = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified by qwen3vl + paddleocr",
        data={"tier": "2c_qwen3vl_paddleocr_agree", "winner_pair": "qwen3vl+paddleocr"},
    )
    state_clean = _state_with_output(
        tmp_path / "clean_2r",
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        extra_events=[verified_ev],
    )
    rec_clean = finalized_page_records(state_clean)[0]
    assert rec_clean.output.status is PageStatus.WARNING
    assert rec_clean.output.audit_passed is False
    assert build_tables_trust("doc.pdf", state_clean.events).untrusted_pages == [1]

    # With dissenting readers, two-reader verification also keeps distrust.
    (tmp_path / "dissent_2r").mkdir(parents=True, exist_ok=True)
    dissent_ev = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified with dissent",
        data={"dissenting_readers": [{"reader": "lighton", "outcome": "disagree"}]},
    )
    state_dissent = _state_with_output(
        tmp_path / "dissent_2r",
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        extra_events=[dissent_ev],
    )
    rec_dissent = finalized_page_records(state_dissent)[0]
    assert rec_dissent.output.status is PageStatus.WARNING
    assert rec_dissent.output.audit_passed is False
    assert build_tables_trust("doc.pdf", state_dissent.events).untrusted_pages == [1]


def test_resume_replay_allowlist_and_no_success_restamp(tmp_path: Path) -> None:
    """Kind is registered in TABLE_DISTRUST_KINDS / allowlists and survives resume."""
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in TABLE_DISTRUST_KINDS
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in CREDENTIAL_BLOCKING_EVENT_KINDS
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in UnifiedPipeline.resume_restore_kinds()

    # Run 1: write real sidecar + artifacts via _phase_assemble.
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state1 = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    pipeline = _pipeline(quiet=True)
    pipeline._phase_assemble(state1, out_dir)

    sidecar_path = out_dir / "greenbook-p64" / "pages" / "00001.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    restored_output = PageOutput.from_dict(sidecar["winning_output"])

    # Run 2: restore terminal state into a fresh DocumentState and re-finalize.
    state2 = DocumentState(handle=state1.handle)
    state2.pages[1] = PageState(page_num=1)
    pipeline._restore_terminal_page_state(state2, 1, restored_output, out_dir)
    assert any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state2.events)

    resumed_rec = finalized_page_records(state2)[0]
    assert resumed_rec.output.status is PageStatus.WARNING
    assert resumed_rec.output.audit_passed is False
    assert build_tables_trust("greenbook-p64.pdf", state2.events).untrusted_pages == [1]

    # Even if a stale sidecar/restored output claimed SUCCESS + audit_passed=True,
    # _select_and_finalize_page still demotes it and never restamps SUCCESS.
    state_stale = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        status=PageStatus.SUCCESS,
        audit_passed=True,
    )
    stale_rec = _select_and_finalize_page(state_stale, 1)
    assert stale_rec.output.status is PageStatus.WARNING
    assert stale_rec.output.audit_passed is False

    # Omitting the kind from _RESUME_REPLAYED drops it on restore (allowlist is load-bearing).
    state3 = DocumentState(handle=state1.handle)
    state3.pages[1] = PageState(page_num=1)
    reduced_replayed = {
        k: v for k, v in orch._RESUME_REPLAYED.items() if k != QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
    }
    with patch.object(orch, "_RESUME_REPLAYED", reduced_replayed):
        pipeline._restore_terminal_page_state(state3, 1, restored_output, out_dir)
    assert not any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state3.events)


def test_phase_assemble_end_to_end_preserves_table_bytes_and_surfaces_warning(
    tmp_path: Path,
) -> None:
    """End-to-end _phase_assemble keeps extracted table bytes in final .md while failing closed."""
    state = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        provider_model="qwen3-vl:30b-a3b-instruct",
        status=PageStatus.SUCCESS,
        audit_passed=True,
        failure_mode=FailureMode.NONE,
    )
    out_dir = tmp_path / "assemble_out"
    out_dir.mkdir()

    result = _pipeline(quiet=True)._phase_assemble(state, out_dir)
    assert result.status is DocumentStatus.AUDIT_FAILED

    doc_dir = out_dir / "greenbook-p64"
    final_md = (doc_dir / "greenbook-p64.md").read_text(encoding="utf-8")
    page_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    for expected_fragment in (
        "Net Flows into Long-Term Mutual Funds",
        "| Fund Type | 2000 | 2001 | May | July^e | Assets June |",
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -4.2 | 4,769.9 |",
        "| Bond | -4.1 | 7.1 | 11.7 | 17.9 | 1,196.9 |",
        "table_structure=UNKNOWN; scope=table:1",
    ):
        assert expected_fragment in final_md
        assert expected_fragment in page_md

    sidecar = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sidecar["status"] == "warning"
    assert sidecar["audit_passed"] is False
    assert sidecar["failure_mode"] == "table_unverified"

    trust_payload = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_payload["untrusted_pages"] == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust_payload["pages"]["1"]["reasons"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert "untrusted tables" in (meta.get("error") or "")
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in (meta.get("error") or "")


@pytest.mark.parametrize(
    "resolver_event",
    [
        AuditEvent(
            page_num=1,
            kind=TABLE_TWO_READER_VERIFIED_KIND,
            engine="qwen3vl",
            data={"table_id": "t0"},
        ),
        AuditEvent(page_num=1, kind="table_escalation_accepted", engine="ocria"),
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_ACCEPTED_KIND,
            engine="ocria",
            data={"table_id": "p1-t0"},
        ),
        AuditEvent(page_num=1, kind="table_corroboration_cleared", engine="ocria"),
        AuditEvent(page_num=1, kind="dualpass_patched", engine="ocria"),
    ],
    ids=[
        "two_reader_table_scoped",
        "escalation_accepted",
        "ladder_accepted",
        "corroboration_cleared",
        "dualpass_patched",
    ],
)
def test_unrelated_or_table_scoped_resolver_never_clears_qwen3vl_distrust(
    tmp_path: Path, resolver_event: AuditEvent
) -> None:
    """Only subsequent whole-page unanimous TABLE_TWO_READER_VERIFIED_KIND clears it."""
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in NON_RESOLVABLE_DISTRUST_KINDS

    events = [
        AuditEvent(
            page_num=1,
            kind=QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
            engine="qwen3vl",
            detail="unverified",
            data={"table_count": 1},
        ),
        resolver_event,
    ]
    trust = build_tables_trust("doc.pdf", events)
    assert trust.untrusted_pages == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust.pages[1].reasons

    state = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        extra_events=events,
    )
    assert _notes._qwen3vl_table_header_unverified_pages(state) == [1]
    assert _notes._qwen3vl_table_header_note(state) is not None
    assert not _has_independent_two_reader_table_verification(events, 1)

    rec = _select_and_finalize_page(state, 1)
    assert rec.output.status is PageStatus.WARNING
    assert rec.output.audit_passed is False

    # Control: a subsequent whole-page unanimous two-reader verification DOES clear it.
    whole_page_verified = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified",
        data={"tier": "2c_qwen3vl_paddleocr_agree"},
    )
    # Even a subsequent whole-page value-only TABLE_TWO_READER_VERIFIED_KIND
    # does NOT clear QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND (NON_RESOLVABLE).
    cleared_events = [*events, whole_page_verified]
    assert build_tables_trust("doc.pdf", cleared_events).untrusted_pages == [1]
    state.events.append(whole_page_verified)
    assert _notes._qwen3vl_table_header_unverified_pages(state) == [1]


@pytest.mark.parametrize(
    "later_event",
    [
        AuditEvent(
            page_num=1,
            kind=QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
            engine="qwen3vl",
            detail="new qwen3vl extraction",
            data={"table_count": 1},
        ),
        AuditEvent(page_num=1, kind="table_ladder_unverified", data={"table_id": "t0"}),
        AuditEvent(page_num=1, kind="page_retry", engine="qwen3vl"),
        AuditEvent(page_num=1, kind="dualpass_patched", engine="qwen3vl"),
        AuditEvent(page_num=1, kind="numbers_disagree_with_second_reader", engine="qwen3vl"),
    ],
    ids=[
        "qwen3vl_unverified",
        "table_ladder_unverified",
        "page_retry",
        "dualpass_patched",
        "numbers_disagree",
    ],
)
def test_historical_two_reader_verification_before_later_distrust_or_reread_does_not_bypass(
    tmp_path: Path, later_event: AuditEvent
) -> None:
    """Historical verification in an earlier epoch must not bypass the qwen3vl guard."""
    historical_verified = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified earlier epoch",
        data={"tier": "2c_qwen3vl_paddleocr_agree"},
    )
    events = [historical_verified, later_event]
    assert not _has_independent_two_reader_table_verification(events, 1)

    state = _state_with_output(
        tmp_path,
        text=P64_SWAPPED_TABLE,
        engine="qwen3vl",
        extra_events=events,
    )
    rec = finalized_page_records(state)[0]
    assert rec.output.status is PageStatus.WARNING
    assert rec.output.audit_passed is False
    assert any(ev.kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for ev in state.events)
    assert build_tables_trust("doc.pdf", state.events).untrusted_pages == [1]


def test_qwen3vl_guard_detects_html_table_output(tmp_path: Path) -> None:
    """HTML <table> emitted by standalone qwen3vl is also guarded and surfaced."""
    html_table = (
        "Net Flows\n\n"
        "<table><tr><th>Fund</th><th>May</th><th>June</th></tr>"
        "<tr><td>Equity</td><td>4.8</td><td>-21.9</td></tr></table>"
    )
    state = _state_with_output(
        tmp_path,
        text=html_table,
        engine="qwen3vl",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    rec = finalized_page_records(state)[0]
    assert rec.output.status is PageStatus.WARNING
    assert rec.output.audit_passed is False
    assert rec.output.failure_mode is FailureMode.TABLE_UNVERIFIED
    assert rec.verdict is not None
    assert any(
        c.check is Check.TABLE_STRUCTURE and c.scope == "table:1" for c in rec.verdict.clauses
    )
    assert "<table>" in rec.output.text
    assert build_tables_trust("doc.pdf", state.events).untrusted_pages == [1]


def test_non_empty_published_verdict_merges_qwen3vl_clause_and_p_none_keeps_mode_clause() -> None:
    """Non-empty published verdict preserves existing clauses and merges qwen3vl header clauses."""
    existing_clause = VerdictClause(
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        SCOPE_PAGE,
        "the page judge timed out on this page",
    )
    published = PageVerdict(page_num=1, clauses=(existing_clause,))
    output = PageOutput(
        page_num=1,
        text=P64_SWAPPED_TABLE,
        status=PageStatus.WARNING,
        engine="qwen3vl",
        audit_passed=False,
        failure_mode=FailureMode.TABLE_UNVERIFIED,
    )
    merged = build_page_verdict(
        page_num=1,
        output=output,
        p=PageState(page_num=1),
        published=published,
        event_kinds=frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND}),
    )
    assert existing_clause in merged.clauses
    assert any(
        c.check is Check.TABLE_STRUCTURE
        and c.result is CheckResult.UNKNOWN
        and c.scope == "table:1"
        for c in merged.clauses
    )
    # Idempotent when re-evaluated with the merged published verdict.
    re_merged = build_page_verdict(
        page_num=1,
        output=output,
        p=PageState(page_num=1),
        published=merged,
        event_kinds=frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND}),
    )
    assert re_merged == merged

    # When p is None, qwen3vl_explained_unverified must NOT suppress TABLE_UNVERIFIED mode clause.
    verdict_p_none = build_page_verdict(
        page_num=1,
        output=output,
        p=None,
        event_kinds=frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND}),
    )
    assert any(c.check is Check.SOURCE_EVIDENCE for c in verdict_p_none.clauses)
    assert any(
        c.check is Check.TABLE_STRUCTURE and c.scope == "table:1" for c in verdict_p_none.clauses
    )


def test_empty_published_verdict_preserves_unrelated_failure_mode_alongside_qwen3vl_clause() -> (
    None
):
    """GH-1500 (gpt-6.3-astra P1): when ``published.clauses`` is empty on a
    non-SUCCESS page with an unrelated failure mode and an active qwen3vl
    distrust event, ``build_page_verdict`` must fall through and keep BOTH
    the unrelated failure mode and the qwen3vl header clause."""
    from socr.core.verdict import Check, PageVerdict, build_page_verdict

    output = PageOutput(
        page_num=1,
        text=P64_SWAPPED_TABLE,
        status=PageStatus.WARNING,
        engine="qwen3vl",
        failure_mode=FailureMode.TRUNCATED,
        audit_passed=False,
    )
    verdict = build_page_verdict(
        page_num=1,
        output=output,
        p=PageState(page_num=1),
        published=PageVerdict(page_num=1, clauses=()),
        event_kinds=frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND}),
    )
    assert any(c.check is Check.TABLE_STRUCTURE and c.scope == "table:1" for c in verdict.clauses)
    # The TRUNCATED mode itself stays explained by the fail-closed clause (no _MODE_CLAUSES
    # row names it), which is exactly why the qwen clause must not swallow it.
    assert any(c.check is Check.UNKNOWN_CHECK and "truncated" in c.reason for c in verdict.clauses)


def _crash_recovery_fixture(root: Path, doc_name: str) -> Path:
    """A finished doc whose sidecar COMMITTED the verified+qwen events, while
    audit_log/tables_trust lag behind (a crash between the sidecar commit and the
    audit write). Page 1 ships the swapped-headers table as a WARNING."""
    (root / doc_name / "pages").mkdir(parents=True, exist_ok=True)
    doc_dir = root / doc_name
    (doc_dir / "cache").mkdir(parents=True, exist_ok=True)
    win = {
        "page_num": 1,
        "text": P64_SWAPPED_TABLE,
        "status": "warning",
        "engine": "vllm",
        "failure_mode": FailureMode.TABLE_UNVERIFIED.value,
        "audit_passed": False,
    }
    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": "warning",
        "failure_mode": FailureMode.TABLE_UNVERIFIED.value,
        "audit_passed": False,
        "engine": "vllm",
        "input_checksum": "sha256:abc123",
        "figure_refs": [],
        "verdict": {
            "page_num": 1,
            "clauses": [
                {
                    "check": "table_structure",
                    "result": "UNKNOWN",
                    "scope": "table:1",
                    "reason": "unverified headers",
                }
            ],
        },
        "winning_output": win,
        "audit_events": [
            {
                "page_num": 1,
                "kind": TABLE_TWO_READER_VERIFIED_KIND,
                "engine": "vllm",
                "detail": "table(s) verified via bidirectional two-reader consensus",
                "data": {"tier": "2c_qwen3vl_paddleocr_agree", "winner_pair": "qwen3vl+paddleocr"},
            },
            {
                "page_num": 1,
                "kind": QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
                "engine": "vllm",
                "detail": "unverified headers",
                "data": {"winner_source": "qwen3vl", "tier": "2c_qwen3vl_paddleocr_agree"},
            },
        ],
    }
    (doc_dir / "pages" / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (doc_dir / "pages" / "00001.md").write_text(P64_SWAPPED_TABLE, encoding="utf-8")
    (doc_dir / f"{doc_name}.md").write_text(f"## Page 1\n\n{P64_SWAPPED_TABLE}\n", encoding="utf-8")
    (doc_dir / "manifest.json").write_text(
        json.dumps({"entries": {"1": {"blob_ref": "old-ref"}}}, indent=2), encoding="utf-8"
    )
    # Stale audit_log: only the pre-refinalize withheld event made it.
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "event_count": 1,
                "counts": {},
                "events": [{"page_num": 1, "kind": "table_ladder_withheld", "data": {}}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Stale trust: written before the sidecar commit, so it knows nothing.
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "untrusted_page_count": 0,
                "untrusted_pages": [],
                "table_flags_n": 0,
                "counts_by_kind": {},
                "resolved_by_escalation": [],
                "patch_eligible_pages": [],
                "pages": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (doc_dir / "metadata.json").write_text(
        json.dumps(
            {
                "version": "1",
                "key": f"{doc_name}.pdf",
                "status": "partial",
                "checksum": "sha256:abc123",
                "pages": 1,
                "error": None,
                "tables": {
                    "shipped_text": 1,
                    "verified_text": 0,
                    "unverified_text": 1,
                    "withheld": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return doc_dir


def test_crash_recovery_reconciles_qwen_distrust_into_audit_log_and_trust(
    tmp_path: Path,
) -> None:
    """Crash-recovery pin: sidecar committed verified+qwen events, audit/trust
    stale. ``refinalize_document(apply=True)`` plans nothing (already verified)
    and must still recover the distrust event into audit_log (exactly once) and
    mark page 1 untrusted in tables_trust."""
    from socr.refinalize.tables import refinalize_document

    doc_name = "fed-meetings-2002-08-13-greenbook-part2"
    doc_dir = _crash_recovery_fixture(tmp_path / "out", doc_name)
    readings_dir = tmp_path / "readings"
    readings_dir.mkdir()

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert res == [], "nothing planned: the page is already verified"

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    kinds = [e.get("kind") for e in alog.get("events", [])]
    assert kinds.count(QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND) == 1, kinds
    assert kinds.count(TABLE_TWO_READER_VERIFIED_KIND) == 1, kinds

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust["pages"]["1"]["reasons"]


def test_qwen3vl_distrust_derived_from_ordered_events_cleared_by_later_unanimous() -> None:
    """#1506 item 3 pin: the verdict derives qwen3vl distrust from ORDERED
    events, so a later unanimous whole-page re-verification clears the old
    distrust event (no TABLE_STRUCTURE clause), while dissent or scope keeps it."""
    from socr.core.verdict import build_page_verdict, derive_clauses

    distrust = AuditEvent(
        page_num=1,
        kind=QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
        engine="qwen3vl",
        detail="unverified",
        data={"table_count": 1},
    )
    unanimous = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified",
        data={"tier": "2c_qwen3vl_paddleocr_agree"},
    )
    dissenting = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified with dissent",
        data={"dissenting_readers": [{"reader": "lighton", "outcome": "disagree"}]},
    )
    scoped = AuditEvent(
        page_num=1,
        kind=TABLE_TWO_READER_VERIFIED_KIND,
        engine="qwen3vl",
        detail="verified table 1",
        data={"table_id": "t0"},
    )
    kinds = frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND, TABLE_TWO_READER_VERIFIED_KIND})
    output = PageOutput(
        page_num=1,
        text=P64_SWAPPED_TABLE,
        status=PageStatus.WARNING,
        engine="qwen3vl",
        failure_mode=FailureMode.TABLE_UNVERIFIED,
        audit_passed=False,
    )

    def qwen_clause(verdict) -> bool:
        return any(c.check is Check.TABLE_STRUCTURE for c in verdict.clauses)

    # Distrust alone: clause present.
    assert qwen_clause(build_page_verdict(1, output, PageState(page_num=1), event_kinds=kinds))
    assert qwen_clause(
        build_page_verdict(
            1, output, PageState(page_num=1), event_kinds=kinds, page_events=(distrust,)
        )
    )
    # Later unanimous whole-page verification clears it (ordered derivation).
    assert not qwen_clause(
        build_page_verdict(
            1, output, PageState(page_num=1), event_kinds=kinds, page_events=(distrust, unanimous)
        )
    )
    # Order matters: verification BEFORE distrust does not clear it.
    assert qwen_clause(
        build_page_verdict(
            1, output, PageState(page_num=1), event_kinds=kinds, page_events=(unanimous, distrust)
        )
    )
    # Dissenting or table-scoped verification does not clear it either.
    assert qwen_clause(
        build_page_verdict(
            1, output, PageState(page_num=1), event_kinds=kinds, page_events=(distrust, dissenting)
        )
    )
    assert any(
        c.check is Check.TABLE_STRUCTURE
        for c in derive_clauses(
            output, PageState(page_num=1), None, kinds, page_events=(distrust, scoped)
        )
    ), "a table-scoped verified event must not clear the distrust clause"


def test_empty_published_warning_with_table_unverified_gets_no_redundant_unknown() -> None:
    """#1506 item 3 pin: an empty published verdict on a WARNING whose mode is
    the qwen guard's TABLE_UNVERIFIED gets the derived qwen clause but NOT the
    fail-closed unknown clause beside it."""
    from socr.core.verdict import build_page_verdict

    output = PageOutput(
        page_num=1,
        text=P64_SWAPPED_TABLE,
        status=PageStatus.WARNING,
        engine="qwen3vl",
        failure_mode=FailureMode.TABLE_UNVERIFIED,
        audit_passed=False,
    )
    verdict = build_page_verdict(
        page_num=1,
        output=output,
        p=PageState(page_num=1),
        published=PageVerdict(page_num=1, clauses=()),
        event_kinds=frozenset({QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND}),
    )
    assert any(c.check is Check.TABLE_STRUCTURE and c.scope == "table:1" for c in verdict.clauses)
    assert not any(c.check is Check.UNKNOWN_CHECK for c in verdict.clauses)
