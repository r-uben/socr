"""Regression tests: repeated page finalization must not duplicate audit events.

``_select_and_finalize_page`` is called 4-6 times per page in a normal run
(provisional flush, optional row-binding/point-repair re-check, ``_failed_pages``,
pre-transform assemble, pre-figure sidecar flush, post-transform assemble).
Previously, both ``structure_class_row_corroborated`` and ``candidate_truncated``
appended unconditionally on every call, inflating ``audit_log.json``,
``pages/00001.json``, ``tables_trust.json`` (``counts_by_kind`` /
``table_flags_n`` / ``details``), and ``metadata.json``'s trust note 4-6x.

Also pins the four traps found during root-cause review:
1. Per-page chronological epochs in ``build_run_audit`` so a rank-6 distrust
   event (or derived ``structure_floor_overrode_ladder``) emitted AFTER an
   active resolver (rank 9) is never sorted before it and falsely cleared in
   ``tables_trust.json`` / ``audit_log.json`` / offline refinalization.
2. Two distinct truncated attempts from the same engine (e.g. ``qwen`` twice
   against a complete ``gemini`` sibling) keep distinct drop events while
   repeated finalization never duplicates either one.
3. Genuine corroboration transitions (``A -> B -> A``) are preserved in audit
   history, while ``tables_trust.json`` / ``metadata.json`` count only the
   current winner's corroboration and retire it when a guard replaces the grid
   with a fail-closed floor (e.g. ``TABLE_WITHHELD``), leaving the floor's own
   distrust reason intact.
4. Legacy resume sidecars carrying unkeyed ``candidate_truncated`` events
   (including around a resolver) replay without collapsing ambiguous drops.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz

from socr.core.audit_log import AuditEvent, build_run_audit
from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.manifest import (
    _apply_row_corroboration_disclosure,
    finalized_page_record,
    finalized_page_records,
)
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState, PageState
from socr.core.tables_trust import build_tables_trust
from socr.pipeline.orchestrator import UnifiedPipeline

NATIVE_PROSE = "Table 1 below reports quarterly balances for 2018-2020."
REGION = (0.0, 0.0, 200.0, 100.0)

# Ragged (non-uniform-body) table: fails strict uniform-body check so it falls
# through to the D4 row-corroboration fallback, where all 3 numeric rows bind.
RAGGED_GOOD_MD = (
    "| Year | A | B |\n"
    "|---|---|---|\n"
    "| units |\n"
    "| 2018 | 100.0 | 200.0 |\n"
    "| 2019 | 110.0 | 210.0 |\n"
    "| 2020 | 120.0 | 220.0 |\n"
)

# Alternate ragged table (different header text) for A -> B -> A transitions.
RAGGED_ALT_MD = (
    "| Fiscal Year | Col A | Col B |\n"
    "|---|---|---|\n"
    "| units |\n"
    "| 2018 | 100.0 | 200.0 |\n"
    "| 2019 | 110.0 | 210.0 |\n"
    "| 2020 | 120.0 | 220.0 |\n"
)

# Two distinct truncated readings ending mid-row (breaking the 3-column block
# style) vs a complete sibling, triggering TICKET-A2 ``candidate_truncated``.
TRUNCATED_MD_1 = (
    "| Year | A | B |\n"
    "|---|---|---|\n"
    "| 2018 | 100.0 | 200.0 |\n"
    "| 2019 | 110.0 | 210.0 |\n"
    "| 2020 | 120.0\n"
)

TRUNCATED_MD_2 = "| Year | A | B |\n|---|---|---|\n| 2018 | 100.0 | 200.0 |\n| 2019 | 110.0\n"

COMPLETE_MD = (
    "| Year | A | B |\n"
    "|---|---|---|\n"
    "| 2018 | 100.0 | 200.0 |\n"
    "| 2019 | 110.0 | 210.0 |\n"
    "| 2020 | 120.0 | 220.0 |\n"
)


def _row_words(y: float, tokens: list[str]) -> list[tuple]:
    words = []
    x = 0.0
    for tok in tokens:
        words.append((x, y, x + 8.0, y + 10.0, tok))
        x += 12.0
    return words


NATIVE_WORDS: list[tuple] = (
    _row_words(10.0, ["2018", "100.0", "200.0"])
    + _row_words(30.0, ["2019", "110.0", "210.0"])
    + _row_words(50.0, ["2020", "120.0", "220.0"])
)


def _make_pdf(tmp_path: Path, name: str = "doc.pdf") -> Path:
    path = tmp_path / name
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), NATIVE_PROSE)
    doc.save(str(path))
    doc.close()
    return path


def _make_pipeline(monkeypatch) -> UnifiedPipeline:
    pipeline = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.DEEPSEEK,
            enabled_engines=[EngineType.DEEPSEEK],
            agentic=False,
            quiet=True,
            native_first=True,
        )
    )
    monkeypatch.setattr(pipeline, "_resolve_judge_model", lambda: "")
    return pipeline


def _row_corroborated_state(tmp_path: Path, *, text: str = RAGGED_GOOD_MD) -> DocumentState:
    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    attempt = PageOutput(
        page_num=1,
        text=text,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        confidence=0.5,
        failure_mode=FailureMode.NONE,
    )
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.attempts = [attempt]
    p.best_output = attempt
    p.native_words = NATIVE_WORDS
    p.detected_table_bboxes = [REGION]
    state.pages[1] = p
    return state


def _truncated_candidate_state(
    tmp_path: Path, *, second_qwen_truncated: bool = False
) -> DocumentState:
    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    truncated_1 = PageOutput(
        page_num=1,
        text=TRUNCATED_MD_1,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=True,
        confidence=0.9,
        failure_mode=FailureMode.NONE,
    )
    attempts = [truncated_1]
    if second_qwen_truncated:
        attempts.append(
            PageOutput(
                page_num=1,
                text=TRUNCATED_MD_2,
                status=PageStatus.SUCCESS,
                engine="qwen",
                audit_passed=False,
                confidence=0.7,
                failure_mode=FailureMode.NONE,
            )
        )
    complete = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=False,
        confidence=0.8,
        failure_mode=FailureMode.NONE,
    )
    attempts.append(complete)
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.attempts = attempts
    p.best_output = truncated_1
    p.native_words = NATIVE_WORDS
    p.detected_table_bboxes = [REGION]
    state.pages[1] = p
    return state


def test_row_corroborated_event_emitted_once_across_provisional_and_assemble(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Provisional sidecar flush + ``_failed_pages`` + ``_phase_assemble`` must
    emit exactly one ``structure_class_row_corroborated`` event across memory,
    ``pages/00001.json``, ``audit_log.json``, ``tables_trust.json``, and
    ``metadata.json``."""
    state = _row_corroborated_state(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    # Mirror _phase_agentic: provisional finalize + provisional sidecar + _failed_pages.
    provisional_rec = finalized_page_record(state, 1)
    pipeline._flush_page_sidecar(state, 1, out_dir, terminal=False, record=provisional_rec)
    pipeline._failed_pages(state, {1})

    # Real shipping boundary: _phase_assemble writes all durable artifacts.
    pipeline._phase_assemble(state, out_dir)

    in_mem = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert len(in_mem) == 1, f"expected 1 in-memory event, got {len(in_mem)}"

    sidecar_path = next(out_dir.rglob("pages/00001.json"))
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar_events = [
        ev for ev in sidecar["audit_events"] if ev.get("kind") == "structure_class_row_corroborated"
    ]
    assert len(sidecar_events) == 1

    audit_path = out_dir / "doc" / "audit_log.json"
    audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
    on_disk = [
        ev for ev in audit_payload["events"] if ev.get("kind") == "structure_class_row_corroborated"
    ]
    assert len(on_disk) == 1
    assert audit_payload["counts"].get("structure_class_row_corroborated") == 1

    trust_path = out_dir / "doc" / "tables_trust.json"
    trust_payload = json.loads(trust_path.read_text(encoding="utf-8"))
    assert trust_payload["counts_by_kind"].get("structure_class_row_corroborated") == 1
    corrob_details = [
        d
        for d in trust_payload["pages"]["1"]["details"]
        if d.startswith("structure_class_row_corroborated:")
    ]
    assert len(corrob_details) == 1
    assert trust_payload["table_flags_n"] == sum(trust_payload["counts_by_kind"].values())

    meta_path = out_dir / "doc" / "metadata.json"
    meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_flag_clause = f"{trust_payload['table_flags_n']} flag(s)"
    assert expected_flag_clause in (meta_payload.get("error") or ""), (
        f"metadata trust note disagrees with tables_trust.json: {meta_payload.get('error')!r}"
    )


def test_candidate_truncated_event_emitted_once_across_provisional_and_assemble(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Provisional sidecar flush + ``_failed_pages`` + ``_phase_assemble`` must
    emit exactly one ``candidate_truncated`` event across every durable surface."""
    state = _truncated_candidate_state(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    provisional_rec = finalized_page_record(state, 1)
    pipeline._flush_page_sidecar(state, 1, out_dir, terminal=False, record=provisional_rec)
    pipeline._failed_pages(state, {1})
    pipeline._phase_assemble(state, out_dir)

    in_mem = [ev for ev in state.events if ev.kind == "candidate_truncated"]
    assert len(in_mem) == 1, f"expected 1 candidate_truncated event, got {len(in_mem)}"
    assert in_mem[0].engine == "qwen"

    sidecar_path = next(out_dir.rglob("pages/00001.json"))
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sum(1 for ev in sidecar["audit_events"] if ev.get("kind") == "candidate_truncated") == 1

    audit_path = out_dir / "doc" / "audit_log.json"
    audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_payload["counts"].get("candidate_truncated") == 1

    trust_path = out_dir / "doc" / "tables_trust.json"
    trust_payload = json.loads(trust_path.read_text(encoding="utf-8"))
    assert trust_payload["counts_by_kind"].get("candidate_truncated") == 1
    trunc_details = [
        d for d in trust_payload["pages"]["1"]["details"] if d.startswith("candidate_truncated:")
    ]
    assert len(trunc_details) == 1

    meta_path = out_dir / "doc" / "metadata.json"
    meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert f"{trust_payload['table_flags_n']} flag(s)" in (meta_payload.get("error") or "")


def test_two_same_engine_truncated_attempts_both_recorded_and_not_duplicated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A2 contract: two distinct truncated ``qwen`` attempts against a complete
    ``gemini`` sibling must produce two ``candidate_truncated`` events (not
    merged by engine), and repeated finalizations must keep the count at 2."""
    state = _truncated_candidate_state(tmp_path, second_qwen_truncated=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    finalized_page_record(state, 1)
    pipeline._failed_pages(state, {1})
    pipeline._phase_assemble(state, out_dir)

    trunc_events = [ev for ev in state.events if ev.kind == "candidate_truncated"]
    assert len(trunc_events) == 2
    assert [ev.engine for ev in trunc_events] == ["qwen", "qwen"]
    ids = {ev.data.get("candidate_id") for ev in trunc_events}
    assert len(ids) == 2 and None not in ids

    audit_payload = json.loads((out_dir / "doc" / "audit_log.json").read_text(encoding="utf-8"))
    assert audit_payload["counts"].get("candidate_truncated") == 2

    trust_payload = json.loads((out_dir / "doc" / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_payload["counts_by_kind"].get("candidate_truncated") == 2


def test_post_resolver_row_corroborated_survives_audit_sort_and_trust_writer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Chronological P0 safety across ALL consumers:
    ``row_corroborated -> table_escalation_accepted -> row_corroborated`` must
    keep the post-resolver event AFTER the acceptance in ``audit_log.json``,
    ``tables_trust.json``, ``metadata.json``, and history-only
    ``build_tables_trust`` (never sorted rank-6 before rank-9 and cleared)."""
    state = _row_corroborated_state(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    # First provisional corroboration BEFORE escalation acceptance.
    finalized_page_record(state, 1)
    state.events.append(
        AuditEvent(
            page_num=1,
            kind="table_escalation_accepted",
            engine="gemini",
            detail="earlier escalation",
        )
    )
    # Page still ships via row corroboration at assemble (runs pre + final + sidecar).
    pipeline._phase_assemble(state, out_dir)

    corrob_events = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert len(corrob_events) == 2  # once before resolver, once after

    audit_payload = json.loads((out_dir / "doc" / "audit_log.json").read_text(encoding="utf-8"))
    kinds = [ev["kind"] for ev in audit_payload["events"] if ev["page_num"] == 1]
    esc_idx = kinds.index("table_escalation_accepted")
    corrob_indices = [i for i, k in enumerate(kinds) if k == "structure_class_row_corroborated"]
    assert len(corrob_indices) == 2
    assert corrob_indices[0] < esc_idx < corrob_indices[1], (
        f"build_run_audit broke per-page chronology: {kinds}"
    )

    # Writer-produced tables_trust.json MUST flag page 1 once.
    trust_payload = json.loads((out_dir / "doc" / "tables_trust.json").read_text(encoding="utf-8"))
    assert 1 in trust_payload["untrusted_pages"]
    assert trust_payload["counts_by_kind"].get("structure_class_row_corroborated") == 1

    # History-only build_tables_trust over persisted audit_log.json MUST agree.
    persisted_objs = [
        AuditEvent(
            page_num=ev["page_num"],
            kind=ev["kind"],
            engine=ev.get("engine", ""),
            detail=ev.get("detail", ""),
            data=ev.get("data") or {},
        )
        for ev in audit_payload["events"]
    ]
    history_trust = build_tables_trust("doc.pdf", persisted_objs)
    assert 1 in history_trust.pages
    assert history_trust.counts_by_kind().get("structure_class_row_corroborated") == 1

    # metadata.json trust note MUST agree with tables_trust.json.
    meta_payload = json.loads((out_dir / "doc" / "metadata.json").read_text(encoding="utf-8"))
    assert f"{trust_payload['table_flags_n']} flag(s)" in (meta_payload.get("error") or "")


def test_derived_structure_floor_override_sorts_after_earlier_resolver(
    tmp_path: Path,
) -> None:
    """``structure_floor_overrode_ladder`` (rank 6, derived from final state)
    must sit in the page's final epoch so an earlier whole-page resolver
    (rank 9) cannot sort after it and falsely clear it."""
    from socr.core.audit_kinds import TABLE_LADDER_ACCEPTED_KIND

    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    no_grid = PageOutput(
        page_num=1,
        text="just prose without any table grid",
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        confidence=0.4,
        failure_mode=FailureMode.NONE,
    )
    p.attempts = [no_grid]
    p.best_output = no_grid
    state.events.extend(
        [
            AuditEvent(
                page_num=1,
                kind=TABLE_LADDER_ACCEPTED_KIND,
                engine="qwen",
                detail="ladder accepted table 0",
                data={"table_id": "0"},
            ),
            AuditEvent(
                page_num=1,
                kind="table_escalation_accepted",
                engine="gemini",
                detail="earlier escalation",
            ),
        ]
    )

    audit = build_run_audit(state)
    kinds = [ev.kind for ev in audit.events if ev.page_num == 1]
    assert kinds.index("table_escalation_accepted") < kinds.index("structure_floor_overrode_ladder")
    trust = build_tables_trust("doc.pdf", audit.events)
    assert 1 in trust.pages
    assert trust.counts_by_kind().get("structure_floor_overrode_ladder") == 1


def test_row_corroboration_preserves_a_b_a_transitions_and_trust_counts_latest(
    tmp_path: Path,
) -> None:
    """Genuine transitions ``A -> B -> A`` are preserved in ``state.events``
    while unchanged repeats are suppressed, and ``build_tables_trust`` counts
    only the latest active corroboration observation."""
    from socr.tables.row_corroboration import corroborate_rows

    state = _row_corroborated_state(tmp_path)
    out_a = PageOutput(
        page_num=1,
        text=RAGGED_GOOD_MD,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
    )
    out_b = PageOutput(
        page_num=1,
        text=RAGGED_ALT_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=False,
    )
    rc_a = corroborate_rows(NATIVE_WORDS, RAGGED_GOOD_MD, REGION)
    rc_b = corroborate_rows(NATIVE_WORDS, RAGGED_ALT_MD, REGION)

    # A, A -> 1 event
    _apply_row_corroboration_disclosure(state, 1, out_a, rc_a, "bbox_union", 1.0)
    _apply_row_corroboration_disclosure(state, 1, out_a, rc_a, "bbox_union", 1.0)
    # B, B -> 2 events
    _apply_row_corroboration_disclosure(state, 1, out_b, rc_b, "bbox_union", 1.0)
    _apply_row_corroboration_disclosure(state, 1, out_b, rc_b, "bbox_union", 1.0)
    # A, A -> 3 events (return to A preserved, repeat suppressed)
    _apply_row_corroboration_disclosure(state, 1, out_a, rc_a, "bbox_union", 1.0)
    _apply_row_corroboration_disclosure(state, 1, out_a, rc_a, "bbox_union", 1.0)

    corrob_events = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert [ev.engine for ev in corrob_events] == ["qwen", "gemini", "qwen"]

    # Both history-only and current-winner trust count only 1 active flag.
    trust_history = build_tables_trust("doc.pdf", state.events)
    assert trust_history.counts_by_kind().get("structure_class_row_corroborated") == 1
    assert len(trust_history.pages[1].details) == 1

    trust_live = build_tables_trust("doc.pdf", state.events, row_corroborated_pages=frozenset({1}))
    assert trust_live.counts_by_kind().get("structure_class_row_corroborated") == 1


def test_withheld_floor_clears_inherited_table_corroboration_and_keeps_floor_reason(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When row corroboration runs provisionally and ``TABLE_WITHHELD`` later
    replaces the grid with a fail-closed floor, the guarded output drops its
    inherited ``table_corroboration`` and ``tables_trust.json`` reports the
    floor's own distrust reason rather than claiming a corroborated table."""
    from socr.core.audit_kinds import TABLE_LADDER_WITHHELD_KIND

    state = _row_corroborated_state(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    # Provisional corroborate before withhold gate runs.
    finalized_page_record(state, 1)
    assert any(ev.kind == "structure_class_row_corroborated" for ev in state.events)

    # Withhold gate triggers: table_ladder_disposition becomes TABLE_WITHHELD
    # and emits its own distrust event.
    state.pages[1].table_ladder_disposition = FailureMode.TABLE_WITHHELD
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_WITHHELD_KIND,
            engine="qwen",
            detail="table withheld after row-binding contradiction",
            data={"table_id": "0", "reason": "row_binding_contradiction"},
        )
    )

    records = finalized_page_records(state)
    assert records[0].output.table_floor_body is True
    assert records[0].output.table_corroboration is None

    pipeline._phase_assemble(state, out_dir)
    trust_payload = json.loads((out_dir / "doc" / "tables_trust.json").read_text(encoding="utf-8"))
    assert 1 in trust_payload["untrusted_pages"]
    assert trust_payload["counts_by_kind"].get(TABLE_LADDER_WITHHELD_KIND) == 1
    assert "structure_class_row_corroborated" not in trust_payload["counts_by_kind"]


def test_legacy_resume_replays_candidate_truncated_around_resolver_verbatim(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Legacy sidecars carrying unkeyed ``candidate_truncated`` events (with no
    ``candidate_id``) around a resolver must replay verbatim without collapsing
    ambiguous drops by engine, and preserve chronological resolution."""
    pdf_path = _make_pdf(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)

    # Write a legacy terminal sidecar with two unkeyed candidate_truncated events
    # separated by table_escalation_accepted.
    sidecar_dir = out_dir / "doc" / "pages"
    sidecar_dir.mkdir(parents=True)
    winning = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    legacy_sidecar = {
        "page_num": 1,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "terminal": True,
        "engine": "gemini",
        "winning_output": winning.to_dict(),
        "audit_events": [
            {
                "kind": "candidate_truncated",
                "engine": "qwen",
                "detail": "legacy drop 1",
                "data": {},
            },
            {
                "kind": "table_escalation_accepted",
                "engine": "gemini",
                "detail": "escalation accepted",
                "data": {},
            },
            {
                "kind": "candidate_truncated",
                "engine": "qwen",
                "detail": "legacy drop 2",
                "data": {},
            },
        ],
    }
    (sidecar_dir / "00001.json").write_text(json.dumps(legacy_sidecar), encoding="utf-8")

    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    pipeline._restore_terminal_page_state(state, 1, winning, out_dir)

    kinds = [ev.kind for ev in state.events if ev.page_num == 1]
    assert kinds == [
        "candidate_truncated",
        "table_escalation_accepted",
        "candidate_truncated",
    ]
    audit = build_run_audit(state)
    audit_kinds = [ev.kind for ev in audit.events if ev.page_num == 1]
    assert audit_kinds == [
        "candidate_truncated",
        "table_escalation_accepted",
        "candidate_truncated",
    ]
    trust = build_tables_trust("doc.pdf", audit.events)
    assert 1 in trust.pages
    assert trust.counts_by_kind().get("candidate_truncated") == 1


def test_saved_body_override_preserves_corroboration_for_a_and_clears_for_unrelated_b(
    tmp_path: Path,
) -> None:
    """P0 saved-body binding in both directions:
    1. Provisional corroboration picks grid A, later selection picks clean B,
       and ``saved_body`` still carries A -> ``table_corroboration`` and
       distrust stay bound to A (never silently blessed as clean SUCCESS).
    2. Selection picks corroborated A, and ``saved_body`` substitutes unrelated
       clean grid B -> stale ``table_corroboration`` from A is cleared."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    # Direction 1: provisional corroborated A -> later clean B -> saved_body = A.
    state1 = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state1, 1)
    assert rec_a.output.table_corroboration is not None
    saved_body_a = f"## Page 1\n\n{rec_a.output.text}"

    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
    )
    state1.pages[1].attempts.append(clean_b)
    state1.pages[1].best_output = clean_b

    recs_a_over_b = finalized_page_records(state1, saved_body=saved_body_a)
    out_a_over_b = recs_a_over_b[0].output
    assert out_a_over_b.table_corroboration is not None
    assert out_a_over_b.status is PageStatus.WARNING
    assert out_a_over_b.audit_passed is False
    assert out_a_over_b.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED
    trust_1 = build_tables_trust(
        "doc.pdf",
        state1.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs_a_over_b),
    )
    assert 1 in trust_1.pages
    assert trust_1.counts_by_kind().get("structure_class_row_corroborated") == 1

    # Direction 2: selection picks corroborated A -> saved_body substitutes
    # clean grid B backed by an audited clean attempt (or whole-page resolver).
    state2 = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    clean_b2 = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
    )
    state2.pages[1].attempts.append(clean_b2)
    recs_b_over_a = finalized_page_records(state2, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_b_over_a[0].output.table_corroboration is None


def test_assemble_metadata_agrees_with_tables_trust_on_derived_floor_override(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """P1: terminal ``metadata.json`` trust note must include derived
    ``structure_floor_overrode_ladder`` and match ``tables_trust.json``."""
    from socr.core.audit_kinds import TABLE_LADDER_ACCEPTED_KIND

    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    no_grid = PageOutput(
        page_num=1,
        text="prose without a grid",
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
    )
    p.attempts = [no_grid]
    p.best_output = no_grid
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_ACCEPTED_KIND,
            engine="qwen",
            detail="ladder accepted table 0",
            data={"table_id": "0"},
        )
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)
    pipeline._phase_assemble(state, out_dir)

    trust_payload = json.loads((out_dir / "doc" / "tables_trust.json").read_text(encoding="utf-8"))
    meta_payload = json.loads((out_dir / "doc" / "metadata.json").read_text(encoding="utf-8"))
    assert trust_payload["counts_by_kind"].get("structure_floor_overrode_ladder") == 1
    assert f"{trust_payload['table_flags_n']} flag(s)" in (meta_payload.get("error") or "")


def test_late_table_emission_invalid_retires_corroboration_and_syncs_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When a corroborated page later hits ``TABLE_EMISSION_INVALID`` during
    final-body assembly, ``table_corroboration`` clears, ``table_structure_failed``
    flags the floor, and ``metadata.json`` agrees with ``tables_trust.json``."""
    from unittest.mock import patch

    from ocr_output_contract import assemble_pages

    state = _row_corroborated_state(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.DEEPSEEK,
            enabled_engines=[EngineType.DEEPSEEK],
            agentic=False,
            quiet=True,
            native_first=True,
            save_figures=True,
        )
    )
    monkeypatch.setattr(pipeline, "_resolve_judge_model", lambda: "")

    invalid_final = assemble_pages(
        [r"| A | \multicolumn{2}{c}{B} |" + "\n| --- | --- |\n| 1 | 2 |"]
    )
    with patch.object(pipeline, "_describe_and_embed_figures", return_value=invalid_final):
        pipeline._phase_assemble(state, out_dir)

    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text(encoding="utf-8"))
    assert "table_corroboration" not in sidecar["winning_output"]
    assert sidecar["winning_output"]["failure_mode"] == FailureMode.TABLE_EMISSION_INVALID.value

    trust_payload = json.loads((out_dir / "doc" / "tables_trust.json").read_text(encoding="utf-8"))
    meta_payload = json.loads((out_dir / "doc" / "metadata.json").read_text(encoding="utf-8"))
    assert 1 in trust_payload["untrusted_pages"]
    assert "structure_class_row_corroborated" not in trust_payload["counts_by_kind"]
    assert trust_payload["counts_by_kind"].get("table_structure_failed") == 1
    assert f"{trust_payload['table_flags_n']} flag(s)" in (meta_payload.get("error") or "")


def test_live_table_counts_and_offline_refinalize_respect_final_corroboration_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """P1: (a) live ``_record_table_counts`` sees ``verified_text == 1`` once a
    provisionally corroborated page is superseded by a clean passing grid;
    (b) offline refinalize of page 2 does not revive page 1's retired row
    warning; (c) ``_rebuild_page`` clears inherited ``table_corroboration`` on
    a two-reader replacement."""
    from socr.core.audit_kinds import TABLE_LADDER_ACCEPTED_KIND, TABLE_LADDER_WITHHELD_KIND
    from socr.refinalize.table_readers import VerifiedTableMatch
    from socr.refinalize.table_rebuild import _rebuild_page
    from socr.refinalize.tables import _live_sidecar_sets, _write_audit_and_trust

    # (a) Live table counts after provisional corroboration -> clean judged grid.
    clean_body = f"{NATIVE_PROSE}\n\n{COMPLETE_MD}"
    state = _row_corroborated_state(tmp_path)
    state.pages[1].own_layer_text = clean_body
    state.pages[1].own_layer_word_reference = clean_body
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pipeline = _make_pipeline(monkeypatch)
    finalized_page_record(state, 1)
    assert any(ev.kind == "structure_class_row_corroborated" for ev in state.events)

    clean = PageOutput(
        page_num=1,
        text=clean_body,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        judge_outcome="completed",
        confidence=0.95,
    )
    state.pages[1].attempts.append(clean)
    state.pages[1].best_output = clean
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_LADDER_ACCEPTED_KIND,
            engine="gemini",
            detail="table accepted by ladder",
            data={"table_id": "p1-t0"},
        )
    )
    pipeline._phase_assemble(state, out_dir)
    assert state.table_counts is not None
    assert state.table_counts["verified_text"] == 1
    assert not (out_dir / "doc" / "tables_trust.json").exists()

    # (b) Offline refinalize: page 1 is a TABLE_WITHHELD floor whose
    # table_corroboration is None, while audit_log.json keeps historical
    # structure_class_row_corroborated. Rebuilding trust must NOT revive it.
    ref_dir = tmp_path / "ref_doc"
    pages_dir = ref_dir / "pages"
    pages_dir.mkdir(parents=True)
    sc1_path = pages_dir / "00001.json"
    sc2_path = pages_dir / "00002.json"
    sc1_path.write_text(
        json.dumps(
            {
                "page_num": 1,
                "status": "error",
                "winning_output": {
                    "page_num": 1,
                    "text": "[page 1 failed: unverifiable table — see image]",
                    "status": "error",
                    "table_floor_body": True,
                },
            }
        ),
        encoding="utf-8",
    )
    sc2_path.write_text(
        json.dumps(
            {
                "page_num": 2,
                "status": "success",
                "winning_output": {"page_num": 2, "text": COMPLETE_MD, "status": "success"},
            }
        ),
        encoding="utf-8",
    )
    (ref_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": "doc.pdf",
                "event_count": 2,
                "counts": {
                    "structure_class_row_corroborated": 1,
                    TABLE_LADDER_WITHHELD_KIND: 1,
                },
                "events": [
                    {
                        "page_num": 1,
                        "kind": "structure_class_row_corroborated",
                        "engine": "qwen",
                        "detail": "provisional corroboration",
                        "data": {},
                    },
                    {
                        "page_num": 1,
                        "kind": TABLE_LADDER_WITHHELD_KIND,
                        "engine": "qwen",
                        "detail": "withheld floor",
                        "data": {"table_id": "0"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    lbl, ditto, row_corrob = _live_sidecar_sets([sc1_path, sc2_path])
    assert row_corrob == {1: False, 2: False}
    trust = _write_audit_and_trust(
        ref_dir,
        {"key": "doc.pdf"},
        [],
        label_unverified_pages=lbl,
        ditto_unresolved_pages=ditto,
        row_corroborated_pages=row_corrob,
    )
    assert 1 in trust.pages
    assert "structure_class_row_corroborated" not in trust.counts_by_kind()
    assert trust.counts_by_kind().get(TABLE_LADDER_WITHHELD_KIND) == 1

    # (c) _rebuild_page clears stale table_corroboration from base_output.
    old_sidecar = {
        "page_num": 1,
        "status": "warning",
        "failure_mode": "header_binding_unverified",
        "audit_passed": False,
        "engine": "qwen",
        "winning_output": {
            "page_num": 1,
            "text": RAGGED_GOOD_MD,
            "status": "warning",
            "engine": "qwen",
            "failure_mode": "header_binding_unverified",
            "audit_passed": False,
            "table_corroboration": {"engine": "qwen", "bound": 3, "total": 3},
        },
        "audit_events": [],
    }
    match = VerifiedTableMatch(
        tier="tier1",
        winner_source="gemini",
        winner_pair="gemini+qwen",
        reader_a_model="gemini-2.5-pro",
        reader_b_model="qwen3-vl:30b-a3b-instruct",
        body_markdown=COMPLETE_MD,
    )
    new_sc, _new_body, _ev = _rebuild_page(
        old_sidecar,
        match,
        bucket="unverified",
    )
    assert "table_corroboration" not in new_sc["winning_output"]


def test_a_b_a_transitions_via_finalized_page_records(tmp_path: Path) -> None:
    """Drive genuine ``A -> B -> A`` corroboration transitions through the real
    ``finalized_page_records`` seam, verifying repeat suppression and transition
    preservation."""
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    att_a = state.pages[1].attempts[0]
    att_b = PageOutput(
        page_num=1,
        text=RAGGED_ALT_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=False,
        confidence=0.5,
    )

    finalized_page_records(state)
    finalized_page_records(state)
    state.pages[1].attempts = [att_b]
    state.pages[1].best_output = att_b
    finalized_page_records(state)
    finalized_page_records(state)
    state.pages[1].attempts = [att_a]
    state.pages[1].best_output = att_a
    finalized_page_records(state)
    finalized_page_records(state)

    corrob = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert [ev.engine for ev in corrob] == ["qwen", "gemini", "qwen"]


def test_saved_body_restores_row_unverified_markers_and_original_evidence(
    tmp_path: Path,
) -> None:
    """P0: stripping ``<!-- row unverified -->`` from a saved corroborated grid
    must not drop row markers on either the fast path or the reattachment path,
    and reattachment must preserve original ``extra_numbers`` / ``skipped_native_rows``."""
    # Build a 20-row table where row 19 has one unmatched token (19/20 = 95%
    # binds, clearing ROW_CORROBORATION_MIN = 36/39, while row 19 is unbound
    # and contributes an extra number).
    rows_20 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(20)]
    native_words_20: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_20):
        native_words_20 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_20 = (0.0, 0.0, 200.0, 10.0 + len(rows_20) * 20.0)

    def _ragged_20(corrupt_last: bool) -> str:
        lines = ["| Year | A | B |", "|---|---|---|", "| units |"]
        for i, (yr, a, b) in enumerate(rows_20):
            if corrupt_last and i == 19:
                lines.append(f"| {yr} | 999.9 | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    corrob_att = PageOutput(
        page_num=1,
        text=_ragged_20(corrupt_last=True),
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        confidence=0.5,
    )
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.attempts = [corrob_att]
    p.best_output = corrob_att
    p.native_words = native_words_20
    p.detected_table_bboxes = [region_20]
    state.pages[1] = p

    orig_rec = finalized_page_record(state, 1)
    orig_tc = orig_rec.output.table_corroboration
    assert orig_tc is not None
    assert "<!-- row unverified -->" in (orig_rec.output.text or "")
    assert orig_tc["extra_numbers"], "fixture sanity: unbound row must record extra_numbers"

    # Strip the row marker from the saved body.
    stripped_body = (orig_rec.output.text or "").replace(" <!-- row unverified -->", "")
    assert "row unverified" not in stripped_body

    # Fast path (selection still picks corroborated A): marker is restored.
    fast_rec = finalized_page_records(state, saved_body=f"## Page 1\n\n{stripped_body}")[0]
    assert "<!-- row unverified -->" in (fast_rec.output.text or "")

    # Reattachment path (later clean B is selected, saved_body still ships stripped A):
    # marker is restored AND extra_numbers / skipped_native_rows match original.
    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b
    reattached_rec = finalized_page_records(state, saved_body=f"## Page 1\n\n{stripped_body}")[0]
    assert "<!-- row unverified -->" in (reattached_rec.output.text or "")
    assert reattached_rec.output.table_corroboration is not None
    assert reattached_rec.output.table_corroboration["extra_numbers"] == orig_tc["extra_numbers"]
    assert (
        reattached_rec.output.table_corroboration["skipped_native_rows"]
        == orig_tc["skipped_native_rows"]
    )


def test_offline_refinalize_preserves_corroboration_under_dissent_and_missing_sidecar(
    tmp_path: Path,
) -> None:
    """P0: (a) retaining the existing corroborated grid under reader dissent
    must preserve ``table_corroboration`` and keep ``structure_class_row_corroborated``
    live in ``tables_trust.json``; (b) a missing sidecar for page 1 must fall
    back to chronological history rather than silently retiring page 1's distrust."""
    from socr.refinalize.table_readers import VerifiedTableMatch
    from socr.refinalize.table_rebuild import _rebuild_page
    from socr.refinalize.tables import _live_sidecar_sets, _write_audit_and_trust

    # (a) Existing corroborated grid retained with dissenting reader.
    corrob_sidecar = {
        "page_num": 1,
        "status": "warning",
        "failure_mode": "header_binding_unverified",
        "audit_passed": False,
        "engine": "qwen",
        "winning_output": {
            "page_num": 1,
            "text": RAGGED_GOOD_MD,
            "status": "warning",
            "engine": "qwen",
            "failure_mode": "header_binding_unverified",
            "audit_passed": False,
            "table_corroboration": {"engine": "qwen", "bound": 3, "total": 3},
        },
        "audit_events": [],
    }
    dissent_match = VerifiedTableMatch(
        tier="2_existing",
        winner_source="existing",
        winner_pair="existing+gemini",
        reader_a_model="qwen3-vl:30b-a3b-instruct",
        reader_b_model="gemini-2.5-pro",
        body_markdown=RAGGED_GOOD_MD,
        keep_existing_body=True,
        dissenting_readers=(
            {
                "reader": "lighton",
                "model": "lightonocr-2",
                "outcome": "disagrees",
                "diff_count": 2,
            },
        ),
    )
    new_sc, _body, dissent_ev = _rebuild_page(corrob_sidecar, dissent_match, bucket="unverified")
    assert new_sc["winning_output"].get("table_corroboration") == {
        "engine": "qwen",
        "bound": 3,
        "total": 3,
    }

    doc_dir = tmp_path / "dissent_doc"
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)
    sc1_path = pages_dir / "00001.json"
    sc1_path.write_text(json.dumps(new_sc), encoding="utf-8")
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": "doc.pdf",
                "event_count": 1,
                "counts": {"structure_class_row_corroborated": 1},
                "events": [
                    {
                        "page_num": 1,
                        "kind": "structure_class_row_corroborated",
                        "engine": "qwen",
                        "detail": "corroborated qwen",
                        "data": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lbl, ditto, row_corrob = _live_sidecar_sets([sc1_path])
    assert row_corrob == {1: True}
    trust_dissent = _write_audit_and_trust(
        doc_dir,
        {"key": "doc.pdf"},
        [dissent_ev],
        label_unverified_pages=lbl,
        ditto_unresolved_pages=ditto,
        row_corroborated_pages=row_corrob,
    )
    assert 1 in trust_dissent.pages
    assert trust_dissent.counts_by_kind().get("structure_class_row_corroborated") == 1

    # (b) Page 1's sidecar is missing on disk; rebuilding trust from page 2's
    # sidecar alone must NOT drop page 1's live corroboration warning.
    missing_dir = tmp_path / "missing_sc_doc"
    missing_pages = missing_dir / "pages"
    missing_pages.mkdir(parents=True)
    sc2_path = missing_pages / "00002.json"
    sc2_path.write_text(
        json.dumps(
            {
                "page_num": 2,
                "status": "success",
                "winning_output": {"page_num": 2, "text": COMPLETE_MD, "status": "success"},
            }
        ),
        encoding="utf-8",
    )
    (missing_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": "doc.pdf",
                "event_count": 1,
                "counts": {"structure_class_row_corroborated": 1},
                "events": [
                    {
                        "page_num": 1,
                        "kind": "structure_class_row_corroborated",
                        "engine": "qwen",
                        "detail": "corroborated page 1",
                        "data": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lbl2, ditto2, row_corrob2 = _live_sidecar_sets([sc2_path])
    assert 1 not in row_corrob2
    trust_missing = _write_audit_and_trust(
        missing_dir,
        {"key": "doc.pdf"},
        [],
        label_unverified_pages=lbl2,
        ditto_unresolved_pages=ditto2,
        row_corroborated_pages=row_corrob2,
    )
    assert 1 in trust_missing.pages
    assert trust_missing.counts_by_kind().get("structure_class_row_corroborated") == 1


def test_saved_body_preserves_clean_same_grid_winner_and_binds_a_after_b_detail(
    tmp_path: Path,
) -> None:
    """P1: (a) when both A and B are corroborated and saved_body ships A after
    B without a resolver, both the sidecar and ``tables_trust`` bind to A's
    observation (not stale B's detail); (b) when an independently accepted
    clean winner B happens to carry the exact same grid bytes as historical A,
    saving B's own body must NOT resurrect A's warning or demote B."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    # (a) Corroborated A (qwen, bbox_union) -> Corroborated B (gemini, different header)
    # -> saved_body ships A while B is selected.
    state_ab = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state_ab, 1)
    assert rec_a.output.table_corroboration is not None
    saved_a = f"## Page 1\n\n{rec_a.output.text}"

    att_b = PageOutput(
        page_num=1,
        text=RAGGED_ALT_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=False,
        confidence=0.5,
    )
    state_ab.pages[1].attempts = [att_b]
    state_ab.pages[1].best_output = att_b
    rec_b = finalized_page_record(state_ab, 1)
    assert rec_b.output.table_corroboration is not None
    assert rec_b.output.table_corroboration["engine"] == "gemini"

    # Now finalize with saved_body = A THREE TIMES while B is still selected:
    # must NOT oscillate (qwen, gemini, qwen, gemini, qwen), and output.engine
    # must identify qwen (the grid's actual author), not gemini.
    recs_saved_a = finalized_page_records(state_ab, saved_body=saved_a)
    recs_saved_a_2 = finalized_page_records(state_ab, saved_body=saved_a)
    recs_saved_a_3 = finalized_page_records(state_ab, saved_body=saved_a)
    for recs in (recs_saved_a, recs_saved_a_2, recs_saved_a_3):
        assert recs[0].output.engine == "qwen"
        assert recs[0].output.table_corroboration is not None
        assert recs[0].output.table_corroboration["engine"] == "qwen"
        assert recs[0].output.table_corroboration["header_text"] == "| Year | A | B |"
    corrob_evs = [ev for ev in state_ab.events if ev.kind == "structure_class_row_corroborated"]
    assert [ev.engine for ev in corrob_evs] == ["qwen", "gemini", "qwen"]
    trust_ab = build_tables_trust(
        "doc.pdf",
        state_ab.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs_saved_a_3),
    )
    assert trust_ab.counts_by_kind().get("structure_class_row_corroborated") == 1
    assert corrob_evs[-1].data.get("header_lines") == ["| Year | A | B |"]

    # (b) Historical unjudged A produced COMPLETE_MD -> later independently
    # accepted clean B produces the exact same COMPLETE_MD -> saved_body = B.
    state_same = _row_corroborated_state(tmp_path, text=COMPLETE_MD)
    rec_hist = finalized_page_record(state_same, 1)
    assert rec_hist.output.table_corroboration is not None

    clean_same = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        judge_outcome="completed",
        confidence=0.95,
    )
    state_same.pages[1].own_layer_text = COMPLETE_MD
    state_same.pages[1].own_layer_word_reference = COMPLETE_MD
    state_same.pages[1].attempts.append(clean_same)
    state_same.pages[1].best_output = clean_same

    recs_same = finalized_page_records(state_same, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_same[0].output.table_corroboration is None
    assert recs_same[0].output.failure_mode is not FailureMode.HEADER_BINDING_UNVERIFIED


def test_saved_body_adding_clean_second_table_preserves_corroborated_first_table(
    tmp_path: Path,
) -> None:
    """P0: a saved body carrying previously corroborated grid A PLUS a clean
    second table B (with B selected) must not drop A's corroboration warning."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        judge_outcome="completed",
        confidence=0.95,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b

    combined_saved = f"## Page 1\n\n{RAGGED_GOOD_MD}\n\n{COMPLETE_MD}"
    recs = finalized_page_records(state, saved_body=combined_saved)
    out = recs[0].output
    assert out.table_corroboration is not None
    assert out.table_corroboration["engine"] == "qwen"
    assert out.audit_passed is False
    assert out.status is PageStatus.WARNING
    assert out.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert 1 in trust.pages
    assert trust.counts_by_kind().get("structure_class_row_corroborated") == 1


def test_offline_dissent_spliced_replacement_clears_old_corroboration_but_keeps_distrust(
    tmp_path: Path,
) -> None:
    """P1: when offline refinalization splices NEW replacement table blocks
    into existing prose under reader dissent (``winner_source != 'existing'``,
    ``keep_existing_body=True``), ``_rebuild_page`` must NOT copy the old grid's
    ``table_corroboration`` onto the replacement numbers, while ``tables_trust``
    must still keep the page untrusted under dissent."""
    from socr.refinalize.table_readers import VerifiedTableMatch
    from socr.refinalize.table_rebuild import _rebuild_page
    from socr.refinalize.tables import _live_sidecar_sets, _write_audit_and_trust

    old_sc = {
        "page_num": 1,
        "status": "warning",
        "failure_mode": "header_binding_unverified",
        "audit_passed": False,
        "engine": "qwen",
        "winning_output": {
            "page_num": 1,
            "text": RAGGED_GOOD_MD,
            "status": "warning",
            "engine": "qwen",
            "failure_mode": "header_binding_unverified",
            "audit_passed": False,
            "table_corroboration": {"engine": "qwen", "bound": 3, "total": 3},
        },
        "audit_events": [],
    }
    spliced_dissent = VerifiedTableMatch(
        tier="1_strict_ab",
        winner_source="ocria",
        winner_pair="ocria+lighton",
        reader_a_model="ocria-1",
        reader_b_model="lightonocr-2",
        body_markdown=f"{NATIVE_PROSE}\n\n{COMPLETE_MD}",
        keep_existing_body=True,
        dissenting_readers=(
            {
                "reader": "qwen3vl",
                "model": "qwen3-vl:30b-a3b-instruct",
                "outcome": "disagrees",
                "diff_count": 1,
            },
        ),
    )
    new_sc, _body, dissent_ev = _rebuild_page(old_sc, spliced_dissent, bucket="unverified")
    # Old grid's table_corroboration must NOT be copied onto replacement numbers.
    assert "table_corroboration" not in new_sc["winning_output"]

    doc_dir = tmp_path / "spliced_dissent"
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)
    sc1_path = pages_dir / "00001.json"
    sc1_path.write_text(json.dumps(new_sc), encoding="utf-8")
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": "doc.pdf",
                "event_count": 1,
                "counts": {"structure_class_row_corroborated": 1},
                "events": [
                    {
                        "page_num": 1,
                        "kind": "structure_class_row_corroborated",
                        "engine": "qwen",
                        "detail": "prior corroborated qwen",
                        "data": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lbl, ditto, row_corrob = _live_sidecar_sets([sc1_path])
    trust = _write_audit_and_trust(
        doc_dir,
        {"key": "doc.pdf"},
        [dissent_ev],
        label_unverified_pages=lbl,
        ditto_unresolved_pages=ditto,
        row_corroborated_pages=row_corrob,
    )
    assert 1 in trust.pages


def test_saved_body_with_two_separately_corroborated_tables_keeps_both_warnings(
    tmp_path: Path,
) -> None:
    """P0: saving two separately corroborated tables (Qwen flagging 999.9 and
    Gemini flagging 888.8) together on one page must preserve BOTH inline
    ``<!-- row unverified -->`` markers and BOTH values in ``extra_numbers`` --
    both when Gemini is selected and when a clean third candidate is selected."""
    rows_20 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(20)]
    native_words_20: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_20):
        native_words_20 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_20 = (0.0, 0.0, 200.0, 10.0 + len(rows_20) * 20.0)

    def _ragged_with_wrong_last(header: str, wrong_val: str) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for i, (yr, a, b) in enumerate(rows_20):
            if i == 19:
                lines.append(f"| {yr} | {wrong_val} | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    qwen_md = _ragged_with_wrong_last("| Year | Q1 | Q2 |", "999.9")
    gemini_md = _ragged_with_wrong_last("| Year | G1 | G2 |", "888.8")

    pdf_path = _make_pdf(tmp_path)
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_20
    p.detected_table_bboxes = [region_20]

    qwen_att = PageOutput(
        page_num=1, text=qwen_md, status=PageStatus.SUCCESS, engine="qwen", audit_passed=False
    )
    p.attempts = [qwen_att]
    p.best_output = qwen_att
    state.pages[1] = p
    rec_q = finalized_page_record(state, 1)
    assert "999.9" in (rec_q.output.text or "") and "<!-- row unverified -->" in (
        rec_q.output.text or ""
    )

    gemini_att = PageOutput(
        page_num=1, text=gemini_md, status=PageStatus.SUCCESS, engine="gemini", audit_passed=False
    )
    p.attempts = [gemini_att]
    p.best_output = gemini_att
    rec_g = finalized_page_record(state, 1)
    assert "888.8" in (rec_g.output.text or "") and "<!-- row unverified -->" in (
        rec_g.output.text or ""
    )

    # Save BOTH unmarked tables together while Gemini is selected.
    combined_unmarked = f"## Page 1\n\n{qwen_md}\n\n{gemini_md}"
    rec_both_g = finalized_page_records(state, saved_body=combined_unmarked)[0]
    rec_both_g_2 = finalized_page_records(state, saved_body=combined_unmarked)[0]
    lines_g = (rec_both_g.output.text or "").splitlines()
    assert any("999.9" in ln and "<!-- row unverified -->" in ln for ln in lines_g)
    assert any("888.8" in ln and "<!-- row unverified -->" in ln for ln in lines_g)
    tc_g = rec_both_g.output.table_corroboration
    assert tc_g is not None
    assert "999.9" in tc_g["extra_numbers"] and "888.8" in tc_g["extra_numbers"]
    assert tc_g["joint_measured"] is True
    assert tc_g["clears"] is False
    assert len(tc_g["extra_numbers"]) == 61
    # Second identical call appends no duplicate combined event.
    evs_after_g = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert len(evs_after_g) == 3  # qwen, gemini, combined qwen+gemini
    assert "joint_clears=False" in evs_after_g[-1].detail
    assert rec_both_g_2.output.table_corroboration == tc_g

    # Now select a clean third candidate while the saved body still holds both.
    clean_c = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="deepseek",
        audit_passed=True,
        judge_outcome="completed",
    )
    p.attempts = [clean_c]
    p.best_output = clean_c
    rec_both_c = finalized_page_records(state, saved_body=combined_unmarked)[0]
    lines_c = (rec_both_c.output.text or "").splitlines()
    assert any("999.9" in ln and "<!-- row unverified -->" in ln for ln in lines_c)
    assert any("888.8" in ln and "<!-- row unverified -->" in ln for ln in lines_c)
    tc_c = rec_both_c.output.table_corroboration
    assert tc_c is not None
    assert "999.9" in tc_c["extra_numbers"] and "888.8" in tc_c["extra_numbers"]
    assert rec_both_c.output.audit_passed is False
    assert rec_both_c.output.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED
    # Composite attribution: do not credit DeepSeek C when none of C's tables shipped.
    assert rec_both_c.output.engine == "qwen+gemini"
    assert rec_both_c.output.provider_id == ""
    assert rec_both_c.output.provider_model == ""
    assert rec_both_c.output.provider_backend == ""
    # Failed joint corroboration surfaces distinctly in tables_trust.json.
    trust_both = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages={1: True},
    ).to_dict()
    assert trust_both["row_corroboration_failed_pages"] == [1]
    assert trust_both["pages"]["1"]["row_corroboration_failed"] is True


def test_saved_body_reattachment_keeps_provider_attribution_consistent(
    tmp_path: Path,
) -> None:
    """P1: when reattachment switches ``engine`` from Gemini to Qwen, it must
    restore Qwen's provider fields when Qwen's attempt is available and clear
    Gemini's provider fields when it is not (never mix Qwen + Gemini metadata)."""
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    qwen_att = state.pages[1].attempts[0]
    qwen_att.provider_id = "local-qwen"
    qwen_att.provider_model = "qwen3-vl:30b-a3b-instruct"
    qwen_att.provider_backend = "ollama"
    rec_q = finalized_page_record(state, 1)
    saved_q = f"## Page 1\n\n{rec_q.output.text}"

    gemini_att = PageOutput(
        page_num=1,
        text=RAGGED_ALT_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id="gemini-pro",
        provider_model="gemini-2.5-pro",
        provider_backend="gemini-api",
        audit_passed=False,
    )
    # Case 1: Qwen attempt still present -> restores Qwen provider attribution.
    state.pages[1].attempts = [qwen_att, gemini_att]
    state.pages[1].best_output = gemini_att
    # Force Gemini to be selected by placing only Gemini in attempts? Keep Qwen
    # as a non-winning attempt by making Gemini clean so Gemini wins selection.
    clean_gemini = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id="gemini-pro",
        provider_model="gemini-2.5-pro",
        provider_backend="gemini-api",
        audit_passed=True,
    )
    state.pages[1].attempts = [qwen_att, clean_gemini]
    state.pages[1].best_output = clean_gemini
    rec_with_att = finalized_page_records(state, saved_body=saved_q)[0]
    assert rec_with_att.output.engine == "qwen"
    assert rec_with_att.output.provider_id == "local-qwen"
    assert rec_with_att.output.provider_model == "qwen3-vl:30b-a3b-instruct"
    assert rec_with_att.output.provider_backend == "ollama"

    # Case 2: Qwen attempt removed, but original observation recorded provider
    # metadata -> still restores local-qwen accurately.
    state.pages[1].attempts = [clean_gemini]
    state.pages[1].best_output = clean_gemini
    rec_from_ev = finalized_page_records(state, saved_body=saved_q)[0]
    assert rec_from_ev.output.engine == "qwen"
    assert rec_from_ev.output.provider_id == "local-qwen"
    assert rec_from_ev.output.provider_model == "qwen3-vl:30b-a3b-instruct"
    assert rec_from_ev.output.provider_backend == "ollama"

    # Case 2b: Legacy event lacking recorded provider metadata + Qwen attempt
    # absent -> clears Gemini provider fields rather than mixing providers.
    for ev in state.events:
        if ev.kind == "structure_class_row_corroborated":
            for key in ("provider_id", "provider_model", "provider_backend"):
                ev.data.pop(key, None)
    rec_without_att = finalized_page_records(state, saved_body=saved_q)[0]
    assert rec_without_att.output.engine == "qwen"
    assert rec_without_att.output.provider_id == ""
    assert rec_without_att.output.provider_model == ""
    assert rec_without_att.output.provider_backend == ""

    # Case 3: Same-engine local-qwen restored over remote-qwen -> restores local-qwen.
    remote_qwen = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="qwen",
        provider_id="remote-qwen",
        provider_model="remote-qwen-vllm",
        provider_backend="vllm",
        audit_passed=True,
    )
    state.pages[1].attempts = [qwen_att, remote_qwen]
    state.pages[1].best_output = remote_qwen
    rec_same_eng = finalized_page_records(state, saved_body=saved_q)[0]
    assert rec_same_eng.output.engine == "qwen"
    assert rec_same_eng.output.provider_id == "local-qwen"
    assert rec_same_eng.output.provider_model == "qwen3-vl:30b-a3b-instruct"
    assert rec_same_eng.output.provider_backend == "ollama"


def test_combined_event_preserves_unrecorded_contributing_source_and_subset_remeasures(
    tmp_path: Path,
) -> None:
    """Round-6 P0 & P1:
    (a) P0: Qwen A recorded -> saved A+B finalized with Gemini B selected for
        the FIRST time (never pre-recorded separately) -> Clean C selected with
        same saved A+B -> BOTH 999.9 and 888.8 stay marked and in extra_numbers!
    (b) P1: Two-table candidate (20/20 clean table 1 + 19/20 disputed 888.8
        table 2 = 39/40 overall) -> saving ONLY table 1 reports 20/20,
        extra_numbers=[], unbound_rows=[[]] (no measurements from removed table 2)."""
    rows_20 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(20)]
    native_words_20: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_20):
        native_words_20 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_20 = (0.0, 0.0, 200.0, 10.0 + len(rows_20) * 20.0)

    def _ragged(header: str, wrong_last: str | None) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for i, (yr, a, b) in enumerate(rows_20):
            if wrong_last is not None and i == 19:
                lines.append(f"| {yr} | {wrong_last} | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    # (a) First-time B in combined event -> survives Clean C finalization.
    qwen_md = _ragged("| Year | Q1 | Q2 |", "999.9")
    gemini_md = _ragged("| Year | G1 | G2 |", "888.8")
    pdf_path = _make_pdf(tmp_path, "first_time_b.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_20
    p.detected_table_bboxes = [region_20]
    qwen_att = PageOutput(
        page_num=1, text=qwen_md, status=PageStatus.SUCCESS, engine="qwen", audit_passed=False
    )
    p.attempts = [qwen_att]
    p.best_output = qwen_att
    state.pages[1] = p
    finalized_page_record(state, 1)  # Only Qwen A recorded so far!

    # Select Gemini B WITHOUT calling finalized_page_record(state, 1) first.
    gemini_att = PageOutput(
        page_num=1, text=gemini_md, status=PageStatus.SUCCESS, engine="gemini", audit_passed=False
    )
    p.attempts = [gemini_att]
    p.best_output = gemini_att
    combined_saved = f"## Page 1\n\n{qwen_md}\n\n{gemini_md}"
    rec1 = finalized_page_records(state, saved_body=combined_saved)[0]
    assert rec1.output.table_corroboration is not None
    assert "999.9" in rec1.output.table_corroboration["extra_numbers"]
    assert "888.8" in rec1.output.table_corroboration["extra_numbers"]

    # Now select Clean C and finalize the SAME saved bytes.
    clean_c = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="deepseek",
        audit_passed=True,
        judge_outcome="completed",
    )
    p.attempts = [clean_c]
    p.best_output = clean_c
    rec2 = finalized_page_records(state, saved_body=combined_saved)[0]
    lines2 = (rec2.output.text or "").splitlines()
    assert any("999.9" in ln and "<!-- row unverified -->" in ln for ln in lines2)
    assert any("888.8" in ln and "<!-- row unverified -->" in ln for ln in lines2)
    assert rec2.output.table_corroboration is not None
    assert "999.9" in rec2.output.table_corroboration["extra_numbers"]
    assert "888.8" in rec2.output.table_corroboration["extra_numbers"]

    # (b) Two-table source (T1 clean 20/20 + T2 disputed 888.8 = 39/40):
    # saving ONLY T1 reports 20/20, extra_numbers=[], unbound_rows=[[]].
    rows_40 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(40)]
    native_words_40: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_40):
        native_words_40 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_40 = (0.0, 0.0, 200.0, 10.0 + len(rows_40) * 20.0)

    def _half(header: str, start: int, wrong_offset: int | None) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for offset in range(20):
            yr, a, b = rows_40[start + offset]
            if wrong_offset is not None and offset == wrong_offset:
                lines.append(f"| {yr} | 888.8 | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    t1_clean = _half("| Year | T1A | T1B |", 0, None)
    t2_bad = _half("| Year | T2A | T2B |", 20, 19)
    two_table_md = f"{t1_clean}\n\n{t2_bad}"

    pdf2 = _make_pdf(tmp_path, "subset_multi.pdf")
    state2 = DocumentState(handle=DocumentHandle.from_path(pdf2))
    p2 = PageState(page_num=1)
    p2.is_born_digital = True
    p2.native_text = NATIVE_PROSE
    p2.has_tables = True
    p2.native_words = native_words_40
    p2.detected_table_bboxes = [region_40]
    multi_att = PageOutput(
        page_num=1,
        text=two_table_md,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
    )
    p2.attempts = [multi_att]
    p2.best_output = multi_att
    state2.pages[1] = p2

    full_rec = finalized_page_record(state2, 1)
    assert full_rec.output.table_corroboration is not None
    assert full_rec.output.table_corroboration["bound"] == 39
    assert full_rec.output.table_corroboration["total"] == 40
    assert "888.8" in full_rec.output.table_corroboration["extra_numbers"]

    subset_rec = finalized_page_records(state2, saved_body=f"## Page 1\n\n{t1_clean}")[0]
    tc_sub = subset_rec.output.table_corroboration
    assert tc_sub is not None
    assert tc_sub["bound"] == 20
    assert tc_sub["total"] == 20
    assert tc_sub["extra_numbers"] == []
    assert tc_sub["unbound_rows"] == [[]]
    assert tc_sub["header_text"] == "| Year | T1A | T1B |"

    # (c) Round-7 P0: with clean_other selected (so saved_body reaches
    # reconciliation instead of the floor guard), marking the page
    # prior_ocr_layer_suspect and tampering native_words to agree with 888.8
    # must NOT erase T2's 888.8 warning!
    clean_other = PageOutput(
        page_num=1, text=COMPLETE_MD, status=PageStatus.SUCCESS, engine="gemini", audit_passed=True
    )
    p2.attempts = [clean_other]
    p2.best_output = clean_other
    p2.prior_ocr_layer_suspect = True
    p2.native_words = [
        (w[0], w[1], w[2], w[3], "888.8" if w[4] == "139.0" else w[4]) for w in native_words_40
    ]
    sub_t2_rec = finalized_page_records(state2, saved_body=f"## Page 1\n\n{t2_bad}")[0]
    tc_t2 = sub_t2_rec.output.table_corroboration
    assert tc_t2 is not None
    assert tc_t2["bound"] == 19 and tc_t2["total"] == 20
    assert "888.8" in tc_t2["extra_numbers"]
    assert any(
        "888.8" in ln and "<!-- row unverified -->" in ln
        for ln in (sub_t2_rec.output.text or "").splitlines()
    )

    # (d) Round-7 P1: missing native_words still yields exact T1 20/20 via
    # per_block_evidence, and a legacy event without per_block_evidence reports
    # subset counts unavailable (never copies stale 39/40 + 888.8).
    p2.prior_ocr_layer_suspect = False
    p2.native_words = []
    sub_no_words = finalized_page_records(state2, saved_body=f"## Page 1\n\n{t1_clean}")[0]
    assert sub_no_words.output.table_corroboration is not None
    assert sub_no_words.output.table_corroboration["bound"] == 20
    assert sub_no_words.output.table_corroboration["total"] == 20
    assert sub_no_words.output.table_corroboration["extra_numbers"] == []

    # Legacy event lacking per_block_evidence + missing native_words.
    for ev in state2.events:
        if ev.kind == "structure_class_row_corroborated":
            ev.data.pop("per_block_evidence", None)
    # Keep only the original 2-table legacy event (strip the T1/T2 subset events).
    state2.events = [state2.events[0]]
    legacy_sub = finalized_page_records(state2, saved_body=f"## Page 1\n\n{t1_clean}")[0]
    assert legacy_sub.output.table_corroboration is not None
    assert legacy_sub.output.table_corroboration["bound"] == 0
    assert legacy_sub.output.table_corroboration["total"] == 0
    assert legacy_sub.output.table_corroboration["extra_numbers"] == []


def test_prepended_clean_table_shifts_sidecar_unbound_rows_and_identical_grid_keeps_provider(
    tmp_path: Path,
) -> None:
    """Round-7 P1:
    (a) Prepending a clean table before a selected corroborated table shifts
        both the inline marker AND ``output.table_corroboration['unbound_rows']``
        from ``[[19]]`` to ``[[], [19]]``.
    (b) Two same-engine attempts carrying identical table grids from different
        providers (local-qwen vs remote-qwen) restore the original observed
        provider attribution rather than misattributing to the second attempt."""
    rows_20 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(20)]
    native_words_20: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_20):
        native_words_20 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_20 = (0.0, 0.0, 200.0, 10.0 + len(rows_20) * 20.0)

    lines = ["| Year | A | B |", "|---|---|---|", "| units |"]
    for i, (yr, a, b) in enumerate(rows_20):
        lines.append(f"| {yr} | {'999.9' if i == 19 else a} | {b} |")
    corrob_md = "\n".join(lines) + "\n"

    pdf_path = _make_pdf(tmp_path, "prepend_and_provider.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_20
    p.detected_table_bboxes = [region_20]
    local_att = PageOutput(
        page_num=1,
        text=f"Local prose.\n\n{corrob_md}",
        status=PageStatus.SUCCESS,
        engine="qwen",
        provider_id="local-qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
        provider_backend="ollama",
        audit_passed=False,
    )
    p.attempts = [local_att]
    p.best_output = local_att
    state.pages[1] = p
    rec_orig = finalized_page_record(state, 1)
    assert rec_orig.output.table_corroboration is not None
    assert rec_orig.output.table_corroboration["unbound_rows"] == [[19]]

    # (a) Prepend a clean table before the selected corroborated table.
    prepended_saved = f"## Page 1\n\n{COMPLETE_MD}\n\n{corrob_md}"
    rec_prep = finalized_page_records(state, saved_body=prepended_saved)[0]
    assert rec_prep.output.table_corroboration is not None
    assert rec_prep.output.table_corroboration["unbound_rows"] == [[], [19]]
    assert any(
        "999.9" in ln and "<!-- row unverified -->" in ln
        for ln in (rec_prep.output.text or "").splitlines()
    )

    # (b) Add a second same-engine remote-qwen attempt with the EXACT SAME grid
    # and different prose, then select a clean third candidate and restore local A.
    remote_same_grid = PageOutput(
        page_num=1,
        text=f"Remote prose.\n\n{corrob_md}",
        status=PageStatus.SUCCESS,
        engine="qwen",
        provider_id="remote-qwen",
        provider_model="remote-qwen-vllm",
        provider_backend="vllm",
        audit_passed=False,
    )
    clean_other = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id="gemini-pro",
        provider_model="gemini-2.5-pro",
        provider_backend="gemini-api",
        audit_passed=True,
    )
    p.attempts = [local_att, remote_same_grid, clean_other]
    p.best_output = clean_other
    rec_restored = finalized_page_records(state, saved_body=f"## Page 1\n\n{corrob_md}")[0]
    assert rec_restored.output.engine == "qwen"
    assert rec_restored.output.provider_id == "local-qwen"
    assert rec_restored.output.provider_model == "qwen3-vl:30b-a3b-instruct"
    assert rec_restored.output.provider_backend == "ollama"


def test_reordering_two_tables_preserves_cross_block_extra_numbers(
    tmp_path: Path,
) -> None:
    """Round-8 P0: two tables that each use ``100.0`` while the native layer
    prints ``100.0`` once must keep ``extra_numbers=['100.0']`` when the saved
    body reverses their order (never lose the cross-block discrepancy via
    independent per-block consumption)."""
    rows_40 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(40)]
    native_words_40: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_40):
        native_words_40 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_40 = (0.0, 0.0, 200.0, 10.0 + len(rows_40) * 20.0)

    def _half(header: str, start: int, dup_val_offset: int | None) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for offset in range(20):
            yr, a, b = rows_40[start + offset]
            if dup_val_offset is not None and offset == dup_val_offset:
                lines.append(f"| {yr} | 100.0 | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    # Both T1 (row 0) and T2 (row 19) contain 100.0, while native prints 100.0 once.
    t1 = _half("| Year | T1A | T1B |", 0, None)
    t2 = _half("| Year | T2A | T2B |", 20, 19)

    pdf_path = _make_pdf(tmp_path, "reorder_dup.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_40
    p.detected_table_bboxes = [region_40]
    att = PageOutput(
        page_num=1,
        text=f"{t1}\n\n{t2}",
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
    )
    p.attempts = [att]
    p.best_output = att
    state.pages[1] = p

    orig = finalized_page_record(state, 1)
    assert orig.output.table_corroboration is not None
    assert "100.0" in orig.output.table_corroboration["extra_numbers"]

    # Reverse the two unchanged tables in saved_body: cross-block extra 100.0
    # must survive both with admissible native_words AND without native_words.
    reordered = f"## Page 1\n\n{t2}\n\n{t1}"
    rec_reordered = finalized_page_records(state, saved_body=reordered)[0]
    assert rec_reordered.output.table_corroboration is not None
    assert "100.0" in rec_reordered.output.table_corroboration["extra_numbers"]

    # When native_words are absent (e.g., resume) and a later passing candidate
    # is selected while saved_body still ships the reordered two-table multiset,
    # the original source's cross-block discrepancy must still survive.
    clean_other = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    p.attempts = [att, clean_other]
    p.best_output = clean_other
    p.native_words = []
    rec_reordered_no_words = finalized_page_records(state, saved_body=reordered)[0]
    assert rec_reordered_no_words.output.table_corroboration is not None
    assert "100.0" in rec_reordered_no_words.output.table_corroboration["extra_numbers"]


def test_combined_joint_scoring_resume_and_unmatched_table_attribution(
    tmp_path: Path,
) -> None:
    """Round-9 P0 & P1:
    (a) P0: separately corroborated sources combined in ``saved_body`` are
        measured jointly against admissible ``native_words`` (61 excess tokens,
        ``clears=False`` on overlapping tables; 2 excess tokens, ``clears=True``
        on disjoint tables), preserve that joint measurement across resume when
        ``native_words`` disappears, and never fabricate summed ``bound/total``
        when combined for the first time without admissible ``native_words``.
    (b) P1: adding an unmatched third table absent from clean DeepSeek C must
        NOT inherit DeepSeek C's engine or provider attribution; known
        contributors are preserved and the unmatched block is marked ``unknown``,
        while shipping C's actual table credits C as a composite contributor."""
    rows_20 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(20)]
    native_words_20: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_20):
        native_words_20 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_20 = (0.0, 0.0, 200.0, 10.0 + len(rows_20) * 20.0)

    def _ragged(header: str, wrong_last: str) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for i, (yr, a, b) in enumerate(rows_20):
            lines.append(f"| {yr} | {wrong_last if i == 19 else a} | {b} |")
        return "\n".join(lines) + "\n"

    qwen_md = _ragged("| Year | Q1 | Q2 |", "999.9")
    gemini_md = _ragged("| Year | G1 | G2 |", "888.8")
    third_unknown_md = (
        "| Item | X | Y |\n|---|---|---|\n| Alpha | 1.0 | 2.0 |\n| Beta | 3.0 | 4.0 |\n"
    )

    pdf_path = _make_pdf(tmp_path, "round9_combined.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_20
    p.detected_table_bboxes = [region_20]
    qwen_att = PageOutput(
        page_num=1,
        text=qwen_md,
        status=PageStatus.SUCCESS,
        engine="qwen",
        provider_id="local-qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
        provider_backend="ollama",
        audit_passed=False,
    )
    p.attempts = [qwen_att]
    p.best_output = qwen_att
    state.pages[1] = p
    finalized_page_record(state, 1)

    gemini_att = PageOutput(
        page_num=1,
        text=gemini_md,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id="gemini-pro",
        provider_model="gemini-2.5-pro",
        provider_backend="gemini-api",
        audit_passed=False,
    )
    p.attempts = [gemini_att]
    p.best_output = gemini_att
    finalized_page_record(state, 1)

    clean_deepseek = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="deepseek",
        provider_id="deepseek-api",
        provider_model="deepseek-chat",
        provider_backend="deepseek",
        audit_passed=True,
        judge_outcome="completed",
    )
    p.attempts = [clean_deepseek]
    p.best_output = clean_deepseek

    # (b1) Multi-source + unmatched third table absent from DeepSeek C.
    saved_with_unknown = f"## Page 1\n\n{qwen_md}\n\n{gemini_md}\n\n{third_unknown_md}"
    rec_unk = finalized_page_records(state, saved_body=saved_with_unknown)[0]
    assert rec_unk.output.engine == "qwen+gemini+unknown"
    assert rec_unk.output.provider_id == ""
    assert rec_unk.output.provider_model == ""
    assert rec_unk.output.provider_backend == ""
    assert rec_unk.output.table_corroboration is not None
    assert rec_unk.output.table_corroboration["joint_measured"] is True
    assert rec_unk.output.table_corroboration["clears"] is False
    assert len(rec_unk.output.table_corroboration["extra_numbers"]) == 61

    # (b2) Single-source + unmatched third table absent from DeepSeek C.
    saved_single_unk = f"## Page 1\n\n{qwen_md}\n\n{third_unknown_md}"
    rec_single_unk = finalized_page_records(state, saved_body=saved_single_unk)[0]
    assert rec_single_unk.output.engine == "qwen+unknown"
    assert rec_single_unk.output.provider_id == ""
    assert rec_single_unk.output.provider_model == ""
    assert rec_single_unk.output.provider_backend == ""

    # (b3) Multi-source + Clean DeepSeek C's actual table.
    saved_with_c = f"## Page 1\n\n{qwen_md}\n\n{gemini_md}\n\n{COMPLETE_MD}"
    rec_with_c = finalized_page_records(state, saved_body=saved_with_c)[0]
    assert rec_with_c.output.engine == "qwen+gemini+deepseek"
    assert rec_with_c.output.provider_id == ""
    assert rec_with_c.output.provider_model == ""
    assert rec_with_c.output.provider_backend == ""

    # (a1) Resume without native_words reuses prior joint measurement (61 extras).
    p.native_words = []
    rec_resumed = finalized_page_records(
        state, saved_body=f"## Page 1\n\n{gemini_md}\n\n{qwen_md}"
    )[0]
    assert rec_resumed.output.table_corroboration is not None
    assert rec_resumed.output.table_corroboration["joint_measured"] is True
    assert rec_resumed.output.table_corroboration["clears"] is False
    assert len(rec_resumed.output.table_corroboration["extra_numbers"]) == 61

    # (a2) First-time combination with no admissible native_words and no prior
    # joint event never fabricates summed 38/40 counts.
    state.events = [
        ev
        for ev in state.events
        if not (ev.kind == "structure_class_row_corroborated" and ev.data.get("combined"))
    ]
    rec_unmeasured = finalized_page_records(
        state, saved_body=f"## Page 1\n\n{qwen_md}\n\n{gemini_md}"
    )[0]
    assert rec_unmeasured.output.table_corroboration is not None
    assert rec_unmeasured.output.table_corroboration["joint_measured"] is False
    assert rec_unmeasured.output.table_corroboration["bound"] == 0
    assert rec_unmeasured.output.table_corroboration["total"] == 0
    assert "999.9" in rec_unmeasured.output.table_corroboration["extra_numbers"]
    assert "888.8" in rec_unmeasured.output.table_corroboration["extra_numbers"]


def test_two_of_three_table_subset_without_native_words_keeps_per_block_extras(
    tmp_path: Path,
) -> None:
    """Round-10 P1: when a 3-table corroborated source records per-block excess
    numbers (999.9 in T1, 888.8 in T2, clean T3) and ``native_words`` is later
    unavailable, saving just [T1, T2] keeps joint bound/total unknown (0/0)
    while preserving ['999.9', '888.8'] as a lower bound on both the output and
    the audit event, and preserves ``per_block_evidence`` for subsequent [T1]
    subsets."""
    rows_60 = [(2000 + i, float(100 + i), float(200 + i)) for i in range(60)]
    native_words_60: list[tuple] = []
    for i, (yr, a, b) in enumerate(rows_60):
        native_words_60 += _row_words(10.0 + i * 20.0, [str(yr), str(a), str(b)])
    region_60 = (0.0, 0.0, 200.0, 10.0 + len(rows_60) * 20.0)

    def _slice(header: str, start: int, wrong_last: str | None) -> str:
        lines = [header, "|---|---|---|", "| units |"]
        for offset in range(20):
            yr, a, b = rows_60[start + offset]
            if wrong_last is not None and offset == 19:
                lines.append(f"| {yr} | {wrong_last} | {b} |")
            else:
                lines.append(f"| {yr} | {a} | {b} |")
        return "\n".join(lines) + "\n"

    t1 = _slice("| Year | T1A | T1B |", 0, "999.9")
    t2 = _slice("| Year | T2A | T2B |", 20, "888.8")
    t3 = _slice("| Year | T3A | T3B |", 40, None)

    pdf_path = _make_pdf(tmp_path, "two_of_three.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    p = PageState(page_num=1)
    p.is_born_digital = True
    p.native_text = NATIVE_PROSE
    p.has_tables = True
    p.native_words = native_words_60
    p.detected_table_bboxes = [region_60]
    three_att = PageOutput(
        page_num=1,
        text=f"{t1}\n\n{t2}\n\n{t3}",
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
    )
    p.attempts = [three_att]
    p.best_output = three_att
    state.pages[1] = p

    orig = finalized_page_record(state, 1)
    assert orig.output.table_corroboration is not None
    assert "999.9" in orig.output.table_corroboration["extra_numbers"]
    assert "888.8" in orig.output.table_corroboration["extra_numbers"]

    # Switch to a clean candidate and clear native_words (resume without words).
    clean_other = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    p.attempts = [three_att, clean_other]
    p.best_output = clean_other
    p.native_words = []

    rec_two = finalized_page_records(state, saved_body=f"## Page 1\n\n{t1}\n\n{t2}")[0]
    tc_two = rec_two.output.table_corroboration
    assert tc_two is not None
    assert tc_two["bound"] == 0
    assert tc_two["total"] == 0
    assert "999.9" in tc_two["extra_numbers"]
    assert "888.8" in tc_two["extra_numbers"]
    two_lines = (rec_two.output.text or "").splitlines()
    assert any("999.9" in ln and "<!-- row unverified -->" in ln for ln in two_lines)
    assert any("888.8" in ln and "<!-- row unverified -->" in ln for ln in two_lines)
    latest_ev = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"][-1]
    assert "999.9" in latest_ev.data["extra_numbers"]
    assert "888.8" in latest_ev.data["extra_numbers"]

    # Narrowing further to [T1] alone still recovers T1's exact per-block counts!
    rec_one = finalized_page_records(state, saved_body=f"## Page 1\n\n{t1}")[0]
    tc_one = rec_one.output.table_corroboration
    assert tc_one is not None
    assert tc_one["bound"] == 19
    assert tc_one["total"] == 20
    assert tc_one["extra_numbers"] == ["999.9"]


def test_edited_saved_body_corroborated_table_fails_closed_and_stays_in_trust(
    tmp_path: Path,
) -> None:
    """PR #1471 review (blocking P0): editing even ONE numeric cell of a
    corroborated table in ``saved_body`` (point repair, patch, re-padded pipes)
    misses exact block sha256 digests and MUST NOT clear ``table_corroboration``
    or drop the page out of ``tables_trust.json``."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    edited_md = RAGGED_GOOD_MD.replace("| 2019 | 110.0 | 210.0 |", "| 2019 |  111.0  | 210.0 |")
    saved_edited = f"## Page 1\n\n{edited_md}"

    # (a) With admissible native_words: re-measures edited grid, marks unbound
    # row, records extra_numbers=['111.0'] and clears=False, keeps page in trust
    # with row_corroboration_failed=True, and stays idempotent on repeat calls.
    recs1 = finalized_page_records(state, saved_body=saved_edited)
    recs2 = finalized_page_records(state, saved_body=saved_edited)
    out = recs1[0].output
    assert out.table_corroboration is not None
    assert out.table_corroboration["edited_saved_body"] is True
    assert out.table_corroboration["clears"] is False
    assert "111.0" in out.table_corroboration["extra_numbers"]
    assert any(
        "111.0" in ln and "<!-- row unverified -->" in ln for ln in (out.text or "").splitlines()
    )
    assert out.audit_passed is False
    assert out.status is PageStatus.WARNING
    assert out.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED
    evs = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert len(evs) == 1
    assert recs2[0].output.table_corroboration == out.table_corroboration

    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs1),
    )
    assert 1 in trust.pages
    assert trust.counts_by_kind().get("structure_class_row_corroborated") == 1
    trust_dict = trust.to_dict()
    assert trust_dict["row_corroboration_failed_pages"] == [1]
    assert trust_dict["pages"]["1"]["row_corroboration_failed"] is True

    # (b) Even when native_words is absent (resume) and a clean candidate B won
    # selection while corroborated A is active in the epoch, shipping edited A'
    # fails closed and never credits Clean B.
    state_no_words = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    finalized_page_record(state_no_words, 1)
    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id="gemini-pro",
        provider_model="gemini-2.5-pro",
        provider_backend="gemini-api",
        audit_passed=True,
    )
    state_no_words.pages[1].attempts.append(clean_b)
    state_no_words.pages[1].best_output = clean_b
    state_no_words.pages[1].native_words = []
    recs_nw = finalized_page_records(state_no_words, saved_body=saved_edited)
    out_nw = recs_nw[0].output
    assert out_nw.table_corroboration is not None
    assert out_nw.table_corroboration["edited_saved_body"] is True
    assert out_nw.table_corroboration["joint_measured"] is False
    assert out_nw.engine == "qwen"
    assert out_nw.provider_id == ""
    trust_nw = build_tables_trust(
        "doc.pdf",
        state_no_words.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs_nw),
    )
    assert 1 in trust_nw.pages


def test_legacy_empty_fingerprint_corroboration_and_pre_resolver_guards(
    tmp_path: Path,
) -> None:
    """PR #1471 review (cubic P1/P2 + gitty medium):
    1. Legacy empty-fingerprint ``table_corroboration`` does NOT wildcard onto
       a clean replacement table in ``saved_body``.
    2. ``_find_event_for_block`` stops at the latest active whole-page resolver
       and never resurrects pre-resolver corroboration.
    3. ``build_tables_trust`` with ``Mapping[int, bool]`` enforces post-resolver
       chronology so a stale ``{1: True}`` sidecar cannot re-enable a
       pre-resolver corroboration event.
    4. Passing corroboration omits ``row_corroboration_failed_pages`` from
       ``tables_trust.json``; failed joint corroboration surfaces it."""
    from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND

    # (1) Legacy empty-fingerprint table_corroboration + clean replacement.
    state_legacy = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    legacy_att = state_legacy.pages[1].attempts[0]
    legacy_att.table_corroboration = {"engine": "qwen", "bound": 3, "total": 3}
    clean_rep = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    state_legacy.pages[1].attempts.append(clean_rep)
    rec_legacy = finalized_page_records(state_legacy, saved_body=f"## Page 1\n\n{COMPLETE_MD}")[0]
    assert rec_legacy.output.table_corroboration is None
    assert rec_legacy.output.failure_mode is not FailureMode.HEADER_BINDING_UNVERIFIED

    # (2) Pre-resolver corroboration never resurrected after active page resolver.
    state_res = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    finalized_page_record(state_res, 1)
    state_res.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_TWO_READER_VERIFIED_KIND,
            engine="qwen+gemini",
            detail="two readers agreed",
            data={"dissenting_readers": []},
        )
    )
    clean_after = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    state_res.pages[1].attempts = [clean_after]
    state_res.pages[1].best_output = clean_after
    rec_after = finalized_page_records(state_res, saved_body=f"## Page 1\n\n{RAGGED_GOOD_MD}")[0]
    assert rec_after.output.table_corroboration is None
    assert rec_after.output.audit_passed is True

    # (3) Mapping branch in build_tables_trust rejects pre-resolver corroboration
    # even when a stale sidecar mapping reports {1: True}.
    trust_stale_map = build_tables_trust(
        "doc.pdf",
        state_res.events,
        row_corroborated_pages={1: True},
    )
    assert 1 not in trust_stale_map.pages

    # (4) Normal passing corroboration omits row_corroboration_failed_pages.
    state_pass = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    finalized_page_record(state_pass, 1)
    trust_pass = build_tables_trust("doc.pdf", state_pass.events).to_dict()
    assert "row_corroboration_failed_pages" not in trust_pass
    assert "row_corroboration_failed" not in trust_pass["pages"]["1"]


def test_failed_final_body_validation_falls_back_to_chronological_trust(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """PR #1471 review (cubic P1, orchestrator.py:11789): when ``has_text`` is
    True and final-body split validation fails (``final_records is None``),
    ``_phase_assemble`` must pass ``records=None`` (not ``pre_records``) so
    ``tables_trust.json`` retains chronological audit distrust fail-closed."""
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    # Record a corroboration event, then make pre_records select a clean candidate
    # so pre_records would retire distrust if erroneously passed on failed final body.
    finalized_page_record(state, 1)
    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        judge_outcome="completed",
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b

    out_dir = tmp_path / "out"
    pipeline = _make_pipeline(monkeypatch)
    # Force final-body split mismatch (0 bodies != 1 page) -> final_records is None.
    monkeypatch.setattr("ocr_output_contract.split_native_pages", lambda _text: [])

    pipeline._phase_assemble(state, out_dir)
    doc_dir = out_dir / state.handle.stem
    trust = json.loads((doc_dir / "tables_trust.json").read_text())
    assert 1 in trust["untrusted_pages"]
    assert trust["counts_by_kind"].get("structure_class_row_corroborated") == 1


def test_prior_resolver_cannot_clear_later_corroborated_edited_saved_body(
    tmp_path: Path,
) -> None:
    """PR #1471 Round-2 review (gitty Medium): when an earlier whole-page
    resolver fired for reading A, and a later retry A2 comes back corroborated
    and is first finalized via an edited saved body A2' (1 cell altered), the
    prior resolver must NOT clear A2's corroboration warning or trust entry."""
    from socr.core.tables_trust import (
        TABLE_TWO_READER_VERIFIED_KIND,
        row_corroborated_pages_from_records,
    )

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    # Earlier reading A had a whole-page resolver recorded in state.events.
    state.events.append(
        AuditEvent(
            page_num=1,
            kind=TABLE_TWO_READER_VERIFIED_KIND,
            engine="qwen+gemini",
            detail="earlier reading A resolved",
            data={"dissenting_readers": []},
        )
    )
    # Retry reading A2 is now selected and corroborated, first finalized through
    # saved_body carrying A2' (one cell edited to an uncorroborated value).
    edited_a2 = RAGGED_GOOD_MD.replace("20.0", "999.9", 1)
    assert edited_a2 != RAGGED_GOOD_MD
    saved_edited = f"## Page 1\n\n{edited_a2}"

    recs = finalized_page_records(state, saved_body=saved_edited)
    out = recs[0].output
    assert out.table_corroboration is not None
    assert out.table_corroboration["edited_saved_body"] is True
    assert out.table_corroboration["clears"] is False
    assert out.audit_passed is False
    assert out.status is PageStatus.WARNING
    assert out.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED

    # The post-resolver corroboration event must follow the earlier resolver,
    # keeping page 1 untrusted in tables_trust.json.
    assert state.events[-1].kind == "structure_class_row_corroborated"
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert 1 in trust.pages
    assert trust.to_dict()["row_corroboration_failed_pages"] == [1]


def test_remeasure_subset_preserves_optional_corroboration_metadata(
    tmp_path: Path,
) -> None:
    """PR #1471 Round-2 review (cubic P2): ``_remeasure_subset`` must preserve
    ``clears``, ``edited_saved_body``, and ``joint_measured`` in the emitted
    subset event so repeated finalization does not drop trust metadata."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    two_tables_edited = f"{RAGGED_GOOD_MD.replace('20.0', '999.9', 1)}\n\n{RAGGED_ALT_MD}"
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    # First finalize with edited two-table saved body -> emits event carrying
    # clears=False, edited_saved_body=True, joint_measured=True.
    recs_two = finalized_page_records(state, saved_body=f"## Page 1\n\n{two_tables_edited}")
    assert recs_two[0].output.table_corroboration is not None
    ev_two = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"][-1]
    assert ev_two.data.get("edited_saved_body") is True
    assert ev_two.data.get("joint_measured") is True
    assert ev_two.data.get("clears") is False

    # Now a clean candidate wins selection, and saved_body ships ONLY the first
    # edited table (a 1-table subset of the recorded two-table event).
    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b
    subset_md = RAGGED_GOOD_MD.replace("20.0", "999.9", 1)

    recs_sub_1 = finalized_page_records(state, saved_body=f"## Page 1\n\n{subset_md}")
    recs_sub_2 = finalized_page_records(state, saved_body=f"## Page 1\n\n{subset_md}")
    assert recs_sub_1[0].output.table_corroboration is not None
    assert recs_sub_2[0].output.table_corroboration == recs_sub_1[0].output.table_corroboration

    corrob_evs = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    # Exactly one subset event emitted (idempotent across repeated finalization).
    assert len(corrob_evs) == 2
    sub_data = corrob_evs[-1].data
    assert sub_data.get("edited_saved_body") is True
    assert sub_data.get("joint_measured") is True
    assert sub_data.get("clears") is False

    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs_sub_2),
    )
    assert trust.to_dict()["row_corroboration_failed_pages"] == [1]


def test_gh1473_unmeasured_attempt_does_not_clear_saved_body_corroboration(
    tmp_path: Path,
) -> None:
    """GH-1473 (1): an earlier ``audit_passed`` attempt with ``table_corroboration=None``
    that has no measurement evidence (no admissible ``native_words``, no clean resolver
    event) must NOT clear corroboration distrust when ``saved_body`` matches its tables."""
    from dataclasses import replace as _replace
    from socr.core.tables_trust import row_corroborated_pages_from_records

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    unmeasured_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
        table_corroboration=None,
    )
    # Keep corroborated A as the selected output while native_words are absent,
    # with unmeasured B as an earlier audit_passed attempt AND an unrelated
    # same-engine event (Astra P0: must never be mistaken for a resolver).
    selected_a = _replace(rec_a.output, audit_passed=True)
    state.pages[1].best_output = selected_a
    state.pages[1].attempts = [unmeasured_b, selected_a]
    state.pages[1].native_words = []
    state.events.append(
        AuditEvent(page_num=1, kind="figure_presence_pass", engine="gemini", detail="unrelated")
    )

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs[0].output.table_corroboration is not None, (
        "GH-1473: unmeasured audit_passed attempt silently cleared table_corroboration"
    )
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert 1 in trust.pages

    # Positive control on the SAME fixture: admissible native_words + unmodified COMPLETE_MD
    # DOES clear table_corroboration (proving the negative cases below are non-vacuous and
    # a "never clear" mutant dies).
    pos_dir = tmp_path / "pos"
    pos_dir.mkdir()
    state_pos = _row_corroborated_state(pos_dir, text=RAGGED_GOOD_MD)
    rec_pos = finalized_page_record(state_pos, 1)
    selected_pos = _replace(rec_pos.output, audit_passed=True)
    state_pos.pages[1].best_output = selected_pos
    state_pos.pages[1].attempts = [unmeasured_b, selected_pos]
    recs_pos = finalized_page_records(state_pos, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_pos[0].output.table_corroboration is None, (
        "Positive control: admissible words + clearing COMPLETE_MD must clear corroboration"
    )

    # Fable/Astra check: a NON-ADMISSIBLE text layer (prior_ocr_layer_suspect=True)
    # whose words would otherwise clear COMPLETE_MD must STILL not clear distrust.
    suspect_dir = tmp_path / "suspect"
    suspect_dir.mkdir()
    state_suspect = _row_corroborated_state(suspect_dir, text=RAGGED_GOOD_MD)
    rec_s = finalized_page_record(state_suspect, 1)
    selected_s = _replace(rec_s.output, audit_passed=True)
    state_suspect.pages[1].best_output = selected_s
    state_suspect.pages[1].attempts = [unmeasured_b, selected_s]
    state_suspect.pages[1].prior_ocr_layer_suspect = True
    recs_s = finalized_page_records(state_suspect, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_s[0].output.table_corroboration is not None, (
        "GH-1473: non-admissible prior-OCR layer must not certify an unmeasured attempt clean"
    )

    # Fable/Astra P0 check: even when unmeasured B IS the selected output (selected_src is None)
    # after an earlier corroborated event, with native_words absent it must NOT clear distrust.
    sel_dir = tmp_path / "sel_unmeasured"
    sel_dir.mkdir()
    state_sel = _row_corroborated_state(sel_dir, text=RAGGED_GOOD_MD)
    rec_sel_a = finalized_page_record(state_sel, 1)
    assert rec_sel_a.output.table_corroboration is not None
    state_sel.pages[1].best_output = unmeasured_b
    state_sel.pages[1].attempts = [rec_sel_a.output, unmeasured_b]
    state_sel.pages[1].native_words = []
    recs_sel = finalized_page_records(state_sel, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_sel[0].output.table_corroboration is not None, (
        "GH-1473: unmeasured selected output with no native_words must not clear earlier distrust"
    )
    trust_sel = build_tables_trust(
        "doc.pdf",
        state_sel.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs_sel),
    )
    assert 1 in trust_sel.pages

    # Fable check: an admissible layer where corroborate_rows(att_text).clears is False
    # must NOT clear distrust (even when audit_passed=True and table_corroboration=None).
    bad_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD.replace("20.0", "999.9", 1),
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
        table_corroboration=None,
    )
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    state_bad = _row_corroborated_state(bad_dir, text=RAGGED_GOOD_MD)
    rec_bad = finalized_page_record(state_bad, 1)
    selected_bad = _replace(rec_bad.output, audit_passed=True)
    state_bad.pages[1].best_output = selected_bad
    state_bad.pages[1].attempts = [bad_b, selected_bad]
    recs_bad = finalized_page_records(state_bad, saved_body=f"## Page 1\n\n{bad_b.text}")
    assert recs_bad[0].output.table_corroboration is not None, (
        "GH-1473: attempt failing live corroborate_rows must not clear table_corroboration"
    )


def test_gh1473_remeasure_subset_per_block_does_not_inherit_joint_clears(
    tmp_path: Path,
) -> None:
    """GH-1473 (2): when ``_remeasure_subset`` takes the ``per_block_evidence`` branch
    for a 1-table subset of a 2-table source, it must NOT inherit the 2-table source's
    joint ``clears`` / ``joint_measured`` metadata."""
    from socr.core.structure_selection import _per_block_corroboration_evidence

    subset_md = RAGGED_GOOD_MD.replace("20.0", "999.9", 1)
    two_table_md = f"{subset_md}\n\n{RAGGED_ALT_MD}"
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    recs_two = finalized_page_records(state, saved_body=f"## Page 1\n\n{two_table_md}")
    assert recs_two[0].output.table_corroboration is not None

    # Record per_block_evidence on the 2-table event (as multi-table candidates carry),
    # set joint clears=True / joint_measured=True, strip per-block "clears" to exercise
    # the legacy per-block branch, then drop native_words and ship ONLY table 1.
    per_block = _per_block_corroboration_evidence(state, 1, two_table_md, "page")
    assert len(per_block) == 2
    for entry in per_block.values():
        entry.pop("clears", None)

    corrob_evs = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert corrob_evs
    corrob_evs[-1].data["clears"] = True
    corrob_evs[-1].data["joint_measured"] = True
    corrob_evs[-1].data["per_block_evidence"] = per_block

    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b
    state.pages[1].native_words = []
    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{subset_md}")
    assert recs[0].output.table_corroboration is not None
    sub_evs = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    sub_data = sub_evs[-1].data
    assert sub_data.get("clears") is None, (
        f"GH-1473: 1-table subset inherited joint clears={sub_data.get('clears')!r}"
    )
    assert sub_data.get("joint_measured") is False, (
        f"GH-1473: 1-table subset inherited joint_measured={sub_data.get('joint_measured')!r}"
    )


def test_gh1473_remeasure_subset_per_block_preserves_measured_false_without_parent_clears(
    tmp_path: Path,
) -> None:
    """GH-1473 (Astra P1 + Fable #1): ``_per_block_corroboration_evidence`` stores per-block
    ``clears``, and ``_remeasure_subset`` serializes that measured ``False`` even when the
    parent 2-table event has no top-level ``clears`` key (or has ``clears=True``), so
    ``tables_trust`` still flags the page in ``row_corroboration_failed_pages``."""
    from socr.core.structure_selection import _per_block_corroboration_evidence
    from socr.core.tables_trust import row_corroborated_pages_from_records

    subset_md = RAGGED_GOOD_MD.replace("20.0", "999.9", 1)
    two_table_md = f"{subset_md}\n\n{RAGGED_ALT_MD}"
    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    recs_two = finalized_page_records(state, saved_body=f"## Page 1\n\n{two_table_md}")
    assert recs_two[0].output.table_corroboration is not None

    per_block = _per_block_corroboration_evidence(state, 1, two_table_md, "page")
    assert len(per_block) == 2
    assert all("clears" in entry for entry in per_block.values())
    # Block 1 has the corrupted 999.9 cell -> its per-block clears must be False.
    block_1_entry = next(e for e in per_block.values() if e["clears"] is False)
    assert block_1_entry["clears"] is False

    corrob_evs = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"]
    assert corrob_evs
    # Parent carries NO top-level "clears" or "joint_measured" (normal multi-table producer).
    corrob_evs[-1].data.pop("clears", None)
    corrob_evs[-1].data.pop("joint_measured", None)
    corrob_evs[-1].data["per_block_evidence"] = per_block

    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b
    state.pages[1].native_words = []

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{subset_md}")
    assert recs[0].output.table_corroboration is not None
    sub_data = [ev for ev in state.events if ev.kind == "structure_class_row_corroborated"][-1].data
    assert sub_data.get("clears") is False
    assert sub_data.get("joint_measured") is True
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert trust.to_dict()["row_corroboration_failed_pages"] == [1]


def test_gh1473_low_bbox_coverage_falls_back_to_page_for_clean_candidate(
    tmp_path: Path,
) -> None:
    """GH-1473 (gitty #1): when ``detected_table_bboxes`` covers fewer than
    ``REGION_COVERAGE_MIN_SHARE`` of the candidate's rows, live verification must
    fall back to page-level corroboration (matching the producer) so a clean
    10-row candidate clears instead of failing on the 1-row bbox union."""
    from dataclasses import replace as _replace

    native_words_10: list[tuple] = []
    cand_lines = ["| Year | A | B |", "|---|---|---|"]
    for i in range(10):
        native_words_10 += _row_words(
            10.0 + i * 20.0, [str(2000 + i), f"{10 + i}.0", f"{20 + i}.0"]
        )
        cand_lines.append(f"| {2000 + i} | {10 + i}.0 | {20 + i}.0 |")
    clean_cand_md = "\n".join(cand_lines) + "\n"

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    selected_a = _replace(rec_a.output, audit_passed=True)
    clean_att = PageOutput(
        page_num=1,
        text=clean_cand_md,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
        table_corroboration=None,
    )
    state.pages[1].best_output = selected_a
    state.pages[1].attempts = [clean_att, selected_a]
    state.pages[1].native_words = native_words_10
    # Tiny bbox covering ONLY row 0 (y=10): 1/10 = 10% < REGION_COVERAGE_MIN_SHARE.
    # Without the page-level fallback, bbox-union sees 1/10 bound and keeps distrust.
    state.pages[1].detected_table_bboxes = [(0.0, 0.0, 200.0, 22.0)]

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{clean_cand_md}")
    assert recs[0].output.table_corroboration is None, (
        "GH-1473: low-coverage bbox union must fall back to page-level corroboration"
    )


def test_gh1473_edited_saved_body_does_not_clear_itself(
    tmp_path: Path,
) -> None:
    """GH-1473 (gitty + cubic P1): ``output.text`` already holds the saved body at
    the caller; measuring ``selected_text`` (not ``output.text``) ensures an
    edited saved table cannot self-clear an earlier failed corroboration event."""
    t1 = "| Year | A | B |\n|---|---|---|\n| 2018 | 10.0 | 20.0 |\n| 2019 | 11.0 | 21.0 |\n"
    t2 = "| Year | C | D |\n|---|---|---|\n| 2020 | 30.0 | 40.0 |\n| 2021 | 31.0 | 41.0 |\n"
    clean_two_md = f"{t1}\n{t2}"
    edited_saved_md = clean_two_md.replace("| Year | A | B |", "| Yr | Alpha | B |", 1)
    words_two = (
        _row_words(10.0, ["2018", "10.0", "20.0"])
        + _row_words(30.0, ["2019", "11.0", "21.0"])
        + _row_words(70.0, ["2020", "30.0", "40.0"])
        + _row_words(90.0, ["2021", "31.0", "41.0"])
    )

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    clean_two = PageOutput(
        page_num=1,
        text=clean_two_md,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.98,
        table_corroboration=None,
    )
    state.pages[1].native_words = words_two
    state.pages[1].detected_table_bboxes = [(0.0, 0.0, 200.0, 110.0)]
    state.pages[1].attempts.append(clean_two)
    state.pages[1].best_output = clean_two

    # Saved body has an edited header not present in selected_text or any attempt:
    # it must NOT clear itself even though its rows match native_words.
    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{edited_saved_md}")
    assert recs[0].output.table_corroboration is not None, (
        "GH-1473: an edited saved body must not clear itself when output.text == saved_text"
    )


def test_gh1473_two_table_clean_selected_clears_earlier_failed_event(
    tmp_path: Path,
) -> None:
    """GH-1473 regression: a clean 2-table selected output with an earlier failed
    corroboration event clears when measured against admissible page words."""
    t1 = "| Year | A | B |\n|---|---|---|\n| 2018 | 10.0 | 20.0 |\n| 2019 | 11.0 | 21.0 |\n"
    t2 = "| Year | C | D |\n|---|---|---|\n| 2020 | 30.0 | 40.0 |\n| 2021 | 31.0 | 41.0 |\n"
    clean_two_md = f"{t1}\n{t2}"
    words_two = (
        _row_words(10.0, ["2018", "10.0", "20.0"])
        + _row_words(30.0, ["2019", "11.0", "21.0"])
        + _row_words(70.0, ["2020", "30.0", "40.0"])
        + _row_words(90.0, ["2021", "31.0", "41.0"])
    )

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    clean_two = PageOutput(
        page_num=1,
        text=clean_two_md,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.98,
        table_corroboration=None,
    )
    state.pages[1].native_words = words_two
    state.pages[1].detected_table_bboxes = [(0.0, 0.0, 200.0, 110.0)]
    state.pages[1].attempts.append(clean_two)
    state.pages[1].best_output = clean_two

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{clean_two_md}")
    assert recs[0].output.table_corroboration is None, (
        "GH-1473: clean 2-table selected output should clear jointly against page words"
    )


def test_gh1484_no_bbox_abstains_even_when_clean_candidate_clears_at_page_level(
    tmp_path: Path,
) -> None:
    """GH-1484 (1): when ``detected_table_bboxes`` is empty, live candidate
    measurement must abstain (matching ``_row_corroboration_scan``) rather than
    scoring against whole-page ``native_words`` and clearing a prior failed
    corroboration event."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    clean_b = PageOutput(
        page_num=1,
        text=COMPLETE_MD,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.95,
        table_corroboration=None,
    )
    state.pages[1].attempts.append(clean_b)
    state.pages[1].best_output = clean_b
    state.pages[1].detected_table_bboxes = []

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs[0].output.table_corroboration is not None, (
        "GH-1484: empty detected_table_bboxes must abstain rather than clearing at page level"
    )
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert 1 in trust.pages

    # Positive control: with detected_table_bboxes restored, the exact same
    # clean candidate clears the prior failed corroboration event.
    pos_dir = tmp_path / "pos"
    pos_dir.mkdir()
    state_pos = _row_corroborated_state(pos_dir, text=RAGGED_GOOD_MD)
    rec_pos = finalized_page_record(state_pos, 1)
    assert rec_pos.output.table_corroboration is not None
    state_pos.pages[1].attempts.append(clean_b)
    state_pos.pages[1].best_output = clean_b
    recs_pos = finalized_page_records(state_pos, saved_body=f"## Page 1\n\n{COMPLETE_MD}")
    assert recs_pos[0].output.table_corroboration is None


def test_gh1484_text_only_sibling_block_not_certified_by_numeric_sibling(
    tmp_path: Path,
) -> None:
    """GH-1484 (2): on a two-table page (one numeric that clears, one text-only
    with ``total == 0``), the text-only block must NOT be certified clean by its
    numeric sibling and must stay distrusted when shipped in ``saved_body``."""
    from socr.core.tables_trust import row_corroborated_pages_from_records

    t_num = COMPLETE_MD
    t_text = "| Item | Note |\n|---|---|\n| Alpha | First note |\n| Beta | Second note |\n"
    clean_two_md = f"{t_num}\n{t_text}"

    state = _row_corroborated_state(tmp_path, text=RAGGED_GOOD_MD)
    rec_a = finalized_page_record(state, 1)
    assert rec_a.output.table_corroboration is not None

    clean_two = PageOutput(
        page_num=1,
        text=clean_two_md,
        status=PageStatus.SUCCESS,
        engine="gemini",
        audit_passed=True,
        confidence=0.98,
        table_corroboration=None,
    )
    state.pages[1].attempts.append(clean_two)
    state.pages[1].best_output = clean_two

    recs = finalized_page_records(state, saved_body=f"## Page 1\n\n{clean_two_md}")
    assert recs[0].output.table_corroboration is not None, (
        "GH-1484: text-only sibling block (total == 0) must not be certified clean"
    )
    trust = build_tables_trust(
        "doc.pdf",
        state.events,
        row_corroborated_pages=row_corroborated_pages_from_records(recs),
    )
    assert 1 in trust.pages

    # Positive control: shipping ONLY the numeric block that actually measured
    # rows (total > 0) clears the prior failed corroboration event.
    pos_dir = tmp_path / "pos"
    pos_dir.mkdir()
    state_pos = _row_corroborated_state(pos_dir, text=RAGGED_GOOD_MD)
    rec_pos = finalized_page_record(state_pos, 1)
    assert rec_pos.output.table_corroboration is not None
    state_pos.pages[1].attempts.append(clean_two)
    state_pos.pages[1].best_output = clean_two
    recs_pos = finalized_page_records(state_pos, saved_body=f"## Page 1\n\n{t_num}")
    assert recs_pos[0].output.table_corroboration is None
