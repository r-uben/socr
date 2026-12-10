"""Regression pins for W5-02 retirement of D1 (#1361) and D2 (GH-367).

Verifies:
- D1 (`_paid_reading_after_table_withhold`, `_undo_paid_after_table_withhold`,
  `_paid_lane_called`, `PAID_AFTER_TABLE_WITHHOLD_KIND`) is removed.
- D2 (`_adjudicate_clamped_table`) is removed while live `_cell_transcribe_budget_allows`,
  `_transcribe_cell_token`, `_apply_binding_adjudication_meta`, and `widen_scanned_evidence`
  (D7a) remain intact.
- Old sidecars containing legacy `"paid_after_table_withhold": true`, a
  `paid_reading_after_table_withhold` audit event, and a published `reading_dispute`
  verdict clause preserve BOTH the audit event and the verdict clause across a real
  `UnifiedPipeline.process()` resume.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import fitz

from socr.core.config import EngineType, PipelineConfig
from socr.core.providers import PROFILE_GEMINI
from socr.core.result import PageOutput, PageStatus
from socr.pipeline import orchestrator as orch
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.pipeline.agentic import PageDecision, ProviderAttempt
from socr.tables import source_evidence


def test_w5_02_d1_symbols_retired() -> None:
    assert not hasattr(UnifiedPipeline, "_paid_reading_after_table_withhold")
    assert not hasattr(UnifiedPipeline, "_undo_paid_after_table_withhold")
    assert not hasattr(UnifiedPipeline, "_paid_lane_called")
    assert not hasattr(orch, "PAID_AFTER_TABLE_WITHHOLD_KIND")
    assert not hasattr(orch, "PAID_AFTER_WITHHOLD_OUTCOMES")


def test_w5_02_d2_clamped_adjudication_retired_and_shared_helpers_kept() -> None:
    assert not hasattr(UnifiedPipeline, "_adjudicate_clamped_table")
    # Shared cell-transcribe helpers remain live for native table cell repair (#1253 / lane_native_tables)
    assert hasattr(UnifiedPipeline, "_cell_transcribe_budget_allows")
    assert hasattr(UnifiedPipeline, "_transcribe_cell_token")
    assert hasattr(UnifiedPipeline, "_render_adjudication_crop")
    # Legacy #1211 sidecar restore and replay_binding seam remain intact
    assert hasattr(UnifiedPipeline, "_apply_binding_adjudication_meta")
    assert hasattr(UnifiedPipeline, "_address_adjudication_items")
    # D7a kept per W5-02 empirical cost-benefit audit
    assert callable(source_evidence.widen_scanned_evidence)


def test_w5_02_legacy_sidecar_paid_after_table_withhold_ignored_cleanly() -> None:
    out = PageOutput.from_dict(
        {
            "page_num": 1,
            "text": "hello",
            "status": "warning",
            "failure_mode": "none",
            "engine": "gemini",
            "paid_after_table_withhold": True,
        }
    )
    assert out.page_num == 1
    assert out.text == "hello"
    assert not hasattr(out, "paid_after_table_withhold")


def test_w5_02_legacy_paid_after_withhold_event_and_clause_survive_process_resume(
    tmp_path: Path,
) -> None:
    """Pre-W5-02 terminal sidecar resumed through process() must keep both the legacy
    `paid_reading_after_table_withhold` audit event and the published `reading_dispute`
    verdict clause."""
    pdf = tmp_path / "legacy_d1.pdf"
    doc = fitz.open()
    for i in (1, 2):
        page = doc.new_page()
        page.insert_text(
            (72, 72), f"Legacy pre-W5-02 document page {i} body with enough prose to pass audit."
        )
    doc.save(str(pdf))
    doc.close()

    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        agentic=True,
        native_first=False,
        table_judge_ladder=False,
        check_text_coverage=False,
        describe_figure_crops=False,
        save_figures=False,
        write_manifest=True,
        primary_engine=EngineType.GEMINI,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.GEMINI],
        judge_backend="heuristic",
        quiet=True,
    )

    def _fake_route(page_num, ladder, run_provider, judge, **kwargs):
        body = f"Legacy pre-W5-02 document page {page_num} body with enough prose to pass audit."
        out = PageOutput(
            page_num=page_num,
            text=body,
            status=PageStatus.SUCCESS,
            engine="gemini",
            audit_passed=True,
            cost_usd=0.02,
        )
        att = ProviderAttempt(
            engine=EngineType.GEMINI,
            output=out,
            cost_usd=0.02,
            accepted=True,
            reason="ok",
            provider_id=PROFILE_GEMINI.id,
            model=PROFILE_GEMINI.model,
            backend=PROFILE_GEMINI.backend,
        )
        return PageDecision(page_num=page_num, final_output=out, attempts=[att], accepted=True)

    # Pass 1: produce valid terminal OCR sidecars with matching run fingerprint.
    pipe1 = UnifiedPipeline(cfg)
    with (
        patch("socr.pipeline.orchestrator.route_page", side_effect=_fake_route),
        patch.object(pipe1, "_available_engines_for_agentic", return_value=[PROFILE_GEMINI]),
        patch.object(pipe1, "_resolve_judge_model", return_value=""),
    ):
        pipe1.process(pdf, output_dir=out_dir)

    doc_dir = out_dir / "legacy_d1"
    sidecar_path = doc_dir / "pages" / "00001.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["terminal"] is True
    sidecar["winning_output"]["paid_after_table_withhold"] = True
    legacy_event = {
        "kind": "paid_reading_after_table_withhold",
        "engine": "gemini",
        "detail": "paid reading from gemini passed the page checks and every table check",
        "data": {"outcome": "accepted", "provider_id": "gemini", "earlier_engine": "qwen"},
    }
    sidecar.setdefault("audit_events", []).append(legacy_event)
    legacy_clause = {
        "check": "reading_dispute",
        "result": "UNKNOWN",
        "scope": "page",
        "reason": (
            "an earlier reading of this page's table was withheld by the table checks; "
            "this reading was taken from a paid reader afterwards, so which reading is "
            "right was not independently confirmed"
        ),
    }
    verdict = sidecar.get("verdict") or {"clauses": []}
    clauses = [c for c in verdict.get("clauses", []) if c.get("check") != "reading_dispute"]
    clauses.append(legacy_clause)
    verdict["clauses"] = clauses
    sidecar["verdict"] = verdict
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    # Delete audit_log.json and run Pass 2 with reprocess=True: process() must
    # resume terminal page 1 from pages/00001.json without re-routing it, and
    # repopulate audit_log.json + pages/00001.json preserving both legacy records.
    audit_path = doc_dir / "audit_log.json"
    if audit_path.exists():
        audit_path.unlink()

    routed_pages: list[int] = []

    def _route_record(page_num, ladder, run_provider, judge, **kwargs):
        routed_pages.append(page_num)
        return _fake_route(page_num, ladder, run_provider, judge, **kwargs)

    cfg_resume = PipelineConfig(
        agentic=True,
        native_first=False,
        table_judge_ladder=False,
        check_text_coverage=False,
        describe_figure_crops=False,
        save_figures=False,
        write_manifest=True,
        primary_engine=EngineType.GEMINI,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.GEMINI],
        judge_backend="heuristic",
        reprocess=True,
        quiet=True,
    )
    pipe2 = UnifiedPipeline(cfg_resume)
    with (
        patch("socr.pipeline.orchestrator.route_page", side_effect=_route_record),
        patch.object(pipe2, "_available_engines_for_agentic", return_value=[PROFILE_GEMINI]),
        patch.object(pipe2, "_resolve_judge_model", return_value=""),
    ):
        pipe2.process(pdf, output_dir=out_dir)

    assert routed_pages == [], f"terminal pages should resume, not re-route; got {routed_pages}"

    audit_log = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    events = audit_log.get("events", audit_log) if isinstance(audit_log, dict) else audit_log
    replayed_kinds = [e.get("kind") for e in events if isinstance(e, dict)]
    assert "paid_reading_after_table_withhold" in replayed_kinds, (
        "Legacy pre-W5-02 paid_reading_after_table_withhold event was dropped on resume"
    )

    resumed_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    resumed_checks = [
        c.get("check") for c in (resumed_sidecar.get("verdict") or {}).get("clauses", [])
    ]
    assert "reading_dispute" in resumed_checks, (
        "Published reading_dispute clause did not survive resume"
    )
