"""Regression pins for W5-02 retirement of D1 (#1361) and D2 (GH-367).

Verifies:
- D1 (`_paid_reading_after_table_withhold`, `_undo_paid_after_table_withhold`,
  `_paid_lane_called`, `PAID_AFTER_TABLE_WITHHOLD_KIND`) is removed.
- D2 (`_adjudicate_clamped_table`) is removed while live `_cell_transcribe_budget_allows`,
  `_transcribe_cell_token`, `_apply_binding_adjudication_meta`, and `widen_scanned_evidence`
  (D7a) remain intact.
- Old sidecars containing legacy `"paid_after_table_withhold": true` deserialize cleanly.
"""

from __future__ import annotations

from socr.core.result import PageOutput
from socr.pipeline import orchestrator as orch
from socr.pipeline.orchestrator import UnifiedPipeline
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
