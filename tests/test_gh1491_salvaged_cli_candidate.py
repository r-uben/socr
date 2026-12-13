"""#1491: a crashed CLI's salvaged text stays a candidate on enhancement pages.

``_run_engine_on_pages`` used to overwrite a WARNING / CLI_ERROR page that
carried salvaged non-empty table text with the native fallback, discarding
the CLI bytes. They must remain a candidate in the escalation pool (the
attempts ``_best_effort`` selects from) alongside the native layer, and
the WARNING / CLI_ERROR status must never be judged back to SUCCESS.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

fitz = pytest.importorskip("fitz")

from socr.core.config import EngineType, PipelineConfig
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.pipeline import orchestrator as orch
from socr.pipeline.orchestrator import UnifiedPipeline

_SALVAGED = (
    "| Indicator | 2005 | 2006 |\n| --- | --- | --- |\n| SALVAGED-CLI-TABLE-MARKER | 9.9 | 8.8 |\n"
)

# Native page text must differ from the salvaged bytes so the test can tell
# which reading shipped and which candidate pool holds.
_NATIVE_ROWS = [
    (137, "Indicator", "2005", "2006", "2007"),
    (162, "Real GDP", "3.4", "2.8", "2.5"),
    (182, "Core PCE", "2.1", "2.2", "2.0"),
    (202, "Unemployment", "5.1", "4.6", "4.5"),
    (222, "Payroll growth", "1.8", "1.5", "1.3"),
    (240, "Industrial prod", "3.2", "2.9", "2.4"),
]


class _SalvagedEngine:
    """Exits 1 with salvaged table text: WARNING / CLI_ERROR, never SUCCESS."""

    name = "qwen"

    def __init__(self, pages_read: list[int]) -> None:
        self._pages_read = pages_read

    def is_available(self) -> bool:
        return True

    def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
        self._pages_read.extend(page_nums)
        return [
            PageOutput(
                page_num=n,
                text=_SALVAGED,
                status=PageStatus.WARNING,
                failure_mode=FailureMode.CLI_ERROR,
                engine="qwen",
                audit_passed=False,
                error="CLI exited 1: boom",
            )
            for n in page_nums
        ]


def _table_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    for y, lbl, c1, c2, c3 in _NATIVE_ROWS:
        page.insert_text(fitz.Point(95, y), lbl)
        page.insert_text(fitz.Point(260, y), c1)
        page.insert_text(fitz.Point(340, y), c2)
        page.insert_text(fitz.Point(420, y), c3)
    doc.save(path)
    doc.close()
    return path


def test_salvaged_cli_text_remains_candidate_and_never_success(tmp_path, monkeypatch) -> None:
    pdf = _table_pdf(tmp_path / "doc.pdf")
    out = tmp_path / "out"
    pages_read: list[int] = []
    captured: dict = {}
    with monkeypatch.context() as m:
        m.setattr(orch, "get_engine", lambda _t: _SalvagedEngine(pages_read))
        pipe = UnifiedPipeline(
            PipelineConfig(
                agentic=True,
                quiet=True,
                primary_engine=EngineType.QWEN,
                local_engine=EngineType.QWEN,
                enabled_engines=[EngineType.QWEN],
                native_first=True,
                write_manifest=False,
                judge_backend="heuristic",
                dual_pass_tables=False,
                detect_equations=False,
                save_figures=False,
            )
        )
        pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL]
        pipe._resolve_judge_model = lambda *a, **k: ""
        original_assemble = pipe._phase_assemble

        def _assemble_wrapper(state, od):
            captured["state"] = state
            return original_assemble(state, od)

        pipe._phase_assemble = _assemble_wrapper
        # Force the table page onto the whole-page OCR route: without this
        # its exact native grid SHIPs from the native-table lane and the CLI
        # never runs. ``needs_ocr_enhancement`` makes the native-table-first
        # lane defer (``_is_native_table_first_candidate``) while the page
        # keeps its native text, which is exactly the enhancement shape
        # under test.
        import dataclasses

        from socr.core.born_digital import BornDigitalDetector

        original_assess = BornDigitalDetector._assess_page

        def _enhance(self, page, page_num):
            return dataclasses.replace(
                original_assess(self, page, page_num),
                needs_ocr_enhancement=True,
            )

        with patch.object(BornDigitalDetector, "_assess_page", _enhance):
            result = pipe.process(pdf, output_dir=out)

    assert 1 in pages_read, "the fake CLI must actually run on the enhancement page"
    ps = captured["state"].pages[1]
    attempt_texts = [a.text or "" for a in ps.attempts]
    # The salvaged CLI bytes remain a candidate in the escalation pool
    # (``PageState.attempts``), not discarded by the native fallback. On the
    # pre-fix head the pool holds only the native fallback bytes, so this
    # marker is absent.
    assert any("SALVAGED-CLI-TABLE-MARKER" in t for t in attempt_texts), attempt_texts
    assert any(a.engine == "qwen" and a.failure_mode == FailureMode.CLI_ERROR for a in ps.attempts)
    # The demoted CLI_ERROR page is never judged back to SUCCESS: no
    # attempt claims SUCCESS, and neither the shipped winner nor the sidecar
    # reads clean.
    assert all(a.status != PageStatus.SUCCESS for a in ps.attempts)
    assert ps.best_output is None or ps.best_output.status != PageStatus.SUCCESS
    sidecar = json.loads(next(out.rglob("pages/00001.json")).read_text())
    winning = sidecar.get("winning_output") or {}
    assert sidecar["status"] != PageStatus.SUCCESS.value
    assert winning.get("status") != PageStatus.SUCCESS.value
    assert winning.get("audit_passed") is False
