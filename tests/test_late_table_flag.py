"""One model's refused table must not cost the page another model's reading.

On a page where no table was detected, the first reading authors a broken grid and is refused
for it. The second is plain text, refused only for an overbar the page prints. The first refusal used to
close the ending that ships the second, and the garbled native layer shipped instead.

The whole page loop, the real judge chain and assembly run; the engines, the vision model and
the born-digital assessment are stubs. Each pin compares two runs that differ in one thing.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

import socr
from socr.core.born_digital import DocumentAssessment, PageAssessment
from socr.core.config import EngineType, PipelineConfig
from socr.core.providers import PROFILE_MARKER, PROFILE_QWEN_LOCAL
from socr.core.result import PageOutput, PageStatus
from socr.judge.judge import JudgeVerdict
from socr.pipeline.orchestrator import UnifiedPipeline

_NATIVE = "garbled native layer of a page about the average return R and its spread"
_CLEAN = "Model reading: the average return $R$ falls in recessions as the spread widens."
_BROKEN_GRID = "Model reading.\n\n| a | b | c |\n| --- | --- | --- |\n| 1 | 2 |\n| 3 |\n"


def test_loaded_source_is_this_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


class _FaithfulJudge:
    """The vision model finds nothing wrong, so only the checks around it refuse."""

    model = host = "stub"

    def __init__(self, *_a, **_kw) -> None: ...

    def judge(self, _image, _text):
        return JudgeVerdict(faithful=True, issues=[], confidence=1.0)


def _run(tmp_path, monkeypatch, tag, *, first, bar=True, **assessment):
    pdf = tmp_path / f"{tag}.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "The average return falls in recessions as the spread widens.")
    page.insert_text((100, 200), "R", fontsize=10)
    if bar:
        page.draw_line((100, 191.7), (107, 191.7), width=0.5)
    doc.save(pdf)
    doc.close()

    readings = {EngineType.QWEN: first, EngineType.MARKER: _CLEAN}
    ladder = [PROFILE_QWEN_LOCAL, PROFILE_MARKER]

    def engine(_self, _state, pages, _fallback, engine_type, *_a, **_kw):
        return [
            PageOutput(
                page_num=n, text=readings[engine_type], status=PageStatus.SUCCESS,
                engine=engine_type.value, audit_passed=True,
            )
            for n in pages
        ]  # fmt: skip

    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: ladder)
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "stub")
    monkeypatch.setattr(UnifiedPipeline, "_run_engine_on_pages", engine)
    monkeypatch.setattr("socr.judge.ollama_judge.OllamaVisionJudge", _FaithfulJudge)

    pipeline = UnifiedPipeline(
        PipelineConfig(
            agentic=True, judge_backend="vlm", primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN, enabled_engines=[EngineType.QWEN, EngineType.MARKER],
            save_figures=False, dual_pass_tables=False, detect_equations=False,
            table_judge_ladder=False, quiet=True,
        )
    )  # fmt: skip
    pipeline.bd_detector = MagicMock()
    pipeline.bd_detector.detect.return_value = DocumentAssessment(
        path=pdf,
        pages=[
            PageAssessment(
                page_num=1, is_born_digital=True, native_text=_NATIVE, confidence=0.9,
                needs_ocr_enhancement=True, garbled_math_signals={"unlisted_math_font_chars": 9},
                **assessment,
            )
        ],
    )  # fmt: skip
    pipeline.process(pdf, tmp_path / f"out_{tag}")
    pages = next((tmp_path / f"out_{tag}").glob("*/pages"))
    log = json.loads((pages.parent / "audit_log.json").read_text())
    body = next(pages.glob("*.md")).read_text()
    return body, json.loads(next(pages.glob("*.json")).read_text()), log["events"]


def test_a_refused_table_does_not_cost_the_page_its_other_reading(tmp_path, monkeypatch) -> None:
    grid, grid_meta, events = _run(tmp_path, monkeypatch, "grid", first=_BROKEN_GRID)
    plain, plain_meta, _ = _run(tmp_path, monkeypatch, "plain", first=_CLEAN)
    kinds = [e["kind"] for e in events]
    assert "table_structure_failed" in kinds  # the table was refused...
    assert grid_meta["native_table_structure_failed"]  # ...and flagged the page
    assert _CLEAN in grid and _NATIVE not in grid
    assert grid == plain and "overbar over R x1" in grid
    assert grid_meta["status"] == plain_meta["status"]
    assert "glyph_short_model_kept" in kinds and "native_fallback" not in kinds
