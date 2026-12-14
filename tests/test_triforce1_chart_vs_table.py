"""Triforce #1: chart axis numbers must not read as a withheld table.

43 of 54 ``structure_class_ladder_exhausted`` pages in the David Murakami
batch contain no table — pure figure/IRF pages. Two bugs combined:

  1. ``_detect_tables`` counted chart tick numbers (recurring numeric
     columns inside positively identified vector chart regions) as table
     evidence, diverting pure chart pages into table routing.
  2. ``judge_page.md`` rejected every reading that left plots as
     placeholders, exhausting the structure ladder and withholding
     captions/notes.

Fix 1: when ``chart_region_bboxes`` exists, mask words and detected
tables inside those regions before the table verdict; a genuine table
outside the regions keeps ``has_tables=True`` (fail-closed). Fix 2: the
prompt exempts untranscribable graphical plots (and reminds the judge to
escape backslashes in JSON).

Hermetic: synthetic PyMuPDF PDFs, stub engine/judge, no provider.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from socr.core.born_digital import BornDigitalDetector
from socr.tables.lane_gate import has_recurring_numeric_columns
from socr.tables.reconstruct import chart_region_bboxes, has_numeric_columns

pytest.importorskip("fitz")

_CHART_XS = [150, 230, 310, 390]
_TICK_YS = [360, 385, 410, 435, 460]


def _draw_chart(page, *, y0: int = 300, baseline: int = 680) -> None:
    """Coloured bars plus a thick coloured line: a positively identified chart."""
    red, blue, green = (0.9, 0.1, 0.1), (0.1, 0.1, 0.9), (0.1, 0.8, 0.1)
    for i, (col, x) in enumerate(zip([red, blue, green, red, blue], [150, 230, 310, 390, 450])):
        page.draw_rect(
            fitz.Rect(x, baseline - i * 40 - 180, x + 60, baseline),
            color=col,
            fill=col,
            width=1,
        )
    page.draw_line(fitz.Point(150, y0), fitz.Point(480, y0), color=(0.8, 0.2, 0.0), width=3)


def _write_pure_chart_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 40), "Figure 2: Impulse Response Functions", fontsize=12)
    page.insert_text((72, 60), "Graphs show confidence bands with tick labels here.", fontsize=10)
    _draw_chart(page)
    for j, y in enumerate(_TICK_YS):
        for i, x in enumerate(_CHART_XS):
            page.insert_text((x, y), f"{j}.{i}2", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def _write_mixed_pdf(path: Path) -> Path:
    """Same chart, lower on the page, plus a real table above it."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 40), "Figure 3 and Table 1 on one page", fontsize=12)
    page.insert_text((72, 58), "The chart below, the regression table above.", fontsize=10)
    # Chart occupies the lower half; its bbox starts near y=395.
    _draw_chart(page, y0=420, baseline=680)
    for j, y in enumerate([450, 475, 500, 525]):
        for i, x in enumerate(_CHART_XS):
            page.insert_text((x, y), f"{j}.{i}2", fontsize=9)
    # Real borderless table outside the chart bbox (y 90-165).
    page.insert_text((72, 78), "Table 1: regression results", fontsize=10)
    for j, y in enumerate([90, 115, 140, 165]):
        for i, x in enumerate([120, 210, 300, 390]):
            page.insert_text((x, y), f"{j}.{i}7", fontsize=9)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch):
    from socr.pipeline.orchestrator import UnifiedPipeline

    monkeypatch.setattr(
        UnifiedPipeline,
        "_available_engines_for_agentic",
        lambda self: [
            __import__("socr.core.providers", fromlist=["PROFILE_QWEN_LOCAL"]).PROFILE_QWEN_LOCAL
        ],
    )
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")
    yield


def test_pure_chart_page_has_tables_false(tmp_path: Path) -> None:
    """Positive control: tick grid inside the chart region is not a table."""
    pdf = _write_pure_chart_pdf(tmp_path / "pure_chart.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        # Preconditions: the bug shape exists — positively identified chart
        # plus a recurring-grid signal on the FULL page.
        assert chart_region_bboxes(page), "fixture must identify a chart region"
        assert has_numeric_columns(page), "fixture tick grid must fire the lane gate unmasked"
        assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.has_tables is False, (
        "pure chart page must not classify as has_tables=True; "
        "tick numbers inside chart_region_bboxes are chart content"
    )


def test_pure_chart_page_routes_to_chart_lane_not_exhausted_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pipeline control: chart page ships via the chart lane, no exhausted floor."""
    from socr.core.config import EngineType, PipelineConfig
    from socr.pipeline.orchestrator import UnifiedPipeline

    class _StubEngine:
        name = "qwen"

        def is_available(self) -> bool:
            return True

        def process_pages(self, pdf_path, page_nums, config, dpi, **_kw):
            from socr.core.result import PageOutput, PageStatus

            return [
                PageOutput(
                    page_num=n,
                    text="PROVIDER_READ",
                    status=PageStatus.SUCCESS,
                    engine="qwen",
                )
                for n in page_nums
            ]

    class _AcceptingJudge:
        def assess(self, output, provider):
            from socr.pipeline.agentic import AcceptDecision

            return AcceptDecision(accept=True, reason="stub accepts")

    pdf = _write_pure_chart_pdf(tmp_path / "pure_chart.pdf")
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
    monkeypatch.setattr("socr.pipeline.orchestrator.get_engine", lambda _t: _StubEngine())
    pipe._build_page_judge = lambda _state: _AcceptingJudge()
    pipe._resolve_crop_vlm_model = lambda: None
    out_dir = tmp_path / "out"
    pipe.process(pdf, output_dir=out_dir)

    sidecar = json.loads((out_dir / "pure_chart" / "pages" / "00001.json").read_text())
    assert sidecar["engine"] == "chart_asset", sidecar["engine"]
    page_md = (out_dir / "pure_chart" / "pages" / "00001.md").read_text()
    assert "![Chart page 1](" in page_md, "chart placeholder must ship"
    audit = json.loads((out_dir / "pure_chart" / "audit_log.json").read_text())
    kinds = {e.get("kind") for e in audit.get("events", [])}
    assert "structure_class_ladder_exhausted_floor" not in kinds, kinds


def test_mixed_chart_and_table_page_has_tables_true(tmp_path: Path) -> None:
    """Negative control: a real table outside the chart bbox still fires."""
    pdf = _write_mixed_pdf(tmp_path / "mixed.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        boxes = chart_region_bboxes(page)
        assert boxes, "fixture must identify a chart region"
        from socr.tables.chart_clusters import _word_in_any_bbox

        outside = [w for w in page.get_text("words") if not _word_in_any_bbox(w, boxes)]
        assert has_recurring_numeric_columns(outside), (
            "fixture table outside the chart must be a recurring grid"
        )
        assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.has_tables is True, (
        "mixed chart-plus-table page must keep has_tables=True "
        "(fail-closed table verification preserved)"
    )


def test_judge_page_prompt_exempts_graphical_plots() -> None:
    """Prompt contract: plots/IRFs are faithful as placeholders when nothing is invented."""
    import socr

    prompt = (Path(socr.__file__).resolve().parent / "prompts" / "judge_page.md").read_text()
    assert "Graphical plots, curves, and multi-panel charts" in prompt
    assert "cannot be transcribed as" in prompt
    assert "no data values are invented" in prompt
    assert "Escape backslashes" in prompt
