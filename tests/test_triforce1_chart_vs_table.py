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


# --- #1563: chart masking must not drop a real table next to a chart ---------

_TABLE_ROWS = [
    ("Indicator", "2005", "2006", "2007"),
    ("Real GDP", "3.4", "2.8", "2.5"),
    ("Core PCE", "2.1", "2.2", "2.0"),
    ("Unemployment", "5.1", "4.6", "4.5"),
    ("Payroll growth", "1.8", "1.5", "1.3"),
    ("Industrial prod", "3.2", "2.9", "2.4"),
]
_TABLE_COLS = (260, 340, 420)
_TABLE_ROWYS = (137, 162, 182, 202, 222, 240)
_BLACK = (0, 0, 0)


def _draw_full_grid(page, x0: float, x1: float, y0: float, y1: float, colx) -> None:
    """A 2-D ruled frame (outer rect + vertical dividers + horizontal rules)."""
    page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=_BLACK, fill=None, width=1)
    for x in colx:
        page.draw_line(fitz.Point(x, y0), fitz.Point(x, y1), color=_BLACK, width=1)
    for y in (y0, (y0 + 25), y1):
        page.draw_line(fitz.Point(x0, y), fitz.Point(x1, y), color=_BLACK, width=1)


def _draw_grid_words(page, x0: float, colx, rowys) -> None:
    for y, (lbl, c1, c2, c3) in zip(rowys, _TABLE_ROWS):
        page.insert_text(fitz.Point(x0 + 5, y), lbl, fontsize=9)
        page.insert_text(fitz.Point(colx[0], y), c1, fontsize=9)
        page.insert_text(fitz.Point(colx[1], y), c2, fontsize=9)
        page.insert_text(fitz.Point(colx[2], y), c3, fontsize=9)


def _draw_bars(page, xs, baseline: int, height: int = 180) -> None:
    red, blue, green = (0.9, 0.1, 0.1), (0.1, 0.1, 0.9), (0.1, 0.8, 0.1)
    for i, (col, x) in enumerate(zip([red, blue, green, red, blue], xs)):
        page.draw_rect(
            fitz.Rect(x, baseline - i * 20 - height, x + 60, baseline), color=col, fill=col, width=1
        )


def _write_table_next_to_chart_pdf(path: Path) -> Path:
    """#1563 case 1: a ruled table whose frame merges with the chart's cluster."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 40), "Figure 3 and Table 1 on one page", fontsize=12)
    page.insert_text((72, 58), "Table 1: regression results", fontsize=10)
    _draw_full_grid(page, 72, 540, 120, 245, colx=(240, 320, 400))
    _draw_grid_words(page, 72, _TABLE_COLS, _TABLE_ROWYS)
    # Chart tops (~y 260) sit 15pt below the table frame (y 245): inside the
    # 30pt cluster gap, so the table frame and the chart draw as one region.
    _draw_bars(page, [150, 230, 310, 390, 450], baseline=440)
    doc.save(path)
    doc.close()
    return path


def _write_shaded_table_pdf(path: Path) -> Path:
    """#1563 case 2: a coloured-shaded ruled table with no chart at all."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 40), "Table 2: shaded results", fontsize=12)
    page.insert_text((72, 58), "Coloured shading shows grouped rows.", fontsize=10)
    for rx, ry, w, h in [(95, 150, 145, 30), (260, 150, 80, 30), (340, 150, 80, 30)]:
        page.draw_rect(fitz.Rect(rx, ry, rx + w, ry + h), color=None, fill=(0.5, 0.7, 0.9))
    _draw_full_grid(page, 72, 540, 120, 245, colx=(240, 320, 400))
    _draw_grid_words(page, 72, _TABLE_COLS, _TABLE_ROWYS)
    doc.save(path)
    doc.close()
    return path


def _write_left_table_pdf(path: Path) -> Path:
    """#1563 case 3: a ruled table to the left of a chart, in its y-band."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 40), "Figure 4: left table, right chart", fontsize=12)
    page.insert_text((72, 58), "The table sits left of the chart.", fontsize=10)
    _draw_full_grid(page, 60, 250, 200, 330, colx=(130, 170, 210))
    _draw_grid_words(page, 60, (135, 175, 215), (217, 250, 272, 292, 310, 327))
    _draw_bars(page, [300, 360, 420, 480, 520], baseline=400, height=120)
    doc.save(path)
    doc.close()
    return path


def test_table_next_to_chart_keeps_tables(tmp_path: Path) -> None:
    """#1563: a ruled table merged with a chart cluster still fires (caption fail-closed)."""
    pdf = _write_table_next_to_chart_pdf(tmp_path / "table_next_to_chart.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert chart_region_bboxes(page), "fixture must identify a chart region"
        assert BornDigitalDetector()._detect_table_regions(page)[0] > 0
        assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.has_tables is True, "ruled table next to a chart must keep has_tables=True"


def test_table_next_to_chart_ships_numbers_not_chart_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1563 pipeline pin: the mixed page ships its table numbers, not a chart asset."""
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

    pdf = _write_table_next_to_chart_pdf(tmp_path / "mixed_table_chart.pdf")
    pipe = UnifiedPipeline(
        PipelineConfig(
            agentic=True,
            quiet=True,
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_first=True,
            native_only=True,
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

    sidecar = json.loads((out_dir / "mixed_table_chart" / "pages" / "00001.json").read_text())
    assert sidecar["engine"] != "chart_asset", sidecar["engine"]
    page_md = (out_dir / "mixed_table_chart" / "pages" / "00001.md").read_text()
    assert "| --- |" in page_md, "markdown table must ship"
    assert "3.4" in page_md and "2005" in page_md, "table numbers must ship"


def test_shaded_ruled_table_keeps_tables(tmp_path: Path) -> None:
    """#1563: coloured cell fills inside a ruled grid are not chart marks."""
    from socr.figures.extractor import has_chart_marks

    pdf = _write_shaded_table_pdf(tmp_path / "shaded_table.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        # Preconditions: the bug shape — coloured fills pass BOTH gates alone.
        assert has_chart_marks(page), "fixture must pass the chart-marks gate"
        assert chart_region_bboxes(page), "fixture must identify a chart region"
        assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.has_tables is True, (
        "coloured-shaded ruled table with no chart must keep has_tables=True"
    )


def test_table_left_of_chart_keeps_tables(tmp_path: Path) -> None:
    """#1563: the left-extended label bounds must never cover a left table."""
    pdf = _write_left_table_pdf(tmp_path / "left_table.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert chart_region_bboxes(page), "fixture must identify a chart region"
        assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.has_tables is True, "table to the left of a chart must keep has_tables=True"


def test_judge_page_prompt_exempts_graphical_plots() -> None:
    """Prompt contract: plots/IRFs are faithful as placeholders when nothing is invented."""
    import socr

    prompt = (Path(socr.__file__).resolve().parent / "prompts" / "judge_page.md").read_text()
    assert "Graphical plots, curves, and multi-panel charts" in prompt
    assert "cannot be transcribed as" in prompt
    assert "no data values are invented" in prompt
    assert "Escape backslashes" in prompt
