"""PR 5: vector-chart / rotated-page table truncation guards and multi-rung escalation.

Covers:
1. ``words_for_table_truncation`` + ``NativeTableVerifierJudge`` + ``_truncated_grid_reading_ids``:
   - Excludes native words centered inside disjoint vector-chart regions
     (``figure_regions``) so multi-panel chart axis ticks under a small table
     do not trigger false ``table_truncated`` rejections, while genuinely
     truncated tables on the same mixed page still fail.
   - Projects 90-degree landscape table words into the upright reading frame so
     vertical columns are not counted as horizontal row bands.
2. ``_resolve_table_escalation_providers`` + ``_escalate_table_page``:
   - Advances past a dead/failing $0 cloud rung (``gemma-cloud`` returning
     ``engine='native'`` or ``PageStatus.ERROR``) and an unconfigured paid rung
     (``MODEL_UNAVAILABLE``) to the next eligible cloud rung within budget,
     while enforcing at most one real paid call per page.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

from socr.core.audit_log import AuditEvent
from socr.core.config import PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import (
    PROFILE_GEMINI,
    PROFILE_GEMMA_CLOUD,
    PROFILE_MISTRAL,
    PROFILE_QWEN_LOCAL,
)
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState, PageState
from socr.core.structure_selection import _truncated_grid_reading_ids
from socr.pipeline.agentic import AcceptDecision, NativeTableVerifierJudge
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.tables.structure_check import (
    DEFECT_NONE,
    DEFECT_TABLE_TRUNCATED,
    table_output_defect,
    table_truncated,
    words_for_table_truncation,
)


def test_loaded_source_is_this_checkout() -> None:
    import socr

    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    sep = "| " + " | ".join(["---"] * len(header)) + " |"
    lines = ["| " + " | ".join(header) + " |", sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _mixed_table_and_chart_page(table_rows: list[tuple[str, str, str]]) -> fitz.Page:
    """Small born-digital table at top + vector line chart with many numeric ticks below."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 60), "Table 9.2 Crisis Statistics", fontsize=10)
    page.insert_text((72, 78), "Model Crisis Loss", fontsize=9)
    for idx, (label, c1, c2) in enumerate(table_rows):
        y = 96 + idx * 16
        page.insert_text((72, y), label, fontsize=9)
        page.insert_text((260, y), c1, fontsize=9)
        page.insert_text((360, y), c2, fontsize=9)

    # Vector chart below (y=260..560) with diagonal plotted curves + dense numeric tick rows
    chart_rect = fitz.Rect(110, 260, 490, 560)
    shape = page.new_shape()
    shape.draw_rect(chart_rect)
    shape.draw_line(fitz.Point(130, 520), fitz.Point(250, 340))
    shape.draw_line(fitz.Point(250, 340), fitz.Point(470, 430))
    shape.finish(width=1.5, color=(0, 0, 0))
    shape.commit()

    # Non-arithmetic-progression y/panel tick rows inside the chart box (defeats #1370 alone)
    chart_tick_rows = [
        ("0.15", "0.42", "1.18"),
        ("0.25", "0.63", "1.55"),
        ("0.35", "0.87", "1.92"),
        ("0.45", "1.14", "2.40"),
        ("0.55", "1.48", "2.95"),
        ("0.65", "1.83", "3.60"),
    ]
    for r_idx, (a, b, c) in enumerate(chart_tick_rows):
        y = 300 + r_idx * 36
        page.insert_text((150, y), a, fontsize=8)
        page.insert_text((270, y), b, fontsize=8)
        page.insert_text((390, y), c, fontsize=8)
    return page


def test_vector_chart_ticks_do_not_falsely_truncate_complete_table_at_judge_boundary() -> None:
    rows = [
        ("Baseline", "8.00", "-3.20"),
        ("TFPOnly", "3.42", "-4.76"),
        ("DemandOnly", "0.00", "-2.90"),
        ("Combined", "5.12", "-3.85"),
    ]
    page = _mixed_table_and_chart_page(rows)
    raw_words = page.get_text("words")
    trunc_words = words_for_table_truncation(page, raw_words)

    complete_md = _md_table(["Model", "Crisis", "Loss"], [list(r) for r in rows])
    cut_md = _md_table(["Model", "Crisis", "Loss"], [list(r) for r in rows[:2]])

    # Without chart-region masking, raw words falsely flag the complete table as truncated.
    assert table_truncated(complete_md, raw_words) is True
    # With words_for_table_truncation, the complete table passes while a real 2-of-4 cut STILL fails!
    assert table_truncated(complete_md, trunc_words) is False
    assert table_truncated(cut_md, trunc_words) is True

    # Verify through the real NativeTableVerifierJudge shipping boundary.
    events: list[AuditEvent] = []
    inner = MagicMock()
    inner.assess.return_value = AcceptDecision(accept=True, reason="inner ok")
    judge = NativeTableVerifierJudge(
        inner=inner,
        get_fitz_page=lambda pn: page,
        is_table_page=lambda pn: True,
        record_event=events.append,
    )
    out = PageOutput(
        page_num=1, text=complete_md, status=PageStatus.SUCCESS, engine="qwen", audit_passed=True
    )
    decision = judge.assess(out, PROFILE_QWEN_LOCAL)
    assert decision.accept is True
    assert not [e for e in events if e.kind == "table_structure_failed"]


def test_rotated_90_landscape_table_projects_columns_to_upright_rows() -> None:
    """A 90-degree rotated 4-row x 10-column table has 4 rows, not 10 row bands."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    rows = [
        ("Alpha", [f"{1 + c}.1" for c in range(10)]),
        ("Beta", [f"{1 + c}.2" for c in range(10)]),
        ("Gamma", [f"{1 + c}.3" for c in range(10)]),
        ("Delta", [f"{1 + c}.4" for c in range(10)]),
    ]
    # Insert rotated 90 degrees (dir=(0, -1)): reading rows vary along page x, columns along page y!
    for r_idx, (label, vals) in enumerate(rows):
        x = 120 + r_idx * 36
        page.insert_text((x, 680), label, fontsize=9, rotate=90)
        for c_idx, val in enumerate(vals):
            y = 600 - c_idx * 44
            page.insert_text((x, y), val, fontsize=9, rotate=90)

    raw_words = page.get_text("words")
    trunc_words = words_for_table_truncation(page, raw_words)

    # Candidate formatted one footnote number slightly differently (e.g. `10.4*` omitted or header)
    # while emitting all 4 rows; upright projection sees 4 row bands instead of 10 column bands!
    complete_md = _md_table(
        ["Var", *[f"C{i}" for i in range(10)]],
        [[label, *vals] for label, vals in rows],
    )
    cut_md = _md_table(
        ["Var", *[f"C{i}" for i in range(10)]],
        [[label, *vals] for label, vals in rows[:2]],
    )
    assert table_output_defect(complete_md, raw_words, truncation_words=trunc_words) == DEFECT_NONE
    assert (
        table_output_defect(cut_md, raw_words, truncation_words=trunc_words)
        == DEFECT_TABLE_TRUNCATED
    )

    # Verify _truncated_grid_reading_ids uses PageState.table_truncation_words over unrotated native_words.
    ps = PageState(page_num=1)
    ps.native_words = raw_words
    ps.table_truncation_words = trunc_words
    out_complete = PageOutput(
        page_num=1, text=complete_md, status=PageStatus.SUCCESS, engine="qwen"
    )
    out_cut = PageOutput(page_num=1, text=cut_md, status=PageStatus.SUCCESS, engine="marker")
    ps.best_output = out_complete
    ps.attempts = [out_complete, out_cut]
    assert _truncated_grid_reading_ids(ps) == frozenset({id(out_cut)})


_ESCALATION_ROWS = [
    ("Total effect of decisions", ["42.8", "30.5", "2.6"]),
    ("September energy package", ["43.2", "26.8", "3.7"]),
    ("Energy price guarantee", ["24.8", "26.8", "3.7"]),
    ("Energy bill relief scheme", ["18.4", "9.1", "5.5"]),
]


def _make_table_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "table.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 200.0
    for label, values in _ESCALATION_ROWS:
        page.insert_text((60.0, y), label, fontsize=9)
        for x, val in zip((300.0, 360.0, 420.0), values):
            page.insert_text((x, y), val, fontsize=9)
        y += 18.0
    page.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    page.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    doc.save(str(pdf))
    doc.close()
    return pdf


def _escalation_md(*, wrong_last: bool) -> str:
    rows = [[label, *vals] for label, vals in _ESCALATION_ROWS]
    if wrong_last:
        rows[-1][-1] = "9.9"
    return _md_table(["", "c1", "c2", "c3"], rows)


def test_escalation_advances_past_failing_free_cloud_and_unavailable_paid_rungs(
    tmp_path: Path,
) -> None:
    pdf = _make_table_pdf(tmp_path)
    state = DocumentState(DocumentHandle(pdf))
    ps = state.pages[1]
    incumbent = PageOutput(
        page_num=1,
        text=_escalation_md(wrong_last=True),
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    ps.attempts.append(incumbent)
    ps.best_output = incumbent

    cfg = PipelineConfig(quiet=True, escalate_ambiguous_tables=True, table_judge_ladder=False)
    pipe = UnifiedPipeline(cfg)

    ladder, first_prof = pipe._build_ladder_and_escalation_profile(
        [PROFILE_QWEN_LOCAL, PROFILE_GEMMA_CLOUD, PROFILE_MISTRAL, PROFILE_GEMINI]
    )
    all_profs = pipe._resolve_table_escalation_providers(ladder)
    assert first_prof is PROFILE_GEMMA_CLOUD
    assert all_profs == (PROFILE_GEMMA_CLOUD, PROFILE_MISTRAL, PROFILE_GEMINI)

    calls: list[str] = []
    exact_md = _escalation_md(wrong_last=False)

    def fake_run_provider(prof, pn: int) -> PageOutput:
        calls.append(prof.id)
        if prof is PROFILE_GEMMA_CLOUD:
            # Simulates gemma-cloud CLI failure falling back to engine='native'
            return PageOutput(
                page_num=pn,
                text="flattened native fallback",
                status=PageStatus.SUCCESS,
                engine="native",
            )
        if prof is PROFILE_MISTRAL:
            # Simulates unconfigured paid rung (no API call sent)
            return PageOutput(
                page_num=pn,
                text="",
                status=PageStatus.ERROR,
                engine="native",
                failure_mode=FailureMode.MODEL_UNAVAILABLE,
            )
        assert prof is PROFILE_GEMINI
        return PageOutput(
            page_num=pn,
            text=exact_md,
            status=PageStatus.SUCCESS,
            engine="gemini",
        )

    withheld, promoted = pipe._escalate_table_page(
        state,
        1,
        ps,
        incumbent,
        all_profs,
        fake_run_provider,
        pdf,
        needs_escalation=True,
    )
    assert withheld is False
    assert calls == [PROFILE_GEMMA_CLOUD.id, PROFILE_MISTRAL.id, PROFILE_GEMINI.id]
    assert promoted.engine == "gemini"
    assert "5.5" in promoted.text
    assert state.total_cost == pytest.approx(PROFILE_GEMINI.cost_per_page_usd)


def test_escalation_stops_after_one_real_paid_call_even_if_it_fails(tmp_path: Path) -> None:
    """At most one real paid call per page (#1361/#1394): a billed paid failure does not chain."""
    pdf = _make_table_pdf(tmp_path)
    state = DocumentState(DocumentHandle(pdf))
    ps = state.pages[1]
    incumbent = PageOutput(
        page_num=1,
        text=_escalation_md(wrong_last=True),
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    ps.attempts.append(incumbent)
    ps.best_output = incumbent

    cfg = PipelineConfig(quiet=True, escalate_ambiguous_tables=True, table_judge_ladder=False)
    pipe = UnifiedPipeline(cfg)
    calls: list[str] = []

    def fake_run_provider(prof, pn: int) -> PageOutput:
        calls.append(prof.id)
        if prof is PROFILE_GEMMA_CLOUD:
            return PageOutput(page_num=pn, text="", status=PageStatus.ERROR, engine="gemma")
        # Mistral actually ran and returned empty/error (not MODEL_UNAVAILABLE non-run)
        return PageOutput(page_num=pn, text="", status=PageStatus.ERROR, engine="mistral")

    withheld, out = pipe._escalate_table_page(
        state,
        1,
        ps,
        incumbent,
        (PROFILE_GEMMA_CLOUD, PROFILE_MISTRAL, PROFILE_GEMINI),
        fake_run_provider,
        pdf,
        needs_escalation=True,
    )
    assert withheld is False
    assert out is incumbent
    assert calls == [PROFILE_GEMMA_CLOUD.id, PROFILE_MISTRAL.id]
    assert state.total_cost == pytest.approx(PROFILE_MISTRAL.cost_per_page_usd)
