"""A Greek letter printed only in a chart is not a dropped symbol, and a reading short of one
letter beats a garbled native layer.

Hermetic: drawn PDFs, a stub judge, no provider. Selection pins are differences between two
states that differ in one thing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

fitz = pytest.importorskip("fitz")

from socr.core.config import EngineType, PipelineConfig  # noqa: E402
from socr.core.document import DocumentHandle  # noqa: E402
from socr.core.manifest import SelectionProvenance, _select_page_output_tagged  # noqa: E402
from socr.core.providers import PROFILE_QWEN_LOCAL  # noqa: E402
from socr.core.result import (  # noqa: E402
    JUDGE_OUTCOME_COMPLETED,
    DocumentStatus,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState  # noqa: E402
from socr.core.structure_selection import glyph_short_reading_may_ship  # noqa: E402
from socr.judge.judge import JudgeVerdict  # noqa: E402
from socr.math.figure_greek import figure_only_greek_families, figure_regions  # noqa: E402
from socr.pipeline.agentic import VLMPageJudge  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402

_PROSE = "The multiple rises in recessions because spreads widen when banks lose their equity."
_READING = "Model reading of the page with every equation set in LaTeX."


def _greek(page, xy, text) -> None:
    page.insert_text(xy, text, fontname="china-s", fontsize=9)


def _panel(page, x, y) -> None:
    """Axes and a plotted line, 130 x 120 pt."""
    page.draw_line((x, y), (x, y + 120))
    page.draw_line((x, y + 120), (x + 130, y + 120))
    page.draw_polyline([(x, y + 110), (x + 40, y + 20), (x + 80, y + 50), (x + 130, y)])


def _page():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 600), _PROSE, fontsize=10)
    return doc, page


def test_letter_between_panels_is_figure_only_until_the_body_prints_it() -> None:
    doc, page = _page()
    _panel(page, 80, 100)
    _panel(page, 260, 100)
    _greek(page, (230, 140), "φ")  # in the gap between the panels
    assert figure_only_greek_families(page) == {"phi"}
    _greek(page, (60, 620), "φ")
    assert figure_only_greek_families(page) == frozenset()


def test_running_text_between_panels_keeps_them_apart() -> None:
    doc, page = _page()
    _panel(page, 80, 100)
    _panel(page, 80, 280)
    _greek(page, (120, 255), "φ")
    assert figure_only_greek_families(page) == {"phi"}
    page.insert_text((80, 240), _PROSE, fontsize=8)
    assert figure_only_greek_families(page) == frozenset()


def test_ruled_table_is_not_a_figure_and_is_not_merged_across() -> None:
    doc, page = _page()
    for y in (260, 280, 390):
        page.draw_line((80, y), (300, y))
    for x in (80, 190, 300):
        page.draw_line((x, 260), (x, 390))
    _greek(page, (100, 320), "φ")
    assert figure_only_greek_families(page) == frozenset()
    _panel(page, 80, 100)
    _panel(page, 80, 430)
    assert len(figure_regions(page)) == 2
    assert figure_only_greek_families(page) == frozenset()


def test_frame_around_prose_is_not_a_figure() -> None:
    doc, page = _page()
    page.draw_rect(fitz.Rect(60, 100, 500, 200), width=3, color=(0, 0.6, 0), radius=0.1)
    _greek(page, (80, 130), "Δ")
    assert figure_only_greek_families(page) == {"Delta"}
    page.insert_text((80, 160), _PROSE, fontsize=9)
    assert figure_only_greek_families(page) == frozenset()


def test_scan_failure_reports_nothing() -> None:
    assert figure_only_greek_families(object()) == frozenset()


class _Judge:
    model = "stub"

    def __init__(self, faithful: bool = True) -> None:
        self.faithful = faithful

    def judge(self, _image, _text):
        return JudgeVerdict(faithful=self.faithful, issues=[], confidence=1.0)


def _assess(native, *, figure=None, faithful=True, text=_READING):
    out = PageOutput(page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen")
    out.native_glyph_missing = "stale"
    decision = VLMPageJudge(
        _Judge(faithful),
        lambda _n: Path("p.png"),
        native_text_for_page=lambda _n: native,
        figure_only_greek_for_page=figure,
    ).assess(out, PROFILE_QWEN_LOCAL)
    return decision.accept, out.native_glyph_missing


def test_judge_ignores_only_the_letters_that_live_in_figures() -> None:
    assert _assess("axis ϕ") == (False, "phi")
    assert _assess("axis ϕ", figure=lambda _n: frozenset({"phi"})) == (True, "")
    # The footnote's sigma is still a drop when only phi is a chart label.
    assert _assess("axis ϕ, ς", figure=lambda _n: frozenset({"phi"})) == (False, "sigma")


def test_only_a_single_missing_family_marks_the_reading() -> None:
    assert _assess("ϕ and ς") == (False, "")
    assert _assess("ϕ x¯ y¯") == (False, "")  # accents collapsed too
    assert _assess("ϕ", faithful=False) == (False, "")  # the judge itself refused


def _state(tmp_path, tag, *, missing="phi", signals=True, text=_READING, **page_flags):
    path = tmp_path / f"{tag}.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((54, 72), _PROSE)
    doc.save(path)
    doc.close()
    state = DocumentState(handle=DocumentHandle.from_path(path))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = "garbled native layer"
    p.needs_ocr_enhancement = True
    if signals:
        p.garbled_math_signals = {"unlisted_math_font_chars": 9}
    for name, value in page_flags.items():
        setattr(p, name, value)
    wide = PageOutput(
        page_num=1, text="worse " * 40, status=PageStatus.SUCCESS, engine="marker",
        judge_accepted=False, audit_passed=False,
    )  # fmt: skip
    short = PageOutput(
        page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen", judge_accepted=False,
        audit_passed=False, judge_outcome=JUDGE_OUTCOME_COMPLETED,
        judge_reason=f"native math glyph mismatch: missing native Greek symbols: {missing}",
        native_glyph_missing=missing,
    )  # fmt: skip
    p.attempts.extend([wide, short])
    p.best_output = wide
    return state


def test_one_letter_short_reading_replaces_the_garbled_native_layer(tmp_path) -> None:
    kept, tag = _select_page_output_tagged(_state(tmp_path, "a"), 1)
    fell, fell_tag = _select_page_output_tagged(_state(tmp_path, "b", missing=""), 1)
    assert (kept.text, tag) == (_READING, SelectionProvenance.GLYPH_SHORT_MODEL_KEPT)
    assert (fell.text, fell_tag) == ("garbled native layer", SelectionProvenance.NATIVE_FALLBACK)
    assert kept.status is PageStatus.WARNING
    assert kept.audit_passed is False
    assert kept.failure_mode is FailureMode.AUDIT_FAILED


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        UnifiedPipeline, "_available_engines_for_agentic", lambda self: [PROFILE_QWEN_LOCAL]
    )
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")


@pytest.mark.parametrize(
    "change",
    [
        {"signals": False},
        {"text": "| a | b |\n| --- | --- |\n| 1 | 2 |"},
        {"native_table_structure_failed": True, "native_table_unverifiable": True},
        {"prior_ocr_layer": True},
        {"chart_asset_render_failed": True},
    ],
    ids=["native-not-garbled", "ungated-grid", "table-defect", "earlier-ocr", "chart-failed"],
)
def test_other_endings_keep_their_pages(tmp_path, change) -> None:
    _out, tag = _select_page_output_tagged(_state(tmp_path, "c", **change), 1)
    assert tag is not SelectionProvenance.GLYPH_SHORT_MODEL_KEPT


def test_a_failed_table_flag_blocks_only_a_page_that_has_a_table(tmp_path) -> None:
    flag = {"native_table_structure_failed": True}
    state = _state(tmp_path, "flagged", **flag)
    kept, tag = _select_page_output_tagged(state, 1)
    assert (kept.text, tag) == (_READING, SelectionProvenance.GLYPH_SHORT_MODEL_KEPT)
    assert glyph_short_reading_may_ship(state.pages[1])
    for table in ("has_tables", "native_table_unverifiable", "native_table_header_unattributed"):
        page = _state(tmp_path, table, **flag, **{table: True}).pages[1]
        assert not glyph_short_reading_may_ship(page), table


def test_the_finding_survives_the_sidecar_and_is_sparse() -> None:
    out = PageOutput(page_num=1, text="x", status=PageStatus.SUCCESS, engine="qwen")
    assert "native_glyph_missing" not in out.to_dict()
    out.native_glyph_missing = "phi"
    assert PageOutput.from_dict(out.to_dict()).native_glyph_missing == "phi"


def _assemble(tmp_path, tag, missing):
    state = _state(tmp_path, tag, missing=missing)
    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN, local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN], quiet=True, table_judge_ladder=False,
    )  # fmt: skip
    pipeline = UnifiedPipeline(cfg)
    pipeline._scan_root = tmp_path
    result = pipeline._phase_assemble(state, tmp_path / f"out_{tag}")
    return result, {e.kind for e in state.events}


def test_document_reports_the_kept_reading_and_not_a_native_fallback(tmp_path) -> None:
    kept, kinds = _assemble(tmp_path, "kept", "phi")
    fell, fell_kinds = _assemble(tmp_path, "fell", "")
    assert "glyph_short_model_kept" in kinds and "native_fallback" not in kinds
    assert "native_fallback" in fell_kinds and "glyph_short_model_kept" not in fell_kinds
    assert _READING in kept.markdown and _READING not in fell.markdown
    assert "[page unaccepted: " in kept.markdown and "symbols: phi" in kept.markdown
    assert kept.status is fell.status is DocumentStatus.AUDIT_FAILED


def test_a_reading_short_of_a_bar_ships_with_the_bar_named(tmp_path) -> None:
    missing = "overbar over phi x1"
    state = _state(tmp_path, "bar", missing=missing)
    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN, local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN], quiet=True, table_judge_ladder=False,
    )  # fmt: skip
    pipeline = UnifiedPipeline(cfg)
    pipeline._scan_root = tmp_path
    result = pipeline._phase_assemble(state, tmp_path / "out_bar")
    (event,) = [e for e in state.events if e.kind == "glyph_short_model_kept"]
    assert event.data == {"missing": missing}
    assert f"differs only in {missing} from" in event.detail
    assert _READING in result.markdown and missing in result.markdown
    kept, tag = _select_page_output_tagged(state, 1)
    assert (kept.status, tag) == (PageStatus.WARNING, SelectionProvenance.GLYPH_SHORT_MODEL_KEPT)


def test_chart_label_areas_keeps_a_figure_that_runs_into_its_note() -> None:
    from socr.math.figure_greek import chart_label_areas, figure_regions

    page = fitz.open().new_page()
    assert chart_label_areas(page) == ([], [])
    _panel(page, 100, 100)
    page.insert_text((105, 200), "a note of several words set inside the box", fontsize=7)
    page.insert_text((150, 150), "r", fontsize=7)
    figures, running_text = chart_label_areas(page)
    label, note = fitz.Point(151, 149), fitz.Point(120, 199)
    assert any(label in f for f in figures) and not any(label in t for t in running_text)
    assert any(note in f for f in figures) and any(note in t for t in running_text)
    assert figure_regions(page) == []


def test_loaded_source_is_this_checkout() -> None:
    import socr

    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


def test_judge_refuses_a_reading_that_turned_the_script_kappa_into_a_latin_letter() -> None:
    assert _assess("p = ϰ", text="p = x") == (False, "kappa")
    assert _assess("p = κ", text="p = k") == (True, "")
