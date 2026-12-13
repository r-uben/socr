"""GH-1503: born-digital native:prose layout corruption (interleaved 2-column & strikethrough).

Hermetic shipping-boundary tests via ``BornDigitalDetector._assess_page`` and
``UnifiedPipeline.process()`` (patching ``_available_engines_for_agentic`` and
``_resolve_judge_model``).
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from socr.core import born_digital
from socr.core.born_digital import BornDigitalDetector
from socr.core.config import EngineType, PipelineConfig
from socr.core.native_prose_layout import (
    detect_interleaved_two_column_prose,
    detect_native_strikethrough_hits,
)
from socr.core.result import DocumentStatus, FailureMode, PageOutput, PageStatus
from socr.pipeline.orchestrator import UnifiedPipeline

_LEFT_BANDS = [
    "First left band states monetary policy remained accommodative throughout the quarter.",
    "Second left band reports aggregate demand expanded at a moderate pace across districts.",
    "Third left band notes labor market conditions continued tightening into the spring.",
]
_RIGHT_BANDS = [
    "First right band states monetary policy remained appropriately calibrated for growth.",
    "Second right band reports consumer spending rose steadily across major retail sectors.",
    "Third right band notes wage pressures stayed contained despite low unemployment rates.",
]


def _make_upright_two_column_pdf(path: Path, *, interleaved: bool) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y_positions = [90, 220, 350]
    if interleaved:
        for y, ltxt, rtxt in zip(y_positions, _LEFT_BANDS, _RIGHT_BANDS):
            page.insert_textbox(fitz.Rect(50, y, 270, y + 90), ltxt, fontname="helv", fontsize=10)
            page.insert_textbox(fitz.Rect(330, y, 560, y + 90), rtxt, fontname="helv", fontsize=10)
    else:
        for y, ltxt in zip(y_positions, _LEFT_BANDS):
            page.insert_textbox(fitz.Rect(50, y, 270, y + 90), ltxt, fontname="helv", fontsize=10)
        for y, rtxt in zip(y_positions, _RIGHT_BANDS):
            page.insert_textbox(fitz.Rect(330, y, 560, y + 90), rtxt, fontname="helv", fontsize=10)
    doc.save(path)
    doc.close()
    return path


def _make_rotated_90_interleaved_pdf(path: Path) -> Path:
    """Create a 90-degree rotated page whose content stream interleaves L and R columns."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    # Write rotated 90-degree text using TextWriter + morph so text runs vertically (dir=(0, -1)),
    # mirroring rotated redline comparison sheets (e.g. Fed materials p. 7).
    x_bands = [90, 230, 370]
    for x, ltxt, rtxt in zip(x_bands, _LEFT_BANDS, _RIGHT_BANDS):
        for col_y, txt in ((750, ltxt), (320, rtxt)):
            words = txt.split()
            third = max(1, len(words) // 3)
            lines = [
                " ".join(words[:third]),
                " ".join(words[third : 2 * third]),
                " ".join(words[2 * third :]),
            ]
            tw = fitz.TextWriter(page.rect)
            for li, line in enumerate(lines):
                tw.append((x, col_y + li * 14), line, fontsize=10)
            tw.write_text(page, morph=(fitz.Point(x, col_y), fitz.Matrix(90)))
    doc.save(path)
    doc.close()
    return path


def _make_single_column_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    prose = (
        "Economic activity expanded modestly across most Federal Reserve districts during "
        "the reporting period, with steady employment gains and stable consumer prices."
    )
    for _ in range(5):
        page.insert_textbox(fitz.Rect(72, y, 540, y + 60), prose, fontname="helv", fontsize=10)
        y += 70
    doc.save(path)
    doc.close()
    return path


def _span_bbox_for(page: fitz.Page, needle: str) -> tuple[float, float, float, float]:
    for blk in page.get_text("dict").get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", ()):
            for sp in ln.get("spans", ()):
                if needle in (sp.get("text") or ""):
                    x0, y0, x1, y1 = sp["bbox"]
                    return float(x0), float(y0), float(x1), float(y1)
    raise AssertionError(f"Span containing {needle!r} not found")


def _make_strikethrough_pdf(path: Path, *, rule_frac: float = 0.5) -> Path:
    """Create prose containing `'if'` as an isolated span crossed by a rule at `rule_frac`."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    lead = (
        "The Committee expects to maintain the target range for the federal funds rate "
        "until labor market conditions improve and inflation moves toward its objective."
    )
    page.insert_textbox(fitz.Rect(72, y, 540, y + 60), lead, fontname="helv", fontsize=10)
    y += 80
    # Emit the redline sentence with 'if' as its own span so its bbox is isolated.
    page.insert_text((72, y), "Policy will adjust ", fontname="helv", fontsize=10)
    x_after_prefix = 72 + fitz.get_text_length("Policy will adjust ", fontname="helv", fontsize=10)
    page.insert_text((x_after_prefix, y), "if", fontname="helv", fontsize=10)
    x_after_if = x_after_prefix + fitz.get_text_length("if", fontname="helv", fontsize=10)
    page.insert_text(
        (x_after_if, y),
        " whenever economic conditions warrant further action by the Committee.",
        fontname="helv",
        fontsize=10,
    )
    sx0, sy0, sx1, sy1 = _span_bbox_for(page, "if")
    rule_y = sy0 + rule_frac * (sy1 - sy0)
    page.draw_line((sx0 - 1.0, rule_y), (sx1 + 1.0, rule_y), width=0.8)
    doc.save(path)
    doc.close()
    return path


def _make_footer_rule_pdf(path: Path) -> Path:
    """Create clean prose plus a page-wide 542pt footer rule behind centered `'A-2'`."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    prose = (
        "Manufacturing output increased slightly in most regions while service sector "
        "revenues remained resilient and capital spending plans held steady overall."
    )
    for idx in range(3):
        page.insert_textbox(
            fitz.Rect(72, 72 + idx * 70, 540, 130 + idx * 70),
            prose,
            fontname="helv",
            fontsize=10,
        )
    page.insert_text((298, 740), "A-2", fontname="helv", fontsize=10)
    sx0, sy0, sx1, sy1 = _span_bbox_for(page, "A-2")
    rule_y = 0.5 * (sy0 + sy1)
    # 542pt footer rule spanning across the page (extends > 20pt past both ends of 'A-2').
    page.draw_line((35, rule_y), (577, rule_y), width=0.8)
    doc.save(path)
    doc.close()
    return path


def _run_native_only_pipeline(
    pdf: Path, out_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[object, dict, dict]:
    from socr.core.providers import PROFILE_QWEN_LOCAL

    monkeypatch.setattr(
        UnifiedPipeline, "_available_engines_for_agentic", lambda self: [PROFILE_QWEN_LOCAL]
    )
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **k: "")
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
    res = pipe.process(pdf, output_dir=out_dir)
    sidecars = sorted(out_dir.rglob("pages/00001.json"))
    assert len(sidecars) == 1, sidecars
    audits = sorted(out_dir.rglob("*audit*.json"))
    assert len(audits) == 1, audits
    return res, json.loads(sidecars[0].read_text()), json.loads(audits[0].read_text())


def test_loaded_source_is_this_checkout() -> None:
    import socr

    src = Path(__file__).resolve().parents[1] / "src"
    assert Path(socr.__file__).resolve().is_relative_to(src), socr.__file__


def test_event_is_recomputed_not_replayed() -> None:
    assert "native_prose_layout_redline" not in UnifiedPipeline.resume_restore_kinds()


def test_interleaved_two_column_upright_and_rotated_90(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for label, pdf in (
        ("upright", _make_upright_two_column_pdf(tmp_path / "upright.pdf", interleaved=True)),
        ("rot90", _make_rotated_90_interleaved_pdf(tmp_path / "rot90.pdf")),
    ):
        with fitz.open(pdf) as doc:
            assert detect_interleaved_two_column_prose(doc[0]) >= 3, label
            pa = BornDigitalDetector()._assess_page(doc[0], 1)
        assert pa.is_born_digital, label
        assert pa.needs_ocr_enhancement, label
        assert pa.native_interleaved_columns >= 3, label

        res, sidecar, audit = _run_native_only_pipeline(pdf, tmp_path / f"out-{label}", monkeypatch)
        assert sidecar["status"] == PageStatus.WARNING.value, label
        assert sidecar["failure_mode"] == FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT.value, label
        assert res.status is not DocumentStatus.SUCCESS, label
        page_md = next((tmp_path / f"out-{label}").rglob("pages/00001.md")).read_text()
        assert "First left band" in page_md and "Third right band" in page_md, label
        kinds = [e["kind"] for e in audit.get("events", [])]
        assert "native_prose_layout_redline" in kinds, label
        assert "native_prose_layout_retained" in kinds, label


def test_strikethrough_redline_prose_ships_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_strikethrough_pdf(tmp_path / "strike.pdf", rule_frac=0.5)
    with fitz.open(pdf) as doc:
        assert detect_native_strikethrough_hits(doc[0]) >= 1
        pa = BornDigitalDetector()._assess_page(doc[0], 1)
    assert pa.is_born_digital
    assert pa.needs_ocr_enhancement
    assert pa.native_strikethrough_hits >= 1

    res, sidecar, audit = _run_native_only_pipeline(pdf, tmp_path / "out-strike", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT.value
    assert res.status is not DocumentStatus.SUCCESS
    page_md = next((tmp_path / "out-strike").rglob("pages/00001.md")).read_text()
    assert "Policy will adjust" in page_md
    assert "native_prose_layout_redline" in [e["kind"] for e in audit.get("events", [])]


@pytest.mark.parametrize(
    "case_name",
    ["single_column", "non_interleaved_two_column", "decorative_footer_rule", "underlined_word"],
)
def test_positive_controls_ship_clean_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_name: str
) -> None:
    if case_name == "single_column":
        pdf = _make_single_column_pdf(tmp_path / "single.pdf")
    elif case_name == "non_interleaved_two_column":
        pdf = _make_upright_two_column_pdf(tmp_path / "two_col_clean.pdf", interleaved=False)
    elif case_name == "decorative_footer_rule":
        pdf = _make_footer_rule_pdf(tmp_path / "footer_rule.pdf")
    else:
        pdf = _make_strikethrough_pdf(tmp_path / "underline.pdf", rule_frac=0.85)

    with fitz.open(pdf) as doc:
        assert detect_native_strikethrough_hits(doc[0]) == 0, case_name
        assert detect_interleaved_two_column_prose(doc[0]) == 0, case_name
        pa = BornDigitalDetector()._assess_page(doc[0], 1)
    assert pa.is_born_digital, case_name
    assert not pa.needs_ocr_enhancement, case_name
    assert pa.native_strikethrough_hits == 0, case_name
    assert pa.native_interleaved_columns == 0, case_name
    assert not pa.native_prose_layout_scan_failed, case_name

    res, sidecar, audit = _run_native_only_pipeline(pdf, tmp_path / f"out-{case_name}", monkeypatch)
    assert sidecar["status"] == PageStatus.SUCCESS.value, case_name
    assert sidecar["failure_mode"] == FailureMode.NONE.value, case_name
    assert res.status is DocumentStatus.SUCCESS, case_name
    kinds = {e["kind"] for e in audit.get("events", [])}
    assert "native_prose_layout_redline" not in kinds, case_name


def test_routing_difference_provider_present_routes_to_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin routing DIFFERENCE (neutralised vs live) when a provider is available."""
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline import orchestrator as orch

    class _StubEngine:
        name = "qwen"

        def __init__(self) -> None:
            self.calls = 0

        def is_available(self) -> bool:
            return True

        def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
            self.calls += 1
            return [
                PageOutput(
                    page_num=n,
                    text="OCR_REPLACED_REDLINE_PROSE",
                    status=PageStatus.SUCCESS,
                    engine="qwen",
                )
                for n in page_nums
            ]

    class _AcceptingJudge:
        def assess(self, output, provider):
            from socr.pipeline.agentic import AcceptDecision

            return AcceptDecision(accept=True, reason="stub accepts all")

    pdf = _make_strikethrough_pdf(tmp_path / "strike_route.pdf", rule_frac=0.5)

    def _run(tag: str, *, neutralised: bool) -> int:
        engine = _StubEngine()
        with monkeypatch.context() as m:
            m.setattr(orch, "get_engine", lambda _t: engine)
            if neutralised:
                m.setattr(born_digital, "detect_native_strikethrough_hits", lambda _p: 0)
                m.setattr(born_digital, "detect_interleaved_two_column_prose", lambda _p: 0)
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
            pipe._build_page_judge = lambda state: _AcceptingJudge()
            pipe._resolve_crop_vlm_model = lambda: None
            pipe._resolve_judge_model = lambda *a, **k: ""
            pipe.process(pdf, output_dir=tmp_path / f"out-{tag}")
        return engine.calls

    assert _run("off", neutralised=True) == 0
    assert _run("on", neutralised=False) == 1


def test_detector_exception_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = _make_single_column_pdf(tmp_path / "boom.pdf")

    def _boom(_page):
        raise RuntimeError("layout scan failed")

    monkeypatch.setattr(born_digital, "detect_native_strikethrough_hits", _boom)
    with fitz.open(pdf) as doc:
        pa = BornDigitalDetector()._assess_page(doc[0], 1)
    assert pa.needs_ocr_enhancement
    assert pa.native_prose_layout_scan_failed

    res, sidecar, audit = _run_native_only_pipeline(pdf, tmp_path / "out-boom", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT.value
    assert res.status is not DocumentStatus.SUCCESS
    redline_events = [
        e for e in audit.get("events", []) if e["kind"] == "native_prose_layout_redline"
    ]
    assert len(redline_events) == 1
    assert redline_events[0]["data"]["error"] is True


def test_partial_span_strikethrough_and_compound_path_and_page_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GH-1503 Round-1 supervisor regressions:
    1. A struck word ('if') inside a single same-font, same-color line must be detected.
    2. Multiple strikethroughs painted in a single compound vector path must be detected.
    3. A PDF with real ``/Rotate 90`` (``page.set_rotation(90)``) shares coordinate frames
       between drawings and text and still triggers strikethrough detection.
    """
    # 1. Single-span line with partial-word strikethrough over "if".
    p_partial = tmp_path / "partial_span_strike.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    line = "The Chairman, if whenever feasible, will consult with the Committee on policy."
    pg.insert_text((72, 120), line, fontsize=11, fontname="helv")
    if_rects = pg.search_for("if")
    assert if_rects
    r_if = if_rects[0]
    y_mid = r_if.y0 + 0.5 * r_if.height
    pg.draw_line((r_if.x0, y_mid), (r_if.x1, y_mid), color=(0.1, 0.4, 0.8), width=0.8)
    doc.save(p_partial)
    doc.close()

    with fitz.open(p_partial) as d:
        pa = BornDigitalDetector()._assess_page(d[0], 1)
    assert pa.native_strikethrough_hits >= 1
    assert pa.needs_ocr_enhancement
    res, sidecar, _audit = _run_native_only_pipeline(
        p_partial, tmp_path / "out-partial", monkeypatch
    )
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT.value
    assert res.status is not DocumentStatus.SUCCESS

    # 2. Compound path containing two strikes on separate lines (tall aggregate bbox).
    p_compound = tmp_path / "compound_path_strike.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 120), "First paragraph with deleted word alpha in policy.", fontsize=11)
    pg.insert_text((72, 220), "Second paragraph with deleted word beta in policy.", fontsize=11)
    r_a = pg.search_for("alpha")[0]
    r_b = pg.search_for("beta")[0]
    shape = pg.new_shape()
    shape.draw_line((r_a.x0, r_a.y0 + 0.5 * r_a.height), (r_a.x1, r_a.y0 + 0.5 * r_a.height))
    shape.draw_line((r_b.x0, r_b.y0 + 0.5 * r_b.height), (r_b.x1, r_b.y0 + 0.5 * r_b.height))
    shape.finish(color=(0.8, 0.1, 0.1), width=0.8)
    shape.commit()
    doc.save(p_compound)
    doc.close()

    with fitz.open(p_compound) as d:
        pa_c = BornDigitalDetector()._assess_page(d[0], 1)
    assert pa_c.native_strikethrough_hits >= 2
    assert pa_c.needs_ocr_enhancement

    # 3. Real /Rotate 90 page (page.set_rotation(90)).
    p_rot = tmp_path / "rotate_90_strike.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.set_rotation(90)
    pg.insert_text((72, 120), "The Chairman, if whenever feasible, will consult.", fontsize=11)
    r_if_rot = pg.search_for("if")[0]
    pg.draw_line(
        (r_if_rot.x0, r_if_rot.y0 + 0.5 * r_if_rot.height),
        (r_if_rot.x1, r_if_rot.y0 + 0.5 * r_if_rot.height),
        color=(0.1, 0.4, 0.8),
        width=0.8,
    )
    doc.save(p_rot)
    doc.close()

    with fitz.open(p_rot) as d:
        pa_r = BornDigitalDetector()._assess_page(d[0], 1)
    assert pa_r.native_strikethrough_hits >= 1
    assert pa_r.needs_ocr_enhancement

    # 4. Pure-white stroke crossing a word must NOT trigger a false strikethrough.
    p_white = tmp_path / "white_stroke_not_strike.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 120), "The Chairman, whenever feasible, will consult.", fontsize=11)
    r_w = pg.search_for("whenever")[0]
    pg.draw_line(
        (r_w.x0, r_w.y0 + 0.5 * r_w.height),
        (r_w.x1, r_w.y0 + 0.5 * r_w.height),
        color=(1.0, 1.0, 1.0),
        width=0.8,
    )
    doc.save(p_white)
    doc.close()

    with fitz.open(p_white) as d:
        pa_w = BornDigitalDetector()._assess_page(d[0], 1)
    assert pa_w.native_strikethrough_hits == 0
    assert not pa_w.needs_ocr_enhancement


def test_ocr_redline_missing_strikethrough_demotes_to_warning_and_with_markup_ships_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GH-1513: when native_strikethrough_hits > 0, an accepted OCR read without
    strikethrough markup must demote to WARNING (redline_unverified) while preserving
    text, whereas encoding ~~if~~ ships clean SUCCESS."""
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline import orchestrator as orch

    pdf = tmp_path / "redline_ocr_gate.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    lead = (
        "Section 1: The Committee expects to maintain the target range for the federal "
        "funds rate until labor market conditions improve."
    )
    pg.insert_textbox(fitz.Rect(72, 72, 540, 130), lead, fontname="helv", fontsize=11)
    line = "The Chairman, if whenever feasible, will consult with the Committee on policy."
    pg.insert_text((72, 160), line, fontsize=11, fontname="helv")
    if_rects = pg.search_for("if")
    assert if_rects
    r_if = if_rects[0]
    y_mid = r_if.y0 + 0.5 * r_if.height
    pg.draw_line((r_if.x0, y_mid), (r_if.x1, y_mid), color=(0.1, 0.4, 0.8), width=0.8)
    doc.save(pdf)
    doc.close()

    with fitz.open(pdf) as d:
        pa = BornDigitalDetector()._assess_page(d[0], 1)
    assert pa.native_strikethrough_hits >= 1

    class _AcceptingJudge:
        def assess(self, output, provider):
            from socr.pipeline.agentic import AcceptDecision

            return AcceptDecision(accept=True, reason="stub accepts all")

    def _run_with_ocr_text(tag: str, ocr_text: str) -> tuple[object, dict, dict, dict, str]:
        class _StubEngine:
            name = "qwen"

            def is_available(self) -> bool:
                return True

            def process_pages(
                self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw
            ):
                return [
                    PageOutput(
                        page_num=n,
                        text=ocr_text,
                        status=PageStatus.SUCCESS,
                        engine="qwen",
                    )
                    for n in page_nums
                ]

        out_dir = tmp_path / f"out-{tag}"
        with monkeypatch.context() as m:
            m.setattr(orch, "get_engine", lambda _t: _StubEngine())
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
            pipe._build_page_judge = lambda state: _AcceptingJudge()
            pipe._resolve_crop_vlm_model = lambda: None
            pipe._resolve_judge_model = lambda *a, **k: ""
            res = pipe.process(pdf, output_dir=out_dir)
        sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text(encoding="utf-8"))
        audit = json.loads(next(out_dir.rglob("*audit*.json")).read_text(encoding="utf-8"))
        meta = json.loads(
            (out_dir / "redline_ocr_gate" / "metadata.json").read_text(encoding="utf-8")
        )
        page_md = next(out_dir.rglob("pages/00001.md")).read_text(encoding="utf-8")
        return res, sidecar, audit, meta, page_md

    plain_ocr = (
        f"{lead}\n\nThe Chairman, if whenever feasible, will consult with the Committee on policy."
    )
    res_warn, sc_warn, audit_warn, meta_warn, md_warn = _run_with_ocr_text("plain", plain_ocr)
    assert sc_warn["status"] == PageStatus.WARNING.value
    assert sc_warn["failure_mode"] == FailureMode.REDLINE_UNVERIFIED.value
    assert res_warn.status is DocumentStatus.AUDIT_FAILED
    assert "The Chairman, if whenever feasible" in md_warn
    assert "redline_unverified=FAIL" in md_warn
    assert "redline_unverified" in [e["kind"] for e in audit_warn.get("events", [])]
    assert "redline_unverified" in (meta_warn.get("error") or "")

    # False-positive markup forms (<del></del>, bare <s>, [strike price]) must still demote to WARNING.
    for false_tag, false_snippet in (
        ("empty_del", "<del></del>"),
        ("bare_s", "<s>"),
        ("strike_price", "[strike price]"),
    ):
        false_ocr = (
            f"{lead}\n\nThe Chairman, if whenever feasible {false_snippet}, "
            "will consult with the Committee on policy."
        )
        res_f, sc_f, audit_f, meta_f, md_f = _run_with_ocr_text(false_tag, false_ocr)
        assert sc_f["status"] == PageStatus.WARNING.value, false_tag
        assert sc_f["failure_mode"] == FailureMode.REDLINE_UNVERIFIED.value, false_tag
        assert res_f.status is DocumentStatus.AUDIT_FAILED, false_tag
        assert "The Chairman, if whenever feasible" in md_f, false_tag
        assert "redline_unverified=FAIL" in md_f, false_tag
        assert "redline_unverified" in [e["kind"] for e in audit_f.get("events", [])], false_tag
        assert "redline_unverified" in (meta_f.get("error") or ""), false_tag

    marked_ocr = f"{lead}\n\nThe Chairman, ~~if~~ whenever feasible, will consult with the Committee on policy."
    res_ok, sc_ok, audit_ok, meta_ok, md_ok = _run_with_ocr_text("marked", marked_ocr)
    assert sc_ok["status"] == PageStatus.SUCCESS.value
    assert sc_ok["failure_mode"] == FailureMode.NONE.value
    assert res_ok.status is DocumentStatus.SUCCESS
    assert "The Chairman, ~~if~~ whenever feasible" in md_ok
    assert "redline_unverified" not in [e["kind"] for e in audit_ok.get("events", [])]
    assert "redline_unverified" not in (meta_ok.get("error") or "")


def test_failed_prose_layout_scan_fails_closed_for_ocr_without_strikethrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GH-1513: native_prose_layout_scan_failed=True must fail closed when a model output
    wins without strikethrough markup."""
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline import orchestrator as orch

    pdf = tmp_path / "scan_fail_ocr.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    lead = (
        "Section 1: The Committee expects to maintain the target range for the federal "
        "funds rate until labor market conditions improve."
    )
    pg.insert_textbox(fitz.Rect(72, 72, 540, 130), lead, fontname="helv", fontsize=11)
    doc.save(pdf)
    doc.close()

    def _boom(_page):
        raise RuntimeError("layout scan failed")

    class _AcceptingJudge:
        def assess(self, output, provider):
            from socr.pipeline.agentic import AcceptDecision

            return AcceptDecision(accept=True, reason="stub accepts all")

    class _StubEngine:
        name = "qwen"

        def is_available(self) -> bool:
            return True

        def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
            return [
                PageOutput(page_num=n, text=lead, status=PageStatus.SUCCESS, engine="qwen")
                for n in page_nums
            ]

    out_dir = tmp_path / "out-scan-fail"
    with monkeypatch.context() as m:
        m.setattr(born_digital, "detect_native_strikethrough_hits", _boom)
        m.setattr(orch, "get_engine", lambda _t: _StubEngine())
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
        pipe._build_page_judge = lambda state: _AcceptingJudge()
        pipe._resolve_crop_vlm_model = lambda: None
        pipe._resolve_judge_model = lambda *a, **k: ""
        res = pipe.process(pdf, output_dir=out_dir)

    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text(encoding="utf-8"))
    page_md = next(out_dir.rglob("pages/00001.md")).read_text(encoding="utf-8")
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.REDLINE_UNVERIFIED.value
    assert res.status is DocumentStatus.AUDIT_FAILED
    assert "Section 1: The Committee expects" in page_md
    assert "redline_unverified=FAIL" in page_md


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Policy ~~if~~ whenever.", True),
        ("Policy ~~multi word deletion~~ whenever.", True),
        ("Policy <del>if</del> whenever.", True),
        ("Policy <del class='strike'>if</del> whenever.", True),
        ("Policy <s>if</s> whenever.", True),
        ("Policy [strike text begins]if[strike text ends] whenever.", True),
        ("", False),
        ("The Chairman, if whenever feasible.", False),
        ("<del></del>", False),
        ("<del>   </del>", False),
        ("<del>if", False),
        ("<s>", False),
        ("<s></s>", False),
        ("<s>   </s>", False),
        ("The option [strike price] was 100.", False),
        ("Policy [strike]if[/strike] whenever.", False),
        ("<span>if</span> and <strong>if</strong>.", False),
        ("<delegate>if</delegate>.", False),
        ("~~~python\nx = 1\n~~~", False),
        ("~~~~\ncode\n~~~~", False),
        ("~~   ~~", False),
        ("~~if ~~", False),
        ("~~ if~~", False),
        ("About ~50% change.", False),
    ],
)
def test_output_encodes_strikethrough_formats(text: str, expected: bool) -> None:
    from socr.core.structure_selection import output_encodes_strikethrough

    assert output_encodes_strikethrough(text) is expected


def test_native_numeric_defect_precedence_over_prose_layout_corrupt(tmp_path: Path) -> None:
    """GH-1513 #2: when both signals are present on native fallback, NATIVE_NUMERIC_DEFECT
    takes precedence over NATIVE_PROSE_LAYOUT_CORRUPT."""
    from socr.core.document import DocumentHandle
    from socr.core.manifest import _select_page_output_tagged, finalized_page_record
    from socr.core.state import DocumentState

    pdf = _make_single_column_pdf(tmp_path / "both_defects.pdf")
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    ps = state.pages[1]
    ps.is_born_digital = True
    ps.native_text = "Native text with defect -0.5"
    ps.native_strikethrough_hits = 1
    ps.native_numeric_defects = [
        {
            "code": "detached_sign_unary",
            "disposition": "unresolved",
            "locator": "1",
            "detail": "-0.5",
        }
    ]
    selected, _prov = _select_page_output_tagged(state, 1)
    assert selected.status is PageStatus.WARNING
    assert selected.failure_mode is FailureMode.NATIVE_NUMERIC_DEFECT

    finalized = finalized_page_record(state, 1).output
    assert finalized.status is PageStatus.WARNING
    assert finalized.failure_mode is FailureMode.NATIVE_NUMERIC_DEFECT
