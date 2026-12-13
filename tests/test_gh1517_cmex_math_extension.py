"""GH-1517: TeX Math-Extension fonts (CMEX, LMMathExtension, MLMMathExtension, EUEX, etc.)
emitting OMX-garbled ASCII letters ('Z' for \\int, 'P' for \\sum), wide accents ('e'),
big delimiters ('!'), or control bytes ('\\x10') must fire detect_garbled_math and never
ship as clean native SUCCESS."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

import socr.core.born_digital as born_digital
from socr.core.born_digital import BornDigitalDetector, detect_garbled_math
from socr.core.config import EngineType, PipelineConfig
from socr.core.result import DocumentStatus, FailureMode, PageStatus
from socr.pipeline.orchestrator import UnifiedPipeline


def _make_prose_pdf(path: Path, body: str) -> Path:
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 100), body, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _run_native_only(pdf: Path, out_dir: Path, monkeypatch: pytest.MonkeyPatch):
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
            detect_equations=False,
            save_figures=False,
        )
    )
    monkeypatch.setattr(pipe, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "")
    res = pipe.process(pdf, out_dir)
    doc_dir = out_dir / pdf.stem
    sidecar = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    return res, sidecar


@pytest.mark.parametrize(
    ("font", "text", "expected_min"),
    [
        ("MLMMathExtension10-Regular", "Z", 1),
        ("LMMathExtension10-Regular", "!", 1),
        ("ABCDEF+CMEX10", "P\x10\x11", 3),
        ("CMEX10", "0", 1),
        ("CMEX10", "\x7f", 1),
        ("EUEX10", "e", 1),
    ],
)
def test_gh1517_math_extension_garbled_glyphs_demote_at_shipping_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    font: str,
    text: str,
    expected_min: int,
) -> None:
    pdf = _make_prose_pdf(
        tmp_path / "academic_eq.pdf",
        "Proposition 1. The equilibrium integral satisfies the Bellman equation under policy.",
    )
    orig_iter = born_digital.iter_page_spans

    def _patched_spans(page):
        yield from orig_iter(page)
        yield {"font": font, "text": text, "bbox": (72.0, 140.0, 90.0, 155.0)}

    monkeypatch.setattr(born_digital, "iter_page_spans", _patched_spans)

    with fitz.open(pdf) as doc:
        gm = detect_garbled_math(doc[0], doc[0].get_text("text"))
        pa = BornDigitalDetector()._assess_page(doc[0], 1)

    assert gm.math_extension_garbled_chars >= expected_min
    assert gm.fired is True
    assert pa.needs_ocr_enhancement is True

    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res.status is not DocumentStatus.SUCCESS


@pytest.mark.parametrize(
    ("font", "text"),
    [
        ("MLMMathExtension10-Regular", "()[]\\"),
        ("CMR12", "Z ! P e 0"),
        ("Helvetica", "Zone! Policy Equilibrium"),
    ],
)
def test_gh1517_positive_controls_stay_clean_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    font: str,
    text: str,
) -> None:
    pdf = _make_prose_pdf(
        tmp_path / "clean_prose.pdf",
        "Section 2 discusses the macroeconomic baseline and policy stance in detail.",
    )
    orig_iter = born_digital.iter_page_spans

    def _patched_spans(page):
        yield from orig_iter(page)
        yield {"font": font, "text": text, "bbox": (72.0, 140.0, 120.0, 155.0)}

    monkeypatch.setattr(born_digital, "iter_page_spans", _patched_spans)

    with fitz.open(pdf) as doc:
        gm = detect_garbled_math(doc[0], doc[0].get_text("text"))
        pa = BornDigitalDetector()._assess_page(doc[0], 1)

    assert gm.math_extension_garbled_chars == 0
    assert gm.fired is False
    assert pa.needs_ocr_enhancement is False

    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.SUCCESS.value
    assert res.status is DocumentStatus.SUCCESS


def test_gh1528_math_extension_garble_refuses_layer_clean_adoption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1528: ``.fired`` also gates layer-clean (#1270). A CMEX garbled span must
    refuse shape-refusal adoption (fail closed); the same page without it is clean."""
    pdf = _make_prose_pdf(
        tmp_path / "layer_cmex.pdf",
        "Proposition 1. The equilibrium integral satisfies the Bellman equation under policy.",
    )
    orig_iter = born_digital.iter_page_spans

    def _patched_spans(page):
        yield from orig_iter(page)
        yield {"font": "CMEX10", "text": "Z", "bbox": (72.0, 140.0, 90.0, 155.0)}

    monkeypatch.setattr(born_digital, "iter_page_spans", _patched_spans)

    with fitz.open(pdf) as doc:
        page = doc[0]
        raw = page.get_text("text")
        assert detect_garbled_math(page, raw).fired is True
        assert BornDigitalDetector()._layer_glyphs_are_undamaged(page, raw) is False


def test_gh1528_clean_prose_page_is_layer_clean(tmp_path: Path) -> None:
    """Control: plain prose (no injected span) stays layer-clean."""
    pdf = _make_prose_pdf(
        tmp_path / "layer_clean.pdf",
        "Proposition 1. The equilibrium integral satisfies the Bellman equation under policy.",
    )
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert detect_garbled_math(page, page.get_text("text")).fired is False
        assert (
            BornDigitalDetector()._layer_glyphs_are_undamaged(page, page.get_text("text")) is True
        )
