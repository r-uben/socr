r"""GH-1529: split subscript/superscript display equations and CMSY symbol garbling.

cieslak-hansen p25 Eq. (11) ships its sub/superscripts split onto separate
dict lines (``HDt = α + β′`` / ``1PMUt + β′`` / ``2Controlst + εt``); CMSY spans
mangle operators (\neq -> '6', \prime -> '0', minus -> 'f'/'g') to raw ASCII.
Both now fire ``GarbledMathSignals`` and demote ``native_only`` pages to
``WARNING`` / ``NATIVE_GARBLED_MATH``. Regression tests at the
``UnifiedPipeline.process(..., native_only=True)`` boundary, including a real
pdfTeX-built fixture (``tests/fixtures/gh1529_math_subscripts_cmsy.pdf``,
source next to it) reproducing the exact MuPDF fragmentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

import socr.core.born_digital as born_digital
from socr.core.born_digital import BornDigitalDetector, detect_garbled_math
from socr.core.config import EngineType, PipelineConfig
from socr.core.native_math_signals import _MATH_EXTENSION_FONT_RE, _cmsy_garbled_count
from socr.core.result import DocumentStatus, FailureMode, PageStatus
from socr.pipeline.orchestrator import UnifiedPipeline

FIXTURE = Path(__file__).parent / "fixtures" / "gh1529_math_subscripts_cmsy.pdf"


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
    ("font", "text", "expected"),
    [
        ("CMSY10", "6", 1),  # \neq mangled
        ("cmsy8", "0", 1),  # \prime mangled
        ("mwa_cmsy10", "fg", 2),  # minus mangled
        ("CMSY10", "!", 1),  # 'mwb_cmsy10' '!' corpus glyph
        ("TXSY10", "~", 1),  # \sim mangled
        ("PXSY10", "\x01", 1),  # control byte
        ("LMMathSymbols10-Regular", "7", 1),  # dasaratha corpus glyph
        ("MLMMathSymbols8-Regular", "∈", 0),  # proper symbol
        ("CMSY10", "∈", 0),
        ("CMSY10", "·", 0),
        ("CMSY10", "−", 0),
        ("CMSY10", "×", 0),
        ("CMSY10", "≥", 0),
        ("CMSY10", "{", 0),  # clean delimiter
        ("CMSY10", "|", 0),  # clean bar
        ("CMSY10", "P", 0),  # \mathcal: uppercase lives in CMSY
        ("CMR12", "6", 0),  # digits are prose outside CMSY
    ],
)
def test_cmsy_garbled_count(font: str, text: str, expected: int) -> None:
    assert _cmsy_garbled_count(text, font) == expected


@pytest.mark.parametrize(
    ("font", "text"),
    [
        ("CMSY10", "f"),
        ("TXSY10", "6"),
        ("LMMathSymbols10-Regular", "g"),
        ("CMSY8", "\x7f"),
    ],
)
def test_cmsy_garbled_demotes_at_shipping_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    font: str,
    text: str,
) -> None:
    pdf = _make_prose_pdf(
        tmp_path / "cmsy.pdf",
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

    assert gm.cmsy_garbled_chars >= 1
    assert gm.fired is True
    assert pa.needs_ocr_enhancement is True

    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res.status is not DocumentStatus.SUCCESS


def test_split_and_cmex_fixture_demotes_at_shipping_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real pdfTeX fixture (\\pdfgentounicode=0): Eq. (11) fragments like
    cieslak-hansen p25 and CMEX emits 'R' for \\int. No span injection."""
    assert FIXTURE.exists()
    with fitz.open(FIXTURE) as doc:
        page = doc[0]
        fonts = [f[3] for f in page.get_fonts()]
        assert any("CMEX" in f for f in fonts)
        gm = detect_garbled_math(page, page.get_text("text"))

    assert gm.split_script_runs >= 1
    assert gm.math_extension_garbled_chars >= 1
    assert gm.fired is True

    res, sidecar = _run_native_only(FIXTURE, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res.status is not DocumentStatus.SUCCESS


def test_real_fixture_cmsy_extracts_clean() -> None:
    """Real embedded CMSY in the fixture maps to proper Unicode: the CMSY
    signal must stay silent on it (only the CMEX and split signals fire)."""
    with fitz.open(FIXTURE) as doc:
        page = doc[0]
        gm = detect_garbled_math(page, page.get_text("text"))

    assert gm.cmsy_garbled_chars == 0


@pytest.mark.parametrize(
    ("font", "text"),
    [
        ("CMSY10", "∈"),
        ("MLMMathSymbols8-Regular", "{|}"),
        ("CMSY10", "P"),
    ],
)
def test_cmsy_clean_spans_stay_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    font: str,
    text: str,
) -> None:
    pdf = _make_prose_pdf(
        tmp_path / "clean_cmsy.pdf",
        "Section 2 discusses the macroeconomic baseline and policy stance in detail.",
    )
    orig_iter = born_digital.iter_page_spans

    def _patched_spans(page):
        yield from orig_iter(page)
        yield {"font": font, "text": text, "bbox": (72.0, 140.0, 120.0, 155.0)}

    monkeypatch.setattr(born_digital, "iter_page_spans", _patched_spans)

    with fitz.open(pdf) as doc:
        gm = detect_garbled_math(doc[0], doc[0].get_text("text"))

    assert gm.fired is False

    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.SUCCESS.value
    assert res.status is DocumentStatus.SUCCESS


def test_cmsy_garble_refuses_layer_clean_adoption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1528/#1270: the same ``.fired`` verdict also gates layer-clean. A CMSY
    garbled span must refuse shape-refusal adoption (fail closed)."""
    pdf = _make_prose_pdf(
        tmp_path / "layer_cmsy.pdf",
        "Proposition 1. The equilibrium integral satisfies the Bellman equation under policy.",
    )
    orig_iter = born_digital.iter_page_spans

    def _patched_spans(page):
        yield from orig_iter(page)
        yield {"font": "CMSY10", "text": "6", "bbox": (72.0, 140.0, 90.0, 155.0)}

    monkeypatch.setattr(born_digital, "iter_page_spans", _patched_spans)

    with fitz.open(pdf) as doc:
        page = doc[0]
        raw = page.get_text("text")
        detector = BornDigitalDetector()
        assert detect_garbled_math(page, raw).fired is True
        assert detector._layer_glyphs_are_undamaged(page, raw) is False


def test_clean_prose_page_is_layer_clean(tmp_path: Path) -> None:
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


@pytest.mark.parametrize(
    ("font", "expected"),
    [
        ("CMEX10", True),
        ("ABCDEF+CMEX10", True),
        ("CMEX10-Regular", True),
        ("MLMMathExtension10-Regular", True),
        ("LMMathExtension10-Regula", True),
        ("EUEX10", True),
        ("CMEXfoo", False),  # #1528: no right boundary
        ("MathExtensionFoo", False),  # #1528: bare MathExtension needs a tail
    ],
)
def test_math_extension_font_regex_boundary(font: str, expected: bool) -> None:
    assert bool(_MATH_EXTENSION_FONT_RE.search(font)) is expected
