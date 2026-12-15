"""Blind-audit P0 math guards: unrecovered mojibake, AdvP colon decimals, flattened exponents.

Pins the three real silent-SUCCESS failure modes caught by the 2026-12-13 blind
visual audit of shipped native ``SUCCESS`` pages:

1. Unrecovered operator/delimiter mojibake (``ð``, ``Þ``, ``þ``, ``¼`` in operator
   position — e.g. Geanakoplos 2015 p. 23 with 33 glyphs and p. 32 with 3 glyphs
   below ``MIN_MATH_CORRUPTION_GLYPHS``) must never ship clean ``SUCCESS`` when
   native text ships unrecovered (``--native-only`` / ``--no-recover-corrupt-math``),
   while English printed fractions (``2 ½ percent``) stay clean ``SUCCESS``.
2. Advent/3B2 hashed publisher math fonts (``AdvP*``) encoding decimal ``.`` as
   ``:`` before digits (e.g. ``h > :44``, Geanakoplos 2015 p. 31) fire
   ``GarbledMathSignals.advp_colon_decimals`` and demote to ``WARNING`` /
   ``NATIVE_GARBLED_MATH`` (while ``12:30`` / ``2:1`` stay clean).
3. Raised script-size superscript exponents on math-font lines flattened into
   adjacent factors (e.g. ``-(a_i - ω)^2`` -> ``-(ai - ω)2``, Dasaratha & He 2020
   p. 6) fire ``GarbledMathSignals.flattened_math_exponents`` and demote to
   ``WARNING`` / ``NATIVE_GARBLED_MATH`` (while ordinary prose footnote
   superscripts stay clean).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fitz
import pytest

from socr.core.born_digital import BornDigitalDetector, detect_garbled_math
from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.manifest import SelectionProvenance, _select_page_output_tagged
from socr.core.result import PageOutput
from socr.core.state import DocumentState
from socr.core.native_math_signals import (
    _advp_colon_decimal_hits,
    _flattened_math_exponents,
)
from socr.core.result import DocumentStatus, FailureMode, PageStatus
from socr.pipeline.orchestrator import UnifiedPipeline


def _make_pdf(path: Path, body: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _run_native_only(pdf: Path, out_dir: Path, monkeypatch: pytest.MonkeyPatch):
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            recover_corrupt_math=False,
            quiet=True,
            judge_backend="heuristic",
            detect_equations=False,
            save_figures=False,
        )
    )
    monkeypatch.setattr(pipe, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "")
    res = pipe.process(pdf, out_dir)
    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
    return res, sidecar


def test_unrecovered_mojibake_below_threshold_cannot_ship_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even 1-3 operator-position mojibake glyphs (like ``s ¼ 0`` on Geanakoplos
    p. 32, below MIN_MATH_CORRUPTION_GLYPHS=4) must demote to WARNING, never SUCCESS."""
    body = (
        "In equilibrium the leverage ratio satisfies a simple boundary condition.\n"
        "Whenever the state is s ¼ 0 the marginal buyer sets y ¼ 1 and pays full value.\n"
        "All other investors hold cash and wait for the next period to trade normally.\n"
        "This prose paragraph ensures the page easily clears the born-digital word gate.\n"
    )
    pdf = _make_pdf(tmp_path / "mojibake_low.pdf", body)
    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res.status is not DocumentStatus.SUCCESS


def test_printed_english_fraction_stays_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: a real English printed fraction (``2 ½ percent``) must stay clean SUCCESS."""
    body = (
        "Consumer price inflation rose 2 ½ percent over the past twelve months.\n"
        "The committee also noted a ¼-point reduction in short-term borrowing costs.\n"
        "Employment growth remained steady across most districts during the spring.\n"
        "Manufacturing output expanded modestly while retail inventories held flat.\n"
    )
    pdf = _make_pdf(tmp_path / "fraction_clean.pdf", body)
    res, sidecar = _run_native_only(pdf, tmp_path / "out", monkeypatch)
    assert sidecar["status"] == PageStatus.SUCCESS.value
    assert sidecar["failure_mode"] == FailureMode.NONE.value
    assert res.status is DocumentStatus.SUCCESS


def test_advp_colon_decimal_unit_and_controls() -> None:
    """AdvP* spans encoding ``.`` as ``:`` before digits fire; times/ratios/prose do not."""
    fake_hit = SimpleNamespace(
        get_text=lambda mode="dict": {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                {"font": "AdvTT3f7679ab", "text": "The agents h"},
                                {"font": "IOOCHF+AdvP4C4E51", "text": " > :"},
                                {"font": "AdvTT3f7679ab", "text": "44 buy all the"},
                            ]
                        }
                    ]
                }
            ]
        }
    )
    assert _advp_colon_decimal_hits(fake_hit) == 1

    fake_clean = SimpleNamespace(
        get_text=lambda mode="dict": {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                {"font": "IOOCHF+AdvP4C4E51", "text": "12:30"},
                                {"font": "Times-Roman", "text": " ratio 2:1 and h > :44"},
                            ]
                        }
                    ]
                }
            ]
        }
    )
    assert _advp_colon_decimal_hits(fake_clean) == 0


def test_flattened_math_exponents_unit_and_prose_footnote_control() -> None:
    """Raised superscript exponent after math-italic or math closer fires; prose footnote does not."""
    fake_math = SimpleNamespace(
        get_text=lambda mode="dict": {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                {
                                    "font": "ETMJPK+LMMathItalic12-Regular",
                                    "size": 12.0,
                                    "origin": (100.0, 565.1),
                                    "text": "a, b",
                                },
                                {
                                    "font": "ZLDGQN+LMRoman8-Regular",
                                    "size": 8.0,
                                    "origin": (122.0, 560.7),
                                    "text": "2",
                                },
                                {
                                    "font": "QGFNQZ+LMRoman12-Regular",
                                    "size": 12.0,
                                    "origin": (128.0, 565.1),
                                    "text": ")",
                                },
                            ]
                        }
                    ]
                }
            ]
        }
    )
    assert _flattened_math_exponents(fake_math) == 1

    fake_prose_footnote = SimpleNamespace(
        get_text=lambda mode="dict": {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                {
                                    "font": "QGFNQZ+LMRoman12-Regular",
                                    "size": 12.0,
                                    "origin": (100.0, 565.1),
                                    "text": "agents.",
                                },
                                {
                                    "font": "ZLDGQN+LMRoman8-Regular",
                                    "size": 8.0,
                                    "origin": (140.0, 560.7),
                                    "text": "2",
                                },
                                {
                                    "font": "ETMJPK+LMMathItalic12-Regular",
                                    "size": 12.0,
                                    "origin": (150.0, 565.1),
                                    "text": "x",
                                },
                            ]
                        }
                    ]
                }
            ]
        }
    )
    assert _flattened_math_exponents(fake_prose_footnote) == 0


def test_advp_colon_and_flattened_exponents_demote_at_shipping_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real UnifiedPipeline.process(native_only=True) demotes pages firing either new signal."""
    body = (
        "In this model equilibrium leverage depends on the optimism distribution.\n"
        "Marginal buyers determine the collateral price across both states of the world.\n"
        "Every investor maximizes expected consumption subject to the margin constraint.\n"
        "This prose paragraph ensures the page easily clears the born-digital word gate.\n"
    )
    pdf = _make_pdf(tmp_path / "signal_boundary.pdf", body)

    with patch("socr.core.born_digital._advp_colon_decimal_hits", return_value=1):
        res, sidecar = _run_native_only(pdf, tmp_path / "out_advp", monkeypatch)
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res.status is not DocumentStatus.SUCCESS

    with patch("socr.core.born_digital._flattened_math_exponents", return_value=2):
        res2, sidecar2 = _run_native_only(pdf, tmp_path / "out_exp", monkeypatch)
    assert sidecar2["status"] == PageStatus.WARNING.value
    assert sidecar2["failure_mode"] == FailureMode.NATIVE_GARBLED_MATH.value
    assert res2.status is not DocumentStatus.SUCCESS


def _chart_asset_state(
    pdf_path: Path, native_text: str, **flags
) -> tuple[DocumentState, PageOutput]:
    """A passing ``chart_asset`` winner over a born-digital page with the given native flags.

    The chart lane ships ``native_text`` with a PNG ref appended, so a flag
    about ``native_text`` contradicts this winner exactly as it contradicts a
    ``native`` winner (#1552). ``needs_ocr_enhancement`` plus the attempt makes
    the native fallback a WARNING, never a clean SUCCESS.
    """
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    page = state.pages[1]
    page.is_born_digital = True
    page.native_text = native_text
    page.needs_ocr_enhancement = True
    for key, value in flags.items():
        setattr(page, key, value)
    best = PageOutput(
        page_num=1,
        text=native_text + "\n\n![chart](figures/page-1.png)",
        status=PageStatus.SUCCESS,
        engine="chart_asset",
        audit_passed=True,
    )
    page.best_output = best
    page.attempts.append(best)
    return state, best


def test_chart_asset_winner_with_mojibake_does_not_ship_success(tmp_path: Path) -> None:
    """#1552: a passing chart winner over unrecovered math mojibake falls through to WARNING."""
    pdf = _make_pdf(tmp_path / "chart_moji.pdf", "chart page body text\n")
    state, _best = _chart_asset_state(
        pdf,
        "The boundary condition is s ð 0 and y Þ 1 in equilibrium.\n",
        garbled_math_signals={"mojibake": 2},
    )
    out, _prov = _select_page_output_tagged(state, 1)
    assert out.engine == "chart_asset"
    assert "![chart](figures/page-1.png)" in out.text
    assert out.status is PageStatus.WARNING
    assert out.failure_mode is FailureMode.NATIVE_GARBLED_MATH
    assert out.status is not PageStatus.SUCCESS


def test_chart_asset_winner_with_minus_as_digit_does_not_ship_success(tmp_path: Path) -> None:
    """#1552: a passing chart winner over a minus-as-digit layer falls through to WARNING."""
    pdf = _make_pdf(tmp_path / "chart_minus.pdf", "chart page body text\n")
    state, _best = _chart_asset_state(
        pdf,
        "The value 2 44 appears in the table.\n",
        minus_as_digit_hits=1,
    )
    out, _prov = _select_page_output_tagged(state, 1)
    assert out.engine == "chart_asset"
    assert "![chart](figures/page-1.png)" in out.text
    assert out.status is PageStatus.WARNING
    assert out.status is not PageStatus.SUCCESS
    assert out.failure_mode is FailureMode.NATIVE_MINUS_AS_DIGIT
