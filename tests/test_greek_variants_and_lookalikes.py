"""Per-occurrence checks for Greek variants (varsigma, varrho) and look-alikes (nu, chi, iota, upsilon).

Whole-page Greek family-set comparison misses two real silent-SUCCESS failure classes:
1. Variant folding: Boissay et al. (2026) p. 34 prints 8 ``ς`` (``\\varsigma``) and 1 ``σ``;
   when ``qwen`` reads all 8 ``ς`` as ``\\zeta``, the single ``\\sigma`` satisfies ``"sigma"``.
2. Excluded Latin look-alikes: GKP (2020) p. 39 prints ``\\nu_t`` twice in (A.81) and its
   constraint and ``qwen`` ships ``v_t`` under ``SUCCESS``; Christiano (2010) p. 19 prints
   ``\\eta_\\chi, \\varphi_\\chi`` and ``qwen`` ships ``\\eta_x, \\varphi_x`` under ``SUCCESS``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

import socr
from socr.core.born_digital import DocumentAssessment, PageAssessment
from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import PROFILE_MARKER, PROFILE_QWEN_LOCAL
from socr.core.result import PageOutput, PageStatus
from socr.core.state import DocumentState
from socr.core.structure_selection import missing_glyph_phrase
from socr.judge.judge import JudgeVerdict
from socr.math.verify_math import missing_greek_counts, native_greek_counts
from socr.pipeline.judges import VLMPageJudge
from socr.pipeline.orchestrator import UnifiedPipeline


def test_loaded_source_is_this_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


class _FaithfulJudge:
    model = host = "stub"

    def __init__(self, *_a, **_kw) -> None: ...

    def judge(self, _image, _text):
        return JudgeVerdict(faithful=True, issues=[], confidence=1.0)


def test_missing_greek_counts_distinguishes_variants_and_counts_occurrences() -> None:
    # Boissay 2026 p. 32/34 shape: base \sigma does NOT satisfy printed ς (\varsigma)
    native = Counter(varsigma=2, nu=2, chi=1)
    bad = r"$\sigma_t + \zeta_t + \varsigma_t + v_t + \nu_t + \eta_x$"
    assert missing_greek_counts(native, bad) == Counter(varsigma=1, nu=1, chi=1)

    good = r"$\sigma_t + \varsigma_t + \varsigma_t + \nu_t + \nu_t + \eta_\chi$"
    assert missing_greek_counts(native, good) == Counter()


def test_native_greek_counts_excludes_chart_labels_and_keeps_running_notes(monkeypatch) -> None:
    doc = fitz.open()
    page = doc.new_page()
    # Build via HTML/Unicode text insertion so Unicode Greek codepoints sit in rawdict
    rect_chart = fitz.Rect(50, 50, 200, 120)
    rect_body = fitz.Rect(50, 200, 400, 260)
    page.insert_htmlbox(rect_chart, "<p>ν</p>")
    page.insert_htmlbox(rect_body, "<p>Equilibrium wedge ς and ς with ν.</p>")

    monkeypatch.setattr(
        "socr.math.figure_greek.chart_label_areas",
        lambda _p: ([fitz.Rect(40, 40, 220, 140)], []),
    )
    assert native_greek_counts(page) == Counter(varsigma=2, nu=1)
    doc.close()


def test_vlm_page_judge_flags_variant_and_lookalike_shortfalls_without_duplicating_family() -> None:
    def _assess(text: str, *, native: str, counts: dict[str, int]):
        out = PageOutput(page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen")
        dec = VLMPageJudge(
            _FaithfulJudge(),
            lambda _n: Path("p.png"),
            native_text_for_page=lambda _n: native,
            native_greek_counts_for_page=lambda _n: Counter(counts),
        ).assess(out, PROFILE_QWEN_LOCAL)
        return dec.accept, out.native_glyph_missing, dec.reason

    # Boissay 2026 p. 34: native has σ and ς; reading has \sigma and \zeta (family "sigma" passes,
    # variant count catches varsigma x2).
    accept, missing, reason = _assess(
        r"$\sigma_t + \zeta_t$",
        native="σ ς ς",
        counts={"varsigma": 2},
    )
    assert accept is False
    assert missing == "Greek symbol varsigma x2"
    assert "Greek symbol varsigma x2" in reason
    assert missing_glyph_phrase(missing) == "Greek symbol varsigma x2"

    # BCGM WP p. 19: native has ONLY ϱ (no \rho); family check already reports "rho",
    # so varrho is not redundantly appended.
    accept2, missing2, _ = _assess(
        r"$\theta / 2$",
        native="ϱ/2",
        counts={"varrho": 1},
    )
    assert accept2 is False
    assert missing2 == "rho"


@pytest.mark.parametrize("garbled", [True, False])
def test_greek_counts_run_only_where_glyph_short_reading_may_ship(tmp_path, garbled) -> None:
    pdf = tmp_path / "doc.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_htmlbox(fitz.Rect(72, 72, 400, 140), "<p>Value ν and ς</p>")
        doc.save(pdf)
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    p = state.pages[1]
    p.is_born_digital, p.native_text = True, "Value ν and ς"
    p.garbled_math_signals = {"unlisted_math_font_chars": 9} if garbled else {}
    assert bool(UnifiedPipeline._native_greek_counts(state, 1)) is garbled


_NATIVE = "garbled native layer with σ and ς and νt"
_WRONG_NU = r"Maximand: $V_t = (\mu_t \phi_t + v_t) n_t$ with $\sigma_t + \varsigma_t$."
_RIGHT_NU = r"Maximand: $V_t = (\mu_t \phi_t + \nu_t) n_t$ with $\sigma_t + \varsigma_t$."


def _run_pipeline(tmp_path, monkeypatch, tag: str, *readings: str):
    pdf = tmp_path / f"{tag}.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_htmlbox(
            fitz.Rect(72, 72, 480, 200),
            "<p>Maximand V = (μ φ + ν) n with σ + ς.</p>",
        )
        doc.save(pdf)

    engines = [EngineType.QWEN, EngineType.MARKER]
    by_engine = dict(zip(engines, readings, strict=True))

    def engine(_self, _state, pages, _fallback, engine_type, *_a, **_kw):
        return [
            PageOutput(
                page_num=n,
                text=by_engine[engine_type],
                status=PageStatus.SUCCESS,
                engine=engine_type.value,
                audit_passed=True,
            )
            for n in pages
        ]

    ladder = [PROFILE_QWEN_LOCAL, PROFILE_MARKER]
    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: ladder)
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "stub")
    monkeypatch.setattr(UnifiedPipeline, "_run_engine_on_pages", engine)
    monkeypatch.setattr("socr.judge.ollama_judge.OllamaVisionJudge", _FaithfulJudge)

    pipeline = UnifiedPipeline(
        PipelineConfig(
            agentic=True,
            judge_backend="vlm",
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=engines,
            save_figures=False,
            dual_pass_tables=False,
            detect_equations=False,
            table_judge_ladder=False,
            quiet=True,
        )
    )
    pipeline.bd_detector = MagicMock()
    pipeline.bd_detector.detect.return_value = DocumentAssessment(
        path=pdf,
        pages=[
            PageAssessment(
                page_num=1,
                is_born_digital=True,
                native_text=_NATIVE,
                confidence=0.9,
                needs_ocr_enhancement=True,
                garbled_math_signals={"unlisted_math_font_chars": 9},
            )
        ],
    )
    result = pipeline.process(pdf, tmp_path / f"out_{tag}")
    pages_dir = next((tmp_path / f"out_{tag}").glob("*/pages"))
    sidecar = json.loads(next(pages_dir.glob("*.json")).read_text())
    events = json.loads((pages_dir.parent / "audit_log.json").read_text())["events"]
    return (
        next(pages_dir.glob("*.md")).read_text(),
        sidecar,
        result.status.value,
        [e["kind"] for e in events],
    )


def test_second_reader_rescues_nu_to_v_substitution(tmp_path, monkeypatch) -> None:
    body, _sidecar, _doc_status, _kinds = _run_pipeline(
        tmp_path, monkeypatch, "rescued", _WRONG_NU, _RIGHT_NU
    )
    assert _RIGHT_NU in body and _WRONG_NU not in body


def test_unrescued_nu_to_v_ships_warning_not_silent_success_or_garbled_native(
    tmp_path, monkeypatch
) -> None:
    wrong_body, wrong_sidecar, wrong_doc, wrong_kinds = _run_pipeline(
        tmp_path, monkeypatch, "wrong", _WRONG_NU, _WRONG_NU
    )
    clean_body, clean_sidecar, clean_doc, clean_kinds = _run_pipeline(
        tmp_path, monkeypatch, "clean", _RIGHT_NU, _RIGHT_NU
    )
    # Never demotes to garbled native layer, yet surfaces WARNING at page, doc, and audit log
    assert _WRONG_NU in wrong_body and _NATIVE not in wrong_body
    assert "Greek symbol nu x1" in wrong_body
    assert "Greek symbol nu x1" not in clean_body
    assert "glyph_short_model_kept" in wrong_kinds
    assert "glyph_short_model_kept" not in clean_kinds
    assert wrong_sidecar["status"] != clean_sidecar["status"] or (
        wrong_sidecar["status"] == "warning"
    )
    assert wrong_doc != "success"
