"""Tests for equation-tag normalization and native math glyph-inventory audit."""

from __future__ import annotations

from socr.engines.base import BaseEngine
from socr.math.verify_math import audit_page_math_against_native, normalize_equation_tags


def test_normalize_equation_tags_fixes_eqno_inline_tag_and_trailing_quad() -> None:
    # Plain-TeX \eqno -> \tag{} (fixes GKP p. 9 compile failures)
    eqno_in = r"$$R_{t+1} = \beta^{-1} \eqno(2.19)$$"
    assert normalize_equation_tags(eqno_in) == r"$$R_{t+1} = \beta^{-1} \tag{2.19}$$"

    # Inline $... \tag{n}$ -> display $$... \tag{n}$$ (fixes Aoki p. 19 compile failures)
    inline_in = r"Thus we obtain $x_t = y_t \tag{12}$ in equilibrium."
    assert (
        normalize_equation_tags(inline_in)
        == r"Thus we obtain $$x_t = y_t \tag{12}$$ in equilibrium."
    )

    # Trailing \quad (n) and \text{(n)} in display math -> \tag{n}
    quad_in = r"$$Y_t = C_t + I_t \quad (3.1)$$"
    assert normalize_equation_tags(quad_in) == r"$$Y_t = C_t + I_t \tag{3.1}$$"

    text_in = r"$$Y_t = C_t + I_t \text{(A.99)}$$"
    assert normalize_equation_tags(text_in) == r"$$Y_t = C_t + I_t \tag{A.99}$$"


def test_normalize_equation_tags_runs_through_base_engine_clean_output() -> None:
    raw = r"Model gives $x_t = 1 \tag{4}$ and $$y_t = 2 \eqno(5)$$."
    cleaned = BaseEngine._clean_output(raw, engine="qwen")
    assert r"$$x_t = 1 \tag{4}$$" in cleaned
    assert r"$$y_t = 2 \tag{5}$$" in cleaned
    assert r"\eqno" not in cleaned


def test_audit_catches_dropped_greek_and_accent_collapse_and_missing_tags() -> None:
    # GKP p. 6 / BCGM p. 19 shape: native has ξ and ϱ, VLM drops ξ and swaps ϱ->θ
    native = "E_t[Λ_{t+1} ξ_{t+1}] and ϱ/2 Y_t π_t^2 with ¯r_t and ¯π_t"
    bad_md = r"$$E_t[\Lambda_{t+1}] + \frac{\theta}{2} Y_t \pi_t^2 + \tilde{r}_t + \tilde{\pi}_t$$"

    audit = audit_page_math_against_native(bad_md, native, expected_tags=["2.10", "2.11"])
    assert audit.has_issues is True
    assert audit.missing_tags == ("2.10", "2.11")
    assert "xi" in audit.missing_greek
    assert "rho" in audit.missing_greek
    assert any("overbar collapse" in s for s in audit.accent_swaps)


def test_audit_is_clean_when_greek_accents_and_tags_match() -> None:
    native = "E_t[Λ_{t+1} ξ_{t+1}] and ϱ/2 Y_t π_t^2 with ¯r_t and ¯π_t"
    good_md = (
        r"$$E_t[\Lambda_{t+1} \xi_{t+1}] \tag{2.10}$$"
        "\n"
        r"$$\frac{\varrho}{2} Y_t \pi_t^2 + \bar{r}_t + \bar{\pi}_t \tag{2.11}$$"
    )
    audit = audit_page_math_against_native(good_md, native, expected_tags=["2.10", "2.11"])
    assert audit.has_issues is False
    assert audit.summary() == ""


def test_vlm_page_judge_rejects_overbar_collapse_and_multi_greek_drop() -> None:
    from pathlib import Path

    from socr.core.config import EngineType
    from socr.core.providers import ProviderProfile
    from socr.core.result import PageOutput, PageStatus
    from socr.judge.judge import JudgeVerdict
    from socr.pipeline.agentic import route_page
    from socr.pipeline.judges import VLMPageJudge

    qwen = ProviderProfile(
        engine=EngineType.QWEN,
        tier="local",
        cost_per_page_usd=0.0,
        supports_per_page=True,
        id="qwen",
        backend="ollama",
        model="qwen3-vl:30b-a3b-instruct",
    )
    gemini = ProviderProfile(
        engine=EngineType.GEMINI,
        tier="cloud",
        cost_per_page_usd=0.02,
        supports_per_page=True,
        id="gemini",
        backend="gemini-api",
        model="gemini-4-hydrogen",
    )

    class _AlwaysAcceptJudge:
        model = "stub-judge"

        def judge(self, image_path: Path, ocr_text: str) -> JudgeVerdict:
            return JudgeVerdict(faithful=True, issues=[], confidence=0.95)

    # Grimm REStud p. 9 shape: native has overbars ¯r_t, ¯π_t; qwen swaps all to \tilde,
    # gemini preserves \bar. route_page must reject qwen and escalate to gemini.
    native_grimm = "State space: ¯r_t + ¯π_t + ¯ts_t and ϕ_t"
    judge = VLMPageJudge(
        _AlwaysAcceptJudge(),
        render_image=lambda _n: Path("/tmp/p9.png"),
        native_text_for_page=lambda _n: native_grimm,
    )
    calls: list[str] = []

    def run_engine(profile: ProviderProfile, page_num: int) -> PageOutput:
        calls.append(profile.engine.value)
        if profile.engine == EngineType.QWEN:
            text = r"State space: $\tilde{r}_t + \tilde{\pi}_t + \tilde{ts}_t$ and $\phi_t$"
        else:
            text = r"State space: $\bar{r}_t + \bar{\pi}_t + \overline{ts}_t$ and $\phi_t$"
        return PageOutput(
            page_num=page_num,
            text=text,
            status=PageStatus.SUCCESS,
            engine=profile.engine.value,
        )

    res = route_page(9, [qwen, gemini], run_engine, judge)
    assert res.accepted is True
    assert calls == ["qwen", "gemini"]
    assert res.final_output.engine == "gemini"

    # Single missing Greek letter does NOT trigger hard rejection (avoids chart-axis false positives).
    one_greek_judge = VLMPageJudge(
        _AlwaysAcceptJudge(),
        render_image=lambda _n: Path("/tmp/p10.png"),
        native_text_for_page=lambda _n: "Axis label α and prose about inflation.",
    )
    out = PageOutput(
        page_num=10,
        text="Prose about inflation.",
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    assert one_greek_judge.assess(out, qwen).accept is True


def test_extract_and_restore_margin_equation_tags_on_real_pdf_page(tmp_path) -> None:
    import fitz

    from socr.math.verify_math import (
        extract_margin_equation_tags,
        restore_missing_equation_tags,
    )

    pdf_path = tmp_path / "eq_tags.pdf"
    doc = fitz.open()
    page = doc.new_page(width=540, height=700)
    # Normal body lines establishing right margin around x1=460
    page.insert_text(
        (70, 80), "This paper studies optimal monetary policy under frictions.", fontsize=10
    )
    page.insert_text(
        (70, 96), "As shown by (2.6) in the benchmark equilibrium we obtain:", fontsize=10
    )
    # Right-margin equation labels (2.6) and (2.7) at x=435..460
    page.insert_text((180, 140), "R_t = beta^{-1}", fontsize=10)
    page.insert_text((435, 140), "(2.6)", fontsize=10)
    page.insert_text((180, 190), "Y_t = C_t + I_t", fontsize=10)
    page.insert_text((435, 190), "(2.7)", fontsize=10)
    # Prose line ending at margin so 95th percentile x1 is ~460
    page.insert_text(
        (70, 240),
        "The equilibrium condition is summarized cleanly across the full line width.",
        fontsize=10,
    )
    doc.save(pdf_path)
    doc.close()

    with fitz.open(pdf_path) as opened:
        tags = extract_margin_equation_tags(opened[0])
    assert tags == ["2.6", "2.7"]

    # Both untagged -> both restored
    md = "Intro.\n\n$$R_t = \\beta^{-1}$$\n\n$$Y_t = C_t + I_t$$\n"
    restored = restore_missing_equation_tags(md, tags)
    assert r"\tag{2.6}" in restored
    assert r"\tag{2.7}" in restored

    # Count mismatch -> untouched (fail-safe)
    one_eq = "$$R_t = \\beta^{-1}$$"
    assert restore_missing_equation_tags(one_eq, tags) == one_eq

    # Existing tag mismatch -> untouched (fail-safe)
    wrong_tag = "$$R_t = \\beta^{-1} \\tag{9.9}$$\n\n$$Y_t = C_t + I_t$$"
    assert restore_missing_equation_tags(wrong_tag, tags) == wrong_tag


def test_extract_left_margin_and_fold_detached_and_standalone_dollar_tags(tmp_path) -> None:
    """David v3 regressions: GK 2015 left-margin labels + detached (2), GKP standalone $...$."""
    import fitz

    from socr.math.verify_math import (
        extract_margin_equation_tags,
        restore_missing_equation_tags,
    )

    pdf_path = tmp_path / "left_eq_tags.pdf"
    doc = fitz.open()
    page = doc.new_page(width=540, height=700)
    page.insert_text((70, 80), "Body prose establishing left margin at x0=70.", fontsize=10)
    page.insert_text((70, 140), "(2)", fontsize=10)
    page.insert_text((200, 140), "R_t = beta^{-1}", fontsize=10)
    page.insert_text((70, 190), "(3)", fontsize=10)
    page.insert_text((200, 190), "Y_t = C_t + I_t", fontsize=10)
    page.insert_text((70, 240), "More body prose establishing left margin at x0=70.", fontsize=10)
    doc.save(pdf_path)
    doc.close()

    with fitz.open(pdf_path) as opened:
        tags = extract_margin_equation_tags(opened[0])
    assert tags == ["2", "3"]

    # Detached (2) before $$...$$ and bare \quad 3 inside $$...$$
    md_detached = "(2)\n\n$$R_t = \\beta^{-1}$$\n\n$$Y_t = C_t + I_t \\quad 3$$\n"
    res_detached = restore_missing_equation_tags(md_detached, tags)
    assert r"$$R_t = \beta^{-1} \tag{2}$$" in res_detached
    assert r"$$Y_t = C_t + I_t \tag{3}$$" in res_detached
    assert "(2)\n" not in res_detached

    # Standalone single-$ display paragraphs (GKP p. 8) promoted to $$... \tag{n}$$
    md_single = "Intro.\n\n$R_t = \\beta^{-1}$\n\nNext:\n\n$Y_t = C_t + I_t$\n"
    res_single = restore_missing_equation_tags(md_single, tags)
    assert r"$$R_t = \beta^{-1} \tag{2}$$" in res_single
    assert r"$$Y_t = C_t + I_t \tag{3}$$" in res_single


def test_audit_catches_single_high_prec_greek_drop_and_partial_bar_collapse() -> None:
    """David v3 regressions: BCGM WP p. 19 (ϱ -> θ) and Grimm WP p. 11 (bars -> tildes)."""
    from socr.math.verify_math import (
        HIGH_PRECISION_GREEK_FAMILIES,
        audit_page_math_against_native,
    )

    # BCGM WP p. 19: single high-precision Greek symbol ϱ dropped (swapped to \theta)
    native_rho = "The adjustment cost is ϱ/2 (π_t - 1)^2."
    bad_md = r"The adjustment cost is $\theta/2 (\pi_t - 1)^2$."
    audit_rho = audit_page_math_against_native(bad_md, native_rho)
    assert "rho" in audit_rho.missing_greek
    assert any(g in HIGH_PRECISION_GREEK_FAMILIES for g in audit_rho.missing_greek)

    # Grimm WP p. 11: 12 native bars collapse to 4 bars + 8 invented tildes
    native_bars = "Trends: " + " ".join(["y¯"] * 12)
    bad_tildes = "Trends: " + " ".join([r"\bar{y}"] * 4 + [r"\tilde{y}"] * 8)
    audit_bars = audit_page_math_against_native(bad_tildes, native_bars)
    assert any("partial overbar-to-tilde collapse" in s for s in audit_bars.accent_swaps)
