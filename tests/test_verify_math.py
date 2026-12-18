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
