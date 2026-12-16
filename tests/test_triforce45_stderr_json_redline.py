"""Triforce #4 + #5: stderr tail truncation, judge JSON LaTeX escapes, and
math fraction-bar strikethrough false positives.

Hermetic regression tests. Real-PDF verification (Christiano 2010 p.35 and
Aoki 2019 p.17 -> 0 hits) is reported in the ticket summary; it is not
repeated here because those PDFs are not in the repo.
"""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from socr.core.native_prose_layout import (
    _is_frac_bar_rule,
    _is_math_strike_span,
    _is_prose_strike_word,
    detect_native_strikethrough_hits,
)
from socr.judge.judge import JudgeReplyUnparseableError, _extract_json, parse_verdict
from socr.routing.cascade_policy import extract_cli_actionable_error, sanitize_cli_stderr

# --------------------------------------------------------------------------
# 1. sanitize_cli_stderr: chatter + 429 tail
# --------------------------------------------------------------------------

_STARTUP_CHATTER = (
    "FutureWarning: Possible nested set at position 1\n"
    "  warnings.warn('x', FutureWarning)\n"
    "2024-01-01 - INFO - socr.engines.gemini - starting page 12\n"
    "2024-01-01 - INFO - loading prompts\n"
)


def test_stderr_actionable_tail_preserves_429() -> None:
    stderr = (_STARTUP_CHATTER * 8) + (
        "\nTraceback (most recent call last):\n"
        '  File "cli.py", line 1\n'
        "google.api_core.exceptions.ResourceExhausted: "
        "429 RESOURCE_EXHAUSTED Quota exceeded\n"
    )
    assert len(stderr) > 500
    out = sanitize_cli_stderr(stderr)
    assert "429 RESOURCE_EXHAUSTED" in out
    assert "FutureWarning" not in out
    assert extract_cli_actionable_error(stderr, returncode=1).startswith("quota/rate-limit")


def test_stderr_tail_truncates_head_not_tail() -> None:
    stderr = "E" * 600 + " FINAL_MARKER"
    out = sanitize_cli_stderr(stderr)
    assert "FINAL_MARKER" in out
    assert "..." in out


def test_stderr_only_chatter_is_kept() -> None:
    # When stderr is only startup chatter, the chatter is kept (fallback).
    out = sanitize_cli_stderr("FutureWarning: hi\n2024-01-01 - INFO - x\n")
    assert "FutureWarning" in out


# --------------------------------------------------------------------------
# 2. _extract_json: illegal LaTeX backslash escapes
# --------------------------------------------------------------------------


def test_extract_json_invalid_escape_is_sanitised() -> None:
    # \gamma / \sigma start with invalid JSON escapes (\g, \s) and must go
    # through the one-shot sanitisation retry with their text intact.
    data = _extract_json('{"faithful": false, "issues": ["dropped \\gamma and \\sigma"]}')
    assert data == {"faithful": False, "issues": ["dropped \\gamma and \\sigma"]}
    verdict = parse_verdict('{"faithful": false, "issues": ["dropped \\gamma"]}')
    assert verdict.faithful is False


def test_extract_json_latex_beta_frac_parses_without_crash() -> None:
    # \beta / \frac are valid JSON escapes (\b, \f), so they parse on the fast
    # path with faithful preserved; pin only the verdict, not the issue text.
    data = _extract_json('{"faithful": false, "issues": ["dropped \\beta and \\frac{1}{2}"]}')
    assert data["faithful"] is False
    assert isinstance(data["issues"], list) and data["issues"]


def test_extract_json_fence_and_prose_paths_sanitise() -> None:
    fenced = _extract_json('```json\n{"faithful": false, "issues": ["saw \\psi and \\alpha"]}\n```')
    assert fenced["issues"] == ["saw \\psi and \\alpha"]
    prose = _extract_json('My verdict: {"faithful": false, "issues": ["saw \\psi"]} end')
    assert prose == {"faithful": False, "issues": ["saw \\psi"]}


def test_extract_json_valid_escapes_untouched() -> None:
    data = _extract_json('{"faithful": true, "issues": ["line\\nbreak and \\u0041"]}')
    assert data["issues"] == ["line\nbreak and A"]


def test_extract_json_mixed_escaped_and_unescaped_latex_does_not_corrupt() -> None:
    # Already-escaped \\phi alongside unescaped \pi previously turned \\phi into \\\phi.
    raw = r'{"faithful": false, "issues": ["kept \\phi but dropped \pi and \xi"]}'
    data = _extract_json(raw)
    assert data["faithful"] is False
    assert r"\phi" in data["issues"][0]
    assert r"\pi" in data["issues"][0]
    assert r"\xi" in data["issues"][0]


def test_extract_json_invalid_u_latex_escape_sanitised() -> None:
    # \underline / \upsilon trigger Invalid \uXXXX escape in json.loads.
    raw = r'{"faithful": false, "issues": ["used \underline instead of \overline and \upsilon"]}'
    data = _extract_json(raw)
    assert data["faithful"] is False
    assert r"\underline" in data["issues"][0]
    assert r"\upsilon" in data["issues"][0]


@pytest.mark.parametrize(
    "bad",
    [
        '{"faithful": false, "issues": [}',
        '{"faithful": tru}',
        "not json at all",
        '{"faithful": false, "issues": ["dropped \\gamma"',
    ],
)
def test_extract_json_structurally_broken_still_raises(bad: str) -> None:
    with pytest.raises(JudgeReplyUnparseableError):
        parse_verdict(bad)


# --------------------------------------------------------------------------
# 3. detect_native_strikethrough_hits: math / fraction-bar false positives
# --------------------------------------------------------------------------


def _synthetic_frac_page() -> fitz.Page:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 200), "frac", fontsize=11, fontname="helv")
    page.insert_text((100, 216), "tione", fontsize=11, fontname="helv")
    page.draw_line((100, 208), (130, 208), width=0.8)
    return page


def _synthetic_prose_strike_page() -> fitz.Page:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 200), "Safeguards rely on trust", fontsize=11, fontname="helv")
    page.insert_text((100, 230), "whenever conditions", fontsize=11, fontname="helv")
    rect = page.search_for("whenever")[0]
    page.draw_line(
        (rect.x0, rect.y0 + 0.5 * rect.height),
        (rect.x1, rect.y0 + 0.5 * rect.height),
        width=0.8,
    )
    return page


def _synthetic_single_letter_strike_page() -> fitz.Page:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 200), "x", fontsize=11, fontname="helv")
    rect = page.search_for("x")[0]
    page.draw_line(
        (rect.x0, rect.y0 + 0.5 * rect.height),
        (rect.x1, rect.y0 + 0.5 * rect.height),
        width=0.8,
    )
    return page


def test_frac_bar_synthetic_has_zero_hits() -> None:
    assert detect_native_strikethrough_hits(_synthetic_frac_page()) == 0


def test_real_prose_strikethrough_still_fires() -> None:
    assert detect_native_strikethrough_hits(_synthetic_prose_strike_page()) >= 1


def test_single_letter_variable_strike_ignored() -> None:
    # Pre-fix this fired: the rule crosses the word bbox middle-band. A single
    # letter is a math variable, never struck prose.
    assert detect_native_strikethrough_hits(_synthetic_single_letter_strike_page()) == 0


@pytest.mark.parametrize(
    ("font", "is_math"),
    [
        ("cmsy8", True),
        ("cmmi8", True),
        ("cmsy6", True),
        ("cmex10", True),
        ("Symbol", True),
        ("ABCDEF+Symbol", True),
        ("helv", False),
        ("AGaramond-Regular", False),
        ("TTdcr10", False),
        ("cmr10", False),
    ],
)
def test_math_strike_span_families(font: str, is_math: bool) -> None:
    assert _is_math_strike_span(font) is is_math


@pytest.mark.parametrize(
    ("word", "is_prose"),
    [
        ("whenever", True),
        ("if", True),
        ("x", False),
        ("1", False),
        ("=", False),
        ("\x00", False),
        ("\uf8eb", False),
    ],
)
def test_prose_strike_word_shape(word: str, is_prose: bool) -> None:
    assert _is_prose_strike_word(word) is is_prose


def test_frac_bar_geometry_measured_on_christiano() -> None:
    # Gaps measured on Christiano et al. (2010) p.35, the 1/4 bar.
    rule = (180.5, 510.84, 187.5, 511.35)
    numerator = (181.5, 498.4, 186.7, 509.9)
    denominator = (181.5, 512.9, 186.7, 524.5)
    assert _is_frac_bar_rule(rule, [numerator, denominator], horiz=True) is True
    # Full prose lines a line-pitch away are never fraction parts.
    prose_rule = (100.0, 107.0, 130.0, 107.5)
    line_above = (72.0, 80.0, 540.0, 93.4)
    line_below = (72.0, 114.0, 540.0, 127.4)
    assert _is_frac_bar_rule(prose_rule, [line_above, line_below], horiz=True) is False
    assert _is_frac_bar_rule(rule, [numerator], horiz=True) is False
    assert _is_frac_bar_rule(rule, [], horiz=True) is False


def test_loaded_source_is_this_checkout() -> None:
    import socr

    src = Path(__file__).resolve().parents[1] / "src"
    assert Path(socr.__file__).resolve().is_relative_to(src), socr.__file__
