"""Regression tests for MT-Extra/Belleek math fonts and shredded Symbol-font equations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from socr.core.born_digital import (
    _MATH_FAMILY_FONT_RE,
    _shredded_symbol_math_ops,
    detect_garbled_math,
)


class _FakePage:
    def __init__(self, blocks: list[dict]) -> None:
        self._blocks = blocks

    def get_text(self, mode: str = "text"):
        if mode == "dict":
            return {"blocks": self._blocks}
        return "\n".join(
            "".join(s.get("text", "") for s in ln.get("spans", []))
            for b in self._blocks
            if b.get("type") == 0
            for ln in b.get("lines", [])
        )


def _line(spans: list[tuple[str, str]]) -> dict:
    return {
        "spans": [
            {"text": txt, "font": font, "size": 10.0, "bbox": (100.0, 100.0, 120.0, 112.0)}
            for txt, font in spans
        ]
    }


@pytest.mark.parametrize(
    "font",
    [
        "MT-Extra",
        "ABCDEF+MT-Extra",
        "MTExtra",
        "BLEX",
        "ABCDEF+BLEX",
        "RBLMI",
        "ABCDEF+RBLMI",
    ],
)
def test_math_family_font_re_matches_mathtype_extra_and_belleek(font: str) -> None:
    assert _MATH_FAMILY_FONT_RE.search(font) is not None


@pytest.mark.parametrize(
    "font",
    ["TimesNewRomanPSMT", "AGaramond-Regular", "ArialMT", "NimbusRomNo9L-Regu"],
)
def test_math_family_font_re_excludes_body_fonts(font: str) -> None:
    assert _MATH_FAMILY_FONT_RE.search(font) is None


def test_shredded_symbol_math_ops_fires_on_isolated_symbol_operator_lines() -> None:
    page = _FakePage(
        [
            {
                "type": 0,
                "lines": [
                    _line([("The Phillips curve is given by", "AGaramond-Regular")]),
                    _line([("=", "Symbol")]),
                    _line([("+", "Symbol")]),
                    _line([("= −", "SymbolMT")]),
                ],
            }
        ]
    )
    assert _shredded_symbol_math_ops(page) == 3
    sig = detect_garbled_math(page, page.get_text("text"))
    assert sig.fired is True
    assert sig.shredded_symbol_math_ops == 3
    assert sig.nonzero()["shredded_symbol_math_ops"] == 3


def test_shredded_symbol_math_ops_ignores_inline_greek_bullets_and_single_op() -> None:
    page = _FakePage(
        [
            {
                "type": 0,
                "lines": [
                    # Inline Symbol Greek inside prose line -> not Symbol-only
                    _line(
                        [
                            ("The inflation rate ", "AGaramond-Regular"),
                            ("π", "Symbol"),
                            (" equals 2%.", "AGaramond-Regular"),
                        ]
                    ),
                    # Symbol bullet or Greek letter without math operator
                    _line([("•", "Symbol")]),
                    _line([("π", "Symbol")]),
                    # Single isolated operator below threshold (< 2)
                    _line([("=", "Symbol")]),
                ],
            }
        ]
    )
    assert _shredded_symbol_math_ops(page) == 0
    sig = detect_garbled_math(page, page.get_text("text"))
    assert sig.shredded_symbol_math_ops == 0
