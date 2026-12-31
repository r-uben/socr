"""Symbols a reading puts on the wrong side of a fraction line.

Boissay et al. (2026), equation (18), divides by the markup times the real wage; the reading
divided by the markup and multiplied by the wage. Equation (10) of the RESTUD version prints
the steady-state markup over the current one; the reading turned the fraction upside down.
Every symbol is there in both readings, so no count of symbols sees either error.

The page side is read from the ruled line: which letters and digits stand above it and which
below. A fraction that merely fails to match is no finding, because the page side is
sometimes read wrongly. A finding needs the reading to show the error itself: the fraction
inverted, or the symbols missing from its denominator written directly after it.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterator

from socr.math.overbars import _LATIN_COMMANDS, _Glyph, _glyphs_and_lines, _Line, _symbol

logger = logging.getLogger(__name__)

#: The symbols above and below one fraction line.
Fraction = tuple[Counter[str], Counter[str]]

# Lengths are fractions of the font size, measured on the 14-paper benchmark
# (``docs/log/2026-12-24_fraction-lines.md``).

#: Ink of a letter above and below its baseline.
_ASCENT = 0.7
_DESCENT = 0.2

#: Rows of one fraction leave at most this much white between them; a line of text above or
#: below the formula leaves more.
_ROW_MAX_GAP = 0.35

#: Letters closer than this on one baseline belong to one run of text.
_RUN_MAX_GAP = 0.6

#: How far a run may stick out past the line and still belong to the fraction.
_MAX_OVERHANG = 0.25

#: Rows whose baselines differ by at most this are both next to the line (a letter and its
#: subscript).
_NEXT_TO_LINE = 0.3

#: Nothing in a fraction is larger than the letters next to its line by more than this. Keeps
#: the subscript of a letter out of the small fraction in its exponent.
_MAX_SIZE_RATIO = 1.15

_FRAC_RE = re.compile(r"\\[dtc]?frac(?![A-Za-z])")
_TOKEN_RE = re.compile(r"\\([A-Za-z]+)|([^\W_])")
_ONE_TOKEN_RE = re.compile(r"\\[A-Za-z]+|.", re.DOTALL)

#: Function names LaTeX writes as a command and a page prints letter by letter.
_FUNCTIONS = frozenset({"max", "min", "log", "exp", "ln", "lim", "sup", "inf", "Pr"})

#: What ends the product a fraction stands in. ``\frac{a}{b}/c`` equals a over bc, so a slash
#: ends it too.
_PRODUCT_END_RE = re.compile(
    r"\\\\|[}&=$/]|\\(?:q?quad|equiv|approx|sim|leq?|geq?|tag|eqno|begin|end|text)(?![A-Za-z])"
)


def _run_extents(glyphs: list[_Glyph]) -> dict[_Glyph, tuple[float, float]]:
    """For each glyph, where the unbroken text on its baseline starts and ends."""
    rows: dict[int, list[_Glyph]] = {}
    for glyph in glyphs:
        rows.setdefault(round(glyph.baseline), []).append(glyph)
    extents = {}
    for glyph in glyphs:
        y = round(glyph.baseline)
        row = [
            g
            for k in (y - 1, y, y + 1)
            for g in rows.get(k, ())
            if abs(g.baseline - glyph.baseline) < 1
            and 1 / _MAX_SIZE_RATIO <= g.size / glyph.size <= _MAX_SIZE_RATIO
        ]
        x0, x1 = glyph.x0, glyph.x1
        for g in sorted(row, key=lambda g: -g.x1):
            if g.x0 < x0 and x0 - g.x1 <= _RUN_MAX_GAP * glyph.size:
                x0 = g.x0
        for g in sorted(row, key=lambda g: g.x0):
            if g.x1 > x1 and g.x0 - x1 <= _RUN_MAX_GAP * glyph.size:
                x1 = g.x1
        extents[glyph] = (x0, x1)
    return extents


def _side(line: _Line, glyphs: list[_Glyph], rules: list[_Line], *, below: bool) -> list[_Glyph]:
    """The glyphs stacked on one side of *line* without a gap, nearest first.

    A smaller fraction inside this one counts through its own rule, which fills the gap
    between its two rows.
    """
    sign = 1 if below else -1
    ink: list[tuple[float, float, _Glyph | _Line]] = []
    for g in glyphs:
        ends = (g.baseline - _ASCENT * g.size - line.y, g.baseline + _DESCENT * g.size - line.y)
        near, far = sorted(sign * end for end in ends)
        if near + far > 0:
            ink.append((near, far, g))
    ink += [(sign * (r.y - line.y),) * 2 + (r,) for r in rules if sign * (r.y - line.y) > 0]
    stack: list[_Glyph] = []
    edge = 0.0
    size = max((g.size for g in glyphs), default=0.0)
    for near, far, item in sorted(ink, key=lambda entry: entry[0]):
        is_glyph = isinstance(item, _Glyph)
        if near - edge > _ROW_MAX_GAP * (item.size if is_glyph else size):
            break
        if is_glyph:
            stack.append(item)
        edge = max(edge, far)
    return stack


def _size_next_to(line: _Line, stack: list[_Glyph]) -> float:
    nearest = min(abs(g.baseline - line.y) for g in stack)
    return max(
        g.size for g in stack if abs(g.baseline - line.y) - nearest <= _NEXT_TO_LINE * g.size
    )


def native_fractions(page) -> list[Fraction]:
    """Every fraction *page* rules with a line. Never raises."""
    try:
        glyphs, lines = _glyphs_and_lines(page)
        rules = [line for line in lines if not line.is_macron]
        extents = _run_extents(glyphs) if rules else {}
        found = []
        for line in rules:
            inside = [
                g
                for g in glyphs
                if line.spans(g)
                and extents[g][0] >= line.x0 - _MAX_OVERHANG * g.size
                and extents[g][1] <= line.x1 + _MAX_OVERHANG * g.size
            ]
            nested = [
                r for r in rules if r is not line and r.x0 >= line.x0 - 1 and r.x1 <= line.x1 + 1
            ]
            above = _side(line, inside, nested, below=False)
            below = _side(line, inside, nested, below=True)
            if not above or not below:
                continue
            largest = _MAX_SIZE_RATIO * max(_size_next_to(line, above), _size_next_to(line, below))
            top, bottom = (
                Counter(_symbol(g.char) for g in side if g.char.isalnum() and g.size <= largest)
                for side in (above, below)
            )
            if top and bottom:
                found.append((top, bottom))
        return found
    except Exception as exc:
        logger.warning("fraction scan failed; fractions are not checked on this page: %s", exc)
        return []


def _symbols(latex: str) -> Counter[str]:
    from socr.math.verify_math import latex_greek_family

    found: Counter[str] = Counter()
    for command, char in _TOKEN_RE.findall(latex):
        if char:
            found[_symbol(char)] += 1
        elif command in _FUNCTIONS:
            found.update(command)
        elif symbol := latex_greek_family(command) or _LATIN_COMMANDS.get(command):
            found[symbol] += 1
    return found


def _argument(latex: str, start: int) -> tuple[str, int]:
    """The braced group or single token at *start*, and where it ends."""
    while start < len(latex) and latex[start].isspace():
        start += 1
    if not latex.startswith("{", start):
        token = _ONE_TOKEN_RE.match(latex, start)
        return (token[0], token.end()) if token else ("", start)
    depth = 0
    for i in range(start, len(latex)):
        if latex[i] in "{}" and latex[i - 1 : i] != "\\":
            depth += 1 if latex[i] == "{" else -1
            if depth == 0:
                return latex[start + 1 : i], i + 1
    return latex[start + 1 :], len(latex)


def _reading_fractions(markdown: str) -> Iterator[tuple[Counter[str], Counter[str], int]]:
    """Numerator, denominator and end of each fraction *markdown* writes, nested ones too."""
    for match in _FRAC_RE.finditer(markdown):
        top, end = _argument(markdown, match.end())
        bottom, end = _argument(markdown, end)
        yield _symbols(top), _symbols(bottom), end


def _follows(markdown: str, start: int, wanted: Counter[str]) -> bool:
    """Whether the factors right after *start* are made of exactly the *wanted* symbols."""
    seen: Counter[str] = Counter()
    while start < len(markdown) and not _PRODUCT_END_RE.match(markdown, start):
        if markdown[start].isspace():
            start += 1
        elif match := _FRAC_RE.match(markdown, start):
            top, end = _argument(markdown, match.end())
            bottom, start = _argument(markdown, end)
            seen += _symbols(top) + _symbols(bottom)
        else:
            factor, start = _argument(markdown, start)
            seen += _symbols(factor)
        if seen == wanted:
            return True
        if seen - wanted:
            return False
    return False


def _text(symbols: Counter[str]) -> str:
    return " ".join(sorted(symbols.elements()))


def misplaced_in_fractions(native: list[Fraction], markdown: str) -> list[str]:
    """What *markdown* puts on the wrong side of a fraction line the page prints, in words."""
    if not native:
        return []
    written = list(_reading_fractions(markdown))
    unmatched = []
    for top, bottom in native:
        match = next((w for w in written if w[:2] == (top, bottom)), None)
        if match is None:
            unmatched.append((top, bottom))
        else:
            written.remove(match)
    found = []
    for top, bottom in unmatched:
        for fraction in written:
            w_top, w_bottom, end = fraction
            if (w_top, w_bottom) == (bottom, top):
                found.append(f"fraction ({_text(top)})/({_text(bottom)}) upside down")
            elif (
                w_top == top
                and w_bottom < bottom
                and _follows(markdown, end, outside := bottom - w_bottom)
            ):
                found.append(
                    f"fraction ({_text(top)})/({_text(bottom)}) with {_text(outside)} "
                    "outside its denominator"
                )
            else:
                continue
            written.remove(fraction)
            break
    return found
