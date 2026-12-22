"""Overbars a page prints over its letters, counted letter by letter.

``audit_page_math_against_native`` counts macron characters over a whole page, so it sees a
collapse of every bar and misses a single one. It also misses every bar that is not a macron:
Gertler and Kiyotaki (2015) set theirs as an underscore raised above the letter, and
Gertler, Kiyotaki and Prestipino (2020) draw them as a line. On p. 26 of the first, equation
(40) divides by phi-bar minus one and the shipped reading divided by phi minus one.

A drawn line is also how a fraction is ruled. The two are told apart by height (a fraction
leaves more room above its denominator) and by the numerator resting on the line.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import fitz

logger = logging.getLogger(__name__)

# All heights are fractions of the font size, measured on the 14-paper benchmark
# (``docs/log/2026-12-22_overbar-check.md``).

#: Where the ink of each bar character lies above its own baseline.
_MACRON_INK = 0.62
_UNDERSCORE_INK = -0.05

#: Height of a bar above the baseline of its letter: 0.57 over an x to 0.92 over a script-size
#: K. The lowest fraction rule over a full-size denominator is at 0.94.
_BAR_MIN_HEIGHT = 0.5
_BAR_MAX_HEIGHT = 0.93

#: How far a bar may stick out past the letters under it. A dashed chart line running over a
#: label, or the rule of a wide fraction, sticks out further.
_BAR_MAX_OVERHANG = 0.35

#: Letters up to this far below a line are read with it: far enough to see the denominator of
#: a fraction, near enough to leave out the next line of text.
_BELOW_MAX_HEIGHT = 1.3

#: A numerator's baseline is at most this far above its rule.
_NUMERATOR_MAX_GAP = 0.55

#: Characters closer than this belong to one run of text. A run wider than the line is the
#: text line above, not a numerator.
_RUN_MAX_GAP = 0.35

#: A drawn line at most this thick (points) is a rule; the benchmark's bars are 0.4 to 0.6.
_RULE_MAX_THICKNESS = 1.2

#: Letters at least this large against the largest one below the line are not subscripts.
_MAIN_SIZE_RATIO = 0.85

_MACRONS = frozenset("¯\u0304\u0305ˉ‾")

_WRAPPER = (
    r"(?:\\(?:mathrm|mathbf|mathit|mathcal|mathscr|mathbb|boldsymbol|bm|text|textit|"
    r"operatorname|tilde|hat|widetilde|widehat)\s*|[{\s])*"
)
_READING_BAR_RE = re.compile(
    r"\\(?:bar|overline|widebar)(?![A-Za-z])" + _WRAPPER + r"(\\[A-Za-z]+|[^\W\d_]+)?"
)
_READING_MACRON_RE = re.compile(r"([^\W\d_])[\u0304\u0305]")


@dataclass(frozen=True)
class _Glyph:
    char: str
    x0: float
    x1: float
    baseline: float
    size: float

    @property
    def middle(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass(frozen=True)
class _Line:
    x0: float
    x1: float
    y: float
    is_macron: bool = False

    def spans(self, glyph: _Glyph) -> bool:
        return self.x0 - 1 <= glyph.middle <= self.x1 + 1


#: LaTeX names of single letters that are not Greek.
_LATIN_COMMANDS = {"imath": "i", "jmath": "j", "ell": "l"}


def _symbol(char: str) -> str:
    """One name for a letter in the text layer and in a reading: ``phi`` for ϕ and φ."""
    from socr.math.verify_math import native_greek_family

    dotted = {"ı": "i", "ȷ": "j"}.get(char, char)
    return native_greek_family(dotted) or unicodedata.normalize("NFKD", dotted)[0]


def _glyphs_and_lines(page) -> tuple[list[_Glyph], list[_Line]]:
    glyphs: list[_Glyph] = []
    lines: list[_Line] = []
    underscores: list[_Line] = []
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for text_line in block.get("lines", ()):
            if text_line["dir"] != (1.0, 0.0):
                continue
            for span in text_line["spans"]:
                size = span["size"]
                if size <= 0:
                    continue
                for item in span["chars"]:
                    char, (x0, _y0, x1, _y1) = item["c"], item["bbox"]
                    baseline = item["origin"][1]
                    if char in _MACRONS:
                        lines.append(_Line(x0, x1, baseline - _MACRON_INK * size, True))
                    elif char == "_":
                        underscores.append(_Line(x0, x1, baseline - _UNDERSCORE_INK * size))
                    elif char.isprintable() and char.strip():
                        glyphs.append(_Glyph(char, x0, x1, baseline, size))
    # Underscores set end to end draw one long line, as a fraction rule.
    rules: list[_Line] = []
    for piece in sorted(underscores, key=lambda u: u.x0):
        for i, rule in enumerate(rules):
            if abs(rule.y - piece.y) < 1 and piece.x0 - rule.x1 < 1:
                rules[i] = _Line(rule.x0, max(rule.x1, piece.x1), rule.y)
                break
        else:
            rules.append(piece)
    lines.extend(rules)
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.height <= _RULE_MAX_THICKNESS and rect.width > _RULE_MAX_THICKNESS:
            lines.append(_Line(rect.x0, rect.x1, (rect.y0 + rect.y1) / 2))
    return glyphs, lines


def _has_numerator(line: _Line, size: float, glyphs: list[_Glyph], lines: list[_Line]) -> bool:
    """Whether some text rests on *line* and is no wider than it."""
    for glyph in glyphs:
        gap = line.y - glyph.baseline
        if not (line.spans(glyph) and -0.1 * size <= gap <= _NUMERATOR_MAX_GAP * size):
            continue
        if any(glyph.baseline < o.y < line.y - 0.5 and o.spans(glyph) for o in lines):
            continue  # it rests on a rule of its own, above this bar
        x0, x1 = glyph.x0, glyph.x1
        row = [
            g
            for g in glyphs
            if abs(g.baseline - glyph.baseline) < 1
            and _MAIN_SIZE_RATIO <= g.size / glyph.size <= 1 / _MAIN_SIZE_RATIO
        ]
        for other in sorted(row, key=lambda g: -g.x1):
            if other.x0 < x0 and x0 - other.x1 <= _RUN_MAX_GAP * size:
                x0 = other.x0
        for other in sorted(row, key=lambda g: g.x0):
            if other.x1 > x1 and other.x0 - x1 <= _RUN_MAX_GAP * size:
                x1 = other.x1
        if x0 >= line.x0 - _RUN_MAX_GAP * size and x1 <= line.x1 + _RUN_MAX_GAP * size:
            return True
    return False


def barred_letters(page) -> list[tuple[str, fitz.Rect]]:
    """Each overbar on *page*: the symbol of its (first) letter, and where the bar is."""
    glyphs, lines = _glyphs_and_lines(page)
    found = []
    for line in lines:
        below = [
            g
            for g in glyphs
            if g.char.isalpha()
            and line.spans(g)
            and 0 < g.baseline - line.y <= _BELOW_MAX_HEIGHT * g.size
        ]
        if not below:
            continue
        largest = max(g.size for g in below)
        main = [g for g in below if g.size >= _MAIN_SIZE_RATIO * largest]
        letter = min(main, key=lambda g: g.x0)
        height = (letter.baseline - line.y) / letter.size
        if not _BAR_MIN_HEIGHT <= height <= _BAR_MAX_HEIGHT:
            continue
        if not line.is_macron:
            overhang = max(letter.x0 - line.x0, line.x1 - max(g.x1 for g in main))
            if overhang > _BAR_MAX_OVERHANG * letter.size:
                continue
            if _has_numerator(line, letter.size, glyphs, lines):
                continue
        found.append((_symbol(letter.char), fitz.Rect(line.x0, line.y, line.x1, letter.baseline)))
    return found


def native_overbars(page) -> Counter[str]:
    """How many times *page* prints each letter with a bar over it. Never raises.

    Labels inside a chart are left out: a transcription rightly omits them.
    """
    from socr.math.figure_greek import chart_label_areas

    try:
        bars = barred_letters(page)
        figures, running_text = chart_label_areas(page) if bars else ([], [])
        found: Counter[str] = Counter()
        for symbol, rect in bars:
            letter = fitz.Point((rect.x0 + rect.x1) / 2, rect.y1 - 1)
            is_label = any(letter in f for f in figures) and not any(
                letter in t for t in running_text
            )
            found[symbol] += not is_label
        return +found
    except Exception as exc:
        logger.warning("overbar scan failed; bars are not checked on this page: %s", exc)
        return Counter()


def reading_overbars(markdown: str) -> list[frozenset[str]]:
    """The letters under each bar a reading writes; an empty set is a bar over something this
    module cannot name."""
    from socr.math.verify_math import latex_greek_family

    bars = []
    for match in _READING_BAR_RE.finditer(markdown):
        token = match.group(1) or ""
        if token.startswith("\\"):
            symbol = latex_greek_family(token[1:]) or _LATIN_COMMANDS.get(token[1:])
            bars.append(frozenset({symbol} if symbol else ()))
        else:
            letters = token if "{" in match.group(0) else token[:1]
            bars.append(frozenset(_symbol(char) for char in letters))
    for match in _READING_MACRON_RE.finditer(unicodedata.normalize("NFD", markdown)):
        bars.append(frozenset({_symbol(match.group(1))}))
    return bars


def missing_overbars(native: Counter[str], markdown: str) -> dict[str, int]:
    """Letters *markdown* writes with fewer bars than the page prints, and how many fewer.

    A bar over a word answers for any one of its letters, since a short bar is centred on the
    word and :func:`barred_letters` may name another letter than the first. A bar over
    something unnamed could be any of them, so each one excuses one missing bar.
    """
    if not native:
        return {}
    missing = Counter(native)
    bars = reading_overbars(markdown)
    for letters in sorted(bars, key=len):
        owed = next((s for s in sorted(letters) if missing[s] > 0), None)
        if owed:
            missing[owed] -= 1
    missing = +missing
    return {} if missing.total() <= sum(not b for b in bars) else dict(missing)
