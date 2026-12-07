"""Born-digital PDF detection and native text extraction.

Detects pages with genuine native text layers (born-digital) vs scanned pages
that may have low-quality baked-in OCR. Born-digital pages can skip OCR entirely
and use the extracted text directly.

Heuristics for distinguishing born-digital from baked-in OCR:
  - Text density: born-digital pages have consistent, dense text relative to
    page area; garbage OCR layers tend to be sparse or garbled.
  - Character quality: genuine text has normal word-length distributions and
    low ratios of non-ASCII/garbage characters.
  - Font consistency: born-digital PDFs embed proper fonts; scanned PDFs with
    OCR layers often have no real font info or use a single "invisible" font.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fitz

from socr.core.glyph_recovery import (
    GlyphRepairReport,
    count_control_byte_before_digit_hits,
    count_minus_as_digit_hits,
)
from socr.core.native_paragraphs import page_paragraphs
from socr.core.native_decimal_repair import (
    NativePageProjection,
    native_page_projection,
    native_page_text,
)
from socr.core.native_numeric_defects import (
    NativeNumericDefect,
    NativeNumericDefectReport,
    detect_native_numeric_defects,
    has_unresolved_native_numeric_defect,
)
from socr.core.pdf import apply_glyph_recovery, open_pdf

logger = logging.getLogger(__name__)

# Font families used exclusively for typeset mathematics in LaTeX/LuaTeX/XeTeX.
# These appear in basefont names regardless of whether PyMuPDF's text extraction
# still looks like math — which it often doesn't (subscripts flattened, Greek
# dropped, reading order broken).  A single match means the page has real math.
#
# Uses re.search (not re.match) to handle subset-prefixed names like
# "ABCDEF+CMMI10".
# GH-994: a "Table N" / "TABLE IV" caption at the start of a line.
_TABLE_CAPTION_RE = re.compile(r"^\s*(Table|TABLE)\s+([0-9]+[A-Za-z]?|[IVXLC]+)\b")
# GH-994: a horizontal stroke is a drawn line within this many pt of level, or a filled
# rect thinner than the second bound. Booktabs rules are hairlines; both are the cut-offs
# the GH-994 census measured with.
#: #1306: MuPDF's ``char_flags`` bits for a glyph that is inked (``FZ_STEXT_FILLED`` 16,
#: ``FZ_STEXT_STROKED`` 32). Text drawn in render mode 3 has neither. A span without the key is
#: taken as inked (kept, fail closed).
_INKED_FLAGS = 16 | 32
_HRULE_LINE_SLOPE_PT = 1.0
_HRULE_RECT_MAX_HEIGHT_PT = 2.0

_MATH_FONT_RE = re.compile(
    r"(?i)(CMMI|CMSY|CMEX|MSAM|MSBM|"  # Computer Modern + AMS math
    r"STIXMath|STIXSize|STIXNonUnicode|XITSMath|LatinModernMath|LMMath|"  # STIX/OpenType math
    r"AsanaMath|LibertinusMath|CambriaMath|NewCMMath|"  # other OTF math families
    r"PazoMath|"  # mathpazo's dedicated math family (GH-219) -- math-only, unlike
    # the URWPalladioL body font mathpazo pairs it with, which also sets ordinary
    # Palatino prose and would false-positive every Palatino-typeset paper as math.
    r"Euler|rsfs)"  # Euler script, RSFS (calligraphic)
)


def is_math_font(basefont: str) -> str | None:
    """The math family ``basefont`` belongs to, or None.

    The PUBLIC form of the math-font term behind the page-level ``has_equations``
    signal. Subset prefixes are handled (``ABCDEF+CMMI10`` matches ``CMMI``).

    Exists because the P4-M trigger measurement must count the SAME term P4-R
    routes on: a measurement made with a private copy of the rule describes a
    detector that is not the one in production, and nothing stops the two from
    drifting apart. Cold review round 1, finding 7 -- the alternative was a
    permanent allowlist entry blessing a private cross-package import.
    """
    match = _MATH_FONT_RE.search(basefont or "")
    return match.group(0) if match else None


def iter_page_span_records(page, *, clip=None):
    """Yield ``(block_index, line_index, span_dict)`` for every span on
    *page*, from its own ``get_text("dict")``.

    GH-624b round 3: THE shared page-span traversal primitive for this
    module and ``socr.tables.native_rows`` -- every caller wanting a
    different shape (bbox+font tuples, flat span dicts, a font-signature
    summary, or a ``(block, line)``-keyed grouping for a superscript
    check) builds on this rather than re-walking blocks/lines/spans
    itself. Deliberately does NOT swallow exceptions here -- callers that
    want a silent-failure seam (:func:`flatten_page_spans`,
    :func:`math_font_char_count`) wrap their own consumption in
    try/except, same as they did before this factor; callers that never
    caught a ``get_text`` failure before this factor
    (``_span_fonts``, the superscript walker in ``native_rows.py``) still
    propagate it identically -- the traversal itself is behaviour-neutral.
    """
    page_dict = page.get_text("dict", clip=clip) if clip is not None else page.get_text("dict")
    blocks = page_dict.get("blocks", [])
    for block_index, block in enumerate(blocks):
        for line_index, line in enumerate(block.get("lines", [])):
            for span in line.get("spans", []):
                yield block_index, line_index, span


def iter_page_spans(page, *, clip=None):
    """:func:`iter_page_span_records` without the block/line indices, for
    callers that only need the spans themselves."""
    for _block_index, _line_index, span in iter_page_span_records(page, clip=clip):
        yield span


def flatten_page_spans(page) -> list[dict]:
    """Flat ``[{"bbox", "text", "font", "size", "flags"}, ...]`` for every
    span on *page*.

    GH-624b: the font-evidence shape ``socr.tables.binding.bind()``'s
    optional ``spans`` argument wants. Never raises: a page whose text
    dict cannot be read returns ``[]``, same failure shape as
    :func:`math_font_char_count`.

    ``font``/``size``/``flags`` are passed through with NO default when a
    real span dict is missing one (``.get(...)`` with no fallback, unlike
    ``text``) -- Astra P1 round 4: ``bind()``'s font-signature check treats
    a missing attribute as absent evidence and abstains; substituting an
    invented ``""``/``0.0``/``0`` here would let two independently
    incomplete spans "agree" on that default and manufacture a merge with
    no real evidence behind it.
    """
    try:
        spans = list(iter_page_spans(page))
    except Exception:
        return []
    return [
        {
            "bbox": span.get("bbox"),
            "text": span.get("text", ""),
            "font": span.get("font"),
            "size": span.get("size"),
            "flags": span.get("flags"),
        }
        for span in spans
    ]


def math_font_char_count(page) -> int:
    """Characters on ``page`` rendered in a recognised math font.

    The magnitude behind the same signal, as a public measurement seam. Returns
    0 on a page with no math-font spans and never raises on a page whose text
    dict cannot be read.
    """
    try:
        spans = list(iter_page_spans(page))
    except Exception:
        return 0
    total = 0
    for span in spans:
        if is_math_font(span.get("font", "") or ""):
            total += len(span.get("text", ""))
    return total


# Math typeset with a broken font/ToUnicode map decodes operators and delimiters
# as Latin-1 letters and fraction glyphs: '=' -> '¼', '(' -> 'ð', ')' -> 'Þ',
# '+' -> 'þ', '-' -> a C0 control char. The delimiter letters and C0 controls do
# not occur in clean English or math prose, so even a few per line are a near-perfect
# signal of corrupted math — which the prose-oriented `_encoding_corruption_ratio`
# (mid-caps / slash-digits / run-on words) misses entirely. Greek (σ, ρ) and real
# typography (en-dash, U+2212 minus, ﬁ ligature, curly quotes) are deliberately
# NOT in this set: they are legitimate and must never trip math-corruption.
#
# #1305: the VULGAR FRACTION glyphs are different. English prose prints them for real
# ("growth is 2¾ percent", "a ¼ point cut"), so the glyph alone is not evidence. A
# fraction glyph counts as the '=' mojibake only when it stands in OPERATOR position
# (``_is_printed_fraction`` says when it does not).
_MATH_DELIMITER_MOJIBAKE_CHARS = frozenset("ðÞþÐ")
_VULGAR_FRACTION_CHARS = frozenset("¼½¾")
_MATH_MOJIBAKE_CHARS = _MATH_DELIMITER_MOJIBAKE_CHARS | _VULGAR_FRACTION_CHARS
# C0 control characters (excluding tab/newline/CR) — '-' and other operators
# decode to these on this font class.
_C0_CONTROL_CHARS = frozenset(chr(c) for c in range(0x20) if c not in (0x09, 0x0A, 0x0D))
_MATH_CORRUPTION_GLYPHS = _MATH_MOJIBAKE_CHARS | _C0_CONTROL_CHARS
#: Glyphs that count wherever they appear (everything except the fraction glyphs).
_ALWAYS_CORRUPT_GLYPHS = _MATH_DELIMITER_MOJIBAKE_CHARS | _C0_CONTROL_CHARS

#: Letters a token needs to count as a plain word (one letter is a variable). Fixed, not
#: corpus-tuned: one letter is the smallest token that can be a variable name, and the only
#: one-letter English word ("a") is handled by name below.
_PLAIN_WORD_MIN_LETTERS = 2
#: A compact variable has at most this many letters ("yy", "ax", "xy") or no vowel
#: ("xyz", "ps"). Fixed, not corpus-tuned: two letters is a product of single-letter
#: variables; longer tokens with a vowel are words. Counts only when BOTH sides are
#: compact and one of them is vowel-free.
_VARIABLE_MAX_LETTERS = 2
_VOWELS = frozenset("aeiouAEIOU")
#: Signs that may precede a number ("-2 ½ percent", "−2 ½ percent").
_NUMBER_SIGNS = "+-−"
_WORD_EDGE_PUNCT = ".,;:!?()[]{}\"'‘’“”"
#: Hyphens and dashes. They join words ("state-of-the-art", "percent—is") and sit against a
#: fraction as punctuation ("quarter—½ point"), never as an operand.
_HYPHENS = "-‐‑–—"
_OPENERS = "[{("
_CLOSERS = "]})%.,;:"
#: Punctuation that may touch a fraction glyph without being its neighbour: brackets, a
#: trailing '%', a dash, and a leading sign ("-¼ percent", "−¼ percent").
_GLUE_PUNCT = _OPENERS + _CLOSERS + _HYPHENS + "−"
#: The one-letter English article. It is the only single letter that is a word, so it is
#: the only one ``_is_printed_fraction`` has to tell apart from a variable.
_ARTICLE = "a"
#: Words that unit a number as "%" does: a fraction glued to a number and followed by one
#: is a printed rate whatever comes next.
_PERCENT_WORDS = frozenset({"percent", "pct"})
#: Names that start a math operand in an equation. After a number they are the right-hand
#: side of '=' ("2 = sin x"), never prose: "2 ¼ sin x" must not read as a printed fraction.
#: A fixed list of standard function names, not corpus-tuned.
_MATH_FUNCTIONS = frozenset({"sin", "cos", "tan", "log", "ln", "exp", "max", "min", "lim", "det"})
#: Characters of a bare operator token ("x ¼ y + z", "x ¼ y 2"): ASCII arithmetic and
#: relations, the Unicode relations (<= >= != ~= ==) and arithmetic signs (minus, times,
#: divide, dot, plus-minus, asterisk and dot operators), and the set/logic relations.
_OPERATOR_CHARS = frozenset("+-−*/^=<>×÷·±≤≥≠≈≡≅∼∝∗⋅∘∈∉⊂⊃⊆⊇∪∩∧∨")
#: Short English words that are vowel-free or one-syllable connectives. They are prose in
#: "2 ½ by 4" (dimensions), never a compact variable.
_PROSE_FUNCTION_WORDS = frozenset({"by", "to", "of", "or", "in", "on", "at", "per", "and", "with"})
#: A math function counts as an operand only with a math-shaped continuation. "min" is
#: also minutes: "2 ½ min", "3 ¼ min later" stay printed.
_FUNCTION_HEAD = re.compile(r"([A-Za-z]+)(.*)", re.DOTALL)


def _is_plain_word(token: str) -> bool:
    """A word of prose: letters only, hyphen compounds allowed, at least two letters.

    ``state-of-the-art`` and ``GDP`` are words; ``x``, ``-x``, ``αx`` and ``f(x)`` are not.
    An upper-case name like ``NP`` is a word too: ``P ¼ NP`` is caught by its one-letter
    left side, not by the shape of the right.
    """
    word = token.strip(_WORD_EDGE_PUNCT)
    if not word or any(ch in _MATH_CORRUPTION_GLYPHS for ch in word):
        return False
    parts = word.translate({ord(h): " " for h in _HYPHENS}).split(" ")
    return all(_is_latin_word(part) for part in parts) and any(
        len(part) >= _PLAIN_WORD_MIN_LETTERS for part in parts
    )


def _is_latin_word(part: str) -> bool:
    """Letters only, all Latin script: Greek (``αx``) is a math symbol, not prose."""
    return part.isalpha() and all("LATIN" in unicodedata.name(ch, "") for ch in part)


def _is_compact_variable(token: str) -> bool:
    """A compact Latin token that can be a variable name: <= two letters, or no vowel."""
    word = token.strip(_WORD_EDGE_PUNCT)
    if not _is_latin_word(word):
        return False
    return len(word) <= _VARIABLE_MAX_LETTERS or _is_vowel_free(word)


def _is_vowel_free(word: str) -> bool:
    return not any(ch in _VOWELS for ch in word)


def _is_operator_shape(left_tok: str, right_tok: str) -> bool:
    """Both sides compact variables, at least one of them vowel-free (``yy ¼ ax``).

    Two short English words ("at ½] to", "up ¼ of") each carry a vowel, so they stay
    prose. A vowel-free side ("yy", "xy", "x") is not a word.
    """
    return (
        _is_compact_variable(left_tok)
        and _is_compact_variable(right_tok)
        and (
            _is_vowel_free(left_tok.strip(_WORD_EDGE_PUNCT))
            or _is_vowel_free(right_tok.strip(_WORD_EDGE_PUNCT))
        )
    )


def _is_math_operand(right: list[str]) -> bool:
    """True if the right-hand side after a number starts an equation operand.

    A math function (``sin``, ``log``), a single-letter variable (``x``), or a vowel-free
    compact variable followed by an operator or a number (``xy + 1``, ``xy 2``). Greek
    and bracketed expressions are already not plain words, so they never reach this test.
    """
    if not right:
        return False
    word = _edge_piece(right[0], last=False).strip(_WORD_EDGE_PUNCT)
    head = _FUNCTION_HEAD.match(right[0].lstrip(_OPENERS))
    if head and head.group(1).lower() in _MATH_FUNCTIONS:
        return _is_math_continuation(head.group(2), right[1:])
    if len(word) == 1 and _is_latin_word(word):
        return True
    if (
        word.lower() in _PROSE_FUNCTION_WORDS
        or not (_is_compact_variable(word) and _is_vowel_free(word))
        or len(right) < 2
    ):
        return False
    nxt = right[1].strip(_WORD_EDGE_PUNCT)
    return _is_number(nxt) or bool(nxt) and set(nxt) <= _OPERATOR_CHARS


def _is_math_continuation(rest: str, after: list[str]) -> bool:
    """True if what follows a function name is math-shaped: ``min(x, y)``, ``sin x``.

    ``rest`` is the remainder of the function's own token; ``after`` the tokens behind
    it. A bracket, digit or operator glued to the name, or a next token that is a variable,
    number, operator, bracketed or non-Latin (Greek) is math. A name at the end of the
    line, or before prose ("min later", "min."), is not.
    """
    if rest and rest[0] in _OPENERS + "".join(_OPERATOR_CHARS) + "0123456789":
        return True
    if rest.strip(_WORD_EDGE_PUNCT) or not after:
        return False
    nxt = after[0].strip(_WORD_EDGE_PUNCT)
    if not nxt:
        return after[0][0] in _OPENERS
    return (
        after[0][0] in _OPENERS
        or _is_number(nxt)
        or set(nxt) <= _OPERATOR_CHARS
        or not _is_latin_word(nxt.translate({ord(h): None for h in _HYPHENS}))
        or (
            _is_compact_variable(nxt)
            and nxt.lower() not in _PROSE_FUNCTION_WORDS
            and (len(nxt) == 1 or _is_vowel_free(nxt))
        )
    )


def _is_number(token: str) -> bool:
    word = token.strip(_WORD_EDGE_PUNCT).lstrip(_NUMBER_SIGNS)
    return bool(word) and all(ch.isdigit() or ch in ".," for ch in word)


def _edge_piece(token: str, *, last: bool) -> str:
    """The last (or first) dash-separated piece of ``token``; the token if that is empty."""
    pieces = token.translate({ord(h): " " for h in _HYPHENS}).split()
    return (pieces[-1] if last else pieces[0]) if pieces else token


def _operand_tokens(text: str) -> list[str]:
    """Tokens of ``text`` without bare fraction glyphs and brackets.

    "[¼ to] ½{ to ¾}" is one range printed as a series of fractions: a neighbouring
    fraction is the same quantity again, so the word beside it is the real neighbour.
    """
    return [
        tok
        for tok in text.split()
        if tok.strip(_OPENERS + _CLOSERS)
        and not set(tok.strip(_OPENERS + _CLOSERS)) <= _VULGAR_FRACTION_CHARS
    ]


def _is_percent_word(token: str) -> bool:
    """True for the words that unit a number like '%' does ("2 ½ percent", "2 ½ pct")."""
    return token.strip(_WORD_EDGE_PUNCT).lower() in _PERCENT_WORDS


def _is_printed_fraction(line: str, i: int) -> bool:
    """True if the fraction glyph at ``line[i]`` is a real printed fraction.

    The rule, by neighbours (L = token before, R = token after, brackets and a ``%``
    skipped, a neighbouring fraction of the same series skipped):

    * glued after a digit: the digit is L, and the glyph must not touch an operand on its
      right (``2¾``, ``2¾%``, ``2¾ percent`` are printed; ``10¼5``, ``10¼x`` and
      ``10¼ 5+5`` are operator).
    * glued before a hyphenated word after a space or line start (``¼-point``): printed.
      ``x¼-y`` is the '=' of ``x = -y``.
    * R is a number: operator (``x ¼ 0``, ``2 ¼ 4``, ``log likelihood ¼ 0``): a
      fraction is never followed by a bare number in prose.
    * L is a number: printed iff a ``%``, a word or the end of the line follows
      (``1 ¼ percent``, ``8 ½%``, ``is 2 ½`` + wrapped ``percent``). A line never ends on
      the '=' of ``2 ¼``: mojibake '=' sits between two operands.
      A math function, a one-letter variable or a vowel-free variable before an operator or
      number after the glyph is an operand: ``2 ¼ sin x``, ``1 ¼ x + y`` are operator.
    * L is the article "a": printed iff a word follows and the word after that is a word
      or absent (``a ¼ point cut``). ``a ¼ sin x`` ends on a variable: operator.
    * L and R are both compact (at most two letters, or no vowel) and one is vowel-free
      (``yy ¼ ax``, ``xy ¼ z``): operator. ``at ½] to`` has a vowel on each side: prose.
    * L and R are each a plain word or missing: printed (``the ½ share``, ``raised it
      ¼ point``).
    * anything else is operator: a variable, a closing bracket or a math glyph on either
      side (``x ¼ y``, ``y ¼ αx``, ``P ¼ NP``, ``f(x) ¼ 1``).

    Ties go to "operator": a false operator costs a crop, a false fraction ships '='
    as '¼' silently.
    """
    before = line[i - 1] if i else ""
    after = line[i + 1] if i + 1 < len(line) else ""
    glued_digit = before.isdigit()
    if (
        after
        and after in _HYPHENS
        and i + 2 < len(line)
        and line[i + 2].isalpha()
        and (not before or before.isspace())
    ):
        return True  # "¼-point"; "x¼-y" is the '=' of x = -y
    # Neighbouring brackets, dashes, a sign and a trailing '%' are punctuation around the
    # glyph, not operands: "[at ½] to 3/4", "an 8 ½% rate", "quarter—½ point", "-¼ percent".
    if (before and not glued_digit and not before.isspace() and before not in _GLUE_PUNCT) or (
        after and not after.isspace() and after not in _GLUE_PUNCT
    ):
        return False
    left = _operand_tokens(line[:i].rstrip(_GLUE_PUNCT + " \t"))
    tail = line[i + 1 :]
    right_text = tail.lstrip(_GLUE_PUNCT + " \t")
    percent = "%" in tail[: len(tail) - len(right_text)]
    right = _operand_tokens(right_text)
    # The neighbour is the piece against the glyph: "mid-2018—about ½" -> "about".
    left_tok = _edge_piece(left[-1], last=True) if left else ""
    right_tok = _edge_piece(right[0], last=False) if right else ""
    if _is_number(left_tok) and (percent or _is_percent_word(right_tok)):
        return True  # "2 ½% a year", "2 ½% by 2027", "8 ½%, then": a rate, whatever follows
    if not (left_tok or right_tok) or _is_number(right_tok):
        return False
    if _is_number(left_tok):
        if _is_math_operand(right):
            return False  # "2 ¼ sin x", "1 ¼ x + y": the '=' of an equation
        return percent or not right_tok or _is_plain_word(right_tok)
    if left_tok.lower() == _ARTICLE:
        return _is_plain_word(right_tok) and (len(right) < 2 or _is_plain_word(right[1]))
    if _is_operator_shape(left_tok, right_tok):
        return False  # "yy ¼ ax": compact variables on both sides are an equation
    return (not left_tok or _is_plain_word(left_tok)) and (
        not right_tok or _is_plain_word(right_tok)
    )


def _line_glyph_count(line: str) -> int:
    return sum(
        1
        for i, ch in enumerate(line)
        if ch in _ALWAYS_CORRUPT_GLYPHS
        or (ch in _VULGAR_FRACTION_CHARS and not _is_printed_fraction(line, i))
    )


def corrupt_math_glyph_count(text: str) -> int:
    """Font-map mojibake glyphs in ``text`` that stand in for math symbols.

    THE shared predicate: the page detector (``_assess_page``), the recovery line
    selector and the numbered-equation selector in ``math.recover`` all count with it,
    so a page cannot be flagged with no region to recover (an orphan banner) or the
    reverse. Judged line by line: a fraction glyph's context never crosses a line.
    """
    return sum(_line_glyph_count(line) for line in text.split("\n"))


def line_has_corrupt_math(line: str) -> bool:
    """True if a line contains font-map mojibake standing in for math symbols."""
    return corrupt_math_glyph_count(line) > 0


#: Left-to-right text. Exempt from relegation on every page — see
#: ``block_is_page_furniture``.
_HORIZONTAL = (1.0, 0.0)

#: Decimal places used when comparing PyMuPDF line directions. They are unit
#: vectors, so three places distinguish the axis-aligned cases (1,0) / (0,1) /
#: (0,-1) while absorbing float noise in text set at a slight angle.
_DIR_PRECISION = 3


def dominant_text_direction(blocks: list) -> tuple[float, float]:
    """The page's prevailing writing direction, from its own line dirs.

    Derived from the page, never assumed to be horizontal: a rotated scan or a
    CJK vertical layout has a different prevailing direction, and hard-coding
    ``(1, 0)`` would classify every line on such a page as furniture.
    """
    tally: dict[tuple[float, float], int] = {}
    for block in blocks:
        for line in block.get("lines", []) or []:
            d = line.get("dir", (1.0, 0.0))
            key = (round(float(d[0]), _DIR_PRECISION), round(float(d[1]), _DIR_PRECISION))
            tally[key] = tally.get(key, 0) + 1
    if not tally:
        return (1.0, 0.0)
    return max(tally.items(), key=lambda kv: kv[1])[0]


def block_is_page_furniture(block: dict, dominant: tuple[float, float]) -> bool:
    """True when a block runs against the page's prevailing text direction.

    Publisher stamps ride the page margin rotated 90 degrees — "Downloaded from
    https://academic.oup.com/..." on every page of a JSTOR/OUP download. Spliced
    into prose they wreck its reading order.

    Callers RELEGATE such blocks to the end of the page; they must not delete
    them. Rotated text is not proof of worthlessness — a chart's axis labels and a
    rotated table header are also counter-directional, and are content. Direction
    is evidence about layout only (#145 review).

    Direction is the discriminator because it is a fact about the block rather
    than a guess about its words: matching on "Downloaded from" would be a
    publisher-specific string list that rots, while a stamp set at 90 degrees to
    the body text is structurally distinguishable on any page, in any language.

    A block with no directional lines is NOT furniture — absence of evidence must
    not delete text (#145).

    HORIZONTAL TEXT IS NEVER FURNITURE, even when it is the minority direction on
    its page. A page whose table is set landscape has a ROTATED dominant
    direction, and without this exemption the rule deletes the one horizontal
    block on it — which on the reference document is the running head carrying
    the page number, and a page number is citable content. Suppressing a stray
    publisher stamp is worth little; deleting a page number is precisely the loss
    this module exists to prevent, so the asymmetry is deliberate.
    """
    dirs = [
        (
            round(float(line.get("dir", dominant)[0]), _DIR_PRECISION),
            round(float(line.get("dir", dominant)[1]), _DIR_PRECISION),
        )
        for line in block.get("lines", []) or []
    ]
    if not dirs:
        return False
    return all(d != dominant and d != _HORIZONTAL for d in dirs)


def upright_rotation_degrees(direction: tuple[float, float]) -> int:
    """Degrees to rotate a page so its dominant text reads horizontally.

    DERIVED from the page's own writing direction, never guessed. ``direction``
    is the unit vector ``dominant_text_direction`` returns, so the angle that
    restores it to ``(1, 0)`` is simply its negated bearing. A guess is not an
    acceptable substitute: on the reference document ``(0, -1)`` needs 90 and
    ``prerotate(270)`` yields an upside-down page, which is no better for a model
    than the sideways original.

    Returns 0 for horizontal text and for the all-zero vector, matching
    :func:`text_direction_is_rotated`: absence of directional evidence must not
    cause a rotation (#145).

    Snapped to a right angle. Text set at a slight skew shares this code path,
    and rotating by an arbitrary angle would resample the glyphs for no gain --
    the model tolerates a few degrees of skew, and only the quadrant matters.
    """
    import math

    dx, dy = float(direction[0]), float(direction[1])
    if dx == 0.0 and dy == 0.0:
        return 0
    bearing = math.degrees(math.atan2(dy, dx))
    return int(round(-bearing / 90.0) * 90) % 360


def upright_rotation_for(page, clip=None) -> int:
    """Rotation in degrees making ``page``'s text read horizontally.

    With ``clip=None``, inspects the whole page's text direction. With a clip
    (a fitz.Rect or tuple bbox), inspects text direction within that region.

    When a clip is provided:
    - If the clip contains text lines, returns the rotation for the clip's
      dominant direction, ignoring the page-wide direction.
    - If the clip contains no text lines, falls back to the page-level rotation.
    - If clipped inspection raises an exception, returns 0 immediately (fail-open)
      rather than falling back to the page-derived rotation.

    Returns 0 whenever the page/clip is uninspectable, has no directional
    evidence, or cannot be inspected -- rendering unrotated is the status quo, so
    a failure here must never be worse than not having tried (fail-open by design).
    """
    try:
        if clip is None:
            blocks = page.get_text("dict").get("blocks", [])
        else:
            blocks = page.get_text("dict", clip=clip).get("blocks", [])
    except Exception:
        if clip is not None:
            return 0
        else:
            return 0

    if clip is not None:
        has_clipped_line = False
        for block in blocks:
            for line in block.get("lines", []) or []:
                text = "".join(span.get("text", "") for span in line.get("spans", []) or [])
                if text.strip():
                    has_clipped_line = True
                    break
            if has_clipped_line:
                break

        if not has_clipped_line:
            try:
                blocks = page.get_text("dict").get("blocks", [])
            except Exception:
                return 0

    if not blocks:
        return 0

    # GH-310: the fail-open guard wrapped only get_text. dominant_text_direction
    # and upright_rotation_degrees sat outside it, so a malformed ``dir`` -- or
    # any raise in either -- propagated out of a helper documented as
    # fail-open, aborting the crop extract() (whose call precedes _render_crop's
    # own error boundary, so its never-raises contract failed) and the OCR
    # render loop that now delegates here.
    #
    # One wrap, in the shared helper, covers every caller: #309 hoisted this, so
    # a second try at each call site would be the duplication that hoist removed.
    try:
        return upright_rotation_degrees(dominant_text_direction(blocks))
    except Exception:
        # Logged, not swallowed (GH-424 review). Fail-open must not mean
        # invisible: if either helper regresses, every page renders unrotated
        # and nothing anywhere says why. Debug level keeps a malformed `dir` on
        # one page from being noise, while `exc_info` keeps it diagnosable.
        logger.debug("upright_rotation_for: direction inspection failed", exc_info=True)
        return 0


def text_direction_is_rotated(direction: tuple[float, float]) -> bool:
    """True when a page's dominant text direction runs off the horizontal axis.

    ``abs(dy) >= abs(dx)`` is an axis comparison — which axis the text run lies
    closer to — not a numeric threshold; it reuses the same unit-vector line
    directions as ``dominant_text_direction`` and introduces no new constant.

    Ties (45 degrees, where ``abs(dx) == abs(dy)``) fail closed to rotated: the
    y-clustering rowizer that assembles reading order from line positions is
    provably wrong at 45 degrees, so a tied direction must not be treated as
    safely horizontal.

    The exact all-zero vector ``(0.0, 0.0)`` stays horizontal, per the
    absence-of-evidence precedent (#145, see ``block_is_page_furniture`` above:
    "A block with no directional lines is NOT furniture — absence of evidence
    must not delete text"). A page with no directional evidence at all must not
    be routed as rotated on the strength of that absence.
    """
    if direction == (0.0, 0.0):
        return False
    return abs(direction[1]) >= abs(direction[0])


def rotated_text_is_shredded(blocks: list, direction: tuple[float, float]) -> bool:
    """True when a rotated page's extracted lines are pieces of ONE text run.

    #263. On a rotated page the extractor sometimes breaks a single caption
    into one "line" per glyph run and emits them in y-order, i.e. reversed.
    The reference page (Kaminska-Mumtaz-Sustek p38) ships 177 characters over
    47 lines, 32 of them two characters or fewer::

        MC / O / F / round / a / ields / y / n / i / anges / h / c / requency

    Read off that page's own ``get_text("dict")``, every one of those lines
    carries ``dir=(0.0, -1.0)`` and ``bbox`` x-extent ``491.8 .. 503.7`` --
    the SAME column -- with y-extents that butt directly against each other
    (``94.5..113.7``, ``113.7..122.8``, ``122.5..130.1``, ...). They are not
    lines. They are one line the extractor cut up, and the cuts are visible in
    the geometry: two genuine lines of rotated text sit side by side in
    *different* columns and each spans the column's whole length, whereas two
    pieces of one run share a column and are adjacent along it.

    So the predicate compares each break against the page's own type size:

    * two lines are considered at all only when their extents PERPENDICULAR to
      the text direction overlap -- they sit on the same baseline column;
    * the break between them is **spurious** when their separation ALONG the
      text direction is non-negative (they do not overlap, so they are not
      stacked lines) and no larger than the thinner line's own perpendicular
      extent, which is that line's glyph height on this page. A gap smaller
      than one glyph height on a shared baseline is an inter-word space, not a
      line break;
    * every other pair is a genuine break.

    The verdict is ``spurious > genuine``: a comparison between two counts the
    page itself produces. There is no threshold to tune, and nothing here is
    calibrated against a corpus.

    A fraction-of-short-lines test was measured and REJECTED. Over the 11
    rotated born-digital pages in the reference corpus it cannot separate the
    defect from a chart: Pflueger-Rinaldi p37 extracts 67 short lines out of 95
    and is perfectly sound -- they are axis tick labels (``0 5 10 15 20``) --
    while its caption reads back verbatim. This predicate fires on 1 of those
    11 pages, the one known-damaged page, and on none of the other 10.

    ``blocks`` is ``page.get_text("dict")["blocks"]``; ``direction`` is the
    page's dominant text direction. Fewer than two comparable lines means no
    break to judge, and the answer is False -- the same absence-of-evidence
    rule the rest of this module follows (#145).
    """
    along = 1 if abs(direction[1]) >= abs(direction[0]) else 0
    perp = 1 - along
    spans: list[tuple[float, float, float, float]] = []
    for block in blocks or []:
        for line in block.get("lines", []) or []:
            bbox = line.get("bbox")
            if not bbox:
                continue
            text = "".join(span.get("text", "") for span in line.get("spans", []) or [])
            if not text.strip():
                continue
            line_dir = (
                round(float(line.get("dir", direction)[0]), _DIR_PRECISION),
                round(float(line.get("dir", direction)[1]), _DIR_PRECISION),
            )
            if line_dir != direction:
                continue
            spans.append((bbox[perp], bbox[perp + 2], bbox[along], bbox[along + 2]))
    if len(spans) < 2:
        return False
    # Column first, then position down the column: consecutive entries are the
    # pairs a reader would see as adjacent.
    spans.sort(key=lambda s: ((s[0] + s[1]) / 2.0, s[2]))
    spurious = genuine = 0
    for (p0, p1, a0, a1), (q0, q1, b0, b1) in zip(spans, spans[1:]):
        if min(p1, q1) - max(p0, q0) <= 0:
            genuine += 1  # different columns: a real line break
            continue
        separation = max(b0 - a1, a0 - b1)
        glyph_height = min(p1 - p0, q1 - q0)
        if 0 <= separation <= glyph_height:
            spurious += 1
        else:
            genuine += 1
    return spurious > genuine


#: Word tokens used to decide whether a region's markdown already contains a
#: line. Letters and numbers only: punctuation and the markdown table scaffolding
#: (pipes, dashes) must not count as content.
_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+(?:\.\d+)?")

#: Fraction of a text block that must lie inside a table region before the
#: region is treated as already representing it. Set at the midpoint because that
#: is what "the region contains this block" means — most of the block is inside
#: it. Not tuned: anything above 0.5 is a block the region genuinely covers, and
#: anything below is a block that merely brushes the region's edge. The old
#: behaviour was effectively a threshold of zero, which deleted a paragraph over
#: a single point of contact (#145).
_REGION_COVERAGE_DROP = 0.5

#: GH-592 (C1): a tab-aligned two-column list (e.g. a "PRESENT:" attendee
#: roster where the honorific and the name were typeset as two separate
#: columns) native-extracts as one column's lines in full, then the other's --
#: 11 bare "Mr."/"Ms." lines, then 11 names, on the Fed 1989-11-14 minutes p1
#: fixture. The seam is a horizontal gap comparable to a single word space
#: between the two columns, unlike a genuine multi-column prose layout (a
#: journal page), whose gutter is many word spaces wide.
#:
#: Measured (see docs/log/2026-09-06_C1-aligned-runs.md): on the Fed fixture,
#: the 11 honorific->name gaps range 0.92-1.76 word spaces (median word space
#: 6.42pt at this page's font size); on three real two-column papers' body
#: text (Fama-French 1997, Morris-Shin 1998, Grossman-Stiglitz 1980), the
#: narrowest column gap measured is 2.30 word spaces. The margin here is
#: real but not wide (~15% on each side) -- see ``LABEL_COLUMN_WIDTH_SHARE``
#: below for the discriminator that actually protects genuine two-column
#: prose from a false merge; the gap threshold alone is not sufficient (see
#: the Astra false-merge finding in the log).
ALIGNED_RUN_GAP_MAX_WORD_SPACES = 2.0

#: A gap-and-bijection match is not enough: two independent, unrelated prose
#: sentences placed in adjacent narrow columns can satisfy both (see the
#: Astra false-merge finding in docs/log/2026-09-06_C1-aligned-runs.md --
#: "We stopped the trial." / "We approved the drug." merged into one
#: semantically destroyed line). A genuine label column ("Mr."/"Ms.") is
#: always much NARROWER than the value column it labels; two independent
#: prose columns are not -- each is close to full column width. Require the
#: left block's median line width to be at most this share of the right
#: block's median line width.
#:
#: Measured (see the log) restricted to the actual candidate block range
#: `_try_aligned_run` evaluates -- not a whole-page approximation, which
#: gives a spuriously extreme number: Fed fixture ratio 0.51 (label column
#: median width 18.0pt vs. name column median width 35.28pt); Astra's
#: synthetic false-merge repro 1.0; the same three real papers' column-width
#: ratios (whole-page approximation, since no candidate run ever forms
#: there) all 0.97-1.03. Set with ~27% margin above the Fed ceiling (0.51)
#: and ~33% margin below the real-paper floor (0.97), erring toward the
#: lower (more conservative -- rejects more borderline cases) side of that
#: range per the "fail toward not merging" directive.
LABEL_COLUMN_WIDTH_SHARE = 0.65

#: Width asymmetry alone identifies "the left block is narrow", not "the
#: left block is a label column" (GH-592 Astra RESIDUAL finding, see the
#: log): four short "Note" labels beside four independent short sentences of
#: very different lengths can be narrow-left/wide-right AND pass the
#: bijection AND the gap check, yet still be unrelated content. What a
#: genuine label's VALUE column looks like structurally is a plain list of
#: short, independent entries -- never a WRAPPED PARAGRAPH, because a
#: wrapped paragraph's lines (all but the last) each run up against the
#: column's own measure (the greedy line-wrap fills every line until the
#: next word would overflow). A list of independent values does not do this
#: -- each entry ends wherever its own content ends, unrelated to the
#: column's width. If a majority of the right block's lines land within
#: ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` median word-widths of the
#: block's own widest line, treat it as wrapped body prose and do not merge.
#:
#: Two word-widths is deliberately generous: a wrapped line falls short of
#: the measure by at most the width of the one word that didn't fit (plus a
#: trailing space); a tighter tolerance would UNDER-count fill and let more
#: wrapped-paragraph cases slip past this guard, which is the wrong
#: direction per "fail toward not merging".
RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS = 2.0

#: See ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` above for the mechanics.
#: Measured (see the log), at that tolerance, over the actual candidate
#: right block: Fed fixture's name column fills at 0.182 (only its own
#: widest line and one long "Corrigan, Vice Chairman" outlier are anywhere
#: near the measure -- the other 9 bare names are not); a real Fed-minutes
#: paragraph wrapped to 4 lines fills at 0.75; Astra's exact residual repro
#: (four short, very unequal independent sentences) fills at exactly 0.50 --
#: at the boundary, and NOT caught by this guard with a strict ">"
#: comparison (see "Deviations"/residual note in the log: this is
#: acknowledged and accepted, not silently loosened to catch it). 0.5 reads
#: as "a majority" (strictly more than half) and sits with a wide margin
#: above the Fed positive (0.182) and exactly at, not above, Astra's
#: residual -- catching the real-body-prose case (0.75) without disturbing
#: the Fed merge.
MEASURE_FILL_SHARE_MAX = 0.5

#: A "run" must have at least this many paired rows before two x-disjoint
#: line groups are treated as an aligned run rather than a coincidental
#: single pair.
#:
#: GH-592 round 2 (see docs/log/2026-09-10_592-line-level-bijection.md):
#: moving the run search to LINE granularity means ``_find_aligned_runs``
#: can and does try a candidate of exactly 2 rows (the floor this constant
#: sets) as its own standalone run, not merely as a stepping stone inside a
#: bigger block. At 2 rows, ``LABEL_COLUMN_WIDTH_SHARE`` and
#: ``MEASURE_FILL_SHARE_MAX`` are computed over a median of exactly TWO
#: values -- which is just their average -- so a single outlier row (e.g.
#: one long name beside four short ones) can swing the average enough to
#: pass a check the same column fails when measured over its true, larger
#: extent. Reproduced directly: the width-ratio and fill-share regression
#: fixtures in tests/test_born_digital_aligned_runs.py (a uniform 0.8 ratio
#: that must never merge, and a wrapped paragraph beside a label that must
#: never merge) both falsely merged a 2-row TAIL subset containing the
#: fixture's one deliberately-long outlier line, at ``_ALIGNED_RUN_MIN_ROWS
#: = 2``, even though the same guards correctly reject the fixtures' full
#: (4- and 5-row) extent. A median over 3+ values needs TWO outliers on the
#: same side to move -- one long line among the rest can no longer swing it
#: alone. Raised to 3 for this reason; the real 1968-10-29 / 1977-11-15 /
#: 1990-11-13 Fed fixtures (11-16-row runs) are unaffected, and all
#: existing positive/negative fixtures pass at this floor. Not one of the
#: three geometry constants this round's dispatch protected (2.0 / 0.65 /
#: 0.5) -- this is the minimum-evidence floor the guards need to be
#: statistically meaningful, not a geometric threshold.
_ALIGNED_RUN_MIN_ROWS = 3

#: How many consecutive failed extensions to tolerate while growing a
#: candidate run before giving up on it. The Fed fixture's run only reaches
#: bijection (11 honorific lines vs. 11 name lines) once all five dict blocks
#: making up the two columns are included -- an odd running total (block 6
#: alone, then +block 7, then +block 8, then +block 9) cannot split evenly
#: and fails three extensions in a row before the fourth (+block 10) succeeds.
#: Not a measured value; a bound on search cost, set with margin over that
#: one observed case.
_ALIGNED_RUN_FAIL_STREAK_LIMIT = 4


def _median_word_space_width(words: list) -> float | None:
    """Median horizontal gap between adjacent words sharing the same line.

    Used as the yardstick for ``ALIGNED_RUN_GAP_MAX_WORD_SPACES``: "comparable
    to a word space" is meaningless without measuring what a word space on
    THIS page actually is. Returns ``None`` when there is not enough evidence
    (fewer than one measurable gap) -- callers must then skip aligned-run
    detection entirely rather than guess a default.
    """
    by_line: dict[tuple[int, int], list] = {}
    for w in words:
        key = (w[5], w[6])
        by_line.setdefault(key, []).append(w)

    gaps: list[float] = []
    for line_words in by_line.values():
        ordered = sorted(line_words, key=lambda w: w[0])
        for a, b in zip(ordered, ordered[1:]):
            gap = b[0] - a[2]
            if gap > 0:
                gaps.append(gap)

    if not gaps:
        return None
    gaps.sort()
    mid = len(gaps) // 2
    if len(gaps) % 2:
        return gaps[mid]
    return (gaps[mid - 1] + gaps[mid]) / 2.0


def _median_word_width(words: list) -> float | None:
    """Median glyph width (x1 - x0) of individual words on the page.

    A different yardstick from ``_median_word_space_width`` (the gap
    BETWEEN words) -- this measures the SIZE of a typical word, used by
    ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` to decide how close to a
    block's own widest line a line must land to count as "filling the
    measure" (see the GH-592 Astra residual finding in
    docs/log/2026-09-06_C1-aligned-runs.md). Returns ``None`` when there are
    no words to measure.
    """
    widths = [w[2] - w[0] for w in words if w[2] > w[0]]
    if not widths:
        return None
    widths.sort()
    mid = len(widths) // 2
    if len(widths) % 2:
        return widths[mid]
    return (widths[mid - 1] + widths[mid]) / 2.0


def _line_word_extents(words: list) -> dict[tuple[int, int], tuple[float, float]]:
    """Per-(block_no, line_no) trimmed (x0, x1) from WORD boxes, not line bbox.

    A dict-walk line's own bbox includes trailing-space glyphs baked into the
    span text (e.g. "Mr.  " with two trailing spaces renders a bbox wider than
    the visible "Mr."), which inflates the apparent right edge of a column
    label enough to make it overlap the next column's left edge. Word boxes
    strip that trailing whitespace, so the gap this module measures is the
    true visual gap between glyphs.
    """
    extents: dict[tuple[int, int], tuple[float, float]] = {}
    for w in words:
        x0, _y0, x1, _y1 = w[0], w[1], w[2], w[3]
        key = (w[5], w[6])
        if key in extents:
            prev_x0, prev_x1 = extents[key]
            extents[key] = (min(prev_x0, x0), max(prev_x1, x1))
        else:
            extents[key] = (x0, x1)
    return extents


#: Consecutive x0 values within this many points are treated as the same
#: column seed when clustering (see ``_cluster_two_bands``). Not a measured
#: threshold -- font/rendering jitter of a shared column start is well under
#: a point in the fixtures examined; this is a generous multiple of that.
_COLUMN_SEED_TOLERANCE = 3.0


def _cluster_two_bands(values: list[float]) -> tuple[float, float] | None:
    """Split ``values`` into two column bands, robust to a minority outlier.

    Splitting on the largest gap in sorted values (tried first, see
    docs/log/2026-09-06_C1-aligned-runs.md) breaks two ways here: a leading
    label glued onto one row widens that row's own edge into its own
    almost-cluster, and a long right-hand entry (a name plus a title) can
    open a wider gap than the true column boundary. Both failures are about
    outliers and variance, not the column boundary itself.

    Instead: group consecutive sorted values within ``_COLUMN_SEED_TOLERANCE``
    of each other, take the two LARGEST resulting groups as the two column
    seeds (their means), and classify every value -- including anything left
    over, i.e. the very outliers that broke the gap split -- by which seed
    it is numerically nearest to. A column's seed is defined by where most of
    its rows sit, so one odd row does not move it.
    """
    if len(values) < 2:
        return None
    ordered = sorted(values)
    groups: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] <= _COLUMN_SEED_TOLERANCE:
            groups[-1].append(v)
        else:
            groups.append([v])
    if len(groups) < 2:
        return None
    groups.sort(key=len, reverse=True)
    seed_a = sum(groups[0]) / len(groups[0])
    seed_b = sum(groups[1]) / len(groups[1])
    if seed_a == seed_b:
        return None
    return (seed_a, seed_b) if seed_a < seed_b else (seed_b, seed_a)


def _split_two_columns(items: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """Partition ``items`` into a left and a right column by nearest seed.

    The single definition of "which column is this line in", shared by
    ``_try_aligned_run`` (which applies the four guards to the partition) and
    by ``_run_column_lanes`` (which reports the accepted run's lanes back to
    the emission scope). Clusters on the trimmed LEFT edge (``x0``) only --
    see ``_try_aligned_run`` for why a column's start position is the stable
    quantity and its right edge is not. Returns ``None`` when the x-positions
    do not separate into two clusters at all.
    """
    seeds = _cluster_two_bands([it["x0"] for it in items])
    if seeds is None:
        return None
    seed_left, seed_right = seeds
    left = [it for it in items if abs(it["x0"] - seed_left) <= abs(it["x0"] - seed_right)]
    right = [it for it in items if abs(it["x0"] - seed_left) > abs(it["x0"] - seed_right)]
    return left, right


def _run_column_lanes(items: list[dict]) -> tuple[tuple[float, float], ...] | None:
    """The two x-start LANES an accepted run occupies, as ``(min, max)`` pairs.

    A lane is the observed spread of its own column's line START positions --
    nothing else. It is a measurement of the run, not a tolerance: the run's
    own rows define both ends, so a column whose rows all start at the same x
    yields a degenerate lane that admits only that exact x. That fails closed
    (a line that does not match stays in the caller's block order), which is
    the safe direction.

    Deliberately NOT the column's right edge: a lane bounded on the right by
    content length would exclude a genuine roster row that happens to be
    longer than every row the run accepted -- e.g. 1990-11-13's declined
    "Gillum, Deputy Assistant Secretary", which is wider than any line in the
    run below it. Start position is stable across rows; end position is not
    (the same reason ``_try_aligned_run`` clusters on ``x0``).
    """
    split = _split_two_columns(items)
    if split is None:
        return None
    left, right = split
    if not left or not right:
        return None
    return (
        (min(it["x0"] for it in left), max(it["x0"] for it in left)),
        (min(it["x0"] for it in right), max(it["x0"] for it in right)),
    )


def _starts_in_a_lane(x0: float, lanes: tuple[tuple[float, float], ...]) -> bool:
    """True when ``x0`` starts inside one of the run's own column lanes."""
    return any(low <= x0 <= high for low, high in lanes)


def _band_center(band: list[dict]) -> float:
    """The vertical center of a baseline band, averaged over its own lines."""
    return sum((it["y0"] + it["y1"]) / 2.0 for it in band) / len(band)


def _run_row_pitch(bands: list[list[dict]], start: int, end: int) -> float | None:
    """The largest vertical step between two CONSECUTIVE rows the run accepted.

    The run's own row spacing, measured from the run itself -- not a constant
    and not a tolerance. It is the yardstick for "the next band down is the
    next row of this list": a band further from the run's edge than the run's
    own widest row step is separated from it by something, most obviously the
    blank space that ends the list. ``None`` when the run is a single band and
    has no step to measure.
    """
    centers = [_band_center(band) for band in bands[start : end + 1]]
    if len(centers) < 2:
        return None
    return max(b - a for a, b in zip(centers, centers[1:]))


def _normalized_label(text: str) -> str:
    """A label's text with runs of whitespace collapsed, for role comparison."""
    return " ".join(text.split())


def _run_label_vocabulary(items: list[dict]) -> frozenset[str] | None:
    """The set of whole LABEL texts the accepted run actually observed.

    Derived from the run's own left column -- never a hardcoded list of
    honorifics. It is the evidence that a declined line plays the same ROLE
    as the run's labels, which geometry alone cannot establish: an
    independent two-column sentence pair can occupy the run's lanes with the
    run's spacing and still be unrelated prose (GH-592 Astra design note).
    """
    split = _split_two_columns(items)
    if split is None:
        return None
    left, _right = split
    if not left:
        return None
    return frozenset(_normalized_label(it["text"]) for it in left)


def _adoptable_pair(
    band: list[dict],
    lanes: tuple[tuple[float, float], ...],
    vocabulary: frozenset[str],
    word_space_width: float,
    gap_max_word_spaces: float,
) -> list[dict] | None:
    """The one label/value pair in ``band`` that belongs to a run, or None.

    Applied to the band IMMEDIATELY adjacent to a run boundary, and only
    there. Requires, in order:

    * exactly one candidate line starting in each of the run's two lanes --
      "unique pair"; two candidates in a lane is ambiguity, not evidence.
      Every other line in the band (1977-11-15's ``PRESENT:``) is left where
      block order puts it;
    * the pair is baseline-aligned (their vertical extents overlap) and
      separated by the same horizontal gap ``_try_aligned_run`` requires;
    * the label is narrower than its value by the same ``LABEL_COLUMN_WIDTH_SHARE``
      ratio the run's rows satisfy. Applied to this row's own two widths, so a
      value LONGER than any name the run accepted (1990-11-13's "Gillum,
      Deputy Assistant Secretary") is not evidence against the pairing;
    * the label's WHOLE text is one the run already observed.

    ``MEASURE_FILL_SHARE_MAX`` is deliberately not applied: it is a
    distribution statistic over a whole right block (what share of its lines
    run to the block's own maximum width), and a single line's fill share is
    always 1.0. Using it per row rejects every candidate on arithmetic rather
    than evidence.
    """
    lane_left, lane_right = lanes
    in_left = [it for it in band if lane_left[0] <= it["x0"] <= lane_left[1]]
    in_right = [it for it in band if lane_right[0] <= it["x0"] <= lane_right[1]]
    if len(in_left) != 1 or len(in_right) != 1:
        return None
    label, value = in_left[0], in_right[0]
    if label is value:
        return None
    if label["y1"] <= value["y0"] or value["y1"] <= label["y0"]:
        return None
    gap = value["x0"] - label["x1"]
    if gap <= 0 or gap > gap_max_word_spaces * word_space_width:
        return None
    label_width = label["x1"] - label["x0"]
    value_width = value["x1"] - value["x0"]
    if value_width <= 0 or label_width > LABEL_COLUMN_WIDTH_SHARE * value_width:
        return None
    if _normalized_label(label["text"]) not in vocabulary:
        return None
    return [label, value]


def _relocation_keeps_reading_order(
    anchor_position: int,
    run_first_position: int,
    unit_keys: set[tuple[int, int]],
    unit_y0: float,
    unit_y1: float,
    all_lines: list[dict],
    consumed_run: dict[tuple[int, int], int],
    run_span: dict[int, tuple[float, float]],
) -> bool:
    """True when the move preserves the measured order of the content it crosses.

    Block order itself DOES change -- that is the point of the move. What must
    survive is the relative order the page establishes between the unit and
    every line the move steps over.

    GH-709 round 6. Adopting a pair beside a boundary heading emits the
    heading, the pair and the run's own rows as one unit at the heading's key
    in block order. That move carries the run's rows across every line lying
    between the run's first line and the heading. Each such line changes sides:
    it prints before the whole unit, or after it.

    The move is sound exactly when each crossed line ends up on the side the
    PAGE already puts it -- wholly above the unit if it now prints first,
    wholly below if it now prints last. Astra's wide-heading page is the
    positive case: the two heading lines the run steps over are printed above
    the heading's last line, so the run landing beneath them is vertical order
    restored, not destroyed. A crossed line that belongs to another run is
    judged by that run's whole vertical extent, because the other run's group
    travels with it.

    The comparison is between measured y extents, with no tolerance: a line
    that overlaps the unit vertically has no unambiguous side and refuses.
    """
    low, high = sorted((anchor_position, run_first_position))
    unit_prints_after = anchor_position < run_first_position
    for it in all_lines[low : high + 1]:
        key = (it["bi"], it["li"])
        if key in unit_keys:
            continue
        other = consumed_run.get(key)
        top, bottom = run_span[other] if other is not None else (it["y0"], it["y1"])
        if unit_prints_after:
            if top < unit_y1:
                return False
        elif bottom > unit_y0:
            return False
    return True


def _beside_heading_lines(
    extras: list[dict],
    label: dict,
    bands: list[list[dict]],
    index: int,
) -> list[dict] | None:
    """``extras`` when every one is a heading printed BESIDE the pair.

    GH-709 (Astra design note). ``_adoptable_pair`` moves a declined label/value
    pair into a run's emitted group and leaves every other line of that band
    where block order puts it. When the other line is the section heading
    printed BESIDE the pair -- ``STAFF:`` in the same baseline band as the first
    staff row -- that separation prints the member above the heading that
    introduces it. The tokens all survive and the section affiliation does not,
    which is the loss GH-592 exists to prevent.

    WHAT MOVES is the round-5 ruling (Astra review of 2a868bc), and it inverts
    rounds 1-4. Those pulled the extra to the pair, forming one unit placed at
    the boundary band's position relative to the run. That is what made a
    heading's independence load-bearing: to move its last line safely you had
    to prove the lines above it were not part of it, and no test does. Three
    attempts failed on real PyMuPDF geometry -- shared block membership, a
    shared left edge, and a left-aligned stack crossing the label lane -- and
    each was defeated by an ordinary heading a page may legitimately contain.

    So the extra never moves. It stays exactly where the caller's block order
    puts it, and so does everything above it; the PAIR travels to the extra and
    is emitted immediately after it. A heading of any line count therefore
    stays intact and still precedes its member, and no claim about the lines
    above the extra is needed, because none of them is touched. This also
    removes the abstention Astra measured a real cost for: refusing every
    intersecting line above kept the synthetic heading whole but displaced
    ``Burns, Chairman`` eleven lines down the 1977-11-15 roster, away from his
    own label.

    Each extra must still qualify, and each on evidence:

    * it lies wholly LEFT of the label, so its reading position within the row
      is unambiguous and it overlaps neither the label nor the value;
    * it is baseline-aligned with the label (their vertical extents overlap),
      so it is printed on that row rather than merely near it;
    * nothing in the band immediately BELOW may be its own continuation. That
      side still matters under the round-5 rule: the pair is inserted directly
      after the extra, so a heading that carries on downward would have the
      label and value pushed between its own two lines.

    A continuation cannot avoid being printed over the same horizontal ground
    as the line it continues: however it is aligned inside its column -- flush,
    indented, centred, hanging -- its x-extent INTERSECTS. So the test is
    horizontal intersection with the band below, across every block, with no
    tolerance of its own.

    There is deliberately no test on the band ABOVE. Rounds 1-4 needed one and
    could not build one that survived review; round 5 does not need one, since
    the extra is not being moved away from whatever is above it.
    """
    for extra in extras:
        if extra["x1"] > label["x0"]:
            return None
        if extra["y1"] <= label["y0"] or label["y1"] <= extra["y0"]:
            return None
        below = index + 1
        if below < len(bands):
            for other in bands[below]:
                if other["x1"] > extra["x0"] and extra["x1"] > other["x0"]:
                    return None
    return extras


def _try_aligned_run(
    items: list[dict],
    word_space_width: float,
    gap_max_word_spaces: float,
    word_width: float,
) -> list[str] | None:
    """Test whether ``items`` (all lines in a candidate block range) form one
    aligned two-column run, returning the merged row texts if so, else None.

    Clusters lines by their trimmed LEFT edge (``x0``), not right edge: a
    column's start position is stable across its own rows regardless of how
    long each row's content is (a name plus a title vs. a bare name), where
    the row's right edge is not. See ``_cluster_two_bands`` for how a
    mixed-content leading row (this ticket's "PRESENT: Mr." row, whose own
    left edge is nowhere near its column's other rows) still ends up
    correctly classified.

    A narrow gap plus a perfect bijection is NOT sufficient evidence of a
    label/value pair (GH-592 Astra finding): two independent, unrelated
    prose sentences placed in adjacent narrow columns can satisfy both, and
    merging them silently swaps their second halves -- every word is
    preserved, the meaning is destroyed. See ``LABEL_COLUMN_WIDTH_SHARE``'s
    derivation for the additional width-ratio check this requires.

    A narrow-left/wide-right width asymmetry is not sufficient either (GH-592
    Astra RESIDUAL finding): a short label repeated down the left plus a
    ragged list of unrelated, unequal-length sentences on the right can pass
    both prior checks too. See ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` /
    ``MEASURE_FILL_SHARE_MAX`` for the wrapped-body-prose discriminator this
    requires, and the log for the specific contrived case this does not
    catch (documented as an accepted residual, not silently loosened).
    """
    if len(items) < _ALIGNED_RUN_MIN_ROWS * 2:
        return None

    split = _split_two_columns(items)
    if split is None:
        return None
    left, right = split
    if len(left) < _ALIGNED_RUN_MIN_ROWS or len(left) != len(right):
        return None

    # GH-592 Astra finding: a narrow gap plus a perfect bijection is not
    # enough evidence -- two independent, unrelated prose columns (each
    # close to full column width) can satisfy both, and merging them
    # destroys meaning even though every word is preserved. A genuine label
    # column is always much narrower than the value column it labels; two
    # prose columns are not. See LABEL_COLUMN_WIDTH_SHARE's derivation.
    left_width = statistics.median([it["x1"] - it["x0"] for it in left])
    right_width = statistics.median([it["x1"] - it["x0"] for it in right])
    if right_width <= 0 or left_width > LABEL_COLUMN_WIDTH_SHARE * right_width:
        return None

    # GH-592 Astra RESIDUAL finding: width asymmetry alone identifies "the
    # left block is narrow", not "the left block is a label column" -- a
    # majority of the right block's own lines running up against its own
    # widest line is the signature of a WRAPPED PARAGRAPH (the greedy
    # line-wrap fills every line but the last), not a list of independent
    # short values. See RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS /
    # MEASURE_FILL_SHARE_MAX's derivation.
    if word_width > 0:
        right_widths = [it["x1"] - it["x0"] for it in right]
        max_right_width = max(right_widths)
        tol = RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS * word_width
        fill_share = sum(1 for w in right_widths if (max_right_width - w) <= tol) / len(
            right_widths
        )
        if fill_share > MEASURE_FILL_SHARE_MAX:
            return None

    left.sort(key=lambda it: it["y0"])
    right.sort(key=lambda it: it["y0"])

    merged: list[str] = []
    for l, r in zip(left, right):
        # Same row: the two lines' vertical extents must actually overlap, not
        # merely land at the same sorted rank.
        if l["y1"] <= r["y0"] or r["y1"] <= l["y0"]:
            return None
        # Left must genuinely sit to the left of right (x-disjoint), by a gap
        # comparable to -- not many times -- a word space. A justified
        # multi-column prose gutter fails this by an order of magnitude.
        gap = r["x0"] - l["x1"]
        if gap <= 0 or gap > gap_max_word_spaces * word_space_width:
            return None
        merged.append(f"{l['text'].rstrip()} {r['text'].rstrip()}".rstrip())

    return merged


def _find_aligned_runs(
    bands: list[list[dict]],
    word_space_width: float,
    word_width: float,
) -> list[tuple[int, int, list[str]]]:
    """Find maximal contiguous band ranges that are aligned two-column runs.

    ``bands[i]`` is the list of line records (``{"text", "y0", "y1", "x0",
    "x1"}``, already restricted to lines with at least one word) for the
    i-th baseline band (see ``_line_baseline_bands``), in baseline (y) order.

    GH-592 round 2: this walks by BASELINE BAND, not by PyMuPDF text block
    (round 1 / C1) -- a band is one visual row's worth of lines regardless of
    which block(s) they came from, so the accumulated left/right line counts
    can reach a bijection within a few bands even when the underlying blocks
    split a two-column list unevenly. The growth/fail-streak search itself,
    and the four guards ``_try_aligned_run`` applies, are unchanged from
    round 1.

    Returns ``(start, end, merged_row_texts)`` triples, ``end`` inclusive,
    positions into ``bands``; ranges never overlap.
    """
    n = len(bands)
    runs: list[tuple[int, int, list[str]]] = []
    pos = 0
    while pos < n:
        items = list(bands[pos])
        best: tuple[int, list[str]] | None = None
        fail_streak = 0
        end = pos
        while end + 1 < n and fail_streak < _ALIGNED_RUN_FAIL_STREAK_LIMIT:
            end += 1
            items = items + bands[end]
            candidate = _try_aligned_run(
                items, word_space_width, ALIGNED_RUN_GAP_MAX_WORD_SPACES, word_width
            )
            if candidate is not None:
                best = (end, candidate)
                fail_streak = 0
            else:
                fail_streak += 1
        if best is not None:
            end_pos, merged_lines = best
            runs.append((pos, end_pos, merged_lines))
            pos = end_pos + 1
        else:
            pos += 1
    return runs


#: Fraction of the page's own median line HEIGHT used as the tolerance for
#: "these two lines are the same visual row" in ``_line_baseline_bands``.
#: Measured on the 1968-10-29 Fed fixture (see
#: docs/log/2026-09-10_592-line-level-bijection.md): a genuine same-row pair
#: (a "Mr." line and its name line) has y-center deltas of 0.1-0.9pt against
#: a median line height of ~13.4pt, while the step to the NEXT row's center
#: is ~11.2-13pt -- same-row deltas are under 7% of a line height, the
#: next-row step is over 80%. Naively grouping by y-EXTENT overlap (tried
#: first) chains transitively across the whole 11-row list into one band,
#: because this typewriter text's line height (~13.5pt) exceeds its own row
#: spacing (~11.5pt) -- every line's box already overlaps its neighbour's.
#: Comparing y-CENTER deltas against half a line height sits with wide
#: margin below the next-row step and well above the same-row jitter.
_ROW_BAND_CENTER_TOLERANCE_FRACTION = 0.5


def _median_line_height(flat_lines: list[dict]) -> float | None:
    """Median line-box height (``y1 - y0``) across ``flat_lines``.

    The yardstick ``_line_baseline_bands`` scales its row-center tolerance
    by -- see ``_ROW_BAND_CENTER_TOLERANCE_FRACTION`` for why an
    extent-overlap test does not work for this. Returns ``None`` when there
    are no measurable lines.
    """
    heights = [it["y1"] - it["y0"] for it in flat_lines if it["y1"] > it["y0"]]
    if not heights:
        return None
    heights.sort()
    mid = len(heights) // 2
    if len(heights) % 2:
        return heights[mid]
    return (heights[mid - 1] + heights[mid]) / 2.0


def _line_baseline_bands(flat_lines: list[dict]) -> list[list[dict]]:
    """Group lines into bands by proximity of their vertical CENTER, not block.

    GH-592 round 2 (see docs/log/2026-09-07_D3-fed-table-lane-remeasure.md's
    "#592" section): the source PDF can split a visual two-column list's
    honorific and name columns across an UNEQUAL number of PyMuPDF text
    blocks (e.g. the 1968-10-29 Fed minutes' "Mr." column is 3 blocks
    totalling 11 lines while its name column is 3 *different* blocks
    totalling 12 lines) -- a block-granularity walk (round 1, C1/#631) grows
    the candidate item set one whole block at a time and never lands on a
    block-range boundary where the accumulated left/right line counts are
    equal, so the bijection precondition in ``_try_aligned_run`` never holds
    within the fail-streak budget.

    Grouping by actual vertical position instead of block membership makes a
    baseline row the unit of growth: each band here corresponds to one
    visual row, independent of which block(s) contributed its lines. Uses
    the CENTER of each line's y-extent, clustered against the previous
    line's center within ``_ROW_BAND_CENTER_TOLERANCE_FRACTION`` of the
    page's median line height -- not extent overlap (see that constant's
    derivation for why overlap chains the whole list into one band on this
    typewriter-spaced text).
    """
    if not flat_lines:
        return []
    line_height = _median_line_height(flat_lines) or 0.0
    tolerance = line_height * _ROW_BAND_CENTER_TOLERANCE_FRACTION

    ordered = sorted(flat_lines, key=lambda it: (it["y0"] + it["y1"]) / 2.0)
    bands: list[list[dict]] = [[ordered[0]]]
    last_center = (ordered[0]["y0"] + ordered[0]["y1"]) / 2.0
    for item in ordered[1:]:
        center = (item["y0"] + item["y1"]) / 2.0
        if center - last_center <= tolerance:
            bands[-1].append(item)
        else:
            bands.append([item])
        last_center = center
    return bands


def _assemble_prose_with_aligned_runs(
    page: fitz.Page, *, line_repairs: dict[tuple[int, int], tuple[str, str]] | None = None
) -> str | None:
    """Reconstruct the no-table-regions prose text, merging aligned runs.

    Returns ``None`` when no aligned run is found (or there isn't enough
    evidence to look for one) -- the caller must then fall back to the
    existing ``page.get_text("text")`` path UNCHANGED, so every page without
    this specific defect is byte-for-byte identical to before this ticket.

    GH-592 round 2: the search runs over LINE-granularity baseline bands
    (``_line_baseline_bands``), not whole PyMuPDF blocks -- see that
    function's docstring for why block granularity leaves some real
    attendee-roster pages undetected. ``_try_aligned_run`` /
    ``_find_aligned_runs`` (the four geometric guards: bijection, gap,
    left/right width ratio, right-block fill share) are unchanged; only the
    unit the search walks by changed.
    """
    try:
        words = page.get_text("words") or []
    except Exception:
        return None
    word_space_width = _median_word_space_width(words)
    if not word_space_width:
        return None
    word_width = _median_word_width(words) or 0.0

    try:
        page_dict = page.get_text("dict")
    except Exception:
        return None

    extents = _line_word_extents(words)
    blocks = [b for b in page_dict.get("blocks", []) if b.get("type", 0) == 0]

    # ``all_lines``: EVERY line of every block, keyed by (bi, li), positioned
    # by its own bbox -- this is the page's complete content and is what gets
    # emitted. ``flat_lines``: the subset with measurable WORD extents (a
    # blank/whitespace-only line has no words) -- this is the narrower set
    # ``_line_baseline_bands`` / ``_find_aligned_runs`` search for column
    # pairs over. Keeping these separate means a line the run-search can't
    # even see (no word extents) still can't be silently dropped from output.
    all_lines: list[dict] = []
    flat_lines: list[dict] = []
    for bi, block in enumerate(blocks):
        lines = block.get("lines", []) or []
        for li, line in enumerate(lines):
            text = "".join(s.get("text", "") for s in line.get("spans", []) or [])
            repair = (line_repairs or {}).get((bi, li))
            if repair and text == repair[0]:
                text = repair[1]
            bbox = line.get("bbox")
            if not bbox:
                continue
            all_lines.append(
                {
                    "bi": bi,
                    "li": li,
                    "y0": bbox[1],
                    "y1": bbox[3],
                    "x0": bbox[0],
                    "text": text,
                }
            )
            ext = extents.get((bi, li))
            if ext is None:
                continue
            flat_lines.append(
                {
                    "bi": bi,
                    "li": li,
                    "y0": bbox[1],
                    "y1": bbox[3],
                    "x0": ext[0],
                    "x1": ext[1],
                    "text": text,
                }
            )

    flat_lines.sort(key=lambda it: it["y0"])
    bands = _line_baseline_bands(flat_lines)

    runs = _find_aligned_runs(bands, word_space_width, word_width)
    if not runs:
        return None

    # GH-592 round 4 REVIEW FIX: a declined line is repositioned only on
    # GEOMETRIC evidence that it belongs with the repaired rows. Everything
    # else -- in every block, including the blocks a run draws from -- keeps
    # the caller's original block order, byte for byte.
    #
    # Round 2 emitted the whole page by visual row. Round 3 narrowed that to
    # every unconsumed line of every block a run contributes to. Both were
    # too much authority. Block membership is a segmentation accident, not
    # evidence of reading order: resegment the very same lines, words and
    # bboxes so that an unrelated left prose column shares the label block and
    # an unrelated right prose column shares the name block, and round 3's
    # scope interleaves those two independent paragraphs line by line even
    # though the four guards in ``_try_aligned_run`` correctly refuse to merge
    # them (Astra re-review of PR #704). Tokens survive; reading order does
    # not -- the loss GH-592 exists to prevent.
    #
    # GH-592 round 6 (Astra design note): geometry alone is NOT sufficient
    # evidence to reposition a declined line, and neither is an outward walk.
    # Lane membership plus band reachability sustains itself down a page of
    # ordinary prose whose margins happen to match the roster's; re-checking
    # the run's own guards on the growing set repairs that case but rejects a
    # genuine roster row on a whole-block statistic (fill share) that has no
    # meaning for one row. Adoption is therefore BOUNDED and ROLE-CHECKED:
    #
    #   * only the band IMMEDIATELY adjacent to a run boundary is considered,
    #     on each side, once. There is no recursive growth, so nothing can
    #     travel down a page one band at a time;
    #   * that band must be no further from the boundary row than the run's
    #     own widest inter-row step (``_run_row_pitch``) -- its own
    #     measurement, not a tolerance;
    #   * it must hold exactly ONE candidate in each of the run's two lanes,
    #     baseline-aligned to each other and satisfying the same horizontal-gap
    #     and narrow-label checks the run's own rows satisfy. The pair moves
    #     together; every other line in that band stays where block order puts
    #     it (``_adoptable_pair``);
    #   * the candidate LABEL's whole text must be one the accepted run has
    #     already observed in its own label column (``_run_label_vocabulary``,
    #     derived from the run -- honorifics are never hardcoded). This is the
    #     role evidence geometry cannot supply: two independent sentences in
    #     adjacent narrow columns can match the lanes, the pitch and the gap,
    #     and still be unrelated prose.
    #
    # Every check fails closed: a line that does not qualify is emitted exactly
    # where the caller's block order puts it.
    #
    # This is what keeps 1977-11-15 p1 correct. The declined 3-column
    # "PRESENT:" / "Mr." / "Burns, Chairman" header row is the band immediately
    # above the run: "Mr." (x0 214.0) is the sole candidate in the label lane
    # and its text is a label the run observed, "Burns, Chairman" (x0 243.0) is
    # the sole candidate in the value lane, so the pair travels with the run,
    # while "PRESENT:" (x0 142.0) starts in neither lane and stays put --
    # exactly where it belongs, immediately before them.
    #
    # It also bounds the loss. A sub-list of SEVERAL consecutive declined rows
    # (1990-11-13 p1's "Alternate Members" Kohn/Bernard/Gillum) is not
    # recovered by immediate-only adoption: only the row adjacent to the run
    # qualifies, and the rest keep block order. That is a tracked residual, not
    # a reason to reopen the walk.
    consumed: set[tuple[int, int]] = set()
    # GH-709 round 6. Relocating a pair moves its run's whole emitted group to
    # the boundary heading's position in block order, so the walk has to be
    # able to say what that move would step over. ``consumed_run`` names the
    # run a line belongs to, ``run_span`` its vertical extent (a crossed line
    # that belongs to another run drags that whole run with it), and
    # ``block_position`` gives every line its index in the caller's order.
    consumed_run: dict[tuple[int, int], int] = {}
    run_span: dict[int, tuple[float, float]] = {}
    for run_id, (start, end, _merged) in enumerate(runs):
        for band in bands[start : end + 1]:
            for it in band:
                consumed.add((it["bi"], it["li"]))
                consumed_run[(it["bi"], it["li"])] = run_id
        run_lines = [it for band in bands[start : end + 1] for it in band]
        run_span[run_id] = (
            min(it["y0"] for it in run_lines),
            max(it["y1"] for it in run_lines),
        )
    block_position = {(it["bi"], it["li"]): n for n, it in enumerate(all_lines)}

    # ``claimed`` also stops two runs from both adopting the same declined
    # line: the first run whose walk reaches it takes it, and the other run's
    # walk then finds nothing left in that band and stops there.
    claimed: dict[tuple[int, int], int] = {}
    # GH-709 round 6. The boundary heading, the pair adopted beside it and the
    # run's own rows are ONE unit and are emitted contiguously, in vertical
    # order, at the heading's own place in block order. ``run_anchor`` records
    # that placement per run -- the heading line's key, the pair's text, and
    # which side of the run the boundary band sits on -- and ``relocated``
    # holds the pair lines, which must not also print where block order puts
    # them.
    #
    # Round 5 emitted the pair at the heading and left the run's group at its
    # own block position. Astra measured the cost on a page whose roster
    # objects precede the heading objects: the run printed first and the
    # adopted first member travelled alone to the heading, landing after every
    # later member -- roster rows reversed, which is the loss GH-592 exists to
    # prevent. Nothing may be emitted at two independent anchors.
    run_anchor: dict[int, tuple[tuple[int, int], list[str], int]] = {}
    relocated: set[tuple[int, int]] = set()
    group_members: dict[int, list[dict]] = {}
    run_payload: dict[int, list[str]] = {}
    for run_id, (start, end, merged) in enumerate(runs):
        run_payload[run_id] = merged
        anchor = min(bands[start], key=lambda it: it["x0"])
        members: list[dict] = [
            {
                "y0": anchor["y0"],
                "y1": anchor["y1"],
                "x0": anchor["x0"],
                "run_id": run_id,
            }
        ]
        run_items = [it for band in bands[start : end + 1] for it in band]
        lanes = _run_column_lanes(run_items)
        pitch = _run_row_pitch(bands, start, end)
        vocabulary = _run_label_vocabulary(run_items)
        if lanes is not None and pitch is not None and vocabulary:
            for first, step, edge in ((start - 1, -1, start), (end + 1, 1, end)):
                index = first
                boundary_center = _band_center(bands[edge])
                while 0 <= index < len(bands):
                    center = _band_center(bands[index])
                    if abs(center - boundary_center) > pitch:
                        break
                    candidates = [
                        it
                        for it in bands[index]
                        if (it["bi"], it["li"]) not in consumed
                        and (it["bi"], it["li"]) not in claimed
                    ]
                    pair = _adoptable_pair(
                        candidates,
                        lanes,
                        vocabulary,
                        word_space_width,
                        ALIGNED_RUN_GAP_MAX_WORD_SPACES,
                    )
                    if pair is None:
                        break
                    # GH-706 Astra P1: a band that also carries content in
                    # NEITHER lane is carrying something the pair is
                    # subordinate to -- a printed section heading ("STAFF:"),
                    # a marker, a note. Adopting a pair out of such a band
                    # moves it into the run's emitted group while the heading
                    # stays behind in block order, so the member ends up ABOVE
                    # the heading that introduces it. Every token survives and
                    # the section affiliation is destroyed, which is the class
                    # of loss GH-592 exists to prevent.
                    #
                    # The walk therefore does not CONTINUE past such a band,
                    # and may not adopt one as a continuation at all: a pair
                    # earns a place in the run only when it is alone in its
                    # band. The one exception is the band immediately at the
                    # boundary, whose behaviour is GH-704's.
                    #
                    # GH-709 (Astra design note) settles what happens in that
                    # exception. Leaving the extra line behind is what printed
                    # a staff member above its own "STAFF:" heading. When every
                    # extra line in the boundary band is a standalone heading
                    # printed BESIDE the pair, the band is adopted as ONE
                    # emission unit -- heading, label, value, left to right --
                    # placed where the band sits relative to the run. When any
                    # extra line fails that test the adoption ABSTAINS: the
                    # pair keeps block order rather than being separated from
                    # content whose relationship to it could not be
                    # established. Either way a heading-bearing band ENDS the
                    # walk; it never authorises crossing a section boundary.
                    pair_keys = {(it["bi"], it["li"]) for it in pair}
                    extras = [it for it in candidates if (it["bi"], it["li"]) not in pair_keys]
                    if extras and index != first:
                        break
                    beside = None
                    if extras:
                        # GH-709 round 5, measured correction. Relocating the
                        # pair to the extra reorders it against the lines
                        # between them, and that is damage as soon as the
                        # boundary band is one of a SERIES of such bands
                        # rather than the only one. The marker fixture is
                        # exactly that: two declined rows carrying markers "1"
                        # and "2" in one left-margin column, of which the walk
                        # only ever adopts the boundary one. Relocating its
                        # pair printed Gillum's row ahead of Bernard's -- two
                        # roster rows reversed, the loss GH-592 exists to
                        # prevent.
                        #
                        # So the band on the FAR side of the boundary, away
                        # from the run, must not be another band of the same
                        # shape. It is one when BOTH hold: a candidate in the
                        # run's own LABEL lane, so it is a row of this kind
                        # that is staying put; and a line outside both lanes
                        # that horizontally intersects one of our extras, so
                        # its marker is in the same column as ours. Both are
                        # read off the run's own lanes and the lines' own
                        # extents, with no tolerance.
                        #
                        # Each half is needed. The #706 staff fixture has a
                        # plain Gillum row on the far side -- a label in the
                        # lane, no marker -- and must still adopt. 1977-11-15
                        # has "1977, at 9:30 a.m." there, out of the label
                        # lane at x0 108.0 against 214.0, and must still
                        # adopt. This refuses only where both appear at once.
                        #
                        # Refusing is the safe direction, so this needs no
                        # proof that the far band IS a series member, only
                        # that it looks like one.
                        outward = index + step
                        if 0 <= outward < len(bands):
                            neighbours = bands[outward]
                            in_label_lane = any(
                                lanes[0][0] <= it["x0"] <= lanes[0][1] for it in neighbours
                            )
                            same_column_marker = any(
                                not (lanes[0][0] <= it["x0"] <= lanes[0][1])
                                and not (lanes[1][0] <= it["x0"] <= lanes[1][1])
                                and it["x1"] > extra["x0"]
                                and extra["x1"] > it["x0"]
                                for it in neighbours
                                for extra in extras
                            )
                            if in_label_lane and same_column_marker:
                                break
                        beside = _beside_heading_lines(extras, pair[0], bands, index)
                        if beside is None:
                            break
                        # One run, one anchor. Both boundaries of the same run
                        # can carry a heading; honouring the second would ask
                        # the run's rows to be emitted in two places at once.
                        if run_id in run_anchor:
                            break
                        # GH-709 round 6: the unit is emitted at the LAST
                        # extra's own place in block order, which moves the
                        # run's rows there too. Whatever that move steps over
                        # must end up on the side of the unit its position on
                        # the PAGE puts it -- above the unit if it now prints
                        # before, below if it now prints after. A crossed line
                        # belonging to another run drags that whole run with
                        # it, so its run's extent is what is measured. When the
                        # move cannot satisfy that, the adoption abstains
                        # entirely rather than emit the pair or the rows at a
                        # second anchor.
                        heading_anchor = max(beside, key=lambda it: (it["bi"], it["li"]))
                        unit_lines = [
                            *(it for band in bands[start : end + 1] for it in band),
                            *candidates,
                        ]
                        run_first = min(
                            block_position[(it["bi"], it["li"])]
                            for band in bands[start : end + 1]
                            for it in band
                        )
                        if not _relocation_keeps_reading_order(
                            block_position[(heading_anchor["bi"], heading_anchor["li"])],
                            run_first,
                            {(it["bi"], it["li"]) for it in unit_lines},
                            min(it["y0"] for it in unit_lines),
                            max(it["y1"] for it in unit_lines),
                            all_lines,
                            consumed_run,
                            run_span,
                        ):
                            break
                    for it in pair:
                        claimed[(it["bi"], it["li"])] = run_id
                    if beside is None:
                        for it in pair:
                            members.append(
                                {
                                    "y0": it["y0"],
                                    "y1": it["y1"],
                                    "x0": it["x0"],
                                    "text": it["text"],
                                }
                            )
                    else:
                        # The extra never moves relative to its own block, so a
                        # multi-line heading stays whole: the lines above the
                        # extra are its block's, above it, and are never
                        # touched. The pair and the run's rows come to IT.
                        run_anchor[run_id] = (
                            (heading_anchor["bi"], heading_anchor["li"]),
                            [it["text"] for it in sorted(pair, key=lambda it: it["x0"])],
                            step,
                        )
                        for it in pair:
                            relocated.add((it["bi"], it["li"]))
                    # The adopted band becomes the new boundary, so the next
                    # step is measured from IT -- but the evidence each band
                    # must produce is unchanged and is still measured against
                    # the ORIGINAL run: its lanes, its row pitch, its label
                    # vocabulary. Nothing accumulates; a band that cannot
                    # stand on its own stops the walk.
                    if extras:
                        break
                    boundary_center = center
                    index += step
        group_members[run_id] = members

    # Within a group, order by true visual row and then by x. A plain
    # (y0, x0) sort is NOT sufficient: three lines of one visual row can
    # differ in y0 by a fraction of a point (measured on 1977-11-15's own
    # PRESENT row: 267.2 / 267.3 / 267.4), enough for a numeric sort to
    # scramble a label past its value. Re-clustering through
    # ``_line_baseline_bands`` groups a row regardless of that jitter.
    group_text: dict[int, list[str]] = {}
    for run_id, members in group_members.items():
        rendered: list[str] = []
        for row in _line_baseline_bands(members):
            for item in sorted(row, key=lambda it: it["x0"]):
                if "run_id" in item:
                    rendered.extend(run_payload[item["run_id"]])
                else:
                    rendered.append(item["text"])
        group_text[run_id] = rendered

    line_group: dict[tuple[int, int], int] = {
        key: run_id for key, run_id in claimed.items() if key not in relocated
    }
    for run_id, (start, end, _merged) in enumerate(runs):
        for band in bands[start : end + 1]:
            for it in band:
                line_group[(it["bi"], it["li"])] = run_id

    # An anchored run is emitted ONCE, at its boundary heading's key, as one
    # contiguous unit in vertical order: heading, pair, rows when the boundary
    # band is above the run; rows, heading, pair when it is below. Within the
    # band the heading is always left of the label, so heading-then-pair is the
    # band's own reading order either way.
    anchored_at: dict[tuple[int, int], tuple[int, list[str], int]] = {
        key: (run_id, pair_text, side) for run_id, (key, pair_text, side) in run_anchor.items()
    }

    out_lines: list[str] = []
    emitted: set[int] = set()
    for it in all_lines:
        key = (it["bi"], it["li"])
        if key in relocated:
            continue
        unit = anchored_at.get(key)
        if unit is not None:
            unit_run, pair_text, side = unit
            emitted.add(unit_run)
            if side > 0:
                out_lines.extend(group_text[unit_run])
            out_lines.append(it["text"])
            out_lines.extend(pair_text)
            if side < 0:
                out_lines.extend(group_text[unit_run])
            continue
        run_id = line_group.get(key)
        if run_id is None:
            out_lines.append(it["text"])
            continue
        if run_id in run_anchor or run_id in emitted:
            continue
        emitted.add(run_id)
        out_lines.extend(group_text[run_id])
    return "\n".join(out_lines).strip()


def _region_token_index(regions) -> Counter:
    """Multiset of word tokens across every region's markdown replacement."""
    idx: Counter = Counter()
    for _rect, md in regions:
        idx.update(_WORD_TOKEN_RE.findall(md or ""))
    return idx


def _line_is_in_region_text(line: dict, region_tokens: Counter) -> bool:
    """True when a region's markdown already contains this line's words.

    The test for "already represented", replacing the geometric one. A line whose
    every token appears in the replacement text is safe to drop; a line carrying
    even one token the replacement lacks is content that would be lost, and is
    kept — duplicated at worst.

    A line with no word tokens (pure punctuation, a rule) is droppable: it
    carries nothing to lose.

    #716/#718/#718b: this line is a raw PyMuPDF dict-walk reading, compared
    UNNORMALISED against ``region_tokens``. Round 2 tried stripping a
    leading entity run from the line before tokenising to reconcile it with
    the region's now-canonical replacement; Astra's 718b reproducer showed
    that this also strips an UNRELATED entity-prefixed note's prefix,
    making its remaining words newly pass this bag-of-words test and
    deleting a paragraph the region never represented. The fix is upstream:
    ``region_tokens`` is now built from each region's RAW (pre-#716,
    pre-canonicalisation) reading -- see ``raw_table_regions`` in
    ``extract_structured`` -- so a transformed label's raw line still
    matches its region's raw tokens exactly as it did before the #716
    boundary existed, with no normalisation needed here at all.
    """
    text = "".join(s.get("text", "") for s in line.get("spans", []) or [])
    tokens = _WORD_TOKEN_RE.findall(text)
    if not tokens:
        return True
    return all(region_tokens.get(t, 0) > 0 for t in tokens)


def _rect_coverage(inner, outer) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer`` (0.0-1.0)."""
    area = inner.get_area()
    if area <= 0:
        return 0.0
    overlap = inner & outer
    if not overlap.is_valid or overlap.is_empty:
        return 0.0
    return overlap.get_area() / area


def _regions_are_band_siblings(rects: list) -> bool:
    """True when every pair of ``rects`` sits side by side: disjoint in x,
    overlapping in y.

    GH-779: ``reconstruct_table_regions`` (GH-152) splits one wide table into
    a left-band and a right-band region at a single x gutter when it detects
    two side-by-side tables. Both bands cover the SAME row range (they came
    from the same words, partitioned only by x), so this geometric signature
    -- x-disjoint, y-overlapping -- is exactly what a band split produces and
    nothing else on an ordinary page reliably does. It is the only provenance
    available at this call site: ``reconstruct_table_regions`` returns a flat
    ``list[(rect, markdown)]`` with no tag saying which regions came from the
    same split (confirmed by reading it — GH-152 concatenates
    ``left_out + right_out`` with no marker), and this file must not import
    band bookkeeping from that module to reconstruct it (out of scope, and it
    would re-open GH-152's own split logic).
    """
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            x_disjoint = a.x1 <= b.x0 or b.x1 <= a.x0
            y_overlap = a.y0 < b.y1 and b.y0 < a.y1
            if not (x_disjoint and y_overlap):
                return False
    return True


def _union_coverage(inner, outers: list) -> float:
    """Fraction of ``inner``'s area covered by the UNION of ``outers`` (0.0-1.0).

    Unlike ``_rect_coverage``, this accounts for overlap between the outer
    rects themselves, so two overlapping regions are not double-counted.
    Computed by clipping each outer rect to ``inner`` and rasterising the
    clipped pieces onto a grid built from their own x/y boundaries (exact for
    axis-aligned rectangles, and cheap for the handful of regions a page
    ever produces).
    """
    area = inner.get_area()
    if area <= 0:
        return 0.0
    clipped = []
    for outer in outers:
        overlap = inner & outer
        if overlap.is_valid and not overlap.is_empty:
            clipped.append(overlap)
    if not clipped:
        return 0.0
    if len(clipped) == 1:
        return clipped[0].get_area() / area
    xs = sorted({r.x0 for r in clipped} | {r.x1 for r in clipped})
    ys = sorted({r.y0 for r in clipped} | {r.y1 for r in clipped})
    covered = 0.0
    for xi in range(len(xs) - 1):
        x0, x1 = xs[xi], xs[xi + 1]
        cx = (x0 + x1) / 2.0
        for yi in range(len(ys) - 1):
            y0, y1 = ys[yi], ys[yi + 1]
            cy = (y0 + y1) / 2.0
            if any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in clipped):
                covered += (x1 - x0) * (y1 - y0)
    return covered / area


#: Fraction of a span that must lie inside a link rectangle before the span is
#: treated as carrying that link. Same midpoint reasoning as
#: ``_REGION_COVERAGE_DROP`` above: most of the span is inside the rectangle, so
#: the link genuinely covers it. A link rect is drawn around its anchor text by
#: the producing application, so partial overlap is the ordinary case at the
#: edges of a wrapped line, not evidence of a different link.
_LINK_COVERAGE_MIN = 0.5


def _uri_links(page) -> list[tuple[object, str, str, tuple[int, ...]]]:
    """External URI links on a page, as ``(rect, uri, anchor_text)``.

    GH-127: ``page.get_links()`` was never called, so every hyperlink in the text
    layer was dropped — 1,103 of them across half the sampled corpus. For a
    citation corpus a DOI present in the source and absent from the output is
    outright content loss, not formatting loss.

    ``anchor_text`` is resolved from the page's WORDS, not its spans. PyMuPDF
    routinely returns a whole uniform-font line as a single span, so a link drawn
    around a phrase inside that line ("Smith 2020" in "See Smith 2020 for
    details.") covers only a fraction of the span and matches nothing at span
    granularity. Words carry their own boxes, so the anchor is recoverable
    exactly; wrapping then happens by substring, which leaves every original
    character untouched and inserts only the markdown brackets.

    Internal links (``LINK_GOTO`` page jumps, named destinations) are excluded:
    they address a position in the PDF, not a resource, and have no meaning once
    the page is markdown. Guarded like every other page access in this module —
    a damaged link table must degrade to "no links", never raise out of
    extraction (#145's absence-of-evidence precedent).
    """
    try:
        raw = page.get_links() or []
    except Exception:
        return []
    if not raw:
        return []
    try:
        words = page.get_text("words") or []
    except Exception:
        words = []

    out: list[tuple[object, str, str, tuple[int, ...]]] = []
    for link in raw:
        # One damaged entry must not cost the page every other link. The whole
        # per-link body is inside the boundary -- URI, rectangle AND word coverage
        # -- because a malformed word tuple raised from the coverage scan, outside
        # the narrower guard this replaces (GH-127 review). Extraction degrades to
        # fewer links, never to an exception.
        try:
            uri = (link.get("uri") or "").strip()
            if not uri:
                continue
            rect = fitz.Rect(link["from"])
            if rect.is_empty or not rect.is_valid:
                continue
            covered = [
                (i, w[4])
                for i, w in enumerate(words)
                if _rect_coverage(fitz.Rect(w[0], w[1], w[2], w[3]), rect) >= _LINK_COVERAGE_MIN
            ]
        except Exception:
            continue
        anchor = " ".join(t for _i, t in covered).strip()
        idxs = [i for i, _t in covered]
        out.append((rect, uri, anchor, tuple(idxs)))
    return out


def _word_char_spans(text: str, words: list) -> dict[int, tuple[int, int]]:
    """Map each word index to its ``(start, end)`` offsets in the flat page text.

    GH-127 review. Anchors used to be located with ``text.find(anchor)``, which
    binds by CONTENT: a paper citing "Smith 2020" in the body and again in the
    bibliography -- where the DOI actually lives -- had the URI attached to the
    in-text mention instead. A wrong URI on the wrong citation is worse than a
    dropped link, and this is a citation corpus.

    Words come back from ``get_text("words")`` in reading order, which is the order
    ``get_text("text")`` lays them out, so a single left-to-right cursor pass
    recovers each occurrence's own offsets. A word that cannot be located from the
    cursor onward (hyphenation, a ligature the two extractors spell differently) is
    skipped rather than guessed at, and its link simply resolves no span.
    """
    spans: dict[int, tuple[int, int]] = {}
    cursor = 0
    for i, w in enumerate(words):
        token = w[4]
        if not token:
            continue
        idx = text.find(token, cursor)
        if idx < 0:
            continue
        spans[i] = (idx, idx + len(token))
        cursor = idx + len(token)
    return spans


def _apply_links_to_flat_text(text: str, links: list, words: list | None = None) -> str:
    """Wrap resolved link anchors inside an already-flattened page string.

    GH-127: ``extract_structured`` short-circuits a page with no tables to raw
    ``get_text("text")`` and never walks the span dict -- which is EVERY prose
    page, i.e. the majority of the corpus. Routing those pages through the dict
    walk instead would change their text for reasons unrelated to links (line
    stripping, furniture relegation) and churn every golden fragment, so links
    are applied to the flat string instead.

    Anchors are located by WORD POSITION, not by ``text.find(anchor)``. Content
    matching bound every link to the first textual occurrence, so a "Smith 2020"
    appearing in both the body and the bibliography put the bibliography's DOI on
    the in-text mention (GH-127 review). It also produced malformed nested output
    when one anchor was a substring of another already-wrapped one:
    ``[Smith [2020](b) for details](a)``.

    Replacements are applied right-to-left so earlier offsets stay valid, and any
    link whose span overlaps one already applied is skipped rather than nested.
    Every original character survives; only the brackets are inserted.
    """
    if not links or not text:
        return text

    char_spans = _word_char_spans(text, words or [])

    resolved: list[tuple[int, int, str, str]] = []
    for link in links:
        uri = link[1]
        anchor = link[2]
        idxs = link[3] if len(link) > 3 else ()
        if not anchor or anchor == uri:
            continue
        # GH-341, hole 3: EVERY covered word must resolve, not merely some. With
        # a partial resolve, min/max over the survivors spans whatever happens to
        # be between them -- a partial anchor, or a wrong range that swallows
        # neighbouring text. A link is a claim about a specific phrase; a
        # half-resolved one is not that claim.
        if not idxs or not all(i in char_spans for i in idxs):
            # GH-341, hole 2: no `text.find` fallback. It stamped the FIRST
            # textual occurrence, so a link attached to the bibliography entry
            # wrapped the in-text mention instead. A wrong URI on the wrong cite
            # is worse than a dropped link -- skip it.
            continue
        bounds = [char_spans[i] for i in idxs]
        start_c = min(b[0] for b in bounds)
        end_c = max(b[1] for b in bounds)
        resolved.append((start_c, end_c, uri, text[start_c:end_c]))

    # Left-to-right so the FIRST link wins a contested span, then applied in
    # reverse so each splice leaves the earlier offsets untouched.
    resolved.sort(key=lambda r: (r[0], r[1]))
    kept: list[tuple[int, int, str, str]] = []
    last_end = -1
    for start_c, end_c, uri, anchor in resolved:
        if start_c < last_end:
            continue  # overlaps an already-accepted anchor; never nest
        kept.append((start_c, end_c, uri, anchor))
        last_end = end_c

    for start_c, end_c, uri, anchor in reversed(kept):
        text = text[:start_c] + _emit_run(anchor, uri) + text[end_c:]
    return text


def _emit_run(text: str, uri: str) -> str:
    """Wrap ``text`` as a markdown link. Whitespace stays outside the brackets."""
    inner = text.strip()
    if not uri or not inner:
        return text
    # A visible URL that links to itself needs no anchor -- "[http://x](http://x)"
    # is noise, and the address is already readable in the text.
    if inner == uri:
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()) :]
    return f"{lead}[{inner}]({uri}){trail}"


def _anchor_offset_under(text: str, anchor: str, span_rect, link_rect) -> int | None:
    """Character offset of the anchor occurrence the link RECTANGLE covers.

    GH-341. This used to be ``text.index(anchor)`` -- the FIRST occurrence in the
    span, whatever the rectangle actually covered. A uniform-font line is a
    single span, so a page citing "Smith 2020" in the body and again in the
    references stamped the bibliography's DOI on the in-text mention. A wrong
    URI on the wrong cite is worse than a dropped one: nothing about it looks
    like an error.

    Offsets are estimated by interpolating across the span's own bbox, which is
    the only positional information a span dict carries. That is coarse, but the
    question here is only WHICH of a handful of occurrences a rectangle sits
    over, and those are line-widths apart.

    Returns ``None`` when no occurrence overlaps the rectangle, so the caller
    can skip rather than guess.
    """
    if not text:
        return None
    try:
        sx0, sx1 = float(span_rect.x0), float(span_rect.x1)
        lx0, lx1 = float(link_rect.x0), float(link_rect.x1)
    except Exception:
        return None
    width = sx1 - sx0
    if width <= 0:
        return None

    per_char = width / len(text)
    best: tuple[float, int] | None = None
    start = text.find(anchor)
    while start != -1:
        a0 = sx0 + start * per_char
        a1 = sx0 + (start + len(anchor)) * per_char
        if a0 < lx1 and a1 > lx0:  # horizontal overlap with the link rect
            overlap = min(a1, lx1) - max(a0, lx0)
            if best is None or overlap > best[0]:
                best = (overlap, start)
        start = text.find(anchor, start + 1)
    return None if best is None else best[1]


def _line_text(spans, links: list[tuple[object, str, str]]) -> str:
    """Join a line's spans, wrapping link anchors in markdown links.

    With no links on the page this is byte-identical to the previous
    ``"".join(...)`` — the golden fragment tests depend on that.

    Anchors are wrapped by SUBSTRING so the span's own characters and spacing
    survive verbatim; only the brackets are inserted. A link whose anchor text
    could not be resolved from the words falls back to wrapping any span the
    rectangle genuinely covers, so the URI is still recovered.
    """
    if not links:
        return "".join(s.get("text", "") for s in spans)

    parts: list[str] = []
    for span in spans:
        text = span.get("text", "")
        if not text.strip():
            parts.append(text)
            continue
        try:
            span_rect = fitz.Rect(span["bbox"])
        except Exception:
            parts.append(text)
            continue

        # Every intersecting link, not just the first: a uniform-font line is one
        # span, so a references line can carry several DOIs and `break` dropped all
        # but one (GH-127 review). Applied right-to-left so earlier offsets survive,
        # and an anchor overlapping one already wrapped here is skipped, never
        # nested.
        hits: list[tuple[int, int, str, str]] = []
        for link in links:
            rect, uri, anchor = link[0], link[1], link[2]
            if not span_rect.intersects(rect):
                continue
            if not anchor or anchor not in text:
                # No whole-span fallback. Wrapping the span on rectangle coverage
                # alone marked an ENTIRE line for a phrase-sized link, because a
                # uniform-font line is a single span -- the behaviour this
                # anchor-resolution replaced (GH-127 review).
                continue
            start_c = _anchor_offset_under(text, anchor, span_rect, rect)
            if start_c is None:
                # GH-341: prefer skipping to guessing. A dropped link is
                # recoverable; a URI stamped on the wrong citation is not
                # visible as an error at all.
                continue
            hits.append((start_c, start_c + len(anchor), uri, anchor))

        hits.sort(key=lambda h: (h[0], h[1]))
        kept: list[tuple[int, int, str, str]] = []
        last_end = -1
        for start_c, end_c, uri, anchor in hits:
            if start_c < last_end:
                continue
            kept.append((start_c, end_c, uri, anchor))
            last_end = end_c

        for start_c, end_c, uri, anchor in reversed(kept):
            text = text[:start_c] + _emit_run(anchor, uri) + text[end_c:]
        parts.append(text)
    return "".join(parts)


def _spans_with_repair(spans, repair):
    """Apply only projection-proven space deletions to dict spans."""
    if not repair:
        return spans
    original, corrected = repair
    source = "".join(span.get("text", "") for span in spans)
    if source != original:
        return spans
    remove: set[int] = set()
    target_index = 0
    for source_index, char in enumerate(original):
        if target_index < len(corrected) and char == corrected[target_index]:
            target_index += 1
        elif char == " ":
            remove.add(source_index)
        else:
            return spans
    if target_index != len(corrected):
        return spans
    out = []
    offset = 0
    for span in spans:
        clone = dict(span)
        value = span.get("text", "")
        clone["text"] = "".join(
            char for index, char in enumerate(value, offset) if index not in remove
        )
        offset += len(value)
        out.append(clone)
    return out


def _cell_bbox(cell) -> "fitz.Rect | None":
    """A table cell's bbox as a ``fitz.Rect``, or ``None`` when it has none.

    GH-339 review. PyMuPDF ships ``None`` for a merged/absent cell (its own
    ``table.py`` guards ``cell is None`` at several sites), and
    ``fitz.Rect(None)`` raises. Converting per-cell -- with its own guard --
    means a merged cell degrades to "no link recovery for this ONE cell",
    never to "no link recovery for the whole table", which is what a bare
    list comprehension over ``fitz.Rect(c)`` would do the moment it hit the
    outer ``except`` in the caller.
    """
    if cell is None:
        return None
    try:
        return fitz.Rect(cell)
    except Exception:
        return None


def _apply_links_to_cell(text: str, cell_rect, links: list) -> str:
    """Wrap link anchors whose rectangle sits inside a table CELL.

    GH-339: table markdown is built from ``table.extract()``'s plain cell
    strings, which never pass through ``_line_text`` or
    ``_apply_links_to_flat_text`` -- so a URI whose rectangle sat over a data
    cell was dropped entirely, not even surfacing as raw text. For a citation
    corpus a dropped DOI is silent content loss.

    ``cell_rect`` comes from ``table.rows[i].cells[j]``, which is aligned 1:1
    with ``table.extract()``'s rows and columns. It stands in for the span
    rect ``_line_text`` uses: a cell's own bbox is the only positional
    information the markdown-table path has, exactly as a span's bbox is on a
    prose line, so the same anchor-substring + ``_anchor_offset_under``
    interpolation applies unchanged.
    """
    if not links or not text:
        return text

    hits: list[tuple[int, int, str, str]] = []
    for link in links:
        rect, uri, anchor = link[0], link[1], link[2]
        if not cell_rect.intersects(rect):
            continue
        if not anchor or anchor not in text:
            # No whole-cell fallback, same reasoning as `_line_text`: a phrase
            # link would otherwise wrap the entire cell value.
            continue
        start_c = _anchor_offset_under(text, anchor, cell_rect, rect)
        if start_c is None:
            continue
        hits.append((start_c, start_c + len(anchor), uri, anchor))

    hits.sort(key=lambda h: (h[0], h[1]))
    kept: list[tuple[int, int, str, str]] = []
    last_end = -1
    for start_c, end_c, uri, anchor in hits:
        if start_c < last_end:
            continue
        kept.append((start_c, end_c, uri, anchor))
        last_end = end_c

    for start_c, end_c, uri, anchor in reversed(kept):
        text = text[:start_c] + _emit_run(anchor, uri) + text[end_c:]
    return text


def _assign_links_to_cells(
    row_bboxes: list[list],
    links: list,
) -> dict[tuple[int, int], list]:
    """Assign each link to AT MOST ONE cell: the one holding its majority area.

    GH-339 review: applying every link to every cell independently (each cell
    testing ``cell_rect.intersects(rect)`` on its own) let ONE link wrap into
    TWO cells when its rectangle straddled a column rule -- a real shape, not
    a fixture artifact: PDF authors routinely draw an oversized link box that
    overruns its own text. One of the two wrapped cells is fabricated content,
    which is worse than the drop this ticket exists to fix.

    Uses the same rule ``_word_majority_overlaps_region``
    (``socr/tables/binding.py``) already uses to bind a WORD to a table
    region: majority of the link's OWN area (``_rect_coverage``), never a
    bare intersection and never a centroid test. A link with no cell holding
    a majority (a genuine near-50/50 straddle) is assigned to NONE -- dropped
    rather than guessed at twice, or into the wrong one.

    Returns ``{(row_idx, col_idx): [links assigned there]}``. A cell may
    receive several links (a references-line cell citing more than one DOI);
    one link is never split across cells.
    """
    assigned: dict[tuple[int, int], list] = {}
    for link in links:
        rect = link[0]
        best_frac = 0.0
        best_cell: tuple[int, int] | None = None
        for ridx, bboxes in enumerate(row_bboxes):
            for cidx, cell_rect in enumerate(bboxes):
                if cell_rect is None or not cell_rect.intersects(rect):
                    continue
                frac = _rect_coverage(rect, cell_rect)
                if frac > 0.5 and frac > best_frac:
                    best_frac = frac
                    best_cell = (ridx, cidx)
        if best_cell is not None:
            assigned.setdefault(best_cell, []).append(link)
    return assigned


# A slash that BEGINS a token and is immediately followed by a digit: "(/997)",
# "/55-84", "pp. /23". This is the eaten-leading-digit signature — a stroke glyph
# decoded as '/' where a digit belongs, so "(1997)" ships as "(/997)".
#
# Deliberately narrower than the ratio's `/\d|\d/|\(/`. That broader pattern is
# correct for a DENSITY score, where a few false hits wash out, but it fires on
# text this corpus is full of — "1/2", "2019/20", "12/31/2024", "9/11",
# "example.com/2024" — and so cannot drive an absolute-count gate. Requiring the
# slash to start the token excludes every one of those (the slash there is
# preceded by a digit or letter) while still catching both the eaten year and the
# eaten page range.
_DIGIT_CORRUPTION_RE = re.compile(r"(?<![0-9A-Za-z])/[0-9]")


def count_digit_corruption(text: str) -> int:
    """Number of eaten-leading-digit occurrences in ``text``.

    An ABSOLUTE count, never a ratio: the corpus invariant is per-token ("a wrong
    number is worse than a missing one"), so page length must not dilute it. Two
    destroyed citation years are two destroyed citation years whether the page
    carries 500 words or 5,000 (#136).
    """
    return len(_DIGIT_CORRUPTION_RE.findall(text or ""))


def text_layer_trusted(text: str) -> bool:
    """Whether an embedded PDF text layer is clean enough to be believed.

    #652: a page classified SCANNED *because* its text layer is corrupt (Fed
    1989-11-14 p3: 6.6% encoding corruption, above ``MAX_ENCODING_CORRUPTION``)
    cannot have that same layer stand as a witness for what it says. The
    original caller was the prose-corroboration guard, which #652 round 10
    deleted; the live caller is ``manifest.native_prose_floor_text``, and the
    question there is the same one asked of the same layer -- #649 ships a
    scan's own prose bands as the page's body, so shipping a corrupt layer
    would be the silent loss #652 exists to stop, wearing the opposite mask.

    The two disqualifiers are the SHIPPED detector's own, not a third
    definition of "corrupt": any eaten-leading-digit occurrence (#136), and
    encoding corruption above the ratio at which the pipeline itself stops
    trusting a layer and routes the page to OCR. ``benchmark.ground_truth``
    applies the identical pair for the identical reason; it keeps its own
    copy only because it must also report WHICH disqualifier fired.

    Note the deliberate abstention inherited from
    ``_encoding_corruption_ratio``: below 20 alpha tokens it returns 0.0
    ("too little to judge") and this returns True. #652 round 11 described
    that as safe because a corroboration ratio refused such a region anyway;
    no such ratio exists, round 10 deleted it, so the abstention stands alone.

    #652 round 12 (Astra's ruling, 2026-09-10) settles what that means rather
    than papering over it. Short native text IS published when no actual
    disqualifier fires -- the page keeps its failed status, its provenance and
    its unverified banner, and refusing solely because a layer is short would
    recreate an avoidable loss without buying any stronger evidence. So read
    this boolean as "eligible for flagged native retention", never as proof of
    fidelity: on a short layer it says only that nothing disqualifying was
    found, which is not the same as having looked. #707 measures the error
    rate of short layers separately.
    """
    if not text or not text.strip():
        return False
    if count_digit_corruption(text) >= BornDigitalDetector.MAX_DIGIT_CORRUPTION_HITS:
        return False

    detector = BornDigitalDetector()
    return detector._encoding_corruption_ratio(text) <= detector.MAX_ENCODING_CORRUPTION


# Semantically-empty characters that publishers inject into the text layer for
# justification / line-breaking. They carry no content but corrupt downstream use:
# the soft hyphen splits words so search misses them ("hetero\xadgeneous" != the
# query), and zero-width spaces wedge themselves around sub/superscripts so math
# reads as "c​i,t". Native text bypasses ``OutputNormalizer`` (it is set
# straight from the PDF text layer), so it must be cleaned HERE, at the extraction
# boundary, or the junk ships unaltered.
_ZERO_WIDTH_STRIP = frozenset({chr(0x200B), chr(0x00AD)})  # ZWSP, soft hyphen
# Non-breaking / figure / thin / hair / narrow spaces. Collapsed to U+0020 (not
# stripped): they ARE spaces, just typographic variants that break search and
# token splitting. Plain ASCII space is the portable form for Markdown prose.
_EXOTIC_SPACES = frozenset(
    chr(c) for c in (0x00A0, 0x2002, 0x2003, 0x2007, 0x2008, 0x2009, 0x200A, 0x202F)
)


def clean_native_text(text: str) -> tuple[str, int, int]:
    """Strip semantically-empty invisibles and normalize exotic spaces.

    Returns ``(cleaned, n_stripped, n_spaces_normalized)``. Lossless for content:
    only removes zero-width chars (ZWSP, soft hyphen) and collapses typographic
    spaces to U+0020. Does NOT touch Private Use Area glyphs — those are a content
    signal (see :func:`count_pua_chars`) and are flagged, never silently altered.
    Deliberately not NFKC: that would fold math alphanumerics (𝒯, superscripts)
    into ASCII and create a NEW silent math corruption.
    """
    stripped = 0
    spaced = 0
    out: list[str] = []
    for ch in text:
        if ch in _ZERO_WIDTH_STRIP:
            stripped += 1
        elif ch in _EXOTIC_SPACES:
            spaced += 1
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out), stripped, spaced


def count_pua_chars(text: str) -> int:
    """Count Unicode Private Use Area codepoints in a text layer.

    A born-digital text layer should never contain PUA characters: they are
    font-private glyphs (math symbols the font maps without a real ToUnicode
    entry — e.g. UniMath U+F766 = script-T, STIXNonUnicode U+E14B). They render
    correctly ONLY inside the embedding font and become boxes or vanish anywhere
    else, so their presence is a direct fingerprint of weak/broken ToUnicode and
    hence silent math-glyph loss. Covers the BMP PUA and both supplementary PUA-A/B
    planes.
    """
    return sum(
        1
        for ch in text
        if 0xE000 <= ord(ch) <= 0xF8FF
        or 0xF0000 <= ord(ch) <= 0xFFFFD
        or 0x100000 <= ord(ch) <= 0x10FFFD
    )


#: #960: writing systems whose letters a failed ToUnicode map hands back in place of math
#: glyphs. Measured on the trusted-native population (8,398 pages, 2026-10-02): math set in
#: plain Cambria extracts as Syriac and Tamil letters (coibion_gorodnichenko p15, ramey p21).
#: The other entries are further non-Latin writing systems. None is a language of the corpus
#: (English-language economics and finance), so a letter from one of them on a born-digital
#: page is a decoding failure, not text. Latin, Greek, Cyrillic, CJK and modifier letters are
#: excluded because the corpus legitimately prints them. The script is the first word of the
#: letter's Unicode name, as in the measurement.
MISDECODED_MATH_SCRIPTS = frozenset(
    {
        "ARABIC",
        "ARMENIAN",
        "BENGALI",
        "DEVANAGARI",
        "ETHIOPIC",
        "GEORGIAN",
        "GUJARATI",
        "GURMUKHI",
        "HEBREW",
        "KANNADA",
        "KHMER",
        "LAO",
        "MALAYALAM",
        "MYANMAR",
        "NKO",
        "ORIYA",
        "SINHALA",
        "SYRIAC",
        "TAMIL",
        "TELUGU",
        "THAANA",
        "THAI",
        "TIBETAN",
    }
)

#: #960: font names that set mathematics. ``_MATH_FONT_RE`` lists the families whose text
#: extracts well enough for the P4-R region lane; a span in a font this matches and that
#: list misses is math whose text layer the measurement found garbled. Every alternative is
#: a family measured on the trusted-native population (each font with at least one span on a
#: page): MathTime (MTMI, MTSY, MTSYN, MTEX, RMTMI and bold forms), MathematicalPi, UniMath,
#: MnSymbol, Universal-GreekwithMathPi, Libertine/LibertinusT1 Math, EuclidMath, XCharterMath,
#: Fourier-Math, MathDesign, "Cambria Math" (with a space), MathTechnicalP, LucidaMath,
#: AdvMathPack, TeX-math. Anchored at the start of the name (after a subset prefix), so a body
#: font that merely contains "math" or "MT" (e.g. ``TimesNewRomanPSMT``) does not match.
_MATH_FAMILY_FONT_RE = re.compile(
    r"(?i)^(?:[A-Z]{6}\+)?("
    r"R?MT(?:MI|SYN?|EX)B?$|MathematicalPi|UniMath|MnSymbol|Universal-GreekwithMath|"
    r"Libertin(?:e|us)\w*Math|EuclidMath|XCharterMath|Fourier-Math|MathDesign|Cambria Math|"
    r"MathTechnical|LucidaMath|AdvMathPack|TeX-math)"
)

#: #960 review: a private-use glyph in a dingbat font is a bullet, arrow or check mark, never
#: math. Measured on the 87 pages the union fired on through private-use glyphs alone: every
#: Wingdings / Wingdings3 glyph there was a list bullet or arrow (render spot check).
_DINGBAT_FONT_RE = re.compile(r"(?i)(wingding|webding|dingbat)")

#: #960 review: Word maps a Symbol-font glyph to U+F000 + its Adobe Symbol encoding code. These
#: codes are the Symbol glyphs that are not mathematics (PDF Reference, Appendix D: club,
#: diamond, heart, spade, bullet, carriagereturn, registerserif, copyrightserif,
#: trademarkserif, lozenge, registersans, copyrightsans, trademarksans). The spot check found
#: bullet (0xB7) list markers and a lozenge (0xE0) footnote mark; every other Symbol glyph on
#: those pages was a Greek letter, operator or bracket piece.
SYMBOL_ENCODING_NON_MATH_CODES = frozenset(
    {0xA7, 0xA8, 0xA9, 0xAA, 0xB7, 0xBF, 0xD2, 0xD3, 0xD4, 0xE0, 0xE2, 0xE3, 0xE4}
)
_SYMBOL_PUA_BASE = 0xF000  # Word's Symbol-font PUA convention: U+F000 + encoding code

#: #960 review: the fonts whose U+F0xx glyphs follow the Adobe Symbol encoding, so the
#: non-math codes above mean what the encoding says. Measured: every Symbol-encoded
#: private-use glyph on the private-use-only pages sat in ``Symbol`` or ``SymbolMT``. Any
#: other font's glyph at those codepoints is that font's own, possibly math, and still counts.
_SYMBOL_ENCODED_FONT_RE = re.compile(r"(?i)^(?:[A-Z]{6}\+)?Symbol(?:MT)?$")


def _math_private_use_count(text: str, font: str) -> int:
    """Private-use glyphs in one span of *font* that stand for mathematics (#960)."""
    if _DINGBAT_FONT_RE.search(font):
        return 0
    symbol_encoded = bool(_SYMBOL_ENCODED_FONT_RE.search(font))
    n = 0
    for ch in text:
        if not count_pua_chars(ch):
            continue
        code = ord(ch) - _SYMBOL_PUA_BASE
        if symbol_encoded and 0 <= code <= 0xFF and code in SYMBOL_ENCODING_NON_MATH_CODES:
            continue
        n += 1
    return n


#: #960: the Mathematical Alphanumeric Symbols block. Only these count as math-alphanumeric:
#: a name prefix would also take ordinary symbols (U+27E8 MATHEMATICAL LEFT ANGLE BRACKET).
#: Measured: the 34 such out-of-block characters in the population sit on pages that fire on
#: other signals anyway, so the block bound moves no page.
_MATH_ALNUM_FIRST = 0x1D400
_MATH_ALNUM_LAST = 0x1D7FF


@dataclass(frozen=True)
class GarbledMathSignals:
    """#960: evidence that the native text layer garbled the page's mathematics.

    Each field counts characters; any non-zero field is a hit. The union of the four is
    the detector measured on the trusted-native population: it fires on all 8 audited
    pages with wrong math and re-routes 1,818 of 8,398 pages (22%; 1,849 before the
    private-use signal stopped counting bullets and dingbats).
    """

    #: Private-use glyphs that stand for mathematics (Hameed p9: SymbolMT bracket pieces);
    #: dingbat-font glyphs and the non-math Symbol codes (bullets, marks) are not counted.
    private_use: int = 0
    #: Mathematical Alphanumeric Symbols (U+1D400-U+1D7FF): math italics that extract as
    #: codepoints readers and search cannot use, with sub/superscripts flattened.
    math_alphanumeric: int = 0
    #: Letters of a :data:`MISDECODED_MATH_SCRIPTS` script.
    misdecoded_script_letters: int = 0
    #: Characters in spans whose font sets math but is not in ``_MATH_FONT_RE``.
    unlisted_math_font_chars: int = 0

    @property
    def fired(self) -> bool:
        return bool(
            self.private_use
            or self.math_alphanumeric
            or self.misdecoded_script_letters
            or self.unlisted_math_font_chars
        )

    def nonzero(self) -> dict[str, int]:
        """The hit counts, keyed by signal name; empty when nothing fired."""
        counts = {
            "private_use": self.private_use,
            "math_alphanumeric": self.math_alphanumeric,
            "misdecoded_script_letters": self.misdecoded_script_letters,
            "unlisted_math_font_chars": self.unlisted_math_font_chars,
        }
        return {k: v for k, v in counts.items() if v}


def _garbled_math_span_counts(page) -> tuple[int, int]:
    """(math private-use glyphs, chars in an unlisted math font) on *page* (#960).

    Both need the span's font, so they share one span walk.
    """
    private_use = unlisted = 0
    for span in iter_page_spans(page):
        font = span.get("font") or ""
        text = span.get("text") or ""
        if _MATH_FAMILY_FONT_RE.search(font) and not _MATH_FONT_RE.search(font):
            unlisted += len(text)
        private_use += _math_private_use_count(text, font)
    return private_use, unlisted


def detect_garbled_math(page, text: str) -> GarbledMathSignals:
    """Read the #960 signals for one page. ``text`` is the native text that would ship.

    Raises on an unreadable page; the caller treats that as a hit (fail closed).
    """
    import unicodedata

    malnum = scripts = 0
    for ch in text:
        if ord(ch) < 128 or count_pua_chars(ch):
            continue
        if _MATH_ALNUM_FIRST <= ord(ch) <= _MATH_ALNUM_LAST:
            malnum += 1
        elif (
            unicodedata.category(ch)[0] in "LM"
            and unicodedata.name(ch, "").split(" ", 1)[0] in MISDECODED_MATH_SCRIPTS
        ):
            scripts += 1
    private_use, unlisted = _garbled_math_span_counts(page)
    return GarbledMathSignals(
        private_use=private_use,
        math_alphanumeric=malnum,
        misdecoded_script_letters=scripts,
        unlisted_math_font_chars=unlisted,
    )


#: Glyphs a PDF uses to draw an unordered list marker. Their presence in the text
#: layer means the page *has* a list; flat text can only render them as literal
#: characters mid-paragraph, which is the GH-127 symptom.
LIST_MARKER_GLYPHS = frozenset("•‣◦▪●⁃⁌⁍")
_LIST_MARKER_GLYPHS = LIST_MARKER_GLYPHS  # private name kept for existing in-module uses

#: A markdown list item or ATX heading in the emitted text. If the emitted text
#: already carries these, nothing was lost and no signal fires.
_MD_LIST_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")


def detect_native_structure_loss(page: fitz.Page, native_text: str) -> dict[str, int]:
    """Count structural cues in the PDF that the emitted flat text cannot represent.

    GH-127. The native lane ships ``page.get_text("text")``, which is a linear dump:
    bullet glyphs become literal characters inside a paragraph, headings become
    ordinary lines, and a paragraph number set in the margin lands inside the
    sentence beside it. Measured on the EFO-Nov-2022 corpus, the native lane emitted
    zero headings and zero list items across all 14 pages it handled, while the VLM
    lane emitted 46 headings and 54 list items across 51 pages.

    This function does not fix any of that. It reports what was lost so the loss
    stops being invisible -- a page can then still ship, but not silently.

    Every comparison is derived from the page's own measured geometry (its modal body
    font size, its modal body left edge), never a tuned constant, because point sizes
    and margins are document-specific.

    Returns a dict of cue counts, whose names state their epistemic strength:
    ``unrepresented_lists`` and ``unrepresented_headings`` are verified losses -- the
    cue is present in the PDF *and* absent from the emitted text. ``marginal_number_cues``
    is weaker: it proves only that the page sets numbers in its margin, not that they
    were mangled. Do not report it as a loss count.

    All zero means the flat dump was an adequate representation of this page's
    structure, not that the text is correct.
    """
    cues = {"unrepresented_lists": 0, "unrepresented_headings": 0, "marginal_number_cues": 0}
    try:
        blocks = page.get_text("dict").get("blocks") or []
    except Exception:  # noqa: BLE001 - a detector must never break extraction
        return cues

    spans: list[tuple[float, float, float, str]] = []  # (size, x0, x1, text)
    for block in blocks:
        for line in block.get("lines") or []:
            for span in line.get("spans") or []:
                text = str(span.get("text") or "")
                if not text.strip():
                    continue
                bbox = span.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                spans.append((float(span.get("size") or 0.0), float(bbox[0]), float(bbox[2]), text))

    if not spans:
        return cues

    # Body size, weighted by how much text is set in it. Footnotes are many short
    # spans; weighting by character count keeps them from winning the vote.
    weight_by_size: Counter[float] = Counter()
    for size, _x0, _x1, text in spans:
        weight_by_size[round(size, 1)] += len(text.strip())
    body_size = weight_by_size.most_common(1)[0][0]

    left_weight: Counter[float] = Counter(
        round(x0, 1) for size, x0, _x1, _t in spans if round(size, 1) == body_size
    )
    if not left_weight:
        return cues
    body_left = left_weight.most_common(1)[0][0]

    # 1 and 2. Count the SHORTFALL, not presence-or-absence. An earlier revision
    # suppressed every source cue as soon as the output contained one markdown list
    # or one heading, so a page with three source bullets and one emitted list item
    # reported zero loss for the two that vanished -- the partial case, which is the
    # common one, was invisible.
    source_lists = sum(
        1 for _s, _x0, _x1, text in spans if text.strip() and text.strip()[0] in _LIST_MARKER_GLYPHS
    )
    cues["unrepresented_lists"] = max(0, source_lists - len(_MD_LIST_RE.findall(native_text)))

    # Heading spans are counted per span, so a title broken across lines counts once
    # per line; the emitted side is counted the same way for the comparison to hold.
    source_headings = sum(1 for size, _x0, _x1, _t in spans if round(size, 1) > body_size)
    cues["unrepresented_headings"] = max(
        0, source_headings - len(_MD_HEADING_RE.findall(native_text))
    )

    # 3. A digits-only span sitting entirely left of the body column: a marginal
    #    paragraph number. Flat text drops it into the prose, creating a number that
    #    was never in that sentence -- the worst outcome for a citation corpus.
    cues["marginal_number_cues"] = sum(
        1
        for size, _x0, x1, text in spans
        if text.strip().isdigit() and x1 < body_left and round(size, 1) == body_size
    )

    return cues


@dataclass
class PageAssessment:
    """Per-page born-digital assessment."""

    page_num: int  # 1-indexed
    is_born_digital: bool
    native_text: str
    confidence: float  # 0.0 to 1.0
    char_count: int = 0
    word_count: int = 0
    font_count: int = 0
    has_images: bool = False
    has_tables: bool = False  # page contains table-like structures
    has_figures: bool = False  # page contains embedded images (alias for has_images)
    has_equations: bool = False  # page contains math/equations
    #: #140: the font-metadata signal alone (`_detect_math_fonts`), a strict
    #: subset of `has_equations` -- excludes the raw-LaTeX-string fallback and
    #: `has_corrupt_math`, neither of which is the "extraction mangles this"
    #: damage class. This is the flag the #140 audit gates on, never the union.
    has_math_font_typesetting: bool = False
    needs_ocr_enhancement: bool = False  # native layer has a known deficiency
    #: #1267: refused only for excessive spacing, which dense number tables trigger on real layers.
    refused_for_spacing_alone: bool = False
    #: #1270 class 3: refused as a scan for a SHAPE reason alone (too few characters, excessive
    #: spacing, an average word length out of range: contents pages with dot leaders and page
    #: numbers, blank pages) AND every damage check the refusal short-circuited was then run and
    #: passed -- #961 invisible text over a raster, digit and encoding corruption, a minus read as
    #: a digit, a control byte before a digit -- and the layer is not an earlier OCR run's. The
    #: layer is then the page's own text and agreement with it is a check. False is "not shown",
    #: never "damaged": every default and every other refusal leaves it False.
    layer_refused_for_shape_alone: bool = False
    has_corrupt_math: bool = False  # font-map mojibake in math (needs region OCR -> LaTeX)
    has_unmapped_math_glyphs: bool = False  # PUA glyphs (weak ToUnicode) -> silent math-glyph loss
    #: #1270 class 1: ``has_unmapped_math_glyphs`` holds and NO private-use codepoint is
    #: mathematics (no span in a maths font; the garbled-math scan ran). False is "not shown".
    private_use_bullets_only: bool = False
    #: #217: the page's symbol font had no ToUnicode map and at least one glyph
    #: it draws is not in the verified recovery table, so those characters are
    #: still whatever the extractor produced. Set for every page of an affected
    #: document -- the missing map is a document-level font property, so a page
    #: cannot be clean while its font is not. A log line alone reaches nothing
    #: that ships, which is the same gap #136 was filed for.
    has_unrecovered_symbol_glyphs: bool = False
    #: #913: places where a minus sign still extracts as the digit ``2`` after #217's
    #: repair (``glyph_recovery.count_minus_as_digit_hits``). Non-zero routes the page
    #: off the trusted-native lane to OCR; nothing is dropped.
    minus_as_digit_hits: int = 0
    #: #913: the scan raised, so whether the page has the defect is UNKNOWN. Treated
    #: exactly as a hit (fail closed): a wrong number is worse than a missing one.
    minus_as_digit_scan_failed: bool = False
    #: Page-local numeric defects and an unknown result when their scan fails.
    native_numeric_defects: list[dict] = field(default_factory=list)
    native_numeric_defect_scan_failed: bool = False
    #: #990: control characters (C0, not tab/newline/CR) directly before a digit in the
    #: repaired native text. A sign or glyph the extractor could not decode, so a negative
    #: number can read as positive. Same treatment as ``minus_as_digit_hits``.
    control_byte_digit_hits: int = 0
    control_byte_scan_failed: bool = False
    #: #961: the page is image-dominant (raster coverage >= ``RASTER_DOMINANCE_RATIO``) and
    #: carries invisible text (render mode 3): a scan with an old baked-in OCR layer, not a
    #: born-digital page. Routes the page off the trusted-native lane to OCR.
    invisible_text_over_raster: bool = False
    #: #1156: the page's text layer is a PRIOR OCR reading, found from the DRAWING ORDER
    #: (``get_bboxlog``) rather than from render mode alone: an opaque raster covers the
    #: page (by UNION, so strip-tiled scans count), text is hidden from the reader
    #: (render mode 3, or painted over by a later covering raster), and the page keeps no
    #: visible text of its own -- every visible word sits at a slot the document repeats
    #: on another page, which is what a stamp, running header or page number is.
    #: Independent of ``invisible_text_over_raster``, which keeps its own, narrower
    #: meaning because #1027 may DELETE a page's native text on it.
    prior_ocr_layer: bool = False
    prior_ocr_layer_scan_failed: bool = False
    #: #1203: the page's OWN text layer, retained UNSHIPPED for a page that an early
    #: born-digital rejection leaves with no ``native_text`` to retain. Empty on every
    #: other page, the born-digital prior-OCR page included: there ``native_text`` already
    #: carries the layer and is what the sidecar writes, so filling this too would change
    #: the bytes of every sidecar Part A already writes. Never a shipping source -- it is
    #: deliberately NOT ``native_text``, because ``native_text`` on a rejected page is what
    #: makes it native-eligible under ``--native-only``.
    prior_ocr_layer_text: str = ""
    #: #1185: the page's text layer as ``_retained_layer_text`` reads it, on EVERY page and
    #: whatever the routing verdict, because a page the detector refuses for routing (an
    #: eaten digit, a garbage ratio) still carries its own characters, and a model reading
    #: of it is checked against them. In memory only: never written to a sidecar, never
    #: shipped. Whether the layer is the document's own characters is decided by the
    #: caller from the #1156 flags, not here.
    own_layer_text: str = ""
    #: #1218: the printed numbers of the page's table rows (``DropReference.text``), computed
    #: ONCE here from the page's words and the document's repeated and folio slots (running
    #: heads and folios are never candidates). EMPTY means "not checked" (no layer, a failed
    #: computation, or no qualifying row), never "nothing dropped": the drop clause emits
    #: nothing on an empty reference. In memory only.
    own_layer_drop_reference: str = ""
    #: #1294: the words the page's layer owes a shipped page (``WordReference.text``) and
    #: those inside its chart and image boxes (``figure_text``), computed ONCE here from the
    #: page's words and the document's repeated and folio slots (repeated text at the page
    #: edge is never owed). EMPTY ``own_layer_word_reference`` means "not checked" (no
    #: layer, a failed computation, or no word), never "nothing missing". In memory only.
    own_layer_word_reference: str = ""
    own_layer_figure_words: str = ""
    #: #1306: the glyphs the page PAINTS (``damaged_layer.painted_form``): the text read
    #: ignoring ``/ActualText`` replacement text, minus invisible (render mode 3 or alpha 0)
    #: and off-page text. A hidden accessibility wrapper is in the extracted layer but not
    #: here; that difference is the evidence the wrapper is hidden. ``None`` = not read (a
    #: failed scan), which keeps every wrapper.
    painted_layer_text: str | None = None
    #: #961: the scan raised, so the page is UNKNOWN. Treated exactly as a hit (fail closed).
    invisible_text_scan_failed: bool = False
    #: #960: the non-zero :class:`GarbledMathSignals` counts (empty when clean). Any entry
    #: routes the page off the trusted-native lane to OCR; nothing is dropped.
    garbled_math_signals: dict[str, int] = field(default_factory=dict)
    #: #960: the scan raised, so the page is UNKNOWN. Treated exactly as a hit (fail closed).
    garbled_math_scan_failed: bool = False
    has_unverifiable_table_region: bool = False  # TR-3: per-region geometry hard-fail
    #: GH-371: zero-based ordinals of separator-bearing table regions whose
    #: per-region geometry verifier hard-failed.  The ordinal is relative to
    #: the sorted regions interleaved into ``native_text``; it is deliberately
    #: not derived from markdown text, since table contents may repeat.
    native_table_unverifiable_ordinals: list[int] = field(default_factory=list)
    #: GH-371: number of separator-bearing table regions examined by the
    #: per-region verifier.  Zero also covers pages that never enter that lane.
    native_table_region_count: int = 0
    #: GH-375: ``table_grid_identity`` of each separator-bearing region, in the
    #: same ordinal order as ``native_table_unverifiable_ordinals``. Empty when
    #: no region was examined. Used to fail-close an equal-count identity swap
    #: between y0-sorted regions and ``find_table_blocks``.
    native_table_region_identities: list[str] = field(default_factory=list)
    #: GH-520: table regions as the DETECTOR saw them, before any
    #: reconstruction ran.
    #:
    #: ``native_table_region_count`` and ``_identities`` above are produced by
    #: the same GFM parser they would later validate: a sibling table that
    #: failed reconstruction is simply absent from them, so a collapsed grid
    #: could ship inside text labelled "preserved prose". That circularity is
    #: why the P2 structure-class floor gave up its regional splice entirely
    #: (``docs/log/2026-09-01_p2-structure-class-floor.md``). These two are the
    #: independent signal that search concluded did not exist.
    #:
    #: Populated from ``page.find_tables()`` regardless of whether anything
    #: parsed. A borderless table that only the lane-cooccupancy pass sees
    #: contributes NOTHING here -- it has no bbox to contribute -- so the count
    #: can be lower than ``has_tables`` implies. Any consumer must fail closed
    #: on a mismatch rather than read a low count as "fewer tables".
    detected_table_count: int = 0
    #: One ``(x0, y0, x1, y1)`` per DETECTED table that had a readable bbox, in
    #: ``find_tables()`` order. Shorter than ``detected_table_count`` when a
    #: table has no usable bbox -- a table nobody can point at -- which a
    #: consumer mapping blocks onto regions must treat as fail-closed.
    detected_table_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: #1144: the page's /Rotate value (0 when absent or unreadable).
    page_rotation: int = 0
    #: GH-195: one record per text-strategy grid rejected because a lane boundary
    #: split a native numeric token. The word-geometry fallback that replaced it
    #: is lossless, so this is a VISIBILITY signal about how the text was built,
    #: not a claim that the text is wrong. Empty on a page where every grid
    #: rendered cleanly.
    #:
    #: GH-548: this used to end "the page is not demoted on it", and that is
    #: false. ``PageState.text_grid_rejected`` carries it forward and
    #: ``_select_page_output_tagged`` ORs it into ``native_demoted``, so the page
    #: ships WARNING / ``audit_passed=False`` and the document AUDIT_FAILED --
    #: deliberately, because GH-195 required the rejection to surface at page
    #: and document status rather than only in a log. Both PageState's docstring
    #: and the selector said so; only this one disagreed, and it is the one a
    #: reader of the detector meets first.
    text_grid_rejections: list[dict] = field(default_factory=list)
    #: GH-418 step 1: one record (``{"word", "x", "y"}``) per word the
    #: word-geometry rowizer (``_rowize_segment``) dropped -- further than the
    #: snap radius from every column lane, on a segment that still shipped as
    #: a table. This is the SAME drop the codebase has always made (the bare
    #: ``elif`` with no ``else`` that stops a prose page being gridded whole);
    #: nothing here changes what cell the word lands in -- it still lands in
    #: none. Scoped to segments that pass ``_looks_tabular`` (panel ruling
    #: refinement 1): a segment the prose guard rejects sends its page down
    #: the prose path, so its drops are not table losses. Empty on a page with
    #: no drops.
    orphan_word_drops: list[dict] = field(default_factory=list)
    #: #136: mid-band encoding corruption of the COSMETIC class (lost spaces, fused
    #: words) — the page is trustworthy for content but its text layer is suspect.
    #: Propagated to PageState so the agentic native lane can emit a durable audit
    #: event; the historical ``notes`` entry alone reached nothing that ships.
    has_encoding_hygiene_suspect: bool = False
    #: GH-64: PP-6 narrowed table routing to the lane-cooccupancy gate
    #: (``has_numeric_columns``, ``_MIN_LANES_PER_ROW >= 3``), which never fires
    #: on a 2-column label|value table -- there is only one numeric lane per row.
    #: The PRE-PP-6 heuristic (``_detect_columnar_numbers``, restored below as an
    #: audit-only predicate) still catches that shape: PyMuPDF's own line
    #: grouping splits a whitespace-aligned label|value pair across the wide gap,
    #: so each row surfaces as two single-token lines. Set ONLY when ``has_tables``
    #: is False for this page AND the old heuristic fires -- i.e. exactly the set
    #: of pages whose routing PP-6 changed. Never used for routing itself (that
    #: would re-widen the gate PP-6 deliberately narrowed); it exists so the grid
    #: structure loss on these pages is visible instead of silent.
    possible_table_structure_not_reconstructed: bool = False
    #: GH-994: a table detection missed (``has_tables`` False) that the page's own
    #: caption and structure say is there, so native extraction flattened it to prose.
    #: Fires on a "Table N" caption line AND (ruled-table geometry OR recurring numeric
    #: columns OR the GH-64 flag above). Consumed: the page ships WARNING with
    #: ``FailureMode.TABLE_NOT_RECONSTRUCTED``, text unchanged. Never routes.
    table_not_reconstructed: bool = False
    #: GH-147 A2: set ONLY by the refusal branch in ``_assess_page_signals`` when
    #: the native table lane is actually refused (rotated text direction + table
    #: detected on a born-digital page). ``has_tables and text_is_rotated`` alone
    #: over-fires: ``has_tables`` is stamped before the early non-born-digital
    #: returns, so a rotated *scanned/garbled* page with a ruled table would also
    #: match, even though the refusal branch never ran and there is no native
    #: text to have retained. Audit code must key off this flag, not re-derive
    #: "refusal happened" from conditions that merely correlate with it.
    native_table_lane_refused: bool = False
    #: #263: this page's dominant text direction is rotated AND its native
    #: layer is confetti -- one glyph run per extracted line, all in one
    #: column (see ``rotated_text_is_shredded``). Set ONLY in the no-table
    #: branch of ``_assess_page_signals``, never re-derived downstream, the
    #: same rule ``native_table_lane_refused`` above states. The rotated
    #: has_tables case is not covered here because it is already refused
    #: unconditionally by the GH-147 branch, and because a rotated TABLE's
    #: cells legitimately tile along the reading axis, which is the geometry
    #: the shred predicate reads as damage.
    native_rotated_text_shredded: bool = False
    #: #881: MuPDF could not LOAD this page (``doc[i]`` raised), so nothing about
    #: it was assessed. Non-empty is the ONLY signal that the page is a
    #: placeholder: every other field is its inert default, which would otherwise
    #: read as "an empty scanned page". The pipeline fails this page, not the
    #: document.
    load_error: str = ""
    #: Backward-compatible aggregate set ONLY inside the non-rotated,
    #: has_tables branch of ``_assess_page_signals`` (the structured-extraction
    #: branch, not the refusal branch, and never for non-table pages). It
    #: aggregates raw emission defects (GH-226), raw content defects (GH-190),
    #: and parsed shape defects (GH-151 TICKET-B1). The parsed-shape term is
    #: ``ragged`` or ``detached_label_rows`` only (never ``defective`` as a
    #: whole, never ``orphan_rows`` alone — see the design note at
    #: ``docs/log/2026-08-13_gh151-b1-design.md``). Audit code MUST key off
    #: this flag and MUST NEVER re-derive it downstream — the same GH-147 A2
    #: rule as ``native_table_lane_refused`` above.
    native_table_structure_defective: bool = False
    #: GH-226 exact raw-emission defect code. This remains separate from the
    #: aggregate above, so a raw content or parsed shape defect cannot be
    #: misreported as emission provenance.
    native_table_emission_defect: str = ""
    # GH-303: reported on its own term rather than collapsing into `grid_shape`,
    # which names GH-151's ragged-widths defect and describes the wrong failure.
    native_table_content_defect: str = ""
    #: GH-200: header-attribution HARD verdict on the native markdown (only
    #: checked when the aggregate above did NOT already fire -- the emission,
    #: content, and shape terms are cheaper and take priority in cost order).
    #: True iff ``header_attribution.header_attribution`` found
    #: a data lane whose native header words are absent from the emitted
    #: header row entirely (destroyed, not merely misplaced -- see
    #: ``header_attribution``'s module docstring for SOFT vs HARD). SOFT and
    #: UNVERIFIABLE verdicts never set this flag. Rides the exact same
    #: propagation as ``native_table_structure_defective``: set once here,
    #: never re-derived downstream, deliberately absent from ``needs_repair``.
    native_table_header_unattributed: bool = False
    #: The page's prevailing text-line direction, stamped once by ``_assess_page``
    #: from ``dominant_text_direction()``. The ``_HORIZONTAL`` default conflates
    #: "genuinely horizontal" with "no directional evidence" (an empty tally from
    #: ``dominant_text_direction()``) — consumers must NOT read this field's
    #: default as proof that directional text evidence existed.
    dominant_text_direction: tuple[float, float] = _HORIZONTAL
    #: #1074: the page's paragraphs read from its geometry (``native_paragraphs``), used at
    #: emit time to join the printed lines of ``native_text``. Runtime-only.
    native_paragraphs: tuple = ()
    notes: list[str] = field(default_factory=list)

    @property
    def text_is_rotated(self) -> bool:
        return text_direction_is_rotated(self.dominant_text_direction)


@dataclass
class DocumentAssessment:
    """Document-level born-digital assessment."""

    path: Path
    pages: list[PageAssessment]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def born_digital_count(self) -> int:
        return sum(1 for p in self.pages if p.is_born_digital)

    @property
    def scanned_count(self) -> int:
        return self.page_count - self.born_digital_count

    @property
    def is_fully_born_digital(self) -> bool:
        return all(p.is_born_digital for p in self.pages)

    @property
    def is_fully_scanned(self) -> bool:
        return not any(p.is_born_digital for p in self.pages)

    @property
    def is_mixed(self) -> bool:
        return not self.is_fully_born_digital and not self.is_fully_scanned

    def born_digital_pages(self) -> list[int]:
        """Return 1-indexed page numbers of born-digital pages."""
        return [p.page_num for p in self.pages if p.is_born_digital]

    def scanned_pages(self) -> list[int]:
        """Return 1-indexed page numbers of scanned pages."""
        return [p.page_num for p in self.pages if not p.is_born_digital]


def _is_lane_stacked(table: object) -> bool:
    """True when a ``find_tables()`` result looks lane-stacked (whitespace-gutter collapse).

    A whitespace-gutter table (no ruling lines, CE forecaster-grid style) may be
    returned by ``find_tables()`` with multiple values newline-stacked inside a
    single cell — the "lines" strategy collapses the whitespace-separated columns.
    Detecting this lets ``extract_structured`` route the region to the
    word-geometry rowizer instead of the passthrough ``_table_to_markdown`` path.

    The check is purely structural: any cell containing an embedded newline
    signals that the extractor concatenated what should be separate column values.
    Never raises.
    """
    try:
        rows = table.extract()
    except Exception:
        return False
    for row in rows or []:
        for cell in row or []:
            if cell and isinstance(cell, str) and "\n" in cell:
                return True
    return False


#: ``/ca`` (fill) and ``/CA`` (stroke) alpha in a graphics state, as written in the PDF.
_ALPHA_RE = re.compile(r"/(?:ca|CA)\s+([0-9]*\.?[0-9]+)")

#: An indirect object reference, ``15 0 R``, as written in a PDF dictionary.
_INDIRECT_REF_RE = re.compile(r"\b(\d+)\s+\d+\s+R\b")


#: Repetition evidence per document, for callers that hold a page and not a run. Keyed on
#: the document object's identity and bounded, so a long run cannot grow it without limit.
_FURNITURE_CACHE: dict[int, tuple[frozenset, frozenset]] = {}
_FURNITURE_CACHE_MAX = 8


def _document_furniture_cached(detector, doc) -> tuple[frozenset, frozenset]:
    """This document's repetition evidence, read once.

    The cache holds the DOCUMENT alongside its evidence, not just its ``id``. ``id()``
    is only unique among live objects: a ``fitz.Document`` freed between two calls lets
    CPython hand its address to the next document of the same size, and the cache would
    then answer with ANOTHER document's running headers -- which can only make the
    witness test wrong, in whichever direction that document's furniture happens to lie.
    Keeping the reference makes the key valid by construction, and the bound below keeps
    at most ``_FURNITURE_CACHE_MAX`` documents open on its account.
    """
    key = id(doc)
    hit = _FURNITURE_CACHE.get(key)
    if hit is not None:
        _held, slots, folios = hit
        return slots, folios
    try:
        slots = detector._repeated_text_slots(doc)
        folios = detector._folio_slots(doc, slots)
    except Exception:
        logger.debug("#1156: furniture scan failed for this document", exc_info=True)
        slots, folios = frozenset(), frozenset()
    if len(_FURNITURE_CACHE) >= _FURNITURE_CACHE_MAX:
        _FURNITURE_CACHE.clear()
    _FURNITURE_CACHE[key] = (doc, slots, folios)
    return slots, folios


#: #1156: how far apart two APIs' bounding boxes for the SAME drawn image may be, in
#: points, before they are not the same placement. Measured, not chosen: over 598 pages
#: of 150 corpus PDFs, every page whose drawing order and ``get_image_info`` agreed on
#: the image COUNT also agreed on every bbox to better than 0.5 pt -- there were zero
#: mismatches at that tolerance (``scratch/1156a/image_pairing_probe.py``). It is a float
#: identity tolerance on a geometric equality, not a threshold on the evidence.
_IMAGE_BOX_TOLERANCE_PT = 0.5


def _image_info_for_box(infos: list, drawn: fitz.Rect, page_rect: fitz.Rect) -> dict:
    """The ``get_image_info`` entry describing the image drawn at *drawn*.

    #1156: the opacity test used to pair the Nth image in the DRAWING ORDER with
    ``infos[N]``, an ordering agreement between two different PyMuPDF APIs that nothing
    guaranteed. Measured on 598 pages of 150 corpus PDFs: 25 disagree on the count, every
    one of them with FEWER images in the drawing order than ``get_image_info`` lists, so
    from the first missing one onwards each drawn image was read against another image's
    metadata. (The old code had a second desync of its own: it advanced its counter only
    for images whose box survived clipping to the page, while ``infos`` lists them all.)

    Pairing on geometry removes the assumption. An entry that matches nothing returns
    ``{}``, which ``_image_is_opaque`` reads as NOT opaque -- the fail-closed direction
    for both callers: the page keeps its native check, and the witness test says "no
    independent reading".
    """
    best: dict = {}
    for info in infos:
        box = fitz.Rect(info.get("bbox") or (0, 0, 0, 0))
        if max(abs(a - b) for a, b in zip(tuple(box), tuple(drawn))) <= _IMAGE_BOX_TOLERANCE_PT:
            return info
        # A placement clipped by the page: compare what is actually on the page.
        clipped = box & page_rect
        target = drawn & page_rect
        if (
            not clipped.is_empty
            and not target.is_empty
            and max(abs(a - b) for a, b in zip(tuple(clipped), tuple(target)))
            <= _IMAGE_BOX_TOLERANCE_PT
        ):
            best = info
    return best


def _any_alpha_below_one(text: str | None) -> bool:
    """Does this graphics-state blob declare an alpha below 1?

    #1156 round 2 (r-uben blocker 5): the ONLY place a malformed VALUE is tolerated. A
    non-numeric alpha is "no declared alpha" by the same positive-evidence rule the
    callers use, and it is caught HERE -- around the parsing of a string already in hand
    -- so that a PyMuPDF failure during the document reads, which raises the same
    ``ValueError``, can propagate instead of being swallowed with it.
    """
    # No try here (round 3, r-uben soft 2): ``_ALPHA_RE`` captures
    # ``[0-9]*\.?[0-9]+``, which ``float()`` always accepts, so the catch this function
    # was built around could not be reached by any input -- a guard that cannot fail.
    # What the function IS for survives unchanged: it is the one place that parses an
    # already-fetched string, so the document reads above it can propagate a PyMuPDF
    # failure that raises the very same ``ValueError``.
    return any(float(v) < 1.0 for v in _ALPHA_RE.findall(text or ""))


def page_has_opaque_page_covering_raster(page) -> bool:
    """#1156 round 2: is there an independent PIXEL reading of this page?

    ``source_evidence.page_has_page_covering_raster`` answers "is the page covered by
    images", which an image with alpha 0 satisfies while changing nothing on screen.
    Dropping a check on that basis is how suspicion made verification WEAKER (Astra P1,
    twice). This answers the narrower question the judge actually needs: do opaque
    rasters cover the page, so a reader of the pixels has something to read?

    Round 3 (Argon, stack review -- the same weakening a FOURTH time): coverage plus
    opacity is still not enough. A born-digital table drawn ON TOP of an opaque
    background image satisfies both, so forcing the flag on such a page skipped
    ``verify_native_table`` and a table with two values swapped was accepted. The pixels
    are only an independent reading of text that lies UNDER them, so this asks the same
    positive question ``_has_prior_ocr_layer`` does: is the page's text hidden beneath
    the raster?

    Round 3 (Argon): with EMPTY slots this returned False on any scan carrying a running
    header or a folio -- the page prints a word of its own, and nothing says it is
    furniture -- so those pages re-enabled ``verify_native_table`` against the very layer
    under suspicion. The document's own repetition evidence is read here, once per
    document and cached, exactly as ``detect`` reads it.

    Fails closed to ``False`` -- "no independent witness", which keeps the native check.
    """
    try:
        detector = BornDigitalDetector()
        doc = page.parent
        slots, folios = _document_furniture_cached(detector, doc)
        return detector._has_prior_ocr_layer(page, slots, folios, strict_transparency=True)
    except Exception:
        logger.debug("#1156: opaque-raster test failed; treating as no witness", exc_info=True)
        return False


#: #1156: tiled scans leave sub-point seams between their strips, so a text line
#: crossing one is not uncovered -- it is covered by two tiles that do not quite meet.
#: Each tile is grown by this much before the coverage test.
#:
#: Derivation, bounded from both sides rather than fitted:
#:   * measured gap between adjacent strips on a 29-strip page: ~6e-5 pt (the floats
#:     differ at the 5th decimal: a strip ends at 27.310302734375 and the next begins
#:     at 27.31036376953125). 0.01 pt is two orders of magnitude above that, so every
#:     such seam closes.
#:   * one device pixel at 1200 dpi -- finer than any scan in the corpus -- is 72/1200
#:     = 0.06 pt. 0.01 pt is well under a single pixel at that resolution, so nothing a
#:     reader could see is swallowed.
#:   * bounded from above by a test: a genuine 3 pt gutter with the page's own line in
#:     it must still read as VISIBLE text
#:     (``test_a_visible_line_in_a_gutter_is_not_swallowed_by_the_seam_tolerance``),
#:     and widening this constant to 2 pt fails it.
#: It is a statement about the page's geometry, not a cut tuned on the corpus.
_SEAM_PT = 0.01


def _union_area(boxes: list, clip) -> float:
    """Area of the union of ``boxes`` clipped to ``clip`` (sweep over x, merged y intervals)."""
    rects = []
    for b in boxes:
        r = fitz.Rect(b) & clip
        if not r.is_empty:
            rects.append((r.x0, r.y0, r.x1, r.y1))
    if not rects:
        return 0.0
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    total = 0.0
    for x_lo, x_hi in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= x_lo and r[2] >= x_hi)
        covered = 0.0
        cur_lo = cur_hi = None
        for lo, hi in spans:
            if cur_hi is None or lo > cur_hi:
                if cur_hi is not None:
                    covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        if cur_hi is not None:
            covered += cur_hi - cur_lo
        total += covered * (x_hi - x_lo)
    return total


class BornDigitalDetector:
    """Detect born-digital pages and extract native text from PDFs.

    A page is considered born-digital if it has a text layer that looks like
    genuine authored text rather than a baked-in OCR layer. The detector uses
    multiple signals: text density, character quality, font diversity, and
    the presence/absence of embedded images.
    """

    # Minimum characters for a page to be considered as having meaningful text.
    # A typical academic paper page has 2000-4000 chars. Very short text layers
    # are likely artifacts or watermarks rather than genuine content.
    MIN_CHARS_FOR_TEXT_LAYER = 50

    # Minimum words per page for born-digital classification when text quality is
    # *unknown* (i.e., before quality checks run).  Pages with fewer words than
    # this AND poor quality signals are classified as scanned.
    #
    # For *clean* text (no CID artifacts, low garbage ratio, normal word lengths,
    # at least one proper font), this threshold is NOT enforced — a sparse born-
    # digital page (chapter divider, figure caption, section heading) should be
    # classified as born-digital even with fewer words.  Only the absolute floor
    # MIN_WORDS_SPARSE is enforced for clean text.
    #
    # Basis: 15 was historically calibrated for detecting baked-in OCR layers
    # (garbage OCR tends to produce many single-char "words", so a low absolute
    # count was a useful proxy).  That signal is now captured directly by the
    # quality checks (garbage ratio, word-length distribution, CID artifacts).
    MIN_WORDS_PER_PAGE = 15

    # Absolute minimum words to trust as a real native text layer, even when
    # all quality checks pass.  Below this, the text is too thin to extract
    # meaningful content (single page numbers, watermarks, stray characters).
    #
    # Basis: a figure caption or section heading is "Figure 1." or "Chapter 3"
    # at minimum — at least 2 tokens.  We use 3 to require at minimum a brief
    # phrase (number + noun + adjective) rather than a lone label or watermark.
    # Three words is a loose floor; the quality checks do the real discrimination.
    MIN_WORDS_SPARSE = 3

    # Fraction of page area covered by embedded raster images above which a page
    # is considered image-dominant.  Used to gate the clean-short-text exception
    # (GH-35-FU, consilium decision id 20260615T104828Z-1577):
    #
    # A scanned page + baked-in OCR layer looks indistinguishable from a
    # born-digital figure page with a caption when the text layer is short and
    # clean.  But on a scanned page the raster image covers the ENTIRE page,
    # while on a genuine born-digital figure page the chart/figure occupies a
    # substantial but clearly sub-total fraction (surrounding white-space, caption
    # area, header region all reduce image coverage well below 1.0).
    #
    # The panel converged on ~0.90–0.95.  We use 0.90 as the threshold:
    #   - A full-page scan rendered as a single raster hits ≥ 0.98 (image fills
    #     essentially the whole printable area after margins).
    #   - A born-digital figure page with a chart in the body and a caption at
    #     the top/bottom typically reaches 0.50–0.80 coverage, well below 0.90.
    #   - The margin of 0.10 absorbs scanner over-crop and image-rect rounding
    #     without encroaching on the legitimate figure-page population.
    #
    # Over-correcting (routing to OCR) is the safer direction here: an extra OCR
    # call on a true born-digital page is suboptimal but recoverable; silently
    # skipping OCR on a real scan causes permanent content loss.
    RASTER_DOMINANCE_RATIO = 0.90

    # Maximum ratio of garbage/non-printable characters. Born-digital text is
    # clean; OCR layers on scanned PDFs often contain (cid:XX) references,
    # replacement chars, and control characters.
    MAX_GARBAGE_RATIO = 0.05

    # Maximum ratio of characters that are just spaces. Baked-in OCR on scanned
    # pages often produces text with excessive spacing (one char per glyph with
    # spaces between).
    MAX_SPACE_RATIO = 0.60

    # Minimum average word length. Garbage OCR produces many single-char "words".
    MIN_AVG_WORD_LENGTH = 2.5

    # Maximum average word length. Garbled text can fuse characters into long
    # non-word strings.
    MAX_AVG_WORD_LENGTH = 20.0

    # Encoding-corruption ratio: a born-digital PDF can have a broken font/ToUnicode
    # map that yields VALID characters in wrong positions ("Journal"->"Joumal",
    # "1997"->"(/997)") — invisible to the garbage-char check. Signals: mid-word
    # capitals ("ofFinancial"), slash-for-digit ("(/997)"), run-on words. Calibrated
    # on real pages: clean prose ~0.000, a header-only glitch (Fama-French) ~0.019,
    # pervasive data corruption ~0.095.
    # FLAG threshold: record the page as suspect (visibility) but still trust native.
    ENCODING_CORRUPTION_FLAG = 0.01
    # ESCALATE threshold: native is untrustworthy page-wide -> route to OCR (read the
    # image, not the broken encoding). Set well above the header-only case so a clean
    # body is never sent to a slower/lossier VLM over a few bad header tokens.
    MAX_ENCODING_CORRUPTION = 0.05
    # #136: eaten-leading-digit occurrences that route the page to OCR, as an
    # ABSOLUTE count rather than a density. One is enough: a single "(/997)" is a
    # wrong publication year, which the corpus invariant ranks as worse than a
    # missing one, and no amount of surrounding clean prose makes it less wrong.
    MAX_DIGIT_CORRUPTION_HITS = 1

    def __init__(
        self,
        min_chars: int | None = None,
        min_words: int | None = None,
        max_garbage_ratio: float | None = None,
    ) -> None:
        if min_chars is not None:
            self.MIN_CHARS_FOR_TEXT_LAYER = min_chars
        if min_words is not None:
            self.MIN_WORDS_PER_PAGE = min_words
        if max_garbage_ratio is not None:
            self.MAX_GARBAGE_RATIO = max_garbage_ratio
        #: Report from the most recent symbol-font recovery (#217). ``None``
        #: until a document has been assessed.
        self.last_glyph_repair: GlyphRepairReport | None = None
        # Per-extraction side channels.  They are reset at _assess_page entry
        # and populated by _verify_regions so an assessment cannot inherit a
        # previous page's verifier result.
        self._last_extraction_had_unverifiable: bool = False
        self._last_extraction_failed_ordinals: list[int] = []
        self._last_extraction_table_count: int = 0
        self._last_extraction_region_identities: list[str] = []
        # GH-418 step 1: extract_structured() can be called directly (e.g.
        # test harnesses that exercise it without going through
        # _assess_page first), so this needs a value before that reset ever
        # runs -- gh351/gh372 hit exactly that path and raised AttributeError
        # without this line.
        self._last_extraction_orphan_drops: list[dict] = []
        # GH-790: same gap, same fix, for the GH-195 grid-rejections list --
        # it was reset only in _assess_page, so a standalone extract_structured()
        # call (the identical harness shape that exposed the orphan-drops twin
        # above) raised AttributeError the first time a text-strategy grid was
        # rejected.
        self._last_extraction_grid_rejections: list[dict] = []

    def detect(self, pdf_path: Path | str) -> DocumentAssessment:
        """Analyze all pages of a PDF for born-digital content.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            DocumentAssessment with per-page results.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        pages: list[PageAssessment] = []
        # repair=False: the report is needed here, so recovery is applied
        # explicitly below rather than silently inside the open.
        with open_pdf(pdf_path, repair=False) as doc:
            # #881: the DECLARED count, taken before recovery. Recovery touches
            # pages, which lets MuPDF repair a damaged tree and can shrink
            # ``len(doc)``; iterating the shrunk count would silently omit the
            # lost pages, which would then enter processing with default state.
            declared = len(doc)
            # Page IDENTITY, not just count: if the repair drops a MIDDLE page the
            # survivors shift down, and index i would read another page's text
            # under page i's number. The page-object xref is stable across the
            # repair, so each declared page is looked up by it afterwards.
            xrefs_before = [self._safe_page_xref(doc, i) for i in range(declared)]
            self._recover_symbol_fonts(doc, pdf_path)
            self._read_document_furniture(doc)
            xref_to_index: dict[int, int] | None = None
            if len(doc) != declared:
                xref_to_index = {}
                for j in range(len(doc)):
                    x = self._safe_page_xref(doc, j)
                    if x:
                        xref_to_index.setdefault(x, j)
            for page_idx in range(declared):
                # #881: one page MuPDF cannot load costs that page, not the
                # document. Only the LOAD is guarded -- an error inside
                # ``_assess_page`` is a bug in socr and must stay loud.
                try:
                    source_idx = page_idx
                    if xref_to_index is not None:
                        source_idx = xref_to_index.get(xrefs_before[page_idx], -1)
                        if source_idx < 0:
                            raise IndexError(
                                f"page {page_idx + 1} missing after repair "
                                f"(declared {declared}, {len(doc)} remain)"
                            )
                    page = doc[source_idx]
                except Exception as exc:  # noqa: BLE001 - a damaged page is a finding
                    # Logged so a regression in the binding (an AttributeError, a
                    # TypeError) is distinguishable from genuine MuPDF damage.
                    logger.warning(
                        "page %d could not be loaded from %s: %s: %s",
                        page_idx + 1,
                        pdf_path.name,
                        type(exc).__name__,
                        exc,
                    )
                    logger.debug("page-load traceback", exc_info=True)
                    pages.append(
                        PageAssessment(
                            page_num=page_idx + 1,
                            is_born_digital=False,
                            native_text="",
                            confidence=0.0,
                            load_error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue
                assessment = self._assess_page(page, page_idx + 1)
                pages.append(assessment)

            self._mark_unrecovered_glyphs(pages)

        return DocumentAssessment(path=pdf_path, pages=pages)

    @staticmethod
    def _safe_page_xref(doc, index: int) -> int:
        """The page object's xref, or 0 when it cannot be read (damaged page)."""
        try:
            return int(doc.page_xref(index))
        except Exception:  # noqa: BLE001 - an unreadable page has no identity to keep
            return 0

    def detect_page(self, pdf_path: Path | str, page_num: int) -> PageAssessment:
        """Assess a single page (1-indexed).

        Args:
            pdf_path: Path to the PDF file.
            page_num: 1-indexed page number.

        Returns:
            PageAssessment for the requested page.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # repair=False: the report is needed here, so recovery is applied
        # explicitly below rather than silently inside the open.
        with open_pdf(pdf_path, repair=False) as doc:
            if page_num < 1 or page_num > len(doc):
                raise ValueError(f"Page {page_num} out of range (document has {len(doc)} pages)")
            self._recover_symbol_fonts(doc, pdf_path)
            self._read_document_furniture(doc)
            assessment = self._assess_page(doc[page_num - 1], page_num)
            self._mark_unrecovered_glyphs([assessment])
            return assessment

    def _mark_unrecovered_glyphs(self, pages: list[PageAssessment]) -> None:
        """Propagate the recovery report onto the pages so it can reach output.

        The report is document-level because the missing ToUnicode map is a
        property of the font, not of any one page: a document is either clean or
        comprehensively affected.
        """
        report = self.last_glyph_repair
        if report is None or not report.needs_attention:
            return
        for page in pages:
            page.has_unrecovered_symbol_glyphs = True

    def _recover_symbol_fonts(self, doc: fitz.Document, pdf_path: Path) -> None:
        """Rebuild missing ToUnicode maps before any text is read (#217).

        Must run before the first ``get_text`` on *doc*: an embedded symbol font
        with no ToUnicode makes the text layer hand back the raw byte, so a minus
        sign extracts as ``2`` and ``-0.12`` ships as ``20.12``. Repairing the
        document here fixes every reader downstream at once rather than each
        call site patching text after the fact.

        Never raises: a document that cannot be repaired must still be assessed
        exactly as it was before this existed.
        """
        try:
            report = apply_glyph_recovery(doc, pdf_path)
        except Exception as exc:  # pragma: no cover - defensive
            # Cleared, not left stale: a reused detector would otherwise
            # attribute the previous document's report to this one.
            self.last_glyph_repair = None
            logger.warning("[glyph] %s: recovery failed (%s)", pdf_path.name, exc)
            return

        self.last_glyph_repair = report
        if report.repaired:
            logger.info(
                "[glyph] %s: rebuilt ToUnicode for %d font(s), %d glyph(s)",
                pdf_path.name,
                len(report.repaired_fonts),
                report.mapped_glyph_count,
            )
        # Checked independently of ``repaired``: a document where NOTHING was
        # recoverable attaches no CMap at all, and that is the worst case, not
        # a quiet one.
        if report.needs_attention:
            # Surfaced, not swallowed: these characters are still whatever the
            # extractor produced, so the page is not trustworthy.
            logger.warning(
                "[glyph] %s: %d drawn glyph(s) have no verified mapping and were "
                "left unchanged: %s",
                pdf_path.name,
                len(report.unmapped_glyphs),
                ", ".join(report.unmapped_glyphs),
            )

    @staticmethod
    def _text_blocks(page: fitz.Page) -> list:
        """``page.get_text("dict")["blocks"]``, guarded like every other read.

        Same fallback contract as ``_assess_page`` below: a page whose text
        layer cannot be walked yields no blocks rather than raising out of the
        detector.
        """
        try:
            return page.get_text("dict").get("blocks", [])
        except Exception:
            return []

    @staticmethod
    def _prior_ocr_note(scan_failed: bool) -> str:
        """#1156's note, in ONE wording, for both of its stamping points (#1203)."""
        return (
            "text layer is an earlier OCR reading (hidden under the page raster)"
            + (" (scan failed: unknown)" if scan_failed else "")
            + " -> OCR"
        )

    def _assess_prior_ocr_layer(self, page: fitz.Page) -> tuple[bool, bool]:
        """#1156's drawing-order answer for one page: ``(found, scan_failed)``.

        Factored out of ``_assess_page_signals`` for #1203. That body returns TEN times
        before it reached this check, and each of those returns is a born-digital
        rejection -- so a page rejected for another reason recorded no answer at all, and
        lost the mark, the sidecar retention, the document bucket and both meter lanes.
        Measured on THIS tree, before and after (``scratch/1203/``): 307 of the 355
        unflagged pages the 455-PDF Fed census recorded gain the flag (~3,960 of the
        5,870-PDF corpus at the census's x12.9), and 80 pages of the corpus probe set --
        which is the count the issue reports. Zero in the other direction and zero routing
        changes.

        Round 1 correction (Argon P1, r-uben should-fix 2): "zero pages change what they
        SHIP" was WRONG, and so was the reason given for it. Most native floors sit inside
        ``manifest.py``'s ``if p.is_born_digital and p.native_text`` branch, which these
        pages satisfy neither half of -- but ``UNVERIFIABLE_TABLE_SCANNED`` (~4246) is
        reached by ``not p.is_born_digital and scanned_table_evidence_failed``, i.e. on
        exactly these pages, and #649's ``native_prose_floor_text`` shipped the earlier OCR
        run's own paragraphs from there. That is now gated on ``prior_ocr_layer_found``,
        so such a page falls to its marker plus page image and the layer stays retained,
        unshipped. See ``docs/log/2026-10-18_1203-early-returns.md``.

        Called ONCE per page, from ``_assess_page``, which is the stamping point every
        early return already passes through.
        """
        try:
            return (
                self._has_prior_ocr_layer(
                    page,
                    getattr(self, "_repeated_slots", frozenset()),
                    getattr(self, "_doc_folio_slots", frozenset()),
                ),
                False,
            )
        except Exception:
            # Fail towards suspicion: an unreadable page is never evidence of trust.
            logger.warning("#1156: prior-OCR-layer scan failed", exc_info=True)
            return (False, True)

    def _retained_layer_text(self, page: fitz.Page) -> str:
        """The page's own text layer, cleaned exactly as ``_assess_page_signals`` cleans it.

        Same extraction and same boundary clean as the native reading, so Part B
        re-finalizes from one representation whichever return the page took. Guarded like
        every other ``get_text`` in this module: an unreadable layer retains nothing
        rather than raising out of the detector.
        """
        try:
            raw, _zw, _spaces = clean_native_text(self._native_projection_text(page))
        except Exception:
            logger.warning("#1203: the prior-OCR layer could not be retained", exc_info=True)
            return ""
        return raw

    def _native_projection_text(self, page: fitz.Page) -> str:
        """Use the projection already built for this assessment, when available."""
        try:
            projection = self._native_projection_for(page)
        except Exception:
            logger.debug("native text projection failed; using source text", exc_info=True)
            return page.get_text("text")
        if projection is None:
            return page.get_text("text")
        return native_page_text(page, projection=projection)

    def _native_projection_for(
        self, page: fitz.Page, *, has_tables: bool | None = None
    ) -> NativePageProjection | None:
        """Return this page's cached projection or build it once for direct calls."""
        projection = getattr(self, "_native_projection_this_page", None)
        same_page = getattr(self, "_native_projection_page_ref", None) is page
        same_table_hint = (
            has_tables is None or getattr(self, "_native_projection_has_tables", None) == has_tables
        )
        if same_page and same_table_hint:
            if getattr(self, "_native_projection_failed", False):
                return None
            return projection
        self._native_projection_page_ref = page
        self._native_projection_has_tables = has_tables
        self._native_projection_this_page = None
        self._native_projection_failed = False
        try:
            projection = native_page_projection(page, has_tables=has_tables)
            self._native_projection_this_page = projection
        except Exception:
            self._native_projection_failed = True
            raise
        return projection

    def _safe_native_projection_for(
        self, page: fitz.Page, *, has_tables: bool | None = None
    ) -> NativePageProjection | None:
        """Return a projection when available; extraction can fall back to source text."""
        try:
            return self._native_projection_for(page, has_tables=has_tables)
        except Exception:
            logger.debug("native text projection failed; using source text", exc_info=True)
            return None

    def _clear_native_projection_cache(self) -> None:
        """Drop page references once an assessment finishes or before one starts."""
        self._native_projection_this_page = None
        self._native_projection_page_ref = None
        self._native_projection_has_tables = None
        self._native_projection_failed = False

    def _native_projection_with_links(
        self, page: fitz.Page, links: list, projection: NativePageProjection
    ) -> str:
        """Emit projection lines in geometry order and resolve each line's links locally."""
        blocks = page.get_text("dict").get("blocks", [])
        text_blocks = [block for block in blocks if block.get("type", 0) == 0]
        rendered = []
        for entry in projection.lines:
            block_index, line_index = entry[2], entry[6]
            if block_index >= len(text_blocks):
                rendered.append(entry[0])
                continue
            block_lines = text_blocks[block_index].get("lines", [])
            if line_index >= len(block_lines):
                rendered.append(entry[0])
                continue
            spans = block_lines[line_index].get("spans", [])
            repair = projection.repairs.get((block_index, line_index))
            expected_source = repair[0] if repair else entry[0]
            actual_source = "".join(span.get("text", "") for span in spans)
            if actual_source != expected_source:
                rendered.append(entry[0])
                continue
            repaired_spans = _spans_with_repair(spans, repair)
            line = _line_text(repaired_spans, links).strip()
            rendered.append(line if line else entry[0])
        return "\n".join(rendered)

    def _own_layer_drop_reference(self, page: fitz.Page) -> str:
        """#1218: the table-row numbers the page's layer owes a reading.

        Computed ONCE per page from ``tables.layer_body.drop_reference_from_page``, with the
        document's repeated and folio slots the detector already holds
        (``_read_document_furniture``). Guarded like
        ``_retained_layer_text``: a failure returns ``""``, logged.

        An EMPTY reference means NOT CHECKED, never "zero dropped": the drop clause emits
        nothing and records nothing for it, so a page whose layer could not be classified is
        indistinguishable from one with no table rows, and neither is marked.
        """
        try:
            from socr.tables.layer_body import drop_reference_from_page

            ref = drop_reference_from_page(
                page,
                repeated_slots=getattr(self, "_repeated_slots", frozenset()),
                folio_slots=getattr(self, "_doc_folio_slots", frozenset()),
            )
            return ref.text or ""
        except Exception:
            logger.warning("#1218: the layer's table-row numbers could not be read", exc_info=True)
            return ""

    def _own_layer_word_reference(self, page: fitz.Page) -> tuple[str, str]:
        """#1294: the words the page's layer owes a shipped page, and its figure words.

        From ``tables.layer_words.word_reference_from_page`` with the document's repeated and
        folio slots (``_read_document_furniture``). Guarded like
        ``_own_layer_drop_reference``: a failure returns ``("", "")``, logged, which the words
        clause reads as "not checked".
        """
        try:
            from socr.tables.layer_words import word_reference_from_page

            ref = word_reference_from_page(
                page,
                repeated_slots=getattr(self, "_repeated_slots", frozenset()),
                folio_slots=getattr(self, "_doc_folio_slots", frozenset()),
            )
            return ref.text or "", ref.figure_text or ""
        except Exception:
            logger.warning("#1294: the layer's words could not be read", exc_info=True)
            return "", ""

    def _painted_layer_text(self, page: fitz.Page) -> str | None:
        """#1306: the page's painted glyphs, or ``None`` when they could not be read.

        The page's text read with ``TEXT_IGNORE_ACTUALTEXT`` (the glyphs the content stream
        draws, not the replacement text a tagged PDF attaches to them: the Fed's hidden
        footnote wrapper is such replacement text) and clipped to the page, minus spans whose
        alpha is 0 (fully transparent text) or that have neither the filled nor the stroked
        ``char_flags`` bit (render mode 3 at any opacity). Not
        ``get_texttrace``: on PyMuPDF 1.27.2 it corrupts a refcount and kills the interpreter
        after a few hundred pages of the Fed corpus. A failure returns ``None``, logged: the
        caller keeps what it cannot show is hidden.
        """
        try:
            from socr.core.damaged_layer import painted_form

            flags = (
                fitz.TEXT_PRESERVE_LIGATURES
                | fitz.TEXT_PRESERVE_WHITESPACE
                | fitz.TEXT_MEDIABOX_CLIP
                | fitz.TEXT_IGNORE_ACTUALTEXT
            )
            chars: list[str] = []
            for block in page.get_text("dict", flags=flags)["blocks"]:
                for line in block.get("lines", ()):
                    for span in line["spans"]:
                        # alpha is opacity; the filled / stroked bits say the glyph is
                        # inked at all (render mode 3 has neither, at any opacity).
                        inked = span.get("char_flags", _INKED_FLAGS) & _INKED_FLAGS
                        if span.get("alpha", 255) and inked:
                            chars.append(span["text"])
            return painted_form(" ".join(chars))
        except Exception:
            logger.warning("#1306: the page's painted glyphs could not be read", exc_info=True)
            return None

    def _assess_page(self, page: fitz.Page, page_num: int) -> PageAssessment:
        """Assess a page and always release the per-page projection cache."""
        self._clear_native_projection_cache()
        try:
            return self._assess_page_impl(page, page_num)
        finally:
            self._clear_native_projection_cache()

    def _assess_page_impl(self, page: fitz.Page, page_num: int) -> PageAssessment:
        """Assess a page and stamp its dominant text direction onto the result.

        ``_assess_page_signals`` has multiple early returns (encoding failures,
        image-only pages, etc.), so the direction is computed once here and
        stamped onto whichever ``PageAssessment`` comes back — a single stamping
        point that survives every early return of the signals body, rather than
        threading the computation through 11 separate return sites.

        The extraction is guarded because this call now runs *before*
        ``_assess_page_signals``, whose body already tolerates damaged pages
        (encoding failures, unreadable text layers). Unguarded, a page that used
        to degrade into a low-confidence assessment would instead raise out of
        the detector. Every other ``get_text`` call in this module is wrapped the
        same way. The fallback is ``_HORIZONTAL``, matching the
        absence-of-evidence precedent (#145): no directional evidence must not
        route a page as rotated.
        """
        # TR-3/GH-371: reset extraction side channels before any page-specific
        # work, including pages that take an early return and never call
        # extract_structured/_verify_regions.
        self._last_extraction_had_unverifiable = False
        self._last_extraction_failed_ordinals = []
        self._last_extraction_table_count = 0
        self._last_extraction_region_identities = []
        # GH-520 (cubic P2 on #570): find_tables() runs ONCE per page. Stamping
        # the new fields from a second call left `has_tables` and
        # `detected_table_count` produced by two invocations whose agreement
        # rested on PyMuPDF's per-page caching -- a claim of "cannot disagree"
        # that the code did not actually make good on, plus a second full
        # detection pass on the hot path of every page in the corpus.
        self._detected_regions_this_page = self._detect_table_regions(page)
        try:
            self._native_projection_for(page, has_tables=bool(self._detected_regions_this_page[0]))
        except Exception:
            logger.debug("native text projection failed; keeping the source layer", exc_info=True)
        # #1203: computed HERE, before the signals body, because that body returns ten
        # times before its own #1156 check and a page rejected early recorded nothing.
        prior_ocr = self._assess_prior_ocr_layer(page)
        numeric_defects = detect_native_numeric_defects(page)

        try:
            blocks = page.get_text("dict").get("blocks", [])
        except Exception:
            blocks = []
        direction = dominant_text_direction(blocks)
        # Handed over on a side channel the body CONSUMES at its top, so a direct caller
        # of ``_assess_page_signals`` can never be answered from the previous page's
        # value. Set on the line BEFORE the call (Argon, diff review): anything that can
        # raise between the two leaves the value on ``self`` for the next caller, and
        # ``dominant_text_direction`` above is not inside the guard.
        self._prior_ocr_this_page = prior_ocr
        self._numeric_defects_this_page = numeric_defects
        assessment = self._assess_page_signals(page, page_num, direction)
        assessment.dominant_text_direction = direction
        projection = self._native_projection_this_page
        if projection is not None and (
            projection.repairs
            or projection.reordered
            or projection.unresolved_candidates
            or projection.reorder_aborted
        ):
            assessment.notes.append(
                "native projection: "
                f"repaired_lines={len(projection.repairs)}, "
                f"reordered_columns={projection.reordered}, "
                f"unresolved_decimal_lines={len(projection.unresolved_candidates)}, "
                f"reorder_aborted={projection.reorder_aborted}"
            )
        assessment.native_numeric_defects = numeric_defects.to_dicts()
        assessment.native_numeric_defect_scan_failed = numeric_defects.scan_failed
        if projection is not None and projection.unresolved_candidates:
            assessment.native_numeric_defects.extend(
                asdict(
                    NativeNumericDefect(
                        code="unresolved_spaced_decimal",
                        disposition="unresolved",
                        locator=f"decimal_candidate:{index}",
                        detail=f"Unresolved spaced decimal candidate: {line!r}",
                    )
                )
                for index, line in enumerate(projection.unresolved_candidates, start=1)
            )
        if has_unresolved_native_numeric_defect(assessment):
            assessment.layer_refused_for_shape_alone = False
            if assessment.is_born_digital:
                assessment.needs_ocr_enhancement = True
            defect_codes = sorted(
                {
                    d["code"]
                    for d in assessment.native_numeric_defects
                    if isinstance(d, dict) and d.get("code")
                }
            )
            assessment.notes.append(
                "Native numeric defect scan failed"
                if numeric_defects.scan_failed
                else "Unresolved native numeric defects: " + ", ".join(defect_codes)
            )
        # #1203: stamped for EVERY return site, the same single-stamping-point discipline
        # the direction and the GH-520 counts use below. Idempotent on the born-digital
        # path, which read the same pair from the side channel above.
        #
        # ``is_born_digital`` discriminates the early returns exactly: the ONLY
        # ``PageAssessment`` built with ``is_born_digital=True`` is the final return of
        # ``_assess_page_signals``, which is also the only site that appends the note.
        assessment.prior_ocr_layer, assessment.prior_ocr_layer_scan_failed = prior_ocr
        if (prior_ocr[0] or prior_ocr[1]) and not assessment.is_born_digital:
            assessment.notes.append(self._prior_ocr_note(prior_ocr[1]))
        # The retention. ``native_text`` is empty on a rejected page BY DESIGN -- the
        # layer is not trusted -- so Part A's sidecar retention had nothing to write
        # there, and Part B could not re-finalize these pages without re-running
        # detection. Gated on the native reading being ABSENT, which keeps every sidecar
        # Part A already writes byte-identical.
        #
        # NOT widened to the sidecar's four-flag union (Argon, design review): #961's two
        # keys are computed in the same stretch of the signals body as #1156's, AFTER all
        # ten early returns, so they are provably False on every page that reaches here
        # with no native text. Including them would be a guard that cannot fail.
        if not assessment.native_text and (
            assessment.prior_ocr_layer or assessment.prior_ocr_layer_scan_failed
        ):
            assessment.prior_ocr_layer_text = self._retained_layer_text(page)
        # #1185: every page, so a model reading can be checked against the page's own
        # characters whichever return the signals body took.
        assessment.own_layer_text = self._retained_layer_text(page)
        if assessment.is_born_digital and assessment.native_text:
            assessment.native_paragraphs = page_paragraphs(
                page, projection=self._native_projection_this_page
            )
        assessment.native_table_unverifiable_ordinals = list(self._last_extraction_failed_ordinals)
        assessment.native_table_region_count = self._last_extraction_table_count
        assessment.native_table_region_identities = list(self._last_extraction_region_identities)
        # GH-520: stamped here for the same reason the direction is -- the
        # signals body has 11 return sites and a detection signal missing from
        # one of them is a silent zero, which a consumer reads as "no tables".
        detected_count, detected_bboxes = self._detected_regions_this_page
        assessment.detected_table_count = detected_count
        assessment.detected_table_bboxes = list(detected_bboxes)
        assessment.own_layer_drop_reference = self._own_layer_drop_reference(page)
        (
            assessment.own_layer_word_reference,
            assessment.own_layer_figure_words,
        ) = self._own_layer_word_reference(page)
        assessment.painted_layer_text = self._painted_layer_text(page)
        # #1144 round 4: the page's /Rotate value, needed by the prose-recovery
        # floor. ``get_text("words")`` reports UNROTATED coordinates while
        # ``find_tables()`` reports rotated ones, so on a /Rotate 90 page the two
        # cannot be compared and the box rule silently matches nothing. Stamped
        # here with the other detection signals rather than re-derived, for the
        # reason the comment above gives.
        try:
            assessment.page_rotation = int(getattr(page, "rotation", 0) or 0)
        except (TypeError, ValueError):
            assessment.page_rotation = 0
        if text_direction_is_rotated(direction):
            assessment.notes.append(f"rotated text direction {direction}")
        return assessment

    def _layer_glyphs_are_undamaged(self, page: fitz.Page, raw_text: str | None = None) -> bool:
        """#1270 (review): no glyph-level damage signal fires on this page's layer, and the
        scans that look for it ran. Used by :meth:`_shape_refusal_layer_is_clean`.

        The early returns of ``_assess_page_signals`` skip the garbled-math scan and the
        corrupt-math count. Any one of the signals, or a scan that raised, answers False
        (fail closed).
        """
        try:
            if raw_text is None:
                raw_text, _zw, _sp = clean_native_text(self._native_projection_text(page))
            if self._garbage_ratio(raw_text) > self.MAX_GARBAGE_RATIO:
                return False
            if "\ufffd" in raw_text:
                return False
            # ANY mojibake glyph, not the page-level floor ``_detect_corrupt_math`` applies:
            # one eaten sign is a wrong number on a page with two.
            if corrupt_math_glyph_count(raw_text) > 0:
                return False
            return not detect_garbled_math(page, raw_text).fired
        except Exception:
            logger.warning("#1270: layer glyph-damage scan failed", exc_info=True)
            return False

    def _shape_refusal_layer_is_clean(
        self,
        page: fitz.Page,
        raw_text: str,
        prior_ocr: tuple[bool, bool],
        direction: tuple[float, float] = (0.0, 0.0),
        numeric_defects: NativeNumericDefectReport | None = None,
    ) -> bool:
        """#1270 class 3: after a SHAPE refusal, did every check the refusal skipped pass?

        ``_assess_page_signals`` returns early for a shape reason, before #961's invisible-text
        scan, the digit and encoding corruption counts, the minus-as-digit and control-byte
        scans, and the prior-OCR answer a page that reaches the end gets. Treating the
        refusal itself as proof the layer is fine would re-open PR #1219: an earlier OCR run's
        layer, or one with an eaten digit, would "confirm" a model reading. So this runs them
        all, with the thresholds the born-digital path uses, and any doubt (a scan that raised
        included) answers False.

        The checks the early return also skipped and that this adds on top (review of PR #1325):
        raster dominance (GH-35-FU), a page with no font, and the glyph-level damage scan
        (:meth:`_layer_glyphs_are_undamaged`: #960 garbled math incl. private-use glyphs, any
        font-map mojibake glyph, U+FFFD).

        The ``native_glyph`` flags a document-level repair pass sets later
        (``has_unrecovered_symbol_glyphs``) are read by the verdict from the page state, as
        for every page, and need no repeat here.
        """
        try:
            if prior_ocr[0] or prior_ocr[1]:
                return False
            projection = getattr(self, "_native_projection_this_page", None)
            if projection is not None and projection.unresolved_candidates:
                return False
            if numeric_defects is None:
                numeric_defects = detect_native_numeric_defects(page)
            if numeric_defects.has_unresolved or numeric_defects.scan_failed:
                return False
            # A scan is a raster that fills the page and a layer baked over it (GH-35-FU): the
            # layer is an earlier OCR's, whatever its shape.
            if self._raster_coverage(page) >= self.RASTER_DOMINANCE_RATIO:
                return False
            # No font at all: no real text layer (the ``text_layer_is_clean`` condition).
            if self._count_fonts(page) == 0:
                return False
            if not self._layer_glyphs_are_undamaged(page, raw_text):
                return False
            if re.search(r"\(cid:\d+\)", raw_text):
                return False
            if self._garbage_ratio(raw_text) > self.MAX_GARBAGE_RATIO:
                return False
            if count_digit_corruption(raw_text) >= self.MAX_DIGIT_CORRUPTION_HITS:
                return False
            # ENCODING_CORRUPTION_FLAG, not MAX_ENCODING_CORRUPTION: the verdict words a layer over
            # the flag as damaged (``has_encoding_hygiene_suspect``), so "not found damaged" must
            # use the same line.
            if self._encoding_corruption_ratio(raw_text) > self.ENCODING_CORRUPTION_FLAG:
                return False
            # #263: a rotated layer whose lines are pieces of one run is character confetti.
            if text_direction_is_rotated(direction) and rotated_text_is_shredded(
                self._text_blocks(page), direction
            ):
                return False
            if self._has_invisible_text_over_raster(page):
                return False
            if "2" in raw_text and count_minus_as_digit_hits(page):
                return False
            return not count_control_byte_before_digit_hits(raw_text)
        except Exception:
            # Fail closed: an unreadable page is "unknown", not "clean".
            logger.warning("#1270: shape-refusal layer scan failed", exc_info=True)
            return False

    def _assess_page_signals(
        self, page: fitz.Page, page_num: int, direction: tuple[float, float]
    ) -> PageAssessment:
        """Assess whether a single page is born-digital.

        Uses multiple signals to distinguish genuine born-digital text from
        low-quality baked-in OCR layers.
        """
        notes: list[str] = []

        # #1203: #1156's answer is computed in ``_assess_page``, before this body runs,
        # and handed over on a side channel that is CONSUMED HERE -- at the top, ahead of
        # every early return, because an early return would otherwise leave the value in
        # place for the NEXT caller to be answered from (a direct call after a rejected
        # page read True off it; pinned by
        # ``test_a_direct_signals_call_is_never_answered_from_the_previous_page``). A
        # caller that did not come through ``_assess_page`` gets a fresh call, so the
        # predicate still runs exactly once per page either way.
        prior_ocr = self.__dict__.pop("_prior_ocr_this_page", None)
        numeric_defects = self.__dict__.pop("_numeric_defects_this_page", None)
        if prior_ocr is None:
            prior_ocr = self._assess_prior_ocr_layer(page)

        # Extract raw text from the PDF text layer, then clean it at the boundary:
        # native text never passes through OutputNormalizer, so publisher-injected
        # zero-width spaces / soft hyphens / exotic spaces must be removed here or
        # they ship verbatim (broken search, unreadable math). PUA glyphs survive
        # the clean and are detected separately as a math-glyph-loss signal.
        raw_text = self._native_projection_text(page)
        raw_text, _zw_stripped, _spaces_normalized = clean_native_text(raw_text)
        pua_count = count_pua_chars(raw_text)
        # #1270: ``pua_count`` is every private-use codepoint, font-blind: a Wingdings or
        # SymbolMT list bullet (U+F0B7, U+F0A7, U+F074, U+F06E) counts as one. The flag stays
        # font-blind too (routing and the maths accounting read it); ``private_use_bullets_only``
        # below says when no private-use codepoint is in a maths-font span, and the VERDICT then
        # rewords the mark (it is never lifted: text-layer evidence cannot certify the page).
        has_unmapped_math_glyphs = pua_count > 0
        char_count = len(raw_text)
        words = raw_text.split()
        word_count = len(words)

        # Count distinct fonts used on the page
        font_count = self._count_fonts(page)

        # Check for embedded images (raster content)
        has_images = self._has_images(page)

        # Detect structured content types
        has_tables = self._detect_tables(page)
        has_figures = has_images  # figures = embedded raster images
        has_corrupt_math = self._detect_corrupt_math(raw_text)
        # #140: the font-metadata signal alone, kept separate from the
        # `has_equations` union below. `_detect_equations`'s raw-LaTeX-string
        # fallback and `has_corrupt_math` are NOT the "extraction mangles this"
        # damage class `_detect_math_fonts` documents (subscripts flatten,
        # Greek letters drop, reading order breaks) -- a page whose only
        # equation signal is one of those two extracts fine, so gating the
        # #140 audit on the umbrella flag flagged pages that were never
        # lossy (regressed #269's "equation-only pages ship unaffected by S1").
        has_math_font_typesetting = self._detect_math_fonts(page)
        has_equations = (
            has_math_font_typesetting or self._detect_equations(raw_text) or has_corrupt_math
        )

        # --- Decision logic ---

        # No text layer at all: definitely scanned.  This is a hard gate — fewer
        # than MIN_CHARS_FOR_TEXT_LAYER characters means there is not enough
        # content to be useful even if the few chars are perfectly clean.
        if char_count < self.MIN_CHARS_FOR_TEXT_LAYER:
            notes.append(
                f"insufficient text layer ({char_count} chars < {self.MIN_CHARS_FOR_TEXT_LAYER})"
            )
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.95,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
                layer_refused_for_shape_alone=self._shape_refusal_layer_is_clean(
                    page, raw_text, prior_ocr, direction, numeric_defects
                ),
            )

        # Compute text quality signals before the word-count check so that
        # "short but clean" (sparse born-digital pages: figure captions, chapter
        # headings, section dividers) can be rescued from the word-count gate.
        # All quality signals below are still checked regardless of word count.
        garbage_ratio = self._garbage_ratio(raw_text)
        space_ratio = raw_text.count(" ") / max(len(raw_text), 1)
        avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
        has_cid = bool(re.search(r"\(cid:\d+\)", raw_text))

        # A text layer is "clean" when ALL of the following hold:
        #   - no CID font-mapping artifacts (definitive sign of broken font map)
        #   - low garbage-character ratio (baked-in OCR on scans tends to be noisy)
        #   - normal average word length (garbled text fuses or fragments tokens)
        #   - at least one embedded font (pages with no fonts have no real text layer)
        #
        # Clean short text on a page with proper fonts is a genuine native layer
        # (figure caption, section heading, sparse table).  Such pages must NOT be
        # classified as scanned solely because they have fewer than MIN_WORDS_PER_PAGE
        # words — that would route them to OCR and potentially degrade the output.
        text_layer_is_clean = (
            not has_cid
            and garbage_ratio <= self.MAX_GARBAGE_RATIO
            and self.MIN_AVG_WORD_LENGTH <= avg_word_len <= self.MAX_AVG_WORD_LENGTH
            and font_count > 0
        )

        # Word-count gate.  Enforced unconditionally only when the text layer is
        # dirty (quality signals indicate baked-in OCR or no real layer).  When the
        # text is clean, only the absolute floor MIN_WORDS_SPARSE is applied — this
        # catches lone watermarks or page-number stubs that would extract as a single
        # token, not sparse-but-real content.
        if word_count < self.MIN_WORDS_PER_PAGE:
            if not text_layer_is_clean or word_count < self.MIN_WORDS_SPARSE:
                notes.append(
                    f"too few words ({word_count} < {self.MIN_WORDS_PER_PAGE})"
                    + ("" if text_layer_is_clean else "; dirty text layer")
                )
                return PageAssessment(
                    page_num=page_num,
                    is_born_digital=False,
                    native_text="",
                    confidence=0.85,
                    char_count=char_count,
                    word_count=word_count,
                    font_count=font_count,
                    has_images=has_images,
                    has_tables=has_tables,
                    has_figures=has_figures,
                    has_equations=has_equations,
                    has_math_font_typesetting=has_math_font_typesetting,
                    notes=notes,
                )

            # Clean short text — but gate the pass-through by raster coverage.
            # A scanned page with a baked-in OCR caption is INDISTINGUISHABLE from
            # a born-digital figure page via text quality alone.  However, a scan
            # always fills nearly the full page with a raster image, while a genuine
            # born-digital figure page has the chart occupying a sub-total fraction
            # of the page area (caption, header, and white-space reduce coverage).
            # If the page is image-dominant (raster coverage >= RASTER_DOMINANCE_RATIO),
            # route to OCR to prevent permanent content loss on real scans.
            # Non-image-dominant sparse-but-clean pages still classify born-digital.
            # GH-35-FU | consilium decision id 20260615T104828Z-1577
            raster_cov = self._raster_coverage(page)
            if raster_cov >= self.RASTER_DOMINANCE_RATIO:
                notes.append(
                    f"sparse native layer ({word_count} words); image-dominant page "
                    f"({raster_cov:.1%} raster coverage >= {self.RASTER_DOMINANCE_RATIO:.0%} "
                    "threshold) — routing to OCR to avoid baked-in-OCR false-positive (GH-35-FU)"
                )
                return PageAssessment(
                    page_num=page_num,
                    is_born_digital=False,
                    native_text="",
                    confidence=0.85,
                    char_count=char_count,
                    word_count=word_count,
                    font_count=font_count,
                    has_images=has_images,
                    has_tables=has_tables,
                    has_figures=has_figures,
                    has_equations=has_equations,
                    has_math_font_typesetting=has_math_font_typesetting,
                    notes=notes,
                )

            # Clean short text on a non-image-dominant page: pass through to
            # born-digital path with a note so the audit log can surface it.
            notes.append(
                f"sparse native layer ({word_count} words); clean text, "
                f"raster coverage {raster_cov:.1%} < {self.RASTER_DOMINANCE_RATIO:.0%}, "
                "classifying as born-digital"
            )

        # CID artifacts: definitive sign of broken font mapping on scanned PDF
        if has_cid:
            notes.append("CID font mapping artifacts detected")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.95,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
            )

        # High garbage ratio: likely baked-in OCR with garbled output
        if garbage_ratio > self.MAX_GARBAGE_RATIO:
            notes.append(f"high garbage ratio ({garbage_ratio:.1%})")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.80,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
            )

        # Excessive spacing: baked-in OCR often spaces out individual chars
        if space_ratio > self.MAX_SPACE_RATIO:
            notes.append(f"excessive spacing ({space_ratio:.1%})")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.75,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
                layer_refused_for_shape_alone=self._shape_refusal_layer_is_clean(
                    page, raw_text, prior_ocr, direction, numeric_defects
                ),
                # The checks below this return would have passed: spacing is the only doubt.
                refused_for_spacing_alone=(
                    self.MIN_AVG_WORD_LENGTH <= avg_word_len <= self.MAX_AVG_WORD_LENGTH
                    and count_digit_corruption(raw_text) < self.MAX_DIGIT_CORRUPTION_HITS
                    and self._encoding_corruption_ratio(raw_text) <= self.MAX_ENCODING_CORRUPTION
                ),
            )

        # Abnormal word lengths: garbled text fuses or fragments words
        if avg_word_len < self.MIN_AVG_WORD_LENGTH:
            notes.append(f"avg word length too short ({avg_word_len:.1f})")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.70,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
                layer_refused_for_shape_alone=self._shape_refusal_layer_is_clean(
                    page, raw_text, prior_ocr, direction, numeric_defects
                ),
            )

        if avg_word_len > self.MAX_AVG_WORD_LENGTH:
            notes.append(f"avg word length too long ({avg_word_len:.1f})")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.70,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
                layer_refused_for_shape_alone=self._shape_refusal_layer_is_clean(
                    page, raw_text, prior_ocr, direction, numeric_defects
                ),
            )

        # Encoding corruption: a broken font/ToUnicode map yields valid characters
        # in wrong positions, invisible to the garbage-char check. Pervasive
        # corruption means the text layer can't be trusted page-wide -> read the
        # image instead. (Mild, header-only glitches are flagged below, not escalated.)
        encoding_corruption = self._encoding_corruption_ratio(raw_text)
        # #136: eaten-leading-digit corruption is a WRONG NUMBER, not a hygiene
        # defect, so it is gated on absolute count and routed to OCR at the first
        # occurrence — the same remedy as pervasive corruption below, for the same
        # reason: OCR RECOVERS the true digit instead of merely confessing that one
        # was lost. Ratio gating cannot serve this class; the identical damage
        # scores 3% on a references page and 0.75% on a long prose page, and the
        # second ships under the flag floor with no signal at all.
        #
        # A false positive costs one extra OCR pass on a page (spend); a false
        # negative ships a wrong citation year as SUCCESS. For a citation corpus
        # that asymmetry justifies erring hot.
        digit_corruption = count_digit_corruption(raw_text)
        if digit_corruption >= self.MAX_DIGIT_CORRUPTION_HITS:
            notes.append(
                f"text-layer digit corruption ({digit_corruption} eaten-digit "
                "occurrence(s), e.g. '(/997)' for '(1997)') -> OCR"
            )
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.75,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
            )
        if encoding_corruption > self.MAX_ENCODING_CORRUPTION:
            notes.append(f"text-layer encoding corrupted ({encoding_corruption:.1%}) -> OCR")
            return PageAssessment(
                page_num=page_num,
                is_born_digital=False,
                native_text="",
                confidence=0.75,
                char_count=char_count,
                word_count=word_count,
                font_count=font_count,
                has_images=has_images,
                has_tables=has_tables,
                has_figures=has_figures,
                has_equations=has_equations,
                has_math_font_typesetting=has_math_font_typesetting,
                notes=notes,
            )

        # --- All checks passed: page is born-digital ---

        # Compute confidence based on signal strength
        confidence = self._compute_confidence(
            char_count=char_count,
            word_count=word_count,
            garbage_ratio=garbage_ratio,
            space_ratio=space_ratio,
            avg_word_len=avg_word_len,
            font_count=font_count,
            has_images=has_images,
        )

        # Complex content is metadata, not a routing decision. Clean native
        # tables are extracted from the PDF text layer, figures are handled by
        # the figure pass, and clean equations should not force whole-page OCR.
        # Only evidence that the native layer itself is deficient should request
        # enhancement.
        has_complex_content = has_tables or has_figures or has_equations
        needs_ocr_enhancement = has_corrupt_math

        # #913: a minus read as "2" survives #217's repair on some fonts and ships as a
        # different positive number. Route the page to a model read. "2" must occur in
        # the text for a hit to exist, so the span walk is skipped on pages without one.
        minus_as_digit_hits = 0
        minus_as_digit_scan_failed = False
        if "2" in raw_text:
            try:
                minus_as_digit_hits = count_minus_as_digit_hits(page)
            except Exception:
                # Fail closed: an unreadable span walk is "unknown", not "clean".
                logger.warning("#913: minus-as-digit scan failed", exc_info=True)
                minus_as_digit_scan_failed = True
        if minus_as_digit_hits or minus_as_digit_scan_failed:
            needs_ocr_enhancement = True
            notes.append(
                f"{minus_as_digit_hits} minus sign(s) extracted as the digit 2"
                + (" (scan failed: unknown)" if minus_as_digit_scan_failed else "")
                + " -> OCR"
            )

        # #990: a control byte where the PDF prints a minus (or another symbol) ships as an
        # invisible character, so a negative number reads as positive. Same route as #913.
        control_byte_digit_hits = 0
        control_byte_scan_failed = False
        try:
            control_byte_digit_hits = count_control_byte_before_digit_hits(raw_text)
        except Exception:
            logger.warning("#990: control-byte scan failed", exc_info=True)
            control_byte_scan_failed = True
        if control_byte_digit_hits or control_byte_scan_failed:
            needs_ocr_enhancement = True
            notes.append(
                f"{control_byte_digit_hits} control character(s) before a digit"
                + (" (scan failed: unknown)" if control_byte_scan_failed else "")
                + " -> OCR"
            )

        # #961: a scan whose old OCR text layer is invisible (render mode 3) over a page-sized
        # raster is not born-digital; its text is a past OCR run's, shipped verbatim.
        invisible_text_over_raster = False
        invisible_text_scan_failed = False
        try:
            invisible_text_over_raster = self._has_invisible_text_over_raster(page)
        except Exception:
            # Fail closed: an unreadable page is "unknown", not "clean".
            logger.warning("#961: invisible-text scan failed", exc_info=True)
            invisible_text_scan_failed = True
        if invisible_text_over_raster or invisible_text_scan_failed:
            needs_ocr_enhancement = True
            notes.append(
                "invisible text layer over a full-page raster (scan with baked-in OCR)"
                + (" (scan failed: unknown)" if invisible_text_scan_failed else "")
                + " -> OCR"
            )

        # #1156: the same family read from the drawing order, which also sees a layer
        # painted OVER by the raster (render mode 0) and a scan stored as strips. The page
        # is routed to a model: the owner's ruling is "re-read, and withhold the layer only
        # if the reading is rejected", so the page must REACH a model. Without this the
        # withholding branch is unreachable -- no model attempt runs, and the page ships
        # its unverified prior-OCR text as a clean SUCCESS (63 of 63 Fed pilot pages,
        # "3 Y, per cent" among them). #1027's delete key (``invisible_text_over_raster``)
        # is deliberately left alone.
        prior_ocr_layer, prior_ocr_layer_scan_failed = prior_ocr
        if prior_ocr_layer or prior_ocr_layer_scan_failed:
            needs_ocr_enhancement = True
            notes.append(self._prior_ocr_note(prior_ocr_layer_scan_failed))

        # #960: math the text layer garbled (private-use glyphs, math-alphanumeric codepoints,
        # letters of a script no corpus page is written in, or a math font ``_MATH_FONT_RE``
        # does not list). The P4-R region lane keeps this native text as its floor, so only a
        # whole-page read replaces it. GPU A/B (docs/log/2026-10-03_960-garbled-math-reroute.md):
        # a model read fixed 8 of 8 such pages and degraded none of 7 clean ones it also fires on.
        garbled_math_signals: dict[str, int] = {}
        garbled_math_scan_failed = False
        try:
            garbled_math_signals = detect_garbled_math(page, raw_text).nonzero()
        except Exception:
            # Fail closed: an unreadable page is "unknown", not "clean".
            logger.warning("#960: garbled-math scan failed", exc_info=True)
            garbled_math_scan_failed = True
        # #1270: every private-use codepoint on the page is a list bullet, dingbat or Symbol
        # non-maths mark: the span-level maths count (``_math_private_use_count``, the #960
        # predicate that exempts dingbat fonts and Symbol non-maths codes) found none. A scan
        # that FAILED shows nothing (fail closed): False, the font-blind claim stands.
        private_use_bullets_only = (
            pua_count > 0
            and not garbled_math_scan_failed
            and not garbled_math_signals.get("private_use", 0)
        )
        if garbled_math_signals or garbled_math_scan_failed:
            needs_ocr_enhancement = True
            notes.append(
                "garbled math in the native text layer ("
                + (
                    ", ".join(f"{k}={v}" for k, v in garbled_math_signals.items())
                    or "scan failed: unknown"
                )
                + ") -> OCR"
            )

        # Flag mild encoding corruption (e.g. a broken header font) for visibility
        # without escalating: the body is still trustworthy, but the page is marked
        # suspect so it is never silently relied on.
        #
        # #136: "marked suspect" used to mean ONLY this note, and nothing in the
        # pipeline reads PageAssessment.notes — so the page shipped SUCCESS with no
        # surface anywhere. The flag below is what carries the mark into PageState,
        # the sidecar and the audit log. The digit class never reaches here; it was
        # routed to OCR above.
        encoding_hygiene_suspect = encoding_corruption > self.ENCODING_CORRUPTION_FLAG
        if encoding_hygiene_suspect:
            notes.append(f"text-layer encoding suspect ({encoding_corruption:.1%})")

        # GH-64: this page fell to native (no table lane reused across data
        # rows -- ``has_tables`` is False) but the pre-PP-6 heuristic still
        # recognises it as tabular. Guarded on ``not has_tables`` so a page
        # that DID route to table handling never double-reports (criterion 3).
        possible_table_structure_not_reconstructed = (
            not has_tables and self._detect_columnar_numbers(page, raw_text=raw_text)
        )
        if possible_table_structure_not_reconstructed:
            notes.append(
                "born-digital: page has the shape of a borderless label|value table "
                "(>=15 single-token lines, >50% of non-empty lines) but did not route to "
                "table handling -- has_numeric_columns requires >=3 co-occupied numeric "
                "lanes per row and a 2-column table has one; grid structure not "
                "reconstructed, native prose shipped instead"
            )

        table_not_reconstructed = self._detect_flattened_table(
            page, raw_text, has_tables, possible_table_structure_not_reconstructed
        )
        if table_not_reconstructed:
            notes.append(
                "born-digital: a 'Table N' caption plus table structure, but detection "
                "found no table; the grid was flattened to prose -> WARNING"
            )

        # GH-195: same side-channel shape as the TR-3 flag above — reset per
        # page so a rejection on page 7 is never attributed to page 8.
        self._last_extraction_grid_rejections: list[dict] = []
        # GH-418 step 1: same reset discipline, for the word-geometry
        # rowizer's orphan-word drop events.
        self._last_extraction_orphan_drops: list[dict] = []

        native_table_lane_refused = False
        native_rotated_text_shredded = False
        native_table_structure_defective = False
        native_table_emission_defect = ""
        native_table_content_defect = ""
        native_table_header_unattributed = False
        if has_tables:
            if text_direction_is_rotated(direction):
                # GH-147: the rowizer clusters rows by y; on a page whose text
                # runs at 90 degrees the rows run along x, so extract_structured
                # would emit a transposed grid as trusted native text. Refuse the
                # native table lane and retain the prose instead — the page is
                # still routed to OCR (needs_ocr_enhancement below) rather than
                # shipping a table nobody asked to transpose.
                native_text = raw_text.strip()
                notes.append(
                    "born-digital: native table reconstruction refused "
                    f"(dominant text direction {direction} is rotated); prose retained, "
                    "page routed to OCR"
                )
                needs_ocr_enhancement = True
                native_table_lane_refused = True
            else:
                # Use structured extraction that renders tables as markdown. Clean it
                # too: extract_structured builds its own text from the layer, so it
                # carries the same invisibles as raw_text and bypasses the boundary
                # clean above.
                native_text, _, _ = clean_native_text(self.extract_structured(page))
                notes.append("born-digital: structured extraction (tables detected)")

                # Compute the three terms of the backward-compatible native
                # table aggregate independently: GH-226 raw emission, GH-190
                # raw content, and GH-151 TICKET-B1 parsed shape. The raw terms
                # must be checked before parsing can discard their evidence.
                # Set at the moment of the evidence,
                # never re-derived downstream (the same rule GH-147 A2 states
                # for native_table_lane_refused above). The parsed-grid term
                # remains narrowed to ragged / detached_label_rows only --
                # orphan_rows alone is
                # excluded because a blank-label row with values is often a
                # legitimate standard-error / t-statistic continuation row
                # (fires on 27/29 real table blocks if included unnarrowed).
                # ``structural_gate_fires`` is the single source of truth for
                # this predicate -- tests import the same function.
                from socr.tables import structure_check

                reports = structure_check.check_markdown(native_text)
                native_table_emission_defect = structure_check.table_emission_defect(native_text)
                native_table_content_defect = structure_check.table_content_defect(native_text)
                native_table_structure_defective = bool(
                    native_table_emission_defect
                    or native_table_content_defect
                    or structure_check.structural_gate_fires(reports)
                )

                # GH-200: header-attribution term, disjunctive with the
                # grid-shape check above -- TR-3's numeric multiset and the
                # grid-shape gate are BOTH blind to a header band that is
                # destroyed/detached while every numeral stays correct (the
                # 2026-08-15 hand judgement: 4/4 damaged pages). Only the HARD
                # verdict is a defect; SOFT and UNVERIFIABLE never gate here.
                # Rides the exact same propagation as
                # ``native_table_structure_defective`` above (state.py
                # ``apply_born_digital``); deliberately absent from
                # ``needs_repair`` for the same --native-only reason.
                if not native_table_structure_defective:
                    words = page.get_text("words")
                    native_table_header_unattributed = (
                        structure_check.table_output_defect(native_text, words)
                        == structure_check.DEFECT_HEADER_UNATTRIBUTED
                    )

        else:
            native_text = raw_text.strip()
            notes.append("born-digital: clean text layer detected")

            # #263: until now the rotation refusal above was reachable ONLY
            # through ``if has_tables:``, so a rotated page with no detected
            # table shipped its native layer untouched -- and on a rotated
            # FIGURE page that layer is character-level confetti under a clean
            # SUCCESS. Rotation is now consulted on this branch too.
            #
            # The condition is rotation AND shredding, not rotation alone: a
            # rotated page whose text is re-laid cleanly extracts
            # byte-for-byte (measured, and pinned by
            # ``test_landscape_refusal_a2_gh147.py``), and refusing it would
            # route a sound free page to a paid VLM. ``rotated_text_is_shredded``
            # decides that on this page's own geometry -- see its docstring for
            # why a short-line fraction was measured and rejected.
            if text_direction_is_rotated(direction) and rotated_text_is_shredded(
                self._text_blocks(page), direction
            ):
                notes.append(
                    "born-digital: native text layer refused "
                    f"(dominant text direction {direction} is rotated and the extracted "
                    "lines are pieces of one text run); page routed to OCR"
                )
                needs_ocr_enhancement = True
                native_rotated_text_shredded = True

        if _zw_stripped or _spaces_normalized:
            notes.append(
                f"native layer cleaned: stripped {_zw_stripped} zero-width char(s), "
                f"normalized {_spaces_normalized} exotic space(s)"
            )

        # TR-3: read the per-region geometry hard-fail flag written by
        # extract_structured → _verify_regions during table extraction above.
        has_unverifiable_table_region = self._last_extraction_had_unverifiable
        # GH-195: text-strategy grids rejected for numeric-token destruction.
        text_grid_rejections = list(self._last_extraction_grid_rejections)
        # GH-418 step 1: this page's orphan-word drop events (already scoped
        # to segments that shipped, by ``_rowize_word_group``).
        orphan_word_drops = list(self._last_extraction_orphan_drops)

        if has_complex_content:
            content_types = []
            if has_tables:
                content_types.append("tables")
            if has_figures:
                content_types.append("figures")
            if has_equations:
                content_types.append("equations")
            notes.append(f"complex content detected ({', '.join(content_types)})")

        if has_corrupt_math:
            notes.append(
                f"corrupt math text layer ({self._count_math_corruption(raw_text)} mojibake "
                "glyphs); equation regions need image-OCR -> LaTeX"
            )

        # Unmapped math glyphs (PUA): math symbols are font-private and lost outside the
        # embedding font. Since #960 a PUA glyph is one of the garbled-math signals above,
        # so the page is already routed to a whole-page OCR read (the GPU A/B in the #960
        # log: the read replaced the broken layer on Hameed p9). This flag still feeds the
        # audit log for a page whose native text ships anyway.
        if has_unmapped_math_glyphs:
            notes.append(
                f"unmapped math glyphs ({pua_count} private-use codepoint(s)); math symbols "
                "are font-private (weak ToUnicode)"
            )
            if private_use_bullets_only:
                # #1270 class 1: the note above is the font-blind finding; this says what the
                # span-level scan found, so the page's notes never claim mathematics alone.
                notes.append(
                    "the private-use codepoints are private-use symbol glyphs (bullets, dingbats "
                    "or other non-mathematical Symbol marks)"
                )

        return PageAssessment(
            page_num=page_num,
            is_born_digital=True,
            native_text=native_text,
            confidence=confidence,
            char_count=char_count,
            word_count=word_count,
            font_count=font_count,
            has_images=has_images,
            has_tables=has_tables,
            has_figures=has_figures,
            has_equations=has_equations,
            has_math_font_typesetting=has_math_font_typesetting,
            needs_ocr_enhancement=needs_ocr_enhancement,
            has_corrupt_math=has_corrupt_math,
            has_unmapped_math_glyphs=has_unmapped_math_glyphs,
            private_use_bullets_only=private_use_bullets_only,
            minus_as_digit_hits=minus_as_digit_hits,
            minus_as_digit_scan_failed=minus_as_digit_scan_failed,
            control_byte_digit_hits=control_byte_digit_hits,
            control_byte_scan_failed=control_byte_scan_failed,
            invisible_text_over_raster=invisible_text_over_raster,
            prior_ocr_layer=prior_ocr_layer,
            prior_ocr_layer_scan_failed=prior_ocr_layer_scan_failed,
            invisible_text_scan_failed=invisible_text_scan_failed,
            garbled_math_signals=garbled_math_signals,
            garbled_math_scan_failed=garbled_math_scan_failed,
            has_unverifiable_table_region=has_unverifiable_table_region,
            text_grid_rejections=text_grid_rejections,
            orphan_word_drops=orphan_word_drops,
            has_encoding_hygiene_suspect=encoding_hygiene_suspect,
            possible_table_structure_not_reconstructed=possible_table_structure_not_reconstructed,
            table_not_reconstructed=table_not_reconstructed,
            native_table_lane_refused=native_table_lane_refused,
            native_rotated_text_shredded=native_rotated_text_shredded,
            native_table_structure_defective=native_table_structure_defective,
            native_table_emission_defect=native_table_emission_defect,
            native_table_content_defect=native_table_content_defect,
            native_table_header_unattributed=native_table_header_unattributed,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Content type detection
    # ------------------------------------------------------------------

    def _detect_tables(self, page: fitz.Page) -> bool:
        """Check if the page contains table-like structures.

        Two passes:
        1. PyMuPDF's built-in table detector (catches ruled/bordered tables).
        2. Lane-cooccupancy gate (``has_numeric_columns``) — catches borderless
           regression tables common in academic PDFs.  Replaces the old
           single-token-line-ratio heuristic (``_detect_columnar_numbers``)
           that false-fired on chart-axis labels and CE front-matter where many
           lines each carry a single x/y tick value.

        The lane-cooccupancy gate requires numeric tokens to form a genuine
        row × column grid (multiple distinct x-lanes co-occupied per data row),
        which chart axes never satisfy: tick labels run down a single x position,
        not across several independent lanes simultaneously.

        GH-248, and the part a reader must not miss: co-occupancy alone is NOT
        the discriminator. Corrupt-layer scatter co-occupies lanes too — it
        carries as many numeric tokens as a real table, each in its own lane.
        What separates a table from scatter is lane REUSE: the same x-lanes
        recurring across data rows. ``has_numeric_columns`` filters on that.
        Describing this gate as co-occupancy only is how the bug gets
        reintroduced from the docstring (GH-348).

        Pass 2 is the path GH-248 names, and it is reached ONLY when pass 1
        returns nothing — see ``TestDetectTablesFallthrough`` in
        ``tests/test_gh248_lane_reuse.py``, which pins this method rather than
        the helper.
        """
        # The single source: whatever `_assess_page` measured for THIS page.
        # `_detect_tables` is also reachable directly (tests, and any future
        # caller), so an unset memo falls back to measuring -- it must never
        # reuse another page's regions, which is why the memo is reset per page.
        memo = getattr(self, "_detected_regions_this_page", None)
        found, _bboxes = memo if memo is not None else self._detect_table_regions(page)
        if found:
            return True

        from socr.tables.reconstruct import has_numeric_columns

        return has_numeric_columns(page)

    @staticmethod
    def _horizontal_rule_extents(page: fitz.Page) -> Counter:
        """GH-994: count distinct-y horizontal strokes per shared (rounded) x-extent.

        A stroke is a near-level drawn line or a thin filled rect (booktabs rules are
        drawn either way). Never raises.
        """
        rows: dict[tuple[int, int], set[int]] = {}
        try:
            drawings = page.get_drawings()
        except Exception:
            return Counter()
        for d in drawings:
            for it in d.get("items", []):
                if it[0] == "l":
                    p1, p2 = it[1], it[2]
                    if abs(p1.y - p2.y) >= _HRULE_LINE_SLOPE_PT or p1.x == p2.x:
                        continue
                    x0, x1, y = min(p1.x, p2.x), max(p1.x, p2.x), (p1.y + p2.y) / 2
                elif it[0] == "re":
                    r = it[1]
                    if r.height >= _HRULE_RECT_MAX_HEIGHT_PT or r.width <= 0:
                        continue
                    x0, x1, y = r.x0, r.x1, (r.y0 + r.y1) / 2
                else:
                    continue
                rows.setdefault((round(x0), round(x1)), set()).add(round(y))
        return Counter({k: len(v) for k, v in rows.items()})

    @classmethod
    def _detect_flattened_table(
        cls, page: fitz.Page, raw_text: str, has_tables: bool, gh64_flag: bool
    ) -> bool:
        """GH-994: a table that detection missed, evidenced by caption plus structure.

        Fires only when ``has_tables`` is False, the page has a "Table N" caption line,
        AND at least one structural signal holds: ``_MIN_TABLE_ROWS`` horizontal rules
        sharing an x-extent, recurring numeric columns (``_MIN_COLS`` lanes per row), or
        the GH-64 flag. Measured in docs/log/2026-10-03_994-flattened-table-demote.md.
        Status only; never used for routing. Never raises.
        """
        if has_tables:
            return False
        if not any(_TABLE_CAPTION_RE.match(ln) for ln in raw_text.splitlines()):
            return False
        if gh64_flag:
            return True
        from socr.tables.reconstruct import (
            MIN_COLS,
            MIN_TABLE_ROWS,
            has_recurring_numeric_columns,
        )

        try:
            extents = cls._horizontal_rule_extents(page)
            if extents and max(extents.values()) >= MIN_TABLE_ROWS:
                return True
            return has_recurring_numeric_columns(page.get_text("words"), MIN_COLS)
        except Exception:
            logger.warning("GH-994: flattened-table scan failed", exc_info=True)
            return False

    @staticmethod
    def _detect_columnar_numbers(page: fitz.Page, *, raw_text: str | None = None) -> bool:
        """GH-64: the pre-PP-6 single-token-line-ratio heuristic, restored.

        AUDIT-ONLY. Never call this for routing -- ``_detect_tables`` above is
        the sole routing gate, and PP-6 (GH-54/GH-248/GH-348) deliberately
        replaced this heuristic there because it false-fired on chart-axis
        labels and CE front-matter (see the docstring on ``_detect_tables``).
        This copy exists only to recognise the set of pages whose ROUTING PP-6
        changed, so that a 2-column label|value table -- which
        ``has_numeric_columns`` structurally cannot catch, since it requires
        ``_MIN_LANES_PER_ROW >= 3`` co-occupied numeric lanes and a 2-column
        table has one -- is flagged rather than silently dropped to native
        prose with its grid unreconstructed.

        Heuristic, unchanged from the pre-PP-6 version: if >50% of non-empty
        lines are single-token AND there are at least 15 such lines, the page
        is almost certainly tabular.
        """
        try:
            text = raw_text if raw_text is not None else native_page_text(page)
        except Exception:
            text = page.get_text("text")
        lines = text.splitlines()
        nonempty = [ln.strip() for ln in lines if ln.strip()]
        if not nonempty:
            return False
        single_token = sum(1 for ln in nonempty if len(ln.split()) == 1)
        return single_token >= 15 and single_token / len(nonempty) > 0.50

    @staticmethod
    def _detect_table_regions(
        page: fitz.Page,
    ) -> tuple[int, list[tuple[float, float, float, float]]]:
        """``(tables found, their bboxes)`` from ``find_tables()`` on this page.

        GH-520. The detection-level signal, recorded BEFORE any reconstruction
        runs, so a consumer can ask "how many tables are on this page" without
        asking the GFM parser whose output it is trying to validate.

        ``_detect_tables`` reads this rather than calling ``find_tables()``
        itself: two calls with two failure policies would drift, and then
        ``has_tables`` and ``detected_table_count`` would disagree about pass 1
        with nothing to say which was right.

        The two halves are returned separately ON PURPOSE. A table whose bbox is
        missing or unreadable still counts as found -- dropping it would quietly
        change ``has_tables``, which has nothing to do with this ticket -- but it
        contributes no box, so ``count > len(bboxes)``. A consumer that needs to
        map blocks onto regions must require both to agree and fail closed
        otherwise; a bbox-less table is a table nobody can point at.

        Best effort: ``(0, [])`` on any failure. A page whose table detection
        raised has no evidence of tables, which is what pass 2 and every
        consumer's fail-closed branch already assume. Note the asymmetry this
        creates, also on purpose: a borderless table seen only by the
        lane-cooccupancy pass has no bbox and is not counted here at all.
        """
        try:
            tables = getattr(page.find_tables(), "tables", []) or []
        except Exception:
            return 0, []
        boxes: list[tuple[float, float, float, float]] = []
        for table in tables:
            bbox = getattr(table, "bbox", None)
            if bbox is None:
                continue
            try:
                x0, y0, x1, y1 = (float(v) for v in bbox)
            except (TypeError, ValueError):
                continue
            # A NaN, an infinity or a zero-area rect is not somewhere a block
            # can be mapped to. Publishing it as readable would let a consumer
            # believe it had a region for that table (cubic P2 on #570); it
            # falls in with the bbox-less case instead, counted but unusable.
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                continue
            if x1 <= x0 or y1 <= y0:
                continue
            boxes.append((x0, y0, x1, y1))
        return len(tables), boxes

    @staticmethod
    def _detect_math_fonts(page: fitz.Page) -> bool:
        """Detect mathematical content via PDF font metadata (source-side).

        PyMuPDF's text extraction silently mangles math typeset with Computer
        Modern, STIX, or similar math fonts: subscripts flatten, Greek letters
        drop, reading order breaks around equations.  The *extracted text*
        looks like normal prose to any string-based checker — so we must read
        the font names embedded in the PDF before extraction ever runs.

        A single match anywhere on the page is sufficient: even one inline math
        span (e.g., ``β̂`` mid-sentence) is enough to corrupt that passage.

        Uses ``page.get_fonts()`` only — it lists all fonts used on the page
        and is O(font_count), far cheaper than a full dict extraction.  Font
        subsets are handled transparently because we use ``re.search`` rather
        than ``re.match``, so ``ABCDEF+CMMI10`` still matches ``CMMI``.
        """
        try:
            for font in page.get_fonts():
                # font tuple: (xref, ext, type, basefont, name, encoding, ...)
                basefont = font[3] if len(font) > 3 else ""
                if basefont and _MATH_FONT_RE.search(basefont):
                    return True
        except Exception:
            pass
        return False

    # Minimum corrupt-math glyphs on a page before it is flagged. A couple of
    # stray control chars can occur incidentally; systematic math corruption
    # produces dozens (observed 5-145 per affected page on the test corpus).
    MIN_MATH_CORRUPTION_GLYPHS = 4

    @staticmethod
    def _count_math_corruption(text: str) -> int:
        """Count font-map mojibake glyphs standing in for math symbols."""
        return corrupt_math_glyph_count(text)

    def _detect_corrupt_math(self, text: str) -> bool:
        """True if the page's math is font-map corrupted (operators/delimiters
        decoded as Latin-1 letters / fraction glyphs / control chars).

        Distinct from `_encoding_corruption_ratio`, which targets *prose*
        corruption (mid-caps, slash-digits, run-ons) and is blind to these math
        substitutions. The text layer is unrecoverable here, so a flagged page
        routes its equation regions to image-OCR -> LaTeX rather than being
        trusted or whole-page OCR'd.
        """
        return self._count_math_corruption(text) >= self.MIN_MATH_CORRUPTION_GLYPHS

    def _detect_equations(self, text: str) -> bool:
        """Check if text contains raw LaTeX math markup.

        This is a secondary fallback for PDFs that embed literal LaTeX strings
        (rare in typeset documents, but possible in some preprint formats).
        Font-based detection (_detect_math_fonts) is the primary signal and
        runs first.

        Inline dollar signs are common in non-math contexts (currency), so we
        require paired delimiters or explicit LaTeX commands.
        """
        if not text:
            return False

        # LaTeX math commands (high confidence)
        latex_commands = re.compile(
            r"\\(?:frac|sum|int|prod|lim|infty|partial|nabla|alpha|beta|gamma"
            r"|delta|epsilon|theta|lambda|sigma|omega|begin\{(?:equation|align"
            r"|gather|math|displaymath)\})"
        )
        if latex_commands.search(text):
            return True

        # Display math delimiters: $$ ... $$ or \[ ... \]
        if re.search(r"\$\$.+?\$\$", text, re.DOTALL):
            return True
        if re.search(r"\\\[.+?\\\]", text, re.DOTALL):
            return True

        return False

    # ------------------------------------------------------------------
    # Structured text extraction
    # ------------------------------------------------------------------

    def extract_structured(self, page: fitz.Page) -> str:
        """Extract text with tables rendered as markdown.

        For pages with tables, replaces table regions with markdown table
        representations while keeping surrounding prose as plain text.
        For pages without tables, returns plain text (same as get_text()).

        GH-127: hyperlinks in the text layer are emitted as markdown links.
        Resolved once per page and applied to prose and page furniture alike --
        a journal footer is exactly where a DOI lives. A page with no links
        produces byte-identical output to before.

        GH-340: both failure returns -- the ``find_tables`` except and the
        dict-walk except -- now apply links too. Links are resolved BEFORE the
        first attempt so a degraded page loses layout, not URIs. (This replaces
        an earlier note here saying those paths still dropped links; they no
        longer do.)

        GH-339: a URI whose rect sits INSIDE a table cell produced directly by
        ``find_tables()`` (the ``_table_to_markdown`` path) is now recovered
        too, via `table.rows[i].cells[j]` bboxes aligned with `.extract()`.
        Still out of scope: cells synthesised by the lane-stacked rowizer or
        the text-strategy/word-geometry fallbacks (no per-cell bbox there),
        and routing prose pages onto the dict walk.
        """
        # GH-127: resolved once, not per line -- get_links() parses the page's
        # link table on every call.
        #
        # GH-340: resolved BEFORE the find_tables attempt, so the failure return
        # below can still carry them. A damaged page that falls back to flat text
        # used to drop every URI silently -- and a footer DOI is exactly the kind
        # of link that survives on a page whose table detection does not.
        _links = _uri_links(page)
        try:
            _flat_words_early = page.get_text("words")
        except Exception:
            _flat_words_early = []

        try:
            tables_result = page.find_tables()
        except Exception:
            projection = self._safe_native_projection_for(page, has_tables=True)
            if projection is not None and projection.reordered:
                return self._native_projection_with_links(page, _links, projection)
            return _apply_links_to_flat_text(
                self._native_projection_text(page).strip(), _links, _flat_words_early
            )
        projection = self._safe_native_projection_for(
            page, has_tables=bool(getattr(tables_result, "tables", []))
        )

        # Collect table bounding boxes and their markdown representations.
        # For each table returned by find_tables(), detect lane-stacking: a
        # whitespace-gutter table (no ruling lines, CE-style) may come back with
        # embedded newlines inside cells because the "lines" strategy collapses
        # whitespace-separated columns into one cell.  Such a region is
        # lane-stacked — route it to the word-geometry rowizer rather than the
        # passthrough _table_to_markdown path that preserves the embedded newlines.
        table_regions: list[tuple[fitz.Rect, str]] = []
        lane_stacked_regions: list[tuple[fitz.Rect, str]] = []
        for table in tables_result.tables:
            if _is_lane_stacked(table):
                # Route to word-geometry rowizer scoped to this region's words.
                # A multi-schema merge is TR-2's job: if rowize_from_word_list
                # cannot produce a valid single-schema grid from these words it
                # returns [] and we fall through to the whole-page fallbacks.
                from socr.tables.reconstruct import rowize_from_word_list

                bbox = fitz.Rect(table.bbox)
                region_words = [
                    w for w in page.get_text("words") if bbox.contains(fitz.Point(w[0], w[1]))
                ]
                _region_drops: list[dict] = []
                rowized = rowize_from_word_list(region_words, orphan_drops=_region_drops)
                if _region_drops:
                    self._last_extraction_orphan_drops.extend(_region_drops)
                for rect, md in rowized:
                    lane_stacked_regions.append((rect, md))
            else:
                md = self._table_to_markdown(table, links=_links)
                if md:
                    table_regions.append((fitz.Rect(table.bbox), md))

        # Merge: lane-stacked replacements take priority; non-stacked tables keep
        # their passthrough markdown.  The rowizer may produce more or fewer
        # regions than the original find_tables() result — that is expected.
        table_regions.extend(lane_stacked_regions)

        # Born-digital booktabs tables (top/mid/bottom rules only) make the
        # default lines strategy return nothing, so the table would otherwise be
        # dumped as a flat token stream. Recover the grid from text alignment
        # (char-exact native values, no model). reconstruct_table_regions self-
        # gates on numeric-column structure, so it is safe to call on any page.
        if not table_regions:
            from socr.tables.reconstruct import reconstruct_table_regions

            # GH-195: collect the text-strategy grid rejections so the page can
            # SURFACE them. The fallback rowizer is proven lossless, so the page
            # is not demoted — but "this page's layout is adversarial to
            # find_tables(strategy='text') and a grid had to be rejected and
            # rebuilt" is operationally different from "everything rendered
            # cleanly first time", and until now only a log line said so.
            _rejections: list[dict] = []
            # GH-789: the destroyed-token fallback inside reconstruct_table_regions
            # is the one rowize_from_word_list call site that shipped table
            # regions (via out.extend(rowized) below) without reporting its own
            # orphan-word drops -- wire it the same as every other call site.
            _rtr_drops: list[dict] = []
            table_regions = reconstruct_table_regions(
                page, rejections=_rejections, orphan_drops=_rtr_drops
            )
            if _rejections:
                self._last_extraction_grid_rejections = list(_rejections)
            if _rtr_drops:
                self._last_extraction_orphan_drops.extend(_rtr_drops)

        # Word-geometry rowizer fallback (TR-1/TR-2): when find_tables() returns
        # nothing AND the text-strategy reconstruct also fails (e.g. a multi-region
        # page where the text strategy over-merges chart + table + prose into one
        # spanning grid that fails _looks_tabular), try segmenting the page by
        # vertical gaps derived from the page's own row-height distribution and
        # rowizing each segment independently.  This is the correct path for
        # CE-style whitespace-gutter tables on pages with multiple content regions.
        #
        # TR-2 chart-clip: use the chart-aware variant so chart-drawing clusters
        # are excluded from the rowizer and returned as image-ref placeholders.
        # The chart's tick-label rows (all single-column) previously diluted the
        # historical table's data_row_frac below _looks_tabular's 0.5 threshold,
        # causing it to fall back to flat text.  Clipping the chart words first
        # fixes this without any magic threshold.
        if not table_regions:
            from socr.tables.reconstruct import rowize_from_words_chart_aware

            page_num = getattr(page, "number", 0) + 1
            # GH-418 step 1: collect drop events from the TR-1/TR-2 rowizer,
            # the only path that actually calls ``_rowize_segment`` when it is
            # the FIRST attempt at this page (the lane-stacked branch above
            # only fires when find_tables already found a table).
            _tr_drops: list[dict] = []
            table_regions = rowize_from_words_chart_aware(
                page, page_num=page_num, orphan_drops=_tr_drops
            )
            if _tr_drops:
                self._last_extraction_orphan_drops.extend(_tr_drops)

        if not table_regions:
            # GH-127: this is the prose-page path -- no dict walk happens here,
            # so links are applied to the flat string (see the helper's note).
            try:
                _flat_words = page.get_text("words") or []
            except Exception:
                _flat_words = []
            # GH-592 (C1): an aligned two-column run (an attendee roster
            # split into a "Mr." column and a name column) reads as one
            # column's lines in full, then the other's, under plain
            # get_text("text"). Try the aligned-run assembler first; it
            # returns None (falling through to the untouched flat-text path,
            # byte-identical to before this ticket) unless it finds a run
            # whose geometry proves it is one, per
            # ALIGNED_RUN_GAP_MAX_WORD_SPACES.
            if projection is not None and projection.reordered:
                return self._native_projection_with_links(page, _links, projection)
            try:
                assembled = _assemble_prose_with_aligned_runs(
                    page, line_repairs=projection.repairs if projection is not None else None
                )
            except Exception:
                assembled = None
            if assembled is not None:
                return _apply_links_to_flat_text(assembled, _links, _flat_words)
            return _apply_links_to_flat_text(
                self._native_projection_text(page).strip(), _links, _flat_words
            )

        table_regions.sort(key=lambda tr: tr[0].y0)
        from socr.tables.label_canonical import canonicalize_table_labels

        raw_table_regions = list(table_regions)
        table_regions = [(rect, canonicalize_table_labels(md)[0]) for rect, md in table_regions]

        had_unverifiable = self._verify_regions(page, table_regions)
        self._last_extraction_had_unverifiable = had_unverifiable
        self._check_token_coverage(page, table_regions)
        return self.interleave_table_regions_into_page(page, raw_table_regions)

    def interleave_table_regions_into_page(
        self,
        page: fitz.Page,
        table_regions: list[tuple[object, str]],
        *,
        suppress_represented: bool = True,
    ) -> str:
        """Interleave *table_regions* with the page's non-table text blocks.

        *table_regions* is a list of ``(rect, markdown)`` in page coordinates,
        typically from the word-geometry rowizer. Used by the upright native-
        table SHIP path after GH-147 refused the sideways rowizer output.

        ``suppress_represented=False`` (#1053, figure crops) skips the "already
        represented" suppression below: a region that is only an image
        placeholder represents no words, and the bag-of-tokens test would drop
        a native line because the placeholder happens to contain one of its
        tokens. Every block then ships whole, in stream order. The default keeps
        the table paths unchanged.
        """
        _links = _uri_links(page)
        projection = self._safe_native_projection_for(page, has_tables=True)
        try:
            _flat_words_early = page.get_text("words")
        except Exception:
            _flat_words_early = []

        # Sort regions top-to-bottom by their y0 coordinate (reading order).
        # Column-aware ordering (x-band then y) would be needed for multi-column
        # layouts; for single-column pages (CE p.4 style) y0 alone is correct.
        # This is documented as a known limitation in the design note §1b.
        table_regions = list(table_regions)
        table_regions.sort(key=lambda tr: tr[0].y0)

        # #688 round 3: the native regions cross the label-canonicalisation
        # boundary HERE, before ``_verify_regions`` hashes them and before they
        # are interleaved into the page text. Both derive from the same bytes,
        # so ``markdown_table_identity`` keeps matching the shipped table and
        # D3's regional splice can still retain a healthy sibling. Doing this
        # downstream (at ingestion) rewrote the text after the identities were
        # already computed, and the splice then refused every region and shipped
        # the whole-page marker instead -- real content loss.
        #
        # #718b: keep the PRE-canonicalisation markdown too, aligned by index
        # with the (now-canonical) ``table_regions`` list below -- the
        # "already represented" interleaving test needs the RAW reading, not
        # this one. See ``raw_table_regions``' use further down.
        from socr.tables.label_canonical import canonicalize_table_labels

        raw_table_regions = list(table_regions)
        table_regions = [(rect, canonicalize_table_labels(md)[0]) for rect, md in table_regions]

        # Build output by interleaving prose text and region content.
        # Use text blocks from get_text("dict") to get position-aware text.
        try:
            page_dict = page.get_text("dict")
        except Exception:
            # GH-340: same recovery as the find_tables failure above. Losing the
            # dict walk costs layout, not links.
            return _apply_links_to_flat_text(
                self._native_projection_text(page).strip(), _links, _flat_words_early
            )

        blocks = page_dict.get("blocks", [])
        output_parts: list[str] = []
        relegated_parts: list[str] = []
        region_idx = 0
        dominant = dominant_text_direction(blocks)

        text_block_index = 0
        for block in blocks:
            # Skip image blocks (type 1)
            if block.get("type", 0) != 0:
                continue
            block_index = text_block_index
            text_block_index += 1

            # Step 0: text running against the page's prevailing direction is
            # RELEGATED to the end of the page, not deleted.
            #
            # The problem being solved is reading order, not the existence of the
            # text: a publisher stamp spliced into the middle of a paragraph
            # corrupts the prose around it. Relegation fixes that completely.
            #
            # Deleting it would ALSO discard legitimately rotated content — a
            # chart's axis labels, a rotated table header, a marginal note — and
            # this module must not delete text it cannot prove is worthless.
            # Direction is evidence about layout, never about value (#145 review).
            if block_is_page_furniture(block, dominant):
                for line_index, line in enumerate(block.get("lines", []) or []):
                    # GH-127: furniture carries links too -- a journal footer is
                    # exactly where a DOI lives, so it must not lose them.
                    spans = _spans_with_repair(
                        line.get("spans", []) or [],
                        projection.repairs.get((block_index, line_index))
                        if projection is not None
                        else None,
                    )
                    text = _line_text(spans, _links)
                    if text.strip():
                        relegated_parts.append(text.strip())
                continue

            block_rect = fitz.Rect(block["bbox"])

            # Check if we need to insert a region before this block
            while region_idx < len(table_regions):
                region_rect, region_content = table_regions[region_idx]
                if region_rect.y0 <= block_rect.y0:
                    output_parts.append(f"\n{region_content}\n")
                    region_idx += 1
                else:
                    break

            # How much of this block does a table region already represent?
            #
            # This was `any(block_rect.intersects(r))` — true on ONE POINT of
            # contact, dropping the whole block. A table region routinely ends a
            # few points below its last rule, clipping the top line of the notes
            # paragraph beneath it; the entire paragraph then vanished from a page
            # that still shipped SUCCESS. On the reference page the notes block was
            # 23% inside the region and 77% outside, taking with it the sample
            # sizes and "robust standard errors are in parentheses" (#145).
            #
            # Coverage is measured PER REGION and the content test is run against
            # the tokens of the regions this block actually overlaps. A combined
            # index across every region on the page would let a line be deleted
            # because its words appear in a DIFFERENT table — which does not make
            # this region's replacement contain it.
            #
            # #718b: the index is built from the RAW (pre-canonicalisation)
            # region reading, not the canonical one shipped in
            # ``output_parts``. A transformed label's raw line carries the
            # same leading entity run its region did before crossing the
            # #716 boundary, so it still matches here exactly as it did
            # before that boundary existed. An unrelated entity-prefixed
            # note near the region (#145's overrun risk) is not rescued by
            # borrowing the label's stripped prefix -- its own ``nbsp``
            # token has no counterpart in a raw region that never had one,
            # so it still fails the test and survives, undoing round 2's
            # over-normalisation without reopening the round-2 duplicate.
            covering = [
                (r, raw_md)
                for (r, _md), (_, raw_md) in zip(table_regions, raw_table_regions)
                if suppress_represented and _rect_coverage(block_rect, r) >= _REGION_COVERAGE_DROP
            ]

            # GH-779: GH-152 can split one wide table into a left-band and a
            # right-band region. Each band covers only its own half of the
            # x-range, so a text block whose own line-grouping spans BOTH
            # bands (a row that happens to land in one PyMuPDF block/line
            # pair) clears neither region's coverage alone -- the check
            # above sees two ~35% overlaps and drops neither, so the row
            # ships a second time as plain text beneath the two correctly
            # split markdown tables.
            #
            # Only engage the union test when the per-region check above
            # found nothing: this is strictly additive, and a page with one
            # region per table (no split, or a block that legitimately sits
            # over just one region) is untouched -- ``touching`` never
            # exceeds one member there, so the length gate below never
            # fires and behaviour is byte-identical to before this change.
            #
            # ``_regions_are_band_siblings`` is the guard against reopening
            # the #145/#718b bug this suppression path exists to avoid: a
            # combined token index across two UNRELATED regions lets one
            # region delete a line because its words happen to appear in a
            # different table elsewhere on the page
            # (``test_tokens_are_matched_against_the_covering_region_only``).
            # Restricting union candidates to regions that are geometrically
            # siblings of a single band split -- disjoint in x, overlapping
            # in y, i.e. columns of the SAME row range -- keeps two
            # unrelated tables (different y, or overlapping x) from ever
            # being unioned, even though each might individually brush the
            # block. A region that does not touch the block at all
            # contributes zero area to the union regardless, so restricting
            # the candidate set to regions that touch this block costs
            # nothing.
            if suppress_represented and not covering:
                touching = [
                    (r, raw_md)
                    for (r, _md), (_, raw_md) in zip(table_regions, raw_table_regions)
                    if _rect_coverage(block_rect, r) > 0.0
                ]
                if len(touching) > 1 and _regions_are_band_siblings([r for r, _ in touching]):
                    if (
                        _union_coverage(block_rect, [r for r, _ in touching])
                        >= _REGION_COVERAGE_DROP
                    ):
                        covering = touching

            indexed_lines = list(enumerate(block.get("lines", []) or []))
            if covering:
                # Mostly inside a region — but geometry alone must NOT decide. A
                # region's rectangle routinely spans text its markdown never
                # captured: the table's own title and column headers sit inside the
                # bbox, and an over-long region swallows the first lines of the
                # notes paragraph beneath the table. Dropping on position deleted
                # all of those.
                #
                # So drop a line only when the covering region's markdown
                # DEMONSTRABLY already contains it. Absence of the text in the
                # replacement is proof that dropping would lose it (#145).
                #
                # A block less than half inside any region keeps every line
                # untouched: the region does not represent it, so nothing about it
                # is a candidate for suppression.
                covering_tokens = _region_token_index(covering)
                indexed_lines = [
                    (line_index, line)
                    for line_index, line in indexed_lines
                    if not _line_is_in_region_text(line, covering_tokens)
                ]

            for line_index, line in indexed_lines:
                spans = line.get("spans", [])
                spans = _spans_with_repair(
                    spans,
                    projection.repairs.get((block_index, line_index))
                    if projection is not None
                    else None,
                )
                line_text = _line_text(spans, _links)
                if line_text.strip():
                    output_parts.append(line_text.strip())

        # Append any remaining regions that come after all text blocks
        while region_idx < len(table_regions):
            _, region_content = table_regions[region_idx]
            output_parts.append(f"\n{region_content}\n")
            region_idx += 1

        # Counter-directional text last, so it never interrupts the reading order
        # it was removed from — and never disappears either.
        output_parts.extend(relegated_parts)

        return "\n".join(output_parts).strip()

    def _verify_regions(
        self,
        page: fitz.Page,
        regions: list[tuple[fitz.Rect, str]],
    ) -> bool:
        """TR-2/TR-3 per-region native verifier.

        For each table region, clips get_text("words") to the region bbox and
        runs the two-tier geometry check against the region's own markdown text.
        This avoids false hard-fails that arise when whole-page lane counting
        merges columns from multiple tables with different schemas.

        Only regions whose text contains a markdown table separator are checked
        (image-asset placeholders like chart refs have no numeric lanes).

        Returns
        -------
        bool
            True if ANY table region produced a geometry hard-fail
            (``geometry_impossible_collapse``).  The caller stores this flag on
            the PageAssessment so the D3 fail-closed floor in
            ``_winning_page_output`` can route an unverifiable page to the
            image-asset lane instead of silently shipping the collapsed native.
        """
        from socr.tables.native_verifier import verify_native_table_region
        from socr.tables.reconcile import markdown_table_identity

        any_hard_fail = False
        failed_ordinals: list[int] = []
        identities: list[str] = []
        table_count = 0
        for region_rect, region_text in regions:
            # Skip non-table regions (chart image refs, prose blocks)
            if "| --- |" not in region_text and "| --- " not in region_text:
                continue
            ordinal = table_count
            table_count += 1
            identities.append(markdown_table_identity(region_text))
            try:
                vr = verify_native_table_region(page, region_text, region_rect)
            except Exception as exc:
                logger.debug("per-region verifier failed for region %s: %s", region_rect, exc)
                continue

            if vr.hard_fail:
                any_hard_fail = True
                failed_ordinals.append(ordinal)
                logger.warning(
                    "per-region verifier: geometry_impossible_collapse in region y=%.0f..%.0f — %s",
                    region_rect.y0,
                    region_rect.y1,
                    vr.reason,
                )
            elif vr.warn:
                logger.debug(
                    "per-region verifier: warn for region y=%.0f..%.0f — %s",
                    region_rect.y0,
                    region_rect.y1,
                    vr.reason,
                )
        self._last_extraction_failed_ordinals = failed_ordinals
        self._last_extraction_table_count = table_count
        self._last_extraction_region_identities = identities
        return any_hard_fail

    def _check_token_coverage(
        self,
        page: fitz.Page,
        regions: list[tuple[fitz.Rect, str]],
    ) -> None:
        """TR-2 token-coverage post-check (diagnostic, not a gate).

        Verifies that every native numeric token on the page falls inside at
        most one table/chart region.  Orphaned tokens (in no region) and
        double-counted tokens (in two or more overlapping regions) are both
        logged at DEBUG level so operators can trace lost or duplicated values
        without re-running the pipeline.

        This is a deterministic safety net — it never suppresses output.  A
        future escalation path (TR-5 VLM confirm/split) can use these counts
        to decide when geometry-led segmentation has failed.
        """
        from socr.core.table_grid import NUM_TOKEN_RE, NUMERIC_RE

        try:
            words = page.get_text("words")
        except Exception:
            return

        # Collect all region bboxes.
        region_rects = [r for r, _ in regions]

        orphaned: list[str] = []
        double_counted: list[str] = []

        for w in words:
            x0, y0, _, _, text = w[0], w[1], w[2], w[3], w[4]
            if not (NUM_TOKEN_RE.match(text) and NUMERIC_RE.search(text)):
                continue

            hits = sum(1 for r in region_rects if r.x0 <= x0 <= r.x1 and r.y0 <= y0 <= r.y1)
            if hits == 0:
                orphaned.append(f"{text}@({x0:.0f},{y0:.0f})")
            elif hits > 1:
                double_counted.append(f"{text}@({x0:.0f},{y0:.0f})")

        if orphaned:
            logger.debug(
                "token-coverage: %d orphaned numeric token(s) not in any region: %s",
                len(orphaned),
                orphaned[:10],
            )
        if double_counted:
            logger.debug(
                "token-coverage: %d double-counted numeric token(s) in >1 region: %s",
                len(double_counted),
                double_counted[:10],
            )

    def _table_to_markdown(self, table: object, links: list | None = None) -> str:
        """Convert a PyMuPDF Table object to a markdown table string.

        Args:
            table: A table object from page.find_tables() with an
                   extract() method returning a list of rows (lists of cells).
            links: GH-339. Resolved page URI links (``_uri_links``' return
                   shape). A link whose rectangle sits inside a cell is
                   wrapped as ``[anchor](uri)`` in that cell's markdown.

        Returns:
            Markdown table string, or empty string if table is empty/invalid.
        """
        try:
            rows = table.extract()
        except Exception:
            return ""

        if not rows:
            return ""

        # GH-339: cell bboxes come from `table.rows`, aligned 1:1 with
        # `table.extract()` (both walk header then data rows in the same
        # order -- verified against a live find_tables() result, not assumed).
        # Best-effort: a malformed table's `.rows` must not cost the page its
        # markdown, only its cell-level links.
        #
        # GH-339 review: PyMuPDF itself ships `None` cells for merged/absent
        # spans (its own table.py guards `cell is None` at several sites), and
        # `fitz.Rect(None)` raises. A naive list comp over `r.cells` would let
        # ONE bad cell blow the whole row-bboxes build via the outer `except`,
        # silently losing every link in the WHOLE table, not just that cell's.
        # Each cell is converted independently -- via `_cell_bbox`, which
        # swallows its own conversion failure -- so a merged/malformed cell
        # costs only itself.
        try:
            row_bboxes = [[_cell_bbox(c) for c in r.cells] for r in table.rows]
        except Exception:
            row_bboxes = []

        # Clean cell values: replace None with empty string, strip whitespace
        #
        # GH-339 review: a link is resolved to AT MOST ONE cell up front
        # (`_assign_links_to_cells`), by majority overlap area -- never
        # passed whole to every intersecting cell. An oversized link
        # rectangle straddling a column rule used to satisfy `intersects()`
        # on BOTH neighbours, and if both cells' text happened to contain the
        # anchor substring, `_apply_links_to_cell` wrapped it in both --
        # fabricating a duplicate value neither vendor emitted.
        link_cells = _assign_links_to_cells(row_bboxes, links) if links else {}
        cleaned: list[list[str]] = []
        for ridx, row in enumerate(rows):
            bboxes = row_bboxes[ridx] if ridx < len(row_bboxes) else []
            cleaned_row: list[str] = []
            for cidx, cell in enumerate(row):
                text = cell.strip() if isinstance(cell, str) else ""
                cell_bbox = bboxes[cidx] if cidx < len(bboxes) else None
                cell_links = link_cells.get((ridx, cidx))
                if text and cell_links and cell_bbox is not None:
                    text = _apply_links_to_cell(text, cell_bbox, cell_links)
                cleaned_row.append(text)
            cleaned.append(cleaned_row)

        if not cleaned:
            return ""

        # Build markdown table
        col_count = max(len(row) for row in cleaned)
        # Pad rows to uniform column count
        for row in cleaned:
            while len(row) < col_count:
                row.append("")

        lines: list[str] = []

        # Header row
        header = cleaned[0]
        lines.append("| " + " | ".join(header) + " |")

        # Separator
        lines.append("| " + " | ".join("---" for _ in header) + " |")

        # Data rows
        for row in cleaned[1:]:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Low-level page analysis helpers
    # ------------------------------------------------------------------

    def _count_fonts(self, page: fitz.Page) -> int:
        """Count distinct fonts used on a page.

        Born-digital pages typically use 2-6 fonts (body, bold, italic, math).
        Scanned pages with OCR layers often use 0 or 1 font.
        """
        fonts = page.get_fonts()
        # Each font entry is (xref, ext, type, basefont, name, encoding)
        unique_names = {f[3] for f in fonts if f[3]}
        return len(unique_names)

    def _has_images(self, page: fitz.Page) -> bool:
        """Check if the page has embedded raster images.

        Scanned pages are essentially large images. Born-digital pages may
        have images too (figures), but combined with a rich text layer.
        """
        images = page.get_images()
        return len(images) > 0

    def _has_invisible_text_over_raster(self, page: fitz.Page) -> bool:
        """#961: the page's text is mostly invisible (render mode 3, by characters) AND
        the UNION of its raster images, clipped to the page, covers >=
        ``RASTER_DOMINANCE_RATIO`` of it.

        A sum of image boxes would let overlapping images inflate coverage, and "any
        invisible span" would re-route a born-digital page with a background image plus a
        little invisible accessibility text; a scan's old OCR layer is the page's text.
        Coverage is computed first and the (costlier) text trace is skipped when there is
        not enough raster, so a born-digital page pays only ``get_image_info``.
        Visibility comes from the text layer's own ``alpha`` (#1189), not from
        ``get_texttrace``, which aborts the interpreter on some PyMuPDF versions --
        see :func:`socr.tables.source_evidence.text_layer_invisible_char_counts`.

        Raises on a PyMuPDF failure; the caller fails closed.
        """
        from socr.tables.source_evidence import text_layer_invisible_char_counts

        page_area = page.rect.get_area()
        if page_area <= 0:
            return False
        boxes = [fitz.Rect(info["bbox"]) for info in page.get_image_info() if info.get("bbox")]
        if _union_area(boxes, page.rect) / page_area < self.RASTER_DOMINANCE_RATIO:
            return False
        invisible, total = text_layer_invisible_char_counts(page)
        return invisible * 2 > total

    def refused_layer_can_judge(self, page: fitz.Page) -> bool:
        """#1267: may a page this classifier refused have its layer used to judge a reading?

        Asked only of a page refused for excessive spacing alone (``refused_for_spacing_alone``):
        dense number tables read that way on real layers, while every other refusal doubts the
        layer's characters. The prior-OCR findings are incomplete after a refusal, and each of them
        can miss a layer over an inset or non-opaque raster, so this does not ask them. An earlier OCR run needs a
        scan to read, so a refused page judges only when it holds no image at all and its text is
        mostly visible. Its own minimums tell a real layer from a stamp. Fails closed: an unreadable
        page cannot judge.
        """
        from socr.tables.source_evidence import text_layer_invisible_char_counts

        try:
            text, _zw, _spaces = clean_native_text(self._native_projection_text(page))
            if len(text) < self.MIN_CHARS_FOR_TEXT_LAYER:
                return False
            if len(text.split()) < self.MIN_WORDS_PER_PAGE:
                return False
            if page.get_image_info():
                return False
            invisible, total = text_layer_invisible_char_counts(page)
            return invisible * 2 <= total
        except Exception:
            logger.warning("#1267: refused-layer scan failed", exc_info=True)
            return False

    def _read_document_furniture(self, doc) -> None:
        """#1156: read this document's repetition evidence onto the detector, once.

        Repetition is a property of the DOCUMENT, so it cannot be derived from the page
        the predicate is asked about. A failure leaves both sets empty, which can only
        make the prior-OCR predicate QUIETER (a page with any visible word then keeps its
        own text) -- never louder.

        The attribute is NOT named after the method it comes from (Argon, re-review):
        assigning ``self._folio_slots`` overwrote the method with a frozenset, so the
        SECOND document raised ``'frozenset' object is not callable``, the except below
        swallowed it, both sets reset to empty -- and every prior-OCR scan with a header
        or a folio after document one went undetected. ``UnifiedPipeline`` reuses one
        detector for the whole run, so that was every document but the first.

        Called from BOTH entry points for the same reason: the single-page route shares
        the detector, so leaving the previous document's furniture in place would judge
        this page against another document's running headers.
        """
        try:
            self._repeated_slots = self._repeated_text_slots(doc)
            self._doc_folio_slots = self._folio_slots(doc, self._repeated_slots)
        except Exception:
            logger.warning("#1156: repeated-slot scan failed", exc_info=True)
            self._repeated_slots = frozenset()
            self._doc_folio_slots = frozenset()

    #: #1156: the same WORD printed at the same place on at least this many pages is page
    #: furniture. Two is the smallest number that is a repeat at all; it is a definition,
    #: not a tuned cut.
    #:
    #: Round 2 (Astra P1): this counted POSITIONS only, so two slide-like pages whose
    #: body columns happen to align made the body itself "furniture" and the pages read
    #: as bare scans. The text is part of the key again. The cost is a folio whose digits
    #: change per page ("101 of 107"): its slot is no longer furniture, so a page carrying
    #: one keeps a word of its own and is not called a scan. That is the conservative
    #: direction -- a missed scan is a page that keeps today's behaviour, a false scan is
    #: a born-digital page whose text stops being trusted.
    MIN_SLOT_PAGES = 2

    @staticmethod
    def _declares_transparency_following_references(page) -> bool:
        """The same question as ``_page_declares_transparency``, following references.

        Measured (``scratch/1156a/extgstate_probe.py``, 598 pages of 150 corpus PDFs): the
        page-level reader below finds partial alpha on **0** pages, because standard
        generators write ``/ExtGState << /GS0 15 0 R >>`` and keep ``/ca 0.5`` inside
        object 15. Following those references finds it on 76. So that guard, added for
        Astra's round-2 finding, has never fired on any corpus page.

        It is NOT simply switched on, because the two consumers of opacity need OPPOSITE
        failure directions and this flag is page-level, not per-image:

        * the WITNESS test asks "did anything independent read these pixels?", and a wrong
          "yes" lets a table skip row verification -- the weakening found four times. Here
          more suspicion is pure gain, so the witness uses THIS reader.
        * the DETECTOR asks "is the page's text hidden under an opaque raster?", and a
          wrong "no" ships a prior-OCR layer as trusted native, which is the harm #1156
          exists to prevent. Measured: switching this reader on there loses 2 detections
          of 594 pages, and both are genuine JSTOR scans (100% render-mode-3 text under
          full-page rasters). So ``detect`` keeps the page-level reader and its measured
          80 detections.

        A per-IMAGE answer would need the graphics state at each placement, which means
        tracking ``gs`` through the content stream; that is a PDF interpreter, and
        reimplementing one in Python miscomputes geometry. Splitting by consumer is the
        honest bound instead: each side errs the way that adds checks.

        A PyMuPDF failure propagates here too, for the reason given on
        ``_page_declares_transparency``; the witness keeps its direction through
        ``page_has_opaque_page_covering_raster``'s own catch.
        """
        doc = page.parent
        resources = doc.xref_get_key(page.xref, "Resources")
        if resources[0] == "xref":
            ext = doc.xref_get_key(int(resources[1].split()[0]), "ExtGState")
        elif resources[0] == "dict":
            ext = ("dict", resources[1])
        else:
            return False
        if ext[0] == "null":
            return False
        text = ext[1]
        if ext[0] == "xref":
            text = doc.xref_object(int(ext[1].split()[0]), compressed=True)
        blobs = [text or ""]
        for xref in {int(m) for m in _INDIRECT_REF_RE.findall(blobs[0])}:
            blobs.append(doc.xref_object(xref, compressed=True) or "")
        for blob in blobs:
            if _any_alpha_below_one(blob):
                return True
            # A soft mask makes the state transparent without naming an alpha.
            if "/SMask" in blob and "/SMask /None" not in blob:
                return True
        return False

    @staticmethod
    def _page_declares_transparency(page) -> bool:
        """True when the page's resources declare any graphics state with alpha < 1.

        #1156 round 2 (Astra P1): an image drawn under such a state can be invisible
        however opaque its own pixels are, and ``get_image_info`` says nothing about it.
        The whole page is then treated as UNKNOWN opacity rather than opaque: a page
        that declares no partial alpha anywhere is the positive case.

        A PyMuPDF failure PROPAGATES (round 2, r-uben blocker 5): the document reads below
        sit outside any try, and only the parsing of an already-fetched string is guarded,
        in ``_any_alpha_below_one``. The two cannot be told apart by exception type --
        ``xref_get_key`` raises ``ValueError("bad xref")`` and so does ``float()`` on a
        non-numeric alpha -- so they are separated by WHERE instead. This reader also does
        NOT follow indirect references; ``_declares_transparency_following_references``
        is the one that does, and the split is by consumer, not by accident.
        """
        doc = page.parent
        resources = doc.xref_get_key(page.xref, "Resources")
        if resources[0] == "xref":
            res_xref = int(resources[1].split()[0])
            ext = doc.xref_get_key(res_xref, "ExtGState")
        elif resources[0] == "dict":
            ext = ("dict", resources[1])
        else:
            return False
        if ext[0] == "null":
            return False
        text = ext[1]
        if ext[0] == "xref":
            text = doc.xref_object(int(ext[1].split()[0]), compressed=True)
        return _any_alpha_below_one(text)

    @staticmethod
    def _image_is_opaque(doc, info: dict, page_declares_transparency: bool) -> bool:
        """Positive evidence that this image paints over what is beneath it.

        Round 2 (Astra P1): the previous test read MISSING metadata as opaque, so an
        image with alpha 0 -- which leaves the rendered pixels byte-identical -- still
        counted as covering the text under it. Every clause here must be answered
        affirmatively; anything unknown means NOT opaque.

        A PyMuPDF failure RAISES rather than answering (round 1, r-uben blocker 3). It used
        to answer the "cautious" value, and that word hid an asymmetry: the two consumers of
        opacity need opposite failure directions, exactly as the two transparency readers do.
        Swallowing made every image read not-opaque, so ``_has_prior_ocr_layer`` RETURNED
        False instead of raising, its caller's ``except`` never ran, and
        ``prior_ocr_layer_scan_failed`` was unreachable from a PyMuPDF failure. Measured at
        ``process()`` on the painted-under fixture: the document went from ERROR to clean
        SUCCESS, the page from WARNING to SUCCESS, the mark vanished, and the layer's
        numbers shipped unflagged. Raising makes the detector answer "unknown", which is
        suspicion; the witness keeps its own direction because
        ``page_has_opaque_page_covering_raster`` catches and returns False. Measured cost:
        these reads raised on 0 of 318 probe-set pages.
        """
        if page_declares_transparency:
            return False
        if "has-mask" not in info or info["has-mask"]:
            return False
        xref = info.get("xref")
        if not xref:
            return False
        # Raises on a PyMuPDF failure; see the note in the docstring.
        if doc.xref_get_key(xref, "SMask")[0] != "null":
            return False
        if doc.xref_get_key(xref, "ImageMask")[0] != "null":
            return False
        return True

    @staticmethod
    def _repeated_text_slots(doc) -> frozenset:
        """Word origins this document prints on ``MIN_SLOT_PAGES`` or more pages."""
        import collections

        pages: collections.Counter = collections.Counter()
        for page in doc:
            try:
                words = page.get_text("words")
            except Exception:  # one unreadable page costs its own evidence, not the document
                continue
            pages.update({(str(w[4]).casefold(), round(w[0], 1), round(w[1], 1)) for w in words})
        return frozenset(k for k, n in pages.items() if n >= BornDigitalDetector.MIN_SLOT_PAGES)

    @staticmethod
    def _folio_slots(doc, repeated_slots: frozenset) -> frozenset:
        """Slots that hold a PAGE NUMBER, by construction rather than by looking small.

        Round 2: furniture is "the same word at the same place", which a folio fails --
        its digits change on every page. The positive evidence that a slot is a folio is
        the counting itself: the same slot, beside surrounding text the document repeats,
        holding an integer whose value minus its page index is CONSTANT. That allows
        pages where the number is absent (the slot is simply unobserved there) while
        forbidding reversals and jumps, so aligned body text cannot fake it -- body
        columns would have to count upwards in step with the page number to qualify.
        """
        import collections

        seen: dict[tuple[float, float], dict[int, int]] = collections.defaultdict(dict)
        for index, page in enumerate(doc):
            try:
                words = list(page.get_text("words"))
            except Exception:
                continue
            by_line: dict[float, list] = collections.defaultdict(list)
            for word in words:
                by_line[round(word[1], 1)].append(word)
            for word in words:
                text = str(word[4]).strip()
                if not text.isdigit():
                    continue
                line = by_line[round(word[1], 1)]
                has_repeated_neighbour = any(
                    other is not word
                    and (str(other[4]).casefold(), round(other[0], 1), round(other[1], 1))
                    in repeated_slots
                    for other in line
                )
                if not has_repeated_neighbour:
                    continue
                seen[(round(word[0], 1), round(word[1], 1))][index] = int(text)
        folios = set()
        for slot, observations in seen.items():
            if len(observations) < BornDigitalDetector.MIN_SLOT_PAGES:
                continue
            if len({value - index for index, value in observations.items()}) == 1:
                folios.add(slot)
        return frozenset(folios)

    def _has_prior_ocr_layer(
        self,
        page: fitz.Page,
        repeated_slots: frozenset,
        folio_slots: frozenset = frozenset(),
        *,
        strict_transparency: bool = False,
    ) -> bool:
        """#1156: the page's text is an earlier OCR run, by positive evidence only.

        Read from ``get_bboxlog`` -- the page's drawing operations in order -- and NOT
        from ``get_texttrace``, which aborts the process on some documents (610 pages of
        one Fed pass, uncatchable by ``except``). All three must hold:

        1. opaque rasters cover ``RASTER_DOMINANCE_RATIO`` of the page by UNION, so a scan
           stored as strips counts (Kim-Verrecchia p1-36: 29 tiles, largest 3.5%);
        2. the page carries text the reader cannot see: render mode 3 (``ignore-text``),
           or text drawn BEFORE a later opaque image that contains it -- the shape #961
           cannot see, and the one every CHECKED page in the Fed pilot had;
        3. it keeps no visible text of its own: every visible word sits at a repeated
           slot. A page that still prints its own words is a born-digital page with an
           overlay, not a scan (Gentzkow p30: 0.87 raster, 265 words of its own).

        A document of one page repeats nothing, so it yields no evidence and returns
        False: absence of evidence is not suspicion. Raises on a PyMuPDF failure; the
        caller fails closed.
        """
        rect = page.rect
        page_area = abs(rect.get_area())
        if page_area <= 0:
            return False
        infos = page.get_image_info(xrefs=True)
        # ``strict_transparency`` follows indirect graphics states; see
        # ``_declares_transparency_following_references`` for why only the witness does.
        declares_alpha = (
            self._declares_transparency_following_references(page)
            if strict_transparency
            else self._page_declares_transparency(page)
        )
        images: list[tuple[int, fitz.Rect, bool]] = []
        texts: list[tuple[int, fitz.Rect, bool]] = []
        for seq, (kind, bbox) in enumerate(page.get_bboxlog()):
            box = fitz.Rect(bbox) & rect
            if box.is_empty:
                continue
            if "image" in kind:
                info = _image_info_for_box(infos, fitz.Rect(bbox), rect)
                opaque = self._image_is_opaque(page.parent, info, declares_alpha)
                images.append((seq, box, opaque))
            elif kind in ("fill-text", "stroke-text", "ignore-text"):
                texts.append((seq, box, kind == "ignore-text"))
        opaque_boxes = [box for _seq, box, opaque in images if opaque]
        if _union_area(opaque_boxes, rect) / page_area < self.RASTER_DOMINANCE_RATIO:
            return False

        hidden: list[fitz.Rect] = []
        visible: list[fitz.Rect] = []
        for seq, box, invisible in texts:
            # Against the UNION of the later opaque images, not one of them: a scan
            # stored as strips paints a line that straddles two tiles, and asking any
            # SINGLE tile to contain it leaves such lines looking visible (4 of 12 on a
            # 29-strip page). ``math.isclose`` is float tolerance on an area equality,
            # not a threshold on the evidence.
            later = [
                (img + (-_SEAM_PT, -_SEAM_PT, _SEAM_PT, _SEAM_PT)) & box
                for s, img, opaque in images
                if s > seq and opaque
            ]
            box_area = abs(box.get_area())
            painted_over = box_area > 0 and math.isclose(
                _union_area([r for r in later if not r.is_empty], box),
                box_area,
                rel_tol=1e-6,
            )
            (hidden if invisible or painted_over else visible).append(box)
        if not hidden:
            return False
        if not visible:
            return True
        for word in page.get_text("words"):
            word_box = fitz.Rect(word[:4])
            if not any(not (word_box & box).is_empty for box in visible):
                continue
            key = (str(word[4]).casefold(), round(word[0], 1), round(word[1], 1))
            if (
                key not in repeated_slots
                and (round(word[0], 1), round(word[1], 1)) not in folio_slots
            ):
                return False  # the page prints a word of its own: not a bare scan
        return True

    @staticmethod
    def _raster_coverage(page: fitz.Page) -> float:
        """Fraction of page area covered by embedded raster images (0.0 – 1.0).

        Uses ``page.get_image_info()`` which returns per-image bounding boxes in
        PDF user-space coordinates (same coordinate system as ``page.rect``).

        Area is computed as the SUM of individual image bbox areas, clamped to
        the page area, rather than a union bounding box.  Union would overcount
        for non-overlapping images (e.g. two small charts placed side-by-side
        would give a bounding box that covers the gap between them).  Summing
        individual areas slightly overcounts for overlapping images (rare in
        practice), but never exceeds 1.0 after clamping — still safe for a
        dominance threshold comparison.

        Returns 0.0 on any exception so that a buggy or unavailable API never
        wrongly gates an otherwise clean classification.
        """
        try:
            page_area = page.rect.get_area()
            if page_area <= 0:
                return 0.0
            image_area_sum = sum(
                fitz.Rect(info["bbox"]).get_area()
                for info in page.get_image_info()
                if info.get("bbox")
            )
            return min(image_area_sum / page_area, 1.0)
        except Exception:
            return 0.0

    def _encoding_corruption_ratio(self, text: str) -> float:
        """Fraction of word tokens that show font/ToUnicode encoding corruption.

        Catches the failure mode the garbage-char check misses: VALID characters
        in wrong positions from a broken font map. Three structural signals, none
        of which clean prose produces in quantity:

        - mid-word capital ("ofFinancial", "FrenchfJoumal") — a capital after a
          lowercase inside a token, from dropped inter-word spaces;
        - slash-for-digit ("(/997)", "/53") — a stroke glyph decoded as '/';
        - run-on tokens (>= 16 chars) — fused words.

        Returns 0.0 for fewer than 20 alpha tokens (too little to judge).
        """
        tokens = text.split()
        alpha = [t for t in tokens if any(c.isalpha() for c in t)]
        if len(alpha) < 20:
            return 0.0
        midcap = sum(1 for t in alpha if re.search(r"[a-z][A-Z]", t))
        slash_digit = sum(1 for t in tokens if re.search(r"/\d|\d/|\(/", t))
        run_on = sum(1 for t in alpha if len(t) >= 16)
        return (midcap + slash_digit + run_on) / len(alpha)

    def _garbage_ratio(self, text: str) -> float:
        """Ratio of garbage characters to total characters.

        Garbage = control chars, replacement chars, private-use-area chars,
        and other non-printable characters that shouldn't appear in real text.
        """
        if not text:
            return 0.0

        garbage_count = 0
        for ch in text:
            cp = ord(ch)
            # Control chars (except newline, tab, carriage return)
            if cp < 0x20 and cp not in (0x09, 0x0A, 0x0D):
                garbage_count += 1
            # Replacement character
            elif cp == 0xFFFD:
                garbage_count += 1
            # Private use area
            elif 0xE000 <= cp <= 0xF8FF:
                garbage_count += 1
            # Surrogates (should not appear in valid text)
            elif 0xD800 <= cp <= 0xDFFF:
                garbage_count += 1

        return garbage_count / len(text)

    def _compute_confidence(
        self,
        char_count: int,
        word_count: int,
        garbage_ratio: float,
        space_ratio: float,
        avg_word_len: float,
        font_count: int,
        has_images: bool,
    ) -> float:
        """Compute confidence score for born-digital classification.

        Starts at a base confidence and adjusts based on signal strength.
        More text, more fonts, lower garbage = higher confidence.
        """
        confidence = 0.80

        # More text = more confident
        if word_count > 100:
            confidence += 0.05
        if word_count > 300:
            confidence += 0.05

        # Very clean text = more confident
        if garbage_ratio < 0.01:
            confidence += 0.03

        # Multiple fonts = clearly authored, not OCR
        if font_count >= 2:
            confidence += 0.03
        if font_count >= 4:
            confidence += 0.02

        # Normal word lengths
        if 3.5 <= avg_word_len <= 7.0:
            confidence += 0.02

        return min(confidence, 1.0)
