"""Math-font, printed-fraction mojibake, PUA, and garbled-math detection signals.

Extracted from :mod:`socr.core.born_digital` (W3-04). All symbols remain
re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

import fitz

# Font families used exclusively for typeset mathematics in LaTeX/LuaTeX/XeTeX.
# These appear in basefont names regardless of whether PyMuPDF's text extraction
# still looks like math — which it often doesn't (subscripts flattened, Greek
# dropped, reading order broken).  A single match means the page has real math.
#
# Uses re.search (not re.match) to handle subset-prefixed names like
# "ABCDEF+CMMI10".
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


def corrupt_math_mojibake_count(text: str) -> int:
    """Count delimiter/operator font-map mojibake glyphs (``ð``, ``Þ``, ``þ``, ``Ð``,
    and operator-position ``¼``, ``½``, ``¾``) in ``text``, excluding C0 control bytes
    (which are owned by the dedicated control-byte detector, GH-990 / GH-1306).
    """
    total = 0
    for line in text.split("\n"):
        for i, ch in enumerate(line):
            if ch in _MATH_DELIMITER_MOJIBAKE_CHARS or (
                ch in _VULGAR_FRACTION_CHARS and not _is_printed_fraction(line, i)
            ):
                total += 1
    return total


def line_has_corrupt_math(line: str) -> bool:
    """True if a line contains font-map mojibake standing in for math symbols."""
    return corrupt_math_glyph_count(line) > 0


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
    r"R?MT(?:MI|SYN?|EX)B?$|MT-?Extra|BLEX|RBLMI|MathematicalPi|UniMath|MnSymbol|"
    r"Universal-GreekwithMath|Libertin(?:e|us)\w*Math|EuclidMath|XCharterMath|"
    r"Fourier-Math|MathDesign|Cambria Math|MathTechnical|LucidaMath|AdvMathPack|TeX-math)"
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


#: #1517: TeX OMX Math-Extension fonts (CMEX, EUEX, TXEX, PXEX, FMX, LMMathExtension,
#: MLMMathExtension). These fonts encode big operators (\int -> 'Z', \sum -> 'P',
#: \prod -> 'Q'), wide accents (\widetilde -> 'e'), and big delimiters (\Big) -> '!',
#: \big( -> '\x10'), NEVER literal ASCII letters, control bytes, or non-bracket symbols.
#: #1528: both alternatives require a right boundary (digits, end of name, '-' or '_'),
#: so a font like ``CMEXfoo`` does not match.
_MATH_EXTENSION_FONT_RE = re.compile(
    r"(?:^|[+\-_])(?:CMEX|EUEX|TXEX|PXEX|FMX)\d*(?:$|[-_])|MathExtension\d*(?:$|[-_])",
    re.IGNORECASE,
)
_MATH_EXTENSION_GARBLED_PUNCT = frozenset("!@#$%&*;:<>?`~\"'^")


def _math_extension_garbled_count(text: str, font: str) -> int:
    """Count OMX-garbled characters emitted by a TeX Math-Extension font (#1517)."""
    if not text or not font or not _MATH_EXTENSION_FONT_RE.search(font):
        return 0
    return sum(
        1
        for ch in text
        if ch.isascii()
        and (
            ch.isalnum() or ord(ch) < 0x20 or ord(ch) == 0x7F or ch in _MATH_EXTENSION_GARBLED_PUNCT
        )
    )


#: #1529: CMSY symbol fonts (CMSY, TXSY, PXSY, and the OpenType symbol faces
#: LMMathSymbols / MLMMathSymbols). These fonts encode operators and relations
#: (\prime, \minus, \cdot, \in, \sim, \pm, \times, \leq, \geq) as non-ASCII
#: symbols, NEVER literal ASCII letters, digits, or C0 bytes. Mapped correctly
#: they extract as their Unicode symbol; a span showing raw ASCII lowercase,
#: digits, control bytes, or symbol-slot punctuation (``6`` for \neq, ``0`` for
#: \prime, ``f``/``g`` for minus, ``!`` for ',') carries no valid Unicode math
#: mapping. ASCII uppercase is excluded: \mathcal letters live in CMSY and are
#: clean. Brackets, backslash, braces, and the bar observe clean in the corpus.
_CMSY_SYMBOLS_FONT_RE = re.compile(r"(?i)(CMSY|TXSY|PXSY|LMMathSymbols|MLMMathSymbols)")
_CMSY_CLEAN_PUNCT = frozenset("()[]\\{}| ")


def _cmsy_garbled_count(text: str, font: str) -> int:
    """Count garbled characters emitted by a CMSY symbol font (#1529)."""
    if not text or not font or not _CMSY_SYMBOLS_FONT_RE.search(font):
        return 0
    n = 0
    for ch in text:
        if ch in _CMSY_CLEAN_PUNCT:
            continue
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            n += 1
        elif ch.isascii() and (ch.islower() or ch.isdigit() or not ch.isalnum()):
            n += 1
    return n


#: #1529: a subscript/superscript span split onto its own dict line breaks the
#: shipped reading order (``\beta'\n1PMUt`` instead of ``\beta'_1 PMU_t``). The
#: split counts only in display-math context: both lines share the same visual
#: row (vertical overlap at least half the smaller line's height), the next
#: line starts with a script-size span offset from its own baseline, both
#: lines are at most half the page's 90th-percentile line width (prose lines
#: run full width), and the pair carries a math mark (Greek, relation, or
#: operator). Bound and gate calibrated on cieslak-hansen p25 Eq. (11) vs the
#: 1,190 clean non-Fed academic pages (see docs/log note); full prose-width
#: lines never fire.
_SPLIT_SCRIPT_SIZE_RATIO = 0.85
_SPLIT_MAIN_SIZE_RATIO = 0.8
_SPLIT_Y_OVERLAP_RATIO = 0.5
_SPLIT_CENTER_MIN_OFFSET = 0.8  # points
_SPLIT_DISPLAY_WIDTH_FACTOR = 0.5
_SPLIT_MATHY_RE = re.compile(r"[α-ωΑ-Ω=≡∈≥≤→←±×·−]")


def _split_script_runs(page) -> int:
    """Count subscript/superscript runs split onto a separate line (#1529).

    Defensive: a span without geometry (synthetic pages) cannot be a split,
    so it is ignored rather than raising.
    """
    from collections import Counter

    lines: list[tuple[int, list[dict]]] = []
    all_spans: list[dict] = []
    widths: list[float] = []
    for block_index, line_index, span in iter_page_span_records(page):
        if "bbox" not in span or "size" not in span:
            continue
        if not lines or lines[-1][0] != (block_index, line_index):
            lines.append(((block_index, line_index), []))
        lines[-1][1].append(span)
        all_spans.append(span)

    def _bbox(spans: list[dict]) -> tuple[float, float, float, float]:
        return (
            min(s["bbox"][0] for s in spans),
            min(s["bbox"][1] for s in spans),
            max(s["bbox"][2] for s in spans),
            max(s["bbox"][3] for s in spans),
        )

    if not lines or not all_spans:
        return 0
    dom = Counter(round(s["size"], 2) for s in all_spans).most_common(1)[0][0]
    if not dom:
        return 0
    bboxes = [_bbox(spans) for (_key, spans) in lines]
    widths = sorted(b[2] - b[0] for b in bboxes)
    w90 = widths[(len(widths) * 9 - 1) // 10]
    events = 0
    for i in range(len(lines) - 1):
        (block_a, _la), spans_a = lines[i]
        (block_b, _lb), spans_b = lines[i + 1]
        if block_a != block_b:
            continue
        b1, b2 = bboxes[i], bboxes[i + 1]
        ov = min(b1[3], b2[3]) - max(b1[1], b2[1])
        height = min(b1[3] - b1[1], b2[3] - b2[1])
        if ov <= 0 or height <= 0 or ov < _SPLIT_Y_OVERLAP_RATIO * height:
            continue
        if (b1[2] - b1[0]) > _SPLIT_DISPLAY_WIDTH_FACTOR * w90 or (
            b2[2] - b2[0]
        ) > _SPLIT_DISPLAY_WIDTH_FACTOR * w90:
            continue
        body_b = [s for s in spans_b if (s.get("text") or "").strip()]
        if not body_b:
            continue
        first = body_b[0]
        if first["size"] > _SPLIT_SCRIPT_SIZE_RATIO * dom:
            continue
        mains = [s for s in spans_b if s["size"] >= _SPLIT_MAIN_SIZE_RATIO * dom]
        if not mains:
            continue
        main_center = sum((s["bbox"][1] + s["bbox"][3]) / 2 for s in mains) / len(mains)
        first_center = (first["bbox"][1] + first["bbox"][3]) / 2
        if abs(first_center - main_center) < _SPLIT_CENTER_MIN_OFFSET:
            continue
        both = "".join(s.get("text") or "" for s in spans_a) + "".join(
            s.get("text") or "" for s in spans_b
        )
        if not _SPLIT_MATHY_RE.search(both):
            continue
        events += 1
    return events


_ADVP_FONT_RE = re.compile(r"(?:^|\+)AdvP[0-9A-Fa-f]{4,}")
_ADVP_COLON_DECIMAL_RE = re.compile(r"(?<!\d):\d")


def _advp_colon_decimal_hits(page) -> int:
    """Count Advent/3B2 hashed publisher math-font spans (``AdvP*``) that encode
    a decimal point as ``:`` before digits (e.g. ``h > :44``, ``:2=:2``, ``:69``).

    Matches ``(?<!\\d):\\d`` across the span and its immediate neighbors so time
    literals (``12:30``) and ratios (``2:1``) are excluded.
    """
    hits = 0
    for block in page.get_text("dict").get("blocks", ()):
        for line in block.get("lines", ()):
            spans = line.get("spans", ())
            for i, sp in enumerate(spans):
                if not _ADVP_FONT_RE.search(sp.get("font") or ""):
                    continue
                text = sp.get("text") or ""
                if ":" not in text:
                    continue
                prev_text = spans[i - 1].get("text") or "" if i > 0 else ""
                next_text = spans[i + 1].get("text") or "" if i + 1 < len(spans) else ""
                if _ADVP_COLON_DECIMAL_RE.search(prev_text[-1:] + text + next_text[:1]):
                    hits += 1
    return hits


_FLATTENED_EXP_SIZE_RATIO = 0.78
_FLATTENED_EXP_RISE_RATIO = 0.18


def _flattened_math_exponents(page) -> int:
    """Count raised script-size superscript exponents on math-font lines that
    flat native extraction collapses into adjacent factors (e.g. ``-(a_i - ω)^2``
    -> ``-(ai - ω)2``, ``[0, 1]^{d_i}`` -> ``[0, 1]di``, ``σ^2`` -> ``σ2``).

    Scoped strictly to spans immediately following a listed math-font span or a
    closing delimiter ``)]}`` right after a math-font span, so ordinary prose
    footnote superscripts never trigger.
    """
    hits = 0
    for block in page.get_text("dict").get("blocks", ()):
        for line in block.get("lines", ()):
            spans = [sp for sp in line.get("spans", ()) if (sp.get("text") or "").strip()]
            if not any(is_math_font(sp.get("font") or "") for sp in spans):
                continue
            for i in range(1, len(spans)):
                prev, cur = spans[i - 1], spans[i]
                psize = float(prev.get("size") or 0.0)
                csize = float(cur.get("size") or 0.0)
                if psize <= 0.0 or csize <= 0.0 or csize > _FLATTENED_EXP_SIZE_RATIO * psize:
                    continue
                p_orig = prev.get("origin")
                c_orig = cur.get("origin")
                if not p_orig or not c_orig:
                    continue
                if float(p_orig[1]) - float(c_orig[1]) < _FLATTENED_EXP_RISE_RATIO * psize:
                    continue
                ptxt = (prev.get("text") or "").rstrip()
                ctxt = (cur.get("text") or "").strip()
                if not ptxt or not ctxt:
                    continue
                prev_is_math = bool(is_math_font(prev.get("font") or ""))
                prev_is_math_closer = (
                    ptxt[-1] in ")]}"
                    and i >= 2
                    and bool(is_math_font(spans[i - 2].get("font") or ""))
                )
                if not (prev_is_math or prev_is_math_closer):
                    continue
                if ctxt[0].isdigit() or bool(is_math_font(cur.get("font") or "")):
                    hits += 1
    return hits


_SHREDDED_SYMBOL_MATH_OPS = frozenset("=+−≤≥∑∫∏∞≠≈∂")
_MIN_SHREDDED_SYMBOL_OP_LINES = 2
_MAX_SHREDDED_SYMBOL_OP_LINE_CHARS = 8


def _shredded_symbol_math_ops(page) -> int:
    """Count isolated Symbol/SymbolMT lines carrying only short math operators.

    Word/MathType PDFs (e.g. Christiano et al. 2010) emit displayed equations
    by placing each Symbol-font operator (``=``, ``+``, ``−``, ``≤``) on its
    own standalone PyMuPDF line while leaving Greek letters and prose in
    ordinary body fonts. Prose with an inline Symbol Greek letter or bullet
    never produces standalone Symbol-only operator lines; requiring at least
    two such lines catches shredded Symbol equations with zero prose FPs.
    """
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return 0
    hits = 0
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if (s.get("text") or "").strip()]
            if not spans:
                continue
            if all(_SYMBOL_ENCODED_FONT_RE.search(s.get("font", "") or "") for s in spans):
                txt = "".join(s.get("text", "") for s in spans).strip()
                if len(txt) <= _MAX_SHREDDED_SYMBOL_OP_LINE_CHARS and any(
                    ch in _SHREDDED_SYMBOL_MATH_OPS for ch in txt
                ):
                    hits += 1
    return hits if hits >= _MIN_SHREDDED_SYMBOL_OP_LINES else 0


@dataclass(frozen=True)
class GarbledMathSignals:
    """#960/#1517/#1529: evidence that the native text layer garbled the page's math.

    Each field counts characters (or runs); any non-zero field is a hit.
    The union of the signals is the garbled-math detector: private-use glyphs,
    math-alphanumeric codepoints, misdecoded script letters, unlisted math-font
    chars, math-extension OMX garble, CMSY symbol garble, split subscript/superscript
    runs, Advent/3B2 ``AdvP*`` decimal-as-colon garble, and flattened math
    superscript exponents.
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
    #: #1517: OMX-garbled big operators/delimiters/accents from TeX Math-Extension fonts.
    math_extension_garbled_chars: int = 0
    #: #1529: ASCII/control garble from CMSY symbol fonts (raw operator slots).
    cmsy_garbled_chars: int = 0
    #: #1529: subscript/superscript runs split onto their own text line.
    split_script_runs: int = 0
    #: Advent/3B2 ``AdvP*`` publisher math font encoding decimal ``.`` as ``:`` before digits.
    advp_colon_decimals: int = 0
    #: Raised superscript exponents on math-font lines flattened into adjacent factors.
    flattened_math_exponents: int = 0
    #: Isolated Symbol/SymbolMT lines carrying only short math operators (shredded MathType eqs).
    shredded_symbol_math_ops: int = 0

    @property
    def fired(self) -> bool:
        return bool(
            self.private_use
            or self.math_alphanumeric
            or self.misdecoded_script_letters
            or self.unlisted_math_font_chars
            or self.math_extension_garbled_chars
            or self.cmsy_garbled_chars
            or self.split_script_runs
            or self.advp_colon_decimals
            or self.flattened_math_exponents
            or self.shredded_symbol_math_ops
        )

    def nonzero(self) -> dict[str, int]:
        """The hit counts, keyed by signal name; empty when nothing fired."""
        counts = {
            "private_use": self.private_use,
            "math_alphanumeric": self.math_alphanumeric,
            "misdecoded_script_letters": self.misdecoded_script_letters,
            "unlisted_math_font_chars": self.unlisted_math_font_chars,
            "math_extension_garbled_chars": self.math_extension_garbled_chars,
            "cmsy_garbled_chars": self.cmsy_garbled_chars,
            "split_script_runs": self.split_script_runs,
            "advp_colon_decimals": self.advp_colon_decimals,
            "flattened_math_exponents": self.flattened_math_exponents,
            "shredded_symbol_math_ops": self.shredded_symbol_math_ops,
        }
        return {k: v for k, v in counts.items() if v}


class _MathSignalsMixin:
    """Math-font, mojibake, and LaTeX-markup detectors for ``BornDigitalDetector``."""

    if TYPE_CHECKING:
        MIN_MATH_CORRUPTION_GLYPHS: int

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
