"""#1294: which words of a page's own text layer is the shipped page owed?

The 2026-11-11 audit found SUCCESS pages that had lost words their PDF prints ("Core PCE
inflation" shipped as "PCE inflation", "seasonally adjusted annual rates" and "projected"
gone), and no check compared shipped words with the layer: ``text_layer_numbers`` and
``text_layer_drops`` compare numbers, on model readings only.

This module is the words side. :func:`word_reference_from_page` reads the page once, at
page analysis, and keeps every word a reader of the page is owed, minus two classes that a
correct page legitimately does not carry as text (each measured on the Fed gold pages,
2026-11-12, see ``docs/log/2026-11-12_1294-text-layer-words.md``):

* **Repeated text at the page edge** -- a word at a repeated slot (the document's running
  heads, release stamps, classification banners; ``born_digital._repeated_text_slots``) that
  lies above every lettered body word, below every one, or in a block set against the
  page's writing direction. Repeated text INSIDE the body is kept: a table heading repeated
  on every page ("percentage point contribution to growth") is content, and excusing all
  repeated text hid real losses.
* **Words inside a chart or image box** are kept apart (:attr:`WordReference.figure_text`):
  they are owed only when the page does not ship the figure as a picture.

:func:`missing_words` compares a shipped page with the reference. It is a multiset
difference over words of at least :data:`MIN_WORD_LETTERS` letters, with three rescues for
differences that are not losses: a line-break hyphen (the layer's ``Home-``/``builders`` is
the shipped ``Homebuilders``), a join of consecutive shipped words (the layer's fused
``onthe``, the page's split ``head winds``), a ligature whose second glyph the layer
dropped (``infation`` for ``inflation``), and a TeX ligature split fragment the shipped
page carries whole (``ective`` for ``effective``). Every rescue is word-aligned: a word is
never found inside another one. A rescue can hide a loss, never invent one. Accented names
are folded on both sides first, so ``Jim´enez`` and ``Jiménez`` meet as one word.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

#: The shortest word compared. Shorter words ("of", "the", "and", "in") occur many times
#: on a page, so a multiset deficit in them says nothing about which sentence lost one,
#: and the audit's text-layer counts (fable, 2026-11-11) used this same definition, so the
#: scoreboard's ``textlayer.words_missing`` and this check count the same words.
MIN_WORD_LETTERS = 4

#: #1510: the shortest series/legend label owed inside a figure box. A chart legend
#: made of nothing longer than this (``CPI``, ``GDP``, ``PCE``) is invisible to
#: :data:`MIN_WORD_LETTERS`, so dropping it alone used to pass ``text_layer_words``
#: vacuously. A bare single letter is NOT owed (``a``, ``b``: axis ticks and footnote
#: markers carry no series identity), but a single letter with a digit is (``M2``).
MIN_FIGURE_SHORT_TOKEN_LETTERS = 2

#: Unicode's Mathematical Alphanumeric Symbols (math italic ``𝑦``, ``𝑟``): a formula's
#: variables, which a layer prints as letters and a reading writes as LaTeX. Not words.
_MATH_LETTERS = "\U0001d400-\U0001d7ff"
_WORD_RE = re.compile(rf"[^\W\d_{_MATH_LETTERS}]{{{MIN_WORD_LETTERS},}}")
_ANY_WORD_RE = re.compile(r"[^\W\d_]+")
_LETTER_RE = re.compile(r"[^\W\d_]")
#: A hyphen between two letters inside a shipped word ("longer-term"): the layer may print
#: it at a line break, where :func:`word_reference_from_page` joins the two halves.
_INWORD_HYPHEN_RE = re.compile(r"([^\W\d_])-([^\W\d_])")
#: A line-break hyphen the shipped page kept as printed ("infla-" / "tion"): the native lane
#: keeps a split it has no witness for (#1074), and the reference joined it.
_BREAK_HYPHEN_RE = re.compile(r"([^\W\d_])[-\u00ad][ \t]*\n[ \t]*([^\W\d_])")
#: Line-end hyphens: ASCII hyphen-minus and the soft hyphen.
_LINE_END_HYPHENS = ("-", "­")
#: Typographic ligatures a damaged layer drops or splits (``fi`` printed as one glyph).
_LIGATURES = ("ffi", "ffl", "fi", "fl", "ff")

#: Spacing diacritics TeX typesets as their own glyph beside a base letter
#: (``Jord`a`` for Jordà, ``Jim´enez`` for Jiménez, ``Gonc¸alves`` for Gonçalves,
#: ``tatˆonnement`` for tâtonnement, ``zakrajˇsek`` for Zakrajšek; TeX's spacing
#: ogonek rides in place of the ogonek of ``Jarociński``). They split the
#: letter-run in :data:`_WORD_RE`, so they are deleted before tokenizing: the fold
#: applies on both sides of the comparison, so both spellings meet in the middle.
_SPACING_DIACRITICS = frozenset("\u02c6\u02c7\u00b4\u0060\u00a8\u00b8\u02da\u02dc\u00af\u02db")

#: Non-letter glyphs a TeX Type-1 font's ``fi``/``fl``/``ff`` ligature reaches the
#: text layer as (each measured on the David Murakami batch: Aoki p. 11 prints
#: ``fi`` as ``…`` and ``ff`` as ``¤``/``‡``; other pages use ``¢``): Latin-1
#: symbols, daggers, ellipsis, quote marks. A C0/C1 control byte
#: (``\x0b``..``\x15``) is the same fact in other fonts, and is recognised by
#: category (:func:`_is_split_glyph`), not by this set.
_TEX_LIGATURE_GLYPHS = frozenset(
    "\u00a2\u00a3\u00a4\u00a5\u00a6\u00a7\u00ab\u00bb\u00b6\u00b7\u00bf"
    "\u2018\u2019\u201c\u201d\u201e\u2020\u2021\u2026\u2039\u203a"
)
#: ...minus the quote marks: a trailing apostrophe is ordinary punctuation
#: (``households'``) far more often than a ligature, so a quote never opens a
#: split across two tokens.
_TEX_LIGATURE_GLYPHS_CROSS_TOKEN = _TEX_LIGATURE_GLYPHS - frozenset(
    "\u2018\u2019\u201c\u201d\u201e"
)


def _fold_diacritics(text: str) -> str:
    """*text* with every accent gone: NFD-decompose, then drop combining marks
    (category ``Mn``) and the spacing diacritics above. TeX builds an accented
    ``i`` from the accent and a dotless ``i`` (``(Gal´ı`` for Galí), which NFD
    does not decompose, so the dotless ``i`` is folded to a plain ``i``."""
    decomposed = unicodedata.normalize("NFD", text or "")
    return "".join(
        "i" if ch == "\u0131" else ch
        for ch in decomposed
        if unicodedata.category(ch) != "Mn" and ch not in _SPACING_DIACRITICS
    )


def _is_split_glyph(ch: str, *, cross_token: bool = False) -> bool:
    """Whether *ch* is a glyph that ends one letter-run and starts the next as a
    TeX ligature split: a control byte, or a :data:`_TEX_LIGATURE_GLYPHS` glyph."""
    glyphs = _TEX_LIGATURE_GLYPHS_CROSS_TOKEN if cross_token else _TEX_LIGATURE_GLYPHS
    return unicodedata.category(ch) == "Cc" or ch in glyphs


@dataclass(frozen=True)
class WordReference:
    """The words a shipped page owes its own text layer, space-separated."""

    #: words outside every chart and image box, in reading order
    text: str
    #: words inside a chart or image box: owed only when no figure picture ships
    figure_text: str = ""
    #: #1510: short series/legend labels inside a chart or image box
    #: (``CPI``, ``GDP``, ``M2``): too short for :data:`MIN_WORD_LETTERS`
    #: but still content, owed only when no figure picture ships
    figure_short_tokens: str = ""
    #: TeX ligature splits the layer printed, as ``prefix``:``fragment`` entries
    #: (``e``:``ective`` for ``e¤ective``): the fragment is the suffix of the word
    #: the shipped page carries whole (``effective`` = ``e`` + ``ff`` + ``ective``),
    #: so it is rescued only against a shipped word of that exact shape. Prefix
    #: empty (``:gure`` for ``…gure``) means nothing precedes the split glyph in
    #: the layer, so the shipped word must start with the ligature and the
    #: fragment (``figure``), or with the one letter the layer dropped with the
    #: glyph (``effective``), never with a longer prefix (``configure``).
    split_fragments: str = ""


#: The soft hyphen: an invisible break hint a layer may print inside a word
#: ("guaran\u00adteed"). It is not a character of the word.
_SOFT_HYPHEN = "\u00ad"


def word_tokens(text: str) -> Counter:
    """The compared words of *text*, case-folded, as a multiset."""
    return Counter(word_tokens_in_order(text))


def _ligature_variants(word: str) -> set[str]:
    """*word* with each ligature collapsed to its ``f`` (``inflation`` -> ``infation``): the
    form a layer that dropped the ligature's second glyph prints. Not the form with the whole
    ligature deleted, which would rescue unrelated words (``iation``)."""
    return {word.replace(lig, "f") for lig in _LIGATURES if lig in word}


def _ligature_split_pieces(text: str) -> list[tuple[str, str]]:
    """The ``(prefix, fragment)`` pairs of every TeX ligature split inside one
    layer token. A split is a :func:`_is_split_glyph` glyph (or run of them)
    between two letter-runs; *fragment* is the run after it (:data:`_WORD_RE`
    keeps it as an owed word of its own), *prefix* the run before it, empty for
    a token that starts with the glyph (``…gure``). The glyph run must follow a
    letter or open the token: a glyph after a digit or another non-letter
    (``1…gure``) is not a split. Runs shorter than :data:`MIN_WORD_LETTERS` are
    never owed, so they are not recorded."""
    runs = [(m.start(), m.end(), m.group(0)) for m in _ANY_WORD_RE.finditer(text or "")]
    out = []
    for start, end, run in runs:
        if len(run) < MIN_WORD_LETTERS:
            continue
        i = start - 1
        while i >= 0 and _is_split_glyph(text[i]):
            i -= 1
        if i == start - 1:
            continue  # nothing between this run and the preceding char: not a ligature split
        if i >= 0 and not text[i].isalpha():
            continue  # the glyph follows a non-letter ("1…gure"): not a split
        # The letter-run immediately before the split glyph(s) (if any) is the
        # prefix the shipped whole word must share before its ligature.
        end_of_prefix = i + 1
        start_of_prefix = end_of_prefix
        while start_of_prefix > 0 and text[start_of_prefix - 1].isalpha():
            start_of_prefix -= 1
        out.append((text[start_of_prefix:end_of_prefix].casefold(), run.casefold()))
    return out


def _ligature_split_rescues(
    split_fragments: str, deficit: set[str], shipped_words: list[str]
) -> Counter:
    """How many occurrences of each deficit word the shipped page carries whole
    after a ligature split: a ``prefix``:``fragment`` reference entry rescues its
    fragment once per shipped word of the shape ``prefix`` + ligature +
    ``fragment`` (``effective`` for ``e``:``ective``). Nothing else is rescued
    here, so a word the page dropped outright (``core``) still fails."""
    entries: dict[str, list[str]] = {}
    for entry in (split_fragments or "").split():
        prefix, sep, fragment = entry.partition(":")
        if sep:
            entries.setdefault(fragment, []).append(prefix)
    found: Counter = Counter()
    # One shipped occurrence rescues at most one split entry, so N layer
    # occurrences of a fragment need N shipped matches to pass.
    remaining: Counter = Counter(shipped_words)
    for fragment, prefixes in entries.items():
        if fragment not in deficit:
            continue
        for prefix in prefixes:
            for shipped_word in shipped_words:
                if remaining.get(shipped_word, 0) <= 0:
                    continue
                if len(shipped_word) <= len(fragment):
                    continue
                if not shipped_word.endswith(fragment):
                    continue
                if prefix:
                    # The layer printed letters before the split glyph: the
                    # shipped word must share them before its ligature.
                    if not shipped_word.startswith(prefix):
                        continue
                    ligature = shipped_word[len(prefix) : -len(fragment)]
                else:
                    # The split opens the layer token: the shipped word must
                    # start with the ligature and the fragment ("figure" for
                    # ":gure"), or with the one letter the layer dropped with
                    # the glyph ("effective" for "\x0bective"). A longer
                    # shipped prefix ("configure", "definitely") never
                    # rescues it.
                    remainder = shipped_word[: -len(fragment)]
                    ligature = None
                    for cand in _LIGATURES:
                        if remainder.endswith(cand):
                            ligature = cand
                            remainder = remainder[: -len(cand)]
                            break
                    if ligature is None or len(remainder) > 1:
                        continue
                if ligature in _LIGATURES:
                    remaining[shipped_word] -= 1
                    found[fragment] += 1
                    break
    return found


def _ligature_split_across(prev_text: str, text: str) -> list[tuple[str, str]]:
    """The ``(prefix, fragment)`` pair when a TeX ligature split falls on the
    PyMuPDF token boundary: the previous token ends in a split glyph (``su¢``)
    and this one opens with the word's remainder (``ciently``). The prefix is
    the previous token's last letter-run (``su``), case-folded."""
    if not prev_text or not text:
        return []
    prev_text = prev_text.rstrip(".,;:!?()[]")
    prev_runs = _ANY_WORD_RE.findall(prev_text)
    first = _ANY_WORD_RE.match(text)
    if not prev_runs or first is None or first.start() != 0:
        return []
    i = len(prev_text) - 1
    while i >= 0 and _is_split_glyph(prev_text[i], cross_token=True):
        i -= 1
    if i == len(prev_text) - 1:
        return []  # the previous token does not end in a split glyph
    fragment = first.group(0)
    if len(fragment) < MIN_WORD_LETTERS:
        return []
    prefix = prev_runs[-1].casefold()
    return [(prefix, fragment.casefold())]


def _joins(parts: list[str], targets: set[str]) -> Counter:
    """How often each of *targets* is the join of two or more consecutive *parts*: the layer
    fused words the page ships apart ("onthe"), or the page split a word ("head winds").
    Word-aligned on both ends, so a word is never found inside another one ("core" in
    "underscore")."""
    found: Counter = Counter()
    if not targets:
        return found
    longest = max(len(t) for t in targets)
    for i, first in enumerate(parts):
        joined = first
        for nxt in parts[i + 1 :]:
            joined += nxt
            if len(joined) > longest:
                break
            if joined in targets:
                found[joined] += 1
    return found


def missing_words(
    reference: WordReference, shipped: str, *, figure_shipped: bool, excused: str = ""
) -> list[str]:
    """The reference's words *shipped* does not carry, in reference order, with repeats.

    *shipped* is the page's own reading (socr's marks and notes already removed by the
    caller). *figure_shipped* is whether the page ships a picture, which carries the words
    inside chart and image boxes. *excused* is text the page deliberately does not ship although
    its layer prints it (#1306: a hidden footnote wrapper stripped because the printed copy of the
    note is on the page); its words are subtracted from what is owed, one for one, so removing the
    duplicate causes no missing word and a word printed only there stays owed.
    """
    owed = word_tokens(reference.text)
    if not figure_shipped:
        owed += word_tokens(reference.figure_text)
    owed -= word_tokens(excused)
    joined = _INWORD_HYPHEN_RE.sub(r"\1\2", _BREAK_HYPHEN_RE.sub(r"\1\2", shipped or ""))
    have = word_tokens(shipped) | word_tokens(joined)
    ligatures = set().union(*(_ligature_variants(w) for w in have)) if have else set()
    deficit = owed - have
    parts = [w.casefold() for w in _ANY_WORD_RE.findall((shipped or "").replace(_SOFT_HYPHEN, ""))]
    joins = _joins(parts, set(deficit))
    rescued = _ligature_split_rescues(reference.split_fragments, set(deficit), parts)
    short: Counter = Counter()
    for word, n in deficit.items():
        if have.get(word, 0) == 0 and word in ligatures:
            continue
        n -= min(n, joins.get(word, 0))
        n -= min(n, rescued.get(word, 0))
        if n:
            short[word] = n
    out = []
    order = reference.text.casefold().split() + reference.figure_text.casefold().split()
    for word in order:
        if short.get(word, 0) > 0:
            out.append(word)
            short[word] -= 1
    # #1510: the short labels are owed in the same order of naming, appended last:
    # a page that lost both a long word and ``CPI`` names the long word first.
    if not figure_shipped:
        owed_short = Counter(reference.figure_short_tokens.split())
        have_short = Counter(figure_short_tokens_in_order(shipped or "")) | Counter(
            figure_short_tokens_in_order(joined)
        )
        deficit_short = owed_short - have_short
        for token in reference.figure_short_tokens.split():
            if deficit_short.get(token, 0) > 0:
                out.append(token)
                deficit_short[token] -= 1
    return out


def _centre_in(word: Sequence, boxes: Sequence[Sequence[float]]) -> bool:
    cx, cy = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


def edge_furniture(words: Sequence[Sequence], is_furniture, sideways_blocks: set[int]) -> set[int]:
    """Indexes of *words* that are repeated text at the page edge.

    A word qualifies when ``is_furniture(word)`` and it lies above every lettered body word,
    below every one, or in a block of *sideways_blocks*. A word with no letter (a page
    number) is not body: a folio above a running head must not pull the head into the body.
    """
    body = [w for w in words if not is_furniture(w) and _LETTER_RE.search(str(w[4]))]
    top = min((w[1] for w in body), default=float("inf"))
    bottom = max((w[3] for w in body), default=float("-inf"))
    return {
        i
        for i, w in enumerate(words)
        if is_furniture(w) and (w[3] <= top or w[1] >= bottom or w[5] in sideways_blocks)
    }


def reference_from_words(
    words: Sequence[Sequence],
    is_furniture,
    *,
    sideways_blocks: set[int] = frozenset(),
    figure_boxes: Sequence[Sequence[float]] = (),
) -> WordReference:
    """The pure core of :func:`word_reference_from_page`, over ``get_text("words")`` tuples.

    Words are taken in PyMuPDF's order (block, line, word). A line-end hyphen followed by a
    next word on another line that starts with a lower-case letter is a hyphenation break:
    the two halves are one word. The next line may be another block: some generators write
    every line as its own block (Fed Beige Books, 2024-2026).
    """
    edge = edge_furniture(words, is_furniture, set(sideways_blocks))
    kept = [(w, _centre_in(w, figure_boxes)) for i, w in enumerate(words) if i not in edge]
    body: list[str] = []
    figure: list[str] = []
    figure_short: list[str] = []
    splits: list[str] = []
    prev_text: str | None = None
    i = 0
    while i < len(kept):
        word, in_figure = kept[i]
        text = str(word[4])
        nxt = kept[i + 1][0] if i + 1 < len(kept) else None
        if (
            nxt is not None
            and text.endswith(_LINE_END_HYPHENS)
            and (nxt[5], nxt[6]) != (word[5], word[6])
            and str(nxt[4])[:1].islower()
        ):
            text = text.rstrip("".join(_LINE_END_HYPHENS)) + str(nxt[4])
            i += 1
        (figure if in_figure else body).extend(word_tokens_in_order(text))
        splits.extend(f"{p}:{f}" for p, f in _ligature_split_pieces(text))
        if prev_text is not None:
            splits.extend(f"{p}:{f}" for p, f in _ligature_split_across(prev_text, text))
        prev_text = text
        if in_figure:
            # #1510: short legend labels (``CPI``) are owed like words, in their own
            # place, so they are never rescued by a word that happens to contain them.
            figure_short.extend(figure_short_tokens_in_order(text))
        i += 1
    return WordReference(" ".join(body), " ".join(figure), " ".join(figure_short), " ".join(splits))


def has_line_break_hyphen(text: str) -> bool:
    """Whether *text* breaks a word across lines with a hyphen (``condi-`` / ``tions``). Whether the
    two halves are one word is a guess, so an exact comparison refuses such a text (#1381)."""
    return _BREAK_HYPHEN_RE.search(text or "") is not None


def word_tokens_in_order(text: str) -> list[str]:
    """The compared words of *text*, case-folded, in order. A soft hyphen inside a word is
    dropped (a line-end one is handled by :func:`reference_from_words` first). Every
    accent is folded first (:func:`_fold_diacritics`): TeX prints a name like
    ``Jiménez`` in the layer as ``Jim´enez`` (the accent a glyph of its own), and
    a plain letter-run scan would see ``Jim`` and ``enez``. Both sides of the
    comparison fold the same way, so the layer's spacing accent and the model's
    composed letter meet as one word."""
    text = _fold_diacritics(text)
    text = text.replace(_SOFT_HYPHEN + "\n", _SOFT_HYPHEN).replace(_SOFT_HYPHEN, "")
    return [w.casefold() for w in _WORD_RE.findall(text)]


#: One maximal run of letters and digits (no underscore, no punctuation): ``CPI``,
#: ``Core`` out of ``Core*``, ``M2``, ``1998`` out of ``1998Q1``.
_FIGURE_SHORT_RUN_RE = re.compile(r"[^\W_]+")


def figure_short_tokens_in_order(text: str) -> list[str]:
    """#1510: the short series/legend labels of *text*, case-folded, in order.

    A maximal alphanumeric run is kept when it holds 2--3 letters (``CPI``, ``GDP``,
    ``PCE`` -- 4+ letters are already a compared word, so they are not kept twice) or
    one letter with a digit (``M2``). A bare single letter (``a``, ``b``: axis ticks,
    footnote markers) and a bare number are not kept. Pure numbers are compared by the
    numbers checks, and a 4+-letter run is compared as a word; neither is owed twice.
    """
    out: list[str] = []
    for match in _FIGURE_SHORT_RUN_RE.findall(text or ""):
        letters = sum(1 for ch in match if ch.isalpha())
        digits = sum(1 for ch in match if ch.isdecimal())
        if not letters or not (letters + digits == len(match)):
            continue
        if MIN_FIGURE_SHORT_TOKEN_LETTERS <= letters < MIN_WORD_LETTERS:
            out.append(match.casefold())
        elif letters == 1 and digits >= 1:
            out.append(match.casefold())
    return out


#: The letters a Roman numeral is written with. A numeral is a NUMBER (``Part II``, ``Chapter
#: XIII``), however many letters it takes, so it is never excused as a long word.
_ROMAN_LETTERS = frozenset("ivxlcdm")


def short_tokens_in_order(text: str) -> list[str]:
    """#1378: the tokens :func:`word_tokens` does NOT compare, in order, case-folded: every letter
    run of fewer than :data:`MIN_WORD_LETTERS` letters (``II``, ``Two``, ``C``), every run made only
    of Roman-numeral letters whatever its length (``XIII``), and every character that is a number
    without being a decimal digit (``\u00bd``, ``\u2167``). The words check ignores all of these, so
    ``Part II`` against ``Part III`` or ``Annex C`` against ``Annex G`` differ only here."""
    out: list[str] = []
    run: list[str] = []

    def close() -> None:
        low = "".join(run).casefold()
        run.clear()
        if low and (len(low) < MIN_WORD_LETTERS or set(low) <= _ROMAN_LETTERS):
            out.append(low)

    for ch in text or "":
        if ch.isalpha():
            run.append(ch)
            continue
        close()
        if ch.isnumeric() and not ch.isdecimal():
            out.append(ch)
    close()
    return out


def word_reference_from_page(page, *, repeated_slots, folio_slots) -> WordReference:
    """The reference for :func:`missing_words`, read from a PyMuPDF page.

    ``repeated_slots`` and ``folio_slots`` are ``BornDigitalDetector._repeated_text_slots``
    and ``_folio_slots`` of the page's document. Chart and image boxes are the ones
    ``layer_body.drop_reference_from_page`` excludes (``chart_region_bboxes`` and
    ``get_image_info``), in the same unrotated coordinates as the words. Raises on a
    PyMuPDF failure; the caller must treat that as "not checked".
    """
    from socr.core.born_digital import block_is_page_furniture, dominant_text_direction
    from socr.tables.layer_body import slot_predicate
    from socr.tables.reconstruct import chart_region_bboxes

    words = page.get_text("words")
    blocks = page.get_text("dict").get("blocks", [])
    dominant = dominant_text_direction(blocks)
    sideways = {
        int(b.get("number", n))
        for n, b in enumerate(blocks)
        if b.get("type", 0) == 0 and block_is_page_furniture(b, dominant)
    }
    boxes = [tuple(r) for r in chart_region_bboxes(page)]
    boxes += [tuple(i["bbox"]) for i in page.get_image_info()]
    return reference_from_words(
        words,
        slot_predicate(repeated_slots, folio_slots),
        sideways_blocks=sideways,
        figure_boxes=boxes,
    )


#: Protected markdown spans whose interior must never be modified by prose spelling
#: restoration: fenced code, display/inline math, inline code, pipe-table lines,
#: markdown links/images, bare URLs, and socr callout banners.
_PROTECTED_PROSE_SPAN_RE = re.compile(
    r"```[\s\S]*?```"
    r"|\$\$[\s\S]*?\$\$"
    r"|(?<!\\)\$[^$\n]+?(?<!\\)\$"
    r"|`[^`\n]+?`"
    r"|^[ \t]*\|.*\|[ \t]*$"
    r"|!?\[[^\]]*\]\([^)]*\)"
    r"|https?://\S+"
    r"|^>[ \t]*\[.*$",
    re.MULTILINE,
)
_PROSE_WORD_RE = re.compile(r"\b[A-Za-z\u00C0-\u024F]{4,}\b")
_SILENT_EDIT_MIN_NATIVE_WORDS = 20
_SILENT_EDIT_MIN_SIMILARITY = 0.72
_SILENT_EDIT_MAX_LEN_DELTA = 2
_SILENT_EDIT_MAX_NEIGHBOR_GAP = 40


@dataclass(frozen=True)
class SilentWordEdit:
    """A single VLM word substitution/typo-fix anchored by matching native neighbours."""

    start: int
    end: int
    model_word: str
    native_word: str
    similarity: float


def _mask_protected_prose_spans(markdown: str) -> str:
    """Replace protected markdown spans with equal-length spaces so word offsets stay exact."""
    return _PROTECTED_PROSE_SPAN_RE.sub(lambda m: " " * (m.end() - m.start()), markdown)


def _is_native_layer_artifact(model_word: str, native_word: str) -> bool:
    """Return True when *native_word* is a broken ligature, truncated accent, or glued token.

    Born-digital PDF text layers frequently drop ``fi``/``fl``/``ff`` ligatures
    (``nancial`` for ``financial``), detach accents (``Sebasti`` for ``Sebastiá``),
    or glue a single math/index glyph onto a word (``Starti`` for ``Start``,
    ``odrives`` for ``drives``). In those cases the VLM reading is right and must
    not be reverted to the damaged native string.
    """
    ml = model_word.lower()
    nl = native_word.lower()
    if nl in ml:
        return True
    m_fold = _fold_diacritics(ml)
    n_fold = _fold_diacritics(nl)
    if n_fold in m_fold or n_fold == m_fold:
        return True
    for lig in _LIGATURES:
        stripped = ml.replace(lig, "")
        if nl == stripped or nl in stripped:
            return True
    # Native glued a 1-character math/index artifact onto the model word
    # (e.g. ``Start`` -> ``Starti``, ``drives`` -> ``odrives``). Allow plural ``s``.
    if len(nl) == len(ml) + 1 and (nl.startswith(ml) or nl.endswith(ml)):
        if nl != ml + "s":
            return True
    return False


def find_silent_word_edits(markdown: str, native_text: str) -> list[SilentWordEdit]:
    """Find prose words where a VLM silently edited or misspelled a born-digital word.

    Matches every alphabetic prose word (length >= 4) that is absent from *native_text*
    against an unambiguous single native candidate flanked by the exact same
    ``(prev_word, next_word)`` neighbours. Excludes broken PDF ligatures, detached
    accents, and 1-char glued native artifacts so only genuine substitutions or
    silent typo-corrections (e.g. ``Euler`` -> ``Eular``, ``homogeneous`` ->
    ``homogenous``, ``Zakrajšek`` -> ``Zakrašjek``, ``Hakio`` -> ``Hakkio``,
    ``Klang`` -> ``Khang``, ``unstable`` -> ``untestable``) are returned.
    """
    if not markdown or not native_text:
        return []
    # Never trust a native layer that already contains replacement chars or control bytes.
    if "\ufffd" in native_text:
        return []
    nat_words = _PROSE_WORD_RE.findall(native_text)
    if len(nat_words) < _SILENT_EDIT_MIN_NATIVE_WORDS:
        return []

    nat_lower_set = {w.lower() for w in nat_words}
    nat_ctx: dict[tuple[str, str], set[str]] = {}
    for idx in range(1, len(nat_words) - 1):
        key = (nat_words[idx - 1].lower(), nat_words[idx + 1].lower())
        nat_ctx.setdefault(key, set()).add(nat_words[idx])

    masked = _mask_protected_prose_spans(markdown)
    md_matches = list(_PROSE_WORD_RE.finditer(masked))
    if len(md_matches) < 3:
        return []

    edits: list[SilentWordEdit] = []
    for idx in range(1, len(md_matches) - 1):
        cur = md_matches[idx]
        prev_m = md_matches[idx - 1]
        next_m = md_matches[idx + 1]
        if (
            cur.start() - prev_m.end() > _SILENT_EDIT_MAX_NEIGHBOR_GAP
            or next_m.start() - cur.end() > _SILENT_EDIT_MAX_NEIGHBOR_GAP
        ):
            continue
        model_word = cur.group(0)
        wl = model_word.lower()
        if wl in nat_lower_set:
            continue
        key = (prev_m.group(0).lower(), next_m.group(0).lower())
        cands = nat_ctx.get(key)
        if not cands or len(cands) != 1:
            continue
        native_word = next(iter(cands))
        nl = native_word.lower()
        if nl == wl:
            continue
        if abs(len(wl) - len(nl)) > _SILENT_EDIT_MAX_LEN_DELTA:
            continue
        if _is_native_layer_artifact(model_word, native_word):
            continue
        ratio = SequenceMatcher(None, wl, nl).ratio()
        if ratio < _SILENT_EDIT_MIN_SIMILARITY:
            continue
        edits.append(
            SilentWordEdit(
                start=cur.start(),
                end=cur.end(),
                model_word=model_word,
                native_word=native_word,
                similarity=ratio,
            )
        )
    return edits


def restore_native_word_spellings(markdown: str, native_text: str) -> str:
    """Restore born-digital word spellings where the VLM silently edited or misspelled them."""
    edits = find_silent_word_edits(markdown, native_text)
    if not edits:
        return markdown
    out = markdown
    for edit in reversed(edits):
        out = out[: edit.start] + edit.native_word + out[edit.end :]
    return out
