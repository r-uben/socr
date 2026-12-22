"""Significance stars of a model-read table against the page's own text layer.

A reading can carry every number and still change what a regression table says: ``5.3***`` for a
printed ``5.3**``, or ``6.4`` for ``6.4**``.  ``binding.bind`` compares stars only on cells it can
place on a native lane, and never reports a star the reading dropped.  This check needs no lanes:
for each numeric value it compares how many copies carry one star, two stars, and so on.

It reports a value only when the layer shows a specific contradiction.  It says nothing when the
layer prints no star in the table, when it does not print the value, or when it prints fewer
copies of it than the reading holds (a misread number is another check's finding).
"""

from __future__ import annotations

import html
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from socr.tables.reconcile import _is_separator_row, _split_row

_STAR_GLYPHS = str.maketrans({"\u2217": "*", "\u204e": "*", "\uff0a": "*", "\u22c6": "*"})
_LATEX_STAR = re.compile(r"\\(?:ast|star)(?![A-Za-z])\s*|\\\*")
_CELL_MARKUP = re.compile(r"</?sup>|[$^{}]|\\[,;! ]")
_LINE_BREAK = re.compile(r"<br\s*/?>")
_WHOLE_CELL_EMPHASIS = re.compile(r"(\*{1,3})(?=[^\s*])([^*]+(?:\*+)?)\1")
_DETACHED_STARS = re.compile(r"(?<=[\d)\]%])\s+(?=\*+(?:[\s)\]]|$))")
# Stars set between a space and more text open an emphasis run or close a number: undecidable.
_AMBIGUOUS_STARS = re.compile(r"(?:^|\s)\*+[^\s*)\]]")
_LONE_STARS = re.compile(r"\*+")


@dataclass(frozen=True)
class StarMismatch:
    """One value whose stars differ: the reading's star counts and the layer's, copy by copy."""

    value: str
    printed: str  # the layer's number: *value*, unless a star was read as one of its digits
    shipped: tuple[int, ...]
    native: tuple[int, ...]

    @property
    def excess(self) -> set[int]:
        """The star counts the reading gives this value more often than the page does."""
        if self.printed != self.value:
            return set(self.shipped)
        return set(Counter(self.shipped) - Counter(self.native))


def _starred_number(token: str) -> tuple[str, int] | None:
    """``(canonical number, star count)`` of one whitespace-free token, None when it is no number."""
    from socr.tables.row_binding_check import _canon_number

    if token.startswith("*"):
        return None
    value = _canon_number(token.replace("*", ""))
    return None if value is None else (value, token.count("*"))


def cell_numbers(cell: str) -> list[tuple[str, int]]:
    """Every number of one markdown cell with its star count; Markdown emphasis is not a star.
    A cell that can be read both ways (``0.745 **(0.349)**``) gives none."""
    text = _LINE_BREAK.sub(" ", html.unescape(cell)).translate(_STAR_GLYPHS)
    text = _CELL_MARKUP.sub("", _LATEX_STAR.sub("*", text)).strip()
    whole = _WHOLE_CELL_EMPHASIS.fullmatch(text)
    if whole:
        text = whole.group(2)
    text = _DETACHED_STARS.sub("", text)
    if _AMBIGUOUS_STARS.search(text):
        return []
    return [n for n in map(_starred_number, text.split()) if n is not None]


def table_numbers(markdown: str) -> list[tuple[str, int]]:
    """The numbers of a table's value columns (the label column is not a value)."""
    return [
        n
        for line in markdown.splitlines()
        if line.strip() and not _is_separator_row(line)
        for cell in _split_row(line)[1:]
        for n in cell_numbers(cell)
    ]


def layer_numbers(
    words: list, region: tuple[float, float, float, float] | None = None
) -> list[tuple[str, int]]:
    """The numbers of reading-frame *words* whose centre is inside *region*.

    Stars printed as their own word belong to the number just left of them on the same line,
    however wide the gap (some tables give stars a column).  They are attached before the region
    is applied: a detected box can end between a number and its stars."""
    from socr.tables.row_binding_check import _dedupe_overprint, _in_region

    entries: list[list] = []  # [word, value or None, stars]
    lone: list[tuple] = []
    for w in _dedupe_overprint(words):
        text = str(w[4]).translate(_STAR_GLYPHS).strip()
        if _LONE_STARS.fullmatch(text):
            lone.append((w, len(text)))
        else:
            entries.append([w, *(_starred_number(text) or (None, 0))])
    for star, count in lone:
        cx, cy = (star[0] + star[2]) / 2, (star[1] + star[3]) / 2
        left = [e for e in entries if e[0][1] <= cy <= e[0][3] and (e[0][0] + e[0][2]) / 2 < cx]
        if left:
            max(left, key=lambda e: e[0][2])[2] += count
    return [
        (value, stars)
        for word, value, stars in entries
        if value is not None and _in_region(word, region)
    ]


def star_mismatches(
    shipped: list[tuple[str, int]], native: list[tuple[str, int]]
) -> list[StarMismatch]:
    """The values whose stars the layer contradicts, in the order the reading holds them."""
    if not any(stars for _value, stars in native):
        return []
    ours: dict[str, Counter] = defaultdict(Counter)
    theirs: dict[str, Counter] = defaultdict(Counter)
    for value, stars in shipped:
        ours[value][stars] += 1
    for value, stars in native:
        theirs[value][stars] += 1
    found = []
    for value, o in ours.items():
        if value in theirs:
            if o.total() <= theirs[value].total() and o - theirs[value]:
                found.append(StarMismatch(value, value, _copies(o), _copies(theirs[value])))
            continue
        for stars in o:
            printed = _star_read_as_digit(value, stars, ours, theirs)
            if printed is not None:
                found.append(StarMismatch(value, printed[0], (stars,), (printed[1],)))
    return found


def _copies(counts: Counter) -> tuple[int, ...]:
    return tuple(sorted(counts.elements()))


def _star_read_as_digit(value: str, stars: int, ours: dict, theirs: dict) -> tuple[str, int] | None:
    """The printed number a reading spoiled by reading its first stars as digits.

    Greenwood et al. (2022) p. 33: ``91.24**`` for a printed ``91.2***``.  The layer must not print
    the shipped number, and must print the shorter one, with one more star per extra digit, in a
    copy the reading does not account for."""
    for extra in range(1, len(value)):
        short, printed = value[:-extra], stars + extra
        if "." not in short[:-1]:
            return None  # only decimals: a whole number's lost digit is not a star
        if theirs.get(short, Counter())[printed] > ours.get(short, Counter())[printed]:
            return short, printed
    return None


def block_star_mismatches(
    blocks: list[str], words: list, boxes: list, union: tuple | None
) -> list[tuple[StarMismatch, ...]]:
    """The mismatches of every table block of one page, in block order.

    With one detected box per block each block is compared with its own box.  Otherwise the blocks
    are compared TOGETHER with the union of the boxes (the whole page when none was detected), and
    a mismatch is reported on the blocks that hold a copy the layer does not print."""
    numbers = [table_numbers(b) for b in blocks]
    if len(boxes) == len(blocks):
        return [
            tuple(star_mismatches(n, layer_numbers(words, box))) for n, box in zip(numbers, boxes)
        ]
    pooled = star_mismatches([n for ns in numbers for n in ns], layer_numbers(words, union))
    return [tuple(m for m in pooled if any((m.value, s) in ns for s in m.excess)) for ns in numbers]


def mismatch_dicts(mismatches: tuple[StarMismatch, ...]) -> list[dict]:
    """The sidecar form of one table's mismatches."""
    return [
        {
            "value": m.value,
            "printed": m.printed,
            "shipped_stars": list(m.shipped),
            "printed_stars": list(m.native),
        }
        for m in mismatches
    ]
