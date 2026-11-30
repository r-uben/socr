"""Native-PDF fraction/symbol defect detection (Issue #1412).

Self-contained detector for three defect forms that corrupt extracted
numbers from native (born-digital) PDFs:

* ``stacked_fraction`` -- LaTeX inline fractions set as two small digit
  runs stacked vertically in one inline slot of larger prose.
* ``doubled_vulgar_fraction`` -- the same vulgar fraction glyph emitted
  twice, stacked vertically in one inline slot.
* ``unmapped_wp_symbol_font`` -- WordPerfect symbol/math/Greek fonts with
  no ``/ToUnicode`` map that draw at least one glyph on the page.

This module is wired into the shared defect registry via
``native_numeric_defects.detect_native_numeric_defects``, which converts each
``FractionDefect`` to a ``NativeNumericDefect``. It deliberately imports
nothing from the shared pipeline wiring
(``state``/``verdict``/``manifest``/``orchestrator``/``born_digital``).
Findings use the shared shape (``code``/``disposition``/
``locator``/``detail``).

Thresholds are ratios/multiples of the font sizes and bboxes on the page
itself, never absolute point guesses, so they adapt across typesetting
systems. The constants below are derived from script-size typography
(script glyphs run ~70% of the text size) and from the observed bbox
geometry of inline fractions.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

import fitz

__all__ = [
    "FractionDefect",
    "detect_native_fraction_defects",
    "detect_stacked_fractions",
    "detect_doubled_vulgar_fractions",
    "detect_unmapped_wp_symbol_fonts",
]


@dataclass(frozen=True)
class FractionDefect:
    code: str  # "stacked_fraction" | "doubled_vulgar_fraction" | "unmapped_wp_symbol_font"
    disposition: str  # "unresolved" | "scan_failed"
    locator: str  # e.g. "y=611.7..626.0 x=336.9..340.9"
    detail: str  # concise factual evidence


# Vulgar fraction glyphs. Form B fires only on identical glyphs from this set.
_VULGAR_FRACTIONS: frozenset[str] = frozenset("¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞")

# WordPerfect symbol/math/Greek font family prefixes, matched *after*
# stripping the 6-char subset tag. See _strip_subset_prefix.
_WP_FAMILY_PREFIXES: tuple[str, ...] = (
    "WPTypographicSymbols",
    "WPMath",
    "WPGreek",
)
_NUMERIC_WORDS: frozenset[str] = frozenset(
    {
        "percent",
        "percentage",
        "point",
        "points",
        "basis",
        "quarter",
        "year",
        "month",
        "billion",
        "million",
        "trillion",
        "rate",
    }
)

_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")

# Horizontal overlap: a fraction's numerator/denominator share a footprint.
_X_OVERLAP_MIN = 0.5
_CENTER_DIST_FACTOR = 0.5
# Vertical gap between stacked runs, in units of the smaller font size.
_STACKED_VGAP_FACTOR = 1.2
_DOUBLED_VGAP_FACTOR = 1.5
# Script glyphs are smaller than their host line. Footnote markers are too,
# so this alone never fires -- it only gates pairing inside larger prose.
_SMALL_RATIO = 0.85
# Host prose must share a vertical band with the pair and sit close in x.
_HOST_VERT_OVERLAP_MIN = 0.25
_HOST_HGAP_FACTOR = 1.0
# Distinct stacked levels: centres must separate, but not by a full
# paragraph/line pitch (footnote labels at the margin).
_MIN_CENTER_SEP_FACTOR = 0.5
_MAX_CENTER_SEP_FACTOR = 2.5
# Fraction-bar tolerances as fractions of the smaller font size (pages vary).
_RULE_SKEW_FACTOR = 0.15
_RULE_THICK_FACTOR = 0.36
_RULE_ASPECT_MIN = 2.0
_SLACK_FACTOR = 0.15
_VERT_SLACK_FACTOR = 1.0
_PAINTED_TOL_FACTOR = 0.30
_MATH_CONTACT_FACTOR = 0.20
_ROW_ALIGN_FACTOR = 0.35
_MATES_MAX_SEP_FACTOR = 15.0
_SPAN_BAND_FACTOR = 4.0


@dataclass
class _Span:
    text: str
    stripped: str
    size: float
    font: str
    x0: float
    y0: float
    x1: float
    y1: float
    block_idx: int = 0
    line_idx: int = 0
    line_x0: float = 0.0
    dx: float = 1.0
    dy: float = 0.0
    along0: float = 0.0
    along1: float = 0.0
    perp0: float = 0.0
    perp1: float = 0.0
    along_c: float = 0.0
    perp_c: float = 0.0

    def __post_init__(self) -> None:
        corners_a = (
            self.x0 * self.dx + self.y0 * self.dy,
            self.x1 * self.dx + self.y0 * self.dy,
            self.x0 * self.dx + self.y1 * self.dy,
            self.x1 * self.dx + self.y1 * self.dy,
        )
        corners_r = (
            -self.x0 * self.dy + self.y0 * self.dx,
            -self.x1 * self.dy + self.y0 * self.dx,
            -self.x0 * self.dy + self.y1 * self.dx,
            -self.x1 * self.dy + self.y1 * self.dx,
        )
        self.along0 = min(corners_a)
        self.along1 = max(corners_a)
        self.perp0 = min(corners_r)
        self.perp1 = max(corners_r)
        self.along_c = (self.along0 + self.along1) / 2.0
        self.perp_c = (self.perp0 + self.perp1) / 2.0

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _collect_spans(page: fitz.Page) -> list[_Span]:
    spans: list[_Span] = []
    data = page.get_text("dict")
    for block_idx, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line_idx, line in enumerate(block.get("lines", [])):
            line_spans = line.get("spans", [])
            line_x0 = min(
                (float(s.get("bbox", (0.0, 0.0, 0.0, 0.0))[0]) for s in line_spans),
                default=0.0,
            )
            direction = line.get("dir", (1.0, 0.0))
            try:
                dx = float(direction[0])
                dy = float(direction[1])
            except (TypeError, IndexError, ValueError):
                dx, dy = 1.0, 0.0
            for span in line_spans:
                bbox = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                text = span.get("text", "")
                spans.append(
                    _Span(
                        text=text,
                        stripped=text.strip(),
                        size=float(span.get("size", 0.0)),
                        font=str(span.get("font", "")),
                        x0=float(bbox[0]),
                        y0=float(bbox[1]),
                        x1=float(bbox[2]),
                        y1=float(bbox[3]),
                        block_idx=block_idx,
                        line_idx=line_idx,
                        line_x0=line_x0,
                        dx=dx,
                        dy=dy,
                    )
                )
    return spans


def _runs_from_rawdict(data: dict) -> list[_Span]:
    runs: list[_Span] = []
    for block_idx, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line_idx, line in enumerate(block.get("lines", [])):
            direction = line.get("dir", (1.0, 0.0))
            try:
                dx = float(direction[0])
                dy = float(direction[1])
            except (TypeError, IndexError, ValueError):
                dx, dy = 1.0, 0.0
            for span in line.get("spans", []):
                size = float(span.get("size", 0.0))
                font = str(span.get("font", ""))
                chars = span.get("chars", [])
                current: list[dict] = []
                current_is_digit: bool | None = None

                def _flush() -> None:
                    if not current:
                        return
                    texts = "".join(c.get("c", "") for c in current)
                    if current_is_digit is True:
                        if not 1 <= len(texts) <= 3:
                            return
                    elif current_is_digit is False:
                        if len(texts) != 1 or texts not in _VULGAR_FRACTIONS:
                            return
                    else:
                        return
                    xs0 = min(float(c.get("bbox", (0, 0, 0, 0))[0]) for c in current)
                    ys0 = min(float(c.get("bbox", (0, 0, 0, 0))[1]) for c in current)
                    xs1 = max(float(c.get("bbox", (0, 0, 0, 0))[2]) for c in current)
                    ys1 = max(float(c.get("bbox", (0, 0, 0, 0))[3]) for c in current)
                    runs.append(
                        _Span(
                            text=texts,
                            stripped=texts.strip(),
                            size=size,
                            font=font,
                            x0=xs0,
                            y0=ys0,
                            x1=xs1,
                            y1=ys1,
                            block_idx=block_idx,
                            line_idx=line_idx,
                            line_x0=xs0,
                            dx=dx,
                            dy=dy,
                        )
                    )

                for char in chars:
                    c = char.get("c", "")
                    if len(c) == 1 and c in "0123456789":
                        if current_is_digit is not True:
                            _flush()
                            current = []
                            current_is_digit = True
                        current.append(char)
                    elif len(c) == 1 and c in _VULGAR_FRACTIONS:
                        _flush()
                        current = [char]
                        current_is_digit = False
                        _flush()
                        current = []
                        current_is_digit = None
                    else:
                        _flush()
                        current = []
                        current_is_digit = None
                _flush()
    return runs


def _collect_runs(page: fitz.Page) -> list[_Span]:
    return _runs_from_rawdict(page.get_text("rawdict"))


def _collect_painted_runs(page: fitz.Page) -> list[_Span]:
    flags = fitz.TEXTFLAGS_DICT | fitz.TEXT_IGNORE_ACTUALTEXT
    return _runs_from_rawdict(page.get_text("rawdict", flags=flags))


def _collect_drawings(page: fitz.Page) -> list:
    return list(page.get_drawings())


def _is_digit_run(span: _Span) -> bool:
    s = span.stripped
    if not s or len(s) > 3:
        return False
    return all(ch in "0123456789" for ch in s)


def _is_vulgar_run(span: _Span) -> bool:
    s = span.stripped
    return len(s) == 1 and s in _VULGAR_FRACTIONS


def _x_overlap_ok(a: _Span, b: _Span) -> bool:
    overlap = min(a.along1, b.along1) - max(a.along0, b.along0)
    min_w = min(a.along1 - a.along0, b.along1 - b.along0)
    max_w = max(a.along1 - a.along0, b.along1 - b.along0)
    if min_w <= 0 or max_w <= 0:
        return False
    if overlap / min_w >= _X_OVERLAP_MIN:
        return True
    return abs(a.along_c - b.along_c) <= _CENTER_DIST_FACTOR * max_w


def _vertical_stack_ok(upper: _Span, lower: _Span, vgap_factor: float) -> bool:
    if upper.perp_c >= lower.perp_c:
        return False
    min_size = min(upper.size, lower.size)
    if min_size <= 0:
        return False
    center_dist = lower.perp_c - upper.perp_c
    if center_dist < _MIN_CENTER_SEP_FACTOR * min_size:
        return False
    if center_dist > _MAX_CENTER_SEP_FACTOR * min_size:
        return False
    gap = lower.perp0 - upper.perp1
    if gap > vgap_factor * min_size:
        return False
    # Allow moderate bbox overlap (font ascent/descent padding), reject
    # near-coincident horizontal repeats that merely touch.
    if gap < -_VERT_SLACK_FACTOR * min_size:
        return False
    return True


def _project_point_along_perp(x: float, y: float, dx: float, dy: float) -> tuple[float, float]:
    return (x * dx + y * dy, -x * dy + y * dx)


def _extract_rule_items(drawings: list) -> list:
    items: list = []
    for drawing in drawings:
        for item in drawing.get("items", []):
            if item and item[0] in ("l", "re"):
                items.append(item)
    return items


def _item_y_center(item) -> float:
    if item[0] == "l":
        return (float(item[1].y) + float(item[2].y)) / 2.0
    rect = item[1]
    return (float(rect.y0) + float(rect.y1)) / 2.0


def _item_x_center(item) -> float:
    if item[0] == "l":
        return (float(item[1].x) + float(item[2].x)) / 2.0
    rect = item[1]
    return (float(rect.x0) + float(rect.x1)) / 2.0


def _has_fraction_rule(items: list, upper: _Span, lower: _Span) -> bool:
    pair_along0 = min(upper.along0, lower.along0)
    pair_along1 = max(upper.along1, lower.along1)
    pair_len = pair_along1 - pair_along0
    if pair_len <= 0:
        return False
    for item in items:
        if not item:
            continue
        if item[0] == "l":
            try:
                p1 = item[1]
                p2 = item[2]
                a1, r1 = _project_point_along_perp(float(p1.x), float(p1.y), upper.dx, upper.dy)
                a2, r2 = _project_point_along_perp(float(p2.x), float(p2.y), upper.dx, upper.dy)
            except (AttributeError, TypeError, ValueError, IndexError):
                continue
            rule_len = abs(a2 - a1)
            if abs(r2 - r1) > _RULE_SKEW_FACTOR * min(upper.size, lower.size):
                continue
            rule_perp = (r1 + r2) / 2.0
            if not (upper.perp_c < rule_perp < lower.perp_c):
                continue
            if rule_len < 0.5 * pair_len or rule_len > 2.5 * pair_len:
                continue
            lo, hi = (min(a1, a2), max(a1, a2))
            overlap = min(hi, pair_along1) - max(lo, pair_along0)
            if overlap < 0.5 * min(rule_len, pair_len):
                continue
            return True
        elif item[0] == "re":
            try:
                rect = item[1]
                corners = [
                    _project_point_along_perp(float(rect.x0), float(rect.y0), upper.dx, upper.dy),
                    _project_point_along_perp(float(rect.x1), float(rect.y0), upper.dx, upper.dy),
                    _project_point_along_perp(float(rect.x0), float(rect.y1), upper.dx, upper.dy),
                    _project_point_along_perp(float(rect.x1), float(rect.y1), upper.dx, upper.dy),
                ]
            except (AttributeError, TypeError, ValueError, IndexError):
                continue
            alongs = [c[0] for c in corners]
            perps = [c[1] for c in corners]
            rule_len = max(alongs) - min(alongs)
            thick = max(perps) - min(perps)
            if thick <= 0 or thick > _RULE_THICK_FACTOR * min(upper.size, lower.size):
                continue
            if rule_len / thick < _RULE_ASPECT_MIN:
                continue
            rule_perp = (max(perps) + min(perps)) / 2.0
            if not (upper.perp_c < rule_perp < lower.perp_c):
                continue
            if rule_len < 0.5 * pair_len or rule_len > 2.5 * pair_len:
                continue
            overlap = min(max(alongs), pair_along1) - max(min(alongs), pair_along0)
            if overlap < 0.5 * min(rule_len, pair_len):
                continue
            return True
    return False


def _find_host_size(
    spans: list[_Span], upper: _Span, lower: _Span, has_rule: bool = False
) -> float | None:
    pair_along0 = min(upper.along0, lower.along0)
    pair_along1 = max(upper.along1, lower.along1)
    pair_perp0 = min(upper.perp0, lower.perp0)
    pair_perp1 = max(upper.perp1, lower.perp1)
    max_small = max(upper.size, lower.size)
    min_small = min(upper.size, lower.size)
    best_size: float | None = None
    best_score = float("inf")
    for h in spans:
        if h is upper or h is lower:
            continue
        if (h.dx, h.dy) != (upper.dx, upper.dy):
            continue
        if h.size <= 0 or min_small <= 0:
            continue
        if h.size < max_small:
            continue
        if h.size == max_small and not has_rule:
            continue
        if min_small / h.size > _SMALL_RATIO:
            continue
        if not h.text.strip():
            continue
        height = h.perp1 - h.perp0
        if height <= 0:
            continue
        voverlap = min(h.perp1, pair_perp1) - max(h.perp0, pair_perp0)
        if voverlap < _HOST_VERT_OVERLAP_MIN * height:
            continue
        if h.along1 < pair_along0:
            hgap = pair_along0 - h.along1
        elif h.along0 > pair_along1:
            hgap = h.along0 - pair_along1
        else:
            hgap = 0.0
        if hgap > _HOST_HGAP_FACTOR * h.size:
            continue
        score = hgap + abs(h.perp_c - (pair_perp0 + pair_perp1) / 2.0)
        if score < best_score:
            best_score = score
            best_size = h.size
    return best_size


def _line_host_perp(spans: list[_Span], cand: _Span) -> tuple[float, float] | None:
    best: tuple[float, float] | None = None
    best_score: tuple[float, float] | None = None
    for s in spans:
        if (s.dx, s.dy) != (cand.dx, cand.dy):
            continue
        if s.size < cand.size or s.size <= 0:
            continue
        if not any(ch.isalpha() for ch in s.text):
            continue
        perp_diff = abs(s.perp_c - cand.perp_c)
        if perp_diff > 0.6 * s.size:
            continue
        if s.along1 < cand.along0:
            gap = cand.along0 - s.along1
        elif s.along0 > cand.along1:
            gap = s.along0 - cand.along1
        else:
            gap = 0.0
        if gap > 1.5 * s.size:
            continue
        score = (perp_diff, gap)
        if best_score is None or score < best_score:
            best_score = score
            best = (s.perp_c, s.size)
    return best


def _different_host_baselines(spans: list[_Span], upper: _Span, lower: _Span) -> bool:
    if (upper.block_idx, upper.line_idx) == (lower.block_idx, lower.line_idx):
        return False
    upper_host = _line_host_perp(spans, upper)
    lower_host = _line_host_perp(spans, lower)
    if upper_host is None or lower_host is None:
        return False
    threshold = 0.5 * min(upper_host[1], lower_host[1])
    return abs(upper_host[0] - lower_host[0]) > threshold


def _is_math_super_subscript(
    spans: list[_Span], upper: _Span, lower: _Span, has_rule: bool
) -> bool:
    if has_rule:
        return False
    pair_along0 = min(upper.along0, lower.along0)
    pair_perp0 = min(upper.perp0, lower.perp0)
    pair_perp1 = max(upper.perp1, lower.perp1)
    best_gap: float | None = None
    best_span: _Span | None = None
    for h in spans:
        if (h.dx, h.dy) != (upper.dx, upper.dy):
            continue
        if not h.text:
            continue
        voverlap = min(h.perp1, pair_perp1) - max(h.perp0, pair_perp0)
        height = h.perp1 - h.perp0
        if height <= 0 or voverlap < _HOST_VERT_OVERLAP_MIN * height:
            continue
        gap = pair_along0 - h.along1
        if gap < -_SLACK_FACTOR * min(upper.size, lower.size):
            continue
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_span = h
    if best_gap is None or best_span is None:
        return False
    if best_gap > _MATH_CONTACT_FACTOR * best_span.size:
        return False
    if best_span.text.strip().endswith((")", "]")):
        return True
    tokens = best_span.text.strip().split()
    if not tokens:
        return False
    last = tokens[-1]
    return len(last) == 1 and last.isalpha()


def _has_intervening_prose(
    spans: list[_Span], upper: _Span, lower: _Span, mu: _Span, ml: _Span
) -> bool:
    pair_along0 = min(upper.along0, lower.along0)
    pair_along1 = max(upper.along1, lower.along1)
    mates_along0 = min(mu.along0, ml.along0)
    mates_along1 = max(mu.along1, ml.along1)
    if mates_along0 >= pair_along1:
        gap_lo, gap_hi = pair_along1, mates_along0
    elif mates_along1 <= pair_along0:
        gap_lo, gap_hi = mates_along1, pair_along0
    else:
        return False
    pair_perp0 = min(upper.perp0, lower.perp0)
    pair_perp1 = max(upper.perp1, lower.perp1)
    max_small = max(upper.size, lower.size)
    for h in spans:
        if (h.dx, h.dy) != (upper.dx, upper.dy):
            continue
        if not any(ch.isalpha() for ch in h.text):
            continue
        if h.size <= max_small:
            continue
        height = h.perp1 - h.perp0
        if height <= 0:
            continue
        voverlap = min(h.perp1, pair_perp1) - max(h.perp0, pair_perp0)
        if voverlap < _HOST_VERT_OVERLAP_MIN * height:
            continue
        if h.along1 > gap_lo and h.along0 < gap_hi:
            return True
    return False


def _has_preceding_sentence(
    spans: list[_Span], upper: _Span, lower: _Span, host_size: float
) -> bool:
    pair_along0 = min(upper.along0, lower.along0)
    pair_perp0 = min(upper.perp0, lower.perp0)
    pair_perp1 = max(upper.perp1, lower.perp1)
    max_small = max(upper.size, lower.size)
    best_gap: float | None = None
    best_span: _Span | None = None
    for h in spans:
        if (h.dx, h.dy) != (upper.dx, upper.dy):
            continue
        if h.size <= max_small:
            continue
        if not any(ch.isalpha() for ch in h.text):
            continue
        height = h.perp1 - h.perp0
        if height <= 0:
            continue
        voverlap = min(h.perp1, pair_perp1) - max(h.perp0, pair_perp0)
        if voverlap < _HOST_VERT_OVERLAP_MIN * height:
            continue
        gap = pair_along0 - h.along1
        if gap < -_SLACK_FACTOR * min(upper.size, lower.size):
            continue
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_span = h
    if best_gap is None or best_span is None:
        return False
    if best_gap > 1.5 * host_size:
        return False
    return len(best_span.text.strip().split()) >= 2


def _find_row_mates(
    spans: list[_Span],
    all_runs: list[_Span],
    upper: _Span,
    lower: _Span,
    host_size: float,
) -> tuple[_Span, _Span] | None:
    if _has_preceding_sentence(spans, upper, lower, host_size):
        return None
    for mu in all_runs:
        if mu is upper or mu is lower:
            continue
        if (mu.dx, mu.dy) != (upper.dx, upper.dy):
            continue
        overlap = min(mu.along1, upper.along1) - max(mu.along0, upper.along0)
        min_w = min(mu.along1 - mu.along0, upper.along1 - upper.along0)
        if min_w > 0 and overlap >= 0:
            # same column: not a neighbouring column
            if overlap / min_w >= _X_OVERLAP_MIN:
                continue
        if abs(mu.perp_c - upper.perp_c) > _ROW_ALIGN_FACTOR * min(upper.size, mu.size):
            continue
        for ml in all_runs:
            if ml is upper or ml is lower or ml is mu:
                continue
            if (ml.dx, ml.dy) != (upper.dx, upper.dy):
                continue
            if abs(ml.perp_c - lower.perp_c) > _ROW_ALIGN_FACTOR * min(lower.size, ml.size):
                continue
            overlap2 = min(ml.along1, mu.along1) - max(ml.along0, mu.along0)
            min_w2 = min(ml.along1 - ml.along0, mu.along1 - mu.along0)
            if min_w2 <= 0:
                continue
            if overlap2 / min_w2 < _X_OVERLAP_MIN and abs(ml.along_c - mu.along_c) > 0.5 * max(
                ml.along1 - ml.along0, mu.along1 - mu.along0
            ):
                continue
            if not _x_overlap_ok(mu, ml):
                continue
            pair_along0 = min(upper.along0, lower.along0)
            pair_along1 = max(upper.along1, lower.along1)
            mates_along0 = min(mu.along0, ml.along0)
            mates_along1 = max(mu.along1, ml.along1)
            if mates_along0 >= pair_along1:
                separation = mates_along0 - pair_along1
            elif mates_along1 <= pair_along0:
                separation = pair_along0 - mates_along1
            else:
                continue
            if separation > _MATES_MAX_SEP_FACTOR * host_size:
                continue
            if _has_intervening_prose(spans, upper, lower, mu, ml):
                continue
            return (mu, ml)
    return None


def _painted_are_digits(painted: list[_Span], upper: _Span, lower: _Span) -> bool:
    def _has_digit_near(run: _Span) -> bool:
        for p in painted:
            if not _is_digit_run(p):
                continue
            if (p.dx, p.dy) != (run.dx, run.dy):
                continue
            if (
                abs(p.along_c - run.along_c) <= _PAINTED_TOL_FACTOR * run.size
                and abs(p.perp_c - run.perp_c) <= _PAINTED_TOL_FACTOR * run.size
            ):
                return True
        return False

    return _has_digit_near(upper) and _has_digit_near(lower)


def _locator(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"y={y0:.1f}..{y1:.1f} x={x0:.1f}..{x1:.1f}"


def _greedy_pairs(
    spans: list[_Span],
    candidates: list[_Span],
    vgap_factor: float,
    all_runs: list[_Span],
    drawings: list,
    painted: list[_Span] | None,
    require_identical: bool = False,
) -> list[tuple[_Span, _Span, float]]:
    sorted_runs = sorted(all_runs, key=lambda r: r.perp_c)
    perps = [r.perp_c for r in sorted_runs]
    spans_sorted = sorted(spans, key=lambda s: s.perp_c)
    spans_perps = [s.perp_c for s in spans_sorted]
    flat_items = _extract_rule_items(drawings)
    y_index: list[tuple[float, list]] = []
    x_index: list[tuple[float, list]] = []
    w_index: list[tuple[float, list]] = []
    v_index: list[tuple[float, list]] = []
    for it in flat_items:
        try:
            y_c = _item_y_center(it)
            x_c = _item_x_center(it)
        except (AttributeError, TypeError, ValueError, IndexError):
            continue
        y_index.append((y_c, it))
        x_index.append((x_c, it))
        w_index.append((-y_c, it))
        v_index.append((-x_c, it))
    y_index.sort(key=lambda t: t[0])
    x_index.sort(key=lambda t: t[0])
    w_index.sort(key=lambda t: t[0])
    v_index.sort(key=lambda t: t[0])
    y_centers = [t[0] for t in y_index]
    x_centers = [t[0] for t in x_index]
    w_centers = [t[0] for t in w_index]
    v_centers = [t[0] for t in v_index]
    scored: list[tuple[float, _Span, _Span, float]] = []
    by_dir: dict[tuple[float, float], list[_Span]] = {}
    for r in candidates:
        by_dir.setdefault((r.dx, r.dy), []).append(r)
    for group in by_dir.values():
        group.sort(key=lambda r: r.perp_c)
        if not group:
            continue
        max_group_size = max(r.size for r in group)
        window = _MAX_CENTER_SEP_FACTOR * max_group_size
        for i in range(len(group)):
            a = group[i]
            for j in range(i + 1, len(group)):
                b = group[j]
                if b.perp_c - a.perp_c > window:
                    break
                upper, lower = a, b
                if a.perp_c >= b.perp_c:
                    continue
                if require_identical and upper.stripped != lower.stripped:
                    continue
                a_w = a.along1 - a.along0
                b_w = b.along1 - b.along0
                if a_w > 0 and b_w > 0:
                    overlap0 = min(a.along1, b.along1) - max(a.along0, b.along0)
                    if overlap0 / min(a_w, b_w) < _X_OVERLAP_MIN and abs(
                        a.along_c - b.along_c
                    ) > _CENTER_DIST_FACTOR * max(a_w, b_w):
                        continue
                if not _x_overlap_ok(upper, lower):
                    continue
                if not _vertical_stack_ok(upper, lower, vgap_factor):
                    continue
                max_small = max(upper.size, lower.size)
                spans_band_lo = bisect.bisect_left(
                    spans_perps, min(upper.perp_c, lower.perp_c) - _SPAN_BAND_FACTOR * max_small
                )
                spans_band_hi = bisect.bisect_right(
                    spans_perps, max(upper.perp_c, lower.perp_c) + _SPAN_BAND_FACTOR * max_small
                )
                spans_band = spans_sorted[spans_band_lo:spans_band_hi]
                rule_drawings = flat_items
                pair_dir = (upper.dx, upper.dy)
                tol_r = _SPAN_BAND_FACTOR * max_small
                if pair_dir == (1.0, 0.0) and y_centers:
                    d_lo = bisect.bisect_left(y_centers, upper.perp_c - tol_r)
                    d_hi = bisect.bisect_right(y_centers, lower.perp_c + tol_r)
                    rule_drawings = [it for _c, it in y_index[d_lo:d_hi]]
                elif pair_dir == (-1.0, 0.0) and w_centers:
                    d_lo = bisect.bisect_left(w_centers, upper.perp_c - tol_r)
                    d_hi = bisect.bisect_right(w_centers, lower.perp_c + tol_r)
                    rule_drawings = [it for _c, it in w_index[d_lo:d_hi]]
                elif pair_dir == (0.0, 1.0) and v_centers:
                    d_lo = bisect.bisect_left(v_centers, upper.perp_c - tol_r)
                    d_hi = bisect.bisect_right(v_centers, lower.perp_c + tol_r)
                    rule_drawings = [it for _c, it in v_index[d_lo:d_hi]]
                elif pair_dir == (0.0, -1.0) and x_centers:
                    d_lo = bisect.bisect_left(x_centers, upper.perp_c - tol_r)
                    d_hi = bisect.bisect_right(x_centers, lower.perp_c + tol_r)
                    rule_drawings = [it for _c, it in x_index[d_lo:d_hi]]
                has_rule = _has_fraction_rule(rule_drawings, upper, lower)
                host = _find_host_size(spans_band, upper, lower, has_rule)
                if host is None:
                    continue
                if lower.perp_c - upper.perp_c >= host:
                    continue
                if not has_rule and _different_host_baselines(spans_band, upper, lower):
                    continue
                if _is_math_super_subscript(spans_band, upper, lower, has_rule):
                    continue
                tol = 0.5 * max_small
                band_lo = bisect.bisect_left(perps, upper.perp_c - tol)
                band_hi = bisect.bisect_right(perps, lower.perp_c + tol)
                mates = _find_row_mates(
                    spans_band, sorted_runs[band_lo:band_hi], upper, lower, host
                )
                if mates is not None and not has_rule:
                    painted_digits = (
                        _painted_are_digits(painted, upper, lower) if painted is not None else False
                    )
                    if not painted_digits:
                        continue
                score = abs(upper.along_c - lower.along_c) + abs(lower.perp0 - upper.perp1)
                scored.append((score, upper, lower, host))
    scored.sort(key=lambda item: item[0])
    used: set[int] = set()
    accepted: list[tuple[_Span, _Span, float]] = []
    for _score, upper, lower, host in scored:
        if id(upper) in used or id(lower) in used:
            continue
        used.add(id(upper))
        used.add(id(lower))
        accepted.append((upper, lower, host))
    return accepted


def detect_stacked_fractions(
    page: fitz.Page,
    _spans: list[_Span] | None = None,
    _runs: list[_Span] | None = None,
    _drawings: list | None = None,
) -> tuple[FractionDefect, ...]:
    """Detect LaTeX stacked fractions (Form A)."""
    spans = _spans if _spans is not None else _collect_spans(page)
    runs = _runs if _runs is not None else _collect_runs(page)
    drawings = _drawings if _drawings is not None else _collect_drawings(page)
    candidates = [s for s in runs if _is_digit_run(s)]
    out: list[tuple[tuple[float, float], FractionDefect]] = []
    for upper, lower, host in _greedy_pairs(
        spans, candidates, _STACKED_VGAP_FACTOR, runs, drawings, None
    ):
        x0 = min(upper.x0, lower.x0)
        x1 = max(upper.x1, lower.x1)
        y0 = min(upper.y0, lower.y0)
        y1 = max(upper.y1, lower.y1)
        defect = FractionDefect(
            code="stacked_fraction",
            disposition="unresolved",
            locator=_locator(x0, y0, x1, y1),
            detail=(f"stacked digits '{upper.stripped}'/'{lower.stripped}' in {host:.1f}pt prose"),
        )
        out.append(((y0, x0), defect))
    out.sort(key=lambda item: item[0])
    return tuple(defect for _key, defect in out)


def detect_doubled_vulgar_fractions(
    page: fitz.Page,
    _spans: list[_Span] | None = None,
    _runs: list[_Span] | None = None,
    _painted: list[_Span] | None = None,
    _drawings: list | None = None,
) -> tuple[FractionDefect, ...]:
    """Detect doubled vulgar fractions (Form B)."""
    spans = _spans if _spans is not None else _collect_spans(page)
    runs = _runs if _runs is not None else _collect_runs(page)
    painted = _painted if _painted is not None else _collect_painted_runs(page)
    drawings = _drawings if _drawings is not None else _collect_drawings(page)
    candidates = [s for s in runs if _is_vulgar_run(s)]
    out: list[tuple[tuple[float, float], FractionDefect]] = []
    for upper, lower, host in _greedy_pairs(
        spans,
        candidates,
        _DOUBLED_VGAP_FACTOR,
        runs,
        drawings,
        painted,
        require_identical=True,
    ):
        x0 = min(upper.x0, lower.x0)
        x1 = max(upper.x1, lower.x1)
        y0 = min(upper.y0, lower.y0)
        y1 = max(upper.y1, lower.y1)
        defect = FractionDefect(
            code="doubled_vulgar_fraction",
            disposition="unresolved",
            locator=_locator(x0, y0, x1, y1),
            detail=(f"doubled vulgar fraction '{upper.stripped}' stacked in {host:.1f}pt prose"),
        )
        out.append(((y0, x0), defect))
    out.sort(key=lambda item: item[0])
    return tuple(defect for _key, defect in out)


def _strip_subset_prefix(name: str) -> str:
    name = name or ""
    if _SUBSET_PREFIX_RE.match(name):
        return name[7:]
    return name


def _is_wp_target_family(stripped: str) -> bool:
    family = stripped.split(",")[0].strip()
    return family.startswith(_WP_FAMILY_PREFIXES)


def _wp_numeric_context(spans: list[_Span], target: _Span) -> bool:
    line_spans = [
        s
        for s in spans
        if (s.block_idx, s.line_idx) == (target.block_idx, target.line_idx)
        and (s.dx, s.dy) == (target.dx, target.dy)
    ]
    line_spans.sort(key=lambda s: s.along_c)
    idx = next((k for k, s in enumerate(line_spans) if s is target), -1)
    if idx < 0:
        return False
    before = line_spans[:idx]
    after = line_spans[idx + 1 :]
    before_text = "".join(s.text for s in before)
    after_text = "".join(s.text for s in after)
    if before_text and after_text and before_text[-1].isalpha() and after_text[0].isalpha():
        return False

    def _clean(word: str) -> str:
        return word.strip(".,:;!?\"'()[]{}").lower()

    def _adjacent_numeric(text: str, tail: bool) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        edge = stripped[-1] if tail else stripped[0]
        if edge.isdigit() or edge in "+-−–‐±$%€£":
            return True
        if edge in ".,":
            if tail:
                return len(stripped) >= 2 and stripped[-2].isdigit()
            return len(stripped) >= 2 and stripped[1].isdigit()
        return False

    if _adjacent_numeric(before_text, True) or _adjacent_numeric(after_text, False):
        return True
    before_words = [_clean(w) for w in before_text.strip().split() if _clean(w)]
    after_words = [w for w in (_clean(w) for w in after_text.strip().split()) if w]
    first_after = after_words[0] if after_words else ""
    last_before = before_words[-1] if before_words else ""
    starts_bounded = (not before_words) or before_text.endswith((" ", "\t"))
    ends_bounded = (not after_words) or after_text.startswith((" ", "\t"))
    if starts_bounded and first_after in _NUMERIC_WORDS:
        return True
    if ends_bounded and last_before in _NUMERIC_WORDS:
        return True
    return False


_BFCHAR_RE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")


def _decode_cmap_dst(hex_str: str) -> str:
    if not hex_str:
        return ""
    try:
        raw = bytes.fromhex(hex_str)
    except ValueError:
        return ""
    if not raw:
        return ""
    if len(raw) % 2 == 0:
        try:
            return raw.decode("utf-16-be")
        except UnicodeError:
            return "".join(chr(b) for b in raw)
    return "".join(chr(b) for b in raw)


_MAX_BFRANGE_SPAN = 4096
_MAX_CMAP_ENTRIES = 65536
_BFRANGE_TOKEN_RE = re.compile(rb"<([0-9A-Fa-f]+)>|\[([^\]]*)\]")
_BFRANGE_HEX_RE = re.compile(rb"<([^>]*)>")


def _parse_cmap_sources(data: bytes) -> dict[int, str] | None:
    stripped = re.sub(rb"%[^\n\r]*", b"", data or b"")
    mapping: dict[int, str] = {}
    for section in re.findall(rb"beginbfchar(.+?)endbfchar", stripped, re.DOTALL):
        for src, dst in _BFCHAR_RE.findall(section):
            dst_str = _decode_cmap_dst(dst.decode("ascii", errors="replace"))
            if not dst_str:
                continue
            if len(mapping) >= _MAX_CMAP_ENTRIES:
                return None
            try:
                mapping[int(src.decode("ascii", errors="replace"), 16)] = dst_str
            except ValueError:
                continue
    for section in re.findall(rb"beginbfrange(.+?)endbfrange", stripped, re.DOTALL):
        tokens = list(_BFRANGE_TOKEN_RE.finditer(section))
        i = 0
        while i < len(tokens):
            if tokens[i].group(1) is None:
                i += 1
                continue
            if i + 1 >= len(tokens) or tokens[i + 1].group(1) is None:
                break
            try:
                lo = int(tokens[i].group(1).decode("ascii", errors="replace"), 16)
                hi = int(tokens[i + 1].group(1).decode("ascii", errors="replace"), 16)
            except ValueError:
                break
            if i + 2 >= len(tokens):
                break
            dst_token = tokens[i + 2]
            if dst_token.group(2) is not None:
                dsts = _BFRANGE_HEX_RE.findall(dst_token.group(2) or b"")
                if not dsts:
                    i += 3
                    continue
                if lo > hi or hi - lo > _MAX_BFRANGE_SPAN:
                    return None
                if len(mapping) + len(dsts) > _MAX_CMAP_ENTRIES:
                    return None
                for idx, dst in enumerate(dsts):
                    dst_str = _decode_cmap_dst(dst.decode("ascii", errors="replace"))
                    if not dst_str:
                        continue
                    mapping[lo + idx] = dst_str
                i += 3
            elif dst_token.group(1) is not None:
                try:
                    dst_start = int(dst_token.group(1).decode("ascii", errors="replace"), 16)
                except ValueError:
                    break
                if lo > hi or hi - lo > _MAX_BFRANGE_SPAN:
                    return None
                if len(mapping) + (hi - lo + 1) > _MAX_CMAP_ENTRIES:
                    return None
                for offset in range(hi - lo + 1):
                    point = dst_start + offset
                    if point > 0x10FFFF:
                        break
                    mapping[lo + offset] = chr(point)
                i += 3
            else:
                i += 1
    return mapping


def _has_usable_tounicode(
    doc,
    xref: int,
    drawn_chars: set[str] | None = None,
    byte_codes: set[int] | None = None,
    one_byte: bool = True,
) -> bool:
    kind, val = doc.xref_get_key(xref, "ToUnicode")
    if kind != "xref":
        return False
    try:
        tu_xref = int(str(val).split()[0])
    except (ValueError, IndexError):
        return False
    if not doc.xref_is_stream(tu_xref):
        return False
    data = doc.xref_stream(tu_xref)
    if not data:
        return False
    mapping = _parse_cmap_sources(data)
    if not mapping:
        return False
    dst_set = set(mapping.values())
    if byte_codes and one_byte:
        for code in byte_codes:
            if code in (0x20, 0x09, 0x0A, 0x0D):
                continue
            if code not in mapping:
                return False
    if drawn_chars:
        for ch in drawn_chars:
            if ch.isspace():
                continue
            if ch not in dst_set:
                return False
    return True


_TF_RE = re.compile(rb"/([A-Za-z0-9._+-]+)\s+[-+]?(?:\d+\.?\d*|\.\d+)\s+Tf\b")
_SHOW_RE = re.compile(rb"(?:\b(?:Tj|TJ)\b|['\"](?=\s|$|[(\[<%\/]))")
_XOBJ_FONT_RE = re.compile(r"/Font\s*<<(.+?)>>", re.DOTALL)
_FONT_ENTRY_RE = re.compile(r"/([A-Za-z0-9_.+-]+)\s+(\d+)\s+0\s+R")


def _font_map_from_entries(text: str) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for name, xref in _FONT_ENTRY_RE.findall(text or ""):
        mapping[name] = int(xref)
    return mapping


def _font_map_from_object(obj: str) -> dict[str, int]:
    match = _XOBJ_FONT_RE.search(obj or "")
    if not match:
        return {}
    return _font_map_from_entries(match.group(1))


def _font_map_for_xobject(
    doc, xobject_xref: int, parent_map: dict[str, int] | None = None
) -> dict[str, int]:
    obj = doc.xref_object(xobject_xref) or ""
    inline = _font_map_from_object(obj)
    if inline:
        return inline
    fkind, fval = doc.xref_get_key(xobject_xref, "Resources/Font")
    if fkind == "xref":
        font_xref = int(str(fval).split()[0])
        return _font_map_from_entries(doc.xref_object(font_xref) or "")
    if fkind == "dict":
        return _font_map_from_entries(str(fval) or "")
    kind, val = doc.xref_get_key(xobject_xref, "Resources")
    if kind == "null":
        return dict(parent_map) if parent_map else {}
    if kind == "xref":
        resources_xref = int(str(val).split()[0])
        resources_obj = doc.xref_object(resources_xref) or ""
        inline = _font_map_from_object(resources_obj)
        if inline:
            return inline
        fkind, fval = doc.xref_get_key(resources_xref, "Font")
        if fkind == "xref":
            font_xref = int(str(fval).split()[0])
            return _font_map_from_entries(doc.xref_object(font_xref) or "")
        if fkind == "dict":
            return _font_map_from_entries(str(fval) or "")
    elif kind == "dict":
        inline = _font_map_from_object(str(val) or "")
        if inline:
            return inline
        ref = re.search(r"/Font\s+(\d+)\s+0\s+R", str(val) or "")
        if ref:
            return _font_map_from_entries(doc.xref_object(int(ref.group(1))) or "")
    return {}


def _strip_pdf_comments(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    in_comment = False
    in_literal = False
    in_hex = False
    depth = 0
    escaped = False
    while i < n:
        byte = data[i]
        if in_comment:
            if byte in (10, 13):
                in_comment = False
                out.append(byte)
            i += 1
            continue
        if in_literal:
            out.append(byte)
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x28:
                depth += 1
            elif byte == 0x29:
                depth -= 1
                if depth == 0:
                    in_literal = False
            i += 1
            continue
        if in_hex:
            out.append(byte)
            if byte == 0x3E:
                in_hex = False
            i += 1
            continue
        if byte == 0x25:
            in_comment = True
            i += 1
            continue
        if byte == 0x28:
            in_literal = True
            depth = 1
            escaped = False
            out.append(byte)
            i += 1
            continue
        if byte == 0x3C:
            if i + 1 < n and data[i + 1] == 0x3C:
                out.append(byte)
                out.append(data[i + 1])
                i += 2
                continue
            in_hex = True
            out.append(byte)
            i += 1
            continue
        out.append(byte)
        i += 1
    return bytes(out)


_HEX_STR_RE = re.compile(rb"<([0-9A-Fa-f\s]{2,})>")


def _operand_codes(segment: bytes) -> set[int]:
    codes: set[int] = set()
    for raw in _HEX_STR_RE.findall(segment):
        hex_str = re.sub(rb"\s+", b"", raw)
        if not hex_str or len(hex_str) % 2:
            continue
        try:
            data = bytes.fromhex(hex_str.decode("ascii"))
        except ValueError:
            continue
        codes.update(data)
    i = 0
    while i < len(segment):
        if segment[i : i + 1] != b"(":
            i += 1
            continue
        i += 1
        depth = 1
        value = bytearray()
        while i < len(segment) and depth > 0:
            byte = segment[i]
            if byte == 0x5C:
                nxt = segment[i + 1] if i + 1 < len(segment) else 0
                if ord("0") <= nxt <= ord("7"):
                    oct_digits = bytes([nxt])
                    k = i + 2
                    while (
                        k < len(segment)
                        and len(oct_digits) < 3
                        and ord("0") <= segment[k] <= ord("7")
                    ):
                        oct_digits += bytes([segment[k]])
                        k += 1
                    value.append(int(oct_digits.decode("ascii"), 8) & 0xFF)
                    i = k
                elif nxt == ord("n"):
                    value.append(10)
                    i += 2
                elif nxt == ord("r"):
                    value.append(13)
                    i += 2
                elif nxt == ord("t"):
                    value.append(9)
                    i += 2
                elif nxt == ord("b"):
                    value.append(8)
                    i += 2
                elif nxt == ord("f"):
                    value.append(12)
                    i += 2
                elif nxt in (ord("("), ord(")"), ord("\\")):
                    value.append(nxt)
                    i += 2
                else:
                    value.append(nxt)
                    i += 2
            elif byte == 0x28:
                depth += 1
                value.append(byte)
                i += 1
            elif byte == 0x29:
                depth -= 1
                if depth > 0:
                    value.append(byte)
                i += 1
            else:
                value.append(byte)
                i += 1
        codes.update(value)
    return codes


def _invoked_font_xrefs(
    page: fitz.Page, doc, page_font_map: dict[str, int]
) -> tuple[set[int], dict[int, set[int]]]:
    invoked: set[int] = set()
    codes_by_xref: dict[int, set[int]] = {}

    def _scan(data: bytes, font_map: dict[str, int]) -> None:
        if not data:
            return
        tfs = list(_TF_RE.finditer(data))
        for idx, tf in enumerate(tfs):
            name = tf.group(1).decode("utf-8", "replace")
            start = tf.end()
            end = tfs[idx + 1].start() if idx + 1 < len(tfs) else len(data)
            if _SHOW_RE.search(data[start:end]) is None:
                continue
            xref = font_map.get(name)
            if xref is None:
                raise RuntimeError(f"unresolved font resource /{name} in content stream")
            invoked.add(xref)
            codes_by_xref.setdefault(xref, set()).update(_operand_codes(data[start:end]))

    main_data = page.read_contents()
    _scan(_strip_pdf_comments(main_data or b""), page_font_map)
    xobjects = page.get_xobjects()
    for entry in xobjects or []:
        if not entry:
            continue
        xobject_xref = entry[0]
        stream = doc.xref_stream(xobject_xref)
        if not stream:
            continue
        font_map = _font_map_for_xobject(doc, xobject_xref, page_font_map)
        _scan(_strip_pdf_comments(stream), font_map)
    return invoked, codes_by_xref


def detect_unmapped_wp_symbol_fonts(
    page: fitz.Page, _spans: list[_Span] | None = None
) -> tuple[FractionDefect, ...]:
    """Detect unmapped WordPerfect symbol fonts (Form C)."""
    fonts = page.get_fonts(full=True)
    if not fonts:
        return ()
    doc = getattr(page, "parent", None)
    page_font_map: dict[str, int] = {}
    for entry in fonts:
        if not entry or len(entry) < 5:
            continue
        if entry[4]:
            page_font_map.setdefault(entry[4], entry[0])
    wp_resources: dict[int, tuple[str, str, str, str, str]] = {}
    seen: set[int] = set()
    for entry in fonts:
        if not entry or len(entry) < 4:
            continue
        xref = entry[0]
        basefont = entry[3] or ""
        if xref in seen:
            continue
        seen.add(xref)
        stripped = _strip_subset_prefix(basefont)
        if not _is_wp_target_family(stripped):
            continue
        resource_name = entry[4] if len(entry) > 4 else ""
        encoding = entry[5] if len(entry) > 5 else ""
        font_type = entry[2] if len(entry) > 2 else ""
        wp_resources[xref] = (
            basefont,
            stripped,
            resource_name or "",
            encoding or "",
            font_type or "",
        )
    if not wp_resources:
        return ()
    if doc is None:
        raise RuntimeError("missing document for Unmapped WP font inspection")
    spans = _spans if _spans is not None else _collect_spans(page)
    invoked, codes_by_xref = _invoked_font_xrefs(page, doc, page_font_map)
    mapped_stripped: set[str] = set()
    unmapped: dict[int, tuple[str, str, str]] = {}
    for xref, (basefont, stripped, resource_name, encoding, font_type) in wp_resources.items():
        drawn_chars: set[str] = set()
        for span in spans:
            if _strip_subset_prefix(span.font.strip()) != stripped:
                continue
            for ch in span.text:
                if ch.isspace():
                    continue
                drawn_chars.add(ch)
        one_byte = font_type != "Type0" and encoding != "Identity-H"
        if _has_usable_tounicode(doc, xref, drawn_chars, codes_by_xref.get(xref, set()), one_byte):
            mapped_stripped.add(stripped)
        else:
            unmapped[xref] = (basefont, stripped, resource_name)
    if not unmapped:
        return ()
    targets: dict[int, tuple[str, str]] = {}
    for xref, (basefont, stripped, _resource_name) in unmapped.items():
        if stripped in mapped_stripped and xref not in invoked:
            continue
        targets[xref] = (basefont, stripped)
    if not targets:
        return ()
    # Map stripped span font -> (full basefont, stripped) for targets.
    # Exact match is the norm (dict names are already subset-stripped);
    # fall back to family-before-comma only when unambiguous.
    by_stripped: dict[str, tuple[str, str]] = {}
    family_counts: dict[str, list[tuple[str, str]]] = {}
    for basefont, stripped in targets.values():
        by_stripped[stripped] = (basefont, stripped)
        family = stripped.split(",")[0].strip()
        family_counts.setdefault(family, []).append((basefont, stripped))
    out: list[tuple[tuple[float, float], FractionDefect]] = []
    for span in spans:
        if not span.text.strip():
            continue
        span_key = _strip_subset_prefix(span.font.strip())
        matched: tuple[str, str] | None = by_stripped.get(span_key)
        if matched is None:
            family = span_key.split(",")[0].strip()
            group = family_counts.get(family)
            if group is not None and len(group) == 1:
                matched = group[0]
        if matched is None:
            continue
        basefont, _stripped = matched
        if span_key.split(",")[0].strip() == "WPTypographicSymbols" and not _wp_numeric_context(
            spans, span
        ):
            continue
        display = span.text.strip()
        defect = FractionDefect(
            code="unmapped_wp_symbol_font",
            disposition="unresolved",
            locator=_locator(span.x0, span.y0, span.x1, span.y1),
            detail=(
                f"unmapped WordPerfect symbol font '{basefont}' "
                f"draws '{display}' without /ToUnicode"
            ),
        )
        out.append(((span.y0, span.x0), defect))
    out.sort(key=lambda item: item[0])
    return tuple(defect for _key, defect in out)


def detect_native_fraction_defects(page: fitz.Page) -> tuple[FractionDefect, ...]:
    """Detect all native-PDF fraction/symbol defects on ``page``."""
    spans = _collect_spans(page)
    runs = _collect_runs(page)
    painted = _collect_painted_runs(page)
    drawings = _collect_drawings(page)
    return (
        detect_stacked_fractions(page, _spans=spans, _runs=runs, _drawings=drawings)
        + detect_doubled_vulgar_fractions(
            page, _spans=spans, _runs=runs, _painted=painted, _drawings=drawings
        )
        + detect_unmapped_wp_symbol_fonts(page, _spans=spans)
    )
