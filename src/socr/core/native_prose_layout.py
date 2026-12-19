"""GH-1503: detect native prose layout corruption in born-digital PDFs.

Two silent-corruption classes where ``page.get_text()`` ships clean-looking prose
that misrepresents the printed page:

1. Vector strikethrough redlines: thin rules crossing the middle band of text spans
   (e.g. ``~~if~~ whenever``), which PyMuPDF extracts as ``"if whenever"``.
2. Interleaved two-column prose: PDF content streams emitting left/right column blocks
   in alternating bands across a clean vertical gutter (``L -> R -> L -> R``), so
   native extraction splices column 1 mid-sentence into column 2.
"""

from __future__ import annotations

import re

import fitz

from socr.core.native_math_signals import is_math_font

_STRIKE_RULE_MAX_THICKNESS_PT = 2.5
_STRIKE_RULE_MIN_LENGTH_PT = 4.0
_STRIKE_SPAN_MIN_SIZE_PT = 1.0
_STRIKE_MIN_OVERLAP_PT = 3.0
_STRIKE_MIN_OVERLAP_FRAC = 0.5
_STRIKE_MID_FRAC_MIN = 0.28
_STRIKE_MID_FRAC_MAX = 0.72
_DECORATIVE_RULE_LINE_OVERHANG_PT = 20.0
#: A prose word needs at least this many alphabetic letters to count as struck
#: prose: a single letter is a math variable or delimiter, never a redline.
_STRIKE_PROSE_MIN_ALPHA_LETTERS = 2
#: LaTeX ``\frac`` bar exclusion. TeX puts the numerator bottom and the
#: denominator top ~1-2pt from the bar (10pt math; measured on Christiano 2010
#: p.35: gaps 0.9pt and 1.6pt), while a strikethrough through a prose word sits
#: a half line-height (~6-8pt) below the line above it. 4.0pt sits between.
_FRAC_BAR_MAX_GAP_PT = 4.0
#: The numerator/denominator must cover at least this share of the rule length.
_FRAC_BAR_MIN_OVERLAP_FRAC = 0.5
#: Numerator/denominator width vs rule length: a full prose line (hundreds of
#: points) is never a fraction part, even when it abuts the rule.
_FRAC_PART_MAX_WIDTH_RATIO = 3.0
#: Math families ``is_math_font`` does not list but whose spans are mathematics,
#: not prose: Symbol (Greek/symbols), its Adobe Symbol encoding being used for
#: math glyphs on Word-generated PDFs. Symbol never sets prose words.
_MATH_EXTRA_FONT_RE = re.compile(r"(?i)(^|[+_-])symbol\b")

_MIN_BLOCK_WORDS = 4
_MIN_INTERLEAVED_BLOCKS = 4
_MIN_COLUMN_BLOCKS = 2
_MIN_U_SPAN_PT = 200.0
_GUTTER_FRACTIONS = (0.40, 0.44, 0.48, 0.50, 0.52, 0.56, 0.60)
_GUTTER_TOLERANCE_PT = 4.0
_MIN_VERTICAL_OVERLAP_PT = 60.0
_CROSS_GUTTER_VERTICAL_PAD_PT = 10.0
_MIN_COLUMN_SWITCHES = 3


def _is_white_color(color: object) -> bool:
    return isinstance(color, (tuple, list)) and bool(color) and all(c >= 0.99 for c in color)


def _is_visible_drawing(dr: dict) -> bool:
    """True when a drawing has a visible non-white stroke or fill."""
    stroke = dr.get("color")
    fill = dr.get("fill")
    stroke_op = dr.get("stroke_opacity")
    fill_op = dr.get("fill_opacity")
    has_visible_stroke = (
        stroke is not None
        and (stroke_op is None or float(stroke_op) > 0.0)
        and not _is_white_color(stroke)
    )
    has_visible_fill = (
        fill is not None and (fill_op is None or float(fill_op) > 0.0) and not _is_white_color(fill)
    )
    return has_visible_stroke or has_visible_fill


def _append_thin_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    horiz_rules: list[tuple[float, float, float, float]],
    vert_rules: list[tuple[float, float, float, float]],
) -> None:
    rw = x1 - x0
    rh = y1 - y0
    coords = (x0, y0, x1, y1)
    if rh <= _STRIKE_RULE_MAX_THICKNESS_PT and rw >= _STRIKE_RULE_MIN_LENGTH_PT:
        horiz_rules.append(coords)
    if rw <= _STRIKE_RULE_MAX_THICKNESS_PT and rh >= _STRIKE_RULE_MIN_LENGTH_PT:
        vert_rules.append(coords)


def _extract_thin_rules(
    page: fitz.Page,
) -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Return ``(horiz_rules, vert_rules)`` as ``(x0, y0, x1, y1)`` tuples, inspecting
    individual drawing primitives so compound paths never hide multiple strikes."""
    horiz_rules: list[tuple[float, float, float, float]] = []
    vert_rules: list[tuple[float, float, float, float]] = []
    for dr in page.get_drawings():
        if not _is_visible_drawing(dr):
            continue
        items = dr.get("items") or ()
        stroke_half = 0.5 * max(0.0, float(dr.get("width") or 0.0))
        if items:
            for item in items:
                op = item[0]
                if op == "l" and len(item) >= 3:
                    p1, p2 = item[1], item[2]
                    x0, x1 = min(float(p1.x), float(p2.x)), max(float(p1.x), float(p2.x))
                    y0, y1 = min(float(p1.y), float(p2.y)), max(float(p1.y), float(p2.y))
                    _append_thin_rect(
                        x0 - stroke_half,
                        y0 - stroke_half,
                        x1 + stroke_half,
                        y1 + stroke_half,
                        horiz_rules,
                        vert_rules,
                    )
                elif op == "re" and len(item) >= 2:
                    rect = item[1]
                    _append_thin_rect(
                        float(rect.x0),
                        float(rect.y0),
                        float(rect.x1),
                        float(rect.y1),
                        horiz_rules,
                        vert_rules,
                    )
        else:
            r = dr.get("rect")
            if r is not None:
                _append_thin_rect(
                    float(r.x0), float(r.y0), float(r.x1), float(r.y1), horiz_rules, vert_rules
                )
    return horiz_rules, vert_rules


def _word_bboxes_from_span(sp: dict) -> list[tuple[tuple[float, float, float, float], str]]:
    """Group consecutive non-whitespace characters in a ``rawdict`` span into
    ``((x0, y0, x1, y1), word_text)`` pairs."""
    chars = sp.get("chars")
    if not chars:
        bbox = sp.get("bbox")
        text = (sp.get("text") or "").strip()
        if bbox and text:
            return [((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), text)]
        return []

    words: list[tuple[tuple[float, float, float, float], str]] = []
    cur: list[float] | None = None
    cur_text: list[str] = []
    for ch in chars:
        c = ch.get("c", "")
        if not c or c.isspace():
            if cur is not None:
                words.append(((cur[0], cur[1], cur[2], cur[3]), "".join(cur_text)))
                cur = None
                cur_text = []
            continue
        bx0, by0, bx1, by1 = ch["bbox"]
        fx0, fy0, fx1, fy1 = float(bx0), float(by0), float(bx1), float(by1)
        if cur is None:
            cur = [fx0, fy0, fx1, fy1]
            cur_text = [c]
        else:
            cur[0] = min(cur[0], fx0)
            cur[1] = min(cur[1], fy0)
            cur[2] = max(cur[2], fx1)
            cur[3] = max(cur[3], fy1)
            cur_text.append(c)
    if cur is not None:
        words.append(((cur[0], cur[1], cur[2], cur[3]), "".join(cur_text)))
    return words


def _is_prose_strike_word(word: str) -> bool:
    """True when *word* is an identifiable prose word, not a math token.

    Requires at least two alphabetic letters: single-letter tokens are math
    variables or delimiters, and digits/punctuation/control/PUA glyphs are
    operators or broken font maps, never struck prose. Accented Latin letters
    count (``isalpha``); Greek letters count as letters, so a two-letter Greek
    variable still needs its math font to be caught by the font guard.
    """
    return sum(1 for ch in (word or "") if ch.isalpha()) >= _STRIKE_PROSE_MIN_ALPHA_LETTERS


def _is_math_strike_span(font: str) -> bool:
    """True when spans in *font* are mathematics, never struck prose."""
    family = font or ""
    return is_math_font(family) is not None or bool(_MATH_EXTRA_FONT_RE.search(family))


def _is_frac_bar_rule(
    rule: tuple[float, float, float, float],
    span_bboxes: list[tuple[float, float, float, float]],
    *,
    horiz: bool,
) -> bool:
    """True when *rule* sits vertically between a numerator span above and a
    denominator span below (a LaTeX ``\\frac`` bar), not through prose.

    Both neighbours must abut the rule (gap ``<= _FRAC_BAR_MAX_GAP_PT``), cover
    at least half the rule length horizontally, and be narrower than three
    rule lengths (a full prose line is never a fraction part). For vertical
    text the roles transpose along the x axis.
    """
    rx0, ry0, rx1, ry1 = rule
    rule_len = rx1 - rx0 if horiz else ry1 - ry0
    if rule_len <= 0:
        return False
    min_ov = _FRAC_BAR_MIN_OVERLAP_FRAC * rule_len
    max_part = _FRAC_PART_MAX_WIDTH_RATIO * rule_len

    def _abuts(before: bool) -> bool:
        for sx0, sy0, sx1, sy1 in span_bboxes:
            if horiz:
                span_axis0, span_axis1, span_perp = sx0, sx1, (sy1 if before else sy0)
                rule_before = ry0 if before else ry1
                gap = (rule_before - span_perp) if before else (span_perp - rule_before)
                part_width = sx1 - sx0
            else:
                span_axis0, span_axis1, span_perp = sy0, sy1, (sx1 if before else sx0)
                rule_before = rx0 if before else rx1
                gap = (rule_before - span_perp) if before else (span_perp - rule_before)
                part_width = sy1 - sy0
            if not (0.0 <= gap <= _FRAC_BAR_MAX_GAP_PT):
                continue
            if part_width > max_part:
                continue
            rule_axis0, rule_axis1 = (rx0, rx1) if horiz else (ry0, ry1)
            if min(span_axis1, rule_axis1) - max(span_axis0, rule_axis0) >= min_ov:
                return True
        return False

    return _abuts(before=True) and _abuts(before=False)


def detect_native_strikethrough_hits(page: fitz.Page) -> int:
    """Count crossed prose words hit by a middle-band vector strikethrough rule.

    Math-font spans, non-prose tokens (single letters, digits, operators,
    broken glyphs) and LaTeX fraction bars are excluded, so equations and
    ``\\frac`` bars never read as redlines; genuine struck prose words still fire.
    """
    horiz_rules, vert_rules = _extract_thin_rules(page)
    if not horiz_rules and not vert_rules:
        return 0

    text_dict = page.get_text("rawdict")
    span_bboxes: list[tuple[float, float, float, float]] = []
    for blk in text_dict.get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", ()):
            for sp in ln.get("spans", ()):
                bbox = sp.get("bbox")
                if bbox:
                    span_bboxes.append(
                        (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                    )
    frac_bars = {
        rule
        for horiz, rules in ((True, horiz_rules), (False, vert_rules))
        for rule in rules
        if _is_frac_bar_rule(rule, span_bboxes, horiz=horiz)
    }

    hits = 0
    for blk in text_dict.get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", ()):
            dx, dy = ln.get("dir", (1.0, 0.0))
            horiz = abs(float(dx)) >= abs(float(dy))
            rules = horiz_rules if horiz else vert_rules
            if not rules:
                continue
            lx0, ly0, lx1, ly1 = ln["bbox"]
            line_axis0, line_axis1 = (float(lx0), float(lx1)) if horiz else (float(ly0), float(ly1))
            for sp in ln.get("spans", ()):
                if _is_math_strike_span(sp.get("font", "")):
                    continue
                for (wx0, wy0, wx1, wy1), word in _word_bboxes_from_span(sp):
                    if not _is_prose_strike_word(word):
                        continue
                    ww = wx1 - wx0
                    wh = wy1 - wy0
                    if not (ww > _STRIKE_SPAN_MIN_SIZE_PT and wh > _STRIKE_SPAN_MIN_SIZE_PT):
                        continue
                    if horiz:
                        word_axis0, word_axis1, word_len = wx0, wx1, ww
                        perp0, perp_len = wy0, wh
                    else:
                        word_axis0, word_axis1, word_len = wy0, wy1, wh
                        perp0, perp_len = wx0, ww
                    min_ov = max(_STRIKE_MIN_OVERLAP_PT, _STRIKE_MIN_OVERLAP_FRAC * word_len)

                    for rule in rules:
                        if rule in frac_bars:
                            continue
                        rx0, ry0, rx1, ry1 = rule
                        if horiz:
                            rule_axis0, rule_axis1 = rx0, rx1
                            mid = 0.5 * (ry0 + ry1)
                        else:
                            rule_axis0, rule_axis1 = ry0, ry1
                            mid = 0.5 * (rx0 + rx1)
                        # Decorative banner/footer rule guard: ignore rules overhanging BOTH
                        # ends of the line by > 20pt (e.g. footer rule behind 'A-2').
                        if (
                            rule_axis0 < line_axis0 - _DECORATIVE_RULE_LINE_OVERHANG_PT
                            and rule_axis1 > line_axis1 + _DECORATIVE_RULE_LINE_OVERHANG_PT
                        ):
                            continue
                        ov = min(word_axis1, rule_axis1) - max(word_axis0, rule_axis0)
                        if ov < min_ov:
                            continue
                        frac = (mid - perp0) / perp_len
                        if _STRIKE_MID_FRAC_MIN <= frac <= _STRIKE_MID_FRAC_MAX:
                            hits += 1
                            break
    return hits


def _dominant_text_direction(page: fitz.Page) -> tuple[float, float]:
    """Compute dominant text direction ``(dx, dy)`` weighted by non-whitespace line length."""
    wx = 0.0
    wy = 0.0
    text_dict = page.get_text("dict")
    for blk in text_dict.get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", ()):
            ln_text = "".join(sp.get("text", "") for sp in ln.get("spans", ()))
            weight = sum(1 for ch in ln_text if not ch.isspace())
            if weight <= 0:
                continue
            dx, dy = ln.get("dir", (1.0, 0.0))
            wx += float(dx) * weight
            wy += float(dy) * weight
    if wx == 0.0 and wy == 0.0:
        return (1.0, 0.0)
    return (wx, wy)


def _project_bbox_to_reading_upright(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    dom_dir: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Project page-space bbox ``(x0, y0, x1, y1)`` into reading-upright ``(u0, v0, u1, v1)``."""
    dx, dy = dom_dir
    if abs(dx) >= abs(dy):
        if dx >= 0.0:
            return (x0, y0, x1, y1)
        return (-x1, -y1, -x0, -y0)
    if dy < 0.0:
        return (-y1, x0, -y0, x1)
    return (y0, -x1, y1, -x0)


def detect_interleaved_two_column_prose(page: fitz.Page) -> int:
    """Return max L/R column switch count (>= 3) if native block order interleaves two columns."""
    from socr.tables.reconstruct import chart_region_clusters

    try:
        clusters = list(chart_region_clusters(page) or [])
    except Exception:
        clusters = []
    padded_charts = [
        fitz.Rect(
            float(core[0]) - 30.0,
            float(core[1]) - 20.0,
            float(core[2]) + 20.0,
            float(core[3]) + 25.0,
        )
        for core, _ in clusters
    ]

    dom_dir = _dominant_text_direction(page)
    blocks: list[tuple[float, float, float, float]] = []
    for blk in page.get_text("blocks"):
        if blk[6] != 0:
            continue
        if len(str(blk[4]).split()) < _MIN_BLOCK_WORDS:
            continue
        if padded_charts:
            br = fitz.Rect(float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]))
            br_area = max(br.get_area(), 1.0)
            if any(
                cr.intersects(br) and (br & cr).get_area() >= 0.5 * br_area for cr in padded_charts
            ):
                continue
        blocks.append(
            _project_bbox_to_reading_upright(
                float(blk[0]),
                float(blk[1]),
                float(blk[2]),
                float(blk[3]),
                dom_dir,
            )
        )

    if len(blocks) < _MIN_INTERLEAVED_BLOCKS:
        return 0

    u_min = min(b[0] for b in blocks)
    u_max = max(b[2] for b in blocks)
    u_span = u_max - u_min
    if u_span < _MIN_U_SPAN_PT:
        return 0

    max_switches = 0
    for frac in _GUTTER_FRACTIONS:
        g = u_min + frac * u_span
        left = [b for b in blocks if b[2] <= g + _GUTTER_TOLERANCE_PT]
        right = [b for b in blocks if b[0] >= g - _GUTTER_TOLERANCE_PT]
        if len(left) < _MIN_COLUMN_BLOCKS or len(right) < _MIN_COLUMN_BLOCKS:
            continue

        ov0 = max(min(b[1] for b in left), min(b[1] for b in right))
        ov1 = min(max(b[3] for b in left), max(b[3] for b in right))
        if ov1 - ov0 < _MIN_VERTICAL_OVERLAP_PT:
            continue

        if any(
            b[0] < g - _GUTTER_TOLERANCE_PT
            and b[2] > g + _GUTTER_TOLERANCE_PT
            and b[3] > ov0 + _CROSS_GUTTER_VERTICAL_PAD_PT
            and b[1] < ov1 - _CROSS_GUTTER_VERTICAL_PAD_PT
            for b in blocks
        ):
            continue

        # Restrict sequence to blocks inside the overlapping vertical band so unrelated
        # headers, footers, or bottom footnotes cannot inflate column switches.
        seq = [
            "L" if b[2] <= g + _GUTTER_TOLERANCE_PT else "R"
            for b in blocks
            if (b[2] <= g + _GUTTER_TOLERANCE_PT or b[0] >= g - _GUTTER_TOLERANCE_PT)
            and b[3] > ov0 - _GUTTER_TOLERANCE_PT
            and b[1] < ov1 + _GUTTER_TOLERANCE_PT
        ]
        switches = sum(a != b for a, b in zip(seq, seq[1:]))
        if switches >= _MIN_COLUMN_SWITCHES:
            max_switches = max(max_switches, switches)

    return max_switches
