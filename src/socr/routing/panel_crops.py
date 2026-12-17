"""Deterministic multi-panel table crop planner for local VLM OCR.

Dense multi-panel academic tables (e.g. *Journal of Finance* Table III with
Panels A–B stacked vertically, or landscape Table VIII with Panels A–B side by
side) overwhelm local VLMs when rendered as one giant full-page image, causing
token-repeat aborts or header/column collapse.

This module inspects PyMuPDF text geometry in upright reading coordinates
(honouring ``upright_rotation_for``) to detect >= 2 distinct ``Panel <Letter>``
table headings, crops out perpendicular edge-margin publisher watermarks, and
emits ordered ``(label, fitz.Rect)`` clips in PDF page coordinates so each panel
can be OCR'd cleanly and merged in reading order.
"""

from __future__ import annotations

import re

import fitz

from socr.core.born_digital import upright_rotation_for
from socr.core.margin_stamps import perpendicular_margin_stamp_rects

#: Matches genuine panel headings ("Panel A: ...", "Panel B.", "Panel C — ...")
#: while rejecting prose descriptions ("Panel A presents the empirical...").
_PANEL_HEADING_RE = re.compile(r"^Panel\s+([A-Z])\s*(?:[:.\-–—]|$)", re.IGNORECASE)
_PROSE_PANEL_REF_RE = re.compile(
    r"^Panel\s+[A-Z]\s+(?:presents|shows|reports|lists|summarizes|gives|displays|contains)\b",
    re.IGNORECASE,
)

#: Upright y-tolerance for treating two panel headings as side-by-side.
_SIDE_BY_SIDE_Y_TOL_PT: float = 25.0
#: Minimum upright y-separation for treating two panel headings as stacked.
_STACKED_MIN_Y_GAP_PT: float = 40.0
#: Padding above a panel heading when slicing into bands (PDF points).
_PANEL_PAD_PT: float = 8.0
#: Minimum upright height/width (pt) for a header/caption crop to be worth emitting.
_MIN_HEADER_EXTENT_PT: float = 30.0


def _upright_transform(
    page: fitz.Page, rotation: int
) -> tuple[fitz.Matrix, fitz.Matrix, fitz.Rect]:
    """Return ``(to_upright, from_upright, upright_page_rect)``."""
    rect = page.rect
    if not rotation:
        ident = fitz.Matrix(1, 0, 0, 1, 0, 0)
        return ident, ident, fitz.Rect(rect)
    # Build the exact rotation matrix that maps page.rect -> [0, W] x [0, H].
    rot_m = fitz.Matrix(1, 0, 0, 1, 0, 0).prerotate(rotation)
    raw_u = rect * rot_m
    tx, ty = -raw_u.x0, -raw_u.y0
    to_u = fitz.Matrix(rot_m.a, rot_m.b, rot_m.c, rot_m.d, rot_m.e + tx, rot_m.f + ty)
    from_u = ~to_u
    return to_u, from_u, rect * to_u


def _trim_stamps_upright(u_rect: fitz.Rect, stamp_rects_u: list[fitz.Rect]) -> fitz.Rect:
    """Trim perpendicular edge-margin stamps off the outer edges of *u_rect*."""
    x0, y0, x1, y1 = u_rect.x0, u_rect.y0, u_rect.x1, u_rect.y1
    w = x1 - x0
    h = y1 - y0
    for sr in stamp_rects_u:
        # Thin vertical strip on right or left edge
        if sr.width < w * 0.12:
            if sr.x0 >= x0 + w * 0.88:
                x1 = min(x1, sr.x0 - 2.0)
            elif sr.x1 <= x0 + w * 0.12:
                x0 = max(x0, sr.x1 + 2.0)
        # Thin horizontal strip on top or bottom edge
        if sr.height < h * 0.12:
            if sr.y0 >= y0 + h * 0.88:
                y1 = min(y1, sr.y0 - 2.0)
            elif sr.y1 <= y0 + h * 0.12:
                y0 = max(y0, sr.y1 + 2.0)
    if x1 > x0 + 20 and y1 > y0 + 20:
        return fitz.Rect(x0, y0, x1, y1)
    return u_rect


def _detect_panel_headings_upright(
    page: fitz.Page, to_u: fitz.Matrix
) -> list[tuple[str, fitz.Rect]]:
    """Return ``(panel_letter, upright_rect)`` for genuine panel headings."""
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return []
    seen: dict[str, fitz.Rect] = {}
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
            if not txt or _PROSE_PANEL_REF_RE.match(txt):
                continue
            m = _PANEL_HEADING_RE.match(txt)
            if not m:
                continue
            letter = m.group(1).upper()
            if letter in seen:
                continue
            u_bb = fitz.Rect(line["bbox"]) * to_u
            seen[letter] = u_bb
    return list(seen.items())


def plan_multipanel_crops(page: fitz.Page) -> list[tuple[str, fitz.Rect]] | None:
    """Plan per-panel ``(label, pdf_clip_rect)`` crops for a multi-panel table page.

    Returns ``None`` when fewer than two genuine ``Panel <Letter>`` headings
    are found or their geometry is neither cleanly side-by-side nor cleanly
    stacked. Returned rects are in the page's native PDF coordinate space (ready
    for ``page.get_pixmap(matrix=mat, clip=rect)`` with ``mat.prerotate(rot)``).
    """
    rotation = upright_rotation_for(page)
    to_u, from_u, u_page = _upright_transform(page, rotation)
    headings = _detect_panel_headings_upright(page, to_u)
    if len(headings) < 2:
        return None

    stamps_u = [sr * to_u for sr in perpendicular_margin_stamp_rects(page)]
    bounds = _trim_stamps_upright(u_page, stamps_u)

    # Case 1: Side-by-side panels (all headings at nearly the same upright y).
    ys = [bb.y0 for _, bb in headings]
    if max(ys) - min(ys) <= _SIDE_BY_SIDE_Y_TOL_PT:
        ordered = sorted(headings, key=lambda item: item[1].x0)
        panel_top = max(bounds.y0, min(ys) - _PANEL_PAD_PT)
        u_clips: list[tuple[str, fitz.Rect]] = []
        if panel_top - bounds.y0 >= _MIN_HEADER_EXTENT_PT:
            u_clips.append(("header", fitz.Rect(bounds.x0, bounds.y0, bounds.x1, panel_top)))
        # Compute horizontal split boundaries halfway between adjacent heading boxes.
        edges = [bounds.x0]
        for i in range(len(ordered) - 1):
            left_bb = ordered[i][1]
            right_bb = ordered[i + 1][1]
            if right_bb.x0 <= left_bb.x1:
                return None  # overlapping headings -> ambiguous split
            edges.append((left_bb.x1 + right_bb.x0) / 2.0)
        edges.append(bounds.x1)
        for i, (letter, _bb) in enumerate(ordered):
            x0 = max(bounds.x0, edges[i] - 4.0)
            x1 = min(bounds.x1, edges[i + 1] + 4.0)
            u_clips.append((f"panel_{letter}", fitz.Rect(x0, panel_top, x1, bounds.y1)))
        return [(lbl, (r * from_u) & page.rect) for lbl, r in u_clips]

    # Case 2: Vertically stacked panels (headings sorted top-to-bottom).
    ordered = sorted(headings, key=lambda item: item[1].y0)
    for i in range(len(ordered) - 1):
        if ordered[i + 1][1].y0 - ordered[i][1].y0 < _STACKED_MIN_Y_GAP_PT:
            return None
    u_clips = []
    first_top = max(bounds.y0, ordered[0][1].y0 - _PANEL_PAD_PT)
    if first_top - bounds.y0 >= _MIN_HEADER_EXTENT_PT:
        u_clips.append(("header", fitz.Rect(bounds.x0, bounds.y0, bounds.x1, first_top)))
    for i, (letter, bb) in enumerate(ordered):
        y0 = max(bounds.y0, bb.y0 - _PANEL_PAD_PT)
        y1 = min(bounds.y1, ordered[i + 1][1].y0 - 2.0) if i + 1 < len(ordered) else bounds.y1
        u_clips.append((f"panel_{letter}", fitz.Rect(bounds.x0, y0, bounds.x1, y1)))
    return [(lbl, (r * from_u) & page.rect) for lbl, r in u_clips]


#: Minimum upright height (pt) required before bisecting a failing panel crop.
_MIN_BISECT_HEIGHT_PT: float = 140.0


def bisect_crop_upright(
    page: fitz.Page, clip_rect: fitz.Rect, rotation: int
) -> tuple[fitz.Rect, fitz.Rect] | None:
    """Split one tall panel crop horizontally in upright reading coordinates.

    Picks the widest horizontal whitespace gap between text lines within the
    middle ``[30%, 70%]`` band of the crop (falling back to the exact vertical
    midpoint) so a dense panel that hits local VLM token-repeat limits can be
    retried as two smaller sub-crops without slicing through a text row.
    """
    to_u, from_u, _ = _upright_transform(page, rotation)
    u_clip = fitz.Rect(clip_rect) * to_u
    h = u_clip.height
    if h < _MIN_BISECT_HEIGHT_PT:
        return None

    intervals: list[tuple[float, float]] = []
    try:
        for w in page.get_text("words"):
            u_bb = fitz.Rect(w[0], w[1], w[2], w[3]) * to_u
            cx = (u_bb.x0 + u_bb.x1) / 2.0
            cy = (u_bb.y0 + u_bb.y1) / 2.0
            if u_clip.x0 <= cx <= u_clip.x1 and u_clip.y0 <= cy <= u_clip.y1:
                intervals.append((u_bb.y0, u_bb.y1))
    except Exception:
        intervals = []

    split_y = (u_clip.y0 + u_clip.y1) / 2.0
    if intervals:
        intervals.sort()
        merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
        for y0, y1 in intervals[1:]:
            if y0 <= merged[-1][1] + 1.0:
                merged[-1][1] = max(merged[-1][1], y1)
            else:
                merged.append([y0, y1])
        lo = u_clip.y0 + 0.30 * h
        hi = u_clip.y0 + 0.70 * h
        best_gap = -1.0
        for prev, nxt in zip(merged, merged[1:]):
            mid = (prev[1] + nxt[0]) / 2.0
            gap = nxt[0] - prev[1]
            if lo <= mid <= hi and gap > best_gap:
                best_gap = gap
                split_y = mid

    top_u = fitz.Rect(u_clip.x0, u_clip.y0, u_clip.x1, split_y)
    bot_u = fitz.Rect(u_clip.x0, split_y, u_clip.x1, u_clip.y1)
    top_pdf = (top_u * from_u) & page.rect
    bot_pdf = (bot_u * from_u) & page.rect
    if top_pdf.is_empty or bot_pdf.is_empty:
        return None
    return top_pdf, bot_pdf
