"""Perpendicular edge-margin publisher watermark detection and filtering.

Academic journal PDFs (Wiley, OUP/REStud, JSTOR, etc.) stamp vertical download
disclaimers along the outer left or right margin (rotated 90/270 degrees
relative to the page's dominant reading direction). Those margin stamps poison:

  - native table rowizers (dropping 15+ watermark words per page),
  - prose-floor reading-order checks (merging the right-margin URL into the
    same y-band as table notes and tripping ``order_gate``), and
  - VLM table readers (causing numeric-sequence hallucinations like 1940..3000).

This module detects ONLY lines that are BOTH perpendicular to the page's
dominant text direction AND confined to the outer 8% edge margin, so ordinary
body text, table headers, and rotated landscape tables are never touched.
"""

from __future__ import annotations

import fitz

from socr.core.born_digital import dominant_text_direction

#: Fraction of page width/height defining the outer edge margin band.
MARGIN_STAMP_EDGE_FRACTION: float = 0.08
#: Minimum span along the edge axis (as fraction of page extent) OR URL/publisher cue.
_STAMP_MIN_SPAN_FRACTION: float = 0.35
_STAMP_CUES: tuple[str, ...] = (
    "downloaded from",
    "wiley online library",
    "terms and conditions",
    "academic.oup.com",
    "jstor",
    "ssrn",
    "doi/",
    "https://",
    "http://",
    "copyright",
    "all rights reserved",
)


def perpendicular_margin_stamp_rects(page: fitz.Page) -> list[fitz.Rect]:
    """Return bounding rects of perpendicular edge-margin watermark lines."""
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return []
    dom_dx, dom_dy = dominant_text_direction(blocks)
    rect = page.rect
    width = float(rect.width)
    height = float(rect.height)
    if width <= 0 or height <= 0:
        return []

    stamps: list[fitz.Rect] = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            # Must be nearly orthogonal to the page's dominant text direction.
            dot = abs(float(dx) * dom_dx + float(dy) * dom_dy)
            if dot > 0.25:
                continue
            bb = fitz.Rect(line["bbox"])
            txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip().lower()
            if not txt:
                continue
            # Check outer 8% margin band along the axis perpendicular to the stamp.
            in_lr_margin = abs(dy) > 0.5 and (
                bb.x0 >= rect.x1 - width * MARGIN_STAMP_EDGE_FRACTION
                or bb.x1 <= rect.x0 + width * MARGIN_STAMP_EDGE_FRACTION
            )
            in_tb_margin = abs(dx) > 0.5 and (
                bb.y0 >= rect.y1 - height * MARGIN_STAMP_EDGE_FRACTION
                or bb.y1 <= rect.y0 + height * MARGIN_STAMP_EDGE_FRACTION
            )
            if not (in_lr_margin or in_tb_margin):
                continue
            long_enough = (in_lr_margin and bb.height >= height * _STAMP_MIN_SPAN_FRACTION) or (
                in_tb_margin and bb.width >= width * _STAMP_MIN_SPAN_FRACTION
            )
            has_cue = any(cue in txt for cue in _STAMP_CUES)
            if long_enough or has_cue:
                stamps.append(bb)
    return stamps


def strip_margin_stamp_words(page: fitz.Page, words: list) -> list:
    """Filter out ``page.get_text('words')`` entries overlapping margin stamps."""
    if not words:
        return words
    stamps = perpendicular_margin_stamp_rects(page)
    if not stamps:
        return words
    return [w for w in words if not any(fitz.Rect(w[:4]).intersects(s) for s in stamps)]
