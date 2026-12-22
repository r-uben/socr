"""Greek letters a page prints only inside its charts and diagrams.

``audit_page_math_against_native`` compares the Greek letters of the native text layer with
those of a model reading. The text layer also reports a chart's own labels (an axis title, a
node in a flow diagram), which a transcription of the prose and equations legitimately leaves
out. Gertler and Kiyotaki (2015) pp. 7, 23 and 24 each print one such letter, and the audit
refused three independent readings of each page over it.

Only a family whose EVERY occurrence lies in a figure is reported. Any doubt (no figure found,
running text inside the box, an error) reports nothing, which leaves the audit as strict as
it was without this module.
"""

from __future__ import annotations

import logging
import re

import fitz

logger = logging.getLogger(__name__)

#: A text line with at least this many words is running text, not a chart label. Measured on
#: the 691 pages of the 14-paper benchmark: a plain union of chart boxes takes in text of this
#: length on 20 of them (figure notes, a table header between two panels), and Aoki, Munakata
#: and Sudo (2019) p. 64 draws a frame around a paragraph that defines the regression.
RUNNING_TEXT_MIN_WORDS = 8

_WORD_RE = re.compile(r"[^\W\d_]{2,}")


def _center_in(box: fitz.Rect, region: fitz.Rect) -> bool:
    return fitz.Point((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2) in region


def _overlaps(box: fitz.Rect, region: fitz.Rect) -> bool:
    """Any shared area. A wide figure note can overlap a narrow panel's gap off-centre."""
    return not (box & region).is_empty


def _draws_curve_or_diagonal(drawings: list, region: fitz.Rect) -> bool:
    """A plotted line or an arrow, which the rules of a table or a frame never are."""
    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None or not _center_in(rect, region):
            continue
        for item in drawing.get("items") or ():
            if item[0] == "c":
                return True
            if item[0] == "l":
                dx, dy = abs(item[1].x - item[2].x), abs(item[1].y - item[2].y)
                # A rule drawn slightly off axis moves less than its own stroke width.
                stroke = drawing.get("width") or 1.0
                if min(dx, dy) > stroke:
                    return True
    return False


def _merge_panels(panels: list, blockers: list) -> list:
    """Join panels of one figure, unless running text or a ruled table lies between them."""
    panels = list(panels)
    merged = True
    while merged:
        merged = False
        for i in range(len(panels)):
            for j in range(i + 1, len(panels)):
                hull = panels[i] | panels[j]
                if any(_overlaps(box, hull) for box in blockers):
                    continue
                panels[i] = hull
                del panels[j]
                merged = True
                break
            if merged:
                break
    return panels


def _running_text(page) -> list[fitz.Rect]:
    """The text lines too long to be chart labels."""
    return [
        fitz.Rect(line["bbox"])
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", ())
        if len(_WORD_RE.findall("".join(s["text"] for s in line["spans"])))
        >= RUNNING_TEXT_MIN_WORDS
    ]


def _figures_and_tables(page) -> tuple[list[fitz.Rect], list[fitz.Rect]]:
    """The page's clusters of drawing ink: those with a chart's marks, and the rest."""
    from socr.tables.chart_clusters import (
        has_filled_rects_or_thick_strokes,
        sized_drawing_clusters,
    )

    clusters = [fitz.Rect(core) for core, _expanded in sized_drawing_clusters(page)]
    drawings = page.get_drawings() if clusters else []
    figures, tables = [], []
    for region in clusters:
        is_figure = _draws_curve_or_diagonal(drawings, region) or has_filled_rects_or_thick_strokes(
            page, tuple(region)
        )
        (figures if is_figure else tables).append(region)
    return figures, tables


def chart_label_areas(page) -> tuple[list[fitz.Rect], list[fitz.Rect]]:
    """(figures, running text): a glyph inside the first and outside the second is a label.

    Unlike :func:`figure_regions` this keeps a figure whose box runs into its own note.
    """
    figures, _tables = _figures_and_tables(page)
    return figures, _running_text(page) if figures else []


def figure_regions(page) -> list[fitz.Rect]:
    """The page's charts and diagrams, panels of one figure joined so shared labels count.

    A cluster of drawing ink is a figure when it carries chart marks, a curve or a diagonal;
    a ruled table carries none of them. A cluster with running text inside is a frame around
    prose and is dropped.
    """
    figures, tables = _figures_and_tables(page)
    if not figures:
        return []
    running_text = _running_text(page)
    panels = [f for f in figures if not any(_overlaps(box, f) for box in running_text)]
    return _merge_panels(panels, running_text + tables)


def figure_only_greek_families(page) -> frozenset[str]:
    """Greek families whose every occurrence on *page* lies inside a figure. Never raises."""
    from socr.math.verify_math import native_greek_family

    try:
        regions = figure_regions(page)
        if not regions:
            return frozenset()
        in_figure: set[str] = set()
        in_body: set[str] = set()
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        family = native_greek_family(char["c"])
                        if family is None:
                            continue
                        inside = any(fitz.Point(char["origin"]) in r for r in regions)
                        (in_figure if inside else in_body).add(family)
        return frozenset(in_figure - in_body)
    except Exception as exc:
        logger.warning("figure Greek scan failed; the math audit stays strict: %s", exc)
        return frozenset()
