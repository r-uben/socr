"""PDF ``/URI`` hyperlink recovery and cell/line link splicing.

Extracted from :mod:`socr.core.born_digital` (W3-04). All symbols remain
re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import fitz


def _rect_coverage(inner, outer) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer`` (0.0-1.0)."""
    area = inner.get_area()
    if area <= 0:
        return 0.0
    overlap = inner & outer
    if not overlap.is_valid or overlap.is_empty:
        return 0.0
    return overlap.get_area() / area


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
