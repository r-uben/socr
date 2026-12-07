"""Native text hygiene, region geometry, table/signal detectors, and extraction helpers.

Extracted from :mod:`socr.core.born_digital` (W3-04). All symbols remain
re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import TYPE_CHECKING

import fitz

from socr.core.native_decimal_repair import NativePageProjection, native_page_text
from socr.core.native_links import (
    _apply_links_to_cell,
    _assign_links_to_cells,
    _cell_bbox,
    _line_text,
    _spans_with_repair,
)

logger = logging.getLogger("socr.core.born_digital")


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


class _NativeExtractionMixin:
    """Projection, reference, table-detection, verification, and text-quality helpers."""

    if TYPE_CHECKING:
        _last_extraction_failed_ordinals: list[int]
        _last_extraction_table_count: int
        _last_extraction_region_identities: list[str]
        _native_projection_this_page: NativePageProjection | None
        _native_projection_page_ref: object
        _native_projection_has_tables: bool | None
        _native_projection_failed: bool

        def _native_projection_for(
            self, page: fitz.Page, *, has_tables: bool | None = None
        ) -> NativePageProjection | None: ...

    @staticmethod
    def _safe_page_xref(doc, index: int) -> int:
        """The page object's xref, or 0 when it cannot be read (damaged page)."""
        try:
            return int(doc.page_xref(index))
        except Exception:  # noqa: BLE001 - an unreadable page has no identity to keep
            return 0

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
