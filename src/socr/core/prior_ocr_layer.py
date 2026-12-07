"""Prior-OCR-layer detection, raster opacity, and transparency forensics.

Extracted from :mod:`socr.core.born_digital` (W3-04). All symbols remain
re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import logging
import math
import re
from typing import TYPE_CHECKING

import fitz

from socr.core.native_extraction import clean_native_text

logger = logging.getLogger("socr.core.born_digital")


#: ``/ca`` (fill) and ``/CA`` (stroke) alpha in a graphics state, as written in the PDF.
_ALPHA_RE = re.compile(r"/(?:ca|CA)\s+([0-9]*\.?[0-9]+)")

#: An indirect object reference, ``15 0 R``, as written in a PDF dictionary.
_INDIRECT_REF_RE = re.compile(r"\b(\d+)\s+\d+\s+R\b")


#: #1156: how far apart two APIs' bounding boxes for the SAME drawn image may be, in
#: points, before they are not the same placement. Measured, not chosen: over 598 pages
#: of 150 corpus PDFs, every page whose drawing order and ``get_image_info`` agreed on
#: the image COUNT also agreed on every bbox to better than 0.5 pt -- there were zero
#: mismatches at that tolerance (``scratch/1156a/image_pairing_probe.py``). It is a float
#: identity tolerance on a geometric equality, not a threshold on the evidence.
_IMAGE_BOX_TOLERANCE_PT = 0.5


def _image_info_for_box(infos: list, drawn: fitz.Rect, page_rect: fitz.Rect) -> dict:
    """The ``get_image_info`` entry describing the image drawn at *drawn*.

    #1156: the opacity test used to pair the Nth image in the DRAWING ORDER with
    ``infos[N]``, an ordering agreement between two different PyMuPDF APIs that nothing
    guaranteed. Measured on 598 pages of 150 corpus PDFs: 25 disagree on the count, every
    one of them with FEWER images in the drawing order than ``get_image_info`` lists, so
    from the first missing one onwards each drawn image was read against another image's
    metadata. (The old code had a second desync of its own: it advanced its counter only
    for images whose box survived clipping to the page, while ``infos`` lists them all.)

    Pairing on geometry removes the assumption. An entry that matches nothing returns
    ``{}``, which ``_image_is_opaque`` reads as NOT opaque -- the fail-closed direction
    for both callers: the page keeps its native check, and the witness test says "no
    independent reading".
    """
    best: dict = {}
    for info in infos:
        box = fitz.Rect(info.get("bbox") or (0, 0, 0, 0))
        if max(abs(a - b) for a, b in zip(tuple(box), tuple(drawn))) <= _IMAGE_BOX_TOLERANCE_PT:
            return info
        # A placement clipped by the page: compare what is actually on the page.
        clipped = box & page_rect
        target = drawn & page_rect
        if (
            not clipped.is_empty
            and not target.is_empty
            and max(abs(a - b) for a, b in zip(tuple(clipped), tuple(target)))
            <= _IMAGE_BOX_TOLERANCE_PT
        ):
            best = info
    return best


def _any_alpha_below_one(text: str | None) -> bool:
    """Does this graphics-state blob declare an alpha below 1?

    #1156 round 2 (r-uben blocker 5): the ONLY place a malformed VALUE is tolerated. A
    non-numeric alpha is "no declared alpha" by the same positive-evidence rule the
    callers use, and it is caught HERE -- around the parsing of a string already in hand
    -- so that a PyMuPDF failure during the document reads, which raises the same
    ``ValueError``, can propagate instead of being swallowed with it.
    """
    # No try here (round 3, r-uben soft 2): ``_ALPHA_RE`` captures
    # ``[0-9]*\.?[0-9]+``, which ``float()`` always accepts, so the catch this function
    # was built around could not be reached by any input -- a guard that cannot fail.
    # What the function IS for survives unchanged: it is the one place that parses an
    # already-fetched string, so the document reads above it can propagate a PyMuPDF
    # failure that raises the very same ``ValueError``.
    return any(float(v) < 1.0 for v in _ALPHA_RE.findall(text or ""))


#: #1156: tiled scans leave sub-point seams between their strips, so a text line
#: crossing one is not uncovered -- it is covered by two tiles that do not quite meet.
#: Each tile is grown by this much before the coverage test.
#:
#: Derivation, bounded from both sides rather than fitted:
#:   * measured gap between adjacent strips on a 29-strip page: ~6e-5 pt (the floats
#:     differ at the 5th decimal: a strip ends at 27.310302734375 and the next begins
#:     at 27.31036376953125). 0.01 pt is two orders of magnitude above that, so every
#:     such seam closes.
#:   * one device pixel at 1200 dpi -- finer than any scan in the corpus -- is 72/1200
#:     = 0.06 pt. 0.01 pt is well under a single pixel at that resolution, so nothing a
#:     reader could see is swallowed.
#:   * bounded from above by a test: a genuine 3 pt gutter with the page's own line in
#:     it must still read as VISIBLE text
#:     (``test_a_visible_line_in_a_gutter_is_not_swallowed_by_the_seam_tolerance``),
#:     and widening this constant to 2 pt fails it.
#: It is a statement about the page's geometry, not a cut tuned on the corpus.
_SEAM_PT = 0.01


def _union_area(boxes: list, clip) -> float:
    """Area of the union of ``boxes`` clipped to ``clip`` (sweep over x, merged y intervals)."""
    rects = []
    for b in boxes:
        r = fitz.Rect(b) & clip
        if not r.is_empty:
            rects.append((r.x0, r.y0, r.x1, r.y1))
    if not rects:
        return 0.0
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    total = 0.0
    for x_lo, x_hi in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= x_lo and r[2] >= x_hi)
        covered = 0.0
        cur_lo = cur_hi = None
        for lo, hi in spans:
            if cur_hi is None or lo > cur_hi:
                if cur_hi is not None:
                    covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        if cur_hi is not None:
            covered += cur_hi - cur_lo
        total += covered * (x_hi - x_lo)
    return total


class _PriorOcrLayerMixin:
    """Prior-OCR, raster-coverage, transparency, and furniture helpers."""

    if TYPE_CHECKING:
        MIN_CHARS_FOR_TEXT_LAYER: int
        MIN_WORDS_PER_PAGE: int
        RASTER_DOMINANCE_RATIO: float
        _repeated_slots: frozenset
        _doc_folio_slots: frozenset

        def _native_projection_text(self, page: fitz.Page) -> str: ...

        @staticmethod
        def _repeated_text_slots(doc: object) -> frozenset: ...

        @staticmethod
        def _folio_slots(doc: object, repeated_slots: frozenset) -> frozenset: ...

    @staticmethod
    def _prior_ocr_note(scan_failed: bool) -> str:
        """#1156's note, in ONE wording, for both of its stamping points (#1203)."""
        return (
            "text layer is an earlier OCR reading (hidden under the page raster)"
            + (" (scan failed: unknown)" if scan_failed else "")
            + " -> OCR"
        )

    def _assess_prior_ocr_layer(self, page: fitz.Page) -> tuple[bool, bool]:
        """#1156's drawing-order answer for one page: ``(found, scan_failed)``.

        Factored out of ``_assess_page_signals`` for #1203. That body returns TEN times
        before it reached this check, and each of those returns is a born-digital
        rejection -- so a page rejected for another reason recorded no answer at all, and
        lost the mark, the sidecar retention, the document bucket and both meter lanes.
        Measured on THIS tree, before and after (``scratch/1203/``): 307 of the 355
        unflagged pages the 455-PDF Fed census recorded gain the flag (~3,960 of the
        5,870-PDF corpus at the census's x12.9), and 80 pages of the corpus probe set --
        which is the count the issue reports. Zero in the other direction and zero routing
        changes.

        Round 1 correction (Argon P1, r-uben should-fix 2): "zero pages change what they
        SHIP" was WRONG, and so was the reason given for it. Most native floors sit inside
        ``manifest.py``'s ``if p.is_born_digital and p.native_text`` branch, which these
        pages satisfy neither half of -- but ``UNVERIFIABLE_TABLE_SCANNED`` (~4246) is
        reached by ``not p.is_born_digital and scanned_table_evidence_failed``, i.e. on
        exactly these pages, and #649's ``native_prose_floor_text`` shipped the earlier OCR
        run's own paragraphs from there. That is now gated on ``prior_ocr_layer_found``,
        so such a page falls to its marker plus page image and the layer stays retained,
        unshipped. See ``docs/log/2026-10-18_1203-early-returns.md``.

        Called ONCE per page, from ``_assess_page``, which is the stamping point every
        early return already passes through.
        """
        try:
            return (
                self._has_prior_ocr_layer(
                    page,
                    getattr(self, "_repeated_slots", frozenset()),
                    getattr(self, "_doc_folio_slots", frozenset()),
                ),
                False,
            )
        except Exception:
            # Fail towards suspicion: an unreadable page is never evidence of trust.
            logger.warning("#1156: prior-OCR-layer scan failed", exc_info=True)
            return (False, True)

    def _has_invisible_text_over_raster(self, page: fitz.Page) -> bool:
        """#961: the page's text is mostly invisible (render mode 3, by characters) AND
        the UNION of its raster images, clipped to the page, covers >=
        ``RASTER_DOMINANCE_RATIO`` of it.

        A sum of image boxes would let overlapping images inflate coverage, and "any
        invisible span" would re-route a born-digital page with a background image plus a
        little invisible accessibility text; a scan's old OCR layer is the page's text.
        Coverage is computed first and the (costlier) text trace is skipped when there is
        not enough raster, so a born-digital page pays only ``get_image_info``.
        Visibility comes from the text layer's own ``alpha`` (#1189), not from
        ``get_texttrace``, which aborts the interpreter on some PyMuPDF versions --
        see :func:`socr.tables.source_evidence.text_layer_invisible_char_counts`.

        Raises on a PyMuPDF failure; the caller fails closed.
        """
        from socr.tables.source_evidence import text_layer_invisible_char_counts

        page_area = page.rect.get_area()
        if page_area <= 0:
            return False
        boxes = [fitz.Rect(info["bbox"]) for info in page.get_image_info() if info.get("bbox")]
        if _union_area(boxes, page.rect) / page_area < self.RASTER_DOMINANCE_RATIO:
            return False
        invisible, total = text_layer_invisible_char_counts(page)
        return invisible * 2 > total

    def refused_layer_can_judge(self, page: fitz.Page) -> bool:
        """#1267: may a page this classifier refused have its layer used to judge a reading?

        Asked only of a page refused for excessive spacing alone (``refused_for_spacing_alone``):
        dense number tables read that way on real layers, while every other refusal doubts the
        layer's characters. The prior-OCR findings are incomplete after a refusal, and each of them
        can miss a layer over an inset or non-opaque raster, so this does not ask them. An earlier OCR run needs a
        scan to read, so a refused page judges only when it holds no image at all and its text is
        mostly visible. Its own minimums tell a real layer from a stamp. Fails closed: an unreadable
        page cannot judge.
        """
        from socr.tables.source_evidence import text_layer_invisible_char_counts

        try:
            text, _zw, _spaces = clean_native_text(self._native_projection_text(page))
            if len(text) < self.MIN_CHARS_FOR_TEXT_LAYER:
                return False
            if len(text.split()) < self.MIN_WORDS_PER_PAGE:
                return False
            if page.get_image_info():
                return False
            invisible, total = text_layer_invisible_char_counts(page)
            return invisible * 2 <= total
        except Exception:
            logger.warning("#1267: refused-layer scan failed", exc_info=True)
            return False

    def _read_document_furniture(self, doc) -> None:
        """#1156: read this document's repetition evidence onto the detector, once.

        Repetition is a property of the DOCUMENT, so it cannot be derived from the page
        the predicate is asked about. A failure leaves both sets empty, which can only
        make the prior-OCR predicate QUIETER (a page with any visible word then keeps its
        own text) -- never louder.

        The attribute is NOT named after the method it comes from (Argon, re-review):
        assigning ``self._folio_slots`` overwrote the method with a frozenset, so the
        SECOND document raised ``'frozenset' object is not callable``, the except below
        swallowed it, both sets reset to empty -- and every prior-OCR scan with a header
        or a folio after document one went undetected. ``UnifiedPipeline`` reuses one
        detector for the whole run, so that was every document but the first.

        Called from BOTH entry points for the same reason: the single-page route shares
        the detector, so leaving the previous document's furniture in place would judge
        this page against another document's running headers.
        """
        try:
            self._repeated_slots = self._repeated_text_slots(doc)
            self._doc_folio_slots = self._folio_slots(doc, self._repeated_slots)
        except Exception:
            logger.warning("#1156: repeated-slot scan failed", exc_info=True)
            self._repeated_slots = frozenset()
            self._doc_folio_slots = frozenset()

    @staticmethod
    def _declares_transparency_following_references(page) -> bool:
        """The same question as ``_page_declares_transparency``, following references.

        Measured (``scratch/1156a/extgstate_probe.py``, 598 pages of 150 corpus PDFs): the
        page-level reader below finds partial alpha on **0** pages, because standard
        generators write ``/ExtGState << /GS0 15 0 R >>`` and keep ``/ca 0.5`` inside
        object 15. Following those references finds it on 76. So that guard, added for
        Astra's round-2 finding, has never fired on any corpus page.

        It is NOT simply switched on, because the two consumers of opacity need OPPOSITE
        failure directions and this flag is page-level, not per-image:

        * the WITNESS test asks "did anything independent read these pixels?", and a wrong
          "yes" lets a table skip row verification -- the weakening found four times. Here
          more suspicion is pure gain, so the witness uses THIS reader.
        * the DETECTOR asks "is the page's text hidden under an opaque raster?", and a
          wrong "no" ships a prior-OCR layer as trusted native, which is the harm #1156
          exists to prevent. Measured: switching this reader on there loses 2 detections
          of 594 pages, and both are genuine JSTOR scans (100% render-mode-3 text under
          full-page rasters). So ``detect`` keeps the page-level reader and its measured
          80 detections.

        A per-IMAGE answer would need the graphics state at each placement, which means
        tracking ``gs`` through the content stream; that is a PDF interpreter, and
        reimplementing one in Python miscomputes geometry. Splitting by consumer is the
        honest bound instead: each side errs the way that adds checks.

        A PyMuPDF failure propagates here too, for the reason given on
        ``_page_declares_transparency``; the witness keeps its direction through
        ``page_has_opaque_page_covering_raster``'s own catch.
        """
        doc = page.parent
        resources = doc.xref_get_key(page.xref, "Resources")
        if resources[0] == "xref":
            ext = doc.xref_get_key(int(resources[1].split()[0]), "ExtGState")
        elif resources[0] == "dict":
            ext = ("dict", resources[1])
        else:
            return False
        if ext[0] == "null":
            return False
        text = ext[1]
        if ext[0] == "xref":
            text = doc.xref_object(int(ext[1].split()[0]), compressed=True)
        blobs = [text or ""]
        for xref in {int(m) for m in _INDIRECT_REF_RE.findall(blobs[0])}:
            blobs.append(doc.xref_object(xref, compressed=True) or "")
        for blob in blobs:
            if _any_alpha_below_one(blob):
                return True
            # A soft mask makes the state transparent without naming an alpha.
            if "/SMask" in blob and "/SMask /None" not in blob:
                return True
        return False

    @staticmethod
    def _page_declares_transparency(page) -> bool:
        """True when the page's resources declare any graphics state with alpha < 1.

        #1156 round 2 (Astra P1): an image drawn under such a state can be invisible
        however opaque its own pixels are, and ``get_image_info`` says nothing about it.
        The whole page is then treated as UNKNOWN opacity rather than opaque: a page
        that declares no partial alpha anywhere is the positive case.

        A PyMuPDF failure PROPAGATES (round 2, r-uben blocker 5): the document reads below
        sit outside any try, and only the parsing of an already-fetched string is guarded,
        in ``_any_alpha_below_one``. The two cannot be told apart by exception type --
        ``xref_get_key`` raises ``ValueError("bad xref")`` and so does ``float()`` on a
        non-numeric alpha -- so they are separated by WHERE instead. This reader also does
        NOT follow indirect references; ``_declares_transparency_following_references``
        is the one that does, and the split is by consumer, not by accident.
        """
        doc = page.parent
        resources = doc.xref_get_key(page.xref, "Resources")
        if resources[0] == "xref":
            res_xref = int(resources[1].split()[0])
            ext = doc.xref_get_key(res_xref, "ExtGState")
        elif resources[0] == "dict":
            ext = ("dict", resources[1])
        else:
            return False
        if ext[0] == "null":
            return False
        text = ext[1]
        if ext[0] == "xref":
            text = doc.xref_object(int(ext[1].split()[0]), compressed=True)
        return _any_alpha_below_one(text)

    @staticmethod
    def _image_is_opaque(doc, info: dict, page_declares_transparency: bool) -> bool:
        """Positive evidence that this image paints over what is beneath it.

        Round 2 (Astra P1): the previous test read MISSING metadata as opaque, so an
        image with alpha 0 -- which leaves the rendered pixels byte-identical -- still
        counted as covering the text under it. Every clause here must be answered
        affirmatively; anything unknown means NOT opaque.

        A PyMuPDF failure RAISES rather than answering (round 1, r-uben blocker 3). It used
        to answer the "cautious" value, and that word hid an asymmetry: the two consumers of
        opacity need opposite failure directions, exactly as the two transparency readers do.
        Swallowing made every image read not-opaque, so ``_has_prior_ocr_layer`` RETURNED
        False instead of raising, its caller's ``except`` never ran, and
        ``prior_ocr_layer_scan_failed`` was unreachable from a PyMuPDF failure. Measured at
        ``process()`` on the painted-under fixture: the document went from ERROR to clean
        SUCCESS, the page from WARNING to SUCCESS, the mark vanished, and the layer's
        numbers shipped unflagged. Raising makes the detector answer "unknown", which is
        suspicion; the witness keeps its own direction because
        ``page_has_opaque_page_covering_raster`` catches and returns False. Measured cost:
        these reads raised on 0 of 318 probe-set pages.
        """
        if page_declares_transparency:
            return False
        if "has-mask" not in info or info["has-mask"]:
            return False
        xref = info.get("xref")
        if not xref:
            return False
        # Raises on a PyMuPDF failure; see the note in the docstring.
        if doc.xref_get_key(xref, "SMask")[0] != "null":
            return False
        if doc.xref_get_key(xref, "ImageMask")[0] != "null":
            return False
        return True

    def _has_prior_ocr_layer(
        self,
        page: fitz.Page,
        repeated_slots: frozenset,
        folio_slots: frozenset = frozenset(),
        *,
        strict_transparency: bool = False,
    ) -> bool:
        """#1156: the page's text is an earlier OCR run, by positive evidence only.

        Read from ``get_bboxlog`` -- the page's drawing operations in order -- and NOT
        from ``get_texttrace``, which aborts the process on some documents (610 pages of
        one Fed pass, uncatchable by ``except``). All three must hold:

        1. opaque rasters cover ``RASTER_DOMINANCE_RATIO`` of the page by UNION, so a scan
           stored as strips counts (Kim-Verrecchia p1-36: 29 tiles, largest 3.5%);
        2. the page carries text the reader cannot see: render mode 3 (``ignore-text``),
           or text drawn BEFORE a later opaque image that contains it -- the shape #961
           cannot see, and the one every CHECKED page in the Fed pilot had;
        3. it keeps no visible text of its own: every visible word sits at a repeated
           slot. A page that still prints its own words is a born-digital page with an
           overlay, not a scan (Gentzkow p30: 0.87 raster, 265 words of its own).

        A document of one page repeats nothing, so it yields no evidence and returns
        False: absence of evidence is not suspicion. Raises on a PyMuPDF failure; the
        caller fails closed.
        """
        rect = page.rect
        page_area = abs(rect.get_area())
        if page_area <= 0:
            return False
        infos = page.get_image_info(xrefs=True)
        # ``strict_transparency`` follows indirect graphics states; see
        # ``_declares_transparency_following_references`` for why only the witness does.
        declares_alpha = (
            self._declares_transparency_following_references(page)
            if strict_transparency
            else self._page_declares_transparency(page)
        )
        images: list[tuple[int, fitz.Rect, bool]] = []
        texts: list[tuple[int, fitz.Rect, bool]] = []
        for seq, (kind, bbox) in enumerate(page.get_bboxlog()):
            box = fitz.Rect(bbox) & rect
            if box.is_empty:
                continue
            if "image" in kind:
                info = _image_info_for_box(infos, fitz.Rect(bbox), rect)
                opaque = self._image_is_opaque(page.parent, info, declares_alpha)
                images.append((seq, box, opaque))
            elif kind in ("fill-text", "stroke-text", "ignore-text"):
                texts.append((seq, box, kind == "ignore-text"))
        opaque_boxes = [box for _seq, box, opaque in images if opaque]
        if _union_area(opaque_boxes, rect) / page_area < self.RASTER_DOMINANCE_RATIO:
            return False

        hidden: list[fitz.Rect] = []
        visible: list[fitz.Rect] = []
        for seq, box, invisible in texts:
            # Against the UNION of the later opaque images, not one of them: a scan
            # stored as strips paints a line that straddles two tiles, and asking any
            # SINGLE tile to contain it leaves such lines looking visible (4 of 12 on a
            # 29-strip page). ``math.isclose`` is float tolerance on an area equality,
            # not a threshold on the evidence.
            later = [
                (img + (-_SEAM_PT, -_SEAM_PT, _SEAM_PT, _SEAM_PT)) & box
                for s, img, opaque in images
                if s > seq and opaque
            ]
            box_area = abs(box.get_area())
            painted_over = box_area > 0 and math.isclose(
                _union_area([r for r in later if not r.is_empty], box),
                box_area,
                rel_tol=1e-6,
            )
            (hidden if invisible or painted_over else visible).append(box)
        if not hidden:
            return False
        if not visible:
            return True
        for word in page.get_text("words"):
            word_box = fitz.Rect(word[:4])
            if not any(not (word_box & box).is_empty for box in visible):
                continue
            key = (str(word[4]).casefold(), round(word[0], 1), round(word[1], 1))
            if (
                key not in repeated_slots
                and (round(word[0], 1), round(word[1], 1)) not in folio_slots
            ):
                return False  # the page prints a word of its own: not a bare scan
        return True

    @staticmethod
    def _raster_coverage(page: fitz.Page) -> float:
        """Fraction of page area covered by embedded raster images (0.0 – 1.0).

        Uses ``page.get_image_info()`` which returns per-image bounding boxes in
        PDF user-space coordinates (same coordinate system as ``page.rect``).

        Area is computed as the SUM of individual image bbox areas, clamped to
        the page area, rather than a union bounding box.  Union would overcount
        for non-overlapping images (e.g. two small charts placed side-by-side
        would give a bounding box that covers the gap between them).  Summing
        individual areas slightly overcounts for overlapping images (rare in
        practice), but never exceeds 1.0 after clamping — still safe for a
        dominance threshold comparison.

        Returns 0.0 on any exception so that a buggy or unavailable API never
        wrongly gates an otherwise clean classification.
        """
        try:
            page_area = page.rect.get_area()
            if page_area <= 0:
                return 0.0
            image_area_sum = sum(
                fitz.Rect(info["bbox"]).get_area()
                for info in page.get_image_info()
                if info.get("bbox")
            )
            return min(image_area_sum / page_area, 1.0)
        except Exception:
            return 0.0
