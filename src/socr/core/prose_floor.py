"""Fail-closed floor text builders: native prose around withheld tables and charts.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import OrderedDict
from dataclasses import replace

from socr.core.marks import is_canonical_mark
from socr.core.page_predicates import (
    _NATIVE_TEXT_LANES,
    BORN_DIGITAL_KEEP_SENTENCES_FLAG,
    BORN_DIGITAL_NATIVE_TEXT_FLAG,
    BORN_DIGITAL_PROSE_RECOVERED_FLAG,
    SCANNED_NATIVE_TEXT_FLAG,
    SCANNED_PROSE_RECOVERED_FLAG,
    _is_prose_recovery_body,
    prior_ocr_layer_found,
    retained_prior_ocr_layer,
)
from socr.core.result import FailureMode, PageOutput
from socr.core.structure_selection import _union_bbox
from socr.core.verdict import PRIOR_OCR_MODEL_REASON, PRIOR_OCR_NATIVE_REASON

# One logger for the whole split: records keep the name they had before W3-02.
logger = logging.getLogger("socr.core.manifest")


_TABLE_EMISSION_FAILED_RE = re.compile(
    r"^\[page (?P<page>\d+) failed: invalid table emission — (?P<defect>[^\]]+)\]$"
)


def page_failed_marker(page_num: int) -> str:
    """Explicit in-document marker for a page that produced nothing.

    Shipped instead of silent emptiness: a reader diffing the output against
    the source must not need to count page headers to notice a missing page
    (the Kuttner-Table-2 failure mode).

    The D3 fail-closed floor (TR-3) ships a VARIANT marker:
    ``[page N failed: unverifiable table — see image]\\n\\n![...](...)``.
    That marker is also recognised by ``is_page_failed_marker``.
    """
    return f"[page {page_num} failed: no usable OCR output]"


def table_floor_digest_of(text: str | None) -> str:
    """#1266 round 3: sha256 of the exact text a floor writer certifies with ``table_floor_body``."""
    import hashlib

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _without_floor_credential(output):
    """#1266 round 4: drop the floor credential AND the recovery facts it vouched for.

    A body the credential no longer certifies is not this lane's recovery either, so
    ``scanned_prose_recovered`` and its note go with it (a stale flag would let a later
    words-less replay trust the altered bytes)."""
    notes = [n for n in (output.audit_notes or []) if n != SCANNED_PROSE_RECOVERED_NOTE]
    return replace(
        output,
        table_floor_body=False,
        table_floor_digest="",
        scanned_prose_recovered=False,
        audit_notes=notes,
    )


def table_floor_credential_holds(output) -> bool:
    """#1266 round 3: the floor credential holds only on the bytes it certified."""
    return bool(getattr(output, "table_floor_body", False)) and getattr(
        output, "table_floor_digest", ""
    ) == table_floor_digest_of(getattr(output, "text", "") or "")


def floor_page_image_ref(p) -> str:
    """#1156: the page image a #1156 ending ships, whichever lane rendered it.

    Round 3 (Argon 2.1, r-uben should-fix 1) found the two halves of this disagreeing in
    BOTH directions, because each site had its own list of refs:

    * ``STRUCTURE_CLASS_GRID_FLAGGED`` read ``prior_ocr_page_png_ref`` and
      ``d3_floor_png_ref`` but not ``invisible_scan_png_ref`` -- and on a page carrying
      BOTH detection flags (661 of the corpus pages that carry either) the orchestrator
      populates the invisible ref and skips the prior-OCR one, so the disputed grid
      shipped with no image at all;
    * the floor's "see image" wording counted ``d3_floor_png_ref``, which the floor does
      not ship, so the marker pointed at an image that was not there.

    One function for the body AND the wording, so they cannot disagree again. Order is
    specificity: this issue's own render first, then #1027's, then the scanned-figure
    lane's (which the figure guard appends itself -- naming it here keeps the WORDING
    right and the guard's ``ref in text`` check stops a second copy).

    ``d3_floor_png_ref`` is deliberately NOT in the list (round 4, r-uben): it is the D3
    floor's own image, rendered for a different ending, and this floor does not ship it.
    Counting it was exactly the mismatch being fixed -- the marker said "see image" for a
    picture the body never carried -- and the cure is to stop counting it, not to start
    shipping another ending's image.
    """
    for name in (
        "prior_ocr_page_png_ref",
        "invisible_scan_png_ref",
        "scanned_figure_png_ref",
    ):
        ref = getattr(p, name, "") or ""
        if ref:
            return ref
    return ""


#: The tail of the verdict mark every page carrying an earlier OCR layer ships with
#: (``verdict._prior_ocr_layer_clause``): ``> [page N unchecked: prior_ocr_layer=UNKNOWN;
#: scope=page; reason=earlier OCR, not re-read]``.
PRIOR_OCR_MARK_REASON = f"reason={PRIOR_OCR_NATIVE_REASON}"


#: #1262: the same mark when a model reading of the scan shipped. Both say "a scan with an
#: earlier OCR layer"; the figure-extraction skip below must recognise either.
PRIOR_OCR_MODEL_MARK_REASON = f"reason={PRIOR_OCR_MODEL_REASON}"


def page_ships_its_own_page_image(p, shipped_body: str) -> bool:
    """Whether figure extraction must skip this page: it already ships an image of itself.

    #1030's scanned-figure image always ships (its guard appends it). A floor image ships
    only when the page's body carries it: the ref is rendered before selection, so a page
    that ends up shipping a model reading carries the ref too, and skipping on the ref
    alone dropped that page's figures (Argon, Part B diff review).
    """
    if getattr(p, "scanned_figure_png_ref", ""):
        return True
    ref = floor_page_image_ref(p)
    if ref and ref in (shipped_body or ""):
        return True
    # #1156 Part B round 3 (Argon P1-4): a masked layer whose page image failed to render
    # ships no image, and the extractor would then take the page's raster as a "figure"
    # and caption it -- text added after the mask, which may carry the numbers the mask
    # withheld. The page is a scan; it has no figure of its own to extract.
    # Keyed on the ending's own mark, not on a by-product of the mask: a masked layer with
    # no number carries no withheld token (Fable, round 3 P2-2). A scan has no figure of
    # its own to extract whichever way it ended.
    from socr.tables.prior_ocr_mask import NUMBER_WITHHELD, NUMBER_WITHHELD_NO_IMAGE

    body = shipped_body or ""
    return prior_ocr_layer_found(p) and (
        PRIOR_OCR_MARK_REASON in body
        or PRIOR_OCR_MODEL_MARK_REASON in body
        or NUMBER_WITHHELD in body
        or NUMBER_WITHHELD_NO_IMAGE in body
    )


#: Audit-event kinds that say the run saw a table on the page. Matched by PREFIX, so a
#: new table event keeps a page on its floor by default: a missed kind costs the page its
#: prose, never ships a table as loose text.
_TABLE_EVENT_PREFIXES = ("table_", "source_evidence_table_", "possible_table_")


def page_saw_an_unplaced_table(state, page_num: int) -> bool:
    """#1156 Part B: did the run see a table on this page, by any signal it has?

    Answered ONCE per page and remembered on it (Argon, diff review): ``_phase_assemble``
    appends events of its own between the first finalisation and the last, some of them
    table events derived from the shipped body, and a second answer would flip the page to
    its floor while the saved masked body overrode the floor's text -- a record that
    contradicts its own bytes. Persisted in the sidecar, so a re-finalisation reads the
    live run's answer.

    Round 2 (Argon P0-2, reproduced): events alone missed a rejected reading that held an
    HTML table, so the question is asked of every signal the run has, and the masked
    ending requires all of them to say "no table" -- positive evidence, not a list of
    event kinds that grows each round:

    * any audit event of the page whose kind names a table (the prefixes below);
    * any table flag of the page's own assessment;
    * any model reading of the page that holds a table, markdown or HTML.

    The layer's own shape is the masker's question (``prior_ocr_mask.masked_layer_text``
    refuses a layer with a stacked column), because the re-finalisation of a finished run
    can ask it too.
    """
    p = state.pages.get(page_num)
    seen = getattr(p, "prior_ocr_table_seen", None) if p is not None else None
    if seen is None:
        # ``--retry-failed-pages`` moves a first attempt's events out of the run's stream
        # and keeps them in ``page_retry``; a table that attempt saw is still a table
        # (Fable P2-7).
        first_attempt = (getattr(p, "page_retry", None) or {}).get("first_attempt") or {}
        seen = (
            any(
                getattr(ev, "page_num", None) == page_num
                and str(getattr(ev, "kind", "") or "").startswith(_TABLE_EVENT_PREFIXES)
                for ev in getattr(state, "events", None) or ()
            )
            or any(
                str(ev.get("kind", "") or "").startswith(_TABLE_EVENT_PREFIXES)
                for ev in first_attempt.get("audit_events") or ()
                if isinstance(ev, dict)
            )
            # The first attempt's readings are not kept, only whether one held a table
            # (Argon, round 2 re-review).
            or first_attempt.get("reading_held_a_table") is True
            # A first attempt refused as an invalid table emission emitted a table, and
            # says so only in its failure mode (Argon, round 3 P1-1).
            or first_attempt.get("failure_mode") == FailureMode.TABLE_EMISSION_INVALID.value
            # A page rebuilt from its sidecar has no readings either; the sidecar's attempt
            # record says whether each held one (round 3, Fable P1-2).
            or any(
                isinstance(row, dict) and row.get("held_a_table") is True
                for row in (getattr(p, "attempts_summary_restored", None) or ())
                if p is not None
            )
            or (p is not None and _page_flags_a_table(p))
            or (p is not None and any(reading_holds_a_table(a) for a in p.attempts))
        )
        if p is not None:
            p.prior_ocr_table_seen = seen
    return seen


def _page_flags_a_table(p) -> bool:
    """Any table finding of the page's own assessment."""
    return bool(
        getattr(p, "has_tables", False)
        or getattr(p, "possible_table_structure_not_reconstructed", False)
        or getattr(p, "table_not_reconstructed", False)
        or (getattr(p, "detected_table_count", 0) or 0) > 0
        # A table ladder ran on the page, so something on it was read as a table.
        or getattr(p, "table_ladder_disposition", None) is not None
    )


def reading_holds_a_table(attempt) -> bool:
    """Whether a model reading of the page holds a table block, markdown or HTML."""
    text = getattr(attempt, "text", "") or ""
    if not text or str(getattr(attempt, "engine", "") or "").startswith(_NATIVE_TEXT_LANES):
        return False
    from socr.tables.reconcile import find_table_blocks
    from socr.tables.source_evidence import html_table_for_check

    converted, html_unparsed = html_table_for_check(text)
    return html_unparsed or bool(find_table_blocks(converted))


def prior_ocr_masked_body(p) -> tuple[str, int]:
    """#1156 Part B: the body the masked ending ships, and how many numbers it withheld.

    A pure function of the retained layer, the independently confirmed positions (none
    until #1208) and the page image reference -- never of finalised text -- so every
    finalisation of the page computes the same bytes. ``("", 0)`` when no word of the
    layer survives; the caller then ships its fail-closed marker.
    """
    from socr.tables.prior_ocr_mask import (
        NUMBER_WITHHELD,
        NUMBER_WITHHELD_NO_IMAGE,
        independently_confirmed_positions,
        masked_layer_text,
    )

    layer = retained_prior_ocr_layer(p)
    png = floor_page_image_ref(p)
    confirmed = independently_confirmed_positions(getattr(p, "reading_agreement", None), layer)
    text, withheld, _shreds = masked_layer_text(
        layer, confirmed, token=NUMBER_WITHHELD if png else NUMBER_WITHHELD_NO_IMAGE
    )
    if not text:
        return "", 0
    return (f"{text}\n\n{png}" if png else text), withheld


#: How many documents' projection tables to keep parsed at once. A witness is
#: a few dozen numbers, and a document is finished long before the next few are
#: started, so a small cache serves every chart page of one document from one
#: scan. Sized, not tuned: the reviewer measured the uncached scan at 0.51s per
#: 100 dense pages, paid again on every chart-floor page and every re-finalize.
_WITNESS_CACHE_DOCUMENTS = 8


_WITNESS_CACHE: "OrderedDict[tuple, object]" = OrderedDict()


def _witness_lookup_failed():
    """What a panel says when the witness could not be looked up at all."""
    from socr.figures.chart_witness import WITHHELD_NO_TABLE, PanelDecision

    return PanelDecision(False, WITHHELD_NO_TABLE)


def _document_witness(pdf_path, page_num: int):
    """This document's projection table, parsed once and reused.

    Keyed on the path together with the file's size and modification time, so
    a document rewritten under the same name is not served a stale witness.
    """
    from socr.core.pdf import open_pdf
    from socr.figures.chart_witness import witness_for_document

    try:
        stat = os.stat(pdf_path)
        key = (str(pdf_path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        key = (str(pdf_path), None, None)
    if key in _WITNESS_CACHE:
        _WITNESS_CACHE.move_to_end(key)
        return _WITNESS_CACHE[key]
    with open_pdf(pdf_path) as doc:
        witness = witness_for_document(doc, skip_page=page_num)
    _WITNESS_CACHE[key] = witness
    while len(_WITNESS_CACHE) > _WITNESS_CACHE_DOCUMENTS:
        _WITNESS_CACHE.popitem(last=False)
    return witness


# #1269: outcome names for ``PageState.chart_floor_probe`` / ``chart_floor_abstention``.
CHART_FLOOR_NO_BBOXES = "no_chart_bboxes"


CHART_FLOOR_PROBE_FAILED = "probe_failed"


CHART_FLOOR_PROBE_UNAVAILABLE = "probe_unavailable"


CHART_FLOOR_NO_PANELS = "no_panels"


CHART_FLOOR_PANELS_READ = "panels_read"


CHART_FLOOR_EMPTY_BODY = "empty_body"


CHART_FLOOR_PROBE_NOT_RUN = "probe_not_run"


CHART_FLOOR_PAGE_ROTATED = "page_rotated"


def _record_chart_floor_probe(p, record: dict) -> None:
    """#1269: remember what the last chart-floor probe found on this page.

    Transient (never persisted) and overwritten at every probe exit. It is not a
    claim that the floor decided the page: the probe also runs for pages that take
    another branch, so only ``structure_class_floor_text`` promotes it to the
    persisted ``chart_floor_abstention``.
    """
    try:
        p.chart_floor_probe = record
    except Exception:  # pragma: no cover - a read-only stand-in in tests
        logger.debug("#1269: could not record the chart-floor probe", exc_info=True)


def _record_chart_floor_abstention(p, *, empty_body: bool = False) -> None:
    """#1269: the chart floor declined a box-less, table-free page.

    Copies the probe record (``probe_not_run`` when no probe ran in a non-overridden
    selection). ``empty_body`` marks a builder that ran but returned nothing, keeping
    the probe's region and panel counts. A /Rotate page is recorded as
    ``page_rotated``: it is declined for rotation whatever the probe found, and the
    probe's own outcome is kept beside it as ``probe_outcome``.
    """
    try:
        probe = getattr(p, "chart_floor_probe", None)
        if int(getattr(p, "page_rotation", 0) or 0) % 360 != 0:
            record = {"outcome": CHART_FLOOR_PAGE_ROTATED}
            if isinstance(probe, dict):
                record.update({k: v for k, v in probe.items() if k != "outcome"})
                if "outcome" in probe:
                    record["probe_outcome"] = probe["outcome"]
        elif empty_body:
            record = {"outcome": CHART_FLOOR_EMPTY_BODY}
            for key in ("regions", "panels"):
                if isinstance(probe, dict) and key in probe:
                    record[key] = probe[key]
        elif isinstance(probe, dict):
            record = dict(probe)
        else:
            record = {"outcome": CHART_FLOOR_PROBE_NOT_RUN}
        p.chart_floor_abstention = record
    except Exception:  # pragma: no cover - a read-only stand-in in tests
        logger.debug("#1269: could not record the chart-floor abstention", exc_info=True)


def no_table_detection(p) -> bool:
    """#1266 round 3: the detector found NO table at all -- ``detected_table_count == 0`` and no
    box. Distinct from ``not detector_boxes_complete``: a count above the box list is the
    detector's fail-closed state for unusable boxes (``born_digital``), not an absence."""
    count = getattr(p, "detected_table_count", 0)
    return (
        type(count) is int and count == 0 and not (getattr(p, "detected_table_bboxes", None) or [])
    )


def boxless_failed_table_text(p, page_num: int) -> str:
    """#1266 merge gate (rounds 2-3, orchestrator's middle path): the body for a page whose
    native table FAILED, with no model reading and no complete detector box.

    Such a page used to ship ``_native_text_with_appends`` -- the failed native grid -- at
    WARNING. It is NOT whole-paged blindly (the ``has_tables`` heuristic stamps prose pages
    too, gh881). In order:

    0. A PARTIAL box set (count above the box list) is the detector's fail-closed state, so
       the whole-page marker plus image, exactly as ``_refused`` does.
    1. No words: the page's own credentialed recovery replays, else the whole page.
    2. The KEEP-SENTENCES bands body (any-digit on a scan) behind the reading-order gate. A
       real box-less grid ships its rows with words outnumbering numerals and withholds its
       numeric rows (the accepted KEEP-SENTENCES class); no structure clause at this step (the
       lanes predicate fires on gh881's misflagged page too).
    3. THE ORDER-GATE FALLBACK (born-digital only): when the bands cannot follow the page's
       reading order (two columns welded by y-banding): TABLE STRUCTURE among the page's words
       (``_structure_outside_boxes`` with every word outside: numeric column lanes or a
       categorical row) -> the whole page plus image; otherwise the page's ``native_text``
       ships IN ITS OWN LINE ORDER with the same KEEP-SENTENCES rule per line
       (``_native_text_line_body``). Orchestrator decision, round 3: the structure clause sits
       here only, so a page whose bands body passes the order gate (gh881) is unchanged.
    """
    d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
    png_ref = getattr(p, "d3_floor_png_ref", "") or ""
    whole_page = f"{d3_marker}\n\n{png_ref}" if png_ref else d3_marker
    if not no_table_detection(p):
        return whole_page
    boxless_words = getattr(p, "boxless_table_words", None) or []
    if not boxless_words:
        bo = getattr(p, "best_output", None)
        if bo is not None and _restored_floor_body_holds(p, page_num):
            return bo.text or whole_page
        return whole_page
    born_digital = bool(getattr(p, "is_born_digital", False))
    native_text = getattr(p, "native_text", "") or ""
    body = native_prose_floor_text(
        p,
        page_num,
        marker_line=d3_marker,
        png_ref=png_ref,
        keep_sentences=born_digital,
        words=boxless_words,
    )
    if body and _prose_follows_native_order(body, native_text):
        return body
    if born_digital:
        # The order-gate fallback ships ``native_text`` line by line, so it first asks
        # whether the page's words print TABLE STRUCTURE (the box-backed gate's own
        # predicate, every word outside): a grid whose bands weld or sit beside prose is
        # withheld whole rather than shipped in the layer's own order.
        if _structure_outside_boxes(p, words=boxless_words):
            return whole_page
        fallback = _native_text_line_body(p, page_num, marker_line=d3_marker, png_ref=png_ref)
        if fallback:
            return fallback
    return whole_page


def _native_text_line_body(p, page_num: int, *, marker_line: str, png_ref: str) -> str | None:
    """#1266 round 3, the box-less route's ORDER-GATE FALLBACK: ``native_text`` in its own line
    order, KEEP-SENTENCES per line.

    Used only when the bands body fails the reading-order gate on a born-digital page (a
    two-column page drawn column-major: y-banding welds the columns, while
    ``native_text`` already reads column by column). Each line is judged like a band
    (``band_is_mostly_numerals`` on its tokens); a numeral-dense line or a GFM table-syntax
    line is withheld, a run of withheld lines becomes ONE marker (plus page-image link), every
    other line ships escaped. Same banner and trust check as ``native_prose_floor_text``.
    Returns None when nothing would ship or the shipped text is not a trusted text layer.
    """
    from socr.core.born_digital import text_layer_trusted
    from socr.tables.reconcile import table_syntax_line_indices
    from socr.tables.row_corroboration import band_is_mostly_numerals

    lines = [ln.rstrip() for ln in (getattr(p, "native_text", "") or "").splitlines()]
    if not any(ln.strip() for ln in lines):
        return None
    table_syntax = table_syntax_line_indices(lines)
    shipped: list[str] = []
    blocks: list[str] = [prose_recovered_flag(page_num, born_digital=True, keep_sentences=True)]
    if png_ref:
        blocks.append(png_ref)
    page_image = page_image_link(png_ref)
    marker_block = f"{marker_line}\n\n{page_image}" if page_image else marker_line
    paragraph: list[str] = []
    in_withheld_run = False

    def _flush() -> None:
        if paragraph:
            blocks.append("\n".join(_escaped_native_line(line) for line in paragraph))
            paragraph.clear()

    for idx, line in enumerate(lines):
        if not line.strip():
            _flush()
            continue
        pseudo_band = [(0.0, 0.0, 0.0, 0.0, tok) for tok in line.split()]
        if idx in table_syntax or band_is_mostly_numerals(pseudo_band):
            if not in_withheld_run:
                _flush()
                blocks.append(marker_block)
                in_withheld_run = True
            continue
        in_withheld_run = False
        paragraph.append(line)
        shipped.append(line)
    _flush()
    if not shipped or not text_layer_trusted("\n".join(shipped)):
        return None
    return "\n\n".join(blocks)


#: #1261 review: the mark a withheld run of layer lines gets when no detected box is in it
#: (a page number, a subscript, an axis tick, a legend). The table marker is not true of such a
#: line, and printing it six times a page cut sentences with a false "unverifiable table".
_LINE_WITHHELD_MARK = "[line withheld]"


_LINES_WITHHELD_MARK = "[{n} lines withheld]"


#: #1374 (owner ruling): the notice a LINE-ORDER body carries under its banner. The bands body
#: of ``native_prose_floor_text`` could not be shown to follow the page's reading order, so the
#: words ship in the order the PDF text layer stores them. It starts ``[page N`` like the banner,
#: so ``_RECOVERED_FURNITURE_RE`` treats it as furniture (never part of the order check) and a
#: restore recognises the body by its banner above it. Socr writes it; no model attempt can.
LINE_ORDER_NOTICE = (
    "[page {page_num}: the band reading order of this page could not be confirmed, so the words "
    "below follow the order the PDF text layer stores them; the table region is still withheld]"
)


#: Audit note recorded on the rebuilt output, so the line-order body is visible in the page
#: sidecar and not only in the bytes (#1374).
FLOOR_LINE_ORDER_NOTE = (
    "floor_line_order_body: the band reading order of this page could not be confirmed, so the "
    "recovered words ship in the order the PDF text layer stores them (table regions withheld)"
)


def has_line_order_notice(text: str, page_num: int) -> bool:
    """Whether *text* carries this page's line-order notice line (#1374)."""
    notice = LINE_ORDER_NOTICE.format(page_num=page_num)
    return any(line.strip() == notice for line in (text or "").splitlines())


def _native_order_boxes(p) -> list[tuple[float, float, float, float]] | None:
    """The page's detected boxes as float rectangles, or ``None`` when one cannot be read.

    ``None`` is the abstention: a box whose geometry cannot be read cannot be used to exclude
    the lines that continue it, so the caller ships no prose.
    """
    import math

    boxes = []
    for box in getattr(p, "detected_table_bboxes", None) or []:
        try:
            x0, y0, x1, y1 = (float(v) for v in tuple(box)[:4])
        except (TypeError, ValueError):
            return None
        if len(tuple(box)) < 4 or not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            return None
        if not (x0 <= x1 and y0 <= y1):
            return None
        boxes.append((x0, y0, x1, y1))
    return boxes


def _table_continuation_lines(words, lines, index, boxes) -> set[int] | None:
    """#1374: the layer lines that continue a detected table past its box.

    The walk continues while the next band lies within the table's ROW PITCH **or** carries a
    printed digit; that is a superset of both rules the reviews compared (the digit walk of the
    first revision, the pitch walk of the second), so it cannot release a row either closed.
    For each box, the bands with a word centred inside it give the pitch: the LARGEST gap
    between consecutive such bands' y-centres (its widest printed row spacing). From the box's
    last band and from its first, go outward band by band: a band that has a line overlapping
    the box's x-span is withheld (only those lines) while its y-centre lies within one pitch of
    the previous WITHHELD band's, or while it carries a digit in those lines; the walk stops at
    the first such band that is both further than a pitch and digit-free. A band with no line in
    the x-span (another column's sentence) is skipped: it neither stops the walk nor counts as
    the previous band. Label-only rows, word cells, ``n.a.`` cells, memo rows and the word that
    sits between two boxes are withheld by the pitch; a digit-bearing row after a gap larger than
    one pitch is withheld by the digit clause. Footnotes set tight under a table, and digit-bearing
    text under it, are withheld too (the safe side).

    ``None`` means "abstain" (the caller ships the whole-page marker): a box with fewer than two
    bands centred inside it has no pitch to derive, and none is invented.

    What can still ship (#1374; the history is in
    ``docs/log/2026-11-14_1261-table-only-withhold.md``, where a pitch rule was never tried in
    rounds 1-5, and in ``_row_shape_reconciliation``'s docstring, which records that a pitch
    threshold cannot tell a table's own internal section gap from its end): a digit-FREE band
    further than one pitch from the last withheld band ends the walk, and every row after it
    ships, digit-bearing or not (a continuation after a gap and a digit-free separator; the
    first such row after the stop is the first that can ship); and an unboxed table far from every
    box. Both ship under the page's banner, notice and table marker, exactly as they do on a
    page the bands body recovers.
    """
    from socr.tables.row_corroboration import bears_printed_numeral, cluster_band_words

    bands = cluster_band_words(words)
    band_members = [{index[(w[5], w[6])] for w in band} for band in bands]
    centres = [sum((w[1] + w[3]) / 2.0 for w in band) / len(band) for band in bands]
    out: set[int] = set()
    for box in boxes:
        inside = [k for k, band in enumerate(bands) if _band_centre_in(band, box)]
        ys = sorted(centres[k] for k in inside)
        if len(ys) < 2:
            return None
        pitch = _row_pitch(ys)

        def _span_lines(k: int, box=box) -> list[int]:
            return [
                i
                for i in sorted(band_members[k])
                if any(w[0] <= box[2] and w[2] >= box[0] for w in lines[i])
            ]

        for ks in (range(max(inside) + 1, len(bands)), range(min(inside) - 1, -1, -1)):
            last = centres[max(inside)] if ks.step > 0 else centres[min(inside)]
            for k in ks:
                span = _span_lines(k)
                if not span:
                    continue
                gap = abs(centres[k] - last)
                further = gap > pitch and not math.isclose(gap, pitch, rel_tol=_PITCH_FLOAT_REL_TOL)
                if further and not any(
                    bears_printed_numeral(str(w[4])) for i in span for w in lines[i]
                ):
                    break
                out.update(span)
                last = centres[k]
    return out


#: Float32 coordinate noise in a PDF's word boxes (~1e-5 of a row pitch): a row printed at exactly
#: the table's widest row spacing is not "further" because its centre differs in the last bit.
#: A numerical tolerance, not a design threshold.
_PITCH_FLOAT_REL_TOL = 1e-3


def _row_pitch(ys: list[float]) -> float:
    """The widest gap between consecutive band centres (a table's own widest row spacing)."""
    return max(b - a for a, b in zip(ys, ys[1:]))


def _band_centre_in(band, box) -> bool:
    for w in band:
        cx, cy = (w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            return True
    return False


def _native_order_prose_body(
    p, page_num: int, *, marker_line: str, png_ref: str, table_span: bool = True
) -> str | None:
    """#1261: the words the geometry floor would ship, in the text layer's OWN line order.

    ``native_prose_floor_text`` clusters words by baseline, so on a page whose columns are
    drawn column-major the bands weld two columns and the order gate refuses the page. The
    layer's own order (PyMuPDF block, line, word) keeps the columns apart. This takes the
    partition the floor already took (every box withheld, keep-sentences rule, categorical
    rows withheld: ``_page_prose_partition``) and changes the ORDER the surviving words are
    emitted in. It admits no word the bands body would not ship, and it withholds more:

    * A layer line is narrower than a baseline band, so the keep-sentences numerals rule is
      applied to each layer line, and then a numerals-withheld line withholds the lines beside
      it in its band (x order, both directions) until a line that is a sentence. A table row
      split into fragments by wide cell gaps cannot ship a fragment, and neither do the stub
      labels and legend entries of a table whose values were withheld.
    * TABLE SPAN. Within the horizontal span of ANY detected box (any word whose x-range
      overlaps a box's x-range, top of page to bottom), and in the band of any numerals-withheld
      line, NOTHING ships: every such line is withheld. Block shape and punctuation do not
      establish prose (a multi-line ruled cell is a block ending in a period). Only lines
      entirely outside every box's x-span ship, under the numerals, two-letter-word,
      keep-sentences and block-break rules. A box whose geometry cannot be read makes the body
      abstain (``None``).
    * A line with no word of two or more letters (shredded inline math: ``t``, ``y``, ``+``) is
      withheld.
    * A layer line that holds both shipped and withheld words is withheld whole, and a line that
      parses as markdown table syntax is withheld.

    A run of withheld lines gets the table marker (plus page-image link) when it holds a line in
    or continuing a detected box, otherwise a neutral line-withheld mark; the page carries the
    table marker at least once. A paragraph breaks where the layer block changes. Returns None
    when nothing ships or the shipped text is not a trusted layer.

    #1374: ``table_span=False`` is the LINE-ORDER body, tried only when this body (with the
    table span) and the bands body have both failed. The span rule withholds every line whose
    x-range overlaps a box, so a full-width table box withholds the whole page and the body
    abstains (measured on the 114 order-gate pages of the 156-document run: no line ships on
    any of them). Without the span rule a line ships when it is outside every box (no word
    overlapping a box at all: a clipped glyph is withheld, not shipped), its band is not
    numerals-withheld (``band_span``) and ``_table_continuation_lines`` does not reach it. That
    walk is by ROW PITCH, never by what a row says (a digit or sentence criterion is the #1261
    round 2-4 design the reviews took apart: label-only rows, ``n.a.`` cells and one-line memo
    rows all shipped). The numerals rule, the band rule, table syntax and the two-letter rule
    are unchanged, and the notice line follows the banner. A box with fewer than two bands
    centred inside it has no pitch: the body abstains.

    What can still ship on this body: a table continuation beyond a vertical gap larger than
    the table's own widest row spacing; an unboxed table far from every box; and, as on every
    body of this lane, a numeral-light row on a page with no box near it.
    """
    from socr.core.born_digital import text_layer_trusted
    from socr.tables.reconcile import table_syntax_line_indices
    from socr.tables.row_corroboration import (
        band_is_mostly_numerals,
        cluster_band_words,
    )

    words = getattr(p, "native_words", None) or []
    bands = _page_prose_partition(p, keep_sentences=True)
    if not words or not bands:
        return None
    boxes = _native_order_boxes(p)
    if boxes is None:
        return None
    shipped = {tuple(w[:8]) for is_prose, band in bands if is_prose for w in band}
    lines: list[list[tuple]] = []
    index: dict[tuple, int] = {}
    for w in words:
        key = (w[5], w[6])
        if key not in index:
            index[key] = len(lines)
            lines.append([])
        lines[index[key]].append(w)
    texts = [" ".join(str(w[4]) for w in line).strip() for line in lines]
    table_syntax = table_syntax_line_indices(texts)

    band_lines: list[set[int]] = [
        {index[(w[5], w[6])] for w in band} for band in cluster_band_words(words)
    ]

    def _centroid_in(w, box) -> bool:
        cx, cy = (w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0
        return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]

    numerals = [band_is_mostly_numerals(line) for line in lines]
    base_ok = [
        bool(texts[i])
        and i not in table_syntax
        and all(tuple(w[:8]) in shipped for w in line)
        and not numerals[i]
        and any(sum(c.isalpha() for c in str(w[4])) >= 2 for w in line)
        for i, line in enumerate(lines)
    ]

    def _overlaps_box(w, box) -> bool:
        return min(w[2], box[2]) > max(w[0], box[0]) and min(w[3], box[3]) > max(w[1], box[1])

    box_span: set[int] = set()
    for box in boxes:
        for i, line in enumerate(lines):
            if any(w[0] <= box[2] and w[2] >= box[0] for w in line):
                box_span.add(i)
    band_span: set[int] = set()
    for members in band_lines:
        if any(numerals[i] for i in members):
            band_span.update(members)
    if table_span:
        continuation = box_span | band_span
    else:
        # #1374: the leak guard of the line-order body. No line holding a word that overlaps a
        # detected box ships, whatever its band says: a word whose centre is outside the box
        # but whose glyph box crosses its edge is not "inside" for ``_band_meets_a_box`` and
        # would otherwise ship from a box the floor withholds.
        edge = {
            i
            for i, line in enumerate(lines)
            if any(_overlaps_box(w, b) for w in line for b in boxes)
        }
        walked = _table_continuation_lines(words, lines, index, boxes)
        if walked is None:
            return None
        continuation = band_span | edge | walked
    ships = [base_ok[i] and i not in continuation for i in range(len(lines))]
    if not any(ships) or not text_layer_trusted("\n".join(t for t, ok in zip(texts, ships) if ok)):
        return None
    box_related = [
        (i in continuation and i in box_span)
        or any(_centroid_in(w, box) for box in boxes for w in line)
        for i, line in enumerate(lines)
    ]

    blocks = [prose_recovered_flag(page_num, born_digital=True, keep_sentences=True)]
    if not table_span:
        blocks.append(LINE_ORDER_NOTICE.format(page_num=page_num))
    if png_ref:
        blocks.append(png_ref)
    page_image = page_image_link(png_ref)
    marker_block = f"{marker_line}\n\n{page_image}" if page_image else marker_line
    # (position in ``blocks``, lines in the run, whether the run holds a box line)
    runs: list[list] = []
    paragraph: list[str] = []
    paragraph_block = None
    in_run = False

    def _flush() -> None:
        if paragraph:
            blocks.append("\n".join(_escaped_native_line(line) for line in paragraph))
            paragraph.clear()

    for i, text in enumerate(texts):
        if ships[i]:
            in_run = False
            block = lines[i][0][5]
            if paragraph and block != paragraph_block:
                _flush()
            paragraph_block = block
            paragraph.append(text)
            continue
        _flush()
        if not text:
            continue
        if not in_run:
            runs.append([len(blocks), 0, False])
            blocks.append("")
            in_run = True
        runs[-1][1] += 1
        runs[-1][2] = runs[-1][2] or box_related[i]
    _flush()
    if runs and not any(box_bearing for _pos, _n, box_bearing in runs):
        runs[0][2] = True  # the page's table notice must appear somewhere
    for pos, n, box_bearing in runs:
        blocks[pos] = (
            marker_block
            if box_bearing
            else _LINE_WITHHELD_MARK
            if n == 1
            else _LINES_WITHHELD_MARK.format(n=n)
        )
    if not runs:
        blocks.append(marker_block)
    return "\n\n".join(blocks)


def prose_recovery_is_born_digital(text: str, page_num: int) -> bool:
    """Whether a recovered body's own banner is the born-digital form (page-kind wording)."""
    return _body_has_born_digital_banner(text, page_num)


def _body_has_born_digital_banner(text: str, page_num: int) -> bool:
    """Whether *text* carries the BORN-DIGITAL form of this lane's banner (#1266).

    Walks past this module's own canonical lines exactly like ``_is_prose_recovery_body``
    and then requires one of the two born-digital banners, so the replay in
    ``structure_class_floor_text`` cannot adopt a scan recovery's bytes.
    """
    body = text or ""
    while body:
        head, sep, rest = body.partition("\n")
        if not head.strip() or is_canonical_mark(head.strip(), page_num):
            body = rest if sep else ""
            continue
        break
    return any(
        body.startswith(flag.format(page_num=page_num))
        for flag in (
            BORN_DIGITAL_PROSE_RECOVERED_FLAG,
            BORN_DIGITAL_KEEP_SENTENCES_FLAG,
            BORN_DIGITAL_NATIVE_TEXT_FLAG,
        )
    )


def _table_bbox_sane(p) -> bool:
    """B1 / #591 bbox sanity checks the panel asked for.

    A detected-table bbox that is structurally not the table it claims to
    bound must fail the GH-520 guard closed, rather than licence a splice
    around the wrong box (#639: on ECB annex pages ``detected_table_bboxes``
    is the caption/units box, not the body).

    Too small: the bbox union's own native bands (clustered the same way
    row corroboration clusters them) contain no genuine numeric token at
    all -- the box left the table's numeric rows outside it.

    Too large: within the bbox union, bands carrying no numeric token
    (prose) outnumber the bands that do -- the box swallowed paragraph
    text beyond the table's own rows. A single spanning units/legend band
    is normal and does not trip this; a majority of prose bands does.

    Neither check is a licence on its own -- both run alongside the four
    coverage/reconstruction conditions below, and any one failing floors
    the whole page. With no bbox claimed at all there is nothing to check
    and this returns True, leaving the existing four conditions to decide
    (they already floor a page whose ``detected_table_count`` is 0).

    #652 P2a -- MISSING EVIDENCE IS NOT A PASS, AND RESUME MUST NOT RE-DECIDE.
    ``native_words`` is a live-run cache: ``_restore_terminal_page_state``
    restores ``detected_table_count`` and ``detected_table_bboxes`` from the
    sidecar but never the words, and ``_select_and_finalize_page`` re-runs
    selection over that restored state. So a resumed page reached this check
    with bboxes but no words, the old ``return True`` skipped both sanity
    checks, and the resumed run could stamp a different floor outcome than
    the run that wrote the bytes. Two changes close it, in this order:

    * the live run's verdict is PERSISTED (``PageState.table_bbox_sane``,
      written to and restored from the sidecar) and is authoritative when
      the words are gone -- resume replays the decision instead of retaking
      it, so live and resumed reach the same outcome;
    * with neither words nor a persisted verdict, this fails CLOSED. A bbox
      was claimed and nothing can check it; absence of evidence is not
      sanity.
    """
    words = getattr(p, "native_words", None) or []
    bboxes = getattr(p, "detected_table_bboxes", None) or []
    if not bboxes:
        return True
    if not words:
        persisted = getattr(p, "table_bbox_sane", None)
        if persisted is None:
            return False
        return bool(persisted)

    from socr.tables.row_corroboration import baseline_bands, words_in_region

    region = _union_bbox(list(bboxes))
    if region is None:
        return True

    bands = baseline_bands(words_in_region(words, region))
    if not bands:
        return False  # too small: no native band at all inside the claimed box
    numeric_bands = [b for b in bands if b.tokens]
    if not numeric_bands:
        return False  # too small: the box captured no numeric row
    prose_bands = [b for b in bands if not b.tokens]
    return len(prose_bands) <= len(numeric_bands)  # too large otherwise


def table_bbox_sanity_verdict(p) -> bool:
    """Public entry for :func:`_table_bbox_sane`, for the orchestrator.

    #652 P2a: the verdict has to be taken while ``native_words`` still exists
    -- once the page is flushed and later resumed those words are gone -- so
    the orchestrator evaluates it at extraction time and records it on the
    page. Crossing a package boundary for a private name is a layering
    violation (``test_package_layering``), so the boundary gets a name.
    """
    return _table_bbox_sane(p)


def _each_table_box_sane(p) -> bool:
    """Gate-only box sanity, PER BOX (#1266). ``_table_bbox_sane`` is unchanged.

    ``_table_bbox_sane`` judges the UNION of every box, which is right for the GH-520/D3
    guards that call it but wrong for the born-digital floor gate: the union swallows
    whatever is printed BETWEEN two boxes. On ``_p77_like`` (Coca-Cola CDP 2022 p77) the
    sentence between the numeric grid and the Yes/No grid sits inside the union, the Yes/No
    rows are zero-numeral bands, so prose bands (6) outnumber numeric bands (4) and a
    correct pair of boxes reads "too large". Here the same two tests run on each box alone
    (``row_corroboration.box_band_census``): a box with no table band is too small, a box
    with more prose bands than table bands is too large. A band carrying a categorical
    answer token (``bears_categorical_answer``, one Yes/No is enough: p77's Q&A grid prints
    one per row) counts as a table band in both tests (#1144). Every box must pass. No words, or no box, is no
    evidence and answers False (fail closed); the persisted union verdict is not consulted
    because it answers a different question.
    """
    from socr.tables.row_corroboration import box_band_census

    words = getattr(p, "native_words", None) or []
    boxes = getattr(p, "detected_table_bboxes", None) or []
    if not words or not boxes:
        return False
    # #1266 review (Astra P2, Argon #8): validate the boxes themselves, here only --
    # ``words_in_region`` answers "every word" for an inverted or NaN box, which would read
    # as a page-wide, perfectly sane box. Non-finite, inverted or zero-area: not sane. Two
    # boxes with a positive-area intersection (a duplicate is the extreme) double-count the
    # same words, so the census of each is not a census of a table: not sane.
    rects = []
    for box in boxes:
        try:
            x0, y0, x1, y1 = (float(v) for v in box[:4])
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or not (x0 < x1 and y0 < y1):
            return False
        rects.append((x0, y0, x1, y1))
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                return False
    for box in boxes:
        table, prose = box_band_census(words, box)
        if table == 0 or prose > table:
            return False
    return True


def _structure_outside_boxes(p, *, words: list | None = None) -> bool:
    """Whether table structure is printed OUTSIDE every detected table box (#1266).

    True when the native words of the bands that meet no box show recurring numeric
    column lanes (``structure_check._native_page_has_column_lanes``, the same evidence
    #703 uses) or any such band is a categorical Yes/No row. A detected box covers only
    the table the detector drew; on 2002-09-24 greenbook-part2 p94 nine data rows sit
    below a header-only box, and no band rule can tell them from prose. Measured on the 82
    Fed floor pages: the lane clause fires on 17 pages (1 overlapping another clause), the
    categorical clause on 0.

    No words means no evidence, so it answers True (fail closed): a page restored from a
    sidecar carries boxes but never ``native_words``.
    """
    from socr.tables import structure_check
    from socr.tables.row_corroboration import bands_outside_boxes, bears_categorical_row

    # #1266 round 3: the box-less order-gate fallback passes its own ``boxless_table_words``.
    words = (words if words is not None else getattr(p, "native_words", None)) or []
    if not words:
        return True
    outside = bands_outside_boxes(words, getattr(p, "detected_table_bboxes", None) or [])
    if any(bears_categorical_row(band) for band in outside):
        return True
    outside_words = [word for band in outside for word in band]
    return bool(outside_words) and bool(
        structure_check._native_page_has_column_lanes(outside_words)
    )


def native_region_text(words: list) -> str:
    """The printed text of *words*, one line per native baseline band.

    #652/#649: both the trusted-layer check and the recovered-prose body need
    the region's text as it was PRINTED, not as a flat bag of words -- one
    line per band, words left to right. Reuses ``cluster_band_words`` so this
    reconstruction and the prose/table partition can never disagree about
    where a line begins.
    """
    from socr.tables.row_corroboration import cluster_band_words

    lines = [
        " ".join(str(w[4]) for w in sorted(band, key=lambda w: w[0]))
        for band in cluster_band_words(words)
    ]
    return "\n".join(line for line in lines if line.strip())


#: #1144 round 5: socr's own furniture in a recovered body -- the banner, the
#: withheld-table marker, an image embed, a page-image link. Never the page's
#: own words, so never part of the order check.
_RECOVERED_FURNITURE_RE = re.compile(
    r"^\s*(?:\[page \b|!\[|\[page image\]|\[(?:\d+ lines|line) withheld\]$)"
)


def _order_tokens(text: str) -> list[str]:
    """*text* as comparable word tokens: case-folded, escapes and punctuation out.

    #1144 round 5. The lane escapes active markdown characters on the way out
    (``_escaped_native_line``), so a shipped word can carry backslashes the page
    never printed. Normalising to letters and digits keeps the comparison about
    ORDER, which is the question, rather than about punctuation.
    """
    out = []
    for raw in (text or "").split():
        # #1144 round 7: ``[^0-9a-z]`` is ASCII-only, so Cyrillic, Greek and CJK
        # normalised to NOTHING -- the token list came back empty and the gate
        # returned True unchecked. Measured: a reversed Cyrillic sentence passed,
        # and a CJK body passed against unrelated ground truth. ``[\W_]+`` is
        # Unicode-aware on a ``str`` pattern, so it strips punctuation and
        # separators while keeping every script's letters and digits.
        tok = re.sub(r"[\W_]+", "", raw.replace("\\", "").casefold())
        if tok:
            out.append(tok)
    return out


def _prose_follows_native_order(body: str, native_text: str) -> bool:
    """#1144 round 5 (owner ruling, 2026-10-15): is the recovered prose in the
    page's own READING ORDER?

    The bands this lane ships are clustered on y ONLY, so on a page whose
    columns, figure legends or axis labels do not run top-to-bottom, the shipped
    order is not the page's. Measured over run 23192118: **89 of the 237** pages
    the lane gave prose to shipped words in an order the page does not have --
    bahdanau p3's "model can be used in two ways. One way is to use activation
    function" welds two columns; hazell_hobler p13 puts a chart legend
    ("Barclays Morgan Stanley Jefferies BNP") before the note it follows. This
    repo ranks words in the wrong order BELOW missing ones, so such a page keeps
    the bare marker.

    Ground truth is the page's own ``native_text`` -- ``get_text()``, PyMuPDF
    BLOCK order, which keeps columns apart. Checked: it and a fresh
    ``get_text()`` differ by one trailing character and their WORD SEQUENCES are
    identical, which is all this reads. No new heuristic and no threshold: the
    recovered prose is a SUBSET of the page's words (bands are withheld), so the
    test is whether it is an in-order SUBSEQUENCE, and any reordering fails it.

    Verified not to be a normalisation artefact before being adopted as a gate:
    on three failing pages the first divergent token exists in the ground truth
    at an EARLIER position, so the order genuinely differs.
    """
    wanted = _order_tokens(
        "\n".join(
            line
            for line in (body or "").splitlines()
            if line.strip() and not _RECOVERED_FURNITURE_RE.match(line)
        )
    )
    if not wanted:
        # #1144 round 7: "no comparable tokens" is not "in order". It used to
        # return True, which shipped any body the normaliser could not read --
        # and before the Unicode fix above, that was every non-Latin page. A
        # body with non-furniture LINES but no tokens is unverifiable, so it
        # fails closed; a body with no lines at all has nothing to ship and the
        # caller's own emptiness check governs.
        has_lines = any(
            line.strip() and not _RECOVERED_FURNITURE_RE.match(line)
            for line in (body or "").splitlines()
        )
        return not has_lines
    truth = iter(_order_tokens(native_text))
    return all(tok in truth for tok in wanted)


def _page_prose_partition(
    p,
    *,
    extra_boxes: list | None = None,
    keep_sentences: bool = False,
    words: list | None = None,
) -> list:
    """The prose/table partition of a page's native words, whole page.

    #652 round 9 introduced this because TWO decisions read a page's layout --
    whether a model's prose could be corroborated, and what #649 ships when it
    cannot -- on DIFFERENT populations: the corroboration side partitioned only
    the words outside the detected table bboxes, so an incomplete bbox hid a
    page's numerals from the very gate that asked whether it printed any.

    Round 10 removed the corroboration reader outright (no model prose ships
    from the scanned-table-failure branch at all), so one caller is left and
    the two cannot diverge by construction. The function stays as the single
    named place a page's partition is taken, on every native word it has --
    never a filtered subset, which is the mistake worth keeping named.
    """
    from socr.tables.row_corroboration import partition_prose_bands

    # #1266: ``words`` is passed only by the box-less route (``boxless_table_words``).
    words = (words if words is not None else getattr(p, "native_words", None)) or []
    if not words:
        return []
    # #1144: the page's DETECTED table boxes withhold the bands inside them
    # outright, so a numeral-free table (p77's Yes/No grid) cannot ship as
    # loose text. A page with no boxes partitions exactly as it did before.
    # #1155: a caller may add boxes of its own. The chart floor adds the page's
    # CHART regions, so that a band inside a chart -- its y-axis ticks, its
    # shredded bin labels -- is withheld by the same geometry rule that
    # withholds a table, rather than by any pattern over the text. Without it
    # the chart's own numbers shipped as loose prose: 149 numeric lines on
    # 2010-04-28 p15, measured in #1155 PR 1 review.
    boxes = list(getattr(p, "detected_table_bboxes", None) or [])
    boxes.extend(extra_boxes or [])
    # #1266: ``keep_sentences`` is chosen by the CALLER (the born-digital structure-class
    # floor), never re-derived from the page here: the scan lanes call this too and keep
    # the any-digit rule.
    return partition_prose_bands(words, table_boxes=boxes or None, keep_sentences=keep_sentences)


def prose_recovered_flag(page_num: int, *, born_digital: bool, keep_sentences: bool = False) -> str:
    """The withholding banner for this page's TYPE (#1144) and body rule (#1266)."""
    if born_digital and keep_sentences:
        template = BORN_DIGITAL_KEEP_SENTENCES_FLAG
    elif born_digital:
        template = BORN_DIGITAL_PROSE_RECOVERED_FLAG
    else:
        template = SCANNED_PROSE_RECOVERED_FLAG
    return template.format(page_num=page_num)


def native_text_flag(page_num: int, *, born_digital: bool) -> str:
    """The no-numeral banner for this page's TYPE (#1144)."""
    template = BORN_DIGITAL_NATIVE_TEXT_FLAG if born_digital else SCANNED_NATIVE_TEXT_FLAG
    return template.format(page_num=page_num)


#: Audit note recorded on the rebuilt output, so the recovery is visible in the
#: page sidecar and not only in the bytes.
SCANNED_PROSE_RECOVERED_NOTE = (
    "scanned_prose_recovered: no OCR attempt could be spliced around the "
    "withheld table; the page's own trusted prose bands ship flagged instead"
)


def _is_restored_prose_recovery(p, page_num: int) -> bool:
    """Whether this page's winner IS an already-finalized prose recovery.

    #649 rounds 2-3. Both halves of the evidence must hold, and neither alone
    is enough:

    * the winner carries ``PageOutput.scanned_prose_recovered``, the TYPED
      field this module sets when it builds such a body. It survives resume
      because the sidecar serialises the winning output and
      ``_restore_terminal_page_state`` rebuilds the ``PageOutput`` from that
      record.
    * the winner's text starts with this module's own banner. A flag without
      the banner would mean something rewrote the body after the recovery, and
      that body is not this function's to vouch for.

    Round 2 asked whether a note SUBSTRING would do, and Astra showed it would
    not: ``orchestrator`` appends ``dual-pass {action}: {summary}``, and that
    summary quotes model-controlled cell text verbatim, so an attempt carrying
    the banner at the top and the note text inside a table cell was shipped as
    an already-finalized recovery -- invented sentence, invented numbers and
    all. Every note author happens to prefix its text today, so an EXACT
    standalone match would close that particular route, but a credential whose
    soundness depends on auditing every present and future note formatter is
    not a credential. A typed field cannot be reached by free text at all, and
    the note stays for human and corpus visibility rather than as evidence.

    The banner alone is likewise not enough, and for the same reason: a model
    that echoes the banner line must not have its whole output shipped past
    the floor.
    """
    out = getattr(p, "best_output", None)
    if out is None:
        return False
    if getattr(out, "scanned_prose_recovered", False) is not True:
        return False
    text = out.text or ""
    # #652 round 11: this lane now has TWO banners -- the withholding one and
    # the all-native one -- and a restore that recognised only the first would
    # replace a finalized no-numeral recovery with the bare marker on the next
    # run, which is the exact resume loss #649 round 2 closed for the other
    # shape. Both are this module's own bytes and neither is forgeable by a
    # model attempt, because the typed credential above gates them both.
    # #1144: EVERY form of both banners, not only the "scan" wording. A born-digital prose
    # recovery whose banner this failed to recognise would be replaced by the bare marker on
    # the next run -- the exact resume loss #649 round 2 closed for the other shape,
    # reopened by adding a second noun.
    return _is_prose_recovery_body(text, page_num)


def _is_stored_pre_1270_floor(source: PageOutput | None, marker: str) -> bool:
    """#1270: *source* is this floor's own saved output carrying the pre-split ``hallucination``.

    Both halves: the stored mode, and the floor's failed-table marker in the saved text (a
    live model attempt that merely audited as a hallucination does not carry it, so a live run
    is always labelled by the witness flags above).
    """
    return (
        source is not None
        and source.failure_mode is FailureMode.HALLUCINATION
        and marker in (source.text or "")
    )


def _restored_floor_body_holds(p, page_num: int) -> bool:
    """#1266 round 4 (Astra P0): may a words-less page REUSE its saved floor body as is?

    Only when that body is a typed prose recovery (``_is_restored_prose_recovery``: the
    recovery flag plus this module's banner) AND the floor credential still certifies those
    exact bytes (``table_floor_credential_holds``). Flag and banner alone are not enough: an
    altered body keeps both, so a replay on them would ship the alteration and the writer
    would then certify bytes it never computed. Otherwise the caller recomputes from source
    words or fails closed to the whole-page marker.
    """
    bo = getattr(p, "best_output", None)
    return (
        bo is not None
        and _is_restored_prose_recovery(p, page_num)
        and table_floor_credential_holds(bo)
    )


def _band_line(band) -> str:
    """One printed baseline band as its literal line of native text."""
    return " ".join(str(w[4]) for w in band).strip()


#: Characters that carry markdown or HTML meaning ANYWHERE in a line, and the
#: construct each one would otherwise open on a page that authored none of
#: them. All are ASCII punctuation, so a backslash in front of each is the
#: CommonMark literal form (markdown-it-py, already a dependency, honours it):
#:
#: ``\\`` escape itself (must be handled with the rest, never after);
#: ``\``` code span, and the ``\`\`\``` fence opener;
#: ``*`` emphasis, bullet, and the ``***`` thematic break;
#: ``_`` emphasis;
#: ``[`` link, image (with a leading ``!``) and link-reference definition;
#: ``<`` raw HTML, autolink, and the ``<!--`` comment opener that swallowed a
#: whole sentence in Astra's prose11 reproduction;
#: ``&`` character entity (``&nbsp;`` would render as a space, not as itself);
#: ``|`` table cell -- the one this function used to handle alone;
#: ``~`` strikethrough and the ``~~~`` fence opener.
_NATIVE_INLINE_ACTIVE = frozenset("\\`*_[<&|~")


#: Characters that open a BLOCK construct only as the line's first character.
#: ``_band_line`` strips each line, so there is no leading whitespace to count
#: and no four-space indented-code case to consider.
#:
#: ``#`` ATX heading; ``>`` block quote; ``-`` bullet, and the ``---`` setext
#: underline and thematic break; ``+`` bullet; ``=`` setext underline.
#:
#: An ORDERED list marker (``1.``) needs no rule: it is digit-bearing, and only
#: PROSE bands are escaped in either lane. A prose band is one carrying fewer
#: than ``row_shape_min`` numeral-bearing tokens, counted by
#: :func:`~socr.tables.row_corroboration.bears_printed_numeral`, which since
#: #1144 matches any Unicode DECIMAL digit (category Nd), not only ASCII; at the
#: shipping value of 1 that means none at all, so no escaped line can open with
#: a decimal digit of ANY script. The pre-#1144 note here said an Arabic-Indic
#: ``\u0661.`` could still be tagged prose and leaned on CommonMark recognising
#: only ASCII digits in an ordered-list marker; that crutch is no longer needed.
#: A superscript or vulgar fraction (``\u00bd``) is category No and still not
#: counted, but neither opens an ordered list. If that floor is ever loosened,
#: this set needs the ordered form added.
_NATIVE_BLOCK_ACTIVE = frozenset("#>-+=")


#: CommonMark's ordered-list opener: one to nine ASCII digits, then ``.`` or ``)``, then
#: whitespace or end of line (``0.5`` and ``2.2`` are numbers, not list markers).
_ORDERED_LIST_MARKER_RE = re.compile(r"[0-9]{1,9}[.)](?=\s|$)")


def _escaped_native_line(line: str) -> str:
    """A native line that renders as its own characters and nothing else.

    #652 rounds 11-12. The lane promises the page's literal text, so every
    character that would otherwise be read as structure is backslash-escaped:
    round 11 escaped only ``|``, and Astra reproduced two losses through the
    installed renderer -- a native ``<!--`` line turned the sentence after it
    into an HTML comment (invisible to a reader), and ``# Literal heading
    marker`` became an ``<h1>``. Neither is a route back to model prose; both
    give the source's characters a meaning this lane explicitly disclaims.

    The two sets above name every character handled and what it would open.
    Escaping is not conditional on context: a code span opener is active
    mid-line, a heading marker only at the start, and guessing which one a
    scan meant is the sort of inference this lane exists to refuse.

    socr's own banner, notice and image reference are assembled OUTSIDE this
    body and are never passed through here -- they are socr's markdown, not the
    page's characters.
    """
    out: list[str] = []
    # #1266: the born-digital floor now ships bands that carry digits, so a line can open
    # with an ORDERED LIST marker ("1. Introduction", "2005) The ..."): up to nine ASCII
    # digits then ``.`` or ``)``. The delimiter is escaped, which is the CommonMark literal
    # form. (The note on ``_NATIVE_BLOCK_ACTIVE`` named this as the thing to add if the
    # any-digit floor were ever loosened.)
    ordered_marker = _ORDERED_LIST_MARKER_RE.match(line)
    ordered_delim = ordered_marker.end() - 1 if ordered_marker else -1
    for idx, ch in enumerate(line):
        if (
            ch in _NATIVE_INLINE_ACTIVE
            or (idx == 0 and ch in _NATIVE_BLOCK_ACTIVE)
            or idx == ordered_delim
        ):
            out.append("\\")
        out.append(ch)
    return "".join(out)


def _all_native_text(
    bands, page_num: int, *, marker_line: str, png_ref: str, born_digital: bool = False
) -> str | None:
    """The whole page's native text, flagged, when no band can be withheld.

    #652 round 11 (Astra's ruling, 2026-09-10). This is the no-numeral scan:
    every band is prose by the floor's own partition, so there is no numeric
    row to hold back and the withholding lane above has nothing to build. The
    page nevertheless reached the scanned-table floor, which means something
    flagged a table on it that was never verified -- so the marker and the
    page image are kept, ONCE, beside the text rather than in place of it.

    What ships is the page's own baseline lines in recovered order, verbatim.
    No grid is reconstructed and no cell is inferred: a text-only table's rows
    are lines here, nothing more, and ``_escaped_native_line`` makes sure they
    cannot become a markdown table on the way out. No model wording is
    consulted -- round 10 deleted that route for this branch and this does not
    reopen it.

    ``text_layer_trusted`` is applied unchanged, to the reconstructed native
    text. An untrusted layer returns ``None`` and the caller's bare marker
    stands: the page is a scan because its layer is suspect, and shipping
    corruption as recovered text is the loss this lane exists to stop.

    That check is a disqualifier, not a verification, and on a layer under 20
    alpha tokens it abstains and passes the page (see its own docstring for
    #652 round 12's ruling). Such a page ships UNVERIFIED, which is what the
    banner, the retained notice and the unchanged ERROR status say; #707
    measures how often a short layer is actually wrong.
    """
    from socr.core.born_digital import text_layer_trusted

    lines = [line for line in (_band_line(band) for _is_prose, band in bands) if line]
    if not lines:
        return None
    if not text_layer_trusted("\n".join(lines)):
        return None

    blocks = [native_text_flag(page_num, born_digital=born_digital)]
    blocks.append(f"{marker_line}\n\n{png_ref}" if png_ref else marker_line)
    blocks.append("\n".join(_escaped_native_line(line) for line in lines))
    return "\n\n".join(blocks)


def native_prose_floor_text(
    p,
    page_num: int,
    *,
    marker_line: str,
    png_ref: str,
    extra_withheld_boxes: list | None = None,
    keep_sentences: bool = False,
    words: list | None = None,
) -> str | None:
    """The page's own prose, flagged, around a withheld table -- or ``None``.

    #1266: ``keep_sentences=True`` is passed ONLY by the born-digital structure-class
    floor (see ``table_floor_text_for_source``'s ``geometry_floor``). A band outside every
    detected table box then ships unless it is mostly numerals
    (``row_corroboration.band_is_mostly_numerals``); the default is today's any-digit
    withholding, which every scan caller keeps.

    #649 (owner ruling, 2026-09-10). Fed 1989-11-14 p3 reaches
    ``UNVERIFIABLE_TABLE_SCANNED`` with ``detected_table_count == 0`` and a
    corrupt-but-usable text layer. Its only cached attempt read the page's real
    vocabulary but emitted the swap-arrangement table as column runs with no
    markdown table syntax at all, so ``splice_all_table_regions`` returns
    ``None`` and the marker shipped alone -- taking three paragraphs of the
    FOMC policy directive with it. Nothing was wrong with those paragraphs;
    they were collateral of a table that could not be verified.

    With no table geometry to splice against, the prose region is delimited by
    the page's own native baseline bands (``partition_prose_bands``): a band below
    ``ROW_SHAPE_MIN`` numeric tokens is prose and ships; every band at or above
    it is the table and is withheld, replaced in place by *marker_line*. The
    withheld half is exactly the numeric content the D3 floor exists to
    protect, so this recovers prose without ever relaxing the floor.

    A page whose native layer prints NO numeral has no band to withhold. #652
    round 11 (Astra's ruling, 2026-09-10) rules that shape in rather than out:
    round 10 removed the model-prose route from this branch, so refusing here
    collapsed a scan carrying two clean policy paragraphs to the bare marker
    with its own trusted text sitting unread. It ships through
    ``_all_native_text`` below -- the page's baseline lines, verbatim, under a
    banner that claims nothing about a table.

    Two ways to abstain, both of which leave the caller's bare marker:

    * no native words -- no page text to recover;
    * the prose region's own text fails ``text_layer_trusted`` (#652). The
      page is a scan because its layer is corrupt; shipping that corruption as
      recovered text would be the silent loss this ticket is trying to stop,
      wearing the opposite mask. Measured on the ticket's own fixture the
      corruption is INSIDE the table -- prose region 0.5%, numeric bands 33.3%
      -- which is why the check is applied to the region that ships rather
      than to the page.

    What ships is the native layer's own bytes, never a model's: the attempt
    that failed here failed on structure, and re-deriving prose from it would
    put the reordered text back on the page. The page keeps ERROR status and
    its failure mode; only the body changes.

    Those bytes are backslash-escaped on the way out (#712), by the same
    ``_escaped_native_line`` the no-numeral lane uses and over the same
    character sets: the page authored none of the structure its characters
    would otherwise open, and this lane promised literal text while emitting
    active markdown.
    """
    from socr.core.born_digital import text_layer_trusted

    # #1203 round 1 (Argon P1, r-uben should-fix 2): a third way to abstain, and the only
    # one that is about WHOSE text this is rather than about whether it can be delimited.
    # On a page whose layer is an earlier OCR run, these bytes are that run's reading, so
    # #1156's interim ruling forbids shipping them with no accepted reading of the page --
    # the same condition ``structure_class_floor_text`` already applies at the S1 floor
    # (~2784) and ``UNVERIFIABLE_TABLE_NATIVE`` at ~4416. This branch sits OUTSIDE
    # ``is_born_digital and native_text``, which is why #1156 Part A missed it: it is
    # reached by ``not p.is_born_digital and scanned_table_evidence_failed``, i.e. on
    # exactly the Fed old scans. Reproduced at ``process()`` on this round's fixture and
    # on Argon's real census pages (1966-02-08 bluebook p8/p9/p13/p15-17, 1941-09-27 p5).
    #
    # POSITIVE findings only (``prior_ocr_layer_found``), never a failed scan: this
    # abstention WITHHOLDS text, and "unknown" must not buy deletion rights. Returning
    # ``None`` leaves the caller's own bare marker plus the page image, an ending this
    # branch already has, so nothing new is introduced.
    if prior_ocr_layer_found(p):
        return None

    # #1266: ``words`` is passed only by the box-less route; every other caller reads
    # ``native_words`` exactly as before.
    words = (words if words is not None else getattr(p, "native_words", None)) or []
    if not words:
        return None

    bands = _page_prose_partition(
        p, extra_boxes=extra_withheld_boxes, keep_sentences=keep_sentences, words=words
    )
    prose_bands = [band for is_prose, band in bands if is_prose]
    if not prose_bands:
        return None
    if all(is_prose for is_prose, _band in bands):
        return _all_native_text(
            bands,
            page_num,
            marker_line=marker_line,
            png_ref=png_ref,
            born_digital=bool(getattr(p, "is_born_digital", False)),
        )

    prose_words = [word for band in prose_bands for word in band]
    if not text_layer_trusted(native_region_text(prose_words)):
        return None

    # #1143: the page image is EMBEDDED exactly once, under the banner, and
    # every withheld run LINKS it. Forney 1988 p22 withholds twelve runs, and
    # this lane used to append ``marker_line + "\n\n" + png_ref`` to each of
    # them, so the same whole-page render shipped twelve times ("I see the
    # figure repeated all the time" -- owner, review of main 25daab9f,
    # 2026-10-14).
    #
    # Under the BANNER, not at the first withheld run. ``png_ref`` is a
    # whole-page render and the banner is the page's own page-level line, so the
    # two belong together. The geometry lane puts its one embed at the first
    # failed table (``splice_failed_table_regions``'s ``first_failed_ordinal``)
    # because there the first failed ordinal IS a table; here nothing does.
    # Argon's review, 2026-10-14: this branch runs with
    # ``detected_table_count == 0``, the withheld unit is a contiguous run of
    # numeric bands, and run 1 is routinely a single prose line carrying a year
    # or a percentage (the case the per-run marker exists for, below) while the
    # page's real table is run 8. An embed at run 1 would split that paragraph
    # over a stray digit and leave the table itself with a link pointing
    # backwards. At the top it is where a page-level artefact belongs and every
    # marker is byte-identical, which is also what ``page_unchecked_mark``
    # (one embed, on the page's first line) and ``disputed_table_mark`` (a plain
    # ``[page image](...)`` link per table) already ship.
    #
    # No run loses its marker, so #649 round 2's reason for the per-run marker
    # -- a withheld prose line elided mid-paragraph must be visible where it
    # happened -- is untouched; only the duplicated picture goes. The links
    # resolve after a replay into another directory because the embed is on this
    # same page, so the PNG stays a recorded asset (manifest asset discovery
    # collects embeds only; see ``page_unchecked_mark``).
    #
    # NOT per-run crops: there is no bbox on this page at all (see the caller's
    # comment), a withheld run can be one prose line rather than a table, and a
    # crop per run is one more render each plus a new way to clip the numbers
    # the floor exists to protect.
    born_digital = bool(getattr(p, "is_born_digital", False))
    blocks: list[str] = [
        prose_recovered_flag(page_num, born_digital=born_digital, keep_sentences=keep_sentences)
    ]
    if png_ref:
        blocks.append(png_ref)
    page_image = page_image_link(png_ref)
    marker_block = f"{marker_line}\n\n{page_image}" if page_image else marker_line
    paragraph: list[str] = []
    in_withheld_run = False

    def _flush() -> None:
        # #712. Escaped HERE, at flush, and not where the line is collected:
        # ``table_syntax_line_indices`` below must read the page's raw pipes to
        # find a table's boundaries, and an escaped ``\|`` is not a pipe to it.
        # The lane promises the same literal native bytes as ``_all_native_text``
        # and shipped them unescaped until now, so on any scan that withholds a
        # numeral -- the ticket's own Fed 1989-11-14 p3 among them -- a native
        # ``<!--`` line hid the sentence after it and ``# ...`` became an ``<h1>``
        # in every CommonMark consumer of the shipped ``.md``, not only the
        # review viewer.
        if paragraph:
            blocks.append("\n".join(_escaped_native_line(line) for line in paragraph))
            paragraph.clear()

    from socr.tables.reconcile import table_syntax_line_indices

    # A native line that parses as markdown TABLE SYNTAX can never ship as
    # prose here, whatever its digits say: the rows beneath it are withheld by
    # definition on this page, so emitting it would assemble a header and a
    # separator over content the floor just refused to verify -- exactly what
    # ``_apply_table_emission_guard`` catches downstream. It joins the withheld
    # run instead.
    #
    # #649 rounds 3-4 (Astra): "is this line table syntax" is a question about
    # CONTEXT, not about the line. Round 2 asked ``_is_table_line``, whose
    # regex accepts any line containing a pipe, so a numeral-free sentence
    # carrying one was withheld. Round 3 asked ``find_table_blocks``, which
    # knows a run of pipe lines but not where that run's table BEGINS, so the
    # same sentence still vanished when it sat directly before or after a real
    # table. The boundaries come from the table's own structure -- the
    # separator row, its header, and the delimited rows beneath it.
    band_lines = [_band_line(band) for _is_prose, band in bands]
    table_syntax = table_syntax_line_indices(band_lines)

    for idx, (is_prose, band) in enumerate(bands):
        line = band_lines[idx]
        if is_prose and idx in table_syntax:
            is_prose = False
        if is_prose:
            in_withheld_run = False
            # Consecutive printed lines join into one paragraph rather than
            # becoming one block each: these ARE the page's lines, and a
            # directive split into twenty one-line paragraphs is not the page.
            if line:
                paragraph.append(line)
            continue
        if in_withheld_run:
            continue
        # #649 round 2 (Astra): ONE marker per contiguous withheld run, not one
        # per page. The withholding predicate covers every printed digit, so a
        # withheld band is no longer always inside the table -- a prose line
        # carrying a printed value ("...remained around 5-1/4 percent...", the
        # one such line on the ticket's fixture) is withheld mid-paragraph. A
        # single marker at the top of the page would elide that line in
        # silence, which is the exact loss this lane exists to stop. The marker
        # names withheld content, not a table count: a run count is not a table
        # count either, and this branch runs with ``detected_table_count == 0``,
        # so no claim about how many tables the page holds is made anywhere.
        _flush()
        blocks.append(marker_block)
        in_withheld_run = True

    _flush()
    return "\n\n".join(blocks)


#: #1048: the one-line mark written above every table that ships unverified. A
#: blockquote, like ``> Text in figure (OCR): ...``, so it reads as an aside in
#: rendered Markdown. Machine-findable by ``UNVERIFIED_TABLE_MARK_RE``; the text
#: is fixed (the reason lives in the audit events and ``tables_trust.json``) so a
#: consumer can count marks with one grep. Documented in docs/OUTPUT.md.
#: ``UNVERIFIED_TABLE_MARK`` / ``_RE`` and ``DISPUTED_TABLE_MARK_RE`` (#1048, owner
#: ruling 2026-10-12: the stronger mark for a scanned table whose numbers or labels a
#: second reading disputes) moved to ``core/marks.py`` in #1145 and are imported above.
_IMAGE_REF_PATH_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def page_image_link(png_ref: str) -> str:
    """A plain LINK to the page image that an EMBED elsewhere on the page records.

    #1143. ``png_ref`` is a pre-rendered markdown EMBED
    (``![Failed table page N](figures/failed_table_pN.png)``, built by
    ``_render_d3_floor_png``); there is no typed logical path beside it, so the
    path is read back out of it with the same regex ``disputed_table_mark`` and
    ``page_unchecked_mark`` already use. Returns ``""`` when there is no ref to
    link, so a caller can fall back to its bare marker.

    A link, not a second embed: manifest asset discovery collects embeds only
    (see ``page_unchecked_mark``), so this form is safe to repeat ONLY on a page
    that also carries the embed itself -- otherwise a replay into another
    directory leaves the link broken.
    """
    path = _IMAGE_REF_PATH_RE.search(png_ref or "")
    return f"[page image]({path.group(1)})" if path else ""
