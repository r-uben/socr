"""Document-level metadata and audit note builders and their page-split helpers.

W4-03 (T1): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``, which
binds each helper back onto ``UnifiedPipeline`` via ``staticmethod``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.audit_log import VISUAL_VALUES_NOT_TRANSCRIBED_KIND
from socr.core.result import WITNESS_REJECT_MODES, FailureMode
from socr.figures import figure_presence as _figure_presence
from socr.figures import unshipped_figures as _unshipped_figures
from socr.pipeline._shared import (
    UNSHIPPED_FIGURE_CHART_SKELETON_KIND,
    UNSHIPPED_FIGURE_EVENT_KINDS,
    UNSHIPPED_FIGURE_MARKED_KINDS,
    UNSHIPPED_FIGURE_RENDERED_KIND,
    UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND,
    UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND,
    _latched_rung_kinds,
    _native_contradiction_withheld_pages,
    _row_binding_withheld_pages,
    logger,
)
from socr.pipeline.assemble_buckets import _table_ladder_terminal

if TYPE_CHECKING:
    from socr.core.state import DocumentState
    from socr.pipeline.orchestrator import UnifiedPipeline as _UnifiedPipeline

    UnifiedPipeline: type[_UnifiedPipeline]


def _chart_region_note(state) -> str | None:
    """GH-189: name the pages whose chart region was lost or mis-placeable.

    Mirrors ``_chart_detection_failed_note``: a consumer reading
    ``metadata.json`` (and the CLI, which prints ``result.error``) must see
    the debt without opening ``audit_log.json``. ``None`` on a clean run.
    """
    lost = sorted(
        n for n, p in state.pages.items() if getattr(p, "chart_region_render_failed", False)
    )
    unplaced = sorted(
        n for n, p in state.pages.items() if getattr(p, "chart_region_placement_unresolved", False)
    )
    unchecked = sorted(
        n for n, p in state.pages.items() if getattr(p, "chart_region_inventory_failed", False)
    )
    parts = []
    if unchecked:
        parts.append(
            f"page(s) {', '.join(str(n) for n in unchecked)}: the chart region inventory "
            "could not be built, so this page's chart preservation was never checked"
        )
    if lost:
        parts.append(
            f"page(s) {', '.join(str(n) for n in lost)}: a detected chart region could "
            "not be rendered, or could not be referenced from the page body; the chart "
            "ships as a marker and is not reachable from this document"
        )
    if unplaced:
        parts.append(
            f"page(s) {', '.join(str(n) for n in unplaced)}: a detected chart region is "
            "preserved but its position in the page could not be established"
        )
    return "; ".join(parts) or None


def _equation_sidecar_skipped_note(state) -> str | None:
    """GH-674: name the pages whose equation crop was orphaned.

    Mirrors ``_chart_region_note`` immediately above: a consumer reading
    ``metadata.json`` (and the CLI, which prints ``result.error``) must see
    the debt without opening ``audit_log.json``. ``None`` on a clean run.
    """
    skipped = sorted(
        n for n, p in state.pages.items() if getattr(p, "equation_sidecar_skipped", False)
    )
    if not skipped:
        return None
    return (
        f"page(s) {', '.join(str(n) for n in skipped)}: a detected equation region's crop "
        "was never attached to a page output (GH-157); the crop remains on disk but is "
        "not reachable from this document"
    )


def _floor_cause_is_contradiction(records: "list[tuple[str, str, object]]") -> bool:
    """Did a witness actually REFUSE this page's table?

    Lifted out of ``_floor_cause_is_no_witness`` by #1203, which needs the positive
    answer and not only its negation: the floor now has THREE causes, and
    "not no-witness" is no longer the same statement as "contradicted".

    Both signals, which is the union #658's own producer shape needs: the mode, which
    is how the gate leaves an UNSETTLED attempt, and ``table_disputed``, which is what
    survives #1048's settling (that rewrites the mode to NONE while the attempt keeps
    the witness's list of refused cells). Either one alone is blind to a real case.
    """
    return any(disputed or mode in WITNESS_REJECT_MODES for _reason, disputed, mode in records)


def _floor_cause_is_witness_unverifiable(records: "list[tuple[str, str, object]]") -> bool:
    """#1270: the witness could not EXAMINE the table, and nothing else decided the cause.

    A witness that read the table and disagreed (``disputed`` / ``WITNESS_DISAGREES``)
    wins: that is a positive signal, and "could not check" is the weaker finding. Only
    an attempt the gate left ``TABLE_UNVERIFIED_WITNESS`` counts here. Control flow is
    unchanged: both causes are in ``WITNESS_REJECT_MODES`` and so is "contradiction" to
    every other reader; this only picks which cause the floor RECORDS.
    """
    from socr.core.result import FailureMode as _FailureMode

    if any(
        disputed or mode in (_FailureMode.HALLUCINATION, _FailureMode.WITNESS_DISAGREES)
        for _reason, disputed, mode in records
    ):
        return False
    return any(mode is _FailureMode.TABLE_UNVERIFIED_WITNESS for _r, _d, mode in records)


def _floor_cause_is_no_witness(records: "list[tuple[str, str, object]]") -> bool:
    """#658's cause for the scanned-table floor: did NOTHING read the pixels?

    One helper for both callers (#1203 round 3): the floor is applied from the ladder
    loop and from the final withhold gate, and each had its own copy of this rule --
    so a mutant that broke one was masked by the other. Takes
    ``(reason, disputed, failure_mode)`` per attempt, because the two callers hold
    different objects (``ProviderAttempt`` with ``.reason``, ``PageOutput`` with
    ``.judge_reason``).

    A CONTRADICTION wins -- reporting a witness's refusal as a missing install is the
    #658 regression Argon found -- and it is read from BOTH signals, which is the
    union #658's own producer shape needs:

    * ``failure_mode is HALLUCINATION``, which is how the gate leaves an UNSETTLED
      attempt (and what ``test_a_later_contradiction_beats_an_earlier_missing_witness``
      builds; dropping it broke that test, which is how this was caught);
    * ``table_disputed``, which is what survives #1048's settling -- that rewrites the
      mode to NONE while the attempt keeps the witness's list of refused cells.

    Either one alone is blind to a real case, so the rule takes both.

    A verifier that RAISED counts as no-witness, because nothing read the pixels then
    either.
    """
    from socr.tables.source_evidence import CAUSE_NO_WITNESS_BACKEND

    if UnifiedPipeline._floor_cause_is_contradiction(records):
        return False
    return any(
        f"[{CAUSE_NO_WITNESS_BACKEND}] " in reason or "table_verifier_error" in reason
        for reason, _disputed, _mode in records
    )


def _fabricated_url_note(events: list) -> str | None:
    """Document-level one-liner naming pages that carried invented refs.

    Mirrors ``_repetition_truncated_note``: a consumer gating on
    ``metadata.json`` must see that a page shipped fabricated content
    without parsing the full audit log.  ``None`` on a clean run.
    """
    pages = sorted({e.page_num for e in events if e.kind == "fabricated_image_ref"})
    if not pages:
        return None
    # Page 0 is the document-level sweep, which has no page to name; render
    # it as such rather than as a page called "0".
    labels = ["document" if n == 0 else str(n) for n in pages]
    return (
        f"page(s) {', '.join(labels)}: "
        "fabricated image reference(s) removed (no provenance in the source document)"
    )


def _no_witness_backend_pages(state, records: list | None = None) -> list[int]:
    """#658: pages whose FINAL outcome is "nothing read this page".

    A TERMINAL diagnosis, deliberately not a union over history. An earlier
    draft OR-ed every no-witness audit event and every historical attempt
    into this set, so a page whose first read failed and whose later reread
    SUCCEEDED -- or whose later witness contradicted the table outright --
    still reported that its table "was neither corroborated nor
    contradicted". That sentence was then false about the page that shipped.

    Precedence, not a union:

    1. the finalized records, when assemble has them: they ARE the shipped
       set, and a page whose shipped output is no longer a no-witness floor
       is not one, whatever earlier attempts recorded;
    2. otherwise the page's own final state -- the persisted
       ``scanned_table_no_witness`` flag (cleared when a reread is
       accepted) or the failure mode of ``best_output``, the winner.

    ``attempts`` and ``state.events`` are consulted by neither: those are
    history, and history is what made the note lie.
    """
    if records:
        return sorted(
            {
                rec.output.page_num
                for rec in records
                if rec.output.failure_mode is FailureMode.NO_WITNESS_BACKEND
            }
        )
    pages: set[int] = set()
    for num, ps_ in state.pages.items():
        if getattr(ps_, "scanned_table_no_witness", False):
            pages.add(num)
            continue
        best = getattr(ps_, "best_output", None)
        if best is not None and best.failure_mode is FailureMode.NO_WITNESS_BACKEND:
            pages.add(num)
    return sorted(pages)


def _no_witness_states(state, pages: list[int]) -> dict[str, list[int]]:
    """Group terminally-unwitnessed pages by WHY, newest event per page.

    The witness state lives only on the audit event, and the events are
    history -- but here history is being used to explain pages whose
    terminal status is already settled by the caller, never to select them.
    A resumed run has no events; those pages group under "" and get the
    generic wording, which is the honest thing to say when the cause was
    not carried across the resume.
    """
    from socr.tables.source_evidence import NO_WITNESS_BACKEND_KIND

    wanted = set(pages)
    by_page: dict[int, str] = {}
    for e in state.events:
        if getattr(e, "kind", "") != NO_WITNESS_BACKEND_KIND:
            continue
        if e.page_num not in wanted:
            continue
        by_page[e.page_num] = str((getattr(e, "data", None) or {}).get("witness_state") or "")
    grouped: dict[str, list[int]] = {}
    for num in pages:
        grouped.setdefault(by_page.get(num, ""), []).append(num)
    return {k: sorted(v) for k, v in grouped.items()}


def _no_witness_clauses(state, pages: list[int]) -> list[str]:
    """One clause per distinct cause: which pages, and what actually fixes it.

    A single sentence cannot serve these pages. "Install tesseract" is the
    right advice for a missing binary and useless-to-harmful advice for a
    reader that is installed and crashed, or for a page that would not
    rasterise -- the operator is sent to fix a component that works.
    """
    from socr.tables.source_evidence import WITNESS_STATE_MESSAGES

    clauses = []
    for witness_state, nums in sorted(UnifiedPipeline._no_witness_states(state, pages).items()):
        why = WITNESS_STATE_MESSAGES.get(
            witness_state,
            "the cause was not recorded on this run; see the "
            "source_evidence_no_witness_backend entries in audit_log.json",
        )
        clauses.append(f"page(s) {', '.join(str(n) for n in nums)}: {why}")
    return clauses


def _no_witness_backend_note(state, records: list | None = None) -> str | None:
    """Document-level one-liner naming the pages with no OCR witness (#658).

    Mirrors ``_fabricated_url_note``: a consumer gating on ``metadata.json``
    must see that these pages were failed closed because nothing READ them
    and not because they fabricated content, without parsing the full audit
    log. Carries a remedy per cause, because unlike every other note here
    this failure is fixed on the host rather than in the document.
    ``None`` on a clean run.
    """
    pages = UnifiedPipeline._no_witness_backend_pages(state, records)
    if not pages:
        return None
    clauses = "; ".join(UnifiedPipeline._no_witness_clauses(state, pages))
    return (
        f"page(s) {', '.join(str(n) for n in pages)}: scanned table(s) shipped the "
        "fail-closed floor with NO local OCR witness -- nothing read the page pixels, "
        f"so the table was neither corroborated nor contradicted ({clauses})"
    )


def _label_unverified_pages(records: list) -> list[int]:
    """#659: pages whose FINAL winning output carries a label-unverified doubt.

    Read from ``rec.output.table_label_unverified`` -- the field lives on
    the CANDIDATE that shipped, not on ``PageState`` or on history -- so a
    page whose earlier attempt was flagged but whose later, fully-supported
    candidate won instead reports nothing here. Same precedence principle
    as ``_no_witness_backend_pages``: this is a terminal diagnosis, not a
    union over every event the page ever produced.
    """
    return sorted({rec.output.page_num for rec in records if rec.output.table_label_unverified})


def _label_unverified_note(records: list) -> str | None:
    """Document-level one-liner naming pages with an unverified table label.

    Mirrors ``_no_witness_backend_note``: a consumer gating on
    ``metadata.json`` must see that a shipped table carries a label the
    page's OCR witness did not confirm, without parsing the full audit
    log. Unlike the no-witness ending, this is NOT a failure -- the
    table's numbers are fully corroborated, only a label token is in
    doubt -- so the wording says "shipped with an unverified label", not
    "failed". ``None`` on a clean run.
    """
    pages = UnifiedPipeline._label_unverified_pages(records)
    if not pages:
        return None
    return (
        f"page(s) {', '.join(str(n) for n in pages)}: table shipped with an unverified "
        "row/column label (every numeric value is corroborated by page evidence; a "
        "content-label token was not) -- see source_evidence_table_label_unverified "
        "in audit_log.json"
    )


def _ditto_unresolved_pages(records: list) -> list[int]:
    """#625: pages whose FINAL winning output carries a ditto-mark flag.

    Read from ``rec.output.table_ditto_columns`` -- the field lives on the
    CANDIDATE that shipped, not on ``PageState`` or on event history, same
    precedence principle as ``_label_unverified_pages`` immediately above.
    """
    return sorted({rec.output.page_num for rec in records if rec.output.table_ditto_columns})


def _ditto_unresolved_columns(records: list) -> dict[int, list[dict]]:
    """#625: each flagged page's ``{table_id, column_index, ditto_cells}`` entries."""
    return {
        rec.output.page_num: list(rec.output.table_ditto_columns)
        for rec in records
        if rec.output.table_ditto_columns
    }


def _ditto_unresolved_note(records: list) -> str | None:
    """Document-level one-liner naming pages whose table ships a ditto mark.

    Mirrors ``_label_unverified_note``: a consumer gating on
    ``metadata.json`` must see that a shipped table column carries an
    unresolved ditto mark ("same as the row above"), without parsing the
    full audit log. NOT a failure -- the owner ruling is keep-verbatim,
    no fill-down -- so the wording says "shipped with", not "failed".
    ``None`` on a clean run.
    """
    columns = UnifiedPipeline._ditto_unresolved_columns(records)
    if not columns:
        return None
    pages = sorted(columns)
    total = sum(c["ditto_cells"] for cols in columns.values() for c in cols)
    return (
        f"page(s) {', '.join(str(n) for n in pages)}: table shipped with {total} "
        "ditto-mark cell(s) in a repeated-value column, kept verbatim and unresolved "
        "(no fill-down) -- see table_ditto_unresolved in audit_log.json"
    )


def _qwen3vl_table_header_unverified_pages(state, records: list | None = None) -> list[int]:
    """GH-1500: pages with active standalone ``qwen3vl`` unverified table-header distrust."""
    from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND, is_active_table_resolver

    active: set[int] = set()
    for ev in getattr(state, "events", ()) or ():
        pn = getattr(ev, "page_num", None)
        if not pn:
            continue
        kind = getattr(ev, "kind", "")
        if kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND:
            active.add(int(pn))
        elif kind == TABLE_TWO_READER_VERIFIED_KIND and is_active_table_resolver(ev)[0]:
            active.discard(int(pn))
    if records is not None:
        shipped = {rec.output.page_num for rec in records}
        active &= shipped
    return sorted(active)


def _qwen3vl_table_header_note(state, records: list | None = None) -> str | None:
    """GH-1500: document-level one-liner naming standalone ``qwen3vl`` table pages."""
    pages = _qwen3vl_table_header_unverified_pages(state, records)
    if not pages:
        return None
    return (
        f"page(s) {', '.join(str(n) for n in pages)}: standalone qwen3vl table output "
        "shipped with unverified column/header alignment -- see "
        f"{QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND} in audit_log.json"
    )


def _scanned_prose_recovered_pages(records: list) -> list[int]:
    """#649/#697: pages whose FINAL winning output is a recovered-prose ending.

    Read from ``rec.output.scanned_prose_recovered`` -- the TYPED field
    ``manifest.py`` sets when it rebuilds a page's own trusted prose bands
    around a withheld table -- same precedence principle as
    ``_label_unverified_pages``: this reads the CANDIDATE that shipped,
    not ``PageState`` or event history, so a page whose earlier attempt
    was a recovery but whose later, fully-verified candidate won instead
    reports nothing here.
    """
    return sorted({rec.output.page_num for rec in records if rec.output.scanned_prose_recovered})


def _floor_line_order_pages(records: list) -> list[int]:
    """#1374: recovered pages whose body is the LINE-ORDER floor body.

    Read from the shipped bytes (the notice line socr's floor writes under its banner),
    the same evidence the restore path and ``_apply_line_order_note`` use.
    """
    from socr.core.manifest import has_line_order_notice

    return sorted(
        {
            rec.output.page_num
            for rec in records
            if rec.output.scanned_prose_recovered
            and has_line_order_notice(rec.output.text or "", rec.output.page_num)
        }
    )


def _scanned_prose_recovered_note(records: list) -> str | None:
    """Document-level one-liner naming pages whose text is a scan recovery.

    Mirrors ``_no_witness_backend_note``: #649 already ships the prose --
    losing it was the defect that closed -- but a consumer gating on
    ``metadata.json`` must still be able to see that the words came from
    the page's own UNVERIFIED text layer, spliced around a withheld
    table, rather than from a corroborated OCR reading, without opening
    the page sidecar. ``None`` on a clean run.
    """
    scans, born = UnifiedPipeline._scanned_prose_recovered_by_kind(records)
    parts = []
    if scans:
        parts.append(
            f"page(s) {', '.join(str(n) for n in scans)}: no OCR attempt could be spliced "
            "around a withheld table, so the page's own unverified prose bands shipped "
            "flagged instead -- see scanned_prose_recovered in the page sidecar"
        )
    if born:
        parts.append(
            f"page(s) {', '.join(str(n) for n in born)}: a born-digital table could not "
            "be verified, so the page's own unverified text layer shipped flagged around "
            "a withheld table -- see scanned_prose_recovered in the page sidecar"
        )
    line_order = UnifiedPipeline._floor_line_order_pages(records)
    if line_order:
        parts.append(
            f"page(s) {', '.join(str(n) for n in line_order)}: the band reading order could "
            "not be confirmed, so the recovered words ship in the order the PDF text layer "
            "stores them -- see floor_line_order_body in audit_log.json"
        )
    return "; ".join(parts) or None


def _scanned_prose_recovered_by_kind(records: list) -> tuple[list[int], list[int]]:
    """#1266 review: the recovered pages split by their OWN banner into (scans, born-digital).

    The kind is read from the shipped bytes' banner (``manifest.prose_recovery_is_born_
    digital``), the same evidence the restore path uses, so a resumed page keeps its kind.
    """
    from socr.core.manifest import prose_recovery_is_born_digital

    scans: list[int] = []
    born: list[int] = []
    for rec in records:
        out = rec.output
        if not out.scanned_prose_recovered:
            continue
        (born if prose_recovery_is_born_digital(out.text or "", out.page_num) else scans).append(
            out.page_num
        )
    return sorted(set(scans)), sorted(set(born))


def _chart_detection_failed_note(state) -> str | None:
    """Document-level one-liner naming pages whose chart routing never resolved.

    Mirrors ``_fabricated_url_note``: a consumer gating on ``metadata.json``
    must see that a page's chart-vs-table routing decision was never made,
    without parsing the full audit log.  Read from the PageState flag rather
    than ``state.events`` because the flag survives resume
    (``_restore_terminal_page_state``) while the events list does not.
    ``None`` on a clean run.
    """
    pages = sorted(
        n for n, p in state.pages.items() if getattr(p, "chart_asset_detection_failed", False)
    )
    if not pages:
        return None
    return (
        f"page(s) {', '.join(str(n) for n in pages)}: "
        "chart eligibility detection failed; page took the non-chart route with "
        "its chart-vs-table routing unresolved (content preserved)"
    )


def _visual_values_split(state) -> tuple[list[int], list[int]]:
    """GH-519/566: (pages whose figure IS in a saved PNG, pages where it is not).

    One derivation for the document note and the CLI summary alike. #566 is
    why: the cubic P2 fix on #565 split the note on ``png_saved`` and left
    the CLI line printing "preserved in the page image only" for every debt
    page, render failures included -- the same false comfort, one surface
    along. Two copies of a sentence drift; one cannot.

    A page that saved its PNG on one event and failed on another counts as
    lost: the harsher sentence wins.
    """
    preserved: set[int] = set()
    lost: set[int] = set()
    for ev in state.events:
        if getattr(ev, "kind", "") != VISUAL_VALUES_NOT_TRANSCRIBED_KIND:
            continue
        data = getattr(ev, "data", None) or {}
        (preserved if data.get("png_saved") else lost).add(ev.page_num)
    preserved -= lost
    return sorted(preserved), sorted(lost)


def _visual_values_not_transcribed_note(state) -> str | None:
    """GH-519: name the pages whose figure text ships only as an image.

    Mirrors ``_chart_detection_failed_note``: a consumer gating on
    ``metadata.json`` must see the debt without opening
    ``audit_log.json``. Read from the audit events rather than a PageState
    flag because this kind is replayed by ``_restore_terminal_page_state``
    (see ``resume_restore_kinds``), so the events are the durable record --
    the flag route is what GH-563 had to undo. ``None`` on a run with no
    chart-asset page.
    """
    preserved, lost = UnifiedPipeline._visual_values_split(state)
    if not preserved and not lost:
        return None

    parts = []
    if preserved:
        parts.append(
            f"page(s) {', '.join(str(n) for n in preserved)}: visual values not "
            "transcribed; in-image text on these figures is preserved in the page image "
            "only (no model read it)"
        )
    if lost:
        # cubic P2 on #565. The debt event fires on the render-failure path
        # too, where NO page PNG was saved -- so "preserved in the page
        # image" is false comfort, and worse than the debt it describes.
        # These pages are already WARNING with a chart_asset_render_failed
        # event; the note must not quietly upgrade them.
        parts.append(
            f"page(s) {', '.join(str(n) for n in lost)}: visual values not "
            "transcribed AND the page image was not saved; in-image text on these "
            "figures is preserved nowhere"
        )
    return "; ".join(parts)


def _unshipped_figure_note(state) -> str | None:
    """#1187: name the pages that named a figure they did not show, and what socr did.

    Same shape and the same reason as ``_visual_values_not_transcribed_note``: a consumer
    gating on ``metadata.json`` must see the debt without opening ``audit_log.json``. Read
    from the audit events, which ``resume_restore_kinds`` replays, so a resumed document
    reports what the first run did; built by ``unshipped_figures.document_note``, which the
    re-finalize tool also calls, so a re-finalized document says what a fresh one would.

    The abstaining kind is deliberately NOT reported: it records that a figure LABEL opened
    a line, no region was located, and the label was not caption-shaped. Nothing was
    withheld and nothing is owed.
    """
    shipped: list[int] = []
    marked: list[int] = []
    skeleton: list[int] = []
    uncaptioned_shipped: list[int] = []
    uncaptioned_lost: list[int] = []
    chart_shipped, chart_lost, placeholder = UnifiedPipeline._presence_pages(state)
    for event in state.events:
        kind = getattr(event, "kind", "")
        page = getattr(event, "page_num", None)
        if page is None or kind not in UNSHIPPED_FIGURE_EVENT_KINDS:
            continue
        # Two independent questions, not one branch: a RENDERED page BOTH ships a crop
        # and is marked, so it belongs in both lists. Round 2 put ``RENDERED_KIND`` into
        # ``MARKED_KINDS`` and left this as an if/elif, which made the second arm
        # unreachable -- a live run then never reported a shipped crop while the tool,
        # whose ``_lane_pages`` asks the two questions separately, reported the same page
        # twice (Argon P1-A, reproduced).
        if kind == UNSHIPPED_FIGURE_RENDERED_KIND:
            shipped.append(int(page))
        if kind in UNSHIPPED_FIGURE_MARKED_KINDS:
            marked.append(int(page))
        if kind == UNSHIPPED_FIGURE_CHART_SKELETON_KIND:
            skeleton.append(int(page))
        if kind == UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND:
            uncaptioned_shipped.append(int(page))
        if kind == UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND:
            uncaptioned_lost.append(int(page))
    return (
        _unshipped_figures.document_note(
            shipped,
            marked,
            skeleton,
            chart_shipped=chart_shipped,
            chart_lost=chart_lost,
            placeholder=placeholder,
            uncaptioned_shipped=uncaptioned_shipped,
            uncaptioned_lost=uncaptioned_lost,
        )
        or None
    )


def _presence_pages(state) -> tuple[list[int], list[int], list[int]]:
    """#1276: ``(chart shipped as an image, chart crop lost, unmatched figure placeholder)``
    pages. One derivation for the document note and the CLI line."""
    by_kind: dict[str, set[int]] = {
        _figure_presence.PRESENCE_SHIPPED_KIND: set(),
        _figure_presence.PRESENCE_RENDER_FAILED_KIND: set(),
        _figure_presence.PLACEHOLDER_KIND: set(),
    }
    for event in state.events:
        page = getattr(event, "page_num", None)
        bucket = by_kind.get(getattr(event, "kind", ""))
        if page is not None and bucket is not None:
            bucket.add(int(page))
    return (
        sorted(by_kind[_figure_presence.PRESENCE_SHIPPED_KIND]),
        sorted(by_kind[_figure_presence.PRESENCE_RENDER_FAILED_KIND]),
        sorted(by_kind[_figure_presence.PLACEHOLDER_KIND]),
    )


def _scanned_figure_split(state, records) -> tuple[list[int], list[int], list[int]]:
    """#1030: (shipped, suppressed, lost) scanned-figure pages, from the FINALISED output.

    The page-loop event only says the image was rendered. Whether it reached the page is
    decided at finalisation (a marker page, an empty page, or a floor image abstains), so
    the report reads the finalised text: ``shipped`` = rendered AND the ref is in the text
    that ships; ``suppressed`` = rendered but not referenced; ``lost`` = render failed.
    The events are the durable record on resume (the kind is replayed); the finalised text
    is the truth about the bytes.
    """
    text_by_page = {r.output.page_num: (r.output.text or "") for r in records}
    shipped: set[int] = set()
    suppressed: set[int] = set()
    lost: set[int] = set()
    for ev in state.events:
        if getattr(ev, "kind", "") != "scanned_figure_asset":
            continue
        data = getattr(ev, "data", None) or {}
        ref = data.get("png_path") or ""
        if not data.get("png_saved"):
            lost.add(ev.page_num)
        elif ref and ref in text_by_page.get(ev.page_num, ""):
            shipped.add(ev.page_num)
        else:
            suppressed.add(ev.page_num)
    shipped -= lost
    suppressed -= lost | shipped
    return sorted(shipped), sorted(suppressed), sorted(lost)


def _scanned_figure_note(state, records) -> str | None:
    """#1030: name the scanned figure pages and what actually shipped. ``None`` if none."""
    shipped, suppressed, lost = UnifiedPipeline._scanned_figure_split(state, records)
    if not (shipped or suppressed or lost):
        return None
    parts = []
    if shipped:
        parts.append(
            f"page(s) {', '.join(str(n) for n in shipped)}: scanned figure page; the page "
            "image ships beside the page text (the scan's layer cannot localize the figure)"
        )
    if suppressed:
        parts.append(
            f"page(s) {', '.join(str(n) for n in suppressed)}: scanned figure page; the "
            "page image was rendered but the page ships without a reference to it"
        )
    if lost:
        parts.append(
            f"page(s) {', '.join(str(n) for n in lost)}: scanned figure page AND the page "
            "image was not saved; the figure is preserved nowhere"
        )
    return "; ".join(parts)


def _unverified_wording_split(
    state, pages: list[int]
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Split TABLE_UNVERIFIED pages into (retryable, not_retryable, unwitnessed, incomplete).

    GH-563: derived from the page's own ``table_ladder_unverified`` events,
    never from in-run PageState flags. #562 used flags, and they did not
    survive a resume -- the sidecar persists ``table_ladder_incomplete`` and
    not those -- so a SKIPPED no-witness page came back with empty flags and
    the note fell through to "retryable on resume". That is the exact empty
    promise #560 was filed against, re-told to the one operator least able
    to check it.

    The events are the durable record: ``_restore_terminal_page_state``
    replays every ``TABLE_LADDER_EVENT_KINDS`` event with its ``data``
    intact, so ``retryable: False`` is present on resume as it was on the
    first run. One source, and the resumed run reads what the original run
    wrote.

    A page with no unverified event at all -- a disposition reached through
    ``best_output.failure_mode`` with no terminal of its own -- keeps the
    retryable wording, which is what it said before any of this.

    GH-581: a page whose only WITNESSED unverified event(s) never latched
    (a binding contradiction, or a rung that answered but was not
    accepted) must not join the retryable sentence either -- that was the
    same empty promise #560 fixed for the no-witness case, told again for
    a different cause. Such a page goes to the new ``not_retryable``
    bucket instead of being silently dropped from the note. Read from the
    event's own ``data["latched"]`` when present (the gate always sets it
    on a ``table_ladder_unverified`` event now) rather than re-deriving
    it, so this can never disagree with the per-table wording that
    emitted it. A pre-GH-581 sidecar has no ``latched`` key at all;
    ``_restore_terminal_page_state`` normalizes such an event to the
    current contract on replay (GH-581 cold review round 6, finding 1),
    so this split never actually sees one in production. The `not
    latch_bits` branch below is kept only as a defensive fallback for a
    terminal emitted by a path genuinely outside both that normalizer
    and the live gate -- it is not a documented, intended behaviour.

    GH-581 cold review round 2, finding 1 / round 3, finding 2: the
    assemble-time completeness backfill (a markdown table block that
    reached assemble with no ladder terminal at all) has its OWN
    semantics -- ``PageState.table_ladder_incomplete`` withholds that
    page's D1b resume skip regardless of ``table_judge_retry_pending``.
    But the backfill event's own ``latched`` now tracks the page's REAL
    latch (round 3, finding 2 fixed the hard-coded ``False``), so a page
    that is both latched (a sibling table's rung was unavailable) AND
    incomplete must not be told about the SAME underlying fact twice --
    once as "retryable" and once as "incomplete". These three buckets
    --``retryable``, ``incomplete``, ``not_retryable`` -- are therefore
    MUTUALLY EXCLUSIVE per page, in that fixed precedence: a genuinely
    latched page is always "retryable" first, whether or not it is also
    incomplete; only an UNLATCHED incomplete page falls to "incomplete";
    only a page that is neither goes to "not_retryable". ``unwitnessed``
    is a separate, orthogonal fact about ONE table that can never be
    retried regardless of the page's own latch, and can still co-occur
    with any of the three (cubic P2 on #562).
    """
    from socr.judge.table_verdict import (
        CAUSE_MISSING_TABLE_TERMINAL,
        TABLE_LADDER_UNVERIFIED_KIND,
    )

    by_page: dict[int, list] = {}
    for ev in state.events:
        if getattr(ev, "kind", "") == TABLE_LADDER_UNVERIFIED_KIND:
            by_page.setdefault(getattr(ev, "page_num", 0), []).append(ev)

    retryable: list[int] = []
    not_retryable: list[int] = []
    unwitnessed: list[int] = []
    incomplete: list[int] = []
    for page_num in pages:
        page_incomplete = bool(getattr(state.pages.get(page_num), "table_ladder_incomplete", False))
        events = by_page.get(page_num) or []
        marked = [(getattr(ev, "data", None) or {}).get("retryable") is False for ev in events]
        if any(marked):
            unwitnessed.append(page_num)
        if not events:
            # No unverified event at all: unchanged fallback, subject to
            # the same precedence as every other page.
            if page_incomplete:
                incomplete.append(page_num)
            else:
                retryable.append(page_num)
            continue
        witnessed = [
            ev
            for ev, unw in zip(events, marked)
            if not unw
            and (getattr(ev, "data", None) or {}).get("cause") != CAUSE_MISSING_TABLE_TERMINAL
        ]
        is_retryable = False
        if witnessed:
            latch_bits = [
                (getattr(ev, "data", None) or {}).get("latched")
                for ev in witnessed
                if "latched" in (getattr(ev, "data", None) or {})
            ]
            is_retryable = not latch_bits or any(latch_bits)
        if is_retryable:
            retryable.append(page_num)
        elif page_incomplete:
            incomplete.append(page_num)
        elif witnessed:
            not_retryable.append(page_num)
        # else: every event on this page was the unwitnessed kind and/or
        # the completeness-backfill kind with an unlatched page and an
        # unset incomplete flag (should not happen -- the backfill always
        # sets the flag alongside its event -- but fails closed to no
        # bucket rather than a wrong one).
    return retryable, not_retryable, unwitnessed, incomplete


def _table_judge_ladder_note(state) -> str | None:
    """GH-353: document-level one-liner naming the table judge ladder terminals.

    Mirrors ``_chart_detection_failed_note``: a consumer gating on
    ``metadata.json`` must see a REJECTED/UNVERIFIED table without parsing
    the full audit log. Uses ``_table_ladder_terminal`` -- the same
    disposition-first, ``best_output.failure_mode``-fallback predicate the
    ``table_rejected_pages``/``table_unverified_pages`` buckets in
    ``_phase_assemble`` use, so the note and the document-status
    aggregation can never disagree about which pages are affected. Names
    both terminal modes by their ``FailureMode`` value so the CLI summary
    (which prints ``result.error`` verbatim) surfaces the exact terminal,
    not a paraphrase. ``None`` on a clean run.
    """
    rejected = sorted(
        n for n, p in state.pages.items() if _table_ladder_terminal(p) == FailureMode.TABLE_REJECTED
    )
    unverified = sorted(
        n
        for n, p in state.pages.items()
        if _table_ladder_terminal(p) == FailureMode.TABLE_UNVERIFIED
    )
    # P1 (owner ruling Q2): the withhold terminal gets its own clause, and
    # it says the thing the other two do not -- the table's BYTES did not
    # ship. A consumer gating on metadata.json must be able to tell "we
    # shipped this table but distrust it" from "we did not ship it".
    withheld = sorted(
        n for n, p in state.pages.items() if _table_ladder_terminal(p) == FailureMode.TABLE_WITHHELD
    )
    if not rejected and not unverified and not withheld:
        return None
    parts = []
    # A withhold the readers did not make: the ladder left the table UNVERIFIED and
    # the PDF's own text layer contradicts it. Named apart, because "the readers
    # rejected it and a blind transcription disagreed" would be false for it.
    contradicted = _native_contradiction_withheld_pages(state)
    bound_wrong = _row_binding_withheld_pages(state)
    withheld_row_binding = [n for n in withheld if n in bound_wrong and n not in contradicted]
    withheld_contradicted = [n for n in withheld if n in contradicted]
    withheld = [n for n in withheld if n not in contradicted and n not in withheld_row_binding]
    if withheld_row_binding:
        parts.append(
            f"page(s) {', '.join(str(n) for n in withheld_row_binding)}: "
            f"{FailureMode.TABLE_WITHHELD.value} (the table's row labels do not bind to the "
            "values on the page's text layer: "
            + "; ".join(f"p{n} {'/'.join(bound_wrong[n])}" for n in withheld_row_binding)
            + "; the table's content was WITHHELD, not shipped)"
        )
    if withheld_contradicted:
        parts.append(
            f"page(s) {', '.join(str(n) for n in withheld_contradicted)}: "
            f"{FailureMode.TABLE_WITHHELD.value} (the ladder could not verify the table "
            "and the PDF's own text contradicts it: "
            + "; ".join(f"p{n} {'/'.join(contradicted[n])}" for n in withheld_contradicted)
            + "; the table's content was WITHHELD, not shipped)"
        )
    if withheld:
        # Name the rung(s) the latch actually recorded (cold review round 1,
        # finding 8) -- never a fixed "adjudicator", which is a guess that is
        # wrong exactly when a sibling table latched on a reader.
        latched_kinds = _latched_rung_kinds(state, withheld)
        latched = any(
            getattr(state.pages.get(n), "table_judge_retry_pending", False) for n in withheld
        )
        if latched_kinds:
            retry_note = (
                f"; rung(s) {', '.join(latched_kinds)} were unavailable, "
                "so this is retryable on resume"
            )
        elif latched:
            retry_note = (
                "; a table-judge rung was unavailable (kind not recorded), "
                "so this is retryable on resume"
            )
        else:
            retry_note = ""
        parts.append(
            f"page(s) {', '.join(str(n) for n in withheld)}: "
            f"{FailureMode.TABLE_WITHHELD.value} (table judge ladder rejected it and a "
            "blind cell transcription read different tokens out of the same cells; "
            f"the table's content was WITHHELD, not shipped{retry_note})"
        )
    if rejected:
        parts.append(
            f"page(s) {', '.join(str(n) for n in rejected)}: "
            f"{FailureMode.TABLE_REJECTED.value} (table judge ladder rejected; "
            "not retryable)"
        )
    # GH-560: a page whose UNVERIFIED terminal came from a table with no
    # witness at all is not retryable -- no rung was ever asked, and a
    # re-run reaches the same empty witness. Split so neither group carries
    # the other's claim. The BUCKET is untouched: this is wording only, and
    # the page is still TABLE_UNVERIFIED for document status.
    retryable, not_retryable, unwitnessed, incomplete = UnifiedPipeline._unverified_wording_split(
        state, unverified
    )
    if retryable:
        parts.append(
            f"page(s) {', '.join(str(n) for n in retryable)}: "
            f"{FailureMode.TABLE_UNVERIFIED.value} (table judge ladder exhausted "
            "without an answer; retryable on resume)"
        )
    if not_retryable:
        # GH-581: a binding contradiction or an unaccepted rung answer,
        # neither of which the P1 latch fires for -- named separately so
        # this sentence never claims a retry that resume will not perform.
        parts.append(
            f"page(s) {', '.join(str(n) for n in not_retryable)}: "
            f"{FailureMode.TABLE_UNVERIFIED.value} (table judge ladder found no "
            "accepted verdict; not retryable)"
        )
    if unwitnessed:
        parts.append(
            f"page(s) {', '.join(str(n) for n in unwitnessed)}: "
            f"{FailureMode.TABLE_UNVERIFIED.value} (no table witness could be "
            "prepared, so no rung ran; not retryable)"
        )
    if incomplete:
        # GH-581 cold review round 2, finding 1: a completeness miss, not
        # a rung outage -- named separately from both the latch-retryable
        # and not-retryable sentences above, because it IS reprocessed,
        # just by a different mechanism (``table_ladder_incomplete``).
        parts.append(
            f"page(s) {', '.join(str(n) for n in incomplete)}: "
            f"{FailureMode.TABLE_UNVERIFIED.value} (a table reached assemble with no "
            "table-judge terminal; will be reprocessed because its terminal is "
            "incomplete)"
        )
    return "; ".join(parts)


def _repetition_truncated_note(events: list) -> str | None:
    """Document-level one-liner naming pages whose tables were truncated.

    Returns ``None`` when no page was affected, so a clean run's error
    surface is left untouched.
    """
    pages = sorted({e.page_num for e in events if e.kind == "table_row_repetition_truncated"})
    if not pages:
        return None
    return f"page(s) {', '.join(str(n) for n in pages)}: degenerate table row repetition truncated"


def _structure_class_floor_note(state: DocumentState, records: list | None = None) -> str | None:
    """GH-317: document-level note for structure-class floor pages.

    ``records``: #713 round 2 (Astra P2). The finalized page records, when
    the caller has them. The predicate below asks PageState whether the
    structure-class branch found no grid winner, and a page-judge-timeout
    page answers yes to that on both of its endings -- so a page whose
    credentialed candidate ACTUALLY SHIPPED was reported at document level
    as "ladder exhausted; fail-closed floor shipped", contradicting the body
    in the same output directory. Document reporting is therefore derived
    from what each page SHIPPED, not from a re-derivation over PageState,
    and the two timeout endings get their own sentences: one page failing
    closed because nothing ever judged it and one shipping flagged under a
    verified credential are different facts, and neither is the ordinary
    "every candidate was refused" floor.

    #714 round 2 adds a fourth sentence on the same principle: a page that
    failed closed because its only corroborating candidate is a text table
    did not exhaust a ladder either, so it is excluded from the exhausted
    sentence and gets its own.

    ``None`` (every pre-#713 caller) keeps the old behaviour exactly.
    """
    try:
        from socr.core.manifest import structure_class_floor_applies

        timeout_floor: set[int] = set()
        credentialed: set[int] = set()
        text_table_floor: set[int] = set()
        for record in records or []:
            mode = getattr(getattr(record, "output", None), "failure_mode", None)
            page_num = getattr(getattr(record, "output", None), "page_num", None)
            if not isinstance(page_num, int):
                continue
            if mode is FailureMode.PAGE_JUDGE_TIMEOUT:
                timeout_floor.add(page_num)
            elif mode is FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED:
                credentialed.add(page_num)
            elif mode is FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE:
                # #714 round 2: same exclusion, same reason as the timeout
                # floor -- this page did not exhaust a ladder either.
                text_table_floor.add(page_num)
        exhausted = sorted(
            page_num
            for page_num, page_state in state.pages.items()
            if structure_class_floor_applies(page_state)
            and page_num not in timeout_floor
            and page_num not in credentialed
            and page_num not in text_table_floor
        )
        parts: list[str] = []
        if exhausted:
            parts.append(
                f"page(s) {', '.join(str(n) for n in exhausted)}: "
                "structure-class ladder exhausted; fail-closed floor shipped "
                "(marker plus page image, native geometry grid withheld)"
            )
        if timeout_floor:
            parts.append(
                f"page(s) {', '.join(str(n) for n in sorted(timeout_floor))}: "
                "the page judge TIMED OUT and no verified table-acceptance "
                "credential vouched for the tables; fail-closed floor shipped "
                "(marker plus page image) — re-run the page with --reprocess"
            )
        if credentialed:
            parts.append(
                f"page(s) {', '.join(str(n) for n in sorted(credentialed))}: "
                "the page judge TIMED OUT; the ladder-accepted reading shipped "
                "FLAGGED under a verified table-acceptance credential — the "
                "tables were accepted, the page-level check is INCOMPLETE"
            )
        if text_table_floor:
            parts.append(
                f"page(s) {', '.join(str(n) for n in sorted(text_table_floor))}: "
                "the only corroborating candidate is a TEXT table (prose cells, no "
                "recurring numeric column lanes) which the numeric-row corroboration "
                "route cannot verify; fail-closed floor shipped (marker plus page "
                "image) — needs a completed page-judge acceptance or a "
                "table-acceptance credential"
            )
        return "; ".join(parts) or None
    except Exception as exc:
        logger.warning("structure-class floor note derivation failed (non-fatal): %s", exc)
        return None
