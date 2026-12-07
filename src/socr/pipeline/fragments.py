"""Page fragment, figure block, rollback, point-repair, and native-table helpers.

W4-03 (T1): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``, which
binds each helper back onto ``UnifiedPipeline`` via ``staticmethod``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.audit_log import VISUAL_VALUES_NOT_TRANSCRIBED_KIND
from socr.core.normalizer import MAX_CONSECUTIVE_IDENTICAL_TABLE_ROWS, collapse_repeated_table_rows
from socr.core.result import FailureMode, FigureInfo, PageOutput, PageStatus
from socr.core.verdict import (
    CONTROL_BYTES_EVENT_DETAIL,
    CONTROL_BYTES_KIND,
    HIDDEN_FOOTNOTE_EVENT_DETAIL,
    HIDDEN_FOOTNOTE_KIND,
)
from socr.judge.table_verdict import ROW_BINDING_EVENT_KINDS
from socr.pipeline._shared import POINT_REPAIR_NOT_SHIPPED, logger
from socr.tables.native_first import MODEL_RETRY_KIND
from socr.tables.ship_gate import SHIP_GATE_KIND

if TYPE_CHECKING:
    from socr.core.state import DocumentState, PageState
    from socr.pipeline.orchestrator import UnifiedPipeline as _UnifiedPipeline

    UnifiedPipeline: type[_UnifiedPipeline]


def rollback_row_binding_page_state(state: DocumentState, page_num: int, ps: PageState) -> None:
    """Drop row-binding events, sidecar entries and marked tables for one page."""
    from socr.judge.table_verdict import (
        REASON_ROW_BINDING_CONTRADICTION,
        TABLE_LADDER_WITHHELD_KIND,
    )

    kinds = ROW_BINDING_EVENT_KINDS

    def _ours(e) -> bool:
        if e.page_num != page_num:
            return False
        if e.kind in kinds:
            return True
        return (
            e.kind == TABLE_LADDER_WITHHELD_KIND
            and (e.data or {}).get("reason") == REASON_ROW_BINDING_CONTRADICTION
        )

    state.events = [e for e in state.events if not _ours(e)]
    _prefix = f"p{page_num}-t"
    ps.row_binding = {k: v for k, v in ps.row_binding.items() if not k.startswith(_prefix)}
    ps.row_binding_contradicted_tables = []
    ps.row_binding_unverifiable_tables = []
    ps.row_binding_table_count = 0
    ps.row_binding_mark_only = False


def rollback_native_cell_page_state(
    state: DocumentState,
    page_num: int,
    ps: PageState,
    *,
    block_count: int,
) -> None:
    """Drop native-cell audit events and sidecar entries for one page (error rollback)."""
    kinds = UnifiedPipeline.native_cell_check_event_kinds()
    state.events = [e for e in state.events if not (e.page_num == page_num and e.kind in kinds)]
    for idx in range(block_count):
        ps.native_cell_binding.pop(f"p{page_num}-t{idx}", None)


def _grid_authored_by_socr(lines: list[str], grid, page_num: int, regions: int) -> bool:
    """True when socr's own chart-derivation block stands above this grid.

    The block ``panel_block`` emits is a real table of counts, so it is a
    FILLED grid on every later crossing. It is recognised by the head line
    socr itself stamps, never by its contents -- a model is perfectly
    entitled to write a table that looks like one.
    """
    from socr.figures.chart_reader import derivation_prefix

    prefixes = tuple(derivation_prefix(page_num, idx) for idx in range(1, regions + 1))
    for index in range(grid.start - 1, -1, -1):
        line = lines[index].strip()
        if not line:
            continue
        return line.startswith(prefixes)
    return False


def _route_page_table_escalation_signal(decision, ladder: list) -> bool:
    """Return route evidence that should join the table score signal.

    ``route_page`` deliberately owns provider/judge escalation, while the
    table lane runs immediately after it.  A native verifier rejection that
    caused another rung to run is therefore useful evidence even when the
    final rung happens to look perfect to the native-text score.  Likewise,
    an exhausted ladder on a table page should get the bounded crop/tool
    opportunity before the later table-judge terminal is produced.

    This reads the route decision and attempt reasons only.  In particular,
    ``PageOutput.audit_passed`` is a winner-selection field, not a routing
    signal, and must not be used here.
    """
    attempts = getattr(decision, "attempts", ())
    if any(
        not attempt.accepted and (attempt.reason or "").startswith("native_table_verifier:")
        for attempt in attempts[:-1]
    ):
        return True
    return bool(ladder) and not decision.accepted and len(attempts) >= len(ladder)


def _mark_escalation_not_received(ps) -> None:
    """GH-851: a page that needed escalation and did not get it ships DEMOTED.

    Reuses the table-ladder's own "needed a verdict, did not get one" state
    instead of inventing a status: ``TABLE_UNVERIFIED`` makes
    ``_apply_ladder_disposition_guard`` demote the FINALIZED copy to WARNING
    (``best_output.audit_passed`` is never flipped in place, which would make
    assemble discard the text), feeds the document status / CLI buckets /
    manifest admission that already read the disposition, and is NOT
    resume-skippable. A stronger terminal (REJECTED / WITHHELD) is kept, but
    ``table_ladder_incomplete`` forfeits its resume-skip exception so the next
    run retries the escalation the page never got.
    """
    if getattr(ps, "table_ladder_disposition", None) is None:
        ps.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED
    ps.table_ladder_incomplete = True
    # Document-scoped resume latch (see ``_resume_skippable``): the per-page
    # ledger above already refuses to skip this page, but the DOCUMENT gate
    # runs first and would skip the whole file as an identical-config partial.
    ps.table_escalation_retry_pending = True


def _clear_fail_closed_flags(state: DocumentState, page_num: int, ps, profile) -> None:
    """Release a fail-closed page once a candidate has measurably improved it.

    ``manifest._winning_page_output`` re-derives the winner from PageState flags,
    not from the text: a page still marked unverifiable ships the
    "[page N failed: unverifiable table]" marker even after its text is fixed,
    so the fragment and the manifest would disagree. Clearing is recorded
    separately because releasing a fail-closed page is a consequential act.
    """
    from socr.core.audit_log import AuditEvent

    cleared = [
        name
        for name in (
            "native_table_structure_failed",
            "native_table_structure_defective",  # GH-151 TICKET-B1
            "native_table_emission_defect",  # GH-226 exact provenance
            "native_table_content_defect",  # GH-303, added by GH-346
            "native_table_header_unattributed",  # GH-200
            "native_table_unverifiable",
            "scanned_table_evidence_failed",
            "scanned_table_no_witness",  # #658: qualifies the flag above
            "scanned_table_withheld_unconfirmed",  # #1203: likewise
            "scanned_table_witness_unverifiable",  # #1270: likewise
        )
        if getattr(ps, name, False)
    ]
    if not cleared:
        return
    for name in cleared:
        # GH-346: the two defect terms are strings and clear to ""; the rest
        # are booleans. native_table_content_defect was added as a sibling
        # of the emission term in GH-303 but never added here, so a
        # recovered page kept empty-table provenance the clear path claimed
        # to have released.
        setattr(
            ps,
            name,
            ""
            if name in ("native_table_emission_defect", "native_table_content_defect")
            else False,
        )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind="table_escalation_recovered_fail_closed",
            engine=profile.engine.value,
            detail=f"cleared {', '.join(cleared)} after a measured improvement",
        )
    )


def _guard_agentic_page_table_repetition(
    state: DocumentState,
    page_num: int,
    page_out: PageOutput,
    is_native: bool = False,
) -> None:
    """Truncate runaway repeated table rows before the provisional flush.

    Placed here rather than in ``OutputNormalizer`` because that runs at the
    engine boundary, before table assembly: on the GH-97 reference run a
    15-character empty row repeated 865 times survived normalization (too
    short for the generic rule's 20-char floor) and reached 867 of the 3177
    lines of the assembled document - 27% of it - with no audit event and no
    doc-level signal.

    Scope is deliberately the agentic path only. The observed runaway, and every
    instance found since, came from the per-page VLM loop. Native page text is
    left to ``OutputNormalizer``'s generic rule because repeated native rows
    can be legitimate content.

    Removal is content-safe: every dropped line is byte-identical to one
    that is kept. The event is recorded unconditionally so the failure is
    visible in ``audit_log.json`` and, via ``_repetition_truncated_note``,
    in the document-level error surface.
    """
    text = page_out.text or ""
    if not text:
        return

    # GH-98: never applied to a character-exact native extraction. The guard
    # exists because a VLM degenerates into repeating a row; that cannot happen
    # when the text came straight from the PDF's own layer. And there the
    # collapse is not safe: #97's guarantee is "no DISTINCT line is lost", which
    # is weaker than "no information is lost" - row multiplicity changes. A
    # wide-format appendix table with five consecutive all-zero rows and no
    # per-row label is legitimate content on a native page, and truncating it to
    # two silently drops three real rows.
    if is_native:
        return

    cleaned, removed = collapse_repeated_table_rows(text)
    if not removed:
        return

    page_out.text = cleaned

    from socr.core.audit_log import AuditEvent

    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind="table_row_repetition_truncated",
            engine=page_out.engine or "",
            detail=(
                f"dropped {removed} consecutive duplicate table row(s); "
                f"kept at most {MAX_CONSECUTIVE_IDENTICAL_TABLE_ROWS} copies"
            ),
            data={"rows_removed": removed},
        )
    )


def _boundary_word_key(word) -> tuple[str, tuple[float, float, float, float]] | None:
    """Identity key for a boundary word: (text, bbox), rounded to kill
    float-repr noise across two independent extractions of the same PDF.
    ``None`` for a malformed entry (either a raw word tuple with fewer
    than 5 fields, or a persisted ``{"text": ..., "bbox": [...]}`` dict
    missing either key) -- never a false match on absence.
    """
    if isinstance(word, dict):
        text = word.get("text")
        bbox = word.get("bbox")
    elif len(word) > 4:
        text = word[4]
        bbox = word[:4]
    else:
        return None
    if text is None or bbox is None or len(bbox) != 4:
        return None
    try:
        return str(text), tuple(round(float(v), 3) for v in bbox)
    except (TypeError, ValueError):
        return None


def _repairs_ship(reps: list[dict], out: PageOutput | None, block_lines: list[str]) -> bool:
    """#1282: does *out*, the output that ships, carry these repairs?  Two conditions, both
    required.  IDENTITY: *out* descends from the reading whose bytes were repaired
    (``PageOutput.point_repaired``), so an older attempt, a native body or a floor never
    qualifies, whatever it prints.  BYTES: every ``row_after`` is a line of the table's block,
    so a guard that rewrote the table after the repair (a withhold, an emission floor) drops it."""
    return bool(
        reps
        and out is not None
        and getattr(out, "point_repaired", False)
        and all(r["row_after"] in block_lines for r in reps)
    )


def _shipped_repairs(ps: PageState, out: PageOutput | None) -> dict:
    """The part of ``ps.point_repairs`` that the output *out* carries (``_repairs_ship``),
    by the same-index table block of its text."""
    from socr.tables.reconcile import find_table_blocks

    text = (out.text if out is not None else "") or ""
    lines = text.splitlines()
    blocks = find_table_blocks(text)
    kept: dict = {}
    for table_id, reps in ps.point_repairs.items():
        try:
            idx = int(table_id.rsplit("-t", 1)[1])
        except (IndexError, ValueError):
            continue
        if idx >= len(blocks):
            continue
        if UnifiedPipeline._repairs_ship(reps, out, lines[blocks[idx].start : blocks[idx].end + 1]):
            kept[table_id] = reps
    return kept


def _forget_point_repairs(ps: PageState, kept: dict) -> None:
    """Drop the evidence of every repair not in *kept* from the page's row-binding records.  A
    table the check recorded UNVERIFIABLE only because of its repair keeps that outcome (its
    bytes did not ship, nothing says it is bound), now with a named reason instead of an
    empty record."""
    for table_id, record in ps.row_binding.items():
        if table_id in kept or not isinstance(record, dict):
            continue
        if record.pop("repairs", None) and not record.get("error"):
            record["error"] = POINT_REPAIR_NOT_SHIPPED
    ps.point_repairs = dict(kept)


def _doubted_cell_refs(result) -> list[str]:
    """The cell references the READERS themselves named, in order.

    Q1 reads the two low-confidence PASSes' ``doubts`` (the PASS-legal,
    value-free field the verdict schema gained for exactly this); Q2 reads
    the FAIL verdicts' ``findings[].where``. Fails closed for the WHOLE
    result: if any FAIL verdict has no findings, or any finding/doubt is
    empty or does not parse under the canonical cell-ref grammar (e.g.
    ``NOT_A_TABLE``, ``"last two rows"``), returns ``[]`` so blind cell
    transcription cannot clear the table on a subset of checkable cells.
    """
    from socr.judge.table_verdict import parse_cell_ref

    refs: list[str] = []
    for rr in getattr(result, "rung_results", []) or []:
        verdict = getattr(rr, "verdict", None)
        if verdict is None:
            continue
        doubts = list(getattr(verdict, "doubts", []) or [])
        findings = list(getattr(verdict, "findings", []) or [])
        if getattr(verdict, "verdict", None) == "FAIL" and not findings:
            return []
        candidates: list[str] = []
        for doubt in doubts:
            if not doubt:
                return []
            candidates.append(doubt)
        for finding in findings:
            where = getattr(finding, "where", None)
            if not where:
                return []
            candidates.append(where)
        for candidate in candidates:
            try:
                parse_cell_ref(candidate)
            except (ValueError, TypeError):
                return []
            if candidate not in refs:
                refs.append(candidate)
    return refs


def _address_adjudication_items(page, region, binding):
    """Prove both ordinal prefixes before attaching any recovery address.

    Native contradiction boxes are audit evidence only. Each native row
    instead occupies the band of its own word boxes, as in C1's reference
    computation. Limits split the whitespace to adjacent bands in half.
    """
    from socr.tables.adjudication import adjudication_text_lines, items_from_binding
    from socr.tables.locate import (
        band_index_for,
        label_column_edge,
        ordinal_origin,
        row_bands,
    )

    origin = ordinal_origin(page, region)
    bands = [b for b in row_bands(page, region) if origin is not None and b.y0 >= origin]
    edge = label_column_edge(page, region)
    lines = adjudication_text_lines(page, region)
    native = binding.native_rows
    inverse = {v: k for k, v in binding.row_binding.items()}

    def band_of(index):
        row = native[index]
        boxes = ([row.label_bbox] if row.label_bbox else []) + list(row.lane_bboxes.values())
        if not boxes:
            return None
        midpoint = (min(box[1] for box in boxes) + max(box[3] for box in boxes)) / 2
        return band_index_for(bands, midpoint)

    def address(item):
        if item.kind != "row_label":
            return None, f"no column correspondence for {item.kind}"
        if origin is None:
            return None, "no origin (no second rule group)"
        if edge is None or edge <= region[0]:
            return None, "no column edge"
        candidates = [k for k, row in enumerate(native) if tuple(row.row_path) == item.row_path]
        if len(candidates) != 1:
            return None, f"native row for row_path not unique ({len(candidates)})"
        i = candidates[0]
        for k in range(i + 1):
            if band_of(k) != k:
                return None, f"native chain breaks at native row {k} (band {band_of(k)})"
        if i not in inverse:
            return None, "disputed native row not bound to a model row"
        j = inverse[i]
        if j != i:
            return None, f"model index {j} != band {i}"
        for k in range(j + 1):
            if k not in binding.row_binding or band_of(binding.row_binding[k]) != k:
                return None, f"model chain breaks at model row {k}"
        ambiguous = [k for k in range(i + 1) if bands[k].ambiguity]
        if ambiguous:
            return None, f"prefix crosses ambiguous band(s) {ambiguous}"
        band = bands[i]
        in_band = sorted(
            (line for line in lines if band.y0 <= line["baseline"] <= band.y1),
            key=lambda line: line["x0"],
        )
        if not in_band or in_band[0]["x1"] > edge or (len(in_band) > 1 and in_band[1]["x0"] < edge):
            return None, "column test: leftmost line crosses R or second line starts before R"
        return i, None

    items = []
    limits = {}
    for item in items_from_binding(binding):
        index, reason = address(item)
        if reason is not None:
            items.append(replace(item, abstain_reason=reason))
            continue
        band = bands[index]
        bbox = (region[0], band.y0, edge, band.y1)
        limits[bbox] = (
            region[0],
            (bands[index - 1].y1 + band.y0) / 2 if index else origin,
            edge,
            (band.y1 + bands[index + 1].y0) / 2 if index + 1 < len(bands) else region[3],
        )
        source = (
            f"(i,j,b)=({index},{index},{index}) "
            f"cell=({region[0]:.1f},{band.y0:.1f},{edge:.1f},{band.y1:.1f})"
        )
        items.append(replace(item, cell_bbox=bbox, address_source=source))
    return tuple(items), limits


def _drop_presence_record(state: DocumentState, page_num: int, ps, recorded: str) -> None:
    """Remove what a superseded render failure left: its event, the #1174 lines its partial
    crops wrote, the located-labels and the refs. One page, one answer."""
    state.events[:] = [
        e
        for e in state.events
        if not (
            getattr(e, "page_num", None) == page_num
            and (
                e.kind == recorded
                or (
                    e.kind == VISUAL_VALUES_NOT_TRANSCRIBED_KIND
                    and getattr(e, "engine", "") == "figure_presence"
                )
            )
        )
    ]
    ps.unshipped_figure_refs = []
    ps.unshipped_figure_unlocated = []


def _record_native_ship_gate(state: DocumentState, page_num: int, plan) -> None:
    """GH-916: record why a grid that exact-passed was deferred, if the gate said so."""
    faults = tuple(getattr(plan, "faults", ()) or ())
    if not faults:
        return
    from socr.core.audit_log import AuditEvent

    names = sorted({str(f.get("predicate", "")) for f in faults})
    logger.warning(
        "native table ship gate deferred p%d (%s); page stays on route_page", page_num, names
    )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind=SHIP_GATE_KIND,
            engine="native",
            detail=(
                "native grid exact-passed the verifier but the ship gate (GH-916) "
                f"found {', '.join(names)}; deferred to normal routing. "
                + "; ".join(str(f.get("detail", "")) for f in faults[:3])
            ),
            data={"predicates": names, "faults": [dict(f) for f in faults]},
        )
    )


def _record_rotated_quarantine(state: DocumentState, page_num: int) -> None:
    """GH-917: record that a rotated grid exact-passed and was quarantined."""
    from socr.core.audit_log import AuditEvent
    from socr.tables.native_first import ROTATED_QUARANTINE_KIND

    logger.warning(
        "rotated native grid exact-passed but was quarantined (GH-917) on p%d; "
        "page stays on route_page",
        page_num,
    )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind=ROTATED_QUARANTINE_KIND,
            engine="native",
            detail=(
                "rotated native grid exact-passed but was quarantined "
                "(GH-917, GH-916); deferred to normal routing"
            ),
        )
    )


def _read_page_words(
    pdf_path: Path, page_num: int, *, open_pdf, line_directions_for_page
) -> tuple[list, object]:
    """``(words, line_dirs)`` of one page's text layer.

    Raises when the PDF or page cannot be read; each caller keeps its own
    ``except`` and log text. The callers import ``open_pdf`` and
    ``line_directions_for_page`` BEFORE their ``try``, as the pre-refactor code did,
    so an import failure still propagates instead of reading as an unreadable text
    layer. ``line_directions_for_page`` never raises (GH-917): a failed extraction
    travels as a fault the gate DEFERs on, so it must not inherit a caller's REFUSE.
    """
    with open_pdf(pdf_path) as doc:
        page = doc[page_num - 1]
        return list(page.get_text("words")), line_directions_for_page(page)


def _refresh_native_table_identities(ps: PageState, markdown: str) -> None:
    """Re-key region identities to the repaired grid when the counts match.

    D3's regional splice requires a 1:1 identity. A count mismatch leaves
    the previous identities in place so that splice fails closed.
    """
    from socr.tables.reconcile import find_table_blocks, table_grid_identity

    region_count = int(getattr(ps, "native_table_region_count", 0) or 0)
    blocks = find_table_blocks(markdown)
    if region_count and len(blocks) == region_count:
        ps.native_table_region_identities = [table_grid_identity(block.grid) for block in blocks]


def _lift_native_table_refusal(
    ps: PageState, page_num: int, prior: dict | None, figures_dir: Path | None
) -> None:
    """#1253 B3: an ACCEPTED model reading retires the refusal that handed the page to it.

    ``_refuse_native_table_first`` set the floor flags so that a reading that is not
    accepted ends as the failed-table marker. An accepted reading is a normal model page:
    left set, those flags put it in ``d3_floor_pages`` (a false ``table_region_unverifiable``
    event, a red CLI line, a distrusted table, a document error) and the floor picture
    suppresses the scanned-figure lane. The flags go back to what they were before the
    refusal; a page the refusal did not touch keeps what it had.
    """
    if prior is None:
        return
    ps.native_table_structure_failed = prior["native_table_structure_failed"]
    ps.native_table_unverifiable = prior["native_table_unverifiable"]
    ps.native_table_unverifiable_ordinals = list(prior["native_table_unverifiable_ordinals"])
    if not prior["d3_floor_png_ref"] and getattr(ps, "d3_floor_png_ref", ""):
        ps.d3_floor_png_ref = ""
        if figures_dir is not None:
            try:
                (figures_dir / f"failed_table_p{page_num}.png").unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("p%d: floor picture not removed (%s)", page_num, exc)


def _restate_native_table_model_retry(state: DocumentState, record) -> None:
    """#1253 B3: bring the page's retry event in line with the final bodies.

    The loop records the outcome before assemble's final-body table guard, which can turn
    an accepted reading into a failure marker. The event is edited, not rebuilt: a page
    restored from a terminal sidecar has no attempts to rebuild it from, and its event is
    already the record of what was done.
    """
    page_num = record.output.page_num
    for ev in state.events:
        if getattr(ev, "page_num", None) != page_num or ev.kind != MODEL_RETRY_KIND:
            continue
        data = ev.data
        data["ending"] = record.disposition.ending.value
        data["primary_reason"] = record.disposition.primary_reason.value
        data["selection_provenance"] = record.selection_provenance.value
        if data.get("accepted") and record.output.status is PageStatus.ERROR:
            data["accepted"] = False
            data["why_not_accepted"] = (
                f"the reading shipped as a failure marker ({record.output.failure_mode.value})"
            )
            ev.detail = (
                f"refused native table ({data.get('reason', '')}) was handed to the model "
                f"ladder: reading not accepted ({data['why_not_accepted']}); "
                "the failed-table floor ships"
            )


def _record_native_table_model_retry(
    state: DocumentState, page_num: int, ps: PageState, record
) -> None:
    """#1253 B3: one record per retried page: the attempt, whether it was accepted, why not.

    ``accepted`` is true only when the page ships a non-native reading the ladder
    accepted (selection took ``PASSING_BEST_OUTPUT``). Anything else, including a
    rejected model reading, ships the failed-table floor. ``shipped_refused_native_grid``
    is the P0-1 tripwire: it is true only if selection fell to a native ending, which the
    refusal flags are there to prevent.
    """
    from socr.core.audit_log import AuditEvent
    from socr.core.manifest import SelectionProvenance

    # One record per page: a later call (assemble, with the final bodies) replaces the
    # loop-time one rather than adding a second.
    state.events[:] = [
        ev
        for ev in state.events
        if not (getattr(ev, "page_num", None) == page_num and ev.kind == MODEL_RETRY_KIND)
    ]
    model_attempts = [
        a
        for a in ps.attempts
        if (a.engine or "") and not (a.engine or "").startswith(("native", "chart_asset"))
    ]
    winner = ps.best_output
    provenance = record.selection_provenance
    # What SHIPS decides it: a reading the ladder accepted that a later gate withheld
    # (row binding, the final-body table guard) ships a failure marker, an ERROR page.
    accepted = (
        provenance is SelectionProvenance.PASSING_BEST_OUTPUT
        and record.output.status is not PageStatus.ERROR
        and winner is not None
        and not (winner.engine or "").startswith(("native", "chart_asset"))
        and bool(winner.audit_passed)
    )
    shipped_native = provenance in (
        SelectionProvenance.NATIVE_FALLBACK,
        SelectionProvenance.NATIVE_CLEAN,
    )
    why = ""
    if not accepted:
        why = (
            (getattr(winner, "judge_reason", "") or "")
            or (getattr(winner, "rejection_class", "") or "")
            or ("no model reading was produced" if not model_attempts else "not accepted")
        )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind=MODEL_RETRY_KIND,
            engine=(model_attempts[-1].engine if model_attempts else "") or "",
            detail=(
                f"refused native table ({ps.native_table_model_retry}) was handed to the "
                "model ladder: "
                + (
                    "reading accepted"
                    if accepted
                    else f"reading not accepted ({why}); the failed-table floor ships"
                )
            ),
            data={
                "reason": ps.native_table_model_retry,
                "attempted": bool(model_attempts),
                "accepted": accepted,
                "why_not_accepted": why,
                "model_attempts": len(model_attempts),
                "selection_provenance": provenance.value,
                "ending": record.disposition.ending.value,
                "primary_reason": record.disposition.primary_reason.value,
                "shipped_refused_native_grid": shipped_native,
            },
        )
    )


def _record_damaged_layer_events(state: DocumentState, page_num: int, ps, winning_out) -> None:
    """#1306: one aggregated control-byte event per page and one event per hidden footnote stripped.

    Called by every sidecar flush, so an event equal to one the page already has is not
    added again. A page restored on resume carries none of the guard's page state and
    adds nothing; its events come back from the sidecar (``_RESUME_REPLAYED``).
    """
    if ps is None or winning_out is None:
        return
    import json

    from socr.core.audit_log import AuditEvent
    from socr.core.damaged_layer import REPLACEMENT_CHAR
    from socr.core.manifest import engine_ships_native_text

    wanted: list[tuple[str, str, dict]] = []
    controls = getattr(ps, "control_bytes_replaced", None) or {}
    if controls and REPLACEMENT_CHAR in (winning_out.text or ""):
        wanted.append(
            (
                CONTROL_BYTES_KIND,
                CONTROL_BYTES_EVENT_DETAIL,
                {"page": page_num, "count": sum(controls.values()), "codes": dict(controls)},
            )
        )
    if engine_ships_native_text(winning_out.engine):
        for stripped in getattr(ps, "hidden_footnotes_stripped", None) or []:
            wanted.append(
                (
                    HIDDEN_FOOTNOTE_KIND,
                    HIDDEN_FOOTNOTE_EVENT_DETAIL,
                    {"page": page_num, **stripped},
                )
            )
    have = {
        (ev.kind, json.dumps(ev.data or {}, sort_keys=True))
        for ev in state.events
        if ev.page_num == page_num and ev.kind in (CONTROL_BYTES_KIND, HIDDEN_FOOTNOTE_KIND)
    }
    for kind, detail, data in wanted:
        if (kind, json.dumps(data, sort_keys=True)) in have:
            continue
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=kind,
                engine=winning_out.engine or "",
                detail=detail,
                data=data,
            )
        )


def _get_page_context(state: DocumentState, page_num: int) -> str:
    """Get text context from a page for figure description."""
    page_state = state.pages.get(page_num)
    if page_state and page_state.best_output:
        return (page_state.best_output.text or "")[:500]

    # Fall back to whole-doc attempts — extract a rough slice
    for attempt in state.whole_doc_attempts:
        if attempt.text:
            return attempt.text[:500]
    return ""


def _figure_ref_for(figures_fig, doc_dir: Path) -> str:
    """The markdown image target this figure is embedded under.

    One definition, used BOTH to write a block and (#1192) to recognise a block that is
    already there on a page restored from the ledger. Two spellings of this path could
    drift, and a drift would make the recognition silently fail and duplicate the
    block again -- which is the defect that guard exists to stop.
    """
    try:
        return str(Path(str(figures_fig.image_path)).relative_to(doc_dir))
    except ValueError:
        return Path(str(figures_fig.image_path)).name


def _build_figure_blocks(
    figures: list[FigureInfo],
    doc_dir: Path,
) -> str:
    """Build markdown figure blocks for embedding.

    Each block looks like::

        **Figure N** (page P): [description]

        ![Figure N](figures/figure_N_pageP.png)
    """
    blocks = []
    for fig in figures:
        if not fig.image_path:
            continue
        rel_path = UnifiedPipeline._figure_ref_for(fig, doc_dir)

        header = f"**Figure {fig.figure_num}** (page {fig.page_num})"
        if fig.description:
            header += f": {fig.description}"

        block = f"{header}\n\n![Figure {fig.figure_num}]({rel_path})"
        blocks.append(block)

    return "\n\n".join(blocks)
