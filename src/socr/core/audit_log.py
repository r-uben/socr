"""Durable per-run audit log of *interesting* OCR events.

The pipeline takes several quality interventions that, until now, surfaced only to
the console and (opt-in) the replay manifest: a Gemini RECITATION refusal escalated
to an open model, a hard-page judge rejecting a page, a dual-pass table patch. A
batch run over a real corpus is uninspectable without a persistent record of these
- you cannot see *what* was patched, or whether the judge fired noisily.

This module collects those events into ``audit_log.json`` next to the output, every
run. Two sources, merged:

1. **Appended at the source** (``DocumentState.events``) - the semantic verdicts
   that carry rich detail the state can't reconstruct: judge rejections (the
   issues the model named) and dual-pass reconciliations (the exact changed cells).
2. **Derived from attempts** - escalations are unambiguous ``FailureMode`` enums on
   the per-page attempt list, so they are recomputed here rather than threaded
   through every phase. RECITATION recovery is the headline case.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from socr.core.result import FailureMode

# Failure modes that mean "this attempt was refused/garbled and a later engine had
# to take over" - the escalations worth recording. RECITATION (Gemini copyright
# filter) is the one the owner most needs visibility into; the rest round out the
# picture of where the cheap engines fell down.
_ESCALATION_MODES = {
    FailureMode.RECITATION,
    FailureMode.HALLUCINATION,
    FailureMode.TRUNCATED,
    FailureMode.GARBAGE,
    FailureMode.REFUSAL,
    FailureMode.NATIVE_TABLE_STRUCTURE_FAILED,
    # #658: these attempts were refused by the source-evidence gate and handed
    # to the next engine exactly as before -- they were recorded here under
    # HALLUCINATION until the no-witness ending got its own mode, and dropping
    # them now would quietly shrink the escalation record.
    FailureMode.NO_WITNESS_BACKEND,
    # #1270: the other two source-evidence endings, split off HALLUCINATION. Same attempts,
    # same escalation, new recorded cause; dropping them would shrink the record.
    FailureMode.WITNESS_DISAGREES,
    FailureMode.TABLE_UNVERIFIED_WITNESS,
}


#: GH-519: the chart-asset lane's debt, said outright and addressable.
#:
#: The lane preserves a figure page's native prose and its page PNG, and the
#: existing ``chart_asset_page`` event says in prose that data values are not
#: transcribed. A figure with in-image text -- axis labels, a legend, an
#: embedded table -- ships that text nowhere in the markdown, and nothing
#: counted how often that happened. ``docs/log/2026-09-02_p4-structure-lane-
#: design.md`` section 7 (Q3) ruled that figures are done for preservation, not
#: for machine-readable extraction, and that the debt must be VISIBLE rather
#: than buried.
#:
#: A kind of its own, rather than more prose inside ``chart_asset_page``,
#: because a consumer counting the debt should not have to parse a sentence.
VISUAL_VALUES_NOT_TRANSCRIBED_KIND = "visual_values_not_transcribed"

#: A provider answered a page with no text (Gemini: HTTP 200, empty candidate).
#: One event per empty answer, so the run summary's count is the number of empty
#: calls, not of pages. ``data["retried"]`` says whether a second call followed.
PROVIDER_EMPTY_RESPONSE_KIND = "provider_empty_response"

#: Gemini paid OCR disabled for the remainder of the run (spending cap / quota exhausted).
PAID_DISABLED_KIND = "paid_disabled"

#: ``--retry-failed-pages``: a page that failed its first pass was run once more
#: in the same run, ladder reversed. ``data`` holds the first attempt and the outcome.
PAGE_RETRY_KIND = "page_retry"


@dataclass
class AuditEvent:
    """One notable event during a run.

    ``kind`` is a stable machine token (``recitation_escalation``,
    ``judge_reject``, ``dualpass_patch``, ``dualpass_flag``, ``escalation``).
    ``detail`` is a human one-liner; ``data`` holds structured extras (changed
    cells, named issues) for batch analysis.
    """

    page_num: int
    kind: str
    engine: str = ""
    detail: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunAudit:
    pdf_filename: str
    events: list[AuditEvent] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {
            "pdf_filename": self.pdf_filename,
            "event_count": len(self.events),
            "counts": self.counts(),
            "events": [e.to_dict() for e in self.events],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def summary_line(self) -> str:
        """One-line console summary, or '' when nothing notable happened."""
        if not self.events:
            return ""
        parts = [f"{n} {kind}" for kind, n in sorted(self.counts().items())]
        return ", ".join(parts)


#: The order a page's events are listed in (``derive_audit``); kinds absent here rank 9.
_EVENT_RANK: dict[str, int] = {
    "recitation_escalation": 0,
    "escalation": 1,
    "judge_reject": 2,
    "dualpass_patch": 3,
    "dualpass_flag": 3,
    "table_value_drift_unadjudicated": 4,
    "table_region_geometry_hard_fail": 4,
    "chart_math_arbitration": 4,
    # GH-271: region evidence/candidate first, final shipped-warning
    # disposition second.
    "corrupt_math_region_recovery": 4,
    # #263: analyze-time detection AND disposition in one -- unlike the
    # TR-3 pair above there is no second kind, because this flag always
    # acts (the page is routed to OCR and refuses to ship its fragments).
    "rotated_text_shredded": 4,
    "table_region_unverifiable": 5,
    # #262: the D3 disposition's sibling -- same phase, opposite outcome
    # (a model grid superseded the floor). Ranked explicitly rather than
    # falling into the default 9, so a page's story still reads in order.
    "d3_floor_model_table_kept": 5,
    "flagged_model_table_kept": 6,
    "native_fallback": 6,
    "corrupt_math_hybrid_shipped": 6,
    # S1/P2 (#269/#317): same disposition rank as the two above -- a
    # structure-class page's winner is a kept-but-unverified model grid or
    # a fail-closed floor, either way the last word on its table content.
    "structure_class_model_table_kept": 6,
    "structure_class_ladder_exhausted_floor": 6,
    # TICKET-A1b (#634): same phase/rank as the two lines above -- one
    # more shape of "the structure-class winner-selection story for this
    # page", either the row-corroborated candidate that shipped or the
    # ladder-accepted candidate the floor overrode anyway.
    "structure_class_row_corroborated": 6,
    # TICKET-A2 (#645): same phase/rank as the row-corroboration line
    # above -- one more shape of the S1 winner-selection story, a
    # candidate dropped from consideration because it ends mid-emission
    # while another candidate for the page does not.
    "candidate_truncated": 6,
    "structure_floor_overrode_ladder": 6,
    # #1027: a disposition of the same rank as the other fail-closed floors above.
    "invisible_scan_unread": 6,
    # #1030: a scanned figure page's image asset; same rank as the other dispositions.
    "scanned_figure_asset": 6,
    "page_failed": 7,
}


def event_rank(kind: str) -> int:
    """The sort rank ``derive_audit`` gives *kind* (9 when unlisted)."""
    return _EVENT_RANK.get(kind, 9)


def build_run_audit(state) -> RunAudit:
    """Derive a ``RunAudit`` from a completed ``DocumentState``.

    Merges events appended at the source (``state.events``) with escalations
    recomputed from each page's attempt list, then orders by page then phase.
    """
    from socr.core.tables_trust import is_active_table_resolver

    rank = _EVENT_RANK
    source_events: list[AuditEvent] = list(getattr(state, "events", []))
    page_epoch: dict[int, int] = {}
    tagged: list[tuple[tuple[int, int, int, int], AuditEvent]] = []
    # Preserve per-page chronology across active table-trust resolvers (both
    # whole-page and per-table, since a per-table distrust event emitted after a
    # per-table resolver must stay ordered after it, while page-scoped dedup
    # only resets on whole-page resolvers): events before a resolver sort by
    # phase rank within that epoch, the resolver closes the epoch, and events
    # after it land in the next epoch so a lower rank (e.g. rank 6) emitted
    # AFTER a rank-9 resolver is never sorted before it and falsely cleared.
    for ev in source_events:
        ep = page_epoch.get(ev.page_num, 0)
        resolves_page, resolves_table = is_active_table_resolver(ev)
        if resolves_page or resolves_table:
            tagged.append(((ev.page_num, ep, 1, rank.get(ev.kind, 9)), ev))
            page_epoch[ev.page_num] = ep + 1
        else:
            tagged.append(((ev.page_num, ep, 0, rank.get(ev.kind, 9)), ev))

    for ev in _derive_escalations(state):
        tagged.append(((ev.page_num, 0, 0, rank.get(ev.kind, 9)), ev))
    for ev in _derive_structure_floor_overrides(state):
        tagged.append(((ev.page_num, page_epoch.get(ev.page_num, 0), 0, rank.get(ev.kind, 9)), ev))

    tagged.sort(key=lambda item: item[0])
    return RunAudit(pdf_filename=state.handle.filename, events=[ev for _, ev in tagged])


def _derive_escalations(state) -> list[AuditEvent]:
    """One event per page attempt that failed in a way that forced a handoff.

    An attempt counts as an escalation only if a *later* attempt exists for the
    same page (something took over). RECITATION is called out by its own kind so
    it is trivially greppable across a batch.
    """
    out: list[AuditEvent] = []
    pages = getattr(state, "pages", None) or {}
    for page_num in sorted(pages):
        attempts = pages[page_num].attempts
        for i, a in enumerate(attempts):
            if a.failure_mode not in _ESCALATION_MODES:
                continue
            # GH-34: only count a successor as a real recovery if it produced
            # usable text.  An empty successor is not a recovery — it should
            # never generate a misleading recovered_by event.
            next_attempt = attempts[i + 1] if i + 1 < len(attempts) else None
            if not next_attempt or not (next_attempt.text and next_attempt.text.strip()):
                continue  # nothing usable recovered it; not an escalation
            took_over = next_attempt.engine
            kind = (
                "recitation_escalation"
                if a.failure_mode == FailureMode.RECITATION
                else "escalation"
            )
            detail = f"{a.engine} {a.failure_mode.value} -> {took_over}"
            out.append(
                AuditEvent(
                    page_num=page_num,
                    kind=kind,
                    engine=a.engine,
                    detail=detail,
                    data={"failure_mode": a.failure_mode.value, "recovered_by": took_over},
                )
            )
    return out


def _derive_structure_floor_overrides(state) -> list[AuditEvent]:
    """TICKET-A1b (#634): generalises #589 (option c).

    A per-table judge-ladder ACCEPT (``TABLE_LADDER_ACCEPTED_KIND``, appended
    at the source in ``state.events`` from ``_phase_agentic``) is a verdict
    about that table's own content, entirely independent of S1's
    grid-authorship/corroboration selection. A page can therefore end up
    with an accepted table AND still have its structure-class floor apply
    (``manifest.structure_class_floor_applies`` -- true only when
    ``structure_class_grid_winner`` itself, corroboration fallback included,
    found nothing to ship): the accepted table was never in the grid-shaped
    candidate pool at all (an OCR rung the ladder scored on its OWN text
    reconstruction, not on the grid-authored markdown attempts S1 chooses
    between), or corroboration's stricter ordered-row check still rejected
    it. Derived here (not appended at the selection site in ``manifest.py``)
    for the same reason ``_derive_escalations`` is derived rather than
    threaded through every phase: the two facts it compares -- "ladder
    accepted a table here" and "the floor still applies here" -- are each
    already unambiguous and available on ``state`` without a new mutation
    point, so recomputing them here cannot drift from either source of
    truth.
    """
    from socr.core.audit_kinds import TABLE_LADDER_ACCEPTED_KIND
    from socr.core.manifest import structure_class_floor_applies

    accepted_pages: set[int] = {
        e.page_num
        for e in getattr(state, "events", []) or []
        if getattr(e, "kind", "") == TABLE_LADDER_ACCEPTED_KIND
    }
    out: list[AuditEvent] = []
    pages = getattr(state, "pages", None) or {}
    for page_num in sorted(accepted_pages):
        p = pages.get(page_num)
        if p is None or not structure_class_floor_applies(p):
            continue
        out.append(
            AuditEvent(
                page_num=page_num,
                kind="structure_floor_overrode_ladder",
                detail=(
                    "judge ladder accepted a table on this page, but the "
                    "structure-class floor still discarded every candidate "
                    "and shipped the fail-closed marker instead"
                ),
            )
        )
    return out
