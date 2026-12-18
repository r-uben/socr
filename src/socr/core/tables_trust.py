"""GH-95: consumer-visible table distrust.

Dual-pass and the native table verifier already *detect* untrusted tables and
record them in ``audit_log.json``. Flag-only-by-default is a defensible *write*
policy (a sloppy auto-edit on a citation corpus is worse than a flag), but it is
a bad *read* policy when the durable artifacts hide the flags: on the reference
run the assembled markdown looked like clean prose and tables while 19 pages
carried table flags, and ``metadata.json`` named exactly one page.

This module derives a compact ``tables_trust.json`` from the same events, so a
downstream consumer can gate on table trust by reading one small file instead of
parsing the full audit log.

Deliberately **read-only over the audit events**: it changes no OCR output and no
write policy. Enabling ``--auto-patch-tables`` remains a separate, opt-in
decision.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from socr.core.audit_kinds import (
    CAUSE_DETAIL_PHRASES,
    CAUSE_UNKNOWN,
    NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
    NATIVE_CELL_CHECK_CONTRADICTED_KIND,
    NATIVE_CELL_CHECK_SKIPPED_KIND,
    QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
    TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    TABLE_LADDER_ACCEPTED_KIND,
    TABLE_LADDER_REJECTED_KIND,
    TABLE_LADDER_UNVERIFIED_KIND,
    TABLE_LADDER_WITHHELD_KIND,
    TABLE_ROW_BINDING_CONTRADICTED_KIND,
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
)
from socr.tables.ditto import DITTO_UNRESOLVED_KIND
from socr.tables.reconcile import PATCH_ELIGIBLE_NOTE
from socr.tables.source_evidence import LABEL_UNVERIFIED_KIND

# Audit kinds that mean "the digits in this page's table(s) may be wrong".
#
# Included are detections that were *surfaced but not resolved* — the page still
# ships a table a consumer might read as authoritative.
#
# Deliberately excluded:
#   - ``native_table_verifier_exact_pass``  — a pass, not a distrust signal.
#   - ``dualpass_patched`` / ``table_header_repair`` — the disagreement was
#     resolved, so the shipped table is the corrected one.
#   - ``page_failed`` — not table-specific, and already surfaced at document
#     level via ``LOST_CONTENT_NOTE``. Table pages that fail closed carry
#     ``table_region_unverifiable`` as well, so they are still captured here.
# GH-96: an accepted escalation replaced the page's table with one that measured
# strictly better, so every distrust event recorded against the OLD text refers to
# markdown that no longer exists. Without this the sidecar keeps steering consumers
# away from a page the pipeline just fixed — on the reference run, a page taken from
# 39.1% to 100.0% still listed as untrusted.
#
# Same rule as excluding ``dualpass_patched``: a resolved disagreement is not
# distrust. It only arrives later in the pipeline.
#: Audit event emitted when two independent vision readers agree bidirectionally
#: on a page's tables (e.g. via ``socr-refinalize-tables``). Resolves prior
#: value/structure table-distrust events chronologically when unanimous (no
#: ``data["dissenting_readers"]``); NEVER clears ``NON_RESOLVABLE_DISTRUST_KINDS``
#: (such as row-label binding doubts, which value-only agreement cannot verify)
#: and NEVER clears prior distrust when another valid loaded reader dissented.
TABLE_TWO_READER_VERIFIED_KIND: str = "table_two_reader_verified"

RESOLVING_KINDS: frozenset[str] = frozenset(
    {
        "table_escalation_accepted",
        # GH-353 TICKET-B2: unlike ``table_escalation_accepted`` (always
        # page-wide), a ``table_ladder_accepted`` event carries a per-table
        # ``data["table_id"]`` and resolves ONLY that table -- see
        # ``build_tables_trust``'s table-scoped resolution. It has NO
        # whole-page fallback (unlike ``table_escalation_accepted``): a
        # ``table_ladder_accepted`` with no ``table_id`` is a no-op, not a
        # page-wide clear. A blanket "no table_id -> clear the whole page"
        # rule would let one table's accept silently erase a DIFFERENT
        # table's REJECTED/UNVERIFIED on the same page whenever a caller
        # forgets to attach ``table_id`` -- the exact bug this ticket exists
        # to fix, just moved one level up. A genuine page-wide-accept
        # summary, if ever wanted, needs its own distinct kind and its own
        # test, not a piggyback on optional ``table_id``.
        TABLE_LADDER_ACCEPTED_KIND,
        TABLE_TWO_READER_VERIFIED_KIND,
    }
)

# Resolving kinds that keep the legacy whole-page-clear behavior when they
# carry no ``table_id`` (see ``build_tables_trust``). Deliberately a strict
# allowlist, not "every kind not otherwise scoped": ``table_escalation_accepted``
# is the only live-run kind with a real emit site that never carries ``table_id``
# and was always page-wide by design; ``table_two_reader_verified`` verifies all
# tables on the page via bidirectional two-reader consensus. New resolving kinds
# default to no table_id meaning no-op, not whole-page -- opt IN explicitly here.
WHOLE_PAGE_RESOLVING_KINDS: frozenset[str] = frozenset(
    {"table_escalation_accepted", TABLE_TWO_READER_VERIFIED_KIND}
)

# Pre-ladder / earlier-rung page-level (``table_id is None``) distrust events
# that describe why the page was routed to the VLM table ladder or why an
# earlier rung failed. When at least one table-scoped ``table_ladder_accepted``
# lands later on the same page AND zero unresolved ladder-blocking events
# remain on that page, these prior page-level events are superseded.
# Never includes ``NON_RESOLVABLE_DISTRUST_KINDS`` or any per-table flag.
LADDER_ACCEPTED_CLEARS_PAGE_LEVEL_KINDS: frozenset[str] = frozenset(
    {
        "native_table_verifier_warn",
        "native_table_verifier_hard_fail",
        "table_not_scorable",
        "value_guard_row_count_warning",
        "table_structure_failed",
        "table_escalation_refused",
    }
)

# Unresolved presence of any of these kinds on a page prevents per-table
# ``table_ladder_accepted`` from clearing ``LADDER_ACCEPTED_CLEARS_PAGE_LEVEL_KINDS``.
_LADDER_PAGE_BLOCKING_KINDS: frozenset[str] = frozenset(
    {
        TABLE_LADDER_REJECTED_KIND,
        TABLE_LADDER_UNVERIFIED_KIND,
        TABLE_LADDER_WITHHELD_KIND,
        "structure_class_ladder_exhausted_floor",
        "structure_floor_overrode_ladder",
        "d3_floor_model_table_kept",
        "table_region_unverifiable",
    }
)

TABLE_DISTRUST_KINDS: frozenset[str] = frozenset(
    {
        "dualpass_flagged",
        "native_table_verifier_warn",
        "native_table_verifier_hard_fail",
        # #259 round 3: a multiset mismatch the value guard DETECTED but declined
        # to call certain (row-count discrepancy → unreliable pairing). Under the
        # owner's keep-the-flagged-table ruling this page SHIPS the model's
        # reading, so a consumer must be told which of its numbers are disputed.
        # A detection, not a disposition — it belongs in the same set as the
        # hard-fail above.
        "table_value_drift_unadjudicated",
        "value_guard_row_count_warning",
        # GH-205: TR-3's ANALYZE-time detection. The per-region geometry
        # verifier hard-failed on this page's native table and nothing acted on
        # it -- no page status, no document status, no routing -- so the native
        # text may ship as the winner and a consumer must be told to distrust
        # its digits. Kept distinct from ``table_region_unverifiable`` below,
        # which is the D3 fail-closed DISPOSITION of the same detection (OCR
        # ladder also failed, region routed to the image-asset lane). A D3 page
        # carries both; the pair says "detected here, acted on there".
        "table_region_geometry_hard_fail",
        "table_region_unverifiable",
        # #262: the D3 floor was SUPERSEDED -- a model attempt authored a grid,
        # so the page ships that reading instead of the failed-table marker.
        # It must be watched here for the same reason the marker was: the native
        # table region hard-failed verification and the shipped grid was refused
        # by every ladder rung, so a consumer must be told to distrust its
        # digits. Without this entry, removing the marker would silently move
        # the page from "untrusted" to "trusted" in the sidecar.
        "d3_floor_model_table_kept",
        # GH-166: a crop reread that TIMED OUT verified nothing, and the page
        # keeps its incumbent table. The event was emitted but never listed
        # here, so `tables_trust.json` reported no untrusted pages after an
        # incomplete verification -- the page read as verified because the
        # check that would have contradicted it never finished. Measured: a
        # lone `dualpass_crop_timeout` produced `untrusted_pages=[]`, while
        # `dualpass_flagged` on the same page produced `[3]`.
        #
        # It stays a distrust kind until something explicitly resolves it, the
        # same contract as every other detection in this set.
        "dualpass_crop_timeout",
        # GH-166: same contract for a crop that produced no reading at all
        # (render error, reader exception, empty response). Verification did not
        # complete, so the page is not verified.
        "dualpass_crop_failed",
        "source_evidence_table_reject",
        # #659: the same gate's SHIP-flagged ending -- every numeric token is
        # corroborated but a content-label token is not, so the table ships
        # (this is not a reject, unlike the two entries around it) with its
        # label doubt on record. A consumer of ``tables_trust.json`` must see
        # this page too: the numbers are trustworthy, the row/column label
        # attached to them is not independently confirmed.
        "source_evidence_table_label_unverified",
        # #658: the same gate's other fail-closed ending -- no classical OCR
        # backend, so nothing read the page's pixels. Listed for exactly the
        # reason the line above is: the page ships a table nothing corroborated.
        # The emit site raises this kind ALONGSIDE the one above rather than
        # instead of it, so this entry is not what keeps such a page untrusted;
        # it is here so the set stays complete if that pairing ever changes,
        # and so a page reaching the sidecar with only this kind is still read
        # as what it is -- unverified.
        "source_evidence_no_witness_backend",
        "table_row_repetition_truncated",
        # GH-96: an escalation that was refused or timed out leaves the SUSPECT
        # table shipping, so the page stays untrusted. An ACCEPTED escalation is
        # deliberately absent, by the same rule that excludes dualpass_patched:
        # the disagreement was resolved and the shipped table is the better one.
        "table_escalation_refused",
        "table_escalation_timeout",
        # GH-851: a page that lost its escalation to a wedged provider.
        "table_escalation_withheld",
        # GH-353 TICKET-B2: the two ladder terminals (content problem / infra
        # problem, see the terminal-notes dict below), imported from the leaf
        # ``socr.core.audit_kinds`` contract shared with ``socr.judge.table_verdict``.
        TABLE_LADDER_REJECTED_KIND,
        TABLE_LADDER_UNVERIFIED_KIND,
        # Default-on per-cell native binding check: active disagreement or
        # incomplete geometry on a born-digital table page.
        NATIVE_CELL_CHECK_CONTRADICTED_KIND,
        NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
        NATIVE_CELL_CHECK_SKIPPED_KIND,
        # P1 (owner ruling Q2): the table's bytes did NOT ship -- the region
        # is a fail-closed marker plus the page image. Registered here for the
        # same reason the other two terminals are: a consumer reading the
        # trust index must be able to see that this page held a table nobody
        # could vouch for, and must be able to tell "withheld" from "shipped
        # but distrusted".
        TABLE_LADDER_WITHHELD_KIND,
        # #123 TICKET-C1: two more shapes of the same no-silent-content-loss rule.
        # "table_unexplained_lanes" — the native layer supports a column the
        # emitted table has no home for; a threshold-free fact once B2's lane
        # alignment exists (zero versus non-zero, not a tuned gap).
        # "table_not_scorable" — B1's grid gate (no usable ground truth) used to
        # make a page silently disappear from measurement; routed through the
        # same mechanism rather than a second one, per the B1 review finding.
        # GH-655 TICKET-E2: the emitter (orchestrator._table_page_needs_escalation)
        # only fires this kind when the page's independent table-region detector
        # found at least one table (``detected_table_count > 0``). The census
        # measured the un-scoped emitter flagging every prose page of a transcript
        # (3/3) because the grid-gate alone accepts numeric prose as
        # "not-a-scorable-grid" too — this module still just reads whatever kinds
        # reach it, so nothing here changes; the scoping lives at the emit site.
        "table_unexplained_lanes",
        "table_not_scorable",
        # #1205: a crop reread patched the page, but the only thing that could have
        # APPROVED the patch is this page's own text layer -- which is an earlier OCR
        # run, or a detection scan that failed. The accepted bytes ship unchanged and
        # the crop reading went unverified, so a consumer must be told the verification
        # never completed. Listed here for the same reason GH-166's crop TIMEOUT kind
        # had to be: the event was emitted and not listed, so ``tables_trust.json``
        # reported no untrusted pages after an incomplete verification and the page read
        # as verified.
        "table_crop_repair_unverifiable",
        # GH-151 TICKET-B1 review: a fourth shape of the same rule. A2/A2b's
        # structural gate demotes a page to WARNING/audit_passed=False when the
        # native grid genuinely splits a row's label from its values (ragged
        # widths or a detached-label pair) -- without this, a consumer reading
        # tables_trust.json would still mark that page trusted while the audit
        # log and the shipped page status both say its table structure failed.
        # No resolving kind is added alongside it (unlike
        # ``table_escalation_accepted``): this event fires at analyze time from
        # the native attempt alone, before OCR routing is decided, and no
        # MEASURED comparison exists at the point a later OCR read ships
        # instead -- so, in agentic mode, a page whose native attempt tripped
        # this gate but whose final shipped output is a passing OCR table
        # still surfaces here. That is over-flagging relative to the shipped
        # content, not under-flagging; consistent with this module's own
        # stated bias (a flag on a fine page costs a look, a missing flag on a
        # wrong one costs a wrong number in the corpus).
        "table_structure_failed",
        # S1/P2 (#269/#317): a structure-class page (table-bearing, C1) where
        # native may not author a grid. "structure_class_model_table_kept" ships
        # a model's UNVERIFIED grid reading over native (no measured native table
        # exists to compare against, so nothing adjudicated the numbers);
        # "structure_class_ladder_exhausted_floor" ships the fail-closed marker
        # and page image because no usable grid candidate survived selection.
        # Both leave a consumer holding table content that was never
        # cross-checked -- same rule as ``table_structure_failed`` above,
        # applied to the S1 winner-selection branch.
        "structure_class_model_table_kept",
        "structure_class_ladder_exhausted_floor",
        # TICKET-A1b (#634): S1 case (i)-b -- a candidate the strict grid pool
        # discarded, kept anyway because A1a's ``row_corroboration`` measured
        # its rows against native. Distrust-worthy for the same reason
        # ``structure_class_model_table_kept`` is: no MEASURED native table
        # exists to fully adjudicate the numbers, only an ordered-row
        # reproduction check; a consumer must still be told.
        "structure_class_row_corroborated",
        # TICKET-A2 (#645): a candidate was dropped from S1 grid-winner
        # selection because it ends mid-emission (a final row breaking its
        # block's own style, or a numeric row-count shortfall past A1b's
        # allowance) while another page candidate is not truncated. The page
        # ships whatever candidate survived that drop -- possibly the S1
        # floor, possibly A1b's corroboration fallback -- either way a
        # consumer must be told a reading was discarded as incomplete.
        "candidate_truncated",
        # TICKET-A1b (#634): generalises #589 (option c) -- the judge ladder
        # ACCEPTED some table on this page, but S1's structure-class floor
        # still discarded every candidate and shipped the fail-closed marker
        # instead. A consumer must be able to see that an accepted table
        # existed and was overridden, not just that the floor fired.
        "structure_floor_overrode_ladder",
        # GH-609 round 3 (Astra P1): the binder found a boundary-rejected word
        # (numeric, or clipped on both axes) it could not rule out as table
        # content -- see NON_RESOLVABLE_DISTRUST_KINDS below for why a later
        # ladder acceptance does not clear this one.
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
        # #1267: row labels PROVEN not to bind to the values on the page's own text layer.
        # Not advisory: ``native_cell_gating`` does not apply to it.  The companion
        # ``table_row_binding_unverifiable`` is listed too: unwitnessed means MARKED, never
        # CHECKED, so a page whose binding the layer could not settle is untrusted until the
        # owner rules otherwise (``UnifiedPipeline._apply_row_binding_policy``).
        TABLE_ROW_BINDING_CONTRADICTED_KIND,
        TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
        # #625: a shipped table column carries a ditto mark (owner ruling,
        # option 3: keep the mark verbatim, surface it). Not a digit-wrong
        # doubt -- the same "shipped, not a failure" shape as
        # LABEL_UNVERIFIED_KIND below, resolved the same way, off the FINAL
        # winning candidate's own ``table_ditto_columns`` field rather than
        # generic resolved_pages/resolved_tables history (see
        # ``ditto_unresolved_pages`` below).
        DITTO_UNRESOLVED_KIND,
        # GH-1500: standalone ``qwen3vl`` table-lane output contains a table
        # whose column/header alignment has not been independently confirmed.
        # Listed in ``NON_RESOLVABLE_DISTRUST_KINDS`` so unrelated table resolvers
        # (``table_escalation_accepted``, ``table_ladder_accepted``, etc.) never
        # clear it; only a subsequent whole-page unanimous
        # ``TABLE_TWO_READER_VERIFIED_KIND`` clears it.
        QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
    }
)

# GH-609 round 3 (Astra P1): kinds that ``RESOLVING_KINDS`` must NEVER clear,
# no matter how the resolving event's ``table_id`` lines up. A
# ``table_ladder_accepted``/``table_escalation_accepted`` resolves "the judge
# ladder is satisfied with this table's CONTENT" -- a different fact from "the
# geometry predicate is no longer excluding a word that might be part of it".
# The excluded word is still excluded; nothing about a later guard accepting
# the table puts it back. Numeric contradiction (native_unbound / C4, already
# outside TABLE_DISTRUST_KINDS entirely) and this uncertain-coverage signal
# must stay distinguishable, and both must survive an unrelated acceptance.
#
# GH-609 round 4 (Astra P2): "never cleared by RESOLVING_KINDS" does not mean
# "never cleared at all" -- it means the ONLY thing that clears a kind in
# this set is the word-keyed mechanism below (``_boundary_fully_resolved_tables``),
# never a generic ACCEPTED and never merely the ABSENCE of a current
# unresolved event.
NON_RESOLVABLE_DISTRUST_KINDS: frozenset[str] = frozenset(
    {
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
        # Per-cell native binding: geometry/content doubt is independent of a
        # later page-wide table escalation replacing markdown.
        NATIVE_CELL_CHECK_CONTRADICTED_KIND,
        NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
        NATIVE_CELL_CHECK_SKIPPED_KIND,
        # #1267: a PROVEN row-binding contradiction.  The judge ladder reads values, not which
        # label they sit under (the canary shipped 'faithful'), so a later ladder acceptance
        # says nothing about it and must not clear it; same for the unverifiable kind (an
        # acceptance does not check labels either).
        TABLE_ROW_BINDING_CONTRADICTED_KIND,
        TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
        # GH-1500: standalone qwen3vl table-header alignment doubt; unrelated
        # table resolvers (ladder/escalation/per-table) must NEVER clear it --
        # only a subsequent whole-page unanimous TABLE_TWO_READER_VERIFIED_KIND.
        QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
    }
)

#: Default-on native per-cell check kinds. When ``native_cell_gating`` is off they
#: are recorded for audit and sidecar binding but must not count as document
#: distrust (metadata note, verified-table counts, review.html suspect labels).
NATIVE_CELL_ADVISORY_DISTRUST_KINDS: frozenset[str] = frozenset(
    {
        NATIVE_CELL_CHECK_CONTRADICTED_KIND,
        NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
        NATIVE_CELL_CHECK_SKIPPED_KIND,
    }
)

#: GH-609 round 4: maps each ``NON_RESOLVABLE_DISTRUST_KINDS`` member to the
#: kind whose matching, word-keyed event resolves it. A kind in
#: ``NON_RESOLVABLE_DISTRUST_KINDS`` with no entry here can never clear at
#: all (fail closed, not an oversight).
BOUNDARY_RESOLUTION_KIND_BY_UNRESOLVED_KIND: dict[str, str] = {
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND: TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
}


def _word_key(entry: dict) -> tuple[str, tuple[float, ...]] | None:
    """Identity key for one persisted boundary-word dict, or ``None`` for a
    malformed entry (missing/short ``bbox``) -- never a false match."""
    if not isinstance(entry, dict):
        return None
    bbox = entry.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        return str(entry.get("text", "")), tuple(round(float(v), 3) for v in bbox)
    except (TypeError, ValueError):
        return None


def _boundary_fully_resolved_tables(events: list) -> set[tuple[str, int, str]]:
    """``(unresolved_kind, page_num, table_id)`` triples with NO currently-open
    unresolved word, per ``BOUNDARY_RESOLUTION_KIND_BY_UNRESOLVED_KIND``.

    GH-609 round 5 (Astra P1): ordered per-word open/closed reduction, not a
    cumulative union-vs-union subset check. The union version let an EARLIER
    resolution permanently clear a LATER recurrence of the exact same word --
    unresolved A -> resolved A -> unresolved A read as cleared, because "A is
    in the resolved set" stayed true forever once recorded. Walking ``events``
    IN ORDER and tracking each word's OPEN/CLOSED state fixes that: an
    unresolved event (re)opens the word regardless of any prior resolution: a
    resolution event closes only word observations that PRECEDE it. A table
    is fully resolved here iff every word ever opened for it ends closed.

    Still word-keyed and per-table, not kind/table_id-only: a table that
    later reports a NEW unresolved word stays open even if every OLDER word
    closed. A ``NON_RESOLVABLE_DISTRUST_KINDS`` member absent from
    ``BOUNDARY_RESOLUTION_KIND_BY_UNRESOLVED_KIND`` never appears here --
    fail closed, not an oversight.

    An unresolved event that names NO identifiable word at all (an event
    with no ``words``, or only malformed entries) opens an un-closeable
    sentinel instead of nothing: a resolution event can only ever name real
    words, so it can never match a sentinel, and the table stays open
    forever for that observation -- fail closed on missing identity, never
    fail open by treating "no words recorded" as "no words to resolve".
    """
    _wordless = object()
    open_words_by_table: dict[tuple[str, int, str], set] = {}
    for unresolved_kind, resolved_kind in BOUNDARY_RESOLUTION_KIND_BY_UNRESOLVED_KIND.items():
        for event in events:
            kind = getattr(event, "kind", "")
            if kind not in (unresolved_kind, resolved_kind):
                continue
            data = getattr(event, "data", None) or {}
            table_id = data.get("table_id")
            if table_id is None:
                continue
            key = (unresolved_kind, getattr(event, "page_num", 0), str(table_id))
            word_keys = {wk for w in (data.get("words") or []) if (wk := _word_key(w)) is not None}
            open_words = open_words_by_table.setdefault(key, set())
            if kind == unresolved_kind:
                open_words.update(word_keys or {_wordless})  # (re)open; sentinel if unidentified
            else:
                open_words.difference_update(word_keys)  # close only what precedes this

    return {key for key, open_words in open_words_by_table.items() if not open_words}


# GH-353 TICKET-B2: fallback wording for the ladder terminals when the
# emitting event carries no ``detail`` (the gate is free to pass one; this is
# only a floor so a consumer never sees a bare kind token). REJECTED and
# WITHHELD are content verdicts with a single fixed sentence each -- neither
# ever carries a retry claim, so a static string is correct for both.
#
# GH-581 cold review round 7, finding 1: UNVERIFIED is NOT a single fixed
# sentence -- "infra problem, retryable on resume" is exactly the false
# promise this ticket exists to remove, and a bare kind-token floor must not
# reintroduce it. ``table_ladder_unverified`` is therefore handled specially
# below (``_unverified_fallback_detail``), reading the event's own typed
# ``cause``/``latched`` instead of a fixed string, and is deliberately absent
# from this dict.
LADDER_TERMINAL_NOTES: dict[str, str] = {
    TABLE_LADDER_REJECTED_KIND: (
        "judge ladder rejected this table: content problem, not retryable"
    ),
    TABLE_LADDER_WITHHELD_KIND: (
        "judge ladder rejected this table and a blind cell transcription read "
        "different tokens out of the same cells: the table's content was WITHHELD "
        "(marker plus page image), not shipped. A guard that merely could not "
        "clear the table -- outage, refusal, contradicted binding -- leaves the "
        "page UNVERIFIED with its bytes intact, not WITHHELD"
    ),
}


def _unverified_fallback_detail(data: dict) -> str:
    """GH-581 cold review round 7, finding 1: the floor for a
    ``table_ladder_unverified`` event with no ``detail`` of its own.

    Reads the event's own typed ``data["cause"]`` (falling back to the
    reserved ``CAUSE_UNKNOWN`` phrase for a legacy event that carries
    neither) and appends the retry clause ONLY when ``data["latched"]`` is
    literally ``True`` -- never a fixed "retryable on resume" floor, which
    is exactly the false promise this ticket removes everywhere else.
    """
    cause = data.get("cause")
    phrase = CAUSE_DETAIL_PHRASES.get(cause, CAUSE_DETAIL_PHRASES[CAUSE_UNKNOWN])
    retry_clause = "; retryable on resume" if data.get("latched") is True else ""
    return f"judge ladder could not verify this table ({phrase}{retry_clause})"


@dataclass
class PageTrust:
    """Trust record for one page's tables."""

    page_num: int
    reasons: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    patch_eligible: bool = False
    row_corroboration_failed: bool = False

    def to_dict(self) -> dict:
        out = {
            "flagged": True,
            "reasons": sorted(set(self.reasons)),
            "patch_eligible": self.patch_eligible,
            "details": self.details,
        }
        if self.row_corroboration_failed:
            out["row_corroboration_failed"] = True
        return out


@dataclass
class TablesTrust:
    """Document-level table-trust index, derived from audit events."""

    pdf_filename: str
    pages: dict[int, PageTrust] = field(default_factory=dict)
    #: Informational native-cell outcomes when ``native_cell_gating`` is off.
    advisory_native_cell_pages: dict[int, PageTrust] = field(default_factory=dict)
    # Pages that WERE flagged but whose table was replaced by a better-measuring
    # read. Reported so the resolution is visible rather than merely absent.
    resolved_pages: list[int] = field(default_factory=list)

    @property
    def untrusted_pages(self) -> list[int]:
        return sorted(self.pages)

    @property
    def flag_count(self) -> int:
        """Total distrust events, not pages — a page can carry several."""
        return sum(len(p.reasons) for p in self.pages.values())

    def counts_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for page in self.pages.values():
            for reason in page.reasons:
                out[reason] = out.get(reason, 0) + 1
        return out

    def advisory_counts_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for page in self.advisory_native_cell_pages.values():
            for reason in page.reasons:
                out[reason] = out.get(reason, 0) + 1
        return out

    def to_dict(self) -> dict:
        payload = {
            "pdf_filename": self.pdf_filename,
            # Top-level summary first: a consumer can gate on these three keys
            # without walking ``pages``.
            "untrusted_page_count": len(self.pages),
            "untrusted_pages": self.untrusted_pages,
            "table_flags_n": self.flag_count,
            "counts_by_kind": self.counts_by_kind(),
            "resolved_by_escalation": self.resolved_pages,
            "patch_eligible_pages": sorted(
                num for num, page in self.pages.items() if page.patch_eligible
            ),
            "pages": {str(num): self.pages[num].to_dict() for num in self.untrusted_pages},
        }
        corrob_failed_pages = sorted(
            num for num, page in self.pages.items() if page.row_corroboration_failed
        )
        if corrob_failed_pages:
            payload["row_corroboration_failed_pages"] = corrob_failed_pages
        if self.advisory_native_cell_pages:
            payload["native_cell_advisory"] = {
                "note": (
                    "Advisory only: native per-cell binding check recorded these "
                    "outcomes but did not demote the page (native_cell_gating off). "
                    "Does not affect shipping, verified-table counts, or metadata notes."
                ),
                "page_count": len(self.advisory_native_cell_pages),
                "pages": sorted(self.advisory_native_cell_pages),
                "table_flags_n": sum(
                    len(p.reasons) for p in self.advisory_native_cell_pages.values()
                ),
                "counts_by_kind": self.advisory_counts_by_kind(),
                "pages_detail": {
                    str(num): self.advisory_native_cell_pages[num].to_dict()
                    for num in sorted(self.advisory_native_cell_pages)
                },
            }
        return payload

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def summary_line(self) -> str:
        """One-line console summary, or '' when every table is trusted."""
        if not self.untrusted_pages:
            return ""
        eligible = sum(1 for p in self.pages.values() if p.patch_eligible)
        line = (
            f"{len(self.pages)} page(s) with untrusted tables "
            f"({self.flag_count} flag(s)): {', '.join(str(n) for n in self.untrusted_pages)}"
        )
        if eligible:
            line += f"; {eligible} patch-eligible (see socr-refinalize-tables)"
        return line


def is_active_table_resolver(event) -> tuple[bool, bool]:
    """Classify an audit event's active table-trust resolution scope.

    Returns ``(resolves_whole_page, resolves_table)`` matching
    :func:`build_tables_trust`'s exact resolution semantics:
    - ``table_two_reader_verified`` with ``data["dissenting_readers"]`` resolves nothing.
    - An event in ``RESOLVING_KINDS`` with ``data["table_id"] is not None`` resolves
      that table only.
    - An event in ``WHOLE_PAGE_RESOLVING_KINDS`` with ``table_id is None`` resolves
      the whole page.
    """
    kind = getattr(event, "kind", "")
    if kind not in RESOLVING_KINDS:
        return (False, False)
    data = getattr(event, "data", None) or {}
    if kind == TABLE_TWO_READER_VERIFIED_KIND and data.get("dissenting_readers"):
        return (False, False)
    if data.get("table_id") is not None:
        return (False, True)
    return (kind in WHOLE_PAGE_RESOLVING_KINDS, False)


def row_corroborated_pages_from_records(records) -> frozenset[int]:
    """Pages whose finalized guarded output still carries ``table_corroboration``."""
    return frozenset(
        rec.output.page_num
        for rec in records
        if getattr(rec.output, "table_corroboration", None) is not None
    )


def build_tables_trust(
    pdf_filename: str,
    events: list,
    *,
    label_unverified_pages: frozenset[int] | None = None,
    ditto_unresolved_pages: frozenset[int] | None = None,
    row_corroborated_pages: Mapping[int, bool] | frozenset[int] | None = None,
    native_cell_advisory: bool = True,
) -> TablesTrust:
    """Derive the trust index from a run's audit events.

    Only ``TABLE_DISTRUST_KINDS`` contribute. Pages with no distrust event do not
    appear at all, so a clean document yields an empty index and prose-only pages
    stay unmarked.

    ``label_unverified_pages``: #659 round 3 (Astra P2b). Every OTHER member of
    ``TABLE_DISTRUST_KINDS`` either has no resolution mechanism at all, or is
    resolved by a dedicated RESOLVING event carrying a ``table_id`` (see
    ``RESOLVING_KINDS`` above). ``LABEL_UNVERIFIED_KIND`` has neither: the
    scanned-table gate tokenises the WHOLE page's markdown, not a per-region
    witness, so there is no table id to fabricate one from, and its terminal
    truth genuinely lives on the FINAL selected candidate's own data field
    (``PageOutput.table_label_unverified``), not on a follow-up event. Pass the
    CURRENT set of pages whose finalized winner still carries that field (e.g.
    ``UnifiedPipeline._label_unverified_pages(records)``) and a page whose
    later, fully-supported candidate won drops out of THIS run's trust index,
    even though the emitting event is still in ``events`` and stays in
    ``audit_log.json`` as real history. ``None`` (no records available, e.g. a
    caller deriving trust from bare history) keeps the old, history-only
    behaviour rather than silently trusting an unknown page clean.

    ``ditto_unresolved_pages``: #625, same shape and same reason as
    ``label_unverified_pages`` immediately above. ``DITTO_UNRESOLVED_KIND`` is
    detected directly from the FINAL winning candidate's shipped text (there is
    no judge and no resolving event, by design -- no fill-down means nothing
    ever "fixes" a ditto mark), so its terminal truth lives on
    ``PageOutput.table_ditto_columns``, not on event history. Pass the current
    set (``UnifiedPipeline._ditto_unresolved_pages(records)``); ``None`` keeps
    the old history-only behaviour.
    """
    trust = TablesTrust(pdf_filename=pdf_filename)

    # Pages whose table was superseded by a measurably better read. Collected first
    # because the resolving event is emitted AFTER the distrust events it resolves.
    #
    # GH-353 TICKET-B2 (revised after review): a resolving event that carries
    # ``data["table_id"]`` resolves ONLY that table, not the whole page -- a
    # multi-table page's PASS on table 0 must not erase a FAIL/¬S1 recorded
    # for table 1 (`core/tables_trust.py:216`, pre-fix, was page-number-only).
    # A resolving event with NO ``table_id`` clears the whole page ONLY when
    # its kind is in ``WHOLE_PAGE_RESOLVING_KINDS``; every other resolving
    # kind without a ``table_id`` is a no-op. The reviewer's repro: a
    # table-scoped ``table_ladder_rejected(table_id="1")`` followed by a
    # page-wide ``table_ladder_accepted`` (no ``table_id``) must NOT clear
    # the page -- treating every ``RESOLVING_KINDS`` member the same in the
    # no-table_id branch made B1's emission discipline (always attach
    # table_id) load-bearing for correctness, with no test or contract
    # actually requiring it. Fail closed instead: no-op, not erase.
    # Chronological resolution: a resolving event supersedes ONLY distrust events
    # that PRECEDED it in ``events`` (matching ``_boundary_fully_resolved_tables``
    # above). Relies on event replay preserving per-page sidecar event order.
    # Tracking the last index per page/table ensures an earlier acceptance can
    # never silently erase a later rejection, withhold, or drift event on the
    # same table or page.
    resolved_page_last_idx: dict[int, int] = {}
    resolved_table_last_idx: dict[tuple[int, str], int] = {}
    ladder_accepted_last_idx: dict[int, int] = {}
    two_reader_resolved_page_last_idx: dict[int, int] = {}
    for idx, event in enumerate(events):
        resolves_page, resolves_table = is_active_table_resolver(event)
        page_num = getattr(event, "page_num", 0)
        kind = getattr(event, "kind", "")
        if kind == TABLE_TWO_READER_VERIFIED_KIND:
            data = getattr(event, "data", None) or {}
            if data.get("dissenting_readers"):
                two_reader_resolved_page_last_idx.pop(page_num, None)
            elif resolves_page:
                two_reader_resolved_page_last_idx[page_num] = idx
        if not (resolves_page or resolves_table):
            continue
        if resolves_table:
            data = getattr(event, "data", None) or {}
            resolved_table_last_idx[(page_num, str(data["table_id"]))] = idx
            if kind == TABLE_LADDER_ACCEPTED_KIND:
                ladder_accepted_last_idx[page_num] = idx
        elif resolves_page:
            resolved_page_last_idx[page_num] = idx
    trust.resolved_pages = sorted(resolved_page_last_idx)

    # Pages with any unresolved table-ladder failure/incomplete/floor event
    # keep their pre-ladder page-level distrust flags even if a sibling table
    # was accepted.
    pages_with_unresolved_ladder_blocker: set[int] = set()
    for idx, event in enumerate(events):
        kind = getattr(event, "kind", "")
        if kind not in _LADDER_PAGE_BLOCKING_KINDS:
            continue
        page_num = getattr(event, "page_num", 0)
        if idx < resolved_page_last_idx.get(page_num, -1):
            continue
        data = getattr(event, "data", None) or {}
        table_id = data.get("table_id")
        if table_id is not None and idx < resolved_table_last_idx.get(
            (page_num, str(table_id)), -1
        ):
            continue
        pages_with_unresolved_ladder_blocker.add(page_num)

    # Latest post-resolver ``structure_class_row_corroborated`` observation per
    # page so genuine A -> B transitions keep their history in ``audit_log.json``
    # while ``tables_trust.json`` counts only the latest active corroboration
    # once and never re-enables a pre-resolver corroboration event.
    last_active_row_corrob_idx: dict[int, int] = {}
    for idx, event in enumerate(events):
        if getattr(event, "kind", "") != "structure_class_row_corroborated":
            continue
        page_num = getattr(event, "page_num", 0)
        if idx >= resolved_page_last_idx.get(page_num, -1):
            last_active_row_corrob_idx[page_num] = idx

    # GH-609 round 4: word-keyed clearance for NON_RESOLVABLE_DISTRUST_KINDS
    # members, computed once up front -- see ``_boundary_fully_resolved_tables``.
    boundary_resolved = _boundary_fully_resolved_tables(events)

    for idx, event in enumerate(events):
        page_num = getattr(event, "page_num", 0)
        kind = getattr(event, "kind", "")
        if kind not in TABLE_DISTRUST_KINDS:
            continue
        non_resolvable = kind in NON_RESOLVABLE_DISTRUST_KINDS
        data = getattr(event, "data", None) or {}
        table_id = data.get("table_id")

        if non_resolvable:
            if table_id is not None and (kind, page_num, str(table_id)) in boundary_resolved:
                continue
            # A non-resolvable kind is NEVER cleared by resolved_pages/
            # resolved_tables (a generic ACCEPTED proves nothing about a
            # SPECIFIC excluded word or qwen3vl header alignment).
        elif kind == LABEL_UNVERIFIED_KIND and label_unverified_pages is not None:
            # #659 round 4 (Astra P1): when the caller supplies the current
            # final set, LABEL_UNVERIFIED_KIND's resolution is decided
            # ENTIRELY by that set -- never by the generic ``resolved_pages``
            # / ``resolved_tables`` history below. That history is keyed off
            # UNRELATED resolving events (``table_escalation_accepted`` and
            # friends), and checking it FIRST let a page-wide acceptance
            # recorded for some other reason silently erase a label doubt the
            # caller explicitly says is still live on the CURRENT winner --
            # chronology the reducer has no business consulting for this
            # kind. The same branch also runs in the other direction: a page
            # absent from ``label_unverified_pages`` retires here even when
            # no resolving event was ever emitted for it, because the
            # current winner is simply clean. ``label_unverified_pages is
            # None`` (the caller has no final records) falls through to the
            # untouched history-only ``else`` branch every other kind still
            # uses, same as the non-resolvable branch above never touches it
            # either -- the three are mutually exclusive by kind, so their
            # relative order here does not matter, only that neither of the
            # two special cases falls through into the generic check.
            if page_num not in label_unverified_pages:
                continue
        elif kind == DITTO_UNRESOLVED_KIND and ditto_unresolved_pages is not None:
            # #625, same shape and same reasoning as the LABEL_UNVERIFIED_KIND
            # branch immediately above: resolution is decided ENTIRELY by the
            # caller-supplied current set, in both directions -- a page absent
            # from it retires here even with no resolving event, because
            # there is no fill-down, ever, to author one. ``None`` falls
            # through to the generic history-only ``else`` branch.
            if page_num not in ditto_unresolved_pages:
                continue
        elif kind == "structure_class_row_corroborated":
            if isinstance(row_corroborated_pages, Mapping):
                # Known pages reconcile against final guarded winner (``False``
                # retires floor/verified winners while keeping floor distrust);
                # unknown/missing-sidecar pages fall back to history. Every
                # branch enforces chronological post-resolver order so a stale
                # sidecar never re-enables a pre-resolver corroboration event.
                if page_num in row_corroborated_pages and not row_corroborated_pages[page_num]:
                    continue
            elif row_corroborated_pages is not None:
                if page_num not in row_corroborated_pages:
                    continue
            if idx < resolved_page_last_idx.get(page_num, -1):
                continue
            if idx != last_active_row_corrob_idx.get(page_num, -1):
                continue
        else:
            if idx < resolved_page_last_idx.get(page_num, -1):
                continue
            if table_id is not None and idx < resolved_table_last_idx.get(
                (page_num, str(table_id)), -1
            ):
                continue
            if (
                table_id is None
                and kind in LADDER_ACCEPTED_CLEARS_PAGE_LEVEL_KINDS
                and page_num not in pages_with_unresolved_ladder_blocker
                and idx < ladder_accepted_last_idx.get(page_num, -1)
            ):
                continue

        advisory_only = native_cell_advisory and kind in NATIVE_CELL_ADVISORY_DISTRUST_KINDS
        bucket = trust.advisory_native_cell_pages if advisory_only else trust.pages
        page = bucket.setdefault(page_num, PageTrust(page_num=page_num))
        page.reasons.append(kind)

        if kind == TABLE_LADDER_UNVERIFIED_KIND:
            detail = getattr(event, "detail", "") or _unverified_fallback_detail(data)
        else:
            detail = getattr(event, "detail", "") or LADDER_TERMINAL_NOTES.get(kind, "")
        if detail:
            prefix = "advisory: " if advisory_only else ""
            page.details.append(f"{prefix}{kind}: {detail}")

        if data.get("note") == PATCH_ELIGIBLE_NOTE and not advisory_only:
            page.patch_eligible = True
        if kind == "structure_class_row_corroborated" and data.get("clears") is False:
            page.row_corroboration_failed = True

    return trust


# ``DocMetadata`` (ocr-output-contract) has a fixed field set with no slot for a
# trust count, so the document-level signal rides in the one free-text field.
TRUST_NOTE_PREFIX = "untrusted tables"


def trust_note(trust: TablesTrust) -> str | None:
    """Document-level one-liner for ``metadata.json``'s ``error`` field.

    ``None`` when nothing is flagged, so a clean run's surface is untouched.
    Deliberately terse and prefixed with a stable token so a downstream CLI can
    gate on it by substring without parsing ``audit_log.json``.

    Reports a *count* rather than the page list: on the reference run 20 of 20
    table pages were flagged, and enumerating them made the field unbounded in
    the document's page count. ``tables_trust.json`` carries the page list and is
    the authoritative record; this is a pointer to it.
    """
    if not trust.untrusted_pages:
        return None
    return (
        f"{TRUST_NOTE_PREFIX} on {len(trust.pages)} page(s), "
        f"{trust.flag_count} flag(s) (see tables_trust.json)"
    )
