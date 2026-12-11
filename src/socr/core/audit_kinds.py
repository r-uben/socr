"""Leaf audit-event kind, cause, and reason string constants.

Pure leaf module (zero package dependencies) shared by ``socr.core``
(``tables_trust``, ``audit_log``) and ``socr.judge.table_verdict``, eliminating
upward ``core -> judge`` imports and duplicate kind literals.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Audit-event kinds
# --------------------------------------------------------------------------
#
# Per-table events the gate (B1) emits and B2 registers in
# ``TABLE_DISTRUST_KINDS`` / ``RESOLVING_KINDS``. Three kinds — one per
# ladder outcome that a downstream consumer must be able to tell apart:
# accepted (resolving), rejected (content problem, distrust), unverified
# (distrust: no accepted verdict). Intermediate per-rung steps (tiebreak,
# substitute) are not separate event kinds; they are ``RungResult`` values
# a caller can log, not terminal dispositions a consumer reads.
#
# GH-581: UNVERIFIED is NOT synonymous with "infra problem" -- it covers a
# closed set of causes (``TABLE_LADDER_UNVERIFIED_CAUSES`` below), most of
# which are not infrastructure at all: a mechanical binding contradiction, a
# guard chain that never cleared the table, a witness that could never be
# prepared, no rung ever configured, or a lone low-confidence PASS with no
# corroborating witness. A consumer that needs the reason and the retry
# semantics reads the ``table_ladder_unverified`` event's ``data["cause"]``
# and ``data["latched"]`` -- never infers either from the kind name alone.

TABLE_LADDER_ACCEPTED_KIND = "table_ladder_accepted"
TABLE_LADDER_REJECTED_KIND = "table_ladder_rejected"
TABLE_LADDER_UNVERIFIED_KIND = "table_ladder_unverified"
#: P1 (owner ruling Q2): the FOURTH terminal. A table two readers rejected
#: AND whose cells a blind transcription read as different tokens (a blind
#: MISMATCH, per GH-575) ships NO table bytes -- the region is replaced by the
#: failed-table marker plus the page image. A guard that merely could not clear
#: the table leaves it UNVERIFIED with its bytes intact, not WITHHELD; see
#: ``tables_trust.LADDER_TERMINAL_NOTES["table_ladder_withheld"]``. Distinct from
#: ``table_ladder_rejected`` on purpose: rejected shipped the text demoted
#: under a warning, withheld ships none of it, and conflating them would
#: make every historical rejected page look like a withhold on replay.
TABLE_LADDER_WITHHELD_KIND = "table_ladder_withheld"
#: GH-367: supporting evidence for a clamp lift/hold. Not a fourth
#: terminal — the three kinds above remain the only content outcomes.
#: Kept out of ``TABLE_LADDER_EVENT_KINDS`` so the GH-359 drift guard
#: (exactly those three terminals) stays about terminals.
TABLE_BINDING_ADJUDICATED_KIND = "table_binding_adjudicated"
#: GH-609 round 2/3: the binder rejected a boundary word (numeric, or clipped
#: on both axes) it could not rule out as table content -- a coverage-gap
#: signal, not a ladder terminal or a contradiction. Same reasoning as
#: ``TABLE_BINDING_ADJUDICATED_KIND`` for staying out of
#: ``TABLE_LADDER_EVENT_KINDS``; unlike it, this one must persist through a
#: later ladder acceptance (see ``tables_trust.NON_RESOLVABLE_DISTRUST_KINDS``)
#: since the excluded word is not put back by a guard accepting the table's
#: content.
TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND = "table_binding_boundary_unresolved"
#: GH-609 round 4: the ONLY evidence that clears a
#: ``TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND`` distrust. Carries the SAME
#: ``table_id`` plus the specific word(s), by text and bbox, that a later
#: binding for that table demonstrably bound or confidently excluded --
#: never emitted from a generic ladder ACCEPTED or an empty current boundary
#: list, neither of which proves anything about a SPECIFIC previously
#: excluded word (see ``tables_trust.NON_RESOLVABLE_DISTRUST_KINDS`` and its
#: word-keyed clearance in ``build_tables_trust``).
TABLE_BINDING_BOUNDARY_RESOLVED_KIND = "table_binding_boundary_resolved"
#: #601: ``binding.parse_grid`` dropped a candidate row whose label AND
#: numeric multiset were both empty -- layout the model emitted between
#: printed blocks, not a data row. Carries the count so the drop is visible
#: rather than a silent row-count change under the binder.
TABLE_SPACER_ROWS_DROPPED_KIND = "table_spacer_rows_dropped"
#: #624b: ``binding.parse_grid`` merged a wrapped label-only row onto the
#: data row immediately below it (owner ruling, 2026-09-08) -- the source
#: line wrapped across two physical lines and the model emitted it as two
#: table rows. Carries the merged label text so the join is auditable.
TABLE_WRAPPED_LABEL_MERGED_KIND = "table_wrapped_label_merged"
#: Default-on native per-cell binding check (``tables.native_cell_check``).
NATIVE_CELL_CHECK_VERIFIED_KIND = "native_cell_check_verified"
NATIVE_CELL_CHECK_CONTRADICTED_KIND = "native_cell_check_contradicted"
NATIVE_CELL_CHECK_AMBIGUOUS_KIND = "native_cell_check_ambiguous"
NATIVE_CELL_CHECK_SKIPPED_KIND = "native_cell_check_skipped"
#: #1267: the focused row-binding check (``tables.row_binding_check``): does each shipped row's
#: label sit on the page's text-layer line that prints its values?  One event per table, only for
#: a non-BOUND outcome (a BOUND table is recorded in the sidecar's ``row_binding`` field alone).
#: Not advisory: unlike the per-cell kinds these are not gated by ``native_cell_gating``.
TABLE_ROW_BINDING_CONTRADICTED_KIND = "table_row_binding_contradicted"
TABLE_ROW_BINDING_UNVERIFIABLE_KIND = "table_row_binding_unverifiable"
ROW_BINDING_EVENT_KINDS: frozenset[str] = frozenset(
    {TABLE_ROW_BINDING_CONTRADICTED_KIND, TABLE_ROW_BINDING_UNVERIFIABLE_KIND}
)
#: #1282: cells whose decimal point the model dropped, restored from the page's own text layer
#: before the page is finalized (``tables.row_binding_check.propose_point_repairs``).  One event
#: per repaired table.  Informational: it is NOT a distrust kind and NOT in
#: ``ROW_BINDING_EVENT_KINDS`` (the check's rollback must never drop it).
TABLE_POINT_REPAIRED_KIND = "table_point_repaired"
#: GH-1500: standalone ``qwen3vl`` table-lane output shipped a Markdown table without
#: independent column/header verification (e.g. ``table_two_reader_verified``).
QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND = "qwen3vl_table_header_unverified"

#: All four table-ladder terminal audit-event kinds, for callers that want to
#: sanity-check membership without importing each constant by name.
TABLE_LADDER_EVENT_KINDS: frozenset[str] = frozenset(
    {
        TABLE_LADDER_ACCEPTED_KIND,
        TABLE_LADDER_REJECTED_KIND,
        TABLE_LADDER_UNVERIFIED_KIND,
        # P1: widened DELIBERATELY from GH-359's three terminals to four. The
        # drift guard exists so a terminal is never added by accident; this one
        # is added by owner ruling Q2 and is recorded in
        # docs/log/2026-09-03_p1-ladder-flip.md.
        TABLE_LADDER_WITHHELD_KIND,
    }
)

#: The two acceptance reasons the guard chain can produce, recorded on the
#: ``table_ladder_accepted`` event's ``data["reason"]``. An ordinary ladder
#: acceptance carries no reason value at all -- these name the two ways the
#: READERS were overruled, which is a different fact and must be legible as one.
REASON_VERIFIED_BY_GEOMETRY = "verified_by_geometry"
REASON_VERIFIED_BY_BLIND_CELL_TRANSCRIPTION = "verified_by_blind_cell_transcription"

#: ``data["reason"]`` of a ``table_ladder_withheld`` event whose table was NOT rejected
#: by the readers: the ladder left it UNVERIFIED and the PDF's own text layer
#: contradicts it (``socr.tables.native_contradiction``). ``data["contradictions"]``
#: names each kind and finding. Read by the metadata note and the CLI line so a
#: contradiction withhold is not described as a reader rejection.
REASON_NATIVE_CONTRADICTION = "native_contradiction"
#: ``data["reason"]`` of a ``table_ladder_withheld`` event for a table that is NOT itself
#: contradicted but shared a page with one that is: withholding is page-granular, so its
#: bytes are gone too. ``data["contradicted_tables"]`` names the cause and
#: ``data["prior_terminal"]`` what the ladder had said about it.
REASON_SIBLING_OF_CONTRADICTED = "sibling_of_contradicted"
#: #1267 (owner ruling 2026-11-05): ``data["reason"]`` of a ``table_ladder_withheld`` event whose
#: table was withheld because the labels of its rows do not bind to the values on the page's text layer
#: (``tables.row_binding_check``). ``data["rows"]`` carries the per-row evidence and
#: ``data["withheld_markdown"]`` the unshipped table. Read by the metadata note and the CLI line.
REASON_ROW_BINDING_CONTRADICTION = "row_binding_contradiction"

#: GH-581: the closed set of causes a ``table_ladder_unverified`` event's
#: ``data["cause"]`` may carry. Every UNVERIFIED terminal has exactly one --
#: this is what a consumer reads instead of guessing from ``detail`` prose or
#: an absent rung outage.
CAUSE_NO_WITNESS = "no_witness"
CAUSE_RUNG_UNAVAILABLE = "rung_unavailable"
CAUSE_RUNG_NOT_ACCEPTED = "rung_not_accepted"
CAUSE_BINDING_CONTRADICTION = "binding_contradiction"
CAUSE_GUARD_NOT_CLEARED = "guard_not_cleared"
CAUSE_GUARD_ERROR = "guard_error"
#: GH-581 cold review round 1, finding 2: a witness WAS located, but the
#: configured/reachable rung list was empty -- a config fact (strict_local,
#: or no CLI found), never a transient outage. Distinct from
#: ``CAUSE_NO_WITNESS`` (no witness at all) and from ``CAUSE_RUNG_UNAVAILABLE``
#: (a configured rung that could not be reached THIS run).
CAUSE_NO_RUNGS_CONFIGURED = "no_rungs_configured"
#: A lone low-confidence PASS at the last rung, with no second real-PASS
#: witness to corroborate it (ruling 1 in ``table_ladder.py``). Distinct
#: from ``CAUSE_GUARD_NOT_CLEARED``: the P1 guard chain never runs for this
#: table (it is neither ``TWO_LOW_PASS`` pending nor REJECTED).
CAUSE_INSUFFICIENT_CORROBORATION = "insufficient_corroboration"
#: The witness/crop machinery itself raised outside the per-table loop
#: (B0's documented-never-to-raise contract broken). Not a rung or guard
#: fact at all -- nothing here is retryable, because the defect is in this
#: process's own code, not an external service.
CAUSE_WITNESS_PREPARATION_ERROR = "witness_preparation_error"
#: GH-581 cold review round 2, finding 1: a markdown table block reached
#: assemble's completeness sweep with no ladder terminal event at all -- the
#: per-page gate never ran the ladder for it (resume skipped the gate, a
#: chart-asset route skipped it, or the ``if self.config.table_judge_ladder``
#: branch never ran). Not a rung fact and not the P1 latch's concern; the
#: page's own ``table_ladder_incomplete`` flag is the durable record that
#: drives its OWN resume exception, separate from ``table_judge_retry_pending``.
CAUSE_MISSING_TABLE_TERMINAL = "missing_table_terminal"
CAUSE_UNKNOWN = "unknown"

#: GH-581 cold review round 4, finding 1: the FIXED phrase for each cause,
#: used to build an UNVERIFIED event's ``detail``. Never interpolate raw
#: provider/exception/guard text into ``detail`` -- an untrusted diagnostic
#: can itself contain the reserved substring "retryable" and trip the
#: literal acceptance invariant (``("retryable" in detail) == latched``) on
#: an unlatched event. Raw diagnostics belong ONLY in structured data
#: (``rung_trail[].error``, ``guard_detail``, ``witness_error``), which a
#: consumer reads deliberately rather than a substring check stumbling into.
#: Not used for ``CAUSE_BINDING_CONTRADICTION`` -- that branch already has
#: its own two fixed (held / not-held) phrases, built with no untrusted
#: text at all.
CAUSE_DETAIL_PHRASES: dict[str, str] = {
    CAUSE_NO_WITNESS: (
        "no table witness could be prepared, so no rung ran (will not be retried "
        "-- a re-run reaches the same empty witness)"
    ),
    CAUSE_RUNG_UNAVAILABLE: "a configured rung was unavailable",
    CAUSE_RUNG_NOT_ACCEPTED: "a rung answered but its verdict was not accepted",
    # The guard chain's OWN binding check (GuardDisposition.CONTRADICTED),
    # reached through the P1 two-low/rejected paths -- distinct from the
    # table-level ``forced_by_binding`` clamp, which has its own two fixed
    # (held / not-held) phrases built with no untrusted text either.
    CAUSE_BINDING_CONTRADICTION: "native geometry contradicts the emitted table",
    CAUSE_GUARD_NOT_CLEARED: "the guard chain did not clear this table",
    CAUSE_GUARD_ERROR: "the guard chain encountered an internal error",
    CAUSE_NO_RUNGS_CONFIGURED: ("no table-judge rung was configured or reachable for this table"),
    CAUSE_INSUFFICIENT_CORROBORATION: ("a single low-confidence PASS had no corroborating witness"),
    CAUSE_WITNESS_PREPARATION_ERROR: (
        "table witness preparation failed; see the recorded diagnostic"
    ),
    CAUSE_MISSING_TABLE_TERMINAL: (
        "no table-judge terminal was recorded for this table; the page will be "
        "reprocessed because its terminal is incomplete"
    ),
    CAUSE_UNKNOWN: "no rung produced an accepted verdict",
}

# Derived, not hand-listed: every UNVERIFIED cause has a fixed phrase, so the
# closed set of causes is exactly the phrase table's keys (GH-581).
TABLE_LADDER_UNVERIFIED_CAUSES: frozenset[str] = frozenset(CAUSE_DETAIL_PHRASES)
