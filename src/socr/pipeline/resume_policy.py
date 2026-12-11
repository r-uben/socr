"""Resume policy: which audit events a resumed page replays, and when a document is skipped.

W4-02 (T0): moved verbatim out of ``orchestrator.py``, which re-exports every name here.
``UnifiedPipeline`` reads ``_RESUME_REPLAYED`` and ``_resume_skippable`` through the
facade's globals, so a test that rebinds them there still changes what a run does.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.audit_log import (
    PAGE_RETRY_KIND,
    PROVIDER_EMPTY_RESPONSE_KIND,
    VISUAL_VALUES_NOT_TRANSCRIBED_KIND,
)
from socr.core.result import FailureMode, PageStatus
from socr.core.verdict import CONTROL_BYTES_KIND, HIDDEN_FOOTNOTE_KIND, NATIVE_TABLE_EXACT_PASS_KIND
from socr.figures.chart_data import SKELETON_SUPPRESSED, SKELETON_UNBOUND
from socr.figures.chart_reader import CHART_DERIVATION, CHART_DERIVATION_REFUSED
from socr.figures.chart_reconcile import GRID_CONTRADICTED, GRID_RECONCILE_REFUSED, GRID_RECONCILED
from socr.judge.table_verdict import (
    NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
    NATIVE_CELL_CHECK_CONTRADICTED_KIND,
    NATIVE_CELL_CHECK_SKIPPED_KIND,
    NATIVE_CELL_CHECK_VERIFIED_KIND,
    TABLE_BINDING_ADJUDICATED_KIND,
    TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    TABLE_POINT_REPAIRED_KIND,
    TABLE_ROW_BINDING_CONTRADICTED_KIND,
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
    TABLE_SPACER_ROWS_DROPPED_KIND,
    TABLE_WRAPPED_LABEL_MERGED_KIND,
)
from socr.math.accounting import MATH_FONT_UNRECOVERED_KIND, UNRESOLVED_MATH_KIND
from socr.pipeline._shared import (
    _JUDGE_CALLS_LOCK,
    UNSHIPPED_FIGURE_EVENT_KINDS,
)
from socr.pipeline.agentic import REJUDGE_EVENT_KINDS
from socr.tables.ditto import DITTO_UNRESOLVED_KIND
from socr.tables.furniture import TABLE_FURNITURE_REMOVED_KIND
from socr.tables.native_first import MODEL_RETRY_KIND, ROTATED_QUARANTINE_KIND
from socr.tables.reconcile import TABLE_BLANK_LINES_DROPPED_KIND
from socr.tables.ship_gate import SHIP_GATE_KIND
from socr.tables.source_evidence import (
    CORROBORATED_KIND,
    LABEL_UNVERIFIED_KIND,
    NO_WITNESS_BACKEND_KIND,
)

if TYPE_CHECKING:
    from socr.core.manifest import FinalizedPageRecord
    from socr.core.providers import ProviderProfile
    from socr.core.state import DocumentState, PageState


#: Audit-event kinds ``resume_restore_kinds`` replays on resume, beyond the table-ladder
#: terminals and ``EQUATION_LANE_EVENT_KINDS``, each with why. The shared reason: a resumed
#: page is terminal and is not re-processed, so nothing re-emits the event; the sidecar
#: keeps it and ``audit_log.json`` / the CLI summary silently lose it unless it is
#: replayed (the #252 / GH-353 D1a shape). Per-run kinds that ARE re-emitted every run
#: (e.g. ``orphan_word_dropped``) are deliberately absent: replaying them double-counts.
#: #1205 round 3: the escalation lane's three non-acceptance records. The lane's decision
#: is driven by ``score_page`` / ``native_rows_from_page`` against the page's OWN text
#: layer, so on a page whose layer may not serve as evidence none of the three may be
#: replayed: each is in ``TABLE_DISTRUST_KINDS`` and ``CREDENTIAL_BLOCKING_EVENT_KINDS``,
#: so one replayed event withholds the page's credential on the layer's say-so. Unlike the
#: ladder kinds there is no layer-free cause to keep -- the lane itself is the layer's.
_ESCALATION_LAYER_GRADED_KINDS: frozenset[str] = frozenset(
    {
        "table_escalation_refused",
        "table_escalation_timeout",
        "table_escalation_withheld",
    }
)

#: #1205 round 3: ``{kind: (data key, the values that mean "the layer caused this")}``.
#: Literal strings rather than imports for the same reason the ladder terminals in
#: ``tables_trust`` are: these are sidecar DATA from older runs, and a rename must not
#: silently stop matching what is already on disk.
_LAYER_CAUSED_LADDER_KINDS: dict[str, tuple[str, frozenset[str]]] = {
    "table_ladder_withheld": (
        "reason",
        # #1267 merge gate (Fable P2): a row-binding withhold is the text layer's verdict too;
        # on a page whose layer may no longer serve as evidence it is re-read, not replayed.
        frozenset({"native_contradiction", "sibling_of_contradicted", "row_binding_contradiction"}),
    ),
    "table_ladder_unverified": ("cause", frozenset({"binding_contradiction", "abstained"})),
    # #1205 round 5 (Argon P1). The one RESOLVING kind here, and the only one whose
    # layer-caused form is an ACCEPTANCE rather than a withholding -- which is why four
    # rounds of looking for adverse records missed it. ``reason`` is present only when
    # the readers were OVERRULED, and ``verified_by_geometry`` means the overruling
    # evidence was ``bind()``'s check against this page's own text layer: the visual
    # readers refused the table and the layer alone granted it. On a page where that
    # layer may not serve as evidence the acceptance has no author, so the page is
    # re-read like any other -- the direction matters not at all, only the authorship.
    #
    # Narrow, and the controls say why: an ordinary acceptance carries no ``reason`` and
    # is a verdict of the readers themselves, and ``verified_by_blind_cell_transcription``
    # is a third vendor reading the CROP pixels. Both stay terminal; re-reading them
    # would throw away work the pixels did.
    "table_ladder_accepted": ("reason", frozenset({"verified_by_geometry"})),
}


def _sidecar_layer_caused_records(meta: dict) -> list[str]:
    """#1205 round 4 (Argon P1): the sidecar records whose CAUSE was the text layer.

    A kind alone is not the answer -- the two ladder kinds carry plenty of layer-free
    causes (a rung outage, a budget, a blind MISMATCH) -- so the ladder kinds are matched
    on their typed discriminator and the escalation lane, which is the layer's end to
    end, on the kind.

    Round 3 used this knowledge to DROP such records at restore. That left three paths
    disagreeing (Argon P1): ``_load_terminal_page`` still read a layer-caused
    ``table_withheld`` as a content terminal and skipped re-OCR, the disposition was
    restored ungated so ``_credential_admission_refusal`` still refused the page, and
    ``_backfill_missing_table_ladder_terminals`` re-emitted a terminal for the table
    whose event had just been dropped. Patching a record is what made that possible, so
    round 4 stops patching: a page like this is simply not terminal and is read again.
    """
    found: list[str] = []
    for ev in meta.get("audit_events", []) or []:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind", "") or "")
        if kind in _ESCALATION_LAYER_GRADED_KINDS:
            found.append(kind)
            continue
        spec = _LAYER_CAUSED_LADDER_KINDS.get(kind)
        if spec is not None and str((ev.get("data") or {}).get(spec[0], "")) in spec[1]:
            found.append(kind)
    return found


_RESUME_REPLAYED: dict[str, str] = {
    "paid_reading_after_table_withhold": (
        "historical (pre-W5-02, #1361): retired paid-after-withhold lane event; kept in the "
        "replay allowlist so resumed pre-W5-02 outputs retain their paid-reading provenance"
    ),
    PROVIDER_EMPTY_RESPONSE_KIND: (
        "a provider answered this page with no text; emitted by the engine call, which a "
        "terminal resumed page skips, and the run summary counts these events"
    ),
    PAGE_RETRY_KIND: (
        "--retry-failed-pages ran this page twice; emitted after the retry pass, which a "
        "terminal resumed page skips, and the run summary counts these events"
    ),
    "scanned_figure_asset": (
        "#1030: emitted by the page loop's scanned-figure step, which a terminal resumed page "
        "skips; the document note and CLI line read this event"
    ),
    **{
        kind: (
            "#1187: emitted by the page loop's unshipped-figure step, which a terminal "
            "resumed page skips; the document note and the CLI line read these events, and "
            "the page's own picture or mark is restored from the sidecar fields, not from "
            "the event -- so losing the event would lose only the report, which is the "
            "#252 shape this allowlist exists for"
        )
        for kind in UNSHIPPED_FIGURE_EVENT_KINDS
    },
    CONTROL_BYTES_KIND: (
        "#1306: the finalisation guard replaced control bytes of the layer with U+FFFD; a resumed "
        "terminal page restores the repaired text and never runs the guard again, so this event "
        "is the only record of how many bytes of which code points stood there. The page's mark "
        "comes from the published verdict"
    ),
    HIDDEN_FOOTNOTE_KIND: (
        "#1306: the guard removed the invisible tagged copy of a footnote because the printed "
        "copy is on the page; one event per wrapper. The restored page ships the stripped text, "
        "so without the replay the removal would have no record at all"
    ),
    TABLE_BLANK_LINES_DROPPED_KIND: (
        "the model's table had blank rows/columns removed before it was checked and shipped; the "
        "counts live only on this event, and a terminal resumed page skips the gate"
    ),
    TABLE_FURNITURE_REMOVED_KIND: (
        "#988: the table gate removed page furniture (a site menu) from the shipped text; the "
        "removed runs live only on this event, and a terminal resumed page skips the gate"
    ),
    **{
        kind: (
            "#1013: how a timed-out model candidate was re-judged on resume. Per-run, but the "
            "page it concerns becomes terminal and is not re-processed, so the record of why "
            "its text is what it is lives only on this event"
        )
        for kind in REJUDGE_EVENT_KINDS
    },
    NATIVE_TABLE_EXACT_PASS_KIND: (
        "#1181: the deterministic EXACT_PASS accept, emitted by the audit gate inside the "
        "page loop, which a terminal resumed page skips, while the run summary and "
        "audit_log.json count the kind. It is NOT what keeps the page marked, and the "
        "first version of this note said it was: a page the #1181 clause marks is WARNING, "
        "so _load_terminal_page refuses it and the page is re-OCR'd, which re-emits the "
        "event. The pages that DO resume carrying this kind are those where the gate emitted "
        "EXACT_PASS but then delegated to the page judge: the accepting reason is replaced, "
        "so the clause does not fire and the judged page can end SUCCESS (Fable, reviews of "
        "the #1181 diff)"
    ),
    "table_escalation_timeout": (
        "GH-851: emitted by _escalate_table_page, which a terminal resumed page skips; "
        "the shipped table is the unescalated incumbent"
    ),
    "table_escalation_refused": (
        "#1144: same emitter and the same consequence -- the shipped table is the "
        "unescalated incumbent, and tables_trust reads this kind to keep the page "
        'untrusted. The reason given here in rounds 1-2 ("a credentialed page can now '
        'SHIP carrying it") was WRONG and is corrected: that credential path was '
        "reverted and table_escalation_refused is still in "
        "CREDENTIAL_BLOCKING_EVENT_KINDS. The kind is replayed because its emitter "
        "_escalate_table_page is skipped by a terminal resumed page while tables_trust "
        "still reads it, exactly as its GH-851 siblings are, not because of #1144"
    ),
    "table_ladder_budget_exhausted": (
        "GH-974: the page's ladder budget ran out; the page is UNVERIFIED and this event "
        "is the record of WHY (the per-table unverified events only say rungs gave no verdict)"
    ),
    "table_escalation_withheld": (
        "GH-851: a page that lost its escalation because the provider was wedged; the "
        "record that it was never re-read lives only on this event"
    ),
    "judge_wedged_circuit_open": (
        "#987: the page-judge breaker opened on this page; the judge was shown wedged "
        "and later pages failed closed without it. A restored trigger page would "
        "otherwise lose the only record of why"
    ),
    TABLE_BINDING_ADJUDICATED_KIND: "GH-609: binding adjudication record",
    "table_crop_repair_unverifiable": (
        "#1205: the crop reading of this page's table was never verified, because the "
        "only thing that could have approved a patch is a text layer that may not serve "
        "as evidence. In TABLE_DISTRUST_KINDS and CREDENTIAL_BLOCKING_EVENT_KINDS, and "
        "emitted at the crop reread -- which a resumed page skips -- so without this the "
        "page comes back from a resume absent from tables_trust.json and with its "
        "credential restored. #1210 made that reachable: it admits accepted prior-OCR "
        "pages to the ledger, and on the Fed scans those are the pages this kind fires on"
    ),
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND: (
        "GH-609 round 3: neither a ladder terminal nor resolvable by one "
        "(tables_trust.NON_RESOLVABLE_DISTRUST_KINDS); records which boundary word "
        "geometry could not rule out as table content"
    ),
    TABLE_BINDING_BOUNDARY_RESOLVED_KIND: (
        "GH-609 round 4: the companion resolution event; dropping it would un-resolve "
        "a table a prior run proved clean"
    ),
    NATIVE_CELL_CHECK_VERIFIED_KIND: (
        "default-on native per-cell binding: terminal table outcome on a resumed page"
    ),
    NATIVE_CELL_CHECK_CONTRADICTED_KIND: (
        "default-on native per-cell binding: contradiction recorded this run only"
    ),
    NATIVE_CELL_CHECK_AMBIGUOUS_KIND: (
        "default-on native per-cell binding: inconclusive/skip outcome on a resumed page"
    ),
    NATIVE_CELL_CHECK_SKIPPED_KIND: (
        "default-on native per-cell binding: geometry skip on a resumed page"
    ),
    TABLE_POINT_REPAIRED_KIND: (
        "#1282: cells restored from the text layer before the page was finalized; emitted by "
        "_repair_dropped_points, which a terminal resumed page skips, and the only record of "
        "which cells the model read differently (the sidecar holds the repaired text)"
    ),
    TABLE_ROW_BINDING_CONTRADICTED_KIND: (
        "#1267: row labels proven not to bind to the page's text-layer values; emitted by "
        "_run_row_binding_check, which a resumed page skips, and in TABLE_DISTRUST_KINDS"
    ),
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND: (
        "#1267: row binding the text layer could not settle; same emission seam and trust listing"
    ),
    VISUAL_VALUES_NOT_TRANSCRIBED_KIND: (
        "GH-519 / GH-563: the chart lane's debt is a standing property of the page; "
        "the document note and CLI summary read this event"
    ),
    NO_WITNESS_BACKEND_KIND: (
        "#658: the witness state lives only on this event; dropping it downgrades "
        "the explanation to 'cause not recorded'"
    ),
    UNRESOLVED_MATH_KIND: (
        "#165: unresolved math is a standing property of the page's source; a resumed "
        "run would otherwise report a clean SUCCESS on missing mathematics"
    ),
    MATH_FONT_UNRECOVERED_KIND: "#140: same contract as UNRESOLVED_MATH_KIND, for math-font damage",
    LABEL_UNVERIFIED_KIND: (
        "#659: tables_trust.json reads it; its history must not disappear on resume"
    ),
    CORROBORATED_KIND: (
        "#1355: emitted by the page judge inside route_page, which a terminal resumed page "
        "skips; it is the audit-log record of which tokens the witness did not support itself"
    ),
    SKELETON_SUPPRESSED: (
        "#635: the only archive of a withheld grid (original_text, sha256); the CLI "
        "count is computed from these events"
    ),
    SKELETON_UNBOUND: "#635: travels with SKELETON_SUPPRESSED",
    GRID_RECONCILED: (
        "#734 Stage B: counters are computed from these events, and the restored body "
        "still carries WITHHELD where numbers were removed"
    ),
    GRID_CONTRADICTED: "#734 Stage B: travels with GRID_RECONCILED",
    GRID_RECONCILE_REFUSED: "#734 Stage B: the record that a chart-page grid went unchecked",
    CHART_DERIVATION: (
        "#635 Stage 1: calibration, crop digest and per-cell interval live only in the event"
    ),
    CHART_DERIVATION_REFUSED: "#635 Stage 1: the record of a refusal to derive",
    TABLE_SPACER_ROWS_DROPPED_KIND: (
        "#601 / #624b: the normalisation counters live only on these events"
    ),
    TABLE_WRAPPED_LABEL_MERGED_KIND: "#601 / #624b: travels with TABLE_SPACER_ROWS_DROPPED_KIND",
    DITTO_UNRESOLVED_KIND: (
        "#625: the ditto flag is a standing property of the shipped table; there is no "
        "resolving event to wait for"
    ),
    "native_encoding_hygiene_suspect": (
        "GH-819: emitted by _agentic_native_page, which a terminal resumed page skips; "
        "a suspect text layer is a property of the source"
    ),
    "native_unrecovered_symbol_glyphs": "GH-819: as native_encoding_hygiene_suspect",
    "possible_table_structure_not_reconstructed": "GH-819: as native_encoding_hygiene_suspect",
    ROTATED_QUARANTINE_KIND: (
        "GH-917: emitted by _plan_native_table_first, which runs only over pages not "
        "resumed; the quarantine is a standing property of the page's source grid"
    ),
    MODEL_RETRY_KIND: (
        "#1253 B3: emitted at the end of the page loop for a refused native grid handed to the "
        "model; a terminal resumed page skips that step, and the record of the attempt and "
        "its outcome lives only on this event"
    ),
    SHIP_GATE_KIND: (
        "GH-916: emitted by _plan_native_table_first (upright and rotated); the fault is "
        "a standing property of the native grid and records why native was rejected"
    ),
    "blank_page": (
        "#1100: emitted by the page loop's blank-page step, which a terminal resumed "
        "page skips; the document note and CLI line read this event"
    ),
    "dualpass_flagged": (
        "emitted by the page loop's dual-pass table check, which a terminal resumed page "
        "skips; in TABLE_DISTRUST_KINDS so dropping it silently clears tables_trust.json"
    ),
    "dualpass_crop_timeout": (
        "GH-166: emitted by the crop reread inside the page loop, which a terminal resumed "
        "page skips; in TABLE_DISTRUST_KINDS"
    ),
    "dualpass_crop_failed": (
        "GH-166: emitted by the crop reread inside the page loop, which a terminal resumed "
        "page skips; in TABLE_DISTRUST_KINDS"
    ),
    "native_table_verifier_warn": (
        "emitted by the page-loop table verifier, which a terminal resumed page skips; "
        "in TABLE_DISTRUST_KINDS"
    ),
    "native_table_verifier_hard_fail": (
        "emitted by the page-loop table verifier, which a terminal resumed page skips; "
        "in TABLE_DISTRUST_KINDS"
    ),
    "table_value_drift_unadjudicated": (
        "#259: emitted by the page-loop value guard, which a terminal resumed page skips; "
        "in TABLE_DISTRUST_KINDS and feeds document status/tables_trust.json"
    ),
    "value_guard_row_count_warning": (
        "emitted by the page-loop value guard, which a terminal resumed page skips; "
        "in TABLE_DISTRUST_KINDS"
    ),
    "source_evidence_table_reject": (
        "emitted by the page-loop source-evidence gate, which a terminal resumed page skips; "
        "in TABLE_DISTRUST_KINDS"
    ),
    "table_row_repetition_truncated": (
        "GH-97: emitted by the page-loop repetition guard, which a terminal resumed page "
        "skips; in TABLE_DISTRUST_KINDS"
    ),
    "table_unexplained_lanes": (
        "#123: emitted by the page-loop table escalation scorer, which a terminal resumed "
        "page skips; in TABLE_DISTRUST_KINDS"
    ),
    "table_not_scorable": (
        "#123: emitted by the page-loop table escalation scorer, which a terminal resumed "
        "page skips; in TABLE_DISTRUST_KINDS"
    ),
    "table_structure_failed": (
        "emitted both at analyze time (native) and inside the page loop (model-side "
        "header_unattributed); replayed with deduplication so model-side failures survive resume"
    ),
    "candidate_truncated": (
        "#645: emitted from discarded attempts that a terminal resumed page does not reload; "
        "in TABLE_DISTRUST_KINDS"
    ),
    "table_escalation_accepted": (
        "GH-96: emitted by _escalate_table_page, which a terminal resumed page skips; "
        "in RESOLVING_KINDS so dropping it un-resolves an escalated page on resume"
    ),
    "table_two_reader_verified": (
        "emitted by socr-refinalize-tables when two independent vision readers agree "
        "bidirectionally on a page's tables; in RESOLVING_KINDS so dropping it un-verifies "
        "a refinalized page on resume"
    ),
    "native_coverage_two_reader_verified": (
        "emitted by socr-refinalize-ncfail when two independent vision readers verify a "
        "native_coverage=FAIL / text_ink_unread page; must survive resume replay"
    ),
    "chart_table_arbitration": (
        "GH-150 B1: emitted inside the page loop when chart+table arbitration decides lane "
        "ownership; a terminal resumed page skips that step"
    ),
    "paid_reading_lifted_floor": (
        "#1359: emitted inside the page loop when a paid reading lifts a table floor; "
        "a terminal resumed page skips that step"
    ),
    "uncovered_text_in_chart_picture": (
        "#1407: emitted inside the page loop when uncovered text lies inside a shipped chart "
        "picture; a terminal resumed page skips that step"
    ),
    "source_evidence_table_extra_resolution": (
        "#1357: emitted inside route_page when extra table tokens are resolved; "
        "a terminal resumed page skips route_page"
    ),
    "numbers_disagree_with_second_reader": (
        "#1409: recorded on the page sidecar by the second-reader audit; replayed so resume "
        "does not drop the disagreement record"
    ),
    QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND: (
        "GH-1500: recorded post-selection when standalone qwen3vl table output ships without "
        "independent two-reader verification; in TABLE_DISTRUST_KINDS and replayed so resume "
        "keeps tables_trust.json and audit_log.json accurate"
    ),
}


def _resume_skippable(
    index,
    rel_key: str,
    checksum: str,
    fingerprint: str,
    out_dir: Path,
    *,
    equation_lane_retry_blocks: bool | Callable[[], bool] = False,
    table_judge_retry_blocks: bool | Callable[[list[str]], bool] = False,
    table_escalation_retry_blocks: bool | Callable[[], bool] = False,
) -> bool:
    """Whether a doc can be skipped by the resume gate.

    Canonically completed docs skip via :meth:`RootIndex.is_completed`. A
    PARTIAL doc additionally skips when its recorded checksum AND run
    fingerprint match and its output still exists: re-running the identical
    config cannot improve a partial result, and without this rule every doc
    demoted to AUDIT_FAILED (flagged native fallback, lost pages) would be
    re-processed at full provider cost on EVERY batch resume, forever.
    ``--reprocess`` still forces a retry (checked by the callers).

    ``equation_lane_retry_blocks`` closes the hole cold review round 2 found in
    P4-R's retry latch (finding 5). The per-page ledger check is downstream of
    THIS gate: ``process()`` consults the document gate before a
    ``DocumentState`` exists, so a document whose equation pages never reached
    a provider was skipped whole and the per-page latch was never read. Provider
    availability is transient and deliberately absent from the fingerprint, so
    everything this function checks can match while the document still holds an
    unread equation. When the caller passes True -- meaning the equation lane is
    enabled on this run -- a recorded pending retry refuses the skip.

    ``table_judge_retry_blocks`` (P1) applies the identical rule to the table
    judge ladder: when a recorded entry carries ``table_judge_retry_pending``
    and a table-judge rung is reachable now, the document skip is refused so
    the pending table is re-judged. When the ladder is disabled, strict_local is
    on, or all rungs remain unavailable, the entry remains skippable. The
    predicate is evaluated lazily only when the entry actually carries the
    latch, avoiding probes on ordinary or flag-off resumes.

    Re-running is then cheap rather than free: pages that DID finish are still
    restored by the per-page ledger, which is provider-aware and keeps skipping
    them, so an offline rerun re-opens the document without re-reading anything.
    """
    entry = index.files.get(rel_key)
    if entry:
        if entry.get("halt_retry_pending") is True:
            # GH-1001: the last run halted (PARTIAL_SAVE_VLM_TIMEOUT) and left pages
            # unprocessed. A wedged backend is transient, so the "re-running cannot
            # improve a partial result" rule below does not hold. Reopen the document;
            # the per-page ledger then reuses only the pages that finished.
            return False
        if entry.get("equation_lane_retry_pending") is True:
            blocks = (
                equation_lane_retry_blocks()
                if callable(equation_lane_retry_blocks)
                else equation_lane_retry_blocks
            )
            if blocks:
                return False
        if entry.get("table_escalation_retry_pending") is True:
            # GH-851: a page needed table escalation and never got it (timeout, or
            # withheld behind a still-outstanding call). Provider health is
            # transient and absent from the fingerprint, so everything else here
            # can match while the document still holds an unescalated table: same
            # shape as the equation-lane latch above. Asked lazily, only when the
            # entry carries the latch.
            blocks = (
                table_escalation_retry_blocks()
                if callable(table_escalation_retry_blocks)
                else table_escalation_retry_blocks
            )
            if blocks:
                return False
        if entry.get("table_judge_retry_pending") is True:
            # Cold review round 3, finding 1: ask about the rung(s) that were
            # ACTUALLY unavailable. A healthy rung 1 must not stand in for a
            # rung 2 that is still down -- that reopened the document and
            # re-ran the whole ladder on every resume. An entry written before
            # the rung list existed carries no kinds; the empty list means
            # "unknown", and the predicate falls back to asking about any rung,
            # which is the conservative reading for an old record.
            recorded = entry.get("table_judge_retry_rungs")
            kinds = [str(k) for k in recorded] if isinstance(recorded, list) else []
            blocks = (
                table_judge_retry_blocks(kinds)
                if callable(table_judge_retry_blocks)
                else table_judge_retry_blocks
            )
            if blocks:
                return False
    if index.is_completed(rel_key, checksum, fingerprint=fingerprint):
        return True
    if not entry or entry.get("status") != "partial":
        return False
    # NOTE (cold review round 1, finding 1): no unconditional lane-latch check
    # belongs here. A latch records a TRANSIENT external outage, and the only
    # question the gate asks is whether that outage is over: both lanes already
    # refused the skip above when their rung/provider is reachable NOW. Refusing
    # it a second time regardless of reachability would re-run the whole lane on
    # every resume of a persistent outage -- paying timeout x tables x rungs to
    # rediscover that the rung is still down -- which is exactly what the
    # docstring above rules out.
    if entry.get("checksum") != checksum:
        return False
    if not entry.get("fingerprint") or entry.get("fingerprint") != fingerprint:
        return False
    out = entry.get("output_path") or ""
    if not out:
        return False
    p = Path(out)
    if not p.is_absolute():
        p = out_dir / p
    return p.exists()


def _resume_verdict_is_permanently_unverifiable(
    raw_verdict: object, raw_mode: object = None
) -> bool:
    """Can this page's status never be resolved by reprocessing it?

    Decided on the recorded MODE. The name and this docstring used to describe a check over
    the CLAUSES, which is what the first version did and what the chart slice had to change:
    ``figure_text=UNKNOWN`` is produced by three sources and only one of them is
    unresolvable, so a clause-keyed test let unread figure crops skip for ever.

    #1145 slice 3. The check these clauses name does not exist to be run: the equation lane
    validates LaTeX syntax only and ``semantic_fidelity_verified`` is a hardcoded ``False``,
    so re-OCR'ing the page produces the same unverified reading and the same clause. Such a
    page is therefore final for the same input and config, exactly as a ladder REJECTED
    verdict is, and must skip-and-keep rather than be re-OCR'd on every resume for ever.

    Returns False for an empty clause list, so a CHECKED page is never admitted by this
    route -- it has no need of it, and the ordinary SUCCESS gate is the one that should
    decide it. Returns False on anything unparseable, and on a mode this build does not
    know, so doubt still reprocesses.
    """
    from socr.core.result import FailureMode as _FailureMode
    from socr.core.verdict import (
        PERMANENTLY_UNRESOLVABLE_MODES,
        PageVerdict,
        clause_is_reprocessable,
    )

    if not isinstance(raw_verdict, dict):
        return False
    try:
        verdict = PageVerdict.from_dict(raw_verdict)
    except Exception:
        return False
    if not verdict.clauses:
        return False
    try:
        mode = _FailureMode(str(raw_mode or ""))
    except ValueError:
        return False
    # The mode alone decides, and that is a reachability argument rather than a shortcut.
    #
    # An earlier version also required the clauses to say nothing more than the mode does,
    # on the reasoning that an extra clause might be a resolvable doubt. That check is
    # UNREACHABLE, and a mutant deleting it survived every test, which is how it was found.
    # The two unresolvable modes are set in exactly one place --
    # ``manifest._verdict_demotion_mode``, reached only by the demotion, which only fires on
    # a page that is still SUCCESS at the verdict step. On a SUCCESS page
    # ``derive_clauses`` returns the silent-success clauses and nothing else, so a page
    # carrying one of these modes cannot also be carrying a clause from a flag, the judge or
    # the ladder: those all arrive with demotions of their own, which leave the mode as they
    # found it.
    #
    # A page WARNING for another reason therefore reaches here with that reason's mode, or
    # with NONE, and is refused by the line above. Pinned by
    # ``test_an_admissible_mode_is_only_ever_set_by_the_verdict_demotion`` so the argument
    # fails loudly if a second writer of these modes ever appears -- which is the event that
    # would make the deleted check necessary again.
    # #1181: and the clause-level refusal, which is NOT redundant with the mode any more.
    # The argument above assumed one silent-success class per page. A page can now carry the
    # equation (or chart) clause AND the EXACT_PASS one; ``_merge_clause``'s mode
    # arbitration records the equation mode, which is permanent, while the other clause is
    # resolvable -- so the page skipped for ever with its table still unjudged. Measured
    # through the seam before this line existed. Doubt reprocesses, so the refusal is the
    # safe direction.
    if any(clause_is_reprocessable(clause) for clause in verdict.clauses):
        return False
    return mode in PERMANENTLY_UNRESOLVABLE_MODES


def _resume_prior_ocr_reading_was_accepted(
    raw_meta: object, raw_winning: object, *, flagged_by_this_run: bool
) -> bool:
    """#1192: is this sidecar an ACCEPTED model reading of an earlier-OCR page?

    #1156 Part A flags a page whose text layer is a PREVIOUS OCR run's reading rather than
    the document's own characters. Such a page is never native-trusted and is routed to a
    model. When the judge ACCEPTS that reading, the reading ships and the page is demoted
    from SUCCESS to WARNING carrying one clause, ``prior_ocr_layer=UNKNOWN`` -- not because
    anything was found wrong with it, but because one reading of a scan is one reading and
    the page must be MARKED rather than CHECKED.

    The ledger admits only a terminal SUCCESS page, so EVERY flagged page was re-OCR'd on
    every resume, for ever -- the precise non-convergence #713's and #1145's exceptions
    exist to prevent, reached through a third door. At Fed scale that is ~141,000 pages at a
    measured 3.39 GPU-s each, ~133 H100-hours per resume, for a reading that cannot change:
    same input, same fingerprint, same reading, same acceptance, same mark.

    So this is the FOURTH deliberate exception, and it is deliberately narrow. It admits a
    page only on POSITIVE evidence of that one outcome, and the REJECTED half of the same
    family -- the fail-closed floor, where the readers looked and said no -- is excluded and
    keeps re-reading exactly as today. That half is a pending owner ruling (#1192): a
    different rung might yet rescue it, which is not true of a reading already accepted.

    Every clause, and the single thing each one rules out:

    * ``prior_ocr_layer_suspect``, in the sidecar AND on the page THIS run just analysed
      -- the page is this family at all, and still is. The sidecar key is the UNION (a
      failed detector scan included), because that is the set the CLAUSE fires on, so it is
      the set for which "the only demotion is this mark" is true; requiring the current
      run to agree is what stops a transient failed scan being locked in for ever (see the
      ``flagged_by_this_run`` clause below).
    * ``prior_ocr_layer_text`` present and non-empty -- the sidecar is COMPLETE. Part A
      retains the earlier layer here, unshipped, as the one artefact Part B re-finalizes
      from with no re-OCR. Skipping a page whose retention is missing would make that work
      unrecoverable without ever saying so.
    * ``audit_passed is True`` -- the reading was ACCEPTED. This is the same credential the
      ordinary gate requires (GH-161: status says the extraction succeeded as an operation,
      only the audit verdict says the CONTENT was accepted), and it is the clause that
      excludes the floor, which is ``audit_passed=False`` by construction.
    * the engine is PRESENT and is not a native lane -- a MODEL read these pixels.
      ``native`` and ``chart_asset`` both ship the page's own ``native_text``, which on this
      family IS the suspect layer, so neither is a reading of the page that could be
      accepted in the sense this exception means. An ABSENT engine is refused too (r-uben's
      review, Grok P2): ``PageOutput`` defaults to ``engine=""`` beside
      ``audit_passed=True``, so an empty string would read as "a model read this" on a
      record that names no reader at all. No producer was found that reaches here in that
      state; the docstring says doubt is refused, so it is refused.
    * ``status`` is exactly WARNING and ``failure_mode`` is exactly
      ``PRIOR_OCR_LAYER_UNVERIFIED`` -- the ONLY demotion is this one.
      ``_demote_for_verdict`` never overwrites a more specific mode that is already there,
      so a page demoted for any other reason as well arrives here under that reason's mode
      and is refused.
    * the published verdict carries EXACTLY ONE clause, ``prior_ocr_layer=UNKNOWN`` -- the
      same statement read from the other side, and the one that stops a page whose table
      went unjudged or whose figure crop went unread from riding along on this exception.
      Strictly stronger than ``REPROCESSABLE_CLAUSE_CHECKS``: here no second clause of any
      kind is admitted.
    * ``table_ladder_incomplete`` is false -- the GH-359 forfeiture, on the same grounds as
      the D1b exception it was written for: if assemble had to backfill a terminal for a
      table on this page, that table was never witnessed, and a page skip-and-kept for ever
      would mean it never can be.

    Returns False on ANY doubt, including an unparseable verdict and a mode this build does
    not know. What this branch is protected by, stated exactly (the #1145 branch's comment
    got this wrong once): the run fingerprint, which hashes every shipped ``socr`` source
    file -- so any change to this logic re-OCRs the page -- the input checksum, the
    verdict's presence and successful parse, and the non-empty-body and
    failed-marker-body refusals in the caller. There is no finalized-body digest for this
    class, exactly as there is none for #1145's, so a hand-edited fragment restores
    verbatim here as it does on the SUCCESS path. Noted rather than half-built.
    """
    # Asked of ``manifest`` rather than respelled here: that module decides which lanes
    # ship the page's own ``native_text``, and on this family that text IS the suspect
    # layer. Two spellings of the same set could drift, and a drift in this direction
    # would admit a lane whose "reading" is the layer under suspicion.
    from socr.core.manifest import engine_ships_native_text
    from socr.core.verdict import Check, CheckResult, PageVerdict

    if not isinstance(raw_meta, dict) or not isinstance(raw_winning, dict):
        return False

    # The page is a #1156 flagged page, and its sidecar is complete.
    if raw_meta.get("prior_ocr_layer_suspect") is not True:
        return False
    # ... and THIS run's analysis says so too (Argon, design review). The siblings a few
    # hundred lines below -- ``minus_as_digit_suspect``, ``garbled_math_suspect``,
    # ``table_not_reconstructed_suspect`` -- all cross-check the FRESH ``PageState``
    # rather than trusting the cached one, because a suspicion flag is not in the run
    # fingerprint and so everything else can match while the current analysis disagrees.
    # This exception needs that check more than they do, not less: the flag is what
    # CREATED the demotion being carried forward.
    #
    # The shape that reaches it: ``prior_ocr_layer_suspect`` is a UNION that folds the
    # detector's FAILED SCANS in beside its positive findings (``state.py``:
    # ``prior_ocr_layer_scan_failed``), and a failed scan is transient -- a run that could
    # not decide demoted the page, and a run that CAN decide may find nothing wrong with
    # it. Without this line that page would be skip-and-kept under a mark its own
    # document no longer earns, and no later run could shed it.
    if not flagged_by_this_run:
        return False
    retained = raw_meta.get("prior_ocr_layer_text")
    if not isinstance(retained, str) or not retained:
        return False

    # An ACCEPTED reading, and a MODEL's.
    if raw_winning.get("audit_passed") is not True:
        return False
    engine = str(raw_winning.get("engine") or "")
    if not engine or engine_ships_native_text(engine):
        return False

    # Demoted by this mark, and by nothing else.
    if raw_winning.get("status") != PageStatus.WARNING.value:
        return False
    if raw_winning.get("failure_mode") != FailureMode.PRIOR_OCR_LAYER_UNVERIFIED.value:
        return False
    if raw_meta.get("table_ladder_incomplete"):
        return False
    try:
        verdict = PageVerdict.from_dict(raw_meta.get("verdict"))
    except Exception:
        return False
    return [(c.check, c.result) for c in verdict.clauses] == [
        (Check.PRIOR_OCR_LAYER, CheckResult.UNKNOWN)
    ]


def _is_document_failed_stub(md_path: Path) -> bool:
    """Is this file one THIS code wrote -- a document-failed mark and nothing else?

    #1145 review round 2. The overwrite refusal was "a markdown file already exists", which
    is right for real text and wrong for a previous run's own stub: a FAILED record is
    retried every batch, so on the second run the refusal fired on the stub itself, the
    writer reported False, ``output_path`` went empty, and the WARNING claimed existing text
    was kept when there was none -- a log line that would send someone looking for text that
    does not exist.

    ``fullmatch`` on the whole stripped file, not a search: a document whose real text merely
    CONTAINS such a line (a paper quoting one, a hand-written note) must still be protected.
    An unreadable file answers False, so the caller keeps it -- doubt protects content, which
    is the direction this whole guard runs in.

    No size bound, deliberately, and the first version of this function had one: a bare
    ``4096``, which is a magic number the repo forbids and which did real harm -- a detail
    longer than it made the next run refuse to rewrite its own stub and log that existing
    text had been kept, when there was none. Measured on the corpus: every
    ``unreadable_input`` detail is **103** characters (5 of 5), and the longest document
    ``error`` string socr has ever recorded is 2,906 (n=2,014; p99 1,522; median 451). So
    any cap in the region of the old one is below real data. And a bespoke bound here would
    be defending against something no neighbouring reader defends against -- ``_load_json``
    and the meter's ``_read_text`` read whole files -- so it would be a threshold with no
    basis rather than a safeguard.
    """
    from socr.core.marks import DOCUMENT_FAILED_MARK_RE

    try:
        body = md_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return False
    return bool(body) and DOCUMENT_FAILED_MARK_RE.fullmatch(body) is not None


def _equation_lane_availability_refusal(reason: str) -> bool:
    """Whether a refusal reflects TRANSIENT availability rather than config.

    Only an availability refusal latches the page for retry. A refusal the
    run fingerprint already describes -- strict-local versus a cloud model,
    a per-page cap, an exhausted budget -- reproduces identically on every
    rerun, so latching it would make the document permanently unskippable
    and change nothing about the outcome. Cold review round 2, finding 5.
    """
    if not reason:
        return False
    settled_by_config = (
        "strict-local forbids",
        "no configured price",
        "priced above",
        "cost cap",
        "cost budget",
        # Cold review round 4, N2: a model that RESOLVES to a backend this
        # transport cannot address is a supported deployment (the HPC vLLM
        # setup), not an outage. Latching it would refuse the document skip
        # on every rerun, restore the same page, and rewrite the latch --
        # idempotent resume defeated forever for that configuration.
        "resolves to backend(s)",
        # #1063: the same kind of settled refusal on an OpenAI-compatible run.
        "is not served by",
        "not configured; not falling back",
    )
    return not any(marker in reason for marker in settled_by_config)


def _reset_page_for_retry(
    state: DocumentState,
    page_num: int,
    snapshot: PageState,
    first_events: list,
    first: FinalizedPageRecord,
    ladder: list[ProviderProfile],
) -> None:
    """Put ``page_num`` back where it stood before its first attempt, keeping a record.

    ``snapshot`` is the page's state before the loop reached it; ``first_events`` are
    the events its first attempt emitted. They leave the run's audit stream (they
    describe a reading that is being replaced) and are kept whole in ``page_retry``,
    so nothing they said is lost, an empty provider answer included. Spend is a
    recorded fact, so the first attempt's cost stays on the page.
    """
    from socr.core.manifest import reading_holds_a_table

    spent = state.pages[page_num].page_cost_usd
    # #1156 Part B: the readings themselves are dropped with the first attempt, so
    # whether one held a table -- which keeps an earlier-OCR page off the masked
    # ending -- is recorded with its events.
    held_a_table = any(reading_holds_a_table(a) for a in state.pages[page_num].attempts)
    moved = {id(ev) for ev in first_events}
    state.events[:] = [ev for ev in state.events if id(ev) not in moved]
    fresh = copy.deepcopy(snapshot)
    fresh.page_cost_usd = spent
    # #1251: a judge call is a recorded fact, like spend: the first attempt's calls stay on
    # the page (the retry's calls follow them), and so does an unreadable history's flag.
    with _JUDGE_CALLS_LOCK:
        fresh.judge_calls = list(state.pages[page_num].judge_calls)
    fresh.judge_calls_unrestored = state.pages[page_num].judge_calls_unrestored
    fresh.judge_calls_prior_unavailable = state.pages[page_num].judge_calls_prior_unavailable
    fresh.page_retry = {
        "first_attempt": {
            "status": first.output.status.value,
            "failure_mode": first.output.failure_mode.value,
            "engine": first.output.engine,
            "ending": first.disposition.ending.value,
            "primary_reason": first.disposition.primary_reason.value,
            "audit_events": [ev.to_dict() for ev in first_events],
            "reading_held_a_table": held_a_table,
        },
        "retry_ladder": [p.id or p.engine.value for p in ladder],
    }
    state.pages[page_num] = fresh


def _normalize_legacy_unverified_event(detail: str, data: dict, latched: bool) -> tuple[str, dict]:
    """GH-581 cold review round 6, finding 1: bring a pre-GH-581
    ``table_ladder_unverified`` sidecar event up to the current contract
    on restore.

    A sidecar written before this ticket has no ``latched``/``cause``/
    ``guard_detail`` key at all, and its ``detail`` may still say
    "retryable on resume" unconditionally regardless of the page's real
    latch -- replaying it verbatim would repeat, on every resume of that
    corpus, the exact false promise this ticket fixes for fresh runs.

    ``latched`` is NEVER re-derived here -- it is the caller's already-
    restored ``ps.table_judge_retry_pending``, the one durable fact this
    event cannot disagree with. ``cause`` is selected ONLY where the
    legacy event's OWN typed fields prove it, never from the shape of
    what is absent:

    * the pre-existing GH-560 ``retryable: False`` marker (an explicit,
      deliberately-written typed fact, not a shape guess) proves
      ``CAUSE_NO_WITNESS``;
    * a ``rung_trail`` row with ``unavailable: true`` or ``refusal: true``
      proves ``CAUSE_RUNG_UNAVAILABLE`` (cold review round 7, finding 2:
      ``refusal`` is exactly as retry-latching as ``unavailable`` --
      same rule the fresh-emission classifier in ``_run_table_judge_gate``
      uses);
    * a row where BOTH bits are explicitly present and both ``False``
      proves the rung answered but was not accepted --
      ``CAUSE_RUNG_NOT_ACCEPTED`` (round 7, finding 2: a truly pre-581
      row never carries these keys at all, so their explicit presence,
      even when false, is itself the typed fact that separates "proven
      not-an-outage" from "unknown because untyped").

    Anything else -- including an empty trail with no witness-scope key
    at all, or a row missing the typed bits entirely, which merely LOOKS
    like one of the above -- falls to ``CAUSE_UNKNOWN``, the reserved
    fallback for a genuinely unclassified legacy state. Never touches
    ``table_judge_retry_pending``/``table_ladder_incomplete`` (the resume
    gate's own admission facts) or the page's disposition -- wording
    only, exactly like every other GH-581 fix.
    """
    from socr.judge.table_verdict import (
        CAUSE_DETAIL_PHRASES,
        CAUSE_NO_WITNESS,
        CAUSE_RUNG_NOT_ACCEPTED,
        CAUSE_RUNG_UNAVAILABLE,
        CAUSE_UNKNOWN,
    )

    rung_trail = data.get("rung_trail") if isinstance(data.get("rung_trail"), list) else []
    table_id = data.get("table_id", "this table")
    typed_rows = [row for row in rung_trail if isinstance(row, dict)]

    if data.get("retryable") is False:
        cause = CAUSE_NO_WITNESS
    elif any(row.get("unavailable") is True or row.get("refusal") is True for row in typed_rows):
        cause = CAUSE_RUNG_UNAVAILABLE
    elif any(row.get("unavailable") is False and row.get("refusal") is False for row in typed_rows):
        cause = CAUSE_RUNG_NOT_ACCEPTED
    else:
        cause = CAUSE_UNKNOWN

    retry_clause = "; retryable on resume" if latched else ""
    phrase = CAUSE_DETAIL_PHRASES[cause]
    new_detail = f"table {table_id} unverified by the judge ladder ({phrase}{retry_clause})"

    new_data = dict(data)
    new_data.setdefault("rung_trail", rung_trail)
    new_data.setdefault("witness_scope", "none")
    new_data["guard_detail"] = data.get("guard_detail")
    new_data["latched"] = latched
    new_data["cause"] = cause
    return new_detail, new_data
