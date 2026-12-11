"""Credential admission: which recorded events block a page credential, and the
judge-timeout winner it admits.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import logging

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_EXCEPTION,
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_TIMEOUT,
    JUDGE_OUTCOME_VERIFIER_ERROR,
    REJECTION_VERIFIER_ERROR,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.structure_selection import _grid_shaped_attempt

# One logger for the whole split: records keep the name they had before W3-02.
logger = logging.getLogger("socr.core.manifest")


def judge_timeout_candidate(p) -> PageOutput | None:
    """#1004: the model candidate whose PAGE judge TIMED OUT, if one exists on ``p``.

    Reads the TYPED ``judge_outcome`` of the candidate only (never reason text), and
    only a non-native reading that carries text. A candidate whose bytes some attempt
    COMPLETED a refusal of is not a timeout case: the refusal is the applicable answer
    and a completed rejection is never reinterpreted as a missing verdict.
    """
    for out in reversed(list(getattr(p, "attempts", None) or [])):
        if out is None or not (out.text or "").strip():
            continue
        if (out.engine or "").startswith(("native", "chart_asset")):
            continue
        if getattr(out, "judge_outcome", "") != JUDGE_OUTCOME_TIMEOUT:
            continue
        if superseding_rejection(p, out) is not None:
            continue
        return out
    return None


def native_untrusted_judge_timeout(p) -> bool:
    """#1004: native text ships because the judge timed out on the model read of a page
    whose native layer is known bad.

    Table-defect and structure-class pages are excluded: they own other endings (the
    #713 credential path, D3, the table-distrust modes) and keep them unchanged.
    """
    return bool(
        getattr(p, "needs_ocr_enhancement", False)
        and not p.is_structure_class()
        and not (
            p.native_table_structure_failed
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
        )
        and judge_timeout_candidate(p) is not None
    )


#: #713: the audit-event kinds that WITHHOLD the credentialed page-judge-timeout
#: stand-in. Astra's ruling names four families of "outstanding applicable hard
#: contradiction" -- value, structural, source-evidence, table-withholding -- and
#: this is their enumeration.
#:
#: Deliberately a NARROWED subset of ``tables_trust.TABLE_DISTRUST_KINDS``, not
#: that whole set. The drift guard in the tests pins BOTH directions -- the
#: subset relation AND the exact complement -- so a distrust kind added later
#: cannot be silently omitted from this policy by default. Exactly five kinds
#: are excluded, and only these:
#:
#: * ``table_not_scorable`` -- it says socr could not SCORE the page, not that
#:   anything contradicts it. Inability to measure is not a positive rejection.
#: * the four S1 kinds emitted at ASSEMBLE time
#:   (``structure_class_model_table_kept``,
#:   ``structure_class_ladder_exhausted_floor``, ``structure_class_row_corroborated``,
#:   ``structure_floor_overrode_ladder``) -- they are emitted BY the selection this
#:   predicate feeds, from its own result, so reading them here would make
#:   selection disagree with itself between the in-loop call and the assemble-time
#:   call over the same state.
#:
#: #713 round 2 (Astra P1-4): ``table_unexplained_lanes`` was in that exempt
#: list and no longer is. It is emitted when native lanes carry VALUES in
#: matched rows that map to no emitted column -- a reported OMISSION from the
#: shipped table, not an unscorable page. Admitting a stand-in over an
#: outstanding one ships a table known to be missing values under a credential
#: that says every table was accepted. Nothing retires it today, so it blocks;
#: when an explicit applicable resolution exists, retire it there, not by
#: exempting the kind.
CREDENTIAL_BLOCKING_EVENT_KINDS: frozenset[str] = frozenset(
    {
        # value
        "dualpass_flagged",
        "dualpass_crop_timeout",
        "dualpass_crop_failed",
        # #1205: the crop-repair fallback did not run, because the only thing that
        # could have APPROVED the patch is this page's own text layer, which is an
        # earlier OCR run (or a failed detection scan). Same family as the two crop
        # kinds above and it blocks for the same reason: a crop reading of this page's
        # table exists and nothing verified it, so admitting a stand-in that says every
        # table was accepted would admit it over an outstanding "verification never
        # completed". Nothing retires it today, so it blocks; when an explicit
        # applicable resolution exists, retire it there rather than exempting the kind.
        "table_crop_repair_unverifiable",
        # #1267: row labels proven not to bind to the page's text-layer values; a stand-in
        # credential must not say every table was accepted over it.
        "table_row_binding_contradicted",
        "table_row_binding_unverifiable",
        "native_table_verifier_warn",
        "native_table_verifier_hard_fail",
        "table_value_drift_unadjudicated",
        "value_guard_row_count_warning",
        # structural
        "table_structure_failed",
        "table_region_geometry_hard_fail",
        "table_region_unverifiable",
        "table_binding_boundary_unresolved",
        "table_row_repetition_truncated",
        "candidate_truncated",
        "d3_floor_model_table_kept",
        # source-evidence
        "source_evidence_table_reject",
        "source_evidence_table_label_unverified",
        "source_evidence_no_witness_backend",
        # ladder terminals other than acceptance, and the escalation failures
        "table_ladder_rejected",
        "table_ladder_unverified",
        "table_ladder_withheld",
        "table_escalation_refused",
        "table_escalation_timeout",
        # GH-851: a page that lost its escalation to a wedged provider.
        "table_escalation_withheld",
        # a shipped ditto mark nobody resolved
        "table_ditto_unresolved",
        # GH-1500: standalone qwen3vl table with unverified header alignment
        QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
        # a reported native-lane omission (#713 round 2)
        "table_unexplained_lanes",
    }
)


#: #713 round 2: the EXACT complement of the set above within
#: ``tables_trust.TABLE_DISTRUST_KINDS``. Written out rather than derived so the
#: drift guard pins what is exempt, not only what blocks: deriving it would make
#: every future distrust kind exempt by default and the guard would still pass.
CREDENTIAL_NON_BLOCKING_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "table_not_scorable",
        "structure_class_model_table_kept",
        "structure_class_ladder_exhausted_floor",
        "structure_class_row_corroborated",
        "structure_floor_overrode_ladder",
        # Default-on native cell check is advisory: distrust is recorded in
        # tables_trust.json but does not block #713 credentials unless
        # ``native_cell_gating`` demoted the page (table_ladder_disposition).
        "native_cell_check_contradicted",
        "native_cell_check_ambiguous",
        "native_cell_check_skipped",
    }
)


#: #713 round 3: the typed page-judge outcomes that are NOT an answer. An
#: attempt carrying one of these refused nothing -- the judge timed out, crashed,
#: or never ran because the deterministic verifier raised first -- so it can
#: never supersede another attempt's authority.
_MISSING_JUDGE_VERDICT_OUTCOMES: frozenset[str] = frozenset(
    {
        JUDGE_OUTCOME_TIMEOUT,
        JUDGE_OUTCOME_EXCEPTION,
        JUDGE_OUTCOME_VERIFIER_ERROR,
    }
)


def page_judge_timeout_attempt(p) -> PageOutput | None:
    """#713: the grid-authoring attempt whose PAGE judge TIMED OUT, if any.

    Reads the TYPED ``judge_outcome`` field only. A ``judge_reason`` that
    happens to contain the words "timed out" proves nothing -- that string is
    built by interpolating an arbitrary exception, so any provider or remote
    service can put those words in it, and the pre-#713 caches in existing
    corpora carry exactly that string with no typed outcome behind it.

    Structural gate is ``_grid_shaped_attempt``: the attempt must be a
    non-native reading that actually authored a table grid. A timed-out judge on
    a page with no grid is not this ticket's case and gets no new surfacing.
    """
    for out in (p.best_output, *reversed(list(p.attempts))):
        if out is None:
            continue
        if getattr(out, "judge_outcome", "") != JUDGE_OUTCOME_TIMEOUT:
            continue
        if _grid_shaped_attempt(out):
            return out
    return None


def reading_digests(out) -> frozenset[str]:
    """#713 round 3 (Astra P1): every digest that names THIS reading.

    A credentialed page exists in two byte-forms: the CANDIDATE the ladder and
    the page judge were run against, and the FINALIZED body that shipped -- the
    candidate plus the disclosure note. Resume restores the finalized form, so a
    supersession test that hashes only ``out.text`` is asking about the wrong
    bytes on every resumed page, and a later judge that refused the ORIGINAL
    candidate never matched it. The restored authority then shipped over a live
    refusal of the very reading it vouches for.

    Both digests name one reading, so both are returned. The credential's own
    ``candidate_sha256`` is the verified identity -- it was checked against the
    bytes before this page was ever admitted -- and ``finalized_sha256`` is what
    finalization stamped over the shipped body. Widening the identity can only
    make MORE refusals applicable, never fewer: nothing here admits anything.
    """
    from socr.core.page_credential import sha256_text

    digests = {sha256_text(getattr(out, "text", "") or "")}
    cred = getattr(out, "table_acceptance_credential", None)
    for key in ("candidate_sha256", "finalized_sha256"):
        value = cred.get(key) if isinstance(cred, dict) else getattr(cred, key, None)
        if value:
            digests.add(str(value))
    return frozenset(digests)


def rejection_of_reading(p, digests, *, exclude=None) -> PageOutput | None:
    """#713: an attempt on ``p`` that COMPLETED a refusal of one of ``digests``.

    A page judge that timed out on one rung left a missing verdict. If any rung
    then completed a verdict over the same reading and refused it, that answer
    is the applicable one and the timeout carries no authority at all -- yet the
    timeout search hands back the older credentialed attempt, which then ships
    (Astra round 2, case (b)).

    "The same reading" is decided by the candidate BYTES (see
    ``reading_digests``), never by position or provider identity: a rejected
    DIFFERENT crop candidate is a verdict about different text and must not
    invalidate an unchanged incumbent, which is why this is a digest comparison
    and not "any rejection on this page".

    ORDER IS NOT CONSULTED (Astra round 3). A restored credential is appended to
    a fresh ``PageState`` on resume, so it lands positionally AFTER a rejection
    that predates it; ranking by index would let the reload of an old authority
    outrank a live refusal simply by arriving later in a list. Between a MISSING
    verdict and a completed one there is nothing to sequence -- the completed
    one is the only answer that exists -- so every attempt on the page is
    considered and the direction of the test is fail-closed either way.

    "Completed" is read from the TYPED outcome and the rejection class, never
    from reason text. ``REJECTION_VERIFIER_ERROR`` and
    ``JUDGE_OUTCOME_VERIFIER_ERROR`` are excluded for the same reason a timeout
    is: the verifier broke, it did not refuse.
    """
    from socr.core.page_credential import sha256_text

    if p is None or not digests:
        return None
    candidates = [a for a in (getattr(p, "attempts", None) or []) if a is not None]
    best = getattr(p, "best_output", None)
    if best is not None and not any(a is best for a in candidates):
        candidates.append(best)
    for att in candidates:
        if exclude is not None and att is exclude:
            continue
        if getattr(att, "judge_outcome", "") in _MISSING_JUDGE_VERDICT_OUTCOMES:
            continue
        if sha256_text(getattr(att, "text", "") or "") not in digests:
            continue
        rejection = getattr(att, "rejection_class", None)
        if rejection and rejection != REJECTION_VERIFIER_ERROR:
            return att
        jo = getattr(att, "judge_outcome", "")
        # #1126-r6 / #1126-r9: source-evidence reject is a completed refusal only when
        # the witness could read and contradicted (``table_disputed``). An unverifiable
        # check (``table_unverifiable``) is unknown, not a refusal — it must not retire
        # a credentialed timeout stand-in on the same bytes.
        if jo == JUDGE_OUTCOME_SOURCE_EVIDENCE and not getattr(att, "table_unverifiable", ""):
            return att
        if jo == JUDGE_OUTCOME_COMPLETED and not att.audit_passed:
            return att
    return None


def superseding_rejection(p, out) -> PageOutput | None:
    """#713: a completed refusal of the bytes ``out`` stands for, if any."""
    return rejection_of_reading(p, reading_digests(out), exclude=out)


def _credential_admission_refusal(state, p, page_num: int, out) -> str:
    """#713: why this timed-out attempt may NOT be admitted, or "" when it may.

    The conditions that are independent of WHICH bytes are being verified --
    the ladder's own reduction, the outstanding hard contradictions, and a later
    completed rejection of the same reading. Shared by the fresh admission and
    by the restored-page ending so the two can never drift apart: a page that
    fails closed on the first run must not be admitted on the resume.
    """
    if getattr(p, "table_ladder_disposition", None) is not None:
        return "adverse table-ladder disposition"
    events = getattr(state, "events", None) or []
    blocking = sorted(
        {
            getattr(ev, "kind", "")
            for ev in events
            if getattr(ev, "page_num", None) == page_num
            and getattr(ev, "kind", "") in CREDENTIAL_BLOCKING_EVENT_KINDS
        }
    )
    if blocking:
        return f"outstanding contradiction ({', '.join(blocking)})"
    if superseding_rejection(p, out) is not None:
        return "a later completed verdict refused these bytes"
    return ""


def restored_credentialed_judge_timeout_winner(state, p, page_num: int) -> PageOutput | None:
    """#713 round 2 (Astra P1-1): the already-FINALIZED credentialed page.

    A credentialed page is written to the ledger as its SHIPPED body -- the
    judged candidate plus the disclosure notes finalization appended. Resume
    restores exactly those bytes and installs them as the page's attempt, and
    then ``_phase_assemble`` runs selection over the restored state again.
    ``credentialed_judge_timeout_winner`` verifies an UNFINALIZED candidate
    against ``candidate_sha256``, and the restored body is not those bytes, so
    the second selection refused it and the page collapsed to the fail-closed
    floor -- a resume silently destroyed the reading the first run shipped.

    This ending recognises the finalized body for what it is: verified against
    ``finalized_sha256``, the digest finalization stamped for exactly this
    purpose, and returned VERBATIM so no note is appended twice and the
    reassembled document is byte-identical to the original one.

    It is not a weaker check. The same refusals apply
    (``_credential_admission_refusal``), the credential must still cover every
    table the body emits with a real witness and a real rung, and an empty
    ``finalized_sha256`` -- a credential that was never finalized -- never
    verifies. Arbitrary finalized bytes are never blessed as judged bytes: the
    only bytes that pass are the ones whose digest finalization recorded.
    """
    from socr.core.page_credential import verify_credential

    out = page_judge_timeout_attempt(p)
    if out is None or not (out.text or "").strip():
        return None
    if out.failure_mode is not FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED:
        return None
    if out.status is not PageStatus.WARNING or out.audit_passed:
        return None
    if out.table_acceptance_credential is None:
        return None
    refusal = _credential_admission_refusal(state, p, page_num, out)
    if refusal:
        logger.debug("#713: p%d restored credential refused (%s)", page_num, refusal)
        return None
    verdict = verify_credential(
        out.table_acceptance_credential,
        candidate_text=out.text,
        finalized=True,
        page_num=page_num,
        document_checksum=getattr(getattr(state, "handle", None), "file_hash", "") or "",
        engine=out.engine or "",
        provider_id=out.provider_id or "",
        provider_model=out.provider_model or "",
        provider_backend=out.provider_backend or "",
        judge_outcome=getattr(out, "judge_outcome", ""),
    )
    if not verdict.valid:
        logger.debug(
            "#713: p%d restored credential refused (%s); the page fails closed",
            page_num,
            verdict.reason,
        )
        return None
    return out


def credentialed_judge_timeout_winner(state, p, page_num: int) -> PageOutput | None:
    """#713: the timed-out attempt a verified acceptance credential admits.

    Astra's ruling (2026-09-10), option (a) as a narrowly typed, flagged
    exception. A page judge that TIMED OUT rejected nothing -- yet today its
    attempt carries ``audit_passed=False``, so every strict pool refuses it and
    a page whose every table the ladder positively accepted ships the
    fail-closed floor instead (#713, BoE 2018 p1: a 3,539-character verified
    reading turned into total loss).

    The stand-in is admitted ONLY on positive proof, never on the absence of an
    adverse signal. Four conditions, all required:

    1. the attempt carries the TYPED timeout outcome (not a reason substring);
    2. a credential verifies against the bytes about to ship -- see
       ``core.page_credential.verify_credential``, which recomputes the
       candidate digest, document checksum, page number, attempt identity and
       judge outcome, and requires a completed acceptance with a real witness
       and a real rung for EVERY table the candidate emits. Selection does NOT
       check the run fingerprint (#713 round 2, Astra): it is pure and has no
       access to the live run's identity, and a caller that cannot compute it
       must not be able to satisfy the check by passing ``None``. The fingerprint
       is checked where it is known and where it matters -- the RESUME gate,
       which is the only path that admits a credential minted by a DIFFERENT
       run;
    3. the page's ladder reduction is not adverse
       (``PageState.table_ladder_disposition`` unset -- REJECTED, UNVERIFIED and
       WITHHELD all void it); and
    4. no blocking audit event stands against the page
       (``CREDENTIAL_BLOCKING_EVENT_KINDS``).

    ``audit_passed`` on the stored attempt is NOT touched, here or anywhere: it
    is the winner-SELECTION flag, and flipping it discards the page (the #252
    round-1 defect). The caller ships a demoted COPY.
    """
    from socr.core.page_credential import verify_credential

    out = page_judge_timeout_attempt(p)
    if out is None or not (out.text or "").strip():
        return None
    if out.table_acceptance_credential is None:
        return None
    refusal = _credential_admission_refusal(state, p, page_num, out)
    if refusal:
        logger.debug("#713: p%d timeout credential refused (%s)", page_num, refusal)
        return None
    verdict = verify_credential(
        out.table_acceptance_credential,
        candidate_text=out.text,
        page_num=page_num,
        document_checksum=getattr(getattr(state, "handle", None), "file_hash", "") or "",
        engine=out.engine or "",
        provider_id=out.provider_id or "",
        provider_model=out.provider_model or "",
        provider_backend=out.provider_backend or "",
        judge_outcome=getattr(out, "judge_outcome", ""),
    )
    if not verdict.valid:
        logger.debug(
            "#713: p%d timeout credential refused (%s); the page fails closed",
            page_num,
            verdict.reason,
        )
        return None
    return out
