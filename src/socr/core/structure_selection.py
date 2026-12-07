"""Structure-class selection helpers: flagged model output, grid attempts, row corroboration.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from enum import Enum

from socr.core.page_predicates import _NATIVE_TEXT_LANES, is_page_failed_marker
from socr.core.result import (
    REJECTION_AMBIGUOUS_DEFERRED,
    REJECTION_JUDGE_ONLY,
    WITNESS_REJECT_MODES,
    PageOutput,
    PageStatus,
)
from socr.core.state import layer_is_admissible_evidence

_COVERAGE_IMAGE_REF_RE = re.compile(r"^!\[Uncovered text page \d+ region \d+\]\(")


_COVERAGE_PAGE_MARK_RE = re.compile(r"^\[page \d+: uncovered text")


def coverage_parts(text: str) -> list[str]:
    """Public seam over ``_coverage_parts`` (#1050 step 2, round 4 item 8).

    ``_apply_text_coverage`` strips whatever this feature already wrote before
    writing it again, so a second apply changes nothing. It needs the SAME
    definition of "a coverage part" selection uses, or the two drift and the
    fallback carries a paragraph the apply step just removed. Cross-package
    imports of private names are forbidden (``test_package_layering``).
    """
    return _coverage_parts(text)


def _coverage_parts(text: str) -> list[str]:
    """Every #1050 part of *text*, in order: recovered blocks, region pictures, the mark.

    A step-2 block placed in reading order sits BEFORE the page mark, so a
    slice from the mark onward loses it (and, under ``--native-only``, the
    page then ships with neither the recovered words nor the image).
    """
    from socr.core.text_recovery import RECOVERED_MARK_RE

    parts: list[str] = []
    for para in (text or "").split("\n\n"):
        body = para.strip()
        if not body:
            continue
        if (
            RECOVERED_MARK_RE.search(body)
            or _COVERAGE_IMAGE_REF_RE.match(body)
            or _COVERAGE_PAGE_MARK_RE.match(body)
        ):
            parts.append(body)
    return parts


def _coverage_parts_to_carry(bo_text: str, have: str) -> list[str]:
    """The coverage parts of *bo_text* that *have* does not already contain.

    Counted, not merely tested (round 7, cubic). Two regions on one page can
    produce the SAME reading -- a repeated axis label, a "Source:" line -- and
    a membership test treated one copy in *have* as proof that both were
    there, so the second was silently dropped. Each part in *have* accounts for
    exactly one occurrence.
    """
    from collections import Counter

    remaining = Counter(_coverage_parts(have or ""))
    carry: list[str] = []
    for part in _coverage_parts(bo_text):
        if remaining.get(part, 0):
            remaining[part] -= 1
            continue
        carry.append(part)
    return carry


def _collapsed(text: str) -> str:
    """*text* with every run of whitespace reduced to one space."""
    return " ".join(text.split())


def _native_text_with_appends(p) -> str:
    """The native text INCLUDING content appended after extraction.

    ``p.native_text`` is frozen when the text layer is read. Later phases splice
    extra content onto the ``PageOutput`` object in place -- notably GH-36b's
    equation LaTeX sidecar -- without ever updating ``native_text``. Demoting a
    page's table trust must not silently revert it to that pre-append snapshot.

    Reading from ``attempts`` rather than ``best_output`` is deliberate and closes
    two distinct holes:

    * ``DocumentState.apply_result`` only promotes an ``audit_passed`` output to
      ``best_output``, so a page demoted for table distrust never has one at all
      on the deterministic path.
    * ``_score_per_page`` explicitly clears ``best_output`` when it demotes the
      latest attempt under ``--native-only``.

    ``attempts`` survives both. Only a *native* attempt whose text EXTENDS the
    frozen snapshot is accepted, so this can never substitute OCR text or
    different content for the native reading -- if nothing extends it, the
    snapshot is returned unchanged.
    """
    base = p.native_text or ""
    if not base:
        return base
    for attempt in reversed(p.attempts or ()):
        text = attempt.text or ""
        if not (attempt.engine or "").startswith("native") or len(text) <= len(base):
            continue
        # #1050 step 2 round 5, item 2: a recovered block is inserted INTO the
        # prose, at its reading-order position, so the decorated attempt no
        # longer starts with the snapshot and this test rejected it -- silently
        # dropping the GH-36b equation-crop sidecar from the fragment and the
        # final .md alike. The test runs on the attempt with this feature's own
        # paragraphs removed; what is RETURNED still carries them, so neither
        # the appends nor the coverage parts are lost.
        if text.startswith(base):
            return text
        stripped = text
        for part in coverage_parts(text):
            for sep in ("\n\n" + part, part + "\n\n", part):
                if sep in stripped:
                    stripped = stripped.replace(sep, "", 1)
                    break
        # Whitespace-normalised, because inserting a block promotes the native
        # text's own single newline to a blank line so the block reads as its
        # own paragraph. Removing the block cannot put that newline back, so an
        # exact prefix test would fail on the separator alone.
        # Only when a coverage part was ACTUALLY removed (round 6, repo soft 2).
        # Collapsing whitespace is safe for a text this feature just edited; on
        # an untouched attempt it would also collapse the line breaks that carry
        # meaning in a Markdown table, and accept a text that is not a true
        # extension of the snapshot.
        if stripped == text:
            continue
        if _collapsed(stripped).startswith(_collapsed(base)) and len(stripped) > len(base):
            return text
    return base


def kept_table_grid_defect(text: str) -> str:
    """The structural gate's own predicate, run for SURFACING, never for gating.

    #259 round 3. Round 2's blind spot was that a candidate which is both
    structurally defective and an ambiguous deferral is never gate-inspected --
    ``_apply_structural_gate`` returns a rejecting inner decision unchanged. The
    owner's ruling settles what to DO about that: a ragged grid is a thing to
    flag, not a reason to hand the page back to an ungridded native. So the
    predicate runs here, and its answer decorates the page instead of deciding
    it. String-only (no geometry, no page object), like the post-route recheck
    in ``orchestrator._phase_agentic``.
    """
    try:
        from socr.tables.structure_check import table_output_defect

        return table_output_defect(text, None, None) or ""
    except Exception:  # surfacing must never be able to break assembly
        return ""


def kept_table_flag_note(state, page_num: int, text: str) -> str:
    """The visible, greppable flag carried on a kept-but-flagged table.

    The owner's ruling is "keep the model version, carry the flag visibly".
    Status fields and audit JSON are not visible to someone reading the ``.md``,
    and this corpus is read by humans who cite from it -- so the doubt goes in
    the body, naming the disputed values, and says what to do about it.
    """
    reasons: list[str] = []
    for event in getattr(state, "events", []) or []:
        if getattr(event, "page_num", None) != page_num:
            continue
        if getattr(event, "kind", "") != "table_value_drift_unadjudicated":
            continue
        from socr.tables.native_verifier import describe_drift

        drifted = (getattr(event, "data", None) or {}).get("drifted_rows") or []
        described = describe_drift(drifted) if drifted else ""
        reasons.append(f"value drift ({described})" if described else "value drift")
    defect = kept_table_grid_defect(text)
    if defect:
        reasons.append(f"grid shape: {defect}")
    if not reasons:
        return ""
    return (
        f"[page {page_num}: flagged table kept — "
        + "; ".join(reasons)
        + " — verify against the source before citing]"
    )


def _credential_sha256_text(text: str) -> str:
    """``page_credential.sha256_text``, imported lazily to keep the module edge thin."""
    from socr.core.page_credential import sha256_text

    return sha256_text(text)


def flagged_model_page_output(p) -> PageOutput | None:
    """#259: the model output a flagged table page must ship instead of native.

    ``_winning_page_output`` returns ``best_output`` only while
    ``audit_passed`` is True, and the agentic router sets
    ``att.output.audit_passed = att.accepted`` for every attempt. So on a
    born-digital table page where the ladder accepted nothing, a model output
    that is fully PRESENT — real text, no floor, no hallucination verdict —
    fell through to the native branch and was replaced wholesale by the native
    reading.

    That substitution collapses two different outcomes: *the model produced
    nothing* and *the model produced something a check flagged*. Only the first
    is a reason to fall back. The second hands the page to native precisely
    when native is least able to arbitrate: the flag on these pages is a
    native-table-distrust flag, i.e. the pipeline's own record that the native
    text does not represent this table's grid. On the reference page
    ``table_not_scorable`` had already fired — the native layer parsed four rows
    that do not form a grid — at the moment native was chosen as the
    replacement.

    Returns the output to keep, or ``None`` to leave selection unchanged. The
    caller demotes it; this predicate never mutates ``audit_passed``, which is
    the winner-SELECTION flag and not a page-quality flag (flipping it discards
    the page's content, the #252 round-1 defect).

    Deliberately NOT widened beyond a table defect. A page demoted only by
    ``needs_ocr_enhancement`` (deficient native prose) keeps today's behaviour:
    there the model output was rejected on its own merits and native is a
    legitimate reading, so preferring a rejected model page could ship garbage
    over clean text.
    """
    if not (p.is_born_digital and p.native_text):
        return None
    # The two fail-closed floors are hard verdicts, not flags, and both ship an
    # explicit failure marker rather than native — so neither is the
    # substitution this fixes, and neither may be bypassed here.
    if getattr(p, "scanned_table_evidence_failed", False):
        return None
    if p.native_table_structure_failed and (
        getattr(p, "native_table_unverifiable", False)
        or getattr(p, "native_table_header_unattributed", False)
    ):
        return None
    if not (
        p.native_table_structure_failed
        or getattr(p, "native_table_unverifiable", False)
        or getattr(p, "native_table_structure_defective", False)
        or getattr(p, "native_table_header_unattributed", False)
    ):
        return None

    bo = p.best_output
    if bo is None or bo.audit_passed:
        return None
    if (bo.engine or "").startswith("native"):
        return None
    # ALLOWLIST, deliberately not a denylist of bad dispositions. A hard
    # rejection mutates nothing on the PageOutput -- the verifier's CERTAIN_FAIL
    # (``agentic.py``, ``vr.hard_fail``) and the winner-side structural gate both
    # return ``accept=False`` and leave status SUCCESS / failure_mode NONE, and
    # the orchestrator stores only ``accepted`` into ``audit_passed``. So a
    # "not ERROR and not HALLUCINATION" test cannot tell a table the value guard
    # positively proved wrong from the reference page's ambiguous
    # "paired/spanning headers — deferring to VLM". Keeping the former would
    # replace native with a table socr knows is corrupt. Unless the refusal was
    # positively identified as the soft kind, behave exactly as before.
    # GH-322 / GH-326: the allowlist widens from one soft rejection to both, but
    # only behind the presence gate.
    #
    # It was narrowed to AMBIGUOUS_DEFERRED alone because a hard rejection mutates
    # nothing observable on the PageOutput, so "not ERROR and not HALLUCINATION"
    # could not tell a table the value guard positively disproved from one it
    # merely deferred on. `rejection_class` was the only available proxy for "is
    # this model reading trustworthy".
    #
    # It is no longer the only one. The presence gate answers that question
    # directly from the page's own numbers, and measurement says it should be
    # trusted over the alternative: native was the LEAST accurate of three
    # readings (8/13 rows exact against a free local model's 12/13), so keeping a
    # correct model table out on the strength of a rejection label -- while
    # substituting a reading that loses row labels -- is the failure GH-259 named.
    #
    # JUDGE_ONLY is admitted because a judge refusal is a model's opinion, not
    # evidence; the page's own numbers outrank it. Everything else still falls
    # back, and an EMPTY rejection_class stays out: it is indistinguishable from
    # "never judged", and absence of evidence is not evidence.
    rejection = getattr(bo, "rejection_class", "")
    if rejection not in D3_SUPERSEDING_REJECTIONS:
        return None
    if rejection != REJECTION_AMBIGUOUS_DEFERRED:
        from socr.tables.escalation_canary import presence_verdict_from_text

        verdict = presence_verdict_from_text(
            p.native_text or "",
            bo.text or "",
            encoding_suspect=bool(
                getattr(p, "has_encoding_hygiene_suspect", False)
                or getattr(p, "has_corrupt_math", False)
            ),
        )
        # Only invention blocks. UNVERIFIABLE does not: a page whose text layer is
        # too damaged to adjudicate is exactly the page where native is least able
        # to arbitrate, which is this predicate's whole premise.
        if verdict.blocks_success:
            return None
    # "The model produced nothing" — the case that must still fall back.
    if not (bo.text or "").strip():
        return None
    # A positively-rejected reading, not a flagged one: an ERROR output, or one
    # a floor already overwrote with a failure marker, is not evidence of
    # anything and must not displace the native reading.
    if bo.status is PageStatus.ERROR or bo.failure_mode in WITNESS_REJECT_MODES:
        return None
    # The comparison being fixed is between two readings of a TABLE. If the
    # model emitted no grid at all on a table page it did not produce the thing
    # under comparison -- that is the "produced nothing" case for this
    # predicate's purposes, and native remains the only table reading there is.
    # Note this is a property of the model's own output alone; native structure
    # is never consulted as ground truth, which is the root error #259 names.
    from socr.tables.reconcile import has_authored_table_grid

    if not has_authored_table_grid(bo.text):
        return None
    return bo


#: #262: the dispositions on which an attempt may supersede the D3 fail-closed
#: floor. An ALLOWLIST of positively-identified SOFT refusals -- the reading was
#: refused by a judge, not refuted by a deterministic gate. Anything else,
#: including an empty ``rejection_class``, keeps the failed-table marker.
D3_SUPERSEDING_REJECTIONS: frozenset[str] = frozenset(
    {REJECTION_AMBIGUOUS_DEFERRED, REJECTION_JUDGE_ONLY}
)


def d3_floor_kept_model_output(p) -> PageOutput | None:
    """#262: the model attempt that must ship instead of the D3 marker.

    The D3 conjunction is a verdict on the native lane. When a model attempt
    authored a grid, shipping the failed-table marker would discard the page's
    model reading, prose, and equations along with the native table.

    #1253 B3: returns ``None`` on a page whose refused native grid was handed to the
    model (``native_table_model_retry``). The retry's contract is that an accepted reading
    replaces the marker and a reading that is NOT accepted leaves the marker. Without this
    exemption a judge-only refusal on a retried page (REJECTION_JUDGE_ONLY /
    AMBIGUOUS_DEFERRED) would ship the refused model grid here as UNACCEPTED_OUTPUT_KEPT:
    on the chart-like row_count pages that is a grid built from axis ticks.

    Returns the output to keep, or ``None`` to leave the floor firing. The
    caller demotes a COPY; this predicate never mutates anything, and in
    particular never touches ``audit_passed``, which is the winner-SELECTION
    flag and not a page-quality flag (flipping it discards the page's content —
    the #252 round-1 defect).

    ALLOWLIST, never a denylist. Round 1 of this fix reasoned that because the
    alternative here is a marker with zero content rather than #259's complete
    native reading, "we do not know why this rung was refused" was good enough
    to keep. It is not, and the counterexample is exact: the verifier's
    CERTAIN_FAIL path (``agentic.py``, ``vr.hard_fail``) returns
    ``accept=False`` and mutates NOTHING on the ``PageOutput`` -- status stays
    SUCCESS, ``failure_mode`` stays NONE -- so a grid the value guard
    POSITIVELY REFUTED for a numeric-multiset or label-binding mismatch passed
    every one of those rules and would have shipped over a fail-closed floor.
    A denylist of bad dispositions cannot see a disposition that was never
    written; only an allowlist of good ones is fail-safe. An empty
    ``rejection_class`` means "socr cannot say why this was refused" and keeps
    the marker.

    The allowlist is the two dispositions on which socr can positively say the
    refusal was SOFT -- no deterministic gate refuted the reading, a judge did:
    ``REJECTION_AMBIGUOUS_DEFERRED`` (#259: the verifier reached AMBIGUOUS and
    deferred) and ``REJECTION_JUDGE_ONLY`` (#262: the verifier found nothing to
    refute and the inner judge alone refused). Both are written before the
    structural gate runs, so a gate rejection is never mistaken for either.
    ``flagged_model_page_output`` deliberately keeps the narrower one-value
    allowlist: its fallback is a real native reading, so it can afford to.

    Selecting among qualifying candidates is then a choice between readings
    socr has NO evidence to rank -- ladder position is not quality, and the
    most escalated rung is not the best one. So ``best_output`` wins when it
    qualifies: ``_best_effort`` already picked it as the most trustworthy
    attempt, which is a judgement rather than an ordering. Only when the winner
    was cleared or does not qualify does ladder order break the tie, and the
    audit event records that the choice was unranked.

    Also excluded, on either list: an ERROR output, a HALLUCINATION verdict,
    empty text, a native-lane reading (native is precisely what the floor
    distrusts), and text that is itself a failure marker (the GH-90 floor
    overwrites ``best_output.text`` in place).
    """
    if not (
        p.is_born_digital
        and p.native_text
        and p.native_table_structure_failed
        and (
            getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_header_unattributed", False)
        )
        and bool(p.attempts)
    ):
        return None
    if getattr(p, "native_table_model_retry", ""):
        return None
    # GH-90's scanned floor is a different lane and is not reachable from here
    # (it requires ``not is_born_digital``), but a page carrying its flag must
    # never be rescued by this path either.
    if getattr(p, "scanned_table_evidence_failed", False):
        return None
    # #263 owns the disposition of a page whose native text is shredded. D3 is
    # earlier in winner selection, so declining here preserves the existing D3
    # floor instead of letting #262 silently choose a model on #263's behalf.
    if getattr(p, "native_rotated_text_shredded", False):
        return None

    from socr.tables.reconcile import has_strict_table_grid

    def _qualifies(out: PageOutput) -> bool:
        if out is None:
            return False
        if getattr(out, "rejection_class", "") not in D3_SUPERSEDING_REJECTIONS:
            return False
        # ``chart_asset`` ships native_text plus a PNG reference. Relabelling
        # the text does not make it independent evidence capable of overriding
        # the D3 floor that distrusts that same native text (#265).
        if (out.engine or "").startswith(_NATIVE_TEXT_LANES):
            return False
        text = (out.text or "").strip()
        if not text or is_page_failed_marker(text):
            return False
        if out.status is PageStatus.ERROR or out.failure_mode in WITNESS_REJECT_MODES:
            return False
        return has_strict_table_grid(text)

    if _qualifies(p.best_output):
        return p.best_output
    for out in reversed(list(p.attempts)):
        if _qualifies(out):
            return out
    return None


def _grid_shaped_attempt(out: PageOutput | None) -> bool:
    """Whether ``out`` is a non-native reading that authored a table grid,
    with NO judge/rejection verdict applied either way.

    TICKET-A1b (#634): split out of ``_grid_authored_attempt`` so the row-
    corroboration fallback below can score every STRUCTURALLY plausible
    candidate, including one the value guard hard-rejected on a stale
    multiset check -- second-guessing exactly that guard is why the fallback
    exists (a flattened/relabelled row is multiset-identical to a correct one
    and can be hard-rejected today even though the row-level ORDERED check
    below would clear it). ``_grid_authored_attempt`` keeps the judge gate for
    S1 case (i)'s own pool; both pools call this same structural half so they
    cannot drift apart on what "authored a grid" means in the first place.

    A native-engine reading is never a candidate -- C1 forbids native from
    authoring the GRID on a structure-class page, full stop; native's PROSE
    ships separately, untouched, via the last-resort WARNING branch below.

    GH-268 centralizes "authored a grid" in ``has_strict_table_grid``. S1
    must use the same structural contract as the earlier D3 and #259 branches;
    otherwise an output one branch rejects can be selected by this later one.
    """
    if out is None:
        return False
    if (out.engine or "").startswith(_NATIVE_TEXT_LANES):
        return False
    text = (out.text or "").strip()
    if not text or is_page_failed_marker(text):
        return False
    if out.status is PageStatus.ERROR or out.failure_mode in WITNESS_REJECT_MODES:
        return False

    from socr.tables.reconcile import has_strict_table_grid

    return has_strict_table_grid(text)


def _grid_reading_attempt(out: PageOutput | None) -> bool:
    """Whether ``out`` is a non-native reading that authored ANY table
    reading, ragged body allowed -- the row-corroboration fallback's own
    candidate pool.

    TICKET-A1b (#634), measured against the real ECB fixture cache: a
    statistical table's own printed layout routinely stacks more than one
    spanning-header-shaped row above the numeric body (a units line, a
    grouped-column label row, a bare column-index legend row -- see
    ``row_corroboration.is_column_index_row``'s own docstring for the same
    convention), so ``has_strict_table_grid``'s uniform-body-width
    requirement rejects the ENTIRE block before row corroboration ever gets
    to look at it -- measured 0/6 real qwen/gemini fixture candidates
    passing ``has_strict_table_grid`` where the numeric body rows
    underneath corroborate cleanly. ``has_authored_table_grid`` (#259's own
    ragged-body-tolerant predicate) is used instead, matching
    ``row_corroboration``'s own module contract: ``table_blocks`` is
    deliberately not ``binding.parse_grid`` for the identical reason ("gives
    up on the WHOLE block the first time a row does not [match column
    counts]"). Deliberately a SEPARATE predicate from ``_grid_shaped_attempt``
    rather than a parameter on it, so S1 case (i)'s own strict pool
    (``_grid_authored_attempt``) and its existing floor-fixture tests are
    untouched by this widening.
    """
    if out is None:
        return False
    if (out.engine or "").startswith(_NATIVE_TEXT_LANES):
        return False
    text = (out.text or "").strip()
    if not text or is_page_failed_marker(text):
        return False
    if out.status is PageStatus.ERROR or out.failure_mode in WITNESS_REJECT_MODES:
        return False

    from socr.tables.reconcile import has_authored_table_grid

    return has_authored_table_grid(text)


def _grid_authored_attempt(out: PageOutput | None) -> bool:
    """Whether ``out`` is a model-authored reading that authored a table grid
    and was never POSITIVELY hard-rejected by the still-live value guard /
    structural gate.

    S1 ships no binder (R2: "selection ships first WITHOUT the binder"). The
    multiset-based value guard that produces today's hard rejects is not
    deleted until S2's verifier rewiring (C4: deleting it early, without the
    two-directional replacement, "is a regression") -- so until S2 lands, a
    CERTAIN_FAIL is still the strongest signal this codebase has that a grid
    is wrong, and S1 must not override it. Gated on the SAME allowlist
    ``flagged_model_page_output`` (#259) already uses --
    ``REJECTION_AMBIGUOUS_DEFERRED`` -- for the same fail-safe reason theirs is
    an allowlist and not a denylist: a hard reject (``vr.hard_fail``, the
    winner-side structural gate) mutates NOTHING on the ``PageOutput`` --
    status stays SUCCESS, ``failure_mode`` stays NONE, ``rejection_class``
    stays "" -- so an empty ``rejection_class`` is indistinguishable from "no
    judge ever ran" and must default to distrust, not to "authored a grid,
    ship it."
    """
    if not _grid_shaped_attempt(out):
        return False
    return bool(
        out.audit_passed or getattr(out, "rejection_class", "") == REJECTION_AMBIGUOUS_DEFERRED
    )


def minus_as_digit_suspect(p) -> bool:
    """#913/#990: the native text layer reads a minus as the digit "2" or carries a control
    byte before a number, or either scan failed (unknown is not clean)."""
    return bool(
        getattr(p, "minus_as_digit_hits", 0)
        or getattr(p, "minus_as_digit_scan_failed", False)
        or getattr(p, "control_byte_digit_hits", 0)
        or getattr(p, "control_byte_scan_failed", False)
    )


def _invisible_text_suspect(p) -> bool:
    """#961: the page is a scan whose old invisible OCR layer is the native text, or the
    scan for that failed (unknown is not clean)."""
    return bool(
        getattr(p, "invisible_text_over_raster", False)
        or getattr(p, "invisible_text_scan_failed", False)
    )


def _model_attempt_ran(p) -> bool:
    """#1027: a non-native reading was attempted on this page (accepted or not).

    The no-provider sentinel carries an empty engine and is not a reading.

    The native and chart lanes exist without any model rung ever running, so their
    attempts do not count.
    """
    return any((a.engine or "") and not a.engine.startswith(_NATIVE_TEXT_LANES) for a in p.attempts)


def detector_boxes_complete(p) -> bool:
    """A positive ``detected_table_count`` with one usable box per detected table.

    ``find_tables()`` evidence, taken before reconstruction. The #1144 recovery gate in
    ``table_floor_text_for_source`` reads exactly this (count == boxes, count > 0); factored
    out so the D3 widening reads the same predicate rather than a second copy.
    """
    boxes = getattr(p, "detected_table_bboxes", None) or []
    count = getattr(p, "detected_table_count", 0)
    return type(count) is int and count > 0 and len(boxes) == count


def d3_no_model_reading(p) -> bool:
    """#1266 merge gate (Finding 18, option (b)): a BOX-BACKED failed table, no model reading.

    Widens the D3 floor's conjunction: a page whose native table structure FAILED with no
    model attempt (empty ladder plus ``native_first``, ``--native-only``, a provider outage)
    otherwise declined D3 (no unverifiable/header flag) and S1 (no non-native attempt) and
    shipped the failed native grid at WARNING.

    Only with a detector box (``detector_boxes_complete``). A ``find_tables()`` box is
    independent geometric evidence that a table is there; the ``has_tables`` lane heuristic
    alone is not (GH-655 census: 400 false flags across 68 Fed documents), and the providerless
    loop stamps ``native_table_structure_failed`` on every ``has_tables`` page. A page with a
    box takes the geometry floor, which keeps its sentences; a box-less page would fail closed
    to the bare marker and lose its prose, so it keeps today's route exactly. A page WITH a
    model attempt is untouched. One named predicate for the D3 entry and every mirror of it.
    """
    return not _model_attempt_ran(p) and detector_boxes_complete(p)


def garbled_math_suspect(p) -> bool:
    """#960: the native text layer garbled the page's mathematics, or the scan for that
    failed (unknown is not clean)."""
    return bool(
        getattr(p, "garbled_math_signals", None) or getattr(p, "garbled_math_scan_failed", False)
    )


def table_not_reconstructed_suspect(p) -> bool:
    """GH-994: a caption plus table structure on a page detection found no table on."""
    return bool(getattr(p, "table_not_reconstructed", False))


def figure_words_unread_suspect(p) -> bool:
    """#1053: a figure crop on the page holds no native word, so its words are unread."""
    return bool(getattr(p, "figure_words_unread", False))


def text_ink_unread_suspect(p) -> bool:
    """#1050: trusted-native ink looks like text with no visible layer over it."""
    return bool(getattr(p, "text_ink_unread", False))


def text_coverage_unknown_suspect(p) -> bool:
    """#1050: the coverage check could not run or decide."""
    return bool(getattr(p, "text_coverage_unknown", False))


def _truncated_grid_reading_ids(p) -> frozenset[int]:
    """TICKET-A2 (#645): ``id()`` of every ``_grid_reading_attempt`` candidate
    on this page that ``structure_check.table_truncated`` flags, scored
    across ALL of them -- best_output and every attempt, deduplicated -- not
    scoped to whichever narrower pool (strict or corroboration) happens to be
    asking.

    That wider universe is load-bearing, not cosmetic: the ticket's own live
    fixture (ECB economic bulletin p2, 2026-09-07) has the S1 STRICT pool
    holding ONLY the truncated qwen candidate (14/417 words, ends mid-flag)
    while the complete qwen candidate (414/417) only ever clears the WIDER
    ``_grid_reading_attempt`` pool the corroboration fallback scores against.
    Comparing truncation only within the strict pool would see a single-member
    pool and have nothing to compare against, so the truncated one would ship
    unchallenged -- scoring against the union of both pools' membership is
    what lets ``_strict_grid_authored_pool`` see that a complete reading
    exists at all and empty itself in favour of it.

    Returns an empty set when every candidate truncates (a truncated reading
    is still the only evidence there is -- TICKET-A2's own "if it is the only
    candidate, it still ships, flagged" clause) or when fewer than two
    candidates exist to compare.
    """
    # #1205 round 1 (Argon P0 1.2): term (b) of ``table_truncated``
    # (``_truncated_row_shortfall``) scores the candidate's row count against the
    # page's OWN text layer, so on a suspect page a judge-accepted reading is called
    # truncated on the strength of an earlier OCR run -- and is then replaced by a
    # lower-confidence sibling or dropped to the structure-class floor. Measured: a
    # correct 18-row reading against 20 layer bands is flagged, and is not flagged
    # with the layer excluded.
    #
    # The layer is dropped, NOT the whole predicate: term (a)
    # (``_final_row_truncated``) reads the candidate's own markdown and nothing else,
    # so it keeps firing. Passing no words is exactly what this scorer sees on a page
    # with no text layer, which it already handles.
    words = (getattr(p, "native_words", None) or []) if layer_is_admissible_evidence(p) else []
    seen: set[int] = set()
    universe: list[PageOutput] = []
    for out in [p.best_output, *p.attempts]:
        if out is None or id(out) in seen or not _grid_reading_attempt(out):
            continue
        seen.add(id(out))
        universe.append(out)
    if len(universe) < 2:
        return frozenset()

    from socr.tables.structure_check import table_truncated

    flags = {id(out): table_truncated(out.text or "", words) for out in universe}
    if not any(flags.values()) or all(flags.values()):
        return frozenset()
    return frozenset(oid for oid, truncated in flags.items() if truncated)


def _truncated_candidate_events(page_num: int, truncated_engines: tuple[str, ...]) -> list:
    """TICKET-A2 (#645): one ``candidate_truncated`` ``AuditEvent`` per
    dropped engine.

    Pulled out of ``_select_page_output_tagged`` as a comprehension-built
    list rather than an in-place ``for`` loop: R7 (test_r7_winner_kind_tags.py)
    asserts that cascade function's body is loop-free by AST inspection, since
    a loop there could break the "exactly one ending per page" guarantee the
    ``SelectionProvenance`` tag depends on. This helper's own loop is outside
    that function entirely, so the guarantee is untouched.
    """
    from socr.core.audit_log import AuditEvent

    return [
        AuditEvent(
            page_num=page_num,
            kind="candidate_truncated",
            engine=truncated_engine,
            detail=(
                "TICKET-A2 (#645): dropped as a grid-winner "
                "candidate -- ends mid-emission (a final row "
                "breaking the block's own style, or a numeric "
                "row-count shortfall past A1b's own row-count "
                "allowance) and another candidate on this page "
                "is not truncated"
            ),
        )
        for truncated_engine in truncated_engines
    ]


def _strict_grid_authored_pool(p) -> list[PageOutput]:
    """S1 case (i)'s own candidate pool: every judge-cleared grid-authored
    attempt, ``best_output`` first.

    Factored out of ``structure_class_grid_winner`` (TICKET-A1b, #634) so it
    and the corroboration fallback's own gate agree, byte-for-byte, on when
    this pool is non-empty -- the fallback must never fire when case (i)
    already has something to ship.

    TICKET-A2 (#645): a candidate ``_truncated_grid_reading_ids`` flags is
    dropped from this pool whenever ANY candidate for the page (not only this
    pool) is not truncated -- a truncated reading must never beat a complete
    one, and must not block the corroboration fallback from reaching a
    complete one either. If dropping truncated candidates would empty an
    otherwise non-empty pool, it empties: that is the whole point (the
    ticket's own live fixture -- see ``_truncated_grid_reading_ids``'s
    docstring), and lets ``_row_corroborated_grid_winner`` run instead of a
    truncated candidate shipping via case (i).
    """
    if _grid_authored_attempt(p.best_output):
        pool = [p.best_output]
    else:
        pool = [out for out in p.attempts if _grid_authored_attempt(out)]
    truncated_ids = _truncated_grid_reading_ids(p)
    if truncated_ids:
        pool = [out for out in pool if id(out) not in truncated_ids]
    return pool


def _union_bbox(
    bboxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    """Smallest box covering every bbox in *bboxes*, or ``None`` if empty.

    TICKET-A1b (#634) disclosed simplification: a page can carry more than
    one ``detected_table_bboxes`` entry, and ``corroborate_rows`` takes a
    single region. Scoring against the union rather than splitting per-table
    is deliberate: ``corroborate_rows`` already scores every markdown table
    BLOCK it finds against one region, so a multi-table page is handled at
    the block level already -- the union only widens the native-word filter,
    it does not merge table blocks.
    """
    if not bboxes:
        return None
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


#: TICKET-A1b (#634) round 2 (owner correction, 2026-09-06): the minimum
#: share of a candidate's own numeric body rows (``RowCorroboration.total``)
#: that the union of a page's ``detected_table_bboxes`` must expose as
#: native numeric bands (``RowCorroboration.native_numeric_rows``) before
#: that bbox-scoped region is trusted at all. Below this share the detector
#: has under-covered the table (a partial box, or one block of a
#: multi-block annex table), and scoring against it turns a genuinely
#: corroborating candidate's own numbers into false "extras" -- the exact
#: defect the owner's second ruling identified: all six census fixtures'
#: bbox-union coverage measured 0.10-0.69 (16/39, 18/39, 5/39, 4/14, 25/36,
#: 23/36) while the SAME six fixtures' whole-PAGE coverage measured 1.28-1.93
#: (50/39, 51/39, 50/39, 27/14, 50/36, 46/36) -- see
#: ``docs/log/2026-09-06_A1b-corroboration-selection.md``. 0.75 sits with
#: margin below every measured full-page ratio and above every measured
#: under-covering one; no finer anchor exists in the data than that gap.
REGION_COVERAGE_MIN_SHARE: float = 0.75


class RowShapeOutcome(str, Enum):
    """TICKET (#714) round 2: what A1b's row-shape reconciliation found.

    Three-valued because two different facts previously shared one ``False``,
    and one of them is not a refusal at all. ``SHORTFALL`` means the page has
    numeric column lanes and the candidate's row count does not reconcile with
    the native one -- rows were dropped. ``NOT_RECONCILABLE_TEXT_TABLE`` means
    the comparison does not apply to this page, so the numeric-row
    corroboration route cannot carry this candidate and some other route must.
    Both decline admission; only the second is recoverable by evidence of a
    different kind, which is why it is surfaced separately all the way to the
    CLI.
    """

    #: counts reconcile -- no objection from this check
    RECONCILED = "reconciled"
    #: the page has lanes and the candidate is short of the native row count
    SHORTFALL = "row_shape_shortfall"
    #: no recurring numeric column lanes: this check does not apply here.
    #: Value matches ``FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE`` so
    #: the reason reads the same in the sidecar as in the audit stream.
    NOT_RECONCILABLE_TEXT_TABLE = "row_shape_not_reconcilable_text_table"


def _row_shape_reconciliation(words: list, markdown: str) -> RowShapeOutcome:
    """TICKET-A1b (#634) round 3 (owner redesign, 2026-09-06): closes the
    A1->A2 truncation window with a SHAPE-based check, not a geometric one.

    Rounds 1-2 anchored the row-count-allowance and edge-row checks to
    ``detected_table_bboxes``, then (when that under-covered) to a
    band-run extended by a distance tolerance. Both failed: measured
    against all six census fixtures, the detector's own bboxes sit
    entirely OUTSIDE the numeric body (bulletin p1's bbox ends at y=258;
    its data rows run 275.8-635.2 -- see the filed detector issue), and a
    pitch-based distance tolerance cannot separate "next block of the same
    multi-block table" (report p3's own internal section-heading gap,
    48.4pt, 6.31x its row pitch) from "table ended, footnote starts"
    (bulletin p1's real boundary, 20.15pt, 2.62x its row pitch) -- the
    former is LARGER than the latter, so no threshold, raw or
    pitch-normalized, admits one while excluding the other.

    This check instead asks whether native page has as many TABLE-SHAPED
    rows as the candidate claims to have emitted, using the candidate's OWN
    numeric body rows to define what "table-shaped" means -- no distance or
    geometry involved:

    - ``ROW_SHAPE_MIN`` is data-derived per candidate: the minimum numeric-
      token count over the candidate's own ``numeric_body_rows``. A footnote
      band (one bare number), a date/label-only band, and a value-less
      section-heading band (zero numeric tokens) are all narrower than any
      real data row and fall out on their own -- no named constant needed.
    - ``native_table_rows`` counts every native baseline band on the WHOLE
      PAGE (``region=None``, matching what ``corroborate_rows`` already
      scores the ``clears`` gate against once under-coverage widens it --
      see ``REGION_COVERAGE_MIN_SHARE`` above) whose own numeric-token count
      is ``>= ROW_SHAPE_MIN`` and that is not the printed column-index
      legend row (``is_column_index_row``, a table convention, not data).
    - Reconciles with A1a's own ``ROW_CORROBORATION_MIN`` allowance: the
      candidate's total must be at least that share of ``native_table_rows``,
      or the candidate dropped whole rows and is not eligible, regardless of
      how well the rows it DID emit corroborate.

    Measured on all six fixtures (see the log): every real winning
    candidate reconciles EXACTLY (ratio 1.000 -- 39/39, 39/39, 39/39, 14/14,
    36/36, 36/36; no strays). The reviewer's last-10-rows-deleted repro
    measures 29 vs a 39-row native floor (threshold 36, fails); a
    first-5-rows-deleted variant measures 34 vs the same floor (also fails,
    leading edge caught the same way -- no separate edge-row walk needed,
    since every unmatched table-shaped native band counts wherever it sits,
    not just at the bound range's boundary).

    A page with two independent tables where the candidate covers only one
    is REJECTED here by design: the page-level ``native_table_rows`` counts
    both tables' rows, so a candidate missing an entire second table cannot
    reconcile -- the second table's rows are lost content, same as any
    other dropped rows.

    TICKET (#714) round 2 (Astra P1): where the native page shows no recurring
    numeric column lanes (``structure_check._native_page_has_column_lanes``,
    the eligibility rule #703 settled for A2's term (b), reused rather than
    re-derived), this reconciliation is NOT APPLICABLE and reports
    ``ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE`` -- which declines the route, it
    does not acquit.

    Round 1 got the defect right and the remedy wrong. The defect is real: on a
    text table -- a comparison box whose cells are sentences carrying zero or
    one number each -- ``row_shape_min`` collapses to 1, at which every native
    prose band that mentions a figure counts as a table row, and a complete
    candidate reads as a massive row shortfall. Measured on the real BoE 2018
    Inflation Report box page: 2 candidate rows against 19 "native table rows".
    But round 1 mapped that to True, and True here means ADMIT: the candidate
    then shipped on the strength of A1a's numeric-row corroboration alone.
    Astra measured what that admits -- replace one prose row of that same real
    candidate with "The Bank guarantees permanent prosperity without any risk."
    and the corroboration is byte-identical (bound=2, total=2, 0 extras,
    0 skipped), because the fabricated row contributes nothing to the
    denominator. Two matching numeric rows cannot validate arbitrary prose
    cells, and A1c is disclosure, not verification. Removing a wrong veto is
    not a licence to admit without evidence.

    So the outcome is three-valued, and the invalid row-count comparison is NOT
    restored as an accidental defence:

    * ``RECONCILED`` -- the page has lanes and the counts reconcile: admit.
    * ``SHORTFALL`` -- the page has lanes and they do not: the genuine A1b
      refusal, unchanged in behaviour and in reach.
    * ``ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE`` -- no lanes, so this route
      cannot carry this candidate. Distinguishable from ``SHORTFALL`` at every
      surface (page ``failure_mode``, sidecar, document buckets, CLI) precisely
      so it is not read as the old false refusal.

    Both non-``RECONCILED`` outcomes decline admission -- callers admit on
    ``RECONCILED`` and on nothing else, which is why there is no boolean face
    of this function: the two declines are not interchangeable downstream.
    What changes is where the declined candidate goes: a text table falls
    through to the routes that CAN carry authority for prose cells -- a
    completed page-judge acceptance, or #713's table-acceptance credential --
    instead of being ushered through the numeric one.

    The two pre-existing abstentions (no candidate numeric rows, no
    table-shaped native rows) keep returning ``RECONCILED``. They are reached
    only on a page that HAS lanes, where the comparison genuinely has nothing
    to say, and they are unchanged by this ticket.
    """
    from socr.tables import structure_check
    from socr.tables.row_corroboration import (
        ROW_CORROBORATION_MIN,
        numeric_body_rows,
        table_blocks,
        table_shaped_native_row_count,
    )

    if not structure_check._native_page_has_column_lanes(words):
        return RowShapeOutcome.NOT_RECONCILABLE_TEXT_TABLE

    candidate_rows = [
        row for rows in table_blocks(markdown) for row in numeric_body_rows(rows) if row
    ]
    if not candidate_rows:
        return RowShapeOutcome.RECONCILED

    row_shape_min = min(len(row) for row in candidate_rows)
    native_table_rows = table_shaped_native_row_count(words, row_shape_min)
    if native_table_rows <= 0:
        return RowShapeOutcome.RECONCILED

    if len(candidate_rows) >= math.ceil(native_table_rows * ROW_CORROBORATION_MIN):
        return RowShapeOutcome.RECONCILED
    return RowShapeOutcome.SHORTFALL


def _row_corroboration_scan(p):
    """TICKET-A1b (#634) / #714 round 2: score every grid-reading candidate on
    this page against the native rows, once.

    Returns ``(scored, declined)``. ``scored`` holds
    ``(PageOutput, RowCorroboration, region_kind, coverage_share)`` for each
    candidate that cleared A1a's corroboration AND reconciled its row shape --
    the pool ``_row_corroborated_grid_winner`` picks its winner from.
    ``declined`` holds ``(PageOutput, RowShapeOutcome)`` for each candidate
    that cleared A1a and was then turned away by the row-shape check, with the
    reason it was turned away for.

    Factored out so the winner and the declined-route reason are read from ONE
    evaluation of one pool. A second predicate re-deriving "which candidates
    would this route have looked at" is exactly the mirror-predicate drift
    ``SelectionProvenance``'s own docstring records as the failure mode here.

    ``None`` when the page has no native words or no detected table bbox, and
    when no grid-reading candidate survives the truncation drop -- the same
    abstentions the winner has always had.

    #1156 round 2 (Argon 1, P0): and ``None`` on a page whose text layer is a PRIOR OCR
    run. This route scores a candidate against ``p.native_words``, so on such a page it
    corroborates a reading against the very layer under suspicion, and a HARD-rejected
    grid shipped its numbers on that strength. The suspect layer is never EVIDENCE, so
    the abstention takes the UNION flag (a failed scan included): "unknown" is not a
    reason to trust the words either. Abstaining is removing trust, never deleting
    content -- the page falls through to its own floor, which keeps that floor's marker
    and image.
    """
    if not layer_is_admissible_evidence(p):
        return None
    words = getattr(p, "native_words", None) or []
    if not words:
        return None
    bbox_region = _union_bbox(list(getattr(p, "detected_table_bboxes", None) or []))
    if bbox_region is None:
        return None

    from socr.tables.row_corroboration import corroborate_rows

    seen_ids: set[int] = set()
    candidates: list[PageOutput] = []
    for out in [p.best_output, *p.attempts]:
        if out is None or id(out) in seen_ids or not _grid_reading_attempt(out):
            continue
        seen_ids.add(id(out))
        candidates.append(out)

    truncated_ids = _truncated_grid_reading_ids(p)
    if truncated_ids:
        candidates = [out for out in candidates if id(out) not in truncated_ids]
    if not candidates:
        return None

    scored = []
    declined: list[tuple[PageOutput, RowShapeOutcome]] = []
    for out in candidates:
        text = out.text or ""
        rc_bbox = corroborate_rows(words, text, bbox_region)
        region_kind = "bbox_union"
        coverage_share = None
        rc = rc_bbox
        if rc_bbox.total > 0:
            coverage_share = rc_bbox.native_numeric_rows / rc_bbox.total
            if coverage_share < REGION_COVERAGE_MIN_SHARE:
                region_kind = "page"
                rc = corroborate_rows(words, text, None)
        if rc.clears is not True:
            continue
        # TICKET-A1b round 3 (owner redesign, 2026-09-06): shape-based row
        # reconciliation, always scored against the whole page regardless
        # of ``region_kind`` -- see ``_row_shape_reconciliation``'s own
        # docstring for why neither the bbox nor a distance-bounded region
        # around it can anchor this check on the real fixtures.
        #
        # #714 round 2: the outcome, not the veto, so the caller below can tell
        # a candidate this route REFUSED from one it was never eligible for.
        outcome = _row_shape_reconciliation(words, text)
        if outcome is not RowShapeOutcome.RECONCILED:
            declined.append((out, outcome))
            continue
        scored.append((out, rc, region_kind, coverage_share))
    return scored, declined


def _row_corroborated_grid_winner(p):
    """TICKET-A1b (#634): S1 case (i)-b -- a candidate the strict grid-authored
    pool discarded, kept anyway because its rows measurably reproduce the
    native page.

    Returns ``(PageOutput, RowCorroboration)`` for the winning candidate, or
    ``None`` if nothing corroborates (including plain abstention: no native
    words cached, no detected bbox, or ``corroborate_rows`` itself abstains).

    GATE (owner ruling, 2026-09-06 -- see the ticket's own motivating
    evidence): this is called ONLY by ``structure_class_grid_winner`` /
    ``structure_class_grid_corroboration`` once ``_strict_grid_authored_pool``
    is already empty, i.e. the S1 floor would otherwise apply -- NOT gated on
    ``native_table_header_unattributed``. The ticket's literal spec named
    that flag, but all six ECB defect-census fixtures that motivate this
    ticket measure it ``False`` (the header-loss signal in the census came
    from a MODEL-side ``table_structure_failed: header_unattributed`` audit
    event on the losing candidate, not this native page flag); gating on the
    native flag would make the fallback a no-op on every one of its own
    motivating pages. The owner ruling is about OUTCOME, not flag: whenever
    the floor would ship the fail-closed marker, consult native row
    corroboration first. C1's invariant is untouched by this -- native still
    never authors the grid; what can now ship is a MODEL candidate the
    native layer corroborates row-for-row, exactly the defect class A1a's
    ``row_corroboration`` module was built to measure (a numerically
    reproducing candidate the multiset-based value guard hard-rejected
    anyway).

    Scored against ``_grid_reading_attempt``'s pool, not
    ``_grid_authored_attempt``'s -- deliberately wider than S1 case (i): a
    candidate the value guard hard-rejected on a stale multiset comparison is
    exactly what row corroboration exists to re-examine (a flattened row is
    multiset-identical to a correct one; the ordered per-row check is not).
    Wider still than ``_grid_shaped_attempt`` -- measured against the real
    ECB fixture cache, 0/6 real qwen/gemini candidates pass
    ``has_strict_table_grid``'s uniform-body-width requirement (a spanning
    units/legend row above the numeric body is routine in real statistical
    tables), so ``_grid_reading_attempt`` uses ``has_authored_table_grid``
    (ragged body allowed) instead -- see its own docstring.

    Tie-break (disclosed judgment call): among clearing candidates, prefer
    one whose page-level ``table_ladder_disposition`` is NOT a recorded
    negative verdict, then the higher corroboration share, then the existing
    ``(audit_passed, confidence, word_count)`` ordering S1 case (i) uses.

    TICKET-A1b (#634) round 2 (owner correction, 2026-09-06): the region
    scored against is NOT unconditionally the bbox union. Measured against
    all six census fixtures, ``detected_table_bboxes`` drastically
    under-covers a real annex table (a partial box, or one block of a
    multi-block stacked table) -- 16-18 native numeric words captured
    against 410-606 on the whole page -- which turns a genuinely
    corroborating candidate's own numbers into false "extras" and a false
    ``clears=False``. Per candidate: score against the bbox union first; if
    its own native-row coverage against THIS candidate's row count
    (``native_numeric_rows / total``) is below ``REGION_COVERAGE_MIN_SHARE``,
    the detector has under-covered and the ``clears`` gate is re-scored
    against the whole page (``region=None`` -- ``words_in_region``'s own
    no-op sentinel). Recorded, not silently substituted: each scored
    candidate carries its ``corroboration_region`` ("bbox_union" or "page")
    and the pre-widen coverage share, both surfaced through to the sidecar
    by ``_apply_row_corroboration_disclosure``.

    TICKET-A1b (#634) round 3 (owner redesign, 2026-09-06): the row-count
    reconciliation below (``_row_shape_reconciliation``) runs
    UNCONDITIONALLY on every candidate, regardless of ``region_kind`` --
    see its own docstring for why the region-anchored (round 1) and
    band-run-distance-anchored (round 2 follow-up) designs both broke on
    real fixtures, and why the shape-based replacement does not need a
    region argument at all (it always reconciles against the whole page).

    TICKET-A2 (#645): a candidate ``_truncated_grid_reading_ids`` flags is
    dropped from the pool below whenever any other page candidate is not
    truncated -- the ticket's own live fixture reaches this fallback
    precisely because A2 emptied the strict pool of the truncated candidate,
    so this pool must not turn around and score that same truncated
    candidate back in.
    """
    scan = _row_corroboration_scan(p)
    if scan is None:
        return None
    scored, _declined = scan
    if not scored:
        return None

    ladder_not_rejected = getattr(p, "table_ladder_disposition", None) is None

    def _tie_break(pair):
        out, rc, _region_kind, _coverage_share = pair
        return (
            ladder_not_rejected,
            rc.share or 0.0,
            out.audit_passed,
            out.confidence,
            out.word_count,
        )

    return max(scored, key=_tie_break)


def _table_block_layout(markdown: str) -> list[dict]:
    """TICKET-A1b (#634): per markdown table block, the header line(s)' raw
    text and the ORIGINAL SOURCE LINE NUMBER of each numeric body row, in
    the same order ``row_corroboration.numeric_body_rows`` returns them
    for that block.

    ``corroborate_rows``/``RowCorroboration.unbound_rows`` work entirely in
    COUNTS -- a block-relative index into a candidate's numeric body rows --
    because that is all selection needs to score a candidate. Turning an
    unbound row's index back into an actual markdown LINE to annotate needs
    line numbers that return type does not carry, so this mirrors
    ``row_corroboration``'s own block/row detection (``table_blocks``,
    ``numeric_body_rows``) rather than re-deriving the filtering rules --
    every predicate call below is that module's own function, imported,
    never duplicated logic. The one necessarily-duplicated piece is the
    line-grouping loop itself (pipe-line runs, separator/header exclusion),
    since ``table_blocks`` discards line numbers before returning; kept
    line-for-line identical to that function on purpose.
    """
    from socr.tables.row_corroboration import is_separator_row, numeric_body_rows, split_cells

    lines = markdown.splitlines()
    pipe_idxs = [i for i, ln in enumerate(lines) if "|" in ln and ln.strip()]
    layouts: list[dict] = []
    i = 0
    while i < len(pipe_idxs):
        j = i
        while j + 1 < len(pipe_idxs) and pipe_idxs[j + 1] == pipe_idxs[j] + 1:
            j += 1
        run = pipe_idxs[i : j + 1]
        if len(run) >= 2:
            run_cells = [split_cells(lines[k]) for k in run]
            separator_positions = {
                pos for pos, cells in enumerate(run_cells) if is_separator_row(cells)
            }
            header_positions = {pos - 1 for pos in separator_positions if pos - 1 >= 0}
            kept = [
                (run[pos], cells)
                for pos, cells in enumerate(run_cells)
                if pos not in separator_positions and pos not in header_positions
            ]
            if kept:
                body_line_nums = [
                    line_num for line_num, cells in kept if numeric_body_rows([cells])
                ]
                layouts.append(
                    {
                        "header_lines": [lines[run[pos]] for pos in sorted(header_positions)],
                        "row_line_nums": body_line_nums,
                    }
                )
        i = j + 1
    return layouts


def _splice_unverified_row_markers(markdown: str, unbound_rows: tuple[tuple[int, ...], ...]) -> str:
    """TICKET-A1b (#634): append an inline ``<!-- row unverified -->`` marker
    to every table row ``row_corroboration`` could not bind to a native
    baseline band, so the doubt travels with the shipped markdown itself,
    not only the sidecar/audit log (CLAUDE.md: no silent content loss -- a
    table clearing the share floor with one wrong row must not read as the
    whole table having cleared).

    Fails safe: a block-count or row-index mismatch against
    ``_table_block_layout``'s own reading of the SAME markdown (which
    should not be possible, since both derive from the same text, but nothing
    here is worth ever crashing assembly over) is silently skipped for that
    row rather than raising or corrupting an unrelated line.
    """
    if not any(unbound_rows):
        return markdown
    layouts = _table_block_layout(markdown)
    lines = markdown.splitlines()
    for block_idx, row_idxs in enumerate(unbound_rows):
        if not row_idxs or block_idx >= len(layouts):
            continue
        row_line_nums = layouts[block_idx]["row_line_nums"]
        for row_idx in row_idxs:
            if row_idx >= len(row_line_nums):
                continue
            line_num = row_line_nums[row_idx]
            if line_num >= len(lines) or "row unverified" in lines[line_num]:
                continue
            lines[line_num] = f"{lines[line_num].rstrip()} <!-- row unverified -->"
    return "\n".join(lines)


def _apply_row_corroboration_disclosure(
    state, page_num: int, grid_winner, corroboration, region_kind: str, coverage_share: float | None
):
    """TICKET-A1b (#634): the visible half of the row-corroboration fallback.

    Splices per-row ``<!-- row unverified -->`` markers into the shipped
    markdown (see ``_splice_unverified_row_markers``) and appends an
    ``AuditEvent`` naming the header text AS EMITTED (the ticket's own
    "owner may rule for neutral ``col N`` stubs later" -- recording the
    header either way keeps that choice reversible) plus the corroboration
    counts, so batch analysis and the sidecar can see this page shipped via
    the fallback rather than S1 case (i)'s ordinary grid-authored pool.

    ``region_kind`` / ``coverage_share`` (round 2, owner correction
    2026-09-06): which region the winner was actually scored against
    (``"bbox_union"`` or ``"page"``) and the bbox union's own pre-widen
    coverage ratio, recorded so a partial detected bbox that forced a
    page-wide fallback is visible in the sidecar, never silent.
    """
    from socr.core.audit_log import AuditEvent

    text = grid_winner.text or ""
    spliced = _splice_unverified_row_markers(text, corroboration.unbound_rows)
    header_lines = [line for layout in _table_block_layout(text) for line in layout["header_lines"]]
    share = corroboration.share
    detail = (
        f"row corroboration kept this candidate over the structure-class floor: "
        f"{corroboration.bound}/{corroboration.total} rows bound"
        + (f" (share {share:.3f})" if share is not None else "")
        + f" [corroboration_region={region_kind}]"
    )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind="structure_class_row_corroborated",
            engine=grid_winner.engine or "",
            detail=detail,
            data={
                "bound": corroboration.bound,
                "total": corroboration.total,
                "unbound_rows": [list(idxs) for idxs in corroboration.unbound_rows],
                "header_lines": header_lines,
                "corroboration_region": region_kind,
                "region_coverage_share": coverage_share,
            },
        )
    )
    if spliced == text:
        return grid_winner
    return replace(grid_winner, text=spliced)
