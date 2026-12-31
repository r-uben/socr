"""Structure-class selection helpers: flagged model output, grid attempts, row corroboration.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import replace
from enum import Enum

from socr.core.native_math_signals import corrupt_math_mojibake_count
from socr.core.page_predicates import (
    _NATIVE_TEXT_LANES,
    engine_ships_native_text,
    is_page_failed_marker,
)
from socr.core.result import (
    REJECTION_AMBIGUOUS_DEFERRED,
    REJECTION_JUDGE_ONLY,
    WITNESS_REJECT_MODES,
    FailureMode,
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
        engine_name = attempt.engine or ""
        if (
            not engine_name.startswith("native")
            or engine_name == "native+math"
            or len(text) <= len(base)
        ):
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


def missing_glyph_phrase(missing: str) -> str:
    """``PageOutput.native_glyph_missing`` in words."""
    is_phrase = missing.startswith(("overbar", "fraction", "Greek symbol"))
    return missing if is_phrase else f"the Greek letter {missing}"


def glyph_short_reading_may_ship(p) -> bool:
    """Whether page *p* would ship a reading that a check on single symbols refused.

    Known before any reading exists, so a check can ask first: refusing a reading over one
    symbol on any other page would trade it for the garbled layer or for no text at all.

    ``native_table_structure_failed`` is left out because it can be set after that question is
    answered: when every reading is refused, one refused for its table sets it on a page
    where no table was detected. A page with a detected table is excluded by the other terms.
    """
    return bool(
        p.is_born_digital
        and p.native_text
        and garbled_math_suspect(p)
        and not (
            p.is_structure_class()
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
            or getattr(p, "scanned_table_evidence_failed", False)
            or getattr(p, "native_rotated_text_shredded", False)
            or getattr(p, "prior_ocr_layer", False)
            or getattr(p, "invisible_text_over_raster", False)
            or p.chart_asset_render_failed
            or text_ink_unread_suspect(p)
            or text_coverage_unknown_suspect(p)
        )
    )


_TRAILING_DOWNLOAD_FOOTER_RE = re.compile(
    r"(?:\s*(?:Electronic\s+copy\s+available\s+at:\s*https?://\S+"
    r"|Downloaded\s+from\s+https?://\S+(?:\s+by\s+[^\n]+)?)\s*)+$",
    re.IGNORECASE,
)

#: Minimum share of distinct >=3-letter alphabetic native words a judge-refused model
#: reading must cover to ship over a positively damaged native floor.
_MIN_DAMAGED_FLOOR_WORD_RECALL = 0.80
#: Minimum total alphabetic-character length ratio against native (catches a dropped
#: middle paragraph on a long page that reuses vocabulary already present elsewhere).
_MIN_DAMAGED_FLOOR_ALPHA_CHAR_RATIO = 0.85

_DETERMINISTIC_REJECT_REASON_PREFIXES = (
    "native math glyph mismatch:",
    "differs from the printed page in ",
    "native_table_verifier",
    "source_evidence_table",
)


_ALPHA_TAIL_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def output_reaches_native_tail(output_text: str, native_text: str) -> bool:
    """True when *output_text*'s ending reaches the tail words of *native_text*.

    Proves a judge's "truncated at end of page" rejection was a false alarm on a
    normal cross-page sentence continuation. Requires >= 5 alphabetic words in
    ``native_text`` so scanned/empty native layers never trigger an override.
    """
    if not output_text or not native_text:
        return False
    native_words = _ALPHA_TAIL_WORD_RE.findall(native_text.lower())
    if len(native_words) < 5:
        return False
    output_words = _ALPHA_TAIL_WORD_RE.findall(output_text.lower())
    if len(output_words) < 3:
        return False
    native_tail = native_words[-3:]
    output_tail_set = set(output_words[-35:])
    return sum(1 for w in native_tail if w in output_tail_set) >= 2


def strip_trailing_download_footer(text: str) -> str:
    """Remove trailing horizontal repository download stamps (e.g. SSRN URLs) from *text*."""
    if not text:
        return ""
    stripped = _TRAILING_DOWNLOAD_FOOTER_RE.sub("", text).rstrip()
    return stripped or text


def native_blocks_corrupt_math_hybrid(p, *, table_flattened: bool | None = None) -> bool:
    """True when ``native+math`` would retain damaged native signs, control bytes,
    replacement characters, or an unreconstructed table instead of routing whole-page.

    ``splice_math`` (#1305) preserves native slices verbatim and only appends equation
    crops beside matched corrupt-math lines; ``replace_control_bytes`` (#1306) then turns
    every C0 control byte into U+FFFD. Pages carrying C0 control bytes, literal U+FFFD,
    minus-as-digit / control-byte-before-digit signals (#913/#990), or a flattened
    unreconstructed table (#994) must therefore route through whole-page OCR rather than
    the crop-only ``native+math`` hybrid. Genuine delimiter/fraction mojibake pages
    (``ðÞþÐ¼½¾``) without control bytes or U+FFFD remain in ``native+math``.
    """
    from socr.core.damaged_layer import CONTROL_BYTE_RE, REPLACEMENT_CHAR

    native_text = getattr(p, "native_text", None) or ""
    flattened = (
        bool(getattr(p, "table_not_reconstructed", False))
        if table_flattened is None
        else bool(table_flattened)
    )
    return bool(
        minus_as_digit_suspect(p)
        or flattened
        or getattr(p, "control_bytes_replaced", None)
        or (
            native_text and (REPLACEMENT_CHAR in native_text or CONTROL_BYTE_RE.search(native_text))
        )
    )


def corrupt_math_hybrid_eligible(p, *, table_flattened: bool | None = None) -> bool:
    """Whether ``p.corrupt_math_hybrid`` may ship at ``_select_page_output_tagged``.

    * On a pure mojibake page (``not native_blocks_corrupt_math_hybrid``), keeps the
      pre-existing ``CORRUPT_MATH_HYBRID`` precedence unchanged.
    * On a control-byte / sign-only page (``corrupt_math_mojibake_count == 0``) or a
      flattened unreconstructed table, blocks the hybrid outright so no uncropped C0/sign
      or flattened table ships as ``native+math``.
    * On a MIXED page (real ``ðÞþ¼½¾`` equation mojibake + a C0 byte / sign defect, no
      flattened table), keeps the crop-backed hybrid as the floor *below* any whole-page
      model winner (passing ``best_output``, D3/flagged model table winner,
      ``glyph_short_model_output``, or ``judge_rejected_model_output``) and *above* bare
      ``NATIVE_FALLBACK`` so equation crops are never lost when whole-page OCR fails.
    """
    flattened = (
        bool(getattr(p, "table_not_reconstructed", False))
        if table_flattened is None
        else bool(table_flattened)
    )
    if not native_blocks_corrupt_math_hybrid(p, table_flattened=flattened):
        return True
    if flattened:
        return False
    native_text = getattr(p, "native_text", None) or ""
    if corrupt_math_mojibake_count(native_text) <= 0:
        return False
    if getattr(p, "invisible_text_over_raster", False) and _model_attempt_ran(p):
        return False
    if (
        p.best_output is not None
        and p.best_output.audit_passed
        and not (p.best_output.engine or "").startswith(_NATIVE_TEXT_LANES)
    ):
        return False
    if d3_floor_kept_model_output(p) is not None or flagged_model_page_output(p) is not None:
        return False
    if glyph_short_model_output(p) is not None:
        return False
    if judge_rejected_model_output(p, table_flattened=False) is not None:
        return False
    return True


def native_has_positive_glyph_or_byte_damage(p) -> bool:
    """True when *p*'s native layer carries positive glyph, sign, or control-byte corruption.

    Excludes ``*_scan_failed``-only states (unknown is not positive evidence that native
    text is worse than a judge-refused model reading) and bullet-only PUA.
    """
    from socr.core.damaged_layer import CONTROL_BYTE_RE, REPLACEMENT_CHAR

    native_text = getattr(p, "native_text", None) or ""
    has_positive_numeric_defect = any(
        (d.get("disposition") if isinstance(d, dict) else getattr(d, "disposition", None))
        == "unresolved"
        for d in (getattr(p, "native_numeric_defects", ()) or ())
    )
    return bool(
        getattr(p, "garbled_math_signals", None)
        or unrecovered_corrupt_math_suspect(p)
        or getattr(p, "minus_as_digit_hits", 0)
        or getattr(p, "control_byte_digit_hits", 0)
        or has_positive_numeric_defect
        or getattr(p, "control_bytes_replaced", None)
        or (
            native_text and (REPLACEMENT_CHAR in native_text or CONTROL_BYTE_RE.search(native_text))
        )
    )


def damaged_native_reading_may_ship(p, *, table_flattened: bool | None = None) -> bool:
    """Whether page *p* may ship a deterministic-audit-clean model reading over a positively
    byte/glyph-damaged native floor."""
    flattened = (
        bool(getattr(p, "table_not_reconstructed", False))
        if table_flattened is None
        else bool(table_flattened)
    )
    return bool(
        p.is_born_digital
        and p.native_text
        and native_has_positive_glyph_or_byte_damage(p)
        and not (
            p.is_structure_class()
            or flattened
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
            or getattr(p, "scanned_table_evidence_failed", False)
            or getattr(p, "native_rotated_text_shredded", False)
            or getattr(p, "prior_ocr_layer", False)
            or getattr(p, "prior_ocr_layer_suspect", False)
            or getattr(p, "invisible_text_over_raster", False)
            or getattr(p, "invisible_text_scan_failed", False)
            or native_prose_layout_suspect(p)
            or p.chart_asset_render_failed
            or text_ink_unread_suspect(p)
            or text_coverage_unknown_suspect(p)
            or getattr(p, "formula_scan_failed", False)
        )
    )


def _candidate_passes_damaged_floor_gates(a: PageOutput, p) -> bool:
    """Strict deterministic completeness, quality, and math checks for keeping a VLM-refused
    non-table reading over a positively damaged native floor under WARNING."""
    from socr.audit.boilerplate import strip_leading_ocr_boilerplate
    from socr.audit.heuristics import HeuristicsChecker
    from socr.core.born_digital import count_pua_chars
    from socr.core.damaged_layer import CONTROL_BYTE_RE, REPLACEMENT_CHAR
    from socr.core.result import JUDGE_OUTCOME_COMPLETED
    from socr.core.text_recovery import has_runaway_repetition
    from socr.math.verify_math import audit_page_math_against_native, rejects_reading
    from socr.tables.reconcile import has_authored_table_grid

    if a.judge_accepted is not False or a.judge_outcome != JUDGE_OUTCOME_COMPLETED:
        return False
    if a.audit_passed or getattr(a, "paid_after_witness_dispute", False):
        return False
    if a.status is not PageStatus.SUCCESS or a.failure_mode is not FailureMode.NONE:
        return False
    if not (a.engine or "") or engine_ships_native_text(a.engine or ""):
        return False
    if a.native_glyph_missing or getattr(a, "deterministic_math_failed", False):
        return False
    reason = (a.judge_reason or "").strip()
    if reason.startswith(_DETERMINISTIC_REJECT_REASON_PREFIXES):
        return False

    txt = (a.text or "").strip()
    if not txt:
        return False
    if (
        REPLACEMENT_CHAR in txt
        or CONTROL_BYTE_RE.search(txt)
        or count_pua_chars(txt) > 0
        or has_runaway_repetition(txt)
    ):
        return False
    if (
        has_authored_table_grid(txt)
        or HeuristicsChecker._HTML_TABLE_RE.search(txt)
        or any(HeuristicsChecker._MARKDOWN_TABLE_ROW_RE.match(ln) for ln in txt.splitlines())
    ):
        return False
    cleaned = strip_leading_ocr_boilerplate(txt)
    if not cleaned.strip() or not HeuristicsChecker().check(cleaned, sparse_ok=True).passed:
        return False

    raw_native = getattr(p, "native_text", None) or ""
    tail_source = strip_trailing_download_footer(getattr(p, "native_tail_text", None) or raw_native)
    if not output_reaches_native_tail(cleaned, tail_source):
        return False
    native_word_tokens = _ALPHA_TAIL_WORD_RE.findall(tail_source.lower())
    native_words = set(native_word_tokens)
    if native_words:
        output_word_tokens = _ALPHA_TAIL_WORD_RE.findall(cleaned.lower())
        output_words = set(output_word_tokens)
        if len(native_words & output_words) / len(native_words) < _MIN_DAMAGED_FLOOR_WORD_RECALL:
            return False
        native_alpha_chars = sum(len(w) for w in native_word_tokens)
        if native_alpha_chars > 0:
            output_alpha_chars = sum(len(w) for w in output_word_tokens)
            if output_alpha_chars / native_alpha_chars < _MIN_DAMAGED_FLOOR_ALPHA_CHAR_RATIO:
                return False

    if not getattr(a, "deterministic_math_checked", False):
        ma = audit_page_math_against_native(cleaned, raw_native)
        if rejects_reading(ma, raw_native) or ma.has_issues:
            return False
    return True


def judge_rejected_model_output(p, *, table_flattened: bool | None = None) -> PageOutput | None:
    """The deterministic-audit-clean VLM-refused reading to ship WARNING over a positively
    byte/glyph-damaged native floor, or None."""
    if not damaged_native_reading_may_ship(p, table_flattened=table_flattened):
        return None
    if p.best_output is not None and p.best_output.audit_passed:
        return None
    candidates = [a for a in p.attempts if _candidate_passes_damaged_floor_gates(a, p)]
    return max(candidates, key=lambda a: (a.confidence, a.word_count), default=None)


def glyph_short_model_output(p) -> PageOutput | None:
    """The refused reading to ship over a garbled native layer, or None.

    A page whose every reading was refused falls back to its native text. When that text is
    known to be garbled and a reading was refused ONLY for lacking one Greek family or some
    overbars, or for a fraction it gets wrong (``native_glyph_missing``), the fallback is the
    worse of the two. Pages with a table
    defect, a structure-class grid, an earlier-OCR layer or uncovered ink keep their own
    endings, and so does a reading that authors a grid: the structural gate does not run on a
    reading the page judge refused, so nothing has checked that grid.
    """
    from socr.tables.reconcile import has_authored_table_grid

    if not glyph_short_reading_may_ship(p):
        return None
    if p.best_output is not None and p.best_output.audit_passed:
        return None
    candidates = [
        a
        for a in p.attempts
        if a.native_glyph_missing
        and a.judge_accepted is False
        and (a.text or "").strip()
        and a.status is not PageStatus.ERROR
        and a.failure_mode not in WITNESS_REJECT_MODES
        and not engine_ships_native_text(a.engine or "")
        and not has_authored_table_grid(a.text)
    ]
    return max(candidates, key=lambda a: (a.confidence, a.word_count), default=None)


def garbled_math_suspect(p) -> bool:
    """#960: the native text layer garbled the page's mathematics, or the scan for that
    failed (unknown is not clean)."""
    return bool(
        getattr(p, "garbled_math_signals", None) or getattr(p, "garbled_math_scan_failed", False)
    )


def unrecovered_corrupt_math_suspect(p) -> bool:
    """Native text still carries delimiter/operator font-map mojibake (``ð``, ``Þ``,
    ``þ``, ``Ð``, or operator-position ``¼``/``½``/``¾``) or unresolved TeX ligature
    slot glyphs without having been replaced by OCR/LaTeX recovery. Excludes C0 control
    bytes (owned by GH-990 / GH-1306).
    """
    from socr.core.glyph_recovery import count_unresolved_tex_ligatures

    native_text = getattr(p, "native_text", None) or ""
    return bool(
        native_text
        and (
            corrupt_math_mojibake_count(native_text) > 0
            or count_unresolved_tex_ligatures(native_text) > 0
        )
    )


def native_prose_layout_suspect(p) -> bool:
    """#1503: the native text layer has strikethrough redlines or interleaved two-column
    prose, or the scan for that failed (unknown is not clean)."""
    return bool(
        getattr(p, "native_strikethrough_hits", 0)
        or getattr(p, "native_interleaved_columns", 0)
        or getattr(p, "native_prose_layout_scan_failed", False)
    )


_STRIKETHROUGH_MARKUP_RE = re.compile(
    r"(?<!~)~~(?!~)(?!\s)[^~\n]+(?<!\s)~~(?!~)"
    r"|<del\b[^>]*>[^<]*\S[^<]*</del>"
    r"|<s\b[^>]*>[^<]*\S[^<]*</s>"
    r"|\[strike\s+text\s+begins\]",
    re.IGNORECASE,
)


def output_encodes_strikethrough(text: str | None) -> bool:
    """#1513: True when *text* encodes well-formed strikethrough markup."""
    if not text:
        return False
    return _STRIKETHROUGH_MARKUP_RE.search(text) is not None


def missing_strikethrough_redline_suspect(p, output: PageOutput) -> bool:
    """#1513: native text has strikethrough hits (or failed layout scan) and model ships without markup."""
    hits = getattr(p, "native_strikethrough_hits", 0)
    scan_failed = getattr(p, "native_prose_layout_scan_failed", False) is True
    if not ((type(hits) is int and hits > 0) or scan_failed):
        return False
    if output is None:
        return False
    engine = getattr(output, "engine", "") or ""
    if not engine or engine_ships_native_text(engine):
        return False
    if getattr(output, "table_floor_body", False) or getattr(
        output, "scanned_prose_recovered", False
    ):
        return False
    text = getattr(output, "text", "") or ""
    if not text.strip() or is_page_failed_marker(text):
        return False
    return not output_encodes_strikethrough(text)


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
    raw_trunc_words = getattr(p, "table_truncation_words", None)
    if raw_trunc_words is None:
        raw_trunc_words = getattr(p, "native_words", None)
    words = (raw_trunc_words or []) if layer_is_admissible_evidence(p) else []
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


def _truncated_candidate_events(
    page_num: int,
    truncated_engines: tuple[str, ...] | tuple[tuple[str, str], ...],
    existing_events: list | None = None,
) -> list:
    """TICKET-A2 (#645): one ``candidate_truncated`` ``AuditEvent`` per
    dropped candidate, deduplicated across repeated finalization calls.

    Accepts either ``(engine, candidate_id)`` pairs (from
    ``_structure_class_truncated_candidates``, distinguishing two same-engine
    attempts that both truncate while suppressing duplicates across repeated
    ``_select_page_output_tagged`` evaluations) or plain engine strings for
    direct callers. Dedup scans ``existing_events`` only back to the last
    active whole-page resolver for ``page_num`` so a post-resolver drop is
    never silenced by a pre-resolver one.

    Pulled out of ``_select_page_output_tagged`` as a helper rather than an
    in-place ``for`` loop: R7 (test_r7_winner_kind_tags.py) asserts that
    cascade function's body is loop-free by AST inspection, since a loop there
    could break the "exactly one ending per page" guarantee the
    ``SelectionProvenance`` tag depends on. This helper's own loop is outside
    that function entirely, so the guarantee is untouched.
    """
    from socr.core.audit_log import AuditEvent
    from socr.core.tables_trust import is_active_table_resolver

    seen_in_epoch: set[tuple[str, str]] = set()
    if existing_events:
        for ev in reversed(existing_events):
            if getattr(ev, "page_num", None) != page_num:
                continue
            if is_active_table_resolver(ev)[0]:
                break
            if getattr(ev, "kind", "") == "candidate_truncated":
                cid = (getattr(ev, "data", None) or {}).get("candidate_id")
                if cid is not None:
                    seen_in_epoch.add((getattr(ev, "engine", "") or "", str(cid)))

    detail = (
        "TICKET-A2 (#645): dropped as a grid-winner "
        "candidate -- ends mid-emission (a final row "
        "breaking the block's own style, or a numeric "
        "row-count shortfall past A1b's own row-count "
        "allowance) and another candidate on this page "
        "is not truncated"
    )
    out: list[AuditEvent] = []
    for item in truncated_engines:
        if isinstance(item, tuple):
            truncated_engine, candidate_id = item
            key = (truncated_engine, candidate_id)
            if key in seen_in_epoch:
                continue
            seen_in_epoch.add(key)
            data = {"candidate_id": candidate_id}
        else:
            truncated_engine = item
            data = {}
        out.append(
            AuditEvent(
                page_num=page_num,
                kind="candidate_truncated",
                engine=truncated_engine,
                detail=detail,
                data=data,
            )
        )
    return out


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


def _corroborated_table_block_digests(text: str) -> tuple[str, ...]:
    """Per-table-block SHA-256 digests for the markdown table blocks in *text*.

    Strips trailing ``<!-- row unverified -->`` markers before hashing so
    pre-splice and post-splice copies of the same table block share one
    identity, while binding per block so adding another table cannot erase an
    earlier block's corroboration warning.
    """
    from socr.core.tables_trust import is_active_table_resolver
    from socr.tables.reconcile import find_table_blocks

    raw = text or ""
    blocks = find_table_blocks(raw)
    if not blocks:
        return ()
    lines = raw.splitlines()
    digests: list[str] = []
    for block in blocks:
        normalized = "\n".join(
            line.replace("<!-- row unverified -->", "").rstrip()
            for line in lines[block.start : block.end + 1]
        )
        digests.append(hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24])
    return tuple(digests)


def _corroborated_tables_digest(text: str) -> str:
    """Whole-page SHA-256 over the normalized table blocks in *text*, or ``""``."""
    block_digests = _corroborated_table_block_digests(text)
    if not block_digests:
        return ""
    return hashlib.sha256("\n".join(block_digests).encode("utf-8")).hexdigest()[:24]


def _per_block_corroboration_evidence(
    state,
    page_num: int,
    text: str,
    region_kind: str,
) -> dict[str, dict]:
    """Capture per-block corroboration evidence for multi-table candidates while
    the original admissible ``native_words`` are present.

    Returns ``{}`` for single-table readings (already exact at source level) or
    when the page has no admissible text layer.
    """
    from socr.core.tables_trust import is_active_table_resolver
    from socr.tables.reconcile import find_table_blocks

    raw = text or ""
    blocks = find_table_blocks(raw)
    if len(blocks) <= 1:
        return {}
    page = (getattr(state, "pages", None) or {}).get(page_num)
    if page is None or not layer_is_admissible_evidence(page):
        return {}
    native_words = getattr(page, "native_words", None)
    if not native_words:
        return {}

    from socr.tables.row_corroboration import corroborate_rows

    bboxes = getattr(page, "detected_table_bboxes", None) or ()
    region = _union_bbox(bboxes) if (region_kind == "bbox_union" and bboxes) else None
    lines = raw.splitlines()
    out: dict[str, dict] = {}
    for blk in blocks:
        blk_md = "\n".join(
            line.replace("<!-- row unverified -->", "").rstrip()
            for line in lines[blk.start : blk.end + 1]
        )
        blk_sha = hashlib.sha256(blk_md.encode("utf-8")).hexdigest()[:24]
        if blk_sha in out:
            continue
        rc = corroborate_rows(native_words, blk_md, region)
        blk_headers = [
            line for layout in _table_block_layout(blk_md) for line in layout["header_lines"]
        ]
        out[blk_sha] = {
            "bound": rc.bound,
            "total": rc.total,
            "clears": rc.clears,
            "extra_numbers": list(rc.extra_numbers),
            "skipped_native_rows": rc.skipped_native_rows,
            "unbound_rows": list(rc.unbound_rows[0]) if rc.unbound_rows else [],
            "header_lines": blk_headers,
        }
    return out


def _append_row_corroboration_event_if_changed(
    state,
    page_num: int,
    *,
    engine: str,
    detail: str,
    data: dict,
) -> None:
    """Append ``structure_class_row_corroborated`` unless the latest observation
    for *page_num* in the current post-resolver epoch already matches verbatim."""
    from socr.core.audit_log import AuditEvent
    from socr.core.tables_trust import is_active_table_resolver

    events = getattr(state, "events", None)
    if events is None:
        return
    already_latest = False
    for ev in reversed(events):
        if getattr(ev, "page_num", None) != page_num:
            continue
        if is_active_table_resolver(ev)[0]:
            break
        if getattr(ev, "kind", "") == "structure_class_row_corroborated":
            already_latest = (
                getattr(ev, "engine", "") == engine
                and getattr(ev, "detail", "") == detail
                and (getattr(ev, "data", None) or {}) == data
            )
            break
    if not already_latest:
        events.append(
            AuditEvent(
                page_num=page_num,
                kind="structure_class_row_corroborated",
                engine=engine,
                detail=detail,
                data=data,
            )
        )


def _reconcile_saved_body_corroboration(
    state,
    page_num: int,
    output: PageOutput,
    selected_text: str,
    saved_text: str,
) -> PageOutput:
    """Bind ``output.table_corroboration``, row markers, and audit event to EVERY
    corroborated table block actually present in *saved_text*.

    Because ``_select_page_output_tagged`` defers emitting
    ``structure_class_row_corroborated`` when ``text_will_be_overridden=True``,
    this function is the single emission seam for saved-body finalizations,
    eliminating event oscillation across repeated identical calls while keeping
    per-block markers, subset measurements, ``extra_numbers``, and provider
    attribution consistent.
    """
    from socr.core.tables_trust import is_active_table_resolver
    from socr.tables.reconcile import find_table_blocks

    saved_raw = saved_text or ""
    saved_lines = saved_raw.splitlines()
    saved_block_texts = tuple(
        "\n".join(
            line.replace("<!-- row unverified -->", "").rstrip()
            for line in saved_lines[blk.start : blk.end + 1]
        )
        for blk in find_table_blocks(saved_raw)
    )
    saved_blocks = tuple(
        hashlib.sha256(txt.encode("utf-8")).hexdigest()[:24] for txt in saved_block_texts
    )
    selected_blocks = _corroborated_table_block_digests(selected_text)
    saved_digest = (
        hashlib.sha256("\n".join(saved_blocks).encode("utf-8")).hexdigest()[:24]
        if saved_blocks
        else ""
    )

    def _event_blocks(ev_data: dict) -> tuple[str, ...]:
        raw_blocks = ev_data.get("table_block_sha256s")
        if isinstance(raw_blocks, (list, tuple)) and raw_blocks:
            return tuple(str(d) for d in raw_blocks if d)
        whole = str(ev_data.get("tables_sha256") or "")
        return (whole,) if whole else ()

    def _build_detail(bound: int, total: int, share: float | None, region_kind: str) -> str:
        return (
            f"row corroboration kept this candidate over the structure-class floor: "
            f"{bound}/{total} rows bound"
            + (f" (share {share:.3f})" if share is not None else "")
            + f" [corroboration_region={region_kind}]"
        )

    def _atomic_snapshot(src: dict) -> dict:
        snap = {
            "engine": src["engine"],
            "bound": src["bound"],
            "total": src["total"],
            "extra_numbers": list(src["extra_numbers"]),
            "skipped_native_rows": src["skipped_native_rows"],
            "unbound_rows": [list(r) for r in src["unbound_rows"]],
            "header_lines": list(src["header_lines"]),
            "corroboration_region": src["corroboration_region"],
            "region_coverage_share": src["coverage_share"],
            "tables_sha256": src["tables_sha256"],
            "table_block_sha256s": list(src["blocks"]),
            "detail": src["detail"],
        }
        if src.get("per_block_evidence"):
            snap["per_block_evidence"] = dict(src["per_block_evidence"])
        if src.get("has_provider_meta"):
            snap["provider_id"] = src["provider_id"]
            snap["provider_model"] = src["provider_model"]
            snap["provider_backend"] = src["provider_backend"]
        return snap

    def _source_from_selected(tc: dict) -> dict:
        blocks = tuple(str(d) for d in (tc.get("table_block_sha256s") or ()) if d)
        unbound_rows = [list(r) for r in (tc.get("unbound_rows") or [])]
        by_digest = {
            blocks[i]: tuple(unbound_rows[i]) for i in range(min(len(blocks), len(unbound_rows)))
        }
        bound = int(tc.get("bound") or 0)
        total = int(tc.get("total") or 0)
        share = tc.get("share")
        region_kind = str(tc.get("corroboration_region") or "")
        header_text = str(tc.get("header_text") or "")
        header_lines = header_text.splitlines() if header_text else []
        engine = str(tc.get("engine") or output.engine or "")
        detail = _build_detail(bound, total, share, region_kind)
        per_block = dict(tc.get("per_block_evidence") or {})
        provider_id = getattr(output, "provider_id", "") or ""
        provider_model = getattr(output, "provider_model", "") or ""
        provider_backend = getattr(output, "provider_backend", "") or ""
        ev_data = {
            "bound": bound,
            "total": total,
            "extra_numbers": list(tc.get("extra_numbers") or []),
            "skipped_native_rows": int(tc.get("skipped_native_rows") or 0),
            "unbound_rows": unbound_rows,
            "header_lines": header_lines,
            "corroboration_region": region_kind,
            "region_coverage_share": tc.get("coverage_share"),
            "tables_sha256": str(tc.get("tables_sha256") or ""),
            "table_block_sha256s": list(blocks),
            "provider_id": provider_id,
            "provider_model": provider_model,
            "provider_backend": provider_backend,
        }
        if per_block:
            ev_data["per_block_evidence"] = per_block
        return {
            "key": ("selected", engine, blocks, detail),
            "is_selected": True,
            "subsetted": False,
            "engine": engine,
            "has_provider_meta": True,
            "provider_id": provider_id,
            "provider_model": provider_model,
            "provider_backend": provider_backend,
            "per_block_evidence": per_block,
            "blocks": blocks,
            "block_set": set(blocks),
            "tables_sha256": str(tc.get("tables_sha256") or ""),
            "bound": bound,
            "total": total,
            "share": share,
            "extra_numbers": list(tc.get("extra_numbers") or []),
            "skipped_native_rows": int(tc.get("skipped_native_rows") or 0),
            "unbound_rows": unbound_rows,
            "unbound_by_digest": by_digest,
            "corroboration_region": region_kind,
            "coverage_share": tc.get("coverage_share"),
            "header_lines": header_lines,
            "detail": detail,
            "event_data": ev_data,
        }

    def _source_from_snapshot(ev_data: dict, engine: str, detail: str) -> dict:
        blocks = _event_blocks(ev_data)
        unbound_rows = [list(r) for r in (ev_data.get("unbound_rows") or [])]
        by_digest = {
            blocks[i]: tuple(unbound_rows[i]) for i in range(min(len(blocks), len(unbound_rows)))
        }
        bound = int(ev_data.get("bound") or 0)
        total = int(ev_data.get("total") or 0)
        share = (bound / total) if total else None
        region_kind = str(ev_data.get("corroboration_region") or "")
        header_lines = [str(ln) for ln in (ev_data.get("header_lines") or [])]
        per_block = dict(ev_data.get("per_block_evidence") or {})
        has_provider_meta = any(
            k in ev_data for k in ("provider_id", "provider_model", "provider_backend")
        )
        provider_id = str(ev_data.get("provider_id") or "")
        provider_model = str(ev_data.get("provider_model") or "")
        provider_backend = str(ev_data.get("provider_backend") or "")
        clean_data = {
            "bound": bound,
            "total": total,
            "extra_numbers": list(ev_data.get("extra_numbers") or []),
            "skipped_native_rows": int(ev_data.get("skipped_native_rows") or 0),
            "unbound_rows": unbound_rows,
            "header_lines": header_lines,
            "corroboration_region": region_kind,
            "region_coverage_share": ev_data.get("region_coverage_share"),
            "tables_sha256": str(ev_data.get("tables_sha256") or ""),
            "table_block_sha256s": list(blocks),
        }
        if per_block:
            clean_data["per_block_evidence"] = per_block
        if has_provider_meta:
            clean_data["provider_id"] = provider_id
            clean_data["provider_model"] = provider_model
            clean_data["provider_backend"] = provider_backend
        for opt_key in ("clears", "edited_saved_body", "joint_measured"):
            if opt_key in ev_data:
                clean_data[opt_key] = ev_data[opt_key]
        resolved_detail = detail or _build_detail(bound, total, share, region_kind)
        return {
            "key": ("event", engine, blocks, resolved_detail),
            "is_selected": False,
            "subsetted": False,
            "engine": engine,
            "has_provider_meta": has_provider_meta,
            "provider_id": provider_id,
            "provider_model": provider_model,
            "provider_backend": provider_backend,
            "per_block_evidence": per_block,
            "blocks": blocks,
            "block_set": set(blocks),
            "tables_sha256": str(ev_data.get("tables_sha256") or ""),
            "bound": bound,
            "total": total,
            "share": share,
            "extra_numbers": list(ev_data.get("extra_numbers") or []),
            "skipped_native_rows": int(ev_data.get("skipped_native_rows") or 0),
            "unbound_rows": unbound_rows,
            "unbound_by_digest": by_digest,
            "corroboration_region": region_kind,
            "coverage_share": ev_data.get("region_coverage_share"),
            "header_lines": header_lines,
            "detail": resolved_detail,
            "event_data": clean_data,
            "clears": ev_data.get("clears"),
            "edited_saved_body": bool(ev_data.get("edited_saved_body", False)),
            "joint_measured": ev_data.get("joint_measured"),
        }

    def _find_event_for_block(blk_digest: str) -> dict | None:
        for ev in reversed(getattr(state, "events", None) or ()):
            if getattr(ev, "page_num", None) != page_num:
                continue
            if is_active_table_resolver(ev)[0]:
                break
            if getattr(ev, "kind", "") != "structure_class_row_corroborated":
                continue
            ev_data = getattr(ev, "data", None) or {}
            if ev_data.get("combined"):
                for sub in reversed(ev_data.get("contributing_sources") or ()):
                    if not isinstance(sub, dict):
                        continue
                    sub_blocks = _event_blocks(sub)
                    if blk_digest in sub_blocks:
                        return _source_from_snapshot(
                            sub,
                            str(sub.get("engine") or ""),
                            str(sub.get("detail") or ""),
                        )
                continue
            ev_blocks = _event_blocks(ev_data)
            if blk_digest in ev_blocks or (
                saved_digest and ev_data.get("tables_sha256") == saved_digest
            ):
                return _source_from_snapshot(
                    ev_data,
                    str(getattr(ev, "engine", "") or ""),
                    str(getattr(ev, "detail", "") or ""),
                )
        return None

    def _latest_epoch_corrob_event() -> dict | None:
        for ev in reversed(getattr(state, "events", None) or ()):
            if getattr(ev, "page_num", None) != page_num:
                continue
            if is_active_table_resolver(ev)[0]:
                break
            if getattr(ev, "kind", "") != "structure_class_row_corroborated":
                continue
            ev_data = getattr(ev, "data", None) or {}
            return _source_from_snapshot(
                ev_data,
                str(getattr(ev, "engine", "") or ""),
                str(getattr(ev, "detail", "") or ""),
            )
        return None

    def _remeasure_subset(src: dict, matched_indices: list[int]) -> dict:
        """Recompute evidence for the shipped subset of a multi-table source.

        Prefers original per-block measurements captured at disclosure time
        (works even if ``native_words`` is later unavailable or the layer
        becomes inadmissible), then admissible ``native_words`` re-scoring,
        and otherwise reports subset counts unavailable rather than copying
        stale whole-source counts from removed tables.
        """
        subset_digests = tuple(saved_blocks[i] for i in matched_indices)
        subset_md = "\n\n".join(saved_block_texts[i] for i in matched_indices)
        subset_sha = (
            hashlib.sha256("\n".join(subset_digests).encode("utf-8")).hexdigest()[:24]
            if subset_digests
            else ""
        )
        from collections import Counter

        per_block = src.get("per_block_evidence") or {}
        page = (getattr(state, "pages", None) or {}).get(page_num)
        admissible_words = (
            getattr(page, "native_words", None)
            if (page is not None and layer_is_admissible_evidence(page))
            else None
        )
        same_block_multiset = Counter(subset_digests) == Counter(src["blocks"])
        src_ev_data = src.get("event_data") or {}
        subset_clears = src_ev_data.get("clears")
        subset_joint_measured = src_ev_data.get("joint_measured")
        if len(subset_digests) == 1 and subset_digests[0] in per_block:
            entry = per_block[subset_digests[0]]
            bound = int(entry.get("bound") or 0)
            total = int(entry.get("total") or 0)
            share = (bound / total) if total else None
            extra_numbers = list(entry.get("extra_numbers") or ())
            skipped_native_rows = int(entry.get("skipped_native_rows") or 0)
            unbound_rows = [list(entry.get("unbound_rows") or ())]
            if "clears" in entry:
                subset_clears = entry["clears"]
                subset_joint_measured = True
            else:
                subset_clears = None
                subset_joint_measured = False
        elif admissible_words:
            from socr.tables.row_corroboration import corroborate_rows

            bboxes = getattr(page, "detected_table_bboxes", None) or ()
            region = (
                _union_bbox(bboxes)
                if (src["corroboration_region"] == "bbox_union" and bboxes)
                else None
            )
            rc = corroborate_rows(admissible_words, subset_md, region)
            unbound_rows = [list(r) for r in rc.unbound_rows]
            bound = rc.bound
            total = rc.total
            share = rc.share
            extra_numbers = list(rc.extra_numbers)
            skipped_native_rows = rc.skipped_native_rows
            subset_clears = rc.clears
            subset_joint_measured = True
        elif same_block_multiset:
            unbound_rows = [
                list(src["unbound_by_digest"].get(saved_blocks[i], ())) for i in matched_indices
            ]
            bound = src["bound"]
            total = src["total"]
            share = src["share"]
            extra_numbers = list(src["extra_numbers"])
            skipped_native_rows = src["skipped_native_rows"]
        else:
            unbound_rows = [
                list(src["unbound_by_digest"].get(saved_blocks[i], ())) for i in matched_indices
            ]
            bound = 0
            total = 0
            share = None
            extra_numbers = [
                num
                for d in subset_digests
                if d in per_block
                for num in (per_block[d].get("extra_numbers") or ())
            ]
            skipped_native_rows = 0
            if "joint_measured" in src_ev_data:
                subset_joint_measured = False

        header_lines = [
            line for layout in _table_block_layout(subset_md) for line in layout["header_lines"]
        ]
        by_digest = {
            subset_digests[j]: tuple(unbound_rows[j])
            for j in range(min(len(subset_digests), len(unbound_rows)))
        }
        detail = _build_detail(bound, total, share, src["corroboration_region"])
        subset_per_block = {d: per_block[d] for d in subset_digests if d in per_block}
        ev_data = {
            "bound": bound,
            "total": total,
            "extra_numbers": extra_numbers,
            "skipped_native_rows": skipped_native_rows,
            "unbound_rows": unbound_rows,
            "header_lines": header_lines,
            "corroboration_region": src["corroboration_region"],
            "region_coverage_share": src["coverage_share"],
            "tables_sha256": subset_sha,
            "table_block_sha256s": list(subset_digests),
        }
        if subset_per_block:
            ev_data["per_block_evidence"] = subset_per_block
        if src.get("has_provider_meta"):
            ev_data["provider_id"] = src["provider_id"]
            ev_data["provider_model"] = src["provider_model"]
            ev_data["provider_backend"] = src["provider_backend"]
        if "clears" in src_ev_data or subset_clears is not None:
            ev_data["clears"] = subset_clears
        if "edited_saved_body" in src_ev_data:
            ev_data["edited_saved_body"] = src_ev_data["edited_saved_body"]
        if "joint_measured" in src_ev_data or subset_joint_measured is not None:
            ev_data["joint_measured"] = subset_joint_measured
        return {
            **src,
            "subsetted": True,
            "per_block_evidence": subset_per_block,
            "blocks": subset_digests,
            "block_set": set(subset_digests),
            "tables_sha256": subset_sha,
            "bound": bound,
            "total": total,
            "share": share,
            "extra_numbers": extra_numbers,
            "skipped_native_rows": skipped_native_rows,
            "unbound_rows": unbound_rows,
            "unbound_by_digest": by_digest,
            "header_lines": header_lines,
            "detail": detail,
            "event_data": ev_data,
            "clears": subset_clears,
            "joint_measured": subset_joint_measured,
        }

    def _restore_attribution(src: dict, target_blocks: set[str]) -> dict:
        shipped_engine = src["engine"]
        if not shipped_engine:
            return {}
        if src.get("has_provider_meta"):
            return {
                "engine": shipped_engine,
                "provider_id": src["provider_id"],
                "provider_model": src["provider_model"],
                "provider_backend": src["provider_backend"],
            }
        page = (getattr(state, "pages", None) or {}).get(page_num)
        matches: set[tuple[str, str, str]] = set()
        for att in getattr(page, "attempts", None) or ():
            if (getattr(att, "engine", "") or "") != shipped_engine:
                continue
            att_blocks = set(_corroborated_table_block_digests(getattr(att, "text", "") or ""))
            if target_blocks and target_blocks <= att_blocks:
                matches.add(
                    (
                        getattr(att, "provider_id", "") or "",
                        getattr(att, "provider_model", "") or "",
                        getattr(att, "provider_backend", "") or "",
                    )
                )
        if len(matches) == 1:
            pid, pmodel, pbackend = next(iter(matches))
            return {
                "engine": shipped_engine,
                "provider_id": pid,
                "provider_model": pmodel,
                "provider_backend": pbackend,
            }
        return {
            "engine": shipped_engine,
            "provider_id": "",
            "provider_model": "",
            "provider_backend": "",
        }

    selected_src = (
        _source_from_selected(output.table_corroboration)
        if output.table_corroboration is not None
        else None
    )
    page_obj = (getattr(state, "pages", None) or {}).get(page_num)
    page_admissible_words = (
        getattr(page_obj, "native_words", None)
        if (page_obj is not None and layer_is_admissible_evidence(page_obj))
        else None
    )
    bboxes = getattr(page_obj, "detected_table_bboxes", None) or ()
    live_region = _union_bbox(bboxes) if bboxes else None

    def _measured_clean_block_digests(text: str) -> set[str]:
        """GH-1473 / GH-1484: return table block digests from *text* when every
        block passes ``structure_check``, ``live_region`` is present, and the
        attempt's tables jointly clear live row corroboration against admissible
        ``native_words`` using the same ``REGION_COVERAGE_MIN_SHARE`` bbox-to-page
        fallback the producer uses. Only blocks that themselves contribute
        measured numeric rows (``total > 0``) are certified clean; without
        admissible words or a detected table bbox, returns empty (fail closed)."""
        if not page_admissible_words or live_region is None or not text:
            return set()
        from socr.tables.reconcile import find_table_blocks
        from socr.tables.row_corroboration import corroborate_rows
        from socr.tables.structure_check import check_markdown, structural_gate_fires

        blocks = find_table_blocks(text)
        if not blocks:
            return set()
        lines = text.splitlines()
        blk_mds: list[str] = []
        blk_digests: list[str] = []
        for blk in blocks:
            blk_md = "\n".join(
                line.replace("<!-- row unverified -->", "").rstrip()
                for line in lines[blk.start : blk.end + 1]
            )
            if structural_gate_fires(check_markdown(blk_md)):
                return set()
            blk_mds.append(blk_md)
            blk_digests.append(hashlib.sha256(blk_md.encode("utf-8")).hexdigest()[:24])
        joint_md = "\n\n".join(blk_mds)
        region: tuple[float, float, float, float] | None = live_region
        rc = corroborate_rows(page_admissible_words, joint_md, region)
        if (
            region is not None
            and rc.total > 0
            and (rc.native_numeric_rows / rc.total) < REGION_COVERAGE_MIN_SHARE
        ):
            region = None
            rc = corroborate_rows(page_admissible_words, joint_md, None)
        if rc.clears is not True:
            return set()
        return {
            digest
            for blk_md, digest in zip(blk_mds, blk_digests)
            if corroborate_rows(page_admissible_words, blk_md, region).total > 0
        }

    clean_selected_blocks = set(selected_blocks) if selected_src is None else set()
    clean_candidate_blocks = (
        _measured_clean_block_digests(selected_text) if selected_src is None else set()
    )
    for att in getattr(page_obj, "attempts", None) or ():
        if (
            getattr(att, "audit_passed", False)
            and getattr(att, "table_corroboration", None) is None
        ):
            clean_candidate_blocks.update(
                _measured_clean_block_digests(getattr(att, "text", "") or "")
            )

    block_matches: list[dict | None] = []
    unique_sources: list[dict] = []
    seen_source_keys: set[tuple] = set()

    for blk_digest in saved_blocks:
        if blk_digest in clean_selected_blocks:
            block_matches.append(None)
            continue
        matched: dict | None = None
        if selected_src is not None and (
            blk_digest in selected_src["block_set"]
            or (
                not selected_src["blocks"]
                and (
                    (
                        bool(selected_src["tables_sha256"])
                        and selected_src["tables_sha256"] == saved_digest
                    )
                    or (not selected_src["tables_sha256"] and blk_digest in selected_blocks)
                )
            )
        ):
            matched = selected_src
        else:
            matched = _find_event_for_block(blk_digest)
        block_matches.append(matched)
        if matched is not None and matched["key"] not in seen_source_keys:
            seen_source_keys.add(matched["key"])
            unique_sources.append(matched)

    if not unique_sources:
        # Clear corroboration ONLY when no table blocks ship or every shipped
        # table matches an audited clean candidate. Do not infer resolution from
        # an earlier whole-page resolver event in state.events: on the saved-body
        # path the selected attempt's own corroboration event is suppressed, so
        # an earlier resolver can predate a later corroborated retry. When an
        # edited corroborated table misses exact digests (e.g. 1 cell edited by
        # point repair or re-padded pipes), fail closed by re-measuring against
        # admissible native_words or retaining unmeasured distrust — conservatively
        # keeping WARNING + trust even if re-measurement reports clears=True,
        # because the edited table was never judge-audited.
        if not saved_blocks or all(d in clean_candidate_blocks for d in saved_blocks):
            if output.table_corroboration is not None:
                return replace(output, table_corroboration=None)
            return output
        fallback_src = selected_src if selected_src is not None else _latest_epoch_corrob_event()
        if fallback_src is None:
            return output

        admissible_words = (
            getattr(page_obj, "native_words", None)
            if (page_obj is not None and layer_is_admissible_evidence(page_obj))
            else None
        )
        edited_region = fallback_src["corroboration_region"] or "page"
        edited_md = "\n\n".join(saved_block_texts)
        edited_headers = [
            line for layout in _table_block_layout(edited_md) for line in layout["header_lines"]
        ]
        edited_clears: bool | None = None
        edited_measured = False
        if admissible_words:
            from socr.tables.row_corroboration import corroborate_rows

            bboxes = getattr(page_obj, "detected_table_bboxes", None) or ()
            region = _union_bbox(bboxes) if (edited_region == "bbox_union" and bboxes) else None
            edited_region = "bbox_union" if region is not None else "page"
            rc = corroborate_rows(admissible_words, edited_md, region)
            edited_bound = rc.bound
            edited_total = rc.total
            edited_share = rc.share
            edited_extra = list(rc.extra_numbers)
            edited_skipped = rc.skipped_native_rows
            edited_clears = rc.clears
            edited_measured = True
            edited_unbound_tuples = tuple(
                tuple(rc.unbound_rows[i]) if i < len(rc.unbound_rows) else ()
                for i in range(len(saved_blocks))
            )
        else:
            edited_bound = 0
            edited_total = 0
            edited_share = None
            edited_extra = list(fallback_src["extra_numbers"])
            edited_skipped = 0
            edited_unbound_tuples = tuple(() for _ in saved_blocks)

        edited_unbound = [list(u) for u in edited_unbound_tuples]
        spliced_edited = _splice_unverified_row_markers(output.text or "", edited_unbound_tuples)
        edited_engine = fallback_src["engine"] or (
            output.engine if fallback_src["is_selected"] else "unknown"
        )
        edited_detail = _build_detail(edited_bound, edited_total, edited_share, edited_region)
        if edited_measured and edited_clears is False:
            edited_detail += (
                f" [edited_saved_body; clears=False; {len(edited_extra)} extra numbers]"
            )
        elif edited_measured:
            edited_detail += " [edited_saved_body]"
        else:
            edited_detail += " [edited_saved_body; joint_unmeasured]"
        edited_ev_data = {
            "bound": edited_bound,
            "total": edited_total,
            "extra_numbers": edited_extra,
            "skipped_native_rows": edited_skipped,
            "unbound_rows": edited_unbound,
            "header_lines": edited_headers,
            "corroboration_region": edited_region,
            "region_coverage_share": None,
            "tables_sha256": saved_digest,
            "table_block_sha256s": list(saved_blocks),
            "edited_saved_body": True,
            "joint_measured": edited_measured,
            "clears": edited_clears,
        }
        _append_row_corroboration_event_if_changed(
            state,
            page_num,
            engine=edited_engine,
            detail=edited_detail,
            data=edited_ev_data,
        )
        edited_corrob = {
            "engine": edited_engine,
            "bound": edited_bound,
            "total": edited_total,
            "share": edited_share,
            "extra_numbers": edited_extra,
            "skipped_native_rows": edited_skipped,
            "unbound_rows": edited_unbound,
            "corroboration_region": edited_region,
            "coverage_share": None,
            "header_text": "\n".join(edited_headers),
            "tables_sha256": saved_digest,
            "table_block_sha256s": list(saved_blocks),
            "edited_saved_body": True,
            "joint_measured": edited_measured,
            "clears": edited_clears,
        }
        keep_provider = bool(fallback_src["is_selected"])
        return replace(
            output,
            text=spliced_edited,
            status=PageStatus.WARNING if output.status is PageStatus.SUCCESS else output.status,
            audit_passed=False,
            failure_mode=(
                FailureMode.HEADER_BINDING_UNVERIFIED
                if output.failure_mode is FailureMode.NONE
                else output.failure_mode
            ),
            table_corroboration=edited_corrob,
            engine=edited_engine,
            provider_id=output.provider_id if keep_provider else "",
            provider_model=output.provider_model if keep_provider else "",
            provider_backend=output.provider_backend if keep_provider else "",
        )

    # Re-measure any multi-table source when only a subset of its blocks shipped.
    remapped_by_key: dict[tuple, dict] = {}
    for src in unique_sources:
        matched_indices = [
            i for i, m in enumerate(block_matches) if m is not None and m["key"] == src["key"]
        ]
        matched_digests = tuple(saved_blocks[i] for i in matched_indices)
        if src["blocks"] and matched_digests != src["blocks"]:
            remapped_by_key[src["key"]] = _remeasure_subset(src, matched_indices)
        else:
            remapped_by_key[src["key"]] = src

    unique_sources = [remapped_by_key[s["key"]] for s in unique_sources]
    block_matches = [remapped_by_key[m["key"]] if m is not None else None for m in block_matches]

    aligned_unbound: list[tuple[int, ...]] = []
    for idx, (blk_digest, matched) in enumerate(zip(saved_blocks, block_matches)):
        if matched is None:
            aligned_unbound.append(())
        elif blk_digest in matched["unbound_by_digest"]:
            aligned_unbound.append(matched["unbound_by_digest"][blk_digest])
        elif idx < len(matched["unbound_rows"]):
            aligned_unbound.append(tuple(matched["unbound_rows"][idx]))
        else:
            aligned_unbound.append(())

    has_selected_clean_block = any(
        m is None and d in clean_selected_blocks for d, m in zip(saved_blocks, block_matches)
    )
    has_unmatched_block = any(
        m is None and d not in clean_selected_blocks for d, m in zip(saved_blocks, block_matches)
    )

    def _resolve_shipped_attribution() -> tuple[str, str, str, str]:
        """Compute ``(engine, provider_id, provider_model, provider_backend)``
        for the table blocks actually shipping in ``saved_text``.

        Never credits an unshipped selected candidate; preserves known
        contributors and marks any unmatched block's author as ``unknown``
        while clearing single-provider fields on composite/partial-unknown
        outputs.
        """
        if len(unique_sources) == 1 and not has_selected_clean_block and not has_unmatched_block:
            src0 = unique_sources[0]
            if src0["is_selected"]:
                return (
                    output.engine,
                    output.provider_id,
                    output.provider_model,
                    output.provider_backend,
                )
            restored = _restore_attribution(src0, set(saved_blocks))
            if restored:
                return (
                    restored["engine"],
                    restored["provider_id"],
                    restored["provider_model"],
                    restored["provider_backend"],
                )
            return ("unknown", "", "", "")

        contributors: list[str] = []
        for s in unique_sources:
            eng = s["engine"]
            if eng and eng not in contributors:
                contributors.append(eng)
        if has_selected_clean_block:
            sel_eng = output.engine or ""
            if sel_eng and sel_eng not in contributors:
                contributors.append(sel_eng)
        if has_unmatched_block:
            contributors.append("unknown")
        comp_engine = "+".join(contributors)
        if comp_engine:
            return (comp_engine, "", "", "")
        return ("unknown", "", "", "")

    ship_engine, ship_pid, ship_pmodel, ship_pbackend = _resolve_shipped_attribution()

    if len(unique_sources) == 1:
        spliced_text = _splice_unverified_row_markers(output.text or "", tuple(aligned_unbound))
        src = unique_sources[0]
        _append_row_corroboration_event_if_changed(
            state,
            page_num,
            engine=src["engine"],
            detail=src["detail"],
            data=dict(src["event_data"]),
        )
        aligned_list = [list(u) for u in aligned_unbound]
        attr_unchanged = (
            ship_engine == output.engine
            and ship_pid == output.provider_id
            and ship_pmodel == output.provider_model
            and ship_pbackend == output.provider_backend
        )
        if src["is_selected"] and not src["subsetted"]:
            updated_tc = (
                {**output.table_corroboration, "unbound_rows": aligned_list}
                if output.table_corroboration is not None
                and output.table_corroboration.get("unbound_rows") != aligned_list
                else output.table_corroboration
            )
            if (
                spliced_text == (output.text or "")
                and updated_tc is output.table_corroboration
                and attr_unchanged
            ):
                return output
            return replace(
                output,
                text=spliced_text,
                table_corroboration=updated_tc,
                engine=ship_engine,
                provider_id=ship_pid,
                provider_model=ship_pmodel,
                provider_backend=ship_pbackend,
            )
        corrob = {
            "engine": src["engine"] or ship_engine,
            "bound": src["bound"],
            "total": src["total"],
            "share": src["share"],
            "extra_numbers": list(src["extra_numbers"]),
            "skipped_native_rows": src["skipped_native_rows"],
            "unbound_rows": aligned_list,
            "corroboration_region": src["corroboration_region"],
            "coverage_share": src["coverage_share"],
            "header_text": "\n".join(src["header_lines"]),
            "tables_sha256": src["tables_sha256"] or saved_digest,
            "table_block_sha256s": list(src["blocks"]),
        }
        if src.get("edited_saved_body"):
            corrob["edited_saved_body"] = True
        if src.get("joint_measured") is not None:
            corrob["joint_measured"] = src["joint_measured"]
        if "clears" in src["event_data"]:
            corrob["clears"] = src["event_data"]["clears"]
        return replace(
            output,
            text=spliced_text,
            status=PageStatus.WARNING if output.status is PageStatus.SUCCESS else output.status,
            audit_passed=False,
            failure_mode=(
                FailureMode.HEADER_BINDING_UNVERIFIED
                if output.failure_mode is FailureMode.NONE
                else output.failure_mode
            ),
            table_corroboration=corrob,
            engine=ship_engine,
            provider_id=ship_pid,
            provider_model=ship_pmodel,
            provider_backend=ship_pbackend,
        )

    # Multiple separately corroborated sources present in the same saved page:
    # keep each contributing source's observation, and measure the shipped
    # corroborated tables JOINTLY against the admissible native layer so two
    # readers cannot double-spend the same native numeric occurrences.
    from collections import Counter

    combined_engine = "+".join(dict.fromkeys(s["engine"] for s in unique_sources if s["engine"]))
    combined_headers = [ln for s in unique_sources for ln in s["header_lines"]]
    combined_region = (
        "page"
        if any(s["corroboration_region"] == "page" for s in unique_sources)
        else unique_sources[0]["corroboration_region"]
    )
    matched_indices = [i for i, m in enumerate(block_matches) if m is not None]
    matched_blocks = [saved_blocks[i] for i in matched_indices]

    page = (getattr(state, "pages", None) or {}).get(page_num)
    admissible_words = (
        getattr(page, "native_words", None)
        if (page is not None and layer_is_admissible_evidence(page))
        else None
    )

    joint_measured = False
    combined_clears: bool | None = None
    if admissible_words:
        from socr.tables.row_corroboration import corroborate_rows

        bboxes = getattr(page, "detected_table_bboxes", None) or ()
        region = _union_bbox(bboxes) if (combined_region == "bbox_union" and bboxes) else None
        combined_region = "bbox_union" if region is not None else "page"
        joint_md = "\n\n".join(saved_block_texts[i] for i in matched_indices)
        rc = corroborate_rows(admissible_words, joint_md, region)
        combined_bound = rc.bound
        combined_total = rc.total
        combined_share = rc.share
        combined_extra = list(rc.extra_numbers)
        combined_skipped = rc.skipped_native_rows
        combined_clears = rc.clears
        joint_measured = True
        for pos, blk_idx in enumerate(matched_indices):
            if pos < len(rc.unbound_rows):
                aligned_unbound[blk_idx] = tuple(rc.unbound_rows[pos])
    else:
        prior_joint: dict | None = None
        target_counter = Counter(matched_blocks)
        for ev in reversed(getattr(state, "events", None) or ()):
            if getattr(ev, "page_num", None) != page_num:
                continue
            if is_active_table_resolver(ev)[0]:
                break
            if getattr(ev, "kind", "") != "structure_class_row_corroborated":
                continue
            ev_data = getattr(ev, "data", None) or {}
            if not (ev_data.get("combined") and ev_data.get("joint_measured")):
                continue
            if Counter(_event_blocks(ev_data)) == target_counter:
                prior_joint = ev_data
                break
        if prior_joint is not None:
            combined_bound = int(prior_joint.get("bound") or 0)
            combined_total = int(prior_joint.get("total") or 0)
            combined_share = (combined_bound / combined_total) if combined_total else None
            combined_extra = list(prior_joint.get("extra_numbers") or ())
            combined_skipped = int(prior_joint.get("skipped_native_rows") or 0)
            combined_clears = prior_joint.get("clears")
            combined_region = str(prior_joint.get("corroboration_region") or combined_region)
            joint_measured = True
        else:
            # No admissible native layer and no prior joint measurement: never
            # fabricate a summed joint row-bound count; preserve each source's
            # observed excess numbers as a lower bound and mark joint unmeasured.
            combined_bound = 0
            combined_total = 0
            combined_share = None
            combined_extra = [num for s in unique_sources for num in s["extra_numbers"]]
            combined_skipped = 0
            combined_clears = None

    spliced_text = _splice_unverified_row_markers(output.text or "", tuple(aligned_unbound))
    combined_unbound = [list(u) for u in aligned_unbound]
    combined_detail = _build_detail(combined_bound, combined_total, combined_share, combined_region)
    if joint_measured and combined_clears is False:
        combined_detail += f" [joint_clears=False; {len(combined_extra)} extra numbers]"
    elif not joint_measured:
        combined_detail += " [joint_unmeasured]"
    combined_event_data = {
        "bound": combined_bound,
        "total": combined_total,
        "extra_numbers": combined_extra,
        "skipped_native_rows": combined_skipped,
        "unbound_rows": combined_unbound,
        "header_lines": combined_headers,
        "corroboration_region": combined_region,
        "region_coverage_share": None,
        "tables_sha256": saved_digest,
        "table_block_sha256s": matched_blocks,
        "combined": True,
        "joint_measured": joint_measured,
        "clears": combined_clears,
        "contributing_sources": [_atomic_snapshot(s) for s in unique_sources],
    }
    _append_row_corroboration_event_if_changed(
        state,
        page_num,
        engine=combined_engine,
        detail=combined_detail,
        data=combined_event_data,
    )
    combined_corrob = {
        "engine": combined_engine or ship_engine,
        "bound": combined_bound,
        "total": combined_total,
        "share": combined_share,
        "extra_numbers": combined_extra,
        "skipped_native_rows": combined_skipped,
        "unbound_rows": combined_unbound,
        "corroboration_region": combined_region,
        "coverage_share": None,
        "header_text": "\n".join(combined_headers),
        "tables_sha256": saved_digest,
        "table_block_sha256s": matched_blocks,
        "joint_measured": joint_measured,
        "clears": combined_clears,
    }
    return replace(
        output,
        text=spliced_text,
        status=PageStatus.WARNING if output.status is PageStatus.SUCCESS else output.status,
        audit_passed=False,
        failure_mode=(
            FailureMode.HEADER_BINDING_UNVERIFIED
            if output.failure_mode is FailureMode.NONE
            else output.failure_mode
        ),
        table_corroboration=combined_corrob,
        engine=ship_engine,
        provider_id=ship_pid,
        provider_model=ship_pmodel,
        provider_backend=ship_pbackend,
    )


def _apply_row_corroboration_disclosure(
    state,
    page_num: int,
    grid_winner,
    corroboration,
    region_kind: str,
    coverage_share: float | None,
    *,
    emit_event: bool = True,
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
    text = grid_winner.text or ""
    spliced = _splice_unverified_row_markers(text, corroboration.unbound_rows)
    header_lines = [line for layout in _table_block_layout(text) for line in layout["header_lines"]]
    share = corroboration.share
    engine = grid_winner.engine or ""
    detail = (
        f"row corroboration kept this candidate over the structure-class floor: "
        f"{corroboration.bound}/{corroboration.total} rows bound"
        + (f" (share {share:.3f})" if share is not None else "")
        + f" [corroboration_region={region_kind}]"
    )
    block_digests = _corroborated_table_block_digests(text)
    per_block = _per_block_corroboration_evidence(state, page_num, text, region_kind)
    data = {
        "bound": corroboration.bound,
        "total": corroboration.total,
        "extra_numbers": list(corroboration.extra_numbers),
        "skipped_native_rows": corroboration.skipped_native_rows,
        "unbound_rows": [list(idxs) for idxs in corroboration.unbound_rows],
        "header_lines": header_lines,
        "corroboration_region": region_kind,
        "region_coverage_share": coverage_share,
        "tables_sha256": _corroborated_tables_digest(text),
        "table_block_sha256s": list(block_digests),
        "provider_id": getattr(grid_winner, "provider_id", "") or "",
        "provider_model": getattr(grid_winner, "provider_model", "") or "",
        "provider_backend": getattr(grid_winner, "provider_backend", "") or "",
    }
    if per_block:
        data["per_block_evidence"] = per_block
    if emit_event:
        _append_row_corroboration_event_if_changed(
            state,
            page_num,
            engine=engine,
            detail=detail,
            data=data,
        )
    if spliced == text:
        return grid_winner
    return replace(grid_winner, text=spliced)
