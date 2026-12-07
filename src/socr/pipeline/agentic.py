"""Cost-aware agentic per-page OCR routing.

The core of "best cost-effective provider on the go": for each page, try the
cheapest available provider, let a judge decide whether the output is good
enough, and escalate up the cost ladder only when it is not. Stop at the first
accepted output; if none is accepted, keep the best attempt.

Control flow lives in Python (the panel was unanimous: the LLM is a stateless
per-page decision function, not the orchestrator). ``route_page`` is pure given
its two injected dependencies:

  - ``run_provider(profile, page_num) -> PageOutput`` — actually OCR one page with
    one provider. It takes the whole ``ProviderProfile``, not just its
    ``EngineType``: local and cloud Qwen share ``EngineType.QWEN``, so an engine
    alone cannot say which backend/model must run (GH-159). The orchestrator wires
    the real implementation (render + engine call); tests pass a stub.
  - a ``PageJudge`` — accept/escalate verdict for one page's output. Either the
    VLM judge (``VLMPageJudge``) or the heuristic fallback (``HeuristicPageJudge``)
    so the loop still works with no model available.

Every attempt (engine, cost, verdict) is recorded so the manifest can store the
winning provider and the total cost is known.
"""

from __future__ import annotations

import concurrent.futures
import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from socr.core.config import EngineType
from socr.core.daemon_call import submit_daemon
from socr.core.providers import ProviderProfile
from socr.core.verdict import EXACT_PASS_ACCEPT_REASON, NATIVE_TABLE_EXACT_PASS_KIND
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_EXCEPTION,
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_TIMEOUT,
    REJECTION_AMBIGUOUS_DEFERRED,
    REJECTION_JUDGE_ONLY,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.judge.judge import JudgeVerdict, is_page_judge_timeout
from socr.tables.label_canonical import canonicalize_candidate
from socr.tables.reconcile import TABLE_BLANK_LINES_DROPPED_KIND, drop_blank_table_lines

if TYPE_CHECKING:
    from socr.tables.furniture import DocumentFurniture

logger = logging.getLogger(__name__)

# Soft-timeout defaults per provider engine type.
# Values are derived from measured worst-case latencies on the owner's 64GB
# Mac, recorded in scratch/bench/out200/results.tsv (2026-06-13):
#   qwen3-vl:30b-a3b-instruct (local): ~50-60s prose/math, ~91-125s dense tables
#   thinking build qwen3-vl:30b:        never terminates (the case this guard catches)
# Values sit comfortably above the real worst-case but well below runaway.
DEFAULT_PROVIDER_TIMEOUTS: dict[EngineType, float] = {
    # local qwen3-vl:30b-a3b-instruct: 91-125s observed; 300s catches runaway
    EngineType.QWEN: 300.0,
    # Gemma cloud runs layout-aware crops over Ollama Cloud; bound per-page
    # wall clock to match the Gemini cloud ceiling instead of falling through
    # to config.timeout (1800s per crop).
    EngineType.GEMMA: 240.0,
    # Gemini API latency not directly measured in bench data;
    # 240s is a conservative upper-bound (cloud endpoint typically fast;
    # guard exists primarily for thinking-runaway, not Gemini)
    EngineType.GEMINI: 240.0,
}

RunProvider = Callable[[ProviderProfile, int], PageOutput]


@dataclass
class AcceptDecision:
    """A judge's accept/escalate verdict for one page output."""

    accept: bool
    reason: str = ""
    confidence: float = 0.0
    raw_verdict: object | None = None  # JudgeVerdict when a VLM judged
    #: #713 round 4 (Astra P2): the TYPED outcome THIS invocation produced when
    #: the decision is not a judge's answer at all. "" -- the default, and what
    #: every real verdict carries -- means a judge looked and decided.
    #:
    #: Only ``_UnverifiedTableRejection._reject_unverified`` sets it today, to
    #: ``JUDGE_OUTCOME_VERIFIER_ERROR``: the deterministic table verifier RAISED,
    #: so the inner judge was never consulted and the negative decision is a
    #: fail-closed refusal to proceed, not a refusal of the content.
    #:
    #: It rides on the DECISION rather than on the output because the outcome is
    #: a fact about one call. The boundary previously inferred it by comparing
    #: ``PageOutput.rejection_class`` before and after -- which cannot tell "the
    #: verifier set this value again" from "the judge left a stale value
    #: untouched", so a SECOND consecutive verifier crash on the same output was
    #: recorded as a completed rejection and destroyed the credential (Astra
    #: round 4). A value carried out of the call has no such blind spot.
    judge_outcome: str = ""


class PageJudge(Protocol):
    """Decides whether a page's OCR output is good enough to stop escalating."""

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision: ...


#: The ``ProviderAttempt.reason`` recorded when a provider itself exceeded its
#: deadline. #800: consumers that must act on a PROVIDER timeout -- and not on a
#: judge timeout, whose reason is ``"judge raised: page judge timeout ..."`` and
#: also contains the word -- compare against this, never a substring.
REASON_PROVIDER_TIMEOUT = "provider timeout"


@dataclass
class ProviderAttempt:
    engine: EngineType
    output: PageOutput
    cost_usd: float
    accepted: bool
    reason: str = ""
    raw_verdict: object | None = None
    provider_id: str = ""
    model: str = ""
    backend: str = ""
    #: #1346: a paid rung that ran only because the block was lifted, after a free rung
    #: the witness had refuted. When it is not accepted, its reading is a record, never a
    #: candidate: it cannot win ``_best_effort`` and cannot be promoted, so the page ends
    #: as it did when this rung was a zero-text stub.
    paid_after_witness_dispute: bool = False


@dataclass
class PageDecision:
    """Outcome of routing one page through the cost ladder."""

    page_num: int
    final_output: PageOutput
    attempts: list[ProviderAttempt] = field(default_factory=list)
    accepted: bool = False
    #: #1359: set by ``settle_scanned_table_decision`` when a table-free paid reading lifted the
    #: scanned-table floor over an earlier disputed table; the orchestrator records it as an
    #: audit event. ``None`` otherwise.
    floor_lift: dict | None = None

    @property
    def total_cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def escalations(self) -> int:
        """Number of times we moved to a costlier provider (attempts - 1)."""
        return max(0, len(self.attempts) - 1)

    @property
    def winning_engine(self) -> str:
        return self.final_output.engine


# W2-07: the judges and the scanned-table settlement helpers live in sibling modules.
# They are imported HERE, below the dataclasses, because those modules import
# ``AcceptDecision`` / ``PageJudge`` / ``PageDecision`` / ``ProviderAttempt`` from this
# one; every name is re-exported so ``socr.pipeline.agentic`` stays the one public address.
from socr.pipeline.judges import (  # noqa: E402, F401
    CircuitBreakerPageJudge,
    HeuristicPageJudge,
    VLMPageJudge,
    _judge_circuit_is_open,
)
from socr.pipeline.table_judges import (  # noqa: E402, F401
    _VERIFIER_FATAL,
    SourceEvidenceTableJudge,
    _second_reading_of,
    _UnverifiedTableRejection,
)
from socr.pipeline.table_settlement import (  # noqa: E402, F401
    _HTML_TABLE_BLOCK_RE,
    _collect_evidence_table_tokens,
    _disputed_table_obligations,
    _evidence_readable_table_count,
    _header_label_credit,
    _html_tables_have_headers,
    _note_promotion_failure,
    _promotion_inner_judge,
    _PromotionLayerAbstainJudge,
    _table_free_paid_lift,
    _witness_supported_numeric_tokens,
    accepted_winner_has_passed_table,
    paid_reading_keeps_disputed_table_tokens,
    promote_unchecked_table_attempt,
    settle_scanned_table_decision,
    winner_accounts_for_marked_tables,
)

#: Skip-stub reasons recorded by ``route_page`` when a paid rung is skipped BEFORE
#: launching any provider call. Used by ``_page_had_real_paid_attempt`` so pre-call
#: skips never masquerade as a real paid call, while timed-out or raising calls DO.
REASON_PAID_SKIPPED_JUDGE_CIRCUIT = "paid escalation skipped (judge circuit open)"
REASON_PAID_BLOCKED_PREFIX = "paid escalation blocked"
REASON_BUDGET_EXCEEDED = "budget exceeded"


def is_route_paid_skip_reason(reason: str) -> bool:
    """True when *reason* names a pre-call paid-rung skip stub from ``route_page``."""
    text = (reason or "").strip()
    return (
        text == REASON_PAID_SKIPPED_JUDGE_CIRCUIT
        or text == REASON_BUDGET_EXCEEDED
        or text.startswith(REASON_PAID_BLOCKED_PREFIX)
    )


def _error_output(page_num: int, msg: str) -> PageOutput:
    return PageOutput(
        page_num=page_num, text="", status=PageStatus.ERROR, error=msg, audit_passed=False
    )


def is_failed_candidate(output: PageOutput) -> bool:
    """True for an ERROR / CLI_ERROR output: a provider failure, never page content.

    GH-1020: such an output must not be picked by ``_best_effort`` and must not reach
    the table ladder or a table-escalation rung, which read ``output.text`` without a
    status check.
    """
    return output.status == PageStatus.ERROR or output.failure_mode == FailureMode.CLI_ERROR


def _provider_call_never_ran(output: PageOutput) -> bool:
    """An ERROR with no text and MODEL_UNAVAILABLE: the provider was not called (cap, quota)."""
    return (
        output.status == PageStatus.ERROR
        and output.failure_mode == FailureMode.MODEL_UNAVAILABLE
        and not (output.text or "").strip()
    )


def _best_effort(attempts: list[ProviderAttempt], page_num: int) -> ProviderAttempt:
    """When nothing was accepted, keep the most trustworthy attempt.

    Prefer an attempt that passed its own audit, then highest confidence, then
    most words, then the last (most-escalated) attempt. Never return empty if a
    non-empty attempt exists.
    """
    # The pre-GH-1020 selection, byte for byte: non-empty attempts, else all attempts.
    # #1346: a paid reading that ran after a witness dispute and was not accepted is a
    # journal entry, not a candidate (it stood in as an empty stub while the rung was blocked).
    usable = [a for a in attempts if a.output.text.strip() and not a.paid_after_witness_dispute]
    pool = usable or attempts
    # GH-1020: the only change. A failed candidate can never beat a usable one; when
    # every attempt failed, ``pool`` above is exactly what it always was.
    healthy = [a for a in usable if not is_failed_candidate(a.output)]
    pool = healthy or pool
    if not pool:
        return ProviderAttempt(
            engine=EngineType.AUTO,
            output=_error_output(page_num, "no provider produced output"),
            cost_usd=0.0,
            accepted=False,
            reason="all providers failed",
        )
    return max(
        pool,
        key=lambda a: (
            a.output.audit_passed,
            a.output.confidence,
            a.output.word_count,
        ),
    )


#: #1013: the outcomes of re-judging a timed-out candidate on resume, and the audit-event
#: kind each is surfaced under. Only ``accepted`` ships the candidate.
REJUDGE_ACCEPTED = "accepted"
REJUDGE_REJECTED = "rejected"
REJUDGE_TIMEOUT = "timeout"
REJUDGE_ERROR = "error"
REJUDGE_EVENT_KINDS = tuple(
    f"rejudge_{o}" for o in (REJUDGE_ACCEPTED, REJUDGE_REJECTED, REJUDGE_TIMEOUT, REJUDGE_ERROR)
)


def rejudge_candidate(
    make_candidate: Callable[[], PageOutput],
    prof: ProviderProfile,
    judge: PageJudge,
    *,
    attempts: int,
) -> tuple[str, str, PageOutput | None]:
    """#1013: ask ``judge`` about the kept bytes at most ``attempts`` times.

    ``make_candidate`` returns a FRESH ``PageOutput`` each call: every attempt judges
    its own snapshot, because a deadline worker can outlive its attempt and the table
    verifier can rewrite ``text`` in place. Acceptance binds to the sha256 of the bytes
    first judged: a snapshot whose text no longer hashes to it was rewritten, so its
    verdict is not a verdict on the kept bytes.

    ACCEPTED requires an explicit COMPLETED acceptance: ``accept``, no ``judge_outcome``
    (a verifier crash wears a verdict's shape), and a ``JudgeVerdict`` the judge itself
    produced in ``raw_verdict`` (a heuristic decision carries none). Anything else is
    ``REJUDGE_ERROR``. Only a TIMEOUT is retried (a missing verdict); an accept, a
    completed rejection or any other failure ends the loop. Returns ``(outcome, reason, shipped)``;
    ``shipped`` is a deep copy of the judged snapshot on ACCEPTED, else ``None``.
    """
    from socr.core.page_credential import sha256_text

    outcome, reason = REJUDGE_ERROR, "no re-judge attempt was allowed"
    judged_sha = sha256_text(make_candidate().text)
    for _ in range(max(attempts, 0)):
        snapshot = make_candidate()
        try:
            decision = judge.assess(snapshot, prof)
        except Exception as exc:
            outcome = REJUDGE_TIMEOUT if is_page_judge_timeout(exc) else REJUDGE_ERROR
            reason = f"judge raised: {exc}"
            if outcome == REJUDGE_TIMEOUT:
                continue
            break
        reason = decision.reason
        if decision.judge_outcome:
            outcome = REJUDGE_ERROR
            reason = f"decision carries a judge_outcome ({decision.judge_outcome}), not a verdict"
            break
        if sha256_text(snapshot.text) != judged_sha:
            outcome, reason = REJUDGE_ERROR, "the judge chain rewrote the kept bytes"
            break
        if decision.accept:
            if isinstance(decision.raw_verdict, JudgeVerdict):
                # Ship a COPY OF THE JUDGED snapshot, never a rebuild: verification sets
                # fields on it in place (``table_label_unverified``, corroboration, audit
                # notes, status, failure mode) that the manifest guards read. The copy
                # is taken now, so nothing that still holds ``snapshot`` can alter it.
                shipped = copy.deepcopy(snapshot)
                if sha256_text(shipped.text) != judged_sha:
                    return (
                        REJUDGE_ERROR,
                        "the accepted snapshot no longer hashes to the kept bytes",
                        None,
                    )
                return REJUDGE_ACCEPTED, reason, shipped
            outcome, reason = REJUDGE_ERROR, "acceptance is not a completed VLM verdict"
            break
        outcome = REJUDGE_REJECTED
        break
    return outcome, reason, None


def route_page(
    page_num: int,
    ladder: list[ProviderProfile],
    run_provider: RunProvider,
    judge: PageJudge,
    *,
    max_attempts: int = 0,
    remaining_budget: float | None = None,
    provider_timeout: dict[EngineType, float] | None = None,
    on_candidate: Callable[[int, PageOutput], None] | None = None,
    sparse_signals: "SparsePageSignals | None" = None,
    audit_min_words: int = 40,
    block_paid_on_source_evidence: bool | None = None,
    sparse_word_count_exempt: bool = True,
) -> PageDecision:
    """Route one page: cheapest provider first, escalate until the judge accepts.

    Escalation is bounded by ladder exhaustion and the cost controls — NOT by
    a retry count. The historical ``max_retries + 1`` cap made the paid rungs
    mathematically unreachable whenever 3+ free local engines were installed,
    so "escalate to cloud when needed" never happened (issue #39).

    Args:
        page_num: 1-indexed page.
        ladder: providers ordered cheapest-first (see ``provider_ladder``).
        run_provider: runs one provider profile on one page.
        judge: accept/escalate decision per output.
        max_attempts: optional cap on providers tried (0 = whole ladder, the
            default). Kept for explicit user overrides and tests only.
        remaining_budget: document budget left, in USD. Checked BEFORE each
            rung: a paid provider that does not fit is skipped (free rungs
            always fit), instead of discovering the overrun after spending.
            ``None`` = unbounded.
        on_candidate: called at the candidate boundary below -- once per rung,
            on the canonicalised candidate, BEFORE the judge assesses it. A
            transform that must apply to what is judged, selected, bound and
            persisted belongs here and nowhere later; anything after this point
            is changing text a verdict has already been passed on.
        provider_timeout: optional per-provider wall-clock timeout in seconds.
            When a provider's ``EngineType`` is present in this dict, the
            ``run_provider`` call is wrapped with a
            ``concurrent.futures.ThreadPoolExecutor`` timeout. On timeout the
            provider is treated like a raised exception: an ERROR attempt is
            recorded and the loop escalates to the next rung.
            ``None`` (the default) disables all timeouts (backward-compatible).
        block_paid_on_source_evidence: ``None`` takes
            ``BLOCK_PAID_ON_SOURCE_EVIDENCE_DEFAULT`` (#1346: a witness-refuted free
            rung does not stop the paid rung). ``True`` restores the old block.
    """
    if not ladder:
        return PageDecision(page_num, _error_output(page_num, "no providers available"))

    from socr.routing.cascade_policy import (
        BLOCK_PAID_ON_SOURCE_EVIDENCE_DEFAULT,
        SparsePageSignals,
        blocks_paid_escalation,
        is_paid_profile,
        paid_gemini_block_after_reject,
    )

    if block_paid_on_source_evidence is None:
        block_paid_on_source_evidence = BLOCK_PAID_ON_SOURCE_EVIDENCE_DEFAULT
    limit = len(ladder) if max_attempts <= 0 else min(max_attempts, len(ladder))
    attempts: list[ProviderAttempt] = []
    tried = 0
    paid_escalation_blocked = False
    paid_block_tag = ""
    witness_disputed = False
    #: #1355: the earlier reading(s) a witness dispute refuted, as ``(engine, text)``.
    disputed_readings: list[tuple[str, str]] = []
    sig = sparse_signals or SparsePageSignals()

    for prof in ladder:
        if tried >= limit:
            break
        if is_paid_profile(prof) and _judge_circuit_is_open(judge):
            logger.info(
                "page %s: skipping paid rung %s (page-judge circuit breaker is open)",
                page_num,
                prof.engine.value,
            )
            attempts.append(
                ProviderAttempt(
                    engine=prof.engine,
                    output=_error_output(page_num, "judge circuit open"),
                    cost_usd=0.0,
                    accepted=False,
                    reason=REASON_PAID_SKIPPED_JUDGE_CIRCUIT,
                    provider_id=prof.id,
                    model=prof.model,
                    backend=prof.backend,
                )
            )
            continue
        if paid_escalation_blocked and is_paid_profile(prof):
            logger.info(
                "page %s: skipping paid rung %s (prior %s)",
                page_num,
                prof.engine.value,
                paid_block_tag or "paid escalation block",
            )
            attempts.append(
                ProviderAttempt(
                    engine=prof.engine,
                    output=_error_output(page_num, "paid escalation blocked"),
                    cost_usd=0.0,
                    accepted=False,
                    reason=f"{REASON_PAID_BLOCKED_PREFIX} ({paid_block_tag or 'policy'})",
                    provider_id=prof.id,
                    model=prof.model,
                    backend=prof.backend,
                )
            )
            continue
        if remaining_budget is not None and prof.cost_per_page_usd > remaining_budget:
            logger.info(
                "page %s: skipping %s ($%g/page exceeds remaining budget $%g)",
                page_num,
                prof.engine.value,
                prof.cost_per_page_usd,
                remaining_budget,
            )
            # Record a stub attempt so the manifest journal captures the skip
            # reason for every rung (not just the ones that ran).
            attempts.append(
                ProviderAttempt(
                    engine=prof.engine,
                    output=_error_output(page_num, "budget exceeded"),
                    cost_usd=0.0,
                    accepted=False,
                    reason=REASON_BUDGET_EXCEEDED,
                    provider_id=prof.id,
                    model=prof.model,
                    backend=prof.backend,
                )
            )
            continue
        tried += 1
        timeout_sec: float | None = (
            provider_timeout.get(prof.engine) if provider_timeout is not None else None
        )
        try:
            if timeout_sec is not None:
                # GH-974: a DAEMON thread (GH-172 showed ThreadPoolExecutor workers
                # are not, and hold the interpreter open while a wedged socket
                # never returns). The abandoned call is discarded at exit.
                future = submit_daemon(run_provider, prof, page_num)
                try:
                    output = future.result(timeout=timeout_sec)
                except concurrent.futures.TimeoutError:
                    future.cancel()
                    logger.warning(
                        "provider %s timed out on page %s (%.2fs) — escalating",
                        prof.engine.value,
                        page_num,
                        timeout_sec,
                    )
                    attempts.append(
                        ProviderAttempt(
                            engine=prof.engine,
                            output=_error_output(
                                page_num,
                                f"{prof.engine.value}: timed out after {timeout_sec}s",
                            ),
                            cost_usd=0.0,
                            accepted=False,
                            reason=REASON_PROVIDER_TIMEOUT,
                            # GH-344: the timeout branch was the only attempt
                            # that omitted these. Budget skip, provider raise,
                            # judge raise and the accepted path all record them,
                            # so a timed-out rung was the one journal entry that
                            # could not say WHICH provider timed out -- exactly
                            # the entry an operator reads first.
                            provider_id=prof.id,
                            model=prof.model,
                            backend=prof.backend,
                        )
                    )
                    continue
            else:
                output = run_provider(prof, page_num)
        except Exception as exc:  # a provider blowing up must not kill the page
            logger.warning("provider %s failed on page %s: %s", prof.engine.value, page_num, exc)
            attempts.append(
                ProviderAttempt(
                    engine=prof.engine,
                    output=_error_output(page_num, f"{prof.engine.value}: {exc}"),
                    cost_usd=0.0,
                    accepted=False,
                    reason="provider raised",
                    provider_id=prof.id,
                    model=prof.model,
                    backend=prof.backend,
                )
            )
            continue

        # A call that never went out (the paid-page cap, the quota circuit) returns an
        # ERROR with no text; it costs nothing and spends none of the budget.
        charge = 0.0 if _provider_call_never_ran(output) else prof.cost_per_page_usd
        after_dispute = witness_disputed and is_paid_profile(prof)
        if after_dispute:
            # #1346: the flag travels with the bytes, so the verdict can mark the page
            # whenever this reading ships (see ``verdict._paid_after_dispute_clause``).
            output.paid_after_witness_dispute = True
        if remaining_budget is not None:
            remaining_budget -= charge

        # #688 -- THE candidate boundary. This is where a provider's proposed
        # ``PageOutput.text`` becomes the candidate everything downstream
        # judges, selects, binds, adjudicates and persists, so it is where its
        # table row labels are canonicalised (decode the intended entities,
        # drop the presentation indentation). Row/column counts and every
        # value cell are untouched, so no physical cell reference moves. The
        # provider's raw bytes remain immutable provenance in the transcript
        # the caller keeps; what changes is the candidate.
        canonicalize_candidate(output)
        if on_candidate is not None:
            on_candidate(page_num, output)

        if after_dispute:
            # #1355: hand the witness the most recent refuted reading by ANOTHER engine, so it
            # can corroborate a sign or decimal point its own reading lost. Never set on a free
            # reading, so a free rung is never rescued by it.
            output.witness_second_reading = next(
                (r for r in reversed(disputed_readings) if r[0] != output.engine), None
            )
        try:
            decision = judge.assess(output, prof)
        except Exception as exc:  # a judge blowing up must not kill the document
            # Mirror the provider guard above. The text is real — only the
            # verdict is missing — so the attempt is recorded UNJUDGED and stays
            # eligible for ``_best_effort``; the loop escalates. Without this an
            # HTTP error from the judge backend (e.g. a 404 on a model that was
            # never pulled) propagates out of the per-page loop in
            # ``_phase_agentic`` and takes the whole document with it (#133).
            logger.warning("judge failed on page %s at %s: %s", page_num, prof.engine.value, exc)
            # #713: record the TYPED outcome on the attempt itself. The reason
            # string below still carries the raw exception text for the audit
            # trail, but no gate may key on it: it interpolates an arbitrary
            # ``str(exc)``, so "timed out" in it proves nothing about who said
            # it. Only this field separates an infrastructure timeout -- the
            # one outcome #713's credentialed stand-in may act on -- from a
            # judge defect, a refusal, or a malformed response, and it is set
            # from the exception's TYPE. A completed rejection never reaches
            # this branch at all (it returns a decision), and a provider blowing
            # up is caught by the guard above, which never touches this field.
            output.judge_outcome = (
                JUDGE_OUTCOME_TIMEOUT if is_page_judge_timeout(exc) else JUDGE_OUTCOME_EXCEPTION
            )
            attempts.append(
                ProviderAttempt(
                    engine=prof.engine,
                    output=output,
                    cost_usd=charge,
                    accepted=False,
                    reason=f"judge raised: {exc}",
                    provider_id=prof.id,
                    model=prof.model,
                    backend=prof.backend,
                    paid_after_witness_dispute=after_dispute,
                )
            )
            continue
        finally:
            output.witness_second_reading = None

        # #713 round 2 (Astra P1-2): the judge COMPLETED. Record that typed
        # outcome on the attempt's own output BEFORE the attempt is appended,
        # and on a refusal drop any acceptance credential riding on it.
        #
        # ``output`` is a live object a previous rung may already have stamped
        # ``JUDGE_OUTCOME_TIMEOUT`` (and the table gate may already have minted a
        # credential against). A completed verdict on these exact bytes is a
        # LATER, applicable answer to the same question the timed-out judge never
        # answered, so it supersedes it: the credentialed stand-in in
        # ``manifest.credentialed_judge_timeout_winner`` admits only
        # ``JUDGE_OUTCOME_TIMEOUT``, and after this line that page can no longer
        # reach it. Retiring the credential too is belt-and-braces on the same
        # fact -- authority to ship must never outlive the verdict that would
        # have refused it.
        # #713 (Astra rounds 2-4): a decision object is NOT proof a judge answered.
        # ``_UnverifiedTableRejection._reject_unverified`` returns a negative
        # ``AcceptDecision`` when the deterministic table VERIFIER RAISED, before
        # the inner judge is ever consulted -- an infrastructure failure wearing
        # a verdict's shape. Stamping it COMPLETED made every downstream reader
        # ("a later completed verdict refused these bytes") retire a credential
        # nothing had contradicted, and the page shipped the fail-closed floor on
        # the strength of a crash.
        #
        # The outcome is read from the DECISION this call returned, never from
        # the reason text and never from a before/after comparison of
        # ``output.rejection_class``: that field persists across rungs, so a
        # same-value assignment -- a second verifier crash on the same output --
        # is invisible to a snapshot, and the second crash was recorded as a
        # completed rejection (Astra round 4). A stale class from an earlier rung
        # still cannot disguise a real refusal, because a real verdict carries no
        # ``judge_outcome`` at all.
        missing_verdict = decision.judge_outcome if not decision.accept else ""
        if decision.accept:
            output.judge_outcome = JUDGE_OUTCOME_COMPLETED
        elif missing_verdict == JUDGE_OUTCOME_SOURCE_EVIDENCE:
            # #1126-r6: witness-contradicted bytes are a completed refusal, not a
            # missing verdict — retire any credential without stamping page_judge_completed.
            output.judge_outcome = JUDGE_OUTCOME_SOURCE_EVIDENCE
            output.table_acceptance_credential = None
            output.judge_accepted = False
        elif missing_verdict:
            # A missing verdict cannot retire another missing verdict either: an
            # already-typed timeout stands, so a verifier crashing on a LATER
            # rung does not destroy the very stand-in this ticket exists for.
            if output.judge_outcome != JUDGE_OUTCOME_TIMEOUT:
                output.judge_outcome = missing_verdict
        else:
            output.judge_outcome = JUDGE_OUTCOME_COMPLETED
            output.table_acceptance_credential = None
        # #1129 r9: stamp the judge verdict here; #1124 may later set att.accepted
        # False without changing what the judge said.
        if decision.accept:
            output.judge_accepted = True
        elif not missing_verdict:
            output.judge_accepted = False
        attempts.append(
            ProviderAttempt(
                engine=prof.engine,
                output=output,
                cost_usd=charge,
                accepted=decision.accept,
                reason=decision.reason,
                raw_verdict=decision.raw_verdict,
                provider_id=prof.id,
                model=prof.model,
                backend=prof.backend,
                paid_after_witness_dispute=after_dispute,
            )
        )
        if decision.accept:
            return PageDecision(page_num, output, attempts, accepted=True)
        tag = paid_gemini_block_after_reject(
            decision.reason,
            sig,
            audit_min_words=audit_min_words,
            block_paid_on_source_evidence=block_paid_on_source_evidence,
            sparse_word_count_exempt=sparse_word_count_exempt,
        )
        if blocks_paid_escalation(decision.reason):
            witness_disputed = True
            disputed_readings.append((output.engine or "", output.text or ""))
        if tag:
            paid_escalation_blocked = True
            paid_block_tag = tag

    best = _best_effort(attempts, page_num)
    return PageDecision(page_num, best.output, attempts, accepted=False)


class NativeTableVerifierJudge(_UnverifiedTableRejection):
    """Two-tier deterministic pre-check for born-digital table pages.

    Runs BEFORE the inner judge (VLM or heuristic) on pages where the
    born-digital detector found table-like structure (``is_table_page``
    returns True for the given page number).

    Tier 1 — Hard-fail (value_guard): the output table's numeric-token content
    does not match the native page's numeric tokens on a per-row basis (TR-4
    value-guard: row-aware multiset equality + label-binding interleaved detection).
    → Return AcceptDecision(accept=False) immediately; inner judge NOT called.

    Tier 2 — Warn-and-defer: ambiguous lane-count mismatch (paired-year
    columns, spanning headers, stub columns).
    → Record an AuditEvent, then delegate to the inner judge.

    Pages that bypass native geometry verification (non-table-classified pages,
    missing ``get_fitz_page`` callable, non-success or empty outputs, or scanned
    pages with empty ``get_text('words')``) delegate to the inner judge; any
    accepting inner decision still passes through the string-only structural
    shipping gate (``_apply_structural_gate`` with ``words=None`` and
    ``rules=None``) before shipping, preventing structurally defective tables
    from shipping.

    Args:
        inner:         The wrapped judge (VLMPageJudge or HeuristicPageJudge).
        get_fitz_page: Callable[[page_num: int]] -> fitz.Page — opens the PDF
                       page for native geometry access.  None disables the
                       verifier (safe fallback for test environments without a
                       real PDF).
        is_table_page: Callable[[page_num: int]] -> bool — True when the
                       born-digital detector found table structure on the page.
        record_event:  Callable[[AuditEvent]] — appends to state.events.
                       None silently skips audit recording (non-breaking).
        native_evidence_suspect:
                       Callable[[page_num: int]] -> bool — True when the page's
                       native text is a PRIOR OCR reading (#1156). Its numbers
                       are not evidence, so native geometry is skipped exactly
                       as on a non-table page; the string-only structural gate
                       still runs. Without this the witness could pass a
                       reading and the suspect layer then veto it on a numeric
                       multiset mismatch -- the layer under suspicion grading
                       the reading that replaced it.
    """

    def __init__(
        self,
        inner: PageJudge,
        get_fitz_page: Callable[[int], object] | None,
        is_table_page: Callable[[int], bool],
        record_event: Callable[[object], None] | None = None,
        native_evidence_suspect: Callable[[int], bool] | None = None,
        native_layer_found: Callable[[int], bool] | None = None,
    ) -> None:
        self._inner = inner
        self._get_fitz_page = get_fitz_page
        self._is_table_page = is_table_page
        self._record_event = record_event
        self._native_evidence_suspect = native_evidence_suspect
        self._native_layer_found = native_layer_found
        # #1205 round 2 (Argon P1-2), scoped to the CANDIDATE in round 3 (Argon
        # P1-2A). The outer ``SourceEvidenceTableJudge`` records here, just before it
        # delegates, that the PIXEL lane confirmed one reading -- and only when the
        # layer was EXCLUDED from that check, so the confirmation is of the pixels and
        # never of the layer agreeing with itself.
        #
        # Keyed by the candidate OBJECT, not by the page, and consumed once. Round 2
        # keyed it by page number and never cleared it, so a rung-1 confirmation
        # licensed skipping ``verify_native_table`` on an unconfirmed rung 2 -- measured:
        # the layer's own ``350`` rode in on the confirmation the true ``-350`` earned.
        # The object is HELD as the dict's value so its ``id`` cannot be reused by a
        # later candidate while the entry lives (the #1156 furniture-cache lesson), and
        # the promotion path's ``deepcopy`` is a different object, so it inherits
        # nothing.
        self._pixel_confirmed_candidates: dict[int, object] = {}
        # #988 M2: repeated word positions, scanned once per document.
        self._furniture: dict[str, DocumentFurniture] = {}

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        from socr.tables.native_verifier import (
            VerifierState,
            describe_drift,
            verify_native_table,
        )

        page_num = output.page_num

        # Only run the verifier on born-digital table pages with usable geometry.
        # Bypassing native geometry does NOT bypass the string-only structural
        # gate: an accepting inner decision still passes through
        # _apply_structural_gate with words=None and rules=None before returning.
        # #1156: a prior-OCR layer is not numeric evidence. Same branch as a
        # non-table page, so the structural gate below still runs on the text.
        #
        # Round 2 (Astra P1): dropping row-level verification is only safe when
        # something INDEPENDENT checked the table. On a page whose text is hidden
        # UNDER an opaque page-covering raster the outer SourceEvidenceTableJudge
        # reads the pixels and excludes the text layer, so it is. On any other page
        # -- which is what a DETECTION ERROR on a genuine born-digital page looks
        # like -- that judge rebuilds its evidence from the same native text, and its
        # aggregate multiset accepts two swapped values (Alpha=2.1/Beta=3.1) that
        # row-level verification rejects. Suspicion must never make the check weaker,
        # so without an independent witness the native verifier still runs.
        suspect = False
        if self._native_evidence_suspect is not None:
            try:
                suspect = bool(self._native_evidence_suspect(page_num))
            except Exception:  # a trust source that raises is not a licence to trust
                suspect = True
        # #1205 round 2 (Argon P0). Rounds 2/3 narrowed the bypass to
        # ``page_has_opaque_page_covering_raster`` on the ground that suspicion must
        # never make a check weaker: dropping row-level verification is only safe when
        # something INDEPENDENT read the pixels. That reasoning was sound about the
        # REJECTION half of this verifier and blind to the other half. ``EXACT_PASS``
        # below is an ACCEPTING exit that skips ``self._inner.assess`` entirely and
        # stamps confidence 1.0 -- so on a page whose layer is an earlier OCR run, a
        # model reading that reproduces the layer's own error is waved through by that
        # error, with no judge consulted. Measured consequence on the #1205 fixture:
        # the layer reads ``350`` where the page says ``-350``; a model that drops the
        # minus matches the layer exactly and ships at 1.0.
        #
        # So the two halves are split by the two #1156 keys:
        #
        # * a POSITIVE finding (``prior_ocr_layer`` / ``invisible_text_over_raster``)
        #   bypasses native verification altogether -- this layer is established as a
        #   previous reading, and #1202 already gives the page the pixel lane
        #   (``SourceEvidenceTableJudge``'s raster witness), the visual table ladder
        #   and the blind cell guard, so bypassing is not an absence of checking;
        # * a FAILED detection scan ("unknown") keeps row-level verification, because
        #   that page may well be genuinely born-digital and the rejection is the
        #   stronger direction -- but it may never take the ``EXACT_PASS``
        #   short-circuit, since an unknown layer may not pass a reading unjudged.
        #
        # #1202's own bypass is KEPT and this one JOINS it. Round 3 of this ticket
        # replaced it, and #1202's test caught the consequence: a page that is suspect
        # but not established, and that carries an opaque page-covering raster, had its
        # pixels read independently by the outer ``SourceEvidenceTableJudge`` -- so
        # verifying it against its own layer can only veto a reading that already has
        # a better witness. The two bypasses answer different questions and both are
        # sufficient:
        #
        # * ``layer_found`` -- the layer IS an earlier OCR run. The question itself.
        #   True on every render-mode-3 page, where the raster proxy answers False
        #   because there is no single page-covering image.
        # * the opaque raster -- something independent read these pixels. #1202's.
        #
        # ``union_suspect`` is kept for the whole method and never flipped: the union
        # is what decides whether this page's layer may author anything (#1205 round 1,
        # Argon P0 1.3). ``suspect`` below is the narrower "may verification be
        # skipped" question and IS flipped.
        union_suspect = suspect
        layer_found = False
        if self._native_layer_found is not None:
            try:
                layer_found = bool(self._native_layer_found(page_num))
            except Exception:
                # #1205 round 1 (Argon P0 2, r-uben M13): fail CLOSED. ``True`` here
                # would SKIP native verification on the strength of a failure -- the
                # page would be treated as established -- which is the opposite of the
                # rule the raster handler below follows. ``False`` leaves the page
                # unknown: it is verified, and it gets no EXACT_PASS.
                layer_found = False
        if suspect and not layer_found and self._get_fitz_page is not None:
            # Round 2/3 (Astra P1, then Argon -- the same weakening twice more):
            # coverage is not a witness. ``page_has_page_covering_raster`` is satisfied
            # by an image drawn with alpha 0, which leaves the pixels unchanged; and
            # coverage by an OPAQUE image is still satisfied by a born-digital table
            # drawn ON TOP of a background photo. The pixels are an independent reading
            # only of text that lies UNDER them.
            from socr.core.born_digital import page_has_opaque_page_covering_raster

            try:
                layer_found = bool(
                    page_has_opaque_page_covering_raster(self._get_fitz_page(page_num))
                )
            except Exception:
                # Fail closed the way that keeps MORE checking: verify natively.
                layer_found = False
            # #1203 round 2: round 1 reported this skip to the orchestrator, which keyed
            # the withhold on it plus "no witness event". Both halves were wrong. The
            # report was gated on ``_is_table_page``, which asks ``has_numeric_columns``
            # of the UNTRUSTED layer, so a layer with no numeric column silently skipped
            # the rule (Argon P1b); and "a witness ran" is not "a witness checked the
            # cells" (r-uben 1b: a witness that CONTRADICTED the model let the table
            # ship). Round 4 removed the confirmation path altogether: on these pages
            # EVERY model table is withheld by the one final gate in the orchestrator, so
            # nothing here needs to be reported and nothing about it is derived from the
            # layer.
            # (#1205: this branch keeps the answer in ``layer_found`` rather than
            # overwriting ``suspect``, because the union has to stay readable further
            # down -- same probe, same conclusion, different variable.)
        # #1205 round 2 (Argon P1-2): a reading the pixel lane has independently
        # confirmed is not the layer's to convict. Measured before the fix, through
        # ``_build_page_judge`` on a scan-failed page with no covering raster: the
        # outer judge PASSED the pixel-confirmed ``-350`` against its witness, then
        # this verifier rejected it with ``value_guard_multiset_mismatch`` on the
        # strength of the layer's ``350``.
        #
        # Deliberately NOT a blanket bypass on the union, which is what the finding's
        # literal wording would be: on a page with no opaque cover the pixels ARE the
        # layer's own ink, so dropping the row check there lets a row swap through --
        # #1156's transparent-cover and detection-error guards both measure exactly
        # that, and both go red under the blanket version. A confirmation requires a
        # reading of the pixels that EXCLUDED the layer, which those pages do not have.
        pixel_confirmed = self._pixel_confirmed_candidates.pop(id(output), None) is output
        if union_suspect and pixel_confirmed:
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)
        exact_pass_needs_a_judge = suspect and not layer_found
        if suspect and not layer_found:
            # Unknown, and nothing independent read these pixels: keep verifying, which
            # is the direction that cannot ship a wrong number. The EXACT_PASS guard
            # below is what stops the layer PASSING a reading on its own.
            suspect = False
        if suspect or not self._is_table_page(page_num) or self._get_fitz_page is None:
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)

        if output.status != PageStatus.SUCCESS or not output.text.strip():
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)

        try:
            fitz_page = self._get_fitz_page(page_num)
            words = fitz_page.get_text("words") if fitz_page is not None else None
            # GH-212: the header term needs the page's drawn rules. Precompute
            # them here so structure_check stays pure and never sees a page.
            from socr.tables.locate import _horizontal_rules

            rules = _horizontal_rules(fitz_page) if fitz_page is not None else None
            furniture = self._document_furniture(fitz_page)
            # Blank rows/columns carry no content but move the header tiers and
            # every later lane; the shipped table must be the one that is checked.
            dropped = drop_blank_table_lines(output.text)
            if dropped.rows or dropped.columns:
                output.text = dropped.text
                self._emit_event(
                    page_num=page_num,
                    kind=TABLE_BLANK_LINES_DROPPED_KIND,
                    engine=output.engine or "",
                    detail=(
                        f"dropped {dropped.rows} blank row(s) and {dropped.columns} blank "
                        "column(s) from the model's table before it was checked"
                    ),
                    data={"rows_dropped": dropped.rows, "columns_dropped": dropped.columns},
                )
            vr = verify_native_table(fitz_page, output.text)
            # #1205 round 1 (Argon P0 1.3): ``_maybe_repair_collapsed_headers``
            # rewrites ``output.text`` -- the bytes that ship -- from
            # ``fitz_page.get_text("words")``. On a page whose layer may not serve as
            # evidence that is the layer AUTHORING shipped content, which is a stronger
            # act than grading one. Measured on Argon's own fixture: the scan-failed arm
            # replaced the emitted header row with words taken from the layer. The
            # UNION decides, so a failed detection scan is included; the verifier's
            # rejection power above is untouched.
            if not union_suspect:
                vr = self._maybe_repair_collapsed_headers(fitz_page, output, vr)
        except _VERIFIER_FATAL:
            raise
        except Exception as exc:
            # GH-162: supersedes the GH-200 partial hardening. That fix ran the
            # string-only grid-shape term over the inner judge's decision, which
            # caught a ragged candidate but still let a well-formed one through
            # on an accepting inner judge -- the value-guard and
            # header-attribution terms never ran. A raised verifier means no
            # deterministic term ran at all, so there is nothing to accept on.
            # The native layer still exists as a checkable reference here, which
            # is why the floor may later prefer a native reading; that is the
            # assembler's call, not this judge's.
            return self._reject_unverified(output, exc, page_num)

        # #259 round 3: the value guard found a numeric multiset mismatch but a
        # row-count discrepancy made the pairing unreliable, so it is AMBIGUOUS
        # rather than CERTAIN_FAIL. Under the owner's ruling the flagged table
        # is KEPT, which makes surfacing this mandatory rather than optional: a
        # kept table that socr privately believes contains a wrong number is
        # silent content corruption. Emitted before the tri-state dispatch so it
        # fires on every exit -- warn, row-count-warn-only, accept alike -- and
        # exactly once per assess.
        if getattr(vr, "unadjudicated_drift", None):
            self._emit_event(
                page_num=page_num,
                kind="table_value_drift_unadjudicated",
                engine=output.engine or "",
                detail=(
                    "numeric multiset mismatch detected but NOT adjudicated: the "
                    "row-count discrepancy makes per-row pairing unreliable, so it "
                    "is not a certain fail. " + describe_drift(vr.unadjudicated_drift)
                ),
                data={
                    "drifted_rows": vr.unadjudicated_drift,
                    "adjudicated": False,
                    "verifier_state": vr.state,
                },
            )

        # TR-6 tri-state dispatch based on vr.state:
        #   EXACT_PASS   → ship immediately (no inner judge needed)
        #   CERTAIN_FAIL → hard-reject
        #   AMBIGUOUS    → row-count warning and/or Tier-2 lane gap → emit event,
        #                  delegate to inner judge (ships flagged)

        # Soft row-count warning: table ships, but emit audit event before
        # delegating so the audit log + status machinery can demote to WARNING.
        if vr.row_count_warn:
            self._emit_event(
                page_num=page_num,
                kind="value_guard_row_count_warning",
                engine=output.engine or "",
                detail=vr.row_count_warn_reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "verifier_state": vr.state,
                },
            )

        if vr.hard_fail:
            # CERTAIN_FAIL: systematic label-binding or multiset mismatch → hard-reject
            if vr.drifted_rows:
                predicate = vr.drifted_rows[0].get("predicate", "value_guard")
            else:
                predicate = "value_guard"
            self._emit_event(
                page_num=page_num,
                kind="native_table_verifier_hard_fail",
                engine=output.engine or "",
                detail=vr.reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "drifted_rows": vr.drifted_rows,
                    "predicate": predicate,
                    "verifier_state": vr.state,
                },
            )
            return AcceptDecision(
                accept=False,
                reason=f"native_table_verifier: {vr.reason}",
                confidence=0.0,
            )

        if vr.warn:
            # AMBIGUOUS (Tier-2 lane-count gap): emit event, defer to inner judge
            self._emit_event(
                page_num=page_num,
                kind="native_table_verifier_warn",
                engine=output.engine or "",
                detail=vr.reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "drifted_rows": vr.drifted_rows,
                    "verifier_state": vr.state,
                },
            )
            # Defer to the inner judge — do NOT escalate here
            decision = self._inner.assess(output, provider)
            # #259 round 2: record the DISPOSITION, not just the bool.
            # ``ProviderAttempt.accepted`` is all that survives into
            # ``PageOutput`` (orchestrator: ``att.output.audit_passed =
            # att.accepted``), so downstream a CERTAIN_FAIL rejection above and
            # this ambiguous deferral look identical -- and keeping a candidate
            # the value guard positively proved wrong would corrupt the page.
            # This is the one path on which socr can say the refusal was soft:
            # the verifier reached AMBIGUOUS ("paired/spanning headers possible
            # — deferring to VLM") and the inner judge, not a deterministic
            # gate, is what refused. Marked BEFORE the structural gate runs, so
            # a gate rejection below can never be mistaken for this one.
            if not decision.accept:
                output.rejection_class = REJECTION_AMBIGUOUS_DEFERRED
            return self._apply_structural_gate(
                decision, output, page_num, words, rules, furniture=furniture
            )

        if vr.state == VerifierState.EXACT_PASS and exact_pass_needs_a_judge:
            # #1205 round 2: the layer is "unknown" (a FAILED detection scan). Its
            # agreement with the model is not a pass -- it may be the same OCR error
            # twice -- so the one accepting exit that consults no judge is closed and
            # the inner judge decides. The verifier's REJECTION power is untouched:
            # a hard fail above still refuses, which is the direction that cannot
            # ship a wrong number.
            self._emit_event(
                page_num=page_num,
                kind="table_value_drift_unadjudicated",
                engine=output.engine or "",
                detail=(
                    "deterministic EXACT_PASS withheld: this page's text layer could "
                    "not be established as the document's own characters, so its "
                    "agreement with the reading is not a pass; deferring to the judge"
                ),
                data={"verifier_state": vr.state, "adjudicated": False},
            )
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(
                decision, output, page_num, words, rules, furniture=furniture
            )

        if vr.state == VerifierState.EXACT_PASS:
            # EXACT_PASS: ship immediately — no model needed
            self._emit_event(
                page_num=page_num,
                kind=NATIVE_TABLE_EXACT_PASS_KIND,
                engine=output.engine or "",
                detail="deterministic EXACT_PASS: row counts match + multiset clean",
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "verifier_state": vr.state,
                },
            )
            decision = AcceptDecision(
                accept=True,
                # #1181 round 2: the SHARED constant, not a third spelling of this
                # string. ``core/verdict._exact_pass_unjudged_clause`` requires exact
                # equality with it -- it is how the clause knows no judge was consulted --
                # and while this was a literal here the reviewer changed it, ran the FULL
                # suite, and got 7,894 passed: the clause switched off in production with
                # CI green, and only the meter on the next corpus run would have noticed.
                reason=EXACT_PASS_ACCEPT_REASON,
                confidence=1.0,
            )
            # #245: this is the one accepting exit where no model has seen the
            # page. The gate is told so; a header-attribution abstain on this
            # path delegates to the inner judge instead of shipping at 1.0.
            return self._apply_structural_gate(
                decision,
                output,
                page_num,
                words,
                rules,
                provider=provider,
                inner_consulted=False,
                furniture=furniture,
            )

        # No issue detected → delegate to inner judge
        decision = self._inner.assess(output, provider)
        # #262: record the DISPOSITION here too, exactly as the warn branch
        # above does. The verifier found nothing to refute -- no multiset
        # mismatch, no lane-count gap -- so if this reading was refused, the
        # inner judge alone refused it. That is a soft refusal by the same
        # definition #259 used, and without recording it the D3 floor cannot
        # tell it from a CERTAIN_FAIL and must assume the worst. Set BEFORE
        # ``_apply_structural_gate`` so a deterministic gate rejection below is
        # never mislabelled as a judge-only one (the gate returns a rejecting
        # decision unchanged and leaves ``rejection_class`` alone).
        if not decision.accept:
            output.rejection_class = REJECTION_JUDGE_ONLY
        return self._apply_structural_gate(
            decision, output, page_num, words, rules, furniture=furniture
        )

    def _apply_structural_gate(
        self,
        decision: AcceptDecision,
        output: PageOutput,
        page_num: int,
        words: list | None,
        rules: list[tuple[float, float, float]] | None = None,
        *,
        provider: ProviderProfile | None = None,
        inner_consulted: bool = True,
        furniture: DocumentFurniture | None = None,
    ) -> AcceptDecision:
        """GH-200: the winner-side structural/header check on whatever is ABOUT TO SHIP.

        Runs on every ACCEPTING path out of ``assess`` -- the early-delegation
        geometry-bypass paths (non-table page, missing ``get_fitz_page``,
        non-success/empty output, with ``words=None`` and ``rules=None``), the
        delegated-warn path, the deterministic EXACT_PASS accept, and the
        delegated-no-issue path. (Verifier exceptions are rejected fail-closed
        directly by GH-162 and do not reach the gate.) TR-3 (the multiset check
        above) proves the numbers are right; it is blind by construction to
        header loss, detached labels, and star-only row deletion (2026-08-15
        hand judgement, 4/4 damaged pages). A rejecting inner decision is
        returned unchanged -- there is nothing to gate on a page that is not
        shipping anyway.

        #245: ``inner_consulted`` says whether a model has already seen this
        page on the way here. On the EXACT_PASS path it has not. When the
        header-attribution term then ABSTAINS (borderless table, no drawn
        rule, non-unique anchor), the page is not verified -- it is
        unverifiable -- and an abstain must not ship at confidence 1.0. It is
        treated as AMBIGUOUS: the inner judge is consulted and its decision
        stands. A grounded verdict (HARD/SOFT/OK) keeps the short-circuit.

        #988 M2: pipe runs that transcribe page furniture (a site menu printed
        on every page) are left out of what is checked. When the page is
        accepted, those carrying no number are also left out of the text that
        ships, recorded as ``table_furniture_removed``; removing them is what
        lets the manifest backstop, which has no document, judge the accepted
        text the same way. A run with a number stays in the text.
        """
        if not decision.accept:
            return decision

        from socr.tables.furniture import (
            TABLE_FURNITURE_REMOVED_KIND,
            DocumentFurniture,
            strip_furniture_runs,
        )
        from socr.tables.header_attribution import HeaderVerdict
        from socr.tables.structure_check import table_header_verdicts, table_output_defect

        # #988 M2: page furniture the model wrote as a table is not judged.
        if furniture is None:
            furniture = DocumentFurniture()
        page_furniture = furniture.page_words(words)
        gated, _ = strip_furniture_runs(output.text, page_furniture)
        defect = table_output_defect(gated, words, rules, furniture.is_menu_band)
        if not defect and words:
            verdicts = table_header_verdicts(gated, words)
            if HeaderVerdict.UNVERIFIABLE in verdicts:
                delegated = not inner_consulted and provider is not None
                # Abstain, surfaced so its firing rate is measurable rather
                # than silently swallowed (#206/#207 notation-gap risk).
                self._emit_event(
                    page_num=page_num,
                    kind="table_header_unverifiable",
                    engine=output.engine or "",
                    detail=(
                        "header-attribution geometry chain abstained"
                        + ("; delegated to inner judge (#245)" if delegated else "")
                    ),
                    data={"verdicts": [v.value for v in verdicts], "delegated": delegated},
                )
                if delegated:
                    decision = self._inner.assess(output, provider)
                    if not decision.accept:
                        # Same disposition as the warn tier: the verifier
                        # could not refute the reading, the judge refused it.
                        output.rejection_class = REJECTION_AMBIGUOUS_DEFERRED
                        return decision

        if not defect:
            shipped, removed = strip_furniture_runs(output.text, page_furniture, keep_numbered=True)
            if removed:
                output.text = shipped
                self._emit_event(
                    page_num=page_num,
                    kind=TABLE_FURNITURE_REMOVED_KIND,
                    engine=output.engine or "",
                    detail=f"left out {len(removed)} page-furniture run(s) written as a table",
                    data={"runs": removed},
                )
            return decision

        self._emit_event(
            page_num=page_num,
            kind="table_structure_failed",
            engine=output.engine or "",
            detail=defect,
            data={"defect": defect},
        )
        return AcceptDecision(
            accept=False,
            reason=f"table_structure_failed: {defect}",
            confidence=0.0,
        )

    def _document_furniture(self, fitz_page) -> DocumentFurniture:
        """#988 M2: the page's document furniture, scanned once per document.

        ``get_fitz_page`` reopens the PDF on every call, so the scan is cached
        here by file name. A scan that raises leaves the gate as it was before
        (nothing removed, every header band owed), which is the stricter side.
        """
        from socr.tables.furniture import DocumentFurniture, document_furniture

        if fitz_page is None:
            return DocumentFurniture()
        doc = fitz_page.parent
        key = str(getattr(doc, "name", "") or "")
        if key not in self._furniture:
            try:
                self._furniture[key] = document_furniture(doc)
            except _VERIFIER_FATAL:
                raise
            except Exception as exc:
                logger.debug("page furniture scan failed: %s", exc)
                self._furniture[key] = DocumentFurniture()
        return self._furniture[key]

    def _maybe_repair_collapsed_headers(self, fitz_page, output: PageOutput, vr):
        """Repair too-narrow or collapsed multi-band headers when detected."""
        from socr.tables.header_repair import repair_table_headers_on_page
        from socr.tables.native_verifier import verify_native_table
        from socr.tables.reconcile import find_table_blocks

        blocks = find_table_blocks(output.text)
        if not blocks:
            return vr

        repaired_text, repair_count = repair_table_headers_on_page(fitz_page, output.text)
        if repair_count == 0:
            return vr

        # #688: the repair produced a NEW candidate, so it crosses the same
        # boundary before anything measures it -- the verifier included.
        output.text = repaired_text
        canonicalize_candidate(output)
        repaired_text = output.text
        new_vr = verify_native_table(fitz_page, repaired_text)
        self._emit_event(
            page_num=output.page_num,
            kind="table_header_repair",
            engine=output.engine or "",
            detail=(
                f"repaired {repair_count} too-narrow or collapsed table header(s) "
                f"(cols {vr.output_col_count}→{new_vr.output_col_count})"
            ),
            data={
                "repair_count": repair_count,
                "native_lane_count_before": vr.native_lane_count,
                "output_col_count_before": vr.output_col_count,
                "output_col_count_after": new_vr.output_col_count,
                "verifier_state_after": new_vr.state,
            },
        )
        return new_vr

    def _emit_event(self, page_num: int, kind: str, engine: str, detail: str, data: dict) -> None:
        if self._record_event is None:
            return
        try:
            from socr.core.audit_log import AuditEvent

            self._record_event(
                AuditEvent(page_num=page_num, kind=kind, engine=engine, detail=detail, data=data)
            )
        except Exception as exc:
            logger.debug("NativeTableVerifierJudge: failed to record audit event: %s", exc)
