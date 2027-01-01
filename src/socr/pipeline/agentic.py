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
from typing import Protocol

from socr.core.config import EngineType
from socr.core.daemon_call import submit_daemon
from socr.core.providers import ProviderProfile
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_EXCEPTION,
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_TIMEOUT,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.judge.judge import JudgeVerdict, is_page_judge_timeout
from socr.tables.label_canonical import canonicalize_candidate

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
    NativeTableVerifierJudge,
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
        # ERROR with no text; it costs nothing and spends none of the budget. When a
        # real call reports positive token-metered spend on ``output.cost_usd`` (e.g.
        # direct Gemini HTTPS ``usageMetadata``), record that exact spend; otherwise use
        # the profile's measured per-page rate.
        import math

        metered = getattr(output, "cost_usd", 0.0)
        if _provider_call_never_ran(output):
            charge = 0.0
        elif (
            isinstance(metered, (int, float))
            and not isinstance(metered, bool)
            and math.isfinite(metered)
            and metered > 0.0
        ):
            charge = float(metered)
        else:
            charge = prof.cost_per_page_usd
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
