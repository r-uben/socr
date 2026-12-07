"""Scanned-table floor and promotion helpers for the agentic router.

Split out of ``socr.pipeline.agentic`` (W2-07), bodies unchanged. What happens to a page
whose table a rung left disputed or unverifiable once the ladder has run: whether a later
accepted reading may lift the floor (#1124, #1359), and whether a marked candidate may be
promoted through the inner judge chain (#1048, #1125, #1205).

``socr.pipeline.agentic`` re-exports every name here; import them from there.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import replace

from socr.core.providers import ProviderProfile
from socr.core.result import JUDGE_OUTCOME_COMPLETED, FailureMode, PageOutput, PageStatus
from socr.judge.judge import is_page_judge_timeout
from socr.pipeline.agentic import AcceptDecision, PageDecision, PageJudge, ProviderAttempt


def _evidence_readable_table_count(text: str) -> int | None:
    """How many tables ``verify_scanned_table`` / ``collect_table_tokens`` will read.

    ``None`` when an HTML table remains unparsed: the check cannot count, and
    the caller treats that as doubt (promote).
    """
    from socr.tables.source_evidence import evidence_readable_table_count, html_table_for_check

    check_text, html_unparsed = html_table_for_check(text or "")
    if html_unparsed:
        return None
    # #1124-r2: evidence-readable tables, not find_table_blocks
    return evidence_readable_table_count(check_text)


def _collect_evidence_table_tokens(text: str):
    """``collect_table_tokens`` on the same converted text the table count uses."""
    from socr.tables.source_evidence import collect_table_tokens, html_table_for_check

    check_text, html_unparsed = html_table_for_check(text or "")
    if html_unparsed:
        return None
    return collect_table_tokens(check_text, headers_real=_html_tables_have_headers(text or ""))


_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b.*?(?:</table>|\Z)", re.IGNORECASE | re.DOTALL)


def _html_tables_have_headers(text: str) -> bool:
    """#1355: True when every HTML table in *text* has a ``<th>`` cell (vacuously with none).

    ``convert_html_tables`` writes a separator row after row 0 of every table, ``<th>`` or not,
    so the converted markdown cannot say whether row 0 is a header. The raw text can.
    """
    return all(
        re.search(r"<th\b", block, re.IGNORECASE) for block in _HTML_TABLE_BLOCK_RE.findall(text)
    )


def accepted_winner_has_passed_table(output: PageOutput) -> bool:
    """True when an accepted winner carries a table the source-evidence check passed.

    #1124: a later rung that drops the table (or keeps one the check did not
    read) must not lift the scanned-table floor. Prose-only text, HTML the
    checker could not parse, maths pipes #1098 excludes, and a candidate still
    carrying ``table_disputed`` / ``table_unverifiable`` are not a passed table.
    """
    n = _evidence_readable_table_count(output.text)
    if not n:
        return False
    if output.table_disputed or output.table_unverifiable:
        return False
    return True


def _witness_supported_numeric_tokens(marked: PageOutput) -> dict[str, int]:
    """Numeric tokens the witness checked and did not dispute in this attempt.

    Containment applies only where the witness actually read the page. An
    unverifiable table (no witness reading) and a disputed table with only the
    legacy reason string (no ``table_disputed_values``) carry no supported
    tokens — only the table-count rule in ``winner_accounts_for_marked_tables``.
    """
    if marked.table_unverifiable:
        return {}
    if marked.table_disputed and not marked.table_disputed_values:
        return {}
    table = _collect_evidence_table_tokens(marked.text or "")
    if table is None:
        return {}
    disputed = set(marked.table_disputed_values or ())
    return {tok: count for tok, count in table.numeric.items() if tok not in disputed}


def winner_accounts_for_marked_tables(winner: PageOutput, marked: PageOutput) -> bool:
    """True when the winner keeps every evidence-readable table the marked attempt had.

    Rule: promote when the winner has fewer evidence-readable tables than the
    marked attempt, or either side cannot be counted (unparsed HTML). No
    overlap threshold — a dropped table is a smaller count. A later rung that
    re-emits the same number of tables (HTML retry of one verified grid) may
    lift the floor; a rung that drops one of two may not. When in doubt,
    promote: a marked table is the safe outcome.

    #1126-r6: table count alone is not enough — the winner must still carry
    every numeric token the witness supported in the marked attempt (set
    containment on ``collect_table_tokens`` multisets, skipping disputed values).
    """
    # #1124-r2: winner must keep every marked-attempt table
    w_n = _evidence_readable_table_count(winner.text)
    m_n = _evidence_readable_table_count(marked.text)
    if w_n is None or m_n is None:
        return False
    if w_n < m_n:
        return False
    supported = _witness_supported_numeric_tokens(marked)
    if not supported:
        return True
    winner_table = _collect_evidence_table_tokens(winner.text or "")
    if winner_table is None:
        return False
    credit = _header_label_credit(winner_table, _collect_evidence_table_tokens(marked.text or ""))
    for tok, need in supported.items():
        if winner_table.numeric.get(tok, 0) + credit.get(tok, 0) < need:
            return False
    return True


def _header_label_credit(winner_table, marked_table) -> Counter:
    """#1355: bare header numbers of the marked tables that the winner's header carries in a label.

    A paid reading writes ``2001 (Percent change<sup>1</sup>)`` where the free reading wrote
    ``2001``; the tokeniser reads the former as a label cell, so the year looked dropped. The
    credit for a token is, per table, the smaller of (a) how often the MARKED table's own header
    row holds it as a bare number and (b) how often the same-index WINNER table's header row
    holds it inside a label. Only where both tables have a real header row (a markdown separator
    row, ``<th>`` for HTML) and both sides have the same number of tables so the index pairs
    them. A data-row number never earns credit, nor does a number from another table.
    """
    credit: Counter = Counter()
    if marked_table is None or len(marked_table.headers) != len(winner_table.headers):
        return credit
    for m_hdr, w_hdr in zip(marked_table.headers, winner_table.headers, strict=True):
        if not (m_hdr.real and w_hdr.real):
            continue
        for tok, n in m_hdr.bare.items():
            credit[tok] += min(n, w_hdr.label.get(tok, 0))
    return credit


def _disputed_table_obligations(marked: PageOutput) -> tuple[frozenset[str], frozenset[str]] | None:
    """#1359: what a paid reading must still contain for a disputed table to be omitted.

    ``(numeric tokens, content labels)``. Every numeric token of the table counts, the ones the
    witness disputed included: on a chart page those are axis ticks the pixel reader missed, and
    a paid reading that is faithful to the page lists them. Content labels the witness disputed
    carry no obligation (the layout-grid placeholders of a chart-title table). A table with no
    numeric token carries no obligation at all and returns ``None`` (review round). ``None`` when the
    witness record is missing: a table nothing read (``table_unverifiable``), a dispute without
    its token list, or a table the tokeniser cannot read. Without that record there is nothing to
    measure a loss against.
    """
    if marked.table_unverifiable or not marked.table_disputed:
        return None
    if not marked.table_disputed_values:
        return None
    table = _collect_evidence_table_tokens(marked.text or "")
    if table is None:
        return None
    if not table.numeric:
        # A label-only table: the witness reads labels poorly (a two-row june/july table is
        # disputed in full on a real page), so the label obligation can be empty or satisfied by
        # page prose. Nothing numeric to measure a loss against: today's promotion decides.
        return None
    disputed = set(marked.table_disputed_values)
    return frozenset(table.numeric), frozenset(c for c in table.content if c not in disputed)


def paid_reading_keeps_disputed_table_tokens(paid: PageOutput, marked: PageOutput) -> bool:
    """#1359: True when a table-free paid reading dropped nothing from *marked*'s table.

    Set containment, not multiset: a chart's axis ticks are listed once, a table repeats them per
    row, so counts differ on the very pages this serves, while a dropped genuine table fails the
    set test just as well (measured, see ``docs/log/2026-11-16_1359-table-free-paid-reading.md``).
    """
    from socr.tables.source_evidence import plain_text_tokens

    need = _disputed_table_obligations(marked)
    if need is None:
        return False
    numeric, content = need
    have_numeric, have_content = plain_text_tokens(paid.text or "")
    return numeric <= set(have_numeric) and content <= set(have_content)


def _table_free_paid_lift(decision: PageDecision, marked: list[ProviderAttempt]) -> dict | None:
    """#1359: the audit evidence when *decision*'s accepted paid reading may lift the floor.

    Only a PAID reading taken after a witness dispute, that the page judge accepted, that holds
    no table at all, and that keeps every obligation of every earlier marked table. ``None``
    otherwise, and the #1124 floor stands.
    """
    winner = decision.final_output
    if not (decision.accepted and winner.paid_after_witness_dispute):
        return None
    if _evidence_readable_table_count(winner.text) != 0:
        return None
    evidence: list[dict] = []
    for att in marked:
        if not paid_reading_keeps_disputed_table_tokens(winner, att.output):
            return None
        numeric, content = _disputed_table_obligations(att.output) or (frozenset(), frozenset())
        evidence.append(
            {
                "engine": att.engine.value,
                "numeric_tokens": len(numeric),
                "numeric_cells": sum(
                    (_collect_evidence_table_tokens(att.output.text or "").numeric or {}).values()
                ),
                "content_labels": len(content),
                "disputed_values": len(att.output.table_disputed_values),
            }
        )
    return {"earlier_tables": evidence}


class _PromotionLayerAbstainJudge:
    """#1205 round 3 (Argon P1-2B), CORRECTED in round 4 (Argon P0): in the PROMOTION
    the layer's verdict is SKIPPED -- the normal judge and the structural gate still
    decide.

    ``promote_unchecked_table_attempt`` peels ``SourceEvidenceTableJudge`` and calls the
    rest of the chain directly, so a candidate the pixel lane could not check -- no
    witness installed, or an empty reading -- reaches ``NativeTableVerifierJudge``
    unwitnessed. There the layer chose which reading was promoted: measured on a
    scan-failed page with an empty witness, the true ``-350`` was refused and the layer's
    own ``350`` was promoted.

    So on a page whose layer may not serve as evidence, and for a candidate no reading of
    the pixels confirmed, this wrapper answers for the chain instead of letting it run:
    the layer neither promotes nor refuses, the table stays UNVERIFIED, and the promotion
    -- which requires an acceptance -- does not happen. The page keeps its floor.

    Round 3 implemented that as ``accept=False``, and that LOST CONTENT -- Argon's round-4
    P0, reproduced in ``scratch/1205r4/repro_p0.py``. A promotion that refuses is not a
    promotion: ``settle_scanned_table_decision`` then falls to
    ``_apply_scanned_table_floor``, which demotes ``best_output`` so the GH-90 branch
    rewrites the page, and the model's table is replaced by the D3 fail-closed marker
    ``[page n failed: unverifiable table -- see image]``. (Argon's review quotes that
    marker as ``[TABLE ON PAGE 1 NOT EXTRACTED ...]``, a string that appears nowhere in
    socr; the mechanism it describes is real, the quoted bytes are not.) Measured on
    Argon's own fixture
    (``flags={"positive": True}``): the ``-350`` attempt promoted on ``4d14411b`` and
    returned ``None`` on ``4865ee7c``. Refusing without retaining is exactly what the
    owner's ruling forbade; round 3 broke the ruling it was implementing.

    So the layer abstains and NOTHING ELSE CHANGES: this runs the same two steps the
    native verifier's own bypass runs -- ``self._inner.assess`` and the string-only
    ``_apply_structural_gate`` (``words=None``, ``rules=None``) -- and only
    ``verify_native_table`` is skipped. A table the normal judge accepts is promoted and
    ships with its mark; the layer can neither promote a reading nor refuse one.

    **Why not Argon's literal fix (delete this and widen the live bypass to the union).**
    Measured, ``scratch/1205r4/probe_blanket_bypass.py``: it turns SIX tests red,
    #1156's ``test_a_transparent_cover_is_not_an_independent_witness`` and
    ``test_a_detection_error_does_not_turn_a_swap_into_an_acceptance`` among them. On a
    page with no opaque cover the pixels ARE the layer's own ink, so dropping row-level
    verification there lets a row swap through. The LIVE chain keeps what round 2
    settled; only the promotion, which has already exhausted every reader, abstains.

    Confined to the promotion chain ON PURPOSE (owner ruling 2026-10-19): refusing every
    unconfirmed table on a suspect page is #1208's rule and has to ship with retention for
    born-digital flagged pages.
    """

    def __init__(self, native: object) -> None:
        # One object under two names: ``_inner`` keeps the chain shape every inspector
        # walks (``wrapper._inner`` is the native judge, exactly as before this wrapper
        # existed), ``_native`` is what the skip reaches past. The insertion site only
        # builds this when the peeled core IS the native judge, so they cannot diverge.
        self._inner = native
        self._native = native

    def _layer_may_not_decide(self, output: PageOutput) -> bool:
        native = self._native
        if native is None:
            return False
        suspect_fn = getattr(native, "_native_evidence_suspect", None)
        if suspect_fn is None:
            return False
        try:
            suspect = bool(suspect_fn(output.page_num))
        except Exception:
            # A trust source that raises is not a licence to trust. Since round 4 this
            # direction costs nothing: skipping the layer's verdict neither ships an
            # unverified number as verified (the mark stays) nor loses the table, so the
            # conservative answer is also the one that RETAINS content.
            suspect = True
        # No exemption for a pixel-confirmed candidate, deliberately -- though the
        # obvious one ("a candidate the pixel lane confirmed is not in this class, the
        # native judge's own bypass handles it") was written here first.
        #
        # It cannot fire, and an untestable guard guards nothing. The only writer of
        # that record is ``SourceEvidenceTableJudge``, which this chain PEELS OFF, and
        # the candidate arriving here is ``promote_unchecked_table_attempt``'s
        # ``deepcopy`` -- a fresh object whose ``id`` is in no record, with the
        # original's entry already consumed by the live assess. Measured rather than
        # argued (``scratch/1205r3/probe_dead_branch.py``): across both readings of the
        # round-3 promotion fixture the record was empty at every call and the exemption
        # fired zero times, and mutating the branch to ``return True`` killed no test
        # (mutant r3m6).
        #
        # ``output`` is kept in the signature because ``assess`` passes the candidate and
        # a later rule may need it; nothing about the page is read from it today.
        return suspect

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        if not self._layer_may_not_decide(output):
            return self._inner.assess(output, provider)
        # The native verifier's OWN bypass, reached from outside it: its inner chain
        # decides and the string-only structural gate still runs. Nothing between the
        # top of ``NativeTableVerifierJudge.assess`` and that bypass does anything else
        # (it computes the suspicion this wrapper has already computed, and pops a
        # confirmation record that cannot hold a promotion probe -- the probe is a
        # ``deepcopy``), so skipping the judge skips the layer and only the layer.
        native = self._native
        decision = native._inner.assess(output, provider)
        return native._apply_structural_gate(decision, output, output.page_num, None, None)


def _promotion_inner_judge(judge: PageJudge | None) -> PageJudge | None:
    """The chain inside ``SourceEvidenceTableJudge``, deadline kept.

    Peels only ``SourceEvidenceTableJudge`` (re-entering it would reject the
    same table again). Production (#1128/#1135) is
    ``SE(Native(_TimeoutJudge(leaf)))``: peeling SE leaves Native around the
    leaf deadline. An older ``_TimeoutJudge(SE(...))`` wrap is still
    collected and rebuilt around the peeled inner so promotion keeps the
    deadline and the timeout callback. Native + circuit-breaker stay.
    """
    if judge is None:
        return None
    timeouts: list[object] = []
    core: object = judge
    while core is not None:
        name = core.__class__.__name__
        if name == "_TimeoutJudge":
            timeouts.append(core)
            core = getattr(core, "_inner", None)
            continue
        if name == "SourceEvidenceTableJudge":
            # #1125-r2: peel SourceEvidenceTableJudge only — keep the deadline
            core = getattr(core, "_inner", None)
            continue
        break
    # #1205 round 3 (Argon P1-2B): the promotion's own abstention, wrapped around the
    # peeled core and INSIDE any deadline. #1125 r2 requires ``_TimeoutJudge`` to stay
    # outermost so the promotion keeps the deadline and its timeout callback -- a test
    # pins that class name -- and inside is the right place on its own terms: a
    # deliberate abstention should be subject to the same deadline as the work it
    # replaces, not placed where it could answer after the clock was meant to fire.
    #
    # ``native`` is the peeled chain's own native judge, so the wrapper reads the same
    # suspicion source and the same confirmation record the live run does. ``None`` when
    # the chain has no such judge, where the wrapper is inert.
    native = None
    probe = core
    while probe is not None:
        if probe.__class__.__name__ == "NativeTableVerifierJudge":
            native = probe
            break
        probe = getattr(probe, "_inner", None)
    # Only inserted where it can DO something: with no native judge in the chain the
    # wrapper has no suspicion source, so adding it would be an inert layer -- and one
    # that changes the chain's shape for every caller that inspects it (#1125's own
    # deadline test reads ``peeled._inner``).
    #
    # ``core is native`` as well, because the skip works by calling PAST the native
    # judge: that is sound only where this wrapper sits directly on it. Production is
    # ``SE(Native(_TimeoutJudge(leaf)))`` and the older shape is ``_TimeoutJudge(SE(...))``,
    # so after peeling core IS native in both. A chain that nested it deeper gets main's
    # behaviour instead of a wrapper reaching through judges it cannot see.
    wrapped = _PromotionLayerAbstainJudge(native) if native is not None and core is native else core
    for tw in reversed(timeouts):
        wrapped = tw.__class__(
            wrapped,
            tw._timeout_sec,
            owner=getattr(tw, "_owner", None),
            on_timeout=getattr(tw, "_on_timeout", None),
        )
    return wrapped


def settle_scanned_table_decision(
    decision: PageDecision, inner: PageJudge | None = None
) -> ProviderAttempt | None:
    """#1124 / #1125: promote a marked table the inner chain accepts, else floor.

    Chosen over "just keep the floor on a prose winner": the owner ruling is
    that a disputed / uncheckable table ships with a visible mark and the page
    image. A later rung that drops the table and ships SUCCESS is the worst
    outcome. Promotion walks marked candidates last-to-first and ships only
    one the inner chain accepts; none accepts → the old fail-closed floor.
    """
    marked = [
        att
        for att in decision.attempts
        if (att.output.table_disputed or att.output.table_unverifiable)
        and (att.output.text or "").strip()
        and not att.paid_after_witness_dispute
    ]
    if not marked:
        return None
    # #1359: the one exception to the rule below. A paid reading taken after the witness disputed
    # the table, that the judge accepts and that holds no table, lifts the floor only when it
    # dropped nothing from the disputed table that the page evidence can speak to.
    lift = _table_free_paid_lift(decision, marked)
    if lift is not None:
        decision.final_output.paid_reading_omits_disputed_table = True
        decision.floor_lift = lift
        return None
    # #1124: a later accept without a passed table does not lift the floor
    if decision.accepted and accepted_winner_has_passed_table(decision.final_output):
        if all(
            winner_accounts_for_marked_tables(decision.final_output, att.output) for att in marked
        ):
            return None
    if decision.accepted:
        decision.accepted = False
        for att in decision.attempts:
            if att.output is decision.final_output:
                att.accepted = False
                break
    return promote_unchecked_table_attempt(decision, inner=inner)


def _note_promotion_failure(att: ProviderAttempt, extra: str) -> None:
    """Keep the original rejection reason; append why promotion failed."""
    # #1125-r3: record why promotion failed — skip this append and
    # the refuse-journal test fails. Never touch ``judge_outcome``: the SE
    # stamp must survive promotion failures (#1126-r6).
    att.reason = f"{att.reason}; {extra}" if att.reason else extra


def promote_unchecked_table_attempt(
    decision: PageDecision, inner: PageJudge | None = None
) -> ProviderAttempt | None:
    """#1048 / #1125: at an exhausted (or un-floored) ladder, ship a marked table.

    ``SourceEvidenceTableJudge`` rejects a table it could not check, or one the
    second reading disputes, at its rung exactly as before, so the router
    escalates and a later rung that verifies wins unmarked.

    Candidates are walked LAST to FIRST (most-escalated first). #1125: a
    candidate is promoted only when the inner judge chain accepts it. None
    accepts → ``None`` and the floor applies. The original rejection reason is
    kept (the promotion note is a prefix). ``judge_outcome`` is
    ``page_judge_completed`` only when that inner call ran.
    """
    if decision.accepted:
        return None
    if inner is None:
        # #1125-r5: promotion requires an inner chain; peeling to nothing is fail-closed.
        for att in reversed(decision.attempts):
            out = att.output
            if att.paid_after_witness_dispute:
                continue
            if not ((out.table_disputed or out.table_unverifiable) and (out.text or "").strip()):
                continue
            _note_promotion_failure(att, "promotion refused: no inner judge chain")
        return None
    for att in reversed(decision.attempts):
        out = att.output
        # #1346: a paid reading run after a witness dispute is never promoted.
        if att.paid_after_witness_dispute:
            continue
        if not ((out.table_disputed or out.table_unverifiable) and (out.text or "").strip()):
            continue
        from types import SimpleNamespace

        provider = SimpleNamespace(
            id=att.provider_id,
            engine=att.engine,
            model=att.model,
            backend=att.backend,
        )
        # Deep-copy probe: the inner chain may rewrite ``text`` (native header
        # repair) or set fields the shallow copy would drop. ``table_disputed``
        # / ``table_disputed_values`` stay on the probe as the pre-repair SE
        # witness record; marks still name those bytes.
        probe = copy.deepcopy(out)
        probe.status = PageStatus.SUCCESS
        probe.failure_mode = FailureMode.NONE
        probe.error = ""
        try:
            # #1125: inner-chain accept is required to promote — skip this
            # call and the refuse-everything test fails
            verdict = inner.assess(probe, provider)
        except Exception as exc:  # noqa: BLE001 - a raised inner is a refuse
            why = (
                f"promotion timeout: {exc}"
                if is_page_judge_timeout(exc)
                else f"promotion judge raised: {exc}"
            )
            _note_promotion_failure(att, why)
            continue
        if not verdict.accept:
            why = f"promotion refused: {verdict.reason}" if verdict.reason else "promotion refused"
            _note_promotion_failure(att, why)
            continue
        original_reason = att.reason or ""
        kind = "disputed" if probe.table_disputed else "unverified"
        out = replace(
            probe,
            status=PageStatus.SUCCESS,
            failure_mode=FailureMode.NONE,
            error="",
            judge_outcome=JUDGE_OUTCOME_COMPLETED,
            judge_accepted=True,
        )
        att.output = out
        att.accepted = True
        note = f"ladder exhausted; table shipped marked {kind} (#1048)"
        att.reason = f"{note}; {original_reason}" if original_reason else note
        decision.final_output = att.output
        decision.accepted = True
        return att
    return None
