"""Select table recovery candidates and rebuild verified page sidecars."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.finalization import QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL
from socr.core.layer_checks import FAILED_MARKER_REASON
from socr.core.marks import SCOPE_PAGE, Check, CheckResult, region_scope
from socr.core.page_files import page_blob_key as _page_blob_key
from socr.core.page_files import socr_source_digest as _socr_source_digest
from socr.core.page_files import socr_version as _socr_version
from socr.core.page_predicates import is_page_failed_marker
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.table_counts import count_page_tables, withheld_table_events
from socr.core.tables_trust import NON_RESOLVABLE_DISTRUST_KINDS, TABLE_TWO_READER_VERIFIED_KIND
from socr.refinalize.assets import _normalize_body_image_links, _preserve_figure_links
from socr.refinalize.table_preservation import _TABLE_VERIFIED_CHECKS
from socr.refinalize.table_readers import VerifiedTableMatch
from socr.tables.second_reader import Agreement

#: Failure modes that strictly represent table withholding / table verification failure.
#: Any other failure mode on a page (e.g. ``hallucination``, ``low_word_count``,
#: ``native_garbled_math``, ``figure_words_unread``, etc.) is carried forward untouched.
_TABLE_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.NONE,
        FailureMode.WITNESS_DISAGREES,
        FailureMode.TABLE_UNVERIFIED_WITNESS,
        FailureMode.NATIVE_TABLE_STRUCTURE_FAILED,
        FailureMode.TABLE_EMISSION_INVALID,
        FailureMode.MODEL_OUTPUT_FLAGGED,
        FailureMode.TABLE_NOT_RECONSTRUCTED,
        FailureMode.STRUCTURE_CLASS_NO_MODEL_ATTEMPT,
        FailureMode.STRUCTURE_CLASS_LADDER_EXHAUSTED,
        FailureMode.MODEL_TABLE_OVER_FAILED_FLOOR,
        FailureMode.TABLE_REJECTED,
        FailureMode.TABLE_UNVERIFIED,
        FailureMode.TABLE_WITHHELD,
        FailureMode.HEADER_BINDING_UNVERIFIED,
    }
)


def selects(sidecar: dict, trust_reasons: list[str]) -> tuple[str, int] | None:
    """Return ``(bucket, min_tables)`` (``bucket`` is ``"withheld"`` or ``"unverified"``)
    when *sidecar* is eligible for two-reader table recovery, or ``None`` when clean,
    already refinalized, or carrying only non-resolvable binding distrust on an unverified page."""
    if sidecar.get("terminal") is not True:
        return None
    raw_events = sidecar.get("audit_events") or []
    if any(e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND for e in raw_events):
        return None
    win = sidecar.get("winning_output") or {}
    pn = int(sidecar.get("page_num") or win.get("page_num") or 0)
    wh_ev = withheld_table_events({**e, "page_num": pn} for e in raw_events).get(pn, 0)
    tc = count_page_tables(
        str(win.get("text") or ""),
        str(sidecar.get("status") or win.get("status") or ""),
        str(sidecar.get("failure_mode") or win.get("failure_mode") or ""),
        trust_reasons=trust_reasons,
        withheld_events=wh_ev,
    )
    expected_tables = max(1, (tc.withheld or 0) + (tc.shipped_text or 0))
    if (tc.withheld or 0) > 0:
        return "withheld", expected_tables
    if (tc.unverified_text or 0) > 0:
        # If every trust reason on an unverified page is non-resolvable, value-only
        # verification cannot clear it; skip rather than emitting a no-op verify event.
        if trust_reasons and all(r in NON_RESOLVABLE_DISTRUST_KINDS for r in trust_reasons):
            return None
        return "unverified", expected_tables
    return None


def _is_native_only_document(
    meta: dict, audit_events_doc: list[dict], sidecars: list[dict]
) -> bool:
    """True when the finished run was explicitly configured with ``--native-only``."""
    if meta.get("native_only") is True:
        return True
    cfg = meta.get("config")
    if isinstance(cfg, dict) and cfg.get("native_only") is True:
        return True
    if "--native-only" in str(meta.get("error") or ""):
        return True
    for ev in audit_events_doc:
        if ev.get("kind") == "native_only_table_distrusted":
            return True
        if isinstance(ev.get("data"), dict) and ev["data"].get("native_only") is True:
            return True
    for sc in sidecars:
        for ev in sc.get("audit_events") or []:
            if ev.get("kind") == "native_only_table_distrusted":
                return True
            if isinstance(ev.get("data"), dict) and ev["data"].get("native_only") is True:
                return True
    return False


def _surviving_non_table_clauses(sidecar: dict) -> tuple:
    """Return non-table FAIL/UNKNOWN ``VerdictClause`` objects to preserve verbatim."""
    from socr.core.verdict import PageVerdict

    verdict = PageVerdict.from_dict(sidecar.get("verdict") or {})
    kept = []
    for clause in verdict.clauses:
        if clause.result not in (CheckResult.FAIL, CheckResult.UNKNOWN):
            continue
        if clause.check in _TABLE_VERIFIED_CHECKS:
            continue
        kept.append(clause)
    return tuple(kept)


def _parse_failure_mode(raw: object) -> FailureMode | None:
    """Parse *raw* into a known :class:`FailureMode`, or ``None`` if unrecognized (fail closed)."""
    text = str(raw or "none").strip()
    if not text:
        return FailureMode.NONE
    try:
        return FailureMode(text)
    except ValueError:
        return None


def _parse_page_status(raw: object) -> PageStatus:
    try:
        return PageStatus(str(raw or "warning"))
    except ValueError:
        return PageStatus.WARNING


def _shipped_engine_name(match: VerifiedTableMatch, base_output: PageOutput) -> tuple[str, str]:
    """Return ``(engine_name, provider_model)`` using valid ``EngineType`` strings."""
    if match.keep_existing_body:
        return base_output.engine, base_output.provider_model
    if match.winner_source == "gemini":
        return "gemini", match.reader_a_model
    return "vllm", match.reader_a_model


def _rebuild_page(
    sidecar: dict,
    match: VerifiedTableMatch,
    *,
    bucket: str,
    doc_dir: Path | None = None,
) -> tuple[dict, str, dict]:
    """Produce ``(new_sidecar, new_text, audit_event_dict)`` through ``apply_verdict_marks``."""
    from socr.core.manifest import apply_verdict_marks
    from socr.core.state import PageState
    from socr.core.verdict import PageVerdict, VerdictClause, published_audit_passed

    page_num = int(sidecar["page_num"])
    old_win = sidecar.get("winning_output") or {}
    old_text = str(old_win.get("text") or "")

    surviving = list(_surviving_non_table_clauses(sidecar))
    has_non_resolvable_distrust = any(
        e.get("kind") in NON_RESOLVABLE_DISTRUST_KINDS for e in (sidecar.get("audit_events") or [])
    )
    if has_non_resolvable_distrust and not any(
        c.check == Check.NATIVE_TABLE_VERIFIER for c in surviving
    ):
        surviving.append(
            VerdictClause(
                check=Check.NATIVE_TABLE_VERIFIER,
                result=CheckResult.UNKNOWN,
                scope="table",
                reason=(
                    "row-binding or cell-binding distrust not cleared by "
                    "value-only two-reader check"
                ),
            )
        )
    if match.dissenting_readers:
        has_disagree = any(
            d.get("outcome") == Agreement.DISAGREE.value for d in match.dissenting_readers
        )
        new_result = CheckResult.FAIL if has_disagree else CheckResult.UNKNOWN
        existing_sr = [c for c in surviving if c.check == Check.SECOND_READER_NUMBERS]
        has_stronger_or_equal = any(
            c.result is CheckResult.FAIL or new_result is CheckResult.UNKNOWN for c in existing_sr
        )
        if not has_stronger_or_equal:
            # Replace any weaker UNKNOWN second_reader_numbers clause when a reader
            # actively disagrees (FAIL), rather than letting UNKNOWN shadow FAIL.
            surviving = [c for c in surviving if c.check != Check.SECOND_READER_NUMBERS]
            dissent_summary = ", ".join(
                (
                    f"{d['reader']} ({d['model']}, {d['outcome']}, {d['reason']})"
                    if d.get("reason")
                    else f"{d['reader']} ({d['model']}, {d['outcome']}, {d['diff_count']} diff(s))"
                )
                for d in match.dissenting_readers
            )
            surviving.append(
                VerdictClause(
                    check=Check.SECOND_READER_NUMBERS,
                    result=new_result,
                    scope=SCOPE_PAGE,
                    reason=(
                        f"independent reader(s) disagreed with the {match.winner_pair} "
                        f"consensus table: {dissent_summary}"
                    ),
                )
            )
    keep_failed_img = any(
        c.check in (Check.FIGURE_TEXT, Check.CHART_REGION) for c in surviving
    ) or bool(match.dissenting_readers)
    body = match.body_markdown
    if not match.keep_existing_body:
        body = _preserve_figure_links(
            body, old_text, sidecar, keep_failed_table_image=keep_failed_img, doc_dir=doc_dir
        )
    else:
        body = _normalize_body_image_links(body, doc_dir=doc_dir)

    # Carry non-table (or unrecognized!) failure modes / statuses untouched so table
    # verification never restamps SUCCESS over a non-table failure.
    raw_old_fm = sidecar.get("failure_mode") or old_win.get("failure_mode") or "none"
    old_fm = _parse_failure_mode(raw_old_fm)
    old_status = _parse_page_status(sidecar.get("status") or old_win.get("status"))
    has_non_table_fm = old_fm is None or old_fm not in _TABLE_FAILURE_MODES
    qwen3vl_header_unverified = match.winner_source == "qwen3vl"
    cand_status: PageStatus
    if has_non_table_fm:
        cand_status = old_status if old_status is not PageStatus.SUCCESS else PageStatus.WARNING
        cand_fm = old_fm if old_fm is not None else FailureMode.AUDIT_FAILED
        cand_passed = False
    elif qwen3vl_header_unverified:
        # GH-1500: qwen3vl table winners can pass value-only two-reader agreement
        # with swapped column headers (e.g. Assets June vs July^e). Preserve the
        # extracted table text verbatim, but never stamp clean SUCCESS.
        cand_status = PageStatus.WARNING
        cand_fm = FailureMode.TABLE_UNVERIFIED
        cand_passed = False
    else:
        cand_status = PageStatus.SUCCESS
        cand_fm = FailureMode.NONE
        cand_passed = True

    # #1510: a fresh model body whose text carries a chart axis (an evenly spaced run of
    # numbers) but ships no picture of the chart never ships clean: the chart's values
    # are unread by anything. Only on a fresh ship, never a kept body, and the mark is
    # the chart-skeleton one the live lane records.
    skeleton = False
    if cand_status is PageStatus.SUCCESS and not match.keep_existing_body:
        from socr.figures.unshipped_figures import (
            MIN_TICK_RUN,
            body_shows_a_picture,
            tick_run,
        )

        skeleton = not body_shows_a_picture(body) and tick_run(body) >= MIN_TICK_RUN
        if skeleton:
            cand_status = PageStatus.WARNING
            cand_fm = FailureMode.FIGURE_NOT_SHOWN
            cand_passed = False

    safe_old_win = (
        {**old_win, "failure_mode": cand_fm.value}
        if isinstance(old_win, dict) and old_win
        else None
    )
    base_output = (
        PageOutput.from_dict(safe_old_win)
        if safe_old_win is not None
        else PageOutput(page_num=page_num, text=body)
    )
    engine_name, provider_model = _shipped_engine_name(match, base_output)

    candidate = replace(
        base_output,
        page_num=page_num,
        text=body,
        status=cand_status,
        engine=engine_name,
        provider_model=provider_model,
        failure_mode=cand_fm,
        audit_passed=cand_passed,
        table_disputed="",
        table_unverifiable="",
        table_disputed_values=(),
        # Preserve corroboration evidence ONLY when the existing corroborated
        # grid itself is retained under reader dissent (never when a reader pair
        # spliced replacement table blocks into the old prose).
        table_corroboration=(
            base_output.table_corroboration
            if (match.winner_source == "existing" and match.dissenting_readers)
            else None
        ),
        # Value-only two-reader comparison never compares table labels; preserve any
        # existing label doubt untouched.
        table_label_unverified=base_output.table_label_unverified,
    )
    dummy_state = PageState(page_num=page_num)
    if sidecar.get("unshipped_figure_kind"):
        dummy_state.unshipped_figure_kind = str(sidecar["unshipped_figure_kind"])

    if qwen3vl_header_unverified:
        # #1506 item 3: one clause per table the winner ships, not only table:1 --
        # a multi-table qwen3vl winner must distrust every table's headers.
        from socr.core.finalization import qwen3vl_table_count

        existing = {(c.check, c.scope) for c in surviving}
        for idx in range(1, qwen3vl_table_count(body) + 1):
            scope = region_scope("table", idx)
            if (Check.TABLE_STRUCTURE, scope) not in existing:
                surviving.append(
                    VerdictClause(
                        check=Check.TABLE_STRUCTURE,
                        result=CheckResult.UNKNOWN,
                        scope=scope,
                        reason=QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL,
                    )
                )
    if skeleton and not any(c.check is Check.FIGURE_TEXT for c in surviving):
        from socr.figures.unshipped_figures import (
            CHART_SKELETON_KIND,
            CHART_SKELETON_LABEL,
            clause_records,
        )

        for record in clause_records(page_num, (CHART_SKELETON_LABEL,), CHART_SKELETON_KIND):
            surviving.append(VerdictClause.from_dict(record))
    published_verdict = PageVerdict(page_num=page_num, clauses=tuple(surviving))
    final_output, final_verdict = apply_verdict_marks(
        candidate,
        dummy_state,
        page_num,
        published=published_verdict,
    )
    verdict_dict = final_verdict.to_dict()
    pub_passed = (
        False
        if has_non_table_fm
        else published_audit_passed(
            final_output.status.value,
            final_output.audit_passed,
            verdict_dict,
        )
    )
    final_output.audit_passed = pub_passed

    event_data: dict[str, Any] = {
        "tier": match.tier,
        "winner_pair": match.winner_pair,
        "winner_source": match.winner_source,
        "reader_a_model": match.reader_a_model,
        "reader_b_model": match.reader_b_model,
        "prior_bucket": bucket,
    }
    dissent_note = ""
    if match.dissenting_readers:
        event_data["dissenting_readers"] = [dict(d) for d in match.dissenting_readers]
        readers_str = ", ".join(
            f"{d['reader']}:{d['model']}({d['outcome']})" for d in match.dissenting_readers
        )
        dissent_note = f"; dissenting_readers=[{readers_str}]"

    event_dict = {
        "page_num": page_num,
        "kind": TABLE_TWO_READER_VERIFIED_KIND,
        "engine": engine_name,
        "detail": (
            f"table(s) verified via bidirectional two-reader consensus "
            f"({match.winner_pair}: {match.reader_a_model} + {match.reader_b_model}, "
            f"tier={match.tier}, prior={bucket}{dissent_note})"
        ),
        "data": event_data,
    }

    winning_dict = final_output.to_dict()
    new_sidecar = dict(sidecar)
    new_sidecar["status"] = final_output.status.value
    new_sidecar["failure_mode"] = final_output.failure_mode.value
    new_sidecar["audit_passed"] = pub_passed
    new_sidecar["engine"] = final_output.engine
    new_sidecar["verdict"] = verdict_dict
    new_sidecar["winning_output"] = winning_dict
    new_sidecar["page_fingerprint"] = _page_blob_key(winning_dict)
    new_sidecar["socr_version"] = _socr_version()
    new_sidecar["socr_source_digest"] = _socr_source_digest()
    new_sidecar["table_ladder_disposition"] = (
        FailureMode.TABLE_UNVERIFIED.value if match.dissenting_readers else "accepted"
    )
    new_sidecar["table_ladder_incomplete"] = False
    new_sidecar["native_table_unverifiable"] = False
    new_sidecar["native_table_structure_failed"] = False
    new_sidecar["scanned_table_evidence_failed"] = False
    new_sidecar["disposition"] = {
        "ending": "model_output",
        "primary_reason": (
            "two_reader_table_verified_with_dissent"
            if match.dissenting_readers
            else "two_reader_table_verified"
        ),
    }
    prior_events = [
        e
        for e in (sidecar.get("audit_events") or [])
        if e.get("kind")
        not in (TABLE_TWO_READER_VERIFIED_KIND, QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND)
    ]
    new_events = [*prior_events, event_dict]
    if qwen3vl_header_unverified:
        new_events.append(
            {
                "page_num": page_num,
                "kind": QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
                "engine": engine_name,
                "detail": QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL,
                "data": {
                    "winner_source": match.winner_source,
                    "tier": match.tier,
                    "winner_pair": match.winner_pair,
                },
            }
        )
    new_sidecar["audit_events"] = new_events
    if skeleton:
        from socr.figures.unshipped_figures import CHART_SKELETON_KIND

        new_sidecar["unshipped_figure_kind"] = CHART_SKELETON_KIND
    # #1510: keep the pass trace consistent with the page that now ships, like every
    # other offline tool. ``dict(sidecar)`` above copied the OLD trace verbatim, so a
    # failure-marker page came through with ``text_layer_words: NOT_RUN``
    # ("this page ships socr's failure marker") after a real reading replaced it.
    # The reconcile drops kept PASS records whose digest is not the new text; the
    # marker-reasoned NOT_RUN entries are then stripped outright (below), because the
    # page no longer ships a marker and nothing ran those checks on the new text.
    from socr.core.pass_trace import write_reconciled_trace

    write_reconciled_trace(
        new_sidecar,
        sidecar.get("checks"),
        final_verdict,
        text=final_output.text or "",
    )
    if new_sidecar.get("checks") and not is_page_failed_marker(final_output.text or ""):
        new_sidecar["checks"] = [
            entry for entry in new_sidecar["checks"] if entry.get("reason") != FAILED_MARKER_REASON
        ]
    return new_sidecar, final_output.text, event_dict
