"""Post-selection guards, marks and floor recertification applied to a selected page.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import replace

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.disposition import PagePrimaryReason
from socr.core.marks import (
    CANONICAL_MARK_RE,
    DISPUTED_TABLE_MARK_RE,
    PAGE_UNCHECKED_MARK_RE,
    UNACCEPTED_OUTPUT_MARK_RE,
    UNVERIFIED_TABLE_MARK,
    UNVERIFIED_TABLE_MARK_RE,
    Check,
    is_canonical_mark,
    parse_canonical_mark,
    row_binding_unverifiable_table_mark,
    star_mismatch_table_mark,
)
from socr.core.native_paragraphs import NativeVocabulary, reflow_native_prose
from socr.core.page_predicates import (
    _NATIVE_TEXT_LANES,
    _UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES,
    SelectionProvenance,
    _base_engine_name,
    _is_prose_recovery_body,
    _positive_judge_refusal_evidence,
    engine_ships_native_text,
    is_page_failed_marker,
    native_math_damage_ships,
)
from socr.core.prose_floor import (
    _IMAGE_REF_PATH_RE,
    _TABLE_EMISSION_FAILED_RE,
    FLOOR_LINE_ORDER_NOTE,
    SCANNED_PROSE_RECOVERED_NOTE,
    has_line_order_notice,
    page_image_link,
    table_floor_digest_of,
)
from socr.core.result import (
    JUDGE_OUTCOME_EXCEPTION,
    JUDGE_OUTCOME_TIMEOUT,
    JUDGE_OUTCOME_VERIFIER_ERROR,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState, PageState

# One logger for the whole split: records keep the name they had before W3-02.
logger = logging.getLogger("socr.core.manifest")


def _apply_table_emission_guard(output: PageOutput, page_num: int) -> PageOutput:
    """Return *output* normalized and hard-failed on a GH-226 or GH-190 defect.

    GH-302. This is the LAST shipping backstop -- whole-document CLI attempts
    that never reach the agentic judge or the post-route recheck have nothing
    else between them and the reader. It ran ``table_emission_defect`` alone,
    and an empty but well-formed table is not an EMISSION defect, so GH-190's
    own fixture still shipped SUCCESS here.

    The content term is added; the shape term is deliberately NOT. Running the
    whole of ``table_output_defect`` was tried first and is too wide for this
    seam: ``structural_gate_fires`` turns pages that ``--native-only`` ships
    FLAGGED into hard failures, which is a routing change this ticket rules
    out. Shape keeps its existing owner. Neither term is a density rule.
    """
    from socr.tables.reconcile import table_content_defect, table_emission_defect

    text = output.text or ""
    if text is not output.text:
        output = replace(output, text=text)
    marker = _TABLE_EMISSION_FAILED_RE.fullmatch(text.strip())
    emission_defect = None if marker else table_emission_defect(text)
    # GH-302 review: the content term must NOT take the text-replacing branch.
    # An emission defect means the markdown itself is malformed, so replacing
    # the page with a marker loses nothing that could be trusted. An empty
    # table is different: `table_content_defect` fires on ONE table run, while
    # the replacement is whole-page, so a page carrying real prose beside an
    # empty table had ALL of it swapped for the marker. That is a content loss
    # introduced by a no-content-loss fix -- the page must be DEMOTED, not
    # discarded (cf. #252: never destroy a page to flag it).
    content_defect = None if (marker or emission_defect) else (table_content_defect(text) or None)
    defect = marker.group("defect") if marker else (emission_defect or content_defect)
    if not defect:
        return output

    detail = f"invalid final table emission: {defect}"
    return replace(
        output,
        text=(
            text
            if content_defect
            else (
                text.strip()
                if marker
                else f"[page {page_num} failed: invalid table emission — {defect}]"
            )
        ),
        status=PageStatus.ERROR,
        audit_passed=False,
        failure_mode=FailureMode.TABLE_EMISSION_INVALID,
        error=detail,
        audit_notes=[*output.audit_notes, detail],
        table_corroboration=output.table_corroboration if content_defect else None,
    )


#: GH-353 C3: the two ladder terminals a page's disposition may carry. Kept as
#: its own frozenset (rather than reusing D3_SUPERSEDING_REJECTIONS's shape)
#: because these are OUTCOMES the ladder reducer writes on ``PageState``, not
#: an allowlist of soft-refusal dispositions on a single attempt.
_LADDER_TERMINAL_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {FailureMode.TABLE_REJECTED, FailureMode.TABLE_UNVERIFIED, FailureMode.TABLE_WITHHELD}
)


def _apply_label_unverified_guard(output: PageOutput) -> PageOutput:
    """Apply the #659 label-unverified REPORTING status, post-selection only.

    Astra review round 2 (P1): ``SourceEvidenceTableJudge`` used to set
    ``output.status = WARNING`` itself, at judge time, before handing the SAME
    output to the inner judge (``HeuristicPageJudge`` / ``VLMPageJudge``).
    Both treat any non-SUCCESS status as empty/error input, so the mutation
    rejected the very candidate the ticket exists to ship -- the ladder
    escalated or fell back instead of shipping the flagged table. The judge now
    only sets the DATA field (``table_label_unverified``) and leaves status
    alone; this guard applies the reporting WARNING here, after selection has
    already chosen this output and no judge will see it again -- the same
    post-selection-guard shape ``_apply_ladder_disposition_guard`` above and
    the #658 mode-carry use for a status decided after the fact.

    Never overrides a MORE severe status: a page already ERROR (a harder
    failure) or already WARNING for some other reason keeps it. Only a plain
    SUCCESS candidate whose only doubt is this label gets demoted.
    """
    if not output.table_label_unverified:
        return output
    if output.status is not PageStatus.SUCCESS:
        return output
    return replace(output, status=PageStatus.WARNING)


QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL = (
    "standalone qwen3vl table output has unverified column/header alignment; "
    "verify against the page image before citing"
)


def _is_standalone_qwen3vl_lane(output: PageOutput) -> bool:
    """True when *output* came from the standalone ``qwen3vl`` table lane.

    Defence-in-depth (#1506 item 2): production records ``engine="qwen"``
    (``EngineType.QWEN``) with ``provider_id`` ``"qwen-local-instruct"`` or
    ``"qwen-cloud"`` and ``provider_model`` ``"qwen3-vl:30b-a3b-instruct"``,
    so no current production page matches here. The predicate only fires for
    callers that record ``engine``/``provider_id`` as ``"qwen3vl[:...]"``.
    It is not coverage for shipped ``qwen`` table pages; live shipped coverage
    for qwen winners is the refinalize ``winner_source == "qwen3vl"`` path.
    """
    engine = _base_engine_name((getattr(output, "engine", "") or "").strip().lower())
    provider_id = (getattr(output, "provider_id", "") or "").strip().lower()
    return (
        engine == "qwen3vl"
        or engine.startswith("qwen3vl:")
        or provider_id == "qwen3vl"
        or provider_id.startswith("qwen3vl:")
    )


_HTML_TABLE_TAG_RE = re.compile(r"<table\b[^>]*>", re.IGNORECASE)

_TABLE_EPOCH_RESET_KINDS: frozenset[str] = frozenset(
    {
        "page_retry",
        "dualpass_patched",
        "table_header_repair",
        "table_corroboration_cleared",
        "numbers_disagree_with_second_reader",
        "table_escalation_rejected",
    }
)


def qwen3vl_table_count(text: str) -> int:
    """Count Markdown pipe tables and HTML ``<table>`` blocks in *text*."""
    from socr.core.html_tables import convert_html_tables
    from socr.tables.reconcile import find_table_blocks, raw_table_block_lines

    normalized = convert_html_tables(text)
    stripped = "\n\n".join("\n".join(block) for block in raw_table_block_lines(normalized))
    blocks = find_table_blocks(stripped)
    return len(blocks) + len(_HTML_TABLE_TAG_RE.findall(normalized))


def _has_independent_two_reader_table_verification(events: Sequence, page_num: int) -> bool:
    """True when *page_num*'s latest epoch carries an active whole-page two-reader verification."""
    from socr.core.tables_trust import (
        TABLE_DISTRUST_KINDS,
        TABLE_TWO_READER_VERIFIED_KIND,
        is_active_table_resolver,
    )

    for ev in reversed(events):
        if getattr(ev, "page_num", None) != page_num:
            continue
        kind = getattr(ev, "kind", "")
        if kind == TABLE_TWO_READER_VERIFIED_KIND:
            if is_active_table_resolver(ev)[0]:
                return True
            data = getattr(ev, "data", None) or {}
            if data.get("dissenting_readers"):
                return False
            continue
        if (
            kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
            or kind in TABLE_DISTRUST_KINDS
            or kind in _TABLE_EPOCH_RESET_KINDS
        ):
            return False
    return False


def _append_qwen3vl_table_header_event(
    state: DocumentState | None,
    page_num: int,
    *,
    engine: str,
    table_count: int,
) -> None:
    """Record ``QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND`` once per post-resolver epoch."""
    events = getattr(state, "events", None) if state is not None else None
    if events is None:
        return
    from socr.core.audit_log import AuditEvent
    from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND, is_active_table_resolver

    data = {"table_count": table_count}
    already_latest = False
    for ev in reversed(events):
        if getattr(ev, "page_num", None) != page_num:
            continue
        if (
            getattr(ev, "kind", "") == TABLE_TWO_READER_VERIFIED_KIND
            and is_active_table_resolver(ev)[0]
        ):
            break
        if getattr(ev, "kind", "") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND:
            already_latest = (
                getattr(ev, "engine", "") == engine
                and getattr(ev, "detail", "") == QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL
                and (getattr(ev, "data", None) or {}) == data
            )
            break
    if not already_latest:
        events.append(
            AuditEvent(
                page_num=page_num,
                kind=QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
                engine=engine,
                detail=QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL,
                data=data,
            )
        )


def _apply_qwen3vl_table_header_guard(
    output: PageOutput,
    page_num: int,
    state: DocumentState | None = None,
) -> PageOutput:
    """GH-1500: fail closed on unverified standalone ``qwen3vl`` table outputs.

    Modeled on ``_apply_label_unverified_guard``, post-selection only: whenever the
    winning output came from the standalone ``qwen3vl`` table lane, contains at least
    one Markdown table block, and lacks an active independent two-reader verification
    event (``TABLE_TWO_READER_VERIFIED_KIND``), preserve the extracted table text verbatim
    while downgrading clean ``SUCCESS`` to ``WARNING`` (``audit_passed=False``,
    ``FailureMode.TABLE_UNVERIFIED`` when unset) and emitting
    ``QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND``.

    Defence-in-depth (#1506 item 2): on current production (``engine="qwen"``)
    this guard never fires, so its tests use synthetic ``engine="qwen3vl"``
    and must not be counted as coverage for ``qwen`` pages. See
    ``_is_standalone_qwen3vl_lane``.
    """
    if not _is_standalone_qwen3vl_lane(output):
        return output
    text = output.text or ""
    if not text.strip() or is_page_failed_marker(text):
        return output

    table_count = qwen3vl_table_count(text)
    if not table_count:
        return output

    # Value-only two-reader agreement does not verify column-header alignment
    # (GH-1500), so never clear this guard on TABLE_TWO_READER_VERIFIED_KIND.
    _append_qwen3vl_table_header_event(
        state,
        page_num,
        engine=output.engine or "qwen3vl",
        table_count=table_count,
    )
    status = PageStatus.WARNING if output.status is PageStatus.SUCCESS else output.status
    mode = (
        FailureMode.TABLE_UNVERIFIED
        if output.failure_mode is FailureMode.NONE
        else output.failure_mode
    )
    notes = list(output.audit_notes or [])
    if QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL not in notes:
        notes.append(QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL)
    return replace(
        output,
        status=status,
        audit_passed=False,
        failure_mode=mode,
        audit_notes=notes,
    )


#: #1125: name this many disputed tokens in the in-text mark, then "+K more".
#: Eight is a typical small two-column table (a handful of body rows) on one
#: blockquote line; the full list stays on ``PageState.unchecked_table_values``
#: / ``table_disputed_values``. Not a quality threshold — a display cap.
DISPUTED_TABLE_MARK_VALUE_CAP = 8


def _disputed_mark_values(values: Sequence[str] | str) -> list[str]:
    """Tokens to name. A string is one blob — never split on ``", "``."""
    if isinstance(values, str):
        return [values] if values else []
    return [v for v in values if v]


def disputed_table_mark(values: Sequence[str] | str, png_ref: str) -> str:
    """The one-line disputed mark; the link is omitted when no page image was rendered."""
    items = _disputed_mark_values(values)
    count = len(items)
    if count > DISPUTED_TABLE_MARK_VALUE_CAP:
        named = (
            ", ".join(items[:DISPUTED_TABLE_MARK_VALUE_CAP])
            + f" +{count - DISPUTED_TABLE_MARK_VALUE_CAP} more"
        )
    else:
        named = ", ".join(items)
    path = _IMAGE_REF_PATH_RE.search(png_ref or "")
    link = f" [page image]({path.group(1)})" if path else ""
    noun = f"{count} value{'s' if count != 1 else ''}"
    detail = f"disagrees with {noun}: {named}" if items else "disagrees with this table"
    return (
        f"> [table disputed: a second reading of the page (Tesseract) {detail}; "
        f"check them against the page image before citing.{link}]"
    )


#: ``PAGE_UNCHECKED_MARK_RE`` (#1048) and ``UNACCEPTED_OUTPUT_MARK_RE`` (#1129: the
#: first-line mark when the page judge refused or crashed but the model reading still
#: ships via ``BEST_OUTPUT_UNVERIFIED``) moved to ``core/marks.py`` in #1145 and are
#: imported above. Both are documented in docs/OUTPUT.md.
#: Cap embedded judge reason length so one blockquote line stays readable.
_UNACCEPTED_OUTPUT_MARK_REASON_CAP = 160


_HTML_TAG_IN_REASON_RE = re.compile(r"<(?:/[A-Za-z]|[A-Za-z])[A-Za-z0-9:-]*[^>]*>")


def _neutralise_unaccepted_mark_reason(reason: str) -> str:
    """Render judge reason as inert inline code inside the blockquote (#1129 r3)."""
    from socr.core.damaged_layer import CONTROL_BYTE_RE, REPLACEMENT_CHAR

    text = _HTML_TAG_IN_REASON_RE.sub("", reason or "")
    text = CONTROL_BYTE_RE.sub(lambda m: f"U+{ord(m.group()):04X}", text)
    text = text.replace(REPLACEMENT_CHAR, "U+FFFD")
    collapsed = " ".join(text.split())
    if not collapsed:
        collapsed = "judge did not accept this reading"
    if len(collapsed) > _UNACCEPTED_OUTPUT_MARK_REASON_CAP:
        collapsed = collapsed[: _UNACCEPTED_OUTPUT_MARK_REASON_CAP - 3].rstrip() + "..."
    safe = collapsed.replace("\\", "\\\\").replace("`", "'")
    return f"`{safe}`"


def unaccepted_output_mark(judge_reason: str, *, outcome: str = "") -> str:
    """One-line blockquote for a kept model reading the page judge did not accept."""
    detail = _neutralise_unaccepted_mark_reason(judge_reason)
    if outcome in (
        JUDGE_OUTCOME_TIMEOUT,
        JUDGE_OUTCOME_EXCEPTION,
        JUDGE_OUTCOME_VERIFIER_ERROR,
    ):
        return (
            "> [page unaccepted: socr kept this model reading but "
            f"{detail}; check against the page image before citing]"
        )
    return (
        "> [page unaccepted: socr kept this model reading but the page judge "
        f"did not accept it ({detail}); check against the page image before citing]"
    )


_JUDGE_REFUSAL_NO_REASON_RECORDED = "the page judge refused it; no reason was recorded"


def _unaccepted_mark_reason_from_output(output: PageOutput) -> str | None:
    """Judge-evidence text for the mark, or None when the ladder guard alone demoted."""
    outcome = getattr(output, "judge_outcome", "") or ""
    if outcome == JUDGE_OUTCOME_TIMEOUT:
        err = (output.error or "").strip()
        base = "the page judge did not finish: timed out"
        return f"{base}: {err}" if err else base
    if outcome == JUDGE_OUTCOME_EXCEPTION:
        err = (output.error or "").strip()
        base = "the page judge did not finish: crashed"
        return f"{base}: {err}" if err else base
    if outcome == JUDGE_OUTCOME_VERIFIER_ERROR:
        err = (output.error or "").strip()
        base = "the page judge did not finish: verifier error"
        return f"{base}: {err}" if err else base
    if not _positive_judge_refusal_evidence(output):
        return None
    reason = (getattr(output, "judge_reason", "") or "").strip()
    if reason:
        return reason
    rejection = (getattr(output, "rejection_class", "") or "").strip()
    if rejection:
        return rejection
    return _JUDGE_REFUSAL_NO_REASON_RECORDED


def _failure_mode_for_kept_judge_rejection(output: PageOutput) -> FailureMode:
    """Failure mode for ``BEST_OUTPUT_UNVERIFIED`` when ``audit_passed`` is false."""
    outcome = getattr(output, "judge_outcome", "") or ""
    if outcome == JUDGE_OUTCOME_TIMEOUT:
        return FailureMode.PAGE_JUDGE_TIMEOUT
    if outcome == JUDGE_OUTCOME_EXCEPTION:
        return FailureMode.PAGE_JUDGE_EXCEPTION
    if outcome == JUDGE_OUTCOME_VERIFIER_ERROR:
        return FailureMode.PAGE_JUDGE_EXCEPTION
    if output.failure_mode is not FailureMode.NONE:
        return output.failure_mode
    return FailureMode.AUDIT_FAILED


_KEPT_JUDGE_REJECTION_FAILURE_MODE_PROVENANCES: frozenset[SelectionProvenance] = frozenset(
    {
        SelectionProvenance.BEST_OUTPUT_UNVERIFIED,
        SelectionProvenance.BEST_ATTEMPT_FLAGGED,
    }
)


_PAGE_TOP_BANNER_RES: tuple[re.Pattern[str], ...] = (
    UNACCEPTED_OUTPUT_MARK_RE,
    PAGE_UNCHECKED_MARK_RE,
    #: #1145's canonical line. Listed here and NOWHERE looser: a rule that treated any
    #: leading blockquote as a banner would reorder a page whose body legitimately opens
    #: with a quotation.
    CANONICAL_MARK_RE,
)


def _split_page_top_banners(text: str) -> tuple[list[str], str]:
    """Leading page-level blockquote banners (and blank lines between), then body."""
    lines = text.splitlines(keepends=True)
    banners: list[str] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            if banners:
                banners.append(lines[idx])
                idx += 1
                continue
            break
        if any(pat.match(stripped) for pat in _PAGE_TOP_BANNER_RES):
            banners.append(lines[idx])
            idx += 1
            continue
        break
    body = "".join(lines[idx:])
    return [line.rstrip("\n") for line in banners if line.strip()], body


def without_page_top_banners(text: str, drop) -> str:
    """*text* without the leading page banners for which ``drop(banner_line)`` is true; the
    other banners stay in their place. The public seam for a re-finalize tool (#1282)."""
    banners, body = _split_page_top_banners(text)
    kept = [b for b in banners if not drop(b.strip())]
    if len(kept) == len(banners):
        return text
    return _with_page_top_banners(body, kept)


def _with_page_top_banners(body: str, banner_lines: Sequence[str]) -> str:
    """Prepend banner lines once; ``body`` must not already include them."""
    body = body.lstrip("\n")
    if not banner_lines:
        return body
    return "\n\n".join([*banner_lines, body]) if body else "\n\n".join(banner_lines)


def _warn_audit_failed_success_status(output: PageOutput) -> PageOutput:
    """#1129: never ship plain SUCCESS with ``audit_passed=False`` (#1145 fallback)."""
    if output.audit_passed is not False:
        return output
    if output.status is PageStatus.SUCCESS:
        return replace(output, status=PageStatus.WARNING)
    return output


def _stamp_kept_judge_rejection_failure_mode(output: PageOutput) -> PageOutput:
    """Stamp ``failure_mode`` for kept judge-refused model winners only."""
    if output.audit_passed is not False:
        return output
    mode = _failure_mode_for_kept_judge_rejection(output)
    if output.failure_mode is FailureMode.NONE:
        return replace(output, failure_mode=mode)
    return output


def _finalize_best_output_unverified(output: PageOutput) -> PageOutput:
    """Demote a kept best-effort winner the judge did not accept (#1129).

    ``audit_passed`` is winner selection and is never flipped here (#252).
    """
    output = _warn_audit_failed_success_status(output)
    return _stamp_kept_judge_rejection_failure_mode(output)


def page_unchecked_mark(png_ref: str) -> str:
    """The first line of a page that shipped a rejected, unchecked table (#1048)."""
    path = _IMAGE_REF_PATH_RE.search(png_ref or "")
    # An image EMBED, not a link: manifest asset discovery collects embeds only, and the
    # table marks' plain links point at this same file, so it must be a recorded asset or a
    # replay into another directory leaves every link broken.
    link = f" against the ![page image]({path.group(1)})" if path else ""
    return (
        "> [page unchecked: socr could not confirm this page's table(s) against a second "
        "reading; everything below is a model reading of the page image \u2014 check it"
        f"{link or ' against the PDF page'} before citing]"
    )


_HTML_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)


_HTML_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)


def _table_start_lines(text: str, lines: list[str]) -> list[int]:
    """Line index of every table in ``text``: markdown pipe blocks AND outermost HTML tables.

    Tables inside code fences are counted too, on purpose (#1124 r3-r4). Skipping them
    needs a fence parser, and every one tried misread model output somewhere (a shorter
    inner fence, a fence inside an HTML comment, an unclosed fence) and so hid the mark of
    a real disputed table after it. An extra mark inside a code block is harmless; a
    hidden dispute is not.
    """
    from socr.tables.reconcile import find_table_blocks

    starts = {b.start for b in find_table_blocks(text)}
    depth = 0
    for idx, line in enumerate(lines):
        opens = len(_HTML_TABLE_OPEN_RE.findall(line))
        if opens and depth == 0:
            starts.add(idx)
        depth = max(0, depth + opens - len(_HTML_TABLE_CLOSE_RE.findall(line)))
    return sorted(starts)


def _apply_unverified_table_mark(output: PageOutput, p) -> PageOutput:
    """#1048: write the unverified / disputed marks above every table of an unchecked page.

    A table that ships unchecked is labelled in the page text itself, so the label reaches
    the stitched ``<stem>.md``, the page fragment and the promoted library text, which carry
    no status. Runs in ``_select_and_finalize_page``, the one seam every writer shares, so
    fragments, final ``.md``, manifest and resume agree.

    Which mark follows the PAGE, not only the candidate: ``PageState.unchecked_table_kind``
    (set when the ladder ended and a rejected candidate was promoted; persisted) wins over
    the candidate's own fields, so a later replacement that carries neither field cannot
    ship unmarked while the page keeps its rejected disposition. A page also counts as
    unverified when its ladder disposition is ``TABLE_UNVERIFIED``, its failure mode is, or
    the candidate carries ``table_unverifiable``.

    Every table form is covered: markdown pipe tables and HTML ``<table>``. A promoted page
    also gets ``page_unchecked_mark`` as its first line, because promotion ships the whole
    reading, prose included, and no page judge ran on it.

    Idempotent: marks already present are not repeated. Pages that are not unchecked, and
    page failure markers, are returned unchanged.
    """
    kind = getattr(p, "unchecked_table_kind", "") if p is not None else ""
    values = getattr(p, "unchecked_table_values", "") if p is not None else ""
    value_list = list(getattr(p, "unchecked_table_value_list", None) or [])
    # #1099: born-digital pages are now checked against their own text layer, so a rejected
    # candidate there carries the doubt fields too. Those pages are never promoted (the
    # ladder end keeps its existing handling), so their candidates' fields must not mark them.
    scanned = p is None or not getattr(p, "is_born_digital", False)
    use_output_disputed = scanned and output.table_disputed
    if use_output_disputed:
        kind = "disputed"
        values = output.table_disputed
        value_list = list(output.table_disputed_values)
    if value_list:
        mark_values: Sequence[str] | str = value_list
    elif use_output_disputed and values:
        # #1125.4: ``table_disputed`` without ``table_disputed_values`` is one blob.
        mark_values = values
    elif values:
        # Pre-#1125.4 sidecars: only the comma-joined page-state string exists.
        mark_values = [v for v in values.split(", ") if v]
    else:
        mark_values = []
    mark = UNVERIFIED_TABLE_MARK
    mark_re = UNVERIFIED_TABLE_MARK_RE
    if kind == "disputed":
        mark = disputed_table_mark(mark_values, getattr(p, "d3_floor_png_ref", ""))
        mark_re = DISPUTED_TABLE_MARK_RE
    _row_binding_unverifiable = (
        {int(i) for i in (getattr(p, "row_binding_unverifiable_tables", None) or [])}
        if kind != "disputed"
        else set()
    )
    _star_records = {
        int(r["table_index"]): r["stars"]
        for r in (getattr(p, "row_binding", None) or {}).values()
        if isinstance(r, dict) and r.get("stars")
    }
    unverified = (
        kind in ("disputed", "unverified")
        or getattr(p, "table_ladder_disposition", None) is FailureMode.TABLE_UNVERIFIED
        or output.failure_mode is FailureMode.TABLE_UNVERIFIED
        or (scanned and bool(output.table_unverifiable))
        or bool(_row_binding_unverifiable)
    )
    if not unverified or not output.text or is_page_failed_marker(output.text):
        return output
    lines = output.text.splitlines(keepends=True)
    changed = False
    # #1267: a table whose row binding the text layer could not settle says so in its own mark.
    # Ordinals index the checked text's tables; a page with a withheld table takes the floor and
    # reaches this point with no table left to mark.
    from socr.tables.reconcile import find_table_blocks as _find_blocks

    _blocks = _find_blocks(output.text)
    _ordinals = list(range(int(getattr(p, "row_binding_table_count", 0) or 0)))
    _mapped = len(_ordinals) == len(_blocks)
    if not _mapped:
        _ordinals = list(range(len(_blocks)))
    _md_index = {b.start: _ordinals[k] for k, b in enumerate(_blocks)}
    # Merge gate (Fable P2): when the row-binding check alone made the page unverified, a table it
    # BOUND carries no mark.  Fail closed: any table whose ordinal cannot be placed is marked.
    # Round 2 (Fable P2): a table the ladder never witnessed (``table_ladder_incomplete``, set
    # later by the completeness backfill) makes the page unverified for its own reason.
    _only_listed = (
        kind != "disputed"
        and _mapped
        and bool(getattr(p, "row_binding_mark_only", False))
        and not getattr(p, "table_ladder_incomplete", False)
    )
    for start in reversed(_table_start_lines(output.text, lines)):
        if start >= 2 and mark_re.match(lines[start - 2]) and not lines[start - 1].strip():
            continue
        _k = _md_index.get(start)
        _stars = _star_records.get(_k)
        if _k in _row_binding_unverifiable:
            _mark = (
                star_mismatch_table_mark(_k + 1, _stars)
                if _stars
                else row_binding_unverifiable_table_mark(_k + 1)
            )
        elif _only_listed and _k is not None:
            continue
        else:
            _mark = mark
        insert = [_mark + "\n", "\n"]
        if kind == "disputed" and _stars:
            # The disputed mark stays next to the table; it does not say what the stars should be.
            insert[:0] = [star_mismatch_table_mark(_k + 1, _stars) + "\n", "\n"]
        if start > 0 and lines[start - 1].strip():
            insert.insert(0, "\n")
        lines[start:start] = insert
        changed = True
    text = "".join(lines)
    if kind:
        banners, body = _split_page_top_banners(text)
        unchecked = page_unchecked_mark(getattr(p, "d3_floor_png_ref", ""))
        if not any(PAGE_UNCHECKED_MARK_RE.match(line) for line in banners):
            text = _with_page_top_banners(body, [*banners, unchecked])
            changed = True
    return replace(output, text=text) if changed else output


def _apply_unaccepted_output_mark(
    output: PageOutput, provenance: SelectionProvenance | None, p=None
) -> PageOutput:
    """#1129: demote and mark judge-refused bytes unless the ending already discloses.

    Runs in ``_select_and_finalize_page`` so fragments, final ``.md``, manifest
    and resume agree (#1048 pattern). Refusal evidence is required; provenance
    is checked only to skip endings that already carry an equivalent top mark.
    """
    if output.audit_passed is not False:
        return output
    output = _warn_audit_failed_success_status(output)
    text = output.text or ""
    if not text.strip() or is_page_failed_marker(text):
        return output
    reason = _unaccepted_mark_reason_from_output(output)
    if reason is None:
        return output
    if provenance in _UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES:
        return output
    if provenance in _KEPT_JUDGE_REJECTION_FAILURE_MODE_PROVENANCES:
        output = _stamp_kept_judge_rejection_failure_mode(output)
    outcome = getattr(output, "judge_outcome", "") or ""
    mark = unaccepted_output_mark(reason, outcome=outcome)
    banners, body = _split_page_top_banners(output.text or "")
    rest = [b for b in banners if not UNACCEPTED_OUTPUT_MARK_RE.match(b)]
    new_banners = [mark, *rest]
    if banners == new_banners:
        return output
    text = _with_page_top_banners(body, new_banners)
    return replace(output, text=text)


#: #1187 round 4: every mode ``_verdict_demotion_mode`` can return. A page already WARNING
#: with one of these was demoted by THIS chooser on an earlier pass, so recomputing it from
#: the final clause set is restating its own answer, not overruling another writer's.
_VERDICT_DERIVED_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.EQUATION_FIDELITY_UNVERIFIED,
        FailureMode.VISUAL_VALUES_UNTRANSCRIBED,
        FailureMode.MODEL_OUTPUT_UNJUDGED,
        FailureMode.READING_UNCORROBORATED,
        FailureMode.PAID_READING_AFTER_DISPUTE,
        FailureMode.PRIOR_OCR_LAYER_UNVERIFIED,
        FailureMode.FIGURE_NOT_SHOWN,
        FailureMode.FIGURE_RENDER_FAILED,
        FailureMode.NUMBERS_DISAGREE_WITH_TEXT_LAYER,
        FailureMode.NUMBERS_UNCHECKED,
        FailureMode.NUMBERS_DROPPED_FROM_READING,
        FailureMode.WORDS_MISSING_FROM_PAGE,
        FailureMode.CONTROL_BYTES_REPLACED,
        FailureMode.NUMBERS_DISAGREE_WITH_SECOND_READER,
        FailureMode.SECOND_READER_UNUSABLE,
        FailureMode.NATIVE_NUMERIC_DEFECT,
        FailureMode.REDLINE_UNVERIFIED,
    }
)


def _a_floor_set_this_mode(output: PageOutput) -> bool:
    """Did a #1027/#1156 FLOOR write this page's mode, rather than the clause chooser?

    Round 5 (the bot's P2, Fable P1-2, Argon P1-2c, measured by all three).
    ``PRIOR_OCR_LAYER_UNVERIFIED`` has two writers: ``_verdict_demotion_mode``, from a
    ``prior_ocr_layer`` clause on an ACCEPTED model reading of a scan, and the prior-OCR
    floors above (``PRIOR_OCR_LAYER_MASKED`` and ``PRIOR_OCR_LAYER_UNREAD``), which set it
    directly on a page whose reading was NOT accepted. The recompute must restate the
    chooser's own answer and never overwrite the floor's, and the ``elif``'s comment already
    claimed as much while the set did not: measured, a floor page that also carried the
    chart lane's page-scoped ``figure_text`` clause came out of
    ``_apply_verdict_marks`` as ``VISUAL_VALUES_UNTRANSCRIBED`` instead -- which IS in
    ``PERMANENTLY_UNRESOLVABLE_MODES``, so an UNACCEPTED floor page became one a resume
    restores for ever, under a reason the floor did not give. 4 of the 2,476 calibration
    pages carry that clause pair.

    The two writers are told apart by what the floor sets beside the mode and the chooser
    cannot: a floor ships the page's own native text (``engine="native"``) and is
    ``audit_passed=False`` BY CONSTRUCTION, while the chooser's route to this mode needs a
    model winner whose reading was accepted. Provenance would say it more directly and is
    not available here: a re-finalize pass rebuilds the output from the sidecar, which does
    not carry it.
    """
    return output.audit_passed is False and engine_ships_native_text(output.engine)


#: #1187 round 4: the lane's one TRANSIENT outcome, named here so the mode chooser can tell
#: it from the deterministic ones. A literal rather than an import, like the ladder terminals
#: in ``tables_trust``: this is sidecar DATA from finished runs, and a rename must not
#: silently stop matching what is already on disk.
_FIGURE_RENDER_FAILED_KIND = "unshipped_figure_render_failed"


#: #1276: the native chart-presence lane's own transient outcome (a literal, for the same reason).
_FIGURE_PRESENCE_RENDER_FAILED_KIND = "figure_presence_render_failed"


_FIGURE_PRESENCE_SHIPPED_KIND = "figure_presence_shipped"


_FIGURE_PRESENCE_CROP_KINDS = frozenset(
    {_FIGURE_PRESENCE_SHIPPED_KIND, _FIGURE_PRESENCE_RENDER_FAILED_KIND}
)


#: #1385: the whole-page picture of an uncaptioned chart page, when it could not be saved.
_FIGURE_UNCAPTIONED_LOST_KIND = "unshipped_figure_uncaptioned_crop_lost"


_FIGURE_RENDER_FAILED_KINDS = frozenset(
    {
        _FIGURE_RENDER_FAILED_KIND,
        _FIGURE_PRESENCE_RENDER_FAILED_KIND,
        _FIGURE_UNCAPTIONED_LOST_KIND,
    }
)


def _ordered_page_marks(banners: Sequence[str], marks: Sequence[str], page_num: int) -> list[str]:
    """#1187 round 4 (Argon P0-A): one order for a page's marks, whichever pass wrote them.

    ``marks_to_write`` sorts the lines it emits by ``(check, scope)``, so a FRESH run --
    which sees all of a page's clauses in one pass -- writes them in that order. A
    re-finalize tool writes only the clause the earlier pass had no evidence for, and
    appending it left the block in the order the PASSES ran: the same two facts rendered
    ``figure_text`` then ``text_layer_numbers`` when the figures tool ran last, and the
    reverse when it ran first, on 7 of 2,476 calibration pages. That is a diff against a
    fresh run, and a diff between two runs that are both correct -- which makes a
    byte-identity check across the paths impossible to state, let alone pin.

    So the canonical lines already in the block are re-sorted together with the new ones,
    by the key ``marks_to_write`` itself uses. Lines that are not canonical clause marks
    keep their position AHEAD of them: #1129's ``> [page unaccepted: …]`` headline has its
    own contract that it is the page's first line. If such a line sits BELOW a canonical
    one -- which socr never writes, but an old output could carry -- nothing is reordered,
    because moving it is a change to a contract this function does not own.

    Reached only when there is a new line to write (the caller returns early otherwise), so
    an already-complete page is still byte-identical.
    """
    parsed = [(line, parse_canonical_mark(line, page_num)) for line in banners]
    head = [line for line, pair in parsed if pair is None]
    existing = [(line, pair) for line, pair in parsed if pair is not None]
    if existing and head and banners.index(existing[0][0]) < banners.index(head[-1]):
        return [*banners, *marks]

    def key(item: tuple[str, tuple[Check, str] | None]) -> tuple[str, str]:
        pair = item[1] or parse_canonical_mark(item[0], page_num)
        return ("", "") if pair is None else (pair[0].value, pair[1])

    fresh: list[tuple[str, tuple[Check, str] | None]] = [(m, None) for m in marks]
    return [*head, *(line for line, _ in sorted([*existing, *fresh], key=key))]


def _apply_ditto_guard(output: PageOutput, page_num: int) -> PageOutput:
    """#625: detect ditto-mark cells in the FINALIZED table text, post-selection.

    Same post-selection-guard shape as ``_apply_label_unverified_guard`` and
    ``_apply_unresolved_math_guard`` above, but with no judge behind it: the
    ditto mark is a property of the shipped BYTES, so detection runs here,
    directly on ``output.text``, exactly once selection has settled which
    candidate ships. Sets the data field
    (``PageOutput.table_ditto_columns``) unconditionally when found, and --
    like the two guards above -- only ever turns SUCCESS into WARNING; a page
    already ERROR or WARNING for a more specific reason keeps that status. The
    cell text itself is never touched (owner ruling, #625: no fill-down).
    """
    from socr.tables.ditto import detect_ditto_columns

    columns = detect_ditto_columns(output.text or "", page_num)
    if not columns:
        return output
    data = [c.to_dict() for c in columns]
    if output.status is PageStatus.SUCCESS:
        return replace(output, status=PageStatus.WARNING, table_ditto_columns=data)
    return replace(output, table_ditto_columns=data)


#: The marker families socr itself authors, keyed by the prose each builder emits
#: after ``failed: ``. Cold review round 2, finding 3: the ending must be read from
#: the SHIPPED BYTES through the one shared recogniser (``is_page_failed_marker``),
#: never from selection provenance alone -- a page whose body is
#: ``[page 1 failed: timeout during extraction]`` reached ``BEST_OUTPUT_UNVERIFIED``
#: and was published as ``(MODEL_OUTPUT, UNACCEPTED_OUTPUT_KEPT)``, which is exactly
#: the misclassification the public contract exists to close.
#:
#: The table names the family so the reason can say WHICH marker shipped. An
#: unrecognised family is not a hole: it falls back to ``SHIPPED_FAILURE_MARKER``,
#: which still says fail-closed. ``tests/test_p6_disposition_contract.py`` asserts
#: every family the tree can build is listed here.
_MARKER_FAMILY_REASONS: tuple[tuple[str, "PagePrimaryReason"], ...] = (
    ("invalid table emission", PagePrimaryReason.INVALID_TABLE_EMISSION),
    ("rotated text extraction shredded", PagePrimaryReason.ROTATED_NATIVE_TEXT_SHREDDED),
    ("invisible OCR layer unread", PagePrimaryReason.INVISIBLE_SCAN_UNREAD),
    ("earlier OCR, not re-read", PagePrimaryReason.PRIOR_OCR_LAYER_UNREAD),
    ("no usable OCR output", PagePrimaryReason.NO_USABLE_OUTPUT),
    # The unverifiable-table family is DELIBERATELY absent. Its marker prose does
    # not say which lane distrusted the table, and every path that authors it --
    # the two D3 floors and the structure-class floor -- already carries a
    # FAIL_CLOSED_MARKER provenance whose lane-specific reason is kept above. A
    # page reaching the fallback with those bytes is therefore one socr genuinely
    # cannot attribute, and SHIPPED_FAILURE_MARKER says exactly that. Inventing a
    # fourth member to name a lane the bytes do not carry would be worse.
)


def _shipped_marker_reason(text: str) -> PagePrimaryReason:
    """Which marker family the shipped bytes are, as a primary reason."""
    marker = text.strip().splitlines()[0].strip() if text.strip() else ""
    body = marker.partition("failed:")[2].strip().rstrip("]").strip()
    for prose, reason in _MARKER_FAMILY_REASONS:
        if body.startswith(prose):
            return reason
    return PagePrimaryReason.SHIPPED_FAILURE_MARKER


def _apply_chart_region_guard(output: PageOutput, p) -> PageOutput:
    """GH-189: a page whose chart region was lost or unplaceable is not clean.

    Status-only, on the FINALIZED copy. The attempt is untouched and selection
    is settled by the time this runs, so this can neither reroute the page nor
    discard its text -- the #252 mistake was flipping ``audit_passed`` on
    ``best_output``, the winner-SELECTION flag, and that is deliberately not
    done here either. What it forbids is a page serializing SUCCESS beside a
    chart that is gone, sits at an unestablished position, or was never checked.

    A page already demoted for a more specific reason keeps that status: this
    only ever prevents a clean SUCCESS, it never upgrades or re-diagnoses.
    """
    if output.status is not PageStatus.SUCCESS:
        return output
    if not (
        getattr(p, "chart_region_render_failed", False)
        or getattr(p, "chart_region_placement_unresolved", False)
        or getattr(p, "chart_region_inventory_failed", False)
    ):
        return output
    return replace(output, status=PageStatus.WARNING)


def _apply_scanned_figure_guard(output: PageOutput, p) -> PageOutput:
    """#1030: a scanned page whose layer names a figure ships the page image beside its text.

    A scan has no vector marks, so no chart lane claims its figures and the figure extractor
    skips it; the chart is otherwise whatever the layer or a model made of it, or nothing. The
    figure box cannot be isolated on a scan, so the asset is the whole page and the page's own
    text stays: nothing is removed from it except, when the text that ships IS the invisible
    layer (engine ``native*``), runs of one-character lines (an axis title spelled down the
    page), which are FENCED verbatim rather than dropped.

    Abstains (returns *output* untouched) only when the page already ships an image of itself
    (a floor PNG, or a marker that carries one). A marker with NO image and an empty page DO get
    the ref: the render succeeded, and a captioned scan must not end with neither text nor image.
    A marker plus one image block still reads as a marker to the disposition classifier. Applied on the FINALIZED
    copy so the flush, the stitch and a resume replay see one text; idempotent on its own ref.

    A render failure is status-only, like the chart-region guard: SUCCESS becomes WARNING, the
    text and ``audit_passed`` (the winner-selection flag) are untouched.
    """
    ref = getattr(p, "scanned_figure_png_ref", "")
    failed = bool(getattr(p, "scanned_figure_render_failed", False))
    if failed and output.status is PageStatus.SUCCESS:
        output = replace(output, status=PageStatus.WARNING)
    if not ref:
        return output
    text = output.text or ""
    is_marker = is_page_failed_marker(text)
    if ref in text or any(
        getattr(p, name, "")
        for name in (
            "d3_floor_png_ref",
            "rotated_shred_png_ref",
            "invisible_scan_png_ref",
            "prior_ocr_page_png_ref",
        )
    ):
        return output
    if is_marker and any(ln.lstrip().startswith("![") for ln in text.splitlines()):
        # A marker that already carries its own image: a second block would stop it reading as
        # "marker plus one image" to the disposition classifier.
        return output
    if not text.strip():
        return replace(output, text=ref)
    if not is_marker and (output.engine or "").startswith("native"):
        from socr.figures.scanned_figures import fence_spelled_runs

        text, _ = fence_spelled_runs(text)
    from socr.figures.scanned_figures import close_open_code_fence

    # A fence the page left open runs to the end of the document: close it, or the image renders
    # as literal code while the report says it shipped.
    text = close_open_code_fence(text)
    return replace(output, text=f"{text.rstrip()}\n\n{ref}")


def _apply_unshipped_figure_guard(output: PageOutput, p) -> PageOutput:
    """#1187: append the crops of a figure the page NAMES and does not show.

    The decision is the orchestrator's (``_agentic_unshipped_figure_page``); this applies it
    to the FINALIZED copy, so the flush, the stitch and a resume replay all see one body --
    the shape ``_apply_scanned_figure_guard`` already has.

    Abstains when the body, as it now stands, already carries an image: a guard above may
    have replaced the text with a floor marker that ships its own page image, and two
    pictures of one page is the defect this lane exists to avoid, inverted. Idempotent on its
    own refs, which is what lets the re-finalize tool run twice and change nothing.

    Status is untouched. A picture shipping is not a failure, and the page that could NOT be
    given one is marked by its verdict clause (``verdict._unshipped_figure_clauses``), not
    here -- one writer per statement.
    """
    # ``isinstance`` rather than truthiness: ``p`` is a stand-in object in much of the suite,
    # and a bare ``Mock`` hands back another ``Mock`` for any attribute -- which is truthy, so
    # ``or []`` keeps it and iterating it raises inside the finalisation seam for every page in
    # those tests. The same shape ``verdict._chart_floor_clauses`` uses, for the same reason.
    raw_refs = getattr(p, "unshipped_figure_refs", None)
    refs = [str(ref) for ref in raw_refs if ref] if isinstance(raw_refs, (list, tuple)) else []
    if not refs:
        return output
    text = output.text or ""
    if not text.strip():
        return output
    from socr.figures.scanned_figures import close_open_code_fence
    from socr.figures.unshipped_figures import body_shows_a_picture, figure_block

    # ONE gate, and it is the broad one: a body that already shows a picture. A narrower
    # "is this exact ref already here" test was written above it first, and the mutation
    # check found it unkillable -- this lane's own block opens a line with ``![``, so the
    # broad gate is what makes a second application a no-op, and a second guard that can
    # never fire is not a guard (CLAUDE.md).
    # #1276: the native chart-presence lane's crops are PER REGION, so another region's image
    # on the page excuses nothing. Its idempotence test is its own refs, not the broad gate.
    if str(getattr(p, "unshipped_figure_kind", "") or "") in _FIGURE_PRESENCE_CROP_KINDS:
        if all(ref in text for ref in refs):
            return output
    elif body_shows_a_picture(text):
        return output
    # #1187 round 2 (Fable P1-1, reproduced): a page whose body is a whole-page failure
    # marker keeps it. ``is_page_failed_marker`` admits "a marker plus at most one image"
    # (GH-371), so appending two or three crops made the page stop reading as a marker to the
    # disposition classifier, to selection and to the resume gate -- a fail-closed floor
    # silently becoming content, which is the ruling inverted. The figure is still owed a
    # statement, and still gets one: the page's verdict clause is derived from
    # ``unshipped_figure_unlocated``, which this lane now sets on every outcome it acts on,
    # so abstaining here loses the picture and keeps the mark.
    if is_page_failed_marker(text):
        return output

    raw_caps = getattr(p, "unshipped_figure_captions", None)
    captions = tuple(str(c) for c in raw_caps) if isinstance(raw_caps, (list, tuple)) else ()
    block = figure_block(_page_num_of(output), refs, captions)
    if not block:
        return output
    # A fence the page left open runs to the end of the document: close it, or the image
    # renders as literal code while the report says it shipped (#1030's lesson, same seam).
    return replace(output, text=f"{close_open_code_fence(text).rstrip()}\n\n{block}")


def _page_num_of(output: PageOutput) -> int:
    """The page number of *output*, 0 when it carries none (only reachable from a stub)."""
    try:
        return int(getattr(output, "page_num", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _apply_halt_unprocessed_guard(output: PageOutput, p) -> PageOutput:
    """GH-995: a page the halted loop never reached is not a clean, finished page.

    Status-only on the FINALIZED copy, like the chart-region guard: the text (the
    unprocessed native layer) and ``audit_passed`` -- the winner-selection flag -- are
    untouched, so nothing is discarded and the final ``.md`` stays byte-identical. SUCCESS
    becomes WARNING; ERROR stays ERROR; the failure mode names the cause unless a more
    specific one is already set.
    """
    if not getattr(p, "not_processed_after_halt", False):
        return output
    status = PageStatus.WARNING if output.status is PageStatus.SUCCESS else output.status
    mode = (
        FailureMode.PAGE_NOT_PROCESSED_AFTER_HALT
        if output.failure_mode is FailureMode.NONE
        else output.failure_mode
    )
    return replace(output, status=status, failure_mode=mode)


def _apply_unresolved_math_guard(
    output: PageOutput, p, provenance: SelectionProvenance | None = None
) -> PageOutput:
    """#165: demote a page whose detected math-glyph damage survived into its body.

    A REPORTING guard, not a routing one. It runs after selection because the
    question it answers is about the bytes that ship: a recovery the selector
    discarded covered nothing, and a page can only be judged on the copy that
    wins. Nothing here re-selects -- the text, engine, provenance, table
    disposition, ``audit_passed`` and any existing ``failure_mode`` are all
    carried through untouched, so no candidate changes rank because of it. The
    document-level demotion is carried by the explicit unresolved-math page set
    in ``_phase_assemble``, not by a new ``FailureMode`` the ladder would read.

    SUCCESS becomes WARNING; an existing WARNING or ERROR is already at least as
    loud and is left alone. Idempotent, because every finalization seam
    (provisional records, assemble pre-records, final body records, terminal
    sidecars, manifest replay) runs it again on its own output.
    """
    from socr.math.accounting import unresolved_math_detail

    if not native_math_damage_ships(output, provenance):
        return output
    detail = unresolved_math_detail(
        has_unmapped_math_glyphs=bool(getattr(p, "has_unmapped_math_glyphs", False)),
        evidence=getattr(p, "math_recovery_evidence", None),
        text=output.text or "",
        bullets_only=bool(getattr(p, "private_use_bullets_only", False)),
    )
    if detail is None:
        return output
    notes = list(output.audit_notes or [])
    if detail.detail not in notes:
        notes.append(detail.detail)
    if output.status is PageStatus.SUCCESS:
        return replace(output, status=PageStatus.WARNING, audit_notes=notes)
    return replace(output, audit_notes=notes)


def _apply_math_font_unrecovered_guard(output: PageOutput, p) -> PageOutput:
    """#140: note a page whose math-font typesetting no retained recovery covers.

    Reports, does not demote. Measured trigger rate (`docs/log/2026-09-02_p4m-
    trigger-rates.md`, 23,190 pages): `has_math_font_typesetting` fires on
    36.1% of the free lane, ~15x the PUA class this ticket's accounting
    mirrors (2.4%), and an 8.0% slice of those pages (inline symbols in prose,
    no display equation) can never clear -- the region locator has nothing to
    find. Demoting page/document status the way `_apply_unresolved_math_guard`
    does would make that slice a permanent, unclearable AUDIT_FAILED and could
    plausibly dominate the bucket on regression-table-heavy corpora (Fed/ECB
    style). So this guard only appends the audit note; it never touches
    `output.status`. The event is still durable (sidecar, resume) and still
    surfaced (CLI, page note) -- reported and visible, not failing the
    document. Revisit if `trigger_rates.py` is extended to measure the
    clearable share (deferred, separate ticket).
    """
    from socr.math.accounting import math_font_unrecovered_detail

    detail = math_font_unrecovered_detail(
        has_math_font_typesetting=bool(getattr(p, "has_math_font_typesetting", False)),
        has_corrupt_math=bool(getattr(p, "has_corrupt_math", False)),
        has_unmapped_math_glyphs=bool(getattr(p, "has_unmapped_math_glyphs", False)),
        evidence=getattr(p, "equation_region_evidence", None),
    )
    if detail is None:
        return output
    notes = list(output.audit_notes or [])
    if detail.detail not in notes:
        notes.append(detail.detail)
    return replace(output, audit_notes=notes)


def _apply_native_paragraphs(
    output: PageOutput, p: PageState, vocabulary: NativeVocabulary | None
) -> PageOutput:
    """#1074: join the printed lines of native prose into paragraphs and split words.

    Last text-rewriting step of the chain, and BEFORE the #713 stamp that digests the
    shipped bytes. Native-text lanes only, never a failed-page marker. Moved earlier it
    would hide the spelled-out runs ``_apply_scanned_figure_guard`` fences (the e2e of
    #1030 fails). Every writer shares this seam, which keeps fragments, the final ``.md``,
    replay and resume byte-identical.
    """
    if (
        not output.text
        or not (output.engine or "").startswith(_NATIVE_TEXT_LANES)
        or is_page_failed_marker(output.text)
    ):
        return output
    text = reflow_native_prose(output.text, p.native_paragraphs, vocabulary)
    return output if text == output.text else replace(output, text=text)


def _apply_line_order_note(output: PageOutput, page_num: int) -> PageOutput:
    """#1374: record ``FLOOR_LINE_ORDER_NOTE`` on an output whose body is a line-order floor body.

    Derived from the shipped bytes (the notice line socr's floor writes under its banner), so
    a resume, an assemble re-finalize and the original run agree. Additive: it never clears.
    """
    if not has_line_order_notice(output.text or "", page_num):
        return output
    if FLOOR_LINE_ORDER_NOTE in (output.audit_notes or []):
        return output
    return replace(output, audit_notes=[*(output.audit_notes or []), FLOOR_LINE_ORDER_NOTE])


def _recovery_facts_of_saved_body(output: PageOutput, saved_text: str, page_num: int):
    """#1155 round 4 (Argon 2): the recovery facts belong to the BYTES that ship.

    ``_phase_assemble`` re-finalizes every page with ``saved_text`` (the fragment it
    already wrote), and selection is told its text will be overridden -- so the chart
    floor declines, the structure-class ending computes its ``prose_recovered`` from the
    bare whole-page marker it then builds, and the swap below replaces only the TEXT. The
    page's own sidecar was therefore rewritten at assemble with
    ``scanned_prose_recovered=False`` and ``audit_notes=[]`` over a body that visibly
    carries the recovery banner: the record contradicting the bytes it describes, on the
    last write of the run, which is the one a resume and the corpus read.

    So the facts are re-derived from the saved body, by the same evidence the ending and
    the restore path use -- ``_is_prose_recovery_body``, this module's own banner, which
    no model attempt can forge.

    ADDITIVE only: it records a recovery the bytes show and never clears one. The
    symmetric direction was written first, with a test arm for it, and a mutant that
    removed the clearing killed nothing -- because a stale TRUE cannot reach this seam by
    the path this ticket touches: a saved body forces ``text_will_be_overridden``, which
    makes the structure-class ending derive its flag from the bare marker, so the output
    arriving here already says False. Clearing is therefore an unexercised branch that
    REMOVES a disclosure, and this repo does not ship those. If a future ending sets the
    flag on a path the override does not suppress, that is the moment to add the other
    direction, with the arm that reaches it.
    """
    # ``not saved_text`` first: belt and braces only, and recorded as such -- a mutant
    # removing it kills no test, because the walk in ``_is_prose_recovery_body`` now
    # terminates on an empty body by itself. It stays because asking whether nothing is a
    # prose recovery is a question with no answer, not because it guards the hang.
    if not saved_text or not _is_prose_recovery_body(saved_text, page_num):
        return output
    if bool(getattr(output, "scanned_prose_recovered", False)):
        return output
    notes = [n for n in (output.audit_notes or []) if n != SCANNED_PROSE_RECOVERED_NOTE]
    notes.append(SCANNED_PROSE_RECOVERED_NOTE)
    return replace(output, scanned_prose_recovered=True, audit_notes=notes)


#: #1266 round 6: an image-only line that carries no number: an image embed (the leading ``!``
#: is required, a plain link is ordinary content), an alt text with no digit, and a target
#: inside the ``figures/`` directory, the only place socr writes crops and page images. A
#: socr-written ref whose alt text names a page or region number (``Failed table page 3``,
#: ``chart region 1``) is not matched here: the page's own ``d3_floor_png_ref`` is compared
#: by exact string, and a chart-region or description line reaches the saved body through
#: ``recertify_floor_body``, never through line-shape recognition.
_IMAGE_ONLY_LINE_RE = re.compile(r"!\[[^\]\d]*\]\(figures/[^)\s]+\)")


def _writer_bodies(page, page_num: int) -> tuple[str, ...]:
    """The bodies socr's post-selection writers produced from the page's current certified
    floor: all of them, in order, while the chain's base still equals that floor."""
    certified = getattr(page, "certified_floor_text", "")
    chain = getattr(page, "floor_writer_chain", ("", ()))
    if not (isinstance(certified, str) and certified and isinstance(chain, tuple)):
        return ()
    if len(chain) != 2 or not chain[0] or not isinstance(chain[1], tuple):
        return ()
    own_ref = getattr(page, "d3_floor_png_ref", "") or ""
    if not _same_body_modulo_marks(chain[0], certified, page_num, own_ref):
        return ()
    return chain[1]


def _certified_floor_bodies(page, page_num: int) -> list[str]:
    """The bodies a socr floor writer certified for *page*: the last fresh finalize's, and
    every body a post-selection writer produced from it (only while that base still equals
    the fresh floor, so a page that changed underneath it keeps nothing stale). All of them,
    not the last: assemble's crash handlers fall back to an earlier writer's output."""
    if page is None:
        return []
    certified = getattr(page, "certified_floor_text", "")
    bodies = [certified] if isinstance(certified, str) and certified else []
    return bodies + list(_writer_bodies(page, page_num)) if bodies else []


def recertify_floor_body(page, before: str, after: str, page_num: int) -> bool:
    """#1266 round 6: a socr writer changed a floor page's body after selection; carry the
    certificate over to the body it produced.

    Called only by socr's own post-selection writers (``_preserve_chart_regions``,
    ``_describe_crop_refs``). The page must already hold a certified floor body and the
    body the writer started from must be one of its certified bodies modulo marks; a page
    that holds no certificate, or whose input was already altered by something else, is not
    certified. Returns whether it re-certified.
    """
    bodies = _certified_floor_bodies(page, page_num)
    if not bodies or not after or after == before:
        return False
    own_ref = getattr(page, "d3_floor_png_ref", "") or ""
    if not any(_same_body_modulo_marks(before, b, page_num, own_ref) for b in bodies):
        return False
    kept = _writer_bodies(page, page_num)
    page.floor_writer_chain = (
        page.certified_floor_text,
        kept if after in kept else kept + (after,),
    )
    return True


def _same_body_modulo_marks(saved: str, selected: str, page_num: int, png_ref: str = "") -> bool:
    """#1266: is *saved* the *selected* body with only socr's own canonical mark lines added
    and socr's own #1074 re-flow applied?

    This page's canonical mark lines (``is_canonical_mark``) are dropped on both sides and
    the rest compared as a token sequence: finalization adds marks and re-flows line breaks
    (#1074 joins a paragraph's lines), and at a line-end hyphen it either drops the hyphen or
    keeps it inside the joined word (``native_paragraphs``). So a line-end ``x-`` is joined to
    the next line's first token, and a hyphen BETWEEN TWO LETTERS is ignored on both sides;
    nothing else is: a sign (``-0.4``), a digit, a word or its order must match.
    """
    import re

    letter_hyphen = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])")

    # The page's own image lines, by exact string: the embed ``d3_floor_png_ref`` and the
    # plain link the floor writes to the same file (``page_image_link``).
    own_image_lines = {x for x in (png_ref.strip(), page_image_link(png_ref)) if x}

    def _content(text: str) -> list[str]:
        toks: list[str] = []
        pending_join = False
        for ln in (text or "").splitlines():
            if not ln.strip() or is_canonical_mark(ln.strip(), page_num):
                continue
            # round 5: an image-only line carries no text and no number, and socr's own
            # writers drop phantom ones after finalize (``strip_phantom_images``), so it is
            # furniture here like a mark -- but only the page's own image ref (exact string)
            # or a digit-free ``![alt](figures/...)`` embed; a plain link is content.
            if ln.strip() in own_image_lines or _IMAGE_ONLY_LINE_RE.fullmatch(ln.strip()):
                continue
            words = ln.split()
            if pending_join and toks and words:
                toks[-1] = toks[-1] + words[0]
                words = words[1:]
            toks.extend(words)
            pending_join = bool(toks) and toks[-1].endswith("-") and toks[-1][:-1][-1:].isalpha()
        return [letter_hyphen.sub("", t) for t in toks]

    return _content(saved) == _content(selected)


SAVED_FLOOR_BODY_REJECTED = "floor_saved_body_rejected"


def _record_rejected_saved_body(state: DocumentState, page_num: int, saved_text: str) -> None:
    """#1266 round 6: a floor page refused its saved text and shipped the recomputed floor;
    say so once (no silent content loss). One event per page and rejected text, however many
    times finalize repeats; the event holds a digest, never the rejected text."""
    from socr.core.audit_log import AuditEvent

    digest = table_floor_digest_of(saved_text)
    for ev in state.events:
        if (
            getattr(ev, "kind", "") == SAVED_FLOOR_BODY_REJECTED
            and getattr(ev, "page_num", None) == page_num
            and (getattr(ev, "data", None) or {}).get("saved_digest") == digest
        ):
            return
    logger.warning(
        "p%d: the saved page text is not a body a floor writer certified; "
        "the recomputed floor shipped instead (a writer is missing its re-certification)",
        page_num,
    )
    state.events.append(
        AuditEvent(
            page_num=page_num,
            kind=SAVED_FLOOR_BODY_REJECTED,
            engine="",
            detail=(
                "the saved page text is not a body a floor writer certified; the recomputed "
                "floor body shipped instead"
            ),
            data={"saved_digest": digest},
        )
    )


def _is_bare_floor_body(text: str, page_num: int, png_ref: str) -> bool:
    """#1269: is ``text`` exactly the bare whole-page floor body?

    That body is the floor's own marker line (``d3_marker`` in
    ``table_floor_text_for_source``) and, when the page has one, its page-image line.
    socr's own canonical mark lines (guard and verdict marks) may sit around it.
    Anything else -- appended prose, a chart body -- is a different decision, and an
    abstention recorded for the bare body must not describe it.
    """
    d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
    kept = []
    for line in (ln.strip() for ln in text.splitlines()):
        if not line or (png_ref and line == png_ref.strip()):
            continue
        if line != d3_marker and is_canonical_mark(line, page_num):
            continue
        kept.append(line)
    return kept == [d3_marker]


def _apply_damaged_layer_guard(output: PageOutput, p) -> PageOutput:
    """#1306: no control byte ships, and a hidden footnote duplicate ships only if it is alone.

    Applies to every shipped text, whatever its engine and status (the native lane, a
    ``--native-only`` page, the native fallback, a chart page): a control byte is never content.
    Each C0 character except tab, LF and CR becomes U+FFFD, never nothing -- deleting it would
    turn ``\\x010.47`` (-0.47) into a clean ``0.47``. The page is marked by the verdict's
    ``control_bytes`` clause, which reads what this records on the page state.

    The hidden footnote wrapper is removed only from the layer's own text (a native-text
    winner), only when the page analysis shows the PDF does not paint it, and only when the
    page carries the printed note as a complete line; see
    ``damaged_layer.strip_hidden_footnotes``. Both are idempotent:
    a second pass over shipped text finds nothing, and then leaves the record of the first
    untouched, because the seam runs again at assemble over the text it already repaired.
    """
    from socr.core.damaged_layer import (
        FootnoteResult,
        replace_control_bytes,
        strip_hidden_footnotes,
    )

    text = output.text or ""
    if not text or is_page_failed_marker(text):
        return output
    repaired, controls = replace_control_bytes(text)
    # Only the layer's own text carries the wrapper, and only a page whose analysis read the
    # painted glyphs can show it is hidden. A model reading is never rewritten here.
    if engine_ships_native_text(output.engine):
        footnotes = strip_hidden_footnotes(repaired, getattr(p, "painted_layer_text", None))
    else:
        footnotes = FootnoteResult(repaired)
    if p is not None:
        # Written only when something was found: a pass over already-repaired text finds
        # nothing and must not erase what the pass that repaired it recorded.
        if controls:
            p.control_bytes_replaced = dict(controls)
        if footnotes.stripped:
            p.hidden_footnotes_stripped = [s.to_dict() for s in footnotes.stripped]
            p.hidden_footnote_words = footnotes.stripped_words
    if footnotes.text == text:
        return output
    return replace(output, text=footnotes.text)
