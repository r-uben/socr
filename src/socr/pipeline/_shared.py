"""Shared primitives of the pipeline: the logger, locks, small types and event constants.

W4-02 (T0): moved verbatim out of ``orchestrator.py`` so that code leaving the facade in
later tickets reads these from one place. ``orchestrator.py`` re-exports every name here.
The logger keeps the name ``socr.pipeline.orchestrator``, so log capture is unchanged.

No function here reads a name that tests rebind on ``socr.pipeline.orchestrator``.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from socr.core.manifest import PAGE_TIMING_EXCLUSIVE_KEYS
from socr.core.result import PageStatus
from socr.judge.table_verdict import (
    NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
    NATIVE_CELL_CHECK_CONTRADICTED_KIND,
    NATIVE_CELL_CHECK_SKIPPED_KIND,
    NATIVE_CELL_CHECK_VERIFIED_KIND,
    ROW_BINDING_EVENT_KINDS,
)
from socr.figures import figure_presence as _figure_presence
from socr.figures import unshipped_figures as _unshipped_figures

if TYPE_CHECKING:
    from socr.core.state import DocumentState


class _MaskUnavailable(Exception):
    """#1050 step 2 round 4: the native-text mask could not be built.

    The crop must NOT be read unmasked -- that is the duplication this mask
    closes -- so this degrades the region to step 1: picture and mark, no text.
    """


class _RecoveryBudgetSpent(Exception):
    """#1050 step 2 (item H): this page's crop-read budget is gone."""


def _is_timeout_error(exc: BaseException) -> bool:
    """True for a reader timeout, by TYPE first and only then by wording.

    #713's lesson: a reason string built by interpolating an arbitrary
    exception makes any message containing "timed out" look like a timeout.
    The type is checked first so a real ``TimeoutError`` always counts.
    """
    # ``ollama_utils.TotalDeadlineExceeded`` already subclasses ``TimeoutError``,
    # so the fail-fast from the outstanding-call guard lands here too (round 4,
    # Argon #4). What had to change was the ENGINE, which folded it into None.
    # Type only (round 6, repo soft 4). ``TotalDeadlineExceeded`` and the
    # wrapper in ``_uncovered_text_ask`` both subclass ``TimeoutError``, so the
    # wording fallback this used to carry could only ever fire on an exception
    # whose MESSAGE happened to say "timed out" -- #713's lesson, in miniature.
    return isinstance(exc, TimeoutError)


#: A picture link this feature placed, as ``uncovered_text_image_ref`` writes it.
_PLACED_IMAGE_RE = re.compile(r"^!\[Uncovered text page \d+ region \d+\]\(")


def _prior_recoveries(body: str, page_num: int, regions) -> dict:
    """What a previous apply already wrote for each region, by index.

    Round 5, item 5. ``_apply_text_coverage`` is byte-idempotent, but a second
    call re-read every crop and appended a second copy of every audit event.
    A region whose picture and block are already in the body is done.
    """
    from socr.core.text_coverage import uncovered_text_image_ref
    from socr.core.text_recovery import FIGURE_TEXT_PREFIX, PAGE_TEXT_PREFIX

    found: dict = {}
    # Round 7 added a ``claimed`` set so no paragraph could be taken twice.
    # REMOVED in round 8 as unreachable, not merely untested: a figure selects
    # the paragraph AFTER its picture and a prose region the one BEFORE its
    # own, so the only collision is ``pic_figure, block, pic_prose`` -- which
    # ``steals_next`` below already refuses. Enumerated over every arrangement
    # of two and three regions: zero collisions. An untestable guard hides
    # whether the rule above it is right, so it goes.
    # Round 7, item 2: split on blank lines AND on bare picture links. An
    # all-unread page joins its refs with a SINGLE newline (that is what makes
    # it byte-identical to step 1), so splitting on blank lines alone saw one
    # paragraph holding every ref, matched none of them, and a second apply
    # re-read every crop and doubled ``uncovered_text_unread``.
    paragraphs: list[str] = []
    for para in body.split("\n\n"):
        chunk: list[str] = []
        for line in para.split("\n"):
            if _PLACED_IMAGE_RE.match(line.strip()):
                if chunk:
                    paragraphs.append("\n".join(chunk).strip())
                    chunk = []
                paragraphs.append(line.strip())
            else:
                chunk.append(line)
        if chunk and "\n".join(chunk).strip():
            paragraphs.append("\n".join(chunk).strip())
    paragraphs = [para for para in paragraphs if para]
    for index, reg in enumerate(regions, start=1):
        ref = uncovered_text_image_ref(page_num, index)
        if ref not in paragraphs:
            continue
        at = paragraphs.index(ref)
        in_figure = reg.figure_pdf is not None or reg.kind == "raster"
        # Round 6, item 3: look where this region's block ACTUALLY goes. In a
        # figure the image leads and the words follow (at + 1); elsewhere the
        # words lead and the image follows (at - 1).
        #
        # Round 9: and the candidate must carry the MARK of that same kind.
        # Round 7's version asked whether the NEXT REGION was prose, which is
        # the wrong question twice over -- the paragraph after a picture
        # belongs to whoever wrote it, not to whoever comes next in the region
        # list, and the two orders can disagree. The block says which it is, so
        # ask the block.
        if in_figure:
            neighbour = [
                para
                for para in paragraphs[at + 1 : at + 2]
                if para.startswith("> " + FIGURE_TEXT_PREFIX)
            ]
        else:
            neighbour = [
                para for para in paragraphs[at - 1 : at] if para.startswith("> " + PAGE_TEXT_PREFIX)
            ]
        block = neighbour[0] if neighbour else None
        piece = None
        if block is not None:
            piece = (ref + "\n\n" + block) if in_figure else (block + "\n\n" + ref)
        found[index] = _RegionRecovery(
            image_ref=ref,
            anchor="",
            at_reading_order=False,
            piece=piece,
            merged_from=reg.merged_from,
        )
    return found


def _strip_coverage_decoration(body: str, page_num: int) -> str:
    """Remove whatever #1050 already wrote on this page body.

    The page mark, the region pictures and the recovered blocks. Native prose
    is untouched: only paragraphs that this feature itself emits are dropped,
    each matched whole. Round 4, item 8 -- ``_apply_text_coverage`` appended
    unconditionally, so applying twice duplicated the marker and the blocks.
    """
    from socr.core.manifest import coverage_parts

    parts = set(coverage_parts(body))
    if not parts:
        return body
    kept = [p for p in body.split("\n\n") if p.strip() not in parts]
    return "\n\n".join(kept).rstrip()


@dataclass(frozen=True)
class _RegionRecovery:
    """#1050 step 2: how one uncovered region ships.

    ``piece`` is ``None`` when nothing was read -- then the caller ships step
    1's picture link alone, unchanged. ``at_reading_order`` is True only for a
    region that is NOT inside a figure: those are substituted into the prose at
    ``anchor`` (2026-10-09 ruling), falling back to the page tail when the
    anchor cannot be found in the shipped body.
    """

    image_ref: str
    anchor: str
    at_reading_order: bool
    piece: str | None
    merged_from: int = 1


@dataclass(frozen=True)
class _AbandonedEscalation:
    """An escalation call released at its outer deadline whose worker may still run."""

    future: Any
    page_num: int
    started: float


#: #1361: the audit event of the paid-reading-after-table-withhold lane. One per page the lane
#: considered; ``data["outcome"]`` is one of ``PAID_AFTER_WITHHOLD_OUTCOMES``.
PAID_AFTER_TABLE_WITHHOLD_KIND = "paid_reading_after_table_withhold"
PAID_AFTER_WITHHOLD_OUTCOMES = (
    "accepted",
    "rejected_by_page_checks",
    "rejected_by_table_checks",
    "unavailable",
    "budget_exhausted",
)


#: #1187: re-exported from the lane's own module so the orchestrator, the replay allowlist,
#: the document note and the CLI line all read one definition.
UNSHIPPED_FIGURE_EVENT_KINDS: frozenset[str] = (
    _unshipped_figures.EVENT_KINDS | _figure_presence.PRESENCE_KINDS
)
#: The subset that means a figure this page names is preserved NOWHERE. #1276 adds the lost
#: native chart region and the unmatched model placeholder.
UNSHIPPED_FIGURE_MARKED_KINDS: frozenset[str] = (
    _unshipped_figures.MARKED_KINDS | _figure_presence.PRESENCE_MARKED_KINDS
)
UNSHIPPED_FIGURE_RENDERED_KIND = _unshipped_figures.RENDERED_KIND
UNSHIPPED_FIGURE_RENDER_FAILED_KIND = _unshipped_figures.RENDER_FAILED_KIND
#: #1225: marked like the others, but it names no figure, so the note and the CLI word it apart.
UNSHIPPED_FIGURE_CHART_SKELETON_KIND = _unshipped_figures.CHART_SKELETON_KIND
#: #1385: an uncaptioned chart's crop, and the same page when no crop could be saved.
UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND = _unshipped_figures.UNCAPTIONED_CROP_KIND
UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND = _unshipped_figures.UNCAPTIONED_CROP_LOST_KIND
#: The three ``PageState`` fields / sidecar keys this lane owns.
_UNSHIPPED_FIGURE_FIELDS = (
    "unshipped_figure_refs",
    "unshipped_figure_captions",
    "unshipped_figure_unlocated",
)
#: #1187 round 2: the outcome kind, persisted beside them so a resumed page's mark says what
#: happened to its figure rather than a default. A string, not a list, hence its own name.
_UNSHIPPED_FIGURE_KIND_FIELD = "unshipped_figure_kind"


def _latched_rung_kinds(state: "DocumentState", page_nums) -> list[str]:
    """The rung KINDS whose recovery could reopen these pages.

    Cold review round 1, finding 8. The page-level ``table_judge_retry_pending``
    boolean says only THAT something latched; ``table_judge_retry_rungs`` says
    WHICH. Reading only the boolean and then naming the adjudicator is wrong
    whenever the latch belongs to a reader: table A is withheld after a blind
    mismatch while table B on the same page could not reach ``gemini``, and the
    page reducer yields WITHHELD plus a ``gemini`` latch. Telling that user the
    adjudicator was unavailable sends them to fix the wrong provider.

    Returns [] when nothing latched, so callers can say nothing rather than
    guess. A latched page written before the kind list existed contributes no
    kind, which reads as "unspecified" rather than as a false name.
    """
    kinds: set[str] = set()
    for num in page_nums:
        ps = state.pages.get(num)
        if not getattr(ps, "table_judge_retry_pending", False):
            continue
        kinds.update(k for k in (getattr(ps, "table_judge_retry_rungs", []) or []) if k)
    return sorted(kinds)


def _native_contradiction_withheld_pages(state: "DocumentState") -> dict[int, list[str]]:
    """Pages withheld because the PDF's own text contradicts an unverified table.

    ``{page: sorted contradiction kinds}``, read from the ``table_ladder_withheld``
    events whose ``data["reason"]`` is ``native_contradiction``. Events (not a page
    field) because they are the record that survives a resume and reaches the
    sidecar, so the metadata note and the CLI line name the same pages the page
    sidecars do.
    """
    from socr.judge.table_verdict import REASON_NATIVE_CONTRADICTION, TABLE_LADDER_WITHHELD_KIND

    found: dict[int, set[str]] = {}
    for event in state.events:
        if getattr(event, "kind", "") != TABLE_LADDER_WITHHELD_KIND:
            continue
        data = event.data or {}
        if data.get("reason") != REASON_NATIVE_CONTRADICTION:
            continue
        found.setdefault(event.page_num, set()).update(
            c.get("kind", "") for c in data.get("contradictions", ()) if c.get("kind")
        )
    return {n: sorted(kinds) for n, kinds in found.items()}


def _row_binding_withheld_pages(state: "DocumentState") -> dict[int, list[str]]:
    """Pages with a table withheld because its row labels do not bind to the page's values (#1267).

    ``{page: table ids}``, read from the ``table_ladder_withheld`` events whose
    ``data["reason"]`` is ``row_binding_contradiction``: the record that survives a resume, so
    the metadata note and the CLI line name the same pages the sidecars do.
    """
    from socr.judge.table_verdict import (
        REASON_ROW_BINDING_CONTRADICTION,
        TABLE_LADDER_WITHHELD_KIND,
    )

    found: dict[int, list[str]] = {}
    for event in state.events:
        if getattr(event, "kind", "") != TABLE_LADDER_WITHHELD_KIND:
            continue
        data = event.data or {}
        if data.get("reason") == REASON_ROW_BINDING_CONTRADICTION:
            found.setdefault(event.page_num, []).append(str(data.get("table_id", "")))
    return found


class _PageStageClock:
    """Exclusive wall-clock accumulator for one agentic page (VI-B1).

    ``total`` is the independent page wall from construction to ``finalize``,
    not the sum of stage keys. Nested ``span`` children are subtracted from
    the parent so the exclusive keys can be compared to that wall (the 1 ms
    Done-when). A derived sum cannot show unattributed time, which is what
    "the 8 min has an owner" requires. ``ladder`` / ``adjudication`` nest
    under ``tables``; ``extract`` nests under ``route`` when ``run_provider``
    runs inside ``route_page``.
    """

    def __init__(self, now=time.perf_counter) -> None:
        self._now = now
        self._t0 = now()
        self.exclusive: dict[str, float] = dict.fromkeys(PAGE_TIMING_EXCLUSIVE_KEYS, 0.0)
        self._stack: list[tuple[str, float, list[float]]] = []

    @contextmanager
    def span(self, key: str):
        child_walls: list[float] = []
        t0 = self._now()
        self._stack.append((key, t0, child_walls))
        try:
            yield
        finally:
            wall = self._now() - t0
            self.exclusive[key] = self.exclusive.get(key, 0.0) + max(0.0, wall - sum(child_walls))
            self._stack.pop()
            if self._stack:
                self._stack[-1][2].append(wall)

    def add_exclusive(self, key: str, seconds: float) -> None:
        self.exclusive[key] = self.exclusive.get(key, 0.0) + max(0.0, seconds)

    def finalize(self) -> dict[str, float]:
        out = {key: float(self.exclusive.get(key, 0.0)) for key in PAGE_TIMING_EXCLUSIVE_KEYS}
        out["total"] = max(0.0, self._now() - self._t0)
        return out


#: #1027: the rejection reason kept per attempt in the page sidecar's ``attempts_summary``.
#: The full reason lives on the attempt in the audit log; the sidecar carries a compact
#: pointer, so a reasoning-heavy judge cannot bloat every page file.
ATTEMPT_SUMMARY_REASON_MAX_CHARS = 200


def _attempts_summary(ps) -> list[dict]:
    """#1027: compact per-rung attempt record for the page sidecar (additive; never read back)."""
    restored = getattr(ps, "attempts_summary_restored", None)
    if restored is not None and len(getattr(ps, "attempts", None) or []) <= 1:
        # A skipped page: nothing ran this time, keep the original record. #1156 Part B
        # round 3 (Argon P2-2): a record written before ``held_a_table`` existed is given
        # it from the one reading the resumed page still holds.
        attempts = getattr(ps, "attempts", None) or []
        if (
            getattr(ps, "prior_ocr_layer_suspect", False)
            and len(restored) == 1 == len(attempts)
            and isinstance(restored[0], dict)
            and "held_a_table" not in restored[0]
        ):
            from socr.core.manifest import reading_holds_a_table

            return [{**restored[0], "held_a_table": reading_holds_a_table(attempts[0])}]
        return restored
    out: list[dict] = []
    for a in getattr(ps, "attempts", None) or []:
        reason = " ".join(str(a.judge_reason or "").split())
        row: dict = {
            "engine": a.engine or "",
            "accepted": bool(a.audit_passed),
            "judge_outcome": a.judge_outcome or "",
            "rejection_reason": reason[:ATTEMPT_SUMMARY_REASON_MAX_CHARS],
        }
        ja = getattr(a, "judge_accepted", None)
        if ja is not None:
            row["judge_accepted"] = ja
        # #1156 Part B round 3 (Fable P1-2): the sidecar keeps no reading's text, and the
        # masked ending's gate asks whether a reading held a table -- so a re-finalisation
        # can only reproduce that answer if it is recorded here. Sparse, like the other
        # #1156 keys: on a page whose layer is under suspicion, so every other sidecar
        # keeps its bytes.
        if getattr(ps, "prior_ocr_layer_suspect", False):
            from socr.core.manifest import reading_holds_a_table

            row["held_a_table"] = reading_holds_a_table(a)
        out.append(row)
    return out


#: The facade's logger name, kept so log capture and filters are unchanged (W4-02).
logger = logging.getLogger("socr.pipeline.orchestrator")

#: #1282: the reason a row-binding record carries when its repair evidence was removed because the
#: repaired bytes did not ship (a table recorded UNVERIFIABLE only for its repair keeps that
#: outcome; it is never left without a reason).
POINT_REPAIR_NOT_SHIPPED = "point_repair_not_shipped"


class _PriorOcrLayerNotEvidenceError(Exception):
    """#1156: this page's text layer may not be read as evidence (see
    ``state.layer_is_admissible_evidence``). Raised so a caller's existing
    read-failure path handles the abstention, rather than growing a second one."""


# Provenance value recorded when no vision judge could be built and the page gate
# is the heuristic checker. A literal sentinel (not "") so the distinction between
# "heuristics judged this run" and "this field was never populated" survives into
# metadata.json and the run fingerprint (#133).
JUDGE_IDENTITY_HEURISTIC = "heuristic"

# Provenance value recorded when ``describe_figures`` is on but no caption
# engine (Ollama nor Gemini) is reachable. A literal sentinel (not "" or
# None) so "captions were attempted and produced none" survives into the run
# fingerprint distinguishably from the field's own None, which means
# "``describe_figures`` was off -- captions were never attempted" (#238).
# Same shape as ``JUDGE_IDENTITY_HEURISTIC``.
CAPTION_IDENTITY_NONE = "no-caption-engine"

#: The audit detail of a page that needed OCR and shipped its native text flagged. A
#: constant for the same reason as the one below.
NATIVE_FALLBACK_EVENT_DETAIL = (
    "structured/enhancement page did not ship a passing OCR "
    "result (OCR failed, was skipped, or ran under --native-only); "
    "native text shipped flagged"
)

#: #1156: the audit detail of a page whose text layer is an earlier OCR run. A constant
#: so ``pipeline.refinalize_prior_ocr`` writes the same event a fresh run does.
PRIOR_OCR_RETAINED_EVENT_DETAIL = (
    "this page's text layer is an EARLIER OCR run's reading, not "
    "the document's own characters (or the scan for that failed), and no "
    "independent reading has agreed with it; the page is marked unchecked "
    "(the mark names which reading shipped, #1262) and is never counted CHECKED"
)


#: #1251: guards every ``PageState.judge_calls`` list (appended by the judge, possibly on an
#: abandoned deadline worker's thread, and read by the sidecar writer) and the abandon flag below.
#: Re-entrant: the deadline path sets the flag and records its own row under one hold.
_JUDGE_CALLS_LOCK = threading.RLock()
#: #1251: the deadline worker thread's own token (``{"abandoned": bool}``), so a record made by a
#: worker whose caller has already given up on it is recognised as late.
_JUDGE_WORKER = threading.local()


class _LatchedDocMetadata:
    """``DocMetadata`` plus lane pending-retry latches on the root entry.

    ``DocMetadata.to_entry`` is a fixed contract shape and lane retry latches
    (equation lane, table judge ladder) are socr-side state, so they are
    layered on here rather than pushed into the contract. Passing this to
    ``RootIndex.record`` keeps that method the sole author of root
    metadata.json -- the PP-5 invariant -- while still committing the status
    and any latches in a single save (cold review round 3, finding 5).

    Everything other than ``to_entry`` delegates to the wrapped metadata.
    ``to_entry()`` merges ``pending`` into the entry. Values, not just flags:
    the table lane records WHICH rung kinds were unavailable (cold review
    round 3, finding 1), so the resume gate can ask about those rungs instead
    of about "some rung somewhere".
    """

    def __init__(self, meta, pending):
        self._meta = meta
        # Accepts either a mapping of key -> value, or a plain iterable of key
        # names for the flag-only lanes (the equation lane's original shape).
        if isinstance(pending, Mapping):
            self._pending = dict(pending)
        else:
            self._pending = {str(key): True for key in pending}

    def __getattr__(self, name):
        return getattr(self._meta, name)

    def to_entry(self) -> dict:
        entry = self._meta.to_entry()
        entry.update(self._pending)
        return entry


#: #1203: #1048's settling writes this onto the winner's ``judge_reason``, and from there
#: into the sidecar's ``attempts_summary``. On a page this PR withholds, the sentence is a
#: false statement about what shipped.
_SETTLED_TABLE_CLAIM_RE = re.compile(r"ladder exhausted; table shipped marked \w+ \(#1048\);?\s*")

#: #1203: a whole ``<table>`` element, for retaining one the house parser could not read.
_HTML_TABLE_ELEMENT_RE = re.compile(r"<table\b.*?</table\s*>", re.IGNORECASE | re.DOTALL)

#: #1203: the opening tag alone, for an element with no closing tag.
_HTML_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)


def _block_identity(grid_identity: str, source: str) -> tuple[str, str]:
    """What makes two retained table blocks the SAME reading (#1203).

    BOTH the parsed grid and the block's own normalised bytes, because
    ``table_grid_identity`` alone collapses readings that differ. ``_parse_grid`` drops a
    row whose populated cells are all ``-`` and a row that is entirely blank, so a rung
    that read a missing-data row as ``| - | - |`` and a rung that omitted the row
    altogether produce the identical grid (measured). Dropping one of those is the
    deletion this retention exists to stop, and keeping a near-duplicate costs nothing:
    this text is never shipped.
    """
    return (grid_identity, " ".join(source.split()))


def _table_blocks_for_retention(text: str) -> list[tuple[str, str]]:
    """``(identity, source)`` for every table block in ``text`` (#1203, Argon P0 round 5).

    Every form the scanned-table gate itself recognises, because the retention has to
    cover whatever that gate adjudicated: markdown pipe tables, read out of the text
    ``html_table_for_check`` converts, plus the raw ``<table>`` elements that conversion
    could not parse into rows.

    The identity is what dedup compares -- ``table_grid_identity`` is order-sensitive, so
    two rungs that disagree about a single cell or a row ORDER count as distinct readings
    and both are kept. When an unparsed ``<table>`` cannot be isolated as an element (no
    closing tag), the WHOLE text is retained under a synthetic identity: this text is
    never shipped, so retaining too much costs nothing and retaining too little is the
    deletion this helper exists to stop.
    """
    from socr.tables.reconcile import find_table_blocks, table_grid_identity
    from socr.tables.source_evidence import html_table_for_check

    as_markdown, html_unparsed = html_table_for_check(text or "")
    lines = as_markdown.splitlines()
    blocks = [
        (_block_identity(table_grid_identity(b.grid), src), src)
        for b, src in (
            (b, "\n".join(lines[b.start : b.end + 1])) for b in find_table_blocks(as_markdown)
        )
    ]
    if html_unparsed:
        raw = _HTML_TABLE_ELEMENT_RE.findall(as_markdown)
        if not raw:
            # No closing tag, so the element cannot be isolated. Take the tail from the
            # opening tag rather than the whole text: dumping the whole text re-appends
            # any table already captured above, so the same reading lands twice.
            opened = _HTML_TABLE_OPEN_RE.search(as_markdown)
            raw = [as_markdown[opened.start() :]] if opened else []
        blocks += [(_block_identity("", one), one) for one in raw]
    return blocks


def native_cell_check_event_kinds() -> frozenset[str]:
    """Terminal audit kinds emitted by ``_run_native_cell_binding_check``."""
    return frozenset(
        {
            NATIVE_CELL_CHECK_VERIFIED_KIND,
            NATIVE_CELL_CHECK_CONTRADICTED_KIND,
            NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
            NATIVE_CELL_CHECK_SKIPPED_KIND,
        }
    )


def row_binding_event_kinds() -> frozenset[str]:
    """Audit kinds emitted by ``_run_row_binding_check`` (#1267)."""
    return ROW_BINDING_EVENT_KINDS


def _paid_lane_called(state: DocumentState, page_num: int) -> bool:
    """Whether the #1361 lane sent this page to the paid reader (any outcome but budget)."""
    return any(
        e.page_num == page_num
        and e.kind == PAID_AFTER_TABLE_WITHHOLD_KIND
        and (e.data or {}).get("outcome") != "budget_exhausted"
        for e in state.events
    )


def _coverage_apply_status(bo):
    """Never raise ERROR / SKIPPED to WARNING. Only demote SUCCESS."""
    return PageStatus.WARNING if bo.status is PageStatus.SUCCESS else bo.status


def _page_total_cost(ps) -> float | None:
    """Read the page's recorded spend. A pure reader -- it derives nothing.

    Round 4 computed this by summing ``ps.attempts``, and round 5 showed why
    that cannot work: the list omits a refused GH-96 escalation candidate
    live, and resume rebuilds it as the single frozen winner, so the first
    resumed run's sidecar rewrite destroyed the very total it had restored
    and the second resume regained the rejected rung's budget.
    ``_add_page_cost`` records the fact instead; this reads it.
    """
    if ps is None:
        return None
    return getattr(ps, "page_cost_usd", None)
