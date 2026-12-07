"""Table judge gate, rung probing/breaker, row binding, cell adjudication, and point-repair mixin.

W4-05 (T2b): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

import functools
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from socr.core.providers import is_cloud_model, resolved_provenance
from socr.core.result import (
    JUDGE_OUTCOME_TIMEOUT,
    FailureMode,
    FigureInfo,
    PageStatus,
)
from socr.core.verdict import table_block_digest
from socr.judge.table_verdict import (
    RUNG_KIND_GEMINI,
    RUNG_KIND_OLLAMA,
    TABLE_POINT_REPAIRED_KIND,
    TABLE_ROW_BINDING_CONTRADICTED_KIND,
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
    rung_kind,
)
from socr.pipeline._console import console
from socr.pipeline._shared import (
    _JUDGE_CALLS_LOCK,
    JUDGE_IDENTITY_HEURISTIC,
    POINT_REPAIR_NOT_SHIPPED,
    logger,
)
from socr.pipeline.agentic import is_failed_candidate
from socr.tables.label_canonical import canonicalize_candidate

if TYPE_CHECKING:
    from socr.core.config import PipelineConfig
    from socr.core.manifest import FinalizedPageRecord
    from socr.core.providers import ProviderProfile
    from socr.core.result import PageOutput
    from socr.core.state import DocumentState, PageState
    from socr.tables.native_cell_check import NativeCellOutcome


def _under_page_ladder_budget(gate):
    """GH-974: run the table-judge gate under a fresh per-page wall-clock budget.

    A decorator, not a wrapper method, so ``UnifiedPipeline._run_table_judge_gate``
    stays the single name callers, tests and source-inspection pins already use.
    A fresh budget per page: an exhausted one never leaks into the next page.
    """

    @functools.wraps(gate)
    def _budgeted(self, state, page_num, ps, bo, rungs):
        from socr.core.audit_log import AuditEvent
        from socr.judge.ladder_budget import (
            TABLE_LADDER_BUDGET_EXHAUSTED_KIND,
            PageLadderBudget,
        )

        def _exhausted(message: str) -> None:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_LADDER_BUDGET_EXHAUSTED_KIND,
                    engine=bo.engine or "",
                    detail=message,
                )
            )
            if not self.config.quiet:
                console.print(f"  [yellow]p{page_num}: {message}[/yellow]")

        def _report(name: str, model: str, elapsed: float) -> None:
            logger.info("p%d table ladder %s (%s) %.1fs", page_num, name, model, elapsed)
            if not self.config.quiet:
                console.print(
                    f"  [dim]p{page_num}: table ladder {name} ({model or '-'}) {elapsed:.1f}s[/dim]"
                )

        self._ladder_budget = PageLadderBudget(
            self._page_ladder_budget_sec(rungs), on_exhausted=_exhausted, report=_report
        )
        try:
            return gate(self, state, page_num, ps, bo, rungs)
        finally:
            self._ladder_budget = None

    return _budgeted


class TableGateLaneMixin:
    """Table judge gate, rung lifecycle, row binding, cell adjudication, and point repairs."""

    if TYPE_CHECKING:
        TABLE_JUDGE_PROBEABLE_KINDS: tuple[str, ...]
        TABLE_JUDGE_RUNG_KINDS: tuple[str, ...]
        _JUDGE_MODEL_CANDIDATES: list[str]
        config: PipelineConfig
        _scan_root: Path | None
        _ladder_budget: Any
        _page_clock: Any
        _judge_model_cache: str | bool | None
        _judge_unavailable_reason: str | None
        _table_rung_available_cache: dict[str, bool]
        _table_rung_refused_this_run: set[str]
        _table_rung_refused_callables: list[Any]
        _table_rung_seen_callables: list[Any]
        _table_judge_gate_rungs: list[Any]
        _gemini_empty_retry_used: set[int]
        _gemini_empty_exhausted_pages: set[int]
        _gemini_transient_retried_pages: set[int]
        _gemini_quota_circuit_open: bool
        _gemini_circuit_skips: int
        _paid_gemini_pages_used: int
        _gemini_paid_disabled_reason: str | None

        def _address_adjudication_items(self, *args: Any, **kwargs: Any) -> Any: ...
        def _binding_evidence_for_witness(self, *args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def _ditto_unresolved_pages(records: list[Any]) -> list[int]: ...
        @staticmethod
        def _forget_point_repairs(ps: PageState, kept: dict[Any, Any]) -> None: ...
        @staticmethod
        def _label_unverified_pages(records: list[Any]) -> list[int]: ...
        @staticmethod
        def _load_page_judge_calls(
            pages_dir: Path,
            page_num: int,
            ref: object,
        ) -> tuple[list[dict[Any, Any]], dict[Any, Any] | None, dict[Any, Any] | None]: ...
        def _probe_judge_candidate(self, *args: Any, **kwargs: Any) -> Any: ...
        def _probe_backend_idle(self) -> bool: ...
        def _reconcile_chart_table_grids(
            self, state: DocumentState, page_num: int, bo: Any
        ) -> int: ...
        def _suppress_chart_table_skeletons(
            self, state: DocumentState, page_num: int, bo: Any
        ) -> int: ...
        def _probe_table_judge_rung_kind(self, *args: Any, **kwargs: Any) -> Any: ...
        def _record_page_judge_call(self, *args: Any, **kwargs: Any) -> Any: ...
        def _record_unresolved_binding_boundary(
            self, state: DocumentState, page_num: int, witness: Any, binding: Any
        ) -> None: ...
        def _render_adjudication_crop(self, *args: Any, **kwargs: Any) -> Path | None: ...
        def _render_d3_floor_png(self, *args: Any, **kwargs: Any) -> str: ...
        @staticmethod
        def _repairs_ship(*args: Any, **kwargs: Any) -> Any: ...
        def _resolve_table_guard_chain(self, *args: Any, **kwargs: Any) -> Any: ...
        def _run_fingerprint(self) -> str: ...
        @staticmethod
        def _shipped_repairs(*args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def _table_layer_is_evidence(*args: Any, **kwargs: Any) -> Any: ...
        def _table_page_needs_escalation(self, *args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def rollback_row_binding_page_state(*args: Any, **kwargs: Any) -> Any: ...

    def _build_table_judge_rungs(self) -> list:
        """Construct the ladder's rung sequence once per document.

        Returns ``[]`` when the ladder flag is off, when ``strict_local``
        is set, or when GH-154's ``zero_cap_pinned_forbids_cloud`` policy
        forbids it: both rungs are cloud (ollama-cloud, gemini CLI), so
        ``strict_local and table_judge_ladder`` makes every rung unavailable
        BEFORE the first call (G1's documented interaction) -- an empty rung
        list is the fail-open signal ``_run_table_judge_gate`` reads to
        UNVERIFY every witnessed table on this run without ever attempting
        cloud egress, rather than constructing a rung that would immediately
        refuse. A separate method (not inlined in ``_phase_agentic``) so
        tests can override it to inject fake ``RungCallable``s without a
        live ollama daemon or a ``gemini`` binary on disk.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        if (
            not self.config.table_judge_ladder
            or self.config.strict_local
            or zero_cap_pinned_forbids_cloud(self.config)
        ):
            return []

        from socr.judge.table_rung_gemini import make_gemini_rung
        from socr.judge.table_rung_ollama import build_ollama_rung

        return [
            build_ollama_rung(
                self.config.table_judge_rung1_model,
                self.config.table_judge_rung1_host,
                self.config.table_judge_timeout_sec,
            ),
            make_gemini_rung(self.config),
        ]

    def _table_judge_rung_available_now(self, rung_kinds: list[str] | None = None) -> bool:
        """Whether a table-judge rung worth retrying is attemptable now.

        Cold review round 2, finding 1: the gate's notion of reachability and
        the rungs' notion of "unavailable" must be the SAME notion, or this
        function authorizes a state transition its own evidence cannot
        support. It used to answer True on ``shutil.which`` alone and on a
        bare ``/api/tags`` liveness ping -- both of which say yes to a rung
        that is guaranteed to fail again.

        Cold review round 3, finding 1: and it must be asked about the RIGHT
        rung. ``rung_kinds`` names the kinds the latch recorded as unavailable;
        only those are asked. Empty or None means the record does not say, and
        the question widens to "any rung", which is what an entry written
        before the rung list existed deserves.

        Each rung kind owns one cheap, no-model reachability function:

        * ``ollama`` -- daemon up AND the configured judge model actually pulled.
        * ``gemini`` -- on PATH AND a trivial no-model health invocation succeeds.
        * ``adjudicator`` -- daemon up AND the configured ADJUDICATOR model
          pulled. Its own model, on its own host field: the adjudicator shares
          a transport with reader rung 1 but not a model, so rung 1 being
          reachable is no evidence at all about it (cold review round 1,
          finding 2).

        Both rungs are cloud rungs, so the ladder, ``strict_local``, and
        GH-154's zero-cap-pinned gates are all checked before touching either
        external seam.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        if (
            not self.config.table_judge_ladder
            or self.config.strict_local
            or zero_cap_pinned_forbids_cloud(self.config)
        ):
            return False

        kinds = [k for k in (rung_kinds or []) if k]
        # GH-554: a kind with no probe of its own -- the ``"unknown"`` the
        # whole-ladder guard synthesizes, or an injected test rung -- can never
        # be shown reachable. Keeping it as the ONLY question is not the
        # conservative reading it looks like: it latches the skip permanently
        # shut, even when every real rung is back. Such a record says no more
        # than an empty one does, so it widens the same way. A record that also
        # names a real kind keeps that kind alone -- the unknown adds no
        # information, the real kind does.
        probeable = [k for k in kinds if k in self.TABLE_JUDGE_PROBEABLE_KINDS]
        kinds = probeable or list(self.TABLE_JUDGE_RUNG_KINDS)
        return any(self._table_judge_rung_kind_available_now(kind) for kind in kinds)

    def _table_judge_rung_kind_available_now(self, kind: str) -> bool:
        """Reachability of ONE rung kind, probed at most once per run.

        The resume gate asks per file and the batch pre-gate per candidate: a
        subprocess health check plus an HTTP model listing must not be paid per
        document. The cache is cleared at every public run boundary
        (``process`` / ``process_batch``), never at construction only, so a
        long-lived pipeline object cannot carry a stale "unreachable" from one
        run into the next (cold review round 3, new finding 1).
        """
        if kind in self._table_rung_refused_this_run:
            # Cold review round 3, new finding 2: this rung already refused us
            # for a recognised external reason on a REAL call in this run. It
            # will refuse the next table identically, so the rest of the run
            # treats it as unreachable. The page latch still persists, so a
            # LATER run retries it.
            return False
        cached = self._table_rung_available_cache.get(kind)
        if cached is None:
            cached = self._probe_table_judge_rung_kind(kind)
            self._table_rung_available_cache[kind] = cached
        return cached

    def _reset_table_judge_rung_probes(self) -> None:
        """Start a fresh reachability epoch for one public run.

        Cold review round 3, new finding 1. ``process_batch`` is ONE run: it
        resets once and its nested ``process`` calls do not reset again, so the
        pre-gate's answer and the per-file answers agree for the whole batch.
        A bare ``process`` call is its own run and resets on entry.
        """
        self._table_rung_available_cache = {}
        self._table_rung_refused_this_run = set()
        self._table_rung_refused_callables = []
        self._table_rung_seen_callables = []
        self._paid_gemini_pages_used = 0
        self._gemini_quota_circuit_open = False
        self._gemini_paid_disabled_reason = None
        self._gemini_circuit_skips = 0
        self._gemini_transient_retried_pages = set()
        self._gemini_empty_retry_used = set()
        self._gemini_empty_exhausted_pages = set()

    def _executing_identity(self, rr, executed_rungs: list, index: int) -> str:
        """Who actually ran this rung result. Identity first, position last.

        Resolution order (cold review round 5):

        1. The tag the rung callable carries (``executing``), matched to the
           callable that produced THIS result -- ``run_table_ladder`` appends
           one result per call, in order, so within the list actually executed
           the index is a true identity. That list is not the configured
           ladder once the breaker has filtered it.
        2. The rung KIND, mapped to the configured identity for that kind.
           This covers a synthesized refused result, which had no executor.
        3. The callable's position in the list handed to the gate, which is the
           historical rule and stays correct for an unfiltered ladder of rungs
           that do not advertise themselves.

        An unrecognised rung with no tag and no position resolves to "" rather
        than borrowing a configured identity it never had.
        """
        if index < len(executed_rungs):
            tagged = getattr(executed_rungs[index], "executing", "") or ""
            if tagged:
                return tagged

        kind = rung_kind(rr.rung or "")
        if kind == RUNG_KIND_OLLAMA:
            return self.config.table_judge_rung1_model
        if kind == RUNG_KIND_GEMINI:
            return self.config.table_judge_rung2_binary

        if index < len(executed_rungs):
            configured = self._table_judge_rung_position(executed_rungs[index])
            if configured == 0:
                return self.config.table_judge_rung1_model
            if configured == 1:
                return self.config.table_judge_rung2_binary
        return ""

    def _table_judge_rung_position(self, rung) -> int:
        """The callable's index in the rung list this gate call was given.

        Set for the duration of one ``_run_table_judge_gate`` call; -1 when the
        callable is not one of them.
        """
        for position, candidate in enumerate(self._table_judge_gate_rungs):
            if candidate is rung:
                return position
        return -1

    def _table_rung_callable_refused(self, rung) -> bool:
        """Whether this rung callable is off the table for the rest of this run.

        Cold review round 5. Two questions, answered in order:

        1. **Identity.** Did THIS object refuse us? Authoritative, and the only
           thing that can distinguish two same-kind callables.
        2. **Identity again, the other way.** Have we already called this object
           without a refusal? Then it is fine, whatever its kind. This is what
           keeps a healthy sibling alive when a same-kind neighbour refused.
        3. **Kind.** An object we have never called, of a kind that refused us
           earlier in this run, is the SAME rung rebuilt -- which is exactly
           what ``_build_table_judge_rungs`` does for every document in a
           batch. Calling it again re-pays the refusal we already know about.
        """
        if any(rung is refused for refused in self._table_rung_refused_callables):
            return True
        if any(rung is seen for seen in self._table_rung_seen_callables):
            return False
        kind = getattr(rung, "rung_kind", "") or ""
        return bool(kind) and kind in self._table_rung_refused_this_run

    def _live_table_judge_rungs(self, rungs) -> list:
        """The rungs still worth calling on THIS page.

        Cold review round 4, item 6. The per-run breaker used to live only in
        the reachability seam, which is a resume decision -- so within one run
        every remaining page still called the rung that had already refused
        page 1. Filtering here is what actually stops the amplification.
        """
        if not self._table_rung_refused_this_run and not self._table_rung_refused_callables:
            return list(rungs)
        return [rung for rung in rungs if not self._table_rung_callable_refused(rung)]

    def _record_table_rung_refusals(self, rungs_used, result) -> None:
        """Record refusals from ONE ladder run, by kind and by callable identity.

        ``run_table_ladder`` calls ``rungs_used`` in order and appends one
        result per call, so ``rung_results[i]`` came from ``rungs_used[i]``.
        That positional correspondence is the only reliable way back from a
        result to the object that produced it.
        """
        for index, rr in enumerate(getattr(result, "rung_results", []) or []):
            if index >= len(rungs_used):
                continue
            rung = rungs_used[index]
            if getattr(rr, "refusal", False):
                if not any(rung is refused for refused in self._table_rung_refused_callables):
                    self._table_rung_refused_callables.append(rung)
            elif not any(rung is seen for seen in self._table_rung_seen_callables):
                self._table_rung_seen_callables.append(rung)
        self._note_table_rung_refusals([result])

    def _refused_ladder_result(self, table_id: str):
        """The terminal for a table whose whole ladder is refused this run.

        Not the same thing as the empty-rung (strict_local / configured-off)
        terminal, which is settled by configuration and must not latch. This
        one IS transient: the synthesized results name the refused kinds so the
        page latches and a LATER run retries them.
        """
        from socr.judge.table_ladder import TableLadderOutcome, TableLadderResult
        from socr.judge.table_verdict import RungResult

        return TableLadderResult(
            table_id=table_id,
            outcome=TableLadderOutcome.UNVERIFIED,
            rung_results=[
                RungResult(
                    rung=kind,
                    ok=False,
                    error="rung refused earlier in this run; not called again",
                    unavailable=True,
                    refusal=True,
                )
                for kind in sorted(self._table_rung_refused_this_run)
            ],
        )

    def _note_table_rung_refusals(self, table_results) -> None:
        """Trip the per-run breaker for any rung that refused us on a real call.

        Cold review round 3, new finding 2. A quota or credential refusal is
        not a per-table fact: the next table in this run gets the same answer.
        Without this, a batch pre-gate can admit every latched document and
        every table in every one of them pays the same refused call -- the exact
        cost amplification the latch was added to prevent.
        """
        for result in table_results or []:
            for rr in result.rung_results:
                if getattr(rr, "refusal", False):
                    kind = rung_kind(rr.rung)
                    if kind not in self._table_rung_refused_this_run:
                        logger.info(
                            "table judge rung %r refused (%s); not retried again this run",
                            kind,
                            rr.error,
                        )
                    self._table_rung_refused_this_run.add(kind)

    def _record_candidate_row_normalization(
        self, state: DocumentState, page_num: int, witness, binding
    ) -> None:
        """Surface #601 spacer drops and #624b wrapped-label merges.

        ``binding.binding.parse_grid`` normalises the candidate grid before
        ``bind()`` ever sees it (dropping a value-less layout row, merging a
        wrapped label onto the data row below it) -- silently, from the
        binder's point of view, which is the point: the binder must compare
        real rows and real labels. But a silent row-count change is exactly
        the failure mode this repo's "no silent content loss" rule forbids
        (CLAUDE.md), so both normalisations are recorded here as one
        ``AuditEvent`` each, per table, per binding attempt that actually
        parsed a grid.
        """
        from socr.core.audit_log import AuditEvent
        from socr.judge.table_verdict import (
            TABLE_SPACER_ROWS_DROPPED_KIND,
            TABLE_WRAPPED_LABEL_MERGED_KIND,
        )
        from socr.tables.binding import BindingResult

        if not isinstance(binding, BindingResult):
            return

        table_id = witness.table_id
        if binding.candidate_spacer_rows_dropped:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_SPACER_ROWS_DROPPED_KIND,
                    detail=(
                        f"table {table_id}: dropped "
                        f"{binding.candidate_spacer_rows_dropped} empty-label/"
                        "empty-value candidate row(s) as layout before binding"
                    ),
                    data={
                        "table_id": table_id,
                        "count": binding.candidate_spacer_rows_dropped,
                    },
                )
            )
        if binding.candidate_wrapped_label_merges:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_WRAPPED_LABEL_MERGED_KIND,
                    detail=(
                        f"table {table_id}: merged "
                        f"{len(binding.candidate_wrapped_label_merges)} wrapped "
                        "label-only row(s) onto the data row below"
                    ),
                    data={
                        "table_id": table_id,
                        "count": len(binding.candidate_wrapped_label_merges),
                        "merged_labels": list(binding.candidate_wrapped_label_merges),
                    },
                )
            )

    def _apply_native_cell_check_demotion(
        self,
        ps: PageState,
        bo: PageOutput,
        worst: "NativeCellOutcome",
    ) -> None:
        from socr.tables.native_cell_check import NativeCellOutcome as _NativeCellOutcome

        if not self.config.native_cell_gating:
            return
        if worst not in (_NativeCellOutcome.CONTRADICTED, _NativeCellOutcome.AMBIGUOUS):
            return
        if ps.table_ladder_disposition not in (
            FailureMode.TABLE_REJECTED,
            FailureMode.TABLE_WITHHELD,
        ):
            ps.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED
        if bo.status == PageStatus.SUCCESS:
            bo.status = PageStatus.WARNING
        if not bo.failure_mode:
            bo.failure_mode = FailureMode.TABLE_UNVERIFIED
        ps.unchecked_table_kind = "unverified"

    def _apply_row_binding_policy(
        self, ps: PageState, bo: PageOutput, *, contradicted: bool, unverifiable: bool
    ) -> None:
        """What a row-binding outcome does to the page.  The ONE place the policy lives (#1267).

        Owner ruling 2026-11-05.  CONTRADICTED: the page is WITHHELD through the existing machinery
        (disposition ``TABLE_WITHHELD``; ``manifest._apply_ladder_disposition_guard`` ships
        ``withheld_table_floor_text``, so no table on the page ships: #1266's accepted B1 cost).
        UNVERIFIABLE: MARKED, exactly like
        ``_apply_native_cell_check_demotion`` but not gated by ``native_cell_gating``:
        TABLE_UNVERIFIED unless already REJECTED/WITHHELD, SUCCESS to WARNING, failure mode
        TABLE_UNVERIFIED if empty, and the unverified mark (written by the finalizer seam,
        ``manifest._apply_unverified_table_mark``).  Never CHECKED.

        Merge gate (Fable P2): ``row_binding_mark_only`` records that nothing else had made the
        page unverified, so the finalizer marks only the unverifiable tables and leaves the bound
        siblings unmarked.  ``unchecked_table_kind`` is still set: it carries the page-level
        "page unchecked" line, which without it is replaced by the generic canonical line whose
        reason ("the table ladder ran out of witnesses") is not what happened here.
        """
        if unverifiable:
            ps.row_binding_mark_only = not (
                ps.unchecked_table_kind
                or ps.table_ladder_disposition is FailureMode.TABLE_UNVERIFIED
                or bo.failure_mode is FailureMode.TABLE_UNVERIFIED
            )
        if contradicted:
            ps.table_ladder_disposition = FailureMode.TABLE_WITHHELD
        if not unverifiable:
            return
        if ps.table_ladder_disposition not in (
            FailureMode.TABLE_REJECTED,
            FailureMode.TABLE_WITHHELD,
        ):
            ps.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED
        if bo.status == PageStatus.SUCCESS:
            bo.status = PageStatus.WARNING
        if not bo.failure_mode:
            bo.failure_mode = FailureMode.TABLE_UNVERIFIED
        ps.unchecked_table_kind = "unverified"

    def _row_binding_applies(self, ps: PageState, out: PageOutput | None, page=None) -> bool:
        """``tables.row_binding_check.layer_can_judge_tables`` under this run's config: the ONE
        predicate the check (#1267), the repair (#1282) and the offline tool share."""
        from socr.tables.row_binding_check import layer_can_judge_tables

        return layer_can_judge_tables(ps, out, page, native_only=bool(self.config.native_only))

    def _repair_dropped_points(
        self, state: DocumentState, page_num: int, ps: PageState, bo: PageOutput | None
    ) -> int:
        """#1282: restore decimal points the model dropped AND minus signs it flipped (added or
        removed), from the page's own text layer; each repaired cell records its ``kind``
        (``"point"`` or ``"sign"``).

        Runs once per page, BEFORE ``finalized_page_record``, on the winning output's text, under
        ``_row_binding_applies`` (the check's own guards).  Transform once, from source, before
        marks: the verdict and the row-binding check then see the repaired bytes.  A CONTRADICTED
        table is never repaired (``propose_point_repairs``).  Returns the number of cells changed.
        A failure of the step leaves the text as the model wrote it (the check then marks it, as it
        did before) and is logged.

        The events are only BUFFERED (``ps.point_repair_events``): whether ``bo`` ships is decided
        later, by selectors this method must not re-list.  ``_commit_point_repairs`` records them
        once the page's final output is settled, for the repairs that output carries."""
        ps.point_repairs = {}
        ps.point_repair_events = []
        if not self._row_binding_applies(ps, bo):
            return 0
        from socr.core.audit_log import AuditEvent
        from socr.tables.reconcile import find_table_blocks

        blocks = find_table_blocks(bo.text)
        if not blocks:
            return 0
        try:
            from socr.core.pdf import open_pdf
            from socr.tables.locate import locate_tables
            from socr.tables.row_binding_check import (
                propose_page_point_repairs,
                repair_event_detail,
                repair_row_dict,
            )

            with open_pdf(state.handle.path) as doc:
                if page_num < 1 or page_num > doc.page_count or doc[page_num - 1] is None:
                    return 0
                page = doc[page_num - 1]
                if not self._row_binding_applies(ps, bo, page):
                    return 0
                regions = [tuple(b.bbox) for b in locate_tables(page)] or None
                repaired_text, repaired, _refused = propose_page_point_repairs(
                    page, bo.text, regions
                )
        except Exception as exc:
            logger.warning(
                "point repair failed on p%d (%s: %s); the page is left as read",
                page_num,
                type(exc).__name__,
                exc,
            )
            return 0
        if not repaired or repaired_text == bo.text:
            return 0
        text_lines = repaired_text.splitlines()
        cells = 0
        for table_index, reps in repaired:
            table_id = f"p{page_num}-t{table_index}"
            start = blocks[table_index].start
            rows = [repair_row_dict(r, text_lines[start + r.md_line]) for r in reps]
            ps.point_repairs[table_id] = rows
            cells += len(rows)
            ps.point_repair_events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_POINT_REPAIRED_KIND,
                    engine=bo.engine or "",
                    detail=repair_event_detail(table_id, rows),
                    data={"table_id": table_id, "rows": rows},
                )
            )
        bo.text = repaired_text
        # The provenance link: THIS reading's bytes were repaired.  What ships is judged by it
        # (``_repairs_ship``), never by whether some reading prints the same row.
        bo.point_repaired = True
        return cells

    def _commit_point_repairs(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        shipped: PageOutput | None,
        bo: PageOutput,
        pre_repair_text: str,
    ) -> int:
        """#1282: record the repairs the page's FINAL output carries, drop the rest.

        Called once, after the row-binding policy and the last ``finalized_page_record`` of the
        page, before the fragment flush.  A repair counts only when *shipped* descends from the
        repaired reading AND every ``row_after`` of its table is a line of the same-index table
        block (``_repairs_ship``); a page that ships native text, a floor, a withheld-table
        marker or an older attempt carries none, so its buffered events and its
        ``row_binding[...]["repairs"]`` evidence go.  Returns the repairs kept."""
        pending, ps.point_repair_events = list(ps.point_repair_events), []
        if not ps.point_repairs and not pending:
            return 0
        kept = self._shipped_repairs(ps, shipped)
        _repaired_tables = list(ps.point_repairs)
        self._forget_point_repairs(ps, kept)
        if not kept:
            # #1300: no repair of the page is kept, so the reading goes back to what the model
            # wrote (as ``_abandon_point_repairs``): a repaired cell must never ship, on any
            # later path (assemble), without its record.
            if getattr(bo, "point_repaired", False):
                bo.text = pre_repair_text
                bo.point_repaired = False
                # When the output that shipped descended from the repaired reading, every record
                # of a repaired table described the repaired bytes, which no longer ship: none
                # of them may stay BOUND.  An older attempt that wins was never repaired; its
                # records stand.
                from socr.tables.row_binding_check import TableOutcome

                for table_id in (
                    _repaired_tables if getattr(shipped, "point_repaired", False) else ()
                ):
                    record = ps.row_binding.get(table_id)
                    if isinstance(record, dict):
                        record["outcome"] = TableOutcome.UNVERIFIABLE.value
                        record["error"] = POINT_REPAIR_NOT_SHIPPED
                        # the page flags the row-binding mark is drawn from must agree with the
                        # record: a table the record calls UNVERIFIABLE is marked.  The policy
                        # runs once per page (its mark-only reading depends on what was set
                        # before it), so it runs here only for the page's first such table.
                        try:
                            table_index = int(table_id.rsplit("-t", 1)[1])
                        except (IndexError, ValueError):
                            continue
                        if table_index in ps.row_binding_unverifiable_tables:
                            continue
                        first = not ps.row_binding_unverifiable_tables
                        ps.row_binding_unverifiable_tables.append(table_index)
                        if first:
                            self._apply_row_binding_policy(
                                ps, bo, contradicted=False, unverifiable=True
                            )
        for ev in pending:
            if (ev.data or {}).get("table_id") in kept:
                state.events.append(ev)
        return sum(len(r) for r in kept.values())

    def _abandon_point_repairs(
        self, ps: PageState, bo: PageOutput | None, pre_repair_text: str
    ) -> None:
        """#1282: the page's step failed before its repairs were committed.  The repaired bytes
        would ship with no record, so the reading goes back to what the model wrote and every
        buffer and piece of evidence goes with it."""
        if bo is not None and getattr(bo, "point_repaired", False):
            bo.text = pre_repair_text
            bo.point_repaired = False
        ps.point_repair_events = []
        self._forget_point_repairs(ps, {})

    def _reconcile_point_repairs(
        self, state: DocumentState, records: list[FinalizedPageRecord]
    ) -> None:
        """#1282: at assemble, the records are recomputed (``finalized_page_records``) and a page
        can come out different from what its loop committed against -- a figure description
        introduced a malformed table and the page became TABLE_EMISSION_INVALID.  Remove the
        committed events and evidence of every repair the authoritative record does not carry.
        Only pages processed in this run have ``ps.point_repairs`` (a resumed page restores its
        evidence from its sidecar and is not touched)."""
        for rec in records:
            page_num = rec.output.page_num
            ps = state.pages.get(page_num)
            if ps is None or not ps.point_repairs:
                continue
            kept = self._shipped_repairs(ps, rec.output)
            if len(kept) == len(ps.point_repairs):
                continue
            state.events = [
                ev
                for ev in state.events
                if not (
                    ev.page_num == page_num
                    and ev.kind == TABLE_POINT_REPAIRED_KIND
                    and (ev.data or {}).get("table_id") not in kept
                )
            ]
            self._forget_point_repairs(ps, kept)

    def _run_row_binding_check(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
        shipped: PageOutput | None = None,
    ) -> bool:
        """#1267: does each shipped row's label sit on the text-layer line that prints its values?

        *shipped* is the finalized output whose table text ships (default: *bo*); the verdict
        describes exactly that text.  Returns True when the page's state was changed (a table
        withheld or the page marked).

        Model output with table blocks, not a native/chart/failed candidate, on an admissible layer
        of a born-digital page or of a page refused for spacing alone that
        ``BornDigitalDetector.refused_layer_can_judge`` admits.  Words are rotated into the
        reading frame inside ``tables.row_binding_check``.  Records ``ps.row_binding`` for every
        table and one audit event per NON-BOUND table; the page policy is
        ``_apply_row_binding_policy``.  A failure of the check itself is recorded as an
        unverifiable event with the error, never swallowed.
        """
        # Merge gate (Fable P2): cleared before every guard, so no earlier verdict outlives a
        # call that returns without checking.
        self.rollback_row_binding_page_state(state, page_num, ps)
        out = shipped if shipped is not None else bo
        if not self._row_binding_applies(ps, out):
            return False
        from socr.core.audit_log import AuditEvent
        from socr.tables.reconcile import find_table_blocks
        from socr.tables.row_binding_check import (
            TableOutcome,
            check_page_row_binding,
            effective_outcome,
            row_evidence_dicts,
            table_payload,
        )

        blocks = find_table_blocks(out.text)
        if not blocks:
            return False
        _out_lines = out.text.splitlines()

        def _valid_repairs(table_index: int) -> list[dict] | None:
            """#1282: the cells restored in this table, if the table that ships still carries
            them.  The output must descend from the repaired reading (identity), and the rows are
            matched inside THIS table's block (by its index), by content: the marks the
            finalizer puts above the body shift line numbers, and another table of the page must
            never vouch for this one."""
            reps = ps.point_repairs.get(f"p{page_num}-t{table_index}")
            if not reps or table_index >= len(blocks):
                return None
            _b = blocks[table_index]
            block_lines = _out_lines[_b.start : _b.end + 1]
            return reps if self._repairs_ship(reps, out, block_lines) else None

        def _record(table_index: int, outcome: str, rows: list[dict], error: str = "") -> None:
            table_id = f"p{page_num}-t{table_index}"
            payload = table_payload(
                page_num,
                table_index,
                outcome,
                rows,
                error,
                table_sha=table_block_digest(out.text, table_index),
            )
            counts = payload["counts"]
            _repairs = _valid_repairs(table_index)
            if _repairs and outcome != TableOutcome.CONTRADICTED.value:
                payload["repairs"] = _repairs
            if outcome == TableOutcome.CONTRADICTED.value:
                # The model's table is withheld, not lost: it stays in the sidecar, unshipped,
                # beside the evidence, for the re-read that follows.
                _b = blocks[table_index]
                payload["withheld_markdown"] = "\n".join(_out_lines[_b.start : _b.end + 1])
            ps.row_binding[table_id] = payload
            if outcome == TableOutcome.BOUND.value:
                return
            kind = (
                TABLE_ROW_BINDING_CONTRADICTED_KIND
                if outcome == TableOutcome.CONTRADICTED.value
                else TABLE_ROW_BINDING_UNVERIFIABLE_KIND
            )
            detail = (
                f"table {table_id}: row labels do not bind to the page's text-layer values "
                f"({', '.join(f'{n} {v}' for v, n in sorted(counts.items()))})"
                if kind == TABLE_ROW_BINDING_CONTRADICTED_KIND
                else f"table {table_id}: row binding unverifiable on the text layer"
                + (f" ({error})" if error else "")
            )
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=kind,
                    engine=out.engine or "",
                    detail=detail,
                    data=payload,
                )
            )
            if kind == TABLE_ROW_BINDING_CONTRADICTED_KIND:
                ps.row_binding_contradicted_tables.append(table_index)
                from socr.judge.table_verdict import (
                    REASON_ROW_BINDING_CONTRADICTION,
                    TABLE_LADDER_WITHHELD_KIND,
                )

                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=TABLE_LADDER_WITHHELD_KIND,
                        engine=out.engine or "",
                        detail=(
                            f"table {table_id} WITHHELD: its row labels do not bind to the values "
                            "on the page's text layer "
                            f"({', '.join(f'{n} {v}' for v, n in sorted(counts.items()))}) "
                            "-- no table bytes ship for this table"
                        ),
                        data={
                            "table_id": table_id,
                            "reason": REASON_ROW_BINDING_CONTRADICTION,
                            "rows": rows,
                            "withheld_markdown": payload["withheld_markdown"],
                            "rung_trail": [],
                            "witness_scope": "none",
                        },
                    )
                )
            else:
                ps.row_binding_unverifiable_tables.append(table_index)

        worst = TableOutcome.BOUND.value
        try:
            from socr.core.pdf import open_pdf
            from socr.tables.locate import locate_tables

            with open_pdf(state.handle.path) as doc:
                if page_num < 1 or page_num > doc.page_count or doc[page_num - 1] is None:
                    raise LookupError("pdf_page_unavailable")
                page = doc[page_num - 1]
                # The classifier also refuses real layers as excessively spaced (9 of the 35
                # convicted held-out pages). Every other refusal doubts the layer's characters.
                if not self._row_binding_applies(ps, out, page):
                    return False
                ps.row_binding_table_count = len(blocks)
                regions = [tuple(b.bbox) for b in locate_tables(page)] or None
                results, _rotation = check_page_row_binding(page, out.text, regions)
            for idx, result in enumerate(results):
                rows = row_evidence_dicts(result)
                # #1282: a table with a repaired row is never recorded BOUND (no mark lifts)
                outcome = effective_outcome(result.outcome.value, bool(_valid_repairs(idx)))
                _record(idx, outcome, rows)
                if outcome == TableOutcome.CONTRADICTED.value:
                    worst = TableOutcome.CONTRADICTED.value
                elif (
                    outcome == TableOutcome.UNVERIFIABLE.value
                    and worst != TableOutcome.CONTRADICTED.value
                ):
                    worst = TableOutcome.UNVERIFIABLE.value
        except Exception as exc:
            logger.warning(
                "row binding check failed on p%d (%s: %s)", page_num, type(exc).__name__, exc
            )
            self.rollback_row_binding_page_state(state, page_num, ps)
            ps.row_binding_table_count = len(blocks)
            for idx, _block in enumerate(blocks):
                _record(
                    idx,
                    TableOutcome.UNVERIFIABLE.value,
                    [],
                    error=f"check_error:{type(exc).__name__}",
                )
            worst = TableOutcome.UNVERIFIABLE.value
        if worst == TableOutcome.BOUND.value:
            return False
        self._apply_row_binding_policy(
            ps,
            bo,
            contradicted=bool(ps.row_binding_contradicted_tables),
            unverifiable=bool(ps.row_binding_unverifiable_tables),
        )
        return True

    def _build_table_cell_adjudicator(self):
        """The blind-cell adjudicator callable, or None when it cannot run.

        ``strict_local`` forbids cloud egress and the adjudicator is a cloud
        CLI, so it is not built at all there -- the guard chain then falls
        through to its fail-closed terminal without ever attempting egress,
        exactly as ``_build_table_judge_rungs`` does for the readers. GH-154:
        an EXPLICIT ``--max-cost-per-page 0`` forbids it the same way, even
        though ``table_judge_adjudicator_cost_per_call_usd`` defaults to
        $0.00 -- a price-only check would otherwise wave a $0 cloud call
        through exactly like the $0 ``qwen-cloud`` rung this ticket started
        from. A separate method so tests can inject a fake without a real
        binary.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        if (
            not self.config.table_judge_ladder
            or self.config.strict_local
            or zero_cap_pinned_forbids_cloud(self.config)
        ):
            return None
        from socr.judge.table_rung_ollama import make_ollama_cell_adjudicator

        return make_ollama_cell_adjudicator(
            self.config.table_judge_adjudicator_model,
            self.config.table_judge_adjudicator_host,
            self.config.table_judge_timeout_sec,
        )

    def _page_ladder_budget_sec(self, rungs: list) -> float:
        """GH-974: the page's total ladder budget (see the config field)."""
        configured = self.config.table_judge_page_budget_sec
        if configured is not None:
            return float(configured)
        return float(self.config.table_judge_timeout_sec) * (len(rungs) + 1)

    @_under_page_ladder_budget
    def _run_table_judge_gate(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
        rungs: list,
    ) -> None:
        """Judge every table this page emits against its own page crop.

        Helper, not the content choke by itself. Content terminals are
        produced by the ``if self.config.table_judge_ladder`` call in
        ``_phase_agentic``. Assemble then backfills any emitted table that
        still has no ladder event as TABLE_UNVERIFIED (completeness). A
        helper-unit test going green while that ``if`` is commented out is
        not a content gate; a missing assemble backfill lets an unjudged
        table ship SUCCESS.

        Never raises and never silently passes: a table with no image
        (MISSING, corroboration-contradicted AMBIGUOUS, or a failed page
        render), or any infra error while preparing witnesses or running
        the ladder, demotes that table to UNVERIFIED rather than being
        skipped. Count-mismatch AMBIGUOUS is judged against a full-page
        crop (GH-373) rather than abstained. Sets
        ``ps.table_ladder_disposition`` -- NEVER ``bo.audit_passed`` (the
        winner-selection trap) and never mutates ``bo.failure_mode`` in
        place (the #252 round-1 rule: a finalized copy is demoted later, at
        the manifest guard, so the shipped attempt itself is never touched
        here).

        GH-359 ruling 5: a LOCATED witness also gets the mechanical
        binding-shift detector. A genuine contradiction CAPS the table at
        UNVERIFIED -- a later judge PASS can no longer resolve it to
        ACCEPTED. REJECTED is left untouched. Mechanical evidence is not a
        fake judge rung and is never injected into the prompt (ruling 4).
        Empty rungs plus a contradiction is UNVERIFIED, not REJECTED
        (GH-334: the native layer can be the culprit).

        GH-367: the cap may be lifted only by ``tables.adjudication``
        disproving EACH contradiction (encoding-garbage native token, or
        an independent cell-raster transcription that matches markdown
        and not native). An ordinary PASS never lifts it. A failed or
        partial adjudication leaves the clamp in place.
        """
        if bo.engine == "chart_asset" or not bo.text or is_failed_candidate(bo):
            return

        from socr.core.audit_log import AuditEvent
        from socr.judge.table_ladder import (
            TableLadderOutcome,
            TableLadderResult,
            reduce_page_ladder,
            run_table_ladder,
        )
        from socr.judge.table_prompt import table_judge_prompt_scope
        from socr.judge.table_verdict import (
            CAUSE_BINDING_CONTRADICTION,
            CAUSE_DETAIL_PHRASES,
            CAUSE_GUARD_NOT_CLEARED,
            CAUSE_INSUFFICIENT_CORROBORATION,
            CAUSE_NO_RUNGS_CONFIGURED,
            CAUSE_NO_WITNESS,
            CAUSE_RUNG_NOT_ACCEPTED,
            CAUSE_RUNG_UNAVAILABLE,
            CAUSE_UNKNOWN,
            CAUSE_WITNESS_PREPARATION_ERROR,
            TABLE_BINDING_ADJUDICATED_KIND,
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_REJECTED_KIND,
            TABLE_LADDER_UNVERIFIED_KIND,
            TABLE_LADDER_WITHHELD_KIND,
            RungResult,
            is_availability_exception,
        )
        from socr.core.page_credential import sha256_file, sha256_text
        from socr.tables.binding import BindingEvidence, BindingResult
        from socr.tables.witness import WitnessScope, prepare_table_witnesses

        # table_id -> BindingResult iff bind() found a GH-273-class contradiction.
        forced_by_binding: dict = {}
        # P1: table_id -> the acceptance reason the ruled guard chain produced
        # (empty for an ordinary ladder acceptance -- the two values name the
        # two ways the READERS were overruled, which is a different fact).
        guard_reason_by_table: dict[str, str] = {}
        guard_detail_by_table: dict[str, str] = {}
        #: Tables the guard chain cleared. Exempt from the E1 clamp below --
        #: see the comment at the clamp for why that is not a hole.
        guard_cleared_ids: set[str] = set()
        #: Rung kinds the guard chain found unavailable, merged into the P1
        #: latch alongside the reader kinds.
        guard_unavailable_kinds: set[str] = set()
        #: GH-581: the guard chain's own cause for a table it did not clear --
        #: distinct from ``guard_detail_by_table``'s free text, this is the
        #: closed-set value the ``table_ladder_unverified`` event's
        #: ``data["cause"]`` reads.
        guard_cause_by_table: dict[str, str] = {}
        #: GH-581 cold review round 2, finding 3: the guard chain's TYPED
        #: decision per table (disposition, geometry evidence, whether the
        #: adjudicator ran, its own unavailable/refusal bits, suppression
        #: state, and the requested cell refs) -- additive surfacing for the
        #: UNVERIFIED event's data, never consulted for outcome or latch.
        guard_decision_by_table: dict[str, dict] = {}
        adjudicator = self._build_table_cell_adjudicator()
        if self._ladder_budget is not None:
            adjudicator = self._ladder_budget.wrap_adjudicator(adjudicator)
        markdown_by_table: dict[str, str] = {}
        scope_by_table: dict[str, str] = {}
        #: #713: table_id -> {witness_sha256, witness_scope, markdown_sha256}.
        #: Populated inside the witness context (the only place the crop file
        #: exists) and read by the credential mint at the end of this method.
        witness_identity: dict[str, dict[str, str]] = {}
        # table_id -> the callables that ACTUALLY ran for it, in call order.
        # The audit trail's executing identity is resolved from these, never
        # from a result's position in the configured ladder (round 5).
        executed_rungs_by_table: dict[str, list] = {}
        self._table_judge_gate_rungs = list(rungs)

        try:
            # #1205: the pairing corroboration may not take its swap verdict
            # from a suspect layer -- a contradicted pair gets NO crop, so nothing
            # can look at that table and it reaches the ladder UNVERIFIED. That is
            # content withheld on the layer's say-so, the shape #1202 gated at the
            # ``contradictions_for_tables`` call, and round 2 widened it to the
            # union: an "unknown" layer may not withhold a crop either.
            # ``prepare_table_witnesses`` opens the page itself (for boxes and crops
            # as well as words), so it is handed the ANSWER rather than a view.
            with prepare_table_witnesses(
                state.handle.path,
                page_num,
                bo.text,
                layer_is_evidence=self._table_layer_is_evidence(ps),
            ) as witnesses:
                if not witnesses:
                    # No table blocks in bo.text. Assemble completeness
                    # backfills if the shipped text later contains tables.
                    return
                table_results: list[TableLadderResult] = []
                for witness in witnesses:
                    scope_by_table[witness.table_id] = witness.scope.value
                    # #713: the witness IMAGE's own identity, captured HERE
                    # because ``prepare_table_witnesses`` owns the crop as a
                    # temp file and unlinks it when this context exits -- by
                    # the time the credential is minted below there is nothing
                    # left to hash. A table with no crop records "", which never
                    # verifies: a credential must name the image the ladder
                    # actually looked at, not merely assert that one existed.
                    witness_identity[witness.table_id] = {
                        "witness_sha256": (
                            sha256_file(witness.crop_path) if witness.crop_path else ""
                        ),
                        "witness_scope": witness.scope.value,
                        "markdown_sha256": sha256_text(witness.markdown),
                    }
                    if witness.crop_path is None:
                        # MISSING / corroboration-contradicted AMBIGUOUS /
                        # page-render failed: not S1-shaped -- nobody could
                        # look at this table at all. Count-mismatch
                        # AMBIGUOUS with a page crop falls through and is
                        # judged (GH-373).
                        table_results.append(
                            TableLadderResult(
                                table_id=witness.table_id,
                                outcome=TableLadderOutcome.UNVERIFIED,
                            )
                        )
                        continue

                    binding, evidence = self._binding_evidence_for_witness(state, page_num, witness)
                    self._record_unresolved_binding_boundary(state, page_num, witness, binding)
                    self._record_candidate_row_normalization(state, page_num, witness, binding)
                    if isinstance(binding, BindingResult) and (
                        binding.contradicted_cells or binding.row_label_contradictions
                    ):
                        forced_by_binding[witness.table_id] = binding
                        markdown_by_table[witness.table_id] = witness.markdown

                    if not rungs:
                        # No CLI available (strict_local, or flag-on with
                        # injected empty rungs): fail open to UNVERIFIED.
                        # A mechanical contradiction does not upgrade this
                        # to REJECTED (GH-359 ruling 5).
                        table_results.append(
                            TableLadderResult(
                                table_id=witness.table_id,
                                outcome=TableLadderOutcome.UNVERIFIED,
                            )
                        )
                        continue

                    # Cold review round 4, item 6: re-asked per table, because a
                    # refusal on the PREVIOUS table must spare this one.
                    live_rungs = self._live_table_judge_rungs(rungs)
                    if not live_rungs:
                        # Every configured rung refused us earlier in this run.
                        # Unlike the empty-rung case above this is transient, so
                        # the terminal names the refused kinds and latches.
                        table_results.append(self._refused_ladder_result(witness.table_id))
                        continue
                    try:
                        prompt_scope = "page" if witness.scope is WitnessScope.PAGE else "located"
                        with table_judge_prompt_scope(prompt_scope):
                            # GH-974: the budget wraps the CALL; refusal and
                            # identity bookkeeping below keep the originals.
                            budgeted = (
                                [self._ladder_budget.wrap_rung(r) for r in live_rungs]
                                if self._ladder_budget is not None
                                else live_rungs
                            )
                            ladder_result = run_table_ladder(
                                budgeted, witness.crop_path, witness.markdown, witness.table_id
                            )
                        executed_rungs_by_table[witness.table_id] = list(live_rungs)
                        self._record_table_rung_refusals(live_rungs, ladder_result)
                        # P1 (owner rulings Q1/Q2): the two soft terminals are
                        # not settled by the ladder. Run the ruled guard chain
                        # HERE, inside the witness context manager, because the
                        # crop is a temp file the context owns.
                        ladder_result = self._resolve_table_guard_chain(
                            state,
                            page_num,
                            witness,
                            ladder_result,
                            evidence,
                            adjudicator,
                            guard_reason_by_table,
                            guard_detail_by_table,
                            guard_cleared_ids,
                            guard_unavailable_kinds,
                            guard_cause_by_table,
                            guard_decision_by_table,
                        )
                        table_results.append(ladder_result)
                    except Exception as exc:
                        logger.warning(
                            "table judge ladder errored on p%d table %s (%s: %s); UNVERIFIED",
                            page_num,
                            witness.table_id,
                            type(exc).__name__,
                            exc,
                            exc_info=True,
                        )
                        table_results.append(
                            TableLadderResult(
                                table_id=witness.table_id,
                                outcome=TableLadderOutcome.UNVERIFIED,
                                rung_results=[
                                    RungResult(
                                        rung="unknown",
                                        ok=False,
                                        error=f"{type(exc).__name__}: {exc}",
                                        # Cold review round 2, finding 2: same
                                        # typed rule as the ladder's own guard.
                                        # A transport failure is an outage; a
                                        # defect in this machinery is not, and
                                        # must not be retried on every resume.
                                        unavailable=is_availability_exception(exc),
                                    )
                                ],
                            )
                        )
        except Exception as exc:
            # Witness preparation itself is documented never to raise (B0),
            # but a page whose crop/witness machinery fails entirely must
            # still demote -- belt-and-braces against the no-silent-loss
            # rule, not a case this repo's own contract expects to hit.
            logger.warning(
                "table witness preparation errored on p%d (%s: %s); page UNVERIFIED",
                page_num,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_LADDER_UNVERIFIED_KIND,
                    engine=bo.engine or "",
                    # GH-581 cold review round 4, finding 1: the exception's
                    # own text is untrusted and must never reach ``detail``
                    # (it could itself contain "retryable") -- it lives ONLY
                    # in ``data["witness_error"]`` below.
                    detail=(
                        f"table witness preparation failed "
                        f"({CAUSE_DETAIL_PHRASES[CAUSE_WITNESS_PREPARATION_ERROR]})"
                    ),
                    # GH-581 cold review round 1, finding 3: this terminal
                    # never reaches the per-table message loop below, so it
                    # must carry the SAME additive contract by hand -- no
                    # rung ever ran, no guard chain ever ran, and nothing
                    # here is a transient condition a later run resolves
                    # (the failure is in the witness machinery itself, not
                    # an external service).
                    data={
                        "rung_trail": [],
                        "witness_scope": WitnessScope.NONE.value,
                        "guard_detail": None,
                        "latched": False,
                        "cause": CAUSE_WITNESS_PREPARATION_ERROR,
                        "witness_error": f"{type(exc).__name__}: {exc}",
                    },
                )
            )
            ps.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED
            return

        # Cold review round 3, new finding 2: a rung that refused us on a real
        # call is done for this run, whatever this page's terminal turns out to
        # be. Recorded before the latch derivation so a refusal on an ACCEPTED
        # page still spares the rest of the run.
        self._note_table_rung_refusals(table_results)

        # P1 retry latch: derive the page latch from the terminal's cause
        # BEFORE any mechanical-binding ACCEPTED-to-UNVERIFIED clamp changes
        # the outcome. Set when at least one table's original ladder result is
        # UNVERIFIED and contains an unavailable rung result -- and record WHICH
        # rung kinds those were (cold review round 3, finding 1), so resume asks
        # about the rung that actually failed rather than about any rung.
        unavailable_kinds = {
            rung_kind(rr.rung)
            for result in table_results
            if result.outcome is TableLadderOutcome.UNVERIFIED
            for rr in result.rung_results
            if rr.unavailable
        }
        # P1: an adjudicator outage is a retry reason in exactly the same way a
        # reader outage is -- the page could not be decided for a transient
        # external cause. A deterministic guard defect and a budget refusal are
        # NOT in this set and must never latch.
        unavailable_kinds |= guard_unavailable_kinds
        if unavailable_kinds:
            ps.table_judge_retry_pending = True
            ps.table_judge_retry_rungs = sorted(unavailable_kinds)

        # GH-359 ruling 5: a genuine mechanical contradiction withholds
        # acceptance. REJECTED is untouched (ceiling on accept, not a
        # floor on reject). Empty-rung UNVERIFIED is already UNVERIFIED.
        # GH-367: the cap lifts only when adjudication disproves EACH
        # contradiction. Run that only for tables the clamp would
        # actually withhold (ladder ACCEPTED). Partial/failed
        # adjudication leaves the clamp in place.
        lifted_ids: set[str] = set()
        accepted_ids = {
            result.table_id
            for result in table_results
            if result.outcome is TableLadderOutcome.ACCEPTED
        }
        for table_id, binding in forced_by_binding.items():
            if table_id not in accepted_ids:
                continue
            if table_id in guard_cleared_ids:
                # P1: this table was accepted by the ruled guard chain, which
                # already consulted the SAME binding evidence first and then
                # got an independent blind transcription of the exact cells in
                # doubt. Re-clamping it here would make the ruling inert on
                # the one path it was written for (Q2's "binding check passes
                # ... else the adjudicator"), and would re-pay the GH-367
                # adjudication for evidence already gathered.
                continue
            _adj_cm = (
                self._page_clock.span("adjudication")
                if self._page_clock is not None
                else nullcontext()
            )
            with _adj_cm:
                record = self._adjudicate_clamped_table(
                    state,
                    page_num,
                    table_id,
                    markdown_by_table.get(table_id, ""),
                    binding,
                    ps,
                    region=next(
                        (w.box.bbox for w in witnesses if w.table_id == table_id and w.box),
                        None,
                    ),
                )
            ps.binding_adjudication[table_id] = record.to_dict()
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_BINDING_ADJUDICATED_KIND,
                    engine=bo.engine or "",
                    detail=(
                        f"table {table_id} binding adjudication {record.status}: "
                        f"{sum(1 for o in record.items if o.disproof)}/"
                        f"{len(record.items)} contradictions disproved; "
                        f"{sum(o.outcome == 'abstained' for o in record.items)} abstained"
                    ),
                    data={"table_id": table_id, **record.to_dict()},
                )
            )
            if record.status == "lifted":
                lifted_ids.add(table_id)

        clamped_results: list[TableLadderResult] = []
        for result in table_results:
            if (
                forced_by_binding.get(result.table_id) is not None
                and result.outcome is TableLadderOutcome.ACCEPTED
                and result.table_id not in lifted_ids
                and result.table_id not in guard_cleared_ids
            ):
                result = replace(result, outcome=TableLadderOutcome.UNVERIFIED)
            clamped_results.append(result)
        table_results = clamped_results

        # GH-581: whether the page's own retry latch actually fired. Derived
        # from the SAME set that set ``ps.table_judge_retry_pending`` above --
        # never re-derived independently, so the wording below and the latch
        # can never disagree about what is retryable.
        latched = bool(unavailable_kinds)

        for result in table_results:
            unwitnessed = False
            cause: str | None = None
            if result.outcome is TableLadderOutcome.ACCEPTED:
                kind = TABLE_LADDER_ACCEPTED_KIND
                reason = guard_reason_by_table.get(result.table_id, "")
                if reason:
                    detail = (
                        f"table {result.table_id} accepted: the readers were overruled "
                        f"({guard_detail_by_table.get(result.table_id, reason)})"
                    )
                else:
                    detail = f"table {result.table_id} accepted by the judge ladder"
            elif result.outcome is TableLadderOutcome.WITHHELD:
                kind = TABLE_LADDER_WITHHELD_KIND
                detail = (
                    f"table {result.table_id} WITHHELD: the readers rejected it and a blind "
                    "cell transcription read different tokens out of the same cells "
                    f"({guard_detail_by_table.get(result.table_id, 'blind MISMATCH')}) "
                    "-- no table bytes ship for this region"
                )
            elif result.outcome is TableLadderOutcome.REJECTED:
                kind = TABLE_LADDER_REJECTED_KIND
                detail = f"table {result.table_id} rejected by the judge ladder (content problem, not retryable)"
            elif forced_by_binding.get(result.table_id) is not None:
                kind = TABLE_LADDER_UNVERIFIED_KIND
                cause = CAUSE_BINDING_CONTRADICTION
                if any(
                    item.get("outcome") == "abstained"
                    for item in (ps.binding_adjudication.get(result.table_id) or {}).get(
                        "items", []
                    )
                ):
                    cause = "abstained"
                held = (ps.binding_adjudication.get(result.table_id) or {}).get("status") == "held"
                # GH-581: a deterministic binding contradiction never latches
                # (GH-575) -- "retryable on resume" is true only if some OTHER
                # rung on this page was genuinely unavailable.
                retry_clause = "; retryable on resume" if latched else ""
                if held:
                    detail = (
                        f"table {result.table_id} unverified: mechanical binding check found a "
                        "contradiction that adjudication did not disprove "
                        f"(acceptance withheld{retry_clause})"
                    )
                else:
                    detail = (
                        f"table {result.table_id} unverified: mechanical binding check found a "
                        f"contradiction (acceptance withheld{retry_clause})"
                    )
            elif (
                not result.rung_results
                and scope_by_table.get(result.table_id, "none") == WitnessScope.NONE.value
            ):
                # GH-560: no rung ever ran AND no table witness was ever
                # located, so there was nothing to send. Calling that "infra
                # problem, retryable on resume" promises a retry that cannot
                # happen: the P1 latch correctly does not fire for a no-witness
                # terminal (there is no unavailable rung to wait for), so the
                # document is skipped on the next run and the label is a lie.
                #
                # The empty rung trail is NOT sufficient on its own. A witness
                # that was located and then handed an empty configured ``rungs``
                # list has an empty trail too, but is a DIFFERENT cause
                # (``CAUSE_NO_RUNGS_CONFIGURED``, GH-581 cold review round 3,
                # finding 3's correction to this file's own earlier claim) --
                # a config fact (strict_local, or no CLI found), not a
                # transient outage, so it does not latch either. #560 named
                # the empty trail as the pin; the witness is what actually
                # separates the unwitnessed case from every other empty-trail
                # cause.
                #
                # Latch semantics are deliberately unchanged; only the wording
                # is, because the wording is what was wrong.
                kind = TABLE_LADDER_UNVERIFIED_KIND
                unwitnessed = True
                cause = CAUSE_NO_WITNESS
                # GH-581 cold review round 3, finding 3 / round 4, finding 1:
                # the fixed phrase in ``CAUSE_DETAIL_PHRASES`` already avoids
                # the reserved "retryable" substring (a NEGATIVE claim must
                # avoid it entirely, not merely negate it), and is the SAME
                # single source of truth every other UNVERIFIED branch reads.
                detail = (
                    f"table {result.table_id} not judged: {CAUSE_DETAIL_PHRASES[CAUSE_NO_WITNESS]}"
                )
                # GH-581 cold review round 1, finding 1: ``latched`` is
                # PAGE-scoped (any table's rung was unavailable) while this
                # table's own "not retryable" claim is TABLE-scoped (its own
                # witness will never exist). The two can both be true at
                # once on a mixed page -- this table itself will never be
                # retried, but the PAGE still is, because a SIBLING table's
                # rung was unavailable. Say so explicitly rather than let
                # the table-scoped negative and the page-scoped ``latched``
                # flag read as a contradiction.
                if latched:
                    detail += (
                        " -- the page itself is retryable on resume: another "
                        "table on this page had an unavailable rung"
                    )
            else:
                kind = TABLE_LADDER_UNVERIFIED_KIND
                # GH-581: name the real cause instead of a fixed "infra
                # problem" guess.
                #
                # GH-581 cold review round 4, finding 1: ``detail`` must
                # NEVER interpolate raw provider/exception/guard text -- an
                # untrusted diagnostic can itself contain the reserved
                # substring "retryable" and trip the literal invariant on an
                # unlatched event. So ``detail`` is built ONLY from the
                # fixed per-cause phrase in ``CAUSE_DETAIL_PHRASES`` plus the
                # controlled retry clause; the raw text (a guard decision's
                # free-text detail, or a rung's ¬S1 error) lives ONLY in
                # structured data (``guard_detail``, ``rung_trail[].error``),
                # which a consumer reads deliberately rather than a substring
                # check stumbling into it.
                #
                # GH-581 cold review round 3, finding 1: select by TABLE
                # MEMBERSHIP, never by truthiness of the detail string --
                # ``BlindCellResult.error`` (and so ``CellGuardDecision.
                # detail``) defaults to `""`, so a real guard-chain answer
                # (``guard_unavailable=True``, disposition ``not_cleared``)
                # with an empty detail was silently discarded to the generic
                # ``unknown`` fallback below. ``guard_detail_by_table`` is
                # populated in the SAME two places as ``guard_cause_by_table``
                # (the exception path and the fail-closed ``else``), so
                # membership in one implies membership in the other; checking
                # it directly is what actually answers "did the guard chain
                # run for THIS table", not whether it happened to say
                # anything.
                if result.table_id in guard_detail_by_table:
                    cause = guard_cause_by_table.get(result.table_id, CAUSE_GUARD_NOT_CLEARED)
                else:
                    # GH-581 cold review round 2, finding 2: classify from
                    # the TYPED facts (``ok``/``unavailable``/``refusal``),
                    # never from whether ``error`` happens to be non-empty --
                    # a real ¬S1 outage can carry an empty ``error`` string,
                    # and that must still read as an outage, not fall through
                    # to the generic unknown cause.
                    not_ok = [rr for rr in result.rung_results if not rr.ok]
                    if not_ok:
                        cause = (
                            CAUSE_RUNG_UNAVAILABLE
                            if any(rr.unavailable or rr.refusal for rr in not_ok)
                            else CAUSE_RUNG_NOT_ACCEPTED
                        )
                    elif not result.rung_results:
                        # GH-581 cold review round 1, finding 2: a witnessed
                        # table handed no rung at all (an empty configured
                        # ``rungs`` list -- strict_local, or no CLI found).
                        # A config fact, not an outage: the next identical
                        # call reaches the same empty list.
                        cause = CAUSE_NO_RUNGS_CONFIGURED
                    elif any(
                        getattr(rr.verdict, "verdict", None) == "PASS"
                        and getattr(rr.verdict, "confidence", None) == "low"
                        for rr in result.rung_results
                    ):
                        # A lone low-confidence PASS at the last rung, with
                        # no second real-PASS witness to corroborate it
                        # (table_ladder.py ruling 1). Ordinary S1, not a
                        # rung failure and not the guard chain's concern --
                        # ``pending`` is None here, so the P1 chain never
                        # ran for this table either.
                        cause = CAUSE_INSUFFICIENT_CORROBORATION
                    else:
                        cause = CAUSE_UNKNOWN
                retry_clause = "; retryable on resume" if latched else ""
                detail = (
                    f"table {result.table_id} unverified by the judge ladder "
                    f"({CAUSE_DETAIL_PHRASES[cause]}{retry_clause})"
                )
            # GH-353 review fix (post-A3 "agy" amendment): ``RungResult.rung``
            # names the judge model FAMILY ("gemini"), not the literal binary
            # that ran it (``agy``, per config) -- and rung 1's model is
            # exactly as config-dependent as rung 2's binary. Record the
            # executing identity so a sidecar reader never has to guess what
            # actually produced a verdict. Deliberately minimal: no latencies,
            # no verdict duplication -- ``detail`` above already says what
            # happened; this only says who executed it.
            #
            # Cold review round 5: derived from IDENTITY, never from the
            # position of a result in the configured ladder. That mapping was
            # true only while every run called rungs 1 and 2 in order; once the
            # refusal breaker could hand the ladder a filtered sublist, a lone
            # surviving rung 2 was recorded as having been executed by rung 1's
            # model. Synthesized refused results have no executor at all and
            # are sorted by kind, so their indices were never ladder positions
            # either. False provenance in a citation corpus's audit trail is
            # exactly the failure this trail exists to prevent.
            rung_trail = [
                {
                    "rung": rr.rung,
                    "ok": rr.ok,
                    "executing": self._executing_identity(
                        rr, executed_rungs_by_table.get(result.table_id) or [], idx
                    ),
                    # GH-581: the ¬S1 reason and availability bits, so a
                    # consumer no longer has to guess why a rung's ``ok`` was
                    # False -- an outage, a refusal, or an unaccepted answer
                    # each need a different response.
                    "error": rr.error,
                    "unavailable": rr.unavailable,
                    "refusal": rr.refusal,
                }
                for idx, rr in enumerate(result.rung_results)
            ]
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=kind,
                    engine=bo.engine or "",
                    detail=detail,
                    data={
                        "table_id": result.table_id,
                        "rung_trail": rung_trail,
                        "witness_scope": scope_by_table.get(result.table_id, "none"),
                        # P1: the two overruling reasons. Absent on an ordinary
                        # ladder acceptance, which is a different fact.
                        **(
                            {"reason": guard_reason_by_table[result.table_id]}
                            if guard_reason_by_table.get(result.table_id)
                            else {}
                        ),
                        # GH-560: stated, not left to be inferred from an empty
                        # rung_trail by every consumer separately.
                        **({"retryable": False} if unwitnessed else {}),
                        # GH-581: only the UNVERIFIED terminal carries a cause
                        # -- ACCEPTED/WITHHELD/REJECTED have their own
                        # ``reason``/``detail`` and no "is this retryable"
                        # question to answer.
                        **(
                            {
                                "guard_detail": guard_detail_by_table.get(result.table_id),
                                "latched": latched,
                                "cause": cause or CAUSE_UNKNOWN,
                                # GH-581 cold review round 2, finding 3: the
                                # TYPED guard decision for THIS table, when
                                # the guard chain ran for it -- additive only,
                                # never consulted for outcome or latch. Keys
                                # are absent (not null) when the chain never
                                # reached this table, so a consumer can tell
                                # "no guard chain ran" from "it ran and found
                                # nothing" without a sentinel value.
                                **(
                                    guard_decision_by_table[result.table_id]
                                    if result.table_id in guard_decision_by_table
                                    else {}
                                ),
                            }
                            if kind is TABLE_LADDER_UNVERIFIED_KIND
                            else {}
                        ),
                    },
                )
            )

        page_result = reduce_page_ladder(table_results)
        if page_result.outcome is TableLadderOutcome.WITHHELD:
            ps.table_ladder_disposition = FailureMode.TABLE_WITHHELD
        elif page_result.outcome is TableLadderOutcome.REJECTED:
            ps.table_ladder_disposition = FailureMode.TABLE_REJECTED
        elif page_result.outcome is TableLadderOutcome.UNVERIFIED:
            ps.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED

        self._mint_table_acceptance_credential(
            state,
            page_num,
            ps,
            bo,
            table_results,
            witness_identity,
            executed_rungs_by_table,
        )

    def _mint_table_acceptance_credential(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
        table_results: list,
        witness_identity: dict[str, dict[str, str]],
        executed_rungs_by_table: dict[str, list],
    ) -> None:
        """#713: write the acceptance credential, when there is one to write.

        Called at the very end of ``_run_table_judge_gate``, which is the last
        stage of the per-page agentic loop -- so ``bo.text`` here is the page's
        settled candidate, and the credential binds those exact bytes.

        Minted ONLY for a candidate whose PAGE judge produced the typed timeout
        (``JUDGE_OUTCOME_TIMEOUT``). That is a deliberate narrowing of Astra's
        "written when the table ladder accepts": a credential on every accepted
        page would change the content-addressed serialization of every table
        page in every existing corpus and force a spurious full reprocess on the
        next resume, for a record only the timeout path can ever read.

        Fail-closed on every axis. The credential is withheld -- leaving the
        page to fail closed under its own reason -- unless ALL hold:

        * every emitted table produced a COMPLETED ``ACCEPTED`` terminal (one
          UNVERIFIED, REJECTED or WITHHELD table voids the whole page: a
          per-page stand-in cannot be assembled out of a partial acceptance),
        * every one of them was judged against a real witness image whose
          digest we captured, by at least one rung that actually executed,
        * the page-level ladder reduction is not adverse, and
        * the page carries no outstanding binding-boundary contradiction --
          ``TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND`` is the one distrust kind a
          later acceptance provably does NOT clear (GH-609), so its presence
          alone withholds the credential rather than being weighed.
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.page_credential import (
            TableAcceptance,
            TableAcceptanceCredential,
            sha256_text,
        )
        from socr.judge.table_ladder import TableLadderOutcome
        from socr.judge.table_verdict import TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND

        if bo.judge_outcome != JUDGE_OUTCOME_TIMEOUT or not bo.text:
            return
        if not table_results:
            return
        if getattr(ps, "table_ladder_disposition", None) is not None:
            return
        if any(result.outcome is not TableLadderOutcome.ACCEPTED for result in table_results):
            return
        if any(
            getattr(ev, "page_num", None) == page_num
            and getattr(ev, "kind", "") == TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND
            for ev in state.events
        ):
            return

        entries: list[TableAcceptance] = []
        for idx, result in enumerate(table_results):
            identity = witness_identity.get(result.table_id)
            if not identity or not identity.get("witness_sha256"):
                return
            rungs = tuple(
                self._executing_identity(rr, executed_rungs_by_table.get(result.table_id) or [], i)
                for i, rr in enumerate(result.rung_results)
            )
            if not rungs:
                return
            entries.append(
                TableAcceptance(
                    table_id=result.table_id,
                    markdown_sha256=identity["markdown_sha256"],
                    witness_sha256=identity["witness_sha256"],
                    witness_scope=identity.get("witness_scope", ""),
                    rungs=rungs,
                )
            )

        credential = TableAcceptanceCredential(
            page_num=page_num,
            document_checksum=state.handle.file_hash or "",
            candidate_sha256=sha256_text(bo.text),
            attempt_engine=bo.engine or "",
            attempt_provider_id=bo.provider_id or "",
            attempt_provider_model=bo.provider_model or "",
            attempt_provider_backend=bo.provider_backend or "",
            judge_model=state.agentic_judge_model or JUDGE_IDENTITY_HEURISTIC,
            judge_outcome=bo.judge_outcome,
            run_fingerprint=self._run_fingerprint(),
            tables=tuple(entries),
        )
        bo.table_acceptance_credential = credential.to_dict()
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="page_judge_timeout_credential",
                engine=bo.engine or "",
                detail=(
                    "the page judge timed out on this candidate and the table judge ladder "
                    f"accepted all {len(entries)} emitted table(s) against their own witness "
                    "image(s); an acceptance credential bound to these exact candidate bytes "
                    "was recorded -- the page-level check remains INCOMPLETE and the prose "
                    "around the tables was never verified"
                ),
                data={
                    "tables": [e.table_id for e in entries],
                    "candidate_sha256": credential.candidate_sha256,
                    "judge_outcome": bo.judge_outcome,
                },
            )
        )

    def _adjudicate_clamped_table(
        self,
        state: DocumentState,
        page_num: int,
        table_id: str,
        markdown: str,
        binding,
        ps: PageState,
        *,
        region: tuple[float, float, float, float] | None = None,
    ):
        """GH-367: try to disprove each bind() contradiction on one table.

        Patch seam for tests: ``_transcribe_cell_token``. Encoding-garbage
        items never call it. A missing transcriber is not a disproof.
        """
        from socr.tables.adjudication import adjudicate, items_from_binding

        items = items_from_binding(binding)
        limits = {}
        if region is not None:
            from socr.core.pdf import open_pdf

            with open_pdf(state.handle.path) as doc:
                items, limits = self._address_adjudication_items(doc[page_num - 1], region, binding)
        else:
            items = tuple(replace(item, abstain_reason="no table region") for item in items)
        prior = (ps.binding_adjudication or {}).get(table_id)

        def _transcribe(bbox: tuple[float, float, float, float]) -> str | None:
            if not self._cell_transcribe_budget_allows(state):
                return None
            crop = self._render_adjudication_crop(
                state.handle.path, page_num, bbox, clip_limits=limits[bbox]
            )
            if crop is None:
                return None
            try:
                return self._transcribe_cell_token(crop)
            finally:
                crop.unlink(missing_ok=True)

        return adjudicate(items, markdown=markdown, prior=prior, transcribe=_transcribe)

    def _cell_transcribe_budget_allows(self, state: DocumentState | None) -> bool:
        """Whether document ``--cost-budget`` still permits a cloud cell transcription.

        Note: cell transcriptions are not metered into ``state.total_cost`` (their
        default model is $0-priced ``glm-5.3-flash:cloud``), so this gate stops
        further cloud cell transcriptions once tracked document spend reaches
        ``--cost-budget`` or becomes unmetered (``None``).
        """
        if state is None or self.config.cost_budget <= 0:
            return True
        total_cost = state.total_cost
        if total_cost is None:
            return False
        return self.config.cost_budget - total_cost > 0.0

    def _transcribe_cell_token(self, crop_path: Path) -> str | None:
        """Constrained transcriber seam. Returns a token or None. Never raises.

        ``strict_local`` and GH-154's zero-cap-pinned policy both skip the
        cloud POST (``table_judge_rung1_model`` is a cloud model, e.g.
        ``glm-5.3-flash:cloud``); encoding-garbage disproof still runs.
        Tests patch this method rather than httpx.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        if self.config.strict_local or zero_cap_pinned_forbids_cloud(self.config):
            return None
        from socr.judge.cell_transcribe import transcribe_cell

        def _call() -> str | None:
            return transcribe_cell(
                crop_path,
                model=self.config.table_judge_rung1_model,
                host=self.config.table_judge_rung1_host,
                timeout=self.config.table_judge_timeout_sec,
            )

        try:
            if self._ladder_budget is not None:
                # GH-974: a skipped transcription is "no token", not a disproof.
                return self._ladder_budget.call(
                    "cell_transcribe",
                    self.config.table_judge_rung1_model,
                    _call,
                    lambda _msg: None,
                )
            return _call()
        except Exception as exc:
            logger.warning(
                "cell transcribe failed (%s: %s); not a disproof",
                type(exc).__name__,
                exc,
            )
            return None

    def _apply_binding_adjudication_meta(
        self, state: DocumentState, page_num: int, meta: dict
    ) -> None:
        """Restore GH-367 lift records from a sidecar payload. Malformed → ignore."""
        raw = meta.get("binding_adjudication")
        if not isinstance(raw, dict):
            return
        cleaned: dict = {}
        for table_id, record in raw.items():
            if isinstance(table_id, str) and isinstance(record, dict):
                cleaned[table_id] = record
        if cleaned:
            state.pages[page_num].binding_adjudication = cleaned

    def _backfill_missing_table_ladder_terminals(
        self, state: DocumentState, page_texts: list[str]
    ) -> None:
        """Fail closed when an emitted table reaches assemble unwitnessed.

        Completeness, not content. The agentic helper produces ACCEPTED /
        REJECTED / UNVERIFIED for tables it saw. This sweep does not re-judge:
        any markdown table in the shipped page text that has no ladder terminal
        event is TABLE_UNVERIFIED. A missing event is an infra miss (the
        helper returned early, a resume skipped the gate, chart_asset skipped,
        or the agentic ``if`` never ran), not a content FAIL.

        Runs before document status, metadata, and the CLI summary are built
        so an unwitnessed table cannot restamp SUCCESS.
        """
        if not self.config.table_judge_ladder:
            return

        from socr.core.audit_log import AuditEvent
        from socr.core.manifest import is_page_failed_marker
        from socr.judge.table_verdict import (
            CAUSE_DETAIL_PHRASES,
            CAUSE_MISSING_TABLE_TERMINAL,
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_REJECTED_KIND,
            TABLE_LADDER_UNVERIFIED_KIND,
            TABLE_LADDER_WITHHELD_KIND,
        )
        from socr.tables.reconcile import find_table_blocks

        terminal_kinds = {
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_REJECTED_KIND,
            TABLE_LADDER_UNVERIFIED_KIND,
            # P1: a withheld table WAS witnessed and WAS adjudicated -- it is a
            # terminal like any other. Omitting it here would make assemble
            # believe no terminal exists for that table, add a second
            # UNVERIFIED event for it, and mark every withheld page incomplete
            # -- which then forfeits the resume exception forever.
            TABLE_LADDER_WITHHELD_KIND,
        }
        observed: set[tuple[int, str]] = set()
        for event in state.events:
            if event.kind not in terminal_kinds:
                continue
            table_id = str((event.data or {}).get("table_id", "") or "")
            if table_id:
                observed.add((event.page_num, table_id))

        for page_num, page_text in enumerate(page_texts, start=1):
            page_state = state.pages.get(page_num)
            if page_state is None:
                continue
            # P1: a WITHHELD page's shipped text is the fail-closed rewrite --
            # the table bytes are gone by design. Enumerating blocks from it
            # would find none, and the completeness sweep would conclude every
            # table was witnessed. Enumerate from what the page EMITTED
            # instead, so a sibling table nobody looked at is still caught and
            # the page still forfeits the resume skip.
            if page_state.table_ladder_disposition is FailureMode.TABLE_WITHHELD:
                emitted = page_state.best_output.text if page_state.best_output else ""
                page_text = emitted or page_text
            elif not page_text or is_page_failed_marker(page_text):
                continue
            if not page_text:
                continue
            for table_index, _block in enumerate(find_table_blocks(page_text)):
                table_id = f"p{page_num}-t{table_index}"
                if (page_num, table_id) in observed:
                    continue
                # GH-359 (cubic P1): record the completeness miss separately
                # from the page-level disposition. A page holding one REJECTED
                # table keeps that content verdict, but this flag withholds
                # D1b's resume skip so the unwitnessed table is looked at.
                page_state.table_ladder_incomplete = True
                # P1: WITHHELD joins REJECTED as a page-level verdict the
                # backfill must not overwrite. Both are stronger statements
                # than "unverified", and the completeness miss is recorded by
                # the flag above, not by weakening the disposition.
                if page_state.table_ladder_disposition not in (
                    FailureMode.TABLE_REJECTED,
                    FailureMode.TABLE_WITHHELD,
                ):
                    page_state.table_ladder_disposition = FailureMode.TABLE_UNVERIFIED
                # GH-581 cold review round 3, finding 2: this event fires
                # AFTER the per-page gate has already run for every OTHER
                # table on this page, so ``table_judge_retry_pending`` is
                # already settled -- a mixed page where a sibling table's
                # rung was unavailable is genuinely page-latched, and saying
                # otherwise contradicts that already-fired latch. Read it
                # rather than hard-coding False; this completeness terminal
                # still never sets the latch itself (nothing here ever
                # reached a rung to BE unavailable).
                backfill_latched = bool(getattr(page_state, "table_judge_retry_pending", False))
                backfill_detail = (
                    f"table {table_id} reached assemble with no table-judge terminal "
                    f"({CAUSE_DETAIL_PHRASES[CAUSE_MISSING_TABLE_TERMINAL]})"
                )
                if backfill_latched:
                    backfill_detail += (
                        " -- the page itself is retryable on resume: another "
                        "table on this page had an unavailable rung"
                    )
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=TABLE_LADDER_UNVERIFIED_KIND,
                        engine=(page_state.best_output.engine if page_state.best_output else ""),
                        detail=backfill_detail,
                        data={
                            "table_id": table_id,
                            "rung_trail": [],
                            "witness_scope": "none",
                            "guard_detail": None,
                            "latched": backfill_latched,
                            "cause": CAUSE_MISSING_TABLE_TERMINAL,
                        },
                    )
                )

    def _resume_credential_holds(self, state: DocumentState, winning: dict) -> bool:
        """#713: whether a persisted record is a still-valid credentialed timeout page.

        Re-verifies the credential against the record's OWN persisted fields --
        the serialized candidate text, page number, attempt identity and typed
        judge outcome -- plus the current run fingerprint. The caller has already
        matched ``input_checksum`` against the live input; this re-checks the
        credential's own recorded document checksum against the LIVE handle's
        digest, so a page whose source changed cannot be restored on a credential
        minted for different bytes.

        Witness identity is bound TRANSITIVELY rather than by re-rendering: the
        crops are temp files that no longer exist, and the run fingerprint the
        credential records already binds render DPI, rung identities, prompts and
        every ladder flag, so a config change that would produce a different
        witness produces a different fingerprint and fails this check first. The
        per-table witness digests are still persisted in the credential, so an
        exact re-check remains possible for a caller that can re-render.

        Returns False on ANY doubt, which reprocesses the page -- the same
        direction of failure every other condition in the ledger gate takes.
        """
        from socr.core.page_credential import verify_credential

        if winning.get("failure_mode") != FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED.value:
            return False
        if winning.get("status") != PageStatus.WARNING.value:
            return False
        if winning.get("audit_passed") is not False:
            return False
        credential = winning.get("table_acceptance_credential")
        if not isinstance(credential, dict):
            return False
        page_num = winning.get("page_num")
        if not isinstance(page_num, int):
            return False
        verdict = verify_credential(
            credential,
            # The persisted ``text`` is the FINALIZED body -- the judged candidate
            # plus the disclosure notes -- so it is checked against the credential's
            # finalized digest, which finalization stamped for exactly this.
            candidate_text=str(winning.get("text", "")),
            finalized=True,
            page_num=page_num,
            # The LIVE document's hash, never the credential's own copy of it --
            # verifying a record against itself proves nothing. This is the same
            # digest ``DocumentHandle`` computes over the input bytes.
            document_checksum=getattr(state.handle, "file_hash", "") or "",
            engine=str(winning.get("engine", "")),
            provider_id=str(winning.get("provider_id", "")),
            provider_model=str(winning.get("provider_model", "")),
            provider_backend=str(winning.get("provider_backend", "")),
            judge_outcome=str(winning.get("judge_outcome", "")),
            run_fingerprint=self._run_fingerprint(),
        )
        return verdict.valid

    def _table_judge_retry_blocks_resume(self, rung_kinds: list[str] | None = None) -> bool:
        """Whether a recorded table-judge pending retry should refuse a document skip.

        Only when the ladder is enabled, strict_local is false, and one of the
        rungs THAT WAS UNAVAILABLE is attemptable now (cold review round 3,
        finding 1). ``rung_kinds`` empty or None means the record does not say
        which rung failed -- an entry written before the list existed -- and the
        question falls back to "is any rung reachable", the conservative reading.
        """
        return bool(self._table_judge_rung_available_now(rung_kinds))

    def _surface_table_scoring(
        self, state: DocumentState, page_num: int, ps, bo: PageOutput
    ) -> bool:
        """Score a table page against its native layer even with no escalation lane.

        #123 TICKET-C2: ``_table_page_needs_escalation`` is the one place both
        kinds of content loss it documents (a not-scorable page, an unexplained
        lane) reach ``tables_trust`` — but until now it only ran from
        ``_escalate_table_page``, which never runs unless a non-local provider is
        configured. socr is local-first by design, so on a local-only run (no
        cloud provider, ``--strict-local``, or a cost cap suppressing the lane)
        every not-scorable page and unexplained-lane page shipped with no trace,
        same as before TICKET-C1. This is the escalation-independent twin call:
        same predicate, same single emitter, no second contract.

        Measured on the OBR reference document (68 pages, 18 clearing the grid
        predicate): ``native_rows_from_page`` + ``score_page`` cost ~137ms mean
        per page, worst single page ~540ms. Note the baseline this is weighed
        against: **65 of those 68 pages are born-digital trusted native text and
        never run a VLM at all**, so on a document like this the cost is not
        hidden behind model inference — it is close to pure addition. It is
        accepted anyway, and kept off an opt-out flag, because the caller gates
        on ``_page_has_tables``: prose pages skip it entirely, and a page with
        table-like structure is exactly the page where silently shipping
        unexplained lanes or an unscorable grid is the failure this exists to
        prevent. A chart page reaches it only if it still has a table signal:
        a chart WINNER is by construction a ``chart_only`` page (``has_tables``
        False), while a chart page that also carries a table is arbitrated to
        the table lane and keeps the not-scorable surface. The caller adds the
        pages the GH-96 escalation lane would otherwise have scored itself, so
        the coverage does not depend on whether that lane is live.
        """
        try:
            from socr.core.pdf import open_pdf

            with open_pdf(state.handle.path) as doc:
                page = doc[page_num - 1]
                return self._table_page_needs_escalation(state, page_num, page, ps, bo)
        except Exception as exc:
            logger.warning(
                "table scoring failed on p%d (%s); no distrust events emitted",
                page_num,
                exc,
            )
            return False

    def _record_table_counts(self, state: DocumentState, records: list) -> None:
        """GH-993: derive the readable-table counts from the finalized page records.

        Stored on ``state.table_counts`` for ``_write_metadata`` and the CLI line. Pure
        derivation from what is already recorded (shipped text, page status and failure
        mode, the table-distrust index); no detection. Non-fatal: a count that cannot be
        derived leaves ``None``, which the metadata renders as an absent block.
        """
        try:
            from socr.core.audit_log import build_run_audit
            from socr.core.table_counts import count_document_tables, withheld_table_events
            from socr.core.tables_trust import (
                build_tables_trust,
                row_corroborated_pages_from_records,
            )

            trust = build_tables_trust(
                getattr(getattr(state, "handle", None), "filename", ""),
                build_run_audit(state).events,
                label_unverified_pages=frozenset(self._label_unverified_pages(records)),
                ditto_unresolved_pages=frozenset(self._ditto_unresolved_pages(records)),
                row_corroborated_pages=row_corroborated_pages_from_records(records),
                native_cell_advisory=not self.config.native_cell_gating,
            )
            counts = count_document_tables(
                [r.output for r in records],
                {num: page.reasons for num, page in trust.pages.items()},
                withheld_events=withheld_table_events(
                    {"kind": e.kind, "page_num": e.page_num, "data": e.data or {}}
                    for e in getattr(state, "events", [])
                ),
            )
            state.table_counts = counts.to_dict()
        except Exception as exc:
            state.table_counts = None
            logger.warning("table counts derivation failed (non-fatal): %s", exc)

    def _apply_scanned_table_floor(
        self,
        ps: PageState,
        pdf_path: Path,
        page_num: int,
        figures_dir: Path | None,
        *,
        no_witness: bool = False,
        withheld_unconfirmed: bool = False,
        witness_unverifiable: bool = False,
    ) -> None:
        """GH-90: mark a scanned page whose table evidence failed for the D3 floor.

        Sets the flags and demotes ``best_output`` — nothing else. The demotion
        is what lets ``_select_page_output_tagged`` fall past its passing-winner
        return into the GH-90 branch, which is the SOLE writer of the floor text
        (regional splice, whole-page marker fallback). GH-371: mutating
        ``best_output.text`` here too would strip the tables before that branch
        re-reads them, so its splice would find no blocks and fall back to the
        whole-page marker, discarding the prose.
        """
        ps.scanned_table_evidence_failed = True
        # #658: carry WHY the gate refused into the floor. Without this the
        # demotion below and the floor's own reconstruction in
        # ``_select_page_output_tagged`` both stamp HALLUCINATION, so the honest
        # attempt-level reason died one selection later and the shipped sidecar
        # still accused the model.
        ps.scanned_table_no_witness = bool(no_witness)
        # #1203: the third cause. Only ``_withhold_unconfirmed_table`` passes it, never
        # the ladder floor at the routing site -- that one also fires on ordinary
        # non-suspect scanned pages, which are main's behaviour and outside this rule.
        ps.scanned_table_withheld_unconfirmed = bool(withheld_unconfirmed) and not no_witness
        # #1270: the fourth cause, recorded only. ``witness_unverifiable`` is the witness
        # saying "could not examine"; it never outranks the two causes above.
        ps.scanned_table_witness_unverifiable = (
            bool(witness_unverifiable) and not no_witness and not withheld_unconfirmed
        )
        if figures_dir is not None:
            ps.d3_floor_png_ref = self._render_d3_floor_png(
                pdf_path,
                page_num,
                figures_dir,
            )
        if ps.best_output is not None:
            ps.best_output.status = PageStatus.ERROR
            ps.best_output.audit_passed = False
            # #1203: three causes, not two. ``not no_witness`` used to mean
            # "a witness contradicted the model", and on a page this PR withholds that
            # was simply false -- a witness could have READ the pixels and AGREED, and
            # the table is withheld only because nothing compared its cells.
            ps.best_output.failure_mode = (
                FailureMode.NO_WITNESS_BACKEND
                if no_witness
                else FailureMode.TABLE_WITHHELD_UNCONFIRMED
                if withheld_unconfirmed
                else FailureMode.TABLE_UNVERIFIED_WITNESS
                if ps.scanned_table_witness_unverifiable
                else FailureMode.WITNESS_DISAGREES
            )

    def _page_judge_leaf_timeout_sec(self) -> float | None:
        """Wall-clock bound for the model leaf only (#1128/#1135)."""
        from socr.pipeline.agentic import DEFAULT_PROVIDER_TIMEOUTS

        return max(DEFAULT_PROVIDER_TIMEOUTS.values()) if DEFAULT_PROVIDER_TIMEOUTS else None

    def _record_page_judge_deadline(self, state: DocumentState, output, leaf) -> None:
        """#1251: our own deadline hit before the leaf judge answered: a call with no reply."""
        from socr.judge.judge import JUDGE_CALL_DEADLINE, judge_call_record

        record = judge_call_record(
            page_num=output.page_num,
            outcome=JUDGE_CALL_DEADLINE,
            judge=getattr(leaf, "_judge", leaf),
            reading=output.text or "",
        )
        self._record_page_judge_call(state, record)

    def _resolve_judge_model(self) -> str | None:
        """Pick an available vision model for judging, or None if none usable.

        Memoized for the lifetime of the pipeline (#133): every call probes
        Ollama once per candidate, and ``_run_fingerprint`` consults this on
        every page sidecar flush. An explicit ``--judge-model`` short-circuits
        the candidate LADDER (never tries a different model the operator did
        not name) but NOT the availability probe (GH-903 round 3, P2-a): an
        unpulled or retired override degrades to the heuristic judge with its
        own reason recorded, the same as any ladder candidate, rather than
        being treated as an active judge that then fails on every page.

        A cloud identity that strict-local / zero-cap-pinned policy forbids
        (explicit, cached, or a ladder candidate) is treated as absent
        (GH-154); ``_build_page_judge`` then degrades to the heuristic judge.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        forbid_cloud = self.config.strict_local or zero_cap_pinned_forbids_cloud(self.config)

        def _permitted(model: str) -> bool:
            return not is_cloud_model(model) or not forbid_cloud

        def _cached() -> tuple[bool, str | None]:
            """``(hit, value)`` for the memo; a cached cloud identity that policy now
            forbids is a miss, so it is re-resolved rather than returned stale."""
            if self._judge_model_cache is not False:
                cached = self._judge_model_cache
                if cached is None or _permitted(cached):
                    return True, cached  # type: ignore[return-value]
            return False, None

        # GH-873: an operator-named vLLM server replaces the Ollama ladder. It is
        # probed and memoized (the resume fingerprint is availability-dependent,
        # #133); an unreachable server resolves to None, never to the ladder.
        if self.config.judge_vllm_url and self.config.judge_vllm_model:
            if self._judge_model_cache is not False:
                return self._judge_model_cache  # type: ignore[return-value]
            from socr.judge.vllm_judge import VLLMVisionJudge

            try:
                reachable = VLLMVisionJudge(
                    model=self.config.judge_vllm_model,
                    base_url=self.config.judge_vllm_url,
                ).is_available()
            except Exception:
                reachable = False
            self._judge_model_cache = self.config.judge_vllm_model if reachable else None
            return self._judge_model_cache

        if self.config.judge_model:
            if _permitted(self.config.judge_model):
                # GH-903: an explicit override skips the ladder but not the
                # availability probe (memoized, one probe per run).
                hit, cached = _cached()
                if hit:
                    return cached
                available, reason = self._probe_judge_candidate(self.config.judge_model)
                self._judge_model_cache = self.config.judge_model if available else None
                self._judge_unavailable_reason = reason
                return self._judge_model_cache
            # Forbidden explicit override: fall through to the same
            # local-first auto-resolution an unset judge_model gets, rather
            # than silently honoring an operator setting that violates the
            # run's own cost/locality policy.
        hit, cached = _cached()
        if hit:
            return cached
        resolved: str | None = None
        # GH-903: record every candidate's failure, not just the last one.
        reasons: list[str] = []
        for model in self._JUDGE_MODEL_CANDIDATES:
            if not _permitted(model):
                continue
            try:
                available, reason = self._probe_judge_candidate(model)
                if available:
                    resolved = model
                    reasons = []
                    break
                reasons.append(reason)
            except Exception as exc:
                reasons.append(f"{model}: {type(exc).__name__}: {exc}")
                continue
        self._judge_model_cache = resolved
        self._judge_unavailable_reason = "; ".join(reasons)
        return resolved

    def _make_page_renderer(self, state: DocumentState):
        """Return render_image(page_num) -> temp PNG path for the VLM judge."""

        def render(page_num: int) -> Path:
            img = state.handle.render_page(page_num, dpi=self.config.render_dpi)
            tmp = Path(tempfile.gettempdir()) / f"socr_judge_{state.handle.stem}_p{page_num}.png"
            img.save(tmp)
            return tmp

        return render

    def _load_rejudge_candidate(
        self, state: DocumentState, page_num: int, output_dir: Path, ladder: list
    ) -> tuple[str, str, list, ProviderProfile] | None:
        """#1013: the timed-out candidate a prior run kept, or ``None`` on ANY doubt.

        Returns ``(text, recorded_judge_model, figures, profile)``. Conservative exactly
        as ``_load_terminal_page`` is: the sidecar must be a readable ``terminal`` one
        whose run fingerprint AND input checksum equal this run's, the page must still be
        one whose native layer is known bad, the bytes must hash to the recorded
        checksum, and the producing provider must still be a rung of THIS run's ladder
        with the same resolved backend and model. Only the BYTES and figure records are
        taken from the sidecar; the engine, status and every other field that gates a
        page are rebuilt from the matched profile by the caller, never deserialized.
        A false ``None`` costs one re-OCR; a false hit would ship text nobody judged.
        """
        import json

        from ocr_output_contract import doc_dir_for, relative_key, safe_checksum

        from socr.core.page_credential import sha256_text

        ps = state.pages[page_num]
        if not ps.needs_ocr_enhancement:
            return None
        try:
            scan_root = self._scan_root or state.handle.path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
            meta = json.loads(
                (doc_dir / "pages" / f"{page_num:05d}.json").read_text(encoding="utf-8")
            )
            if not isinstance(meta, dict) or meta.get("terminal") is not True:
                return None
            if meta.get("run_fingerprint") != self._run_fingerprint():
                return None
            recorded = meta.get("input_checksum")
            if not recorded or recorded != safe_checksum(state.handle.path):
                return None
            kept = meta.get("judge_timeout_candidate")
            if not isinstance(kept, dict) or not isinstance(kept.get("candidate"), dict):
                return None
            cand = kept["candidate"]
            text = cand.get("text")
            judge_model = kept.get("judge_model")
            if (
                not isinstance(text, str)
                or not text.strip()
                or not isinstance(judge_model, str)
                # A copy of another page's sidecar must never be judged as this page.
                or kept.get("page_num") != page_num
                or kept.get("text_sha256") != sha256_text(text)
            ):
                return None
            prof = next((p for p in ladder if p.id == cand.get("provider_id")), None)
            if prof is None:
                return None
            backend, model = resolved_provenance(prof, self.config)
            if cand.get("provider_backend") != backend or cand.get("provider_model") != model:
                return None
            figures = [FigureInfo.from_dict(f) for f in cand.get("figures", [])]
            # #1251: the first run's judge calls (the timeout that caused this re-judge among
            # them) are carried onto the page BEFORE any new call is made, so the next flush
            # extends the file instead of replacing it. The sidecar was matched above on run
            # fingerprint and input checksum, so these are this page's own calls.
            if meta.get("judge_calls") is not None:
                with _JUDGE_CALLS_LOCK:
                    (
                        ps.judge_calls,
                        ps.judge_calls_unrestored,
                        ps.judge_calls_prior_unavailable,
                    ) = self._load_page_judge_calls(
                        doc_dir / "pages", page_num, meta["judge_calls"]
                    )
            ps.rejudge_candidate_after_dispute = cand.get("paid_after_witness_dispute") is True
            return text, judge_model, figures, prof
        except Exception:
            logger.debug("#1013: p%d kept candidate unreadable; reprocessing", page_num)
            return None

    def _exclude_wedged_local_rungs(self, state, page_num: int, decision, ladder: list) -> list:
        """Drop local rungs that timed out on a page a LATER rung rescued, if still wedged (#800).

        #227 / #799 stopped a rescued page from halting the document, which was
        right -- the cloud rung recovered the text. But nothing else happened: the
        ladder is built once per document, so every later page walked into the same
        still-wedged local backend, paid its full provider timeout, and only then
        reached the rung that works. Slow and expensive, silently, for the whole
        document.

        Only rungs that are local-tier AND whose own attempt on this page was a
        provider timeout are removed, and only when the run's backend probe says
        the backend is still unresponsive now -- a slow page on a healthy machine
        keeps its rung. The rung that rescued the page is never removed, so the
        ladder cannot become empty through this path and a healthy document is
        never truncated. Removed rungs are recorded as an event and on the console.
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.providers import TIER_LOCAL
        from socr.pipeline.agentic import REASON_PROVIDER_TIMEOUT

        # Exact match, not the substring ``_attempts_show_timeout`` scans: a JUDGE
        # timeout on this rung's output records "judge raised: page judge timeout
        # ...", which says nothing about the local backend (the judge may be a
        # cloud model) and must never cost a healthy rung its place (PR #890 review).
        timed_out = {
            getattr(att, "provider_id", "")
            for att in decision.attempts
            if getattr(att, "reason", "") == REASON_PROVIDER_TIMEOUT
        }
        doomed = [p for p in ladder if p.tier == TIER_LOCAL and p.id and p.id in timed_out]
        if not doomed:
            return ladder
        if self._probe_backend_idle():
            return ladder  # it answered: that timeout was a slow page, not a wedge
        survivors = [p for p in ladder if p not in doomed]
        if not survivors:
            return ladder  # never strand the document without a rung
        ids = ", ".join(p.id for p in doomed)
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="local_rung_excluded_after_rescue",
                engine="",
                detail=(
                    f"{ids} timed out on p{page_num}, a later rung rescued the page, and "
                    "the local backend is still unresponsive; excluded for the remaining pages"
                ),
                data={"excluded": [p.id for p in doomed], "remaining": [p.id for p in survivors]},
            )
        )
        if not self.config.quiet:
            console.print(
                f"  [yellow]p{page_num}: local backend unresponsive after a rescued timeout; "
                f"skipping {ids} for the remaining pages[/yellow]"
            )
        return survivors

    def _reread_page_tables(
        self,
        state: DocumentState,
        page_num: int,
        raw_crops: list,
        extractor,
    ) -> tuple[int, int]:
        """Reconcile crop readings against whole-page OCR for one page.

        Called by the fused agentic loop AFTER ``locate_tables`` and
        ``extractor.extract`` have already run (those are inside the caller's
        narrow fail-open ``try/except``). This method starts from the raw crop
        list, handles the timeout-sentinel split, reconciles, patches, and emits
        ``dualpass_*`` AuditEvents. The progressive-pages loop (PP-2) will call
        this directly after it obtains crops for the page.

        Returns ``(patched_delta, flagged_delta)``.

        Exception boundary (must match pre-refactor 065e5dd exactly):
        - ``reconcile_page_tables`` is guarded by its own narrow ``try/except``
          (a reconcile failure must not drop the page -- same as original).
        - The patch (``bo.text = result.text``), counter increment, and
          AuditEvent emission run OUTSIDE any ``try/except`` so a bug there
          propagates to the caller rather than being swallowed.  This ensures
          a page is never left with patched ``bo.text`` and a missing event.
        """
        from socr.core.audit_log import AuditEvent
        from socr.tables import reconcile_page_tables

        ps = state.pages[page_num]
        bo = ps.best_output

        # Separate timed-out sentinels from successful crops; emit audit events
        # for each timeout so they appear in audit_log.json.
        had_timeout = False
        crops = []
        failed_crops: list = []
        for c in raw_crops:
            if getattr(c, "_timed_out", False):
                had_timeout = True
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="dualpass_crop_timeout",
                        engine=bo.engine,
                        detail=(
                            "crop VLM reread timed out; "
                            f"degraded={getattr(extractor, '_backend_degraded', False)}"
                        ),
                        data={
                            "source": c.source,
                            "backend_degraded": getattr(extractor, "_backend_degraded", False),
                        },
                    )
                )
                bo.audit_notes.append(
                    f"dual-pass crop timeout p{page_num} ({c.source}); kept existing text"
                )
            elif getattr(c, "_failed", ""):
                # GH-166: a located crop that produced nothing. Previously these
                # were dropped inside the extractor with no sentinel at all, so
                # a page whose crops ALL failed returned (0, 0) and left the
                # incumbent table looking verified -- the check that would have
                # contradicted it simply left no trace.
                failed_crops.append(c)
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="dualpass_crop_failed",
                        engine=bo.engine,
                        detail=(
                            f"crop reread produced no reading ({c._failed}); "
                            "the incumbent table is unverified"
                        ),
                        data={"source": c.source, "reason": c._failed},
                    )
                )
                bo.audit_notes.append(
                    f"dual-pass crop failed p{page_num} ({c.source}, {c._failed}); "
                    "kept existing text"
                )
            else:
                crops.append(c)

        if not crops:
            # Every located crop failed or timed out. The page keeps its
            # incumbent table, so a consumer must be told the verification never
            # completed -- the per-crop events above carry that, and both kinds
            # are in TABLE_DISTRUST_KINDS so `tables_trust.json` shows the page.
            return 0, 0

        # If ANY crop on this page timed out, do NOT auto-patch even when the
        # config enables it. Partial crop coverage means we cannot safely assert
        # that the remaining crops represent the full table set; patching on
        # incomplete evidence risks data loss. Force flag-only for this page.
        # GH-166 review (P2): a FAILED crop means the same thing a timed-out one
        # does -- partial coverage. The comment above says patching on
        # incomplete evidence risks data loss; that reasoning does not depend on
        # which way the crop failed, so both force flag-only.
        effective_auto_patch = (
            self.config.auto_patch_tables and not had_timeout and not failed_crops
        )
        crop_repair_fallback = False
        crop_repair_declined = False
        original_text = bo.text

        def _reconcile_with_optional_fallback(fitz_page=None):
            nonlocal effective_auto_patch, crop_repair_fallback, crop_repair_declined
            from socr.tables.crop_repair import (
                crop_patch_improves_verification,
                page_needs_crop_repair_fallback,
            )

            # GH-166 review (P2), second half: the fallback can turn auto-patch
            # back ON, so gating only the initial assignment would let a page
            # with a FAILED crop patch anyway by this route. `failed_crops`
            # joins `had_timeout` here for the same reason it does above --
            # partial coverage is partial however the crop failed.
            # #1205 round 2 (Argon P1, owner ruling): this fallback is the one
            # place a crop reading may CHANGE numbers that the judge already
            # accepted, and ``crop_patch_improves_verification`` is what approves
            # it. THREE of its five severity terms come from the page's text layer
            # (the verifier hard fail, the label-binding failure, and the lane gap,
            # which is zero unless the layer yields two or more lanes) and TWO from
            # the markdown alone (the header collapse and the header gap), so with
            # the layer inadmissible a patch that merely fills in header cells scores
            # as an improvement -- and a row-swapped crop rides in with it. There is no
            # independent evidence here to put in the layer's place (the crops are
            # the thing being judged), so the fallback does not run: the page keeps
            # the bytes the judge accepted and says the patch went unverified.
            # Never a fall back to the layer.
            layer_inadmissible = not self._table_layer_is_evidence(ps)
            needs_crop_fallback = (
                not had_timeout
                and not failed_crops
                and not layer_inadmissible
                and page_needs_crop_repair_fallback(
                    original_text,
                    native_table_unverifiable=getattr(ps, "native_table_unverifiable", False),
                    fitz_page=fitz_page,
                )
            )
            if layer_inadmissible and not effective_auto_patch:
                # #1205 round 1 (r-uben should-fix 1, Argon P1): only when there was
                # something to approve. The first version fired whenever a crop
                # existed, so a crop that AGREES with the accepted table -- the best
                # evidence the table is right -- listed the page in
                # ``tables_trust.json`` and voided its credential. On the Fed scans
                # every page is flagged, so that was every table page with a crop.
                # The test is the layer-free one line 14290 already uses for
                # ``crop_repair_declined``: run the same ``auto_patch=True`` reconcile
                # the fallback would have run and ask whether it changed anything.
                _would_patch = reconcile_page_tables(
                    original_text,
                    [(c.markdown, c.source) for c in crops],
                    auto_patch=True,
                )
                if _would_patch.patched or _would_patch.disagreements:
                    crop_repair_declined = True
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_crop_repair_unverifiable",
                            engine=bo.engine or "",
                            detail=(
                                f"crop-repair fallback not run on p{page_num}: the crop "
                                "reading differs from the accepted table, and the only "
                                "thing that could approve a patch is this page's text "
                                "layer, which is an earlier OCR run (or a failed "
                                "detection scan); the accepted bytes ship unchanged"
                            ),
                        )
                    )
            if needs_crop_fallback and not effective_auto_patch:
                candidate = reconcile_page_tables(
                    original_text,
                    [(c.markdown, c.source) for c in crops],
                    auto_patch=True,
                )
                if candidate.patched and crop_patch_improves_verification(
                    original_text,
                    candidate.text,
                    fitz_page=fitz_page,
                ):
                    effective_auto_patch = True
                    crop_repair_fallback = True
                    return candidate
                crop_repair_declined = bool(candidate.patched or candidate.disagreements)
                return reconcile_page_tables(
                    original_text,
                    [(c.markdown, c.source) for c in crops],
                    auto_patch=False,
                )
            return reconcile_page_tables(
                original_text,
                [(c.markdown, c.source) for c in crops],
                auto_patch=effective_auto_patch,
            )

        try:
            from socr.core.pdf import open_pdf

            with open_pdf(state.handle.path) as _crop_doc:
                result = _reconcile_with_optional_fallback(_crop_doc[page_num - 1])
        except Exception as exc:
            try:
                result = _reconcile_with_optional_fallback(None)
            except Exception as inner_exc:
                logger.warning(
                    "dual-pass reconcile errored on p%d (%s); keeping text",
                    page_num,
                    inner_exc,
                )
                return 0, 0
            logger.debug(
                "crop-repair fallback gate skipped on p%d (%s); reconcile without native geometry",
                page_num,
                exc,
            )

        # Patch and emit AuditEvents OUTSIDE any try/except -- a bug here must
        # propagate so the caller sees it and the page is never left in a
        # half-patched state (bo.text changed but event/counter missing).
        patched_delta = 0
        if result.patched:
            # #688: a text replacement is a NEW candidate and crosses the
            # boundary again -- before ``_rejudge_crop_patched_page`` compares
            # it against the accepted bytes and re-judges it.
            bo.text = result.text
            canonicalize_candidate(bo)
            # #635: the patched text is a new candidate too, and a crop reread
            # can re-emit the empty grid the ingestion boundary withheld.
            # #734: and it can re-emit the contradicted cell that was withheld.
            self._reconcile_chart_table_grids(state, page_num, bo)
            self._suppress_chart_table_skeletons(state, page_num, bo)
            patched_delta = 1
            if crop_repair_fallback:
                bo.audit_notes.append(
                    f"dual-pass crop-repair fallback p{page_num}: "
                    "verification improved; patched from local VLM crop"
                )
        elif crop_repair_declined:
            bo.audit_notes.append(
                f"dual-pass crop-repair fallback declined p{page_num}: "
                "crop reading did not improve verification"
            )

        flagged_delta = 0
        for d in result.disagreements:
            flagged_delta += 1
            bo.audit_notes.append(f"dual-pass {d.action}: {d.summary()}")
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=f"dualpass_{d.action}",
                    engine=bo.engine,
                    detail=d.summary(),
                    data={
                        "source": d.source,
                        "note": d.note,
                        "changed_cells": [
                            {
                                "row": c.row,
                                "col": c.col,
                                "page": c.page_value,
                                "crop": c.crop_value,
                            }
                            for c in d.changed_cells
                        ],
                    },
                )
            )
        if result.disagreements and not self.config.quiet:
            for d in result.disagreements:
                color = "green" if d.action == "patched" else "yellow"
                console.print(f"  [{color}]p{page_num}: {d.action} — {d.summary()}[/{color}]")

        return patched_delta, flagged_delta
