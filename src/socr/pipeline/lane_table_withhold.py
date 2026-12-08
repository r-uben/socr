"""Table withhold, escalation, paid-budget, and judge-event routing mixin.

W4-05 (T2b): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from socr.core.config import EngineType
from socr.core.providers import (
    cloud_pinned_qwen_refusal,
    profile_by_id,
)
from socr.core.result import FailureMode
from socr.pipeline._console import console
from socr.pipeline._shared import (
    _JUDGE_CALLS_LOCK,
    _JUDGE_WORKER,
    CAPTION_IDENTITY_NONE,
    PAID_AFTER_TABLE_WITHHOLD_KIND,
    logger,
)
from socr.routing.cascade_policy import is_paid_profile

if TYPE_CHECKING:
    from socr.core.config import PipelineConfig
    from socr.core.result import PageOutput
    from socr.core.state import DocumentState, PageState


class TableWithholdLaneMixin:
    """Table withhold, escalation, paid-budget accounting, and judge-event routing helpers."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _caption_engine_identity_cache: str | bool
        _gemini_empty_exhausted_pages: set[int]
        _gemini_empty_retry_used: set[int]
        _gemini_circuit_skips: int
        _gemini_paid_disabled_reason: str | None
        _gemini_quota_circuit_open: bool
        _gemma_cloud_pin_unavailable: str
        _paid_gemini_pages_used: int
        _paid_lane_undo: Any
        _qwen_cloud_pin_unavailable: str

        def _gemini_skip_output(self, *args: Any, **kwargs: Any) -> PageOutput: ...
        def _page_has_scorable_table_evidence(self, *args: Any, **kwargs: Any) -> bool: ...
        def _probe_engines_for_agentic(self, *args: Any, **kwargs: Any) -> Any: ...
        def _resolve_judge_model(self, *args: Any, **kwargs: Any) -> str | None: ...
        def _surface_doc_event(
            self,
            state: Any,
            kind: str,
            reason: str,
            *,
            log_label: str,
            console_label: str,
        ) -> None: ...
        @staticmethod
        def _table_layer_is_evidence(*args: Any, **kwargs: Any) -> Any: ...

    def _build_ladder_and_escalation_profile(self, available: list) -> tuple[list, object]:
        """Build the routing ladder, then derive the escalation rung FROM IT.

        GH-160: split out of ``_phase_agentic`` so the fix (deriving escalation
        from the cost-filtered ladder rather than the merely tier-filtered
        ``available``) is directly testable without driving the whole
        page-major loop. ``available`` here is already tier-filtered by the
        caller (``--strict-local``); this is the ONE place both
        ``--max-cost-per-page`` and the escalation lane read the same ladder.
        """
        from socr.core.providers import provider_ladder

        ladder = provider_ladder(
            available,
            per_page_only=True,
            max_cost_per_page=self.config.max_cost_per_page,
            zero_cap_pinned=self.config.max_cost_per_page_pinned,
        )
        # GH-96/GH-160: escalation provider, chosen from ``ladder`` -- the ALREADY
        # tier- AND cost-filtered list -- so --strict-local and
        # --max-cost-per-page suppress the lane for free. Choosing from the
        # merely tier-filtered ``available`` (main's prior behaviour) let
        # escalation call a rung --max-cost-per-page had priced out of routing.
        return ladder, self._resolve_table_escalation_provider(ladder)

    def _resolve_table_escalation_provider(self, ladder: list):
        """Cheapest non-local provider from the ALREADY tier- and cost-filtered ladder.

        Derived rather than named. Naming ``EngineType.GEMINI`` literally would
        bypass ``--strict-local`` entirely: that flag filters candidates by tier
        before the ladder is built, but ``run_provider`` accepts any engine, so a
        hardcoded escalation engine would still fire on exactly the configuration
        the reference run used. GH-160: this must select from ``ladder`` -- the
        list already passed through ``provider_ladder(..., max_cost_per_page=...)``
        -- not the merely tier-filtered ``available``, or ``--max-cost-per-page``
        cannot suppress the lane; ``--strict-local`` and ``--max-cost-per-page``
        both suppress it for free this way.
        """
        if not getattr(self.config, "escalate_ambiguous_tables", False):
            return None
        from socr.core.providers import TIER_LOCAL

        candidates = [p for p in ladder if p.tier != TIER_LOCAL and p.supports_per_page]
        if not candidates:
            return None
        return min(candidates, key=lambda p: p.cost_per_page_usd)

    def _table_page_needs_escalation(
        self, state: DocumentState, page_num: int, page, ps, bo
    ) -> bool:
        """True when the emitted table disagrees with the page's native text layer.

        Calibrated against whether escalation actually helps: 100% recall and 69%
        precision, versus 56% for ``dualpass_flagged``, which fires on every table
        page in the reference document and so cannot discriminate at all.

        GH-113: the ground truth must look like a GRID before anything is compared.
        The native row parser will read two numeric lines of prose, or a chart's
        axis labels, as a table — on a full document that escalated pages holding a
        cover date ("November=['2022']"), a fragment of "4 per cent"
        ("cent=['4']") and chart axes, each time paying for a cloud call to compare
        an empty result against an empty result. The trigger's measured 69%
        precision came from 16 hand-picked pages that all genuinely contained
        tables, so this class of page was never in the calibration.

        ``PageState.has_tables`` does NOT discriminate here — it is True on those
        pages too — so the test is structural: a grid needs at least two value
        columns, and at least two rows sharing that width. Both are minimums that
        follow from what a table is, not tuned cutoffs.

        Deliberately not "most rows share the modal width": a real +89-point
        recovery on the reference document has only 7 of 17 rows at its modal
        width, and a majority rule would have refused it.

        The grid predicate itself lives in ``native_rows.rows_establish_grid``,
        shared with the GH-96 exactness metric's own not-scorable gate (#123
        TICKET-B1) —
        one predicate, not two copies drifting apart.

        #123 TICKET-C1: this is also the one place every table page's incumbent
        text is scored against its own native layer regardless of whether
        escalation ends up firing, so it doubles as the surfacing point for two
        kinds of content loss that used to reach no surface at all: a not-scorable
        page (B1's grid gate — previously a loud, wrong 0.0% became a silent
        ``pct=None``) and a page carrying unexplained lanes (B2's lane alignment
        found a native column the emitted table has nowhere to put). Both are
        recorded as ``AuditEvent``s so ``tables_trust`` surfaces them at the
        document level; if the page is later escalated and accepted, the existing
        ``table_escalation_accepted`` resolution machinery clears them, same as any
        other distrust kind recorded against text that no longer ships.
        """
        from socr.core.table_grid import score_page
        from socr.core.audit_log import AuditEvent
        from socr.tables.native_rows import native_rows_from_page, rows_establish_grid

        # #1205: this page's own text layer is the GROUND TRUTH below, so the
        # first question is whether it may be read at all. Checked BEFORE the
        # parse, so nothing is derived from a layer that may not serve as
        # evidence. Same ending as a page with no scorable grid -- no ground
        # truth, and the absence SURFACED rather than passing silently.
        if not self._table_layer_is_evidence(ps):
            if self._page_has_scorable_table_evidence(page_num, ps):
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="table_not_scorable",
                        detail=(
                            "this page's text layer is an earlier OCR run (or a failed "
                            "detection scan); it is not ground truth, so the table is "
                            "not scorable"
                        ),
                    )
                )
            return False

        try:
            gt_rows = native_rows_from_page(page)
        except Exception:
            return False
        if not rows_establish_grid(gt_rows):
            # GH-655 (E2): the grid gate alone over-fires on numeric prose (a
            # transcript page can parse rows that fail the grid test without
            # ever containing a table). Only surface the distrust event when
            # either table-region signal actually found a table on this page
            # -- otherwise this is a prose page with no ground truth to be
            # missing, not a table nobody could score. Round 2: OR in
            # ``native_table_region_count`` too (see
            # ``_page_has_scorable_table_evidence``) -- a borderless table
            # the detector misses at 0 can still be real (GH-520).
            if self._page_has_scorable_table_evidence(page_num, ps):
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="table_not_scorable",
                        detail=(
                            f"native text layer parsed {len(gt_rows)} row(s) that do not "
                            "form a grid; not scorable against ground truth"
                        ),
                    )
                )
            return False

        try:
            report = score_page(page, bo.text or "")
        except Exception:
            return False

        if report.ceiling_note:
            if self._page_has_scorable_table_evidence(page_num, ps):
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="table_not_scorable",
                        detail=report.ceiling_note,
                    )
                )
        elif report.unexplained_lanes:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="table_unexplained_lanes",
                    detail=(
                        f"{report.unexplained_lanes} native lane(s) carry values in "
                        "matched rows but map to no emitted column"
                    ),
                    data={"unexplained_lanes": report.unexplained_lanes},
                )
            )

        return report.pct is not None and report.pct < 100.0

    def _escalation_retry_blocks_resume(self) -> bool:
        """Whether a recorded GH-851 pending escalation should refuse a document skip.

        Only when the lane could act on it NOW: agentic, escalation enabled, and an
        escalation rung exists in the tier- and cost-filtered ladder. With the lane
        off, strict-local, or no rung, the marker is inert history and must not
        force endless reprocessing. (Does not apply the cloud-pinned-qwen refusal,
        which needs a ``DocumentState``: at worst the document reopens and that
        refusal then applies as usual.)
        """
        if not (self.config.agentic and getattr(self.config, "escalate_ambiguous_tables", False)):
            return False
        # GH-940: a pure probe. ``_available_engines_for_agentic`` also resets the
        # pin-failure flag and emits the once-per-pipeline unservable report; a
        # skip DECISION must do neither. A refused skip means ``_phase_agentic``
        # probes again; that is accepted (the probes are cheap), side effects are not.
        available = self._probe_engines_for_agentic()[0]
        if self.config.strict_local:
            from socr.core.providers import TIER_LOCAL

            available = [p for p in available if p.tier == TIER_LOCAL]
        _, profile = self._build_ladder_and_escalation_profile(available)
        return profile is not None

    def _page_had_real_paid_attempt(self, ps) -> bool:
        """Whether a paid reader ACTUALLY RAN (or billed) on this page.

        Narrower than :meth:`_page_had_paid_attempt`: ignores $0 pre-call skip
        stubs from ``route_page`` keyed by explicit skip reason (judge circuit
        open, budget exceeded, paid escalation blocked) as well as
        ``_provider_call_never_ran`` / native ``MODEL_UNAVAILABLE`` non-runs, so
        pages where no paid call ever went out still get their table-escalation
        lane. Timed-out or raising paid calls DO count as real attempts so a
        page never fires a second paid call after a timeout/raise. Unknown spend
        (``None``) fails closed.
        """
        from socr.pipeline.agentic import _provider_call_never_ran, is_route_paid_skip_reason

        cost = getattr(ps, "page_cost_usd", 0.0)
        if cost is None or cost > 0.0:
            return True
        for att in ps.attempts:
            prof = profile_by_id(getattr(att, "provider_id", "") or "")
            if prof is None or not is_paid_profile(prof):
                continue
            if _provider_call_never_ran(att):
                continue
            if att.engine == "native" and att.failure_mode == FailureMode.MODEL_UNAVAILABLE:
                continue
            reason = getattr(att, "judge_reason", "") or getattr(att, "skip_reason", "") or ""
            if is_route_paid_skip_reason(reason):
                continue
            return True
        return False

    def _page_had_paid_attempt(self, ps) -> bool:
        """#1361: whether a paid reader was already tried (or billed) for this page.

        Any attempt of a paid profile counts, a call that timed out or raised included, and so
        does any recorded page spend; an UNKNOWN spend (``None``) fails closed. This is what
        keeps the lane to at most one paid call per page across the route and this lane.
        """
        if getattr(ps, "page_cost_usd", 0.0) != 0.0:
            return True
        for att in ps.attempts:
            prof = profile_by_id(getattr(att, "provider_id", "") or "")
            if prof is not None and is_paid_profile(prof):
                return True
        return False

    def _undo_paid_after_table_withhold(
        self, state: DocumentState, page_num: int, ps: PageState, why: str
    ) -> PageOutput | None:
        """#1361: take back a committed paid reading that a later table gate withheld.

        Returns the free reading restored as the page's reading, or None when the page did not
        go through the lane. The page goes back to the state it had when the lane started (its
        ladder withhold included); the lane event is replaced by one saying the rescue did not
        ship. Spend stays.
        """
        from socr.core.audit_log import AuditEvent

        rec = self._paid_lane_undo.pop((id(state), page_num), None)
        if rec is None or rec.get("state") is not state:
            return None
        drop = {id(e) for e in rec["trial"]}
        drop.add(id(rec["accepted_event"]))
        drop.update(
            id(e)
            for e in state.events[rec["commit_len"] :]
            if e.page_num == page_num and e.kind.startswith("table_row_binding_")
        )
        before = {id(e) for e in rec["events_before"]}
        later = [e for e in state.events if id(e) not in drop and id(e) not in before]
        state.events[:] = [*rec["events_before"], *later]
        for f in dataclasses.fields(rec["snapshot"]):
            if f.name not in rec["kept_fields"]:
                setattr(ps, f.name, getattr(rec["snapshot"], f.name))
        free, paid = rec["free"], rec["paid"]
        ps.attempts[:] = [a for a in ps.attempts if a is not paid]
        ps.best_output = free
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=PAID_AFTER_TABLE_WITHHOLD_KIND,
                engine=paid.engine,
                detail=(
                    f"paid reading from {paid.engine} passed the page checks and the ladder, then "
                    f"was withheld by a later table check ({why}); the page keeps the earlier "
                    "reading's withheld table"
                ),
                data={
                    "outcome": "rejected_by_later_table_check",
                    "provider_id": paid.provider_id,
                    "reason": why,
                },
            )
        )
        return free

    def _reset_gemini_per_document_empty_state(self) -> None:
        """Batch: empty-retry state is per document, not shared across PDFs."""
        self._gemini_empty_retry_used = set()
        self._gemini_empty_exhausted_pages = set()

    def _max_paid_pages_limit(self) -> int | None:
        limit = self.config.max_paid_pages
        if limit is None:
            return None
        return max(0, int(limit))

    def _gemini_paid_budget_remaining(self) -> int | None:
        limit = self._max_paid_pages_limit()
        if limit is None:
            return None
        return max(0, limit - self._paid_gemini_pages_used)

    def _record_gemini_paid_pages(self, count: int) -> None:
        if count <= 0:
            return
        self._paid_gemini_pages_used += count
        limit = self._max_paid_pages_limit()
        if limit is not None and not self.config.quiet:
            logger.info(
                "Gemini paid-page budget: %s/%s used this run",
                self._paid_gemini_pages_used,
                limit,
            )

    def _gemini_empty_exhausted_output(self, page_num: int, engine_name: str) -> PageOutput:
        from socr.routing.gemini_quota import GEMINI_EMPTY_EXHAUSTED_SKIP

        return self._gemini_skip_output(
            page_num,
            engine_name,
            FailureMode.EMPTY_RESPONSE,
            GEMINI_EMPTY_EXHAUSTED_SKIP,
            skip_reason=GEMINI_EMPTY_EXHAUSTED_SKIP,
        )

    def _gemini_circuit_blocked_output(self, page_num: int, engine_name: str) -> PageOutput:
        from socr.routing.gemini_quota import PAID_DISABLED_SKIP_REASON

        return self._gemini_skip_output(
            page_num,
            engine_name,
            FailureMode.MODEL_UNAVAILABLE,
            PAID_DISABLED_SKIP_REASON,
            skip_reason=PAID_DISABLED_SKIP_REASON,
        )

    def _gemini_budget_blocked_output(self, page_num: int, engine_name: str) -> PageOutput:
        limit = self._max_paid_pages_limit() or 0
        msg = (
            f"max_paid_pages exhausted ({self._paid_gemini_pages_used}/{limit} "
            f"Gemini pages this run)"
        )
        return self._gemini_skip_output(page_num, engine_name, FailureMode.MODEL_UNAVAILABLE, msg)

    def _surface_gemma_cloud_pin_unavailable(self, state) -> None:
        """Doc-level audit when Gemma cloud was enabled but the probe failed."""
        unavailable = self._gemma_cloud_pin_unavailable
        if not unavailable:
            return
        self._gemma_cloud_pin_unavailable = ""
        self._surface_doc_event(
            state,
            "gemma_cloud_unavailable",
            unavailable,
            log_label="gemma cloud rung unavailable",
            console_label="gemma_cloud rung unavailable",
        )

    def _refuse_cloud_pinned_qwen_rung(self, state, available: list) -> list:
        """Drop the qwen rung when its PINNED model is a cloud model the policy forbids.

        GH-905. ``--qwen-model x:cloud`` is the one remaining way to reach a cloud
        qwen model, and it rides on ``PROFILE_QWEN_LOCAL`` (tier local, $0), which
        the tier and zero-cap filters wave through. Refusal is surfaced, never
        silent: a console line plus a document-level ``qwen_cloud_pin_refused``
        audit event (page 0), the same surface ``judge_degraded_to_heuristic`` uses.
        """
        unavailable = self._qwen_cloud_pin_unavailable
        if unavailable:
            self._qwen_cloud_pin_unavailable = ""
            self._surface_doc_event(
                state,
                "qwen_cloud_pin_unavailable",
                unavailable,
                log_label="pinned cloud qwen model unavailable",
                console_label="qwen rung unavailable",
            )
        if not any(p.engine is EngineType.QWEN for p in available):
            return available
        reason = cloud_pinned_qwen_refusal(self.config)
        if not reason:
            return available
        self._surface_doc_event(
            state,
            "qwen_cloud_pin_refused",
            reason,
            log_label="qwen rung refused",
            console_label="qwen rung refused",
        )
        return [p for p in available if p.engine is not EngineType.QWEN]

    def _resolve_caption_engine_identity(self) -> str:
        """Identity of whichever caption engine ``_get_vision_engine`` would build.

        #238: ``_get_vision_engine`` returns three observably different caption
        producers depending on runtime reachability -- ``LocalFirstFigureEngine``
        (Ollama up), ``GeminiAPIEngine`` alone (Ollama down, an API key present),
        or ``None`` (neither reachable) -- and caption bytes differ across all
        three. This mirrors that same reachability check so ``_run_fingerprint``
        can tell them apart, without constructing engines or printing: it runs on
        every fingerprint call, not just when a figure is actually described.

        Memoized for the lifetime of the pipeline, same reasoning as
        ``_resolve_judge_model``/``_judge_model_cache``: ``_run_fingerprint`` is
        called once per page, and probing Ollama that often would add an HTTP
        round-trip per page for an identity that cannot change mid-run.

        Returns ``CAPTION_IDENTITY_NONE`` when neither engine is reachable --
        distinguishable from the field's own ``None``, which
        ``_run_fingerprint`` records when ``describe_figures`` is off and this
        resolver is never called at all (no probe in that case).
        """
        if self._caption_engine_identity_cache is not False:
            return self._caption_engine_identity_cache  # type: ignore[return-value]

        import os

        from socr.core.providers import zero_cap_pinned_forbids_cloud
        from socr.engines.gemini_api import OllamaFigureEngine

        ollama = OllamaFigureEngine()
        if ollama.is_available():
            identity = f"ollama:{ollama.model}"
        else:
            cloud_forbidden = getattr(
                self.config, "strict_local", False
            ) or zero_cap_pinned_forbids_cloud(self.config)
            api_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
            identity = (
                f"gemini:{self.config.gemini_model}"
                if (not cloud_forbidden and api_key)
                else CAPTION_IDENTITY_NONE
            )

        self._caption_engine_identity_cache = identity
        return identity

    def _record_judge_event(self, state: DocumentState, event) -> None:
        """Append a judge-side audit event unless emitted by an abandoned timeout worker."""
        token = getattr(_JUDGE_WORKER, "token", None)
        if token is not None:
            with _JUDGE_CALLS_LOCK:
                if token.get("abandoned"):
                    return
                state.events.append(event)
            return
        state.events.append(event)

    def _local_backend_is_openai_compatible(self) -> bool:
        """True when this run's local VLM is served over an OpenAI-compatible API.

        Two ways to be one, matching the gate ``QwenEngine.is_available``
        (``engines/qwen.py``) already uses to decide the qwen rung is usable:

        1. ``qwen_backend`` names an OpenAI-compatible backend explicitly.
        2. ``qwen_backend`` is ``"auto"`` AND ``VLLM_BASE_URL`` is set.

        Case 2 is not a corner case, it is the HPC deployment: ``is_available``
        short-circuits True on ``VLLM_BASE_URL`` alone ("vLLM path (e.g. HPC,
        where Ollama is forbidden on server GPUs)"), and ``PipelineConfig``
        adopts that variable into ``qwen_vllm_url`` in ``__post_init__`` while
        leaving ``qwen_backend`` at its ``"auto"`` default. So a user reaches
        "auto backend, remote vLLM server" by exporting ONE environment
        variable and never touching a flag — and treating that as Ollama is
        exactly #222's named failure: a healthy vLLM node reported dead, one
        timeout truncating a ``--strict-local`` run.

        An EXPLICIT ``qwen_backend`` always wins, in both directions:
        ``"ollama"`` stays Ollama even with ``VLLM_BASE_URL`` exported, because
        a value the user typed outranks one the environment happens to carry.
        """
        from socr.core.providers import qwen_auto_resolves_to_openai
        from socr.tables.extract import OPENAI_COMPATIBLE_BACKENDS

        backend = getattr(self.config, "qwen_backend", "")
        if backend in OPENAI_COMPATIBLE_BACKENDS:
            return True
        # GH-370 (cubic P2): case 2 lives in ONE place. Provenance recording
        # asks the same question, and a second copy of this rule is exactly the
        # execution/recording drift this ticket exists to remove.
        return qwen_auto_resolves_to_openai(self.config)

    def _local_backend_host(self) -> str:
        """Where this run's local Ollama daemon actually listens (GH-222)."""
        from socr.tables.extract import resolve_ollama_host

        return resolve_ollama_host(getattr(self.config, "ollama_host", None))

    def _trip_gemini_quota_circuit(self, state: DocumentState, detail: str) -> None:
        if self._gemini_quota_circuit_open:
            return
        from socr.core.audit_log import PAID_DISABLED_KIND, AuditEvent
        from socr.routing.gemini_quota import PAID_DISABLED_QUOTA_EXHAUSTED

        self._gemini_quota_circuit_open = True
        self._gemini_paid_disabled_reason = PAID_DISABLED_QUOTA_EXHAUSTED
        state.paid_disabled = {
            "reason": PAID_DISABLED_QUOTA_EXHAUSTED,
            "detail": (detail or "")[:500],
            "pages_skipped": self._gemini_circuit_skips,
        }
        state.events.append(
            AuditEvent(
                page_num=0,
                kind=PAID_DISABLED_KIND,
                engine="gemini",
                detail=(detail or PAID_DISABLED_QUOTA_EXHAUSTED)[:500],
                data={"paid_disabled": PAID_DISABLED_QUOTA_EXHAUSTED},
            )
        )
        if not self.config.quiet:
            console.print(
                "[red]Gemini paid OCR disabled for the rest of this run "
                "(quota/spending cap exhausted)[/red]"
            )
