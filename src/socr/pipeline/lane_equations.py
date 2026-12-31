"""Equation-lane and corrupt-math recovery mixin for ``UnifiedPipeline``.

W4-04 (T2a): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.audit_log import VISUAL_VALUES_NOT_TRANSCRIBED_KIND
from socr.core.config import EngineType
from socr.core import manifest as _manifest
from socr.core.born_digital import corrupt_math_mojibake_count
from socr.core.manifest import (
    garbled_math_suspect,
    glyph_short_model_output,
    judge_rejected_model_output,
    native_blocks_corrupt_math_hybrid,
    native_prose_layout_suspect,
)
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.ollama_utils import DEFAULT_OLLAMA_HOST
from socr.core.providers import is_cloud_model
from socr.core.result import (
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.pipeline._console import console
from socr.pipeline._shared import logger

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from socr.core.config import PipelineConfig
    from socr.core.providers import ProviderProfile
    from socr.core.state import DocumentState, PageState
    from socr.math.detect_equations import EquationRegion


class EquationLaneMixin:
    """Region-scoped equation lane, corrupt-math recovery, and math backend helpers."""

    if TYPE_CHECKING:
        EQUATION_LANE_BACKENDS: frozenset[str]
        config: PipelineConfig
        _scan_root: Path | None

        def _agentic_native_page(
            self, state: DocumentState, page_num: int, ps: PageState
        ) -> None: ...

        @staticmethod
        def _equation_lane_availability_refusal(reason: str) -> bool: ...

        def _render_chart_page_png(
            self, pdf_path: Path, page_num: int, figures_dir: Path
        ) -> str: ...

        def _guard_equation_sidecar_block(
            self,
            state: DocumentState,
            page_num: int,
            page_out: Any,
            result: Any,
            native_text: str,
            region_native_text: str | None = None,
        ) -> tuple[str, bool]: ...

        def _available_engines_for_agentic(self) -> list[ProviderProfile]: ...

        def _is_native_eligible_without_ocr(self, page_num: int, ps: PageState) -> bool: ...

        def _local_backend_host(self) -> str: ...

        def _page_has_tables(self, page_num: int, ps: PageState | None = None) -> bool: ...

    def _equation_region_lane_enabled(self) -> bool:
        """Run-level half of ``_is_equation_region_lane_page``: can the lane act at all.

        One predicate for the page test and for the #1080 preflight, so the
        startup check cannot require a model for a lane the run never starts.
        """
        return bool(
            self.config.equation_region_lane and self.config.agentic and not self.config.native_only
        )

    def _corrupt_math_recovery_enabled(self) -> bool:
        """Run-level half of ``_is_corrupt_math_recovery_page`` (shared with preflight)."""
        return bool(
            self.config.native_first
            and not self.config.native_only
            and self.config.recover_corrupt_math
        )

    def _clean_equation_recovery_enabled(self) -> bool:
        """Whether the GH-36b clean-equation reader runs (shared with preflight)."""
        return bool(self.config.recover_clean_equations) and bool(self.config.detect_equations)

    def _is_equation_region_lane_page(self, page_num: int, ps: PageState) -> bool:
        """P4-R: whether the region-scoped equation lane owns this page.

        The trigger is ``has_equations`` AS DETECTED -- no threshold, no count,
        no new signal. That is the ratified choice, made from the measured
        table in ``docs/log/2026-09-02_p4m-trigger-rates.md`` (36.1% of today's
        free lane, with no natural break in the math-character distribution that
        would justify inventing a cut). Over-routing is a cost, not a
        correctness risk, because the lane is advisory: it never replaces
        whole-page native prose.

        Excluded, and each for its own reason:
          * tables -- a mixed page is already routed by the table lane, and
            ``PageState.is_structure_class()`` stays table-only so the P2
            structure-class floor can never reach a page this predicate accepts;
          * corrupt math -- the GH-271 region lane owns those pages already;
          * shredded rotated native text -- the native slice is not a usable
            anchor for in-place attachment;
          * ``--native-only`` -- an explicit request for the free lane;
          * anything ``_is_native_eligible_without_ocr`` refuses (not
            born-digital, no native text, needs OCR enhancement), which goes to
            the ladder as a whole page regardless.
        """
        return bool(
            self._equation_region_lane_enabled()
            and self._is_native_eligible_without_ocr(page_num, ps)
            and ps.is_born_digital
            and ps.native_text
            and ps.has_equations
            and not ps.has_corrupt_math
            and not ps.native_rotated_text_shredded
            and not self._page_has_tables(page_num, ps)
        )

    def _corrupt_math_model_disabled_reason(self) -> str:
        """Why the direct equation-model call is forbidden by run policy."""
        from socr.core.providers import zero_cap_pinned_forbids_cloud

        model = self.config.math_model or ""
        is_cloud = is_cloud_model(model)
        if self.config.strict_local and is_cloud:
            return f"model call skipped: strict-local forbids remote model {model}"
        if is_cloud and zero_cap_pinned_forbids_cloud(self.config):
            return f"model call skipped: --max-cost-per-page 0 forbids remote model {model}"
        if is_cloud and (self.config.max_cost_per_page > 0 or self.config.cost_budget > 0):
            return "model call skipped: remote equation model has no configured price"
        return self._maths_model_refusal(model)

    def _is_corrupt_math_recovery_page(self, page_num: int, ps: PageState) -> bool:
        """Whether the corrupt-math region lane (default on) owns this page
        instead of whole-page OCR."""
        return bool(
            self._corrupt_math_recovery_enabled()
            and ps.is_born_digital
            and ps.native_text
            and ps.has_corrupt_math
            # #961: a scan's invisible OCR layer is not native prose to repair around
            # equations; the whole page goes to OCR (a hybrid would ship that old OCR while
            # the event claims OCR replaced it).
            and not ps.invisible_text_over_raster
            and not ps.invisible_text_scan_failed
            # #1156: the same reasoning as the two lines above, for the family the
            # drawing-order route finds. Argon, round 1: without this a flagged page with
            # corrupt maths is a math-recovery page, so it leaves whole-page OCR
            # altogether -- the model never reads it, the hybrid ships the earlier OCR
            # layer's prose, and on the Fed run that is GPU work skipped and never redone.
            # Excluding it here is strictly better than withholding inside the lane: the
            # page goes to OCR, so it reaches either an accepted reading or the floor.
            # The failed-scan key is included because an unreadable page is not prose to
            # repair around equations either -- the same reason #961 lists its own.
            and not getattr(ps, "prior_ocr_layer_suspect", False)
            # #960: the hybrid keeps this native prose and patches regions; on a page whose
            # math the layer garbled, the A/B found the hybrid unreadable and a whole-page
            # read correct (Pastel p4/p5/p10), so the whole page goes to OCR.
            and not garbled_math_suspect(ps)
            and not native_prose_layout_suspect(ps)
            and not has_unresolved_native_numeric_defect(ps)
            and not native_blocks_corrupt_math_hybrid(
                ps, table_flattened=_manifest.table_not_reconstructed_suspect(ps)
            )
            and not ps.native_rotated_text_shredded
            and not self._page_has_tables(page_num, ps)
        )

    def _recover_corrupt_math_page(
        self,
        state: DocumentState,
        page_num: int,
        output_dir: Path,
    ) -> PageOutput:
        """Build a crop-backed native-prose/LaTeX hybrid for one damaged page.

        The result deliberately remains ``WARNING``/``audit_passed=False``:
        structural LaTeX validation rejects malformed output but cannot prove that
        a parseable candidate matches the source mathematics.
        """
        from ocr_output_contract import doc_dir_for, relative_key

        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.math.accounting import corrupt_region_evidence
        from socr.math.recover import recover_math_regions, splice_math

        ps = state.pages[page_num]
        native_text = ps.native_text or ""
        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        crop_dir = doc_dir / "equations"
        regions = []
        error = ""
        model_disabled_reason = self._corrupt_math_model_disabled_reason()
        # #1063: on an OpenAI-compatible run the crop goes to that server under its
        # served model id; on Ollama both stay as before (``ocr`` default, the tag).
        math_model = self._maths_wire_model(self.config.math_model)
        math_backend = self._maths_backend_label()
        from socr.math.recover import CORRUPT_MATH_PROMPT, latex_for_image

        reader_failures: list[str] = []

        try:
            with open_pdf(state.handle.path) as pdf:
                regions = recover_math_regions(
                    pdf[page_num - 1],
                    ocr=self._maths_openai_ocr(CORRUPT_MATH_PROMPT, reader_failures)
                    or latex_for_image,
                    model=math_model,
                    host=self._local_backend_host(),
                    dpi=self.config.render_dpi,
                    crop_dir=crop_dir,
                    crop_ref_dir="equations",
                    page_num=page_num,
                    model_disabled_reason=model_disabled_reason,
                )
                text = splice_math(pdf[page_num - 1], native_text, regions)
        except Exception as exc:
            error = f"corrupt-equation region recovery failed: {exc}"
            logger.warning("%s on p%d", error, page_num)
            text = native_text

        # #165: span-level coverage evidence, recorded AFTER ``splice_math``
        # because that is what sets ``source_aligned`` -- before it, a resolved
        # region says a model returned syntax-valid LaTeX, not that the
        # replacement went into the body. Assigned unconditionally so a
        # reprocessed page cannot inherit the previous attempt's coverage; the
        # failure path above leaves ``regions`` empty, which is recorded as
        # "enumerated nothing" rather than as an absent field.
        ps.math_recovery_evidence = corrupt_region_evidence(regions, native_text)

        if not regions:
            unresolved = (
                "[corrupt equation unresolved: page detector flagged font corruption, "
                "but no recoverable region was retained]"
            )
            text = f"{text}\n\n{unresolved}" if text else unresolved

        recovered = sum(1 for region in regions if region.resolved)
        unresolved = len(regions) - recovered if regions else 1
        crop_paths = [region.crop_path for region in regions if region.crop_path]
        validation = [
            {
                "crop_path": region.crop_path,
                "source_text_aligned": region.source_aligned,
                "validation_ok": region.validation_ok,
                "validation_reason": region.validation_reason,
                "model_id": region.model_id,
                "attempts": region.attempts,
            }
            for region in regions
        ]
        crop_detail = (
            f"{len(crop_paths)} crop(s) retained as visual evidence"
            if crop_paths
            else "no crop was retained"
        )
        detail = (
            f"region-only corrupt-equation recovery adopted {recovered} syntax-valid "
            f"candidate(s) and left {unresolved} unresolved region(s); {crop_detail}; "
            "candidates are non-authoritative"
        )
        if reader_failures:
            detail += f"; reader failures: {'; '.join(dict.fromkeys(reader_failures))}"
        # Local math_model (default qwen3-vl:30b-a3b-instruct) is a known $0.00,
        # matching _equation_lane_call_cost; only an unpriced :cloud model records
        # None (unknown spend, Round 6 fail-closed rule).
        call_cost_usd = 0.0 if (model_disabled_reason or not is_cloud_model(math_model)) else None
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="corrupt_math_region_recovery",
                engine="native+math",
                detail=detail,
                data={
                    "recovered_regions": recovered,
                    "unresolved_regions": unresolved,
                    "crop_paths": crop_paths,
                    "regions": validation,
                    "validation_scope": "latex_syntax_only",
                    "semantic_fidelity_verified": False,
                    "model_id": math_model,
                    "backend": math_backend,
                    "cost_usd": call_cost_usd,
                    "model_call_skipped": bool(model_disabled_reason),
                    "model_disabled_reason": model_disabled_reason,
                    **({"reader_failures": reader_failures} if reader_failures else {}),
                    "error": error,
                },
            )
        )
        page_output = PageOutput(
            page_num=page_num,
            text=text,
            status=PageStatus.WARNING,
            engine="native+math",
            failure_mode=FailureMode.AUDIT_FAILED,
            error=error,
            audit_passed=False,
            audit_notes=[detail],
            provider_id="corrupt-math-region",
            provider_model=math_model,
            provider_backend=math_backend,
            skip_reason=model_disabled_reason,
            cost_usd=call_cost_usd,
        )
        if self.config.agentic:
            # Round 6: ``call_cost_usd`` is None whenever the model actually ran,
            # so this lane is the one that most needs the recorder -- the page's
            # spend is UNKNOWN, and the default 0.0 would persist a known zero
            # and hand a resumed run budget it never had.
            state.record_engine_run(
                EngineResult(
                    document_path=state.handle.path,
                    engine="native+math",
                    status=DocumentStatus.AUDIT_FAILED,
                    pages=[page_output],
                    model_version=math_model,
                    cost=call_cost_usd,
                    pages_processed=1,
                    audit_passed=False,
                    audit_notes=[detail],
                ),
                page_nums=[page_num],
            )
        return page_output

    def _equation_lane_backend_addressable(self, profile) -> bool:
        """Whether this lane's transport can reach ``profile`` under THIS config.

        Cold review round 3, finding 4. Reading ``profile.backend`` is not
        enough: the registry entry is a DECLARATION, and the same
        ``PROFILE_QWEN_LOCAL`` that declares ``ollama`` resolves through
        ``qwen_backend`` and lands on vLLM on an HPC deployment. The lane would
        then post a crop to the local Ollama socket on the strength of a rung
        that is actually serving somewhere else, and lend the call that rung's
        price and provenance. ``resolved_provenance`` is the function the
        manifest and the CLI invocation already agree on, so asking it is asking
        the same question the rest of the pipeline asks.

        ``auto`` is resolvable only in context: it means Ollama unless
        ``VLLM_BASE_URL`` is exported, which ``qwen_auto_resolves_to_openai``
        decides -- "not a corner case, it is the HPC deployment".
        """
        from socr.core.providers import qwen_auto_resolves_to_openai, resolved_provenance

        try:
            backend = (resolved_provenance(profile, self.config) or ("", ""))[0] or ""
        except Exception as exc:  # a resolver failure is doubt, and doubt refuses
            logger.debug("equation lane: cannot resolve backend for %s: %s", profile, exc)
            return False
        if backend == "auto":
            return not qwen_auto_resolves_to_openai(self.config)
        if backend in self.EQUATION_LANE_BACKENDS:
            return True
        # #1063: the lane also speaks /v1/chat/completions, but only to the run's
        # QWEN rung (the one server ``qwen_vllm_url`` names), and only when that
        # server's URL and model id are configured.
        return (
            getattr(profile, "engine", None) is EngineType.QWEN
            and self._maths_openai_served_model(backend) is not None
        )

    def _maths_resolved_backend(self) -> str:
        """The backend the run's qwen rung resolves to, "" when it cannot be resolved."""
        from socr.engines.qwen import resolve_qwen_intent

        try:
            return resolve_qwen_intent(self.config)[0] or ""
        except Exception as exc:  # a resolver failure is doubt, and doubt refuses
            logger.debug("maths readers: cannot resolve the qwen server: %s", exc)
            return ""

    def _maths_openai_selected(self, backend: str | None = None) -> bool:
        """Whether the run selects an OpenAI-compatible qwen backend (configured or not)."""
        from socr.tables.extract import OPENAI_COMPATIBLE_BACKENDS

        return (backend or self._maths_resolved_backend()) in OPENAI_COMPATIBLE_BACKENDS

    def _maths_openai_served_model(self, backend: str | None = None) -> str | None:
        """The model id the run's OpenAI-compatible qwen server serves, else ``None``.

        ``None`` means either the Ollama transport (``_maths_openai_selected`` is
        False) or an OpenAI-compatible backend that is selected but not configured
        (``_maths_model_refusal`` then refuses; it never falls back to Ollama). The
        id is ``resolve_qwen_intent``'s (a pinned model, else ``qwen_vllm_model``),
        the same one the OCR invocation and the table reader send, so a pinned model
        is honoured (#1073 is the table reader ignoring it).
        """
        from socr.engines.qwen import resolve_qwen_intent

        if not self._maths_openai_selected(backend):
            return None
        try:
            served = resolve_qwen_intent(self.config)[1]
        except Exception:
            return None
        if not (self.config.qwen_vllm_url and served):
            return None
        return served

    def _maths_model_refusal(self, lane_model: str) -> str:
        """Why the maths readers must not call out on this run, else "".

        Applies on an OpenAI-compatible run only; the Ollama path keeps its inline
        policy checks on the lane model, unchanged.

        * selected but unconfigured (no URL or model id): refused, never sent to
          Ollama instead;
        * ``math_model`` / ``clean_equation_model`` default to the Ollama tag, which
          here means "the run's qwen rung"; any other value is the operator's
          explicit choice and a server serves one model, so it is refused rather
          than silently replaced by the served model;
        * cloud policy runs on the model that will ACTUALLY be called: a pinned
          ``x:cloud`` served model must not slip past ``--strict-local`` or a zero
          cost cap because the lane's own tag was local.
        """
        from socr.core.providers import zero_cap_pinned_forbids_cloud
        from socr.math.recover import DEFAULT_MODEL

        if not self._maths_openai_selected():
            return ""
        served = self._maths_openai_served_model()
        if served is None:
            return (
                "model call skipped: the qwen backend is OpenAI-compatible but its URL or "
                "model id is not configured; not falling back to Ollama"
            )
        if lane_model not in (DEFAULT_MODEL, served):
            return (
                f"model call skipped: {lane_model} is not served by the OpenAI-compatible "
                f"server (it serves {served}); leave the maths model at its default or set it "
                "to the served id"
            )
        if is_cloud_model(served):
            if self.config.strict_local:
                return f"model call skipped: strict-local forbids remote model {served}"
            if zero_cap_pinned_forbids_cloud(self.config):
                return f"model call skipped: --max-cost-per-page 0 forbids remote model {served}"
            if self.config.max_cost_per_page > 0 or self.config.cost_budget > 0:
                return "model call skipped: remote equation model has no configured price"
        return ""

    def _maths_backend_label(self) -> str:
        """The provenance label of the transport the maths readers use."""
        return "openai-compatible" if self._maths_openai_served_model() else "ollama-compatible"

    def _maths_wire_model(self, lane_model: str) -> str:
        """The model id actually sent: the served id on an OpenAI-compatible run."""
        served = self._maths_openai_served_model()
        return (
            served
            if served is not None and not self._maths_model_refusal(lane_model)
            else (lane_model)
        )

    def _maths_openai_ocr(self, prompt: str, failures: list[str] | None = None):
        """An ``ocr(png, *, model, host)`` callable posting to the qwen server, or ``None``.

        ``None`` on an Ollama run, so the default Ollama transport is untouched.
        """
        if self._maths_openai_served_model() is None:
            return None
        from socr.math.recover import latex_for_image_openai

        base_url = self.config.qwen_vllm_url

        def _ocr(png: bytes, *, model: str, host: str = "") -> str:
            del host  # the Ollama host is irrelevant to this transport
            return latex_for_image_openai(
                png, model=model, base_url=base_url, prompt=prompt, failures=failures
            )

        return _ocr

    def _equation_lane_serves(self, profile, model: str) -> bool:
        """Whether ``profile`` is the rung ``model`` names (#1063).

        The registry tag, or on an OpenAI-compatible run the id that rung is
        actually serving: the default lane model is the Ollama tag, but the same
        rung answers to the served id once ``qwen_backend`` lands on vLLM.
        """
        if (getattr(profile, "model", "") or "") == model:
            return True
        if getattr(profile, "engine", None) is not EngineType.QWEN:
            return False
        served = self._maths_openai_served_model()
        return served is not None and model == served

    def _equation_lane_provider(self, available_profiles=None):
        """The ladder rung that can serve the clean-equation model, or why not.

        Returns ``(profile, reason)``; exactly one is populated.

        Cold review round 2, structural ruling: the lane does not re-implement
        the ladder's guarantees, it uses them. Candidates are filtered by
        ``--strict-local`` and then run through ``provider_ladder`` with the
        SAME ``per_page_only`` / ``max_cost_per_page`` arguments
        ``_phase_agentic`` uses to build the routing ladder, so a rung priced
        out of the ladder is priced out of this lane by construction rather
        than by a second copy of the rule.

        Selection is then ``(model, backend)``: the model tag the lane is about
        to send AND a backend this lane's transport can address. Round 1 matched
        the model alone, which let a same-model vLLM rung authorise an Ollama
        call and then lend it its price and provenance (finding 4).

        Fail-closed: no rung, no call, native prose ships.
        """
        from socr.core.providers import TIER_LOCAL, provider_ladder, zero_cap_pinned_forbids_cloud
        from socr.math.recover import DEFAULT_MODEL

        model = self.config.clean_equation_model or DEFAULT_MODEL
        is_cloud = is_cloud_model(model)
        if self.config.strict_local and is_cloud:
            return None, f"model call skipped: strict-local forbids remote model {model}"
        if is_cloud and zero_cap_pinned_forbids_cloud(self.config):
            return None, f"model call skipped: --max-cost-per-page 0 forbids remote model {model}"
        if is_cloud and (self.config.max_cost_per_page > 0 or self.config.cost_budget > 0):
            return None, "model call skipped: remote equation model has no configured price"

        maths_refusal = self._maths_model_refusal(model)
        if maths_refusal:
            return None, maths_refusal

        profiles = (
            list(available_profiles)
            if available_profiles is not None
            else list(self._available_engines_for_agentic())
        )
        if self.config.strict_local:
            profiles = [p for p in profiles if getattr(p, "tier", None) == TIER_LOCAL]

        ladder = provider_ladder(
            profiles,
            per_page_only=True,
            max_cost_per_page=self.config.max_cost_per_page,
            zero_cap_pinned=self.config.max_cost_per_page_pinned,
        )
        for profile in ladder:
            if not self._equation_lane_serves(profile, model):
                continue
            if self._equation_lane_backend_addressable(profile):
                return profile, ""

        # Name the ACTUAL reason, so an operator can tell "nothing is running"
        # from "you priced it out" from "that rung cannot serve this transport".
        same_model = [p for p in profiles if self._equation_lane_serves(p, model)]
        if not same_model:
            served = ", ".join(sorted(getattr(p, "id", "") or "?" for p in profiles)) or "none"
            return None, (
                f"model call skipped: no available provider serves the equation model "
                f"{model} (available: {served}); the page ships its native prose unchanged"
            )
        wrong_backend = [p for p in same_model if not self._equation_lane_backend_addressable(p)]
        if len(wrong_backend) == len(same_model):
            from socr.core.providers import resolved_provenance

            resolved = []
            for p in same_model:
                try:
                    resolved.append((resolved_provenance(p, self.config) or ("?", ""))[0] or "?")
                except Exception:
                    resolved.append("?")
            backends = ", ".join(sorted(set(resolved)))
            return None, (
                f"model call skipped: {model} resolves to backend(s) {backends} under this "
                f"configuration, which this lane's transport cannot address"
            )
        return None, (
            f"model call skipped: every rung serving {model} is priced above "
            f"--max-cost-per-page ({self.config.max_cost_per_page})"
        )

    def _equation_lane_remaining_budget(self, state: DocumentState) -> float | None:
        """Paid budget still available to this page, or None when uncapped.

        The same computation, and the same fail-closed rule, the generic OCR
        branch applies before ``route_page``: an unmetered earlier call makes
        the remaining budget unknowable, and an unknown subtotal must never be
        treated as zero spend. Cold review round 2, finding 3.
        """
        if self.config.cost_budget <= 0:
            return None
        total_cost = state.total_cost
        if total_cost is None:
            return 0.0
        return max(self.config.cost_budget - total_cost, 0.0)

    def _equation_lane_call_cost(self, profile, calls: int) -> float:
        """What ``calls`` region reads on ``profile`` cost, as a KNOWN number.

        Cold review round 1, finding 3. The lane used to stamp ``cost_usd=None``
        (unknown) and append no ``EngineResult``, which made an executed model
        call invisible to ``--cost-budget`` live and, on resume, turned
        ``state.total_cost`` into None -- so the SAME document routed a later
        page differently live than resumed. A local profile is priced 0.00,
        which is a known number and not an unknown one.

        One region read is charged as one page-equivalent at the serving
        profile's rate. That is the only unit the profile publishes; it is an
        estimate for a whole-page call and this is a crop, so it is an upper
        bound, and for every local rung it is exactly zero either way.
        """
        rate = float(getattr(profile, "cost_per_page_usd", 0.0) or 0.0)
        return rate * max(calls, 0)

    def _meter_equation_lane_calls(
        self,
        state: DocumentState,
        ps: PageState,
        page_num: int,
        profile,
        model: str,
        calls_made: int,
    ) -> None:
        """Record the lane's executed model calls in ``state.engine_runs``.

        Cold review round 1, finding 3. Without this the calls were invisible to
        ``--cost-budget``, ``--max-cost-per-page``, the reported total, the
        metadata and the resume ledger. A local rung costs 0.00 -- a KNOWN
        number -- so recording it never makes the total unknown, and recording
        it is what keeps a resumed run's arithmetic identical to a live one.

        Also stamps the cost on the page's current output so a page whose
        reading was REJECTED still carries the spend the refused call cost; the
        resume path rebuilds its ``EngineResult`` from that field.
        """
        if calls_made <= 0:
            return
        cost = self._equation_lane_call_cost(profile, calls_made)
        if ps.best_output is not None:
            ps.best_output.cost_usd = cost
        state.record_engine_run(
            EngineResult(
                document_path=state.handle.path,
                engine="native+equations",
                status=DocumentStatus.SUCCESS,
                pages=[ps.best_output] if ps.best_output is not None else [],
                model_version=model,
                cost=cost,
                pages_processed=1,
                audit_passed=True,
            ),
            page_nums=[page_num],
        )

    def _detect_and_crop_equation_page(
        self,
        state: DocumentState,
        page_num: int,
        output_dir: Path,
        *,
        page=None,
    ) -> list[EquationRegion]:
        """Detect display-equation regions on one page and save crop PNGs.

        If ``page`` is provided (a ``fitz.Page``), detection and crop rendering
        reuse it directly without opening the document again. If omitted or None,
        opens the PDF for the duration of this call.

        Returns the detected ``EquationRegion`` records in page-vertical order,
        each carrying geometry, ``source_text``, ``equation_label``, and the
        absolute ``crop_path`` (or None if crop render failed).
        """
        from ocr_output_contract import doc_dir_for, relative_key

        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.math.detect_equations import (
            EquationDetectionResult,
            detect_display_equations,
            save_equation_crops,
        )

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        equations_dir = doc_dir / "equations"

        if page is None:
            try:
                with open_pdf(state.handle.path) as pdf:
                    try:
                        p = pdf[page_num - 1]
                    except IndexError:
                        logger.warning(
                            "equation detection: page %d out of range (skipping)", page_num
                        )
                        return []
                    return self._detect_and_crop_equation_page(
                        state,
                        page_num,
                        output_dir,
                        page=p,
                    )
            except Exception as exc:
                logger.warning("equation detection: cannot open PDF for page %d: %s", page_num, exc)
                return []

        det: EquationDetectionResult = detect_display_equations(page, page_num)
        if not det.regions:
            return []

        save_equation_crops(det.regions, page, equations_dir, dpi=self.config.render_dpi)

        for region_index, region in enumerate(det.regions):
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="equation_region_detected",
                    engine="detect_equations",
                    detail=(
                        f"display-equation region detected "
                        f"(bbox={region.source_bbox!r}, "
                        f"eq_num={region.has_eq_number}, "
                        f"crop={region.crop_path!r})"
                    ),
                    data={
                        "source_bbox": list(region.source_bbox),
                        "padded_bbox": list(region.bbox),
                        "has_eq_number": region.has_eq_number,
                        "crop_path": region.crop_path,
                        "detection_time_s": det.detection_time_s,
                        "source_text": region.source_text,
                        "equation_label": region.equation_label,
                        "region_index": region_index,
                    },
                )
            )

        return det.regions

    def _agentic_equation_region_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        output_dir: Path,
        available_profiles=None,
        *,
        ocr=None,
    ) -> None:
        """P4-R: read this page's display-equation regions and attach what survives.

        The page's floor is the ORDINARY native page, built first by
        ``_agentic_native_page`` so a lane that attaches nothing ships bytes,
        status, ``audit_passed`` and audit events identical to a run with the
        lane off. Everything below is additive on top of that floor.

        Per region: crop (already saved by the model-free detector) -> local VLM
        -> 1A structural gate -> numeric-presence REJECTION guard -> in-place
        attachment beside the region's own native slice. Any step that fails
        drops that ONE region's reading and leaves the page text untouched; it
        never demotes the page, never flips ``audit_passed`` (the winner-selection
        flag), and never lets a whole-page model read compete with native prose.
        """
        from socr.core.audit_log import AuditEvent
        from socr.math.equation_latex import (
            attach_equation_sidecars_in_place,
            contract_delimiter_violation,
            process_equation_region,
        )
        from socr.math.recover import DEFAULT_MODEL
        from socr.math.validate_latex import EQUATION_LATEX_PROMPT
        from socr.tables.escalation_canary import (
            PRESENCE_INVENTED,
            PRESENCE_UNVERIFIABLE,
            region_presence_verdict,
            text_value_tokens,
        )

        # 1. The floor. Identical to the lane-off page in every respect.
        self._agentic_native_page(state, page_num, ps)
        baseline = ps.best_output
        native_text = ps.native_text or ""

        # 2. Deterministic, model-free region location. The page trigger is
        #    ``has_equations``; this detector is the LOCATOR, not a second
        #    trigger -- a signalled page with no display region simply has
        #    nothing to read, costs no model call, and ships the floor.
        try:
            regions = self._detect_and_crop_equation_page(state, page_num, output_dir)
        except Exception as exc:
            logger.warning("equation lane: region detection failed on p%d: %s", page_num, exc)
            regions = []
            # #140: recorded even on the failure path -- "detection never ran"
            # is exactly the "no evidence retained" case the accounting reads,
            # never a false "nothing was damaged".
            ps.equation_region_evidence = {"regions_total": 0, "regions_covered": 0}
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="equation_lane_detection_failed",
                    engine="native+equations",
                    detail=(
                        "display-equation region detection failed; the page ships its "
                        "native prose unchanged"
                    ),
                    data={"error_type": type(exc).__name__, "error": str(exc)},
                )
            )
        if not regions:
            # #140: zero regions located is itself a coverage verdict -- a page
            # detected as math-font typeset whose lane found nothing to attach.
            ps.equation_region_evidence = {"regions_total": 0, "regions_covered": 0}
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="equation_lane_no_region",
                    engine="native+equations",
                    detail=(
                        "page carries the equation signal but no display-equation region "
                        "was located; no model call was made and the native prose ships "
                        "unchanged"
                    ),
                    data={"has_equations": bool(ps.has_equations), "regions": 0},
                )
            )
            return

        # #140: the denominator for coverage -- how many regions the lane
        # actually enumerated on this page, regardless of what happens to
        # each below. Assigned unconditionally (mirrors ``corrupt_region_
        # evidence``'s own comment): a page reprocessed under a different
        # provider state must not inherit a stale prior attempt's count.
        regions_total = len(regions)
        ps.equation_region_evidence = {"regions_total": regions_total, "regions_covered": 0}

        model = self.config.clean_equation_model or DEFAULT_MODEL
        profile, skip_reason = self._equation_lane_provider(available_profiles)
        # #1063: the id sent on the wire (the served id on an OpenAI-compatible run).
        model = self._maths_wire_model(model)
        reader_failures: list[str] = []
        if ocr is None:
            ocr = self._maths_openai_ocr(EQUATION_LATEX_PROMPT, reader_failures)
        host = self._local_backend_host()
        calls_made = 0
        rate = float(getattr(profile, "cost_per_page_usd", 0.0) or 0.0)
        remaining_budget = self._equation_lane_remaining_budget(state)
        spent_here = 0.0
        # Cold review round 1 finding 5, tightened in round 2. The latch means
        # exactly one thing: THE EQUATION MODEL DID NOT RUN ON THIS PAGE, for a
        # reason the run fingerprint does not describe. Provider availability is
        # transient external state, so a page skipped because nothing was up
        # would otherwise be written terminal SUCCESS and restored forever,
        # leaving a default-on lane permanently inert on that page.
        #
        # Set for unavailability (round 2: regardless of ``strict_local`` -- a
        # strict-local run whose local rung is briefly down did not run the
        # model either) and, below, for a transport failure. NOT set for refusals
        # the fingerprint DOES describe -- strict-local versus a cloud model, or
        # a budget/cap decision -- because those are identical on every rerun
        # under the same config, so latching them would make the document
        # permanently unskippable while changing nothing.
        if profile is None and self._equation_lane_availability_refusal(skip_reason):
            ps.equation_lane_retry_pending = True

        if not self.config.quiet:
            console.print(
                f"  p{page_num}: [cyan]equation region lane [{model}] "
                f"({len(regions)} region(s))[/cyan]"
            )

        attachable: list = []
        for region_index, region in enumerate(regions):
            crop_path = region.crop_path
            crop_ref = f"equations/{Path(crop_path).name}" if crop_path else ""
            # Cold review round 2, finding 3: the per-page cap and the remaining
            # document budget are checked BEFORE each call, and region reads
            # count CUMULATIVELY -- two reads on one page cost twice the rate,
            # and the cap is per page. Accounting after an unauthorised call
            # does not make a cap respected.
            budget_reason = ""
            if rate > 0.0:
                cap = self.config.max_cost_per_page
                if cap > 0 and spent_here + rate > cap:
                    budget_reason = (
                        f"per-page cost cap reached: {spent_here:.4f} already spent on this "
                        f"page and one more region read at {rate:.4f} would exceed "
                        f"--max-cost-per-page {cap}"
                    )
                elif remaining_budget is not None and spent_here + rate > remaining_budget:
                    budget_reason = (
                        f"document cost budget exhausted: {remaining_budget:.4f} remained and "
                        f"one more region read at {rate:.4f} would exceed it"
                    )
            if skip_reason or budget_reason or not crop_path:
                reason = skip_reason or budget_reason or "no crop was retained for this region"
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_unvalidated",
                        engine="native+equations",
                        detail=(
                            f"no LaTeX candidate for region {region_index} ({reason}); "
                            "native text for the region is unchanged"
                        ),
                        data={
                            "region_index": region_index,
                            "crop_path": crop_path,
                            "model_id": model,
                            "model_call_skipped": True,
                            "skip_reason": reason,
                            "validation_ok": False,
                        },
                    )
                )
                continue

            result = process_equation_region(
                region_index=region_index,
                page_num=page_num,
                crop_path=crop_path,
                native_text=region.source_text or "",
                source_text=region.source_text or "",
                crop_ref=crop_ref,
                ocr=ocr,
                model=model,
                host=host,
            )
            calls_made += 1
            spent_here += rate

            # Cold review round 1, finding 1: a reading carrying a delimiter the
            # output contract owns is refused outright. `process_equation_region`
            # already fails such a candidate at the contract gate; this branch
            # exists so the refusal lands under its OWN audit kind instead of
            # being filed as an ordinary validation miss -- a model writing page
            # boundaries into a page body is worth being able to grep for.
            markup_violation = contract_delimiter_violation(result.raw_latex)
            if markup_violation:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_unsafe_markup",
                        engine="native+equations",
                        detail=(
                            f"region {region_index} reading refused: {markup_violation}; "
                            "embedding it would let a model reading split the document, so "
                            "the page keeps its native prose and is NOT demoted"
                        ),
                        data={
                            "region_index": region_index,
                            "crop_path": crop_path,
                            "model_id": model,
                            "violation": markup_violation,
                            "raw_latex": result.raw_latex,
                        },
                    )
                )
                continue

            if not result.raw_latex.strip():
                # Cold review round 2, finding 5: ``latex_for_crop`` returns ""
                # when the transport fails (unreadable crop, URLError, timeout,
                # a response with no body). A provider was present at selection
                # time and the model still did not run, so the page is NOT a
                # finished result. Conservative by design: a model that genuinely
                # answers with nothing is indistinguishable here and costs a
                # retry, which is the safe direction.
                ps.equation_lane_retry_pending = True

            if not (result.validation_ok and result.raw_latex.strip()):
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_unvalidated",
                        engine="native+equations",
                        detail=(
                            f"region {region_index} produced no 1A-valid LaTeX "
                            f"({result.validation_reason}); native text for the region "
                            "is unchanged"
                        ),
                        data={
                            "region_index": region_index,
                            "crop_path": crop_path,
                            "model_id": model,
                            "model_call_skipped": False,
                            "validation_ok": result.validation_ok,
                            "validation_reason": result.validation_reason,
                            **(
                                {"reader_failures": list(dict.fromkeys(reader_failures))}
                                if reader_failures
                                else {}
                            ),
                        },
                    )
                )
                continue

            # Ruling 4: numeric presence is a REJECTION guard, not an acceptance
            # contract. Containment is one-way and proves only "not invented" --
            # never that a value is correctly placed or bound.
            encoding_suspect = bool(getattr(ps, "has_encoding_hygiene_suspect", False))
            corrupt_math = bool(ps.has_corrupt_math)
            verdict = region_presence_verdict(
                native_text,
                result.raw_latex,
                encoding_suspect=encoding_suspect,
                corrupt_math=corrupt_math,
            )
            if verdict.status == PRESENCE_INVENTED:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_rejected",
                        engine="native+equations",
                        detail=(
                            f"region {region_index} reading rejected by the numeric-presence "
                            f"guard ({verdict.reason}); the page keeps its native prose and "
                            "is NOT demoted"
                        ),
                        data={
                            "region_index": region_index,
                            "crop_path": crop_path,
                            "model_id": model,
                            "presence_status": verdict.status,
                            "presence_reason": verdict.reason,
                            "invented": list(verdict.invented),
                            "oracle_size": verdict.oracle_size,
                            "raw_latex": result.raw_latex,
                        },
                    )
                )
                continue

            # GH-522: an UNVERIFIABLE verdict is an ABSTENTION, not a pass. The
            # guard returns it when the page has no numeric oracle, or when the
            # text layer shows decode damage (ruling 4: never FAIL on damaged
            # text). Attaching regardless put a crop-backed LaTeX sidecar --
            # possibly carrying invented values -- beside the authoritative
            # native slice, tagged only by `presence_status` on an audit event
            # that a reader of the .md never sees.
            #
            # Refused under two narrowings, both load-bearing (GH-543 corrected
            # the first, which this lane shipped too broad):
            #
            #  - only when the TEXT LAYER IS DAMAGED. UNVERIFIABLE also covers
            #    "the page has no numeric oracle", and there a numeral in the
            #    reading is usually NOTATION -- the 2 in `E = mc^2`, an equation
            #    tag -- not a data value. Refusing on that convicts notation-only
            #    LaTeX on prose pages. The damaged-text case is the one this
            #    ticket is about: an oracle exists but cannot be trusted.
            #  - only when the reading HAS numeric tokens. A pure-symbol equation
            #    carries nothing that can be invented, and dropping those would
            #    discard safe LaTeX -- the "dropped is worse than missing" half
            #    of the corpus rule.
            #
            # So the test is the CANDIDATE's own numbers, read with the same
            # extractor the guard itself uses, not the verdict alone.
            #
            # The crop stays on disk exactly as for a rejection, so the reading
            # remains available to anyone who wants to check it by hand. The page
            # is NOT demoted and native prose stays: this removes an unchecked
            # addition, it does not take anything away.
            if verdict.status == PRESENCE_UNVERIFIABLE and (encoding_suspect or corrupt_math):
                unchecked = text_value_tokens(result.raw_latex)
                if unchecked:
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="equation_region_reading_unverifiable",
                            engine="native+equations",
                            detail=(
                                f"region {region_index} reading NOT attached: it carries "
                                f"{sum(unchecked.values())} numeric value(s) the presence "
                                f"guard could not check ({verdict.reason}); the page keeps "
                                "its native prose and is NOT demoted"
                            ),
                            data={
                                "region_index": region_index,
                                "crop_path": crop_path,
                                "model_id": model,
                                "presence_status": verdict.status,
                                "presence_reason": verdict.reason,
                                "unchecked_values": sorted(unchecked.elements()),
                                "oracle_size": verdict.oracle_size,
                                "raw_latex": result.raw_latex,
                            },
                        )
                    )
                    continue

            result.presence_status = verdict.status
            result.presence_reason = verdict.reason
            attachable.append(result)

        # Cold review round 1, finding 3: every executed call is metered before
        # any early return below, so a rejected or unaligned reading cannot
        # erase the spend it cost.
        self._meter_equation_lane_calls(state, ps, page_num, profile, model, calls_made)

        if not attachable:
            return

        text, unaligned = attach_equation_sidecars_in_place(native_text, attachable)
        unaligned_set = set(unaligned)
        # #140: the actual numerator -- a region only counts as covered once it
        # has an aligned, attached reading in the shipped body, not merely a
        # syntax-valid model return (``attachable`` still includes readings
        # ``attach_equation_sidecars_in_place`` could not place).
        ps.equation_region_evidence = {
            "regions_total": regions_total,
            "regions_covered": sum(1 for r in attachable if r.region_index not in unaligned_set),
        }
        for result in attachable:
            if result.region_index in unaligned_set:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_unaligned",
                        engine="native+equations",
                        detail=(
                            f"region {result.region_index}'s native slice was not found in "
                            "the page text, so its reading was dropped rather than appended "
                            "somewhere it does not belong"
                        ),
                        data={
                            "region_index": result.region_index,
                            "crop_path": result.crop_path,
                            "model_id": model,
                            "source_text": result.source_text,
                        },
                    )
                )
            else:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_region_reading_attached",
                        engine="native+equations",
                        detail=(
                            f"region {result.region_index}: crop-backed, 1A-validated LaTeX "
                            "attached beside its own native slice; the native text is "
                            "retained and remains authoritative"
                        ),
                        data={
                            "region_index": result.region_index,
                            "crop_path": result.crop_path,
                            "crop_ref": result.crop_ref,
                            "model_id": model,
                            "presence_status": getattr(result, "presence_status", ""),
                            "presence_reason": getattr(result, "presence_reason", ""),
                            "validation_scope": "latex_syntax_only",
                            "semantic_fidelity_verified": False,
                        },
                    )
                )

        if text == native_text:
            return

        # A passing winner, never a demotion: status / audit_passed / failure_mode
        # are carried from the native floor rather than restated, so this lane
        # cannot upgrade or demote a page relative to the lane-off run.
        #
        # ``cost_usd`` carries the metered figure, never None: the resume path
        # rebuilds an ``EngineResult`` from this field, and an unknown there
        # makes the whole run's total cost unknown and fails every later paid
        # rung closed (finding 3).
        attached_out = replace(
            baseline,
            text=text,
            engine="native+equations",
            provider_id=(getattr(profile, "id", "") or "equation-region-lane"),
            provider_model=model,
            provider_backend=(getattr(profile, "backend", "") or "ollama-compatible"),
            cost_usd=self._equation_lane_call_cost(profile, calls_made),
        )
        ps.attempts.append(attached_out)
        ps.best_output = attached_out

    def _agentic_math_recovery_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        output_dir: Path,
        chart_winner_pages: set[int],
        chart_figures_dir: Path | None,
    ) -> None:
        """Run the region-only corrupt-equation lane for one page.

        R4 (behaviour-identical extraction): verbatim the
        ``if page_num in math_recovery_pages:`` branch of ``_phase_agentic``'s
        page loop. GH-271: this lane owns the page before whole-page OCR and
        leaves the surrounding native prose untouched.

        When the page is ALSO a chart winner, the mandatory chart PNG is retained
        alongside the region hybrid and the arbitration is recorded — a page whose
        chart competed with an equation always leaves a trace naming which lane
        took it and why.
        """
        if not self.config.quiet:
            console.print(
                f"  p{page_num}: [cyan]corrupt-equation region lane "
                f"[{self._maths_wire_model(self.config.math_model)}][/cyan]"
            )
        math_out = self._recover_corrupt_math_page(state, page_num, output_dir)
        if page_num in chart_winner_pages:
            from socr.core.audit_log import AuditEvent as _MathChartEvent

            chart_png_ref = ""
            chart_render_error = ""
            if chart_figures_dir is not None:
                try:
                    saved_png = self._render_chart_page_png(
                        state.handle.path,
                        page_num,
                        chart_figures_dir,
                    )
                    chart_png_ref = (
                        f"![Chart page {page_num}]({chart_figures_dir.name}/{Path(saved_png).name})"
                    )
                except (RuntimeError, OSError) as exc:
                    chart_render_error = str(exc)
            else:
                chart_render_error = "figures directory unavailable"

            if chart_png_ref:
                math_out.text = f"{math_out.text.rstrip()}\n\n{chart_png_ref}"
                math_out.audit_notes.append(
                    "chart asset retained alongside corrupt-equation recovery"
                )
            else:
                # GH-568: the FLAG too, not only the event. The chart-only path
                # sets it (PP-7-R1) so `_winning_page_output`, the sidecar and
                # every disposition trigger that ORs it stay honest; this path
                # appended the event alone, leaving the audit log saying the
                # render failed while PageState and the sidecar said it had
                # not. The math hybrid already ships WARNING, so this is not a
                # SUCCESS restamp today -- it is a metadata lie for the
                # consumers that read the flag, resume included.
                ps.chart_asset_render_failed = True
                state.events.append(
                    _MathChartEvent(
                        page_num=page_num,
                        kind="chart_asset_render_failed",
                        engine="native+math",
                        detail=chart_render_error,
                    )
                )

            state.events.append(
                _MathChartEvent(
                    page_num=page_num,
                    kind="chart_math_arbitration",
                    engine="native+math",
                    detail=(
                        "both chart marks and corrupt-equation signals fired; "
                        "the region hybrid retained the mandatory chart PNG"
                        if chart_png_ref
                        else "both chart marks and corrupt-equation signals fired; "
                        "chart rendering failed and the region hybrid stayed WARNING"
                    ),
                    data={
                        "winner": ("native+math+chart_asset" if chart_png_ref else "native+math"),
                        "chart_png_rendered": bool(chart_png_ref),
                        "chart_png_path": chart_png_ref,
                    },
                )
            )
            state.events.append(
                _MathChartEvent(
                    page_num=page_num,
                    kind="chart_asset_page",
                    engine="chart_asset",
                    detail=(
                        "visual chart semantics represented as image asset alongside "
                        "the corrupt-equation region hybrid; data values not transcribed"
                    ),
                    data={
                        "png_saved": bool(chart_png_ref),
                        "png_path": chart_png_ref,
                    },
                )
            )
            state.events.append(
                _MathChartEvent(
                    page_num=page_num,
                    kind=VISUAL_VALUES_NOT_TRANSCRIBED_KIND,
                    engine="chart_asset",
                    detail=(
                        "in-image text on this figure -- axis labels, legend, any embedded "
                        "table -- is preserved only in the page image; it is not in the "
                        "markdown and no model read it"
                        if chart_png_ref
                        else "in-image text on this figure is preserved NOWHERE: it is not "
                        "in the markdown, no model read it, and the page image failed to save"
                    ),
                    data={"png_saved": bool(chart_png_ref), "png_path": chart_png_ref},
                )
            )
        ps.attempts.append(math_out)
        ps.best_output = math_out
        ps.corrupt_math_hybrid = math_out

    def _maybe_build_mixed_corrupt_math_floor(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        output_dir: Path,
        chart_winner_pages: set[int],
        chart_figures_dir: Path | None,
    ) -> None:
        """Build the crop-backed ``native+math`` floor after whole-page OCR fails to win
        on a mixed page (real ``ðÞþ¼½¾`` equation mojibake + C0 control byte / sign defect).

        Whole-page OCR gets first shot so a clean VLM reading can replace both the C0 bytes
        and the mojibake with 0 U+FFFD; when no whole-page model reading can ship, retaining
        the equation crops beats falling back to bare mojibake native text.
        """
        flattened = _manifest.table_not_reconstructed_suspect(ps)
        if not (
            self._corrupt_math_recovery_enabled()
            and not self.config.native_only
            and ps.corrupt_math_hybrid is None
            and ps.is_born_digital
            and ps.native_text
            and ps.has_corrupt_math
            and not flattened
            and corrupt_math_mojibake_count(ps.native_text or "") > 0
            and not ps.invisible_text_over_raster
            and not ps.invisible_text_scan_failed
            and not getattr(ps, "prior_ocr_layer_suspect", False)
            and not garbled_math_suspect(ps)
            and not native_prose_layout_suspect(ps)
            and not has_unresolved_native_numeric_defect(ps)
            and not ps.native_rotated_text_shredded
            and not self._page_has_tables(page_num, ps)
        ):
            return
        if ps.best_output is not None and ps.best_output.audit_passed:
            return
        if (
            glyph_short_model_output(ps) is not None
            or judge_rejected_model_output(ps, table_flattened=False) is not None
        ):
            return
        prev_best = ps.best_output
        self._agentic_math_recovery_page(
            state, page_num, ps, output_dir, chart_winner_pages, chart_figures_dir
        )
        if prev_best is not None and not (prev_best.engine or "").startswith("native"):
            ps.best_output = prev_best

    def _detect_and_crop_equations(
        self,
        state: DocumentState,
        page_nums: list[int],
        output_dir: Path,
    ) -> dict[int, list[EquationRegion]]:
        """GH-36a: detect display-equation regions and save crop PNGs.

        Runs the deterministic, model-free detector on each page in
        ``page_nums``.  Saves a crop PNG for every detected region to
        ``equations/`` beside the figures directory, and records provenance in
        ``state.events`` (AuditEvent kind ``equation_region_detected``).

        Returns detected ``EquationRegion`` records grouped by 1-indexed page_num.

        No text is modified, no model is called.  This is DETECTION + EVIDENCE
        only; the engine/validation/splice layer is GH-36b / P4-R.
        """
        from ocr_output_contract import doc_dir_for, relative_key

        from socr.core.pdf import open_pdf

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        equations_dir = doc_dir / "equations"

        results: dict[int, list[EquationRegion]] = {p: [] for p in page_nums}
        try:
            pdf = open_pdf(state.handle.path)
        except Exception as exc:
            logger.warning("equation detection: cannot open PDF: %s", exc)
            return results

        try:
            for page_num in page_nums:
                try:
                    page = pdf[page_num - 1]
                except IndexError:
                    logger.warning("equation detection: page %d out of range (skipping)", page_num)
                    continue

                regions = self._detect_and_crop_equation_page(
                    state,
                    page_num,
                    output_dir,
                    page=page,
                )
                results[page_num] = regions
        finally:
            pdf.close()

        total_regions = sum(len(regs) for regs in results.values())
        if total_regions and not self.config.quiet:
            console.print(
                f"  [dim]GH-36a: {total_regions} equation region(s) detected "
                f"and cropped to {equations_dir}[/dim]"
            )

        return results

    def _attach_equation_latex_sidecars(
        self,
        state: DocumentState,
        page_outputs: list,
        page_nums: Iterable[int] | None = None,
    ) -> None:
        """GH-36b: read equation crop PNGs → 1A-validated LaTeX → 1C sidecar.

        For each page that had display-equation regions detected by GH-36a, this
        method:
          1. Reads the crop PNG with the local VLM (``qwen3-vl:30b-a3b-instruct``
             via ``equation_latex.latex_for_crop``; mock-testable via the ``ocr``
             injectable inside ``process_equation_region``).
          2. Validates the VLM output with ``validate_latex.validate_latex_structure``
             (pylatexenc, offline, deterministic — the 1A gate).
          3. Appends a 1C non-destructive sidecar block to the page's
             ``PageOutput.text``:  the crop PNG is ALWAYS inlined; validated LaTeX
             is attached adjacently when 1A passes; native text is kept on failure.
             Neither the crop nor the native text is ever silently replaced.
          4. Records ``equation_latex_accepted`` / ``equation_latex_rejected_kept_crop``
             audit events with raw LaTeX + 1A result + attachment decision + model id.

        Hard invariants (per consilium 20260615T210537Z-6621):
          - Bad/hallucinated/unvalidated LaTeX NEVER silently replaces a faithful
            crop or native text.
          - The crop PNG is always the visual ground truth — always inlined.
          - 1B (full render / image-compare) is NOT performed here.
          - This path stays default-off (config.recover_clean_equations = False).

        ``page_nums`` (GH-157, cold review round 2 on #664): the real agentic
        caller invokes this method ONCE PER PAGE with only that page's
        ``PageOutput`` (``page_outputs=[bo]``), while ``state.events`` keeps
        accumulating across the whole document. Without an explicit scope,
        page 2's call would re-examine page 1's already-attached regions too
        -- found via the accumulated events -- and, since page 1's
        ``PageOutput`` is absent from THIS call's ``page_outputs``, wrongly
        report page 1 as missing one. ``page_outputs`` cannot serve as the
        scope by itself: an in-scope page with a genuinely absent
        ``PageOutput`` must still emit the skip event, which is the whole
        point of GH-157. ``None`` (legacy/whole-document callers, and tests
        that pass every relevant page's output at once) keeps today's
        behaviour: every page with detected regions is in scope.
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.providers import zero_cap_pinned_forbids_cloud
        from socr.math.equation_latex import process_equation_region
        from socr.math.recover import DEFAULT_MODEL
        from socr.math.validate_latex import EQUATION_LATEX_PROMPT

        # Collect equation_region_detected events grouped by page.
        regions_by_page: dict[int, list[dict]] = {}
        for event in state.events:
            if event.kind == "equation_region_detected":
                regions_by_page.setdefault(event.page_num, []).append(event.data)

        if not regions_by_page:
            return  # GH-36a found nothing (or didn't run)

        # Build a fast lookup from page_num to the PageOutput entry.
        output_by_page: dict[int, object] = {po.page_num: po for po in page_outputs}

        scope = set(regions_by_page) if page_nums is None else set(page_nums)

        # GH-36b: use the dedicated clean-equation model field (defaults to
        # qwen3-vl:30b-a3b-instruct — the validated local instruct VLM).
        # Do NOT fall back to math_model here: that field is the
        # corrupt-font model and may be set to a cloud tag; falling back to it
        # could route a clean-equation run to a cloud endpoint, violating
        # the consilium local-first mandate (20260615T210537Z-6621).
        model = self.config.clean_equation_model or DEFAULT_MODEL

        def _latch_refusal(reason: str) -> None:
            """Keep each in-scope page's detected crops as evidence and mark its sidecar
            skipped, the state ``_phase_assemble`` demotes on (GH-674), so a refusal
            cannot end SUCCESS unnoticed."""
            for page_num in sorted(regions_by_page):
                if page_num not in scope:
                    continue
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_sidecar_skipped_model_refused",
                        engine="native+equations",
                        detail=(
                            f"{reason}; {len(regions_by_page[page_num])} detected equation "
                            "crop(s) stay on disk unread; native prose ships unchanged"
                        ),
                        data={
                            "model_id": model,
                            "model_call_skipped": True,
                            "skip_reason": reason,
                            "crop_paths": [r.get("crop_path") for r in regions_by_page[page_num]],
                        },
                    )
                )
                ps = state.pages.get(page_num)
                if ps is not None:
                    ps.equation_sidecar_skipped = True

        # GH-154 round 4: this legacy path calls ``process_equation_region``
        # directly and never goes through ``_equation_lane_provider``, so an
        # explicit ``--clean-equation-model qwen3.5:cloud`` (or any other
        # cloud override) bypassed both ``--strict-local`` and an EXPLICIT
        # ``--max-cost-per-page 0`` entirely. Same policy, same shared
        # predicate as every other direct-model entry point.
        if is_cloud_model(model) and (
            self.config.strict_local or zero_cap_pinned_forbids_cloud(self.config)
        ):
            reason = (
                f"model call skipped: remote model {model} forbidden by "
                "strict-local/--max-cost-per-page 0 policy"
            )
            for page_num in sorted(regions_by_page):
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="equation_lane_no_region",
                        engine="native+equations",
                        detail=f"{reason}; native prose ships unchanged",
                    )
                )
            _latch_refusal(reason)  # #1063: the crops were detected and stay unread
            return

        # #1063: on an OpenAI-compatible run the reader posts to that server under
        # its served id. A refusal (unconfigured server, a model it does not serve, cloud
        # policy on the model actually called) is latched the same way.
        refusal = self._maths_model_refusal(model)
        if refusal:
            _latch_refusal(refusal)
            return
        model = self._maths_wire_model(model)
        reader_failures: list[str] = []
        openai_ocr = self._maths_openai_ocr(EQUATION_LATEX_PROMPT, reader_failures)

        accepted_total = 0
        rejected_total = 0

        for page_num, region_data_list in sorted(regions_by_page.items()):
            if page_num not in scope:
                # Out of scope for THIS call -- e.g. a page already handled by
                # its own earlier per-page call. Not this call's business, and
                # emitting an event for it would be a false "missing" report.
                continue

            po = output_by_page.get(page_num)
            if po is None:
                # GH-157: page in scope but not in page_outputs (shouldn't
                # happen, but be defensive). This used to be a silent
                # warning-only skip: crops stayed on disk, no sidecar was ever
                # attached, and the page shipped as if nothing was detected.
                # Never fabricate a PageOutput here -- there is nothing to
                # attach a sidecar to -- but the disposition must be visible
                # at page/document level, so emit one terminal audit event per
                # skipped region.
                for region_index, rdata in enumerate(region_data_list):
                    crop_path = rdata.get("crop_path")
                    # Idempotent per region/outcome: this method can run again
                    # over the same scope (e.g. a retried page), and a repeat
                    # skip event for a disposition already on record would
                    # inflate the count without adding information.
                    already_recorded = any(
                        e.kind == "equation_sidecar_skipped_no_page_output"
                        and e.page_num == page_num
                        and e.data.get("region_index") == region_index
                        for e in state.events
                    )
                    if already_recorded:
                        continue
                    logger.warning(
                        "GH-157: page %d region %d has a detected equation but "
                        "no PageOutput; skipping (crop=%r)",
                        page_num,
                        region_index,
                        crop_path,
                    )
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="equation_sidecar_skipped_no_page_output",
                            engine="equation_latex",
                            detail=(
                                f"region {region_index} has a detected equation crop "
                                f"but no PageOutput exists for page {page_num}; "
                                f"sidecar not attached (crop={crop_path!r})"
                            ),
                            data={
                                "region_index": region_index,
                                "crop_path": crop_path,
                            },
                        )
                    )
                # GH-674: the event above is audited but had no consumer -- an
                # in-scope miss shipped SUCCESS with the crop orphaned on disk.
                # #664 already ruled out fabricating a PageOutput here ("a
                # back-door SUCCESS path"), so this flag is what the document
                # buckets in ``_phase_assemble`` demote on instead, the same
                # idiom #682 used for the chart-region flags. Set once per page
                # regardless of how many regions were skipped or already
                # recorded -- it is a disposition, not a count.
                ps = state.pages.get(page_num)
                if ps is not None:
                    ps.equation_sidecar_skipped = True
                continue

            # GH-164: this is the FULL PAGE text. Kept only for the guard's
            # numeric-presence oracle below, which stays page-scoped by design
            # (it needs the whole page as its source of truth for "did this
            # number appear anywhere"). It must NEVER be used as the per-region
            # rejected-sidecar fallback -- that was the GH-164 bug: one region's
            # rejection appended the entire page prose, and N rejected regions
            # multiplied it N times.
            page_native_text = state.pages[page_num].native_text or ""

            for region_index, rdata in enumerate(region_data_list):
                crop_path = rdata.get("crop_path")
                crop_ref = f"equations/{Path(crop_path).name}" if crop_path else ""
                # GH-164: the region's OWN native slice, not the full page. This
                # is what a rejected sidecar falls back to, so a page with
                # several rejected regions gets each region's own text once
                # instead of the whole page repeated once per rejection.
                region_native_text = rdata.get("source_text") or ""

                result = process_equation_region(
                    region_index=region_index,
                    page_num=page_num,
                    crop_path=crop_path,
                    native_text=region_native_text,
                    source_text=region_native_text,
                    crop_ref=crop_ref,
                    ocr=openai_ocr,
                    model=model,
                    host=getattr(self.config, "math_model_host", DEFAULT_OLLAMA_HOST),
                )

                # 1C: append sidecar block to page text (never replace).
                # Round 2, finding 2: this is the one ADDITIVE post-verdict step,
                # so it goes through the delimiter and numeric-presence guards
                # before any of it can reach shipped bytes.
                _block, _latex_attached = self._guard_equation_sidecar_block(
                    state, page_num, po, result, page_native_text, region_native_text
                )
                if _block:
                    if po.text:
                        po.text = po.text + "\n\n" + _block
                    else:
                        po.text = _block
                    # #1381: the block carries a slice of the page's own layer.
                    state.pages[page_num].layer_text_spliced = True
                    if (
                        not _latex_attached
                        and region_native_text.strip()
                        and region_native_text.strip() in _block
                    ):
                        state.pages[page_num].native_text_spliced = True

                # Provenance: emit audit event.
                if _latex_attached:
                    accepted_total += 1
                    kind = "equation_latex_accepted"
                    detail = (
                        f"1A-validated LaTeX attached adjacently to crop "
                        f"(crop={crop_path!r}, model={model!r})"
                    )
                else:
                    rejected_total += 1
                    kind = "equation_latex_rejected_kept_crop"
                    detail = (
                        f"1A validation failed ({result.validation_reason}); "
                        f"native text kept, crop retained "
                        f"(crop={crop_path!r}, model={model!r})"
                    )

                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=kind,
                        engine="equation_latex",
                        detail=detail,
                        data={
                            "region_index": result.region_index,
                            "crop_path": result.crop_path,
                            "raw_latex": result.raw_latex,
                            "validation_ok": result.validation_ok,
                            "validation_reason": result.validation_reason,
                            "latex_attached": _latex_attached,
                            "model_id": result.model_id,
                        },
                    )
                )

        if (accepted_total or rejected_total) and not self.config.quiet:
            console.print(
                f"  [dim]GH-36b: {accepted_total} equation(s) → LaTeX attached; "
                f"{rejected_total} failed 1A gate (native text kept)[/dim]"
            )
