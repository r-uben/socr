"""Unified OCR pipeline orchestrator.

Drives DocumentState through analysis, cost-aware agentic per-page extraction,
and assembly. Replaces StandardPipeline's ad-hoc extraction stages with a
structured loop that operates on the DocumentState blackboard.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import logging as logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from collections.abc import Mapping as Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass as dataclass
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any as Any

if TYPE_CHECKING:
    from socr.math.detect_equations import EquationRegion

from rich.console import Console

from socr.audit.heuristics import HeuristicsChecker
from socr.audit.scorer import FailureModeScorer
from socr.core.audit_log import (
    PAGE_RETRY_KIND as PAGE_RETRY_KIND,
    PROVIDER_EMPTY_RESPONSE_KIND as PROVIDER_EMPTY_RESPONSE_KIND,
    VISUAL_VALUES_NOT_TRANSCRIBED_KIND,
)
from socr.core.born_digital import BornDigitalDetector, DocumentAssessment
from socr.core.config import EngineType, PipelineConfig
from socr.core.daemon_call import submit_daemon
from socr.core.document import DocumentHandle
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.manifest import (
    FinalizedPageRecord,
    PAGE_TIMING_EXCLUSIVE_KEYS as PAGE_TIMING_EXCLUSIVE_KEYS,
    PageDisposition as PageDisposition,
    PageEnding as PageEnding,
    PagePrimaryReason as PagePrimaryReason,
    figure_words_unread_suspect,
    engine_ships_native_text,
    garbled_math_suspect,
    text_coverage_unknown_suspect,
    text_ink_unread_suspect,
    judge_timeout_candidate,
    minus_as_digit_suspect,
    native_math_damage_ships,
    native_untrusted_judge_timeout,
    table_not_reconstructed_suspect,
    coerce_page_timings,
    rollup_page_timings,
)
from socr.core.normalizer import (
    MAX_CONSECUTIVE_IDENTICAL_TABLE_ROWS,
    OutputNormalizer,
    collapse_repeated_table_rows,
)
from socr.core.providers import (
    ProviderProfile,
    cloud_pinned_qwen_refusal,
    execution_overrides,
    is_cloud_model,
    is_cloud_qwen,
    profile_by_id,
    profile_by_model,
    resolved_provenance,
)
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_TIMEOUT,
    WITNESS_REJECT_MODES,
    DocumentStatus,
    EngineResult,
    FailureMode,
    FigureInfo,
    PageOutput,
    PageStatus,
)
from socr.core.state import (
    DocumentState,
    PageState,
    layer_is_admissible_evidence,
    canonical_native_text,
    add_page_cost,
)
from socr.engines.registry import (
    get_engine,
    resolve_auto_engine_for_config,
)
from socr.figures import crop_descriptions as _crop_descriptions
from socr.figures import figure_crop as _figure_crop
from socr.figures import figure_presence as _figure_presence
from socr.figures import unshipped_figures as _unshipped_figures
from socr.figures.extractor import ExtractionResult, FigureExtractor, has_chart_marks
from socr.math.accounting import (
    MATH_FONT_UNRECOVERED_KIND,
    UNRESOLVED_MATH_KIND,
    UnresolvedMathDetail,
    math_font_unrecovered_detail,
    missing_coverage_witnesses,
    unresolved_math_detail,
)
from socr.figures.chart_data import (
    SKELETON_SUPPRESSED as SKELETON_SUPPRESSED,
    SKELETON_UNBOUND as SKELETON_UNBOUND,
)
from socr.figures.chart_reader import (
    CHART_DERIVATION as CHART_DERIVATION,
    CHART_DERIVATION_REFUSED as CHART_DERIVATION_REFUSED,
)
from socr.figures.chart_reconcile import (
    GRID_CONTRADICTED as GRID_CONTRADICTED,
    GRID_RECONCILE_REFUSED as GRID_RECONCILE_REFUSED,
    GRID_RECONCILED as GRID_RECONCILED,
)
from socr.tables.ditto import DITTO_UNRESOLVED_KIND
from socr.tables.native_first import (
    CELL_MISMATCH_REASON,
    MODEL_RETRY_KIND,
    MODEL_RETRY_REFUSAL_REASONS,
    REFUSE,
    ROTATED_QUARANTINE_KIND as ROTATED_QUARANTINE_KIND,
    NativeTableFirstWork,
    NativeTablePlan,
)
from socr.tables.ship_gate import SHIP_GATE_KIND
from socr.tables.source_evidence import (
    CORROBORATED_KIND as CORROBORATED_KIND,
    LABEL_UNVERIFIED_KIND as LABEL_UNVERIFIED_KIND,
    NO_WITNESS_BACKEND_KIND as NO_WITNESS_BACKEND_KIND,
)
from socr.judge.table_rung_gemini import gemini_rung_reachable as table_judge_gemini_rung_reachable
from socr.judge.table_rung_ollama import ollama_rung_reachable as table_judge_ollama_rung_reachable
from socr.judge.table_cell_guard import GuardDisposition, evaluate_cell_guard
from socr.judge.table_rung_ollama import (
    adjudicator_rung_reachable as table_judge_adjudicator_reachable,
)
from socr.judge.table_verdict import (
    NATIVE_CELL_CHECK_AMBIGUOUS_KIND,
    NATIVE_CELL_CHECK_CONTRADICTED_KIND,
    NATIVE_CELL_CHECK_SKIPPED_KIND,
    NATIVE_CELL_CHECK_VERIFIED_KIND,
    ROW_BINDING_EVENT_KINDS,
    RUNG_KIND_CELL_ADJUDICATOR,
    RUNG_KIND_GEMINI,
    RUNG_KIND_OLLAMA,
    TABLE_BINDING_ADJUDICATED_KIND,
    TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    TABLE_POINT_REPAIRED_KIND,
    TABLE_ROW_BINDING_CONTRADICTED_KIND,
    TABLE_ROW_BINDING_UNVERIFIABLE_KIND,
    TABLE_SPACER_ROWS_DROPPED_KIND as TABLE_SPACER_ROWS_DROPPED_KIND,
    TABLE_WRAPPED_LABEL_MERGED_KIND as TABLE_WRAPPED_LABEL_MERGED_KIND,
    rung_kind,
)
from socr.routing.cascade_policy import (
    blocks_paid_escalation,
    is_paid_profile,
    sparse_signals_from_page_assessment,
)
from socr.pipeline.agentic import (
    REASON_PROVIDER_TIMEOUT,
    REJUDGE_ACCEPTED,
    REJUDGE_EVENT_KINDS,
    PageDecision,
    ProviderAttempt,
    is_failed_candidate,
    _promotion_inner_judge,
    settle_scanned_table_decision,
    rejudge_candidate,
    route_page,
)
from socr.core.ollama_utils import DEFAULT_OLLAMA_HOST, probe_model_generation
from socr.core.pass_trace import trace_to_dicts
from socr.core.verdict import (
    NATIVE_TABLE_EXACT_PASS_KIND as NATIVE_TABLE_EXACT_PASS_KIND,
    table_block_digest,
    published_audit_passed,
    pages_not_success_note as _pages_not_success_note,
    NUMBERS_DISAGREE_EVENT_DETAIL,
    NUMBERS_DISAGREE_KIND,
    PRIOR_OCR_AGREEMENT_EVENT_DETAIL,
    PRIOR_OCR_AGREEMENT_KIND,
    INVALID_FINAL_EMISSION_NOTE_PREFIX,
    NUMBERS_DROPPED_EVENT_DETAIL,
    NUMBERS_DROPPED_KIND,
    CONTROL_BYTES_EVENT_DETAIL,
    CONTROL_BYTES_KIND,
    HIDDEN_FOOTNOTE_EVENT_DETAIL,
    HIDDEN_FOOTNOTE_KIND,
    WORDS_MISSING_EVENT_DETAIL,
    WORDS_MISSING_KIND,
    control_bytes_cli_line,
    control_bytes_note,
    numbers_disagree_note,
    numbers_dropped_cli_line,
    numbers_dropped_event_data,
    numbers_dropped_note,
    words_missing_cli_line,
    words_missing_event_data,
    words_missing_note,
    page_dropped_numbers,
)
from socr.tables.extract import canary_deadline, probe_ollama_idle, probe_openai_server_idle
from socr.tables.extract import resolve_ollama_host as _resolve_ollama_host
from socr.tables.furniture import TABLE_FURNITURE_REMOVED_KIND as TABLE_FURNITURE_REMOVED_KIND
from socr.tables.label_canonical import canonicalize_candidate, canonicalize_table_labels
from socr.tables.reconcile import (
    TABLE_BLANK_LINES_DROPPED_KIND as TABLE_BLANK_LINES_DROPPED_KIND,
    drop_blank_table_lines,
)

# W4-02 (T0): module-level helpers that moved out of this file. Every one is re-exported
# here under its old name, and ``UnifiedPipeline`` reads them through these globals, so
# imports of and test patches on ``socr.pipeline.orchestrator.<name>`` keep working.
from socr.pipeline._shared import (
    ATTEMPT_SUMMARY_REASON_MAX_CHARS as ATTEMPT_SUMMARY_REASON_MAX_CHARS,
    CAPTION_IDENTITY_NONE as CAPTION_IDENTITY_NONE,
    JUDGE_IDENTITY_HEURISTIC as JUDGE_IDENTITY_HEURISTIC,
    NATIVE_FALLBACK_EVENT_DETAIL as NATIVE_FALLBACK_EVENT_DETAIL,
    PAID_AFTER_TABLE_WITHHOLD_KIND as PAID_AFTER_TABLE_WITHHOLD_KIND,
    PAID_AFTER_WITHHOLD_OUTCOMES as PAID_AFTER_WITHHOLD_OUTCOMES,
    POINT_REPAIR_NOT_SHIPPED as POINT_REPAIR_NOT_SHIPPED,
    PRIOR_OCR_RETAINED_EVENT_DETAIL as PRIOR_OCR_RETAINED_EVENT_DETAIL,
    UNSHIPPED_FIGURE_CHART_SKELETON_KIND as UNSHIPPED_FIGURE_CHART_SKELETON_KIND,
    UNSHIPPED_FIGURE_EVENT_KINDS as UNSHIPPED_FIGURE_EVENT_KINDS,
    UNSHIPPED_FIGURE_MARKED_KINDS as UNSHIPPED_FIGURE_MARKED_KINDS,
    UNSHIPPED_FIGURE_RENDERED_KIND as UNSHIPPED_FIGURE_RENDERED_KIND,
    UNSHIPPED_FIGURE_RENDER_FAILED_KIND as UNSHIPPED_FIGURE_RENDER_FAILED_KIND,
    UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND as UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND,
    UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND as UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND,
    _AbandonedEscalation as _AbandonedEscalation,
    _HTML_TABLE_ELEMENT_RE as _HTML_TABLE_ELEMENT_RE,
    _HTML_TABLE_OPEN_RE as _HTML_TABLE_OPEN_RE,
    _JUDGE_CALLS_LOCK as _JUDGE_CALLS_LOCK,
    _JUDGE_WORKER as _JUDGE_WORKER,
    _LatchedDocMetadata as _LatchedDocMetadata,
    _MaskUnavailable as _MaskUnavailable,
    _PLACED_IMAGE_RE as _PLACED_IMAGE_RE,
    _PageStageClock as _PageStageClock,
    _PriorOcrLayerNotEvidenceError as _PriorOcrLayerNotEvidenceError,
    _RecoveryBudgetSpent as _RecoveryBudgetSpent,
    _RegionRecovery as _RegionRecovery,
    _SETTLED_TABLE_CLAIM_RE as _SETTLED_TABLE_CLAIM_RE,
    _UNSHIPPED_FIGURE_FIELDS as _UNSHIPPED_FIGURE_FIELDS,
    _UNSHIPPED_FIGURE_KIND_FIELD as _UNSHIPPED_FIGURE_KIND_FIELD,
    _attempts_summary as _attempts_summary,
    _block_identity as _block_identity,
    _is_timeout_error as _is_timeout_error,
    _latched_rung_kinds as _latched_rung_kinds,
    _native_contradiction_withheld_pages as _native_contradiction_withheld_pages,
    _prior_recoveries as _prior_recoveries,
    _row_binding_withheld_pages as _row_binding_withheld_pages,
    _strip_coverage_decoration as _strip_coverage_decoration,
    _table_blocks_for_retention as _table_blocks_for_retention,
    _coverage_apply_status as _coverage_apply_status,
    _page_total_cost as _page_total_cost,
    _paid_lane_called as _paid_lane_called,
    logger as logger,
    native_cell_check_event_kinds as native_cell_check_event_kinds,
    row_binding_event_kinds as row_binding_event_kinds,
)
from socr.pipeline.assemble_buckets import (
    _LADDER_TERMINAL_MODES as _LADDER_TERMINAL_MODES,
    _ORTHOGONAL_ASSEMBLE_BUCKET_NAMES as _ORTHOGONAL_ASSEMBLE_BUCKET_NAMES,
    _derive_orthogonal_assemble_buckets as _derive_orthogonal_assemble_buckets,
    _recorded_table_ladder_verdicts as _recorded_table_ladder_verdicts,
    _shipped_blank_pages as _shipped_blank_pages,
    _table_ladder_terminal as _table_ladder_terminal,
)
from socr.pipeline.lane_charts import ChartLaneMixin
from socr.pipeline.lane_equations import EquationLaneMixin
from socr.pipeline.lane_figures import FigureLaneMixin
from socr.pipeline.lane_native_tables import NativeTableLaneMixin
from socr.pipeline.lane_text_coverage import TextCoverageLaneMixin
from socr.pipeline.lane_table_gate import (
    TableGateLaneMixin,
    _under_page_ladder_budget as _under_page_ladder_budget,
)
from socr.pipeline.lane_table_withhold import TableWithholdLaneMixin
from socr.pipeline.page_artifacts import PageArtifactsMixin
from socr.pipeline.resume_policy import (
    _ESCALATION_LAYER_GRADED_KINDS as _ESCALATION_LAYER_GRADED_KINDS,
    _LAYER_CAUSED_LADDER_KINDS as _LAYER_CAUSED_LADDER_KINDS,
    _RESUME_REPLAYED as _RESUME_REPLAYED,
    _is_document_failed_stub as _is_document_failed_stub,
    _resume_prior_ocr_reading_was_accepted as _resume_prior_ocr_reading_was_accepted,
    _resume_skippable as _resume_skippable,
    _resume_verdict_is_permanently_unverifiable as _resume_verdict_is_permanently_unverifiable,
    _equation_lane_availability_refusal as _equation_lane_availability_refusal,
    _normalize_legacy_unverified_event as _normalize_legacy_unverified_event,
    _reset_page_for_retry as _reset_page_for_retry,
    _sidecar_layer_caused_records as _sidecar_layer_caused_records,
)
from socr.pipeline.run_identity import (
    _INERT_FIELD_DEFAULTS as _INERT_FIELD_DEFAULTS,
    _cell_transcribe_prompt_digest as _cell_transcribe_prompt_digest,
    _hash_prompt_files as _hash_prompt_files,
    _inert_field_defaults as _inert_field_defaults,
    _manifest_versions as _manifest_versions,
    _page_blob_key as _page_blob_key,
    _page_judge_prompt_digest as _page_judge_prompt_digest,
    _socr_version as _socr_version,
    _table_cells_transcribe_prompt_digest as _table_cells_transcribe_prompt_digest,
    _table_judge_prompt_digest as _table_judge_prompt_digest,
    _warn_inert_config as _warn_inert_config,
)
from socr.pipeline import (
    fragments as _fragments,
    notes as _notes,
    timeout_judge as _timeout_judge,
)


#: Exact PageDisposition contract pairs for the three migrated buckets (P6 stage C).
_MIGRATED_DISPOSITION_BUCKETS: dict[str, PageDisposition] = {
    "structure_class_model_pages": PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    "structure_class_floor_pages": PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.STRUCTURE_CLASS
    ),
    "corrupt_math_hybrid_pages": PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.CORRUPT_MATH_HYBRID
    ),
}


def _derive_disposition_buckets(
    state: DocumentState, records: list[FinalizedPageRecord]
) -> dict[str, set[int]]:
    """The six selection-shaped assemble buckets.

    **Three buckets are disposition-derived** (``structure_class_model_pages``,
    ``structure_class_floor_pages``, ``corrupt_math_hybrid_pages``). Each is keyed
    on exact equality with the public ``PageDisposition`` that shipped (see
    :data:`_MIGRATED_DISPOSITION_BUCKETS`). ``SelectionProvenance`` is never read for
    membership: a page whose candidate was rewritten by the post-selection emission
    guard ships ``FAIL_CLOSED_MARKER / INVALID_TABLE_EMISSION`` and is absent from all
    three buckets. A genuine structure-class floor ships
    ``FAIL_CLOSED_MARKER / STRUCTURE_CLASS`` and remains in
    ``structure_class_floor_pages``.

    **Three buckets stay flag-derived** (``d3_model_table_pages``, ``d3_floor_pages``,
    ``flagged_model_pages``). These are not questions about which branch won at all.
    Each is keyed on a native-lane verdict -- the D3 flag conjunction, or
    ``flagged_model_page_output`` -- that a page can carry while selection ends
    somewhere else entirely. The measured case is a page with the full D3 conjunction
    (or a flagged-model candidate) AND a passing non-native ``best_output``: selection
    returns at ``PASSING_BEST_OUTPUT`` long before either branch is reached, so the
    page carries the tag and the disposition an ordinary clean model page carries, and
    neither can recover it. Deriving these three from either vocabulary flipped such a
    document from AUDIT_FAILED to SUCCESS and dropped its D3 / flagged-model audit
    events, CLI lines and tables-trust note.

    Whether a native-lane verdict SHOULD outrank a passing winner is a real question,
    and a separate one from the disposition derivation above.
    """
    from socr.core.manifest import (
        d3_floor_kept_model_output,
        d3_no_model_reading,
        flagged_model_page_output,
    )

    struct_model: set[int] = set()
    struct_floor: set[int] = set()
    corrupt_math: set[int] = set()

    for r in records:
        pn = r.output.page_num
        disp = r.disposition
        if disp == _MIGRATED_DISPOSITION_BUCKETS["structure_class_model_pages"]:
            struct_model.add(pn)
        elif disp == _MIGRATED_DISPOSITION_BUCKETS["structure_class_floor_pages"]:
            struct_floor.add(pn)
        elif disp == _MIGRATED_DISPOSITION_BUCKETS["corrupt_math_hybrid_pages"]:
            corrupt_math.add(pn)

    # The three native-lane verdicts, unchanged from the pre-P6 assemble predicates.
    d3_model: set[int] = {
        n for n, p in state.pages.items() if d3_floor_kept_model_output(p) is not None
    }
    d3_floor: set[int] = {
        n
        for n, p in state.pages.items()
        if p.is_born_digital
        and p.native_table_structure_failed
        and (
            getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_header_unattributed", False)
            # #1266 merge gate: mirrors the D3 entry's no-model-reading widening.
            or d3_no_model_reading(p)
        )
        # #1266 commit 3: the D3 floor no longer requires an attempt, so neither does the
        # bucket that surfaces it (document status, audit event, CLI line).
        and n not in d3_model
    }
    flagged_model: set[int] = {
        n for n, p in state.pages.items() if flagged_model_page_output(p) is not None
    }

    return {
        "d3_model_table_pages": d3_model,
        "d3_floor_pages": d3_floor,
        "flagged_model_pages": flagged_model,
        "structure_class_model_pages": struct_model,
        "structure_class_floor_pages": struct_floor,
        "corrupt_math_hybrid_pages": corrupt_math,
    }


def _pages_not_success(records: list, page_count: int) -> list[int]:
    """#1244 C1: every page of 1..page_count without a FINAL record that publishes as SUCCESS.

    The document-level invariant. A page with no record counts as incomplete, so a record
    list that is empty or covers a subset can never read as a clean document (``all()`` over
    such a list is vacuously true, which is the shape this exists to refuse). Every status
    other than SUCCESS is incomplete: WARNING, ERROR, SKIPPED and PENDING alike, and so is a
    SUCCESS page whose published ``audit_passed`` is false (``published_audit_passed``).
    """
    finished = {
        rec.output.page_num
        for rec in records
        if rec.output.status == PageStatus.SUCCESS
        # The PUBLISHED label, not only the status: a SUCCESS page whose sidecar publishes
        # ``audit_passed=false`` (a FAIL clause, or an internal acceptance that is not True)
        # is not a finished page, so the document must not read ``completed`` over it.
        and published_audit_passed(rec.output.status, rec.output.audit_passed, rec.verdict)
    }
    return [n for n in range(1, page_count + 1) if n not in finished]


console = Console()


# GH-214: process-lifetime cache sync handle for tests that reset ``_SOURCE_DIGEST_CACHE = None``.
# The canonical digest implementation and cache live in ``socr.core.page_files``.
_CACHE_UNSYNCED = object()
_SOURCE_DIGEST_CACHE: object = _CACHE_UNSYNCED


def _socr_source_digest() -> str:
    """SHA-256 over every shipped ``socr`` ``.py`` file, computed once per process.

    Delegates to :func:`socr.core.page_files.socr_source_digest` so the live
    pipeline and ``socr.refinalize`` tools always share one implementation and
    one cache. Tests that assign ``orchestrator._SOURCE_DIGEST_CACHE = None``
    clear the shared cache transparently.
    """
    from socr.core.page_files import reset_source_digest_cache, socr_source_digest

    global _SOURCE_DIGEST_CACHE
    if _SOURCE_DIGEST_CACHE is None:
        reset_source_digest_cache()
    elif isinstance(_SOURCE_DIGEST_CACHE, str):
        return _SOURCE_DIGEST_CACHE
    _SOURCE_DIGEST_CACHE = socr_source_digest()
    return _SOURCE_DIGEST_CACHE


class UnifiedPipeline(
    EquationLaneMixin,
    ChartLaneMixin,
    FigureLaneMixin,
    TextCoverageLaneMixin,
    NativeTableLaneMixin,
    TableGateLaneMixin,
    TableWithholdLaneMixin,
    PageArtifactsMixin,
):
    """OCR pipeline orchestrator.

    Usage::

        pipeline = UnifiedPipeline(config)
        result = pipeline.process(pdf_path, output_dir)
        results = pipeline.process_batch(input_dir, output_dir)
    """

    #: GH-974: the CURRENT page's table-ladder budget; None outside the gate.
    _ladder_budget = None

    #: #1050 step 2: the CURRENT page's crop-read budget; None outside apply.
    _recovery_budget = None

    #: #1050 step 2 (item H): set when the crop reader timed out AND the backend
    #: failed its health probe. Read at the top of the agentic loop, which arms
    #: the existing cascade halt. Never cleared mid-document: a wedge is terminal.
    _recovery_backend_wedged = False

    # Memoized judge-model resolution (#133). ``_resolve_judge_model`` probes
    # Ollama over HTTP once per entry in ``_JUDGE_MODEL_CANDIDATES``, and it is
    # consulted from ``_run_fingerprint``, which runs ONCE PER PAGE via
    # ``_flush_page_sidecar`` — resolving eagerly each time would cost 3 probes
    # per page. Sentinel ``False`` = not yet resolved (``None`` is a legitimate
    # result meaning "no VLM judge is available").
    #
    # Declared at CLASS level, not in ``__init__``: tests construct pipelines via
    # ``object.__new__(UnifiedPipeline)`` to skip constructor side effects, and a
    # fingerprint call on such an instance must not explode on a missing
    # attribute. Assignment in ``_resolve_judge_model`` shadows it per instance.
    _judge_model_cache: str | None | bool = False
    # GH-903: every candidate ``_resolve_judge_model`` tried and rejected,
    # joined into one string (round 2: not just the last one -- an operator
    # needs "qwen3.8:27b timed out after 120s; minicpm-v:8b: HTTP 404; ..."
    # to tell a cold-loading candidate apart from one that was never pulled),
    # or "" when resolution succeeded or has not run. Consulted only by
    # ``_build_page_judge`` to surface WHY the ladder produced no judge --
    # never by resolution logic itself, so it carries no memoization
    # obligation of its own; ``_judge_model_cache`` alone still bounds probing
    # to once per run. Class-level for the same ``object.__new__`` reason as
    # ``_judge_model_cache`` above.
    _judge_unavailable_reason: str = ""
    # #842: once-per-pipeline guard for ``_report_unservable_engines``; class
    # level for the same ``object.__new__`` reason as the caches around it.
    _warned_unservable_engines: bool = False
    #: GH-905: why a pinned cloud qwen model was found unavailable by its own
    #: generation probe ("" when it was not, or none is pinned); surfaced by
    #: ``_refuse_cloud_pinned_qwen_rung``.
    _qwen_cloud_pin_unavailable: str = ""
    _gemma_cloud_pin_unavailable: str = ""

    # Memoized caption-engine identity (#238), same shape and reasoning as
    # ``_judge_model_cache`` immediately above: ``_resolve_caption_engine_identity``
    # probes Ollama over HTTP, and ``_run_fingerprint`` (which consults it) runs
    # ONCE PER PAGE -- resolving eagerly each time would cost an HTTP round-trip
    # per page. Sentinel ``False`` = not yet resolved (a resolved identity string
    # is always truthy, so this is unambiguous). Declared at CLASS level for the
    # same reason: tests build pipelines via ``object.__new__`` to skip the
    # constructor, and a fingerprint call must not explode on a missing attribute.
    _caption_engine_identity_cache: str | bool = False
    _final_records: dict[int, FinalizedPageRecord] | None = None

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        #: #1361: keyed by ``(id(state), page_num)`` so concurrent or sequential
        #: documents on one pipeline instance can never collide or leak undo state.
        self._paid_lane_undo: dict[tuple[int, int], dict] = {}
        #: #1080: preflight checks the operator ran without (``--allow-missing``),
        #: set by the CLI gate; recorded as ``ran_without`` in metadata.json.
        self.ran_without: list[str] = []
        self.heuristics = HeuristicsChecker(min_word_count=config.audit_min_words)
        self.scorer = FailureModeScorer(checker=self.heuristics)
        self.bd_detector = BornDigitalDetector()
        # GH-222: swappable liveness probe for the local VLM backend. ``None``
        # means "use the resolved-host Ollama probe" (see ``_probe_backend_idle``);
        # assign a zero-argument callable to substitute a different backend's
        # health check without touching the cascade-halt logic.
        self.backend_probe: Callable[[], bool] | None = None
        self._last_assessment: DocumentAssessment | None = None
        # Directory the current input was discovered under (batch input dir or
        # the file's parent). Threaded into every contract key so per-doc output
        # mirrors the input subtree relative to it, not the bare basename.
        self._scan_root: Path | None = None
        #: GH-525: the inert-config warning is emitted once per pipeline, not
        #: once per document -- `process_batch` calls `process` per PDF and the
        #: config cannot change between them.
        self._warned_inert_config = False
        #: Table-judge rung reachability, per rung kind, probed at most once per
        #: RUN (cleared by ``_reset_table_judge_rung_probes`` at every public run
        #: boundary) alongside the per-run refusal breaker.
        self._table_rung_available_cache: dict[str, bool] = {}
        self._table_rung_refused_this_run: set[str] = set()
        #: The rung CALLABLES that refused us this run, held by identity. Cold
        #: review round 4: the kind set alone cannot spare pages 2..N, because
        #: the gate receives opaque callables and only the RESULT names a kind.
        #: Positional correspondence with ``run_table_ladder``'s results gives
        #: the mapping, so the object that produced a refusal is not called
        #: again this run whether or not it advertises its kind.
        self._table_rung_refused_callables: list = []
        #: Gemini OCR pages consumed this run (``--max-paid-pages``).
        self._paid_gemini_pages_used: int = 0
        #: True after a spending-cap / quota-exhausted Gemini response; blocks further calls.
        self._gemini_quota_circuit_open: bool = False
        self._gemini_paid_disabled_reason: str | None = None
        self._gemini_circuit_skips: int = 0
        self._gemini_transient_retried_pages: set[int] = set()
        #: Pages that already consumed Gemini's one empty-answer retry this run.
        self._gemini_empty_retry_used: set[int] = set()
        #: Pages still empty after that retry — no further Gemini calls this run.
        self._gemini_empty_exhausted_pages: set[int] = set()
        #: The rung callables this run has already CALLED without a refusal.
        #: Cold review round 5: identity is authoritative for a callable we
        #: have observed; the kind-level breaker applies only to callables we
        #: have not. Without that split, either a batch's rebuilt rung escapes
        #: the breaker, or a healthy same-kind sibling is wrongly dropped.
        self._table_rung_seen_callables: list = []
        #: The rung list handed to the CURRENT ``_run_table_judge_gate`` call.
        #: Only used to resolve the historical positional executing identity
        #: for a rung that advertises nothing; see ``_executing_identity``.
        self._table_judge_gate_rungs: list = []
        #: GH-974: the CURRENT page's table-ladder budget; None outside the gate.
        self._ladder_budget = None
        #: True while ``process_batch`` is driving ``process`` per file, so the
        #: batch counts as ONE reachability epoch rather than one per file.
        self._in_batch_run = False
        self._final_records = None
        #: VI-B1: exclusive stage clock for the page currently in the agentic
        #: loop. ``None`` outside that loop so helpers called from tests do
        #: not record timings.
        self._page_clock: _PageStageClock | None = None
        # Set by process_batch: the contract RunOutcome that drives the exit code.
        from ocr_output_contract import RunOutcome

        self.last_outcome: RunOutcome = RunOutcome()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _resolve_primary_engine(self) -> EngineType:
        """The concrete primary engine, resolving ``AUTO`` WITHOUT mutating config.

        ``process()`` resolves and writes back ``AUTO`` on entry; the batch resume
        gate runs BEFORE ``process()`` per file and must derive the SAME engine to
        compute an identical run fingerprint. We resolve here read-only so the
        gate and ``process()`` agree.
        """
        if self.config.primary_engine == EngineType.AUTO:
            return resolve_auto_engine_for_config(self.config)
        return self.config.primary_engine

    def _resume_skip(self, pdf_path: Path, out_dir: Path) -> EngineResult | None:
        """Return a SKIPPED result if this doc is already completed, else None.

        Consults the canonical :meth:`RootIndex.is_completed` (status==completed
        AND input checksum match AND output .md still on disk AND run-fingerprint
        match), so a re-run under a different model / task / output-affecting flag
        reprocesses instead of silently reusing the cached output. ``--reprocess``
        forces a re-run. An unreadable input (``safe_checksum`` None) is never
        treated as completed.
        """
        if self.config.reprocess:
            return None
        try:
            from ocr_output_contract import RootIndex, relative_key, safe_checksum

            checksum = safe_checksum(pdf_path)
            if checksum is None:
                return None
            scan_root = self._scan_root or pdf_path.parent
            rel_key = relative_key(pdf_path, scan_root)
            if not _resume_skippable(
                RootIndex(out_dir),
                rel_key,
                checksum,
                self._run_fingerprint(),
                out_dir,
                equation_lane_retry_blocks=self._equation_lane_retry_blocks_resume(),
                table_judge_retry_blocks=self._table_judge_retry_blocks_resume,
                table_escalation_retry_blocks=self._escalation_retry_blocks_resume,
            ):
                return None
        except Exception as exc:  # never let the resume check break a run
            logger.warning("resume check failed (non-fatal): %s", exc)
            return None

        # #728 review: the recorded outcome travels with the skip. A document
        # whose last run was PARTIAL is skipped too (``_resume_skippable``), and
        # GH-177's policy is that a partial document exits nonzero -- so the CLI
        # must be able to tell a clean skip from a partial one, not see both as
        # "nothing happened".
        recorded = ""
        try:
            entry = RootIndex(out_dir).files.get(rel_key) or {}
            recorded = str(entry.get("status") or "")
        except Exception:  # the skip was already decided; this is only reporting
            recorded = ""
        partial = recorded == "partial"
        if not self.config.quiet:
            # #728: say what to do, not only what happened. The advice a failed
            # page carries ("re-run the page") is unreachable without this flag,
            # because this gate decides before the per-page ledger is consulted.
            state_note = " (recorded as partial)" if partial else ""
            console.print(
                f"[dim]Skipping (already processed{state_note}): {pdf_path.name} -- "
                "pass --reprocess to process it again[/dim]"
            )
        return EngineResult(
            document_path=pdf_path,
            engine=self.config.primary_engine.value,
            status=DocumentStatus.SKIPPED,
            error=(
                "already processed and recorded as partial: some pages failed on the "
                "previous run; pass --reprocess to retry"
                if partial
                else None
            ),
        )

    def _run_fingerprint(self, engine_type: EngineType | None = None) -> str:
        """Run-config fingerprint for idempotency, from the RESOLVED run config.

        Three keys are deliberately ABSENT -- ``judge_hard_pages``,
        ``fallback_chain`` and its determinants -- because none gates anything
        (GH-142 / GH-525). See the note beside ``local_engine_determinants``
        below for why dropping them, rather than freezing them, is free.

        Captures what changes *what output an input produces*: the resolved
        primary engine's model id, backend, and task, the resolved determinants
        of every secondary engine that can contribute text (the local engine and
        each member of ``enabled_engines``, which is what the agentic ladder is
        built from), and socr's output-affecting orchestration flags. Stored in
        :class:`DocMetadata.fingerprint` and consulted by
        :meth:`RootIndex.is_completed`, so a re-run under a different model / task
        / flag reprocesses instead of silently reusing the cached output.

        Round-3 expansion (HIGH): the prior ``extra`` omitted ``save_figures``
        (and figure limits), the figures/judge model+backend knobs,
        ``local_engine``, ``tiered`` routing, and chunking thresholds — all of
        which change the saved ``.md``/figures. Toggling any of them now
        invalidates the cache.

        ``fallback_chain`` was in that list and has since been removed from it
        (GH-525): it does NOT change the saved output, because no execution path
        reads it -- the multi-engine branches that did were deleted in #298.

        Knobs deliberately EXCLUDED (do not change selected output bytes):
        display/scripting (``quiet``/``verbose``/``dry_run``), force-run
        (``reprocess``), parallelism (``workers``), and ``timeout`` — including
        them would force needless reprocessing.

        Resolved (not the AUTO sentinel) so the single-file gate, the batch gate,
        and the recorded metadata all agree on one value.
        """
        from ocr_output_contract import run_fingerprint

        engine_type = engine_type or self._resolve_primary_engine()
        primary = self._engine_determinants(engine_type)

        cfg = self.config
        judge_identity = (
            JUDGE_IDENTITY_HEURISTIC
            if cfg.judge_backend == "heuristic"
            else (self._resolve_judge_model() or JUDGE_IDENTITY_HEURISTIC)
        )
        _ocria_fp_model: str | None = None
        _ocria_fp_base_url: str | None = None
        _ocria_fp_second_model: str | None = None
        _ocria_fp_second_prompt: str | None = None
        _ocria_fp_second_base_url: str | None = None
        _ocria_fp_ollama_host: str | None = None
        if cfg.ocria_table_crops:
            from socr.core.providers import zero_cap_pinned_forbids_cloud
            from socr.engines.ocria import (
                DEFAULT_OCRIA_MODEL,
                DEFAULT_OCRIA_SECOND_READER_MODEL,
                OCRIA_BASE_URL_ENV,
                OCRIA_MODEL_ENV,
            )

            _ocria_forbid_remote = bool(cfg.strict_local or zero_cap_pinned_forbids_cloud(cfg))
            _ocria_fp_model = (
                cfg.ocria_model or os.environ.get(OCRIA_MODEL_ENV, "")
            ).strip() or DEFAULT_OCRIA_MODEL
            _ocria_fp_base_url = (
                cfg.ocria_base_url.strip()
                or ("" if _ocria_forbid_remote else os.environ.get(OCRIA_BASE_URL_ENV, "").strip())
                or None
            )
            _ocria_fp_second_model = (
                cfg.ocria_second_reader_model.strip() or DEFAULT_OCRIA_SECOND_READER_MODEL
            )
            _ocria_fp_second_prompt = (
                "glm" if _ocria_fp_second_model.lower().startswith("glm") else "ocria"
            )
            _ocria_fp_second_base_url = cfg.ocria_second_reader_base_url.strip() or None
            _ocria_fp_ollama_host = _resolve_ollama_host(cfg.ollama_host or None)
        extra: dict[str, object] = {
            # --- routing / engine selection (all contributing engines) ---
            "primary_engine": engine_type.value,
            "local_engine": cfg.local_engine.value,
            # Resolved model/backend/task of the local engine, so a swap of its
            # model invalidates the cache too. (Not the fallback chain -- see
            # the GH-525 note below.)
            "local_engine_determinants": self._engine_determinants(cfg.local_engine),
            # GH-525: `judge_hard_pages`, `fallback_chain` and its determinants
            # are deliberately ABSENT. Neither field is read for routing
            # (GH-142 rejected their flags for that), so including them made a
            # config-only toggle invalidate every terminal page and force a
            # reprocess producing byte-identical output.
            #
            # Narrower than "a fallback member cannot contribute" (cubic P3 on
            # #532): a member ENABLED independently still can, and is
            # fingerprinted through `enabled_engines` below. What changing
            # `fallback_chain` alone cannot do is select a provider.
            #
            # Dropping them changes this fingerprint once, for everybody. That
            # cost was the reason not to -- until `_socr_source_digest` was
            # checked: it hashes every shipped .py file, so ANY source edit
            # already invalidates every fingerprint, deliberately ("an
            # output-neutral edit costs one needless reprocess. Re-OCR is
            # cheap"). This edit is one of those, so the cost is not additional.
            #
            # `_warn_inert_config` names them when a config sets them, because
            # ignoring a setting silently is the failure this ticket family is
            # about.
            # PP-5: the agentic provider ladder is built from ``enabled_engines``
            # and pruned by ``max_cost_per_page`` / ``cost_budget`` — all three
            # change which provider produces (or is even tried on) a page, so a
            # change to any must invalidate the per-page resume ledger.  SORTED by
            # engine value (NOT user order): ``provider_ladder`` is cost-ordered
            # and ignores the input list order, so two configs with the same
            # enabled SET in a different order select identical output — recording
            # the raw order would spuriously invalidate the ledger (needless
            # re-OCR).  Adding/removing an engine (a real set change) still does.
            "enabled_engines": sorted(e.value for e in cfg.enabled_engines),
            # And the RESOLVED model/backend/task of EVERY enabled engine, NOT
            # just its name: an enabled engine drives the agentic ladder, so a
            # provider present only through ``enabled_engines`` (not also via
            # primary/local/fallback) would otherwise let a model/backend/
            # task swap reuse a stale terminal sidecar on resume.  Keyed by engine
            # value and SORTED for determinism (the ladder is cost-ordered, not
            # list-ordered, so member identity — not position — drives output).
            "enabled_engine_determinants": {
                e.value: self._engine_determinants(e)
                for e in sorted(cfg.enabled_engines, key=lambda x: x.value)
            },
            "max_cost_per_page": cfg.max_cost_per_page,
            # GH-154 round 3: an EXPLICIT ``--max-cost-per-page 0`` and an
            # OMITTED one both leave ``max_cost_per_page == 0.0``, but
            # ``zero_cap_pinned_forbids_cloud`` now makes them route
            # differently -- the pinned case excludes cloud/remote rungs the
            # unpinned default still admits. Two configs with the same numeric
            # cap must not share a fingerprint when only this bit differs, or
            # a resume could reuse a terminal page an opposite-policy run
            # would route (or refuse) differently.
            "max_cost_per_page_pinned": getattr(cfg, "max_cost_per_page_pinned", False),
            "cost_budget": cfg.cost_budget,
            "max_paid_pages": getattr(cfg, "max_paid_pages", None),
            "max_paid_pages_pinned": getattr(cfg, "max_paid_pages_pinned", False),
            # GH-96: the escalation lane rewrites page text, so a resumed run must
            # not reuse fragments produced with the flag in the other state — that
            # would silently ship a mix of escalated and non-escalated pages.
            "escalate_ambiguous_tables": getattr(cfg, "escalate_ambiguous_tables", False),
            # #1050: the coverage check rewrites flagged pages (WARNING + mark +
            # PNG). Toggling it must not resume a SUCCESS page as clean.
            "check_text_coverage": getattr(cfg, "check_text_coverage", True),
            # Native cell check: advisory by default; gating changes demotion/mark bytes.
            "native_cell_gating": getattr(cfg, "native_cell_gating", False),
            # #1050 step 2: recovery rewrites a flagged page's body (OCR'd words
            # placed in the prose or under the figure). Toggling it must not
            # resume a page written under the other setting.
            # Round 5, item 6: only when it is ON. The flag changes a page's
            # bytes only by recovering words; with it OFF the page is exactly
            # what main produces, so hashing the flag made every OFF run
            # invalidate main's fragments and forced a needless reprocess --
            # the GH-142 failure shape, in the other direction.
            **(
                {"recover_uncovered_text": True}
                if getattr(cfg, "recover_uncovered_text", True)
                else {}
            ),
            # --- rendering / chunking (change the bytes fed to the engine) ---
            "render_dpi": cfg.render_dpi,
            "native_first": cfg.native_first,
            "native_only": cfg.native_only,
            "tiered": cfg.tiered,
            "chunk_threshold": cfg.chunk_threshold,
            "chunk_size": cfg.chunk_size,
            # --- quality gates / routing ---
            "agentic": cfg.agentic,
            "strict_local": cfg.strict_local,
            "audit_min_words": cfg.audit_min_words,
            "judge_backend": cfg.judge_backend,
            # The RESOLVED judge identity, not the (possibly empty) config field.
            # Under the default auto-resolution ``cfg.judge_model`` is "", so
            # pulling or removing a judge model changed how pages were gated
            # without changing the fingerprint — and terminal pages resumed under
            # the other judge (#133). Availability-dependent BY DESIGN: a
            # different judge is a different run, and the ledger must say so.
            # ``JUDGE_IDENTITY_HEURISTIC`` when no vision judge is available, so
            # heuristic-gated pages never resume as VLM-gated ones. An explicit
            # ``--judge-backend heuristic`` short-circuits the resolver: no VLM
            # can run, so probing Ollama would cost 3 HTTP round-trips to record
            # a model that never judges.
            "judge_model": judge_identity,
            # The page judge's WORDING, beside its identity: a prompt edit
            # changes verdicts without changing the model. ``None`` when no
            # VLM judge runs -- the heuristic judge never reads the prompt.
            "page_judge_prompt_digest": (
                None if judge_identity == JUDGE_IDENTITY_HEURISTIC else _page_judge_prompt_digest()
            ),
            "dual_pass_tables": cfg.dual_pass_tables,
            "ocria_table_crops": cfg.ocria_table_crops,
            "ocria_model": _ocria_fp_model,
            "ocria_base_url": _ocria_fp_base_url,
            "ocria_second_reader_model": _ocria_fp_second_model,
            "ocria_second_reader_prompt": _ocria_fp_second_prompt,
            "ocria_second_reader_base_url": _ocria_fp_second_base_url,
            "ocria_ollama_host": _ocria_fp_ollama_host,
            # #229: ``auto_patch_tables`` rewrites table cells in the saved page.
            # Toggling it changed the .md without changing the fingerprint, so a
            # resumed run mixed patched and unpatched pages under one document
            # status. It is read only by the in-loop ``_reread_page_tables`` call,
            # which is itself behind ``dual_pass_tables`` / ``ocria_table_crops``;
            # recording it only when that lane is active avoids invalidation when off.
            "auto_patch_tables": (
                cfg.auto_patch_tables if (cfg.dual_pass_tables or cfg.ocria_table_crops) else None
            ),
            # --- GH-353: table judge ladder ---
            # Flag + both rung identities + the per-call timeout, all recorded
            # only while the gate is on: it rewrites PageState.table_ladder_
            # disposition (and, via the manifest guard, the shipped
            # audit_passed/failure_mode), so a resumed run under a different
            # rung, model, or timeout must not reuse a terminal sidecar the
            # OTHER configuration produced. The prompt file digest catches a
            # wording-only edit to prompts/table_judge.md, which changes what
            # the judges are asked without moving any of the scalars above.
            "table_judge_ladder": cfg.table_judge_ladder,
            "table_judge_rung1_model": (
                cfg.table_judge_rung1_model if cfg.table_judge_ladder else None
            ),
            # GH-366: the HOST too, not just the model tag. A tag is a label,
            # not the thing that answered -- two hosts can serve different
            # builds under the same name, so pointing rung 1 elsewhere while
            # keeping the tag would resume a verdict a different judge produced.
            # That is the same shape as #133 (judge identity) and #229, and this
            # repo has a history of fingerprint-omission bugs (#214).
            #
            # The RESOLVED host, not the config field -- the same distinction
            # ``judge_model`` above makes, and for the same reason. The field
            # defaults to None and ``resolve_ollama_host`` then falls back to
            # OLLAMA_HOST and finally localhost, so two runs against genuinely
            # different daemons both record None and share a fingerprint. That
            # is the omission this ticket exists to close, one level down.
            #
            # SCOPE: rung 1 only, which is what this ticket covers. The broader
            # question -- whether ``ollama_host`` / ``math_model_host`` should be
            # fingerprinted on the same reasoning -- is deliberately NOT settled
            # here: those invalidate every cached page on a laptop/HPC move, and
            # that trade is a separate decision, not a side effect of this one.
            "table_judge_rung1_host": (
                _resolve_ollama_host(cfg.table_judge_rung1_host) if cfg.table_judge_ladder else None
            ),
            "table_judge_rung2_binary": (
                cfg.table_judge_rung2_binary if cfg.table_judge_ladder else None
            ),
            "table_judge_timeout_sec": (
                cfg.table_judge_timeout_sec if cfg.table_judge_ladder else None
            ),
            # GH-974: an EXPLICIT page budget changes which tables get a verdict
            # (a sibling table can exhaust it), so a cached terminal must not
            # outlive a changed one. Present only when set: the key's absence is
            # the default, so existing fingerprints (and resumes) are unchanged,
            # and the derived default tracks ``table_judge_timeout_sec`` above
            # and the formula in the source digest.
            **(
                {"table_judge_page_budget_sec": cfg.table_judge_page_budget_sec}
                if cfg.table_judge_ladder and cfg.table_judge_page_budget_sec is not None
                else {}
            ),
            "table_judge_prompt_digest": (
                _table_judge_prompt_digest() if cfg.table_judge_ladder else None
            ),
            # GH-367: the cell-transcribe prompt is the constrained model
            # role that can lift a binding clamp. A wording-only edit
            # changes what counts as a raster disproof and must not reuse
            # a previously lifted sidecar.
            "cell_transcribe_prompt_digest": (
                _cell_transcribe_prompt_digest() if cfg.table_judge_ladder else None
            ),
            # P1: the blind cell-transcription adjudicator. Its identity, its
            # per-call cost and its prompt all change what a table page ends up
            # labelled, so a resumed run must not reuse a page judged under a
            # different adjudicator. Gated on the ladder flag exactly like the
            # rung entries above: with the ladder off none of it runs.
            "table_judge_adjudicator_model": (
                cfg.table_judge_adjudicator_model if cfg.table_judge_ladder else None
            ),
            "table_judge_adjudicator_host": (
                cfg.table_judge_adjudicator_host if cfg.table_judge_ladder else None
            ),
            "table_judge_adjudicator_cost_per_call_usd": (
                cfg.table_judge_adjudicator_cost_per_call_usd if cfg.table_judge_ladder else None
            ),
            "table_cells_transcribe_prompt_digest": (
                _table_cells_transcribe_prompt_digest() if cfg.table_judge_ladder else None
            ),
            # --- figures ---
            # ``save_figures`` controls PNG extraction + image-ref embedding.
            # ``describe_figures`` is the separate opt-in for VLM captions.
            # Both change the saved .md content, so both must invalidate the cache.
            "save_figures": cfg.save_figures,
            "describe_figures": cfg.describe_figures,
            # #635 Stage 1: the caller's acceptance hook, by IDENTITY. It is the
            # only safety valve the chart reader offers, and it runs on the
            # candidate path, which a resumed terminal page never crosses -- so
            # without this entry, turning a REJECTING hook on after a run leaves
            # the rejected table in the document (the GH-214 family, and the
            # standing "fingerprint omits the source version" note). Identity,
            # not the body: module.qualname is deterministic across checkouts
            # and closes the dangerous direction (absent -> present, or one hook
            # swapped for another). A caller who edits the hook's LOGIC without
            # renaming it is not detected; the config docstring says so.
            "chart_constraint_hook": (
                f"{_h.__module__}.{_h.__qualname__}"
                if (_h := getattr(cfg, "chart_constraint_hook", None)) is not None
                else ""
            ),
            # --- corrupt-font math recovery (separate from GH-36) ---
            # ``recover_corrupt_math`` re-renders equations through a VLM and
            # replaces page text, so the flag AND the model identity change the
            # saved bytes. The model is recorded only while the flag is on: an
            # unused model default must not force a needless reprocess (#233).
            "recover_corrupt_math": cfg.recover_corrupt_math,
            # #1063: the model actually CALLED (the served id on an OpenAI-compatible run;
            # unchanged on Ollama), plus the backend, recorded only on that route so an
            # Ollama run keeps its fingerprint.
            "math_model": (
                self._maths_wire_model(cfg.math_model) if cfg.recover_corrupt_math else None
            ),
            **(
                {"maths_backend": self._maths_backend_label()}
                if self._maths_openai_served_model() is not None
                and (
                    cfg.recover_corrupt_math
                    or cfg.equation_region_lane
                    or (cfg.recover_clean_equations and cfg.detect_equations)
                )
                else {}
            ),
            # --- GH-36a: equation region detection ---
            # ``detect_equations`` controls whether display-equation regions are
            # detected, cropped, and recorded in provenance (model-free, GH-36a).
            # Changing it changes the audit log and crop artefacts, so it must
            # invalidate the cache.
            "detect_equations": cfg.detect_equations,
            # --- GH-36b: clean-equation → LaTeX via local VLM + 1A gate ---
            # ``recover_clean_equations`` enables the engine call + pylatexenc
            # 1A gate + 1C sidecar attachment.  Changing it changes the .md
            # content (sidecar blocks appear/disappear) so it invalidates cache.
            "recover_clean_equations": cfg.recover_clean_equations,
            # --- P4-R: the agentic equation-region lane ---
            # The lane routes table-free equation pages out of the free native
            # bypass and can attach crop-backed LaTeX beside the native slice,
            # so toggling it changes the saved .md and must invalidate the
            # per-page resume ledger.
            "equation_region_lane": cfg.equation_region_lane,
            # #230: the model that produces those LaTeX sidecars. Swapping it
            # changes the sidecar text, so it must invalidate. It now has TWO
            # consumers -- the legacy GH-36b lane, which runs iff BOTH of its
            # flags are set (``recover_clean_equations and detect_equations``),
            # and P4-R, which reads it whenever the region lane is on. Record
            # the model when EITHER consumer can run; recording it when neither
            # can would force a needless reprocess over an unused default (#233).
            "clean_equation_model": (
                self._maths_wire_model(cfg.clean_equation_model)
                if (
                    (cfg.recover_clean_equations and cfg.detect_equations)
                    or cfg.equation_region_lane
                )
                else None
            ),
            "figures_engine": cfg.figures_engine.value,
            # #232 / #238: the caption model was invisible to the fingerprint,
            # then wrongly recorded as ``gemini_model`` -- pure config -- even
            # though ``_get_vision_engine`` (:5934) returns three observably
            # different caption producers depending on runtime reachability
            # (LocalFirst+Ollama, GeminiAPIEngine alone, or None), so a document
            # OCR'd with Ollama and resumed without it silently reused sidecars
            # whose captions came from a different model. The RESOLVED engine
            # identity, not the config field -- same distinction ``judge_model``
            # above makes, and for the same reason: availability-dependent BY
            # DESIGN. ``CAPTION_IDENTITY_NONE`` when neither engine is reachable,
            # so "captions attempted, produced none" cannot share a fingerprint
            # with "captions never attempted". Recorded (and probed) only while
            # captions are produced -- ``describe_figures=False`` short-circuits
            # before the resolver is even called, exactly like the judge's
            # ``--judge-backend heuristic`` short-circuit above, because probing
            # Ollama would cost a round-trip to record a model that never runs.
            "figure_caption_fallback_model": (
                self._resolve_caption_engine_identity() if cfg.describe_figures else None
            ),
            "figures_max_total": cfg.figures_max_total,
            "figures_max_per_page": cfg.figures_max_per_page,
            # Number-free crop descriptions change the saved bytes (a blockquote under each
            # crop), so a run with them and a run without must not share a resume gate.
            # The prompt version rides along: new wording must not reuse old descriptions.
            # Only the EFFECTIVE state is recorded (native-only never describes).
            "figure_descriptions": (
                _crop_descriptions.PROMPT_VERSION
                if cfg.describe_figure_crops and not cfg.native_only
                else None
            ),
            # --- output-semantics code versions (issue #38) ---
            # The normalizer/assembler can change what bytes an identical
            # engine response produces. Without these, corpora cached under
            # the digit-fusing v1 normalizer pass the resume gate forever and
            # the fix never reaches them. Late import so monkeypatched
            # versions (tests) flow through.
            "normalizer_version": _manifest_versions()[0],
            "assembly_version": _manifest_versions()[1],
            # --- GH-214: socr's own source identity ---
            # The two versions above cover the normalizer and assembler only. Every
            # OTHER output-affecting module (born_digital, tables, judge, engines)
            # could change without moving any value in this dict, so a correctness
            # fix would leave already-terminal pages skippable and never reach them.
            # Hashing the shipped package closes that generally, and fails safe:
            # an output-neutral edit costs a reprocess, never a stale result.
            "socr_source_digest": _socr_source_digest(),
        }
        return run_fingerprint(
            primary["model"], primary["backend"] or "socr", primary["task"], None, extra=extra
        )

    def process(
        self,
        pdf_path: Path,
        output_dir: Path | None = None,
        scan_root: Path | None = None,
    ) -> EngineResult:
        """Process a single PDF through analysis, agentic extraction, and assembly.

        Returns an EngineResult summarising the best extraction.

        ``output_dir`` overrides the output root verbatim (``-o``); when omitted
        the canon default ``<input-parent>/ocr/`` is resolved via the contract's
        :func:`resolve_output_root`. ``scan_root`` is the directory the input was
        discovered under: the batch input dir for a batch member (so the
        per-doc key mirrors the input subtree relative to it), or the file's
        parent for a standalone single-file run. It is NEVER ``pdf.parent`` for
        a batch member, which would collapse the key to the basename and defeat
        the canon's basename-collision fix.
        """
        pdf_path = Path(pdf_path)
        # Cold review round 3, new finding 1: a public run starts a fresh
        # reachability epoch. A pipeline object outlives a run, and a cache
        # that never resets means a rung that came back between runs is never
        # observed. Suppressed under ``process_batch``, which is ONE run whose
        # pre-gate and per-file answers must agree.
        if not self._in_batch_run:
            self._reset_table_judge_rung_probes()
        else:
            self._reset_gemini_per_document_empty_state()
        self._report_inert_config()
        out_dir = self._resolve_output_root(pdf_path, output_dir)
        self._scan_root = scan_root if scan_root is not None else pdf_path.parent

        # Resolve AUTO engine before starting
        if self.config.primary_engine == EngineType.AUTO:
            self.config.primary_engine = resolve_auto_engine_for_config(self.config)
            if not self.config.quiet:
                console.print(
                    f"[dim]Auto-selected engine: {self.config.primary_engine.value}[/dim]"
                )

        # Single-file resume gate (canon): skip a doc already completed under the
        # SAME input checksum AND run fingerprint, with its .md still on disk.
        # Consulted here (not just in batch) so a re-run under a different model /
        # task / flag reprocesses. --reprocess forces a re-run. Batch enters via
        # process_batch's own gate, so this only fires on the single-file path.
        skipped = self._resume_skip(pdf_path, out_dir)
        if skipped is not None:
            return skipped

        # Fail closed BEFORE re-emitting output, not only after (cold review
        # round 4). The terminal write at the end is atomic, but atomicity only
        # protects what it writes: a matching OLDER entry -- completed,
        # latch-free, its output since deleted -- survives a failed terminal
        # write, and this run will have re-created the output it points at, so
        # it becomes resumable again with no latch and the next run skips the
        # document whole. Invalidating that record first means a failure
        # anywhere in the run leaves an entry the gate refuses.
        prior_halt_latch = self._prior_halt_latch(pdf_path, out_dir)
        refused = self._invalidate_root_entry_for_rerun(
            pdf_path, out_dir, keep_halt_latch=prior_halt_latch
        )
        if refused is not None:
            return refused

        unreadable = self._refuse_unreadable_input(pdf_path, out_dir)
        if unreadable is not None:
            return unreadable

        doc = self._document_handle_for(pdf_path)
        state = DocumentState(handle=doc)
        state.prior_halt_pending = prior_halt_latch

        if not self.config.quiet:
            console.print(f"[blue]Processing:[/blue] {doc.filename}")
            console.print(f"[dim]{doc.page_count} pages, {doc.size_mb:.1f} MB[/dim]")

        # Analyze the document before entering the per-page agentic lane.
        self._phase_analyze(state)
        # The fused loop owns all per-page extraction, including its optional
        # in-loop table reread, before final assembly.
        self._phase_agentic(state, out_dir)

        final_result = self._phase_assemble(state, out_dir)

        if not self.config.quiet:
            self._print_summary(final_result, state)

        return final_result

    def process_batch(self, input_dir: Path, output_dir: Path | None = None) -> list[EngineResult]:
        """Process all PDFs in a directory with incremental tracking.

        The exit-code-bearing summary is exposed on ``self.last_outcome`` (a
        contract :class:`RunOutcome`); the CLI consults it so the batch exit
        code is nonzero when any file failed (the canon's uniform exit policy).
        """
        self._reset_table_judge_rung_probes()
        self._report_inert_config()

        from ocr_output_contract import (
            RootIndex,
            RunOutcome,
            Status,
            is_within_output_root,
            relative_key,
            safe_checksum,
        )

        from socr.core.result import contract_status_for

        input_dir = Path(input_dir)
        out_dir = self._resolve_output_root(input_dir, output_dir)
        outcome = RunOutcome()
        self.last_outcome = outcome

        # The canonical contract RootIndex is the SINGLE authoritative writer of
        # <root>/metadata.json and the SINGLE resume index. The legacy
        # MetadataManager (basename-keyed, TZ-naive, no fingerprint, no
        # output-existence check) is no longer used here: it used to CLOBBER the
        # RootIndex written by process()->_phase_assemble. RootIndex.record is
        # already called per-doc inside process(); the batch loop only READS it
        # for the resume gate.
        root_index = RootIndex(out_dir)
        # Resolve AUTO -> concrete ONCE so the gate's fingerprint matches the one
        # process() records for every file in this batch.
        run_fp = self._run_fingerprint(self._resolve_primary_engine())

        # Exclude anything under the resolved output root so a re-run never
        # re-ingests socr's own .md/figure outputs as fresh inputs.
        pdfs = sorted(p for p in input_dir.glob("*.pdf") if not is_within_output_root(p, out_dir))
        if not pdfs:
            if not self.config.quiet:
                console.print("[yellow]No PDF files found[/yellow]")
            return []

        to_process = []
        skipped_partial: list[str] = []

        # Cold review round 3, finding 1: the pre-gate predicate is now
        # per-file, because each entry names the rung kinds IT is waiting on.
        # The run-local memoization that used to live here would have collapsed
        # those different questions into one answer; the per-kind cache on the
        # pipeline does the memoizing instead, so a batch still probes each rung
        # kind at most once.
        for pdf in pdfs:
            # Resume gate via the canon: an unreadable input (safe_checksum None)
            # is NEVER treated as completed — it falls through to process(), which
            # records a per-file failure rather than aborting the batch (SYS-02).
            checksum = safe_checksum(pdf)
            rel_key = relative_key(pdf, input_dir)
            already_done = checksum is not None and _resume_skippable(
                root_index,
                rel_key,
                checksum,
                run_fp,
                out_dir,
                equation_lane_retry_blocks=self._equation_lane_retry_blocks_resume(),
                table_judge_retry_blocks=self._table_judge_retry_blocks_resume,
                table_escalation_retry_blocks=self._escalation_retry_blocks_resume,
            )
            if already_done and not self.config.reprocess:
                # #897: a skipped file whose last run was PARTIAL still counts as
                # partial in this run's outcome, so GH-177's nonzero-on-partial
                # holds for batch exactly as #896 made it hold for `socr process`.
                # A cleanly completed file is skipped silently: nothing was
                # attempted and nothing is wrong.
                entry = root_index.files.get(rel_key) or {}
                if str(entry.get("status") or "") == "partial":
                    skipped_partial.append(pdf.name)
                    # A --dry-run only previews; it must not change the exit code
                    # (GH-368). It still names the partial files below.
                    if not self.config.dry_run:
                        outcome.add(
                            Status.PARTIAL,
                            detail=f"{pdf} (skipped: recorded as partial; pass --reprocess to retry)",
                        )
                if self.config.verbose:
                    console.print(f"[dim]Skipping: {pdf.name}[/dim]")
            else:
                to_process.append(pdf)

        if skipped_partial and not self.config.quiet:
            console.print(
                f"[yellow]{len(skipped_partial)} skipped file(s) are recorded as partial"
                "[/yellow] -- pass --reprocess to retry them"
            )
        if not to_process:
            if not self.config.quiet:
                console.print("[green]All files already processed[/green]")
                console.print("[dim]Use --reprocess to force reprocessing[/dim]")
            return []

        if self.config.dry_run:
            if not self.config.quiet:
                console.print(f"[blue]Would process {len(to_process)} file(s):[/blue]")
                for pdf in to_process:
                    size_mb = pdf.stat().st_size / (1024 * 1024)
                    console.print(f"  {pdf.name} ({size_mb:.1f} MB)")
            return []

        if not self.config.quiet:
            console.print(f"[blue]Processing {len(to_process)} file(s)...[/blue]")
            console.print(f"[blue]Output:[/blue] {out_dir}\n")

        results: list[EngineResult] = []
        start = time.time()

        # Cold review round 3, new finding 1: the batch is ONE reachability
        # epoch. It was reset on entry above, and the per-file ``process`` calls
        # below must not reset it again, or the pre-gate's admission decision and
        # the per-file resume decision could disagree inside one run. ``finally``
        # so an exception cannot leave the pipeline believing it is still in a batch.
        self._in_batch_run = True
        try:
            for pdf in to_process:
                # Thread the BATCH input dir as scan_root so each per-doc key is the
                # path relative to input_dir (subtree-mirrored), NOT the basename.
                try:
                    result = self.process(pdf, out_dir, scan_root=input_dir)
                except Exception as exc:  # one bad file must not abort the batch
                    logger.warning("batch: %s failed: %s", pdf.name, exc)
                    outcome.add(Status.FAILED, detail=str(pdf))
                    results.append(
                        EngineResult(
                            document_path=pdf,
                            engine="none",
                            status=DocumentStatus.ERROR,
                            error=str(exc),
                        )
                    )
                    continue
                results.append(result)
                # GH-177: one mapping, shared with the single-file path, so the two
                # cannot drift into opposite exit codes for the same document.
                # process()->_phase_assemble already recorded this doc in the
                # canonical RootIndex with the contract schema (model/backend/
                # fingerprint/UTC timestamp). No legacy second write — that was
                # the clobber that downgraded the root index to legacy shape.
                doc_status = contract_status_for(result)
                if doc_status is Status.COMPLETED:
                    outcome.add(Status.COMPLETED, output_path=str(pdf))
                else:
                    outcome.add(doc_status, detail=str(pdf))

        finally:
            self._in_batch_run = False

        if not self.config.quiet:
            ok = outcome.completed
            console.print(f"\n[green]Completed:[/green] {ok}/{len(to_process)} files")
            if outcome.has_failures:
                console.print(
                    f"[yellow]Failed/partial:[/yellow] {outcome.failed + outcome.partial}"
                )
            console.print(f"[dim]Total time: {time.time() - start:.1f}s[/dim]")
            self._print_ran_without()

        return results

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def _run_engine_on_pages(
        self,
        state: DocumentState,
        page_nums: list[int],
        enhancement_pages: list[int],
        engine_type: EngineType,
        label: str,
        profile: ProviderProfile | None = None,
        subprocess_timeout_sec: float | None = None,
    ) -> list[PageOutput]:
        """Render pages to images and run a CLI engine per-page.

        Each page is rendered to a PNG, the CLI processes the image directory,
        and we get back one PageOutput per page with real text. No more
        page_num=0 whole-doc hack.

        Args:
            state: Document state.
            page_nums: 1-indexed page numbers to process.
            enhancement_pages: Pages that have native text fallback.
            engine_type: Which engine to use.
            label: Label for log messages ("local" or "cloud").
            profile: The ladder rung being executed, when there is one. Supplies
                the backend/model overrides that make an ambiguous engine run as
                the rung declares (GH-159) — without it, the cloud Qwen rung
                silently executed the local build. ``None`` keeps the pure
                config-derived behaviour used by the non-agentic phases.
            subprocess_timeout_sec: GH-172 — bound for the underlying CLI
                subprocess call, in seconds. ``None`` keeps the existing
                whole-document ``config.timeout`` bound; the agentic per-page
                loop passes its own soft per-provider deadline so a wedged CLI
                is killed at the SAME bound the loop reports as its timeout,
                instead of surviving up to the document timeout unattended.

        Returns:
            List of PageOutput, one per page_num, with per-page text.
        """
        engine = get_engine(engine_type)

        # GH-159: a rung's declared (backend, model) must actually run, not merely
        # be recorded as provenance. Overrides are empty for every unambiguous
        # profile, so this is a no-op except on the cloud Qwen rung.
        run_config = self.config
        if profile is not None:
            overrides = execution_overrides(profile)
            if overrides:
                run_config = replace(self.config, **overrides)
                logger.info(
                    "[GH-159] provider %s pins backend=%r model=%r for this call",
                    profile.id or engine_type.value,
                    overrides.get("qwen_backend"),
                    overrides.get("qwen_model"),
                )

        def native_fallback(
            page_num: int, failure_mode: FailureMode, error: str = ""
        ) -> PageOutput:
            ps = state.pages[page_num]
            if self._page_has_tables(page_num, ps):
                ps.native_table_structure_failed = True
                # #1266 round 3: the page now takes the D3 floor or the box-less route,
                # both of which may ship a "see image" marker; render that image.
                _figs = getattr(state, "figures_dir", None)
                if _figs is not None and not getattr(ps, "d3_floor_png_ref", ""):
                    ps.d3_floor_png_ref = self._render_d3_floor_png(
                        state.handle.path, page_num, _figs
                    )
            return PageOutput(
                page_num=page_num,
                text=ps.native_text or "",
                status=PageStatus.WARNING,
                engine="native",
                failure_mode=failure_mode,
                error=error,
                audit_passed=False,
            )

        # GH-159: `is_available()` probes the LOCAL tier -- `VLLM_BASE_URL` or the
        # local instruct build -- so it returns False on a machine that can only
        # reach Ollama Cloud. Asking it about the cloud rung would refuse that rung
        # before its pinned config ever ran, which is the "cloud-only environments
        # successfully use the qwen-cloud rung" acceptance criterion. The two probes
        # are deliberately separate (see `qwen.cloud_model_available`); pick the one
        # that answers for the rung actually being executed.
        if is_cloud_qwen(profile):
            from socr.engines.qwen import cloud_model_available

            try:
                available = cloud_model_available()
            except Exception:  # a probe must never crash routing
                available = False
        else:
            available = engine.is_available()

        gemini_blocked: list[int] = []

        if not available:
            logger.warning(f"{engine.name} not available for {label} OCR")
            if not self.config.quiet:
                console.print(
                    f"  [yellow]{engine.name} not available -- "
                    "using native text as fallback[/yellow]"
                )
            outputs: list[PageOutput] = []
            for page_num in page_nums:
                ps = state.pages[page_num]
                if page_num in enhancement_pages and ps.native_text:
                    outputs.append(
                        native_fallback(
                            page_num,
                            FailureMode.MODEL_UNAVAILABLE,
                            f"{engine.name} unavailable; native text used as fallback",
                        )
                    )
                else:
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            text="",
                            status=PageStatus.ERROR,
                            engine=engine.name,
                            failure_mode=FailureMode.MODEL_UNAVAILABLE,
                        )
                    )
            return outputs

        if engine_type == EngineType.GEMINI and self._max_paid_pages_limit() is not None:
            remaining = self._gemini_paid_budget_remaining() or 0
            gemini_blocked = page_nums[remaining:]
            page_nums = page_nums[:remaining]
            if gemini_blocked:
                logger.warning(
                    "%s: skipping %s page(s) — max_paid_pages budget exhausted",
                    engine.name,
                    len(gemini_blocked),
                )
                if not self.config.quiet:
                    console.print(
                        f"  [yellow]{engine.name}: max_paid_pages cap reached — "
                        f"skipping {len(gemini_blocked)} page(s)[/yellow]"
                    )
            if not page_nums:
                return [
                    self._gemini_budget_blocked_output(pn, engine.name) for pn in gemini_blocked
                ]
            self._record_gemini_paid_pages(len(page_nums))

        if engine_type == EngineType.GEMINI and self._gemini_quota_circuit_open:
            self._gemini_circuit_skips += len(page_nums)
            if state.paid_disabled is not None:
                state.paid_disabled["pages_skipped"] = self._gemini_circuit_skips
            skipped = [self._gemini_circuit_blocked_output(pn, engine.name) for pn in page_nums]
            if gemini_blocked:
                skipped.extend(
                    self._gemini_budget_blocked_output(pn, engine.name) for pn in gemini_blocked
                )
            return skipped

        gemini_empty_blocked: list[int] = []
        if engine_type == EngineType.GEMINI and self._gemini_empty_exhausted_pages:
            gemini_empty_blocked = [
                pn for pn in page_nums if pn in self._gemini_empty_exhausted_pages
            ]
            page_nums = [pn for pn in page_nums if pn not in self._gemini_empty_exhausted_pages]
            if gemini_empty_blocked and not self.config.quiet:
                console.print(
                    f"  [yellow]{engine.name}: skipping {len(gemini_empty_blocked)} page(s) — "
                    "empty response already retried once this run[/yellow]"
                )
            if not page_nums:
                blocked = [
                    self._gemini_empty_exhausted_output(pn, engine.name)
                    for pn in gemini_empty_blocked
                ]
                if gemini_blocked:
                    blocked.extend(
                        self._gemini_budget_blocked_output(pn, engine.name) for pn in gemini_blocked
                    )
                return blocked

        if not self.config.quiet:
            console.print(
                f"  Running {engine.name} on {len(page_nums)} {label} pages (per-page)..."
            )

        # Render pages to images → CLI processes images → per-page results
        call_started = time.monotonic()
        page_outputs = engine.process_pages(
            pdf_path=state.handle.path,
            page_nums=page_nums,
            config=run_config,
            dpi=run_config.render_dpi,
            subprocess_timeout=subprocess_timeout_sec,
        )
        page_outputs = self._retry_empty_answers(
            state,
            engine,
            run_config,
            page_outputs,
            None
            if subprocess_timeout_sec is None
            else subprocess_timeout_sec - (time.monotonic() - call_started),
        )

        # For enhancement pages where OCR failed, fall back to native text
        final: list[PageOutput] = []
        for po in page_outputs:
            if po.status != PageStatus.SUCCESS and po.page_num in enhancement_pages:
                ps = state.pages[po.page_num]
                if ps.native_text:
                    final.append(
                        native_fallback(
                            po.page_num,
                            po.failure_mode
                            if po.failure_mode != FailureMode.NONE
                            else FailureMode.AUDIT_FAILED,
                            po.error or f"{engine.name} OCR failed; native text used as fallback",
                        )
                    )
                    continue
            final.append(po)

        if engine_type == EngineType.GEMINI:
            import time as _time

            from socr.routing.gemini_quota import (
                GEMINI_TRANSIENT_BACKOFF_SEC,
                gemini_quota_failure_class,
            )

            adjusted: list[PageOutput] = []
            for po in final:
                detail_parts: list[str] = []
                for attr in ("error", "skip_reason"):
                    raw = getattr(po, attr, None)
                    if isinstance(raw, str) and raw.strip():
                        detail_parts.append(raw.strip())
                detail = " ".join(detail_parts)
                kind = gemini_quota_failure_class(detail)
                if kind == "exhausted":
                    self._trip_gemini_quota_circuit(state, detail)
                    adjusted.append(po)
                    continue
                if (
                    kind == "transient"
                    and len(page_nums) == 1
                    and po.page_num not in self._gemini_transient_retried_pages
                ):
                    self._gemini_transient_retried_pages.add(po.page_num)
                    if not self.config.quiet:
                        console.print(
                            f"  [yellow]{engine.name}: transient quota on p{po.page_num}; "
                            f"backoff {GEMINI_TRANSIENT_BACKOFF_SEC:.0f}s, retry once[/yellow]"
                        )
                    _time.sleep(GEMINI_TRANSIENT_BACKOFF_SEC)
                    retry_out = engine.process_pages(
                        pdf_path=state.handle.path,
                        page_nums=[po.page_num],
                        config=run_config,
                        dpi=run_config.render_dpi,
                        subprocess_timeout=subprocess_timeout_sec,
                    )
                    if retry_out:
                        po = retry_out[0]
                        detail_parts = []
                        for attr in ("error", "skip_reason"):
                            raw = getattr(po, attr, None)
                            if isinstance(raw, str) and raw.strip():
                                detail_parts.append(raw.strip())
                        detail = " ".join(detail_parts)
                        if gemini_quota_failure_class(detail) == "exhausted":
                            self._trip_gemini_quota_circuit(state, detail)
                adjusted.append(po)
            final = adjusted

        if not self.config.quiet:
            ok = sum(1 for p in final if p.status == PageStatus.SUCCESS)
            console.print(f"  {ok}/{len(page_nums)} pages succeeded")

        if gemini_empty_blocked:
            final.extend(
                self._gemini_empty_exhausted_output(pn, engine.name) for pn in gemini_empty_blocked
            )

        if gemini_blocked:
            final.extend(
                self._gemini_budget_blocked_output(pn, engine.name) for pn in gemini_blocked
            )

        return final

    # ------------------------------------------------------------------
    # P4-R: region-scoped equation lane (advisory, never replaces prose)
    # ------------------------------------------------------------------

    #: Every terminal disposition the lane records for a region, plus its two
    #: page-level outcomes. Named here because ``_restore_terminal_page_state``
    #: replays audit events from an explicit allowlist: a kind missing from this
    #: set is persisted in the page sidecar but disappears from
    #: ``audit_log.json`` the moment the page resumes, which is exactly how a
    #: rejected reading would become invisible (the #252 / GH-353 D1a shape).
    EQUATION_LANE_EVENT_KINDS = frozenset(
        {
            "equation_region_reading_attached",
            "equation_region_reading_rejected",
            # #1145 slice 3: the LEGACY seam's accept record
            # (``_attach_equation_latex_sidecars``, under --detect-equations
            # --recover-clean-equations). It splices a model's reading into the
            # page exactly as the region lane does, and it was absent from this
            # allowlist -- so by this set's own docstring it "disappears from
            # audit_log.json the moment the page resumes", which was already the
            # #252 shape for that seam and is independent of #1145. #1145 makes
            # it load-bearing too: the unverified-equation clause keys on it, and
            # a clause whose evidence is dropped on resume would silently
            # un-demote the page on the next run.
            "equation_latex_accepted",
            # Its sibling, by the GH-522 argument already made for the region
            # lane's own refusal record two entries down: "refusing a reading is
            # only acceptable BECAUSE the crop survives for a human to check;
            # without this the record was dropped on resume and the guarantee
            # held only until the next run". Exactly as true for the legacy
            # seam's refusal, which also retains a crop. Surfaced by widening
            # ``_emitted_equation_kinds``'s scanner to see a kind assigned to a
            # local -- the shape that had hidden this whole family from the
            # guard in both directions.
            "equation_latex_rejected_kept_crop",
            # GH-522 (cubic P1 on #537): the refusal record and, with it, the
            # `crop_path` pointing at the evidence. Refusing a reading is only
            # acceptable BECAUSE the crop survives for a human to check; without
            # this the record was dropped on resume and the guarantee held only
            # until the next run.
            "equation_region_reading_unverifiable",
            # GH-540: the legacy seam's refusal, for the same reason and one
            # stronger. The shipped markdown does say a reading was withheld --
            # an HTML comment beside the crop carries the validation reason --
            # but the WITHHELD READING ITSELF (`raw_latex`) lives only in this
            # event. Drop it on resume and nobody can tell what was refused, only
            # that something was. Replaying it also removes an asymmetry with no
            # principle behind it: the region lane's refusal survived a resume
            # and the legacy one did not.
            "equation_sidecar_refused",
            "equation_region_reading_unvalidated",
            "equation_region_reading_unaligned",
            "equation_region_reading_unsafe_markup",
            "equation_lane_no_region",
            "equation_lane_detection_failed",
            # GH-157: a terminal disposition -- a detected region whose sidecar
            # was never attached because no PageOutput existed for its page.
            # Dropping it on resume would make that skip invisible again on
            # every run after the one that recorded it, the exact shape this
            # allowlist exists to close.
            "equation_sidecar_skipped_no_page_output",
            # #1063: a detected crop the clean-equation reader was refused on (cloud
            # policy, a model the OpenAI-compatible server does not serve, an
            # unconfigured server). Terminal for the same reason.
            "equation_sidecar_skipped_model_refused",
        }
    )

    native_cell_check_event_kinds = staticmethod(native_cell_check_event_kinds)

    row_binding_event_kinds = staticmethod(row_binding_event_kinds)

    rollback_row_binding_page_state = staticmethod(_fragments.rollback_row_binding_page_state)

    rollback_native_cell_page_state = staticmethod(_fragments.rollback_native_cell_page_state)

    @classmethod
    def resume_restore_kinds(cls) -> frozenset[str]:
        """Audit-event kinds `_restore_terminal_page_state` replays.

        A method rather than an inline expression (cubic P2 on #551) so a test
        can drive the REAL assembly. The guard for it previously rebuilt this
        union from the same three sources: dropping a term here left that test
        green while the filter silently stopped replaying a whole family --
        exactly the failure the guard exists to catch, reproduced in the guard.
        """
        from socr.judge.table_verdict import TABLE_LADDER_EVENT_KINDS

        return frozenset(
            TABLE_LADDER_EVENT_KINDS | cls.EQUATION_LANE_EVENT_KINDS | _RESUME_REPLAYED.keys()
        )

    #: The backends the lane's transport can actually address. ``latex_for_crop``
    #: POSTs to ``{host}/api/generate`` -- the Ollama generate API -- so a
    #: profile serving the same model over vLLM, Gemini or anything else is NOT
    #: a provider for this call, however identical its model tag looks.
    #: Cold review round 2, finding 4.
    EQUATION_LANE_BACKENDS = frozenset({"ollama", "ollama-cloud"})

    _equation_lane_availability_refusal = staticmethod(_equation_lane_availability_refusal)

    # ------------------------------------------------------------------
    # PP-7: Chart-asset routing lane
    # ------------------------------------------------------------------

    def _is_chart_asset_page(self, page_num: int, ps: PageState, pdf_path: Path) -> bool:
        """PP-7: return True when a born-digital page carries chart marks.

        This predicate answers *eligibility*, not the final route. Fires when ALL of:
          - The page is born-digital with native text (otherwise it goes to OCR anyway).
          - It IS native-eligible (i.e. ``_is_native_eligible_without_ocr`` returns True —
            no needs_ocr_enhancement, native_first enabled). Tables no longer exclude a
            page from this check (GH-150 TICKET-B1), because a mixed chart+table page must
            still be *detectable* here in order to be arbitrated by the caller.
          - ``has_chart_marks`` detects at least one vector chart cluster OR embedded
            raster image on the page.

        Eligibility is NOT the page-level chart lane. The caller (``_phase_agentic``)
        splits eligible pages in two:

          - **chart-only** (no table signal) → the page-level chart-asset lane, which
            appends a whole-page PNG ref after ``ps.native_text``. Correct only when the
            chart IS the page.
          - **chart + table** → the *normal* route, where ``rowize_from_words_chart_aware``
            emits an inline placeholder at the chart's own y-position. Appending would
            sink the chart below every table that followed it and break source order.
            The caller emits a ``chart_table_arbitration`` audit event for these.

        This predicate is called BEFORE the native-bypass branch in the agentic loop so
        chart pages are intercepted instead of shipping as pure native word-salad prose.

        Do NOT call this predicate when ``_is_native_eligible_without_ocr`` returns False
        (i.e. the page would go to the OCR ladder anyway); there is nothing to intercept.

        Exceptions from open_pdf or has_chart_marks propagate to the sole caller
        (_phase_agentic's chart-eligibility scan) for audited fail-soft handling.
        """
        # Must be native-eligible first (chart lane is a sub-case of native).
        if not self._is_native_eligible_without_ocr(page_num, ps):
            return False
        # Open the PDF page and run the vector detector.
        from socr.core.pdf import open_pdf

        with open_pdf(pdf_path) as doc:
            page = doc[page_num - 1]
            return has_chart_marks(page)

    def _render_chart_page_png(
        self,
        pdf_path: Path,
        page_num: int,
        figures_dir: Path,
    ) -> str:
        """PP-7: render the full page as a PNG and save it to ``figures_dir``.

        Renders at ``RENDER_DPI`` (same as FigureExtractor) and saves with a
        deterministic name ``chart_page_{page_num}.png`` so the path is
        predictable and the file is distinguishable from regular extracted figures.

        Returns the saved path as a string.

        Raises ``RuntimeError`` on any render failure — the caller is responsible
        for fail-closed handling (hard audit error, never silent degradation).
        """
        from socr.figures.extractor import RENDER_DPI

        figures_dir.mkdir(parents=True, exist_ok=True)
        try:
            import fitz
            from PIL import Image

            from socr.core.pdf import open_pdf

            with open_pdf(pdf_path) as doc:
                page = doc[page_num - 1]
                # GH-307: the chart PNG is the ONLY artifact carrying this page's
                # visual semantics -- the lane records "data values not
                # transcribed" and hands the reader the image instead. A sideways
                # image is the whole payload, rendered unreadable.
                from socr.core.born_digital import upright_rotation_for

                mat = fitz.Matrix(RENDER_DPI / 72, RENDER_DPI / 72)
                rotation = upright_rotation_for(page)
                if rotation:
                    mat = mat.prerotate(rotation)
                pix = page.get_pixmap(matrix=mat)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        except Exception as exc:
            raise RuntimeError(
                f"chart-lane PNG render failed for p{page_num} of {pdf_path.name}: {exc}"
            ) from exc

        out_path = figures_dir / f"chart_page_{page_num}.png"
        try:
            img.save(out_path)
        except Exception as exc:
            raise RuntimeError(f"chart-lane PNG save failed for p{page_num}: {exc}") from exc
        return str(out_path)

    _grid_authored_by_socr = staticmethod(_fragments._grid_authored_by_socr)

    _chart_region_note = staticmethod(_notes._chart_region_note)

    _equation_sidecar_skipped_note = staticmethod(_notes._equation_sidecar_skipped_note)

    _floor_cause_is_contradiction = staticmethod(_notes._floor_cause_is_contradiction)

    _floor_cause_is_witness_unverifiable = staticmethod(_notes._floor_cause_is_witness_unverifiable)

    _floor_cause_is_no_witness = staticmethod(_notes._floor_cause_is_no_witness)

    def _withhold_unconfirmed_table(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        figures_dir: Path | None,
    ) -> bool:
        """#1203: THE gate. A suspect old-scan page's table is WITHHELD, with the reading
        retained, because nothing available here can confirm it.

        Round 3 released a table an independent reader had positionally confirmed. Round 4
        removed that path: all three review seats broke the check (the subsequence skipped
        words; dropped, shifted and merged cells passed; a dropped row passed; swapped
        header years passed), and it could only ever fire on a box with Tesseract, which
        neither CI nor Rorqual is. The owner's ruling is "withhold until a second reader
        confirms"; the second reader is #1208, and ``withheld_table_text`` is what it
        releases from.

        Called at the point the page's shipped table is FINAL -- after routing, the
        settling, the crop re-judge and escalation -- because each of rounds 1 and 2 put
        this rule upstream of one of those and a reviewer then found the path around it
        (``denylist-safety-lanes-leak-every-round``). One gate on the bytes that are about
        to ship cannot be bypassed by a step that produces different bytes.

        Scope unchanged: an early-return page (not born-digital) whose layer is not
        admissible evidence. #1208 carries the born-digital pages.

        "Contains a table" is read from the SHIPPED TEXT, never from the layer -- a
        layer-derived predicate is what Argon P1b walked through. EVERY table form the
        scanned-table gate itself recognises counts: markdown pipe tables via
        ``find_table_blocks`` and HTML via ``html_table_for_check``. Round 3 checked only
        the first, so a model that emitted its table as ``<table>`` walked through this
        gate (Argon P0, round 4) -- and on Rorqual the engines do emit HTML.

        Returns True when it withheld.
        """
        if ps.is_born_digital or layer_is_admissible_evidence(ps):
            return False
        from socr.tables.reconcile import find_table_blocks
        from socr.tables.source_evidence import html_table_for_check

        bo = ps.best_output
        text = (bo.text or "") if bo is not None else ""
        _as_markdown, _html_unparsed = html_table_for_check(text)
        _winner_has_table = bool(text.strip()) and bool(
            find_table_blocks(_as_markdown) or _html_unparsed
        )
        # A floor UPSTREAM of this gate (the ladder's own, at the routing site) already
        # replaced the body with the marker. Argon P0, round 5: this gate read only
        # ``ps.best_output``, so when the ladder floored the page and the winner it left
        # behind carried no table -- rung 1's table rejected and unpromotable, rung 2
        # prose only -- the gate returned here and rung 1's reading was LOST. A withhold
        # that keeps nothing is a deletion whichever floor performed it, so the trigger
        # is "a table on this page is being withheld", by this gate OR by that one.
        _already_floored = bool(ps.scanned_table_evidence_failed)
        _withholding = _winner_has_table or _already_floored
        # And the third case, which Argon's round-5 "variant B" produced at ``process()``
        # after its first two repros did not: rung 1 emits a SHORT table the witness
        # corroborates but the page judge refuses for word count, and rung 2 emits enough
        # prose to win. No source-evidence rejection, so no floor; the winner carries no
        # table; and the table a model read on this page was neither shipped nor retained,
        # so #1208 could never release it. No floor withheld it -- winner selection
        # dropped it -- but the ruling forbids LOSING a model reading however it is lost.
        _others = [att for att in ps.attempts if att is not bo]
        _other_has_table = any(
            _table_blocks_for_retention(getattr(att, "text", "") or "") for att in _others
        )
        if not _withholding and not _other_has_table:
            return False

        # ALWAYS retained, before anything demotes the winner. Round 2 captured this
        # inside one branch of the old condition, so Argon's ragged-row case withheld
        # with ``withheld_table_text`` unset.
        #
        # EVERY attempt, not only the winner: the ruling forbids losing a model reading,
        # and the reading that is lost is precisely the one the ladder refused. The
        # winner's text is retained whole, as before; a block from any other attempt is
        # appended only when no retained block already has its identity, so a ladder
        # whose rungs agree does not store the same table twice.
        # The retention's FIRST segment is always a COMPLETE candidate page body, and
        # each later segment is one table block under a provenance line naming its rung.
        # #1208 reads this, and a reading it cannot attribute is a reading it cannot
        # compare: splitting on the provenance marker gives it the winner's body and then
        # one rejected block at a time. The seed is the winner's text when the winner
        # carried a table; when an upstream floor already replaced the body with the
        # marker, it is the first table-bearing attempt's whole text, so the prose around
        # that rung's table is retained with it rather than sliced away.
        _retained = text if _winner_has_table else ""
        if not _retained:
            for _att in _others:
                if _table_blocks_for_retention(getattr(_att, "text", "") or ""):
                    _retained = getattr(_att, "text", "") or ""
                    _others = [a for a in _others if a is not _att]
                    break
        _seen = {ident for ident, _src in _table_blocks_for_retention(_retained)}
        for _att in _others:
            _rung = ps.attempts.index(_att) + 1
            for _ident, _src in _table_blocks_for_retention(getattr(_att, "text", "") or ""):
                if _ident in _seen:
                    continue
                _seen.add(_ident)
                _retained += (
                    f"\n\n<!-- #1203 withheld: also read on attempt {_rung} by "
                    f"{getattr(_att, 'engine', '') or 'unknown'}, which is not the page's "
                    f"winner -->\n{_src}\n"
                )
        if _retained.strip():
            ps.withheld_table_text = _retained

        if not _withholding:
            # Retain-only. Nothing withheld this page's table: the ladder simply chose a
            # prose winner, and that choice is main's. The page keeps the body, the
            # status and the judge record it already had -- the clears below describe a
            # withhold and would be false here -- and the lost reading is now on disk for
            # #1208. Deliberately NOT a floor: flooring a page whose accepted reading is
            # prose would be new content loss, outside this ruling.
            return False

        # The page is NOT shipping a table, so #1048's record of one must go with it
        # (Argon P2). The settling also writes its claim onto the winner's judge fields
        # and from there into ``attempts_summary``, so those are corrected too: a page
        # whose body is a marker must not carry "table shipped marked unverified".
        ps.table_ladder_disposition = None
        ps.unchecked_table_kind = ""
        ps.unchecked_table_values = ""
        ps.unchecked_table_value_list = []
        # The sidecar must not say the table shipped. The settling writes
        # "ladder exhausted; table shipped marked unverified (#1048)" onto the winner's
        # judge fields, and from there into ``attempts_summary``; on a page whose body is
        # a marker that sentence, ``judge_accepted`` and ``judge_outcome`` are all false
        # statements about what shipped, so a reader of the sidecar sees two readings.
        #
        # Round 3 added this; round 4 removed it after measuring the substring in the
        # BODY only and concluding it could not occur. It was in the sidecar all along.
        # Measured at ``process()`` on head 92b2c420: ``judge_accepted`` is True on the
        # no-witness, witness-agrees, witness-contradicts and witness-exec-error arms,
        # and the sentence itself is on the first and third -- so neither clear is
        # vacuous. The strip runs over every attempt because the claim is a PAGE-level
        # statement, false wherever it is written, not a rung's own verdict.
        if bo is not None:
            bo.judge_accepted = False
            bo.judge_outcome = ""
        for _att in ([bo] if bo is not None else []) + list(ps.attempts):
            _reason = getattr(_att, "judge_reason", "") or ""
            if _reason:
                _att.judge_reason = _SETTLED_TABLE_CLAIM_RE.sub("", _reason).strip("; ")

        if not _winner_has_table:
            # An upstream floor already demoted this page and recorded its own cause.
            # That floor fires on ordinary non-suspect scanned pages too, so its cause is
            # main's to decide; this gate has only retained what it was about to lose.
            return True

        # The cause, from the attempts' own records rather than from a failure mode
        # (#1048's settling rewrites those; see round 2). A dispute wins over a missing
        # witness; a verifier that RAISED counts as "nothing read it", because nothing
        # did.
        _records = [
            (
                getattr(att, "judge_reason", "") or "",
                getattr(att, "table_disputed", "") or "",
                getattr(att, "failure_mode", None),
            )
            for att in ps.attempts
        ]
        _no_witness = self._floor_cause_is_no_witness(_records)
        # Argon P1, round 5: the floor had two causes and picked HALLUCINATION for
        # everything that was not no-witness -- so a table a witness had READ and
        # CORROBORATED was recorded as a fabrication. Nothing contradicted it; it is
        # withheld because nothing compared its cells. That is its own cause.
        _unconfirmed = not _no_witness and not self._floor_cause_is_contradiction(_records)
        self._apply_scanned_table_floor(
            ps,
            state.handle.path,
            page_num,
            figures_dir,
            no_witness=_no_witness,
            withheld_unconfirmed=_unconfirmed,
            witness_unverifiable=self._floor_cause_is_witness_unverifiable(_records),
        )
        return True

    _fabricated_url_note = staticmethod(_notes._fabricated_url_note)

    _no_witness_backend_pages = staticmethod(_notes._no_witness_backend_pages)

    _no_witness_states = staticmethod(_notes._no_witness_states)

    _no_witness_clauses = staticmethod(_notes._no_witness_clauses)

    _no_witness_backend_note = staticmethod(_notes._no_witness_backend_note)

    _label_unverified_pages = staticmethod(_notes._label_unverified_pages)

    _label_unverified_note = staticmethod(_notes._label_unverified_note)

    _ditto_unresolved_pages = staticmethod(_notes._ditto_unresolved_pages)

    _ditto_unresolved_columns = staticmethod(_notes._ditto_unresolved_columns)

    _ditto_unresolved_note = staticmethod(_notes._ditto_unresolved_note)

    _scanned_prose_recovered_pages = staticmethod(_notes._scanned_prose_recovered_pages)

    _floor_line_order_pages = staticmethod(_notes._floor_line_order_pages)

    _scanned_prose_recovered_note = staticmethod(_notes._scanned_prose_recovered_note)

    _scanned_prose_recovered_by_kind = staticmethod(_notes._scanned_prose_recovered_by_kind)

    _chart_detection_failed_note = staticmethod(_notes._chart_detection_failed_note)

    _visual_values_split = staticmethod(_notes._visual_values_split)

    _visual_values_not_transcribed_note = staticmethod(_notes._visual_values_not_transcribed_note)

    _unshipped_figure_note = staticmethod(_notes._unshipped_figure_note)

    _presence_pages = staticmethod(_notes._presence_pages)

    _scanned_figure_split = staticmethod(_notes._scanned_figure_split)

    _scanned_figure_note = staticmethod(_notes._scanned_figure_note)

    _unverified_wording_split = staticmethod(_notes._unverified_wording_split)

    _table_judge_ladder_note = staticmethod(_notes._table_judge_ladder_note)

    # ------------------------------------------------------------------
    # GH-96: table escalation lane
    # ------------------------------------------------------------------

    _route_page_table_escalation_signal = staticmethod(
        _fragments._route_page_table_escalation_signal
    )

    @staticmethod
    def _table_layer_is_evidence(ps) -> bool:
        """#1205: whether the table chain may read this page's text layer AT ALL.

        Takes the UNION, ``layer_is_admissible_evidence`` -- scan-failed included.
        This is #1156 Part A's own split, and round 2 of this ticket got it wrong
        in one direction (Argon P1, owner ruling 2026-10-18): an EVIDENCE decision
        takes the union, because refusing evidence is never destructive and
        "unknown" is not a reason to trust the words either; only WITHHOLDING the
        layer's own text takes the positive finding. The first version keyed every
        reader here on the positive finding, which left a page whose DETECTION SCAN
        FAILED grading a correct reading down and promoting a candidate that
        matched the layer -- an unknown layer deciding a number.

        The sites that read it are listed in
        ``docs/log/2026-10-18_1205-table-chain-readers.md``, so a new reader has one
        place to look, and each is pinned by BEHAVIOUR in
        ``tests/test_1205_table_chain_evidence_readers.py``. Per-site gating is the
        design: a text-free page HANDLE was built and dropped, because the table phase
        opens the page in four separate places and the witness path takes a path
        rather than a page, so the handle was three wraps rather than one entry point
        -- and with these guards in place, deleting any of the three changed no
        outcome. The cost of per-site gating is that a new reader is a new hole, which
        the log also records.
        """
        return layer_is_admissible_evidence(ps)

    _mark_escalation_not_received = staticmethod(_fragments._mark_escalation_not_received)

    def _escalate_table_page(
        self,
        state: DocumentState,
        page_num: int,
        ps,
        bo: PageOutput,
        profile,
        run_provider,
        pdf_path,
        *,
        needs_escalation: bool | None = None,
        abandoned: list[_AbandonedEscalation] | None = None,
    ) -> tuple[bool, PageOutput]:
        """Re-read one table page with *profile*; keep it only if it measures better.

        Returns whether THIS page was withheld because the provider is wedged
        (GH-851: an earlier abandoned call is still outstanding), plus the output
        the caller must use downstream. A single timeout no longer latches the
        lane: the abandoned call is recorded in *abandoned* (document-scoped,
        owned by the caller) and the lane is withheld only while that call is
        observably unfinished -- a slow call completes and reopens it, a wedge
        does not.

        Every rejection path returns the incumbent untouched. Acceptance promotes
        the candidate object itself so text, provenance, cost, and audit metadata
        remain one atomic engine result and the incumbent attempt remains historical
        evidence rather than being mutated in place.
        """
        import concurrent.futures

        from socr.core.audit_log import AuditEvent
        from socr.pipeline.agentic import _provider_call_never_ran
        from socr.tables.escalation_decision import decide_escalation

        def _record_attempt_cost() -> None:
            # GH-160 round 2: `run_provider` was actually invoked on every path
            # below this point -- timeout, wrong-engine, empty/non-success, and
            # accepted/rejected alike -- so all of them are billable. Recording
            # only on the last (accepted/rejected) path under-reported spend on
            # the earlier three, which also fed a wrong number into the
            # remaining-budget gate above on a document's NEXT escalation call.
            state.record_engine_run(
                EngineResult(
                    document_path=pdf_path,
                    engine=profile.engine.value,
                    status=DocumentStatus.SUCCESS,
                    pages=[],
                    pages_processed=1,
                    cost=profile.cost_per_page_usd,
                ),
                page_nums=[page_num],
            )

        try:
            from socr.core.pdf import open_pdf

            with open_pdf(pdf_path) as doc:
                page = doc[page_num - 1]
                if needs_escalation is None:
                    needs_escalation = self._table_page_needs_escalation(
                        state, page_num, page, ps, bo
                    )
                if not needs_escalation:
                    return False, bo

                # #1394 / cost audit: never double-call a paid engine on a page
                # where ``route_page`` already ran a real paid call (measured
                # 0/61 yield after Gemini won). Keep the incumbent, record
                # ``table_escalation_refused`` (in ``TABLE_DISTRUST_KINDS``) and
                # mark escalation not received so the suspect table stays
                # untrusted in ``tables_trust.json`` rather than silently
                # going trusted. Skipped $0 paid stubs (judge breaker open,
                # paid escalation blocked, quota non-run) do NOT count as a
                # paid call that ran, so the table lane still fires for them.
                if is_paid_profile(profile) and self._page_had_real_paid_attempt(ps):
                    logger.info(
                        "p%d: skipping redundant paid table escalation (%s); "
                        "page already had a paid reading",
                        page_num,
                        profile.engine.value,
                    )
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_escalation_refused",
                            engine=profile.engine.value,
                            detail=(
                                "paid reading already taken on this page; "
                                "skipping redundant paid table escalation"
                            ),
                        )
                    )
                    self._mark_escalation_not_received(ps)
                    return False, bo

                # GH-851: evidence of a wedge, not of one slow page. An earlier
                # call this document abandoned at the outer deadline is either
                # still running (a wedge: launching a second call on top of an
                # unresponsive provider only stacks another stuck worker) or it
                # has finished (merely slow: the lane is open again). No count
                # and no duration constant -- ``Future.done()`` is observed
                # directly. The page that loses its escalation here says so on
                # the record; it is never silent.
                if abandoned:
                    outstanding = [a for a in abandoned if not a.future.done()]
                    abandoned[:] = outstanding
                    if outstanding:
                        first = outstanding[0]
                        state.events.append(
                            AuditEvent(
                                page_num=page_num,
                                kind="table_escalation_withheld",
                                engine=profile.engine.value,
                                detail=(
                                    f"escalation withheld: the call abandoned on p{first.page_num} "
                                    f"{time.monotonic() - first.started:.0f}s ago is still "
                                    "outstanding (provider presumed wedged); this page keeps its "
                                    "incumbent table"
                                ),
                            )
                        )
                        self._mark_escalation_not_received(ps)
                        return True, bo

                # GH-160: the profile itself was already priced under
                # --max-cost-per-page by ``_resolve_table_escalation_provider``,
                # but a per-page cap says nothing about what the DOCUMENT has
                # left under --cost-budget. Same fail-closed rule the generic
                # OCR branch and the equation lane apply (see
                # ``_equation_lane_remaining_budget``): an unmetered earlier
                # call makes the remaining budget unknowable, so it is treated
                # as zero rather than as unlimited.
                if self.config.cost_budget > 0:
                    total_cost = state.total_cost
                    remaining = (
                        0.0
                        if total_cost is None
                        else max(self.config.cost_budget - total_cost, 0.0)
                    )
                    if remaining < profile.cost_per_page_usd:
                        state.events.append(
                            AuditEvent(
                                page_num=page_num,
                                kind="table_escalation_refused",
                                engine=profile.engine.value,
                                detail=(
                                    f"remaining budget ${remaining:.4f} < escalation rung "
                                    f"price ${profile.cost_per_page_usd:.4f}"
                                ),
                            )
                        )
                        return False, bo
                # #1205 round 1 (r-uben M4/M5): the backstop moved ABOVE the
                # call. ``decide_escalation`` grades the candidate against this page's
                # own text layer, so on a suspect page there is nothing that could keep
                # a candidate -- and refusing AFTER ``submit_daemon`` billed a provider
                # for a reading already decided against is pure waste. Production
                # reaches this only through the guarded ``_table_page_needs_escalation``
                # (so ``needs_escalation`` is already False), which is why it is a
                # backstop; a caller that forces ``needs_escalation=True`` lands here.
                if not self._table_layer_is_evidence(ps):
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_escalation_refused",
                            engine=profile.engine.value,
                            detail=(
                                "this page's text layer is an earlier OCR run (or a "
                                "failed detection scan): it is neither ground truth nor "
                                "a value oracle, so no candidate could be judged; the "
                                "escalation is not attempted and the incumbent ships"
                            ),
                            data={"gate": "none", "delta": None},
                        )
                    )
                    self._mark_escalation_not_received(ps)
                    return False, bo
                incumbent_text = bo.text or ""

                # A cloud CLI has no timeout of its own and was observed wedged for
                # 97 minutes. Escalation runs inline in the page-major loop, so an
                # unbounded call stalls the entire document. The worker is released
                # rather than joined: the subprocess may outlive us, but the loop
                # must not.
                deadline = float(getattr(self.config, "escalation_timeout_sec", 120.0))
                started = time.monotonic()
                # GH-974: a daemon thread, so an abandoned call cannot hold the
                # interpreter open at exit. The Future is what #851 inspects.
                future = submit_daemon(run_provider, profile, page_num)
                try:
                    out = future.result(timeout=deadline)
                except concurrent.futures.TimeoutError:
                    # GH-851: ONE slow call is not evidence of a wedge. Remember
                    # the abandoned future; the next qualifying page decides
                    # from whether it has finished (see above).
                    if abandoned is not None:
                        abandoned.append(_AbandonedEscalation(future, page_num, started))
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_escalation_timeout",
                            engine=profile.engine.value,
                            detail=(
                                f"escalation exceeded {deadline:.0f}s; call abandoned, this "
                                "page keeps its incumbent table. The lane stays open for later "
                                "pages unless this call is still outstanding when one needs it"
                            ),
                        )
                    )
                    _record_attempt_cost()
                    self._mark_escalation_not_received(ps)
                    return False, bo
                except Exception:
                    # GH-160 round 3: `run_provider` raised something OTHER than
                    # a timeout (e.g. an API error surfaced by `.result()`). The
                    # call was still launched -- and may have partially billed
                    # before failing -- so it is billable the same way a timeout
                    # is; only the OUTER function-level handler is left to log
                    # and keep the incumbent, so record the attempt here before
                    # re-raising into it.
                    _record_attempt_cost()
                    raise

                # `_run_engine_on_pages` converts a failed engine call into a
                # native-text PageOutput. Assigning that would replace a structured
                # table with flattened native text - silent content loss - so the
                # candidate is only considered when the intended engine actually
                # answered.
                if out is None or out.engine != profile.engine.value:
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_escalation_refused",
                            engine=profile.engine.value,
                            detail=(
                                f"provider returned engine={getattr(out, 'engine', None)!r}; "
                                "not the escalation engine, candidate discarded"
                            ),
                        )
                    )
                    if out is None or (
                        not _provider_call_never_ran(out)
                        and not (
                            out.engine == "native"
                            and out.failure_mode == FailureMode.MODEL_UNAVAILABLE
                        )
                    ):
                        _record_attempt_cost()
                    return False, bo
                if out.status is not PageStatus.SUCCESS or not (out.text or "").strip():
                    state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind="table_escalation_refused",
                            engine=profile.engine.value,
                            detail=f"candidate status={out.status}, no usable text",
                        )
                    )
                    # A circuit-blocked or cap-blocked non-run (PageStatus.ERROR +
                    # MODEL_UNAVAILABLE + empty text) never sent an API call; do not
                    # record phantom page_cost_usd.
                    if not _provider_call_never_ran(out):
                        _record_attempt_cost()
                    return False, bo

                # #688: the escalation candidate crosses the same boundary
                # before ``decide_escalation`` measures it, so the comparison
                # and the promoted bytes are the canonical ones. #635 crosses
                # with it: a rung that re-emits the empty chart grid must not
                # be able to reintroduce it by winning the comparison.
                canonicalize_candidate(out)
                # #734 Stage B runs FIRST at every seam: it checks what the
                # MODEL wrote, before Stage 0 substitutes anything of socr's.
                self._reconcile_chart_table_grids(state, page_num, out)
                self._suppress_chart_table_skeletons(state, page_num, out)

                try:
                    decision = decide_escalation(page, incumbent_text, out.text)
                except Exception:
                    # GH-160 round 3: the provider ALREADY answered successfully
                    # by this point (the SUCCESS/non-empty checks above passed)
                    # -- a raise while comparing candidates must not make that
                    # completed, billable call disappear from the document's
                    # spend. The outer function-level handler still logs the
                    # failure and keeps the incumbent text; this only ensures
                    # the attempt is metered before that happens.
                    _record_attempt_cost()
                    raise

            # Cost is recorded by hand: `route_page` does this for ladder calls, and
            # a bare `run_provider` does not, so without it the document
            # under-reports what it spent. Recorded against the PAGE here, ABOVE
            # the accept/reject branch: a refused candidate is never appended to
            # ``ps.attempts``, so this is the only place its real spend is seen
            # (round 5). GH-160 round 2: the timeout/wrong-engine/empty-status
            # early returns above record their own attempt via
            # ``_record_attempt_cost`` since they exit before this line.
            _record_attempt_cost()

            if not decision.accepted:
                if not self.config.quiet:
                    console.print(
                        f"  [dim]Escalation p{page_num} rejected ({profile.engine.value}): "
                        f"{decision.reason}[/dim]"
                    )
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="table_escalation_rejected",
                        engine=profile.engine.value,
                        detail=decision.reason,
                        data={"gate": decision.gate, "delta": decision.delta},
                    )
                )
                return False, bo

            # #1346: this paid reading was taken after the image check disputed an earlier
            # reading of the page's table, when any attempt this page already holds was refuted
            # by it. ``route_page`` stamps the readings it runs; this reading is a fresh
            # output, so it is stamped here or it would ship the unmarked SUCCESS the owner
            # ruled out.
            if is_paid_profile(profile) and any(
                blocks_paid_escalation(getattr(a, "judge_reason", "") or "") for a in ps.attempts
            ):
                out.paid_after_witness_dispute = True
            out.escalated_from = bo.engine
            out.cost_usd = profile.cost_per_page_usd
            out.provider_id = profile.id
            # GH-370: record the backend/model that ACTUALLY ran, not the
            # registry's descriptive label. For QWEN the two diverge whenever
            # --qwen-backend is not ollama.
            out.provider_backend, out.provider_model = resolved_provenance(profile, self.config)
            ps.attempts.append(out)
            ps.best_output = out
            self._clear_fail_closed_flags(state, page_num, ps, profile)
            if not self.config.quiet:
                console.print(
                    f"  [green]Escalated p{page_num}[/green] via {profile.engine.value}: "
                    f"{decision.reason}"
                )
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="table_escalation_accepted",
                    engine=profile.engine.value,
                    detail=decision.reason,
                    data={"gate": decision.gate, "delta": decision.delta},
                )
            )
            return False, out

        except Exception as exc:  # a failed escalation must never lose a page
            logger.warning("table escalation failed on p%d (%s); keeping text", page_num, exc)
            return False, bo

    def _paid_reading_after_table_withhold(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
        *,
        ladder: list,
        judge,
        route_provider,
        provider_timeout,
        on_candidate,
        table_gate,
        doc_dir=None,
    ) -> PageOutput:
        """#1361: run the paid reader once on a page whose free reading's table was withheld.

        Runs right after the table ladder and returns the output the page loop must use from here
        on: the paid reading when it passes every check, else *bo* untouched.

        Covers only a page whose shipped reading is a ROUTED FREE reader's (its ``provider_id``
        names a free profile and it sits in ``ps.attempts``), the ladder (or the native
        contradiction check) ended ``TABLE_WITHHELD``, no paid attempt was made for the page and
        the paid reading would not be withheld again by ``_withhold_unconfirmed_table`` (a page
        whose layer may not serve as evidence). Native-text pages, the native-table lane, chart
        pages and pages a paid reader already read are out of scope by construction: they carry no
        free provider reading, or are not eligible. ``--strict-local`` and ``--max-cost-per-page``
        remove paid rungs from ``ladder``, so nothing is eligible there.

        The paid reading goes through the same ``route_page`` a routed paid rung does (single-rung
        ladder: budget skip, charge, timeout, canonical boundary and ``judge.assess``, which holds
        the source-evidence witness and the page judge), then through the table gate. It ships
        only if every table of it is ACCEPTED. A reading that fails any check leaves the page as
        it was: the events the trial produced are dropped, the ladder state is restored, and only
        this lane's own event is added. Its paid spend stays recorded (it was spent).
        """
        from socr.core.audit_log import AuditEvent
        from socr.judge.table_verdict import (
            TABLE_BINDING_ADJUDICATED_KIND,
            TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
            TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_EVENT_KINDS,
        )
        from socr.pipeline.agentic import _provider_call_never_ran
        from socr.tables.reconcile import find_table_blocks

        if ps.table_ladder_disposition is not FailureMode.TABLE_WITHHELD:
            return bo
        if self.config.strict_local or not self.config.table_judge_ladder:
            return bo
        free = profile_by_id(getattr(bo, "provider_id", "") or "")
        if (
            free is None
            or is_paid_profile(free)
            or not any(a is bo for a in ps.attempts)
            or bo.engine in ("native", "chart_asset")
        ):
            return bo
        if self._page_had_paid_attempt(ps):
            return bo
        if not (ps.is_born_digital or layer_is_admissible_evidence(ps)):
            return bo
        paid = next((p for p in ladder if is_paid_profile(p) and p.supports_per_page), None)
        if paid is None:
            return bo

        remaining = None
        if self.config.cost_budget > 0:
            total_cost = state.total_cost
            remaining = (
                0.0 if total_cost is None else max(self.config.cost_budget - total_cost, 0.0)
            )
        _assessment_pages = (
            self._last_assessment.pages if self._last_assessment is not None else None
        ) or []
        _pa = next((p for p in _assessment_pages if p.page_num == page_num), None)

        def _record(outcome: str, detail: str, **extra) -> None:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=PAID_AFTER_TABLE_WITHHOLD_KIND,
                    engine=paid.engine.value,
                    detail=detail,
                    data={"outcome": outcome, "provider_id": paid.id, **extra},
                )
            )

        # Restored by identity, not by index: a check can rebind ``state.events`` to a filtered
        # list (``rollback_native_cell_page_state``), which makes an index into it stale.
        events_before = list(state.events)
        n_events = len(events_before)
        # The whole page state, restored wholesale when the trial does not commit; only the
        # recorded facts of the call itself (spend, judge calls, attempts) stay, as in
        # ``_reset_page_for_retry``.
        snapshot = copy.deepcopy(ps)
        kept_fields = frozenset(
            {
                "page_cost_usd",
                "judge_calls",
                "judge_calls_unrestored",
                "judge_calls_prior_unavailable",
                "attempts",
            }
        )

        def _restore_ps() -> None:
            for f in dataclasses.fields(snapshot):
                if f.name not in kept_fields:
                    setattr(ps, f.name, getattr(snapshot, f.name))

        def _restore() -> None:
            state.events[:] = events_before
            _restore_ps()

        decision = route_page(
            page_num,
            [paid],
            route_provider,
            judge,
            remaining_budget=remaining,
            provider_timeout=provider_timeout,
            on_candidate=on_candidate,
            sparse_signals=sparse_signals_from_page_assessment(_pa),
            audit_min_words=self.config.audit_min_words,
        )
        att = decision.attempts[0]
        out = att.output
        if att.reason == "budget exceeded":
            _record(
                "budget_exhausted",
                f"paid reading not taken: {paid.engine.value} (${paid.cost_per_page_usd:g}/page) "
                "exceeds the remaining budget; the page keeps its withheld table",
            )
            return bo
        # Cost: the routed rung's own accounting (``decision.total_cost_usd`` is the charge
        # route_page computed: nothing for a call that never went out).
        state.record_engine_run(
            EngineResult(
                document_path=state.handle.path,
                engine=paid.engine.value,
                status=DocumentStatus.SUCCESS if att.accepted else DocumentStatus.AUDIT_FAILED,
                cost=decision.total_cost_usd,
                processing_time=0.0,
            ),
            page_nums=[page_num],
        )
        if (
            _provider_call_never_ran(out)
            or not (out.text or "").strip()
            or is_failed_candidate(out)
            # An empty paid answer on a page with a text layer is replaced by the native text
            # (engine ``native``): that is not a paid reading, and it is never shipped as one.
            or out.engine != paid.engine.value
        ):
            _restore()
            _record(
                "unavailable",
                f"paid reading not available from {paid.engine.value}: {att.reason or 'no text'}",
                reason=att.reason,
            )
            return bo
        if not att.accepted:
            _restore()
            _record(
                "rejected_by_page_checks",
                f"paid reading from {paid.engine.value} refused by the page checks "
                f"({att.reason}); the page keeps its withheld table",
                reason=att.reason,
            )
            return bo

        # The paid reading becomes the page's reading ONLY for the trial below; every path that
        # does not commit restores the page.
        out.cost_usd = att.cost_usd
        out.audit_passed = True
        out.provider_id = paid.id
        out.provider_backend, out.provider_model = resolved_provenance(paid, self.config)
        out.judge_reason = decision.attempts[0].reason or ""
        out.escalated_from = bo.engine
        out.paid_after_table_withhold = True
        if doc_dir is not None:
            self._sanitize_agentic_page_image_refs(state, page_num, out, doc_dir)
        self._reconcile_chart_table_grids(state, page_num, out)
        self._suppress_chart_table_skeletons(state, page_num, out)
        self._guard_agentic_page_table_repetition(state, page_num, out, False)
        ps.table_ladder_disposition = None
        ps.table_judge_retry_pending = False
        ps.table_judge_retry_rungs = []
        ps.binding_adjudication = {}
        ps.native_cell_binding = {}
        self._run_native_cell_binding_check(state, page_num, ps, out)
        table_gate(page_num, ps, out)
        trial = state.events[n_events:]
        ladder_kinds = [e.kind for e in trial if e.kind in TABLE_LADDER_EVENT_KINDS]
        n_blocks = len(find_table_blocks(out.text or ""))
        passed = (
            n_blocks > 0
            and ps.table_ladder_disposition is None
            and not ps.table_judge_retry_pending
            and ladder_kinds == [TABLE_LADDER_ACCEPTED_KIND] * n_blocks
        )
        if not passed:
            ending = ps.table_ladder_disposition
            _restore()
            _record(
                "rejected_by_table_checks",
                f"paid reading from {paid.engine.value} passed the page checks but not the "
                "table checks; the page keeps its withheld table",
                ladder_events=ladder_kinds,
                disposition=ending.value if ending is not None else "",
                tables=n_blocks,
            )
            return bo

        # Commit. The earlier reading's ladder records are replaced by the paid reading's own
        # (kept in this event), or the page would still read as withheld to every consumer of
        # those events (tables_trust, the document note, the resumed page).
        superseded_kinds = TABLE_LADDER_EVENT_KINDS | {
            TABLE_BINDING_ADJUDICATED_KIND,
            TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
            TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
        }

        def _superseded(e) -> bool:
            return e.page_num == page_num and (
                e.kind in superseded_kinds
                or e.kind.startswith(("native_cell_check_", "table_row_binding_"))
            )

        old = [e for e in state.events[:n_events] if _superseded(e)]
        state.events[:n_events] = [e for e in state.events[:n_events] if not _superseded(e)]
        ps.attempts.append(out)
        ps.best_output = out
        commit_len = len(state.events)
        _record(
            "accepted",
            f"paid reading from {paid.engine.value} passed the page checks and every table "
            "check; it replaces the earlier reading, whose table was withheld, and ships marked",
            superseded=[
                {"kind": e.kind, "table_id": (e.data or {}).get("table_id", "")} for e in old
            ],
            earlier_engine=bo.engine,
        )
        # What a LATER gate (row binding, #1203) needs to put the page back if it withholds the
        # paid table after all: the rescue then did not happen and must not read as one.
        self._paid_lane_undo[(id(state), page_num)] = {
            "state": state,
            "free": bo,
            "paid": out,
            "events_before": events_before,
            "trial": list(trial),
            "commit_len": commit_len,
            "accepted_event": state.events[-1],
            "snapshot": snapshot,
            "kept_fields": kept_fields,
        }
        return out

    _paid_lane_called = staticmethod(_paid_lane_called)

    _clear_fail_closed_flags = staticmethod(_fragments._clear_fail_closed_flags)

    # ------------------------------------------------------------------
    # GH-97: degenerate table-row repetition guard (agentic pre-flush seam)
    # ------------------------------------------------------------------

    _guard_agentic_page_table_repetition = staticmethod(
        _fragments._guard_agentic_page_table_repetition
    )

    _repetition_truncated_note = staticmethod(_notes._repetition_truncated_note)

    # ------------------------------------------------------------------
    # GH-353 TICKET-B1: the table judge ladder gate.
    #
    # Content terminals are produced post-repetition-guard in the agentic
    # loop (B0 witnesses -> A4 ladder -> A1 events -> PageState disposition).
    # Assemble is a completeness backfill for missing events, not a second
    # judge. Native lane included; ``engine == "chart_asset"`` still skips
    # inside the helper (B1); assemble catches residual markdown tables.
    # ------------------------------------------------------------------

    #: The rung kinds the gate builds, in ladder order. Named here so the
    #: "which rung recovered" question has one list to widen to.
    TABLE_JUDGE_RUNG_KINDS: tuple[str, ...] = (RUNG_KIND_OLLAMA, RUNG_KIND_GEMINI)

    #: Every kind that owns a probe of its own -- the two READER rungs plus the
    #: blind-cell ADJUDICATOR. Cold review round 1, finding 2: the adjudicator
    #: is latchable, so it must also be ASKABLE. Filtering the persisted kinds
    #: through the reader-only tuple erased ``"adjudicator"`` from the record
    #: and then widened the question to "is any reader up", which is the wrong
    #: provider in both directions -- a live reader reopened a document whose
    #: adjudicator was still down (re-paying the same failure every resume),
    #: and a recovered adjudicator never reopened one whose readers were down.
    #: This tuple is what the record is filtered through; the READER tuple
    #: above stays reader-only, because "can anyone READ this table" is a
    #: different question and the adjudicator never answers it.
    TABLE_JUDGE_PROBEABLE_KINDS: tuple[str, ...] = (
        RUNG_KIND_OLLAMA,
        RUNG_KIND_GEMINI,
        RUNG_KIND_CELL_ADJUDICATOR,
    )

    def _probe_table_judge_rung_kind(self, kind: str) -> bool:
        """The uncached, per-kind probe. Best effort: an unexpected exception
        means that rung is not attemptable, never a broken run."""
        try:
            if kind == RUNG_KIND_GEMINI:
                return bool(table_judge_gemini_rung_reachable(self.config.table_judge_rung2_binary))
            if kind == RUNG_KIND_OLLAMA:
                return bool(
                    table_judge_ollama_rung_reachable(
                        self.config.table_judge_rung1_model,
                        self.config.table_judge_rung1_host,
                    )
                )
            if kind == RUNG_KIND_CELL_ADJUDICATOR:
                return bool(
                    table_judge_adjudicator_reachable(
                        self.config.table_judge_adjudicator_model,
                        self.config.table_judge_adjudicator_host,
                    )
                )
        except Exception as exc:
            logger.debug("table-judge rung %r availability probe failed: %s", kind, exc)
            return False
        # An unrecognised kind (an injected test rung, or a synthesized
        # "unknown" from the whole-ladder guard) has no probe of its own, so it
        # cannot be shown reachable and never reopens a document on its own.
        # Nor does it veto the kinds that can be probed: the caller drops
        # unprobeable kinds before asking, and widens to every configured kind
        # when nothing probeable is left (GH-554).
        logger.debug("table-judge rung kind %r has no reachability probe", kind)
        return False

    @staticmethod
    def _gemini_skip_output(
        page_num: int, engine_name: str, mode: FailureMode, error: str, *, skip_reason: str = ""
    ) -> PageOutput:
        return PageOutput(
            page_num=page_num,
            text="",
            status=PageStatus.ERROR,
            engine=engine_name,
            failure_mode=mode,
            error=error,
            skip_reason=skip_reason,
            audit_passed=False,
        )

    # ------------------------------------------------------------------
    # GH-359 ruling 5: mechanical binding evidence at the gate.
    #
    # ``tables/binding.py bind()`` is a pure, local, cloud-free geometric
    # check that catches the GH-273 shape judges miss: a value multiset
    # that is completely correct but bound to the wrong row/column.
    #
    # CONTRADICTION-ONLY. ``fully_checked``, ``no_known_contradiction``,
    # ``structural_agreement``, ``native_unbound`` and ``model_unbound``
    # are NOT gates (GH-330: the binder fully-checks 0/15 real pages;
    # wiring any of those as SUCCESS re-blocks the wave). Only
    # ``contradicted_cells`` / ``row_label_contradictions`` fire. Absence
    # of coverage stays NEUTRAL.
    #
    # On fire: withhold acceptance (TABLE_UNVERIFIED). Never REJECTED on
    # mechanical evidence alone -- the native text layer can be the
    # culprit (GH-334). A judge REJECTED is left untouched. The check is
    # not a fake judge rung and does not inject findings into the prompt
    # (ruling 4: crop + markdown, nothing else).
    # ------------------------------------------------------------------

    def _binding_evidence_for_witness(self, state: DocumentState, page_num: int, witness):
        """Run the mechanical binding check for one LOCATED witness.

        P1 refactor. Returns ``(BindingResult | None, BindingEvidence)``.

        The old helper was contradiction-only: it returned a ``BindingResult``
        iff a GH-273-class contradiction fired and ``None`` otherwise, which
        gave the caller no way to distinguish "structurally proven correct"
        from "nothing was checkable". The ruled guard chain needs exactly that
        distinction -- a PASS overrules a reader, an ABSTAIN falls through to
        the blind-cell adjudicator -- so the classification is now typed and
        the contradiction question is a caller-side predicate.

        The E1 clamp is UNCHANGED by this: its caller still asks only
        "is this CONTRADICT?", which is the same set of results the old helper
        returned truthily. Never raises: a page-open/geometry failure is
        logged and treated as an absence of evidence (ABSTAIN).
        """
        from socr.tables.binding import BindingEvidence, classify_binding_evidence

        if witness.box is None:
            return None, BindingEvidence.ABSTAIN

        from socr.core.pdf import open_pdf
        from socr.tables.binding import bind

        from socr.core.born_digital import flatten_page_spans

        # #1156 round 3 (Argon 2.1): this binds a model table against the PAGE's own
        # words. On a suspect page those words are an earlier OCR run, so a PASS here is
        # the layer vouching for a reading -- and ``_resolve_table_guard_chain`` lets that
        # PASS overrule a VISUAL rejection and mint an acceptance credential. Abstaining
        # gives ``bind()`` the no-words behaviour it already has for a page with no text
        # layer; the visual readers' verdict then stands on its own.
        if not layer_is_admissible_evidence(state.pages.get(page_num)):
            # ``(None, ABSTAIN)``, the shape every other exit here returns. Round 3
            # returned a bare ``None`` and BOTH callers unpack a pair, so the TypeError
            # landed in the gate's catch-all and every judged table on a flagged page
            # became ``TABLE_UNVERIFIED / witness_preparation_error`` with no rung run at
            # all -- an abstention that silently failed the whole ladder instead of
            # falling through to the blind-cell adjudicator (round 4, all three seats).
            return None, BindingEvidence.ABSTAIN
        try:
            with open_pdf(state.handle.path) as doc:
                page = doc[page_num - 1]
                words = page.get_text("words")
                # GH-624b: font evidence for the wrapped-label-vs-heading
                # merge. Best-effort -- a page whose text dict cannot be
                # read yields [], so bind() falls back to its no-spans
                # (today's) behaviour rather than aborting the check.
                spans = flatten_page_spans(page)
        except Exception as exc:
            logger.warning(
                "mechanical binding check: could not read native words on p%d (%s: %s)",
                page_num,
                type(exc).__name__,
                exc,
            )
            return None, BindingEvidence.ABSTAIN
        if not words:
            return None, BindingEvidence.ABSTAIN

        try:
            binding_result = bind(words, witness.markdown, region=witness.box.bbox, spans=spans)
        except Exception as exc:
            logger.warning(
                "mechanical binding check errored on p%d table %s (%s: %s); ignored",
                page_num,
                witness.table_id,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            return None, BindingEvidence.ABSTAIN

        return binding_result, classify_binding_evidence(binding_result)

    _boundary_word_key = staticmethod(_fragments._boundary_word_key)

    def _record_unresolved_binding_boundary(
        self, state: DocumentState, page_num: int, witness, binding
    ) -> None:
        """Make a possibly-dropped boundary word durable, not just in-memory.

        GH-609 round 2 (Astra P1). ``BindingResult.unresolved_boundary_words``
        already forces ``fully_checked`` False so a possibly-dropped numeric
        cell cannot be classified PASS -- but that field lived only on the
        in-process ``BindingResult`` with no consumer, so the drop was still
        invisible to anything reading the run's audit trail or the page
        sidecar metadata. This appends one ``AuditEvent`` per witness with an
        unresolved boundary word, carrying its text and bbox, so a downstream
        reader (or a human) can see exactly what geometry could not rule out
        as table content. Fires independent of the evidence verdict: a table
        that also CONTRADICTs elsewhere still had this specific coverage gap.

        Round 3 (Astra P1 again): the event's kind is in
        ``TABLE_DISTRUST_KINDS`` (``tables_trust.py``), so it also reaches
        ``tables_trust.json``, the document metadata note and the CLI trust
        summary -- and it is in ``tables_trust.NON_RESOLVABLE_DISTRUST_KINDS``
        so a later ``table_ladder_accepted``/``table_escalation_accepted`` on
        the SAME table does not clear it; the excluded word is not put back
        by a guard accepting the table's content. It is also added
        explicitly to ``resume_restore_kinds`` (round 3, P2) so a resumed run
        does not silently drop it.

        Round 4 (Astra P2): that non-resolvable design had no way BACK to
        resolved -- a generic later ACCEPTED proves nothing about this
        specific word (GH-609's whole point is that content verdict and
        geometry coverage are different facts), and an empty current
        boundary list proves nothing either (the witness could simply be
        gone this pass). The only honest evidence is the SAME word, by text
        and bbox, demonstrably present among THIS pass's own native words and
        no longer classified unresolved -- either it is now bound (kept), or
        it is now confidently external. When that holds for a word this
        table previously reported unresolved, emit a companion
        ``TABLE_BINDING_BOUNDARY_RESOLVED_KIND`` event naming exactly that
        word; ``build_tables_trust`` clears the standing distrust only when
        every word ever reported unresolved for this table has a matching
        resolution (``tables_trust.NON_RESOLVABLE_DISTRUST_KINDS`` word-keyed
        clearance), never on kind/table_id alone. The original unresolved
        event is never mutated or removed -- history stays in the audit log;
        only the REDUCED current-trust view changes.

        Round 5 (Astra P1 again): "no longer classified unresolved" was
        satisfied by ``binding.unresolved_boundary_words`` simply being
        EMPTY -- which a markdown parse failure / no-numeric-lanes absence
        of evidence also produces, unconditionally, for every word ever
        computed. That let a totally unevaluated ``bind()`` attempt
        masquerade as "now bound or confidently excluded" for a word it
        never looked at past the region partition. The fix requires a
        POSITIVE per-word disposition from an attempt that actually reached
        row/column binding: the word is in ``binding.region_scoped_words``
        (the region-admitted words a SUCCESSFUL ``parse_grid`` fed into
        binding -- empty on parse failure, unlike ``boundary_words``/
        ``unresolved_boundary_words``, which the partition step populates
        regardless of parse outcome), or it is in ``binding.boundary_words``
        while absent from ``binding.unresolved_boundary_words`` (confidently
        external, a geometric classification that does not depend on parse
        success). Neither an absent binding nor an empty unresolved list
        alone is that disposition.
        """
        from socr.core.audit_log import AuditEvent
        from socr.judge.table_verdict import (
            TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
            TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
        )
        from socr.tables.binding import BindingResult

        if not isinstance(binding, BindingResult):
            return

        table_id = witness.table_id
        bound_keys = {
            key
            for w in binding.region_scoped_words
            if (key := self._boundary_word_key(w)) is not None
        }
        external_keys = {
            key
            for w in binding.boundary_words
            if w not in binding.unresolved_boundary_words
            and (key := self._boundary_word_key(w)) is not None
        }
        # A word this attempt POSITIVELY disposed of, either by actually
        # binding it (only possible past a successful parse) or by
        # confidently classifying it as external prose. Deliberately NOT
        # "absent from unresolved_keys" -- that is also true of every word
        # on a parse-failure result, which disposed of nothing.
        current_resolvable_keys = bound_keys | external_keys

        # Best-effort: read this pass's OWN native words independently, so a
        # resolution can be proven from THIS witness's actual geometry rather
        # than merely inferred from the boundary lists' absence. A read
        # failure here must never block the (unconditional) unresolved
        # emission below -- it only means no resolution can be PROVEN yet.
        native_words: list = []
        try:
            from socr.core.pdf import open_pdf

            # #1156 round 3: same rule. A resolution "proven" from this page's own words
            # is proven from the earlier OCR layer; abstaining leaves the unresolved
            # emission below exactly as a read failure does.
            if not layer_is_admissible_evidence(state.pages.get(page_num)):
                raise _PriorOcrLayerNotEvidenceError
            with open_pdf(state.handle.path) as doc:
                native_words = doc[page_num - 1].get_text("words")
        except Exception as exc:
            logger.debug(
                "boundary resolution check: could not re-read native words on p%d (%s: %s)",
                page_num,
                type(exc).__name__,
                exc,
            )

        if native_words and current_resolvable_keys:
            present_now = {
                key for w in native_words if (key := self._boundary_word_key(w)) is not None
            }
            prior_unresolved: set = set()
            for ev in state.events:
                if (
                    getattr(ev, "kind", "") != TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND
                    or getattr(ev, "page_num", None) != page_num
                ):
                    continue
                ev_data = getattr(ev, "data", None) or {}
                if str(ev_data.get("table_id", "")) != str(table_id):
                    continue
                for w in ev_data.get("words") or []:
                    key = self._boundary_word_key(w)
                    if key is not None:
                        prior_unresolved.add(key)

            newly_resolved = prior_unresolved & present_now & current_resolvable_keys
            if newly_resolved:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
                        detail=(
                            f"table {table_id}: {len(newly_resolved)} previously unresolved "
                            "boundary word(s) now bound or confidently excluded"
                        ),
                        data={
                            "table_id": table_id,
                            "words": [
                                {"text": text, "bbox": list(bbox)}
                                for text, bbox in sorted(newly_resolved)
                            ],
                        },
                    )
                )

        if not binding.unresolved_boundary_words:
            return

        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
                detail=(
                    f"table {table_id}: "
                    f"{len(binding.unresolved_boundary_words)} boundary word(s) rejected by "
                    "region membership but not confidently external"
                ),
                data={
                    "table_id": table_id,
                    "words": [
                        {
                            "text": str(w[4]) if len(w) > 4 else "",
                            "bbox": [w[0], w[1], w[2], w[3]],
                        }
                        for w in binding.unresolved_boundary_words
                    ],
                },
            )
        )

    def _run_native_cell_binding_check(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
    ) -> None:
        """Default-on per-cell native binding check (``tables.native_cell_check``).

        Runs on born-digital pages whose model output contains markdown tables,
        regardless of ``table_judge_ladder``. Always records ``native_cell_binding``
        and ``native_cell_check_*`` audit events. Page demotion (WARNING /
        ``TABLE_UNVERIFIED`` / visible mark) applies only when
        ``config.native_cell_gating`` is True (``--native-cell-gating``).

        Legitimate no-ops (other checks own these pages): no model output,
        ``native_only``, native-engine winner, chart/failed candidates, scanned /
        non-born-digital pages, or pages with no markdown table blocks.
        """
        if bo is None or not bo.text or bo.engine == "chart_asset" or is_failed_candidate(bo):
            return
        if self.config.native_only:
            return
        if (bo.engine or "") == "native":
            return
        if not getattr(ps, "is_born_digital", False):
            return
        if not layer_is_admissible_evidence(ps):
            return
        from socr.core.audit_log import AuditEvent
        from socr.tables.native_cell_check import (
            NativeCellOutcome,
            binding_summary_payload,
            check_table_cell_binding,
            skipped_check_result,
        )
        from socr.tables.reconcile import find_table_blocks
        from socr.tables.witness import prepare_table_witnesses

        blocks = find_table_blocks(bo.text)
        if not blocks:
            return

        worst: NativeCellOutcome | None = None

        def _rollback_native_cell_page() -> None:
            nonlocal worst
            self.rollback_native_cell_page_state(state, page_num, ps, block_count=len(blocks))
            worst = None

        def _record_skip(table_id: str, reason: str) -> None:
            nonlocal worst
            result = skipped_check_result(table_id, reason)
            payload = binding_summary_payload(result)
            payload["skip_reason"] = reason
            ps.native_cell_binding[table_id] = payload
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=NATIVE_CELL_CHECK_SKIPPED_KIND,
                    engine=bo.engine or "",
                    detail=f"table {table_id}: native cell check skipped ({reason})",
                    data=payload,
                )
            )
            if worst is None or worst is not NativeCellOutcome.CONTRADICTED:
                worst = NativeCellOutcome.AMBIGUOUS

        skip_reason: str | None = None
        if not self._page_has_tables(page_num, ps):
            skip_reason = "native_table_detector_negative"
        try:
            from socr.core.born_digital import flatten_page_spans
            from socr.core.pdf import open_pdf
            from socr.tables.locate import locate_tables

            if skip_reason is None:
                with open_pdf(state.handle.path) as doc:
                    if page_num < 1 or page_num > doc.page_count:
                        skip_reason = "pdf_page_unavailable"
                    else:
                        page = doc[page_num - 1]
                        if page is None:
                            skip_reason = "pdf_page_unavailable"
                        else:
                            located_boxes = locate_tables(page)
                            if not located_boxes:
                                skip_reason = "no_located_table_geometry"
                            else:
                                words = page.get_text("words")
                                spans = flatten_page_spans(page)
                                with prepare_table_witnesses(
                                    state.handle.path, page_num, bo.text
                                ) as witnesses:
                                    if not witnesses:
                                        skip_reason = "table_witness_unavailable"
                                    else:
                                        from socr.tables.native_contradiction import (
                                            pair_regions,
                                            unclaimed_locator_box_indices,
                                        )

                                        block_markdowns = [w.markdown for w in witnesses]
                                        located_bboxes = [tuple(b.bbox) for b in located_boxes]
                                        paired_regions = pair_regions(
                                            page, block_markdowns, located_bboxes
                                        )
                                        for ui in unclaimed_locator_box_indices(
                                            page,
                                            block_markdowns,
                                            located_bboxes,
                                            paired_regions,
                                        ):
                                            _record_skip(
                                                f"p{page_num}-native-region-{ui}",
                                                "unpaired native table region (possible lost table)",
                                            )
                                        for wi, witness in enumerate(witnesses):
                                            pick = (
                                                paired_regions[wi]
                                                if wi < len(paired_regions)
                                                else None
                                            )
                                            crop_note = ""
                                            if pick is not None:
                                                region_bbox = pick
                                                if witness.box is not None and tuple(
                                                    witness.box.bbox
                                                ) != tuple(pick):
                                                    crop_note = (
                                                        "content-paired located crop "
                                                        "overrides witness box"
                                                    )
                                            elif witness.box is not None:
                                                region_bbox = witness.box.bbox
                                            else:
                                                _record_skip(
                                                    witness.table_id,
                                                    "table-region pairing inconclusive",
                                                )
                                                continue
                                            peer_regions = [
                                                tuple(pr)
                                                for j, pr in enumerate(paired_regions)
                                                if j != wi and pr is not None
                                            ]
                                            result = check_table_cell_binding(
                                                table_id=witness.table_id,
                                                words=words,
                                                markdown=witness.markdown,
                                                region_bbox=region_bbox,
                                                spans=spans,
                                                peer_region_bboxes=peer_regions or None,
                                                locator_boxes=located_bboxes,
                                                page=page,
                                            )
                                            payload = binding_summary_payload(result)
                                            ps.native_cell_binding[witness.table_id] = payload
                                            if result.outcome is NativeCellOutcome.VERIFIED:
                                                kind = NATIVE_CELL_CHECK_VERIFIED_KIND
                                            elif result.outcome is NativeCellOutcome.CONTRADICTED:
                                                kind = NATIVE_CELL_CHECK_CONTRADICTED_KIND
                                            else:
                                                kind = NATIVE_CELL_CHECK_AMBIGUOUS_KIND
                                            detail = f"table {witness.table_id}: {result.detail}"
                                            if crop_note:
                                                detail = (
                                                    f"table {witness.table_id}: {crop_note}; "
                                                    f"{result.detail}"
                                                )
                                            state.events.append(
                                                AuditEvent(
                                                    page_num=page_num,
                                                    kind=kind,
                                                    engine=bo.engine or "",
                                                    detail=detail,
                                                    data=payload,
                                                )
                                            )
                                            if (
                                                worst is None
                                                or result.outcome is NativeCellOutcome.CONTRADICTED
                                            ):
                                                worst = result.outcome
                                            elif (
                                                worst is not NativeCellOutcome.CONTRADICTED
                                                and result.outcome is NativeCellOutcome.AMBIGUOUS
                                            ):
                                                worst = NativeCellOutcome.AMBIGUOUS
            if skip_reason is not None:
                for idx, _block in enumerate(blocks):
                    _record_skip(f"p{page_num}-t{idx}", skip_reason)
        except Exception as exc:
            logger.warning(
                "native cell binding check failed on p%d (%s: %s)",
                page_num,
                type(exc).__name__,
                exc,
            )
            _rollback_native_cell_page()
            for idx, _block in enumerate(blocks):
                _record_skip(f"p{page_num}-t{idx}", f"check_error:{type(exc).__name__}")

        if worst is not None:
            self._apply_native_cell_check_demotion(ps, bo, worst)

    _repairs_ship = staticmethod(_fragments._repairs_ship)

    _shipped_repairs = staticmethod(_fragments._shipped_repairs)

    _forget_point_repairs = staticmethod(_fragments._forget_point_repairs)

    _doubted_cell_refs = staticmethod(_fragments._doubted_cell_refs)

    def _resolve_table_guard_chain(
        self,
        state: DocumentState,
        page_num: int,
        witness,
        result,
        evidence,
        adjudicator,
        guard_reason_by_table: dict,
        guard_detail_by_table: dict,
        guard_cleared_ids: set,
        guard_unavailable_kinds: set,
        guard_cause_by_table: dict,
        guard_decision_by_table: dict,
    ):
        """P1: finish the two ruled terminals the ladder cannot settle alone.

        GH-575, implemented literally after cold review round 1, finding 1.
        There is exactly ONE state machine and both callers share it:

        * ``BindingEvidence.PASS`` -- geometry checked rows AND columns and
          nothing disagreed. ACCEPTED, "verified by geometry", on both paths.
        * ``BindingEvidence.CONTRADICT`` -- geometry ACTIVELY disagrees.
          UNVERIFIED on both paths, and **the adjudicator does not run**. The
          previous build continued past a contradiction on the REJECTED path,
          which let a lucky blind token publish a table that native geometry
          had just contradicted, labelled "verified by blind cell
          transcription". The adjudicator therefore sees only ABSTAIN cases.
        * blind transcription MISMATCHED -- the adjudicator looked and read
          something else. This is the ONLY route to WITHHELD, and only when
          the readers had already rejected the table. Two independent
          refusals of the same bytes is the bar the ruling sets.
        * anything else that fails to clear -- an empty or unresolvable doubt
          set, no adjudicator, an outage, a refusal, a malformed answer, a
          budget refusal, or an internal error -- UNVERIFIED. Nobody
          established anything against the table, so it keeps its bytes and
          its label. Only the OUTAGE and REFUSAL cases latch for retry; a
          budget refusal and a deterministic defect reproduce identically and
          would make the document permanently unskippable for nothing.

        Never raises; every failure inside the chain is fail-closed.
        """
        from socr.judge.table_ladder import TableLadderOutcome, TableLadderPending
        from socr.judge.table_verdict import (
            CAUSE_BINDING_CONTRADICTION,
            CAUSE_GUARD_ERROR,
            CAUSE_GUARD_NOT_CLEARED,
            REASON_VERIFIED_BY_BLIND_CELL_TRANSCRIPTION,
            REASON_VERIFIED_BY_GEOMETRY,
            is_availability_exception,
            resolve_cell_refs,
        )

        two_low = getattr(result, "pending", None) is TableLadderPending.TWO_LOW_PASS
        rejected = result.outcome is TableLadderOutcome.REJECTED
        if not (two_low or rejected):
            return result

        def _unverified():
            """The shared fail-closed terminal: labelled, bytes kept."""
            if result.outcome is TableLadderOutcome.UNVERIFIED:
                return result
            return replace(result, outcome=TableLadderOutcome.UNVERIFIED, final_verdict=None)

        # Cold review round 1, finding 3: the adjudicator goes through the SAME
        # per-run breaker as the readers. A quota or credential refusal is not a
        # per-table fact -- the next table, and the next document in the batch,
        # gets the identical answer -- so once it has refused us on a real call
        # nothing else in this run pays for it again. The page still latches, so
        # a LATER run retries.
        #
        # Cold review round 2, N3: the suppression is passed DOWN rather than
        # latched here. Only the guard knows whether this particular table
        # would have reached the adjudicator at all; a table geometry cleared
        # or contradicted, or one whose readers localized nothing, must not be
        # marked retryable for a call it was never going to make.
        live_adjudicator = adjudicator
        suppressed = adjudicator is not None and (
            RUNG_KIND_CELL_ADJUDICATOR in self._table_rung_refused_this_run
        )
        if suppressed:
            live_adjudicator = None

        try:
            # GH-581 cold review round 4, finding 2: ref extraction and
            # resolution are PART of the guard chain's own fail-closed
            # contract, not a precondition outside it -- a raise here used
            # to escape to the OUTER per-witness ``except`` in
            # ``_run_table_judge_gate``, which fabricates a synthetic
            # ``unknown`` rung result and DISCARDS the real reader trail
            # that already ran. Moved inside so the same handler below
            # converts any failure here to ``CAUSE_GUARD_ERROR`` while
            # preserving ``result`` (and its real ``rung_results``)
            # untouched.
            refs = self._doubted_cell_refs(result)
            resolved = resolve_cell_refs(witness.markdown, refs) if refs else {}
            extraction_tokens = (
                {str(ref): token for ref, token in resolved.items()} if resolved is not None else {}
            )
            decision = evaluate_cell_guard(
                state=state,
                page_num=page_num,
                crop_path=witness.crop_path,
                extraction_tokens=extraction_tokens,
                requested_refs=refs,
                geometry_evidence=evidence,
                adjudicator=live_adjudicator,
                config=self.config,
                adjudicator_suppressed=suppressed,
            )
        except Exception as exc:
            logger.warning(
                "table guard chain errored on p%d table %s (%s: %s); fail closed",
                page_num,
                witness.table_id,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            guard_detail_by_table[witness.table_id] = f"guard chain error: {type(exc).__name__}"
            guard_cause_by_table[witness.table_id] = CAUSE_GUARD_ERROR
            # GH-581 cold review round 5, finding 1: ref extraction/
            # resolution moved INSIDE this try in round 4 (finding 2) so a
            # failure there keeps the real reader trail instead of being
            # discarded by the outer per-witness handler -- but before that
            # move, such a failure escaped THIS method entirely and was
            # caught by that outer handler, which classifies
            # ``is_availability_exception`` and, when true, synthesizes a
            # single ``RungResult(rung="unknown", unavailable=True, ...)``
            # that DOES feed the P1 latch (as kind ``"unknown"`` --
            # ``rung_kind`` on an id with no ``":"`` returns it verbatim).
            # Moving the call must not silently change that outcome: an
            # availability failure here (a transport error resolving refs,
            # not a defect in this code) is exactly as retry-worthy as one
            # the outer handler used to catch, so the SAME kind is fed into
            # the SAME ``guard_unavailable_kinds`` set the adjudicator's own
            # outage uses -- never into ``rung_trail`` (the real rungs' own
            # entries stay exactly as they ran; this is not a rung result).
            # A deterministic defect (KeyError, TypeError, ...) still does
            # not latch (GH-575).
            if is_availability_exception(exc):
                guard_unavailable_kinds.add("unknown")
            # An internal error is not evidence against the table (GH-575).
            return _unverified()

        guard_detail_by_table[witness.table_id] = decision.detail
        # GH-581 cold review round 2, finding 3: the issue asked for the
        # TYPED decision, not just its free-text ``.detail`` -- a cause of
        # ``guard_not_cleared`` alone cannot establish (for THIS table,
        # never a sibling's) whether the adjudicator ran at all, or was
        # merely never configured, or was suppressed by an earlier refusal
        # this run. ``refs``/``suppressed`` are local to this call and are
        # not on ``CellGuardDecision`` itself, so they are recorded here.
        guard_decision_by_table[witness.table_id] = {
            "guard_disposition": decision.disposition.value,
            "geometry_evidence": decision.geometry_evidence.value,
            "adjudicator_ran": decision.adjudicator_ran,
            "guard_unavailable": decision.unavailable,
            "guard_refusal": decision.refusal,
            "adjudicator_suppressed": suppressed,
            "requested_refs": list(refs),
            # #1365: present only when the adjudicator call was retried.
            **(
                {"guard_transport_retries": decision.transport_retries}
                if decision.transport_retries
                else {}
            ),
        }
        if decision.unavailable:
            guard_unavailable_kinds.add(RUNG_KIND_CELL_ADJUDICATOR)
        if decision.refusal and RUNG_KIND_CELL_ADJUDICATOR not in (
            self._table_rung_refused_this_run
        ):
            logger.info(
                "blind-cell adjudicator refused (%s); not called again this run",
                decision.detail,
            )
            self._table_rung_refused_this_run.add(RUNG_KIND_CELL_ADJUDICATOR)

        if decision.disposition is GuardDisposition.VERIFIED_BY_GEOMETRY:
            guard_reason_by_table[witness.table_id] = REASON_VERIFIED_BY_GEOMETRY
        elif decision.disposition is GuardDisposition.VERIFIED_BY_BLIND_CELL_TRANSCRIPTION:
            guard_reason_by_table[witness.table_id] = REASON_VERIFIED_BY_BLIND_CELL_TRANSCRIPTION
        elif rejected and decision.disposition is GuardDisposition.MISMATCHED:
            # The ONLY route to WITHHELD: the readers rejected the table, the
            # binding check did not clear it, and a blind third vendor read a
            # different token out of the crop.
            return replace(result, outcome=TableLadderOutcome.WITHHELD, final_verdict=None)
        else:
            guard_cause_by_table[witness.table_id] = (
                CAUSE_BINDING_CONTRADICTION
                if decision.disposition is GuardDisposition.CONTRADICTED
                else CAUSE_GUARD_NOT_CLEARED
            )
            return _unverified()

        guard_cleared_ids.add(witness.table_id)
        return replace(result, outcome=TableLadderOutcome.ACCEPTED)

    def _withhold_contradicted_unverified_tables(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        bo: PageOutput,
    ) -> None:
        """Withhold a table the ladder left unverified when the PDF's own text contradicts it.

        An unverified table ships as text with a flag. Some of those are wrong in ways the
        page's text layer shows mechanically (a dropped minus, values bound to the wrong
        row label, a number the page does not print; ``tables.native_contradiction``). For
        those the flag is not enough: the numbers ship inverted or misplaced under a
        warning a reader may not read. This sets the page's disposition to
        ``TABLE_WITHHELD``, so the existing guard (``manifest._apply_ladder_disposition_guard``)
        ships the failure marker plus the page image and keeps the page's prose.

        Withhold only. A table the ladder ACCEPTED or REJECTED is never touched here, a
        check that abstains (no usable text layer, no placed region) leaves the table
        UNVERIFIED exactly as before, and nothing new ships. The finding is recorded as a
        ``table_ladder_withheld`` event whose ``data["reason"]`` is ``native_contradiction``
        and whose ``data["contradictions"]`` names each kind, so the page, the metadata note
        and the CLI line say WHY, not only THAT.

        Withholding is page-granular, as it already is for a ladder withhold: every table
        region on the page ships as the marker. Never raises; a failure keeps today's
        behaviour.
        """
        if bo is None or not bo.text or bo.engine == "chart_asset" or is_failed_candidate(bo):
            return
        if ps.table_ladder_disposition in (FailureMode.TABLE_REJECTED, FailureMode.TABLE_WITHHELD):
            return

        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.judge.table_verdict import (
            REASON_NATIVE_CONTRADICTION,
            REASON_SIBLING_OF_CONTRADICTED,
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_REJECTED_KIND,
            TABLE_LADDER_UNVERIFIED_KIND,
            TABLE_LADDER_WITHHELD_KIND,
        )
        from socr.tables.locate import locate_tables
        from socr.tables.native_contradiction import contradictions_for_tables, pair_regions
        from socr.tables.reconcile import find_table_blocks

        blocks = find_table_blocks(bo.text)
        if not blocks:
            return
        terminal_kinds = {
            TABLE_LADDER_ACCEPTED_KIND,
            TABLE_LADDER_REJECTED_KIND,
            TABLE_LADDER_UNVERIFIED_KIND,
            TABLE_LADDER_WITHHELD_KIND,
        }
        latest: dict[str, str] = {}
        for event in state.events:
            if event.page_num == page_num and event.kind in terminal_kinds:
                table_id = str((event.data or {}).get("table_id", "") or "")
                if table_id:
                    latest[table_id] = event.kind
        lines = bo.text.splitlines()
        # A table with no terminal at all is backfilled UNVERIFIED at assemble, so it is
        # unverified for this purpose too.
        targets = [
            (f"p{page_num}-t{i}", i, "\n".join(lines[b.start : b.end + 1]))
            for i, b in enumerate(blocks)
            if latest.get(f"p{page_num}-t{i}", TABLE_LADDER_UNVERIFIED_KIND)
            == TABLE_LADDER_UNVERIFIED_KIND
        ]
        if not targets:
            return
        # #1156 round 3 (Argon 2.4), the DESTRUCTIVE direction of the same rule. This
        # check convicts a model table by comparing it against the page's own signed
        # numbers. On a suspect page those come from an earlier OCR run, so the layer
        # convicts a CORRECT reading: measured, a VLM read ``-350`` where the layer had
        # dropped the minus, the visual PASS was clamped to UNVERIFIED by
        # ``forced_by_binding``, and ``_withhold_contradicted_unverified_tables``
        # destroyed that table AND its siblings. ``contradictions_for_tables`` already
        # abstains whole when the text layer is not visible, which is the same no-evidence
        # state; this reaches it one step earlier, before the page is even opened.
        if not layer_is_admissible_evidence(state.pages.get(page_num)):
            return

        try:
            doc = open_pdf(state.handle.path)
            try:
                page = doc[page_num - 1]
                boxes = locate_tables(page)
                regions = pair_regions(
                    page,
                    ["\n".join(lines[b.start : b.end + 1]) for b in blocks],
                    [box.bbox for box in boxes],
                )
                # #1156 round 3 (Argon 2.4): the destructive direction. The layer
                # convicts a CORRECT reading -- the VLM read ``-350`` where the layer had
                # dropped the minus -- and the table and its siblings are withheld.
                findings = contradictions_for_tables(
                    page,
                    bo.text,
                    [markdown for _, _, markdown in targets],
                    [regions[i] for _, i, _ in targets],
                )
            finally:
                doc.close()
        except Exception as exc:
            logger.warning(
                "native contradiction check failed on p%d (%s: %s); table stays UNVERIFIED",
                page_num,
                type(exc).__name__,
                exc,
            )
            return

        withheld = False
        for (table_id, _, _), found in zip(targets, findings):
            if not found:
                continue
            withheld = True
            kinds = sorted({c.kind for c in found})
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_LADDER_WITHHELD_KIND,
                    engine=bo.engine or "",
                    detail=(
                        f"table {table_id} WITHHELD: the ladder could not verify it and the "
                        f"PDF's own text contradicts it ({', '.join(kinds)}: "
                        f"{'; '.join(c.detail for c in found[:3])}) "
                        "-- no table bytes ship for this region"
                    ),
                    data={
                        "table_id": table_id,
                        "reason": REASON_NATIVE_CONTRADICTION,
                        "contradictions": [c.to_dict() for c in found],
                        "rung_trail": [],
                        "witness_scope": "none",
                    },
                )
            )
        if not withheld:
            return
        ps.table_ladder_disposition = FailureMode.TABLE_WITHHELD
        # Withholding is page-granular: the floor replaces EVERY table region on the page, so
        # every table removed gets its own WITHHELD record. Without one a sibling the ladder
        # ACCEPTED (or never judged) would read as shipped in the events, the trust index
        # and the #993 count while its bytes are gone.
        contradicted_ids = [tid for (tid, _, _), found in zip(targets, findings) if found]
        for index in range(len(blocks)):
            table_id = f"p{page_num}-t{index}"
            if table_id in contradicted_ids:
                continue
            prior = latest.get(table_id, "none")
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=TABLE_LADDER_WITHHELD_KIND,
                    engine=bo.engine or "",
                    detail=(
                        f"table {table_id} WITHHELD: it shares a page with a table the PDF's own "
                        f"text contradicts ({', '.join(contradicted_ids)}), and withholding is "
                        f"page-granular (it was {prior} before) -- no table bytes ship for this region"
                    ),
                    data={
                        "table_id": table_id,
                        "reason": REASON_SIBLING_OF_CONTRADICTED,
                        "contradicted_tables": contradicted_ids,
                        "prior_terminal": prior,
                        "rung_trail": [],
                        "witness_scope": "none",
                    },
                )
            )

    _address_adjudication_items = staticmethod(_fragments._address_adjudication_items)

    def _render_adjudication_crop(
        self,
        pdf_path: Path,
        page_num: int,
        bbox: tuple[float, float, float, float],
        *,
        clip_limits: tuple[float, float, float, float] | None = None,
    ) -> Path | None:
        """Render *bbox* to a temp PNG using the same padding/DPI as table witnesses."""
        import os
        import tempfile

        import fitz
        from PIL import Image

        from socr.core.born_digital import upright_rotation_for
        from socr.core.pdf import open_pdf
        from socr.tables.extract import CROP_PADDING_PT, DEFAULT_CROP_DPI

        try:
            doc = open_pdf(pdf_path)
        except Exception as exc:
            logger.warning("adjudication crop: cannot open %s (%s)", pdf_path, exc)
            return None
        try:
            page = doc[page_num - 1]
            page_rect = page.rect
            x0, y0, x1, y1 = bbox
            clip = fitz.Rect(
                max(page_rect.x0, x0 - CROP_PADDING_PT),
                max(page_rect.y0, y0 - CROP_PADDING_PT),
                min(page_rect.x1, x1 + CROP_PADDING_PT),
                min(page_rect.y1, y1 + CROP_PADDING_PT),
            )
            if clip_limits is not None:
                clip &= fitz.Rect(clip_limits)
            if clip.is_empty or clip.is_infinite:
                return None
            rotation = upright_rotation_for(page, clip=clip)
            mat = fitz.Matrix(DEFAULT_CROP_DPI / 72, DEFAULT_CROP_DPI / 72)
            if rotation != 0:
                mat.prerotate(rotation)
            pix = page.get_pixmap(matrix=mat, clip=clip)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        except Exception as exc:
            logger.warning(
                "adjudication crop failed p%d (%s: %s)",
                page_num,
                type(exc).__name__,
                exc,
            )
            return None
        finally:
            doc.close()

        fd, name = tempfile.mkstemp(prefix="socr_adjudicate_", suffix=".png")
        path = Path(name)
        try:
            os.close(fd)
            img.save(path)
        except Exception as exc:
            logger.warning("adjudication crop save failed p%d (%s)", page_num, exc)
            path.unlink(missing_ok=True)
            return None
        return path

    _attempts_show_timeout = staticmethod(_timeout_judge._attempts_show_timeout)

    # ------------------------------------------------------------------
    # PP-2: Judge deadline adapter (stays in orchestrator; keeps agentic.py
    # contract unchanged). Wraps any PageJudge in a wall-clock deadline so a
    # wedged VLM judge cannot block the orchestrator thread indefinitely.
    # ------------------------------------------------------------------

    class _TimeoutJudge:
        """Wraps a PageJudge with a ThreadPoolExecutor wall-clock deadline.

        On timeout the wrapper RAISES ``judge.PageJudgeTimeoutError``, which
        ``route_page``'s judge guard catches: it records the attempt UNJUDGED,
        stamps the typed ``JUDGE_OUTCOME_TIMEOUT`` on the page output and
        escalates normally -- the same escalation the old rejection produced.
        #987: a judge timeout does NOT arm the document halt (see
        ``_attempts_show_timeout``); only an OCR-rung timeout does. The raised
        message still says "timeout" for the humans reading the audit trail.

        BOTH timeout branches leave as this one type: our own deadline, and a
        timeout the inner judge raised itself. The inner one used to be
        re-raised verbatim and reached the trail wearing the judge's own words.
        Inner exceptions are tagged return values so ``result(timeout=)``
        raising TimeoutError cannot mean "the judge raised TimeoutError".

        #713 round 2 (Astra P1-3): it used to return
        ``AcceptDecision(accept=False, reason="judge timeout")`` instead. That
        is a completed REFUSAL as far as ``route_page`` can tell, so the real
        ``_phase_agentic`` loop -- the only place the adapter is installed --
        never reached the exception branch and never wrote the typed outcome.
        The typed field existed and could not be set by the production path.

        ``timeout_sec`` is a soft wall-clock bound in seconds.  ``None``
        disables the wrapper (forward to the inner judge directly).

        #1128 / #1135: wraps only the model leaf. Local evidence
        (``SourceEvidenceTableJudge``, ``NativeTableVerifierJudge``) runs on
        the live ``PageOutput`` before this adapter, so a timeout cannot
        skip or erase a witness result. The worker judges a deep copy.
        Fields come back when the worker finished inside the deadline,
        whether it returned or raised. A late result is discarded and
        noted. ``result(timeout=)`` raising TimeoutError is always OUR
        deadline — inner exceptions come back as tagged values, so
        lateness is never re-read from ``future.done()``. Peer deadline
        sites already discard an abandoned return value (they never share
        a live ``PageOutput``): ``route_page``'s provider
        ``submit_daemon``, escalation ``submit_daemon``, crop
        ``_read_with_deadline``, and ``killable.run`` (child process).
        """

        def __init__(
            self, inner, timeout_sec: float | None, owner=None, on_timeout=None, on_deadline=None
        ) -> None:
            self._inner = inner
            # #1251: called once when OUR wall-clock deadline hit (not when the inner judge raised
            # its own timeout, which the inner judge records itself).
            self._on_deadline = on_deadline
            # #987: called once per timed-out judge call (either branch), before
            # the typed exception leaves; the circuit breaker's evidence probe.
            self._on_timeout = on_timeout
            self._timeout_sec = timeout_sec
            # Round 3, finding 3: the worker runs on its own thread, so the
            # pipeline's per-invocation event binding has to be carried across
            # explicitly. ``None`` keeps the wrapper usable standalone (tests
            # construct it directly); the pipeline always passes itself.
            self._owner = owner

        @staticmethod
        def _adopt_judged_output(live, judged) -> None:
            """Copy the on-time worker's fields onto the caller's object."""
            for f in fields(judged):
                setattr(live, f.name, getattr(judged, f.name))

        def assess(self, output, provider):
            import concurrent.futures

            from socr.judge.judge import PageJudgeCircuitOpenError, PageJudgeTimeoutError

            if self._timeout_sec is None:
                return self._inner.assess(output, provider)

            owner = self._owner
            binding = owner._current_judge_binding() if owner is not None else None
            probe = copy.deepcopy(output)
            token = {"abandoned": False}

            def _run():
                # Return exceptions as values so ``result(timeout=)`` raising
                # TimeoutError means only OUR deadline — never re-read
                # ``future.done()`` for that decision (#1128 r2).
                _JUDGE_WORKER.token = token
                try:
                    if owner is not None:
                        owner._bind_judge_events(binding)
                        try:
                            return ("ok", self._inner.assess(probe, provider))
                        finally:
                            owner._bind_judge_events(None)
                    return ("ok", self._inner.assess(probe, provider))
                except Exception as exc:
                    return ("err", exc)
                finally:
                    _JUDGE_WORKER.token = None

            if owner is not None:
                owner._enter_judge_call()
            future = submit_daemon(_run)  # GH-974: daemon, abandonable
            try:
                try:
                    kind, payload = future.result(timeout=self._timeout_sec)
                except concurrent.futures.TimeoutError as exc:
                    # Worker did not finish inside the deadline. A completion
                    # that lands after this raise is late; do not ask done().
                    future.cancel()
                    note = "late page-judge result discarded"
                    if note not in output.audit_notes:
                        output.audit_notes.append(note)
                    # #1251: from here this worker is abandoned. Its deadline row and the flag
                    # are one atomic step against its own late record: a call that returns after
                    # the deadline is NOT recorded (the deadline row says the call was given up
                    # on, and its result is discarded by design above), so the side file and the
                    # page's list never differ by a record that lands after a flush.
                    with _JUDGE_CALLS_LOCK:
                        token["abandoned"] = True
                        if self._on_deadline is not None:
                            try:
                                self._on_deadline(output)
                            except Exception as rec_exc:  # never mask the timeout itself
                                logger.warning("judge deadline record failed: %s", rec_exc)
                    if self._on_timeout is not None:
                        try:
                            self._on_timeout(output.page_num)
                        except Exception as probe_exc:  # never mask the timeout itself
                            logger.warning("judge circuit-breaker probe failed: %s", probe_exc)
                    logger.warning(
                        "judge timed out on page %s (%.2fs) — no verdict",
                        output.page_num,
                        self._timeout_sec,
                    )
                    raise PageJudgeTimeoutError(
                        f"page judge timeout after {self._timeout_sec:.2f}s"
                    ) from exc
                # Worker finished inside the deadline: adopt what it wrote,
                # whether it returned or raised (#1128 r2).
                self._adopt_judged_output(output, probe)
                if kind == "ok":
                    return payload
                if isinstance(payload, PageJudgeCircuitOpenError):
                    logger.info(
                        "page judge circuit open on page %s — failing closed without waiting",
                        output.page_num,
                    )
                    raise payload
                if isinstance(payload, TimeoutError):
                    if self._on_timeout is not None:
                        try:
                            self._on_timeout(output.page_num)
                        except Exception as probe_exc:
                            logger.warning("judge circuit-breaker probe failed: %s", probe_exc)
                    logger.warning(
                        "judge timed out on page %s (raised by the judge) — no verdict",
                        output.page_num,
                    )
                    raise PageJudgeTimeoutError(f"page judge timeout: {payload}") from payload
                raise payload
            finally:
                # Decremented in the CALLER exactly once, including on timeout:
                # from here on nothing is waiting on that worker, so anything it
                # still emits is late by definition.
                if owner is not None:
                    owner._leave_judge_call()

    # ------------------------------------------------------------------
    # Agentic: cost-aware per-page routing
    # ------------------------------------------------------------------

    def _phase_agentic(self, state: DocumentState, output_dir: Path) -> None:
        """PP-2 fused page-major loop: one pass over ALL pages (native + OCR).

        Born-digital prose takes free native text; every OCR page is routed
        through the cost ladder, except a corrupt-equation page (region lane
        default on, kill switch ``--no-recover-corrupt-math``): that page
        takes the crop-backed ``native+math`` region lane before whole-page routing.
        After each page is final, a PROVISIONAL fragment + sidecar
        (``terminal=False``) is flushed for crash recovery.
        The authoritative fragment bytes come from ``_rewrite_all_fragments``
        at the end of ``_phase_assemble`` (fork A / assemble-authoritative).

        Per-page lifecycle:
          0. Eligible corrupt-equation pages run the region-only crop guardrail;
             all other non-native pages enter ``route_page``.
          1. ``_reread_page_tables`` (PP-3) — OCR pages with tables only.
          2. Per-page equation detect+crop (GH-36a) — behind ``detect_equations``.
          3. Per-page equation LaTeX sidecar (GH-36b) — behind ``recover_clean_equations``.
          4. Per-page VLM placeholder cleanup (GH-86) — strip sentinel image
             refs before flush; PNG embed runs later in ``_describe_and_embed_figures``.
          5. Write-through blob cache (``put_page``).
          6. Provisional fragment + sidecar flush (``terminal=False``).

        Cascade HALT (fork B / judge-guard):
          - The model leaf is wrapped in ``_TimeoutJudge`` so a wedged VLM
            judge cannot block the orchestrator thread. Local evidence
            checks run outside that deadline (#1135).
          - When ``route_page`` records a provider timeout AND ``probe_ollama_idle``
            reports the backend is NOT responding, the document-level
            ``backend_degraded`` latch is set: pages processed so far are already
            flushed; the loop breaks without firing any VLM call for page N+1.
          - An AuditEvent of kind ``partial_save_vlm_timeout`` is appended and the
            final ``EngineResult`` carries ``error="PARTIAL_SAVE_VLM_TIMEOUT"`` so
            callers and tests can detect the HALT condition unambiguously.

        Optional dual-pass table rereads run inside this fused loop, so each table
        is handled before the page is flushed and assembled. The crop reread runs
        AFTER ``route_page``'s verdict, so its patched text is a new candidate and
        goes back through the same judge (``_rejudge_crop_patched_page``) before it
        can ship.

        **Post-verdict content contract** (P3, scoped by the round-2 ruling).
        "Judged bytes are shipped bytes" means no post-verdict step may ADD or
        ALTER content. There are exactly three enumerated exceptions, and any new
        one needs the same justification:

          * ``_sanitize_agentic_page_image_refs`` — SUBTRACTIVE. Removes VLM
            sentinel placeholders and fabricated image refs. An image ref is a
            pure pointer; a pointer to something that does not exist carries
            nothing, so removal cannot lose content.
          * ``_guard_agentic_page_table_repetition`` — SUBTRACTIVE. Truncates a
            runaway row repetition; every dropped line is byte-identical to one
            that is kept.
          * ``_attach_equation_latex_sidecars`` — ADDITIVE, and therefore GUARDED
            by REUSING the equation lane's own guards rather than copies:
            ``contract_delimiter_violation`` at the ``process_equation_region``
            choke point refuses a page-assembly delimiter (and a fence that would
            break out of the block), and ``_guard_equation_sidecar_block`` runs
            ``region_presence_verdict`` so model LaTeX carrying a number absent
            from the page's own source is refused.

        "Adds content" is about CONTENT tokens. A subtractive helper that leaves
        socr's own marker where it removed something (``[socr: …]``,
        ``[page N failed: …]``, recognised by ``SOCR_MARKER_RE``) has added a
        receipt, not content. The two subtractive helpers are pinned by
        invariant tests (``tests/test_p35_cold_review_round2.py``,
        ``tests/test_p35_cold_review_round3.py``): outside those marker spans,
        every token in the output exists in the input, never the reverse.

        ``_classify`` remains doc-wide (``_phase_analyze``); the fused loop
        handles only the post-classification per-page lifecycle (fork C2).
        """
        from socr.pipeline.agentic import DEFAULT_PROVIDER_TIMEOUTS

        if not self.config.quiet:
            console.print("\n[cyan]Agentic routing[/cyan] (cost-ordered, judge-gated)")

        # -- Doc-scoped native-fallback list (needed by run_provider stub) --------
        # The corrupt-math guardrail is a separate region lane, not a whole-page
        # OCR rung. Remove its pages before provider/resume setup so an empty
        # provider ladder cannot suppress a crop recovery that does not use it.
        #
        # #881: pages MuPDF could not load are held out of EVERY lane below. They
        # are failed at the top of the page loop and never routed, rendered,
        # planned or judged -- each of those would open the page and raise.
        unloadable_pages = {pn for pn, ps in state.pages.items() if ps.load_error}
        # #1100: no text and no ink — never a model. Detected here so a
        # blank-only document with an empty ladder still completes (the page
        # is not an OCR page), and so resume can skip a SUCCESS blank page.
        blank_pages = self._detect_blank_pages(state, unloadable_pages)
        self._prepare_text_coverage(state, output_dir, unloadable_pages, blank_pages)
        math_recovery_pages = {
            page_num
            for page_num, ps in sorted(state.pages.items())
            if page_num not in unloadable_pages
            and page_num not in blank_pages
            and self._is_corrupt_math_recovery_page(page_num, ps)
        }
        # P4-R: the equation-region lane is likewise a region lane, not a
        # whole-page OCR rung. Built here, beside the corrupt-math set and
        # BEFORE provider setup, so the empty-ladder branch below cannot stamp
        # one of its pages WARNING/MODEL_UNAVAILABLE -- with no provider the
        # page must ship its native prose exactly as it does with the lane off.
        equation_lane_pages = {
            page_num
            for page_num, ps in sorted(state.pages.items())
            if page_num not in math_recovery_pages
            and page_num not in unloadable_pages
            and page_num not in blank_pages
            and self._is_equation_region_lane_page(page_num, ps)
        }
        ocr_pages: list[int] = []
        for page_num, ps in sorted(state.pages.items()):
            if (
                page_num not in math_recovery_pages
                and page_num not in equation_lane_pages
                and page_num not in unloadable_pages
                and page_num not in blank_pages
                and not self._is_agentic_trusted_native(page_num, ps)
            ):
                ocr_pages.append(page_num)

        native_fallback_pages = [
            p
            for p in ocr_pages
            if self.config.native_first
            and state.pages[p].is_born_digital
            and state.pages[p].native_text
        ]

        # -- PP-5: provider-INDEPENDENT terminal-resume PRE-PASS -----------------
        # Resuming a TERMINAL page loads its fragment from disk and needs NO live
        # provider.  Do this BEFORE the empty-ladder early-return below so that a
        # re-run with no provider available (e.g. ollama down) still restores the
        # pages that were already terminal — instead of treating them as lost.
        # Each resumed page is removed from ``ocr_pages`` (and the native-fallback
        # list) so the empty-ladder check only fires for the genuinely
        # UNresumable OCR pages, and is recorded in ``resumed_pages`` so the main
        # loop below skips it (no double-restore / double-cost-count).  The skip
        # is the SAME conservative gate used in the loop (terminal + fingerprint +
        # checksum + SUCCESS + readable fragment), so semantics are unchanged.
        resumed_pages: set[int] = set()
        for page_num in list(ocr_pages):
            resumed = self._load_terminal_page(state, page_num, output_dir)
            if resumed is not None:
                self._restore_terminal_page_state(state, page_num, resumed, output_dir)
                resumed_pages.add(page_num)
                if not self.config.quiet:
                    console.print(
                        f"  p{page_num}: [dim]resumed (terminal ledger hit, pre-pass)[/dim]"
                    )
        if resumed_pages:
            ocr_pages = [p for p in ocr_pages if p not in resumed_pages]
            native_fallback_pages = [p for p in native_fallback_pages if p not in resumed_pages]

        # -- GH-150 TICKET-B1: precompute chart-vs-table arbitration winners ----
        # Scan ALL of state.pages, not just ocr_pages: a page with chart marks and
        # NO table signal is trusted-native and never appears in ocr_pages, but it
        # still must be caught here or the loop's cached-set gate (below) would
        # drop it back to plain native prose.
        #
        # A page carrying BOTH chart marks and a table signal is deliberately NOT a
        # chart winner. The page-level lane appends its PNG ref after the whole of
        # ``ps.native_text`` (see ``chart_body`` below), which is correct only when
        # the chart IS the page. On a mixed page the chart sits between other
        # regions, so appending sinks it below every table that followed it and
        # breaks source order. Such pages keep their normal route, where
        # ``rowize_from_words_chart_aware`` emits an inline placeholder at the
        # chart's own y-position and ``_render_chart_region_pngs`` resolves it —
        # position-preserving by construction.
        chart_only_pages: set[int] = set()
        chart_mixed_pages: set[int] = set()
        for pn, ps in sorted(state.pages.items()):
            if pn in resumed_pages or pn in unloadable_pages or pn in blank_pages:
                continue
            try:
                if not self._is_chart_asset_page(pn, ps, state.handle.path):
                    continue
            except Exception as exc:
                logger.warning(
                    "chart eligibility detection failed for p%d: %s: %s",
                    pn,
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                from socr.core.audit_log import AuditEvent

                state.events.append(
                    AuditEvent(
                        page_num=pn,
                        kind="chart_asset_detection_failed",
                        engine="chart_asset",
                        detail="chart eligibility detection failed; page proceeds through non-chart route",
                        data={
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                )
                # GH-318: the audit event alone is not enough. #297 made this
                # route fail SOFT and durable, but page status, document status,
                # metadata and the CLI all still reported a clean SUCCESS, so the
                # skip was invisible unless someone opened audit_log.json — the
                # #252 / #211 class. Flag the page so the document buckets in
                # _phase_assemble can demote the run to AUDIT_FAILED
                # ("completed with warnings, output written") without discarding
                # the text or forcing the chart lane.
                ps.chart_asset_detection_failed = True
                continue
            if self._page_has_tables(pn, ps):
                chart_mixed_pages.add(pn)
            else:
                chart_only_pages.add(pn)
        chart_winner_pages: set[int] = chart_only_pages

        # Record the arbitration for every mixed page. The decision is made here,
        # so the event is emitted here — not inside the chart lane, which mixed
        # pages no longer enter. No silent routing: a page whose chart competed
        # with a table always leaves a trace naming which lane took it and why.
        if chart_mixed_pages:
            from socr.core.audit_log import AuditEvent as _ArbEvent

            for pn in sorted(chart_mixed_pages):
                state.events.append(
                    _ArbEvent(
                        page_num=pn,
                        kind="chart_table_arbitration",
                        engine="chart_region",
                        detail=(
                            "both chart and table signals fired; the page is held out "
                            "of the page-level chart lane and keeps its normal route, "
                            "so the chart is represented inline at its own position "
                            "rather than appended after the page text"
                        ),
                        data={
                            "winner": "chart_region",
                            "loser": "chart_asset_page",
                            "chart_marks": True,
                            "table_signal": True,
                            "rationale": (
                                "the page-level lane appends its PNG ref after all "
                                "page text, which breaks source order when the chart "
                                "is one region among several"
                            ),
                        },
                    )
                )
        # Prune chart winners from BOTH lists. As of this ticket the prune is a
        # NO-OP by construction, and that is worth stating rather than implying
        # otherwise: ``chart_winner_pages`` is exactly ``chart_only_pages``, whose
        # members have no table signal, so ``_is_trusted_native_without_ocr``
        # returns True for them — they never entered ``ocr_pages`` (built from
        # ``not _is_agentic_trusted_native``) and therefore never entered
        # ``native_fallback_pages`` (a subset of it).
        #
        # It is kept as a self-enforcing invariant: if ``chart_winner_pages`` is
        # ever widened to include pages that DO carry a table signal, those pages
        # would be in both lists, and the empty-ladder early return below would
        # stamp them WARNING/MODEL_UNAVAILABLE (CI's exact no-provider state)
        # before the loop ever ran. The prune makes that widening safe.
        #
        # Note what this does NOT cover: mixed chart+table pages are deliberately
        # not winners, so they stay in both lists and ARE stamped unavailable on a
        # no-provider run — correctly, since they genuinely need the ladder.
        #
        # Pruning alone would not stop routing in any case: the loop's else branch
        # calls route_page unconditionally for non-native, non-chart pages, so the
        # cached-set loop gate (see the chart-asset-lane branch below) is the
        # load-bearing half.
        if chart_winner_pages:
            ocr_pages = [p for p in ocr_pages if p not in chart_winner_pages]
            native_fallback_pages = [
                p for p in native_fallback_pages if p not in chart_winner_pages
            ]
        # Precedence, stated once and enforced here rather than only in the
        # loop's elif order: corrupt math > chart asset > equation region >
        # generic no-provider > plain native > native table (exact-pass or
        # failing cells) > whole-page route_page. A chart page keeps the chart
        # lane unchanged; its equation regions are simply not read
        # (deliberate, and recorded in the P4-R decision log). Mixed
        # chart+table pages stay on the whole-page route.
        equation_lane_pages -= chart_winner_pages
        equation_lane_pages -= resumed_pages
        # Pages the lane actually ran on this pass. The legacy GH-36a/36b in-loop
        # block is skipped for exactly these, so `--detect-equations
        # --recover-clean-equations` plus the lane cannot detect, crop or attach
        # the same region twice.
        equation_lane_handled: set[int] = set()

        # Native structured table, before the empty-ladder stamp. An exact-pass
        # grid does not need an OCR provider; a page this lane owns must not be
        # marked MODEL_UNAVAILABLE just because the whole-page ladder is empty.
        # Mixed chart+table pages are left in ``ocr_pages`` on purpose.
        native_table_plans: dict = {}
        #: GH-917: markdown of a CELLS plan whose repair re-planned to SHIP, by page.
        native_cell_repairs: dict[int, str] = {}
        for page_num in list(ocr_pages):
            if page_num in chart_mixed_pages:
                continue
            plan = self._plan_native_table_first(state, page_num, state.pages[page_num])
            if plan is not None:
                native_table_plans[page_num] = plan
        if native_table_plans:
            ocr_pages = [p for p in ocr_pages if p not in native_table_plans]
            native_fallback_pages = [
                p for p in native_fallback_pages if p not in native_table_plans
            ]

        # -- Doc-scoped provider setup -------------------------------------------
        available = self._available_engines_for_agentic()
        available = self._refuse_cloud_pinned_qwen_rung(state, available)
        self._surface_gemma_cloud_pin_unavailable(state)
        if self.config.strict_local:
            from socr.core.providers import TIER_LOCAL

            available = [p for p in available if p.tier == TIER_LOCAL]
        ladder, _escalation_profile = self._build_ladder_and_escalation_profile(available)
        _escalation_abandoned: list[_AbandonedEscalation] = []

        no_ocr_provider_pages: set[int] = set()
        if not ladder and ocr_pages:
            logger.warning("agentic: no OCR providers available; OCR pages left unprocessed")
            if not self.config.quiet:
                console.print("  [red]No OCR providers available[/red]")
            no_ocr_provider_pages = set(ocr_pages)
            for page_num in native_fallback_pages:
                ps = state.pages[page_num]
                if self._page_has_tables(page_num, ps):
                    ps.native_table_structure_failed = True
                    # #1266 merge gate: with no model reading this page takes the D3 floor
                    # (with a detector box) or the box-less route (without one); both may ship
                    # a marker that says "see image", so render the page image here for every
                    # stamped page (round 3, Fable P1: the box-less route had none).
                    if not getattr(ps, "d3_floor_png_ref", ""):
                        _, _providerless_figs = self._doc_and_figures_dir(
                            state.handle.path, output_dir
                        )
                        ps.d3_floor_png_ref = self._render_d3_floor_png(
                            state.handle.path, page_num, _providerless_figs
                        )
                fallback = PageOutput(
                    page_num=page_num,
                    text=ps.native_text or "",
                    status=PageStatus.WARNING,
                    engine="native",
                    failure_mode=FailureMode.MODEL_UNAVAILABLE,
                    error="no OCR providers available; native text used as fallback",
                    audit_passed=False,
                    cost_usd=0.0,
                )
                ps.attempts.append(fallback)
                ps.best_output = fallback

        # Snapshot the ladder for manifest provenance (B3).
        # Gated as the lane itself is (``_equation_region_lane_enabled``): a native-only run
        # reads no equation, so its trace must say NOT_APPLICABLE and not "lane on, none found".
        state.equation_lane_enabled = bool(
            self.config.agentic
            and not self.config.native_only
            and (
                self.config.equation_region_lane
                or (self.config.recover_clean_equations and self.config.detect_equations)
            )
        )
        state.agentic_ladder = [
            {
                "provider_id": p.id,
                "model": p.model,
                "backend": p.backend,
                "cost_per_page_usd": p.cost_per_page_usd,
                "tier": p.tier,
            }
            for p in ladder
        ]

        # Judge provenance (B3) is recorded INSIDE _build_page_judge, from the
        # judge it actually built — not from _resolve_judge_model, which reports
        # what was wanted rather than what ran (#133).
        _inner_judge = self._build_page_judge(state)

        # No override arm here: PipelineConfig never declared
        # `agentic_provider_timeout`, so this always resolved to the
        # calibrated defaults on every shipped run (#840). Do not re-add a
        # getattr override without a field on PipelineConfig backing it.
        provider_timeout = DEFAULT_PROVIDER_TIMEOUTS

        # #1128/#1135: ``_build_page_judge`` wraps the model leaf. A replacement
        # that omitted the leaf adapter still gets a deadline (tests; the
        # ``se_inside_deadline`` mutant). Do not wrap again when the leaf
        # adapter is already in the chain — that would put local evidence
        # back inside the deadline.
        judge = (
            _inner_judge
            if self._judge_chain_has_leaf_deadline(_inner_judge)
            else self._TimeoutJudge(
                _inner_judge,
                self._page_judge_leaf_timeout_sec(),
                owner=self,
                on_timeout=lambda page_num: self._judge_circuit_breaker(state, page_num),
            )
        )

        if not self.config.quiet:
            ladder_str = " -> ".join(f"{p.engine.value}(${p.cost_per_page_usd:g})" for p in ladder)
            console.print(f"  ladder: {ladder_str}")

        def run_provider(profile: ProviderProfile, page_num: int) -> PageOutput:
            # GH-172: bound the underlying CLI subprocess by the SAME soft
            # deadline route_page's own ThreadPoolExecutor timeout uses for
            # this engine, instead of leaving it at the whole-document
            # config.timeout. A wedged CLI used to survive up to 1800s after
            # route_page had already abandoned its wrapper thread and moved
            # on; now the subprocess itself is killed at the reported bound.
            outs = self._run_engine_on_pages(
                state,
                [page_num],
                native_fallback_pages,
                profile.engine,
                "agentic",
                profile=profile,
                subprocess_timeout_sec=(
                    provider_timeout.get(profile.engine) if provider_timeout else None
                ),
            )
            return outs[0]

        def _ingest_candidate(page_num: int, candidate: PageOutput) -> None:
            """#635 Stage 0 at the candidate boundary, before the page judge.

            ``route_page`` calls this on every rung's canonicalised candidate,
            and the escalation and crop-repair replacements below call it on
            theirs, so an empty grid derived from one of the page's own charts
            is withheld from the text that is judged, scored, bound, selected
            and persisted -- never from text a verdict was already passed on,
            and never only on the first candidate a page happens to produce.
            Idempotent: a second crossing of the same bytes finds no skeleton
            and records nothing twice.
            """
            self._reconcile_chart_table_grids(state, page_num, candidate)
            self._suppress_chart_table_skeletons(state, page_num, candidate)

        def _timed_route_provider(profile: ProviderProfile, page_num: int) -> PageOutput:
            # Extract is a child of route only for the OCR ladder. Escalation
            # reuses ``run_provider`` untimed so that spend stays under tables.
            clock = self._page_clock
            if clock is None:
                return run_provider(profile, page_num)
            with clock.span("extract"):
                return run_provider(profile, page_num)

        # -- Lazy doc-scoped table extractor (P5) -------------------------------
        # Crop rereads are an escalation tool, so resolving a model or probing a
        # reader at document setup would make an otherwise clean document pay for
        # unused work.  The initialized latch also memoizes fail-open outcomes:
        # a missing model or construction error must not be retried on every page.
        _table_extractor = None
        _table_extractor_initialized = False
        _dual_pass_tables_enabled = (
            bool(self.config.dual_pass_tables or self.config.ocria_table_crops)
            and not self.config.native_only
        )

        def _get_table_extractor():
            nonlocal _table_extractor, _table_extractor_initialized
            if _table_extractor_initialized:
                return _table_extractor
            _table_extractor_initialized = True
            if not _dual_pass_tables_enabled or self.config.native_only:
                return None
            try:
                if self.config.ocria_table_crops:
                    _table_extractor = self._build_ocria_crop_extractor(state)
                    return _table_extractor
                from socr.tables.extract import TableCropExtractor, make_table_reader

                _table_model = self._resolve_crop_vlm_model()
                if not _table_model:
                    return None
                _qwen_family = ("qwen",)
                _crop_timeout = (
                    DEFAULT_PROVIDER_TIMEOUTS.get(EngineType.QWEN, 120.0)
                    if any(_table_model.lower().startswith(p) for p in _qwen_family)
                    else 120.0
                )
                _table_extractor = TableCropExtractor(
                    make_table_reader(
                        backend=self.config.qwen_backend,
                        model=_table_model,
                        timeout=_crop_timeout,
                        vllm_url=self.config.qwen_vllm_url,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "agentic: table extractor unavailable (%s); skipping signal rereads", exc
                )
            return _table_extractor

        # -- Doc-scoped table judge ladder rungs (GH-353 TICKET-B1) -------------
        # Constructed once per document, injected into every page's gate call.
        # [] when the flag is off or strict_local forbids the (cloud-only)
        # rungs; the gate reads an empty list as "fail open to UNVERIFIED".
        _table_judge_rungs = self._build_table_judge_rungs()

        def _judge_paid_reading_tables(page_num: int, ps: PageState, out: PageOutput) -> None:
            """The table checks of the page loop, run on a candidate reading (#1361): the ladder
            gate, then the native-contradiction withhold that follows it in the loop."""
            self._run_table_judge_gate(state, page_num, ps, out, _table_judge_rungs)
            self._withhold_contradicted_unverified_tables(state, page_num, ps, out)

        # -- Doc-scoped equation flags -------------------------------------------
        _detect_eq = bool(self.config.detect_equations)
        _recover_eq = self._clean_equation_recovery_enabled()

        # -- Doc-scoped write-through blob cache ---------------------------------
        _page_blob_store: object = None
        try:
            from ocr_output_contract import doc_dir_for, relative_key

            from socr.core.cache import BlobStore

            pdf_path = state.handle.path
            scan_root = self._scan_root or pdf_path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(pdf_path, scan_root))
            _page_blob_store = BlobStore(doc_dir / "cache")
        except Exception as exc:
            logger.debug("write-through blob store unavailable: %s", exc)

        # -- Document-level cascade-halt latch -----------------------------------
        backend_degraded: bool = False
        # Track whether any page was processed for console summary.
        halt_reason: str = ""

        # -- PP-7: doc-scoped chart-lane figures directory -----------------------
        # Pre-compute figures_dir once so chart-lane PNG saves have a consistent
        # location alongside the rest of the document outputs.  Falls back to a
        # sibling ``figures/`` directory next to the PDF when the contract is not
        # available (unit-test / partial-pipeline scenario).
        _agentic_doc_dir, _chart_figures_dir = self._doc_and_figures_dir(
            state.handle.path, output_dir
        )
        # #1155: the floor renders chart crops when it replaces a whole-page marker,
        # and it runs in ``core.manifest`` with only the DocumentState in hand. Record
        # the directory the loop just computed, once, rather than deriving it twice.
        state.figures_dir = _chart_figures_dir

        # -- --retry-failed-pages ---------------------------------------------------
        # The loop walks every page once; then, lazily (after that pass, so the
        # failures are known), each page the OCR ladder handled and that failed is
        # walked once more, with the ladder reversed. The page is redone inside its
        # own document, so every document-level signal it reads is unchanged. Its
        # state is reset to what it was before its first attempt; the first
        # attempt's audit events move into ``PageState.page_retry``, and its spend
        # stays on the page.
        _retry_failed = bool(self.config.retry_failed_pages)
        _routed_pages: set[int] = set()
        _before_page: dict[int, tuple[PageState, int]] = {}
        _retried_pages: list[int] = []
        # #1253 B3: per page handed to the model retry, the plan that was dropped and the
        # flags the refusal overwrote. Kept here, not on PageState: a --retry-failed-pages
        # reset restores the page to before its first attempt and would lose both.
        _retry_plans_kept: dict[int, NativeTableFirstWork] = {}
        _retry_prior_flags: dict[int, dict] = {}

        def _pages_in_order():
            nonlocal ladder
            for _pn in sorted(state.pages):
                if _retry_failed:
                    _before_page[_pn] = (copy.deepcopy(state.pages[_pn]), len(state.events))
                yield _pn
            if not _retry_failed or backend_degraded or not ladder:
                return
            failed = self._failed_pages(state, _routed_pages)
            # #1361: a page the paid-after-withhold lane already called the paid reader for is not
            # sent to it again: the reversed ladder would route that same reader first.
            failed = {
                _pn: _rec for _pn, _rec in failed.items() if not self._paid_lane_called(state, _pn)
            }
            if not failed:
                return
            ladder = list(reversed(ladder))
            if not self.config.quiet:
                console.print(
                    f"  retrying {len(failed)} failed page(s) "
                    f"{', '.join(str(p) for p in failed)}; ladder: "
                    + " -> ".join(p.engine.value for p in ladder)
                )
            # Collected for every failed page BEFORE any reset removes events: a removal
            # shifts the list, so a later page's start offset would no longer hold.
            first_events = {
                _pn: [
                    ev
                    for ev in state.events[_before_page[_pn][1] :]
                    if getattr(ev, "page_num", None) == _pn
                ]
                for _pn in failed
            }
            for _pn, _record in failed.items():
                if backend_degraded:  # a retry wedged the backend: reset no further page
                    return
                self._reset_page_for_retry(
                    state, _pn, _before_page[_pn][0], first_events[_pn], _record, ladder
                )
                _retried_pages.append(_pn)
                yield _pn

        # ====================================================================
        # ONE fused loop over ALL pages in page order (native AND ocr).
        # Native-trusted pages are finalized in-place; OCR pages go through
        # route_page.  Every page gets a provisional fragment + sidecar flush
        # at the end of its lifecycle (salvage-only; authoritative bytes come
        # from _rewrite_all_fragments at assemble time — fork A).
        # ====================================================================
        for page_num in _pages_in_order():
            ps = state.pages[page_num]
            is_native = self._is_agentic_trusted_native(page_num, ps)
            _route_table_signal = False
            _winning_profile: ProviderProfile | None = ladder[0] if ladder else None

            # Cascade halt guard (top-of-loop): once the backend has degraded
            # (previously timed out AND failed the health probe), halt for ALL
            # subsequent pages — native OR OCR.  No page after the wedge may be
            # processed or flushed; saving pages 0..N-1 is the invariant.
            if backend_degraded:
                if not self.config.quiet:
                    console.print(
                        f"  [red]p{page_num}: backend degraded — halting "
                        "(PARTIAL_SAVE_VLM_TIMEOUT)[/red]"
                    )
                # GH-995: every page from here on was never processed. Mark it so it
                # ships demoted and non-terminal; a resumed page (restored by the
                # pre-pass) and an unloadable one already carry their own truth.
                # The pre-pass covers OCR pages only: a trusted-native page past the
                # halt is flagged even if an earlier run left it terminal, because THIS
                # run never restored or processed it. Conservative: it is redone on
                # the next run, which is cheap for native text.
                for _skipped in sorted(state.pages):
                    if (
                        _skipped >= page_num
                        and _skipped not in resumed_pages
                        and _skipped not in unloadable_pages
                    ):
                        state.pages[_skipped].not_processed_after_halt = True
                break

            # #881: a page MuPDF could not load is failed HERE, before the resume
            # gate and every lane. It is never skipped as terminal (the ledger only
            # accepts SUCCESS, and this page is ERROR), so a re-run retries it.
            if page_num in unloadable_pages:
                self._fail_unloadable_page(state, page_num, ps, output_dir)
                continue

            # ----------------------------------------------------------------
            # PP-5: per-page resume gate (INNER ledger; doc-level RootIndex gate
            # stays the outer all-or-nothing fast path).  Before doing ANY work
            # on page N, consult the ledger: if a TERMINAL sidecar
            # (``pages/NNN.json`` terminal=true) AND its fragment
            # (``pages/NNN.md``) exist, parse, and the per-page run fingerprint
            # MATCHES this run's fingerprint, load that fragment as the page's
            # result and SKIP OCR for page N.  This is what makes a re-run after
            # a crash reprocess ONLY the pages that were not yet terminal.
            #
            # CONSERVATIVE (load-bearing): _load_terminal_page returns None on
            # ANY doubt — missing / partial / corrupt sidecar, terminal=false,
            # fingerprint mismatch, unreadable fragment — and the page falls
            # through to normal processing.  Reprocessing a done page is wasteful
            # but safe; skipping an unfinished page is silent data loss and must
            # never happen.  A resumed page is NOT re-flushed here: its terminal
            # sidecar + fragment already on disk are authoritative, and the
            # assemble-time _rewrite_all_fragments rewrites every fragment from
            # the final text regardless.
            #
            # OCR pages already resumed by the provider-independent PRE-PASS above
            # are skipped here so they are not restored (and cost-counted) twice.
            if page_num in resumed_pages:
                continue
            resumed = self._load_terminal_page(state, page_num, output_dir)
            if resumed is not None:
                self._restore_terminal_page_state(state, page_num, resumed, output_dir)
                if not self.config.quiet:
                    console.print(f"  p{page_num}: [dim]resumed (terminal ledger hit)[/dim]")
                continue

            # GH-1001: re-running a halted document with no provider cannot finish the
            # pages the halt left behind. Whatever lane takes a page here (OCR, native,
            # chart, equation, math), nothing a model would add ran on it, and it was not
            # restored from the ledger above: it stays flagged so the latch survives.
            if state.prior_halt_pending and not ladder:
                ps.not_processed_after_halt = True

            clock = _PageStageClock()
            self._page_clock = clock
            try:
                # GH-917 / GH-916: a CELLS plan is repaired HERE so that a re-plan which
                # DEFERs (gate fault, plumbing fault, ordinary DEFER) can still reach
                # route_page. The ship gate is DEFER-only: it must never become a
                # REFUSE through the repair path.
                if (
                    page_num in native_table_plans
                    and native_table_plans[page_num].plan.action == "cells"
                    and not is_native
                    and page_num not in math_recovery_pages
                    and page_num not in chart_winner_pages
                    and page_num not in equation_lane_pages
                ):
                    with clock.span("tables"):
                        _cell_md, _replan = self._repair_native_table_cells(
                            state, page_num, ps, native_table_plans[page_num].plan
                        )
                    if _cell_md is not None:
                        native_cell_repairs[page_num] = _cell_md
                    elif (
                        ladder
                        and (_replan is None or _replan.action == "refuse")
                        and (_replan.reason if _replan is not None else CELL_MISMATCH_REASON)
                        in MODEL_RETRY_REFUSAL_REASONS
                    ):
                        # #1253 B3: the repair could not confirm the cells, or the spliced
                        # grid re-plans to a REFUSE the allowlist names: the page is a
                        # refusal like any other, so the retry below takes it. The plan is
                        # replaced only when a provider exists; without one the page keeps
                        # the plan it had and ends as it did before.
                        _cells_work = native_table_plans[page_num]
                        native_table_plans[page_num] = dataclasses.replace(
                            _cells_work,
                            plan=_replan
                            if _replan is not None
                            else NativeTablePlan(REFUSE, reason=CELL_MISMATCH_REASON),
                        )
                    elif _replan is not None and _replan.action == "refuse":
                        # Non-retryable refusal from cell repair (e.g. budget skip):
                        # keep the exact refusal reason on the plan so
                        # _refuse_native_table_first surfaces it without escalating
                        # to whole-page model OCR.
                        _cells_work = native_table_plans[page_num]
                        native_table_plans[page_num] = dataclasses.replace(
                            _cells_work,
                            plan=_replan,
                        )
                    elif _replan is not None and _replan.action == "defer":
                        self._record_native_ship_gate(state, page_num, _replan)
                        del native_table_plans[page_num]
                        if not ladder:
                            # Same outcome an upright DEFER has at plan time with no
                            # provider: native text as the fallback, never a REFUSE.
                            no_ocr_provider_pages.add(page_num)
                            if ps.best_output is None:
                                if self._page_has_tables(page_num, ps):
                                    ps.native_table_structure_failed = True
                                _fallback = PageOutput(
                                    page_num=page_num,
                                    text=ps.native_text or "",
                                    status=PageStatus.WARNING,
                                    engine="native",
                                    failure_mode=FailureMode.MODEL_UNAVAILABLE,
                                    error="no OCR providers available; native text used as fallback",
                                    audit_passed=False,
                                    cost_usd=0.0,
                                )
                                ps.attempts.append(_fallback)
                                ps.best_output = _fallback
                # #1253 B3: a REFUSED native grid whose refusal reason is on the retry
                # allowlist gets one model attempt instead of going straight to the
                # failed-table marker. The refusal bookkeeping runs FIRST and unchanged
                # (``_refuse_native_table_first``: ``native_table_structure_failed`` /
                # ``native_table_unverifiable``, the floor PNG, the native attempt, the
                # ``native_table_cell_unresolved`` event). Those flags are what keep a model
                # attempt that is not accepted from routing to NATIVE_FALLBACK and shipping
                # the refused grid. The plan is then dropped so the page takes the
                # whole-page route below, like a DEFER, with every downstream table check.
                # An empty ladder never gets here: with no provider nothing changes.
                if (
                    page_num in _retried_pages
                    and page_num not in native_table_plans
                    and page_num in _retry_plans_kept
                ):
                    # --retry-failed-pages: the reset restored the page to before its first
                    # attempt, and that attempt had dropped the plan. The second pass is the
                    # same page under the same refusal, so it gets the same plan and the same
                    # bookkeeping; without them a rejected grid ships through #262.
                    native_table_plans[page_num] = _retry_plans_kept[page_num]
                _retry_work = native_table_plans.get(page_num)
                if (
                    _retry_work is not None
                    and _retry_work.plan.action == "refuse"
                    and _retry_work.plan.reason in MODEL_RETRY_REFUSAL_REASONS
                    and ladder
                    and not is_native
                    and page_num not in blank_pages
                    and page_num not in math_recovery_pages
                    and page_num not in chart_winner_pages
                    and page_num not in equation_lane_pages
                    and page_num not in no_ocr_provider_pages
                ):
                    # What the refusal is about to set, so an ACCEPTED model reading can put
                    # the page back where a page that was never refused stands (as
                    # ``_crop_repair`` does): the refusal is the floor for a reading that is
                    # NOT accepted, not a verdict on one that is.
                    _retry_prior_flags[page_num] = {
                        "native_table_structure_failed": ps.native_table_structure_failed,
                        "native_table_unverifiable": ps.native_table_unverifiable,
                        "native_table_unverifiable_ordinals": list(
                            getattr(ps, "native_table_unverifiable_ordinals", []) or []
                        ),
                        "d3_floor_png_ref": getattr(ps, "d3_floor_png_ref", ""),
                    }
                    with clock.span("tables"):
                        self._refuse_native_table_first(
                            state, page_num, ps, _retry_work.plan, _chart_figures_dir
                        )
                    ps.native_table_model_retry = _retry_work.plan.reason
                    _retry_plans_kept[page_num] = _retry_work
                    del native_table_plans[page_num]
                # #1100: no text and no ink — ship the note, never a model.
                if page_num in blank_pages:
                    with clock.span("extract"):
                        self._agentic_blank_page(state, page_num, ps)
                # GH-271: region-only corrupt-equation lane. It owns the page before
                # whole-page OCR and keeps surrounding native prose untouched.
                elif page_num in math_recovery_pages:
                    with clock.span("equations"):
                        self._agentic_math_recovery_page(
                            state, page_num, ps, output_dir, chart_winner_pages, _chart_figures_dir
                        )
                # PP-7: Chart-asset lane — intercept before the native-bypass branch.
                # A born-digital native page that carries vector chart marks (or an
                # embedded raster image) routes here instead of shipping as raw word-
                # salad prose.  B1 representation: native prose retained + chart PNG
                # ref embedded + explicit audit flag.  Force PNG even when --save-
                # figures is off (chart PNGs are mandatory preservation artifacts).
                elif page_num in chart_winner_pages:
                    with clock.span("figures"):
                        self._agentic_chart_asset_page(state, page_num, ps, _chart_figures_dir)
                # P4-R: region-scoped equation lane. It sits AFTER the corrupt-math
                # and chart lanes and BEFORE plain native, so a page those two own
                # keeps its existing route. The lane's floor is the plain-native
                # output it builds first, which is why it is safe here: with no
                # provider, no region, or a refused reading it ships exactly what
                # the `elif is_native` branch below would have shipped.
                elif page_num in equation_lane_pages:
                    with clock.span("equations"):
                        self._agentic_equation_region_page(
                            state, page_num, ps, output_dir, available
                        )
                    equation_lane_handled.add(page_num)
                elif page_num in no_ocr_provider_pages:
                    with clock.span("route"):
                        self._agentic_no_provider_page(page_num, ps)
                elif is_native:
                    with clock.span("extract"):
                        self._agentic_native_page(state, page_num, ps)
                elif page_num in native_table_plans:
                    with clock.span("tables"):
                        self._apply_native_table_first(
                            state,
                            page_num,
                            ps,
                            native_table_plans[page_num],
                            _chart_figures_dir,
                            cell_repair=native_cell_repairs.get(page_num),
                        )
                else:
                    _route_span = clock.span("route")
                    _route_span.__enter__()
                    try:
                        # Route OCR page through the cost ladder.
                        remaining = None
                        if self.config.cost_budget > 0:
                            total_cost = state.total_cost
                            # An unmetered earlier call makes remaining paid budget
                            # unknowable. Fail closed by admitting only free rungs; an
                            # unknown subtotal must never be treated as zero spend.
                            remaining = (
                                0.0
                                if total_cost is None
                                else max(self.config.cost_budget - total_cost, 0.0)
                            )
                        _routed_pages.add(page_num)
                        # #1013: a candidate the judge timed out on last run is re-judged
                        # first; only an accepting verdict skips the ladder.
                        decision = self._rejudge_kept_candidate(
                            state, page_num, output_dir, ladder, judge
                        )
                        if decision is None:
                            _assessment_pages = (
                                self._last_assessment.pages
                                if self._last_assessment is not None
                                else None
                            ) or []
                            _pa = next(
                                (p for p in _assessment_pages if p.page_num == page_num),
                                None,
                            )
                            decision = route_page(
                                page_num,
                                ladder,
                                _timed_route_provider,
                                judge,
                                remaining_budget=remaining,
                                provider_timeout=provider_timeout,
                                on_candidate=_ingest_candidate,
                                sparse_signals=sparse_signals_from_page_assessment(_pa),
                                audit_min_words=self.config.audit_min_words,
                            )
                        _route_table_signal = self._route_page_table_escalation_signal(
                            decision, ladder
                        )
                        # #1048 / #1124 / #1125: a later accept lifts the floor
                        # only when it carries a table the check passed; else
                        # promote a marked earlier candidate the inner page
                        # judge accepts, or keep the fail-closed floor.
                        _unchecked_table_attempt = (
                            None
                            if ps.is_born_digital
                            else settle_scanned_table_decision(
                                decision, inner=_promotion_inner_judge(judge)
                            )
                        )
                        if isinstance(decision.floor_lift, dict):
                            # #1359: say that the floor was lifted and on what evidence.
                            from socr.core.audit_log import AuditEvent as _LiftEvent

                            state.events.append(
                                _LiftEvent(
                                    page_num=page_num,
                                    kind="paid_reading_lifted_floor",
                                    engine=decision.final_output.engine,
                                    detail=(
                                        "a table-free paid reading kept every token of the "
                                        "disputed table that the page evidence can speak to"
                                    ),
                                    data=decision.floor_lift,
                                )
                            )
                        # The profile whose reading won. Needed to re-judge a candidate
                        # produced after routing (crop reread) through the same judge
                        # with the same provider context.
                        for _att in decision.attempts:
                            if _att.output is decision.final_output:
                                _winning_profile = (
                                    profile_by_id(_att.provider_id) or _winning_profile
                                )
                                break

                        for att in decision.attempts:
                            att.output.cost_usd = att.cost_usd
                            att.output.audit_passed = att.accepted
                            att.output.provider_id = att.provider_id  # B3: agentic provenance
                            # GH-370: ``att.model``/``att.backend`` carry the rung's
                            # REGISTRY identity. The manifest's provenance fields must
                            # carry what executed -- for a vLLM run those differ, and
                            # recording the registry label named a backend that was not
                            # installed on the host.
                            att_profile = profile_by_id(att.provider_id)
                            if att_profile is not None:
                                att.output.provider_backend, att.output.provider_model = (
                                    resolved_provenance(att_profile, self.config)
                                )
                            else:
                                att.output.provider_model = att.model
                                att.output.provider_backend = att.backend
                            att.output.skip_reason = (
                                att.reason if not att.accepted and not att.output.text else ""
                            )  # B3
                            # GH-905: a rung whose CLI/HTTP call FAILED returns an ERROR
                            # PageOutput whose ``error`` holds the cause (e.g. "CLI exited
                            # 1: ... '410 Gone' ..."). The judge only sees "empty/error
                            # output", so that generic string was all the manifest journal
                            # (``reason``) kept, and the cause survived on the console
                            # alone. Fold the provider's own error into the journaled
                            # reason so the failure is durable at the level that already
                            # records why the ladder escalated past this rung.
                            att.output.skip_reason = self._skip_reason_with_provider_error(
                                att.output
                            )
                            # GH-169: keep the judge's verdict for EVERY attempt, not
                            # only the ones whose output was empty. A provider whose
                            # reading the judge refused journaled reason "none", so the
                            # one question the manifest exists to answer -- why did the
                            # ladder escalate past this rung -- had no answer.
                            att.output.judge_reason = att.reason or ""

                            ps.attempts.append(att.output)
                        ps.best_output = decision.final_output
                        if ps.native_table_model_retry and decision.accepted:
                            self._lift_native_table_refusal(
                                ps, page_num, _retry_prior_flags.get(page_num), _chart_figures_dir
                            )

                        # GH-90: scanned-table source-evidence fail-closed floor.
                        _source_ev_attempts = [
                            att
                            for att in decision.attempts
                            if "source_evidence_table" in (att.reason or "")
                        ]
                        _source_ev_rejected = bool(_source_ev_attempts)
                        # #658: reduce over the attempts the source-evidence gate
                        # ACTUALLY ADJUDICATED, and let a contradiction win.
                        #
                        # ``any(no_witness)`` over every attempt was wrong twice
                        # over. It read attempts the gate never saw, and it let
                        # the FIRST reading decide: a page whose first read found
                        # no witness and whose second read got real evidence and
                        # refuted the table was floored as "nothing read this
                        # page", and the terminal rollup then faithfully reported
                        # that the table "was neither corroborated nor
                        # contradicted" about a table a witness had contradicted.
                        # Reader-execution failures are in the no-witness family,
                        # so one transient failed read reaches this inside a
                        # single run, with no install changing.
                        #
                        # Contradiction is the positive signal and is required
                        # explicitly, never inferred from "not no-witness": an
                        # attempt that never reached the gate (timeout, transport
                        # error) carries no source-evidence verdict at all and
                        # must not be counted as a witnessed refutation. With
                        # neither signal present this falls back to the
                        # pre-ticket reading.
                        _source_ev_contradicted = any(
                            att.output.failure_mode in WITNESS_REJECT_MODES
                            for att in _source_ev_attempts
                        )
                        _source_ev_no_witness = not _source_ev_contradicted and any(
                            att.output.failure_mode is FailureMode.NO_WITNESS_BACKEND
                            for att in _source_ev_attempts
                        )
                        # #1048 / #1124: the floor is for a ladder that ended without an
                        # accepted reading carrying a passed table. This is main's own
                        # condition, unchanged.
                        #
                        # #1203 round 3: the WITHHOLD this PR adds is NOT here. Rounds 1
                        # and 2 each put a condition at this point -- upstream of
                        # escalation, the settling and the crop re-judge -- and each round
                        # a reviewer found a path that reached shipping around it (a raised
                        # verifier whose reason is ``table_verifier_error``, so
                        # ``_source_ev_rejected`` stayed False; escalation swapping in an
                        # unjudged table scored against the SUSPECT LAYER; the settling
                        # promoting an unconfirmed rung over a confirmed one). There is now
                        # ONE gate, on the table about to ship:
                        # ``_withhold_unconfirmed_table``, called just before the page is
                        # finalised. See ``denylist-safety-lanes-leak-every-round``.
                        if _source_ev_rejected and not ps.is_born_digital and not decision.accepted:
                            _floor_records = [
                                (
                                    att.reason or "",
                                    getattr(att.output, "table_disputed", "") or "",
                                    att.output.failure_mode,
                                )
                                for att in _source_ev_attempts
                            ]
                            self._apply_scanned_table_floor(
                                ps,
                                state.handle.path,
                                page_num,
                                _chart_figures_dir,
                                no_witness=self._floor_cause_is_no_witness(_floor_records),
                                witness_unverifiable=self._floor_cause_is_witness_unverifiable(
                                    _floor_records
                                ),
                            )
                        if _unchecked_table_attempt is not None and (
                            ps.table_ladder_disposition is None
                        ):
                            _un_out = _unchecked_table_attempt.output
                            # Owner ruling 2026-10-12: a disputed table ships with the
                            # stronger mark. TABLE_REJECTED is the existing "checked and
                            # found wanting" state (warning, audit-failed document, its
                            # own bucket and CLI line); it also stops the later
                            # native-contradiction withhold from touching the page.
                            # Could-not-check is TABLE_UNVERIFIED. The page image the
                            # marks link is the floor's PNG, rendered for both kinds.
                            ps.unchecked_table_kind = (
                                "disputed" if _un_out.table_disputed else "unverified"
                            )
                            ps.unchecked_table_values = _un_out.table_disputed
                            ps.unchecked_table_value_list = list(_un_out.table_disputed_values)
                            ps.table_ladder_disposition = (
                                FailureMode.TABLE_REJECTED
                                if _un_out.table_disputed
                                else FailureMode.TABLE_UNVERIFIED
                            )
                            if _chart_figures_dir is not None and not ps.d3_floor_png_ref:
                                ps.d3_floor_png_ref = self._render_d3_floor_png(
                                    state.handle.path, page_num, _chart_figures_dir
                                )

                        # #263: rotated-shredded floor PNG. The page's native layer is
                        # confetti and the OCR ladder accepted nothing, so the marker
                        # that ships in its place carries the page image -- otherwise a
                        # human has no way to read a caption socr just refused. Render
                        # only when nothing was accepted: an accepted model output wins
                        # in _winning_page_output and the floor never applies.
                        if (
                            getattr(ps, "native_rotated_text_shredded", False)
                            and not decision.accepted
                        ):
                            if _chart_figures_dir is not None:
                                ps.rotated_shred_png_ref = self._render_d3_floor_png(
                                    state.handle.path,
                                    page_num,
                                    _chart_figures_dir,
                                    stem="shredded_rotated_page",
                                    label="Shredded rotated page",
                                )

                        # #1027: invisible-OCR-layer floor PNG. The layer is known garbage
                        # and no model reading was accepted, so the marker that ships in its
                        # place carries the page image. Same render-only-if-nothing-accepted
                        # rule as the shredded floor above.
                        if (
                            getattr(ps, "invisible_text_over_raster", False)
                            and not decision.accepted
                            and _chart_figures_dir is not None
                        ):
                            ps.invisible_scan_png_ref = self._render_d3_floor_png(
                                state.handle.path,
                                page_num,
                                _chart_figures_dir,
                                stem="invisible_scan_page",
                                label="Scanned page with unread invisible OCR layer",
                            )

                        # #1156: the same image for the family the drawing-order detector
                        # found. The marker that ships in place of the earlier OCR layer
                        # has to point at something a reader can check, and this is the
                        # only thing on the page that was never re-read.
                        #
                        # #1203 round 1 (Argon P2b): and ONLY on a page that can reach an
                        # ending which references it. Both readers of
                        # ``prior_ocr_page_png_ref`` -- the #1156 floor (``manifest.py``
                        # ~4578) and the disputed-grid branch (~4766) -- live inside
                        # ``if p.is_born_digital and p.native_text:`` (~4366), so on a page
                        # an early born-digital rejection produced, this render had no
                        # reader at all: one page rasterised and written per page, ~3,960
                        # of them on the Fed run, referenced by nothing.
                        #
                        # Stopped rather than referenced, deliberately. The ending such a
                        # page ships is either its own table floor, which already carries
                        # the page image it rendered itself (``d3_floor_png_ref``), or a
                        # model reading with no marker to hang a link on -- and appending a
                        # link there would change the shipped bytes of every one of those
                        # pages, which is a shipping decision and not this round's.
                        if (
                            getattr(ps, "prior_ocr_layer", False)
                            and getattr(ps, "is_born_digital", False)
                            and not getattr(ps, "invisible_text_over_raster", False)
                            and not decision.accepted
                            and _chart_figures_dir is not None
                        ):
                            ps.prior_ocr_page_png_ref = self._render_d3_floor_png(
                                state.handle.path,
                                page_num,
                                _chart_figures_dir,
                                stem="prior_ocr_layer_page",
                                label="Scanned page carrying an earlier, unchecked OCR layer",
                            )

                        # Provenance guard: when the judge rejected ALL ladder rungs for a
                        # born-digital table page or a page where table structure failed,
                        # mark the page so _assemble_result treats any native-text fallback as
                        # audit-failed.
                        if not decision.accepted and (
                            self._page_has_tables(page_num, ps)
                            or any(
                                getattr(e, "kind", None) == "table_structure_failed"
                                for e in state.events
                                if getattr(e, "page_num", None) == page_num
                            )
                        ):
                            ps.native_table_structure_failed = True
                            # TR-2: render chart region PNG crops and update placeholder
                            # paths in ps.native_text so strip_phantom_images (called in
                            # _phase_assemble with output_dir=doc_dir) finds the files.
                            # If ps.native_text contains no chart region placeholders this
                            # is a no-op; on render failure it returns native_text unchanged
                            # (fail-open: placeholder is stripped as before).
                            if ps.native_text and _chart_figures_dir is not None:
                                ps.native_text = self._render_chart_region_pngs(
                                    state.handle.path,
                                    page_num,
                                    ps.native_text,
                                    _chart_figures_dir,
                                )
                            # TR-3 / GH-200: D3 fail-closed floor PNG.  When the per-region
                            # verifier also hard-failed (native_table_unverifiable=True) OR
                            # header attribution found a destroyed header band
                            # (native_table_header_unattributed=True -- TR-3 is blind to
                            # header loss by construction, see header_attribution.py),
                            # render a full-page PNG so the human can still SEE the table.
                            # The image ref is stored on ps.d3_floor_png_ref and picked up
                            # by _winning_page_output (manifest.py) when assembling the
                            # final failed-table marker text. Without this widening the
                            # D3 floor would ship a bare marker with no image on a
                            # header-only defect -- still fail-closed, but a human
                            # cannot see the table (see manifest.py:_winning_page_output).
                            if (
                                getattr(ps, "native_table_unverifiable", False)
                                or getattr(ps, "native_table_header_unattributed", False)
                            ) and _chart_figures_dir is not None:
                                ps.d3_floor_png_ref = self._render_d3_floor_png(
                                    state.handle.path,
                                    page_num,
                                    _chart_figures_dir,
                                )

                            # P2 / GH-317: structure-class fail-closed floor PNG. When
                            # no attempt authored a usable grid on a born-digital table
                            # page, render a full-page PNG so the fail-closed floor can
                            # reference the image instead of shipping the unverified native grid.
                            from socr.core.manifest import structure_class_floor_applies

                            if (
                                structure_class_floor_applies(ps)
                                and _chart_figures_dir is not None
                                and not getattr(ps, "d3_floor_png_ref", "")
                            ):
                                ps.d3_floor_png_ref = self._render_d3_floor_png(
                                    state.handle.path,
                                    page_num,
                                    _chart_figures_dir,
                                    stem="failed_table",
                                    label="Failed table page",
                                )

                        # Record cost so DocumentState.total_cost reflects spend, and
                        # against the PAGE so it survives the sidecar and resume (round 5).
                        state.record_engine_run(
                            EngineResult(
                                document_path=state.handle.path,
                                engine=decision.winning_engine,
                                status=DocumentStatus.SUCCESS
                                if decision.accepted
                                else DocumentStatus.AUDIT_FAILED,
                                cost=decision.total_cost_usd,
                                processing_time=0.0,
                            ),
                            page_nums=[page_num],
                        )

                        if not self.config.quiet:
                            tag = "accepted" if decision.accepted else "best-effort"
                            console.print(
                                f"  p{page_num}: {decision.winning_engine} "
                                f"[{tag}, {len(decision.attempts)} tr, ${decision.total_cost_usd:.4f}]"
                            )

                        # Cascade-halt check: did any attempt time out, and is the
                        # backend now unresponsive?  Use PP-0's probe_ollama_idle.
                        #
                        # #987: a page-JUDGE timeout (typed outcome) does NOT arm this
                        # probe any more -- ``_attempts_show_timeout`` skips those
                        # attempts; a wedged judge is the judge circuit breaker's
                        # concern. Only an OCR-rung (provider) timeout arms it.
                        # What follows is the #713 round 3 history, kept for the
                        # reason-text lesson it records:
                        #
                        # #713 round 3 (Astra P2): the JUDGE half of this trigger
                        # used to read the TYPED outcome, not the reason text. The
                        # deadline adapter used to re-raise an inner timeout
                        # UNCHANGED, so a judge raising builtin
                        # ``TimeoutError("timed out")`` recorded reason "judge
                        # raised: timed out" -- no contiguous "timeout" -- the
                        # probe was never armed, and a wedged backend went
                        # unnoticed on exactly the pages this ticket is about.
                        # The adapter now WRAPS that case too, so both timeout
                        # branches read alike; the typed field is nonetheless the
                        # authority here, and no exception's wording is
                        # load-bearing any more.
                        #
                        # The substring scan stays for the PROVIDER half: a
                        # provider timeout is recorded on the attempt's reason
                        # and has no typed field of its own.
                        #
                        # #227: ``_attempts_show_timeout`` answers "did anything
                        # on this page time out", not "did this page fail" --
                        # its own docstring says so. A page whose first rung
                        # timed out and whose later rung was ACCEPTED must not
                        # arm the halt: ``decision.accepted`` is the ladder's
                        # own verdict on this exact page (agentic.py's
                        # ``PageDecision(..., accepted=True)`` is only returned
                        # once a rung's ``decision.accept`` fires), so gating on
                        # it here reuses the outcome the ladder already computed
                        # rather than re-deriving it from the attempt list. A
                        # page that timed out and was never accepted still arms
                        # the halt exactly as before.
                        _had_timeout = self._attempts_show_timeout(decision.attempts)
                        if (
                            _had_timeout
                            and not decision.accepted
                            and not self._probe_backend_idle()
                        ):
                            backend_degraded = True
                            halt_reason = "PARTIAL_SAVE_VLM_TIMEOUT"
                            from socr.core.audit_log import AuditEvent

                            state.events.append(
                                AuditEvent(
                                    page_num=page_num,
                                    kind="partial_save_vlm_timeout",
                                    engine="",
                                    detail=(
                                        f"backend unresponsive after timeout on p{page_num}; "
                                        "halting — pages processed so far are saved"
                                    ),
                                )
                            )
                            if not self.config.quiet:
                                console.print(
                                    f"  [red]p{page_num}: VLM backend unresponsive after timeout; "
                                    "halting document (PARTIAL_SAVE_VLM_TIMEOUT)[/red]"
                                )
                            # Fall through to flush this page's output, then break at
                            # the top of the next iteration.
                        elif _had_timeout and decision.accepted:
                            ladder = self._exclude_wedged_local_rungs(
                                state, page_num, decision, ladder
                            )

                    finally:
                        _route_span.__exit__(None, None, None)
                # ----------------------------------------------------------------
                # Per-page lifecycle (runs for EVERY page that has best_output).
                # ----------------------------------------------------------------
                # #688 round 2. The native reading is a candidate too: it is
                # what ``manifest._winning_page_output`` ships when nothing
                # wins, and what D3's regional floor splices around. It is
                # canonicalised at ingestion (``state.apply_born_digital``);
                # re-cross the boundary here because later per-page work
                # rewrites it in place (the chart-region PNG rehoming above).
                # Idempotent, so this is a byte-for-byte no-op unless it was
                # actually rewritten -- and this runs BEFORE the
                # ``best_output`` gate, because a page with no winner is
                # exactly the fallback page that must not be skipped.
                #
                # #719: route through the SAME identity-aware helper ingestion
                # uses (``state.canonical_native_text``), not a bare
                # ``canonicalize_table_labels`` call. A one-sided rewrite here
                # would leave ``native_table_region_identities`` keyed to the
                # PRE-rewrite bytes, so D3's regional splice (which matches
                # those identities 1:1 against the page's parsed blocks) would
                # fail every region and drop a healthy sibling table -- the
                # same one-sided-rewrite shape that caused the round-3 D3
                # content loss this file's #688 tests guard against.
                if ps.native_text:
                    _native_canonical, _native_identities = canonical_native_text(
                        ps.native_text, ps.native_table_region_identities
                    )
                    if _native_canonical != ps.native_text:
                        if ps.native_text_raw is None:
                            ps.native_text_raw = ps.native_text
                        ps.native_text = _native_canonical
                        ps.native_table_region_identities = _native_identities

                bo = ps.best_output
                if bo is None:
                    continue

                # #688 backstop. Every routed candidate already crossed the
                # boundary in ``route_page``; a page that reached here by any
                # other door (the native lane, the chart/math lanes, a ledger
                # restore) crosses it here, before table scoring, the crop
                # reread, escalation, ``_run_table_judge_gate``'s
                # ``prepare_table_witnesses`` / binding / adjudication, and the
                # per-page flush. Idempotent, so for a routed page this is a
                # no-op that leaves the object byte-identical.
                canonicalize_candidate(bo)

                # #635 Stage 0 backstop, on the same contract as #688's above.
                # The withholding itself happens at CANDIDATE INGESTION -- the
                # ``on_candidate`` boundary inside ``route_page``, before the
                # page judge assesses the candidate, and again on the escalation
                # and crop-repair replacements. This crossing exists for a page
                # that reached here by another door (the native lane, a ledger
                # restore) and is a byte-identical no-op for a routed one.
                # Deliberately NOT in ``reconcile_chart_region_refs``, whose
                # contract is to place crops against model-authored text without
                # rewriting it; #189 then reconciles over these bytes, so the
                # fragments, the stitched document and the sidecar agree.
                with clock.span("tables"):
                    self._reconcile_chart_table_grids(state, page_num, bo)
                    self._suppress_chart_table_skeletons(state, page_num, bo)

                # #123 TICKET-C2 scoring is NOT gated on the P5 signal: it must reach
                # every page it reached before this branch, because it is the only
                # surface `table_not_scorable` and `table_unexplained_lanes` ever get.
                # That set is "a page with tables" (the old TICKET-C2 arm) UNION "a
                # page the GH-96 lane would have scored itself" (the old escalation
                # arm, which never gated on has_tables) -- native-bypass and
                # chart-asset table pages included.
                # GH-855: this UNION is deliberately gated on the lane being
                # CONFIGURED (``_escalation_profile is not None``), not on it being
                # HEALTHY. GH-851: health is now decided per page inside
                # ``_escalate_table_page`` from whether a previously abandoned call
                # is still outstanding (``_escalation_abandoned``), so there is no
                # document-scoped latch left to couple to; scoring stays
                # observation-only (state.events only).
                _lane_live = _escalation_profile is not None
                _lane_configured = _escalation_profile is not None
                _score_table_signal = False
                with clock.span("tables"):
                    if bo.text and (
                        self._page_has_tables(page_num, ps)
                        or (_lane_configured and bo.engine != "chart_asset")
                    ):
                        _score_table_signal = bool(
                            self._surface_table_scoring(state, page_num, ps, bo)
                        )

                # P5: the crop reread is an escalation tool fired by a signal, never a
                # trunk pass over every accepted table page.  Route evidence (a native
                # verifier rejection that forced another rung, or an exhausted ladder)
                # joins the score HERE and only here: it is evidence that the page is
                # worth a bounded second look, but it is not evidence that a paid
                # provider re-read could be kept, which is what GH-96 below needs.
                _crop_changed_text = False
                with clock.span("tables"):
                    if (
                        _dual_pass_tables_enabled
                        and (_score_table_signal or _route_table_signal)
                        and not is_native
                        and page_num not in native_table_plans
                        and bo.text
                        and bo.engine != "chart_asset"
                        and self._page_has_tables(page_num, ps)
                    ):
                        # A failed/missing extractor is fail-open and memoized by the
                        # document-scoped getter above.
                        _table_extractor = _get_table_extractor()
                        if _table_extractor is not None:
                            _accepted_text = bo.text
                            try:
                                from socr.core.pdf import open_pdf
                                from socr.tables import locate_tables

                                with open_pdf(state.handle.path) as _doc:
                                    _boxes = locate_tables(_doc[page_num - 1])
                                if _boxes:
                                    _raw_crops = _table_extractor.extract(
                                        state.handle.path,
                                        page_num,
                                        _boxes,
                                        cascade_probe=True,
                                    )
                                    self._reread_page_tables(
                                        state, page_num, _raw_crops, _table_extractor
                                    )
                            except Exception as exc:
                                logger.warning(
                                    "agentic signal table re-read errored on p%d (%s); keeping text",
                                    page_num,
                                    exc,
                                )
                            bo = ps.best_output or bo
                            # P3 / ruling step 4: the reread's patched text is a NEW
                            # CANDIDATE, not shipped bytes. Run it back through the same
                            # judge before it can replace what the judge already accepted.
                            # Outside the try/except above on purpose: _reread_page_tables
                            # patches bo.text outside its own guard, so a raise there must
                            # still not leave unjudged bytes on the page.
                            bo = self._rejudge_crop_patched_page(
                                state, page_num, ps, bo, _accepted_text, judge, _winning_profile
                            )
                            _crop_changed_text = (bo.text or "") != _accepted_text

                    # GH-96: escalate a table page whose output disagrees with its own
                    # native text layer, keeping the candidate only if exactness measurably
                    # improves. Driven by the SCORE, not by route evidence: an earlier rung
                    # being rejected says nothing about whether `decide_escalation` could
                    # keep a new candidate, and when the incumbent already scores 100% it
                    # provably cannot. Passing the score prevents a second scoring pass and
                    # its duplicate table_not_scorable / table_unexplained_lanes events --
                    # except when the crop reread changed the shipped bytes, where the
                    # stale score describes text that no longer ships and the page is
                    # re-scored on what does.
                    if (
                        _lane_live
                        and bo.text
                        and bo.engine != "chart_asset"
                        and not is_failed_candidate(bo)
                    ):
                        # A page this lane already settled must not be handed
                        # back to a whole-page escalation rung. The cell read,
                        # when there was one, already happened.
                        _needs_escalation: bool | None
                        if page_num in native_table_plans:
                            _needs_escalation = False
                        elif _crop_changed_text:
                            _needs_escalation = None
                        else:
                            _needs_escalation = _score_table_signal
                        _, bo = self._escalate_table_page(
                            state,
                            page_num,
                            ps,
                            bo,
                            _escalation_profile,
                            run_provider,
                            state.handle.path,
                            needs_escalation=_needs_escalation,
                            abandoned=_escalation_abandoned,
                        )

                # GH-36a/36b: per-page equation detect + crop + optional LaTeX
                # sidecar.  Runs ONLY when the flags are on (default-off).  With
                # both flags OFF, the page body is unchanged — output is byte-
                # identical to a non-equation-aware run (AC: "flags OFF → unchanged").
                # P4-R: a page the equation lane already handled has been detected,
                # cropped, read and attached once. Running the legacy block over it
                # would detect and crop the same regions again and append a SECOND
                # sidecar at page end, so it is skipped here.
                if _detect_eq and bo.text and page_num not in equation_lane_handled:
                    with clock.span("equations"):
                        # Determine whether this page has clean equations.
                        _eq_pages_set: set[int] = set()
                        if self._last_assessment:
                            _eq_pages_set = {
                                pa.page_num
                                for pa in self._last_assessment.pages
                                if pa.has_equations
                                and not pa.has_corrupt_math
                                and pa.is_born_digital
                            }
                        if page_num in _eq_pages_set:
                            # GH-36a: detect + crop (model-free, no text change).
                            self._detect_and_crop_equations(state, [page_num], output_dir)
                            # GH-36b: LaTeX sidecar (behind recover_clean_equations flag).
                            if _recover_eq:
                                # GH-157 (cold review #664): pin this call's
                                # scope to the current page explicitly. Without
                                # it, a later page's call would re-examine an
                                # earlier page's already-attached regions --
                                # found via the accumulated state.events -- and
                                # wrongly report that earlier page as missing a
                                # PageOutput, since only THIS page's is passed.
                                self._attach_equation_latex_sidecars(
                                    state, [bo], page_nums=[page_num]
                                )

                # #1030: a scanned page whose invisible layer names a figure ships the page
                # image beside its text (no vector marks on a scan, and the figure extractor
                # skips scanned pages).
                with clock.span("figures"):
                    self._agentic_scanned_figure_page(state, page_num, ps, _chart_figures_dir)

                # GH-86: strip VLM sentinel image refs before provisional flush.
                if _agentic_doc_dir is not None:
                    with clock.span("figures"):
                        self._sanitize_agentic_page_image_refs(
                            state,
                            page_num,
                            bo,
                            _agentic_doc_dir,
                        )

                with clock.span("tables"):
                    # GH-97: truncate degenerate repeated table rows. Runs after table
                    # assembly (unlike OutputNormalizer) and before the flush, so the
                    # fragment, the sidecar and the stitched body all see one text.
                    self._guard_agentic_page_table_repetition(state, page_num, bo, is_native)

                    self._run_native_cell_binding_check(state, page_num, ps, bo)

                    # GH-359 ruling 6: THIS `if` produces content terminals. Assemble
                    # does not re-judge; it only backfills a missing terminal as
                    # UNVERIFIED (completeness). Placed AFTER the repetition guard so
                    # the judged table is the exact text that ships. Runs on native
                    # AND OCR pages alike; the helper itself skips chart_asset pages
                    # (assemble catches residual markdown tables those pages still emit).
                    if self.config.table_judge_ladder:
                        with clock.span("ladder"):
                            self._run_table_judge_gate(state, page_num, ps, bo, _table_judge_rungs)
                            self._withhold_contradicted_unverified_tables(state, page_num, ps, bo)
                            # #1361: a withheld free reading gets one paid reading, checked like
                            # a routed one. Before the floor PNG below, which it may make moot.
                            bo = self._paid_reading_after_table_withhold(
                                state,
                                page_num,
                                ps,
                                bo,
                                ladder=ladder,
                                judge=judge,
                                route_provider=_timed_route_provider,
                                provider_timeout=provider_timeout,
                                on_candidate=_ingest_candidate,
                                table_gate=_judge_paid_reading_tables,
                                doc_dir=_agentic_doc_dir,
                            )
                        # P1 (owner ruling Q2): a withheld page ships a failure marker
                        # in place of the table, so the human's ONLY route back to the
                        # numbers is the page image. Rendered here, right after the
                        # gate, because every other floor's PNG decision is made
                        # earlier in this loop and none of them can see a disposition
                        # the gate has not produced yet. Only when no ref exists: an
                        # earlier floor may already have rendered one for this page.
                        if (
                            ps.table_ladder_disposition is FailureMode.TABLE_WITHHELD
                            and not getattr(ps, "d3_floor_png_ref", "")
                            and _chart_figures_dir is not None
                        ):
                            ps.d3_floor_png_ref = self._render_d3_floor_png(
                                state.handle.path,
                                page_num,
                                _chart_figures_dir,
                                stem="failed_table",
                                label="Failed table page",
                            )

                # GH-318: this page's chart-vs-table routing was never decided --
                # the eligibility detector raised and the page fell through to the
                # non-chart route. Demote the page's STATUS only; ``audit_passed``
                # is the winner-SELECTION flag and flipping it would discard this
                # page's content (manifest.py: the #252 round-1 defect), which is
                # exactly what the fail-soft route of #297 exists to avoid.
                #
                # Deliberate consequence: the resume ledger accepts terminal pages
                # only at SUCCESS, so a WARNING page is re-processed on every resume
                # rather than skipped. That is the correct trade here -- the routing
                # decision is unresolved, so re-deciding it next run is the point --
                # but it does mean a deterministically-failing detector re-runs this
                # page every time.
                if bo is not None and getattr(ps, "chart_asset_detection_failed", False):
                    if bo.status == PageStatus.SUCCESS:
                        bo.status = PageStatus.WARNING

                # #734 Stage B: a cell of this page's chart grid disagreed with
                # the page's own geometry and BOTH readings were withheld, so
                # the body no longer carries a number it used to. That is a
                # content loss and the page says so at status level.
                #
                # Demoted HERE rather than inside the reconciler for the same
                # reason GH-318 is: the reconciler runs at the CANDIDATE
                # boundary, on bytes that may never become the page's winner, so
                # a status set there is an ATTEMPT's status and not the page's.
                # This site runs once per page after selection, which is the
                # only place a page-level demotion means what it says.
                # ``audit_passed`` is untouched:
                # it is the winner-SELECTION flag, and flipping it would make
                # assemble discard this page's text (the #252 defect), turning a
                # withheld cell into a lost page.
                if bo is not None and getattr(ps, "chart_grid_cells_contradicted", 0):
                    if bo.status == PageStatus.SUCCESS:
                        bo.status = PageStatus.WARNING
                    if bo.failure_mode == FailureMode.NONE:
                        bo.failure_mode = FailureMode.CHART_GRID_CONTRADICTED

                # Write-through blob cache (replay-cache continuity) + provisional
                # fragment. Timed as flush. Sidecar write is AFTER finalize so
                # ``timings_s.total`` is the independent page wall, not a value
                # that includes writing itself.
                # #1203 round 3: THE withhold gate, here because here the page's table is
                # final -- routing, the settling, the crop re-judge and escalation have all
                # run, and nothing between this line and the finalize can produce a
                # different table. ``bo`` is re-read from the page state afterwards
                # because the floor demotes the winner in place.
                if self._withhold_unconfirmed_table(state, page_num, ps, _chart_figures_dir):
                    bo = ps.best_output or bo
                    _undone = self._undo_paid_after_table_withhold(
                        state, page_num, ps, "withheld as an unconfirmed scanned table"
                    )
                    if _undone is not None:
                        bo = _undone
                        self._withhold_unconfirmed_table(state, page_num, ps, _chart_figures_dir)
                        bo = ps.best_output or bo

                # #1187: a figure this page's own shipped body NAMES and does not show.
                # Decided HERE, after BOTH table-withholding gates and immediately before the
                # flush, so the body it reads is the body that is about to ship. In round 1 it
                # ran earlier in this loop, before ``_withhold_contradicted_unverified_tables``
                # and ``_withhold_unconfirmed_table`` could replace that body with a
                # withheld-table floor -- leaving a crop and an event recorded for a page that
                # shipped something else (Argon P1-1). One gate on the bytes that are about to
                # ship cannot be bypassed by a step that produces different bytes (#1203's
                # lesson, same loop).
                with clock.span("figures"):
                    self._agentic_unshipped_figure_page(state, page_num, ps, bo, _chart_figures_dir)
                    # #1276: a chart the page draws ships as a picture or is marked, and a model
                    # placeholder is matched one-to-one by a shipped image.
                    self._agentic_figure_presence_page(
                        state, page_num, ps, bo, _chart_figures_dir, doc_dir=_agentic_doc_dir
                    )

                # #1282: a dropped decimal point is restored from the page's own text layer here,
                # on the winning output, so that the finalize below (verdict, marks) and the
                # row-binding check after it all see the repaired bytes once.
                _pre_repair_text = bo.text
                _repairs_committed = False
                with clock.span("tables"):
                    self._repair_dropped_points(state, page_num, ps, bo)

                try:
                    from ocr_output_contract import PAGE_MARKER_RE

                    from socr.core.manifest import (
                        _whole_doc_page_texts,
                        finalized_page_record,
                    )

                    with clock.span("flush"):
                        if _page_blob_store is not None:
                            try:
                                _page_blob_store.put_page(bo)
                            except Exception as exc:
                                logger.debug(
                                    "write-through blob write failed for p%d: %s", page_num, exc
                                )

                        # GH-550: select and finalise ONCE, then hand the same record to
                        # both writers.
                        #
                        # GH-539 made the two agree by calling `finalized_page_record`
                        # for the fragment while `_flush_page_sidecar` called it again.
                        # Same function and same inputs, so they agreed -- but that is a
                        # coincidence maintained by hand, and #549 spent three rounds on
                        # exactly this class: same function, one argument apart; same
                        # guard, different output. A second call is a second chance to
                        # diverge.
                        #
                        # The `structure_class_floor_text` special case goes too: the
                        # floor disposition already lives inside the record, so deriving
                        # it separately was a third path to the same bytes.
                        self._apply_text_coverage(state, page_num, ps, output_dir)
                        _record = finalized_page_record(
                            state, page_num, _whole_doc_page_texts(state)
                        )
                        # #1267: the row-binding check judges the table text that SHIPS, so it
                        # runs here, on the finalized record, after every step that can change
                        # a page's table (reread, crop patch + re-judge, escalation, ladder gate,
                        # both withhold gates, the finalize guards). A demotion changes what the
                        # record says, so the record is taken once more in that case only.
                        if self._run_row_binding_check(state, page_num, ps, bo, _record.output):
                            _undone = self._undo_paid_after_table_withhold(
                                state, page_num, ps, "row binding contradicted the paid table"
                            )
                            if _undone is not None:
                                bo = _undone
                                # Back to the ladder withhold: its picture, as the ladder renders it.
                                if (
                                    ps.table_ladder_disposition is FailureMode.TABLE_WITHHELD
                                    and not getattr(ps, "d3_floor_png_ref", "")
                                    and _chart_figures_dir is not None
                                ):
                                    ps.d3_floor_png_ref = self._render_d3_floor_png(
                                        state.handle.path, page_num, _chart_figures_dir
                                    )
                            # A withheld table ships the failure marker and a link to the page
                            # picture, rendered exactly as the ladder withhold renders it
                            # (marker only if the render fails, as there).
                            if (
                                ps.row_binding_contradicted_tables
                                and not getattr(ps, "d3_floor_png_ref", "")
                                and _chart_figures_dir is not None
                            ):
                                ps.d3_floor_png_ref = self._render_d3_floor_png(
                                    state.handle.path,
                                    page_num,
                                    _chart_figures_dir,
                                    stem="failed_table",
                                    label="Failed table page",
                                )
                            _record = finalized_page_record(
                                state, page_num, _whole_doc_page_texts(state)
                            )

                        # #1282: the repairs are recorded now that the page's final output is
                        # known: only those whose repaired row is in the bytes that ship.
                        _was_repaired = bool(getattr(bo, "point_repaired", False))
                        self._commit_point_repairs(
                            state, page_num, ps, _record.output, bo, _pre_repair_text
                        )
                        if _was_repaired and not getattr(bo, "point_repaired", False):
                            # #1300: the restore changed the reading; the shipped record (and
                            # so the flushed fragment and sidecar) is taken from it again.
                            _record = finalized_page_record(
                                state, page_num, _whole_doc_page_texts(state)
                            )
                        _repairs_committed = True
                        # #1253 B3: recorded last, on the record that ships after the
                        # row-binding withhold and the point repairs; assemble updates it once
                        # more against the final-body guard.
                        if ps.native_table_model_retry:
                            self._record_native_table_model_retry(state, page_num, ps, _record)

                        # Strip any leading ## Page N marker so the provisional fragment
                        # body matches what assemble would produce (modulo
                        # post-strip/post-figure transforms, which run later).
                        _raw_body = _record.output.text or ""
                        _stripped = _raw_body.lstrip()
                        _m = PAGE_MARKER_RE.match(_stripped)
                        _body = _stripped[_m.end() :].lstrip("\n") if _m else _raw_body

                        self._flush_page_fragment(state, page_num, _body, output_dir)
                    ps.timings_s = clock.finalize()
                    self._flush_page_sidecar(
                        state, page_num, output_dir, terminal=False, record=_record
                    )
                except Exception as exc:
                    logger.debug(
                        "PP-2 provisional flush failed for p%d (%s); continuing",
                        page_num,
                        exc,
                    )
                    if not _repairs_committed:
                        # #1282: the repaired bytes would ship with no record.
                        self._abandon_point_repairs(ps, bo, _pre_repair_text)
                    if not ps.timings_s:
                        ps.timings_s = clock.finalize()
            finally:
                self._paid_lane_undo.pop((id(state), page_num), None)
                if ps is not None and not (getattr(ps, "timings_s", None) or {}):
                    ps.timings_s = clock.finalize()
                self._page_clock = None

        # Outside the generator, so a retry pass the halt cut short still records the
        # pages it did retry.
        if _retried_pages:
            self._record_page_retries(state, _retried_pages)

        # -- Post-loop summary ---------------------------------------------------
        from socr.routing.gemini_quota import format_gemini_run_summary, summarize_gemini_attempts

        gemini_stats = summarize_gemini_attempts(state)
        if gemini_stats:
            state.gemini_run_stats = gemini_stats
        if self._gemini_paid_disabled_reason and state.paid_disabled is not None:
            state.paid_disabled["pages_skipped"] = self._gemini_circuit_skips
        if not self.config.quiet:
            total_cost = state.total_cost
            if total_cost is None:
                console.print("  total cost: unknown (unmetered direct call)")
            else:
                console.print(f"  total cost: ${total_cost:.4f}")
            gemini_line = format_gemini_run_summary(gemini_stats)
            if gemini_line:
                console.print(f"  [dim]{gemini_line}[/dim]")
            if halt_reason:
                console.print(f"  [red]Halted: {halt_reason}[/red]")

        # If we halted due to backend degradation, record it on the state so
        # _phase_assemble can propagate the reason into EngineResult.error.
        if halt_reason:
            state.pp2_halt_reason = halt_reason

    @staticmethod
    def _failed_pages(state: DocumentState, routed: set[int]) -> dict[int, FinalizedPageRecord]:
        """Pages the OCR ladder handled whose selected output is an ERROR page, with it.

        The same selection the provisional flush and assemble use, so "failed" means
        what the page would ship: no usable reading, or the fail-closed marker.
        """
        from socr.core.manifest import _whole_doc_page_texts, finalized_page_record

        whole_doc = _whole_doc_page_texts(state)
        failed: dict[int, FinalizedPageRecord] = {}
        for page_num in sorted(routed):
            record = finalized_page_record(state, page_num, whole_doc)
            if record.output.status == PageStatus.ERROR:
                failed[page_num] = record
        return failed

    _reset_page_for_retry = staticmethod(_reset_page_for_retry)

    def _record_page_retries(self, state: DocumentState, pages: list[int]) -> None:
        """One ``page_retry`` audit event per retried page, naming both outcomes."""
        from socr.core.audit_log import PAGE_RETRY_KIND, AuditEvent
        from socr.core.manifest import _whole_doc_page_texts, finalized_page_record

        whole_doc = _whole_doc_page_texts(state)
        recovered = 0
        for page_num in pages:
            ps = state.pages[page_num]
            first = (ps.page_retry or {}).get("first_attempt", {})
            second = finalized_page_record(state, page_num, whole_doc).output
            recovered += second.status != PageStatus.ERROR
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=PAGE_RETRY_KIND,
                    engine=second.engine,
                    detail=(
                        f"page {page_num} failed its first pass "
                        f"({first.get('failure_mode', '')}) and was run once more: "
                        f"{second.status.value}"
                    ),
                    data={
                        "first_status": first.get("status", ""),
                        "first_failure_mode": first.get("failure_mode", ""),
                        "retry_status": second.status.value,
                        "retry_failure_mode": second.failure_mode.value,
                        "retry_ladder": (ps.page_retry or {}).get("retry_ladder", []),
                    },
                )
            )
        if not self.config.quiet:
            console.print(f"  retried {len(pages)} page(s); {recovered} no longer failed")

    def _agentic_chart_asset_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        chart_figures_dir: Path | None,
    ) -> None:
        """Ship a chart page as native prose plus a mandatory chart PNG.

        R3 (behaviour-identical extraction): verbatim the
        ``elif page_num in chart_winner_pages:`` branch of ``_phase_agentic``'s
        page loop. PP-7 / GH-150 TICKET-B1 representation: native prose is
        retained, the chart PNG ref is embedded, and the audit flag is explicit.
        The PNG is forced even when ``--save-figures`` is off, because chart PNGs
        are mandatory preservation artifacts.

        A render failure is fail-closed, never silent: status drops to WARNING and
        ``ps.chart_asset_render_failed`` is set so ``_winning_page_output`` cannot
        re-stamp the page as a clean native SUCCESS at manifest-freeze time.

        ``chart_figures_dir`` is the loop's ``_chart_figures_dir``; ``None`` means
        the output contract was unavailable and is itself a render failure.
        """
        if not self.config.quiet:
            console.print(f"  p{page_num}: [cyan]chart-asset lane[/cyan]")
        from socr.core.audit_log import AuditEvent

        chart_png_ref = ""
        chart_render_failed = False
        crop_body, crop_plan = self._figure_crop_body(state, page_num, chart_figures_dir)
        if crop_body is not None:
            pass  # #1053: each figure has its own crop; no whole-page PNG
        elif chart_figures_dir is not None:
            try:
                saved_png = self._render_chart_page_png(
                    state.handle.path, page_num, chart_figures_dir
                )
                # Relative image ref (from the doc's root markdown file).
                png_rel = Path(saved_png).name
                # figures/ subdir is conventional; use the relative path
                # within the figures dir so it renders in the markdown.
                try:
                    _figures_dir_name = chart_figures_dir.name
                    chart_png_ref = f"![Chart page {page_num}]({_figures_dir_name}/{png_rel})"
                except Exception:
                    chart_png_ref = f"![Chart page {page_num}]({png_rel})"
            except RuntimeError as render_exc:
                chart_render_failed = True
                logger.error(
                    "PP-7 chart-lane: PNG render FAILED for p%d — %s",
                    page_num,
                    render_exc,
                )
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="chart_asset_render_failed",
                        engine="",
                        detail=str(render_exc),
                    )
                )
        else:
            chart_render_failed = True
            _msg = f"PP-7 chart-lane: figures_dir unavailable for p{page_num}; PNG not saved"
            logger.error(_msg)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="chart_asset_render_failed",
                    engine="",
                    detail=_msg,
                )
            )

        # B1 representation: retain native prose + embed chart PNG ref.
        # If render failed, set status=WARNING so downstream stages know
        # the visual payload is missing (fail-closed, never silent).
        #
        # #1055: the native layer ships whole and in order. GH-369 used to move
        # every run of bare-number lines into a hidden comment labelled "axis
        # tick labels ... not data values". The rule saw only text, and a table's
        # cells are emitted one per line too, so real values were hidden under a
        # SUCCESS. Tick labels in the body are clutter; a hidden value is loss.
        native_prose = ps.native_text or ""
        if crop_body is not None:
            chart_body = crop_body
        elif chart_png_ref:
            chart_body = (
                native_prose.rstrip() + "\n\n" + chart_png_ref
                if native_prose.strip()
                else chart_png_ref
            )
        else:
            chart_body = native_prose

        # Mirror native_table_structure_failed: set the PageState flag so
        # _winning_page_output (manifest.py) does not re-stamp the page as
        # engine=native / audit_passed=True / status=SUCCESS when it falls
        # through from the non-passing best_output.  Without this the fail-
        # closed intent is scrubbed at manifest-freeze time (bug PP-7-R1).
        if chart_render_failed:
            ps.chart_asset_render_failed = True

        # #263 round 2: this page's native half is confetti, so
        # _winning_page_output will refuse ``chart_body`` and ship the
        # failure marker instead. The PNG is the half that IS good --
        # on a chart page the image is the content -- so hand the ref
        # to the floor rather than re-rendering the same page. The
        # chart lane's own behaviour is untouched for every page that
        # is not flagged.
        if getattr(ps, "native_rotated_text_shredded", False) and chart_png_ref:
            ps.rotated_shred_png_ref = chart_png_ref

        # #913: this lane ships the native text layer, so a minus read as "2" (or a
        # failed scan) is shipped here too. Demote by status/failure_mode and keep
        # ``audit_passed``: it selects the winner, so flipping it would discard the page.
        # (Reachable only under --native-only: otherwise the hit sets
        # ``needs_ocr_enhancement`` and the page is not chart-eligible.)
        minus_suspect = minus_as_digit_suspect(ps)
        # #961: same for a scan's invisible OCR layer.
        invisible_suspect = bool(
            getattr(ps, "invisible_text_over_raster", False)
            or getattr(ps, "invisible_text_scan_failed", False)
        )
        # #960: and for garbled math.
        garbled_suspect = garbled_math_suspect(ps)
        # GH-994: and for a flattened table the detector found nothing to re-read.
        flattened_suspect = table_not_reconstructed_suspect(ps)
        # #1053: a figure crop with no native word inside holds words nothing has read. Status
        # and failure mode only; ``audit_passed`` selects the winner and stays True.
        unread_figures = crop_plan.unread_figures if crop_plan is not None else []
        ps.figure_words_unread = bool(unread_figures)
        figure_unread_suspect = figure_words_unread_suspect(ps)
        chart_status = (
            PageStatus.WARNING
            if (
                chart_render_failed
                or minus_suspect
                or invisible_suspect
                or garbled_suspect
                or flattened_suspect
                or figure_unread_suspect
            )
            else PageStatus.SUCCESS
        )
        chart_out = PageOutput(
            page_num=page_num,
            text=chart_body,
            status=chart_status,
            engine="chart_asset",
            audit_passed=not chart_render_failed,
            failure_mode=(
                FailureMode.NATIVE_INVISIBLE_TEXT_SCAN
                if invisible_suspect and not chart_render_failed
                else (
                    FailureMode.NATIVE_MINUS_AS_DIGIT
                    if minus_suspect and not chart_render_failed
                    else (
                        FailureMode.NATIVE_GARBLED_MATH
                        if garbled_suspect and not chart_render_failed
                        else (
                            FailureMode.TABLE_NOT_RECONSTRUCTED
                            if flattened_suspect and not chart_render_failed
                            else (
                                FailureMode.FIGURE_WORDS_UNREAD
                                if figure_unread_suspect and not chart_render_failed
                                else FailureMode.NONE
                            )
                        )
                    )
                )
            ),
            cost_usd=0.0,
        )
        ps.attempts.append(chart_out)
        ps.best_output = chart_out

        # Durable audit event: visual chart semantics saved as image
        # asset; data values are NOT transcribed (explicit, auditable).
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="chart_asset_page",
                engine="chart_asset",
                detail=(
                    "visual chart semantics represented as image asset; data values not transcribed"
                ),
                data={
                    "png_saved": not chart_render_failed,
                    "png_path": chart_png_ref,
                },
            )
        )
        if crop_plan is not None:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="figure_crops",
                    engine="chart_asset",
                    detail=(
                        f"{len(crop_plan.boxes)} figure crop(s) placed inline; "
                        f"{len(unread_figures)} with no native word inside"
                        if crop_body is not None
                        else (
                            f"{len(crop_plan.boxes)} overlapping figure(s) kept on the "
                            f"whole-page route; {len(unread_figures)} with no native word inside"
                        )
                    ),
                    data={
                        "figures": len(crop_plan.boxes),
                        "unread_figures": unread_figures,
                        "words_by_owner": crop_plan.owner_counts(),
                        "accepted": crop_plan.accepted,
                    },
                )
            )

        # GH-519: and the debt as a kind of its own, so counting it never means
        # parsing the sentence above. Both events, not one replacing the other:
        # `chart_asset_page` says what the lane DID, this says what it did not.
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=VISUAL_VALUES_NOT_TRANSCRIBED_KIND,
                engine="chart_asset",
                detail=(
                    "in-image text on this figure -- axis labels, legend, any embedded "
                    "table -- is preserved only in the page image; it is not in the "
                    "markdown and no model read it"
                    if not chart_render_failed
                    else "in-image text on this figure is preserved NOWHERE: it is not in "
                    "the markdown, no model read it, and the page image failed to save"
                ),
                data={"png_saved": not chart_render_failed, "png_path": chart_png_ref},
            )
        )

    _drop_presence_record = staticmethod(_fragments._drop_presence_record)

    _shipped_blank_pages = staticmethod(_shipped_blank_pages)

    _coverage_apply_status = staticmethod(_coverage_apply_status)

    @staticmethod
    def _coverage_apply_mode(ps, bo, coverage_mode: FailureMode) -> FailureMode:
        """Table, then figure-words, then coverage; keep a pre-existing mode.

        Used by the flagged branch and both unknown branches so a flattened
        table is not overwritten with ``text_coverage_unknown``.
        """
        mode = coverage_mode
        if figure_words_unread_suspect(ps):
            mode = FailureMode.FIGURE_WORDS_UNREAD
        if table_not_reconstructed_suspect(ps):
            mode = FailureMode.TABLE_NOT_RECONSTRUCTED
        if bo.failure_mode is not FailureMode.NONE:
            mode = bo.failure_mode
        return mode

    def _uncovered_text_ask(self):
        """The crop reader behind #1050 step 2: ``(png_path, prompt) -> str | None``.

        The SAME local reader the number-free figure describer already uses
        (``qwen3-vl:30b-a3b-instruct`` over the run's Ollama backend); no new
        client, and so correct under ``--strict-local`` and a zero cost cap
        without an extra branch. ``None`` when the model is unreachable, which
        is exactly step 1's behaviour: picture and mark, no text. Overridable
        in tests.

        Round 2, item C: ``OllamaFigureEngine.ask`` swallows EVERY exception and
        returns ``None``, so a real timeout never reached the cascade-halt
        handler -- the latch could only ever be armed by an injected exception,
        which is to say never in production. The reader is wrapped here to
        raise ``TimeoutError`` when a ``None`` took the engine's whole deadline,
        which is the one thing a refusal cannot do. Timing, not the exception,
        because the exception is gone by the time it gets here.
        """
        from PIL import Image

        from socr.engines.gemini_api import FIGURE_ASK_TIMEOUT_SEC, OllamaFigureEngine

        engine = OllamaFigureEngine()
        available: bool | None = None

        def inner(path, prompt):
            nonlocal available
            if available is None:
                available = engine.is_available()
            if not available:
                return None
            with Image.open(path) as im:
                im.load()
                # NOT the describer's wrapper: a deadline must reach the caller
                # here, because that is the wedge signal (round 5, item 3).
                return engine.ask(im, prompt)

        def ask(path, prompt):
            start = time.monotonic()
            answer = inner(path, prompt)
            if answer is None and time.monotonic() - start >= FIGURE_ASK_TIMEOUT_SEC:
                raise TimeoutError(f"crop reader gave no answer in {FIGURE_ASK_TIMEOUT_SEC:g}s")
            return answer

        ask.model = engine.model  # type: ignore[attr-defined]
        return ask

    _record_native_ship_gate = staticmethod(_fragments._record_native_ship_gate)

    _record_rotated_quarantine = staticmethod(_fragments._record_rotated_quarantine)

    _read_page_words = staticmethod(_fragments._read_page_words)

    _refresh_native_table_identities = staticmethod(_fragments._refresh_native_table_identities)

    _lift_native_table_refusal = staticmethod(_fragments._lift_native_table_refusal)

    _restate_native_table_model_retry = staticmethod(_fragments._restate_native_table_model_retry)

    _record_native_table_model_retry = staticmethod(_fragments._record_native_table_model_retry)

    def _fail_unloadable_page(
        self, state: DocumentState, page_num: int, ps: PageState, output_dir: Path
    ) -> None:
        """Record a page MuPDF could not load as FAILED and flush its fragment (#881).

        The page has no text and no engine ran, so there is nothing to select: the
        ordinary no-text ending ships the explicit ``[page N failed: ...]`` marker
        with ``failure_mode=UNREADABLE_INPUT`` and ``status=ERROR`` (read from
        ``ps.load_error`` in ``manifest._select_page_output_tagged``), which is what
        the sidecar, the document status buckets, ``metadata.json`` and the CLI all
        read. The flush mirrors the end of the page loop so the page leaves the same
        fragment + sidecar pair as any other.
        """
        from ocr_output_contract import PAGE_MARKER_RE

        from socr.core.audit_log import AuditEvent
        from socr.core.manifest import _whole_doc_page_texts, finalized_page_record

        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="page_unloadable",
                engine="none",
                detail=f"page could not be loaded and was not processed: {ps.load_error}",
                data={"error": ps.load_error},
            )
        )
        if not self.config.quiet:
            console.print(
                f"  p{page_num}: [red]unreadable_input -- page could not be loaded "
                f"({ps.load_error})[/red]"
            )
        try:
            record = finalized_page_record(state, page_num, _whole_doc_page_texts(state))
            raw = record.output.text or ""
            stripped = raw.lstrip()
            m = PAGE_MARKER_RE.match(stripped)
            body = stripped[m.end() :].lstrip("\n") if m else raw
            self._flush_page_fragment(state, page_num, body, output_dir)
            self._flush_page_sidecar(state, page_num, output_dir, terminal=False, record=record)
        except Exception as exc:
            logger.warning("p%d: unloadable-page flush failed (%s); continuing", page_num, exc)

    def _available_engines_for_agentic(self) -> list:
        """Probe which known providers are actually usable right now.

        Returns a list of ``ProviderProfile`` objects (not EngineType values), the
        shape ``provider_ladder()`` accepts directly.

        GH-905: the default ladder is local qwen -> marker -> gemini. The
        Ollama-Cloud qwen rung (``PROFILE_QWEN_CLOUD``) that GH-46-E2 added as
        a middle rung is NOT emitted any more. Its only model, ``qwen3.5:cloud``,
        was retired by Ollama Cloud on 2026-09-25 (every call 410 Gone) while
        ``ollama list`` kept listing it, so the rung was attempted -- and failed
        instantly -- on every escalated page. No replacement cloud model has
        been measured, so none is substituted. An operator who wants a cloud
        Qwen model pins it explicitly (``--qwen-model <tag>:cloud``, honoured
        verbatim by ``resolve_qwen_intent`` on the local rung).

        Tier filtering (``--strict-local``) is NOT applied here — it stays in the
        caller (``_phase_agentic``), which is the only place that knows the run's
        policy. This function reports reachability, not eligibility.

        Applies the probe's side effects (pin-failure flag, unservable report).
        """
        probe = self._probe_engines_for_agentic()
        available, unservable, qwen_pin_reason, gemma_pin_reason = probe
        self._qwen_cloud_pin_unavailable = qwen_pin_reason
        self._gemma_cloud_pin_unavailable = gemma_pin_reason
        self._report_unservable_engines(unservable)
        return available

    def _probe_engines_for_agentic(
        self,
    ) -> tuple[list, list, str, str]:
        """Side-effect-free reachability probe.

        Returns ``(available, unservable, qwen_pin_reason, gemma_pin_reason)``.
        Touches no pipeline state; the caller decides what to record (GH-940).
        """
        from socr.core.providers import DEFAULT_PROVIDERS, ProviderProfile

        from socr.engines.qwen import pinned_cloud_model_available, pinned_cloud_qwen_model
        from socr.engines.registry import has_cli_engine

        available = []
        unservable: list[EngineType] = []
        qwen_pin_reason = ""
        gemma_pin_reason = ""
        from socr.routing.cascade_policy import ordered_enabled_engines

        enabled = set(self.config.enabled_engines)
        engine_order = ordered_enabled_engines(enabled)

        for engine_type in engine_order:
            if engine_type not in enabled:
                continue
            prof = DEFAULT_PROVIDERS.get(engine_type)
            if prof is None:
                continue
            # #842: a type with no CLI engine can NEVER be a rung on this path.
            # That is a structural fact, not an outage, so it is decided here
            # explicitly rather than by the reachability ``except`` below, which
            # used to swallow it together with "the daemon is down".
            if not has_cli_engine(engine_type):
                unservable.append(engine_type)
                continue
            if engine_type is EngineType.QWEN and pinned_cloud_qwen_model(self.config):
                # GH-905 (cubic P1): an explicit cloud pin is judged on THAT model,
                # not on the local build. Policy comes first: a refused pin keeps
                # the rung in ``available`` so ``_refuse_cloud_pinned_qwen_rung``
                # drops it AND surfaces why (dropping it here would be silent).
                try:
                    if cloud_pinned_qwen_refusal(self.config):
                        available.append(prof)
                    else:
                        ok, reason = pinned_cloud_model_available(self.config)
                        if ok:
                            available.append(prof)
                        else:
                            qwen_pin_reason = reason
                except Exception:  # availability probe must never crash routing
                    pass
                continue
            if engine_type is EngineType.GEMMA:
                from socr.core.providers import zero_cap_pinned_forbids_cloud

                if (
                    not self.config.enable_gemma_cloud
                    or self.config.strict_local
                    or zero_cap_pinned_forbids_cloud(self.config)
                ):
                    continue
                from socr.engines.gemma_cloud import GemmaCloudEngine

                try:
                    ok, reason = GemmaCloudEngine().is_available_for_config(self.config)
                    if ok:
                        model = self.config.gemma_cloud_model or prof.model
                        available.append(
                            ProviderProfile(
                                engine=prof.engine,
                                tier=prof.tier,
                                cost_per_page_usd=prof.cost_per_page_usd,
                                id=prof.id,
                                backend=prof.backend,
                                model=model,
                            )
                        )
                    else:
                        gemma_pin_reason = reason
                except Exception:
                    pass
                continue
            try:
                if get_engine(engine_type).is_available():
                    available.append(prof)
            except Exception:  # availability probe must never crash routing
                pass
        return available, unservable, qwen_pin_reason, gemma_pin_reason

    #: GH-905: cap on the provider error folded into a journaled ``skip_reason``.
    #: CLI stderr can be long and multi-line, and this string is copied into every
    #: journal entry and page sidecar. The CLI layer already truncates stderr to
    #: 500 characters (``engines/base.py``); this reuses that bound so one failing
    #: rung cannot inflate every record beyond what the CLI itself keeps.
    _SKIP_REASON_ERROR_MAX_CHARS = 500

    _skip_reason_with_provider_error = classmethod(_timeout_judge._skip_reason_with_provider_error)

    # GH-903: Ollama Cloud retired ``qwen3.5:cloud`` on 2026-09-25 (measured
    # 2026-09-26: POST /api/generate -> 410 Gone, while /api/tags kept listing
    # it -- the availability probe below is generation-based specifically so a
    # retirement like this is caught). Owner-chosen replacement: local
    # ``qwen3.8:27b`` (installed, vision, thinking model -- ``is_available``
    # and ``_post_generate`` both send ``think: false`` so it answers instead
    # of putting the verdict in ``thinking``). Named as its own constant, not
    # inlined, so the default is documented in exactly one place.
    JUDGE_MODEL_DEFAULT = "qwen3.8:27b"

    # Vision models tried (in order) as the hard-page judge when judge_model is
    # unset. ``JUDGE_MODEL_DEFAULT`` is local, so this ladder no longer has a
    # cloud entry at all; a cloud judge is only ever reached via an explicit
    # ``--judge-model`` override (still subject to the strict_local /
    # zero-cap-pinned policy check below).
    _JUDGE_MODEL_CANDIDATES = [JUDGE_MODEL_DEFAULT, "minicpm-v:8b"]

    _probe_judge_candidate = staticmethod(_timeout_judge._probe_judge_candidate)

    _is_loopback_base_url = staticmethod(_timeout_judge._is_loopback_base_url)

    # -- Judge-side audit events: per-invocation ownership --------------------
    #
    # Round 2, finding 3. The composed page judge closes over ``state.events``
    # through ``record_event``, so anything it emits lands on the document the
    # instant it is emitted -- including while judging a candidate that is about
    # to be REFUSED and never ship. ``native_table_verifier_hard_fail`` is in
    # ``TABLE_DISTRUST_KINDS``, so one refused crop candidate was enough to mark
    # the shipped bytes untrusted in ``tables_trust.json``.
    #
    # Round 3, finding 3. A temporarily swapped instance-global list does not
    # close that: ``_TimeoutJudge`` abandons its worker (raising past it) while
    # that worker keeps
    # running, so a LATE event arrived after the swap was restored and reached
    # the document anyway -- or, worse, landed in the scratch list of a LATER
    # re-judge. Ownership therefore has to be per invocation, not per instance:
    #
    #   * every ``_judge_events_to`` block mints a token and binds (token, sink)
    #     to the calling thread; ``_TimeoutJudge`` carries that binding into its
    #     worker thread, so the emitter always knows whose call it is on;
    #   * the token is RETIRED when the block exits, and an event arriving on a
    #     retired token is dropped -- its candidate has already been disposed of;
    #   * a worker whose wrapper could not carry a binding (a ``_TimeoutJudge``
    #     built without an owner) is still recognised as late: it is not the
    #     thread that drives the page loop, and no judge call is in flight.
    _judge_event_binding: tuple | None = None
    _judge_calls_in_flight: int = 0
    _judge_scratch_blocks: int = 0

    _add_page_cost = staticmethod(add_page_cost)

    _page_total_cost = staticmethod(_page_total_cost)

    def _judge_circuit_breaker(self, state: DocumentState, page_num: int) -> None:
        """#987: after a page-judge timeout, ask whether the judge is WEDGED.

        Judge timeouts do not arm the OCR halt (``_attempts_show_timeout``), so
        a wedged judge would otherwise cost a full judge deadline on every
        remaining page. The evidence is one real 1-token generation on the
        judge model (``/api/tags`` and vLLM ``/models`` answer on a wedge). It
        passes: a slow page, keep judging. It fails, or the probe itself raises
        (fail closed): the breaker opens for the rest of the document, and every
        later judge call raises the same judge timeout a real deadline raises,
        instantly (``CircuitBreakerPageJudge``). Pages then fail closed exactly
        as today, without the wait. It does NOT degrade to a weaker judge. ONE
        document-level event records it. Not a count of timeouts (#851).
        """
        from socr.core.audit_log import AuditEvent

        target = getattr(self, "_judge_probe_target", None)
        if target is None or getattr(self, "_judge_breaker_open", False):
            return
        kind, where, model = target
        try:
            if kind == "openai":
                # No cold-load allowance: it is an Ollama eviction effect.
                alive = probe_openai_server_idle(where, model=model)
                reason = "" if alive else "generation probe failed"
            else:
                alive, reason = probe_model_generation(where, model, canary_deadline())
        except Exception as exc:  # an unanswerable probe is not evidence of life
            alive, reason = False, f"probe raised {type(exc).__name__}: {exc}"
        if alive:
            return
        self._judge_breaker_open = True
        detail = (
            f"page judge {model!r} timed out on p{page_num} and failed a 1-token "
            f"generation probe ({reason}); later pages fail closed on a judge "
            "timeout without waiting"
        )
        state.events.append(
            AuditEvent(
                # On the TRIGGER page, not page 0: only a page's own events reach
                # its sidecar, and the sidecar is what ``resume_restore_kinds`` replays.
                page_num=page_num,
                kind="judge_wedged_circuit_open",
                engine="",
                detail=detail,
                data={"judge_model": model, "trigger_page": page_num, "probe_reason": reason},
            )
        )
        if not self.config.quiet:
            console.print(f"  [yellow]{detail}[/yellow]")

    _judge_chain_has_leaf_deadline = staticmethod(_timeout_judge._judge_chain_has_leaf_deadline)

    _record_page_judge_call = staticmethod(_timeout_judge._record_page_judge_call)

    def _build_page_judge(self, state: DocumentState):
        """Select the page judge: VLM if requested+available, else heuristics.

        Chain (outside → inside): ``SourceEvidenceTableJudge`` (Tesseract
        witness, live output), ``NativeTableVerifierJudge`` (local PyMuPDF
        geometry + ``verify_native_table``; no model call), then
        ``_TimeoutJudge`` around the model leaf (VLM / heuristic, plus the
        circuit breaker). Local checks therefore finish even when the leaf
        times out (#1128/#1135).
        """
        from socr.core.audit_log import AuditEvent
        from socr.pipeline.agentic import (
            HeuristicPageJudge,
            NativeTableVerifierJudge,
            SourceEvidenceTableJudge,
            CircuitBreakerPageJudge,
            VLMPageJudge,
        )

        backend = self.config.judge_backend
        inner_judge = None
        self._judge_breaker_open = False
        self._judge_probe_target = None
        judge_identity = JUDGE_IDENTITY_HEURISTIC
        resolved_model: str | None = None
        if backend in ("vlm", "auto"):
            try:
                from socr.judge.ollama_judge import OllamaVisionJudge

                # Build from the RESOLVED model, not the module default (#133).
                resolved_model = self._resolve_judge_model()
                if resolved_model:
                    # GH-873: an operator-named vLLM server takes precedence over
                    # the Ollama ladder. ``resolved_model`` already means the
                    # availability probe succeeded (memoized), so do not re-probe.
                    vj: object
                    if self.config.judge_vllm_url and self.config.judge_vllm_model:
                        from socr.judge.vllm_judge import VLLMVisionJudge

                        vj = VLLMVisionJudge(
                            model=self.config.judge_vllm_model,
                            base_url=self.config.judge_vllm_url,
                        )
                    else:
                        vj = OllamaVisionJudge(model=resolved_model)
                    inner_judge = VLMPageJudge(
                        vj,
                        self._make_page_renderer(state),
                        record_call=lambda rec: self._record_page_judge_call(state, rec),
                    )
                    judge_identity = resolved_model
                    # #987: breaker target + leaf. An Ollama judge is probed with a
                    # 1-token generation; a vLLM judge with the OpenAI-compatible
                    # generation canary (its /models listing is blind to a wedge).
                    if isinstance(vj, OllamaVisionJudge):
                        self._judge_probe_target = ("ollama", vj.host, resolved_model)
                    else:
                        self._judge_probe_target = (
                            "openai",
                            self.config.judge_vllm_url,
                            self.config.judge_vllm_model,
                        )
                    inner_judge = CircuitBreakerPageJudge(
                        inner_judge, lambda: self._judge_breaker_open
                    )
            except Exception as exc:
                logger.warning("VLM judge unavailable (%s); using heuristics", exc)
            if inner_judge is None:
                # Surface regardless of backend (the default is "auto"), and
                # name WHY (``_judge_unavailable_reason``: 410 vs 404).
                if resolved_model:
                    detail = f"requested judge model {resolved_model!r} is not available"
                elif self._judge_unavailable_reason:
                    detail = (
                        "no vision model from the judge candidate ladder is "
                        f"available ({self._judge_unavailable_reason})"
                    )
                else:
                    detail = "no vision model from the judge candidate ladder is available"
                if not self.config.quiet:
                    console.print(
                        f"  [yellow]VLM judge unavailable ({detail}) -> "
                        "heuristic judge; pages are gated by word-count/structure "
                        "checks, NOT by a vision model[/yellow]"
                    )
                state.events.append(
                    AuditEvent(
                        page_num=0,
                        kind="judge_degraded_to_heuristic",
                        engine="",
                        detail=detail,
                        data={
                            "judge_backend": backend,
                            "requested_model": resolved_model or "",
                            "candidates": list(self._JUDGE_MODEL_CANDIDATES),
                            # Machine-readable probe failures; "" if no probe ran.
                            "unavailable_reason": self._judge_unavailable_reason,
                        },
                    )
                )
        # Provenance records the judge that ACTUALLY ran (#133).
        state.agentic_judge_model = judge_identity
        if inner_judge is None:
            # Sparse-aware at the DECISION point: without this, the heuristic
            # fallback judge rejects correct sparse pages at every rung and the
            # uncapped ladder pays the cloud engines for nothing.
            inner_judge = HeuristicPageJudge(self.heuristics, sparse_ok=self._sparse_page_ok)

        # Wrap with the deterministic native table verifier.
        # get_fitz_page opens the PDF handle on demand; never caches pages in
        # memory (fitz.Page holds a reference to the open document).
        pdf_path = state.handle.path

        # Single-slot cache: open the PDF once per get_fitz_page call, keep the
        # doc handle alive in the list so the Page stays valid during
        # verify_native_table, then close + evict the previous doc on the next
        # call. The list (not a plain variable) lets the nested closure mutate it.
        # This prevents N open file handles when the judge visits N table pages in
        # sequence, while keeping the Page reference valid for the caller.
        _fitz_doc_cache: list = []

        def get_fitz_page(page_num: int):
            from socr.core.pdf import open_pdf

            # Close and evict any previously cached doc before opening a new one
            # so we hold at most one open handle at a time.
            if _fitz_doc_cache:
                try:
                    _fitz_doc_cache[0].close()
                except Exception:
                    pass
                _fitz_doc_cache.clear()
            doc = open_pdf(pdf_path)
            _fitz_doc_cache.append(doc)
            # PyMuPDF pages are 0-indexed; socr page numbers are 1-indexed.
            return doc[page_num - 1]

        def is_table_page(page_num: int) -> bool:
            ps = state.pages.get(page_num)
            return self._page_has_tables(page_num, ps)

        def record_event(event) -> None:
            self._record_judge_event(state, event)

        # #1128/#1135: deadline wraps the MODEL leaf only. Local
        # SourceEvidenceTableJudge and NativeTableVerifierJudge run on the
        # live output before this adapter.
        timed_leaf = self._TimeoutJudge(
            inner_judge,
            self._page_judge_leaf_timeout_sec(),
            owner=self,
            on_timeout=lambda page_num: self._judge_circuit_breaker(state, page_num),
            # Only a model judge makes a call worth a record; the heuristic one reads no image.
            on_deadline=(
                None
                if judge_identity == JUDGE_IDENTITY_HEURISTIC
                else lambda output: self._record_page_judge_deadline(
                    state, output, getattr(inner_judge, "_inner", inner_judge)
                )
            ),
        )

        def native_evidence_suspect(page_num: int) -> bool:
            # #1156: same source as ``native_trusted`` below. A page whose text
            # layer is a prior OCR reading contributes no numbers to any check.
            ps = state.pages.get(page_num)
            return ps is not None and not layer_is_admissible_evidence(ps)

        def native_layer_found(page_num: int) -> bool:
            # #1205: the POSITIVE finding, the narrower of #1156 Part A's two keys.
            # ``native_evidence_suspect`` above is the union; the judge needs both,
            # because they govern different halves of the verifier (see its assess).
            from socr.core.manifest import prior_ocr_layer_found

            ps = state.pages.get(page_num)
            return ps is not None and prior_ocr_layer_found(ps)

        native_judge = NativeTableVerifierJudge(
            inner=timed_leaf,
            get_fitz_page=get_fitz_page,
            is_table_page=is_table_page,
            record_event=record_event,
            native_evidence_suspect=native_evidence_suspect,
            native_layer_found=native_layer_found,
        )

        def native_trusted(page_num: int) -> bool | None:
            # GH-163: the source-evidence verifier must select the native
            # verifier on TRUST, not on the presence of words. A scanned page
            # with a baked-in OCR layer has words and no trustworthy reading.
            # #1156: a page whose text layer is a PRIOR OCR reading is not trusted,
            # however born-digital its structure looks. Before this, a detected scan kept
            # ``is_born_digital`` True, so the raster witness deferred to that old layer
            # (``source_evidence.verify_scanned_table``) and model tables were verified
            # against it.
            ps = state.pages.get(page_num)
            if ps is None:
                return None
            if not layer_is_admissible_evidence(ps):
                return False
            return bool(ps.is_born_digital)

        def layer_is_evidence(page_num: int) -> bool:
            # #1205 round 1: the UNION, so a FAILED detection scan is included. Not
            # the same question as ``native_trusted`` above, which is also False for
            # an ordinary non-born-digital page.
            return layer_is_admissible_evidence(state.pages.get(page_num))

        return SourceEvidenceTableJudge(
            inner=native_judge,
            get_fitz_page=get_fitz_page,
            record_event=record_event,
            native_trusted=native_trusted,
            layer_is_evidence=layer_is_evidence,
        )

    # ------------------------------------------------------------------
    # Assembly persistence helpers (PP-1)
    # ------------------------------------------------------------------

    _record_damaged_layer_events = staticmethod(_fragments._record_damaged_layer_events)

    def _flush_page_sidecar(
        self,
        state: DocumentState,
        page_num: int,
        output_dir: Path,
        *,
        terminal: bool = True,
        extra_figures: list | None = None,
        record: FinalizedPageRecord | None = None,
    ) -> Path:
        """Write per-page provenance sidecar to ``pages/NNN.json`` atomically.

        Carries the fields that are NOT already in ``PageOutput.to_dict`` but
        are needed by later pipeline stages (PP-5 enrichment) or diagnostics:
        the PageState decision flags (``needs_ocr_enhancement``,
        ``native_table_structure_failed``, ``native_table_structure_defective``,
        ``judge_rejected``), page- and
        run-level fingerprints, the winning output's full serialised dict, and
        a summary of audit events for this page.

        ``terminal=False`` marks a provisional sidecar written mid-run (PP-2
        incremental flush); it may be superseded by the final assemble-time
        flush (``terminal=True``).

        Atomic: writes to ``.json.tmp`` then renames so a reader never sees a
        half-written file.
        """
        import json

        from ocr_output_contract import doc_dir_for, relative_key

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        sidecar_path = doc_dir / "pages" / f"{page_num:05d}.json"
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)

        # GH-995: a page the halted loop never reached is never terminal, whichever
        # writer asks (the assemble-time flush and the final-records flush both do).
        if getattr(state.pages.get(page_num), "not_processed_after_halt", False):
            terminal = False

        # PP-5: bind the sidecar to the EXACT input bytes.  The doc-level
        # RootIndex gate already rejects a changed input on checksum mismatch, but
        # a partial-doc resume (no COMPLETED doc record) or ``--reprocess`` re-
        # enters _phase_agentic where the INNER ledger runs; without this binding
        # the inner gate would reuse a stale fragment for a CHANGED PDF at the
        # same relative path (silent stale-output reuse).  ``None`` when the input
        # is unreadable — which never equals a real digest, so it can never match.
        from ocr_output_contract import safe_checksum

        input_checksum = safe_checksum(state.handle.path)

        ps = state.pages.get(page_num)
        # Provenance honesty (GH-56): record the output that ACTUALLY ships for
        # this page — the same selection ``_winning_page_output`` freezes into the
        # manifest (``build_manifest``) and the ``pages/NNN.md`` fragment
        # (``canonical_page_texts``) — NOT the raw per-page OCR attempt
        # (``best_output``).  They diverge precisely in the fallback cases: a
        # rejected OCR attempt (status=SUCCESS yet audit_passed=False) overridden
        # by a flagged born-digital native-text fallback (engine="native",
        # WARNING), or a CLI whole-doc attempt recovered into per-page text.
        # Recording ``best_output`` there made the sidecar disagree with the
        # fragment AND fooled the resume gate, whose skip test reads
        # ``winning_output.status``: a flagged native-fallback page kept
        # status="success" and was SKIPPED on re-run, silently erasing its
        # audit-failed signal.  We compute ``whole_doc`` exactly as the manifest
        # and fragment do so the sidecar remains consistent with the selected
        # output, including historical or reconstructed state.
        from socr.core.manifest import (
            _whole_doc_page_texts,
            finalized_page_record,
            is_page_failed_marker,
            structure_class_grid_winner,
        )

        if record is None and self._final_records:
            record = self._final_records.get(page_num)
        if record is None and ps:
            whole_doc = _whole_doc_page_texts(state)
            record = finalized_page_record(state, page_num, whole_doc)

        winning_out = record.output if record is not None else None
        self._record_damaged_layer_events(state, page_num, ps, winning_out)
        winning_dict = winning_out.to_dict() if winning_out is not None else {}
        disp = record.disposition if record is not None else None
        disposition_dict = disp.to_dict() if disp is not None else None
        # MAJOR 7(b) on #269: persisted so a RESUMED run can re-derive
        # ``structure_class_model_pages`` membership without the full attempt
        # history. Resume collapses ``p.attempts`` to the single frozen
        # winner (``_restore_terminal_page_state``), so on a resumed run a
        # clean-passing S1 case (i) grid winner is indistinguishable, from
        # ``p.attempts`` alone, from a page that was never an S1 case at all
        # -- it silently drops out of the bucket on run 2 even though it was
        # correctly counted on run 1. See ``PageState.structure_class_model_kept_on_resume``.
        structure_class_model_kept = bool(ps and structure_class_grid_winner(ps) is not None)

        # Audit events for this page only, serialised as plain dicts.
        page_events = [
            {
                "kind": ev.kind,
                "engine": ev.engine,
                "detail": ev.detail,
                "data": ev.data if hasattr(ev, "data") and ev.data else {},
            }
            for ev in state.events
            if hasattr(ev, "page_num") and ev.page_num == page_num
        ]

        recorded_ladder_disposition, superseded_ladder_verdict = _recorded_table_ladder_verdicts(
            ps, disp, page_events
        )

        # Figure refs emitted by the description phase and stored on EngineResult.
        # We record only the page-local subset here.
        # GH-171: figures reach the sidecar from TWO places, and only the first
        # existed. `_describe_and_embed_figures` attaches its results to the
        # returned `EngineResult`, not to `state.engine_runs` -- and it runs
        # AFTER the assemble-time flush. So the sidecar the pipeline calls
        # authoritative shipped with an empty `figure_refs` on every page that
        # had figures, and no later pass corrected it (`_rewrite_all_fragments`
        # rewrites `.md` only). `extra_figures` carries that second source; the
        # re-flush after the figure phase supplies it.
        figure_sources: list = list(state.engine_runs)
        seen_figs: list = []
        for run in figure_sources:
            seen_figs.extend(getattr(run, "figures", []) or [])
        seen_figs.extend(extra_figures or [])

        figure_refs: list[dict] = []
        for fig in seen_figs:
            if getattr(fig, "page_num", None) == page_num:
                ref = fig.to_dict() if hasattr(fig, "to_dict") else {}
                if ref not in figure_refs:  # the same figure can reach both sources
                    figure_refs.append(ref)

        payload: dict = {
            "page_num": page_num,
            "disposition": disposition_dict,
            # Status mirrors the winning output's status, or "missing" when
            # no output exists.
            "status": winning_dict.get("status", "missing"),
            # Keep the terminal disposition directly addressable for consumers
            # that inspect the sidecar without unpacking ``winning_output``.
            "failure_mode": winning_dict.get("failure_mode", "none"),
            # #1244 C1: the PUBLISHED label, derived from status and the verdict. The
            # internal winner-selection acceptance (#252) is ``winning_output.audit_passed``
            # below and is what resume reads; this key is never read back for selection.
            "audit_passed": published_audit_passed(
                winning_dict.get("status", "missing"),
                winning_dict.get("audit_passed", False),
                record.verdict if record is not None else None,
            ),
            # terminal: True when this is the definitive sidecar written at
            # assembly time; False for a provisional mid-run incremental
            # flush from PP-2 that may be superseded by the authoritative write.
            "terminal": terminal,
            # Engine / provider provenance.
            "engine": winning_dict.get("engine", ""),
            "provider": winning_dict.get("provider_id", ""),
            "cost_usd": winning_dict.get("cost_usd", 0.0),
            # Cold review round 4: the WHOLE page's spend, not the winner's own
            # per-attempt cost. The two differ exactly when the ladder paid for a
            # rung it then rejected -- including this branch's crop-recovery path,
            # where a paid rung is refused and a FREE local winner is promoted.
            # Resume rebuilds the page's EngineResult from this field, so
            # persisting only the winner handed that budget back and let a
            # resumed run spend it a second time. ``None`` when any attempt was
            # unmetered: an unknown subtotal must never restore as zero.
            "page_cost_usd": self._page_total_cost(state.pages.get(page_num)),
            # #1027: which rungs ran and what became of each, so a reader of a page that
            # shipped native/floor sees the attempts instead of "no attempts".
            "attempts_summary": _attempts_summary(state.pages.get(page_num)),
            # #1145: why this page is not CHECKED, and the marks that say so. ADDITIVE and
            # omitted when absent, like ``judge_accepted``: emitting it unconditionally
            # would change the content-addressed fingerprint of every already-terminal
            # page. A resumed page takes THIS verdict rather than a recomputed one --
            # ``PageOutput.table_label_unverified`` is not serialized and slice 3's
            # escalation predicate reads ``attempts``, which resume rebuilds as the single
            # frozen winner, so recomputing would silently drop those clauses and the page
            # would come back from a resume looking cleaner than it left.
            **(
                {"verdict": record.verdict.to_dict()}
                if record is not None and record.verdict is not None
                else {}
            ),
            # #1183: every check's own outcome on this page, PASS included, so an empty
            # ``verdict`` can no longer be read as "every check passed". A record, not an
            # input: no reader decides a status or a byte from it. The final records flush
            # writes the authoritative list (late assembly clauses included); a resumed
            # terminal page replays the list its original run wrote.
            "checks": trace_to_dicts(record.checks or ()) if record is not None else [],
            # Full serialised winning PageOutput.  PP-5 reconstructs a skipped
            # page's in-memory PageState.best_output from this dict (paired with
            # the fragment text) so the resumed run carries the SAME status /
            # engine / provider / audit verdict the original produced — not just
            # the stitched body.  Empty dict when no winning output exists.
            "winning_output": winning_dict,
            # Run-level fingerprint (shared across all pages of this run).
            "run_fingerprint": self._run_fingerprint(),
            # GH-214 provenance: which socr produced this page. The fingerprint
            # above PREVENTS stale reuse from here on, but it is opaque -- it
            # cannot answer "was this page made by older code?" for a page
            # already on disk. These two fields make staleness detectable after
            # the fact, which is what an existing corpus needs.
            "socr_version": _socr_version(),
            "socr_source_digest": _socr_source_digest(),
            # Input-PDF checksum: the PP-5 inner resume gate requires an EXACT
            # match so a changed input at the same relative path can never reuse
            # this fragment.  Empty string when the input is unreadable.
            "input_checksum": input_checksum or "",
            # Page-level fingerprint: the blob key of the winning output, if
            # available.  Empty string when no winning output exists (e.g. a
            # failed page).
            # A failure-marker winner (a page with no usable output anywhere) has
            # no cached BlobStore entry to cross-reference, so its fingerprint
            # stays "" — otherwise it would be a sha256 of synthesized marker text
            # pointing at a blob that was never stored.  A real or native-fallback
            # winner carries genuine text worth fingerprinting for change-detection.
            "page_fingerprint": (
                _page_blob_key(winning_dict)
                if winning_dict and not is_page_failed_marker(winning_dict.get("text", ""))
                else ""
            ),
            # PageState decision flags NOT in PageOutput.to_dict (PP-5 consumers
            # need these to understand why a particular output was selected).
            "needs_ocr_enhancement": bool(ps.needs_ocr_enhancement) if ps else False,
            "native_table_structure_failed": (
                bool(ps.native_table_structure_failed) if ps else False
            ),
            # #263: rotated page whose native layer was refused as shredded,
            # and the image ref its floor ships in place of the fragments.
            "native_rotated_text_shredded": (
                bool(getattr(ps, "native_rotated_text_shredded", False)) if ps else False
            ),
            "rotated_shred_png_ref": (str(getattr(ps, "rotated_shred_png_ref", "")) if ps else ""),
            # #1030: scanned figure page image ref (the guard re-appends it idempotently).
            "scanned_figure_png_ref": (
                str(getattr(ps, "scanned_figure_png_ref", "")) if ps else ""
            ),
            # #1187: the crops of a figure the page names and does not show, the captions
            # that named them, and the captions nothing was located for. All three are
            # restored on resume so a resumed page ships the same picture and the same mark
            # the first run did instead of silently degrading to a bare caption.
            "unshipped_figure_refs": (
                [str(r) for r in (getattr(ps, "unshipped_figure_refs", None) or [])] if ps else []
            ),
            "unshipped_figure_captions": (
                [str(c) for c in (getattr(ps, "unshipped_figure_captions", None) or [])]
                if ps
                else []
            ),
            "unshipped_figure_unlocated": (
                [str(c) for c in (getattr(ps, "unshipped_figure_unlocated", None) or [])]
                if ps
                else []
            ),
            _UNSHIPPED_FIGURE_KIND_FIELD: (
                str(getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "") or "") if ps else ""
            ),
            # GH-151 TICKET-B1: grid-shape defect found at extraction time.
            "native_table_structure_defective": (
                bool(getattr(ps, "native_table_structure_defective", False)) if ps else False
            ),
            "native_table_emission_defect": (
                str(getattr(ps, "native_table_emission_defect", "")) if ps else ""
            ),
            # GH-346: persisted next to the emission term. Without it a resume
            # dropped the content provenance entirely, so a page reloaded from
            # its sidecar disagreed with the page that wrote it.
            "native_table_content_defect": (
                str(getattr(ps, "native_table_content_defect", "")) if ps else ""
            ),
            # GH-200: header-attribution HARD verdict found at extraction time.
            "native_table_header_unattributed": (
                bool(getattr(ps, "native_table_header_unattributed", False)) if ps else False
            ),
            # TR-3: per-region geometry hard-fail flag (D3 floor trigger).
            "native_table_unverifiable": (
                bool(getattr(ps, "native_table_unverifiable", False)) if ps else False
            ),
            # #1253 B3: the refusal reason a model retry ran on ("" = none). Persisted so a
            # resumed page keeps the #262 exemption and the restored record agrees.
            "native_table_model_retry": (
                str(getattr(ps, "native_table_model_retry", "") or "") if ps else ""
            ),
            # GH-371: native failed-region identity and the expected number of
            # regions, used to preserve surrounding prose on D3 resume.
            "native_table_unverifiable_ordinals": (
                list(getattr(ps, "native_table_unverifiable_ordinals", [])) if ps else []
            ),
            "native_table_region_count": (getattr(ps, "native_table_region_count", 0) if ps else 0),
            "native_table_region_identities": (
                list(getattr(ps, "native_table_region_identities", [])) if ps else []
            ),
            # TR-3: image ref for the D3 floor PNG (empty string when not rendered).
            "d3_floor_png_ref": (str(getattr(ps, "d3_floor_png_ref", "")) if ps else ""),
            # GH-90: scanned-table evidence check failed; D3 floor applies (prose splice).
            "scanned_table_evidence_failed": (
                bool(getattr(ps, "scanned_table_evidence_failed", False)) if ps else False
            ),
            "chart_asset_render_failed": (
                bool(ps.chart_asset_render_failed) if ps else False  # PP-7
            ),
            # GH-318: chart eligibility never resolved for this page.
            # P4-R: the lane could not reach its provider on the run that wrote
            # this sidecar, so the page is not a finished result even though it
            # ships a clean native SUCCESS (finding 5).
            "equation_lane_retry_pending": (
                bool(getattr(ps, "equation_lane_retry_pending", False)) if ps else False
            ),
            "chart_asset_detection_failed": (
                bool(getattr(ps, "chart_asset_detection_failed", False)) if ps else False
            ),
            # GH-682: siblings of chart_asset_render_failed/chart_asset_detection_failed
            # above, persisted the same way. Without this a resume that restores
            # terminal pages without re-running _preserve_chart_regions loses the
            # demotion silently -- the page reports a clean SUCCESS even though a
            # chart region on it was lost, unplaceable, or never checked.
            "chart_region_render_failed": (
                bool(getattr(ps, "chart_region_render_failed", False)) if ps else False
            ),
            "chart_region_placement_unresolved": (
                bool(getattr(ps, "chart_region_placement_unresolved", False)) if ps else False
            ),
            "chart_region_inventory_failed": (
                bool(getattr(ps, "chart_region_inventory_failed", False)) if ps else False
            ),
            # #1155 (repo review of PR #1190): persisted for the same reason as the three
            # above, in the opposite direction. This flag makes
            # ``_preserve_chart_regions`` SKIP the page, because the chart floor has
            # already accounted for every region on it and withheld the in-chart words
            # that pass anchors on. In memory only, a resumed run restored the body
            # without the flag, so the pass would re-enter a page it must not touch and
            # stamp an unresolved-placement banner plus a ``chart_region=FAIL`` mark over
            # per-region marks that are already correct. The flag travels with the bytes
            # it describes.
            "chart_floor_body": (bool(getattr(ps, "chart_floor_body", False)) if ps else False),
            # GH-674: an in-scope equation-region miss (crop with no attached
            # sidecar) demotes the document; persisted so a resumed page that
            # skips re-running the equation lane does not lose the demotion.
            "equation_sidecar_skipped": (
                bool(getattr(ps, "equation_sidecar_skipped", False)) if ps else False
            ),
            # GH-817: fabricated_image_refs (GH-225) demotes the document at
            # the ``fabricated_ref_pages`` bucket below, but was never
            # persisted -- a resumed terminal page came back with the counter
            # at 0 and the demotion silently disappeared while the cleaned
            # (redacted) text still shipped. Persisted the same way as the
            # chart-region/equation-sidecar flags immediately above.
            "fabricated_image_refs": (int(getattr(ps, "fabricated_image_refs", 0)) if ps else 0),
            "judge_rejected": bool(ps.judge_rejected) if ps else False,
            # MAJOR 7(b): S1 case (i) resume-idempotency flag (see above).
            "structure_class_model_kept": structure_class_model_kept,
            # GH-353 TICKET-D1a: the table judge ladder's durable page-level
            # disposition (set by B1's gate, read by C3's manifest guard and
            # C2's document aggregation). ``None`` when the page never
            # reached a ladder terminal (flag off, ladder ACCEPTED, or no
            # tables on the page). Persisted as the bare ``FailureMode``
            # value string so a resumed run's ``_restore_terminal_page_state``
            # can rebuild the SAME disposition without re-judging -- without
            # this, a skipped page would silently lose its REJECTED/UNVERIFIED
            # verdict on resume (``page_events`` below already carries the
            # per-table audit trail; this field is the page-level reduction
            # ``reduce_page_ladder`` produced from it).
            "table_ladder_disposition": recorded_ladder_disposition,
            # The ladder's verdict on a reading the page did not ship (it ended on the
            # fail-closed marker); ``None`` everywhere else. Provenance only.
            "table_ladder_superseded": superseded_ladder_verdict,
            # --retry-failed-pages: the first attempt of a page that was run twice.
            "page_retry": ps.page_retry if ps else None,
            # GH-359 (cubic P1): an emitted table on this page reached
            # assemble with no ladder terminal. Persisted so a resumed run
            # refuses D1b's REJECTED skip-and-keep for THIS page -- the
            # disposition alone cannot express "rejected, but not everything
            # here was witnessed".
            "table_ladder_incomplete": bool(ps and ps.table_ladder_incomplete),
            # GH-367: per-table lift/hold record so a resumed run does not
            # silently re-clamp a table whose contradictions were disproved.
            "binding_adjudication": dict(ps.binding_adjudication) if ps else {},
            "native_cell_binding": dict(getattr(ps, "native_cell_binding", None) or {})
            if ps
            else {},
            # Audit log subset for this page.
            "audit_events": page_events,
            # Table-pass and figure refs.
            "figure_refs": figure_refs,
        }
        # #1050: sparse like unchecked_table_kind. Absent when the check is off
        # or has not run, so P6 sidecar bytes stay identical on those pages.
        # #1267: sparse, like the fields around it, so a page the check did not run on keeps its bytes.
        if ps is not None and getattr(ps, "row_binding", None):
            payload["row_binding"] = dict(ps.row_binding)
            if ps.row_binding_contradicted_tables:
                payload["row_binding_contradicted_tables"] = list(
                    ps.row_binding_contradicted_tables
                )
            if ps.row_binding_unverifiable_tables:
                payload["row_binding_unverifiable_tables"] = list(
                    ps.row_binding_unverifiable_tables
                )
            payload["row_binding_table_count"] = ps.row_binding_table_count
            if ps.row_binding_mark_only:
                payload["row_binding_mark_only"] = True
        _coverage = (getattr(ps, "text_coverage_verdict", "") or "") if ps else ""
        if _coverage:
            payload["text_coverage"] = _coverage
        # #1378: sparse (only where true), so every other sidecar keeps its bytes.
        if ps is not None and getattr(ps, "text_ink_fully_accounted", False):
            payload["text_ink_fully_accounted"] = True
        if ps is not None and getattr(ps, "text_hidden_layer_ink_accounted", False):
            payload["text_hidden_layer_ink_accounted"] = True
        if ps is not None and getattr(ps, "native_numeric_defects", None):
            payload["native_numeric_defects"] = list(ps.native_numeric_defects)
        if ps is not None and getattr(ps, "native_numeric_defect_scan_failed", False):
            payload["native_numeric_defect_scan_failed"] = True
        if ps is not None and getattr(ps, "native_text_spliced", False):
            payload["native_text_spliced"] = True
        # #1294: the words check records a PASS as well as a FAIL. Sparse: absent where the
        # check did not apply (no own layer, a failed marker, a table socr withheld).
        if winning_out is not None and ps is not None:
            from socr.core.verdict import page_word_check_record

            # A restored page keeps its recorded result (see ``persisted_text_layer_words``).
            _words_record = getattr(ps, "persisted_text_layer_words", None) or (
                page_word_check_record(winning_out, ps)
            )
            if _words_record is not None:
                payload["text_layer_words"] = _words_record

        # #1269: sparse, only on a page whose chart floor declined (key absent otherwise).
        _abstention = getattr(ps, "chart_floor_abstention", None) if ps else None
        if isinstance(_abstention, dict) and _abstention:
            payload["chart_floor_abstention"] = dict(_abstention)

        # #1156: sparse for the same reason as ``text_coverage`` -- written only when the
        # page's text layer is a prior OCR reading, so every other sidecar keeps its bytes.
        # The meter needs its own view of this: ``rule_native`` reads the sidecar, and a
        # router-only flag would leave the meter counting such pages CHECKED.
        if ps is not None and getattr(ps, "prior_ocr_layer_suspect", False):
            payload["prior_ocr_layer_suspect"] = True
            # #1381: the page was confirmed by agreement with that layer. Sparse: absent otherwise.
            if winning_out is not None:
                from socr.core.verdict import (
                    PRIOR_OCR_AGREEMENT_KIND as _AGREE_KEY,
                    prior_ocr_layer_agreement as _agrees,
                )

                if _agrees(winning_out, ps):
                    payload[_AGREE_KEY] = True
            # The owner's ruling, "so we don't lose job done": the earlier OCR layer is
            # retained HERE, numbers included, where it is never shipped, so Part B can
            # recover that work by re-finalizing from it with no re-OCR. Stored on every
            # suspect page with native text rather than only on a page that withheld
            # something: the withholding counter is Part B's, and a page whose text the
            # floor replaced is exactly the page whose original must survive. Stored
            # untransformed, which is what makes Part B's single transform possible.
            # #1203: ``native_text`` first, so every sidecar Part A already writes keeps
            # its bytes; the second carrier is the layer of a page an early born-digital
            # rejection left with no native text at all, which the census puts at ~3,960
            # Fed pages (#1203).
            from socr.core.manifest import retained_prior_ocr_layer

            layer = retained_prior_ocr_layer(ps)
            if layer:
                payload["prior_ocr_layer_text"] = layer
            # #1156 Part B round 2 (Argon P0-1): the inputs of the masked ending's table
            # gate, persisted as the live run used them, so a re-finalisation of this run
            # reads them rather than inferring them. ``has_tables`` is the structure-class
            # flag; the latch is the gate's own answer, absent until the gate was asked.
            payload["has_tables"] = bool(getattr(ps, "has_tables", False))
            payload["possible_table_structure_not_reconstructed"] = bool(
                getattr(ps, "possible_table_structure_not_reconstructed", False)
            )
            payload["table_not_reconstructed"] = bool(getattr(ps, "table_not_reconstructed", False))
            if getattr(ps, "prior_ocr_table_seen", None) is not None:
                payload["prior_ocr_table_seen"] = bool(ps.prior_ocr_table_seen)

        # #1203 round 1 (owner ruling 2026-10-18): the table this run withheld because
        # nothing could witness it. Sparse for the same reason as the key above -- absent
        # on every page that did not hit the rule, so their sidecar bytes are unchanged.
        if ps is not None and getattr(ps, "withheld_table_text", ""):
            payload["withheld_table_text"] = ps.withheld_table_text

        # GH-520: the detection-level signal the structure-class floor reads. It
        # must survive a resume or a skipped page reaches a different floor
        # verdict than the run that measured it (the GH-563 shape).
        #
        # Written ONLY when a table was detected, following the retry latch
        # below: a page with no detected table is the overwhelming majority and
        # restores the same safe zero from an absent key, so writing it would
        # change the byte shape of nearly every sidecar in the corpus for no
        # information -- which is what the P6 stage-C surface oracle exists to
        # catch, and did.
        # #1048: sparse like the signals around it; only a page that shipped an unchecked table
        # marked carries it, so every other sidecar keeps its bytes.
        if ps and getattr(ps, "unchecked_table_kind", ""):
            payload["unchecked_table_kind"] = ps.unchecked_table_kind
            payload["unchecked_table_values"] = ps.unchecked_table_values
            if getattr(ps, "unchecked_table_value_list", None):
                payload["unchecked_table_value_list"] = list(ps.unchecked_table_value_list)

        _detected_count = int(getattr(ps, "detected_table_count", 0) or 0) if ps else 0
        if _detected_count > 0:
            payload["detected_table_count"] = _detected_count
            payload["detected_table_bboxes"] = [
                list(b) for b in (getattr(ps, "detected_table_bboxes", []) or [])
            ]

        # #165: the math-glyph damage signal and whatever coverage a lane proved
        # for it. Written ONLY on affected pages, following the sparse rule
        # above: the overwhelming majority of pages carry no PUA at all and must
        # keep their existing sidecar bytes. Absence therefore restores as "no
        # damage detected on the run that wrote this", which is what those runs
        # recorded -- never as "damage, since recovered".
        if ps and bool(getattr(ps, "has_unmapped_math_glyphs", False)):
            payload["has_unmapped_math_glyphs"] = True
            # #1270 class 1: sparse, only with the flag it qualifies.
            if bool(getattr(ps, "private_use_bullets_only", False)):
                payload["private_use_bullets_only"] = True
            evidence = getattr(ps, "math_recovery_evidence", None)
            if evidence:
                payload["math_recovery_evidence"] = dict(evidence)

        # #140: the sibling equation-lane coverage evidence, same sparse rule.
        # Written whenever the lane recorded an attempt on this page (whether
        # it covered anything or not), so a page the lane never touched
        # restores as "no evidence", never as a false "damage since covered".
        eq_evidence = getattr(ps, "equation_region_evidence", None) if ps else None
        if eq_evidence:
            payload["equation_region_evidence"] = dict(eq_evidence)

        # P1: sparse table retry latch -- persisted ONLY when True so default-off
        # sidecars remain byte-identical and satisfy P6 disposition persistence contracts.
        if bool(getattr(ps, "table_judge_retry_pending", False)):
            payload["table_judge_retry_pending"] = True
            rungs = list(getattr(ps, "table_judge_retry_rungs", []) or [])
            if rungs:
                payload["table_judge_retry_rungs"] = rungs

        # VI-B1: exclusive stage timings. Sparse: omitted when the page was
        # never timed, so pre-B1 sidecar tests stay byte-identical.
        _timings = coerce_page_timings(getattr(ps, "timings_s", None) or {})
        if _timings:
            payload["timings_s"] = _timings

        # #652 P2a: the live-run bbox sanity verdict, persisted precisely
        # because ``native_words`` is NOT -- a resumed page restores the
        # detected bboxes above and would otherwise have nothing to check them
        # against, so the check would fail closed and stamp a floor outcome the
        # live run did not reach. Sparse for the same reason the timings above
        # are: the key's ABSENCE means "never evaluated" (no bbox on the page,
        # or a sidecar older than this key) and ``_table_bbox_sane`` reads that
        # as doubt, so a null carries nothing a missing key does not while
        # churning every existing sidecar in the corpus.
        _bbox_sane = getattr(ps, "table_bbox_sane", None) if ps is not None else None
        if _bbox_sane is not None:
            payload["table_bbox_sane"] = bool(_bbox_sane)

        # #1013: the model candidate the page judge TIMED OUT on, kept so a re-run can
        # re-judge these exact bytes instead of re-OCRing. Sparse: only a page that
        # shipped NATIVE_UNTRUSTED_JUDGE_TIMEOUT carries it, so every other sidecar
        # keeps its bytes. Identity (engine/provider/model) rides inside ``candidate``;
        # the fingerprint and input checksum are the sidecar's own top-level fields.
        _timed_out = (
            judge_timeout_candidate(ps) if ps and native_untrusted_judge_timeout(ps) else None
        )
        if _timed_out is not None:
            from socr.core.page_credential import sha256_text

            # The previous run's prose about WHY the judge gave no verdict (a real
            # deadline and the #987 breaker word it differently) is not identity and
            # is blanked: the re-judge writes its own reason, and a sidecar must not
            # change shape depending on whether the breaker tripped.
            # Only the bytes and the identity of what produced them are kept. Nothing
            # that gates a page (engine class, status, credential, outcome) is read
            # back from here: the loader rebuilds those from the matched ladder profile.
            payload["judge_timeout_candidate"] = {
                "page_num": page_num,
                "text_sha256": sha256_text(_timed_out.text),
                # The judge that timed out; only that same VLM judge may re-judge.
                "judge_model": state.agentic_judge_model or "",
                "candidate": {
                    "text": _timed_out.text,
                    "engine": _timed_out.engine or "",
                    "provider_id": _timed_out.provider_id or "",
                    "provider_model": _timed_out.provider_model or "",
                    "provider_backend": _timed_out.provider_backend or "",
                    "figures": [f.to_dict() for f in (_timed_out.figures or [])],
                    # #1346: omit-when-unset; it travels with the bytes so a resume's
                    # re-judge does not ship a paid-after-dispute reading unmarked.
                    **(
                        {"paid_after_witness_dispute": True}
                        if _timed_out.paid_after_witness_dispute
                        else {}
                    ),
                },
            }

        # #1251: the page judge's calls live in ``pages/NNNNN.judge-calls``; the sidecar keeps the
        # file's name, digest and call count. Sparse (absent on a page no model judged), and not
        # part of the run fingerprint, so no other sidecar changes by a byte.
        judge_calls_ref = self._write_page_judge_calls(ps, sidecar_path.parent, page_num)
        if judge_calls_ref is not None:
            payload["judge_calls"] = judge_calls_ref

        tmp_path = sidecar_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.rename(sidecar_path)
        return sidecar_path

    _write_page_judge_calls = staticmethod(_timeout_judge._write_page_judge_calls)

    _load_page_judge_calls = staticmethod(_timeout_judge._load_page_judge_calls)

    def _rejudge_kept_candidate(
        self,
        state: DocumentState,
        page_num: int,
        output_dir: Path,
        ladder: list,
        judge,
    ) -> PageDecision | None:
        """#1013: pre-route step. Re-judge the candidate a prior run timed out on.

        Returns a ``PageDecision`` ONLY on an explicit COMPLETED acceptance by the same
        VLM judge that timed out (a ``JudgeVerdict`` the judge itself produced: never a
        heuristic verdict, never a decision carrying a ``judge_outcome``), on exactly the
        bytes that were kept. The page then flows through the table/credential gates as
        if freshly routed, with no OCR call. A rejection, another timeout, a degraded
        judge, or any doubt returns ``None`` and the normal ladder runs; native is never
        shipped on a second timeout without it.

        The judge is the ladder's own (deadline adapter + #987 breaker). Bounded by
        ``config.rejudge_attempts``; each attempt judges a fresh snapshot of the bytes,
        and the page ships another fresh one, so an abandoned deadline worker or a
        table-verifier rewrite can neither change what ships nor what was judged.

        ``rejudge_attempts`` is NOT in the run fingerprint: changing it alone does not
        invalidate cached results (a terminal page stays terminal, a kept candidate stays
        reusable). It only decides how many verdict requests the next resume makes.
        """
        from socr.core.audit_log import AuditEvent

        attempts = self.config.rejudge_attempts
        if attempts <= 0:
            return None
        loaded = self._load_rejudge_candidate(state, page_num, output_dir, ladder)
        if loaded is None:
            return None
        text, recorded_judge, figures, prof = loaded
        # The judge chain drops blank table rows/columns from the text it is given, and
        # the re-judge refuses a verdict on bytes the chain rewrote. Clean once here
        # (idempotent), so the hash is taken on the bytes the judge will actually see.
        text = drop_blank_table_lines(text).text
        backend, model = resolved_provenance(prof, self.config)

        def snapshot() -> PageOutput:
            # Rebuilt from the bytes and the matched profile only.
            return PageOutput(
                page_num=page_num,
                text=text,
                status=PageStatus.SUCCESS,
                engine=prof.engine.value,
                audit_passed=False,
                provider_id=prof.id,
                provider_backend=backend,
                provider_model=model,
                figures=list(figures),
                paid_after_witness_dispute=state.pages[page_num].rejudge_candidate_after_dispute,
            )

        current = state.agentic_judge_model or JUDGE_IDENTITY_HEURISTIC
        if current == JUDGE_IDENTITY_HEURISTIC or current != recorded_judge:
            # A degraded (heuristic / failed-to-build) or different judge is weaker or
            # unrelated evidence: it never ships these bytes. No judge call is made.
            outcome, reason, shipped = (
                "error",
                f"judge {current!r} is not the VLM judge {recorded_judge!r} that timed out",
                None,
            )
        else:
            outcome, reason, shipped = rejudge_candidate(snapshot, prof, judge, attempts=attempts)
        detail = {
            "accepted": "re-judged the kept model candidate on resume: accepted, shipped "
            "without re-OCR",
            "rejected": "re-judged the kept model candidate on resume: rejected; the normal "
            "ladder ran and the candidate was not shipped",
            "timeout": "the page judge timed out again on the kept model candidate; the "
            "normal ladder ran",
            "error": "the kept model candidate could not be re-judged by the VLM judge that "
            "timed out; the normal ladder ran",
        }[outcome]
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=f"rejudge_{outcome}",
                engine=prof.engine.value,
                detail=detail,
                data={
                    "provider_id": prof.id,
                    "attempts_allowed": attempts,
                    "judge_model": current,
                    "reason": reason,
                },
            )
        )
        if outcome != REJUDGE_ACCEPTED or shipped is None:
            return None
        # ``shipped`` is a copy of the snapshot the judge chain annotated (label
        # disclosure, corroboration, audit notes, status): never rebuilt from scratch.
        shipped.judge_outcome = JUDGE_OUTCOME_COMPLETED
        shipped.judge_accepted = True
        att = ProviderAttempt(
            engine=prof.engine,
            output=shipped,
            cost_usd=0.0,
            accepted=True,
            reason=reason,
            provider_id=prof.id,
            model=prof.model,
            backend=prof.backend,
        )
        return PageDecision(page_num, shipped, [att], accepted=True)

    def _load_terminal_page(
        self,
        state: DocumentState,
        page_num: int,
        output_dir: Path,
    ) -> PageOutput | None:
        """PP-5 ledger reader: a reconstructed ``PageOutput`` for a TERMINAL page.

        Returns the page's winning output, reconstructed from its terminal
        sidecar (``pages/NNN.json``) paired with its body fragment
        (``pages/NNN.md``), ONLY when the page is DEFINITELY complete under the
        CURRENT run fingerprint.  Returns ``None`` on ANY doubt — the caller then
        reprocesses the page.  This is the load-bearing conservative gate: a
        false ``None`` only re-OCRs a page that was already done (wasteful but
        safe); a false non-``None`` would SKIP an unfinished page (silent data
        loss) and must never happen.

        Skip is granted iff ALL hold:
          * ``pages/NNN.json`` exists and parses as JSON.
          * ``terminal`` is exactly ``True`` (a provisional ``terminal=False``
            mid-run flush is NEVER skippable — the page may not be finished).
          * ``run_fingerprint`` equals the current run's fingerprint EXACTLY (a
            model / prompt / render-dpi / flag change yields a different
            fingerprint, forcing re-OCR of affected pages).
          * ``input_checksum`` equals the CURRENT input PDF's checksum EXACTLY (a
            changed input at the same relative path can never reuse a stale
            fragment — the doc-level RootIndex gate catches this on the fast
            path, but a partial-doc resume / ``--reprocess`` re-enters the loop
            where only this inner check stands between us and stale-output reuse).
          * The winning output's status is exactly ``SUCCESS`` and the body is
            NOT a page-failure marker (a timed-out / ERROR / lossy-fallback page
            written terminal at assemble must be RE-OCR'd, never skipped) --
            UNLESS the page carries a GH-353 table-judge-ladder ``REJECTED``
            disposition (see below), the FIRST of four deliberate exceptions.
          * The winning output's ``audit_passed`` is exactly ``True`` (GH-161).
            Status says the extraction succeeded as an OPERATION; only the audit
            verdict says the CONTENT was accepted.  A judge-rejected scanned page
            keeps status SUCCESS with ``audit_passed=False`` and must be re-OCR'd
            -- again subject to the same ``REJECTED``-disposition exception.
          * ``pages/NNN.md`` exists and is readable.
          * The serialised ``winning_output`` is present and rebuilds into a
            ``PageOutput`` without error.

        #1192, the FOURTH deliberate exception: an earlier-OCR page (#1156) whose
        model reading was ACCEPTED is demoted to WARNING only because one reading of
        a scan must be MARKED rather than CHECKED, never because a check found
        anything wrong. It is final for the same input and config, so it is
        skip-and-kept; see ``_resume_prior_ocr_reading_was_accepted`` for the
        clause-by-clause scope. The REJECTED half of that family -- the fail-closed
        floor -- is deliberately NOT admitted and keeps re-reading on every resume.

        GH-353 TICKET-D1b, the first deliberate exception: a page whose sidecar
        ``table_ladder_disposition`` is ``FailureMode.TABLE_REJECTED`` **and
        whose ``table_ladder_incomplete`` is false** skips
        the two checks above and IS skip-and-kept even though C3's
        ``_apply_ladder_disposition_guard`` demotes such a page's finalized
        output to ``status=WARNING, audit_passed=False``. REJECTED is a
        corroborated CONTENT verdict (both ladder rungs looked and said no),
        not an infra doubt, so under the SAME input+config it is final --
        unlike every other condition here, which reprocesses on ANY doubt.
        GH-359 (cubic P1) narrows the exception: it is forfeited when assemble
        had to backfill a terminal for any emitted table on the page. The
        disposition is a page-level reduction, so a page holding one REJECTED
        table keeps ``TABLE_REJECTED`` even when a second table was never
        witnessed; without the flag that page would be skip-and-kept forever
        and the unwitnessed table could never be looked at.
        ``FailureMode.TABLE_UNVERIFIED`` gets NO such exception: the ladder
        ran out of witnesses/rungs without an answer, which IS infra-shaped
        doubt, so an UNVERIFIED page falls through the SUCCESS/audit checks
        like any other unresolved page and is reprocessed. Both dispositions
        are covered by ``run_fingerprint`` above, which already binds B1's
        ladder extras (flag, rung identities, timeout, prompt digest) -- a
        changed rung config forces reprocessing before either disposition is
        ever consulted.

        The fragment is body-only (no ``## Page N`` header), so its text is used
        verbatim as ``PageOutput.text``; the sidecar restores status / engine /
        provider / audit verdict and the PageState decision flags.
        """
        import json

        try:
            from ocr_output_contract import doc_dir_for, relative_key, safe_checksum

            from socr.core.manifest import engine_ships_native_text, is_page_failed_marker
            from socr.core.verdict import PageVerdict

            scan_root = self._scan_root or state.handle.path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
            pages_dir = doc_dir / "pages"
            sidecar_path = pages_dir / f"{page_num:05d}.json"
            frag_path = pages_dir / f"{page_num:05d}.md"

            # Both artefacts MUST be present.  A missing sidecar OR fragment means
            # the page never reached the authoritative assemble-time flush.
            if not sidecar_path.is_file() or not frag_path.is_file():
                return None

            # Parse the sidecar; a corrupt / truncated file is treated as doubt.
            try:
                meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                return None
            if not isinstance(meta, dict):
                return None

            # terminal MUST be exactly True (not truthy): a provisional sidecar,
            # a missing key, or a non-bool value all force reprocessing.
            if meta.get("terminal") is not True:
                return None

            # Fingerprint MUST match the current run EXACTLY.  A config / model /
            # flag change yields a different fingerprint and re-OCRs the page.
            if meta.get("run_fingerprint") != self._run_fingerprint():
                return None

            # Input-PDF checksum MUST match the CURRENT input EXACTLY.  Guards the
            # partial-resume / --reprocess path where the outer RootIndex gate
            # does not fire: a different PDF at the same relative path must never
            # reuse this fragment.  An unreadable input (safe_checksum None) or a
            # missing recorded checksum can never match a real digest.
            recorded_checksum = meta.get("input_checksum")
            current_checksum = safe_checksum(state.handle.path)
            if not recorded_checksum or recorded_checksum != current_checksum:
                return None

            # #1145 resume rule (a): a ``verdict`` MUST be present, and must be a dict.
            # A sidecar written before #1145 has none, and many such pages are SUCCESS
            # with ``audit_passed=True``, so every gate below would pass and the page
            # would be skipped -- shipping unmarked for ever, which is the defect this
            # ticket removes. No verdict is doubt, and doubt re-OCRs. The verdict is
            # NEVER synthesised for an old sidecar: that would vouch for bytes no check
            # on this build ever saw.
            #
            # In practice ``socr_source_digest`` inside ``run_fingerprint`` already
            # forces this, since #1145 changes shipped source. This condition makes it
            # true by construction rather than by a side effect, so a build that reaches
            # these sidecars by some other route still reprocesses them.
            # It must also PARSE. Validated here, in the one place that decides doubt,
            # so the restore below can read it with no error path of its own: a restore
            # that swallowed a parse failure would fall back to recomputing, which is
            # exactly what rule (b) forbids.
            if not isinstance(meta.get("verdict"), dict):
                logger.debug(
                    "#1145: p%d not resumed; its sidecar carries no page verdict", page_num
                )
                return None
            try:
                PageVerdict.from_dict(meta["verdict"])
            except Exception as exc:
                logger.debug(
                    "#1145: p%d not resumed; its sidecar verdict does not parse (%s)",
                    page_num,
                    exc,
                )
                return None

            # P4-R (cold review round 1, finding 5): the sidecar was written by a
            # run whose equation lane never reached a provider. Provider
            # availability is transient and invisible to the fingerprint, so
            # everything above can match while the page still has an unread
            # equation on it. Refuse the skip when a provider is available NOW;
            # keep it when there is still none, so a genuinely offline rerun is
            # not forced to redo work it cannot do any better.
            if meta.get("equation_lane_retry_pending") is True:
                ps_now = state.pages.get(page_num)
                if ps_now is not None and self._is_equation_region_lane_page(page_num, ps_now):
                    profile, _reason = self._equation_lane_provider()
                    if profile is not None:
                        logger.debug(
                            "PP-5: p%d not resumed; its equation lane had no provider and "
                            "one is available now",
                            page_num,
                        )
                        return None

            # GH-367: fingerprint+checksum matched, so this sidecar is for
            # the current run configuration. Restore the per-table lift
            # record even when the page itself is NOT skippable
            # (UNVERIFIED reprocess): without it, bind() re-fires and
            # silently re-clamps a table whose contradictions were
            # already disproved.
            #
            # #1205 round 2 (Argon P1-4): not on a page whose text layer may not serve
            # as evidence. ``bind()`` is a geometric check against that layer, so a
            # restored adjudication is the layer's verdict on a reading, carried into a
            # run that would refuse to recompute it -- in either direction, since the
            # record both clears contradictions and preserves them.
            # #1205 round 3 (Argon P1-1): the UNION, computed HERE. This gate runs
            # BEFORE ``_restore_terminal_page_state`` copies the sidecar's suspicion onto
            # the page, so reading the live flag alone let a page whose SIDECAR says
            # suspect -- the run that wrote these records -- restore them because this
            # run's analysis happened to say otherwise. Measured: the record was applied
            # even on a page the gate then refused.
            _suspect_either_way = bool(meta.get("prior_ocr_layer_suspect", False)) or not (
                layer_is_admissible_evidence(state.pages.get(page_num))
            )
            if not _suspect_either_way:
                self._apply_binding_adjudication_meta(state, page_num, meta)

            # #1205 round 4 (Argon P1): REPROCESS, do not patch. A sidecar that carries a
            # record the layer caused, on a page that is suspect now, is not a terminal
            # ledger hit at all -- the page is read again, and this run's own producers
            # (all gated) decide it. Round 3 instead dropped those records at restore and
            # left three paths behind: the terminal skip itself, the ungated disposition,
            # and the assemble-time backfill that re-emitted what had been dropped.
            #
            # Returning None here is the WHOLE fix, because the restore never runs for a
            # page the gate refuses (both call sites are ``if resumed is not None``). So
            # nothing downstream needs a second guard, and round 3's replay-drop is now
            # dead code -- removed with this commit rather than left to rot.
            #
            # The cost is bounded and small: within one socr version the gated producers
            # CANNOT write such a record, so this fires only where suspicion changed
            # between runs -- a sidecar from before the page was flagged, or from a build
            # without these gates. Rare by construction, and the re-read is the honest
            # answer when the evidence behind the old verdict is no longer admissible.
            _layer_caused = _sidecar_layer_caused_records(meta) if _suspect_either_way else []
            if _layer_caused:
                logger.debug(
                    "PP-5: p%d not resumed; its sidecar carries %s, caused by a text "
                    "layer that may not serve as evidence on this run",
                    page_num,
                    ", ".join(sorted(set(_layer_caused))),
                )
                return None

            # P1: the sidecar was written by a run whose table judge ladder
            # encountered transient rung unavailability. When a rung is attemptable
            # NOW, refuse the skip so the page is re-judged. When rungs remain
            # unavailable, do not force reprocessing here: permit an otherwise-valid
            # D1b REJECTED restore (which carries the latch forward in
            # _restore_terminal_page_state), while UNVERIFIED pages will fall through
            # to reprocess via the audit/status gate below.
            if meta.get("table_judge_retry_pending") is True:
                sidecar_rungs = meta.get("table_judge_retry_rungs")
                if self._table_judge_rung_available_now(
                    [str(k) for k in sidecar_rungs] if isinstance(sidecar_rungs, list) else []
                ):
                    logger.debug(
                        "PP-5: p%d not resumed; table judge rung was unavailable, reachable now",
                        page_num,
                    )
                    return None

            # GH-353 TICKET-D1b: the table judge ladder's REJECTED terminal is a
            # DELIBERATE exception to "doubt reprocesses" -- a REJECTED verdict is
            # a corroborated CONTENT judgment (rung 1 + rung 2 both looked and
            # said no; see ``judge/table_ladder.py``), not an infra doubt, so it
            # is final for the SAME input+config and must skip-and-keep rather
            # than fall through the SUCCESS/audit_passed checks below (which a
            # REJECTED page's finalized output never satisfies -- C3's
            # ``_apply_ladder_disposition_guard`` demotes it to
            # ``status=WARNING, audit_passed=False`` precisely so a naive resume
            # gate would refuse to skip it). UNVERIFIED is the opposite case: the
            # ladder ran out of witnesses/rungs without an answer, which IS an
            # infra-shaped doubt, so it deliberately gets NO exception here and
            # falls through to reprocess like any other non-SUCCESS page.
            # ``run_fingerprint`` above already binds B1's ladder extras (flag,
            # rung identities, timeout, prompt digest), so a changed rung
            # config already forced reprocessing before this line is reached --
            # this check never needs to re-verify rung identity itself.
            # The full winning PageOutput dict must be present and rebuildable.
            # Read BEFORE the D1b exception is decided: the exception's scope
            # depends on what actually shipped, not on the disposition alone.
            winning = meta.get("winning_output")
            if not isinstance(winning, dict) or not winning:
                return None

            # #913/#990: the CURRENT analysis wins over the cached page. A cached
            # native-text winner (native or chart lane) written by a run whose sign scan
            # was clean must not be restored as SUCCESS when this run's scan hits or
            # fails: the fresh flag is not in the run fingerprint, and the restore below
            # would otherwise overwrite it with the cached ``needs_ocr_enhancement``.
            ps_fresh = state.pages.get(page_num)
            if ps_fresh is not None:
                # The PDF analysis runs again before resume; it is authoritative in
                # both directions, including a detector that now succeeds. Sparse
                # sidecars omit the empty report and a false scan-failed flag.
                findings = meta.get("native_numeric_defects", [])
                failed = meta.get("native_numeric_defect_scan_failed", False)
                if (
                    not isinstance(findings, list)
                    or type(failed) is not bool
                    or findings != ps_fresh.native_numeric_defects
                    or failed != ps_fresh.native_numeric_defect_scan_failed
                ):
                    return None
                if has_unresolved_native_numeric_defect(ps_fresh):
                    from socr.core.pass_trace import TraceResult, trace_from_dicts
                    from socr.core.verdict import (
                        PRIOR_OCR_AGREEMENT_REASON,
                        output_ships_native_numeric_layer,
                    )

                    try:
                        cached_output = PageOutput.from_dict(winning)
                    except (KeyError, TypeError, ValueError):
                        return None
                    if meta.get("native_text_spliced") is True or output_ships_native_numeric_layer(
                        cached_output, ps_fresh
                    ):
                        return None
                    # The PASS trace and sparse prior-OCR agreement key are the
                    # authority for an OCR verdict certified by this layer. Older
                    # SUCCESS sidecars with no readable trace are unsafe too.
                    checks = trace_from_dicts(meta.get("checks"))
                    if meta.get("prior_ocr_layer_agreement") is True or (
                        not checks and winning.get("status") == PageStatus.SUCCESS.value
                    ):
                        return None
                    if checks and any(
                        check.result is TraceResult.PASS
                        and (
                            check.check in {"text_layer_numbers", "prior_ocr_layer_agreement"}
                            or (
                                check.check == "prior_ocr_layer"
                                and check.reason == PRIOR_OCR_AGREEMENT_REASON
                            )
                        )
                        for check in checks
                    ):
                        return None
            if (
                ps_fresh is not None
                and minus_as_digit_suspect(ps_fresh)
                and engine_ships_native_text(winning.get("engine"))
            ):
                logger.debug(
                    "PP-5: p%d not resumed; its cached native text is suspect under the "
                    "current sign scan",
                    page_num,
                )
                return None
            # #960: same for garbled math flagged by THIS run's analysis.
            if (
                ps_fresh is not None
                and garbled_math_suspect(ps_fresh)
                and engine_ships_native_text(winning.get("engine"))
            ):
                logger.debug(
                    "#960: p%d not resumed; the current analysis flags garbled math",
                    page_num,
                )
                return None
            # GH-994: same for a flattened table flagged by THIS run's analysis: a cached
            # SUCCESS written before the detector existed must not be restored.
            if (
                ps_fresh is not None
                and table_not_reconstructed_suspect(ps_fresh)
                and engine_ships_native_text(winning.get("engine"))
            ):
                logger.debug(
                    "GH-994: p%d not resumed; the current analysis flags a flattened table",
                    page_num,
                )
                return None

            disposition_raw = meta.get("table_ladder_disposition")
            # GH-359 (cubic P1): the exception is for a page whose tables were
            # ALL adjudicated. If assemble had to backfill a terminal for any
            # emitted table here, "both rungs looked and said no" is false for
            # that table, so the page falls through and is reprocessed.
            #
            # P2 / GH-317 (cold review round 1, finding 2): and the exception is
            # about a JUDGED TABLE, never about a page whose every ladder rung
            # was refused. Those two can co-occur -- a rejected rung output can
            # record TABLE_REJECTED while still authoring no usable grid, so the
            # page ships the fail-closed floor. Without this clause D1b bypasses
            # the SUCCESS and audit_passed gates, and the only guard left is
            # ``is_page_failed_marker``, which deliberately returns False for a
            # REGIONAL floor (marker surrounded by preserved prose). The floored
            # page would then be restored verbatim and never re-OCR'd. The floor
            # is a page-level fail-closed disposition; it is never skippable.
            # #713: the timeout floor ships the SAME fail-closed bytes under a
            # different reason, so it forfeits the content-terminal exception on
            # exactly the same grounds. Keying this on one enum value alone would
            # have re-opened the hole the moment the floor gained a second mode.
            # #714 round 2: the text-table floor ships those same fail-closed
            # bytes under a third reason and forfeits the exception on the same
            # grounds. (This is the "keying on one enum value alone" hole the
            # comment above warns about, opening a second time.)
            floor_shipped = winning.get("failure_mode") in (
                FailureMode.STRUCTURE_CLASS_LADDER_EXHAUSTED.value,
                FailureMode.PAGE_JUDGE_TIMEOUT.value,
                FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE.value,
            )
            # P1 (owner ruling Q2): WITHHELD is a CONTENT terminal for exactly
            # the same reason REJECTED is -- the readers looked and said no, and
            # then two independent guards failed to overrule them. It gets the
            # same exception, forfeited under the same two conditions. The one
            # extra thing it needs is below: a withheld page's fragment may BE a
            # whole-page failure marker (that is what withholding produces when
            # the GH-520 coverage proof does not hold), and the unconditional
            # marker refusal further down would otherwise defeat the exception
            # silently and re-judge the page forever.
            is_content_terminal = (
                disposition_raw
                in (FailureMode.TABLE_REJECTED.value, FailureMode.TABLE_WITHHELD.value)
                and not bool(meta.get("table_ladder_incomplete"))
                and not floor_shipped
            )
            if is_content_terminal and disposition_raw == FailureMode.TABLE_WITHHELD.value:
                # A withheld page that ALSO shipped the structure-class floor
                # forfeits the exception, the same way a REJECTED one does. The
                # shipped failure mode now says TABLE_WITHHELD on both, so the
                # floor is read from the persisted page DISPOSITION instead --
                # ``_select_and_finalize_page`` deliberately keeps
                # ``STRUCTURE_CLASS`` there for exactly this. A floored page is
                # never skippable: nothing authored a grid, so "we read the
                # table and rejected it" is not what happened.
                persisted = meta.get("disposition")
                if (
                    isinstance(persisted, dict)
                    and persisted.get("primary_reason") == "structure_class"
                ):
                    is_content_terminal = False
            is_ladder_withheld = (
                is_content_terminal and disposition_raw == FailureMode.TABLE_WITHHELD.value
            )
            is_ladder_rejected = is_content_terminal

            # #713, the SECOND deliberate exception (Astra, 2026-09-10): a page
            # that shipped WARNING / ``JUDGE_TIMEOUT_LADDER_ACCEPTED`` under a
            # verified acceptance credential. Without it the credentialed page is
            # re-OCR'd on every resume forever -- it is WARNING with
            # ``audit_passed=False`` by construction, which is exactly what the
            # two gates below refuse -- so the work never converges and a page
            # whose tables were positively accepted is repeatedly re-judged
            # against a judge that may time out again.
            #
            # Deliberately NARROWER than the REJECTED exception above: that one
            # is granted on a disposition alone, this one re-verifies the whole
            # credential against the persisted record, and additionally requires
            # the FRAGMENT ON DISK to hash to the finalized digest the credential
            # recorded. Authority is never synthesized from an old log event: the
            # credential is the only admissible evidence, and any mutation of the
            # body, a different input, a different attempt identity or a changed
            # run fingerprint drops through to a full revalidation.
            is_credentialed_judge_timeout = self._resume_credential_holds(state, winning)

            # #1145 slice 3, the THIRD deliberate exception, and the same argument as the
            # two above: a page demoted ONLY because a check can never run is a CONTENT
            # verdict, not an infra doubt.
            #
            # Found by the equation lane's own resume tests failing, not by review, and it
            # is not a test-expectation problem: the demotion makes these pages WARNING, the
            # gate below requires SUCCESS, so every resume re-OCR'd all 399 of them and
            # re-called the equation model. Forever -- the next run demotes them again, so
            # the work never converges. That is the precise failure #713's exception exists
            # to prevent ("re-OCR'd on every resume forever ... so the work never
            # converges"), reached through a new door.
            #
            # Narrow on purpose. It admits a page only when EVERY non-PASS clause in the
            # verdict its own run published is one of the permanently-unverifiable classes
            # -- the lane cannot ever verify the semantics of an attached reading, because
            # ``semantic_fidelity_verified`` is a hardcoded ``False`` and nothing computes
            # it -- so reprocessing cannot change the answer and buys nothing but cost. A
            # page carrying any OTHER clause alongside is NOT admitted: that clause may well
            # be an infra doubt, and this exception must not become a general "WARNING pages
            # resume" rule.
            #
            # What this branch is protected by, stated exactly, because the first draft of
            # this comment claimed "the fragment digest" and that was wrong: the fragment
            # digest check below runs only under ``is_credentialed_judge_timeout``. This
            # branch has the run fingerprint (which hashes every shipped ``socr`` source
            # file, so any change to this logic re-OCRs the page), the input checksum, the
            # verdict's presence AND successful parse, the non-empty-body and
            # failed-marker-body refusals, and the label-canonicalisation check -- the same
            # protections the ordinary SUCCESS path has, and no more. A hand-edited or
            # truncated fragment therefore restores verbatim here exactly as it does on the
            # SUCCESS path: a property of the ledger that predates this branch rather than
            # one it introduces. Closing it properly needs a finalized-body digest recorded
            # for this class, which nothing records today; #713 had to mint a credential to
            # get one. Noted rather than half-built.
            is_permanently_unverifiable = _resume_verdict_is_permanently_unverifiable(
                meta.get("verdict"), winning.get("failure_mode")
            )
            # #1185: the two ``text_layer_numbers`` modes are written ONLY by the verdict
            # demotion of a SUCCESS page, which makes it WARNING. A sidecar carrying one
            # with any other status is not a page this run demoted, so doubt reprocesses
            # (found by ``test_non_success_status_reprocessed``: an ERROR page kept for
            # ever on the strength of its mode alone).
            if is_permanently_unverifiable:
                from socr.core.result import FailureMode as _FM
                from socr.core.verdict import LAYER_CHECK_MODES

                try:
                    _mode = _FM(str(winning.get("failure_mode") or ""))
                except ValueError:
                    _mode = None
                # #1251: this mode too is written only by the verdict demotion of a SUCCESS page.
                if (
                    _mode in LAYER_CHECK_MODES
                    or _mode is _FM.READING_UNCORROBORATED
                    or _mode is _FM.PAID_READING_AFTER_DISPUTE
                ) and winning.get("status") != PageStatus.WARNING.value:
                    is_permanently_unverifiable = False

            # #1187 round 5 (Argon P1-2c): a crop this lane FAILED to render is retried,
            # and the mode cannot be what says so. ``FIGURE_RENDER_FAILED`` is deliberately
            # absent from ``PERMANENTLY_UNRESOLVABLE_MODES`` -- but a page carrying another
            # lane's clause takes that lane's mode (measured: a render-failed page with a
            # disputed number records ``numbers_disagree_with_text_layer``, which IS
            # permanent), and the transient failure then never came back. The lane's own
            # record of what happened is the authority, so it is read directly: whatever the
            # mode says, a page whose kind is the render failure is reprocessed.
            if is_permanently_unverifiable and str(meta.get("unshipped_figure_kind") or "") in (
                UNSHIPPED_FIGURE_RENDER_FAILED_KIND,
                UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND,
                _figure_presence.PRESENCE_RENDER_FAILED_KIND,
            ):
                is_permanently_unverifiable = False

            # #1192, the FOURTH deliberate exception, and the same argument as the three
            # above: an earlier-OCR page whose model reading was ACCEPTED is demoted only
            # because one reading of a scan must be MARKED rather than CHECKED, never
            # because anything was found wrong with it. Under the same input and the same
            # fingerprint the next run produces the same reading, the same acceptance and
            # the same mark, so re-OCR'ing it buys nothing and the work never converges --
            # ~141,000 such pages on the Fed corpus at a measured 3.39 GPU-s each.
            #
            # The REJECTED half of the same family is deliberately NOT admitted (a pending
            # owner ruling): its reading was refused, and a different rung might yet read
            # it, which is not true of one already accepted. See the predicate for the
            # clause-by-clause scope.
            is_accepted_prior_ocr_reading = _resume_prior_ocr_reading_was_accepted(
                meta,
                winning,
                flagged_by_this_run=bool(
                    ps_fresh is not None and getattr(ps_fresh, "prior_ocr_layer_suspect", False)
                ),
            )

            if not (
                is_ladder_rejected
                or is_credentialed_judge_timeout
                or is_permanently_unverifiable
                or is_accepted_prior_ocr_reading
            ):
                # Status MUST be SUCCESS.  A page written terminal at assemble time
                # with an ERROR / WARNING / timed-out output (e.g. a cascade-halt page
                # whose best_output is the ERROR attempt, or a flagged native fallback)
                # is NOT a clean result — re-OCR it, never skip it.
                if winning.get("status") != PageStatus.SUCCESS.value:
                    return None

                # GH-161: the audit verdict MUST be an explicit pass.  Status alone is
                # not a quality signal — it says the extraction SUCCEEDED as an
                # operation, not that the content was accepted.  Agentic best-effort
                # (``_best_effort`` in pipeline/agentic.py, reached when the judge
                # accepted nothing) keeps the most trustworthy attempt with its
                # provider status still SUCCESS while ``att.output.audit_passed =
                # att.accepted`` makes it False; on a SCANNED page no native fallback
                # exists to demote that winner, so ``_winning_page_output`` returns it
                # verbatim and the sidecar records status="success" beside
                # audit_passed=false.  Skipping there restores text that EVERY judge
                # rejected — silent corpus poisoning on resume, and the one gate
                # condition that the born-digital sibling of this shape (demoted to
                # WARNING) never needed.  Exactly ``True``, mirroring ``terminal``: a
                # missing key or a non-bool is doubt, and doubt re-OCRs.
                if winning.get("audit_passed") is not True:
                    self._record_ledger_audit_reject(state, page_num, winning)
                    return None

            # Read the authoritative body fragment.
            try:
                body = frag_path.read_text(encoding="utf-8")
            except OSError:
                return None

            # A page-failure marker body is honesty, not content: never skip it.
            # P1 exception: a WITHHELD page's marker is not an unfinished page,
            # it is the finished, ruled outcome -- the table's bytes were
            # deliberately not shipped. Refusing it here would make every
            # withheld page reprocess on every resume and never converge, which
            # is the failure the content-terminal exception exists to prevent.
            if not body.strip():
                return None
            if is_page_failed_marker(body) and not is_ladder_withheld:
                return None

            # #713: body identity for the credentialed exception. The credential
            # binds the CANDIDATE bytes the ladder judged; the fragment on disk is
            # those bytes plus the disclosure notes finalization appended, so the
            # candidate digest cannot check it and the finalized digest recorded
            # at finalization is what does. A rewritten fragment (a later
            # ``_rewrite_all_fragments`` pass, a hand edit, a truncated write)
            # therefore revalidates rather than being restored on the strength of
            # a credential describing bytes that are no longer there.
            if is_credentialed_judge_timeout:
                from socr.core.page_credential import TableAcceptanceCredential, sha256_text

                cred = TableAcceptanceCredential.from_dict(
                    winning.get("table_acceptance_credential") or {}
                )
                if cred is None or not cred.finalized_sha256:
                    return None
                if cred.finalized_sha256 != sha256_text(body):
                    logger.debug(
                        "#713: p%d fragment does not match the credential's finalized "
                        "body digest; revalidating",
                        page_num,
                    )
                    return None

                # #713 round 3 (Astra P1): the record on disk can be OLDER than
                # what the live run knows. A sidecar written before any rung
                # refused these bytes still verifies against itself perfectly --
                # the credential, the fingerprint and the fragment digest all
                # agree -- so nothing above can see that a completed verdict has
                # since refused this exact candidate. Restoring it there would
                # let a stale credential re-acquire authority the selection path
                # already retires, and the two gates would disagree about the
                # same page.
                #
                # The refusal is keyed to the CANDIDATE identity the credential
                # verified, not to the finalized body, because a rejection is
                # recorded over the bytes the judge was given.
                from socr.core.manifest import rejection_of_reading

                superseded = rejection_of_reading(
                    state.pages.get(page_num),
                    frozenset(
                        d
                        for d in (
                            cred.candidate_sha256,
                            cred.finalized_sha256,
                            sha256_text(body),
                        )
                        if d
                    ),
                )
                if superseded is not None:
                    logger.debug(
                        "#713: p%d ledger credential is superseded by a completed "
                        "refusal of the same reading; revalidating",
                        page_num,
                    )
                    return None

            # #688: derived evidence keyed to PRE-canonicalisation bytes is
            # INVALIDATED, never dual-keyed. This ledger entry's audit verdict,
            # ``markdown_sha256`` and ``markdown_table_identity`` were all
            # computed over the body as written; if that body is not already
            # canonical, the verdict describes bytes that would not ship, so
            # the page is reprocessed rather than lifted. Reprocessing runs the
            # boundary and writes a canonical fragment, so this converges in one
            # pass and cannot loop.
            #
            # It is inert in practice: ``_socr_source_digest`` hashes every
            # shipped ``socr`` ``.py`` file into ``_run_fingerprint``, so a page
            # made terminal by a socr that predates this change already fails
            # the fingerprint gate above and never reaches here. This is the
            # guard for the case the fingerprint cannot see -- a body assembled
            # by a path that never crossed the boundary.
            if canonicalize_table_labels(body)[1]:
                logger.debug("#688: p%d ledger body is not label-canonical; reprocessing", page_num)
                return None

            try:
                page_out = PageOutput.from_dict(winning)
            except Exception:
                return None

            # The fragment is the authoritative body bytes; prefer it over the
            # serialised text so a post-OCR fragment rewrite (figures / phantom
            # strip from a prior completed assemble) is honoured on resume.
            page_out.text = body
            page_out.page_num = page_num
            # #1266 round 3 (Astra P0): the floor credential certifies the bytes it was
            # bound to; a fragment that differs from them does not inherit it.
            from socr.core.manifest import table_floor_credential_holds

            if page_out.table_floor_body and not table_floor_credential_holds(page_out):
                from socr.core.manifest import SCANNED_PROSE_RECOVERED_NOTE

                # round 4: the recovery facts go with the credential they relied on.
                page_out.table_floor_body = False
                page_out.table_floor_digest = ""
                page_out.scanned_prose_recovered = False
                page_out.audit_notes = [
                    n for n in (page_out.audit_notes or []) if n != SCANNED_PROSE_RECOVERED_NOTE
                ]
            return page_out
        except Exception as exc:  # never let the ledger read break a run
            logger.debug("PP-5 ledger read failed for p%d (%s); reprocessing", page_num, exc)
            return None

    def _probe_backend_idle(self) -> bool:
        """Liveness probe for THIS RUN's VLM backend, behind a swappable seam.

        GH-222: the cascade-halt guard used to call ``probe_ollama_idle()`` with
        no arguments, and that function defaulted to a hardcoded
        ``http://localhost:11434``.  On any deployment that does not run an
        Ollama daemon there — vLLM, HPC, a remote Ollama host — the probe
        reported the backend dead for a perfectly healthy machine, so a single
        timeout anywhere in the ladder truncated the document and blamed a
        hardware failure that never happened.  ``--strict-local`` on a vLLM
        backend is the worst case: the ladder is local-only, so one slow page
        ends the run.

        Which server is asked follows ``qwen_backend`` through
        ``OPENAI_COMPATIBLE_BACKENDS`` — the SAME predicate ``make_table_reader``
        uses to decide which server to send crops to, so the probe and the reader
        can never end up asking about different machines.  A vLLM/SGLang backend
        is probed at ``qwen_vllm_url``; anything else is an Ollama daemon, whose
        host is RESOLVED (explicit config, then ``OLLAMA_HOST``, then the
        localhost default) rather than assumed.  ``auto`` resolves to a local
        Ollama daemon everywhere else in this codebase, so it probes Ollama here
        too; deriving "vLLM" from a non-default ``qwen_vllm_url`` alone would
        make the probe disagree with the crop reader, which is the class of bug
        this is fixing.

        ``backend_probe`` remains as an override seam for a backend socr does not
        model, but the default path no longer depends on a caller knowing to
        assign it.

        Deliberately unchanged here: WHICH attempts arm the guard.  ``_had_timeout``
        still scans every attempt and still matches the bare substring
        ``"timeout"``, so a cloud-provider timeout or a judge's free-prose remark
        can still arm it.  Narrowing that needs the timed-out attempt to carry
        its backend identity (#159), which is #221/#227's dependency, not this
        one's — and #227 warns that fixing half of that pair makes behaviour
        worse.  This change only stops the probe asking the wrong machine; it
        does not change what the probe can detect.
        """
        probe = getattr(self, "backend_probe", None)
        if probe is not None:
            return bool(probe())
        # Module-level names on purpose: existing tests patch
        # ``socr.pipeline.orchestrator.probe_ollama_idle``, and routing around
        # that name would silently neuter every one of those patches.
        if self._local_backend_is_openai_compatible():
            # #1062: the canary must ask for the model OCR actually requests
            # (``resolve_qwen_intent``: a pinned model, else ``qwen_vllm_model``,
            # the name vLLM serves), not the Ollama tag ``_default_canary_model()``
            # falls back to; vLLM answers an unknown model with an error, which
            # read as "wedged" and halted the document. A blank name keeps the
            # default canary rather than sending an empty ``model``.
            from socr.engines.qwen import resolve_qwen_intent

            _backend, served_model = resolve_qwen_intent(self.config)
            return probe_openai_server_idle(self.config.qwen_vllm_url, model=served_model or None)
        return probe_ollama_idle(self._local_backend_host())

    def _restore_terminal_page_state(
        self, state: DocumentState, page_num: int, page_out: PageOutput, output_dir: Path
    ) -> None:
        """Populate ``PageState`` from a resumed terminal page (PP-5).

        Mirrors what the live loop sets for a freshly-processed page: appends the
        reconstructed output to ``attempts``, sets it as ``best_output``, restores
        the PageState decision flags from the sidecar so downstream status
        demotion (native fallback, judge rejection, table-structure loss) behaves
        identically to a non-resumed run, AND folds the page's recorded cost into
        ``state.engine_runs`` so ``state.total_cost`` matches a live run.  The
        latter matters for budget correctness: later pages compute their
        remaining budget from ``state.total_cost``; without the resumed page's
        spend the loop could over-route / overspend on resume.  Best-effort: a
        flag-restore failure is non-fatal (the body text is already correct).
        """
        import json

        ps = state.pages.get(page_num)
        if ps is None:
            return
        state.resumed_pages.add(page_num)
        ps.attempts.append(page_out)
        ps.best_output = page_out

        # Read the sidecar BEFORE metering: the page's total spend lives there,
        # and it is not the winning output's own cost whenever the ladder paid
        # for a rung it rejected (round 4).
        meta: dict = {}
        try:
            from ocr_output_contract import doc_dir_for, relative_key

            scan_root = self._scan_root or state.handle.path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
            sidecar_path = doc_dir / "pages" / f"{page_num:05d}.json"
            meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("PP-5: sidecar unreadable for p%d (%s)", page_num, exc)

        # #1145 resume rule (b): the restored page carries the verdict its ORIGINAL run
        # published; the seam never recomputes one for it. ``_rewrite_all_fragments``
        # re-runs the whole seam at assemble over every page including the skipped ones,
        # and a skipped page's ``attempts`` is the single frozen winner -- so a clause
        # whose input is not in the sidecar would be silently lost and the page would come
        # back from a resume cleaner than it left. ``PageOutput.table_label_unverified``
        # is exactly such a field today.
        #
        # Assigned, not OR-ed like the flags below: a verdict is one whole statement about
        # one set of bytes, and the bytes are the restored ones.
        #
        # Deliberately placed OUTSIDE the flag-restore ``try`` below, whose handler aborts
        # every remaining restore in that block: this assignment must not be able to cost
        # a later one. ``_load_terminal_page`` has already refused the skip unless this
        # key is a dict that PARSES, so the guard here only ever fires if the sidecar read
        # above raced and lost -- which is logged, because the page is then re-marked from
        # a recomputation rather than from its own record.
        from socr.core.verdict import NUMBERS_DROPPED_KIND as _DROPPED_KIND

        ps.persisted_numbers_dropped_events = [
            dict(ev)
            for ev in meta.get("audit_events") or []
            if isinstance(ev, dict) and ev.get("kind") == _DROPPED_KIND
        ]
        # #1294: the same for the words check's event and record.
        from socr.core.verdict import WORDS_MISSING_KIND as _WORDS_KIND

        ps.persisted_words_missing_events = [
            dict(ev)
            for ev in meta.get("audit_events") or []
            if isinstance(ev, dict) and ev.get("kind") == _WORDS_KIND
        ]
        _words_record = meta.get("text_layer_words")
        ps.persisted_text_layer_words = (
            dict(_words_record) if isinstance(_words_record, dict) else None
        )
        # #1251: the page-judge calls of the original run, so the writer leaves the same file.
        if meta.get("judge_calls") is not None:
            (
                ps.judge_calls,
                ps.judge_calls_unrestored,
                ps.judge_calls_prior_unavailable,
            ) = self._load_page_judge_calls(sidecar_path.parent, page_num, meta["judge_calls"])
        raw_verdict = meta.get("verdict")
        if isinstance(raw_verdict, dict):
            from socr.core.verdict import PageVerdict

            ps.published_verdict = PageVerdict.from_dict(raw_verdict)
            # #1183: the trace the original run recorded, replayed unchanged. ``None`` when the
            # sidecar predates it, which the seam states as NOT_RUN for every check.
            from socr.core.pass_trace import trace_from_dicts

            ps.published_checks = trace_from_dicts(meta.get("checks"))
        else:
            logger.warning(
                "#1145: p%d restored without its published verdict; the seam will "
                "recompute one and any clause input missing from the sidecar is lost",
                page_num,
            )

        # Fold the resumed page's cost into total_cost (budget continuity).  An
        # EngineResult mirrors what the live route_page path appends per page.
        # A sidecar written before ``page_cost_usd`` existed falls back to the
        # winner's cost, which is what those runs recorded.
        # Restored VERBATIM, never recomputed: the attempt list this resume just
        # rebuilt holds only the frozen winner, so a recomputation here would
        # discard every rung the original run paid for and refused -- and the
        # assembly re-flush would then write that loss back to disk (round 5).
        # A sidecar written before the field existed falls back to the winner's
        # cost, which is what those runs recorded, and the fallback becomes the
        # page's fact so the next resume is stable.
        page_cost = meta["page_cost_usd"] if "page_cost_usd" in meta else page_out.cost_usd
        ps.page_cost_usd = page_cost
        state.record_engine_run(
            EngineResult(
                document_path=state.handle.path,
                engine=page_out.engine or "resumed",
                status=DocumentStatus.SUCCESS,
                cost=page_cost,
                processing_time=0.0,
            ),
            # Already recorded: the line above restored the persisted fact, and
            # charging it again would double the page's spend on every resume.
            page_nums=(),
        )
        try:
            ps.needs_ocr_enhancement = bool(meta.get("needs_ocr_enhancement", False))
            ps.native_text_spliced = meta.get("native_text_spliced") is True
            ps.native_table_structure_failed = bool(
                meta.get("native_table_structure_failed", False)
            )
            # GH-151 TICKET-B1: restore the grid-shape defect flag so it
            # survives resume instead of evaporating on a resumed run.
            ps.native_table_structure_defective = bool(
                meta.get("native_table_structure_defective", False)
            )
            ps.native_table_emission_defect = str(
                meta.get("native_table_emission_defect", "") or ""
            )
            # GH-346: restored alongside emission, so the resumed PageState
            # carries the same content provenance the sidecar recorded.
            ps.native_table_content_defect = str(meta.get("native_table_content_defect", "") or "")
            # GH-200: restore the header-attribution defect flag so it
            # survives resume instead of evaporating on a resumed run.
            ps.native_table_header_unattributed = bool(
                meta.get("native_table_header_unattributed", False)
            )
            # TR-3: restore per-region verifier flag and D3 PNG ref.
            ps.native_table_unverifiable = bool(meta.get("native_table_unverifiable", False))
            _retry_reason = meta.get("native_table_model_retry", "")
            ps.native_table_model_retry = _retry_reason if isinstance(_retry_reason, str) else ""
            # #1156 (Argon, stack review): without this a resumed page comes back with
            # no suspicion, so the assemble re-flush drops the flag and its mark, and the
            # page reads as checked on evidence nothing can see.
            # Round 2 (Argon P1-4): the UNION of the sidecar and THIS run's live
            # analysis, never an assignment. ``_phase_analyze`` runs on every resume and
            # may have flagged the page from the PDF itself; a sidecar written by a build
            # that could not see the flag (anything before #1156) carries False, and an
            # assignment let that stale False clear the live True -- after which every
            # gate in this file reads the page as admissible and the layer decides it
            # again. Measured: a no-flag sidecar plus a live positive finding restored
            # the per-cell verdict, the binding adjudication and their distrust events.
            # Removing trust is never destructive, so OR is the safe direction.
            ps.prior_ocr_layer_suspect = bool(meta.get("prior_ocr_layer_suspect", False)) or bool(
                getattr(ps, "prior_ocr_layer_suspect", False)
            )
            # #1156 round 1 (Argon C): the flag came back but the LAYER did not, so a
            # re-flush from restored state wrote the sidecar with ``native_text`` empty and
            # dropped ``prior_ocr_layer_text`` -- the one thing Part A retains for Part B to
            # re-finalize from. LIVE since #1192, which admits the accepted half of this
            # family to the ledger: before it, the gate took only a terminal SUCCESS page
            # and a flagged page is always WARNING, so this line was unreachable on a
            # flagged page and was written against the day it stopped being (pinned at the
            # seam by ``test_a_restored_page_keeps_the_retained_layer`` and now on the live
            # path by ``test_gh1192_resume_accepted_prior_ocr.py``).
            # COORDINATION WITH #1207 -- RESOLVED. #1210 merged first and #1207 merged
            # main in, so this line is #1207's version as that note directed: the layer
            # is restored into ``ps.prior_ocr_layer_text`` and NEVER into
            # ``ps.native_text``, which keeps a restored early-return page
            # (``is_born_digital=False``) out of ``--native-only`` eligibility. #1210
            # needs only that the layer survives the restore, which the narrower field
            # gives it; see the #1203 note just below for why the wider one is unsafe.
            _retained_layer = meta.get("prior_ocr_layer_text")
            if isinstance(_retained_layer, str) and _retained_layer:
                # #1203 (Argon, diff review, P0): restored into the retention CARRIER, and
                # no longer into ``native_text``.
                #
                # Part A put it in ``native_text`` because that was the only carrier
                # between this restore and the re-flush. It now has its own, and the
                # re-flush reads ``native_text or prior_ocr_layer_text``, so retention
                # survives for both page classes without this line.
                #
                # Writing ``native_text`` had become unsafe: since #1203 the sidecar key
                # is also written for a page an EARLY RETURN rejected, where
                # ``native_text`` is empty precisely because the layer is not trusted.
                # ``not ps.native_text`` is always true there, so every restored
                # early-return page came back with an earlier OCR run's numbers sitting in
                # the field that makes a page native-eligible under ``--native-only``.
                # ``is_born_digital`` cannot gate it either: this restore never brings
                # that field back, so the gate would be answered from an unrestored field
                # and would always be False.
                ps.prior_ocr_layer_text = _retained_layer
            # #1203 round 1 (owner ruling 2026-10-18): the table the ruling withheld, for
            # the same reason the layer above is restored -- the re-flush rebuilds the
            # sidecar from PageState, so a field that does not come back is a key that
            # disappears, and this one is the whole release path for ~1,700 Fed pages.
            # Defence rather than a live path, and for the same reason: a withheld page is
            # ERROR, so the page ledger never admits it and this restore is not reached in
            # a normal resume. Both halves are pinned
            # (``test_the_withheld_table_survives_a_flush_a_restore_and_a_re_flush``).
            _withheld_table = meta.get("withheld_table_text")
            if isinstance(_withheld_table, str) and _withheld_table:
                ps.withheld_table_text = _withheld_table
            # GH-371: restore failed-region identity for the regional splice.
            # Validate the complete list: one malformed entry invalidates the
            # identity rather than allowing a partial list to select a table.
            raw_ords = meta.get("native_table_unverifiable_ordinals")
            if isinstance(raw_ords, list) and all(
                type(ordinal) is int and ordinal >= 0 for ordinal in raw_ords
            ):
                ps.native_table_unverifiable_ordinals = list(raw_ords)
            else:
                ps.native_table_unverifiable_ordinals = []
            # Validate the expected region count independently; old sidecars
            # have no key and therefore restore the safe zero default.
            raw_count = meta.get("native_table_region_count")
            ps.native_table_region_count = (
                raw_count if type(raw_count) is int and raw_count >= 0 else 0
            )
            raw_idents = meta.get("native_table_region_identities")
            if isinstance(raw_idents, list) and all(type(item) is str for item in raw_idents):
                ps.native_table_region_identities = list(raw_idents)
            else:
                ps.native_table_region_identities = []
            raw_detected = meta.get("detected_table_count")
            ps.detected_table_count = (
                raw_detected if type(raw_detected) is int and raw_detected >= 0 else 0
            )
            # #652 P2a: restore the live run's bbox sanity verdict alongside
            # the bboxes it was computed against. Only a real bool restores;
            # a missing key (older sidecar) or anything else stays ``None``,
            # which ``_table_bbox_sane`` reads as doubt and fails closed on.
            raw_sane = meta.get("table_bbox_sane")
            ps.table_bbox_sane = raw_sane if type(raw_sane) is bool else None
            raw_boxes = meta.get("detected_table_bboxes")
            restored_boxes: list[tuple[float, float, float, float]] = []
            # GH-572 (cubic P2 on #573): the CONTAINER counts as malformed too.
            # The two keys are written together, so a positive count beside
            # anything that is not a list is a corrupt record -- and skipping
            # the loop below left `_detected_invalid` false, restoring exactly
            # the positive-count-with-no-boxes state this normalisation exists
            # to eliminate.
            _detected_invalid = ps.detected_table_count > 0 and not isinstance(raw_boxes, list)
            if isinstance(raw_boxes, list):
                for box in raw_boxes:
                    if not isinstance(box, (list, tuple)) or len(box) != 4:
                        # A malformed entry makes the whole list untrustworthy:
                        # the floor guard reads len(bboxes), and a short list
                        # silently becomes a mismatch that fails closed for the
                        # wrong reason. Drop it all and restore the safe zero.
                        restored_boxes = []
                        _detected_invalid = True
                        break
                    try:
                        x0, y0, x1, y1 = (float(v) for v in box)
                    except (TypeError, ValueError):
                        restored_boxes = []
                        _detected_invalid = True
                        break
                    # The same validity test the detector applies when it
                    # measures one (cubic P2 on #571). The floor guard reads
                    # len(bboxes), so a non-finite or zero-area box restored as
                    # usable would let a matching parser count reopen the splice
                    # on geometry the detector would itself have refused.
                    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
                        restored_boxes = []
                        _detected_invalid = True
                        break
                    restored_boxes.append((x0, y0, x1, y1))
            ps.detected_table_bboxes = restored_boxes
            if _detected_invalid:
                # GH-572: zero the COUNT too, so the restored state matches what
                # the comments above say -- the safe zero. Clearing only the
                # boxes fails closed today by length mismatch, but leaves a
                # count that a later guard reading the count alone would take as
                # evidence, on geometry the detector itself would have refused.
                ps.detected_table_count = 0
            ps.d3_floor_png_ref = str(meta.get("d3_floor_png_ref", ""))
            ps.unchecked_table_kind = str(meta.get("unchecked_table_kind", ""))
            ps.unchecked_table_values = str(meta.get("unchecked_table_values", ""))
            _value_list = meta.get("unchecked_table_value_list")
            ps.unchecked_table_value_list = (
                [str(v) for v in _value_list] if isinstance(_value_list, list) else []
            )
            # P6 cold review round 2: carry run 1's published disposition forward
            # so a resumed re-flush reproduces the sidecar byte for byte. A
            # sidecar written before the field existed restores None and the
            # disposition is recomputed, exactly as it is on a fresh run.
            _restored_disposition = meta.get("disposition")
            ps.resumed_disposition = (
                dict(_restored_disposition) if isinstance(_restored_disposition, dict) else None
            )
            # GH-90: restore scanned-table evidence failure so the scanned floor applies on resume.
            ps.scanned_table_evidence_failed = bool(
                meta.get("scanned_table_evidence_failed", False)
            )
            # #658: DERIVED, not a new sidecar key. The sidecar already
            # persists the winning output's ``failure_mode``, and the scanned
            # floor is the sole writer of both that mode and the flag -- so the
            # reason is already on disk and a second key would only add a way
            # for the two to disagree. It also keeps the P6 sidecar key set
            # frozen (``test_sidecar_only_additive_key_is_disposition``).
            # A pre-ticket sidecar records HALLUCINATION and restores False,
            # which is exactly what that record meant when it was written.
            ps.scanned_table_no_witness = (
                ps.scanned_table_evidence_failed
                and page_out.failure_mode is FailureMode.NO_WITNESS_BACKEND
            )
            # #1203: DERIVED the same way and for the same reason -- no new sidecar key,
            # so the P6 key set stays frozen and the two can never disagree. A sidecar
            # written before this ticket records HALLUCINATION and restores False, which
            # is what that record meant when it was written.
            ps.scanned_table_withheld_unconfirmed = (
                ps.scanned_table_evidence_failed
                and page_out.failure_mode is FailureMode.TABLE_WITHHELD_UNCONFIRMED
            )
            # #1270: DERIVED again, for the same reason. A sidecar written before this
            # ticket records HALLUCINATION and restores False for all three flags, which is
            # what that record meant; it keeps shipping its recorded mode.
            ps.scanned_table_witness_unverifiable = (
                ps.scanned_table_evidence_failed
                and page_out.failure_mode is FailureMode.TABLE_UNVERIFIED_WITNESS
            )
            # #263: restore the shredded-page image ref too, so a resumed run's
            # floor ships marker + image exactly as the first run did instead of
            # silently degrading to a bare marker.
            ps.rotated_shred_png_ref = str(meta.get("rotated_shred_png_ref", ""))
            ps.scanned_figure_png_ref = str(meta.get("scanned_figure_png_ref", ""))
            # #1187: lists only, positively. A sidecar is parsed JSON, so a key written
            # by an older run is absent and a malformed one is not a list; either way the
            # page restores as "this lane said nothing", and the live lane abstains on a
            # resumed page only when it DID say something.
            for _name in _UNSHIPPED_FIGURE_FIELDS:
                _value = meta.get(_name)
                setattr(ps, _name, [str(v) for v in _value] if isinstance(_value, list) else [])
            _kind = meta.get(_UNSHIPPED_FIGURE_KIND_FIELD)
            ps.unshipped_figure_kind = _kind if isinstance(_kind, str) else ""
            # Preserve offline two-reader native_coverage verification across resume:
            # _phase_analyze re-runs text_coverage on the PDF and sets
            # text_coverage_verdict="flagged" / text_ink_unread=True, which would
            # otherwise overwrite sidecar["text_coverage"] on the assemble-time re-flush.
            if meta.get("text_coverage") == "verified_two_reader" and any(
                isinstance(e, dict) and e.get("kind") == "native_coverage_two_reader_verified"
                for e in (meta.get("audit_events") or ())
            ):
                ps.text_coverage_verdict = "verified_two_reader"
                ps.text_ink_unread = False
                ps.text_coverage_unknown = False
            _summary = meta.get("attempts_summary")
            ps.attempts_summary_restored = _summary if isinstance(_summary, list) else None
            ps.chart_asset_render_failed = bool(meta.get("chart_asset_render_failed", False))
            # GH-318: OR, never assign. OCR pages can resume BEFORE chart
            # eligibility runs, while native pages detect first and only then
            # restore their sidecar — a plain assignment would let an older
            # clean sidecar erase a failure this run has already recorded.
            ps.chart_asset_detection_failed = bool(
                getattr(ps, "chart_asset_detection_failed", False)
            ) or bool(meta.get("chart_asset_detection_failed", False))
            # GH-682: OR-restore the three chart-region flags too, mirroring
            # chart_asset_detection_failed above -- and for the same reason: a
            # flag this run already set must survive a sidecar written before
            # the flag existed (or one from a run that never set it), or the
            # demotion these flags drive at the document buckets silently
            # disappears on resume.
            ps.chart_region_render_failed = bool(
                getattr(ps, "chart_region_render_failed", False)
            ) or bool(meta.get("chart_region_render_failed", False))
            ps.chart_region_placement_unresolved = bool(
                getattr(ps, "chart_region_placement_unresolved", False)
            ) or bool(meta.get("chart_region_placement_unresolved", False))
            ps.chart_region_inventory_failed = bool(
                getattr(ps, "chart_region_inventory_failed", False)
            ) or bool(meta.get("chart_region_inventory_failed", False))
            # #1155: OR-restored like its siblings. ``chart_floor_pictures`` and
            # ``chart_floor_clauses`` are deliberately NOT restored: the first is a
            # render cache whose only job is to stop a second render in one process, and
            # the second reaches a resumed page through #1145's ``published_verdict``,
            # which is restored verbatim. This flag is the one of the three that changes
            # what a later PASS does to the bytes.
            ps.chart_floor_body = bool(getattr(ps, "chart_floor_body", False)) or bool(
                meta.get("chart_floor_body", False)
            )
            # #1269: the abstention explains bytes (a bare marker) that carry no other
            # trace of why; it travels with them. A live value wins over the sidecar.
            # Reached only for ledger-skipped pages, which require SUCCESS
            # (``_load_terminal_page``). Floor pages are ERROR and are reprocessed from
            # source on resume, so a sidecar re-flush that recomputes this record (and
            # drops it, together with the status, failure mode and winning output that
            # changed with it) describes a different decision, not a lost reason.
            if not getattr(ps, "chart_floor_abstention", None) and isinstance(
                meta.get("chart_floor_abstention"), dict
            ):
                ps.chart_floor_abstention = dict(meta["chart_floor_abstention"])
            # GH-674: OR-restore, same reasoning as the three chart-region
            # flags above -- a flag this run already set (e.g. a per-page call
            # that ran before the sidecar existed) must not be cleared by an
            # older sidecar that predates this fix or never hit the miss.
            ps.equation_sidecar_skipped = bool(
                getattr(ps, "equation_sidecar_skipped", False)
            ) or bool(meta.get("equation_sidecar_skipped", False))
            # GH-817: max-restore, not OR, because this is a COUNT (how many
            # fabricated refs were redacted from this page), not a disposition
            # flag -- a plain OR would boolean-ise it and silently change the
            # number reported on resume. max() keeps the demotion this run
            # already recorded (any nonzero count still demotes at the
            # ``fabricated_ref_pages`` bucket) while never letting an older
            # sidecar's lower count erase a higher one set this run, and
            # never letting a stale sidecar's count silently grow past what
            # this run actually found either.
            ps.fabricated_image_refs = max(
                int(getattr(ps, "fabricated_image_refs", 0)),
                int(meta.get("fabricated_image_refs", 0)),
            )
            # P4-R: carry the unread-equation latch forward, so a page resumed
            # while STILL offline keeps saying so and is re-read on the first
            # run that has a provider.
            ps.equation_lane_retry_pending = bool(meta.get("equation_lane_retry_pending", False))
            # P1: restore table retry latch (sparse key defaults to False when omitted).
            ps.table_judge_retry_pending = bool(meta.get("table_judge_retry_pending", False))
            restored_rungs = meta.get("table_judge_retry_rungs")
            ps.table_judge_retry_rungs = (
                [str(k) for k in restored_rungs] if isinstance(restored_rungs, list) else []
            )
            ps.judge_rejected = bool(meta.get("judge_rejected", False))
            # MAJOR 7(b): restore the S1 resume-idempotency flag so
            # ``_reaches_structure_class_branch`` can re-derive the bucket
            # membership a resumed run's collapsed ``attempts`` list can no
            # longer prove on its own.
            ps.structure_class_model_kept_on_resume = bool(
                meta.get("structure_class_model_kept", False)
            )
            # GH-353 TICKET-D1a: restore the table judge ladder's durable
            # disposition AND replay its per-table audit events into
            # ``state.events``. Without this, a resumed page's REJECTED /
            # UNVERIFIED verdict would evaporate from ``ps`` (silently
            # reverting the page to un-demoted at C3's manifest guard) and
            # its ``table_ladder_*`` events would be missing from
            # ``state.events`` (silently dropping the page from
            # ``tables_trust.json`` and the assemble-time metadata note,
            # both of which derive from ``state.events`` -- see
            # ``_tables_trust_note`` / ``build_tables_trust``). Restoring the
            # events, never re-judging: no rung is invoked here.
            # #165: restore the damage signal and its coverage evidence before
            # finalization, so the resumed page reaches the same accounting the
            # original run did. OR'd rather than assigned: a live assessment on
            # this run that found damage must never be cleared by a sidecar that
            # predates the field. Evidence is only ever taken from the sidecar
            # when this run recorded none -- a fresh recovery is the better
            # witness, and a stale one must not vouch for it.
            if bool(meta.get("has_unmapped_math_glyphs", False)):
                ps.has_unmapped_math_glyphs = True
                if bool(meta.get("private_use_bullets_only", False)):
                    ps.private_use_bullets_only = True
            if ps.math_recovery_evidence is None:
                restored_evidence = meta.get("math_recovery_evidence")
                if isinstance(restored_evidence, dict):
                    ps.math_recovery_evidence = dict(restored_evidence)
            # #140: same OR'd-restore contract as the PUA evidence immediately
            # above, for the equation lane's coverage record.
            if ps.equation_region_evidence is None:
                restored_eq_evidence = meta.get("equation_region_evidence")
                if isinstance(restored_eq_evidence, dict):
                    ps.equation_region_evidence = dict(restored_eq_evidence)
            disposition_raw = meta.get("table_ladder_disposition")
            ps.table_ladder_disposition = FailureMode(disposition_raw) if disposition_raw else None
            ps.table_ladder_incomplete = bool(meta.get("table_ladder_incomplete"))
            ps.page_retry = meta.get("page_retry") or None
            ps.timings_s = coerce_page_timings(meta.get("timings_s"))
            restored_native_cell = meta.get("native_cell_binding")
            # #1205 round 1b (agreed with the owner of #1206): the per-cell native
            # check abstains COMPLETELY on a page whose text layer may not serve as
            # evidence, and a RESTORED verdict is still a verdict. The live gate sits
            # at the top of ``_run_native_cell_binding_check``; without this one a
            # resume brings the verdicts back from the sidecar and the page is listed
            # untrusted on the strength of a check the live run refused to run. Takes
            # the UNION, like every other evidence decision.
            #
            # Nothing is deleted: the sidecar keeps what its run wrote, so a build that
            # can use it again (one that re-reads the page, or #1156 Part B) still has
            # it. This only refuses to ACT on it now.
            if isinstance(restored_native_cell, dict) and layer_is_admissible_evidence(ps):
                ps.native_cell_binding = dict(restored_native_cell)
            # #1267: the row-binding record is restored under the same abstention as the per-cell
            # one (a suspect layer may neither supply nor keep a binding verdict).
            restored_row_binding = meta.get("row_binding")
            if isinstance(restored_row_binding, dict) and layer_is_admissible_evidence(ps):
                ps.row_binding = dict(restored_row_binding)
                _marked = meta.get("row_binding_contradicted_tables")
                ps.row_binding_contradicted_tables = (
                    [int(i) for i in _marked] if isinstance(_marked, list) else []
                )
                ps.row_binding_table_count = int(meta.get("row_binding_table_count") or 0)
                ps.row_binding_mark_only = bool(meta.get("row_binding_mark_only"))
                _unv = meta.get("row_binding_unverifiable_tables")
                ps.row_binding_unverifiable_tables = (
                    [int(i) for i in _unv] if isinstance(_unv, list) else []
                )
            # #1205 round 2 (Argon P1-4): same guard as the resume gate's own call, for
            # the same reason -- see there.
            if layer_is_admissible_evidence(ps):
                self._apply_binding_adjudication_meta(state, page_num, meta)
            from socr.core.audit_log import AuditEvent
            from socr.judge.table_verdict import (
                TABLE_LADDER_ACCEPTED_KIND,
                TABLE_LADDER_UNVERIFIED_KIND,
            )

            # P4-R joins the allowlist for the same reason D1a wrote it: the
            # lane's dispositions -- above all a presence-guard REJECTION --
            # are the only record that a reading was looked at and refused.
            # Dropping them on resume would leave a page that silently ships
            # native prose with no trace of the refusal.
            from socr.figures.chart_data import SKELETON_SUPPRESSED, SKELETON_UNBOUND

            _skeleton_kinds = (SKELETON_SUPPRESSED, SKELETON_UNBOUND)
            # #635: the skeleton records are keyed by the finding they are
            # about -- the grid AND its binding, (kind, table, sha256, region)
            # -- so replaying a sidecar onto a state that already holds them (a
            # re-restore, or a restore of a page this run also processed)
            # restores every record without doubling any of them. The page's
            # withheld count is then taken over distinct GRIDS, so two records
            # of one grid under two panels still count as the one table it is.
            _seen_skeletons = {
                (
                    e.kind,
                    (e.data or {}).get("table_index"),
                    (e.data or {}).get("sha256"),
                    (e.data or {}).get("region_index"),
                )
                for e in state.events
                if e.page_num == page_num and e.kind in _skeleton_kinds
            }
            restore_kinds = self.resume_restore_kinds()
            # #1205 round 1b: the same abstention for the EVENTS. Three of these four
            # kinds are in ``TABLE_DISTRUST_KINDS``, so replaying them puts the page in
            # ``tables_trust.json`` with a per-cell reason derived from the suspect
            # layer; the fourth is a PASS, which such a layer may not give either.
            # Dropping a contradiction as well as a pass is deliberate and is #1202's
            # own rule: the suspect layer may not supply the contradiction that
            # withholds content any more than the agreement that ships it.
            if not layer_is_admissible_evidence(ps):
                # Round 2 (Argon P1-4): the binding-boundary events belong with the
                # per-cell kinds. ``table_binding_boundary_unresolved`` records which
                # boundary words the LAYER's geometry could not rule out as table
                # content, and it is a non-resolvable distrust kind -- so replaying it
                # lists the page in ``tables_trust.json`` with the layer's reason and
                # blocks its credential. Its companion RESOLVED event goes with it: on
                # such a page neither the doubt nor its clearance is the layer's to give.
                restore_kinds = restore_kinds - self.native_cell_check_event_kinds()
                restore_kinds = restore_kinds - self.row_binding_event_kinds()
                restore_kinds = restore_kinds - {
                    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
                    TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
                    TABLE_BINDING_ADJUDICATED_KIND,
                }
            from collections import Counter as _EventCounter

            # Count ONLY pre-existing (analyze-time) ``table_structure_failed`` events so we
            # suppress duplicating them on resume without collapsing two genuine identical
            # model-side failures recorded in the sidecar.
            _preexisting_tsf = _EventCounter(
                (
                    e.engine or "",
                    e.detail or "",
                    json.dumps(e.data or {}, sort_keys=True, default=str),
                )
                for e in state.events
                if e.page_num == page_num and e.kind == "table_structure_failed"
            )
            for ev in meta.get("audit_events", []) or []:
                if not isinstance(ev, dict) or ev.get("kind") not in restore_kinds:
                    continue
                ev_kind = str(ev.get("kind", ""))
                if ev_kind in _skeleton_kinds:
                    _ev_data = dict(ev.get("data") or {})
                    _key = (
                        ev_kind,
                        _ev_data.get("table_index"),
                        _ev_data.get("sha256"),
                        _ev_data.get("region_index"),
                    )
                    if _key in _seen_skeletons:
                        continue
                    _seen_skeletons.add(_key)
                ev_detail = str(ev.get("detail", "") or "")
                ev_data = dict(ev.get("data") or {})
                ev_engine = str(ev.get("engine", "") or "")
                if ev_kind == "table_structure_failed":
                    _tsf_key = (
                        ev_engine,
                        ev_detail,
                        json.dumps(ev_data, sort_keys=True, default=str),
                    )
                    if _preexisting_tsf[_tsf_key] > 0:
                        _preexisting_tsf[_tsf_key] -= 1
                        continue
                # #1205 round 2 (the replay audit): ``table_ladder_accepted`` is the one
                # RESOLVING kind this loop replays -- it CLEARS that table's distrust in
                # ``tables_trust`` -- and ``data["reason"]`` says what cleared it. The
                # key is present only when the readers were OVERRULED, and
                # ``verified_by_geometry`` means the overruling evidence was ``bind()``'s
                # check against this page's own text layer. #1202 stops a LIVE run
                # producing that on a flagged page; a sidecar from an earlier run (or
                # from before the page was flagged) still carried it, and replaying it
                # resolved the distrust on the layer's say-so.
                #
                # Narrow on purpose: an ordinary ladder acceptance carries NO reason and
                # is replayed, and ``verified_by_blind_cell_transcription`` is a third
                # vendor reading the CROP pixels, which is independent of the layer and
                # also stands. Only the geometry route is dropped.
                # #1205 round 4 (Argon P1): round 3 dropped the five layer-caused
                # records HERE, and that is gone. Dropping a record patches the page's
                # history and leaves every other consumer of the same verdict -- the
                # terminal skip, the restored disposition, the assemble-time backfill --
                # reading a story the events no longer tell. ``_load_terminal_page`` now
                # refuses such a page outright, so this loop never sees one: the restore
                # only runs for a page the gate returned. The classification itself
                # survives as ``_sidecar_layer_caused_records``, which is what the gate
                # asks.
                # #1205 round 5 (Argon P1): round 2's drop of a geometry-overruled
                # acceptance stood HERE, the last survivor of the patch-the-record
                # approach round 4 replaced. It is gone for the same reason the other
                # five went: the kind is now in ``_LAYER_CAUSED_LADDER_KINDS``, so
                # ``_load_terminal_page`` refuses the page and this loop never sees one.
                # Keeping both would have been worse than either -- the gate admitted
                # the page as terminal, this dropped its only ladder terminal, and
                # ``_backfill_missing_table_ladder_terminals`` then stamped the skipped
                # page ``table_ladder_unverified(missing_table_terminal)`` and listed it
                # untrusted. Measured before the fix in ``scratch/1205r5/repro_p1.py``.
                if ev_kind == TABLE_LADDER_UNVERIFIED_KIND and "latched" not in ev_data:
                    # GH-581 cold review round 6, finding 1: a sidecar written
                    # by a pre-GH-581 build has NO ``latched``/``cause``/
                    # ``guard_detail`` at all, and its ``detail`` may still
                    # say "retryable on resume" unconditionally -- the EXACT
                    # false promise this ticket exists to fix, now replayed
                    # verbatim on every resume of that corpus. Normalize it
                    # to the current contract using ONLY the page's already-
                    # restored real latch (``ps.table_judge_retry_pending``,
                    # set above) and what the legacy event's OWN typed fields
                    # can prove -- never a shape guess. Never changes which
                    # pages the resume gate admits (that reads
                    # ``table_judge_retry_pending``/``table_ladder_incomplete``
                    # directly, both restored before this loop runs, not this
                    # event's `data`).
                    ev_detail, ev_data = self._normalize_legacy_unverified_event(
                        ev_detail, ev_data, ps.table_judge_retry_pending
                    )
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=ev_kind,
                        engine=str(ev.get("engine", "") or ""),
                        detail=ev_detail,
                        data=ev_data,
                    )
                )
            # #635: the page's withheld count is a property of the grids, not
            # of the run -- it is read straight off the restored events so a
            # resumed page reports the same number as the run that withheld
            # them, and the CLI line does not vanish on the second run.
            ps.chart_table_skeletons_suppressed = len(
                {
                    ((e.data or {}).get("table_index"), (e.data or {}).get("sha256"))
                    for e in state.events
                    if e.page_num == page_num and e.kind == SKELETON_SUPPRESSED
                }
            )
            # #635 Stage 1: same contract -- the derivation belongs to the
            # page's chart, so a resumed page reports the same number of
            # derived panels as the run that read them, and the CLI line does
            # not vanish on the second run.
            from socr.figures.chart_reader import CHART_DERIVATION as _CHART_DERIVATION

            ps.chart_derivations = len(
                {
                    (e.data or {}).get("region_index")
                    for e in state.events
                    if e.page_num == page_num and e.kind == _CHART_DERIVATION
                }
            )
            # #734 Stage B: same contract again, and rebuilding the KIND SET
            # alone would not have been enough -- a resumed page whose events
            # came back but whose counters stayed zero still reports a clean
            # page over a body with numbers removed. Both are derived from the
            # restored events on the same identities the live pass uses, so a
            # resumed page reports exactly what the run that withheld them did.
            from socr.figures.chart_reconcile import (
                GRID_CONTRADICTED as _GRID_CONTRADICTED,
                GRID_RECONCILED as _GRID_RECONCILED,
            )

            ps.chart_grids_reconciled = len(
                {
                    ((e.data or {}).get("table_index"), (e.data or {}).get("region_index"))
                    for e in state.events
                    if e.page_num == page_num and e.kind == _GRID_RECONCILED
                }
            )
            from socr.figures.chart_reconcile import (
                withheld_cell_identities as _withheld_cell_identities,
            )

            ps.chart_grid_cells_contradicted = len(
                _withheld_cell_identities(
                    (e.page_num, e.kind, e.data or {})
                    for e in state.events
                    if e.page_num == page_num
                )
            )
        except Exception as exc:
            logger.debug("PP-5 flag restore failed for p%d (%s); body text kept", page_num, exc)

    _normalize_legacy_unverified_event = staticmethod(_normalize_legacy_unverified_event)

    # ------------------------------------------------------------------
    # Assemble
    # ------------------------------------------------------------------

    def _phase_assemble(self, state: DocumentState, output_dir: Path) -> EngineResult:
        """Build the final EngineResult from DocumentState and save to disk.

        PP-1: fragment/sidecar/stitch scaffold.  After computing the in-memory
        canonical body, this method also:
          1. Flushes one ``pages/NNN.md`` fragment per page (body-only, no header).
          2. Flushes one ``pages/NNN.json`` sidecar per page (provenance / flags).
          3. Stitches the fragments back via ``_stitch_fragments`` and verifies
             the result is byte-identical to the in-memory body.
        The stitched body replaces the in-memory one when they match; on any
        mismatch or error a warning is logged and the in-memory body is kept
        (fail-open, byte-identity invariant preserved via fallback).
        """
        if not self.config.quiet:
            console.print("\n[cyan]Assemble:[/cyan]")

        from socr.core.manifest import (
            canonical_page_texts,
            d3_floor_kept_model_output,
            finalized_page_records,
            is_page_failed_marker,
            kept_table_grid_defect,
            structure_class_grid_winner,
        )

        pre_records = finalized_page_records(state)
        page_texts = canonical_page_texts(state, records=pre_records)
        # GH-189: the chart-region preservation pass runs on the SELECTED page
        # bodies, before ``_canonical_body`` and therefore before the fragment
        # flush, the status aggregation, the initial save and the metadata --
        # so every terminal writer serializes the same reconciled text.
        page_texts = self._preserve_chart_regions(state, page_texts, output_dir)
        # #1276: every model page's placeholders are judged against the bytes that ship, the
        # crops GH-189 just linked included, resumed pages included.
        self._reconcile_model_placeholders(state, page_texts, pre_records, output_dir)

        # #635 Stage 0, CLI surface. Counted from the document's own events so a
        # resumed run reports what THIS run's body actually contains rather than
        # what a page object happens to still carry.
        if not self.config.quiet:
            from socr.figures.chart_data import SKELETON_SUPPRESSED

            # GH-731: counted by distinct GRID identity, not by raw event --
            # one grid rebound under two panels files two SKELETON_SUPPRESSED
            # events for the one table, and counting events reported 2 here
            # against 1 on the page sidecar for the same document.
            #
            # The key here, ``(page_num, table_index, sha256)``, is
            # DELIBERATELY WIDER than the page field's own dedup key,
            # ``(table_index, sha256)`` (``ps.chart_table_skeletons_suppressed``
            # above). They are not the same formula tidied two ways -- they
            # are consistent with each other only BECAUSE the page field is
            # already filtered to one ``page_num`` before its set is built.
            # ``table_index`` is a per-PAGE ordinal (see ``Skeleton`` in
            # chart_data.py), so a document-wide aggregate that dropped
            # ``page_num`` would let two DIFFERENT pages' table 1 collide and
            # UNDERCOUNT -- e.g. two pages that each withhold their own table
            # 1 with byte-identical text report 1 here instead of 2. Making
            # this key match the page field's literally would reintroduce
            # that bug. Both directions are pinned together in
            # ``tests/test_gh635_chart_table_skeletons.py``:
            # ``test_a_rebound_grid_reports_the_same_count_on_the_cli_as_on_the_page``
            # (one page, one grid, two panels -> 1) and
            # ``test_two_pages_sharing_a_table_index_and_sha256_still_count_as_two``
            # (two pages, two grids -> 2).
            _skeletons = len(
                {
                    (e.page_num, (e.data or {}).get("table_index"), (e.data or {}).get("sha256"))
                    for e in state.events
                    if getattr(e, "kind", "") == SKELETON_SUPPRESSED
                }
            )
            if _skeletons:
                console.print(
                    f"  [yellow]{_skeletons} chart-table skeleton(s) suppressed; "
                    "crops kept[/yellow]"
                )

            # #734 Stage B, CLI surface. Same source as the two #635 lines --
            # the document's own events -- so a resumed run reports what this
            # run's body actually contains. The unchecked cells are named
            # beside the agreed ones on purpose, and are NOT added to the
            # uncovered readings: a cell geometry could not resolve is both
            # unchecked and unaddressed, and summing the two double-counts it.
            from socr.figures.chart_reconcile import (
                latest_grid_reconciliations,
                unreconciled_grid_identities,
                withheld_cell_identities,
            )

            # Counted by grid IDENTITY, not by event, and this is the whole of
            # the fix. A page re-emitted with DIFFERENT wrong numbers is
            # correctly re-judged and files a second reconciliation for the same
            # grid, so counting raw events reported "2 filled chart grid(s)
            # checked" for one grid; and before the per-cell dedup key, counting
            # raw contradiction events reported 5 withheld on a corpus run that
            # removed 10 numbers. The PageState counters already dedup on these
            # exact identities -- this line was the only surface that did not,
            # which is why it was the one that disagreed with the body.
            #
            # Kept on the EVENTS rather than repointed at the counters because
            # the counters carry only two of these five figures, and sourcing
            # one line from two places is how surfaces drift apart; the events
            # are replayed on resume (``resume_restore_kinds``) so both sources
            # survive, and a guard pins the two against each other.
            # ONE recency rule for all three figures. Counting grids by their
            # latest reading while counting withheld cells as the union of every
            # contradiction ever filed mixed two rules in one line: a cell a
            # later rung got right was never retired, so the line reported four
            # agreed AND one withheld on a four-cell grid -- five cells, one of
            # which the body does not contain. The refusal figure was a third
            # rule again, a raw event list, so one unbound grid re-emitted twice
            # printed three unchecked grids.
            _events = [(e.page_num, getattr(e, "kind", ""), e.data or {}) for e in state.events]
            _reconciled = list(latest_grid_reconciliations(_events).values())
            _withheld_cells = withheld_cell_identities(_events)
            _unreconciled = unreconciled_grid_identities(_events)
            if _reconciled:
                _agreed = sum(d.get("agreed", 0) for d in _reconciled)
                _unknown = sum(d.get("unknown_to_geometry", 0) for d in _reconciled)
                _uncov = sum(d.get("uncovered_count", 0) for d in _reconciled)
                _beside = sum(d.get("uncovered_beside_published", 0) for d in _reconciled)
                console.print(
                    f"  [cyan]{len(_reconciled)} filled chart grid(s) checked against the "
                    f"pages' own geometry: {_agreed} cell(s) agreed, "
                    f"{len(_withheld_cells)} CONTRADICTED and withheld, "
                    f"{_unknown} not checked by geometry[/cyan]"
                )
                console.print(
                    f"  [cyan]{_uncov} reading(s) geometry holds were addressed by no grid "
                    f"cell; {_beside} of those sit beside cells the same grid published"
                    "[/cyan]"
                )
            if _unreconciled:
                console.print(
                    f"  [yellow]{len(_unreconciled)} filled chart grid(s) reached NO verdict; "
                    "their values ship unchecked[/yellow]"
                )

            # #635 Stage 1, CLI surface. Same source as the Stage 0 line above
            # -- the document's own events -- so a resumed run reports what
            # this run's body actually contains. The unresolved cells are named
            # beside the resolved ones on purpose: a derivation that could not
            # read half its cells must not look like a derivation that read
            # them all.
            from socr.figures.chart_reader import (
                CHART_DERIVATION,
                REJECTED,
                UNVERIFIED,
                VERIFIED,
            )

            # A derivation SHIPS only where an empty grid was bound to that
            # region -- ``suppress_chart_table_skeletons`` substitutes the block
            # for a suppressed skeleton and nowhere else. A chart page whose
            # model emitted no grid is read all the same, and reporting those
            # cells beside the published ones would tell the operator the
            # document holds numbers it does not. Same (page, region) identity
            # the page note uses, and both event kinds survive resume.
            _shipped_keys = {
                (e.page_num, (e.data or {}).get("region_index"))
                for e in state.events
                if getattr(e, "kind", "") == SKELETON_SUPPRESSED
            }
            _all_derivations = [
                e for e in state.events if getattr(e, "kind", "") == CHART_DERIVATION
            ]
            _derivations = [
                (e.data or {})
                for e in _all_derivations
                if (e.page_num, (e.data or {}).get("region_index")) in _shipped_keys
            ]
            _withheld = len(_all_derivations) - len(_derivations)
            if _derivations:

                def _cells(data: dict, resolved: bool) -> int:
                    return sum(
                        1
                        for series in data.get("series", [])
                        for cell in series.get("cells", [])
                        if (cell.get("status") == "integer") is resolved
                    )

                _by = {v: 0 for v in (VERIFIED, UNVERIFIED, REJECTED)}
                for d in _derivations:
                    _by[d.get("verification", UNVERIFIED)] = (
                        _by.get(d.get("verification", UNVERIFIED), 0) + 1
                    )
                _ok = sum(_cells(d, True) for d in _derivations)
                _no = sum(_cells(d, False) for d in _derivations)
                console.print(
                    f"  [cyan]{len(_derivations)} chart derivation(s) in the document: "
                    f"{_by[VERIFIED]} verified / {_by[UNVERIFIED]} unverified / "
                    f"{_by[REJECTED]} rejected; {_ok} cell(s) read, "
                    f"{_no} UNRESOLVED[/cyan]"
                )
            if _withheld:
                console.print(
                    f"  [cyan]{_withheld} further chart derivation(s) read but NOT "
                    "published: no empty chart grid was bound to that region for "
                    "them to replace[/cyan]"
                )

        final_text, has_text = self._canonical_body(state, page_texts=page_texts)

        self._backfill_missing_table_ladder_terminals(state, page_texts)

        # PP-1: flush per-page fragments from the in-memory page texts, then
        # verify stitch round-trips byte-identically. Non-fatal: any error
        # keeps the in-memory body.
        #
        # Fragment write + stitch check MUST run here, before the
        # ``strip_phantom_images`` / ``_guard_fabricated_image_refs_document``
        # mutations below (and before the S1 bucket/event derivation further
        # down) -- ``final_text`` at this point is still the pre-strip value
        # ``_stitch_fragments`` (built from these same pre-strip ``page_texts``)
        # is meant to match. A prior version of this fix (MAJOR 6(a) on #269)
        # moved this ENTIRE block, sidecar flush included, down past the strip
        # mutations to fix sidecar event delivery -- which also silently moved
        # this comparison past the point where ``final_text`` is mutated,
        # tripping the byte-identity guard on every document where the strip
        # actually removes a phantom image ref (output stayed correct; the
        # self-check did not). Splitting the two flushes apart fixes both:
        # this loop stays early, only the sidecar flush (below, near the S1
        # event derivation) needs to run late.
        if has_text and page_texts:
            try:
                page_nums = list(range(1, state.handle.page_count + 1))
                for pnum, ptext in zip(page_nums, page_texts):
                    self._flush_page_fragment(state, pnum, ptext, output_dir)
                stitched = self._stitch_fragments(state, output_dir)
                if stitched == final_text:
                    # Byte-identical: the fragment/stitch path is verified.
                    # Use stitched to confirm we go through the new code path.
                    final_text = stitched
                else:
                    # Mismatch — log and fall back to in-memory body.
                    logger.warning(
                        "PP-1 [%s]: stitched body differs from in-memory body "
                        "(%d vs %d bytes); falling back to in-memory assembly",
                        state.handle.path.name,
                        len(stitched),
                        len(final_text),
                    )
            except Exception as exc:
                logger.warning(
                    "PP-1 [%s]: fragment flush/stitch failed (%s); "
                    "falling back to in-memory assembly",
                    state.handle.path.name,
                    exc,
                )

        failed_pages = [i for i, t in enumerate(page_texts, start=1) if is_page_failed_marker(t)]
        # #881: of those, the pages MuPDF could not load. Named separately at every
        # surface (audit event, CLI line, document error) so an unreadable input is
        # not reported as an engine that "produced no usable output".
        unloadable_failed_pages = [
            n for n in failed_pages if n in state.pages and state.pages[n].load_error
        ]

        # P6: derive the six selection-shaped buckets from the pre-computed records in one pass.
        disposition_buckets = _derive_disposition_buckets(state, pre_records)
        d3_model_table_pages = sorted(disposition_buckets["d3_model_table_pages"])
        d3_floor_pages = sorted(disposition_buckets["d3_floor_pages"])
        flagged_model_pages = sorted(disposition_buckets["flagged_model_pages"])
        structure_class_model_pages = sorted(disposition_buckets["structure_class_model_pages"])
        structure_class_floor_pages = sorted(disposition_buckets["structure_class_floor_pages"])
        corrupt_math_hybrid_pages = sorted(disposition_buckets["corrupt_math_hybrid_pages"])
        # #713: the two page-judge-timeout sets, read off the SHIPPED record's own
        # failure mode rather than re-derived from PageState. Both are subsets of
        # buckets that already exist (the credentialed pages are structure-class
        # model pages; the timeout floors are structure-class floor pages), so
        # nothing they had before is removed -- these only add the timeout-specific
        # event and CLI line on top, which is what makes the reason legible at
        # document level instead of only on the page.
        judge_timeout_credentialed_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.failure_mode is FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED
        )
        page_judge_timeout_floor_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.failure_mode is FailureMode.PAGE_JUDGE_TIMEOUT
        )
        # #714 round 2: the page whose only corroborating grid candidate is a
        # text-bearing table the numeric-row route cannot speak for. Read the
        # same way, additive the same way: it is already a structure-class floor
        # page and keeps every bucket it had; this only adds the reason.
        text_table_floor_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.failure_mode is FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE
        )
        # TICKET-A1c (#641): pages whose shipped winner is A1b's row-
        # corroboration fallback (``FailureMode.HEADER_BINDING_UNVERIFIED``,
        # stamped unconditionally in ``manifest._select_page_output_tagged``
        # regardless of the candidate's own ``audit_passed``). Read directly
        # off the finalized ``PageOutput.failure_mode`` rather than added to
        # the disposition-bucket machinery above: every corroborated winner
        # already shares the ``structure_class_model_pages`` disposition
        # (MODEL_OUTPUT / STRUCTURE_CLASS), so a *disposition*-keyed bucket
        # cannot distinguish it from an ordinary S1 case (i) winner -- this
        # is a narrower, failure-mode-keyed subset for its own CLI line.
        header_binding_unverified_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.failure_mode is FailureMode.HEADER_BINDING_UNVERIFIED
        )
        # #1027: scans whose invisible OCR layer was NOT shipped because no model reading
        # was accepted; the page ships the marker (so it is also in ``failed_pages``,
        # which keeps the document out of SUCCESS). Read off the shipped record's own
        # failure mode, like the sets above, and given its OWN event and CLI line below
        # rather than the generic "no usable OCR output" one.
        invisible_scan_unread_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.failure_mode is FailureMode.INVISIBLE_SCAN_UNREAD
        )

        # The six orthogonal bucket groups (native-only distrust, value drift,
        # fabrication, text-grid rejection, chart-detection failure, and
        # table-ladder rejected/unverified) are alerts or post-selection events,
        # not PageDisposition, so they remain flag/config/event/terminal-derived.
        # Keep the pipeline config on this assemble-only state context so the
        # one-argument helper can remain a pure state observation seam.
        state._assemble_config = self.config
        orthogonal_buckets = _derive_orthogonal_assemble_buckets(state)
        native_only_distrust_pages = orthogonal_buckets["native_only_distrust_pages"]
        value_drift_pages = orthogonal_buckets["value_drift_pages"]
        fabricated_ref_pages = orthogonal_buckets["fabricated_ref_pages"]
        text_grid_rejected_pages = orthogonal_buckets["text_grid_rejected_pages"]
        chart_detection_failed_pages = orthogonal_buckets["chart_detection_failed_pages"]
        table_rejected_pages = orthogonal_buckets["table_rejected_pages"]
        table_unverified_pages = orthogonal_buckets["table_unverified_pages"]
        table_withheld_pages = orthogonal_buckets["table_withheld_pages"]
        # #659 round 3 (Astra P2a): hoisted here, once, rather than computed
        # inline inside the CLI print block below -- it must also gate
        # ``pages_ok``/``state.status`` and the outer event-emission ``if``
        # below, or an otherwise-clean document whose ONLY defect is a label
        # doubt reports SUCCESS and never reaches the dedicated CLI line.
        label_unverified_pages = self._label_unverified_pages(pre_records)
        # #625: same hoisting reason as ``label_unverified_pages`` above.
        ditto_unresolved_columns = self._ditto_unresolved_columns(pre_records)
        ditto_unresolved_pages = sorted(ditto_unresolved_columns)
        # #697: same hoisting reason as ``label_unverified_pages`` above -- the
        # page keeps its ERROR status already (``PageState.needs_repair`` reads
        # ``best_output.audit_passed``, False for this ending, so document
        # status is already correctly non-SUCCESS), but the CLI line lives
        # inside the shared defect-bucket ``if`` below and is otherwise
        # unreached on a document whose ONLY signal is a recovered page.
        scanned_prose_recovered_pages = self._scanned_prose_recovered_pages(pre_records)

        def _kept_defect(page_num: int) -> str:
            # ``best_output``, not the finalized record (cold review round 2,
            # finding 5). The flagged-model event describes the CANDIDATE that was
            # kept; reading the record instead reads it after the emission guard has
            # replaced the body with a marker, so a defect the event exists to name
            # -- a live LaTeX leak in the kept grid -- silently became "".
            ps_ = state.pages.get(page_num)
            bo_ = ps_.best_output if ps_ else None
            return kept_table_grid_defect(bo_.text) if bo_ and bo_.text else ""

        # Contract: native_fallback_pages means OCR was tried for a
        # non-S1/non-D3/non-flagged-model reason and native bytes ultimately shipped
        # demoted; it is intentionally not equivalent to the DEMOTED_NATIVE ending
        # or the old NATIVE_FALLBACK provenance.
        from socr.core.manifest import d3_no_model_reading as _d3_no_model_reading

        native_fallback_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and (
                p.needs_ocr_enhancement
                or p.native_table_structure_failed
                or getattr(p, "native_table_unverifiable", False)
                or getattr(p, "native_table_structure_defective", False)
                or getattr(p, "native_table_header_unattributed", False)  # GH-200
                or p.chart_asset_render_failed  # PP-7: render failure surfaces at doc level
            )
            # TR-3: D3 floor pages (see d3_floor_pages below --
            # ``native_table_structure_failed AND native_table_unverifiable``)
            # already have their own distinct event; exclude EXACTLY that set
            # from the generic native_fallback list so a page is never
            # double-counted. GH-151 B1's defect flag is OR'd into the
            # *include* side, not into the exclusion: a page can carry
            # ``native_table_structure_defective`` with
            # ``native_table_unverifiable`` also true (the TR-3 per-region
            # geometry check runs independently of B1's grid-shape check)
            # without being a D3 floor page, because D3 requires
            # ``native_table_structure_failed`` too -- which B1's
            # short-circuit in page analysis never sets (it returns
            # before the heuristic scorer that sets it ever runs). Excluding
            # on ``native_table_unverifiable`` alone silently dropped that
            # page from BOTH lists, so it never surfaced as a document
            # failure despite shipping WARNING/audit_passed=False --
            # excluding on the exact d3_floor_pages predicate is the only
            # condition that matches what ``_winning_page_output``
            # (manifest.py) actually ships.
            #
            # GH-151 B1 review round 2: this exclusion previously lived
            # INSIDE the ``native_table_structure_failed`` disjunct above, so
            # a page that ALSO carried ``needs_ocr_enhancement=True`` (e.g. a
            # corrupt-math page whose table region separately hard-failed
            # TR-3's per-region geometry check) satisfied the FIRST disjunct
            # unconditionally and bypassed the exclusion entirely -- counted
            # in both ``d3_floor_pages`` and ``native_fallback_pages``. Moving
            # the exclusion outside the whole OR closes that gap: it now
            # applies uniformly to every reason a page can enter this list.
            and not (
                p.native_table_structure_failed
                and (
                    getattr(p, "native_table_unverifiable", False)
                    or getattr(p, "native_table_header_unattributed", False)  # GH-200
                    # #1266 merge gate: the D3 entry's no-model-reading widening.
                    or _d3_no_model_reading(p)
                )
            )
            # GH-211: pages distrusted under --native-only never had an OCR
            # attempt, so they must not be folded into a list whose whole
            # meaning is "OCR was tried and never passed". They surface
            # through native_only_distrust_pages instead.
            and n not in native_only_distrust_pages
            # #259: the model's table ships on these; native did not.
            and n not in flagged_model_pages
            # S1: the model's grid ships on these; native did not.
            and n not in structure_class_model_pages
            # S1 case (iii): this page has its OWN bucket
            # (``structure_class_floor_pages``) and its own event
            # kind/CLI line. BLOCKING 2 on #269: this list previously OR'd
            # ``p.is_structure_class()`` straight into its attempts-gate below
            # AND its include-clause above, so a structure-class page could
            # satisfy BOTH this generic bucket and its dedicated S1 bucket at
            # once (two events, two CLI lines for one page) -- or, with zero
            # attempts (a cascade-halt page), land in this list even though
            # ``_winning_page_output`` never demoted it and shipped SUCCESS.
            # Excluding the dedicated bucket here and reverting the
            # attempts-gate below to plain ``p.attempts`` restores this list
            # to "OCR was tried [for a REASON OTHER THAN S1] and never
            # passed" -- S1's own bucket owns S1's own pages exclusively.
            and n not in structure_class_floor_pages
            # GH-271: the region hybrid ships, so this is not a native fallback.
            and n not in corrupt_math_hybrid_pages
            # GH-293: a page that ships a FAILURE MARKER did not fall back to
            # native text -- no native text ships at all. The whole meaning of
            # this list is "OCR was tried and never passed, so the page shipped
            # its native body demoted"; a marker page shipped no body.
            #
            # The concrete case is GH-263's shredded lane, which takes the
            # ROTATED_TEXT_SHREDDED ending and never got an exclusion when it
            # was added. Verified: such a page is in this list AND in
            # `failed_pages`, so it emits two audit events and two CLI lines for
            # one page, and the native_fallback line asserts something false.
            #
            # Excluding `failed_pages` rather than naming the shredded ending
            # closes the CLASS, not the instance. `failed_pages` is derived from
            # the SHIPPED TEXT (`is_page_failed_marker`), so this holds for any
            # future ending that ships a marker without remembering to add an
            # exclusion here -- which is exactly how #293 happened. It also
            # makes "no page is in both lists" true by construction rather than
            # by six predicates staying in lockstep.
            and n not in failed_pages
            and p.attempts
            and not (p.best_output and p.best_output.audit_passed)
        ]

        # #1004: a page whose model read was never judged (page judge TIMEOUT) and whose
        # native layer is known bad ships native WARNING under its OWN failure mode. It
        # is PARTITIONED out of ``native_fallback_pages`` so it is counted once, with its
        # own event and CLI line (the #293 double-count shape).
        judge_timeout_native_pages = [
            n for n in native_fallback_pages if native_untrusted_judge_timeout(state.pages[n])
        ]
        native_fallback_pages = [
            n for n in native_fallback_pages if n not in judge_timeout_native_pages
        ]

        # #913: a page whose native text layer reads a minus as the digit "2" (or whose
        # scan failed) but whose NATIVE text is what ships anyway, with no OCR attempt
        # to blame -- ``--native-only``. ``native_fallback_pages`` cannot hold it (its
        # contract is "OCR was tried and never passed", and the native winner here is
        # still ``audit_passed``, which must stay True: it selects the winner), so the
        # document would otherwise report SUCCESS over a page the manifest demoted.
        minus_retained_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and minus_as_digit_suspect(p)
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            and p.best_output
            and p.best_output.audit_passed
            and (p.best_output.engine or "").startswith(("native", "chart_asset"))
        ]
        # #1156: a page whose text layer is an EARLIER OCR run. Part A has no comparator,
        # so NOTHING can have agreed with that layer: every such page is MARKED and the
        # document cannot report a clean SUCCESS over it. Deliberately not narrowed by
        # winning engine -- the rule is "one reading of a scan is one reading, whoever
        # produced it", so a qwen winner counts too (Argon, stack review: restricting it
        # to native winners left a model reading of such a scan shipping SUCCESS with no
        # mark, while the meter's own rule flagged the same page). That makes the page's
        # mark and the document's status read the same condition rather than two that have
        # to be kept in step.
        # #1381: the pages whose earlier OCR layer an independent fresh reading confirmed, exactly
        # (``verdict.prior_ocr_layer_agreement``: the one predicate the page's clause uses). They
        # are recorded as confirmed, not as retained-unchecked, so the document status and the
        # page verdict state the same thing.
        from socr.core.verdict import prior_ocr_layer_agreement as _prior_ocr_agreement

        prior_ocr_agreement_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.output.page_num in state.pages
            and _prior_ocr_agreement(r.output, state.pages[r.output.page_num])
        )
        prior_ocr_retained_pages = [
            n
            for n, p in sorted(state.pages.items())
            if getattr(p, "prior_ocr_layer_suspect", False)
            and p.best_output
            and n not in failed_pages
            and n not in prior_ocr_agreement_pages
        ]
        # #1185: a model reading that ships a number its page's own (born-digital) text
        # layer does not hold. The page is WARNING and names the numbers; the document
        # cannot report a clean SUCCESS over it (Fable, PR #1219 review: it did). Only the
        # FAIL: the clause's UNKNOWN (no own layer, no number, a damaged layer) stays at the
        # page, as the equation / chart / unjudged clauses do (#1145) -- it says the check
        # could not run, not that a number is contradicted.
        from socr.core.verdict import Check as _Check, CheckResult as _CheckResult

        numbers_disagree_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.verdict is not None
            and any(
                c.check is _Check.TEXT_LAYER_NUMBERS and c.result is _CheckResult.FAIL
                for c in r.verdict.clauses
            )
        )
        # #1218: and the pages whose reading OMITS numbers the layer prints in table rows.
        # Its own list, event and note: "ships a number the layer does not hold" would be
        # false of them. FAIL only (the clause emits nothing else).
        # The list is held to the page's own clause (``resolve_dropped``, shared with
        # ``socr-refinalize-own-text``): a resumed page's reassessment can come back empty
        # or with another count, and an empty or mismatched list is never written for a FAIL
        # clause. ``None`` = no list could be confirmed: the event is still recorded, with
        # the reason and no list, and the gap is logged.
        from socr.core.verdict import resolve_dropped as _resolve_dropped

        numbers_dropped_by_page: dict[int, list[str] | None] = {}
        numbers_dropped_unresolved: dict[int, str] = {}
        for r in pre_records:
            if r.verdict is None or not any(
                c.check is _Check.TEXT_LAYER_DROPS and c.result is _CheckResult.FAIL
                for c in r.verdict.clauses
            ):
                continue
            _pn = r.output.page_num
            _dropped, _why = _resolve_dropped(
                {
                    "audit_events": state.pages[_pn].persisted_numbers_dropped_events,
                    "verdict": r.verdict.to_dict(),
                },
                page_dropped_numbers(r.output, state.pages[_pn]),
            )
            numbers_dropped_by_page[_pn] = _dropped
            if _dropped is None:
                numbers_dropped_unresolved[_pn] = _why
                logger.warning(
                    "#1218: p%d: no dropped-number list could be confirmed: %s", _pn, _why
                )
        numbers_dropped_pages = sorted(numbers_dropped_by_page)
        # #1294: pages whose shipped text lacks words their own text layer prints. FAIL only,
        # as #1185: the clause's UNKNOWN (a refused or damaged layer) stays at the page.
        from socr.core.verdict import page_missing_words as _page_missing_words

        # A page restored on resume keeps the list its sidecar recorded: the reference is
        # in memory only, and a reassessment that cannot rebuild it reads as "none".
        def _missing_list(r) -> list[str]:
            ps_ = state.pages[r.output.page_num]
            for ev in getattr(ps_, "persisted_words_missing_events", None) or []:
                held = (ev.get("data") or {}).get("missing")
                if isinstance(held, list) and held:
                    return list(held)
            return list(_page_missing_words(r.output, ps_) or ())

        words_missing_by_page = {
            r.output.page_num: _missing_list(r)
            for r in pre_records
            if r.verdict is not None
            and any(
                c.check is _Check.TEXT_LAYER_WORDS and c.result is _CheckResult.FAIL
                for c in r.verdict.clauses
            )
        }
        words_missing_pages = sorted(words_missing_by_page)
        # #1306: pages that ship a control byte of their own layer as U+FFFD. A repaired page
        # is still not a CHECKED one (the glyph it stood for is unknown), so the document must
        # not report SUCCESS over it. Read from the verdict, which survives a resume.
        control_bytes_pages = sorted(
            r.output.page_num
            for r in pre_records
            if r.verdict is not None
            and any(
                c.check is _Check.CONTROL_BYTES and c.result is _CheckResult.FAIL
                for c in r.verdict.clauses
            )
        )
        # #961: the same retained-native condition for a scan's invisible OCR layer.
        invisible_retained_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and (
                getattr(p, "invisible_text_over_raster", False)
                or getattr(p, "invisible_text_scan_failed", False)
            )
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            and p.best_output
            and p.best_output.audit_passed
            and (p.best_output.engine or "").startswith(("native", "chart_asset"))
        ]
        # #960: the same retained-native condition for garbled math.
        garbled_math_retained_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and garbled_math_suspect(p)
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            and p.best_output
            and p.best_output.audit_passed
            and (p.best_output.engine or "").startswith(("native", "chart_asset"))
        ]

        numeric_records = {
            r.output.page_num: r
            for r in pre_records
            if r.verdict is not None
            and any(c.check.value == "native_numeric_defect" for c in r.verdict.clauses)
        }
        native_numeric_retained_pages = sorted(numeric_records)

        # GH-994: same retained-native condition for a flattened table. The page ships its
        # native text WARNING, so the document must not report SUCCESS over it.
        flattened_table_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and table_not_reconstructed_suspect(p)
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            # No selected winner at all ships the synthetic native fallback, which the
            # manifest demotes too; a selected winner counts only when it is native/chart.
            and (
                not p.best_output
                or (
                    p.best_output.audit_passed
                    and (p.best_output.engine or "").startswith(("native", "chart_asset"))
                )
            )
        ]

        # #1053: a figure crop with no native word inside ships its page WARNING, so the
        # document must not report SUCCESS over it. Same retained-native condition as above.
        figure_unread_pages = [
            n
            for n, p in sorted(state.pages.items())
            if p.is_born_digital
            and p.native_text
            and figure_words_unread_suspect(p)
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            and p.best_output
            and p.best_output.audit_passed
            and (p.best_output.engine or "").startswith(("native", "chart_asset"))
        ]

        # #1050: uncovered text-like ink, or the check could not decide.
        text_coverage_pages = [
            n
            for n, p in sorted(state.pages.items())
            if (text_ink_unread_suspect(p) or text_coverage_unknown_suspect(p))
            and n not in native_fallback_pages
            and n not in judge_timeout_native_pages
            and n not in failed_pages
            and p.best_output
            and (p.best_output.engine or "").startswith(("native", "chart_asset"))
        ]

        # #1100: SUCCESS blank pages. Informational only — they do not demote
        # the document. Detection-time ``is_blank`` is not the disposition: a
        # blank page past a cascade halt ships a failure marker, not the note.
        blank_shipped_pages = self._shipped_blank_pages(state)

        # A reconstructed or historical state may contain a whole-document
        # attempt (page_num=0) without per-page winners. Treat a passing one as
        # covering the document for status calculation.
        has_passing_whole_doc = any(w.audit_passed for w in state.whole_doc_attempts)
        # GH-225: a page the model invented content on must not leave the run
        # reporting a clean SUCCESS.  Because the fabrication demotion keeps the
        # cleaned page as the winner (see ``_guard_fabricated_image_refs``), it
        # deliberately does NOT flip ``best_output.audit_passed``, so it cannot
        # reach the document through ``pages_needing_repair`` the way the other
        # defects do.  It gets its own term, exactly like the three lists above.
        # AUDIT_FAILED rather than ERROR: no real content was lost — the page
        # ships correct text — so the CLI's "completed with warnings, output
        # written" path is the honest one, not a hard failure.
        # Strip phantom image references, and sweep for fabricated ones, BEFORE
        # the status calculation below (#252 review, blocking).  This block used
        # to sit after the status was already frozen, so a document
        # whose ONLY defect was a fabricated link had the ref removed and an
        # error note appended while still finishing SUCCESS / audit_passed=True —
        # the document-status surface the issue requires, silently absent on
        # exactly the lanes that have no per-page seam.  Running it here also
        # means the saved body and the reported status are computed from the same
        # text, which they previously were not.
        from ocr_output_contract import doc_dir_for, relative_key

        normalizer = OutputNormalizer()
        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        if has_text:
            final_text = normalizer.strip_phantom_images(final_text, output_dir=doc_dir)
            # The per-page seam already cleans refs emitted during routing; this
            # assembly-time pass is idempotent and also covers any refs introduced
            # by later document-level transformations.
            final_text = self._guard_fabricated_image_refs_document(state, final_text, doc_dir)

        # The document-level sweep has no PageState to increment, so its removals
        # ride on the page-0 document event it records.  Without this term the
        # sweep could redact a fabricated ref and still leave the run SUCCESS.
        doc_fabrication = any(
            getattr(e, "kind", "") == "fabricated_image_ref" and getattr(e, "page_num", None) == 0
            for e in state.events
        )
        # #165 / #140: detected math-glyph damage that survived into the bytes
        # this run ships. Derived from the SAME finalized records the
        # disposition buckets use, and through the same helper the manifest
        # guard applies, so the page's WARNING and the document's demotion can
        # never disagree. Deliberately NOT keyed off
        # ``state.pages_needing_repair`` (attempt state, blind to what selection
        # kept) nor off the two recovery flags, which is the #165 defect.
        #
        # Placed AFTER the document-level image sweeps above, and reconciled
        # against ``final_text``, because those sweeps run on the assembled body
        # rather than on any page's output: a sweep that removes a recovered
        # region's crop reference removes the evidence pointer with it, and a
        # per-page-only reading would then certify coverage the shipped document
        # no longer carries.
        unresolved_math_details = {}
        for r in pre_records:
            _mp = state.pages.get(r.output.page_num)
            # #1005: a page whose shipped body is a model reading carries no native damage.
            _native_ships = native_math_damage_ships(r.output, r.selection_provenance)
            _detail = (
                unresolved_math_detail(
                    has_unmapped_math_glyphs=bool(getattr(_mp, "has_unmapped_math_glyphs", False)),
                    evidence=getattr(_mp, "math_recovery_evidence", None),
                    text=r.output.text or "",
                    bullets_only=bool(getattr(_mp, "private_use_bullets_only", False)),
                )
                if _native_ships
                else None
            )
            if _detail is None and has_text and _native_ships:
                # Witnesses only. Re-running the whole reduction against
                # ``final_text`` would read ANOTHER page's surviving private-use
                # codepoints as this page's, and attribute the damage to the
                # wrong page -- that page raises its own record.
                _missing = missing_coverage_witnesses(
                    getattr(_mp, "math_recovery_evidence", None), final_text
                )
                if _missing:
                    _detail = UnresolvedMathDetail(
                        reason=(
                            f"{len(_missing)} recovered replacement(s) were removed from the "
                            "assembled document after the page was finalized"
                        ),
                        lane=str((getattr(_mp, "math_recovery_evidence", None) or {}).get("lane")),
                        regions_total=int(
                            (getattr(_mp, "math_recovery_evidence", None) or {}).get(
                                "regions_total", 0
                            )
                        ),
                        regions_covered=0,
                        residual_pua=0,
                    )
            if _detail is not None:
                unresolved_math_details[r.output.page_num] = _detail
        unresolved_math_pages = sorted(unresolved_math_details)

        # #140: the sibling reduction for math-font typesetting, sourced from
        # the equation lane's OWN region-outcome evidence rather than from a
        # residual-glyph count against ``final_text`` -- there is no PUA byte
        # count for this damage class, so no analogous post-hoc witness check
        # is possible (or needed: the lane's ``attached``/``unaligned`` split
        # is already computed against the shipped body, see
        # ``_agentic_equation_region_page``).
        math_font_unresolved_details = {}
        for r in pre_records:
            _mp = state.pages.get(r.output.page_num)
            _mf_detail = math_font_unrecovered_detail(
                has_math_font_typesetting=bool(getattr(_mp, "has_math_font_typesetting", False)),
                has_corrupt_math=bool(getattr(_mp, "has_corrupt_math", False)),
                has_unmapped_math_glyphs=bool(getattr(_mp, "has_unmapped_math_glyphs", False)),
                evidence=getattr(_mp, "equation_region_evidence", None),
            )
            if _mf_detail is not None:
                math_font_unresolved_details[r.output.page_num] = _mf_detail
        math_font_unresolved_pages = sorted(math_font_unresolved_details)

        # #1187: the pages this lane MARKED -- a figure the page names that it does not show
        # whole. Round 1 marked the page and stopped there, so a document whose only defect was
        # a lost figure finished DocumentStatus.SUCCESS with a populated ``error``, which also
        # breaks the GH-177 contract (Argon P0-2, reproduced through process()).
        unshipped_figure_marked_pages = sorted(
            {
                int(ev.page_num)
                for ev in state.events
                if getattr(ev, "kind", "") in UNSHIPPED_FIGURE_MARKED_KINDS
                and getattr(ev, "page_num", None) is not None
            }
        )
        pages_ok = not state.pages_needing_repair or has_passing_whole_doc
        pages_ok = pages_ok and not failed_pages and not native_fallback_pages
        pages_ok = pages_ok and not judge_timeout_native_pages
        pages_ok = pages_ok and not native_only_distrust_pages
        pages_ok = pages_ok and not minus_retained_pages
        pages_ok = pages_ok and not invisible_retained_pages
        pages_ok = pages_ok and not prior_ocr_retained_pages
        pages_ok = pages_ok and not numbers_disagree_pages
        pages_ok = pages_ok and not numbers_dropped_pages
        pages_ok = pages_ok and not words_missing_pages
        pages_ok = pages_ok and not control_bytes_pages
        pages_ok = pages_ok and not garbled_math_retained_pages
        pages_ok = pages_ok and not native_numeric_retained_pages
        pages_ok = pages_ok and not flattened_table_pages
        pages_ok = pages_ok and not figure_unread_pages
        pages_ok = pages_ok and not text_coverage_pages
        # #259: the kept model page carries a table flag, so the document
        # cannot report a clean SUCCESS. AUDIT_FAILED, not ERROR: the page
        # ships the better of the two readings, nothing was lost.
        pages_ok = pages_ok and not flagged_model_pages
        # S1: the general structure-class case (C2). Same reasoning as #259 --
        # the page ships the kept model reading over native, so it is not a
        # page failure, but the document cannot report a clean SUCCESS either.
        pages_ok = pages_ok and not structure_class_model_pages
        # S1/P2 case (iii): the fail-closed floor ships a whole-page marker plus
        # image and withholds every native byte; it is never SUCCESS because no
        # usable grid candidate survived selection.
        pages_ok = pages_ok and not structure_class_floor_pages
        # #262: the model's reading superseded a HARD fail-closed floor. That is
        # strictly more alarming than #259's flag, and it must not leave the run
        # reporting a clean SUCCESS. AUDIT_FAILED rather than ERROR: the page
        # ships real, scored content -- the marker it replaced had none.
        pages_ok = pages_ok and not d3_model_table_pages
        # GH-271: syntax-valid crop transcription is still mathematically
        # unverified, so the document must not report a clean success.
        pages_ok = pages_ok and not corrupt_math_hybrid_pages
        # #165: detected math-glyph damage no retained recovery covers. The page
        # keeps its prose, so this is AUDIT_FAILED rather than ERROR -- the same
        # "completed with warnings, output written" path every other content-
        # doubt bucket above takes.
        pages_ok = pages_ok and not unresolved_math_pages
        # #140: math-font typesetting no retained equation-lane recovery
        # covers is deliberately NOT folded into ``pages_ok``/AUDIT_FAILED.
        # Measured trigger rate (docs/log/2026-09-02_p4m-trigger-rates.md,
        # 23,190 pages): the signal fires on 36.1% of the free lane, ~15x the
        # PUA bucket immediately above (2.4%), and an unclearable 8.0% slice
        # (inline symbols, no display equation for the region locator to
        # find) would become a permanent AUDIT_FAILED with no path out on
        # regression-table-heavy corpora. The event/note/CLI line still ship
        # (see below); only the document-status demotion is withheld pending
        # a trigger_rates.py extension that measures the clearable share
        # (deferred, separate ticket).
        # NOT a page failure -- the owner was explicit that the page is not failed
        # and the table is kept. AUDIT_FAILED at the document level is the
        # "completed with warnings, output written" path, which is the honest
        # one: content shipped, and a named value on it is disputed.
        pages_ok = pages_ok and not value_drift_pages
        # #659: same reasoning as ``value_drift_pages`` immediately above --
        # NOT a page failure (the table ships, numerics fully corroborated),
        # but the document cannot report a clean SUCCESS while one of its
        # labels is disputed. AUDIT_FAILED is the honest "completed with
        # warnings, output written" outcome.
        pages_ok = pages_ok and not label_unverified_pages
        # #625: same reasoning -- NOT a page failure (owner ruling: keep the
        # mark verbatim), but the document cannot report a clean SUCCESS
        # while a shipped column carries an unresolved ditto mark.
        pages_ok = pages_ok and not ditto_unresolved_pages
        pages_ok = pages_ok and not fabricated_ref_pages and not doc_fabrication
        pages_ok = pages_ok and not text_grid_rejected_pages
        # GH-318: chart eligibility raised and the page took the non-chart route
        # without the pipeline ever learning whether it was a chart. The text it
        # shipped may be right, but the routing decision behind it was never made,
        # so the run must not report a clean SUCCESS. AUDIT_FAILED, not ERROR: the
        # fail-soft route is deliberate (#297) and the content is kept, so this is
        # the "completed with warnings, output written" path.
        pages_ok = pages_ok and not chart_detection_failed_pages
        # GH-189: a detected chart region on a mixed chart+table page could not
        # be rendered, so the chart is preserved NOWHERE and the page ships a
        # marker in its place. The table the page shipped may be perfect, so
        # this is not a page failure -- but lost content cannot leave the run
        # reporting a clean SUCCESS. AUDIT_FAILED: "completed with warnings,
        # output written". The accepted attempt's ``audit_passed`` is
        # deliberately untouched; it selects the winner, and flipping it here
        # would discard the page's correct table (the #252 defect).
        #
        # Kept as its own bucket, separate from the unresolved one below, because
        # the two need distinct wording and distinct CLI treatment: this one says
        # a chart is gone, that one says its position or its check is in doubt.
        chart_region_lost_pages = sorted(
            n for n, pg in state.pages.items() if getattr(pg, "chart_region_render_failed", False)
        )
        pages_ok = pages_ok and not chart_region_lost_pages
        # GH-189: an unresolved placement, or an inventory the pass could not
        # build at all. Neither is lost content -- the crop ships under an
        # unresolved placement, and an inventory failure means the check never
        # ran -- and neither is a page failure, so both take the SAME
        # AUDIT_FAILED path: "completed with warnings, output written". That
        # status reports unresolved quality with the output retained; it does not
        # assert that anything was lost, which is what the separate bucket above
        # is for. A page the pipeline has told the reader to distrust cannot sit
        # under a document that reports a clean SUCCESS.
        chart_region_unresolved_pages = sorted(
            n
            for n, pg in state.pages.items()
            if getattr(pg, "chart_region_placement_unresolved", False)
            or getattr(pg, "chart_region_inventory_failed", False)
        )
        pages_ok = pages_ok and not chart_region_unresolved_pages
        # GH-674: an in-scope equation region whose crop was never attached to
        # a PageOutput (GH-157/#664's ``equation_sidecar_skipped_no_page_
        # output`` event). That event is audited but had no consumer; the run
        # was shipping a clean SUCCESS with the crop orphaned on disk. Same
        # AUDIT_FAILED path as the chart-region buckets above: not a page
        # failure by itself (nothing here claims the page's OWN text is
        # wrong), but lost/unattached content cannot leave the run reporting
        # a clean SUCCESS.
        equation_sidecar_skipped_pages = sorted(
            n for n, pg in state.pages.items() if getattr(pg, "equation_sidecar_skipped", False)
        )
        pages_ok = pages_ok and not equation_sidecar_skipped_pages

        # GH-353: table judge ladder terminals (C2). Keyed off
        # ``PageState.table_ladder_disposition`` FIRST -- the durable field
        # C3 built for exactly this consumer -- with ``best_output.failure_mode``
        # as a belt-and-braces fallback (see ``_table_ladder_terminal`` above
        # for why ``best_output`` alone is blind to the disposition in
        # production: the manifest guard demotes only the finalized copy it
        # returns, never ``best_output`` itself). NOT keyed off
        # ``best_output.status`` either way -- a page can legitimately arrive
        # as SUCCESS/audit_passed=False (GH-161, ``:4347``), and neither the
        # disposition guard nor a direct failure_mode stamp ever rewrites
        # ``.status`` to match. TABLE_REJECTED (content problem, not
        # retryable) and TABLE_UNVERIFIED (no accepted verdict; cause- and
        # latch-dependent whether a resume retries it -- see
        # ``data["cause"]``/``data["latched"]`` on its ``table_ladder_
        # unverified`` event, GH-581) are kept as separate, mutually
        # exclusive buckets -- same
        # reasoning as every other pairing above: one bucket per disposition,
        # because they need distinct audit kinds, CLI wording and (D1b,
        # later) distinct resume policy.
        # P1 (owner ruling Q2): a withheld page can never be part of a clean
        # document. Whether the result is AUDIT_FAILED or ERROR is then decided
        # by ``has_text`` below, unchanged: a regional withhold that kept its
        # prose still has text (AUDIT_FAILED), while a page withheld whole ships
        # only the marker and follows the existing no-content ERROR rule.
        pages_ok = (
            pages_ok
            and not table_rejected_pages
            and not table_unverified_pages
            and not table_withheld_pages
            # #1187: a figure this document names and does not show whole is not a clean
            # document, for the same reason a withheld table is not.
            and not unshipped_figure_marked_pages
        )
        # #697/#1244: the recovered-prose bucket was computed and reported but never gated.
        pages_ok = pages_ok and not scanned_prose_recovered_pages
        # #1244 C1: the invariant behind every bucket above. A document is clean only if
        # EVERY page has a final record with status SUCCESS; the bucket list is an allowlist
        # of known defects, so a new defect class would repeat the hole. ``pages_ok`` is
        # recorded first so the reason is named only where no bucket already names one.
        incomplete_only_pages: list[int] = []
        _incomplete_pages = _pages_not_success(pre_records, state.handle.page_count)
        if pages_ok and _incomplete_pages:
            incomplete_only_pages = _incomplete_pages
        pages_ok = pages_ok and not _incomplete_pages

        if has_text and pages_ok:
            status = DocumentStatus.SUCCESS
        elif has_text:
            status = DocumentStatus.AUDIT_FAILED
        else:
            status = DocumentStatus.ERROR

        state.status = status

        # #165: reconcile the standing unresolved-math record, per page, against
        # the CURRENT reduction. This event is a STANDING statement about the
        # page's outcome, not a log line about an attempt, and there are three
        # ways a run arrives holding a stale one: a resumed page replays its
        # persisted copy through ``resume_restore_kinds`` before this point,
        # assemble can be re-entered, and a re-run can change the answer. Merely
        # skipping pages that already have an event -- the first version -- left
        # the audit log describing an earlier outcome while the page note, the
        # document status and the metadata described the current one.
        #
        # So: a page whose reason changed has its record replaced, a page the
        # current reduction clears has its record RETIRED, and every unresolved
        # page ends with exactly one current record. The recovery attempts
        # themselves are separate kinds (``corrupt_math_region_recovery`` and
        # the lane's own events) and are never touched -- the history stays, it
        # is only the standing verdict that is kept true.
        #
        # Deliberately OUTSIDE the defect-report block below: retiring a stale
        # warning is exactly the case where this run has no findings to report,
        # so a gate on "something went wrong" would skip the one situation the
        # retirement exists for.
        if unresolved_math_pages or any(
            getattr(ev, "kind", "") == UNRESOLVED_MATH_KIND for ev in state.events
        ):
            from socr.core.audit_log import AuditEvent as _UnresolvedMathEvent

            _kept: list = []
            _current_pages: set[int] = set()
            for ev in state.events:
                if getattr(ev, "kind", "") != UNRESOLVED_MATH_KIND:
                    _kept.append(ev)
                    continue
                _detail = unresolved_math_details.get(ev.page_num)
                if (
                    _detail is not None
                    and ev.detail == _detail.detail
                    and ev.page_num not in _current_pages
                ):
                    _kept.append(ev)
                    _current_pages.add(ev.page_num)
            state.events[:] = _kept
            for n in unresolved_math_pages:
                if n in _current_pages:
                    continue
                state.events.append(
                    _UnresolvedMathEvent(
                        page_num=n,
                        kind=UNRESOLVED_MATH_KIND,
                        engine="native",
                        detail=unresolved_math_details[n].detail,
                        data=unresolved_math_details[n].as_data(),
                    )
                )

        # #140: same retire-then-readd shape as ``UNRESOLVED_MATH_KIND`` above,
        # for the sibling math-font damage class -- a standing property of the
        # page's source that a resumed run replays (``resume_restore_kinds``)
        # before this point, and that a re-run can change the answer to.
        if math_font_unresolved_pages or any(
            getattr(ev, "kind", "") == MATH_FONT_UNRECOVERED_KIND for ev in state.events
        ):
            from socr.core.audit_log import AuditEvent as _MathFontEvent

            _kept_mf: list = []
            _current_mf_pages: set[int] = set()
            for ev in state.events:
                if getattr(ev, "kind", "") != MATH_FONT_UNRECOVERED_KIND:
                    _kept_mf.append(ev)
                    continue
                _mf_detail = math_font_unresolved_details.get(ev.page_num)
                if (
                    _mf_detail is not None
                    and ev.detail == _mf_detail.detail
                    and ev.page_num not in _current_mf_pages
                ):
                    _kept_mf.append(ev)
                    _current_mf_pages.add(ev.page_num)
            state.events[:] = _kept_mf
            for n in math_font_unresolved_pages:
                if n in _current_mf_pages:
                    continue
                state.events.append(
                    _MathFontEvent(
                        page_num=n,
                        kind=MATH_FONT_UNRECOVERED_KIND,
                        engine="native",
                        detail=math_font_unresolved_details[n].detail,
                        data=math_font_unresolved_details[n].as_data(),
                    )
                )

        # #625: same retire-then-readd shape as ``UNRESOLVED_MATH_KIND`` above,
        # and for the same reason -- this is computed fresh from
        # ``pre_records`` every run, including a resumed one where a REPLAYED
        # copy (``resume_restore_kinds``) is already in ``state.events``; keyed
        # by (page, table_id, column_index) rather than page alone because one
        # page can carry several flagged columns, unlike unresolved math which
        # is page-scoped.
        #
        # Astra P2 (round 1): the identity key must include ``ditto_cells``,
        # not just (page, table_id, column_index). A replayed event whose
        # COUNT is stale (the page's earlier winner had 14 ditto cells, the
        # current winner has 1 in the same column) used to match on identity
        # alone and be kept verbatim, so the audit event and
        # ``tables_trust.json`` detail still said 14 while ``PageOutput``, the
        # CLI line and the metadata note all said 1 -- the whole point of
        # resolving off the FINAL winner, defeated by the dedup itself. A
        # stale count is now a DIFFERENT identity, exactly like
        # ``UNRESOLVED_MATH_KIND``'s own ``ev.detail == _detail.detail`` check
        # above: it is dropped and the current reduction is re-emitted.
        if ditto_unresolved_pages or any(
            getattr(ev, "kind", "") == DITTO_UNRESOLVED_KIND for ev in state.events
        ):
            from socr.core.audit_log import AuditEvent as _DittoEvent

            _current_ditto: dict[tuple[int, str, int], dict] = {
                (n, c["table_id"], c["column_index"]): c
                for n, cols in ditto_unresolved_columns.items()
                for c in cols
            }
            _kept_ditto: list = []
            _matched_ditto_keys: set[tuple[int, str, int]] = set()
            for ev in state.events:
                if getattr(ev, "kind", "") != DITTO_UNRESOLVED_KIND:
                    _kept_ditto.append(ev)
                    continue
                _d = getattr(ev, "data", None) or {}
                _key = (ev.page_num, _d.get("table_id"), _d.get("column_index"))
                _current = _current_ditto.get(_key)
                if (
                    _current is not None
                    and _key not in _matched_ditto_keys
                    and _d.get("ditto_cells") == _current["ditto_cells"]
                ):
                    _kept_ditto.append(ev)
                    _matched_ditto_keys.add(_key)
            state.events[:] = _kept_ditto
            for _key, c in _current_ditto.items():
                if _key in _matched_ditto_keys:
                    continue
                n = _key[0]
                state.events.append(
                    _DittoEvent(
                        page_num=n,
                        kind=DITTO_UNRESOLVED_KIND,
                        engine="native",
                        detail=(
                            f"table {c['table_id']} column {c['column_index']}: "
                            f"{c['ditto_cells']} ditto-mark cell(s), kept verbatim "
                            "(no fill-down)"
                        ),
                        data=dict(c),
                    )
                )

        # #1013: CLI surface for the re-judge of timed-out candidates. Outside the block
        # below on purpose: an ACCEPTED re-judge leaves a clean page that would never
        # enter it, and its CLI line is the only place the run says "no OCR was spent".
        if not self.config.quiet:
            for _rj in REJUDGE_EVENT_KINDS:
                _rj_pages = sorted(e.page_num for e in state.events if e.kind == _rj)
                if _rj_pages:
                    console.print(
                        f"  [yellow]{len(_rj_pages)} page(s) {_rj.replace('_', ' ')} "
                        f"(timed-out model candidate kept from a prior run): {_rj_pages}[/yellow]"
                    )

        if (
            failed_pages
            or native_fallback_pages
            or judge_timeout_native_pages
            or d3_floor_pages
            or native_only_distrust_pages
            or minus_retained_pages
            or invisible_retained_pages
            or prior_ocr_retained_pages
            or prior_ocr_agreement_pages
            or numbers_disagree_pages
            or numbers_dropped_pages
            or words_missing_pages
            or control_bytes_pages
            or garbled_math_retained_pages
            or native_numeric_retained_pages
            or flattened_table_pages
            or figure_unread_pages
            or text_coverage_pages
            or flagged_model_pages
            or structure_class_model_pages
            or structure_class_floor_pages
            or d3_model_table_pages
            or corrupt_math_hybrid_pages
            or unresolved_math_pages
            or math_font_unresolved_pages
            or value_drift_pages
            or table_rejected_pages
            or table_unverified_pages
            or table_withheld_pages
            or label_unverified_pages
            or ditto_unresolved_pages
            or scanned_prose_recovered_pages
            or blank_shipped_pages
            # #1187: without this the lane's two CLI lines below are unreachable whenever a
            # lost figure is the document's ONLY defect (Argon P0-2, reproduced).
            or unshipped_figure_marked_pages
        ):
            from socr.core.audit_log import AuditEvent

            for n in invisible_scan_unread_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="invisible_scan_unread",
                        engine="native",
                        detail=(
                            "the native text is an invisible OCR layer over a raster scan "
                            "(known unreliable) and no model reading was accepted; neither "
                            "the layer nor a rejected reading was shipped, the page image "
                            "marker was selected instead "
                            f"({FailureMode.INVISIBLE_SCAN_UNREAD.value}); a re-run "
                            "re-OCRs this page"
                        ),
                        data={"invisible_scan_unread": True},
                    )
                )
            for n in failed_pages:
                if n in invisible_scan_unread_pages:
                    continue
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="page_failed",
                        engine="",
                        detail=(
                            f"{FailureMode.UNREADABLE_INPUT.value}: page could not be "
                            f"loaded ({state.pages[n].load_error}); failure marker shipped"
                            if n in unloadable_failed_pages
                            else "no usable OCR output; failure marker shipped"
                        ),
                    )
                )
            for n in self._floor_line_order_pages(pre_records):
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="floor_line_order_body",
                        engine="native",
                        detail=(
                            "the band reading order of this page could not be confirmed, so the "
                            "recovered words shipped in the order the PDF text layer stores "
                            "them; every table region stays withheld"
                        ),
                        data={"floor_line_order_body": True},
                    )
                )
            for n in native_fallback_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_fallback",
                        engine="native",
                        detail=NATIVE_FALLBACK_EVENT_DETAIL,
                    )
                )
            for n in judge_timeout_native_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_untrusted_judge_timeout",
                        engine="native",
                        detail="the native text layer of this page is known bad and the page "
                        "judge TIMED OUT on the model read, so that read has no verdict and "
                        "was not shipped; the untrusted native text shipped WARNING "
                        f"({FailureMode.NATIVE_UNTRUSTED_JUDGE_TIMEOUT.value})",
                    )
                )
            for n in corrupt_math_hybrid_pages:
                hybrid = state.pages[n].corrupt_math_hybrid
                recovery_event = next(
                    (
                        event
                        for event in reversed(state.events)
                        if event.page_num == n and event.kind == "corrupt_math_region_recovery"
                    ),
                    None,
                )
                crop_paths = (
                    list(recovery_event.data.get("crop_paths", [])) if recovery_event else []
                )
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="corrupt_math_hybrid_shipped",
                        engine="native+math",
                        detail=(
                            "native prose plus crop-backed equation candidate(s) shipped "
                            "WARNING; LaTeX passed at most a syntax gate and mathematical "
                            "fidelity remains unverified"
                        ),
                        data={
                            "provider_id": hybrid.provider_id if hybrid else "",
                            "provider_model": hybrid.provider_model if hybrid else "",
                            "provider_backend": hybrid.provider_backend if hybrid else "",
                            "cost_usd": hybrid.cost_usd if hybrid else None,
                            "crop_paths": crop_paths,
                            "audit_passed": False,
                        },
                    )
                )
            # GH-211 MAJOR-2: --native-only distrust pages get their own kind
            # here too. The authoritative "table_structure_failed" event was
            # already recorded once, in ``_phase_analyze``, at extraction time
            # (data={"defect": "unverifiable_table_region"}) -- this repeats
            # the accurate "OCR never attempted" wording at assemble time so a
            # reader scanning the tail of the audit log (or the CLI summary
            # below) is not left with only the misleading native_fallback
            # phrasing for these pages.
            for n in minus_retained_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_minus_as_digit_retained",
                        engine=(
                            state.pages[n].best_output.engine
                            if state.pages[n].best_output
                            else "native"
                        ),
                        detail="native text carries an unreliable sign or glyph (a minus "
                        "read as the digit 2, or a control byte before a number) or the scan "
                        "for it failed, and no OCR read replaced it ("
                        + (
                            "--native-only"
                            if self.config.native_only
                            else "OCR unavailable or every rung failed"
                        )
                        + "); the text ships WARNING, its negative values are unverified",
                    )
                )
            for n in invisible_retained_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_invisible_text_retained",
                        engine=(
                            state.pages[n].best_output.engine
                            if state.pages[n].best_output
                            else "native"
                        ),
                        detail="the native text is an invisible baked-in OCR layer over a "
                        "full-page raster (or the scan for that failed) and no OCR read "
                        "replaced it ("
                        + (
                            "--native-only"
                            if self.config.native_only
                            else "OCR unavailable or every rung failed"
                        )
                        + "); the text ships WARNING, unverified",
                    )
                )
            for n in prior_ocr_agreement_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind=PRIOR_OCR_AGREEMENT_KIND,
                        engine=state.pages[n].best_output.engine
                        if state.pages[n].best_output
                        else "",
                        detail=PRIOR_OCR_AGREEMENT_EVENT_DETAIL,
                        data={PRIOR_OCR_AGREEMENT_KIND: True},
                    )
                )
            for n in prior_ocr_retained_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="prior_ocr_layer_retained",
                        engine=(
                            state.pages[n].best_output.engine
                            if state.pages[n].best_output
                            else "native"
                        ),
                        detail=PRIOR_OCR_RETAINED_EVENT_DETAIL,
                    )
                )
            for n in numbers_disagree_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind=NUMBERS_DISAGREE_KIND,
                        engine=(
                            state.pages[n].best_output.engine if state.pages[n].best_output else ""
                        ),
                        detail=NUMBERS_DISAGREE_EVENT_DETAIL,
                    )
                )
            for n in numbers_dropped_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind=NUMBERS_DROPPED_KIND,
                        engine=(
                            state.pages[n].best_output.engine if state.pages[n].best_output else ""
                        ),
                        detail=NUMBERS_DROPPED_EVENT_DETAIL,
                        # The numbers live HERE, never on the page (#1218 ruling).
                        data=(
                            numbers_dropped_event_data(n, numbers_dropped_by_page[n])
                            if numbers_dropped_by_page[n] is not None
                            else {"page": n, "unresolved": numbers_dropped_unresolved[n]}
                        ),
                    )
                )
            for n in words_missing_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind=WORDS_MISSING_KIND,
                        engine=(
                            state.pages[n].best_output.engine if state.pages[n].best_output else ""
                        ),
                        detail=WORDS_MISSING_EVENT_DETAIL,
                        data=words_missing_event_data(n, words_missing_by_page[n]),
                    )
                )
            for n in garbled_math_retained_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_garbled_math_retained",
                        engine=(
                            state.pages[n].best_output.engine
                            if state.pages[n].best_output
                            else "native"
                        ),
                        detail="the native text layer garbled the page's mathematics (or "
                        "the scan for that failed) and no OCR read replaced it ("
                        + (
                            "--native-only"
                            if self.config.native_only
                            else "OCR unavailable or every rung failed"
                        )
                        + "); the text ships WARNING, its mathematics unverified",
                    )
                )
            for n in native_numeric_retained_pages:
                from socr.core.native_numeric_events import native_numeric_retained_event_fields

                state.events[:] = [
                    event
                    for event in state.events
                    if not (event.page_num == n and event.kind == "native_numeric_defect_retained")
                ]
                detail, data = native_numeric_retained_event_fields(state.pages[n])
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_numeric_defect_retained",
                        engine=numeric_records[n].output.engine,
                        detail=detail,
                        data=data,
                    )
                )
            for n in flattened_table_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="table_not_reconstructed_retained",
                        engine="native",
                        detail="a table the detector missed was flattened to prose; the "
                        "native text ships WARNING (table_not_reconstructed), its table "
                        "numbers are unverified",
                    )
                )
            for n in figure_unread_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="figure_words_unread_retained",
                        engine="chart_asset",
                        detail="a figure on this page has no native word inside, so any "
                        "words in its pixels are unread; the native prose ships "
                        "WARNING (figure_words_unread)",
                    )
                )
            for n in text_coverage_pages:
                ps_n = state.pages[n]
                unknown = text_coverage_unknown_suspect(ps_n)
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind=(
                            "text_coverage_unknown_retained"
                            if unknown
                            else "text_ink_unread_retained"
                        ),
                        engine="native",
                        detail=(
                            "the ink-vs-layer coverage check could not run or decide; "
                            "the native prose ships WARNING (text_coverage_unknown); "
                            "step 1 does not call a model"
                            if unknown
                            else "text-like ink has no visible text layer over it; "
                            "the native prose ships WARNING (text_ink_unread) "
                            "with uncovered regions saved as images"
                        ),
                    )
                )
            for n in blank_shipped_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="blank_page_retained",
                        engine="blank",
                        detail="no text layer and no ink; the page shipped empty "
                        "([socr: blank page]), no model",
                    )
                )
            for n in native_only_distrust_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="native_only_table_distrusted",
                        engine="native",
                        detail="--native-only: table region unverifiable, OCR never "
                        "attempted (ladder disabled); native text shipped flagged",
                    )
                )
            # #259: the model's flagged table was KEPT. Distinct from
            # native_fallback (nothing fell back) and from the D3 floor (nothing
            # failed closed): the page ships model content under a flag.
            for n in flagged_model_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="flagged_model_table_kept",
                        engine=(
                            state.pages[n].best_output.engine if state.pages[n].best_output else ""
                        ),
                        detail=(
                            "no OCR rung was accepted, but the model produced a table and"
                            " the native layer carries a table-distrust flag; the model's"
                            " reading ships FLAGGED rather than being replaced by native"
                            + (
                                f"; kept grid is structurally defective ({_kept_defect(n)})"
                                if _kept_defect(n)
                                else ""
                            )
                        ),
                        # #259 round 3: a ragged kept grid is a thing to FLAG, not a
                        # reason to fall back to an ungridded native — so the
                        # structural predicate's answer is recorded here rather than
                        # gating the keep.
                        data={
                            "flagged_model_kept": True,
                            "grid_defect": _kept_defect(n),
                        },
                    )
                )
            # #262: the D3 floor was SUPERSEDED on these pages -- distinct from
            # ``table_region_unverifiable`` (the floor fired and a marker
            # shipped) and from ``flagged_model_table_kept`` (#259: no floor was
            # involved, only a distrust flag). A consumer of the audit log must
            # be able to tell "we shipped nothing" from "we shipped the model
            # over a hard fail", so it gets its own kind rather than reusing one.
            for n in d3_model_table_pages:
                # The engine named here is the CANDIDATE d3_floor_kept_model_output
                # chose, not the record that shipped. On a page whose passing
                # best_output wins selection outright the two differ, and the
                # audit log must name the reading the D3 supersession is about.
                _kept_d3 = d3_floor_kept_model_output(state.pages[n])
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="d3_floor_model_table_kept",
                        engine=(_kept_d3.engine if _kept_d3 else ""),
                        detail=(
                            "the native table region failed geometry/header verification"
                            " and no OCR rung was accepted, but a model attempt authored a"
                            " grid; the model's reading ships FLAGGED instead of the"
                            " failed-table marker — verify it against the source image"
                            " before citing"
                        ),
                        data={"d3_floor_superseded": True},
                    )
                )
            # TR-3: distinct audit event for D3 floor pages — do NOT record
            # native_fallback for these; they were routed to the image-asset lane
            # (failed-table marker + explicit failure), never the collapsed native.
            for n in d3_floor_pages:
                # #1266 commit 5: since commit 3 a page with NO attempt reaches this floor
                # too; its event must not claim a ladder ran. Attempted pages keep the
                # original text byte for byte.
                _ladder_clause = (
                    "and OCR ladder also failed"
                    if state.pages[n].attempts
                    else "and no OCR reading was attempted"
                )
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="table_region_unverifiable",
                        engine="native",
                        detail=(
                            "per-region geometry verifier hard-failed"
                            f" (geometry_impossible_collapse) {_ladder_clause};"
                            " D3 fail-closed: explicit failed-table marker shipped"
                            " — no collapsed/ragged table emitted"
                        ),
                        data={"d3_floor": True},
                    )
                )
            # S1: the general structure-class case (C2). Distinct from #259's
            # ``flagged_model_table_kept`` (which only fires once an OLD
            # native-distrust flag is set) and from #262's D3 supersession
            # (which requires the TR-3 hard-fail conjunction): this fires on
            # ANY structure-class page whose native branch may not author the
            # grid, flag or no flag -- the 2026-08-20 measurement's actual bug.
            for n in structure_class_model_pages:
                # Same reason as the D3 event above: name the grid candidate the
                # structure-class branch selected, not whatever finally shipped.
                _kept_sc = structure_class_grid_winner(state.pages[n])
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="structure_class_model_table_kept",
                        engine=(_kept_sc.engine if _kept_sc else ""),
                        detail=(
                            "structure-class page (table); native may not"
                            " author the grid (C1), and a model attempt did -- the"
                            " model's reading ships instead of native, flagged per its"
                            " own status"
                        ),
                        data={"structure_class_model_kept": True},
                    )
                )
            # S1/P2 case (iii): every usable grid candidate was refused or
            # absent, so the fail-closed floor ships a marker plus page image
            # and withholds every native byte. Floor pages also remain in
            # ``failed_pages`` (a whole-page floor produced no usable output);
            # this event is the floor-specific surface on top of that.
            # #713: the two page-judge-timeout surfaces. Emitted IN ADDITION to
            # the structure-class events above and below (a credentialed page is
            # still a structure-class model page; a timeout floor is still a
            # structure-class floor), because #713 is about adding the missing
            # reason, never about removing surfacing a consumer already reads.
            for n in judge_timeout_credentialed_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="judge_timeout_ladder_accepted",
                        engine=(
                            state.pages[n].best_output.engine
                            if state.pages.get(n) and state.pages[n].best_output
                            else ""
                        ),
                        detail=(
                            "the PAGE judge timed out and returned no verdict; every table "
                            "this candidate emits was accepted by the table judge ladder "
                            "against its own witness image, under a credential bound to "
                            "these exact bytes, so the reading ships DEMOTED rather than "
                            "being replaced by the fail-closed marker -- the page-level "
                            "check is INCOMPLETE and the prose was never verified"
                        ),
                        data={"judge_timeout_ladder_accepted": True},
                    )
                )
            for n in page_judge_timeout_floor_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="page_judge_timeout_floor",
                        engine="native",
                        detail=(
                            "the PAGE judge timed out on this page's only grid candidate and "
                            "no acceptance credential cleared it; the fail-closed marker plus "
                            "page image ships. Nothing REFUSED this reading -- nothing judged "
                            "it -- so re-running the page is the action, not re-reading it "
                            "with another model"
                        ),
                        data={"page_judge_timeout_floor": True},
                    )
                )
            for n in text_table_floor_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="row_shape_not_reconcilable_text_table_floor",
                        engine="native",
                        detail=(
                            "this page's only corroborating grid candidate is a TEXT table "
                            "-- prose cells with a small numeric subset -- and the native "
                            "page shows no recurring numeric column lanes, so A1b's row-shape "
                            "reconciliation does not apply and the numeric-row corroboration "
                            "route cannot carry it: matching numeric rows are not evidence "
                            "for prose cells. Nothing REFUSED this reading. It ships only on "
                            "evidence that can speak for text: a completed page-judge "
                            "acceptance, or a table-acceptance credential"
                        ),
                        data={"row_shape_not_reconcilable_text_table_floor": True},
                    )
                )
            for n in structure_class_floor_pages:
                state.events.append(
                    AuditEvent(
                        page_num=n,
                        kind="structure_class_ladder_exhausted_floor",
                        engine="native",
                        detail=(
                            "every usable grid candidate was refused/absent; marker plus "
                            "page image was selected, and the native geometry grid was "
                            "withheld (fail-closed floor)"
                        ),
                        data={"structure_class_floor": True},
                    )
                )
            if not self.config.quiet:
                _plain_failed_pages = [
                    n for n in failed_pages if n not in invisible_scan_unread_pages
                ]
                if _plain_failed_pages:
                    console.print(
                        f"  [red]{len(_plain_failed_pages)} page(s) produced no usable "
                        f"output: {_plain_failed_pages}[/red]"
                    )
                if invisible_scan_unread_pages:
                    console.print(
                        f"  [red]{len(invisible_scan_unread_pages)} scanned page(s) carry only "
                        f"an invisible OCR layer and no model reading was accepted; the page "
                        f"image marker shipped ({FailureMode.INVISIBLE_SCAN_UNREAD.value}): "
                        f"{invisible_scan_unread_pages}[/red]"
                    )
                if unloadable_failed_pages:
                    console.print(
                        f"  [red]{FailureMode.UNREADABLE_INPUT.value}: "
                        f"{len(unloadable_failed_pages)} page(s) could not be loaded "
                        f"from the PDF: {unloadable_failed_pages}[/red]"
                    )
                # #658: printed right after the failed-page line because it
                # explains part of it -- these pages failed closed for a missing
                # tool, not for anything the document or the model did, and the
                # operator's next action is an install rather than a re-read.
                no_witness_pages = self._no_witness_backend_pages(state, pre_records)
                if no_witness_pages:
                    console.print(
                        f"  [red]{len(no_witness_pages)} scanned table page(s) shipped the "
                        f"fail-closed floor with NO local OCR witness, so the table could be "
                        f"neither corroborated nor contradicted: {no_witness_pages}[/red]"
                    )
                    # One line per CAUSE. A blanket "install tesseract" is wrong
                    # for a reader that is installed and crashed, and for a page
                    # that would not rasterise.
                    for _clause in self._no_witness_clauses(state, no_witness_pages):
                        console.print(f"    [yellow]{_clause}[/yellow]")
                # #659: a shipped table with one unconfirmed label token is not
                # a failure -- printed in yellow, alongside the other ship-with-
                # doubt lines below, not with the red no-witness/failed lines
                # above. ``label_unverified_pages`` is computed once, above,
                # so this line is reachable even when it is the document's
                # ONLY defect (Astra P2a).
                if label_unverified_pages:
                    console.print(
                        f"  [yellow]{len(label_unverified_pages)} table page(s) shipped with "
                        f"an unverified row/column label (numbers corroborated): "
                        f"{label_unverified_pages}[/yellow]"
                    )
                # #625: same shape and same reasoning as the label-unverified
                # line above -- ships, not a failure, printed yellow.
                if ditto_unresolved_pages:
                    _ditto_total = sum(
                        c["ditto_cells"] for cols in ditto_unresolved_columns.values() for c in cols
                    )
                    console.print(
                        f"  [yellow]{len(ditto_unresolved_pages)} table page(s) shipped with "
                        f"{_ditto_total} ditto-mark cell(s) kept verbatim (no fill-down): "
                        f"{ditto_unresolved_pages}[/yellow]"
                    )
                # #649/#697: the page's own prose shipped (not the bare
                # marker), but it is UNVERIFIED -- no OCR attempt could be
                # spliced around the withheld table -- so this is printed red
                # alongside the other ERROR-status endings above, not yellow
                # with the ship-with-doubt lines. ``scanned_prose_recovered_
                # pages`` is computed once, above, so this line is reachable
                # even when it is the document's ONLY signal.
                if scanned_prose_recovered_pages:
                    _scan_pgs, _born_pgs = self._scanned_prose_recovered_by_kind(pre_records)
                    if _scan_pgs:
                        console.print(
                            f"  [red]{len(_scan_pgs)} scanned page(s) shipped "
                            "unverified recovered prose (no OCR attempt could be spliced around a "
                            f"withheld table): {_scan_pgs}[/red]"
                        )
                    if _born_pgs:
                        console.print(
                            f"  [red]{len(_born_pgs)} born-digital page(s) shipped "
                            "unverified recovered prose (the page's own text layer; its table "
                            f"content withheld): {_born_pgs}[/red]"
                        )
                _line_order_pgs = self._floor_line_order_pages(pre_records)
                if _line_order_pgs:
                    console.print(
                        f"  [red]{len(_line_order_pgs)} page(s) shipped recovered words in the "
                        "PDF layer's own line order (band reading order not confirmed; table "
                        f"content withheld): {_line_order_pgs}[/red]"
                    )
                if native_fallback_pages:
                    console.print(
                        f"  [yellow]{len(native_fallback_pages)} structured/enhancement page(s) "
                        f"fell back to native text: {native_fallback_pages}[/yellow]"
                    )
                if judge_timeout_native_pages:
                    console.print(
                        f"  [yellow]{len(judge_timeout_native_pages)} page(s) shipped UNTRUSTED "
                        "native text: the page judge timed out on the model read, so it was "
                        f"never judged: {judge_timeout_native_pages}[/yellow]"
                    )
                if minus_retained_pages:
                    console.print(
                        f"  [yellow]{len(minus_retained_pages)} page(s) shipped native text "
                        "with an unreliable sign or glyph (minus read as 2, or a control "
                        "byte before a number; no OCR read replaced "
                        f"it): {minus_retained_pages}[/yellow]"
                    )
                if invisible_retained_pages:
                    console.print(
                        f"  [yellow]{len(invisible_retained_pages)} page(s) shipped an "
                        "invisible baked-in OCR text layer from a scan (no OCR read "
                        f"replaced it): {invisible_retained_pages}[/yellow]"
                    )
                if prior_ocr_retained_pages:
                    console.print(
                        f"  [yellow]{len(prior_ocr_retained_pages)} page(s) carry an earlier "
                        "OCR run's text layer that no independent reading has agreed with "
                        f"(marked, not checked): {prior_ocr_retained_pages}[/yellow]"
                    )
                if numbers_disagree_pages:
                    console.print(
                        f"  [yellow]{len(numbers_disagree_pages)} model-read page(s) ship a "
                        "number the page's own text layer does not hold (named on the page): "
                        f"{numbers_disagree_pages}[/yellow]"
                    )
                if numbers_dropped_pages:
                    console.print(
                        f"  [yellow]{numbers_dropped_cli_line(numbers_dropped_pages)}[/yellow]"
                    )
                if words_missing_pages:
                    console.print(
                        f"  [yellow]{words_missing_cli_line(words_missing_pages)}[/yellow]"
                    )
                if control_bytes_pages:
                    console.print(
                        f"  [yellow]{control_bytes_cli_line(control_bytes_pages)}[/yellow]"
                    )
                if garbled_math_retained_pages:
                    console.print(
                        f"  [yellow]{len(garbled_math_retained_pages)} page(s) shipped native "
                        "text whose mathematics the text layer garbled (no OCR read "
                        f"replaced it): {garbled_math_retained_pages}[/yellow]"
                    )
                if native_numeric_retained_pages:
                    console.print(
                        f"  [yellow]{len(native_numeric_retained_pages)} page(s) retained native text "
                        f"with unresolved numeric defects or a failed scan: {native_numeric_retained_pages}[/yellow]"
                    )
                if flattened_table_pages:
                    console.print(
                        f"  [yellow]{len(flattened_table_pages)} page(s) have a table that "
                        "detection missed and native text flattened to prose "
                        f"(shipped WARNING): {flattened_table_pages}[/yellow]"
                    )
                if figure_unread_pages:
                    console.print(
                        f"  [yellow]{len(figure_unread_pages)} page(s) have a figure with "
                        "no native word inside; its words are unread "
                        f"(shipped WARNING): {figure_unread_pages}[/yellow]"
                    )
                if text_coverage_pages:
                    console.print(
                        f"  [yellow]{len(text_coverage_pages)} page(s) have text-like ink "
                        "with no visible text layer, or the coverage check could not "
                        f"decide (shipped WARNING): {text_coverage_pages}[/yellow]"
                    )
                if blank_shipped_pages:
                    console.print(
                        f"  [cyan]{len(blank_shipped_pages)} blank page(s): no text and no "
                        f"ink; shipped empty, no model: {blank_shipped_pages}[/cyan]"
                    )
                if corrupt_math_hybrid_pages:
                    console.print(
                        f"  [yellow]{len(corrupt_math_hybrid_pages)} page(s) shipped "
                        "crop-backed equation candidate(s); mathematical fidelity "
                        f"remains unverified: {corrupt_math_hybrid_pages}[/yellow]"
                    )
                if unresolved_math_pages:
                    console.print(
                        f"  [yellow]{len(unresolved_math_pages)} page(s) shipped unmapped "
                        "math glyphs no retained recovery covers; the mathematics on them "
                        f"is lost, not merely unverified: {unresolved_math_pages}[/yellow]"
                    )
                if math_font_unresolved_pages:
                    console.print(
                        f"  [yellow]{len(math_font_unresolved_pages)} page(s) shipped "
                        "math-font typesetting no retained equation-lane recovery covers "
                        f"(subscripts, Greek letters, reading order): "
                        f"{math_font_unresolved_pages}[/yellow]"
                    )
                if native_only_distrust_pages:
                    console.print(
                        f"  [yellow]{len(native_only_distrust_pages)} page(s) shipped native "
                        f"text with an unverifiable table region (--native-only: OCR not "
                        f"attempted): {native_only_distrust_pages}[/yellow]"
                    )
                if flagged_model_pages:
                    console.print(
                        f"  [yellow]{len(flagged_model_pages)} table page(s) shipped the "
                        f"model's FLAGGED reading (no rung accepted; native table "
                        f"distrusted): {flagged_model_pages}[/yellow]"
                    )
                if structure_class_model_pages:
                    console.print(
                        f"  [yellow]{len(structure_class_model_pages)} structure-class page(s) "
                        f"shipped the model's grid reading over native (native may not author "
                        f"a grid): {structure_class_model_pages}[/yellow]"
                    )
                if header_binding_unverified_pages:
                    console.print(
                        f"  [yellow]{len(header_binding_unverified_pages)} page(s) shipped a "
                        f"corroborated table with header binding unverified: "
                        f"{header_binding_unverified_pages}[/yellow]"
                    )
                # #713: printed BEFORE the generic floor line so the operator sees
                # the specific cause first. A timed-out page-judge is an
                # infrastructure fact with a different next action -- re-run the
                # page -- than "every candidate was refused", which is a content
                # fact and calls for a different model.
                if judge_timeout_credentialed_pages:
                    console.print(
                        f"  [yellow]{len(judge_timeout_credentialed_pages)} page(s) shipped "
                        f"DEMOTED on a PAGE-JUDGE TIMEOUT: every table was ladder-accepted "
                        f"under a credential bound to these bytes, the page-level check never "
                        f"completed, the prose is unverified: "
                        f"{judge_timeout_credentialed_pages}[/yellow]"
                    )
                if page_judge_timeout_floor_pages:
                    console.print(
                        f"  [red]{len(page_judge_timeout_floor_pages)} page(s) failed closed on "
                        f"a PAGE-JUDGE TIMEOUT (nothing refused the reading -- nothing judged "
                        f"it; no acceptance credential): {page_judge_timeout_floor_pages}[/red]"
                    )
                if text_table_floor_pages:
                    console.print(
                        f"  [red]{len(text_table_floor_pages)} page(s) failed closed on a TEXT "
                        f"TABLE the numeric-row corroboration route cannot verify (prose cells; "
                        f"no recurring numeric column lanes, so numeric-row reconciliation "
                        f"does not apply -- which is not a claim that no judge refused it). "
                        f"Needs a completed page-judge acceptance or a table-acceptance "
                        f"credential: {text_table_floor_pages}[/red]"
                    )
                if structure_class_floor_pages:
                    console.print(
                        f"  [red]{len(structure_class_floor_pages)} structure-class page(s) hit "
                        f"the fail-closed floor (usable grid candidates refused/absent; marker "
                        f"plus page image selected; native geometry grid withheld): "
                        f"{structure_class_floor_pages}[/red]"
                    )
                if value_drift_pages:
                    from socr.tables.native_verifier import describe_drift

                    console.print(
                        f"  [red]{len(value_drift_pages)} kept table(s) carry a DISPUTED "
                        f"value (detected, not adjudicated): {value_drift_pages}[/red]"
                    )
                    for _e in state.events:
                        if getattr(_e, "kind", "") != "table_value_drift_unadjudicated":
                            continue
                        _rows = (getattr(_e, "data", None) or {}).get("drifted_rows") or []
                        if _rows:
                            console.print(f"    [red]p{_e.page_num}: {describe_drift(_rows)}[/red]")
                if d3_model_table_pages:
                    console.print(
                        f"  [red]{len(d3_model_table_pages)} table page(s) shipped a MODEL"
                        f" reading over a failed-closed native table region (verify against"
                        f" the source image before citing): {d3_model_table_pages}[/red]"
                    )
                if d3_floor_pages:
                    console.print(
                        f"  [red]{len(d3_floor_pages)} table page(s) hit the D3 fail-closed"
                        f" floor (unverifiable region → explicit failure marker): "
                        f"{d3_floor_pages}[/red]"
                    )
                if table_withheld_pages:
                    _withheld_latched = [
                        n
                        for n in table_withheld_pages
                        if getattr(state.pages.get(n), "table_judge_retry_pending", False)
                    ]
                    _contradicted = _native_contradiction_withheld_pages(state)
                    _row_bound = _row_binding_withheld_pages(state)
                    _withheld_by_binding = [
                        n
                        for n in table_withheld_pages
                        if n in _row_bound and n not in _contradicted
                    ]
                    _withheld_by_ladder = [
                        n
                        for n in table_withheld_pages
                        if n not in _contradicted and n not in _withheld_by_binding
                    ]
                    _withheld_by_text = [n for n in table_withheld_pages if n in _contradicted]
                    if _withheld_by_binding:
                        console.print(
                            f"  [red]{len(_withheld_by_binding)} table page(s) WITHHELD — "
                            f"TABLE_WITHHELD (the table's row labels do not bind to the values "
                            f"on the page's text layer; the table's content was NOT shipped, see "
                            f"the page image): "
                            + ", ".join(
                                f"p{n} ({'/'.join(_row_bound[n])})" for n in _withheld_by_binding
                            )
                            + "[/red]"
                        )
                    if _withheld_by_text:
                        console.print(
                            f"  [red]{len(_withheld_by_text)} table page(s) WITHHELD — "
                            f"TABLE_WITHHELD (the ladder could not verify the table and the "
                            f"PDF's own text contradicts it; the table's content was NOT "
                            f"shipped, see the page image): "
                            + ", ".join(
                                f"p{n} ({'/'.join(_contradicted[n])})" for n in _withheld_by_text
                            )
                            + "[/red]"
                        )
                    if _withheld_by_ladder:
                        console.print(
                            f"  [red]{len(_withheld_by_ladder)} table page(s) WITHHELD — "
                            f"TABLE_WITHHELD (the judge ladder rejected the table and a blind "
                            f"cell transcription read different tokens out of the same cells; "
                            f"the table's content was NOT shipped, see the page image): "
                            f"{_withheld_by_ladder}[/red]"
                        )
                    if _withheld_latched:
                        _withheld_kinds = _latched_rung_kinds(state, _withheld_latched)
                        _which = (
                            ", ".join(_withheld_kinds) if _withheld_kinds else "kind not recorded"
                        )
                        console.print(
                            f"  [yellow]  of those, {len(_withheld_latched)} had a table-judge "
                            f"rung unavailable ({_which}) and are retryable on resume: "
                            f"{_withheld_latched}[/yellow]"
                        )
                if table_rejected_pages:
                    console.print(
                        f"  [red]{len(table_rejected_pages)} table page(s) failed the judge "
                        f"ladder — TABLE_REJECTED (models looked and said no; not retryable): "
                        f"{table_rejected_pages}[/red]"
                    )
                _visual_kept, _visual_lost = self._visual_values_split(state)
                if _visual_kept:
                    # GH-519: the debt gets a line of its own. It is not a
                    # failure -- the lane did the right thing -- so it is
                    # stated, not coloured as an error.
                    console.print(
                        f"  [cyan]{len(_visual_kept)} chart-asset page(s): visual values not "
                        f"transcribed; in-image text is preserved in the page image only: "
                        f"{_visual_kept}[/cyan]"
                    )
                _sf_shipped, _sf_suppressed, _sf_lost = self._scanned_figure_split(
                    state, pre_records
                )
                if _sf_shipped:
                    console.print(
                        f"  [cyan]{len(_sf_shipped)} scanned figure page(s): the page image "
                        f"ships beside the page text: {_sf_shipped}[/cyan]"
                    )
                if _sf_suppressed:
                    console.print(
                        f"  [yellow]{len(_sf_suppressed)} scanned figure page(s): the page "
                        f"image was rendered but the page ships without a reference to it: "
                        f"{_sf_suppressed}[/yellow]"
                    )
                if _sf_lost:
                    console.print(
                        f"  [red]{len(_sf_lost)} scanned figure page(s): the page image was "
                        f"not saved; the figure is preserved nowhere: {_sf_lost}[/red]"
                    )
                # #1187: the figures a page named and did not show. Same two colours and
                # the same reason: a crop that ships is a note, a figure preserved nowhere
                # is a loss.
                _uf_shipped = sorted(
                    {
                        int(e.page_num)
                        for e in state.events
                        if getattr(e, "kind", "") == UNSHIPPED_FIGURE_RENDERED_KIND
                        and getattr(e, "page_num", None) is not None
                    }
                )
                # #1225: a chart-skeleton page names no figure, so it gets its own line.
                _uf_skeleton = sorted(
                    {
                        int(e.page_num)
                        for e in state.events
                        if getattr(e, "kind", "") == UNSHIPPED_FIGURE_CHART_SKELETON_KIND
                        and getattr(e, "page_num", None) is not None
                    }
                )
                _uc_pages = {
                    k: sorted(
                        {
                            int(e.page_num)
                            for e in state.events
                            if getattr(e, "kind", "") == k
                            and getattr(e, "page_num", None) is not None
                        }
                    )
                    for k in (
                        UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND,
                        UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND,
                    )
                }
                _uc_shipped = _uc_pages[UNSHIPPED_FIGURE_UNCAPTIONED_CROP_KIND]
                _uc_lost = _uc_pages[UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND]
                _pr_shipped, _pr_lost, _pr_placeholder = self._presence_pages(state)
                _uf_marked = sorted(
                    {
                        int(e.page_num)
                        for e in state.events
                        if getattr(e, "kind", "") in UNSHIPPED_FIGURE_MARKED_KINDS
                        and getattr(e, "page_num", None) is not None
                    }
                    - set(_uf_skeleton)
                    - set(_uc_shipped)
                    - set(_uc_lost)
                    - set(_pr_lost)
                    - set(_pr_placeholder)
                )
                if _uf_shipped:
                    console.print(
                        f"  [cyan]{len(_uf_shipped)} page(s) named a figure they did not "
                        f"show: a crop of the located region now ships, its values "
                        f"untranscribed: {_uf_shipped}[/cyan]"
                    )
                if _uf_marked:
                    console.print(
                        f"  [red]{len(_uf_marked)} page(s) named a figure socr could not "
                        f"locate, could not save, or could not tell apart from the others the "
                        f"page names; the page is marked: {_uf_marked}[/red]"
                    )
                if _pr_shipped:
                    console.print(
                        f"  [cyan]{len(_pr_shipped)} page(s) draw a chart that ships as an "
                        f"image crop, its values untranscribed: {_pr_shipped}[/cyan]"
                    )
                if _pr_lost:
                    console.print(
                        f"  [red]{len(_pr_lost)} page(s) draw a chart with axis ticks whose "
                        f"crop could not be saved; it is preserved nowhere; the page is "
                        f"marked: {_pr_lost}[/red]"
                    )
                if _pr_placeholder:
                    console.print(
                        f"  [red]{len(_pr_placeholder)} page(s) carry an unmatched figure "
                        f"placeholder (a figure the reading marked, with no picture of it); "
                        f"the page is marked: {_pr_placeholder}[/red]"
                    )
                if _uc_shipped:
                    console.print(
                        f"  [red]{len(_uc_shipped)} page(s) name no figure and show none: the "
                        f"page contains graphics and a picture of the full page ships, "
                        f"nothing in it read or verified; the page is marked: "
                        f"{_uc_shipped}[/red]"
                    )
                if _uc_lost:
                    console.print(
                        f"  [red]{len(_uc_lost)} page(s) name no figure, contain graphics and "
                        f"no picture of the page could be saved; they are preserved nowhere; "
                        f"the page is marked: {_uc_lost}[/red]"
                    )
                if _uf_skeleton:
                    console.print(
                        f"  [red]{len(_uf_skeleton)} page(s) carry a chart's axis ticks, "
                        f"with no picture of it; the page is marked: "
                        f"{_uf_skeleton}[/red]"
                    )
                if _visual_lost:
                    # GH-566: and the render-failure pages are NOT that. Nothing
                    # holds their figure, so this line is a loss, not a note.
                    console.print(
                        f"  [red]{len(_visual_lost)} chart-asset page(s): visual values not "
                        f"transcribed AND the page image was not saved; in-image text is "
                        f"preserved nowhere: {_visual_lost}[/red]"
                    )
                if table_unverified_pages:
                    # GH-560: same split as the document note -- an operator
                    # told "retryable on resume" will re-run, and for a
                    # no-witness terminal that run changes nothing.
                    (
                        _retryable,
                        _not_retryable,
                        _unwitnessed,
                        _incomplete,
                    ) = self._unverified_wording_split(state, table_unverified_pages)
                    if _retryable:
                        console.print(
                            f"  [yellow]{len(_retryable)} table page(s) could not be "
                            f"judged — TABLE_UNVERIFIED (ladder exhausted without an answer; "
                            f"retryable on resume): {_retryable}[/yellow]"
                        )
                    if _not_retryable:
                        # GH-581: a binding contradiction or an unaccepted
                        # rung answer -- neither latches, so this must not
                        # say "retryable" either.
                        console.print(
                            f"  [yellow]{len(_not_retryable)} table page(s) could not be "
                            f"judged — TABLE_UNVERIFIED (ladder found no accepted verdict; "
                            f"not retryable): {_not_retryable}[/yellow]"
                        )
                    if _unwitnessed:
                        console.print(
                            f"  [yellow]{len(_unwitnessed)} table page(s) were not judged — "
                            f"TABLE_UNVERIFIED (no table witness could be prepared, so no rung "
                            f"ran; not retryable): {_unwitnessed}[/yellow]"
                        )
                    if _incomplete:
                        # GH-581 cold review round 2, finding 1: a completeness
                        # miss, distinct from both buckets above.
                        console.print(
                            f"  [yellow]{len(_incomplete)} table page(s) reached assemble with "
                            f"no table-judge terminal — TABLE_UNVERIFIED (will be reprocessed "
                            f"because the terminal is incomplete): {_incomplete}[/yellow]"
                        )

        # MAJOR 6(a) on #269: only the SIDECAR flush belongs here, after the
        # bucket derivation and audit-event-append block above.
        # `_flush_page_sidecar` filters `state.events` by page_num at the
        # MOMENT it writes each sidecar -- so flushing before the S1 events
        # (`structure_class_model_table_kept` /
        # `structure_class_ladder_exhausted_floor`)
        # were appended meant those events never reached `pages/NNN.json`'s
        # `audit_events` field at all, and no later pass corrects a sidecar
        # (`_rewrite_all_fragments` only rewrites `.md` fragments).
        #
        # The fragment write + byte-identity stitch check stays at its
        # ORIGINAL position, right after `page_texts` is computed (above,
        # before `failed_pages`) -- an earlier version of this fix moved that
        # check down here too, past where `strip_phantom_images` /
        # `_guard_fabricated_image_refs_document` mutate `final_text`, which
        # tripped the check on every document where the strip actually
        # changed something (output stayed correct; only the self-check
        # false-alarmed). Sidecar delivery and the stitch guard have
        # different correctness requirements -- one wants the LATEST events,
        # the other wants the PRE-strip text -- so they no longer share a loop.
        # Non-fatal: any error here leaves whatever sidecars were already
        # written, in-memory body is unaffected either way.
        if page_texts:
            try:
                page_nums = list(range(1, state.handle.page_count + 1))
                for pnum in page_nums:
                    # GH-485: explicitly EMPTY, not omitted. This flush runs
                    # before the figure phase, so there is nothing to carry --
                    # but every terminal writer now names its figure source, so
                    # "no figures yet" and "forgot to pass them" cannot look
                    # alike. The post-figure re-flush below supplies the real
                    # ones.
                    self._flush_page_sidecar(state, pnum, output_dir, extra_figures=[])
            except Exception as exc:
                logger.warning(
                    "PP-1 [%s]: sidecar flush failed (%s)",
                    state.handle.path.name,
                    exc,
                )

        # Compute total processing time
        total_time = sum(r.processing_time for r in state.engine_runs)

        # Build the final result
        final_result = EngineResult(
            document_path=state.handle.path,
            engine=", ".join(state.engines_used) if state.engines_used else "none",
            status=status,
            pages=[
                PageOutput(
                    page_num=0,
                    text=final_text,
                    status=PageStatus.SUCCESS if has_text else PageStatus.ERROR,
                    engine=", ".join(state.engines_used),
                )
            ],
            pages_processed=state.handle.page_count,
            processing_time=total_time,
            cost=state.total_cost,
            audit_passed=status == DocumentStatus.SUCCESS,
        )
        if incomplete_only_pages:
            final_result.error = _pages_not_success_note(incomplete_only_pages)
        # GH-189 piece 7: the chart crops must reach ``figure_refs`` even with
        # ordinary figure extraction switched off, and ``final_result.figures``
        # is the carrier every terminal sidecar writer reads.
        self._merge_chart_region_figures(state, final_result)
        if failed_pages:
            from socr.core.result import LOST_CONTENT_NOTE

            final_result.error = (
                f"page(s) {', '.join(str(n) for n in failed_pages)} {LOST_CONTENT_NOTE}"
            )
            if unloadable_failed_pages:
                final_result.error += (
                    f"; {FailureMode.UNREADABLE_INPUT.value}: page(s) "
                    f"{', '.join(str(n) for n in unloadable_failed_pages)} "
                    "could not be loaded from the PDF"
                )
        if corrupt_math_hybrid_pages:
            _math_note = "corrupt equation candidate unverified on page(s) " + ", ".join(
                str(n) for n in corrupt_math_hybrid_pages
            )
            if final_result.error:
                final_result.error = f"{final_result.error}; {_math_note}"
            else:
                final_result.error = _math_note
        if unresolved_math_pages:
            # #165: no "enable the recovery flags" advice. The flags may already
            # have run; the honest note says what is missing and where the
            # evidence is, and leaves the remedy to the reader.
            _unresolved_note = (
                "unrecovered math glyphs on page(s) "
                + ", ".join(str(n) for n in unresolved_math_pages)
                + "; inspect the source page and any retained crops ("
                + "; ".join(
                    f"p{n}: {unresolved_math_details[n].reason}" for n in unresolved_math_pages
                )
                + ")"
            )
            if final_result.error:
                final_result.error = f"{final_result.error}; {_unresolved_note}"
            else:
                final_result.error = _unresolved_note

        if math_font_unresolved_pages:
            # #140 REVISE: deliberately NOT appended to ``final_result.error``.
            # That field is load-bearing -- ``cli.py`` greps it for
            # ``LOST_CONTENT_NOTE`` and GH-177's contract documents it as
            # "already AUDIT_FAILED" -- so a populated ``error`` on a
            # ``success=True`` result is a state a reader checking ``error``
            # before ``status`` would misread as the full failure blast
            # radius this ticket's criterion-4 revision specifically chose
            # NOT to impose (see the decision log). This is an interim
            # observability patch, not a confirmed-loss note: font presence
            # is a suspicion, not evidence anything was actually garbled (no
            # false-positive rate has been measured). It rides in
            # ``audit_notes`` instead -- additive, never read as a failure
            # signal -- while the event, sidecar persistence, retire-readd
            # reconciliation and CLI line (below) are unchanged.
            _math_font_note = (
                "math-font typesetting no retained equation-lane recovery covers on "
                "page(s) "
                + ", ".join(str(n) for n in math_font_unresolved_pages)
                + "; inspect the source page and any retained equation crops ("
                + "; ".join(
                    f"p{n}: {math_font_unresolved_details[n].reason}"
                    for n in math_font_unresolved_pages
                )
                + ")"
            )
            if _math_font_note not in final_result.audit_notes:
                final_result.audit_notes.append(_math_font_note)

        # PP-2 cascade HALT: propagate the halt reason into the result error
        # so callers and tests can detect a partial-save due to a wedged backend.
        _pp2_halt = state.pp2_halt_reason
        if _pp2_halt:
            _unprocessed = sorted(
                n for n, ps_ in state.pages.items() if ps_.not_processed_after_halt
            )
            if _unprocessed:
                _pp2_halt = (
                    f"{_pp2_halt} ({len(_unprocessed)} page(s) not processed: "
                    + ", ".join(str(n) for n in _unprocessed)
                    + "; re-run to process them)"
                )
            # Append to any existing per-page error rather than overwriting it.
            if final_result.error:
                final_result.error = f"{final_result.error}; {_pp2_halt}"
            else:
                final_result.error = _pp2_halt

        # GH-97: surface degenerate table-row repetition at document level. The
        # per-page audit events alone are not enough - a consumer gating on
        # ``metadata.json`` must be able to see that a page's table was
        # truncated without parsing the full audit log.
        _rep_note = self._repetition_truncated_note(state.events)
        if _rep_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_rep_note}"
            else:
                final_result.error = _rep_note
        # GH-95: document-level table-distrust pointer. ``DocMetadata`` has a
        # fixed field set with no slot for a trust count, so the signal rides in
        # the one free-text field, prefixed with a stable token a downstream CLI
        # can gate on by substring. ``tables_trust.json`` remains authoritative;
        # this only tells a consumer to go look. Appended (never overwriting) so
        # a lost-content or halt reason still reads first.
        # GH-225: surface fabricated image references at document level, for
        # the same reason GH-97 does above — a consumer reading metadata.json
        # must be able to see that a page shipped invented content.
        _fab_note = self._fabricated_url_note(state.events)
        if _fab_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_fab_note}"
            else:
                final_result.error = _fab_note
        # GH-318: surface an unresolved chart-routing decision at document level,
        # for the same reason GH-225 does above — the audit event is durable but
        # a consumer reading metadata.json must not have to open audit_log.json
        # to learn that a page's routing was never decided.
        # #658: surface the no-witness ending at document level, for the same
        # no-silent-loss reason as the notes around it -- and because this one
        # names a fix the operator can actually apply.
        _witness_note = self._no_witness_backend_note(state, pre_records)
        if _witness_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_witness_note}"
            else:
                final_result.error = _witness_note
        # #659: surface a shipped-but-unverified-label table at document
        # level, for the same no-silent-loss reason as the note above -- but
        # this one is not a failure, so it never overrides a failure note that
        # already occupies the free-text field; it only appends.
        _label_note = self._label_unverified_note(pre_records)
        if _label_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_label_note}"
            else:
                final_result.error = _label_note
        # #625: same no-silent-loss reason and the same append-only rule as
        # the label-unverified note above -- not a failure, never overrides.
        _ditto_note = self._ditto_unresolved_note(pre_records)
        if _ditto_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_ditto_note}"
            else:
                final_result.error = _ditto_note
        # #649/#697: surface a recovered-prose ending at document level, for
        # the same no-silent-loss reason as the notes above. #649 already
        # ships the prose -- this only makes the recovery's provenance
        # visible without opening the page sidecar.
        _prose_recovered_note = self._scanned_prose_recovered_note(pre_records)
        if _prose_recovered_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_prose_recovered_note}"
            else:
                final_result.error = _prose_recovered_note
        _chart_note = self._chart_detection_failed_note(state)
        if _chart_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_chart_note}"
            else:
                final_result.error = _chart_note
        # GH-189: surface a lost or unplaceable chart region at document level,
        # for the same reason GH-318 does above.
        _chart_region_note = self._chart_region_note(state)
        if _chart_region_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_chart_region_note}"
            else:
                final_result.error = _chart_region_note
        # GH-674: surface an orphaned equation-region crop at document level,
        # for the same no-silent-loss reason GH-189 does above.
        _equation_sidecar_note = self._equation_sidecar_skipped_note(state)
        if _equation_sidecar_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_equation_sidecar_note}"
            else:
                final_result.error = _equation_sidecar_note
        _trust_note = self._tables_trust_note(state, pre_records)
        if _trust_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_trust_note}"
            else:
                final_result.error = _trust_note
        # GH-353: surface the table judge ladder terminals at document level,
        # for the same no-silent-loss reason GH-318/GH-225 do above.
        _ladder_note = self._table_judge_ladder_note(state)
        if _ladder_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_ladder_note}"
            else:
                final_result.error = _ladder_note
        _floor_note = self._structure_class_floor_note(state, pre_records)
        if _floor_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_floor_note}"
            else:
                final_result.error = _floor_note
        # GH-519: the chart lane's debt, at document level for the same
        # no-silent-loss reason as every note above it.
        _visual_note = self._visual_values_not_transcribed_note(state)
        if _visual_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_visual_note}"
            else:
                final_result.error = _visual_note
        # #1187: and the figures a page named and did not show, for the same reason.
        _unshipped_fig_note = self._unshipped_figure_note(state)
        if _unshipped_fig_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_unshipped_fig_note}"
            else:
                final_result.error = _unshipped_fig_note
        # #1030: and the scanned figure pages, for the same reason.
        _scanned_fig_note = self._scanned_figure_note(state, pre_records)
        if _scanned_fig_note:
            if final_result.error:
                final_result.error = f"{final_result.error}; {_scanned_fig_note}"
            else:
                final_result.error = _scanned_fig_note
        # #1185: and the pages whose numbers their own text layer contradicts.
        if numbers_disagree_pages:
            _numbers_note = numbers_disagree_note(numbers_disagree_pages)
            if final_result.error:
                final_result.error = f"{final_result.error}; {_numbers_note}"
            else:
                final_result.error = _numbers_note
        # #1218: and the pages whose reading omits numbers the layer prints in table rows.
        if numbers_dropped_pages:
            _dropped_note = numbers_dropped_note(numbers_dropped_pages)
            if final_result.error:
                final_result.error = f"{final_result.error}; {_dropped_note}"
            else:
                final_result.error = _dropped_note
        # #1294: and the pages that ship without words their own text layer prints.
        if words_missing_pages:
            _words_note = words_missing_note(words_missing_pages)
            if final_result.error:
                final_result.error = f"{final_result.error}; {_words_note}"
            else:
                final_result.error = _words_note
        # #1306: and the pages that ship control bytes of their own layer as U+FFFD.
        if control_bytes_pages:
            _control_note = control_bytes_note(control_bytes_pages)
            if final_result.error:
                final_result.error = f"{final_result.error}; {_control_note}"
            else:
                final_result.error = _control_note

        # Save markdown + metadata BEFORE the figure phase: the describe loop
        # makes long paid API calls, and any exception there used to lose the
        # fully-extracted OCR text with no record at all (no .md, no
        # metadata.json — observed on real runs). Text is final at this point;
        # figures only append to it. When the figure phase is still pending,
        # the metadata is PROVISIONAL: a ":pre-figures" fingerprint suffix
        # guarantees the resume gate never matches it, so a hard crash during
        # figures leaves a retryable record instead of a skipped-forever doc.
        #
        # ``save_figures`` triggers PNG extraction + image-ref embedding.
        # ``describe_figures`` additionally calls the VLM caption engine.
        # Either flag activates the figure phase; the orchestrator gates the
        # VLM call inside ``_describe_and_embed_figures`` on ``describe_figures``
        # so ``--save-figures`` alone never produces caption prose.
        runs_figures = (self.config.save_figures or self.config.describe_figures) and has_text
        # GH-503: set by the figure phase's crash handler, and read by every
        # later metadata write in this method. A metadata write that forgets it
        # re-finalises the record and restores the skipped-forever bug.
        figure_phase_failed = False
        if has_text:
            saved_path = self._save_markdown(state, final_text, output_dir)
            if not self.config.quiet:
                console.print(f"  [blue]Output:[/blue] {saved_path}")
        self._record_table_counts(state, pre_records)
        # Number-free crop descriptions are written AFTER this first metadata write, so a document
        # that still owes them must be provisional here too: an interruption before they are
        # written then leaves a record the resume gate refuses, never a complete-looking one.
        # Only documents that actually reference a crop asset owe them; a document without one is
        # handled exactly as before.
        runs_descriptions = (
            has_text
            and self._crop_descriptions_enabled()
            and _crop_descriptions.has_crop_ref(final_text)
        )
        # Keep the pre-finalize metadata write strictly provisional whenever text
        # is being assembled: final-body guards, fragment rewrites, terminal sidecars,
        # manifest, and audit/trust artifacts all run below, and only after they finish
        # may root/doc metadata publish a non-provisional ``completed`` record.
        if has_text:
            self._write_metadata(
                state,
                final_result,
                output_dir,
                has_text,
                provisional=True,
            )

        # Figure extraction + description + embedding. A figure-phase failure
        # must never destroy the completed OCR run — fall back to the already-
        # saved un-embedded text.
        if runs_figures or runs_descriptions:
            try:
                embedded_text = (
                    self._describe_and_embed_figures(
                        state,
                        final_result,
                        output_dir,
                        final_text,
                    )
                    if runs_figures
                    else final_text
                )
            except Exception as exc:
                # GH-503: the record STAYS provisional. The pre-figures write a
                # few lines up says a crash here "leaves a retryable record
                # instead of a skipped-forever doc"; finalising it in this
                # handler overwrote exactly the suffix that promise depends on,
                # so an ordinary re-run of a document whose figure phase died
                # was SKIPPED and its provenance stayed empty forever under a
                # SUCCESS. Only --reprocess repaired it, and nothing told the
                # operator to reach for it.
                #
                # The cost is that a PERSISTENTLY failing figure phase
                # reprocesses on every run. That is what retryable means, and it
                # is the lesser evil against shipping empty provenance silently.
                figure_phase_failed = True
                logger.warning("figure phase failed (%s); keeping the un-embedded markdown", exc)
                if not self.config.quiet:
                    console.print(
                        f"  [yellow]Figure phase failed ({exc}); output saved "
                        "without figure descriptions. The record stays retryable: "
                        "a plain re-run will re-enter the figure phase[/yellow]"
                    )
                # Durable, page-independent record of the loss. The console line
                # scrolls away; the audit trail is what a later reader has.
                from socr.core.audit_log import AuditEvent as _FigureCrashEvent

                state.events.append(
                    _FigureCrashEvent(
                        page_num=0,
                        kind="figure_phase_failed",
                        engine="",
                        detail=f"{type(exc).__name__}: {exc}",
                        data={"record_left_provisional": True},
                    )
                )
                embedded_text = final_text
            if embedded_text != final_text:
                final_text = embedded_text
                final_result.pages[0].text = final_text
                self._save_markdown(state, final_text, output_dir)

            # Number-free descriptions under genuine figure crops. After the figure phase, so
            # extracted-figure crops are in the text, and BEFORE the metadata is finalised below
            # and before the final-body guard / fragment rewrite / sidecar flush, so every
            # on-disk copy carries the same bytes and the record only looks complete once the
            # descriptions are in. Optional enrichment: an exception is logged and an
            # event recorded; it is never fatal and never moves status.
            if has_text and self._crop_descriptions_enabled():
                try:
                    described_text = self._describe_crop_refs(
                        state,
                        output_dir,
                        final_text,
                        figures=list(getattr(final_result, "figures", []) or []),
                    )
                except Exception as exc:
                    # Enrichment never changes the document: no status change, and the record is
                    # finalised below like any other. Only a genuine interruption (a
                    # BaseException: KeyboardInterrupt, process death) leaves it provisional.
                    # Adding descriptions after this needs --reprocess.
                    from socr.core.audit_log import AuditEvent as _DescFailEvent

                    logger.warning("figure descriptions failed (%s); text kept unchanged", exc)
                    state.events.append(
                        _DescFailEvent(
                            page_num=0,
                            kind="figure_description_failed",
                            engine="",
                            detail=f"{type(exc).__name__}: {exc}",
                            data={"reason": "exception"},
                        )
                    )
                    described_text = final_text
                if described_text != final_text:
                    final_text = described_text
                    final_result.pages[0].text = final_text
                    self._save_markdown(state, final_text, output_dir)
            # GH-189: ``_describe_and_embed_figures`` ASSIGNS ``result.figures``,
            # so the chart-region crops added at construction are gone by here.
            # Re-merge before anything else reads the list.
            self._merge_chart_region_figures(state, final_result)

            # GH-171: and re-flush the sidecars, for the same reason the flush
            # was already moved below the audit-event append (see the MAJOR 6(a)
            # note above): a sidecar is written from a snapshot, and nothing
            # corrects it afterwards. Flushing before this phase left the
            # authoritative `pages/NNN.json` without the figure paths, bboxes
            # and caption engine that the final markdown and the manifest both
            # carry -- three records of one page disagreeing.
            #
            # Non-fatal, like the first flush: a failure here leaves the
            # pre-figure sidecars, which is what shipped before this fix.
            if has_text and page_texts:
                try:
                    for pnum in range(1, state.handle.page_count + 1):
                        self._flush_page_sidecar(
                            state,
                            pnum,
                            output_dir,
                            extra_figures=list(getattr(final_result, "figures", []) or []),
                        )
                except Exception as exc:
                    logger.warning(
                        "GH-171 [%s]: post-figure sidecar re-flush failed (%s)",
                        state.handle.path.name,
                        exc,
                    )

        # GH-226 review round: validate the EXACT post-transform body, not only
        # the pre-figure winner. Captions and other final transforms are model
        # output too; the saved Markdown, authoritative fragments, sidecars and
        # replay blobs must all freeze the same guarded page text and status.
        final_page_outputs: list[PageOutput] | None = None
        final_records: list[FinalizedPageRecord] | None = None
        if has_text:
            from ocr_output_contract import assemble_pages, split_native_pages

            from socr.core.manifest import finalized_page_records

            final_bodies = split_native_pages(final_text)
            if len(final_bodies) == state.handle.page_count:
                final_records = finalized_page_records(state, final_text)
                # #1282: the page loop committed its repairs against the page's loop-time
                # record; this one is authoritative.
                self._reconcile_point_repairs(state, final_records)
                for _final in final_records:
                    _final_ps = state.pages.get(_final.output.page_num)
                    if _final_ps is not None and _final_ps.native_table_model_retry:
                        self._restate_native_table_model_retry(state, _final)
                final_page_outputs = [record.output for record in final_records]
                self._record_table_counts(state, final_records)
                emission_failures = [
                    page
                    for page in final_page_outputs
                    if page.failure_mode is FailureMode.TABLE_EMISSION_INVALID
                ]
                if emission_failures:
                    from socr.core.audit_log import AuditEvent

                    final_text = assemble_pages(
                        [page.text for page in final_page_outputs],
                        page_numbers=list(range(1, state.handle.page_count + 1)),
                    )
                    final_result.pages[0].text = final_text
                    final_result.status = DocumentStatus.AUDIT_FAILED
                    final_result.audit_passed = False
                    state.status = DocumentStatus.AUDIT_FAILED
                    failed_nums = [page.page_num for page in emission_failures]
                    note = INVALID_FINAL_EMISSION_NOTE_PREFIX + ", ".join(
                        str(page_num) for page_num in failed_nums
                    )
                    final_result.error = (
                        f"{final_result.error}; {note}" if final_result.error else note
                    )
                    existing = {
                        (event.page_num, (getattr(event, "data", None) or {}).get("site"))
                        for event in state.events
                        if getattr(event, "kind", "") == "table_structure_failed"
                    }
                    for page in emission_failures:
                        if (page.page_num, "final_body") in existing:
                            continue
                        defect = page.error.rsplit(": ", 1)[-1]
                        state.events.append(
                            AuditEvent(
                                page_num=page.page_num,
                                kind="table_structure_failed",
                                engine=page.engine or "",
                                detail=f"{defect} defect found in exact final page body",
                                data={"defect": defect, "site": "final_body"},
                            )
                        )
                    self._save_markdown(state, final_text, output_dir)
                elif [(page.text or "").strip() for page in final_page_outputs] != final_bodies:
                    # #1177: the saved document is the assembly of THESE records, the
                    # bodies ``_rewrite_all_fragments`` writes below. The seam re-run above
                    # can differ from the body saved earlier when page state changed after
                    # ``pre_records`` -- ``_preserve_chart_regions`` sets the chart-region
                    # flags only then -- so the verdict gains a clause and its mark lands
                    # on the fragment. Without this re-save the document missed that mark
                    # (``document_not_assembly`` = 7,537 pages in 152 documents on run
                    # 23319732). Compared stripped, as ``assemble_pages`` strips, so a
                    # document whose bodies did not move is not rewritten and stays
                    # byte-identical. The metadata is not rewritten: no field of it derives
                    # from the body, and ``output_path`` names this same file.
                    final_text = assemble_pages(
                        [page.text for page in final_page_outputs],
                        page_numbers=list(range(1, state.handle.page_count + 1)),
                    )
                    final_result.pages[0].text = final_text
                    self._save_markdown(state, final_text, output_dir)
                # #1244 C1: the FINAL records are authoritative. A page the figure phase,
                # the final-body guard or ``_preserve_chart_regions`` demoted after
                # ``pre_records`` was read must carry up to the document status, the
                # metadata and the CLI result, not only to its own sidecar.
                _late_incomplete = _pages_not_success(final_records, state.handle.page_count)
            else:
                logger.warning(
                    "GH-226 final-body guard: split yielded %d page(s), expected %d; "
                    "leaving body unchanged for existing mismatch handling",
                    len(final_bodies),
                    state.handle.page_count,
                )
                # #1244 C1: no final record exists to read, so FAIL CLOSED: every page is
                # a page without a final record, hence incomplete. A document that was
                # SUCCESS on the pre-figure records cannot stay completed on a body whose
                # pages cannot be told apart.
                _late_incomplete = _pages_not_success([], state.handle.page_count)
                # The sidecars flushed above are terminal SUCCESS records of pages whose
                # final body could not be confirmed. Demote them to provisional so the
                # per-page resume gate (``_load_terminal_page``) reprocesses them instead
                # of skipping a page this run could not vouch for.
                for pnum in range(1, state.handle.page_count + 1):
                    try:
                        self._flush_page_sidecar(
                            state,
                            pnum,
                            output_dir,
                            terminal=False,
                            extra_figures=list(getattr(final_result, "figures", []) or []),
                        )
                    except Exception as exc:
                        logger.warning(
                            "#1244 C1 [%s]: could not demote page %d sidecar (%s)",
                            state.handle.path.name,
                            pnum,
                            exc,
                        )
            if _late_incomplete and final_result.status == DocumentStatus.SUCCESS:
                _late_note = _pages_not_success_note(_late_incomplete)
                final_result.status = DocumentStatus.AUDIT_FAILED
                final_result.audit_passed = False
                state.status = DocumentStatus.AUDIT_FAILED
                final_result.error = (
                    f"{final_result.error}; {_late_note}" if final_result.error else _late_note
                )

        # PP-4: single authoritative fragment rewrite from the FINAL text (post-
        # strip_phantom_images, post-inline-figures for figure docs, plain post-
        # strip for figure-free docs).  Runs unconditionally so every pages/NNN.md
        # matches the saved .md byte-for-byte regardless of whether the page has
        # figures or phantom image refs.  Supersedes the PP-1 pre-strip flush for
        # ALL pages.
        fragments_ok = True
        if has_text:
            fragments_ok = self._rewrite_all_fragments(
                state, output_dir, final_text, records=final_records
            )

        # The earlier terminal sidecar flush intentionally precedes the figure
        # phase. Rewrite it once more from the exact final outputs so captions,
        # failure markers, statuses and the final-body audit event cannot diverge
        # from fragments/manifest/replay.
        #
        # GH-485: this LAST write must carry the figures too. It is the
        # authoritative one on the happy path, and without `extra_figures` it
        # scanned `state.engine_runs` only -- which the figure phase never
        # writes to -- so it silently undid GH-171's re-flush above and shipped
        # empty `figure_refs` again. Fixing one call site was not enough; every
        # writer of this file needs the same sources or the last one wins.
        if has_text and final_records is not None:
            self._final_records = {rec.output.page_num: rec for rec in final_records}
            _final_figures = list(getattr(final_result, "figures", []) or [])
            try:
                for rec in final_records:
                    self._flush_page_sidecar(
                        state,
                        rec.output.page_num,
                        output_dir,
                        terminal=fragments_ok,
                        extra_figures=_final_figures,
                        record=rec,
                    )
            finally:
                self._final_records = None

        # Reproducibility manifest (opt-in; default-on in agentic mode). Pass the
        # FINAL saved body so the manifest blobs (and thus replay) reproduce the
        # on-disk .md bit-for-bit, not the pre-transform state.
        manifest_ok = True
        if has_text and (self.config.write_manifest or self.config.agentic):
            manifest_ok = (
                self._write_manifest(
                    state,
                    output_dir,
                    saved_body=final_text,
                    records=final_records,
                )
                is not False
            )

        # Durable per-run audit log of notable events (RECITATION escalations,
        # judge rejections, dual-pass patches). Always written; never fatal.
        # When ``has_text`` is True and final-body validation failed
        # (``final_records is None``), pass ``None`` instead of ``pre_records``
        # so trust falls back to chronological audit history and retains
        # distrust fail-closed until a rerun produces validated final records.
        _audit_records = final_records if has_text else pre_records
        audit_ok = self._write_audit_log(state, doc_dir, records=_audit_records) is not False
        # Re-sync metadata's trust note with the exact post-audit trust result
        # (including late final-body emission failures and derived distrust such
        # as ``structure_floor_overrode_ladder``) before ``_write_metadata``.
        _final_trust_note = self._tables_trust_note(state, _audit_records)
        if _final_trust_note != _trust_note:
            from socr.core.tables_trust import TRUST_NOTE_PREFIX

            _parts = [part for part in (final_result.error or "").split("; ") if part]
            _replaced = False
            if _trust_note:
                for _idx, _part in enumerate(_parts):
                    if _part == _trust_note:
                        if _final_trust_note:
                            _parts[_idx] = _final_trust_note
                        else:
                            _parts.pop(_idx)
                        _replaced = True
                        break
            if not _replaced:
                for _idx, _part in enumerate(_parts):
                    if _part.startswith(f"{TRUST_NOTE_PREFIX} on "):
                        if _final_trust_note:
                            _parts[_idx] = _final_trust_note
                        else:
                            _parts.pop(_idx)
                        _replaced = True
                        break
            if not _replaced and _final_trust_note:
                _parts.append(_final_trust_note)
            final_result.error = "; ".join(_parts) or None

        # Publish the authoritative doc + root metadata LAST, after the final body,
        # authoritative fragments, terminal sidecars, manifest, audit log, and
        # tables_trust.json have all been written. Stays provisional when the figure
        # phase crashed (GH-503) or when any required artifact write failed so a rerun
        # repairs it instead of skipping a stale/incomplete directory as completed.
        self._write_metadata(
            state,
            final_result,
            output_dir,
            has_text,
            provisional=(
                figure_phase_failed or not fragments_ok or not manifest_ok or not audit_ok
            ),
        )

        # GH-993: what a reader can actually use, next to the defect lines above.
        if state.table_counts is not None and not self.config.quiet:
            from socr.core.table_counts import TableCounts

            console.print(f"  [blue]{TableCounts(**state.table_counts).summary_line()}[/blue]")

        return final_result

    def _document_handle_for(self, pdf_path: Path) -> DocumentHandle:
        """Build the handle, trusting the DECLARED page count on a damaged document (#881).

        ``DocumentHandle`` counts through ``open_pdf(repair=True)``, which touches
        pages and lets MuPDF run its own xref repair: on a damaged page tree that
        can report fewer pages than the file declares (a measured file went 64 -> 0
        with no exception). For a partially damaged document that would silently
        drop the unloadable pages from ``state.pages``, so they could never be
        recorded as failed. An undamaged document keeps the ordinary path.
        """
        from socr.core.pdf import probe_page_loads

        probe = probe_page_loads(pdf_path)
        if 0 < probe.loadable < probe.declared:
            return DocumentHandle(path=pdf_path, page_count=probe.declared, page_count_known=True)
        return DocumentHandle.from_path(pdf_path)

    _structure_class_floor_note = staticmethod(_notes._structure_class_floor_note)

    def _tables_trust_note(self, state: DocumentState, records: list | None = None) -> str | None:
        """GH-95: document-level table-distrust pointer, or None when clean.

        Derived from ``state.events`` rather than ``build_run_audit`` because
        every distrust kind is appended at the source; the derived-escalation
        half of the audit contributes none of them. Non-fatal: a note that
        cannot be derived must never fail the run.

        ``records``: #659 round 3. When the finalized page records are
        available, ``LABEL_UNVERIFIED_KIND`` resolves off the FINAL winning
        candidate rather than raw event history -- see
        ``build_tables_trust``'s ``label_unverified_pages`` parameter.
        ``None`` (the default, and every pre-#659 caller) keeps the old,
        history-only behaviour.
        """
        try:
            from socr.core.audit_log import build_run_audit
            from socr.core.tables_trust import (
                build_tables_trust,
                row_corroborated_pages_from_records,
                trust_note,
            )

            events = build_run_audit(state).events
            filename = getattr(getattr(state, "handle", None), "filename", "")
            label_pages = (
                frozenset(UnifiedPipeline._label_unverified_pages(records))
                if records is not None
                else None
            )
            ditto_pages = (
                frozenset(UnifiedPipeline._ditto_unresolved_pages(records))
                if records is not None
                else None
            )
            row_corrob_pages = (
                row_corroborated_pages_from_records(records) if records is not None else None
            )
            return trust_note(
                build_tables_trust(
                    filename,
                    events,
                    label_unverified_pages=label_pages,
                    ditto_unresolved_pages=ditto_pages,
                    row_corroborated_pages=row_corrob_pages,
                    native_cell_advisory=not self.config.native_cell_gating,
                )
            )
        except Exception as exc:
            logger.warning("table-trust note derivation failed (non-fatal): %s", exc)
            return None

    def _drop_chart_region_duplicates(self, state: DocumentState, extracted: list) -> list:
        """Remove extracted figures that re-localise an already-preserved chart region.

        Two conditions, both required, and both deliberately strict because the
        cost of a wrong suppression is a deleted asset:

        1. The registered region must be **actually preserved** -- rendered AND
           referenced from the reconciled page body. A region whose mandatory
           crop FAILED to render preserves nothing, so an ordinary extraction
           that succeeded on the same geometry is the only surviving image of
           that chart and must be kept.
        2. The extracted figure's bbox must be **contained** in the registered
           region. A centre-inside test is not equivalence: a larger figure whose
           centre happens to fall in the crop can carry a second panel outside
           it, and dropping it would discard content no crop holds.

        Every suppression is journalled -- a dropped asset must never be
        invisible, even when dropping it is the right answer.
        """
        regions = getattr(state, "_chart_region_assets", None)
        if not regions:
            return extracted
        preserved = getattr(state, "_chart_region_preserved", None) or {}

        from socr.core.audit_log import AuditEvent

        kept: list = []
        for fig in extracted:
            bbox = getattr(fig, "bbox", None)
            page_num = getattr(fig, "page_num", None)
            assets = regions.get(page_num) or []
            live = preserved.get(page_num) or set()
            hit = None
            if bbox is not None and assets:
                fx0, fy0, fx1, fy1 = (float(v) for v in bbox)
                for asset in assets:
                    if not asset.rendered or asset.region_index not in live:
                        continue
                    ax0, ay0, ax1, ay1 = asset.bbox
                    if ax0 <= fx0 and ay0 <= fy0 and fx1 <= ax1 and fy1 <= ay1:
                        hit = asset
                        break
            if hit is None:
                kept.append(fig)
                continue
            state.events.append(
                AuditEvent(
                    page_num=hit.page_num,
                    kind="chart_region_duplicate_suppressed",
                    engine="chart_region",
                    detail=(
                        "figure extraction re-localised a chart region that is already "
                        "preserved by its own crop; the duplicate asset was not emitted"
                    ),
                    data={
                        "region_index": hit.region_index,
                        "path": hit.rel_path,
                        "figure_num": getattr(fig, "figure_num", None),
                    },
                )
            )
        return kept

    def _describe_and_embed_figures(
        self,
        state: DocumentState,
        result: EngineResult,
        output_dir: Path,
        text: str,
    ) -> str:
        """Extract figures, describe them (opt-in), and embed inline per page.

        PP-4 layout: each figure is embedded INSIDE the ``## Page N`` section it
        belongs to (after the page body text), not appended at the document tail.
        This makes each page section self-contained.

        Phase steps:
          1. Extract figures doc-wide (saves PNGs; counter is doc-global +
             monotonic across pages so ``figure_N_pageP.png`` filenames never
             renumber).
          2. Build a vision engine ONCE per document; close it once at the end.
             When ``config.describe_figures`` is False the engine is never
             constructed and no VLM call is made.
          3. Describe each figure (optional) and collect ``FigureInfo`` objects.
          4. Group figures by page.  For each page: build the figure-block
             markdown, splice it into that page's body in the in-memory page
             list, and update the on-disk fragment (``pages/NNN.md``) atomically
             so the fragment layer stays consistent with the final ``.md``.
          5. Reassemble all pages into the updated document body.

        Byte-identity guarantee: a document with no extracted figures returns
        ``text`` unchanged and leaves all fragment files untouched, so the PP-1
        byte-identity invariant is preserved for figure-free documents.

        Ordering: PNGs are saved by the extractor BEFORE the image ref is written
        to the fragment, so ``strip_phantom_images`` (applied to ``text`` before
        this method is called) cannot strip our just-added refs on a subsequent
        pass.
        """
        if not self.config.quiet:
            console.print("  Extracting figures...")

        from ocr_output_contract import (
            assemble_pages,
            doc_dir_for,
            figures_dir_for,
            relative_key,
            split_native_pages,
        )

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        figures_dir = figures_dir_for(doc_dir)
        extractor = FigureExtractor(
            max_total=self.config.figures_max_total,
            max_per_page=self.config.figures_max_per_page,
            save_dir=figures_dir,
        )
        # Scanned pages have no localizable figures — the whole page is one
        # raster, which the extractor would emit as a full-page "figure" and
        # send to the vision model (#42). Skip them when the born-digital
        # phase classified this document; PageState.is_born_digital defaults
        # to False, so the assessment is the only safe source of skips.
        skip_pages: set[int] | None = None
        if self._last_assessment is not None:
            skip_pages = set(self._last_assessment.scanned_pages()) or None
            if skip_pages and not self.config.quiet:
                console.print(
                    f"  [dim]Skipping {len(skip_pages)} scanned page(s) "
                    f"(no localizable figures)[/dim]"
                )
        # #1030: a page that already ships its scanned-figure page image must not get a second
        # one (the extractor would emit the same raster as a full-page "figure").
        # #1156 Part B: the same for the earlier-OCR page image, but only where the page's
        # SHIPPED body carries it. The masked layer now ships as prose, so the extractor's
        # full-page "figure" was embedded beside the page image -- the same raster twice.
        # The ref is rendered before selection, so a page that ships a model reading
        # instead also carries it, and skipping on the ref alone dropped that page's
        # figures (Argon, diff review).
        from socr.core.manifest import page_ships_its_own_page_image
        from socr.core.manifest import recertify_floor_body

        _shipped_bodies = split_native_pages(text)
        _own_image = {
            n
            for n, _p in state.pages.items()
            if page_ships_its_own_page_image(
                _p, _shipped_bodies[n - 1] if 0 < n <= len(_shipped_bodies) else ""
            )
        }
        if _own_image:
            skip_pages = (skip_pages or set()) | _own_image
        # #1187: a page this lane already gave a crop of has had the SAME locator run on it
        # (``FigureExtractor.extract_page``), so ordinary extraction would localise the same
        # region again and emit a second asset for it under a different filename -- the same
        # figure twice. Suppressed here, beside the chart-region suppression below, so only
        # one PNG is ever written.
        _unshipped = {
            n for n, _p in state.pages.items() if getattr(_p, "unshipped_figure_refs", None)
        }
        if _unshipped:
            skip_pages = (skip_pages or set()) | _unshipped
        extraction: ExtractionResult = extractor.extract(state.handle.path, skip_pages=skip_pages)
        # GH-189: a chart region registered for mandatory preservation already
        # has its own crop referenced from the page body, at the position the
        # reconciliation established. Ordinary extraction localising the SAME
        # source region would emit a second asset for it under a different
        # filename -- the same chart twice, in two places. Suppressed here
        # rather than de-duplicated in markdown afterwards, so only one PNG is
        # ever written and only one figure record ever exists.
        extracted = self._drop_chart_region_duplicates(state, extraction.figures)

        # Cap-reached: signal in console and durable audit log so silently
        # dropped later figures are not invisible to the operator.  The event
        # is attached to the page where extraction halted (the first unprocessed
        # page) so per-page audit consumers can localise the cap.
        if extraction.cap_reached:
            cap_msg = (
                f"Figure extraction cap reached ({self.config.figures_max_total} figures); "
                f"later figures may have been dropped."
            )
            if not self.config.quiet:
                console.print(f"  [yellow]{cap_msg}[/yellow]")
            from socr.core.audit_log import AuditEvent

            state.events.append(
                AuditEvent(
                    page_num=extraction.cap_page or 0,
                    kind="figure_cap_reached",
                    engine="",
                    detail=cap_msg,
                    data={"figures_max_total": self.config.figures_max_total},
                )
            )

        if not extracted:
            if not self.config.quiet:
                console.print("  [dim]No figures detected[/dim]")
            result.figures = []
            return text

        if not self.config.quiet:
            console.print(f"  Extracted {len(extracted)} figures to {figures_dir}")

        # VLM caption engine: built ONCE per document, closed ONCE after the
        # per-figure loop.  When ``describe_figures`` is False the engine is
        # never constructed and no VLM call is made (GH-50 parity).
        vision_engine = self._get_vision_engine() if self.config.describe_figures else None
        if not self.config.describe_figures and not self.config.quiet:
            console.print(
                "  [dim]Skipping VLM captions (--describe-figures not set; "
                "writing image refs only)[/dim]"
            )

        figures: list[FigureInfo] = []

        for fig in extracted:
            description = ""
            figure_type = "extracted"
            was_described = False

            if vision_engine is not None and fig.image is not None:
                # Get page context for better descriptions
                context = self._get_page_context(state, fig.page_num)
                info = vision_engine.describe_figure(
                    fig.image,
                    context=context,
                )
                description = info.description
                figure_type = info.figure_type or "extracted"
                was_described = True

            # #1266 round 7: a page that holds a certified floor body gets this figure's
            # block certified with it, so the vision model's caption (no number check on this
            # path) must pass the number-free check first: a caption over a withheld table
            # box would otherwise ship its numbers under the floor credential. The same
            # FigureInfo feeds the body, the sidecar's figure_refs and the metadata, so one
            # blanking covers all three. The image and the header stay.
            if description and getattr(state.pages.get(fig.page_num), "certified_floor_text", ""):
                if (
                    _crop_descriptions.find_number_tokens(description)
                    or _crop_descriptions.clean_description(description) is None
                ):
                    from socr.core.audit_log import AuditEvent as _CapEvent

                    state.events.append(
                        _CapEvent(
                            page_num=fig.page_num,
                            kind="figure_caption_withheld_on_floor",
                            engine="",
                            detail=(
                                f"figure {fig.figure_num}: the caption failed the number-free "
                                "check on a page that holds a certified floor body; the image "
                                "ships without it"
                            ),
                            data={"figure_num": fig.figure_num},
                        )
                    )
                    description = ""

            fig_info = FigureInfo(
                figure_num=fig.figure_num,
                page_num=fig.page_num,
                figure_type=figure_type,
                description=description,
                image_path=fig.saved_path,
                engine=vision_engine.name if vision_engine else "",
                bbox=fig.bbox,
            )
            figures.append(fig_info)

            # GH-47C (Option C — log-only): for described figures, collect
            # native word tokens inside the figure bbox and record them as a
            # recoverable-label set in the audit log.  No caption comparison,
            # no warning, no threshold.  A region with zero recoverable tokens
            # is inapplicable — always recorded as an empty set, never a fail.
            if was_described and fig.bbox is not None:
                self._record_figure_recoverable_labels(state, fig_info)

        if vision_engine is not None:
            vision_engine.close()

        result.figures = figures

        if not self.config.quiet:
            if self.config.describe_figures:
                described = sum(1 for f in figures if f.description)
                console.print(f"  {len(figures)} figures processed ({described} described)")
            else:
                console.print(f"  {len(figures)} figures saved (no VLM captions)")

        # PP-4 inline embedding: splice figure blocks into the per-page body
        # rather than appending them at the document tail.
        #
        # ``text`` is the phantom-stripped assembled document body (## Page N
        # sections).  We split it into per-page body texts, augment each page
        # that has figures, re-assemble with explicit page numbers, and also
        # update the on-disk fragment files so the ``pages/NNN.md`` layer stays
        # consistent.
        #
        # Group figures by 1-indexed page number.
        by_page: dict[int, list[FigureInfo]] = {}
        for fig_info in figures:
            by_page.setdefault(fig_info.page_num, []).append(fig_info)

        if not by_page:
            return text

        # Parse the assembled body into per-page body texts (headers stripped).
        page_bodies = split_native_pages(text)
        n_pages = len(page_bodies)

        updated = False
        for page_num, page_figs in sorted(by_page.items()):
            idx = page_num - 1  # 0-indexed
            if idx < 0 or idx >= n_pages:
                logger.warning(
                    "PP-4: figure(s) claim page %d but document has %d page(s); "
                    "skipping inline embed for these figures",
                    page_num,
                    n_pages,
                )
                continue

            # #1192: this phase must be IDEMPOTENT over its own output, because a page
            # RESTORED from the per-page ledger arrives here with its figure blocks
            # already in its body -- they were written into the fragment by the run that
            # first embedded them, and that fragment is what assemble reads back. The
            # append below was unconditional, so every partial resume (a crash
            # mid-document; the doc-level fast path never reaches this code) added a
            # SECOND copy of each block, and of the description attached to it, to every
            # restored page carrying a figure. Measured at ``process()`` on the ORDINARY
            # terminal-SUCCESS gate, with no #1156 page involved: 1 ref before the resume,
            # 2 after, growing by one per resume.
            #
            # The sibling phase in this same method already had this guard
            # (``insert_descriptions`` "skips refs that are already described"), which is
            # why the duplication showed up in the blocks and not in the descriptions.
            #
            # Keyed on the IMAGE REF, the one part of a block that identifies the asset:
            # the header carries a description that a later run can legitimately change,
            # so comparing whole blocks would fail to recognise a block it had itself
            # written. Filtered per figure rather than per page, so a page that gained a
            # NEW figure still gets that one embedded beside the ones already there.
            already = page_bodies[idx]
            fresh_figs = [
                fig
                for fig in page_figs
                if not (fig.image_path and f"]({self._figure_ref_for(fig, doc_dir)})" in already)
            ]
            if not fresh_figs:
                continue

            page_figure_blocks = self._build_figure_blocks(fresh_figs, doc_dir)
            if not page_figure_blocks:
                continue

            # Append figure blocks to this page's body text.
            before_blocks = page_bodies[idx]
            page_bodies[idx] = page_bodies[idx].rstrip() + "\n\n" + page_figure_blocks
            # #1266 round 7: socr's own writer; a floor page's certificate moves with the body
            # it produced (see ``_preserve_chart_regions``).
            recertify_floor_body(
                state.pages.get(page_num), before_blocks, page_bodies[idx], page_num
            )

            updated = True

        if not updated:
            return text

        # Reassemble using explicit 1-indexed page numbers so assemble_pages
        # emits canonical ## Page N headers matching the original page order.
        page_numbers = list(range(1, n_pages + 1))
        return assemble_pages(page_bodies, page_numbers=page_numbers)

    def _record_figure_recoverable_labels(self, state, fig_info) -> None:
        """GH-47C (Option C — log-only): collect native word tokens inside a figure bbox.

        For each described figure, open the PDF page and filter ``get_text("words")``
        results by the figure's bounding rectangle.  The word token set is recorded in
        the durable audit log as ``figure_recoverable_labels`` — evidence for human
        inspection only.  No comparison is made against the caption, no warning is
        emitted, and no threshold exists.

        A figure region with zero recoverable native words is INAPPLICABLE: rasterized
        or embedded-image figures have no text layer, so an empty set is always correct
        for those figures.  We record the empty set and mark it inapplicable so the
        audit record is self-explanatory.

        This method is a no-op (logs a debug line and returns) on any error, to ensure
        the describe-path cannot be disrupted by a label-recovery failure.
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf

        if fig_info.bbox is None:
            return

        x0, y0, x1, y1 = fig_info.bbox
        try:
            with open_pdf(state.handle.path) as pdf:
                page_index = fig_info.page_num - 1  # page_num is 1-indexed
                if page_index < 0 or page_index >= len(pdf):
                    return
                page = pdf[page_index]
                # Each word tuple: (x0, y0, x1, y1, word, block_no, line_no, word_no)
                words = page.get_text("words")
        except Exception as exc:
            logger.debug(
                "GH-47C: failed to open PDF for label recovery on figure %d page %d: %s",
                fig_info.figure_num,
                fig_info.page_num,
                exc,
            )
            return

        # Filter: include word tokens whose centre falls inside the figure rect.
        # Strict containment (centre-point) is more reliable than intersection for
        # labels that span a border; it avoids picking up text immediately adjacent
        # to the figure (e.g. a caption line placed just below the bbox).
        recovered: list[str] = []
        for w in words:
            wx0, wy0, wx1, wy1, word_text = w[0], w[1], w[2], w[3], w[4]
            cx = (wx0 + wx1) / 2.0
            cy = (wy0 + wy1) / 2.0
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                recovered.append(word_text)

        inapplicable = len(recovered) == 0
        if inapplicable:
            detail_suffix = "0 native words in region (inapplicable — likely rasterized figure)"
        else:
            detail_suffix = f"{len(recovered)} native word token(s) recovered from figure region"
        state.events.append(
            AuditEvent(
                page_num=fig_info.page_num,
                kind="figure_recoverable_labels",
                engine="",
                detail=(f"figure {fig_info.figure_num} page {fig_info.page_num}: {detail_suffix}"),
                data={
                    "figure_num": fig_info.figure_num,
                    "recoverable_labels": recovered,
                    "inapplicable": inapplicable,
                    "bbox": list(fig_info.bbox),
                },
            )
        )

    _get_page_context = staticmethod(_fragments._get_page_context)

    _figure_ref_for = staticmethod(_fragments._figure_ref_for)

    _build_figure_blocks = staticmethod(_fragments._build_figure_blocks)


# W4-03 (T1): moved functions that still call sibling ``UnifiedPipeline.<name>``
# helpers keep an AST-identical body by reading the facade class bound here.
_notes.UnifiedPipeline = UnifiedPipeline
_fragments.UnifiedPipeline = UnifiedPipeline
