"""Page ledger mixin: sidecar persistence, terminal resume gate, and state restoration.

S1: moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
Globals that tests patch on ``socr.pipeline.orchestrator`` (``_socr_source_digest``,
``published_audit_passed``, ``rejudge_candidate``, ``layer_is_admissible_evidence``,
``minus_as_digit_suspect``, ``table_not_reconstructed_suspect``) are resolved
through ``sys.modules`` at call time so those patches remain live.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from socr.core.manifest import (
    FinalizedPageRecord,
    coerce_page_timings,
    garbled_math_suspect,
    judge_timeout_candidate,
    minus_as_digit_suspect as _default_minus_as_digit_suspect,
    native_prose_layout_suspect,
    native_untrusted_judge_timeout,
    output_encodes_strikethrough,
    table_not_reconstructed_suspect as _default_table_not_reconstructed_suspect,
)
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.pass_trace import trace_to_dicts
from socr.core.providers import resolved_provenance
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.state import (
    DocumentState,
    layer_is_admissible_evidence as _default_layer_is_admissible_evidence,
)
from socr.core.verdict import published_audit_passed as _default_published_audit_passed
from socr.figures import figure_presence as _figure_presence
from socr.judge.table_verdict import (
    TABLE_BINDING_ADJUDICATED_KIND,
    TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
    TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
)
from socr.pipeline._shared import (
    JUDGE_IDENTITY_HEURISTIC,
    UNSHIPPED_FIGURE_RENDER_FAILED_KIND,
    UNSHIPPED_FIGURE_UNCAPTIONED_LOST_KIND,
    _UNSHIPPED_FIGURE_FIELDS,
    _UNSHIPPED_FIGURE_KIND_FIELD,
    _attempts_summary,
    logger,
)
from socr.pipeline.agentic import (
    REJUDGE_ACCEPTED,
    PageDecision,
    ProviderAttempt,
    rejudge_candidate as _default_rejudge_candidate,
)
from socr.pipeline.assemble_buckets import _recorded_table_ladder_verdicts
from socr.pipeline.resume_policy import (
    _resume_prior_ocr_reading_was_accepted,
    _resume_verdict_is_permanently_unverifiable,
    _sidecar_layer_caused_records,
)
from socr.pipeline.run_identity import _page_blob_key, _socr_version
from socr.tables.label_canonical import canonicalize_table_labels
from socr.tables.reconcile import drop_blank_table_lines

if TYPE_CHECKING:
    from socr.core.config import PipelineConfig


def _orchestrator_attr(name: str, fallback: Any) -> Any:
    orch = sys.modules.get("socr.pipeline.orchestrator")
    return getattr(orch, name, fallback) if orch is not None else fallback


def _socr_source_digest() -> str:
    orch = sys.modules.get("socr.pipeline.orchestrator")
    fn = getattr(orch, "_socr_source_digest", None) if orch is not None else None
    if fn is not None:
        return fn()
    from socr.core.page_files import socr_source_digest

    return socr_source_digest()


def published_audit_passed(*args: Any, **kwargs: Any) -> Any:
    return _orchestrator_attr("published_audit_passed", _default_published_audit_passed)(
        *args, **kwargs
    )


def rejudge_candidate(*args: Any, **kwargs: Any) -> Any:
    return _orchestrator_attr("rejudge_candidate", _default_rejudge_candidate)(*args, **kwargs)


def layer_is_admissible_evidence(*args: Any, **kwargs: Any) -> Any:
    return _orchestrator_attr(
        "layer_is_admissible_evidence", _default_layer_is_admissible_evidence
    )(*args, **kwargs)


def minus_as_digit_suspect(*args: Any, **kwargs: Any) -> Any:
    return _orchestrator_attr("minus_as_digit_suspect", _default_minus_as_digit_suspect)(
        *args, **kwargs
    )


def table_not_reconstructed_suspect(*args: Any, **kwargs: Any) -> Any:
    return _orchestrator_attr(
        "table_not_reconstructed_suspect", _default_table_not_reconstructed_suspect
    )(*args, **kwargs)


class PageLedgerMixin:
    """Sidecar persistence, terminal resume gate, and state restoration helpers."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _final_records: dict[int, FinalizedPageRecord] | None
        _scan_root: Path | None

        def _apply_binding_adjudication_meta(
            self, state: DocumentState, page_num: int, meta: dict
        ) -> None: ...
        def _equation_lane_provider(self, available_profiles: Any = None) -> tuple[Any, str]: ...
        def _is_equation_region_lane_page(self, page_num: int, ps: Any) -> bool: ...
        @staticmethod
        def _load_page_judge_calls(*args: Any, **kwargs: Any) -> Any: ...
        def _load_rejudge_candidate(self, *args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def _normalize_legacy_unverified_event(*args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def _page_total_cost(ps: Any) -> float | None: ...
        @staticmethod
        def _record_damaged_layer_events(*args: Any, **kwargs: Any) -> None: ...
        def _record_ledger_audit_reject(self, *args: Any, **kwargs: Any) -> None: ...
        def _resume_credential_holds(self, state: DocumentState, winning: dict) -> bool: ...
        def _run_fingerprint(self) -> str: ...
        def _table_judge_rung_available_now(self, rung_kinds: list[str] | None = None) -> bool: ...
        @staticmethod
        def _write_page_judge_calls(*args: Any, **kwargs: Any) -> Any: ...
        @staticmethod
        def native_cell_check_event_kinds() -> frozenset[str]: ...
        @classmethod
        def resume_restore_kinds(cls) -> frozenset[str]: ...
        @staticmethod
        def row_binding_event_kinds() -> frozenset[str]: ...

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
            # #1503: same for corrupt native prose layout flagged by THIS run's analysis.
            if (
                ps_fresh is not None
                and native_prose_layout_suspect(ps_fresh)
                and engine_ships_native_text(winning.get("engine"))
            ):
                logger.debug(
                    "#1503: p%d not resumed; the current analysis flags native prose layout corruption",
                    page_num,
                )
                return None
            # #1513: a cached model reading lacking strikethrough markup on a page with
            # native strikethrough hits (or failed layout scan) must not resume as SUCCESS.
            _fresh_hits = (
                getattr(ps_fresh, "native_strikethrough_hits", 0) if ps_fresh is not None else 0
            )
            _fresh_scan_failed = (
                getattr(ps_fresh, "native_prose_layout_scan_failed", False) is True
                if ps_fresh is not None
                else False
            )
            if (
                ps_fresh is not None
                and ((type(_fresh_hits) is int and _fresh_hits > 0) or _fresh_scan_failed)
                and not engine_ships_native_text(winning.get("engine"))
                and not output_encodes_strikethrough(winning.get("text"))
            ):
                logger.debug(
                    "#1513: p%d not resumed; native strikethrough risk present and cached reading lacks strikethrough markup",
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
