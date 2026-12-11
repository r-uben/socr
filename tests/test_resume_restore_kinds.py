"""Pin the exact set of audit-event kinds a resumed page replays.

``resume_restore_kinds`` is assembled from the table-ladder terminals, the equation lane
and ``_RESUME_REPLAYED``. The expected set below is hard-coded from ``main`` at 3cf5f87
(before the notes moved into ``_RESUME_REPLAYED``), so dropping or adding a kind in a
refactor fails here instead of silently changing what a resumed run reports.

Every later addition carries its reason at the line, so the list stays a ledger of decisions
rather than a snapshot that is updated whenever it goes red.
"""

from socr.pipeline.orchestrator import UnifiedPipeline

EXPECTED_RESUME_KINDS = frozenset(
    {
        # #1205 round 2 (Argon P1-2 of the round-2 review): emitted at the crop
        # reread, which a resumed page skips, and in both TABLE_DISTRUST_KINDS and
        # CREDENTIAL_BLOCKING_EVENT_KINDS -- so without replay the page comes back
        # absent from tables_trust.json with its credential restored. #1210 made that
        # reachable by admitting accepted prior-OCR pages to the ledger.
        "table_crop_repair_unverifiable",
        # #1187: emitted by the page loop's unshipped-figure step, which a terminal
        # resumed page skips. The page's own picture or mark is restored from the sidecar
        # fields, so losing the event would lose only the REPORT -- the document note and
        # the CLI line read these, which is the #252 shape this allowlist exists for.
        "unshipped_figure_rendered",
        "unshipped_figure_render_failed",
        "unshipped_figure_unlocated",
        "unshipped_figure_not_found",
        # #1225: the uncaptioned chart-skeleton mark. Emitted at the same step, so it is
        # lost on resume for the same reason as the four above, and replayed for it.
        "unshipped_figure_chart_skeleton",
        # #1385: the uncaptioned-chart whole-page picture and its failure twin. Emitted at the
        # same step as the four #1187 kinds, which a terminal resumed page skips. Both are in
        # MARKED_KINDS and feed the document status, the metadata note and the CLI line, and the
        # picture kind is the only record that a picture shipped for the note's "shipped"
        # sentence, so without replay a resumed document would report fewer marked pages than
        # the first run and fresh and resumed would diverge (#252's shape).
        "unshipped_figure_uncaptioned_crop",
        "unshipped_figure_uncaptioned_crop_lost",
        # #1276: the native chart-presence record (shipped crop / render failure / pass) and
        # the model-placeholder mark. Emitted at the same step, which a terminal resumed page
        # skips; the PASS record in particular has NO other carrier (it sets no mark), so
        # without replay a resumed document would report fewer checked pages than the first
        # run, and the marked kinds feed the document note and status.
        "figure_presence_shipped",
        "figure_presence_render_failed",
        "figure_presence_pass",
        "unshipped_figure_placeholder",
        "chart_counts_derived",
        "chart_counts_not_derived",
        "chart_grid_contradicted",
        "chart_grid_not_reconciled",
        "chart_grid_reconciled",
        "chart_table_skeleton_suppressed",
        "chart_table_skeleton_unbound",
        "equation_lane_detection_failed",
        "equation_lane_no_region",
        "equation_region_reading_attached",
        "equation_region_reading_rejected",
        "equation_region_reading_unaligned",
        "equation_region_reading_unsafe_markup",
        "equation_region_reading_unvalidated",
        "equation_region_reading_unverifiable",
        "equation_sidecar_refused",
        "equation_sidecar_skipped_no_page_output",
        # #1063 added this kind: a detected crop the clean-equation reader was refused on.
        "equation_sidecar_skipped_model_refused",
        "judge_wedged_circuit_open",
        # #1306: the damaged-layer guard's two records. Both changed shipped text before the page
        # became terminal; a resumed page restores that text and never runs the guard again.
        "control_bytes_replaced",
        "hidden_footnote_stripped",
        "native_encoding_hygiene_suspect",
        "native_math_font_unrecovered",
        "native_math_unrecovered",
        "native_ship_gate_deferred",
        "native_unrecovered_symbol_glyphs",
        "possible_table_structure_not_reconstructed",
        "rotated_native_table_quarantined",
        "scanned_figure_asset",
        "source_evidence_no_witness_backend",
        "source_evidence_table_label_unverified",
        "table_binding_adjudicated",
        "table_binding_boundary_resolved",
        "table_binding_boundary_unresolved",
        "table_ditto_unresolved",
        "table_blank_lines_dropped",  # blank rows/columns dropped before the gate
        "table_furniture_removed",
        # #1144 added this kind. The reason first given here -- "a credentialed page
        # can now SHIP carrying it" -- was WRONG: that credential path was reverted and
        # table_escalation_refused is still in CREDENTIAL_BLOCKING_EVENT_KINDS. It is
        # replayed for the same reason as its GH-851 sibling below: _escalate_table_page
        # is skipped by a terminal resumed page while tables_trust still reads the kind,
        # so a resumed run that dropped it would report the page as more trusted than
        # the first run did.
        "table_escalation_refused",
        "table_escalation_timeout",
        "table_escalation_withheld",
        "table_ladder_accepted",
        "table_ladder_budget_exhausted",
        "table_ladder_rejected",
        "table_ladder_unverified",
        "table_ladder_withheld",
        "table_spacer_rows_dropped",
        "table_wrapped_label_merged",
        "rejudge_accepted",
        "rejudge_error",
        "rejudge_rejected",
        "rejudge_timeout",
        "visual_values_not_transcribed",
        # #1181: the deterministic EXACT_PASS accept. An ADDITION, declared here rather
        # than left to drift. Emitted by the audit gate inside the page loop, which a
        # terminal resumed page skips, and the page_judge=UNKNOWN clause keys on it -- so a
        # resumed run that dropped it would un-mark a page the first run marked.
        "native_table_verifier_exact_pass",
        # default-on native per-cell binding: emitted by _run_native_cell_binding_check,
        # which a terminal resumed page skips (same #252 / GH-353 replay contract).
        "native_cell_check_ambiguous",
        "native_cell_check_contradicted",
        "native_cell_check_skipped",
        "native_cell_check_verified",
        # historical (pre-W5-02, #1361): kept in replay allowlist for pre-W5-02 resumed outputs.
        "paid_reading_after_table_withhold",
        "table_row_binding_contradicted",
        "table_row_binding_unverifiable",
        # #1282: emitted by _repair_dropped_points, which a terminal resumed page skips; the
        # only record of which cells the model read differently from the shipped text.
        "table_point_repaired",
        "blank_page",
        # #1253 B3: the record of a refused native table handed to the model (attempted,
        # accepted or not, why). Emitted at the end of the page loop, which a terminal
        # resumed page skips; it is the only carrier of the outcome.
        "native_table_model_retry",
        # PR #1160: counted by the run summary, emitted by steps a resumed page skips.
        "provider_empty_response",
        "page_retry",
        # #1145 slice 3: the LEGACY equation seam's two records
        # (``_attach_equation_latex_sidecars``, under --detect-equations
        # --recover-clean-equations). An ADDITION, deliberately, and this pin is doing its
        # job by making it explicit rather than letting the set drift.
        #
        # They were absent, and by ``EQUATION_LANE_EVENT_KINDS``'s own docstring a missing
        # kind "disappears from audit_log.json the moment the page resumes" -- already the
        # #252 shape for that seam and independent of #1145. The accept record is now
        # load-bearing for #1145 too, because the unverified-equation clause keys on it and
        # a clause whose evidence is dropped on resume silently un-demotes the page. The
        # refusal record follows the GH-522 argument already made for the region lane's:
        # refusing a reading is only acceptable because the crop survives for a human to
        # check, and a record dropped on resume holds that guarantee only until the next run.
        #
        # Neither was visible to ``tests/test_gh522_lane_events_survive_resume.py``, whose
        # scanner read only ``kind="equation_..."`` keyword arguments while that seam assigns
        # its kind to a local first. The scanner now sees both shapes, which is what
        # surfaced these.
        "equation_latex_accepted",
        "equation_latex_rejected_kept_crop",
        # #1355: the record of which numeric tokens the witness did not support itself but a
        # second reading corroborated. Emitted by the page judge inside ``route_page``, which a
        # terminal resumed page skips; the sidecar's ``table_witness_corroboration`` field is
        # restored, so losing the event would lose only the audit-log twin. A deliberate
        # addition, like the ones above.
        "source_evidence_table_corroborated",
        # P0 data-integrity: TABLE_DISTRUST_KINDS emitted inside the page loop / judge / crop /
        # escalation steps (skipped on terminal resumed pages), plus RESOLVING_KINDS peer
        # ``table_escalation_accepted`` and recent page-loop/second-reader records.
        "dualpass_flagged",
        "dualpass_crop_timeout",
        "dualpass_crop_failed",
        "native_table_verifier_warn",
        "native_table_verifier_hard_fail",
        "table_value_drift_unadjudicated",
        "value_guard_row_count_warning",
        "source_evidence_table_reject",
        "table_row_repetition_truncated",
        "table_unexplained_lanes",
        "table_not_scorable",
        "table_structure_failed",
        "candidate_truncated",
        "table_escalation_accepted",
        "table_two_reader_verified",
        "native_coverage_two_reader_verified",
        "chart_table_arbitration",
        "paid_reading_lifted_floor",
        "uncovered_text_in_chart_picture",
        "source_evidence_table_extra_resolution",
        "numbers_disagree_with_second_reader",
        # GH-1500: standalone qwen3vl table-lane header-alignment distrust.
        "qwen3vl_table_header_unverified",
    }
)

#: ``TABLE_DISTRUST_KINDS`` members deliberately NOT in ``resume_restore_kinds()`` because
#: they are re-derived unconditionally on every run (analyze or assemble), even for resumed
#: terminal pages. Every other distrust kind MUST survive resume replay.
_RECOMPUTED_TABLE_DISTRUST_KINDS: dict[str, str] = {
    "table_region_geometry_hard_fail": "re-emitted unconditionally in _phase_analyze",
    "d3_floor_model_table_kept": "re-emitted unconditionally in _phase_assemble",
    "table_region_unverifiable": "re-emitted unconditionally in _phase_assemble",
    "structure_class_model_table_kept": "re-emitted unconditionally in _phase_assemble",
    "structure_class_ladder_exhausted_floor": "re-emitted unconditionally in _phase_assemble",
    "structure_class_row_corroborated": "re-emitted unconditionally in finalized_page_records",
    "structure_floor_overrode_ladder": "re-derived unconditionally in build_run_audit",
}


def test_resume_restore_kinds_is_exactly_the_pre_refactor_union() -> None:
    assert UnifiedPipeline.resume_restore_kinds() == EXPECTED_RESUME_KINDS


def test_every_table_distrust_and_resolving_kind_survives_resume_or_is_recomputed() -> None:
    """Completeness guard: a new TABLE_DISTRUST_KINDS or RESOLVING_KINDS member cannot
    silently disappear on resume."""
    from socr.core.tables_trust import RESOLVING_KINDS, TABLE_DISTRUST_KINDS

    replayed = UnifiedPipeline.resume_restore_kinds()
    missing_distrust = sorted(
        TABLE_DISTRUST_KINDS - replayed - set(_RECOMPUTED_TABLE_DISTRUST_KINDS)
    )
    assert not missing_distrust, (
        f"TABLE_DISTRUST_KINDS dropped on resume: {missing_distrust}. "
        "Add to _RESUME_REPLAYED (or document in _RECOMPUTED_TABLE_DISTRUST_KINDS if "
        "unconditionally re-emitted on resume)."
    )
    missing_resolving = sorted(RESOLVING_KINDS - replayed)
    assert not missing_resolving, (
        f"RESOLVING_KINDS dropped on resume: {missing_resolving}. Add to _RESUME_REPLAYED."
    )
    stale_exempt = sorted(set(_RECOMPUTED_TABLE_DISTRUST_KINDS) - TABLE_DISTRUST_KINDS)
    assert not stale_exempt, f"stale recomputed exemptions: {stale_exempt}"


def test_the_hard_coded_set_has_the_expected_size() -> None:
    # 48 after #1100 (blank_page); 49 with #1063's equation_sidecar_skipped_model_refused;
    # 51 with PR #1160's provider_empty_response and page_retry;
    # 52 with #1144's table_escalation_refused;
    # 54 with #1145 slice 3's two legacy-equation-seam kinds (equation_latex_accepted and
    # equation_latex_rejected_kept_crop), which were never replayed and are explained at
    # their lines above;
    # 55 with #1181's native_table_verifier_exact_pass;
    # 59 with default-on native per-cell binding's four terminal kinds;
    # 60 with #1205's table_crop_repair_unverifiable;
    # 65 with #1187's five unshipped-figure kinds;
    # 64 after #1187 round 2 dropped ``unshipped_figure_partially_shipped``: the outcome it
    # named -- a page naming more figures than it shipped crops -- stopped being a distinct
    # behaviour when every page the lane acts on became MARKED (Argon P0-1).
    # 65 with #1225's unshipped_figure_chart_skeleton.
    # 67 with #1267's two row-binding kinds.
    # 68 with table_blank_lines_dropped (blank rows/columns dropped before the table gate).
    # 69 with #1282's table_point_repaired.
    # 71 with #1306's control_bytes_replaced and hidden_footnote_stripped.
    # 75 with #1276's four figure-presence kinds merged onto #1306's two.
    # 76 with #1253 B3's native_table_model_retry.
    # 77 with #1361's paid_reading_after_table_withhold.
    # 78 with #1355's source_evidence_table_corroborated.
    # 80 with #1385's two uncaptioned-chart kinds.
    # 99 with P0 data-integrity replay of skipped page-loop TABLE_DISTRUST_KINDS,
    # table_escalation_accepted, and recent page-loop/second-reader kinds.
    # 100 with table_two_reader_verified (RESOLVING_KINDS member for socr-refinalize-tables).
    # 101 with native_coverage_two_reader_verified (socr-refinalize-ncfail).
    # 102 with GH-1500's qwen3vl_table_header_unverified.
    # (paid_reading_after_table_withhold kept as legacy replay entry after W5-02.)
    assert len(EXPECTED_RESUME_KINDS) == 102


def test_w4_02_the_allowlist_lives_in_resume_policy_and_the_facade_reexports_it() -> None:
    """W4-02: ``_RESUME_REPLAYED`` moved to ``pipeline/resume_policy.py`` as one object."""
    from socr.pipeline import orchestrator, resume_policy

    assert orchestrator._RESUME_REPLAYED is resume_policy._RESUME_REPLAYED
    assert resume_policy._RESUME_REPLAYED.keys() <= EXPECTED_RESUME_KINDS
    assert resume_policy._RESUME_REPLAYED.keys() <= UnifiedPipeline.resume_restore_kinds()
    assert orchestrator._resume_skippable is resume_policy._resume_skippable
