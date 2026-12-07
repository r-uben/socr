"""Native-table detection, eligibility, planning, and cell-repair mixin.

W4-04 (T2a): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from socr.pipeline._shared import logger

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from socr.core.born_digital import DocumentAssessment
    from socr.core.config import PipelineConfig
    from socr.core.state import DocumentState, PageState


class NativeTableLaneMixin:
    """Native-table structure events, eligibility predicates, planning, and cell repair."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _last_assessment: DocumentAssessment | None
        _ladder_budget: Any

        def _agentic_native_page(
            self, state: DocumentState, page_num: int, ps: PageState
        ) -> None: ...

        def _cell_transcribe_budget_allows(self, state: DocumentState | None) -> bool: ...

        def _is_equation_region_lane_page(self, page_num: int, ps: PageState) -> bool: ...

        def _page_ladder_budget_sec(self, rungs: list) -> float: ...

        @staticmethod
        def _read_page_words(
            pdf_path: Path,
            page_num: int,
            *,
            open_pdf: Callable[..., Any],
            line_directions_for_page: Callable[..., Any],
        ) -> tuple[list, object]: ...

        @staticmethod
        def _record_native_ship_gate(state: DocumentState, page_num: int, plan: Any) -> None: ...

        @staticmethod
        def _record_rotated_quarantine(state: DocumentState, page_num: int) -> None: ...

        @staticmethod
        def _refresh_native_table_identities(ps: PageState, markdown: str) -> None: ...

        def _render_adjudication_crop(
            self,
            pdf_path: Path,
            page_num: int,
            bbox: tuple[float, float, float, float],
            *,
            clip_limits: tuple[float, float, float, float] | None = None,
        ) -> Path | None: ...

        def _render_d3_floor_png(
            self,
            pdf_path: Path,
            page_num: int,
            figures_dir: Path,
            *,
            stem: str = ...,
            label: str = ...,
        ) -> str: ...

        def _transcribe_cell_token(self, crop_path: Path) -> str | None: ...

    def _emit_tr3_detection_events(self, state: DocumentState, assessment) -> None:
        """GH-205: surface the TR-3 per-region geometry hard-fail UNCONDITIONALLY.

        ``has_unverifiable_table_region`` is computed on every native table page,
        but until now it only ever reached a surface IN CONJUNCTION with something
        else: the ``--native-only`` demotion loop in :meth:`_phase_analyze`, the
        D3-floor event at assemble (which additionally requires the OCR ladder to
        have failed), and ``_winning_page_output`` (which reads it only next to
        ``native_table_structure_failed``).  On a page where no conjunction holds,
        the verdict reached no page status, no document status, no metadata field
        and no CLI line.  A detected failure that nothing surfaces is the
        no-silent-content-loss red line.

        SURFACING ONLY, deliberately.  Nothing here keys page status, document
        status or routing on the flag, and that restraint is the point rather than
        an omission: the flag's FIRING rate is not its defect rate, that precision
        has never been measured, and TR-3 shares the ``is_numeric_token`` machinery
        whose notation gaps (``.034``, U+2217 significance stars) plausibly inflate
        it.  The issue blocks its step 3 on hand-judging the firing set first;
        GH-151 B1 read a firing rate as a defect rate and cost three review rounds
        and a redesign.  Routing on this unattended could delete good tables.

        The kind is TR-3's own DETECTION kind, distinct from the D3 fail-closed
        ``table_region_unverifiable`` emitted at assemble.  Reusing that kind would
        tell a consumer of ``tables_trust.json`` that the region had been routed to
        the image-asset lane when in fact nothing acted on it, and would make a D3
        page carry one kind twice instead of a detection plus its disposition.
        Both are in ``TABLE_DISTRUST_KINDS`` and both are ranked in
        ``audit_log.rank``, so this reaches ``audit_log.json``,
        ``tables_trust.json``, the document metadata note and the CLI summary.

        Kept as its own method so the scope guard can disable EXACTLY this
        emission and re-run an otherwise byte-identical pipeline: any difference
        in status or routing between the two runs is then attributable to this
        surfacing alone, whatever the ambient environment does.
        """
        from socr.core.audit_log import AuditEvent

        for pa in assessment.pages:
            if not getattr(pa, "has_unverifiable_table_region", False):
                continue
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="table_region_geometry_hard_fail",
                    engine="native",
                    detail=(
                        "per-region geometry verifier hard-failed on this page's native "
                        "table (numeric-token multiset mismatch against the native words). "
                        "Recorded as a detection only: it is deliberately NOT keyed to page "
                        "status, document status or routing pending the hand-judgement of "
                        "the firing set (GH-205 step 2), because the firing rate is not a "
                        "measured defect rate."
                    ),
                    data={"detection_only": True, "native_only": bool(self.config.native_only)},
                )
            )

    def _emit_native_table_structure_events(self, state, assessment) -> None:
        """Record one durable audit event per page with a native table defect.

        Extracted from ``_phase_analyze`` (GH-303) so the defect-name mapping can
        be exercised directly. Pure move: same flags read, same event emitted.
        """
        from socr.core.audit_log import AuditEvent

        # GH-151 TICKET-B1 / GH-200 / GH-211: surface every table-structure
        # defect as a durable audit event -- EXACTLY ONE per affected page.
        #
        # Three independent flags can demote the same page: TR-3's per-region
        # geometry hard-fail, B1's grid-shape defect, and GH-200's header
        # attribution. They are genuinely independent (a header can be
        # destroyed on a perfectly rectangular grid, and TR-3's region check
        # runs separately from B1's grid check), so a page can carry more than
        # one. Emitting one event per flag double-counts that page in the CLI
        # failure totals and in any consumer counting events, so the causes are
        # collected and reported together in ``data["defects"]`` instead.
        #
        # Keyed SOLELY on the flags stamped by born_digital.py -- do NOT re-run
        # structure_check or re-derive any predicate here (the design note is
        # explicit: the flag is authoritative, this loop does not re-inspect
        # the grid).
        defect_detail = {
            "unverifiable_table_region": (
                "native table region failed deterministic geometry verification; "
                "--native-only kept the native text without OCR and marked the page "
                "untrusted"
            ),
            "grid_shape": (
                "native table grid structurally defective (ragged widths and/or a "
                "detached label row)"
            ),
            "table_content_empty": (
                "native table has a valid header and delimiter but no body content "
                "(every body cell is a placeholder)"
            ),
            "table_latex_leak": "native table Markdown contains residual LaTeX table syntax",
            "table_width_mismatch": (
                "native table delimiter width disagrees with its rectangular content"
            ),
            "header_unattributed": (
                "native table header band not attributable to any emitted header cell "
                "(destroyed, not merely misplaced)"
            ),
        }
        for pa in assessment.pages:
            defects: list[str] = []
            if self.config.native_only and getattr(pa, "has_unverifiable_table_region", False):
                defects.append("unverifiable_table_region")
            emission_defect = str(getattr(pa, "native_table_emission_defect", "") or "")
            content_defect = str(getattr(pa, "native_table_content_defect", "") or "")
            if emission_defect:
                defects.append(emission_defect)
            elif content_defect:
                # GH-303. The GH-190 content term feeds the
                # `native_table_structure_defective` aggregate, so an empty native
                # table reached the `elif` below and was reported as `grid_shape` --
                # GH-151's ragged-widths / detached-label defect, whose
                # `defect_detail` text describes something that did not happen.
                # Anyone counting GH-151 against GH-190 mis-attributed the page.
                #
                # Named on its own term, exactly as emission defects already are.
                # Disposition is unchanged: still demoted, never restamped SUCCESS,
                # and `--native-only` is not overridden.
                defects.append(content_defect)
            elif getattr(pa, "native_table_structure_defective", False):
                defects.append("grid_shape")
            if getattr(pa, "native_table_header_unattributed", False):
                defects.append("header_unattributed")
            if not defects:
                continue
            causes = "; ".join(defect_detail[d] for d in defects)
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="table_structure_failed",
                    engine="native",
                    detail=(
                        f"{causes}. The native attempt is demoted to flagged WARNING "
                        "and can no longer pass as a trusted native page (a non-native "
                        "winner, if any, is unaffected)."
                    ),
                    data={"defects": defects},
                )
            )

    def _assessment_for_page(self, page_num: int):
        # GH-655 (E2): ``getattr`` rather than a direct attribute read -- a test
        # double built with ``object.__new__(UnifiedPipeline)`` never runs
        # ``__init__`` (which sets ``_last_assessment = None``), and
        # ``_page_detected_table_count`` now reaches this on every prose page
        # a table-scoring test drives, not just the has_tables branch the
        # older callers happened to short-circuit before.
        last_assessment = getattr(self, "_last_assessment", None)
        if not last_assessment:
            return None
        return next((p for p in last_assessment.pages if p.page_num == page_num), None)

    def _cache_boxless_table_words(self, state: DocumentState, assessment) -> None:
        """#1266: fill ``PageState.boxless_table_words`` for born-digital ``has_tables`` pages
        with no complete detector box. Best-effort per page; a failure leaves that page's
        field empty and touches nothing else."""
        pages = [
            pa.page_num
            for pa in assessment.pages
            if not getattr(pa, "load_error", "")
            and pa.is_born_digital
            and bool(getattr(pa, "has_tables", False))
            # #1266 round 3: box-less = the detector found nothing (count 0, no box); a
            # partial box set takes the whole-page marker and needs no words.
            and type(pa.detected_table_count) is int
            and pa.detected_table_count == 0
            and not (getattr(pa, "detected_table_bboxes", None) or [])
        ]
        if not pages:
            return
        try:
            from socr.core.pdf import open_pdf

            doc = open_pdf(state.handle.path)
        except Exception:
            logger.warning(
                "#1266: could not open %s for box-less table words",
                state.handle.path,
                exc_info=True,
            )
            return
        try:
            for page_num in pages:
                ps = state.pages.get(page_num)
                if ps is None or not (0 <= page_num - 1 < len(doc)):
                    continue
                try:
                    ps.boxless_table_words = doc[page_num - 1].get_text("words")
                except Exception:
                    logger.warning(
                        "#1266: box-less table words unreadable for p%d", page_num, exc_info=True
                    )
        finally:
            doc.close()

    def _page_has_tables(self, page_num: int, ps: PageState | None = None) -> bool:
        """Whether the born-digital detector found table-like structure."""
        if ps is not None and ps.has_tables:
            return True
        pa = self._assessment_for_page(page_num)
        return bool(pa and pa.has_tables)

    def _page_detected_table_count(self, page_num: int, ps: PageState | None = None) -> int:
        """GH-655 (E2): the independent table-region-detector count for this page.

        ``ps.detected_table_count`` is only propagated onto ``PageState`` for
        born-digital pages (``DocumentState.apply_born_digital``), so it falls
        back to the assessment directly for pages where that copy never ran —
        the assessment itself stamps ``detected_table_count`` unconditionally
        for every page (``BornDigitalDetector._assess_page``). Distinct from
        ``_page_has_tables``: ``has_tables`` is the lane-cooccupancy heuristic,
        which the census measured false-firing on prose (every page of a
        transcript flagged 3/3, 400 events across 68 Fed documents) because
        numeric prose can satisfy a row/column co-occupancy test without
        containing a table. The detector count is the narrower, structural
        signal already trusted elsewhere for the same reason (GH-520's D3 floor
        scoping, orchestrator.py ~L1651).
        """
        ps_count = int(getattr(ps, "detected_table_count", 0) or 0) if ps is not None else 0
        if ps_count:
            return ps_count
        pa = self._assessment_for_page(page_num)
        return int(getattr(pa, "detected_table_count", 0) or 0) if pa else 0

    def _page_has_scorable_table_evidence(self, page_num: int, ps: PageState | None = None) -> bool:
        """GH-655 (E2, round 2): whether *any* table-region signal fired for this page.

        ``detected_table_count`` alone under-counts: GH-520 documents a case
        (a borderless table only the lane-cooccupancy pass sees, e.g. a
        Fed minutes "Table 1. Economic projections" page) where the region
        detector returns 0/None yet a real table was reconstructed from the
        native text layer, recorded as ``native_table_region_count`` on the
        ``PageState``/assessment. GH-520 itself treats a bare
        ``detected_table_count == 0`` as insufficient evidence and fails
        closed rather than trusting it as "no table" -- E2 must not read
        that same zero as "no table" either, or a real table page loses its
        only distrust signal. So this ORs the two counts: either one being
        positive is enough to know a table is actually on the page. The 12
        ECB prose false positives that motivated E2 have both counts at 0,
        so they stay suppressed.
        """
        if self._page_detected_table_count(page_num, ps) > 0:
            return True
        ps_native = int(getattr(ps, "native_table_region_count", 0) or 0) if ps is not None else 0
        if ps_native:
            return True
        pa = self._assessment_for_page(page_num)
        return bool(pa and int(getattr(pa, "native_table_region_count", 0) or 0) > 0)

    def _is_native_eligible_without_ocr(self, page_num: int, ps: PageState) -> bool:
        """Whether a page is native-eligible, WITHOUT the table exclusion.

        Same gates as ``_is_trusted_native_without_ocr`` minus the table check —
        shared by that predicate and by ``_is_chart_asset_page`` (GH-150 TICKET-B1),
        which needs eligibility without unconditionally losing to tables.
        """
        if not self.config.native_first or not ps.is_born_digital or not ps.native_text:
            return False

        if self.config.native_only:
            return True

        if ps.needs_ocr_enhancement:
            return False

        return True

    def _is_trusted_native_without_ocr(self, page_num: int, ps: PageState) -> bool:
        """Whether a page may bypass OCR and ship native text directly.

        Born-digital prose takes free native text. This predicate still
        returns false for a detected table, and the non-agentic paths that
        read it keep that behavior. The agentic loop does not treat that
        false as the last word: ``_plan_native_table_first`` ships an
        exact-pass structured grid, or a cell read, before whole-page
        ``route_page``. ``--native-only`` remains the explicit override for
        born-digital pages — including table pages: it short-circuits before
        the table check, exactly as the pre-split predicate did (native_only
        returns True before ever reaching tables).

        GH-147 A2 narrows that override for the rotated+table conjunction: a
        rotated page's native table lane is already refused in
        ``born_digital.py`` (the rowizer would emit a transposed grid), so
        ``--native-only`` must not bypass OCR for it either. Horizontal table
        pages and rotated table-less pages are unaffected and still take the
        unconditional ``native_only`` short-circuit.

        R3 (the model-rung guarantee) originally widened this bypass-exclusion
        to equation pages too, on the theory that "native may never author a
        GRID on a structure-class page" (C1) is meaningless unless a model
        attempt actually runs to author one. BLOCKING 1 on #269 reverted that:
        S1's case (i)/(iii) branch only accepts a GFM table as a "grid was
        authored" signal, so forcing a model rung on an equation page cannot
        select anything a ``$...$``-reading attempt produces -- it only turns
        a free native SUCCESS into an accepted hallucination or a false
        AUDIT_FAILED demotion. Equations stay outside C2 until a non-GFM
        acceptance path exists; this bypass is table-only again, matching
        ``PageState.is_structure_class``.

        ``--native-only``'s own bypass is left on its narrower table-only
        check deliberately (see the "Open" question in the S1 build spec):
        forcing a model rung under an explicit native-only run is a separate,
        unresolved policy call.
        """
        if not self._is_native_eligible_without_ocr(page_num, ps):
            return False
        if self.config.native_only:
            pa = self._assessment_for_page(page_num)
            rotated = bool(pa and pa.text_is_rotated)
            if not (rotated and self._page_has_tables(page_num, ps)):
                return True
        return not self._page_has_tables(page_num, ps)

    def _is_agentic_trusted_native(self, page_num: int, ps: PageState) -> bool:
        """The agentic native-bypass predicate: trusted native MINUS the P4-R lane.

        The shared ``_is_trusted_native_without_ocr`` is deliberately left alone
        (ruling 2 / BLOCKING 1 on #269): it is read by the non-agentic
        single-engine, consensus and repair paths, which have no region
        machinery to fall into and would push an equation page into whole-page
        OCR instead. P4-R's widening therefore lives HERE, in the agentic lane
        set only, and it is a re-route rather than a demotion: the page leaves
        the free bypass for ``_agentic_equation_region_page``, which ships the
        same native prose as its floor.
        """
        if self._is_equation_region_lane_page(page_num, ps):
            return False
        return self._is_trusted_native_without_ocr(page_num, ps)

    def _is_native_table_first_candidate(self, page_num: int, ps: PageState) -> bool:
        """Born-digital table page whose structured grid may be read before a VLM.

        Same eligibility as the free native lane, plus a detected table.
        Rotated tables refused in ``born_digital.py`` are handled by
        ``_is_rotated_native_table_lane_page`` instead. ``--native-only``
        returns eligible before the enhancement check, so that flag is tested
        here on its own.
        """
        if ps.needs_ocr_enhancement:
            return False
        return self._is_native_eligible_without_ocr(page_num, ps) and self._page_has_tables(
            page_num, ps
        )

    def _is_rotated_native_table_lane_page(self, page_num: int, ps: PageState) -> bool:
        """GH-147 table page whose sideways text layer was refused at analyze."""
        if not self.config.native_first or not ps.is_born_digital:
            return False
        if not self._page_has_tables(page_num, ps):
            return False
        pa = self._assessment_for_page(page_num)
        return bool(pa and getattr(pa, "native_table_lane_refused", False))

    def _plan_rotated_native_table(self, state: DocumentState, page_num: int, ps: PageState):
        """The native-grid plan for a GH-147 rotated table page, or None.

        The rotated page is rowized upright. Only a SHIP that survives the prose splice
        becomes work; a quarantined SHIP is recorded and left on ``route_page``.
        """
        from socr.core.pdf import open_pdf
        from socr.tables.native_first import (
            DEFER,
            ROTATED_SHIP_QUARANTINED,
            SHIP,
            NativeTableFirstWork,
            attempt_rotated_native_table,
            compose_upright_shipped_page,
            retained_prose_survives,
            splice_retained_prose_beside_table,
        )

        retained = (ps.native_text_raw or ps.native_text or "").strip()
        attempt = None
        composed = ""
        try:
            with open_pdf(state.handle.path) as doc:
                page = doc[page_num - 1]
                attempt = attempt_rotated_native_table(page)
                if attempt is not None and attempt.plan.action == SHIP:
                    interleaved = compose_upright_shipped_page(page, list(attempt.regions))
                    composed = splice_retained_prose_beside_table(
                        retained, attempt.markdown, interleaved
                    )
        except Exception as exc:
            logger.warning(
                "native table upright: text layer unreadable on p%d (%s)",
                page_num,
                exc,
            )
            return None
        if (
            attempt is not None
            and attempt.plan.action == DEFER
            and attempt.plan.reason == ROTATED_SHIP_QUARANTINED
        ):
            self._record_rotated_quarantine(state, page_num)
        if attempt is not None:
            self._record_native_ship_gate(state, page_num, attempt.plan)
        if attempt is None or attempt.plan.action != SHIP:
            # REFUSE, DEFER, CELLS, or no grid: keep the page on
            # ``route_page``. CELLS is excluded until crops and the
            # post-repair verifier use the upright word frame.
            return None
        if not retained_prose_survives(composed, retained, table_markdown=attempt.markdown):
            return None
        return NativeTableFirstWork(
            attempt.plan,
            markdown=composed,
            structure_defective=attempt.structure_defective,
            header_unattributed=attempt.header_unattributed,
            orphan_word_drops=attempt.orphan_drops,
            # The guard above proved every retained prose line survives in ``composed``,
            # so the second ``retained_prose_survives`` call this replaces could only be True.
            clear_ocr_enhancement=True,
        )

    def _plan_native_table_first(self, state: DocumentState, page_num: int, ps: PageState):
        """The native-grid plan for one OCR page, or None when the lane defers.

        None leaves the page on whole-page ``route_page``. A read failure
        refuses the page instead: an unreadable text layer is not a reason
        to invent a grid, and it is not a reason to hand the page to a model
        that would replace a number this lane never saw.
        """
        from socr.tables.native_first import (
            DEFER,
            REFUSE,
            NativeTableFirstWork,
            NativeTablePlan,
            plan_native_table,
        )

        if self._is_rotated_native_table_lane_page(page_num, ps):
            return self._plan_rotated_native_table(state, page_num, ps)

        if not self._is_native_table_first_candidate(page_num, ps):
            return None
        from socr.core.pdf import open_pdf
        from socr.tables.ship_gate import line_directions_for_page

        try:
            words, line_dirs = self._read_page_words(
                state.handle.path,
                page_num,
                open_pdf=open_pdf,
                line_directions_for_page=line_directions_for_page,
            )
        except Exception as exc:
            logger.warning(
                "native table first: text layer unreadable on p%d (%s)",
                page_num,
                exc,
            )
            return NativeTableFirstWork(NativeTablePlan(REFUSE, reason="text layer unreadable"))
        orphans = [
            str(drop.get("word", ""))
            for drop in (ps.orphan_word_drops or [])
            if isinstance(drop, dict)
        ]
        plan = plan_native_table(
            words,
            ps.native_text or "",
            structure_defective=bool(
                ps.native_table_structure_defective
                or getattr(ps, "native_table_emission_defect", "")
                or getattr(ps, "native_table_content_defect", "")
            ),
            header_unattributed=bool(ps.native_table_header_unattributed),
            unverifiable=bool(ps.native_table_unverifiable),
            orphan_words=orphans,
            line_dirs=line_dirs,
        )
        self._record_native_ship_gate(state, page_num, plan)
        if plan.action == DEFER:
            return None
        return NativeTableFirstWork(plan)

    def _stage_native_table_first_markdown(self, ps: PageState, work) -> None:
        """Apply an upright grid snapshot before native selection runs."""
        from socr.core.state import canonical_native_text

        markdown = getattr(work, "markdown", None)
        if not markdown:
            return
        identities = list(getattr(ps, "native_table_region_identities", []) or [])
        ps.native_text, identities = canonical_native_text(markdown, identities)
        ps.native_table_region_identities = identities
        if work.structure_defective is not None:
            ps.native_table_structure_defective = bool(work.structure_defective)
        if work.header_unattributed is not None:
            ps.native_table_header_unattributed = bool(work.header_unattributed)
        if getattr(work, "clear_ocr_enhancement", True):
            ps.needs_ocr_enhancement = False
        self._refresh_native_table_identities(ps, ps.native_text or "")

    def _apply_native_table_first(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        work,
        figures_dir: Path | None,
        cell_repair: str | None = None,
    ) -> None:
        """Ship an exact-pass grid, repair named cells, or refuse the table.

        ``cell_repair`` is the repaired markdown of a CELLS plan, resolved by the
        caller (``_phase_agentic``) so a DEFER from the re-plan can reach route_page.

        A repair is written into ``ps.native_text`` before the native attempt
        is recorded. Selection ships that snapshot; a mid-string edit on the
        attempt alone would not.
        """
        from socr.core.audit_log import AuditEvent
        from socr.tables.native_first import CELLS, SHIP

        plan = work.plan
        self._stage_native_table_first_markdown(ps, work)

        drops = tuple(getattr(work, "orphan_word_drops", ()) or ())
        if drops:
            words = [
                str(rec.get("word", ""))
                for rec in drops
                if isinstance(rec, dict) and rec.get("word")
            ]
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="orphan_word_dropped",
                    engine="native",
                    detail=(
                        f"{len(drops)} word(s) dropped by the word-geometry table rowizer "
                        f"(further than the snap radius from every column lane): "
                        f"{', '.join(words)}. The rowized grid carries no cell with this "
                        "content; whether that grid ships is recorded by the "
                        "native_table_* events, not by this one."
                    ),
                    data={"dropped_count": len(drops), "words": words},
                )
            )

        if plan.action == SHIP:
            self._agentic_native_page(state, page_num, ps)
            detail = (
                "born-digital table exact-passed the native verifier after "
                "upright rowization; structured grid shipped without a "
                "whole-page read"
                if getattr(work, "markdown", None)
                else (
                    "born-digital table exact-passed the native verifier; "
                    "structured grid shipped without a whole-page read"
                )
            )
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="native_table_exact_pass",
                    engine="native",
                    detail=detail,
                )
            )
            return
        if plan.action == CELLS:
            repaired = cell_repair
            if repaired is not None:
                if ps.native_text_raw is None:
                    ps.native_text_raw = ps.native_text
                ps.native_text = repaired
                self._refresh_native_table_identities(ps, repaired)
                self._agentic_native_page(state, page_num, ps)
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="native_table_cell_repaired",
                        engine="native",
                        detail=(
                            "failing table cells were re-read and confirmed "
                            "against the text layer; the structured grid shipped"
                        ),
                        data={"cells": len(plan.cells)},
                    )
                )
                return
        self._refuse_native_table_first(state, page_num, ps, plan, figures_dir)

    def _repair_native_table_cells(self, state: DocumentState, page_num: int, ps: PageState, plan):
        """``(markdown, replan)``: spliced text-layer spellings a model confirms, or None.

        ``replan`` is the re-plan of the spliced grid when one was made (None when the
        repair failed before that). A non-SHIP re-plan is returned, not discarded: a
        DEFER carries the ship gate's faults and must reach route_page with them recorded.

        The model is evidence, not the spelling that ships. A transcription
        is kept only when it normalizes to the text-layer token and does not
        normalize to the grid token that failed. The repaired markdown must
        then exact-pass on its own; a partial repair does not ship.
        """
        from socr.core.audit_log import AuditEvent
        from socr.judge.ladder_budget import TABLE_LADDER_BUDGET_EXHAUSTED_KIND
        from socr.tables.native_first import (
            CELL_BUDGET_SKIPPED_REASON,
            REFUSE,
            SHIP,
            NativeTablePlan,
            plan_native_table,
            splice_cell_tokens,
            transcription_matches_native,
        )

        replacements: list[tuple[str, int, str, str]] = []
        prior_budget = self._ladder_budget
        created_budget = False
        if self._ladder_budget is None and self.config.table_judge_page_budget_sec != 0:
            from socr.judge.ladder_budget import PageLadderBudget

            limit = self._page_ladder_budget_sec([])
            if limit > 0:
                self._ladder_budget = PageLadderBudget(
                    limit,
                    on_exhausted=lambda msg: state.events.append(
                        AuditEvent(
                            page_num=page_num,
                            kind=TABLE_LADDER_BUDGET_EXHAUSTED_KIND,
                            engine="native",
                            detail=msg,
                            data={"budget_sec": limit, "phase": "native_cell_repair"},
                        )
                    ),
                )
                created_budget = True
        try:
            for cell in plan.cells:
                if not self._cell_transcribe_budget_allows(state):
                    return None, NativeTablePlan(REFUSE, reason=CELL_BUDGET_SKIPPED_REASON)
                if self._ladder_budget is not None and self._ladder_budget.remaining() <= 0:
                    self._ladder_budget.call(
                        "cell_transcribe",
                        self.config.table_judge_rung1_model,
                        lambda: None,
                        lambda _msg: None,
                    )
                    return None, NativeTablePlan(REFUSE, reason=CELL_BUDGET_SKIPPED_REASON)
                prior_skips = self._ladder_budget.skipped if self._ladder_budget is not None else 0
                crop = self._render_adjudication_crop(state.handle.path, page_num, cell.bbox)
                token = None
                if crop is not None:
                    try:
                        token = self._transcribe_cell_token(crop)
                    finally:
                        crop.unlink(missing_ok=True)
                if self._ladder_budget is not None and self._ladder_budget.skipped > prior_skips:
                    return None, NativeTablePlan(REFUSE, reason=CELL_BUDGET_SKIPPED_REASON)
                if not token or not transcription_matches_native(
                    str(token), cell.native_token, cell.grid_token
                ):
                    return None, None
                replacements.append(
                    (cell.row_line, cell.cell_index, cell.grid_token, cell.native_token)
                )
        finally:
            if created_budget:
                self._ladder_budget = prior_budget
        spliced = splice_cell_tokens(ps.native_text or "", replacements)
        if spliced is None:
            return None, None
        from socr.core.pdf import open_pdf
        from socr.tables.ship_gate import line_directions_for_page

        try:
            words, line_dirs = self._read_page_words(
                state.handle.path,
                page_num,
                open_pdf=open_pdf,
                line_directions_for_page=line_directions_for_page,
            )
        except Exception as exc:
            logger.warning(
                "native table first: re-read failed on p%d (%s)",
                page_num,
                exc,
            )
            return None, None
        # Blocking flags stay false: this pass asks only whether the spliced
        # grid exact-passes the words. The flags already decided the first plan.
        again = plan_native_table(words, spliced, line_dirs=line_dirs)
        if again.action != SHIP:
            return None, again
        return spliced, again

    def _refuse_native_table_first(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        plan,
        figures_dir: Path | None,
    ) -> None:
        """Existing D3 floor: the bad grid does not ship.

        ``native_table_structure_failed`` together with unverifiable (or an
        already-set header defect) is the conjunction
        ``_select_page_output_tagged`` already turns into
        ``[page N failed: unverifiable table — see image]``. No non-native
        attempt is added: that would hand the page to the structure-class
        floor, which replaces a native grid the moment a model attempt exists.
        """
        from socr.core.audit_log import AuditEvent

        ps.native_table_structure_failed = True
        if not ps.native_table_header_unattributed:
            ps.native_table_unverifiable = True
            ordinals = list(getattr(ps, "native_table_unverifiable_ordinals", []) or [])
            region_count = int(getattr(ps, "native_table_region_count", 0) or 0)
            if not ordinals and region_count > 0:
                ps.native_table_unverifiable_ordinals = list(range(region_count))
        if figures_dir is not None and not getattr(ps, "d3_floor_png_ref", ""):
            ps.d3_floor_png_ref = self._render_d3_floor_png(
                state.handle.path,
                page_num,
                figures_dir,
            )
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="native_table_cell_unresolved",
                engine="native",
                detail=(
                    "born-digital table was not shipped: "
                    f"{getattr(plan, 'reason', '') or 'unresolved'}"
                ),
                data={"reason": getattr(plan, "reason", "")},
            )
        )
        self._agentic_native_page(state, page_num, ps)
