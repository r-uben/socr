"""Chart-preservation, grid-reconciliation, and D3-floor rendering mixin.

W4-04 (T2a): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from socr.pipeline._shared import logger

if TYPE_CHECKING:
    from typing import Any

    from socr.core.config import PipelineConfig
    from socr.core.state import DocumentState, PageState


class ChartLaneMixin:
    """Chart-region asset, grid-reconciliation, skeleton-suppression, and D3 render helpers."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _scan_root: Path | None
        _chart_geometry_cache: dict[Any, Any]
        _chart_panel_cache: dict[Any, Any]
        _chart_reading_cache: dict[Any, Any]

        @staticmethod
        def _grid_authored_by_socr(
            lines: list[str], grid: Any, page_num: int, regions: int
        ) -> bool: ...

        def _page_has_tables(self, page_num: int, ps: PageState | None = None) -> bool: ...

        def _render_chart_page_png(
            self, pdf_path: Path, page_num: int, figures_dir: Path
        ) -> str: ...

    def _doc_and_figures_dir(self, pdf_path: Path, output_dir: Path) -> tuple[Path, Path]:
        """Return ``(doc_dir, figures_dir)`` for *pdf_path* under *output_dir*.

        One derivation, shared by the agentic loop's chart-lane renders and by
        the GH-189 assembly-time chart-region pass. Two copies of this would
        drift, and a crop written under a directory the markdown does not name
        is a broken reference, not a preserved chart. Falls back to a sibling
        ``figures/`` when the output contract is unavailable (unit-test /
        partial-pipeline scenario).
        """
        try:
            from ocr_output_contract import doc_dir_for, figures_dir_for, relative_key

            scan_root = self._scan_root or pdf_path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(pdf_path, scan_root))
            return doc_dir, figures_dir_for(doc_dir)
        except Exception as exc:
            logger.debug("could not compute figures_dir via contract: %s", exc)
            return output_dir, output_dir / "figures"

    def _derive_chart_counts(
        self, state: DocumentState, page_num: int, page, bboxes: list, crop_names: dict[int, str]
    ) -> dict[int, str]:
        """#635 Stage 1: read each chart region's counts, and return its block.

        The returned mapping is ``{region index: markdown}`` -- the table the
        region's own vector geometry supports, or the note saying the
        derivation was refused. ``suppress_chart_table_skeletons`` ships it
        where the empty grid stood; a region with no entry keeps Stage 0's
        "counts not extracted" note exactly as before, which is the outcome for
        every chart this reader cannot read (a raster chart, an unlabelled
        axis, a figure with no legend).

        Everything the published numbers rest on -- the crop's digest and DPI,
        the calibration's tick pairs and residual, each cell's own uncertainty
        interval and the reason for every UNRESOLVED -- is recorded on the
        audit event, per panel, so the table can be audited without re-reading
        the PDF. The CLI and the page note report the same counts.

        Cached per page for the run: the candidate seam is crossed once per
        ladder rung, and the reading is a pure function of the page, so
        re-deriving it would burn a pixmap per rung and could not change an
        answer. Never raises; a failure leaves Stage 0 untouched.
        """
        from socr.core.audit_log import AuditEvent
        from socr.figures.chart_reader import (
            CHART_DERIVATION,
            CHART_DERIVATION_REFUSED,
            REJECTED,
            crop_digest,
            panel_block,
            read_chart_page,
            verify_panel,
        )

        cache = getattr(self, "_chart_reading_cache", None)
        if cache is None:
            cache = {}
            self._chart_reading_cache = cache
        key = (str(state.handle.path), page_num)
        if key in cache:
            return cache[key]

        blocks: dict[int, str] = {}
        try:
            from socr.figures.extractor import RENDER_DPI

            digests = {
                idx: crop_digest(page, bboxes[idx - 1], RENDER_DPI)
                for idx in range(1, len(bboxes) + 1)
            }
            reading = read_chart_page(
                page,
                bboxes,
                page_num=page_num,
                source_checksum=getattr(state.handle, "checksum", "") or "",
                crop_names=crop_names,
                crop_digests=digests,
            )
        except Exception as exc:
            logger.warning("#635 Stage 1: chart read failed on p%d: %s", page_num, exc)
            cache[key] = blocks
            return blocks

        # The survey key is the SOURCE document's stem and the horizon is the
        # panel's own printed heading. Neither is interpreted here: they are
        # handed to the caller's hook so the caller can key its own expected
        # totals on what the page actually says. No total is held in this
        # codebase.
        survey_key = state.handle.path.stem
        hook = getattr(self.config, "chart_constraint_hook", None)
        seen = {
            ((ev.data or {}).get("region_index"), ev.kind)
            for ev in state.events
            if ev.page_num == page_num and ev.kind in (CHART_DERIVATION, CHART_DERIVATION_REFUSED)
        }
        for idx in sorted(reading.panels):
            panel = verify_panel(reading.panels[idx], survey_key, hook)
            blocks[idx] = panel_block(panel)
            if (idx, CHART_DERIVATION) in seen:
                continue
            seen.add((idx, CHART_DERIVATION))
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=CHART_DERIVATION,
                    engine="chart_reader",
                    detail=(
                        f"chart region {idx} ({panel.label or 'unlabelled'}): "
                        f"{panel.resolved_cells} cell(s) read as integers, "
                        f"{panel.unresolved_cells} UNRESOLVED, {panel.verification}"
                        + (
                            "; the derivation is withheld from the body"
                            if panel.verification == REJECTED
                            else ""
                        )
                    ),
                    data=panel.to_dict(),
                )
            )
        for idx in sorted(reading.refusals):
            if (idx, CHART_DERIVATION_REFUSED) in seen:
                continue
            seen.add((idx, CHART_DERIVATION_REFUSED))
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=CHART_DERIVATION_REFUSED,
                    engine="chart_reader",
                    detail=f"chart region {idx}: {reading.refusals[idx]}",
                    data={
                        "region_index": idx,
                        "reason": reading.refusals[idx],
                        "crop": crop_names.get(idx, ""),
                    },
                )
            )
        cache[key] = blocks
        return blocks

    def _reconcile_chart_table_grids(self, state: DocumentState, page_num: int, bo) -> int:
        """#734 Stage B: check this candidate's FILLED chart grids against geometry.

        #635 Stage 0 acts only where the model left an EMPTY grid, so a model
        that writes NUMBERS into a chart region's grid bypasses the geometric
        reader entirely and the page ships them unchecked. That is how
        ``| 0.13-0.37 | 17 | 17 |`` reached the corpus beside a panel whose own
        vector geometry derives ``17, 0, 0, ...``.

        Runs BEFORE Stage 0 at every seam, so what is reconciled is what the
        MODEL wrote rather than anything socr later substituted; and socr's own
        published derivation is excluded explicitly as well, because Stage 0
        replaces an empty grid with a REAL table of counts and a later crossing
        would otherwise reconcile geometry against itself and report the
        tautology as a check.

        What ships, and what does not:

        * a CONTRADICTED cell publishes nothing. Not the model's number, not
          geometry's. Both are recorded on the audit event and neither is in
          the body, because nothing here adjudicates between them -- on the
          measured corpus 9 of 10 contradictions cluster on one page, which is
          as consistent with a reader defect as with a model one;
        * every other cell is left exactly as the model wrote it. A cell
          geometry could not resolve keeps its number: refusing it would delete
          a reading on the strength of a refusal to read, and on the SEP corpus
          that is 424 numbers dropped for a documented reader limit (#739);
        * an unknown or refused cell is NEVER reported as checked. The
          unchecked count is stated outright in the page note and the CLI.

        Nothing here touches ``audit_passed`` -- the winner-SELECTION flag
        (#252), whose flipping makes assemble DISCARD the page's text, turning
        a flagged cell into a lost page. A withheld cell is surfaced by the
        page note, the audit events, the sidecar, the CLI and the page STATUS,
        demoted at the flush site beside GH-318's.

        Returns the number of grids compared. Idempotent: a second crossing of
        the same bytes re-derives the same verdicts and records nothing twice.
        """
        from socr.figures.chart_data import bind_filled_grids, find_filled_grids
        from socr.figures.chart_reconcile import (
            CONTRADICTED,
            GRID_CONTRADICTED,
            GRID_RECONCILE_REFUSED,
            GRID_RECONCILED,
            reconcile_grid,
            grid_digest,
            reconciliation_note,
            withheld_cell_identities,
            withhold_contradicted,
        )

        from socr.core.audit_log import AuditEvent

        text = getattr(bo, "text", "") or ""
        # Cheap structural pre-check first, exactly as Stage 0 does: no filled
        # grid means no PDF open. Unlike Stage 0's, this one passes on most
        # pages that carry a table at all, which is why the geometry probe
        # below is cached per page rather than per crossing.
        grids = find_filled_grids(text)
        if not grids:
            return 0
        ps = state.pages.get(page_num)
        if ps is None:
            return 0

        def _identity(kind: str, data: dict) -> tuple:
            # The CELL belongs in the key because GRID_CONTRADICTED is recorded
            # per cell, not per grid. Without it two contradicted cells of one
            # grid collide and every one after the first is discarded -- the
            # body withholds three values, the note says three, and the event
            # list and the page counter both say one. Measured on the corpus:
            # 10 withheld numbers in 5 grids filed 5 events, so the CLI would
            # report 5 CONTRADICTED on a run that removed 10 numbers.
            cell = data.get("cell") or {}
            return (
                kind,
                data.get("table_index"),
                data.get("sha256"),
                data.get("region_index"),
                cell.get("bin_label"),
                cell.get("series_name"),
            )

        seen = {
            _identity(ev.kind, ev.data or {})
            for ev in state.events
            if ev.page_num == page_num
            and ev.kind in (GRID_RECONCILED, GRID_CONTRADICTED, GRID_RECONCILE_REFUSED)
        }

        def _record(kind: str, detail: str, data: dict) -> None:
            key = _identity(kind, data)
            if key in seen:
                return
            seen.add(key)
            state.events.append(
                AuditEvent(
                    page_num=page_num, kind=kind, engine="chart_reconcile", detail=detail, data=data
                )
            )

        geometry = self._chart_page_geometry(state, page_num)
        if geometry is None:
            # The page could not be read at all. Recorded rather than returned
            # silently: this was the last route in the lane that left a filled
            # grid unchecked with NO record anywhere, and Stage 0 records its
            # equivalent (``SKELETON_UNBOUND``) for the same reason. A page
            # whose grids went unchecked must say so however the checking
            # failed -- the operator's question is the same one either way.
            for grid in grids:
                _record(
                    GRID_RECONCILE_REFUSED,
                    "the page's chart geometry could not be read, so this grid's values "
                    "were not compared against anything",
                    {
                        "page_num": page_num,
                        "table_index": grid.table_index,
                        "sha256": grid.sha256,
                        "region_index": None,
                    },
                )
            return 0
        bboxes, interiors, crop_names = geometry
        if not interiors:
            return 0

        bindings, refusals = bind_filled_grids(text, page_num=page_num, interiors=interiors)
        # socr's OWN derivation is a filled grid too. Stage 0 substitutes a real
        # table of counts for a bound empty grid, and reconciling that against
        # the geometry it was read from would corroborate nothing while
        # reporting a check that happened. Identified by the block socr itself
        # stamps above it, never by its contents.
        lines = text.split("\n")
        # Digests of the grids THIS page has already withheld into, from the
        # document's own events, so the skip survives a new candidate object.
        withheld_digests = {
            (ev.data or {}).get("withheld_sha256")
            for ev in state.events
            if ev.page_num == page_num and ev.kind == GRID_RECONCILED
        } - {None, ""}
        bindings = {
            region: grid
            for region, grid in bindings.items()
            if not self._grid_authored_by_socr(lines, grid, page_num, len(bboxes))
            # A grid whose bytes are ones THIS PAGE already withheld into is
            # socr's own output, and re-reconciling it does not merely duplicate
            # a record -- it files a FALSE one. The withheld cell no longer
            # holds a count, so the second pass reaches ``not_a_count`` and
            # reports the grid with ``contradicted: 0``. A consumer reading the
            # latest event for that grid would conclude nothing was ever
            # disputed. Measured on ``sep-20201216-p09``: grid 5 contradicts
            # once, and a second crossing filed a clean reconciliation over it.
            #
            # Recognised by the DIGEST of what socr itself wrote, recorded on
            # the reconciliation event, never by looking for the marker in the
            # text. A substring test is a silent opt-out: a model is entitled to
            # write WITHHELD -- central-bank releases redact values, and a model
            # re-transcribing an earlier socr output carries the marker straight
            # back in -- and such a grid produced no verdict, no refusal and no
            # counter at all, the only unrecorded route in this lane. It is the
            # same rule ``_grid_authored_by_socr`` follows for Stage 1's block:
            # socr's own output is known by what socr stamped, not by contents.
            and grid.sha256 not in withheld_digests
        }
        if not bindings and not refusals:
            return 0

        panels = self._chart_panels_for_page(state, page_num, bboxes, crop_names)

        for refusal in refusals:
            _record(GRID_RECONCILE_REFUSED, refusal.reason, refusal.to_dict())

        results = []
        for region in sorted(bindings):
            panel = panels.get(region)
            grid = bindings[region]
            if panel is None:
                _record(
                    GRID_RECONCILE_REFUSED,
                    f"chart region {region} was not read, so this grid's values were "
                    "compared against nothing",
                    {
                        "table_index": grid.table_index,
                        "sha256": grid.sha256,
                        "region_index": region,
                        "page_num": page_num,
                    },
                )
                continue
            result = reconcile_grid(grid, panel)
            results.append(result)
            replacement = withhold_contradicted(grid, result)
            data = result.to_dict()
            data["sha256"] = grid.sha256
            data["crop"] = crop_names.get(region, "")
            # The bytes socr is about to publish for this grid. Recorded so a
            # later crossing recognises its own output without inspecting it.
            if replacement is not None:
                data["withheld_sha256"] = grid_digest(replacement)
            if result.refusal:
                _record(GRID_RECONCILE_REFUSED, result.refusal, data)
                continue
            _record(
                GRID_RECONCILED,
                (
                    f"grid {grid.table_index} vs chart region {region}: {result.agreed} cell(s) "
                    f"agreed, {result.contradicted} CONTRADICTED, {result.unknown} not checked "
                    f"by geometry; {result.uncovered_count} reading(s) geometry holds were "
                    f"addressed by no cell ({result.uncovered_with_count} of them a count)"
                ),
                data,
            )
            for cell in result.cells:
                if cell.status != CONTRADICTED:
                    continue
                cell_data = dict(data)
                cell_data["cell"] = cell.to_dict()
                _record(
                    GRID_CONTRADICTED,
                    (
                        f"grid {grid.table_index}, region {region}, series "
                        f"\u201c{cell.series_name}\u201d, bin \u201c{cell.bin_label}\u201d: the "
                        f"grid says {cell.model_count}, geometry reads {cell.reader_count}. "
                        "Both are withheld; neither is adjudicated."
                    ),
                    cell_data,
                )
            if replacement is not None:
                lines[grid.start : grid.end + 1] = replacement.split("\n")

        if not results:
            return 0
        bo.text = "\n".join(lines)

        note = reconciliation_note(page_num, results)
        if note and note not in bo.audit_notes:
            bo.audit_notes.append(note)

        # Both counters are recomputed from the document's OWN events rather
        # than incremented, so a page whose candidate boundary is crossed four
        # times reports what its body holds and not how many times it was
        # checked. Same rule Stage 0's counters follow.
        ps.chart_grids_reconciled = len(
            {
                ((ev.data or {}).get("table_index"), (ev.data or {}).get("region_index"))
                for ev in state.events
                if ev.page_num == page_num and ev.kind == GRID_RECONCILED
            }
        )
        # Same recency rule as the CLI, and it must be: a cell a later rung got
        # right is not withheld from the body, so counting it here would demote
        # the page for a number it still carries.
        ps.chart_grid_cells_contradicted = len(
            withheld_cell_identities(
                (ev.page_num, ev.kind, ev.data or {})
                for ev in state.events
                if ev.page_num == page_num
            )
        )
        return len(results)

    def _chart_page_geometry(self, state: DocumentState, page_num: int):
        """``(bboxes, interior rows, crop names)`` for this page's chart regions.

        Cached per (document, page) for the run. The candidate seam is crossed
        once per ladder rung and the geometry is a pure function of the page, so
        re-probing would burn a PDF open per rung and could not change an
        answer. ``None`` when the page could not be read at all -- a probe
        failure must never drop the page.
        """
        cache = getattr(self, "_chart_geometry_cache", None)
        if cache is None:
            cache = {}
            self._chart_geometry_cache = cache
        key = (str(state.handle.path), page_num)
        if key in cache:
            return cache[key]

        from socr.core.pdf import open_pdf
        from socr.figures.chart_data import region_interior_rows
        from socr.figures.chart_regions import chart_region_filename
        from socr.tables.reconstruct import chart_region_bboxes

        value = None
        try:
            with open_pdf(str(state.handle.path)) as _doc:
                _page = _doc[page_num - 1]
                bboxes = chart_region_bboxes(_page)
                if bboxes:
                    value = (
                        bboxes,
                        region_interior_rows(_page, bboxes),
                        {
                            idx: chart_region_filename(page_num, idx)
                            for idx in range(1, len(bboxes) + 1)
                        },
                    )
                else:
                    value = (bboxes, {}, {})
        except Exception as exc:
            logger.warning("#734: chart geometry unreadable on p%d: %s", page_num, exc)
        cache[key] = value
        return value

    def _chart_panels_for_page(self, state: DocumentState, page_num: int, bboxes, crop_names):
        """``{region: PanelReading}`` for this page, cached, emitting NO events.

        Deliberately not ``_derive_chart_counts``: that one records a
        ``chart_counts_derived`` event per panel, and #635's CLI accounting
        reads those events to say what the document PUBLISHED. Reading a panel
        in order to CHECK a model's grid publishes nothing, so borrowing that
        function would inflate #635's own report with derivations this lane
        never ships. Never raises; a failure leaves the grids unchecked rather
        than dropping the page.
        """
        cache = getattr(self, "_chart_panel_cache", None)
        if cache is None:
            cache = {}
            self._chart_panel_cache = cache
        key = (str(state.handle.path), page_num)
        if key in cache:
            return cache[key]

        panels: dict = {}
        try:
            from socr.core.pdf import open_pdf
            from socr.figures.chart_reader import crop_digest, read_chart_page, verify_panel
            from socr.figures.extractor import RENDER_DPI

            hook = getattr(self.config, "chart_constraint_hook", None)
            survey_key = state.handle.path.stem
            with open_pdf(str(state.handle.path)) as _doc:
                _page = _doc[page_num - 1]
                digests = {
                    idx: crop_digest(_page, bboxes[idx - 1], RENDER_DPI)
                    for idx in range(1, len(bboxes) + 1)
                }
                reading = read_chart_page(
                    _page,
                    bboxes,
                    page_num=page_num,
                    source_checksum=getattr(state.handle, "checksum", "") or "",
                    crop_names=crop_names,
                    crop_digests=digests,
                )
            panels = {
                idx: verify_panel(panel, survey_key, hook) for idx, panel in reading.panels.items()
            }
        except Exception as exc:
            logger.warning("#734: chart read failed on p%d: %s", page_num, exc)
        cache[key] = panels
        return panels

    def _suppress_chart_table_skeletons(self, state: DocumentState, page_num: int, bo) -> int:
        """#635 Stage 0: withhold this candidate's EMPTY chart-derived grids.

        A model reading a chart page commonly emits, per panel, a markdown grid
        whose header row is the chart's own axis bins and whose body row is
        empty in every cell. Nothing was read, and a reader is shown a table
        shaped exactly like an extraction that succeeded. The crop of the same
        chart is preserved by #189 either way, so no evidence is at stake --
        what is at stake is the empty grid being taken for the chart's content.

        Two independent SOURCE proofs are required per grid (see
        ``figures.chart_data``): a label drawn inside exactly one chart region
        that matches exactly one line of the candidate, and every data column
        key of the grid drawn IN FULL along that region's axis. Short of both,
        the text is left byte-identical and the refusal is recorded: an empty
        form that is not a chart derivation is the page's content.

        Called at CANDIDATE INGESTION -- ``route_page``'s ``on_candidate``
        boundary, before the page judge assesses the candidate -- and again on
        the two later candidate replacements (the escalation candidate, the
        crop-repaired text), so a verdict is never passed on bytes this pass
        later changes and no later reading can reintroduce a withheld grid.
        Those THREE producers are what crosses that seam, and the claim is not
        wider than that: the trusted-native lane, the page-level chart and
        equation lanes, GH-649 recovery, the manifest fallbacks and GH-713's
        restored outputs reach only the ``_phase_agentic`` backstop crossing,
        which runs after their own judgment rather than before it. The native
        and manifest fallbacks among them can carry tables.

        Idempotent, and its records are deduplicated by the grid AND what it
        was bound to, ``(kind, table_index, sha256, region_index)``.

        Returns the number of grids withheld. Nothing here touches
        ``audit_passed`` (the winner-SELECTION flag, #252) or the page status:
        a withheld empty grid removes no reading, so the surfacing is the page
        note, the document audit events and the CLI count, not a demotion.
        """
        from socr.figures.chart_data import (
            SKELETON_SUPPRESSED,
            SKELETON_UNBOUND,
            find_empty_skeletons,
            region_axis_rows,
            region_interior_rows,
            suppress_chart_table_skeletons,
        )
        from socr.figures.chart_reader import CHART_DERIVATION

        text = getattr(bo, "text", "") or ""
        # Cheap structural pre-check first: no empty grid means no PDF open, so
        # this costs nothing on every page that does not have one.
        if not find_empty_skeletons(text):
            return 0
        ps = state.pages.get(page_num)
        if ps is None:
            return 0

        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.figures.chart_regions import chart_region_filename
        from socr.tables.reconstruct import chart_region_bboxes

        interiors: dict[int, list[str]] = {}
        axis_rows: dict[int, list[list[tuple[float, str]]]] = {}
        crop_names: dict[int, str] = {}
        derivations: dict[int, str] = {}
        try:
            with open_pdf(str(state.handle.path)) as _doc:
                _page = _doc[page_num - 1]
                bboxes = chart_region_bboxes(_page)
                if bboxes:
                    interiors = region_interior_rows(_page, bboxes)
                    axis_rows = region_axis_rows(_page, bboxes)
                    crop_names = {
                        idx: chart_region_filename(page_num, idx)
                        for idx in range(1, len(bboxes) + 1)
                    }
                    derivations = self._derive_chart_counts(
                        state, page_num, _page, bboxes, crop_names
                    )
        except Exception as exc:
            logger.warning("#635: chart geometry unreadable on p%d: %s", page_num, exc)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=SKELETON_UNBOUND,
                    engine="chart_data",
                    detail=(
                        "the page's chart geometry could not be read, so an empty grid on it "
                        "was neither proven to be a chart derivation nor withheld"
                    ),
                    data={"error_type": type(exc).__name__, "error": str(exc)},
                )
            )
            return 0

        new_text, suppressions, refusals = suppress_chart_table_skeletons(
            text,
            page_num=page_num,
            interiors=interiors,
            crop_names=crop_names,
            axis_rows=axis_rows,
            derivations=derivations,
        )

        # The candidate boundary is crossed more than once per page -- every
        # ladder rung, the escalation candidate, the crop-repaired text and the
        # backstop -- so a record already made for the same finding is not made
        # again. Identity is the grid AND what it was bound to: (kind, table,
        # sha256, region). The region belongs in it because two candidates can
        # put a byte-identical empty grid under DIFFERENT panels; those are two
        # different derivations, and keeping only the first would leave the
        # published note citing region 2 with provenance that says region 1.
        # Refusals carry no binding, so their region is None and they dedup by
        # grid alone, as before.
        def _identity(kind: str, data: dict) -> tuple:
            return (
                kind,
                data.get("table_index"),
                data.get("sha256"),
                data.get("region_index"),
            )

        seen = {
            _identity(ev.kind, ev.data or {})
            for ev in state.events
            if ev.page_num == page_num and ev.kind in (SKELETON_SUPPRESSED, SKELETON_UNBOUND)
        }

        def _record(kind: str, detail: str, data: dict) -> bool:
            key = _identity(kind, data)
            if key in seen:
                return False
            seen.add(key)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=kind,
                    engine="chart_data",
                    detail=detail,
                    data=data,
                )
            )
            return True

        # A refusal on a page with no chart region at all is not a decision
        # worth a record -- an empty form on an ordinary page is simply the
        # page. Record the refusals made where a chart WAS present.
        if interiors:
            for refusal in refusals:
                _record(SKELETON_UNBOUND, refusal.reason, refusal.to_dict())

        if not suppressions:
            return 0

        bo.text = new_text
        for s in suppressions:
            _record(
                SKELETON_SUPPRESSED,
                (
                    f"table {s.table_index} was an empty derivation of chart region "
                    f"{s.region_index}; withheld, crop {s.crop_filename} kept"
                ),
                s.to_dict(),
            )
        # The page's count is how many DISTINCT GRIDS were withheld on it, not
        # how many suppression records it holds. Those differ on purpose now
        # that a re-bound grid keeps its own record: candidate history is the
        # event list, and the count is the grid identity behind it, so a second
        # candidate that re-derived the same grid under another panel does not
        # make the page look as though it lost two tables.
        ps.chart_table_skeletons_suppressed = len(
            {
                ((ev.data or {}).get("table_index"), (ev.data or {}).get("sha256"))
                for ev in state.events
                if ev.page_num == page_num and ev.kind == SKELETON_SUPPRESSED
            }
        )
        ps.chart_derivations = len(
            {
                (ev.data or {}).get("region_index")
                for ev in state.events
                if ev.page_num == page_num and ev.kind == CHART_DERIVATION
            }
        )
        derived_here = sorted(r for r in derivations if r in {s.region_index for s in suppressions})
        if derived_here:
            derived_note = (
                f"#635 Stage 1: chart region(s) {', '.join(str(r) for r in derived_here)} on "
                f"p{page_num} published counts READ from the page's own vector geometry in "
                "place of the withheld empty grid. Every published cell is an integer the "
                "measurement supports uniquely, or the literal UNRESOLVED."
            )
            if derived_note not in bo.audit_notes:
                bo.audit_notes.append(derived_note)
        note = (
            f"#635: {len(suppressions)} empty chart-table skeleton(s) withheld on p{page_num} "
            f"(table(s) {', '.join(str(s.table_index) for s in suppressions)}; "
            f"crop(s) {', '.join(s.crop_filename for s in suppressions)} kept). "
            "The chart counts were NOT extracted."
        )
        if note not in bo.audit_notes:
            bo.audit_notes.append(note)
        return len(suppressions)

    def _preserve_chart_regions(
        self, state: DocumentState, page_texts: list[str], output_dir: Path
    ) -> list[str]:
        """GH-189: guarantee every detected chart region survives into the page body.

        A page carrying BOTH chart marks and a table signal is held out of the
        page-level chart lane (GH-150 B1) and keeps its normal route, where the
        chart is represented by an inline placeholder in ``ps.native_text``. That
        placeholder was only ever resolved on the ``not decision.accepted``
        branch, and even then into ``native_text`` -- so when the judge ACCEPTED
        a rung, the accepted candidate shipped, ``native_text`` was not consulted,
        and the chart left the document with no trace at page status, document
        status, metadata or CLI. That is the cardinal no-silent-loss violation.

        Enforced HERE, at assembly, rather than at the routing site, for three
        reasons: it is the one place every selection path converges (accepted
        rung, later table reread/escalation, manifest-selected native fallback);
        the inventory is recomputed from the PDF so a RESUMED page is covered
        exactly like a freshly routed one; and it produces the shared body that
        the unchanged authoritative fragment writer later serializes, so
        fragments, saved markdown and metadata cannot disagree. Deliberately NOT
        inside ``_rewrite_all_fragments``, which receives an already-saved body
        and must stay a writer.

        The inventory is the DETECTED regions, never the references a candidate
        happened to emit: "rendered nothing" must not satisfy the invariant
        vacuously. An accepted attempt's ``audit_passed`` is never touched --
        that boolean selects the winner (manifest.py), and flipping it to flag a
        missing chart would discard the correct table (the #252 defect).

        Returns ``page_texts`` unchanged when no page has a chart region, which
        is what keeps chart-free documents byte-identical.
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.manifest import is_page_failed_marker, recertify_floor_body
        from socr.core.pdf import open_pdf
        from socr.figures.chart_regions import (
            NOT_REPRESENTABLE,
            RENDER_FAILED,
            UNRESOLVED_PLACEMENT,
            chart_region_anchors,
            reconcile_chart_region_refs,
            table_bindings,
        )
        from socr.tables.reconstruct import chart_region_bboxes

        candidates = [
            pn
            for pn in sorted(state.pages)
            if 1 <= pn <= len(page_texts) and self._page_has_tables(pn, state.pages[pn])
        ]
        if not candidates:
            return page_texts

        # This pass reconciles the SOURCE against the winner, so with no readable
        # source it cannot run. Recorded at document level either way -- and, for
        # every page EXTRACTION already showed to carry chart content, carried
        # into page reporting as a skipped check. An unreadable source does not
        # prove a chart was lost, but it does prevent verifying one that is known
        # to be there, and "could not verify" must not read as "verified".
        #
        # The evidence has to be independent of the PDF, since the PDF is what is
        # missing: the arbitration event the agentic loop emits for every mixed
        # chart+table page, or the chart-region placeholder the chart-aware
        # rowizer wrote into the page's native text at extraction. A page with a
        # table signal and NO such evidence is not flagged -- claiming an
        # unchecked chart on a page nothing ever called a chart page would report
        # a doubt the run has no grounds for.
        if not state.handle.path.exists():
            logger.warning(
                "GH-189: source PDF is not readable at assembly (%s); chart-region "
                "preservation did not run",
                state.handle.path,
            )
            from socr.core.audit_log import AuditEvent as _SourceEvent

            arbitrated = {
                getattr(e, "page_num", 0)
                for e in state.events
                if getattr(e, "kind", "") == "chart_table_arbitration"
            }
            known_chart_pages = [
                pn
                for pn in candidates
                if pn in arbitrated or f"chart_region_p{pn}_" in (state.pages[pn].native_text or "")
            ]
            for pn in known_chart_pages:
                state.pages[pn].chart_region_inventory_failed = True
            state.events.append(
                _SourceEvent(
                    page_num=0,
                    kind="chart_region_source_unreadable",
                    engine="chart_region",
                    detail=(
                        "the source document could not be opened at assembly, so chart "
                        "region preservation did not run for any page"
                    ),
                    data={
                        "path": str(state.handle.path),
                        "known_chart_pages": known_chart_pages,
                    },
                )
            )
            return page_texts

        _doc_dir, figures_dir = self._doc_and_figures_dir(state.handle.path, output_dir)
        texts = list(page_texts)
        changed = False
        inventory: dict[int, list] = {}
        preserved: dict[int, set[int]] = {}

        for pn in candidates:
            ps = state.pages[pn]
            body = texts[pn - 1]
            # A fail-closed floor page ships a whole-PAGE image in place of its
            # body; that image already contains the chart, so inserting a crop
            # would duplicate it and corrupt the marker.
            if not body or is_page_failed_marker(body):
                continue
            # #1155: the chart floor already accounts for every region of this
            # page, and it withheld the in-chart words this pass anchors on, so
            # it would report an unresolved placement for regions that are in
            # fact represented. Skipping is not silence: each region carries its
            # own canonical mark from the floor.
            if getattr(ps, "chart_floor_body", False):
                continue
            # #1187 round 4 (Argon P1-D): this lane already cropped this page's figure and
            # marked it. This pass's candidate set is every page WITH TABLES, which is exactly
            # the chart+table class the lane serves, so without this it crops the same graphic
            # a second time under ``chart_region_pN_M.png`` and adds a contradicting
            # ``chart_region`` mark -- the same shape as the #1155 skip above.
            if getattr(ps, "unshipped_figure_refs", None):
                continue
            try:
                with open_pdf(str(state.handle.path)) as _doc:
                    _page = _doc[pn - 1]
                    bboxes = chart_region_bboxes(_page)
                    if not bboxes:
                        continue
                    anchors = chart_region_anchors(_page, bboxes)
            except Exception as exc:
                logger.warning("GH-189: chart region inventory failed for p%d: %s", pn, exc)
                state.events.append(
                    AuditEvent(
                        page_num=pn,
                        kind="chart_region_inventory_failed",
                        engine="chart_region",
                        detail=(
                            "chart region inventory could not be built; the page's chart "
                            "preservation was never checked -- no crop was retained and none "
                            "is claimed"
                        ),
                        data={"error_type": type(exc).__name__, "error": str(exc)},
                    )
                )
                ps.chart_region_inventory_failed = True
                continue

            bindings = table_bindings(bboxes, list(getattr(ps, "detected_table_bboxes", []) or []))
            assets = self._render_chart_region_crops(state.handle.path, pn, bboxes, figures_dir)
            new_body, outcomes = reconcile_chart_region_refs(body, assets, anchors, bindings)
            inventory[pn] = assets
            preserved[pn] = {oc.region_index for oc in outcomes if oc.preserved}

            lost = (RENDER_FAILED, NOT_REPRESENTABLE)
            for oc in outcomes:
                # NOT_REPRESENTABLE joins the LOST bucket, not the unresolved
                # one: the crop exists on disk, but no position in the accepted
                # body renders a link to it, so a reader of the document cannot
                # reach the chart. That is the loss, whatever the filesystem says.
                if oc.disposition in lost:
                    ps.chart_region_render_failed = True
                elif oc.disposition == UNRESOLVED_PLACEMENT:
                    ps.chart_region_placement_unresolved = True
                state.events.append(
                    AuditEvent(
                        page_num=pn,
                        kind=(
                            "chart_region_not_preserved"
                            if oc.disposition in lost
                            else "chart_region_preserved"
                        ),
                        engine="chart_region",
                        detail=oc.detail or oc.disposition,
                        data={
                            "region_index": oc.region_index,
                            "disposition": oc.disposition,
                            "path": oc.rel_path,
                            "region_count": len(bboxes),
                        },
                    )
                )

            if new_body != body:
                # #1266 round 6: this writer is socr's own; a floor page's certificate moves
                # with the body it produced (nothing else may certify a changed body).
                recertify_floor_body(ps, body, new_body, pn)
                texts[pn - 1] = new_body
                changed = True

        state._chart_region_assets = inventory
        state._chart_region_preserved = preserved
        return texts if changed else page_texts

    def _chart_region_figures(self, state: DocumentState) -> list:
        """``FigureInfo`` records for every successfully rendered chart-region crop.

        GH-189 piece 7: the crops must reach ``figure_refs`` even with ordinary
        figure extraction switched off. ``final_result.figures`` is the carrier
        the LAST sidecar flush reads (``extra_figures``), so a one-off write here
        would simply be overwritten by it.
        """
        from socr.core.result import FigureInfo

        figures: list = []
        for pn, assets in sorted(getattr(state, "_chart_region_assets", {}).items()):
            for asset in assets:
                if not asset.rendered:
                    continue
                figures.append(
                    FigureInfo(
                        figure_num=asset.region_index,
                        page_num=pn,
                        figure_type="chart",
                        description=f"chart region {asset.region_index}",
                        image_path=asset.rel_path,
                        engine="chart_region",
                        bbox=asset.bbox,
                    )
                )
        return figures

    def _merge_chart_region_figures(self, state: DocumentState, result) -> None:
        """Add the GH-189 chart-region crops to *result*'s figure list, once.

        Called twice: once when the result is built, and again after the figure
        phase, which ASSIGNS ``result.figures`` wholesale and would otherwise
        drop them. Deduplicated on ``(page_num, image_path)`` so the second call
        is a no-op and no page ever carries the same crop twice.
        """
        existing = {
            (getattr(f, "page_num", None), getattr(f, "image_path", None))
            for f in (getattr(result, "figures", None) or [])
        }
        for fig in self._chart_region_figures(state):
            key = (fig.page_num, fig.image_path)
            if key in existing:
                continue
            existing.add(key)
            result.figures.append(fig)

    def _render_chart_region_crops(
        self,
        pdf_path: Path,
        page_num: int,
        bboxes: list,
        figures_dir: Path,
        *,
        indices: list[int] | None = None,
    ) -> list:
        """Delegates to ``figures.chart_regions.render_chart_region_crops`` (#1155).

        The body moved to the figures layer unchanged so the structure-class floor in
        ``core.manifest`` can render the same crops; core may not import the pipeline
        layer. Kept as a method because several call sites and tests reach it here.
        """
        from socr.figures.chart_regions import render_chart_region_crops

        return render_chart_region_crops(pdf_path, page_num, bboxes, figures_dir, indices=indices)

    def _render_chart_region_pngs(
        self,
        pdf_path: Path,
        page_num: int,
        native_text: str,
        figures_dir: Path,
    ) -> str:
        """TR-2: render chart region bbox crops and update placeholder paths.

        ``rowize_from_words_chart_aware`` embeds chart region placeholders of
        the form ``![chart region N](chart_region_pP_N.png)`` in
        ``ps.native_text``.  Those bare filenames have no path prefix, so
        ``strip_phantom_images`` (called with ``output_dir=doc_dir``) strips
        them because the files do not exist on disk.

        This method:
        1. Detects any ``chart_region_p{page_num}_{i}.png`` placeholders in
           ``native_text``.
        2. Opens the PDF page, calls ``chart_region_bboxes`` to get the
           cluster bboxes (same as the rowizer used when generating the
           placeholders).
        3. Renders each bbox as a cropped PNG and saves to ``figures_dir``.
        4. Returns updated ``native_text`` with
           ``{figures_dir.name}/{filename}`` paths so the files are resolvable
           against ``doc_dir`` and survive ``strip_phantom_images``.

        On any error, returns ``native_text`` unchanged (fail-open: the
        placeholder stays, strip_phantom_images will remove it, and the page
        is treated as chart-asset-failed by the provenance audit).

        Never raises.
        """
        import re

        pattern = re.compile(rf"\(chart_region_p{page_num}_(\d+)\.png\)")
        if not pattern.search(native_text):
            return native_text

        try:
            from socr.core.pdf import open_pdf
            from socr.tables.reconstruct import chart_region_bboxes

            with open_pdf(str(pdf_path)) as _doc:
                bboxes = chart_region_bboxes(_doc[page_num - 1])

            indices = sorted({int(m.group(1)) for m in pattern.finditer(native_text)})
            rendered: dict[int, str] = {
                a.region_index: a.rel_path
                for a in self._render_chart_region_crops(
                    pdf_path, page_num, bboxes, figures_dir, indices=indices
                )
                if a.rendered
            }
            if not rendered:
                # No PNGs saved — return original text so strip_phantom_images
                # removes the placeholder and the audit records the failure.
                return native_text

            # Update placeholder paths to ``figures/{filename}`` so the files
            # resolve correctly against ``doc_dir`` in strip_phantom_images.
            def _replace_path(m: re.Match[str]) -> str:
                region_idx = int(m.group(1))
                if region_idx in rendered:
                    return f"({rendered[region_idx]})"
                return m.group(0)  # keep original if PNG was not saved

            return pattern.sub(_replace_path, native_text)

        except Exception as exc:
            logger.warning(
                "TR-2 _render_chart_region_pngs failed for p%d: %s",
                page_num,
                exc,
            )
            return native_text

    def _render_d3_floor_png(
        self,
        pdf_path: Path,
        page_num: int,
        figures_dir: Path,
        *,
        stem: str = "failed_table",
        label: str = "Failed table page",
    ) -> str:
        """TR-3: render a PNG for a D3 fail-closed floor page and return an image ref.

        For a born-digital table page that failed both OCR and per-region geometry
        verification (D3 floor), the human must still be able to SEE the table.
        This method renders a full-page PNG of the failed page into ``figures_dir``
        and returns a markdown image reference string
        (``![Failed table page N](figures/failed_table_p{N}.png)``).

        A full-page render is used rather than a region crop because the page
        has no verified region bboxes at this point — the per-region verifier
        flagged a hard-fail, which means the detected bboxes cannot be trusted
        to bound the actual table content correctly.  The full page is always
        safe: it preserves everything visible.

        Returns "" on any render failure so the caller can safely append it to
        the failure marker (an empty string produces marker-only output, still
        fail-closed and never a plausible-but-wrong table).
        """
        try:
            fname = f"{stem}_p{page_num}.png"
            saved = self._render_chart_page_png(pdf_path, page_num, figures_dir)
            # _render_chart_page_png saves chart_page_{page_num}.png; rename to
            # our floor-specific name so the file is clearly identifiable in
            # figures/. ``stem``/``label`` distinguish the TR-3 table floor from
            # #263's rotated-shred floor: the two mean different things and must
            # not overwrite each other's PNG on a page that reaches both.
            saved_path = Path(saved)
            d3_path = saved_path.parent / fname
            saved_path.rename(d3_path)
            figures_dir_name = figures_dir.name
            ref = f"![{label} {page_num}]({figures_dir_name}/{fname})"
            logger.debug("TR-3 D3 floor: saved full-page PNG %s", d3_path)
            return ref
        except Exception as exc:
            logger.warning(
                "TR-3 D3 floor PNG render failed for p%d (%s); marker only",
                page_num,
                exc,
            )
            return ""
