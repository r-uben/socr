"""Figure-presence, placeholder, and crop-description mixin for ``UnifiedPipeline``.

W4-04 (T2a): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.audit_log import VISUAL_VALUES_NOT_TRANSCRIBED_KIND
from socr.core.result import PageStatus
from socr.figures import crop_descriptions as _crop_descriptions
from socr.figures import figure_crop as _figure_crop
from socr.figures import figure_presence as _figure_presence
from socr.figures import unshipped_figures as _unshipped_figures
from socr.pipeline._console import console
from socr.pipeline._shared import _UNSHIPPED_FIGURE_KIND_FIELD, logger

if TYPE_CHECKING:
    from typing import Any

    from socr.core.config import PipelineConfig
    from socr.core.result import PageOutput
    from socr.core.state import DocumentState, PageState


class FigureLaneMixin:
    """Figure crop, placeholder, presence-gate, and description helpers."""

    if TYPE_CHECKING:
        config: PipelineConfig

        def _source_url_index(self, state: DocumentState) -> frozenset[str]: ...

        def _doc_and_figures_dir(self, pdf_path: Path, output_dir: Path) -> tuple[Path, Path]: ...

        @staticmethod
        def _drop_presence_record(
            state: DocumentState, page_num: int, ps: PageState, recorded: str
        ) -> None: ...

        def _page_has_tables(self, page_num: int, ps: PageState | None = None) -> bool: ...

        def _render_chart_region_crops(
            self,
            pdf_path: Path,
            page_num: int,
            bboxes: list,
            figures_dir: Path,
            *,
            indices: list[int] | None = None,
        ) -> list: ...

        def _render_d3_floor_png(
            self,
            pdf_path: Path,
            page_num: int,
            figures_dir: Path,
            *,
            stem: str = ...,
            label: str = ...,
        ) -> str: ...

    def _figure_crop_body(
        self,
        state: DocumentState,
        page_num: int,
        figures_dir: Path | None,
    ):
        """#1053: the crop route's page body and plan, or ``None`` to keep the whole-page route.

        Cuts each drawn raster figure out on its own and interleaves the crops with the page's
        native text at their y-position (``interleave_table_regions_into_page``, the machinery
        tables use). Returns ``(body, plan)`` on the crop route, ``(None, plan)`` when the plan
        exists but is not accepted (overlapping boxes: whole-page PNG, unread flag kept), or
        ``(None, None)`` when there is no plan. A render failure is ``(None, None)``. Never raises.
        """
        if figures_dir is None:
            return None, None
        ps = state.pages.get(page_num)
        if ps is None or getattr(ps, "native_rotated_text_shredded", False):
            return None, None
        try:
            import fitz

            from socr.core.born_digital import BornDigitalDetector
            from socr.core.pdf import open_pdf
            from socr.figures.chart_regions import chart_region_filename
            from socr.figures.figure_crops import plan_figure_page

            with open_pdf(str(state.handle.path)) as doc:
                page = doc[page_num - 1]
                plan = plan_figure_page(page)
                if plan is None:
                    return None, None
                if not plan.accepted:
                    # Overlap (or any other declined plan): keep the unread check.
                    return None, plan
                rects = [fitz.Rect(box) for box in plan.boxes]
                assets = self._render_chart_region_crops(
                    state.handle.path, page_num, rects, figures_dir
                )
                if len(assets) != len(rects) or not all(a.rendered for a in assets):
                    return None, None
                regions = []
                for index, rect in enumerate(rects, start=1):
                    placeholder = f"![figure {index}]({chart_region_filename(page_num, index)})"
                    regions.append((rect, placeholder))
                # A placeholder represents no word: nothing may be suppressed on its account.
                body = BornDigitalDetector().interleave_table_regions_into_page(
                    page, regions, suppress_represented=False
                )
            for asset in assets:
                body = body.replace(f"({asset.filename})", f"({asset.rel_path})")
            return body, plan
        except Exception as exc:  # noqa: BLE001 - the whole-page route is the fallback
            logger.warning("#1053 figure crops failed for p%d: %s", page_num, exc)
            return None, None

    def _agentic_unshipped_figure_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        page_out,
        figures_dir: Path | None,
    ) -> None:
        """#1187: the page's shipped body names a figure and shows none. Ship it, or mark it.

        Fires on the SHIPPED body, which is what makes it the defect's own predicate: the harm
        is a caption a reader can see with nothing under it, so a figure the shipped text never
        names leaves nothing dangling, whatever the page's layer says.

        Model-free and deterministic. The RULE is not here -- ``unshipped_figures.decide`` holds
        it and the re-finalize tool calls the same function, so the two cannot drift. Crops are
        forced without ``--save-figures``, exactly as the chart lanes force theirs: once a
        model's text has won the page, the crop is the figure's only representation, and on run
        23319732 the figure phase never ran at all because that flag was off.

        Abstains on a page that already shows a picture, under the SAME predicate the figure
        extractor uses (``page_ships_its_own_page_image``) plus the body's own image refs, so no
        page is ever given two pictures of one thing.

        Never edits the page text here: ``manifest._apply_unshipped_figure_guard`` appends the
        block at finalisation, so the flush, the stitch and a resume replay see one body -- the
        #1030 shape. A figure that could not be shown is recorded for ``core.verdict``, which
        marks the page.
        """
        from socr.core.manifest import page_ships_its_own_page_image
        from socr.figures.unshipped_figures import (
            body_shows_a_picture,
            crop_filename,
            decide,
            locate_figure_regions,
            page_was_read_by_a_model,
            whole_page_box,
        )

        body = (getattr(page_out, "text", "") or "") if page_out is not None else ""
        if not body.strip() or body_shows_a_picture(body):
            return
        # The lane's SCOPE, and the whole of the owner's standing blocker: a native body is
        # the PDF's text layer, which this loop sees BEFORE ``_apply_native_paragraphs``
        # reflows it at finalisation. A wrapped cross-reference then reads as a strict
        # caption on a page whose shipped text has it mid-paragraph. Every number this lane
        # has is model-read pages; native ones are out of scope until measured.
        if not page_was_read_by_a_model(getattr(page_out, "engine", "")):
            return
        # Already answered for this page: a resumed page restores all three fields, and the
        # abstaining outcome writes only ``captions`` -- which is why the gate reads all three
        # and not just the two that carry an answer (Argon, diff review).
        # Already answered for this page. The KIND alone, because round 2 sets it on EVERY
        # outcome including the abstention -- so the three-list scan that stood here as well
        # could never fire on its own, and the mutation check found it unkillable (CLAUDE.md:
        # a guard that has never been seen to fail has not been shown to guard anything). The
        # three lists are still persisted and restored; they are just not the gate.
        # #1225 (PR #1239 review): except ``NOT_FOUND``, which shipped and marked nothing, so
        # deciding the page again can only add a statement. It is re-decided, and acted on only
        # if the answer CHANGED -- the same answer twice appends nothing, which is what the
        # abstention's answered-once test pins.
        recorded = getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "")
        if recorded and recorded != _unshipped_figures.NOT_FOUND_KIND:
            return
        if page_ships_its_own_page_image(ps, body):
            return

        per_page = int(self.config.figures_max_per_page)

        def _render(bboxes) -> list[str]:
            if figures_dir is None:
                return []
            from socr.figures.chart_regions import render_chart_region_crops

            return [
                asset.rel_path
                for asset in render_chart_region_crops(
                    state.handle.path, page_num, bboxes, figures_dir, filename=crop_filename
                )
                if asset.rendered and asset.rel_path
            ]

        # With ``--save-figures`` the ordinary figure phase ships the page's pictures.
        lane_owns, lane_crops, lane_uncovered = _unshipped_figures.chart_region_lane(
            state.handle.path,
            page_num,
            table_signal=self._page_has_tables(page_num, ps),
            arbitrated=any(
                getattr(e, "page_num", None) == page_num
                and e.kind == _unshipped_figures.CHART_TABLE_ARBITRATION_KIND
                for e in state.events
            ),
        )
        if self.config.save_figures:
            lane_owns = lane_crops = True

        decision = decide(
            body,
            lambda: locate_figure_regions(state.handle.path, page_num, per_page),
            _render,
            page_box=lambda: whole_page_box(state.handle.path, page_num),
            # The chart-region lane's own candidate set is the pages with a table signal
            # (``_preserve_chart_regions``), and the arbitration event marks its mixed pages.
            # With ``--save-figures`` the ordinary figure phase runs and owns the page's
            # figures (and their descriptions), so there is no gap for this lane to fill.
            chart_region_owns=lane_owns,
            chart_region_crops=lane_crops,
            chart_region_uncovered=lane_uncovered,
        )
        if decision is None or decision.kind == recorded:
            return
        from socr.core.audit_log import AuditEvent

        if recorded:
            # The superseded NOT_FOUND event goes: one page, one answer, as the tool records it.
            state.events[:] = [
                e
                for e in state.events
                if not (getattr(e, "page_num", None) == page_num and e.kind == recorded)
            ]
        for name, value in decision.state_fields.items():
            setattr(ps, name, value)
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=decision.kind,
                engine="",
                detail=decision.detail,
                data=decision.event_data(),
            )
        )

    def _agentic_figure_presence_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        page_out,
        figures_dir: Path | None,
        doc_dir: Path | None = None,
    ) -> None:
        """#1276: the shipped body is final. Does every chart the page draws ship, or say why not?

        Native winners: ``_agentic_native_chart_presence``. Model readings:
        ``_agentic_placeholder_presence``. Decided on the bytes about to ship, after both table
        withholding gates, for the reason ``_agentic_unshipped_figure_page`` gives. Never edits
        the text (``manifest._apply_unshipped_figure_guard`` appends the crops at finalisation)
        and never touches ``audit_passed``: the winner-selection flag (#252).

        The lane is chosen from ``page_out``'s engine: the best reading as the loop holds it
        here, BEFORE ``finalized_page_record`` selects what ships. The selector can still
        replace a refused model reading by the native text (``NATIVE_FALLBACK``) or a floor,
        and then the lane that ran judged text that does not ship. Not decided from the
        finalised record: selection has side effects (the chart floor renders crops) and runs
        after this lane's events and crops must exist. The limit is stated in
        ``docs/log/2026-11-13_1276-figure-presence.md``.
        """
        from socr.core.manifest import is_page_failed_marker, page_ships_its_own_page_image

        body = (getattr(page_out, "text", "") or "") if page_out is not None else ""
        if not body.strip() or is_page_failed_marker(body):
            return
        if getattr(ps, "chart_floor_body", False) or page_ships_its_own_page_image(ps, body):
            return
        engine = str(getattr(page_out, "engine", "") or "").strip().lower()
        if not engine:
            return
        if _unshipped_figures.page_was_read_by_a_model(engine):
            self._agentic_placeholder_presence(
                state,
                page_num,
                ps,
                body,
                doc_dir if doc_dir is not None else (figures_dir.parent if figures_dir else None),
            )
        elif engine != "chart_asset":
            self._agentic_native_chart_presence(state, page_num, ps, body, figures_dir)

    def _agentic_native_chart_presence(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        body: str,
        figures_dir: Path | None,
    ) -> None:
        """A native page with a chart box: ship the crop of each region that has tick evidence.

        The rule is ``figure_presence.decide_presence``; the evidence is tied to the region
        (box AND tick run among the words inside it, table words and table regions excluded).
        Pages with a table signal are GH-189's (``_preserve_chart_regions`` crops every box of
        exactly that candidate set at assembly), so they are not decided here twice. A page the
        PDF cannot be opened for is recorded, not passed: "could not look" is not "nothing
        there".
        """
        import fitz

        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.figures import figure_presence as fp
        from socr.figures.chart_regions import render_chart_region_crops
        from socr.tables.reconstruct import chart_region_clusters

        # A page this lane or #1187 already answered is not decided twice -- except the one
        # TRANSIENT answer, a crop that could not be saved. It is retried on resume (the replay
        # restores the kind, and the manifest reprocesses the page), and the retry replaces the
        # old record instead of being refused by it (cubic, PR #1309).
        recorded = getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "")
        if recorded and recorded != _figure_presence.PRESENCE_RENDER_FAILED_KIND:
            return
        if self._page_has_tables(page_num, ps):
            self._apply_presence_decision(
                state, page_num, ps, fp.left_to_chart_region_pass_decision()
            )
            return
        try:
            with open_pdf(str(state.handle.path)) as _doc:
                _page = _doc[page_num - 1]
                clusters = chart_region_clusters(_page)
                boxes = [box for _core, box in clusters]
                if not boxes:
                    self._apply_presence_decision(state, page_num, ps, fp.no_box_decision())
                    return
                words = list(_page.get_text("words") or [])
                page_rect = _page.rect
                groups = _figure_crop.crop_groups(
                    words, [tuple(core) for core, _box in clusters], page_rect
                )
                crop_boxes = list(boxes)
                for g in groups:
                    crop_boxes[g.index - 1] = fitz.Rect(*g.rect)
                group_of = {i: g.index for g in groups for i in g.indices}
        except Exception as exc:  # noqa: BLE001 -- recorded below, never a silent pass
            logger.warning("#1276: chart presence inventory failed for p%d: %s", page_num, exc)
            ps.chart_region_inventory_failed = True
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="chart_region_inventory_failed",
                    engine="figure_presence",
                    detail=(
                        "chart presence could not be checked: the page could not be read; no "
                        "crop was shipped and none is claimed"
                    ),
                    data={"error_type": type(exc).__name__, "error": str(exc)},
                )
            )
            return

        assessments = fp.assess_regions(
            words,
            boxes,
            _figure_crop.expand_covered(fp.own_region_refs(body, page_num), groups),
            list(getattr(ps, "detected_table_bboxes", []) or []),
            page_shipped=False,
        )

        def _render(indices: list[int]) -> dict[int, str]:
            if figures_dir is None:
                return {}
            wanted = sorted({group_of[i] for i in indices})
            saved = {
                asset.region_index: asset.rel_path
                for asset in render_chart_region_crops(
                    state.handle.path,
                    page_num,
                    crop_boxes,
                    figures_dir,
                    indices=wanted,
                    filename=fp.crop_filename,
                )
                if asset.rendered and asset.rel_path
            }
            return {i: saved[group_of[i]] for i in indices if group_of[i] in saved}

        decision = fp.decide_presence(assessments, _render)
        if decision is None:
            return
        self._apply_presence_decision(state, page_num, ps, decision)

    def _apply_presence_decision(self, state: DocumentState, page_num: int, ps, decision) -> None:
        from socr.core.audit_log import AuditEvent

        recorded = getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "")
        if recorded == _figure_presence.PRESENCE_RENDER_FAILED_KIND:
            self._drop_presence_record(state, page_num, ps, recorded)
        setattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, decision.kind)
        if decision.refs:
            ps.unshipped_figure_refs = list(decision.refs)
        if decision.failed:
            ps.unshipped_figure_unlocated = [f"chart region {i}" for i in decision.failed]
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=decision.kind,
                engine="figure_presence",
                detail=decision.detail,
                data=decision.event_data(),
            )
        )
        # The #1174 statement, through its own event so the clause, the visible line, the
        # document note and the resume replay are the ones the chart lane already has. One
        # event per shipped crop: a multi-region page names every one, not the first.
        for ref in decision.refs:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=VISUAL_VALUES_NOT_TRANSCRIBED_KIND,
                    engine="figure_presence",
                    detail="figure shipped as image, values not transcribed",
                    data={"png_saved": True, "png_path": ref},
                )
            )

    def _agentic_placeholder_presence(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        body: str,
        doc_dir: Path | None = None,
    ) -> None:
        """A model reading's ``<!-- Image`` placeholders, matched one-to-one by shipped images.

        Decided here for a page with NO table signal, so the terminal sidecar the loop flushes
        already carries the mark. A page with a table signal is GH-189's: its chart boxes are
        cropped at assembly, so a placeholder there may be matched by a crop that does not exist
        yet, and nothing is decided here. EVERY model page, this one included, is judged again by
        ``_reconcile_model_placeholders`` at assembly from the bytes that ship, which is the only
        decision a RESUMED page ever gets (it skips this loop) and needs no state carried between
        the two (Carbon, PR #1309 round 4: a transient ``placeholder_pending`` was lost on an
        interrupted run and the page shipped SUCCESS with its placeholders unmatched).
        """
        if self._page_has_tables(page_num, ps):
            return
        self._judge_placeholders(state, page_num, ps, body, doc_dir)

    def _judge_placeholders(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        body: str,
        doc_dir: Path | None,
    ) -> None:
        """Count the placeholders of *body* against the figure images it ships; mark the rest.

        Images counted: figure images in the body that resolve to a file on disk under *doc_dir*
        (a link to a file nobody saved ships nothing), each file once. On a page with a table
        signal a GH-189 chart-region crop counts only for a box with the regional tick evidence
        (a decorative box's crop is not the figure the model marked).

        A page #1187 already answered (a figure it located, one it could not, one it could not
        save, a chart skeleton) is not decided twice, and it is not left without a record: the
        #1187 event IS its record, that kind is a MARKED one (the page is demoted, the document
        note and the CLI name it), and a second placeholder count would only restate the same
        loss under a second kind. ``NOT_FOUND`` marked nothing, so it is decided here and its
        event replaced. Deciding the same page twice with the same bytes is idempotent.
        """
        from socr.figures import figure_presence as fp

        placeholders = fp.placeholder_count(body)
        if not placeholders:
            return
        recorded = getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "")
        if recorded and recorded not in (_unshipped_figures.NOT_FOUND_KIND, fp.PLACEHOLDER_KIND):
            return
        credited: set[int] | None = None
        if self._page_has_tables(page_num, ps):
            from socr.core.pdf import open_pdf
            from socr.tables.reconstruct import chart_region_bboxes

            try:
                with open_pdf(str(state.handle.path)) as _doc:
                    _page = _doc[page_num - 1]
                    credited = {
                        a.index
                        for a in fp.assess_regions(
                            list(_page.get_text("words") or []),
                            chart_region_bboxes(_page),
                            set(),
                            list(getattr(ps, "detected_table_bboxes", []) or []),
                            page_shipped=False,
                        )
                        if a.has_evidence
                    }
            except Exception:  # noqa: BLE001 -- unreadable: no crop is credited, mark
                credited = set()
        shipped = fp.shipped_image_count(
            body, doc_dir, page_num=page_num, credited_chart_regions=credited
        )
        self._mark_unmatched_placeholders(state, page_num, ps, placeholders, shipped)

    def _reconcile_model_placeholders(
        self,
        state: DocumentState,
        page_texts: list[str],
        records: list,
        output_dir: Path,
    ) -> None:
        """After GH-189 ran: judge EVERY model page's placeholders against the bytes that ship.

        No state is carried from the page loop. The page's text is the final one (crops GH-189
        linked are in it), the lane is the finalised record's engine, and a page a resumed run
        skipped is judged exactly like a fresh one, so an interrupted run cannot ship a model
        page's unmatched placeholders as a silent SUCCESS. A page that ships its own page
        image, a floor, a failed marker or a native body has nothing to judge.
        """
        from socr.core.manifest import is_page_failed_marker, page_ships_its_own_page_image

        doc_dir, _figures_dir = self._doc_and_figures_dir(state.handle.path, output_dir)
        for page_num in sorted(state.pages):
            if page_num < 1 or page_num > len(page_texts) or page_num > len(records):
                continue
            ps = state.pages[page_num]
            body = page_texts[page_num - 1] or ""
            engine = str(getattr(records[page_num - 1].output, "engine", "") or "").strip().lower()
            if not body.strip() or is_page_failed_marker(body) or not engine:
                continue
            if not _unshipped_figures.page_was_read_by_a_model(engine):
                continue
            if getattr(ps, "chart_floor_body", False) or page_ships_its_own_page_image(ps, body):
                continue
            self._judge_placeholders(state, page_num, ps, body, doc_dir)

    def _mark_unmatched_placeholders(
        self, state: DocumentState, page_num: int, ps, placeholders: int, shipped: int
    ) -> None:
        """Record and mark the placeholders nothing ships. No-op when every one is matched."""
        from socr.core.audit_log import AuditEvent
        from socr.figures import figure_presence as fp

        unmatched = placeholders - shipped
        if unmatched <= 0:
            return
        recorded = getattr(ps, _UNSHIPPED_FIGURE_KIND_FIELD, "")
        if recorded:
            state.events[:] = [
                e
                for e in state.events
                if not (getattr(e, "page_num", None) == page_num and e.kind == recorded)
            ]
        ps.unshipped_figure_kind = fp.PLACEHOLDER_KIND
        ps.unshipped_figure_unlocated = [
            f"image placeholder {i}" for i in range(shipped + 1, placeholders + 1)
        ]
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind=fp.PLACEHOLDER_KIND,
                engine="",
                detail=(
                    f"the reading carries {placeholders} image placeholder(s) and only "
                    f"{shipped} figure image(s) ship; {unmatched} figure(s) ship nowhere"
                ),
                data={"placeholders": placeholders, "images": shipped, "unmatched": unmatched},
            )
        )

    def _agentic_scanned_figure_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        figures_dir: Path | None,
    ) -> None:
        """#1030: render the page image for a scanned page whose layer names a figure.

        Fires only on a page whose native text is an invisible OCR layer over a raster
        (``invisible_text_over_raster``) AND carries a figure caption line. Both are needed:
        the caption alone is what the 98-page measurement found precise, and the layer is the
        only place a scan keeps one that survives every model's rewrite. Abstains on a page
        that already ships an image of itself (a floor), and never edits the page text here --
        ``manifest._apply_scanned_figure_guard`` appends the ref at finalize so every writer
        sees one body.

        The PNG is forced even without ``--save-figures`` (like chart PNGs: it is the only
        artifact holding the figure). A render failure is surfaced, not swallowed: the event
        says ``png_saved: false`` and the page is demoted to WARNING by the guard.
        """
        if not getattr(ps, "invisible_text_over_raster", False):
            return
        from socr.figures.scanned_figures import has_figure_caption

        if not has_figure_caption(ps.native_text or ""):
            return
        if (
            getattr(ps, "d3_floor_png_ref", "")
            or getattr(ps, "rotated_shred_png_ref", "")
            or getattr(ps, "invisible_scan_png_ref", "")
        ):
            return
        from socr.core.audit_log import AuditEvent

        ref = ""
        if figures_dir is not None:
            ref = self._render_d3_floor_png(
                state.handle.path,
                page_num,
                figures_dir,
                stem="scanned_figure_page",
                label="Scanned figure page",
            )
        ps.scanned_figure_png_ref = ref
        ps.scanned_figure_render_failed = not ref
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="scanned_figure_asset",
                engine="",
                detail=(
                    "scanned page whose text layer names a figure: the page image was rendered "
                    "(whether the page references it is decided at finalisation)"
                    if ref
                    else "scanned page whose text layer names a figure: the page image could "
                    "NOT be saved, so the figure is preserved nowhere"
                ),
                data={"png_saved": bool(ref), "png_path": ref},
            )
        )

    def _crop_descriptions_enabled(self) -> bool:
        """Descriptions are on by default, off by flag, and never produced under native-only."""
        return bool(self.config.describe_figure_crops) and not self.config.native_only

    def _figure_description_ask(self):
        """The model call behind the number-free describer: ``(png_path, prompt) -> str | None``.

        Local Ollama only (qwen3-vl:30b-a3b-instruct): this is optional enrichment, so it
        never reaches a cloud rung, which also makes it correct under ``--strict-local``
        and a zero cost cap without any extra branch. Returns ``None`` when the model is
        unreachable. Overridable in tests.
        """
        from PIL import Image

        from socr.engines.gemini_api import OllamaFigureEngine

        engine = OllamaFigureEngine()
        available: bool | None = None

        def ask(path: Path, prompt: str) -> str | None:
            nonlocal available
            if available is None:
                available = engine.is_available()
            if not available:
                return None
            with Image.open(path) as im:
                im.load()
                try:
                    return engine.ask(im, prompt)
                except TimeoutError:
                    # Round 5, item 3. ``ask`` now re-raises a fail-fast
                    # deadline so #1050's crop reader can see a wedge. The
                    # DESCRIBER's contract is that this callable never raises
                    # (``crop_descriptions.describe_number_free``), and its
                    # caller catches once per DOCUMENT -- so one fail-fast
                    # would drop every figure description on that document.
                    # The describer path keeps the old contract; #1050 wraps
                    # the engine itself and is unaffected.
                    logger.debug("figure describer: reader deadline, description dropped")
                    return None

        ask.model = engine.model  # type: ignore[attr-defined]
        return ask

    def _crop_page_size(self, state: DocumentState, page_num: int) -> tuple[float, float] | None:
        """``(width, height)`` of a source page in the units the crop bboxes use, or ``None``."""
        from socr.core.pdf import open_pdf

        try:
            with open_pdf(state.handle.path) as pdf:
                if page_num < 1 or page_num > len(pdf):
                    return None
                rect = pdf[page_num - 1].rect
                return float(rect.width), float(rect.height)
        except Exception as exc:
            logger.debug("page size unavailable for p%d: %s", page_num, exc)
            return None

    def _guard_fabricated_image_refs(
        self,
        state: DocumentState,
        page_num: int,
        page_out: PageOutput,
        doc_dir: Path | None,
    ) -> None:
        """Remove image refs with no provenance in the source, loudly (GH-225).

        Deterministic and model-free: legitimacy is decided by the document
        itself (its link annotations and text layer) plus the asset directory
        socr wrote, never by a host allowlist and never by a network fetch —
        reachability is not provenance.  See ``socr.core.url_provenance``.

        The page is DEMOTED, not merely annotated.  #225's whole point is that
        two pages shipped invented content under ``status: success`` with
        ``judge_rejected: false`` and, on one of them, zero audit events; a
        marker alone would leave a consumer gating on status none the wiser.
        Demotion also makes the resume ledger refuse the page on a re-run
        (GH-161), so the fabrication is re-OCR'd rather than restored.

        Removal is content-safe: an image ref is a pure pointer, and a pointer
        to an asset that does not exist carries nothing.  The invented target
        and its alt text are preserved in the audit event, so nothing is lost
        for forensics — only for the shipped corpus, which is the point.
        """
        text = page_out.text or ""
        if "![" not in text:
            return
        try:
            from socr.core.url_provenance import redact_fabricated_image_refs

            cleaned, removed = redact_fabricated_image_refs(
                text,
                source_urls=self._source_url_index(state),
                doc_dir=doc_dir,
            )
        except Exception as exc:  # a gate failure must never drop the page
            logger.warning("GH-225: provenance gate errored on p%d (%s); text kept", page_num, exc)
            return
        if not removed:
            return

        page_out.text = cleaned

        from socr.core.audit_log import AuditEvent
        from socr.core.result import FailureMode

        targets = [entry["target"] for entry in removed]
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="fabricated_image_ref",
                engine=page_out.engine or "",
                detail=(
                    f"removed {len(removed)} image reference(s) absent from the source "
                    "document's link annotations, text layer and asset directory"
                ),
                data={"targets": targets, "alts": [entry["alt"] for entry in removed]},
            )
        )
        # #225 asks to FAIL the page, not warn on it, and the round-2 review is
        # right that my reason for softening that to WARNING was a false
        # dichotomy.  ERROR does NOT delete the cleaned text: winner selection is
        # controlled by ``audit_passed`` (which stays True — see below), and
        # ``failed_pages`` is derived from a page-failure MARKER in the body
        # text, not from status, so an ERROR page with real text is never
        # substituted for a marker.  Verified on the born-digital shape: the
        # table still ships.  So the criterion is met as written.
        #
        # ``audit_passed`` is deliberately NOT flipped, and this is the whole
        # correctness of the demotion.  In this codebase ``audit_passed=False``
        # on ``best_output`` does not mean "flag this page" — it means "this
        # attempt is not the winner": ``_winning_page_output`` (manifest.py:314)
        # returns ``best_output`` only while it is True, and otherwise falls
        # through to the born-digital native-text branch.  Flipping it here
        # therefore threw away the CLEANED OCR page and shipped flattened native
        # text under a fresh SUCCESS — on #225's own document class, the OBR
        # born-digital pages.  The invented URL went, and the extracted table
        # went with it, and the page was restamped clean.  That is a worse
        # silent content loss than the fabrication this gate exists to remove.
        #
        # So the winner stays the winner and carries the demotion itself, and
        # the document-level signal rides on ``fabricated_image_refs`` below
        # rather than on the winner-selection flag.
        if page_out.status == PageStatus.SUCCESS:
            page_out.status = PageStatus.ERROR
        if page_out.failure_mode == FailureMode.NONE:
            page_out.failure_mode = FailureMode.HALLUCINATION
        ps = state.pages.get(page_num)
        if ps is not None:
            ps.fabricated_image_refs = getattr(ps, "fabricated_image_refs", 0) + len(removed)
        if not self.config.quiet:
            console.print(
                f"  [red]p{page_num}: {len(removed)} fabricated image reference(s) removed "
                f"(no provenance in the source)[/red]"
            )

    def _guard_fabricated_image_refs_document(
        self, state: DocumentState, final_text: str, doc_dir: Path | None
    ) -> str:
        """Document-level provenance sweep during assembly (GH-225).

        The page-level agentic loop demotes the individual page; the assembly
        pass also records the document-level signal
        against page 0 (the document) and surfaces through ``metadata.json`` via
        ``_fabricated_url_note``.  Stated plainly because it is a real gap: on
        these lanes the fabrication is caught and removed, and the document is
        flagged, but no individual PAGE status is demoted.
        """
        if "![" not in final_text:
            return final_text
        try:
            from socr.core.url_provenance import redact_fabricated_image_refs

            cleaned, removed = redact_fabricated_image_refs(
                final_text,
                source_urls=self._source_url_index(state),
                doc_dir=doc_dir,
            )
        except Exception as exc:  # never lose the document over a gate
            logger.warning("GH-225: document provenance gate errored (%s); text kept", exc)
            return final_text
        if not removed:
            return final_text

        from socr.core.audit_log import AuditEvent

        state.events.append(
            AuditEvent(
                page_num=0,
                kind="fabricated_image_ref",
                engine=", ".join(state.engines_used) if state.engines_used else "",
                detail=(
                    f"removed {len(removed)} image reference(s) absent from the source "
                    "document's link annotations, text layer and asset directory"
                ),
                data={
                    "targets": [entry["target"] for entry in removed],
                    "alts": [entry["alt"] for entry in removed],
                    "scope": "document",
                },
            )
        )
        if not self.config.quiet:
            console.print(
                f"  [red]{len(removed)} fabricated image reference(s) removed from the "
                f"document (no provenance in the source)[/red]"
            )
        return cleaned

    def _describe_crop_refs(
        self,
        state: DocumentState,
        output_dir: Path,
        text: str,
        figures: list | None = None,
    ) -> str:
        """Insert validated, number-free descriptions under genuine figure-crop image refs.

        Per page body, so a page without a crop ref is returned byte-for-byte and the
        document is only re-assembled when at least one description was inserted.

        Resume: a page restored from its terminal fragment already carries its
        descriptions (the blockquote is part of the page text), and ``insert_descriptions``
        skips refs that are already described. A re-run of the figure phase over a regenerated
        page reads the per-document cache (``figures/figure_descriptions.json``) keyed by
        the image's sha256 + prompt version + model, so the same crop yields the same bytes.
        Only definitive outcomes are cached; "model unavailable" is not, so a later run
        with the model up still describes the figure.

        Never touches page status, table counts or ``audit_passed``: it appends events and
        text only. Legacy ``--describe-figures`` captions (``**Figure N**`` header lines)
        already own the extracted ``figure_N_pageP`` crops when that flag is on, so those are
        left to it rather than described twice.
        """
        import hashlib
        import json

        from ocr_output_contract import assemble_pages, split_native_pages

        from socr.core.audit_log import AuditEvent
        from socr.core.manifest import recertify_floor_body

        if "![" not in text:
            return text
        doc_dir, _figures_dir = self._doc_and_figures_dir(state.handle.path, output_dir)
        ask = self._figure_description_ask()
        model = getattr(ask, "model", "") or ""
        cache_path = doc_dir / "figures" / "figure_descriptions.json"
        try:
            cache: dict = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cache, dict):
                cache = {}
        except (OSError, ValueError):
            cache = {}
        cache_dirty = False
        counts = {"described": 0, "retried": 0, "dropped": 0}
        legacy_owns_extracted = bool(self.config.describe_figures)

        # Extractor-recorded geometry per crop file: name -> (page_num, bbox). A crop is described
        # only if its bbox is known and well under page size; extraction can emit a full-page
        # raster under a ``figure_N_pageP`` name, so the filename alone proves nothing.
        geometry: dict[str, tuple[int, tuple | None]] = {}
        for pn, assets in getattr(state, "_chart_region_assets", {}).items():
            for asset in assets:
                geometry[asset.filename] = (pn, tuple(asset.bbox) if asset.bbox else None)
        for fig in figures or []:
            if getattr(fig, "image_path", None):
                geometry.setdefault(
                    Path(str(fig.image_path)).name,
                    (fig.page_num, tuple(fig.bbox) if getattr(fig, "bbox", None) else None),
                )
        page_sizes: dict[int, tuple[float, float] | None] = {}

        def refuse(name: str, page_num: int, reason: str) -> None:
            counts["dropped"] += 1
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="figure_description_dropped",
                    engine="",
                    detail=f"{name}: dropped ({reason})",
                    data={"asset": name, "retried": False, "reason": reason, "violations": []},
                )
            )

        bodies = split_native_pages(text)
        if len(bodies) != state.handle.page_count:
            logger.warning(
                "figure descriptions: split yielded %d page(s), expected %d; skipping",
                len(bodies),
                state.handle.page_count,
            )
            return text
        changed = False
        for idx, body in enumerate(bodies):
            page_num = idx + 1

            def describe_ref(target: str, page_num: int = page_num) -> str | None:
                nonlocal cache_dirty
                name = Path(target).name
                if legacy_owns_extracted and name.startswith("figure_"):
                    return None
                asset = _crop_descriptions.read_asset(doc_dir, target)
                if asset is None:
                    refuse(name, page_num, "path_outside_figures_dir")
                    return None
                path, data = asset
                geo = geometry.get(name)
                if geo is None or geo[1] is None:
                    refuse(name, page_num, "no_bbox")
                    return None
                if geo[0] not in page_sizes:
                    page_sizes[geo[0]] = self._crop_page_size(state, geo[0])
                size = page_sizes[geo[0]]
                fraction = _crop_descriptions.bbox_page_fraction(
                    geo[1], size[0] if size else None, size[1] if size else None
                )
                if _crop_descriptions.is_page_sized(fraction):
                    refuse(name, page_num, "page_sized" if fraction is not None else "no_page_size")
                    return None
                key = f"{hashlib.sha256(data).hexdigest()}:{_crop_descriptions.PROMPT_VERSION}:{model}"
                hit = cache.get(key)
                if isinstance(hit, dict) and hit.get("status") in ("described", "dropped"):
                    outcome = _crop_descriptions.DescriptionOutcome(
                        hit.get("text"),
                        bool(hit.get("retried")),
                        hit["status"],
                        str(hit.get("reason", "")),
                    )
                    # A cached "described" must still pass the validator: the cache is a
                    # file on disk and the no-number rule does not trust it.
                    if outcome.text and (
                        _crop_descriptions.find_number_tokens(outcome.text)
                        or _crop_descriptions.clean_description(outcome.text) is None
                    ):
                        outcome = _crop_descriptions.DescriptionOutcome(
                            None, True, "dropped", "cache_failed_validation"
                        )
                    from_cache = True
                else:
                    outcome = _crop_descriptions.describe_number_free(
                        lambda prompt, p=path: ask(p, prompt)
                    )
                    from_cache = False
                    if outcome.reason != "model_unavailable":
                        cache[key] = {
                            "status": outcome.status,
                            "text": outcome.text,
                            "retried": outcome.retried,
                            "reason": outcome.reason,
                        }
                        cache_dirty = True
                if not from_cache:
                    kinds = []
                    if outcome.retried:
                        kinds.append("figure_description_retried")
                        counts["retried"] += 1
                    kinds.append(
                        "figure_description_described"
                        if outcome.status == "described"
                        else "figure_description_dropped"
                    )
                    counts[outcome.status] += 1
                    for kind in kinds:
                        state.events.append(
                            AuditEvent(
                                page_num=page_num,
                                kind=kind,
                                engine="ollama-figure",
                                detail=f"{name}: {outcome.status}"
                                + (f" ({outcome.reason})" if outcome.reason else ""),
                                data={
                                    "asset": name,
                                    "retried": outcome.retried,
                                    "reason": outcome.reason,
                                    # Offending TOKENS only, never the rejected text.
                                    "violations": list(outcome.violations),
                                },
                            )
                        )
                return outcome.text

            new_body = _crop_descriptions.insert_descriptions(body, describe_ref)
            if new_body != body:
                # #1266 round 6: socr's own writer; see ``_preserve_chart_regions``.
                recertify_floor_body(state.pages.get(page_num), body, new_body, page_num)
                bodies[idx] = new_body
                changed = True

        if cache_dirty:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
                tmp.replace(cache_path)
            except OSError as exc:
                logger.debug("figure description cache not written: %s", exc)
        if any(counts.values()) and not self.config.quiet:
            console.print(
                f"  [dim]Figure descriptions: {counts['described']} described "
                f"({counts['retried']} retried), {counts['dropped']} dropped "
                "(model-generated, number-free, non-authoritative)[/dim]"
            )
        if not changed:
            return text
        return assemble_pages(bodies, page_numbers=list(range(1, len(bodies) + 1)))

    def _get_vision_engine(self):
        """Try to create a Gemini API engine for figure description.

        When Ollama is available, returns a LocalFirstFigureEngine that tries
        qwen3-vl:30b-a3b-instruct first on every call and falls back to Gemini
        per-call on empty or error result.  When Ollama is unavailable, returns
        GeminiAPIEngine directly.  Returns None only when both are unreachable.
        """
        import os

        from socr.core.providers import zero_cap_pinned_forbids_cloud
        from socr.engines.gemini_api import (
            GeminiAPIConfig,
            GeminiAPIEngine,
            LocalFirstFigureEngine,
            OllamaFigureEngine,
        )

        # Build a Gemini engine if credentials are available (used as fallback)
        def _try_gemini() -> GeminiAPIEngine | None:
            # GH-154 round 4: this factory built (and returned/fell back to)
            # Gemini unconditionally whenever an API key was present -- neither
            # --strict-local nor an EXPLICIT --max-cost-per-page 0 stopped
            # figure-description cloud egress. Same shared policy as every
            # other cloud entry point.
            if getattr(self.config, "strict_local", False) or zero_cap_pinned_forbids_cloud(
                self.config
            ):
                return None
            api_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                return None
            engine = GeminiAPIEngine(
                GeminiAPIConfig(api_key=api_key, model=self.config.gemini_model)
            )
            return engine if engine.initialize() else None

        ollama = OllamaFigureEngine()
        if ollama.is_available():
            gemini_fallback = _try_gemini()
            if not self.config.quiet:
                fb = " + Gemini fallback" if gemini_fallback else ""
                console.print(
                    f"  [dim]Using local Ollama ({ollama.model}) for figure descriptions{fb}[/dim]"
                )
            return LocalFirstFigureEngine(ollama, gemini_fallback)

        if not self.config.quiet:
            console.print(
                "  [dim]Ollama not available — trying Gemini API for figure descriptions[/dim]"
            )

        gemini = _try_gemini()
        if gemini is not None:
            return gemini

        if not self.config.quiet:
            console.print(
                "  [dim]No figure description engine available"
                " — saving figures without descriptions[/dim]"
            )
        return None
