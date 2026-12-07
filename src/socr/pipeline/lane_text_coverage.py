"""Text-coverage audit and masked-crop recovery mixin for ``UnifiedPipeline``.

W4-04 (T2a): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

import contextlib
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.audit_log import VISUAL_VALUES_NOT_TRANSCRIBED_KIND
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.pipeline._console import console
from socr.pipeline._shared import (
    _MaskUnavailable,
    _prior_recoveries,
    _RecoveryBudgetSpent,
    _RegionRecovery,
    _is_timeout_error,
    _strip_coverage_decoration,
    logger,
)

if TYPE_CHECKING:
    from typing import Any

    from socr.core.config import PipelineConfig
    from socr.core.state import DocumentState, PageState


class TextCoverageLaneMixin:
    """Blank-page detection, ink-vs-layer coverage audit, and masked-crop recovery."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _scan_root: Path | None
        _recover_uncovered_text: bool
        _gemini_empty_exhausted_pages: set[int]
        _gemini_empty_retry_used: set[int]
        _recovery_backend_wedged: bool
        _recovery_budget: Any
        _text_coverage_output_dir: Path
        _text_coverage_pages: dict[int, Any]

        @staticmethod
        def _coverage_apply_mode(
            ps: PageState, bo: Any, coverage_mode: FailureMode
        ) -> FailureMode: ...

        @staticmethod
        def _coverage_apply_status(bo: Any) -> Any: ...

        def _uncovered_text_ask(self) -> Any: ...

    def _detect_blank_pages(self, state: DocumentState, unloadable_pages: set[int]) -> set[int]:
        """#1100: pages with no text layer and no ink, or empty if the PDF cannot be opened."""
        from socr.core.blank_page import is_blank_page
        from socr.core.pdf import open_pdf

        found: set[int] = set()
        try:
            with open_pdf(str(state.handle.path)) as doc:
                for page_num, ps in state.pages.items():
                    if page_num in unloadable_pages or (ps.native_text or "").strip():
                        continue
                    try:
                        if is_blank_page(doc[page_num - 1]):
                            found.add(page_num)
                            ps.is_blank = True
                    except Exception as exc:  # noqa: BLE001 - fail closed: not blank
                        logger.debug("blank page: p%d lookup failed: %s", page_num, exc)
        except Exception as exc:  # noqa: BLE001 - fail closed: no page is blank
            logger.debug("blank page: document open failed: %s", exc)
        return found

    def _prepare_text_coverage(
        self,
        state: DocumentState,
        output_dir: Path,
        unloadable_pages: set[int],
        blank_pages: set[int],
    ) -> None:
        """#1050: run the ink-vs-layer check once per document (trusted-native frame)."""
        # Round 3, item 2: per-DOCUMENT state. ``_recovery_backend_wedged`` is a
        # class attribute, and ``process_batch`` reuses one pipeline instance,
        # so one wedged document halted every document after it. Reset here,
        # where the document's coverage state is prepared, rather than relying
        # on the instance being fresh.
        self._recovery_backend_wedged = False
        self._text_coverage_pages = {}
        self._text_coverage_output_dir = output_dir
        # #1050 step 2: read once per document, beside the step 1 switch, so the
        # setting is consulted on every run and not only on a flagged page.
        # ``and not native_only``: the same gate the figure describer uses
        # (``_crop_descriptions_enabled``). --native-only means no model on any
        # page; step 2 had no such gate and called the reader anyway, which is
        # the one promise that flag makes.
        # Round 4, item 6: ``check_text_coverage`` FIRST. The availability
        # probe is an HTTP call, and with the coverage check off there is no
        # flagged page to recover, so it bought nothing.
        self._recover_uncovered_text = (
            bool(self.config.check_text_coverage)
            and bool(self.config.recover_uncovered_text)
            and not bool(self.config.native_only)
            and self._uncovered_text_reader_available()
        )
        if not self.config.check_text_coverage:
            return
        from socr.core.pdf import open_pdf
        from socr.core.text_coverage import coverage_for_document

        src = Path(state.handle.path)
        if not src.is_file():
            # A mocked or vanished path is not "could not decide"; page load
            # already holds those pages out. Fail-closed unknown is for a
            # readable PDF whose analysis raised.
            return
        try:
            with open_pdf(str(src)) as doc:
                # Item E: with no reader, grouping changes the output for no
                # benefit -- the crops are never read. Off, step 2 is step 1.
                pages = coverage_for_document(doc, group=self._recover_uncovered_text)
        except Exception as exc:
            logger.debug("text coverage: document open failed: %s", exc)
            for page_num, ps in state.pages.items():
                if page_num in unloadable_pages or page_num in blank_pages:
                    continue
                ps.text_coverage_verdict = "unknown"
                ps.text_ink_fully_accounted = False
                ps.text_coverage_unknown = True
            return
        for i, cov in enumerate(pages):
            page_num = i + 1
            if page_num in unloadable_pages or page_num in blank_pages:
                continue
            self._text_coverage_pages[page_num] = cov
            ps = state.pages.get(page_num)
            if ps is None:
                continue
            ps.text_coverage_verdict = cov.verdict
            ps.text_ink_fully_accounted = bool(cov.ink_fully_accounted)
            ps.text_hidden_layer_ink_accounted = bool(cov.hidden_layer_ink_accounted)
            ps.text_ink_unread = cov.verdict == "flagged"
            ps.text_coverage_unknown = cov.verdict == "unknown"

    def _decorate_coverage_winner(self, ps, bo, **changes):
        """#1050: stamp coverage on the winning attempt in place.

        Replacing ``best_output`` while leaving ``corrupt_math_hybrid`` on the
        predecessor made selection reject the hybrid and fall back to raw
        native text — recovery and the coverage mark both disappeared.
        """
        from dataclasses import replace as _replace

        decorated = _replace(bo, **changes)
        ps.best_output = decorated
        if getattr(ps, "corrupt_math_hybrid", None) is bo:
            ps.corrupt_math_hybrid = decorated
        for i, attempt in enumerate(ps.attempts):
            if attempt is bo:
                ps.attempts[i] = decorated
        return decorated

    def _coverage_stamp_winner(self, ps, bo, coverage_mode, text=None):
        changes: dict = {
            "status": self._coverage_apply_status(bo),
            "failure_mode": self._coverage_apply_mode(ps, bo, coverage_mode),
        }
        if text is not None:
            changes["text"] = text
        return self._decorate_coverage_winner(ps, bo, **changes)

    def _uncovered_text_reader_available(self) -> bool:
        """Is the crop reader reachable at all? Resolved ONCE per document.

        Round 3 (Fable #5 / Argon #9): with no reader, grouping still ran, so a
        host with no Ollama shipped merged crops that main would have shipped
        separately -- a difference for no benefit, since nothing was ever read.
        Grouping exists to make ONE crop readable; if nothing can read it, step
        2 must be step 1.

        One probe per document, the same ``is_available`` the figure describer
        uses. Failure is "not available": an unreachable reader and a broken
        one lead to the same place.
        """
        try:
            from socr.engines.gemini_api import OllamaFigureEngine

            return bool(OllamaFigureEngine().is_available())
        except Exception as exc:
            logger.debug("text recovery: reader availability unknown (%s)", exc)
            return False

    @contextlib.contextmanager
    def _masked_crop(self, page, reg):
        """The crop the MODEL reads: *reg*'s box with native words painted out.

        Yields a temporary path, removed afterwards -- it must never reach the
        output directory, because the picture a reader checks against has to be
        the page as drawn. Falls back to the unmasked crop if masking fails:
        a missing mask is a duplication risk, not a lost page, and the caller's
        own guards still apply.
        """
        import tempfile

        from socr.core.text_coverage import crop_box, render_region_png

        tmp = None
        # The except must NOT wrap the yield: a @contextmanager catches whatever
        # the WITH BODY raises at the yield point, and that body is the model
        # read -- its TimeoutError is the cascade-halt signal, which this
        # swallowed. Masking failures are caught here, before the yield.
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
                tmp = Path(handle.name)
            render_region_png(page, crop_box(reg), tmp, mask_native=True)
        except Exception as exc:
            # Round 4, item 3: NO reading. Falling back to the unmasked crop
            # reopened the duplication this mask exists to close, quietly and
            # at debug level. Step 1's picture and mark are the honest answer.
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            raise _MaskUnavailable(str(exc)) from exc
        try:
            yield tmp
        finally:
            tmp.unlink(missing_ok=True)

    def _recover_one_region(self, state, page_num, page, reg, index, png_path, ask, already=None):
        """Read one uncovered region and decide how it ships. Never raises.

        A model or witness failure must leave the page exactly as step 1 left
        it -- not ``unknown`` -- so every failure here degrades to "no reading".
        """
        from socr.core.audit_log import AuditEvent
        from socr.core.text_coverage import (
            crop_box,
            preceding_text_snippet,
            uncovered_text_image_ref,
        )
        from socr.core.text_recovery import clean_reading, recovered_block
        from socr.engines.gemini_api import FIGURE_ASK_TIMEOUT_SEC
        from socr.core.text_recovery import PROMPT as RECOVERY_PROMPT

        image_ref = uncovered_text_image_ref(page_num, index)
        # Item F: a vector chart is a figure too. A matplotlib axes frame is a
        # drawn rect, so keying only on "raster" put outlined axis labels into
        # the prose. ``figure_pdf`` is set by the figure merge for both halves.
        in_figure = reg.figure_pdf is not None or reg.kind == "raster"
        rec = _RegionRecovery(
            image_ref=image_ref,
            anchor="",
            at_reading_order=False,
            piece=None,
            merged_from=reg.merged_from,
        )
        # Fail CLOSED (round 6, repo soft 3): absent means "not prepared", and
        # recovering without the document-level preparation is the unsafe way
        # round. ``_prepare_text_coverage`` always sets it.
        if not getattr(self, "_recover_uncovered_text", False):
            return rec
        # Round 5, item 5: this page already carries this region's parts, so a
        # second apply must not re-read the crop or append a second copy of the
        # event. The PLACEMENT is still re-derived below, so the page lands
        # identically. An UNREAD prior (piece is None) counts as done too: it
        # was offered to the reader and declined (round 6, item 3).
        #
        # Round 7, item 4: this is checked BEFORE the stop latch. A reader that
        # stopped mid-page left earlier regions with a shipped reading, and
        # consulting the latch first discarded those on the second apply --
        # the page lost words it had already recovered.
        if already is not None:
            return self._place_recovery(
                reg, image_ref, already.piece, in_figure, page, page_num, index
            )
        if self._recovery_backend_wedged:
            # Once the reader has stopped, the REST of this page stops too:
            # firing the next region into a stuck GPU is the same mistake as
            # firing the next page into one.
            return rec

        t0 = time.perf_counter()
        reading = None

        budget = getattr(self, "_recovery_budget", None)
        try:
            # Round 3 (Argon #7): a call may not START unless the budget can
            # hold a whole one. ``PageLadderBudget`` documents that a call
            # beginning inside the budget keeps its own deadline, so "> 0 left"
            # let a 180 s budget reach ~300 s. Requiring a full call's worth
            # makes the page budget an actual bound; the regions that do not
            # fit ship exactly as step 1 left them.
            if budget is not None and budget.remaining() < FIGURE_ASK_TIMEOUT_SEC:
                raise _RecoveryBudgetSpent(budget.message())
            # Round 3, item 1: the model reads a MASKED crop -- every visible
            # native character painted out -- so it can only transcribe ink the
            # text layer does not already carry. That closes the whole
            # duplication class (a raster under prose, a callout, a two-column
            # chart box) at the source, instead of per shape. The masked file
            # is a scratch file and never ships; the unmasked one at
            # ``png_path`` is what the reader sees.
            with self._masked_crop(page, reg) as read_path:
                reading = clean_reading(ask(read_path, RECOVERY_PROMPT))
        except _MaskUnavailable as exc:
            logger.debug("text recovery: no mask p%d r%d, no reading (%s)", page_num, index, exc)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="uncovered_text_mask_failed",
                    engine="ollama-figure",
                    detail=(
                        f"region {index}: the native-text mask could not be built, so the "
                        "crop was not read; step 1's picture and mark are kept"
                    ),
                    data={"region": index},
                )
            )
            reading = None
        except _RecoveryBudgetSpent as exc:
            # The page's cap is gone. Skip the remaining regions; they ship as
            # step 1 left them. Not a wedge: do not arm the document halt.
            #
            # Round 4, item 5: the refusal must COUNT as a skip and say so.
            # ``PageLadderBudget.call`` only announces when its own clock is
            # spent, so a region refused for want of a WHOLE call's room
            # emitted nothing, while OUTPUT.md promised an event.
            if budget is not None:
                budget.skipped += 1
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="uncovered_text_budget_exhausted",
                    engine="ollama-figure",
                    detail=f"region {index}: {exc}",
                    data={"region": index},
                )
            )
            reading = None
        except Exception as exc:
            logger.debug("text recovery: read failed p%d r%d (%s)", page_num, index, exc)
            reading = None
            # A slow read turns RECOVERY off for the rest of this document and
            # nothing else: see ``_stop_recovery_for_document``. It does NOT
            # arm the ladder's cascade halt, which it used to -- on main a
            # native document never halts, and one slow crop read is no reason
            # to stop reading a page's own native text (round 6 BLOCKER).
            #
            # The trigger is the READING CALL's own outcome, with no health
            # probe: ``_probe_backend_idle`` asks ``/api/tags``, which answers
            # 200 in 0.03 s on a jammed GPU, so gating on it made this
            # unreachable in exactly the case it exists for. A read that
            # consumed its whole deadline IS the evidence; a fast failure is a
            # refusal and stays "no reading".
            if _is_timeout_error(exc):
                self._stop_recovery_for_document(state, page_num)
        seconds = round(time.perf_counter() - t0, 2)
        if not reading:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="uncovered_text_unread",
                    engine="ollama-figure",
                    detail=f"region {index}: no reading; step 1's picture and mark are kept",
                    data={"region": index, "seconds": seconds},
                )
            )
            return rec
        block = recovered_block(reading, in_figure=in_figure)
        # Owner ruling 2026-10-14: every region keeps its picture. In a figure
        # the image leads (2026-10-09 ruling: the words go BENEATH it);
        # elsewhere the words lead and the image follows as the thing to check
        # the words against.
        piece = (image_ref + "\n\n" + block) if in_figure else (block + "\n\n" + image_ref)
        rec = self._place_recovery(reg, image_ref, piece, in_figure, page, page_num, index)
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="uncovered_text_recovered",
                engine="ollama-figure",
                detail=f"region {index}: read from the crop; ships marked not verified",
                data={"region": index, "in_figure": in_figure, "seconds": seconds},
            )
        )
        return rec

    def _place_recovery(self, reg, image_ref, piece, in_figure, page, page_num, index):
        """Where a region's piece goes: reading order outside a figure, else the tail."""
        from socr.core.text_coverage import preceding_text_snippet

        anchor = ""
        in_prose = not in_figure
        try:
            if in_prose:
                anchor = preceding_text_snippet(page, reg.pdf)
        except Exception as exc:
            # The caller's outer try maps ANY escape to text_coverage_unknown,
            # which would throw away regions step 1 would have shipped. A failed
            # anchor means "page tail", not "could not decide". An EMPTY anchor
            # is different and still reading-order: nothing precedes the region,
            # so its words go first.
            logger.debug("text recovery: anchor failed p%d r%d (%s)", page_num, index, exc)
            in_prose = False
        return _RegionRecovery(
            image_ref=image_ref,
            anchor=anchor,
            at_reading_order=in_prose,
            piece=piece,
            merged_from=reg.merged_from,
        )

    def _regions_in_shipped_chart_picture(
        self, state: DocumentState, page_num: int, body: str, doc_dir: Path, page, regions
    ) -> tuple[set[int], str]:
        """#1407: the uncovered regions a shipped whole-page chart picture already shows.

        Returns ``(1-based region indices, the picture's ref)``, or ``(set(), "")`` when
        nothing may be suppressed. Never raises: any doubt keeps every region.

        The chart lane's whole-page picture (``chart_page_N.png``) has NO box of its own: it
        is the page. Containment in the picture is therefore true of every region and decides
        nothing, so two things are asked instead, and both must hold.

        1. The picture really ships and really carries the ``figure_text=UNKNOWN`` mark: the
           lane's ``visual_values_not_transcribed`` event (the event that mark is keyed on,
           ``verdict._chart_values_outcome``) names this ref with ``png_saved``, the ref is in
           the body being decorated, and the PNG is on disk. A failed render has no ref and
           lands here as "keep everything".
        2. The region lies wholly inside a detected chart region of the page
           (``chart_region_bboxes``: a drawing cluster with chart marks, grown by the page's
           own row gap so its axis labels fall inside). That is what makes it one of the
           chart's own labels. Drawn text elsewhere on the page -- a page title, a note under
           a panel, a source line -- is in the picture too, but it is not what the mark tells
           the reader was left untranscribed, so it keeps its crop and its reading.

        The crop route (#1053, ``![figure N]`` crops) and the chart-region crops of the other
        lanes are deliberately not handled: on the 156-document Fed run they account for 1 of
        7,863 fragments (docs/log/2026-11-25_1407_chart_label_crops.md).
        """
        try:
            from socr.core.text_coverage import regions_inside_boxes
            from socr.tables.reconstruct import chart_region_bboxes

            match = re.search(rf"!\[Chart page {page_num}\]\(([^)\n]+)\)", body)
            if match is None:
                return set(), ""
            ref = match.group(0)
            marked = any(
                ev.page_num == page_num
                and ev.kind == VISUAL_VALUES_NOT_TRANSCRIBED_KIND
                and bool((ev.data or {}).get("png_saved"))
                and (ev.data or {}).get("png_path") == ref
                for ev in state.events
            )
            if not marked or not (doc_dir / match.group(1)).is_file():
                return set(), ""
            boxes = [tuple(box) for box in chart_region_bboxes(page)]
            return set(regions_inside_boxes(list(regions), boxes)), ref
        except Exception as exc:
            logger.debug("text coverage: chart-picture check failed p%d: %s", page_num, exc)
            return set(), ""

    def _apply_text_coverage(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
        output_dir: Path,
    ) -> None:
        """Demote a trusted-native page and attach region PNGs + the visible mark."""
        if not self.config.check_text_coverage:
            return
        bo = ps.best_output
        if bo is None:
            if ps.text_ink_unread:
                ps.text_ink_unread = False
                ps.text_coverage_unknown = True
                ps.text_coverage_verdict = "unknown"
                ps.text_ink_fully_accounted = False
            return
        if not (bo.engine or "").startswith(("native", "chart_asset")):
            return
        from ocr_output_contract import doc_dir_for, relative_key
        from socr.core.audit_log import AuditEvent
        from socr.core.pdf import open_pdf
        from socr.core.text_coverage import (
            crop_box,
            render_region_png,
            uncovered_text_marker,
            uncovered_text_marker_no_image,
            uncovered_text_png_name,
        )
        from socr.core.text_recovery import insert_after_anchor

        if ps.text_coverage_unknown:
            no_img = uncovered_text_marker_no_image(page_num)
            body = bo.text or ""
            extra = None
            if uncovered_text_marker(page_num) not in body and no_img not in body:
                extra = body.rstrip() + "\n\n" + no_img + "\n"
            self._coverage_stamp_winner(ps, bo, FailureMode.TEXT_COVERAGE_UNKNOWN, extra)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="text_coverage_unknown",
                    engine=bo.engine or "native",
                    detail="text-coverage check could not run or decide; page is not SUCCESS",
                )
            )
            return
        if not ps.text_ink_unread:
            return
        cov = getattr(self, "_text_coverage_pages", {}).get(page_num)
        kept = list(cov.kept) if cov is not None else []
        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        fig_dir = doc_dir / "figures"
        recoveries: list[_RegionRecovery] = []
        in_chart_picture: set[int] = set()
        chart_picture_ref = ""
        prior = _prior_recoveries(bo.text or "", page_num, kept)
        self._recovery_budget = self._uncovered_text_budget(state, page_num, kept)
        try:
            with open_pdf(str(state.handle.path)) as doc:
                page = doc[page_num - 1]
                try:
                    ask = self._uncovered_text_ask()
                except Exception as exc:
                    # Building the reader must never cost the page its verdict:
                    # this outer try maps a failure to text_coverage_unknown,
                    # and "no reader" is step 1, not "could not decide".
                    logger.debug("text recovery: reader unavailable p%d: %s", page_num, exc)

                    def ask(_path, _prompt):
                        return None

                in_chart_picture, chart_picture_ref = self._regions_in_shipped_chart_picture(
                    state, page_num, bo.text or "", doc_dir, page, kept
                )
                for i, reg in enumerate(kept, start=1):
                    if i in in_chart_picture:
                        # #1407: one of the chart's own labels, on a page whose chart
                        # already ships as a picture under ``figure_text=UNKNOWN``. No
                        # crop, no read, no line. The surviving regions keep their
                        # original numbers, so a file name never changes meaning.
                        continue
                    dest = fig_dir / uncovered_text_png_name(page_num, i)
                    # The picture that SHIPS: unmasked, so a reader sees the
                    # whole figure exactly as the page draws it.
                    render_region_png(page, crop_box(reg), dest)
                    recoveries.append(
                        self._recover_one_region(
                            state, page_num, page, reg, i, dest, ask, already=prior.get(i)
                        )
                    )
        except Exception as exc:
            logger.debug("text coverage: crop save failed p%d: %s", page_num, exc)
            ps.text_ink_unread = False
            ps.text_coverage_unknown = True
            ps.text_coverage_verdict = "unknown"
            ps.text_ink_fully_accounted = False
            no_img = uncovered_text_marker_no_image(page_num)
            body = bo.text or ""
            extra = None
            if uncovered_text_marker(page_num) not in body and no_img not in body:
                extra = body.rstrip() + "\n\n" + no_img + "\n"
            self._coverage_stamp_winner(ps, bo, FailureMode.TEXT_COVERAGE_UNKNOWN, extra)
            return
        body = (bo.text or "").rstrip()
        # Round 4, item 8: a second apply must change nothing. The page mark and
        # the tail pieces were appended unconditionally, so re-running the phase
        # duplicated both. Anything this method already wrote is stripped first,
        # and then written again from the current regions -- re-deriving rather
        # than detecting makes the result independent of how often it ran.
        body = _strip_coverage_decoration(body, page_num)
        tail: list[str] = []
        placed_any = False
        for rec in recoveries:
            if rec.piece is None:
                tail.append(rec.image_ref)
                continue
            if rec.at_reading_order:
                body, ok = insert_after_anchor(body, rec.anchor, rec.piece)
                if ok:
                    placed_any = True
                    continue
            tail.append(rec.piece)
        # One page mark, step 1's. It must never say "recovered" as if the
        # words had been checked (owner ruling 2026-10-14).
        mark = uncovered_text_marker(page_num)
        # Item J: with NO reading anywhere, every tail entry is a bare picture
        # link and step 1 joined those with a single newline. Recovered parts
        # are paragraphs and need the blank line. Matching step 1 exactly when
        # step 2 produced nothing is what makes "no reader is exactly step 1"
        # a true statement rather than a nearly-true one.
        # Item J: with NO reading anywhere, every tail entry is a bare picture
        # link and step 1 joined those with a single newline, so the page is
        # byte-identical to main. Round 6 item 3: that joiner is ONLY correct
        # when every entry really is a bare link; a recovered block is a
        # paragraph and needs the blank line.
        nothing_recovered = all(r.piece is None for r in recoveries)
        joiner = "\n" if nothing_recovered else "\n\n"
        extra = mark if not tail else mark + "\n\n" + joiner.join(tail)
        new_text = body + "\n\n" + extra + "\n"
        self._coverage_stamp_winner(ps, bo, FailureMode.TEXT_INK_UNREAD, new_text)
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="text_ink_unread",
                engine=bo.engine or "native",
                detail="text-like ink with no visible text layer; native prose kept; regions saved",
                data={
                    "n_regions": len(kept),
                    "merged_from": [r.merged_from for r in kept],
                    "recovered": sum(1 for r in recoveries if r.piece is not None),
                    "placed_in_prose": placed_any,
                    "suppressed_repeat": getattr(cov, "suppressed_repeat", 0) if cov else 0,
                    "suppressed_furniture": getattr(cov, "suppressed_furniture", 0) if cov else 0,
                    "in_chart_picture": len(in_chart_picture),
                },
            )
        )
        if in_chart_picture:
            # #1407: a region left out is recorded, never just dropped.
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="uncovered_text_in_chart_picture",
                    engine=bo.engine or "native",
                    detail=(
                        f"{len(in_chart_picture)} of {len(kept)} uncovered region(s) lie inside "
                        "a chart region of this page, whose chart already ships as a picture "
                        "marked figure_text=UNKNOWN; they were not cropped or read again"
                    ),
                    data={
                        "suppressed": len(in_chart_picture),
                        "regions": sorted(in_chart_picture),
                        "kept": len(kept) - len(in_chart_picture),
                        "picture": chart_picture_ref,
                    },
                )
            )

    def _retry_empty_answers(
        self,
        state: DocumentState,
        engine,
        run_config: PipelineConfig,
        page_outputs: list[PageOutput],
        remaining_timeout_sec: float | None,
    ) -> list[PageOutput]:
        """Repeat, once, every call whose answer came back empty; count each empty answer.

        An empty answer is a failed call (``FailureMode.EMPTY_RESPONSE``), not a reading
        of the page, so it gets the second try a transient failure deserves. The second
        call shares the first call's deadline: with no time left it is not made, so a
        retry can never push the call past the bound ``route_page`` reports as a timeout.
        """
        from socr.core.audit_log import PROVIDER_EMPTY_RESPONSE_KIND, AuditEvent

        empty = [
            po.page_num for po in page_outputs if po.failure_mode is FailureMode.EMPTY_RESPONSE
        ]
        if not empty:
            return page_outputs
        is_gemini = engine.name == "gemini"
        retry_pages = [
            pn for pn in empty if not (is_gemini and pn in self._gemini_empty_retry_used)
        ]
        can_retry = remaining_timeout_sec is None or remaining_timeout_sec > 0
        retried: dict[int, PageOutput] = {}
        if can_retry and retry_pages:
            logger.warning(
                "%s returned an empty answer for page(s) %s; retrying once",
                engine.name,
                retry_pages,
            )
            if is_gemini:
                self._gemini_empty_retry_used.update(retry_pages)
            retried = {
                po.page_num: po
                for po in engine.process_pages(
                    pdf_path=state.handle.path,
                    page_nums=retry_pages,
                    config=run_config,
                    dpi=run_config.render_dpi,
                    subprocess_timeout=remaining_timeout_sec,
                )
            }
        if is_gemini:
            for pn in empty:
                if pn not in self._gemini_empty_retry_used and (
                    pn not in retry_pages or not can_retry
                ):
                    self._gemini_empty_retry_used.add(pn)
        for page_num in empty:
            second = retried.get(page_num)
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=PROVIDER_EMPTY_RESPONSE_KIND,
                    engine=engine.name,
                    detail=(
                        f"{engine.name} answered page {page_num} with no text; "
                        + (
                            "retried once"
                            if can_retry
                            else "not retried: the call's deadline had passed"
                        )
                    ),
                    data={"retried": can_retry, "attempt": 1},
                )
            )
            if second is not None and second.failure_mode is FailureMode.EMPTY_RESPONSE:
                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind=PROVIDER_EMPTY_RESPONSE_KIND,
                        engine=engine.name,
                        detail=f"{engine.name} answered page {page_num} with no text again",
                        data={"retried": False, "attempt": 2},
                    )
                )
            if not self.config.quiet:
                outcome = (
                    "no retry (deadline passed)"
                    if second is None
                    else "retry: " + ("ok" if second.status == PageStatus.SUCCESS else "failed")
                )
                console.print(
                    f"  [yellow]p{page_num}: {engine.name} empty answer; {outcome}[/yellow]"
                )
        merged = [retried.get(po.page_num, po) for po in page_outputs]
        if is_gemini:
            for po in merged:
                if po.failure_mode is FailureMode.EMPTY_RESPONSE:
                    self._gemini_empty_exhausted_pages.add(po.page_num)
        return merged

    def _stop_recovery_for_document(self, state, page_num: int) -> None:
        """A slow crop read turns RECOVERY off for this document, nothing more.

        Round 6 BLOCKER. This used to arm the ladder's cascade halt, so ONE read
        that took its full deadline ended the document and every later page
        shipped ``not_processed_after_halt`` -- on main a native document never
        halts at all. The causes are mundane (a cold model load, a repetition
        runaway, a stray fail-fast from the shared outstanding-call label), and
        none of them is a reason to stop reading a page's own native text.

        The original purpose -- not firing call after call into a stuck GPU --
        still holds: no further crop is read in this document. The remaining
        regions ship exactly as step 1 left them, picture and mark, their pages
        stay WARNING, and processing continues. A page that genuinely needs the
        VLM still goes through the ladder's own halt.
        """
        from socr.core.audit_log import AuditEvent

        if self._recovery_backend_wedged:
            return
        self._recovery_backend_wedged = True
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="uncovered_text_reader_stopped",
                engine="ollama-figure",
                detail=(
                    f"crop reader timed out on p{page_num}; word recovery is off for the "
                    "rest of this document and the remaining regions ship as pictures"
                ),
                data={"page": page_num},
            )
        )
        if not self.config.quiet:
            console.print(
                f"  [yellow]p{page_num}: crop reader timed out; word recovery off for "
                "the rest of this document[/yellow]"
            )

    def _uncovered_text_budget(self, state, page_num, regions):
        """A total wall-clock budget for ONE page's crop reads (#1050 step 2, item H).

        Each region is one model call, exactly as each rung is one call in the
        table ladder, so the page's cap is derived with the SAME function the
        ladder uses (``_page_ladder_budget_sec``) rather than from a new number.
        A page of 23 chart labels could otherwise hold the run for as long as
        23 per-call deadlines allow.

        Once spent, the remaining regions are skipped and ship exactly as step
        1 left them: picture and mark, no text.
        """
        from socr.core.audit_log import AuditEvent
        from socr.judge.ladder_budget import PageLadderBudget

        def _exhausted(message: str) -> None:
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="uncovered_text_budget_exhausted",
                    engine="ollama-figure",
                    detail=message,
                )
            )
            if not self.config.quiet:
                console.print(f"  [yellow]p{page_num}: {message}[/yellow]")

        # Item D: the TOTAL reader time on the page, not a per-region
        # allowance. ``_page_ladder_budget_sec([])`` is the page budget with no
        # rungs -- the same number the table ladder uses for a page -- so the
        # cap does not grow with the region count. Multiplying by the regions
        # gave 23 labels 46 minutes, which is not a bound.
        return PageLadderBudget(self._page_ladder_budget_sec([]), on_exhausted=_exhausted)

    def _agentic_blank_page(self, state: DocumentState, page_num: int, ps: PageState) -> None:
        """Ship a blank page as SUCCESS with the house marker; no model, no error."""
        from socr.core.audit_log import AuditEvent
        from socr.core.blank_page import blank_page_marker

        ps.is_blank = True
        out = PageOutput(
            page_num=page_num,
            text=blank_page_marker(),
            status=PageStatus.SUCCESS,
            engine="blank",
            audit_passed=True,
            failure_mode=FailureMode.NONE,
            cost_usd=0.0,
        )
        ps.attempts.append(out)
        ps.best_output = out
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="blank_page",
                engine="blank",
                detail="no text layer and no ink; shipped empty, no model",
            )
        )
        if not self.config.quiet:
            console.print(f"  p{page_num}: [cyan]blank page[/cyan] (no model)")
