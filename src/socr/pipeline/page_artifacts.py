"""Page artifacts, fragment/markdown/metadata writers, and native/resume helper mixin.

W4-05 (T2b): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from socr.core.config import EngineType
from socr.core.document import DocumentHandle
from socr.core.manifest import (
    rollup_page_timings,
    text_coverage_unknown_suspect,
    text_ink_unread_suspect,
)
from socr.core.normalizer import OutputNormalizer
from socr.core.result import (
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState
from socr.pipeline._console import console
from socr.pipeline._shared import _LatchedDocMetadata, logger
from socr.pipeline.resume_policy import _is_document_failed_stub
from socr.pipeline.run_identity import _warn_inert_config

if TYPE_CHECKING:
    from socr.core.born_digital import BornDigitalDetector, DocumentAssessment
    from socr.core.config import PipelineConfig
    from socr.core.manifest import FinalizedPageRecord
    from socr.core.state import PageState


class PageArtifactsMixin:
    """Output root, fragments, metadata, markdown, resume latches, and native page helpers."""

    if TYPE_CHECKING:
        config: PipelineConfig
        _last_assessment: DocumentAssessment | None
        _scan_root: Path | None
        _warned_inert_config: bool
        _warned_unservable_engines: bool
        bd_detector: BornDigitalDetector

        def _cache_boxless_table_words(self, state: DocumentState, assessment: Any) -> None: ...

        def _emit_native_table_structure_events(self, state: Any, assessment: Any) -> None: ...

        def _emit_tr3_detection_events(self, state: DocumentState, assessment: Any) -> None: ...

        @staticmethod
        def _label_unverified_pages(records: list[Any]) -> list[int]: ...

        @staticmethod
        def _ditto_unresolved_pages(records: list[Any]) -> list[int]: ...

        _source_url_cache: dict[str, Any]
        ran_without: Any

        def _guard_fabricated_image_refs(
            self,
            state: DocumentState,
            page_num: int,
            page_out: PageOutput,
            doc_dir: Path | None,
        ) -> None: ...
        def _maths_backend_label(self) -> str: ...
        def _maths_wire_model(self, lane_model: str) -> str: ...
        def _run_fingerprint(self) -> str: ...
        @staticmethod
        def _shipped_blank_pages(*args: Any, **kwargs: Any) -> Any: ...

    def _resolve_output_root(self, input_path: Path, output_dir: Path | None) -> Path:
        """Resolve the output root per the canon.

        An explicit ``output_dir`` (``-o``) is used verbatim. A non-default
        ``config.output_dir`` (anything the user set away from the legacy
        ``Path('output')`` sentinel) is also honored verbatim. Otherwise the
        canon default ``<input-parent>/ocr/`` is computed via the contract's
        :func:`resolve_output_root` rather than the legacy ``output`` folder.
        """
        from ocr_output_contract import resolve_output_root

        if output_dir is not None:
            return Path(output_dir)
        configured = self.config.output_dir
        if configured is not None and Path(configured) != Path("output"):
            return Path(configured)
        return resolve_output_root(Path(input_path))

    def _equation_lane_retry_blocks_resume(self) -> bool:
        """Whether a recorded P4-R pending retry should refuse a document skip.

        Only when the lane could actually act on the retry: it is enabled and
        this is an agentic run. With the lane switched off, a marker left by an
        earlier run is inert history and must not force endless reprocessing.
        """
        return bool(self.config.equation_region_lane and self.config.agentic)

    def _prior_halt_latch(self, pdf_path: Path, out_dir: Path) -> bool:
        """GH-1001: did the previous run in THIS output dir leave ``halt_retry_pending``?

        Read from the root index at the start of the run, before
        ``_invalidate_root_entry_for_rerun`` overwrites the entry. Never cached: it is
        handed to the run's ``DocumentState``. A missing or unreadable entry is False.
        """
        try:
            from ocr_output_contract import RootIndex, relative_key

            scan_root = self._scan_root or pdf_path.parent
            entry = RootIndex(out_dir).files.get(relative_key(pdf_path, scan_root))
            return bool(entry) and entry.get("halt_retry_pending") is True
        except Exception:
            return False

    def _engine_determinants(self, engine_type: EngineType) -> dict[str, str | None]:
        """Resolved ``{model, backend, task}`` for an engine, never raising.

        Used to fold the model/backend/task of every configured engine that can
        contribute text -- the primary, the local engine, and each member of
        ``enabled_engines`` (the agentic ladder is built from those) -- into the
        run fingerprint. A swap of a secondary engine's model/task/backend
        changes the saved output (the orchestrator routes pages to it), so it
        must invalidate the resume cache just like a primary-engine swap.
        Degrades to the engine name on any error so fingerprinting never breaks
        a run.

        The FALLBACK chain is no longer among the sources (GH-525): the
        ``fallback_chain`` field is not read for routing, so changing it alone
        cannot select a provider. That is narrower than "its members cannot
        contribute" (cubic P3 on #532) -- a member enabled independently still
        can, and is fingerprinted through ``enabled_engines``.
        """
        from socr.engines.registry import get_engine

        try:
            engine = get_engine(engine_type)
            backend, task = engine.fingerprint_determinants(self.config)
            return {
                "model": engine.resolved_model_version(self.config),
                "backend": backend or "socr",
                "task": task,
            }
        except Exception:
            return {"model": str(engine_type.value), "backend": "socr", "task": None}

    def _sanitize_agentic_page_image_refs(
        self,
        state: DocumentState,
        page_num: int,
        page_out: PageOutput,
        doc_dir: Path,
    ) -> None:
        """Strip VLM sentinel / phantom image refs before provisional flush.

        PNG extraction and inline embedding remain in the assemble-time
        ``_describe_and_embed_figures`` phase (PP-4 / PP-5 ``:pre-figures``
        contract).  This hook only cleans page text so dead ``image-url`` /
        ``image.png`` placeholders never reach fragments or the stitched body.
        """
        normalizer = OutputNormalizer()
        text = page_out.text or ""
        if not text.strip():
            return

        had_vlm_placeholders = normalizer.text_has_vlm_image_placeholders(text)
        text = normalizer.strip_phantom_images(text, output_dir=doc_dir)

        figures_disabled = not (self.config.save_figures or self.config.describe_figures)
        if had_vlm_placeholders and figures_disabled:
            ps = state.pages.get(page_num)
            if ps and (ps.has_figures or ps.has_tables):
                from socr.core.audit_log import AuditEvent

                state.events.append(
                    AuditEvent(
                        page_num=page_num,
                        kind="figure_placeholder_unresolved",
                        engine="",
                        detail=(
                            "VLM image placeholder stripped; figure extraction disabled "
                            "(save_figures=False)"
                        ),
                    )
                )

        page_out.text = text

        # GH-225: provenance gate.  strip_phantom_images cannot adjudicate an
        # absolute URL — it has no view of the source — so a fabricated
        # ``![](https://i.imgur.com/…)`` survives it and every other gate,
        # because a hyperlink is text.  This is the one FABRICATION check in a
        # pipeline whose other gates all check for loss, so it runs on the same
        # seam, before the provisional flush, and demotes the page.
        self._guard_fabricated_image_refs(state, page_num, page_out, doc_dir)

    def _source_url_index(self, state: DocumentState) -> frozenset[str]:
        """Per-document cache of the source PDF's own URLs (GH-225).

        Indexing walks every page's link annotations and text layer, so it is
        computed once per document rather than once per page.  Keyed by the
        resolved input path so a batch run does not reuse one document's index
        for the next.
        """
        from socr.core.url_provenance import source_url_index

        key = str(state.handle.path)
        cached = getattr(self, "_source_url_cache", None)
        if cached is None:
            cached = {}
            self._source_url_cache = cached
        if key not in cached:
            cached[key] = source_url_index(state.handle.path)
        return cached[key]

    def _agentic_no_provider_page(self, page_num: int, ps: PageState) -> None:
        """Stamp a page that had no OCR provider available.

        R2 (behaviour-identical extraction): verbatim the
        ``elif page_num in no_ocr_provider_pages:`` branch of ``_phase_agentic``'s
        page loop. Born-digital fallbacks were already materialized during
        provider setup; a scan has no native text, so the missing provider is
        made explicit here rather than left silent.

        Reads no doc-scoped loop state and does not touch ``state``.
        """
        # Born-digital fallbacks were materialized during provider setup.
        # A scan has no native text, so make the missing provider explicit.
        if ps.best_output is None:
            from socr.core.manifest import page_failed_marker

            unavailable = PageOutput(
                page_num=page_num,
                text=page_failed_marker(page_num),
                status=PageStatus.ERROR,
                engine="",
                failure_mode=FailureMode.MODEL_UNAVAILABLE,
                error="no OCR providers available",
                audit_passed=False,
            )
            ps.attempts.append(unavailable)
            ps.best_output = unavailable

    def _agentic_native_page(
        self,
        state: DocumentState,
        page_num: int,
        ps: PageState,
    ) -> None:
        """Finalize a trusted-native page inside the fused agentic loop.

        R1 (behaviour-identical extraction): this is verbatim the
        ``elif is_native:`` branch of ``_phase_agentic``'s page loop. It reads
        no doc-scoped loop state -- only ``self.config``, ``state``, ``page_num``
        and ``ps`` -- which is why it is the first slice of the decomposition
        (see ``docs/log/2026-08-23_orchestrator-seams.md`` section 5).

        Effects are mutations on objects passed in: appends the native
        ``PageOutput`` to ``ps.attempts``, sets ``ps.best_output``, and appends
        up to three audit events (#136 encoding hygiene, #217 unrecovered
        symbol glyphs, GH-64 unreconstructed table structure) to
        ``state.events``. The #92 unmapped-math-glyph record moved to
        outcome-time accounting in ``_phase_assemble`` (#165).
        """
        # Tier 1: born-digital trusted native text — free, no OCR.
        # GH-151 TICKET-B1 / GH-200 / #211: a page reaches here
        # carrying a table-distrust flag only via --native-only (the
        # non-native-only ``is_native`` predicate already excludes
        # has_tables pages). Demote instead of shipping SUCCESS: this
        # is the no-reroute honouring of the flag, no extra OCR
        # attempt is triggered here.
        native_table_distrusted = bool(
            (self.config.native_only and ps.native_table_unverifiable)
            or getattr(ps, "native_table_structure_defective", False)
            or getattr(ps, "native_table_emission_defect", "")
            or getattr(ps, "native_table_header_unattributed", False)
        )
        native_out = PageOutput(
            page_num=page_num,
            text=ps.native_text,
            status=(PageStatus.WARNING if native_table_distrusted else PageStatus.SUCCESS),
            engine="native",
            audit_passed=not native_table_distrusted,
            failure_mode=(
                FailureMode.NATIVE_TABLE_STRUCTURE_FAILED
                if native_table_distrusted
                else FailureMode.NONE
            ),
            cost_usd=0.0,
        )
        ps.attempts.append(native_out)
        ps.best_output = native_out

        # #92 / #165: the unmapped-math-glyph (PUA / weak ToUnicode) record used
        # to be emitted HERE, suppressed whenever ``--detect-equations`` and
        # ``--recover-clean-equations`` were both set. That gate answered a
        # question about the run's CONFIGURATION, and the only durable signal of
        # lost mathematics could therefore be silenced by two flags that had not
        # recovered a single glyph. It was also premature: this native branch
        # runs before the region lanes, so a page later recovered in full still
        # carried the warning.
        #
        # The record now follows the OUTCOME instead, and is raised once per
        # affected page from ``_phase_assemble`` against the bytes that actually
        # ship (see ``socr.math.accounting``). Nothing is emitted here.

        # #136: the text layer showed cosmetic encoding corruption (lost
        # spaces, fused words) in the flag band. The page ships SUCCESS —
        # the content is sound and a reader recovers "JournalofFinance" —
        # but the mark must reach something that ships. Before this, the
        # detector's "marked suspect so it is never silently relied on"
        # went only into PageAssessment.notes, which nothing in the
        # pipeline reads. Digit corruption never reaches here; it is
        # routed to OCR at detection.
        if getattr(ps, "has_encoding_hygiene_suspect", False):
            from socr.core.audit_log import AuditEvent

            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="native_encoding_hygiene_suspect",
                    engine="native",
                    detail=(
                        "born-digital native text shipped from a suspect text layer "
                        "(mid-word capitals / run-on tokens from dropped inter-word "
                        "spaces); content is trusted, spacing is not"
                    ),
                    data={"class": "hygiene"},
                )
            )

        # #217: the page's symbol font had no ToUnicode map and at least
        # one glyph it draws has no verified recovery, so those
        # characters are still the wrong ones. Unlike the hygiene class
        # above, this class CAN corrupt a digit or an operator -- an
        # unrecovered minus is a sign flip, a negative coefficient
        # shipping as a large positive one -- so it must be visible on
        # the page's own audit trail and not only in a log line.
        if getattr(ps, "has_unrecovered_symbol_glyphs", False):
            from socr.core.audit_log import AuditEvent

            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="native_unrecovered_symbol_glyphs",
                    engine="native",
                    detail=(
                        "born-digital native text shipped from a symbol font with no "
                        "ToUnicode map; some drawn glyphs have no verified recovery "
                        "and remain whatever the extractor produced (a minus can read "
                        "as a digit, flipping a coefficient's sign)"
                    ),
                    data={"class": "symbol_glyph"},
                )
            )

        # GH-64: PP-6 narrowed table routing to the lane-cooccupancy gate
        # (has_numeric_columns, >= 3 co-occupied numeric lanes per row), which
        # structurally cannot reach a 2-column borderless label|value table --
        # one numeric lane per row. The pre-PP-6 heuristic
        # (_detect_columnar_numbers, restored as an audit-only predicate in
        # born_digital.py) still recognises that shape. Report only -- never
        # demotes status, same as the two audit events above; unlike them, no
        # trigger-rate has been measured for this signal (see docs/log/2026-09-16_64.md).
        if getattr(ps, "possible_table_structure_not_reconstructed", False):
            from socr.core.audit_log import AuditEvent

            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind="possible_table_structure_not_reconstructed",
                    engine="native",
                    detail=(
                        "page has the shape of a borderless label|value table (>=15 "
                        "single-token lines, >50% of non-empty lines) but did not route "
                        "to table handling -- has_numeric_columns requires >=3 "
                        "co-occupied numeric lanes per row and a 2-column table has one; "
                        "grid structure not reconstructed, native prose shipped instead"
                    ),
                    data={"class": "table_structure"},
                )
            )

    def _fingerprint_inputs(
        self, state: DocumentState
    ) -> dict[str, tuple[str, str, str | None, str | None]]:
        """Resolve ``{engine: (model, backend, task, prompt)}`` for the manifest.

        For every engine that produced output on this doc, ask the engine
        adapter for its RESOLVED model id and ``(backend, task)`` determinants
        from the live config (not the hardcoded ``model_version`` literal). This
        is what makes the manifest fingerprint actually invalidate on model /
        backend / task drift, uniformly across the configurable-model engines.
        socr does not own the OCR prompt (the sibling CLIs do, selected via
        ``--task``), so ``prompt`` is the task selector's effect, left ``None``.
        """
        from socr.core.config import EngineType
        from socr.engines.registry import get_engine

        inputs: dict[str, tuple[str, str, str | None, str | None]] = {}
        has_native_math = any(
            {"native", "math"}
            <= {
                part.strip()
                for part in str(run.engine).replace(",", "+").split("+")
                if part.strip()
            }
            for run in state.engine_runs
        )
        if has_native_math:
            from socr.math.recover import CORRUPT_MATH_PROMPT

            inputs["native+math"] = (
                self._maths_wire_model(self.config.math_model),
                self._maths_backend_label(),
                None,
                CORRUPT_MATH_PROMPT,
            )
        names: set[str] = set()
        for run in state.engine_runs:
            for part in str(run.engine).replace("+", ",").split(","):
                part = part.strip()
                if part and part != "native":
                    # Historical manifests may label a run consensus(<engine>).
                    # Strip that compatibility wrapper to the underlying engine
                    # so cached manifests remain replayable after consensus was
                    # removed from the active pipeline.
                    if part.startswith("consensus(") and part.endswith(")"):
                        part = part[len("consensus(") : -1]
                    names.add(part)
        for name in names:
            try:
                engine = get_engine(EngineType(name))
            except (ValueError, KeyError):
                continue
            backend, task = engine.fingerprint_determinants(self.config)
            inputs[name] = (
                engine.resolved_model_version(self.config),
                backend,
                task,
                None,
            )
        return inputs

    def _sparse_page_ok(self, page_num: int) -> bool:
        """Whether low word count is expected on this page.

        Derived from the page itself, not an absolute threshold: a
        BORN-DIGITAL page whose own text layer carries fewer words than the
        audit minimum is legitimately sparse — demanding 50 words of OCR
        from a 24-word source page is how good sparse pages used to escalate
        straight to paid engines.

        Deliberately narrow (issue #39 review): ``has_figures`` alone does
        NOT qualify — a dense page that merely contains an image must keep
        the full gate, and scanned pages (whose text-layer word counts are
        junk) never earn leniency from this.

        Offline cascade replay uses the wider ``sparse_paid_escalation_ok`` helper in
        ``cascade_policy``; this hook feeds only the heuristic page judge.
        """
        from socr.routing.cascade_policy import heuristic_sparse_page_ok

        assessment = self._last_assessment
        if not assessment:
            return False
        pa = next((p for p in assessment.pages if p.page_num == page_num), None)
        return heuristic_sparse_page_ok(pa, audit_min_words=self.config.audit_min_words)

    def _page_fragment_path(self, output_dir: Path, state: DocumentState, page_num: int) -> Path:
        """Canonical path for a per-page markdown fragment: ``pages/NNN.md``.

        Zero-padded to five digits so lexicographic order == page order for any
        document up to 99 999 pages.
        """
        from ocr_output_contract import doc_dir_for, relative_key

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        return doc_dir / "pages" / f"{page_num:05d}.md"

    def _flush_page_fragment(
        self,
        state: DocumentState,
        page_num: int,
        text: str,
        output_dir: Path,
    ) -> Path:
        """Write body-only canonical page text to ``pages/NNN.md`` atomically.

        The fragment contains ONLY the body text — no ``## Page N`` header.
        ``_stitch_fragments`` re-adds headers via ``assemble_pages`` so the
        stitched output is byte-identical to the in-memory ``_canonical_body``.

        Atomic: writes to ``.md.tmp`` then renames so a mid-write crash never
        leaves a truncated fragment that a future stitch would silently include.
        """
        frag_path = self._page_fragment_path(output_dir, state, page_num)
        frag_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = frag_path.with_suffix(".md.tmp")
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.rename(frag_path)
        return frag_path

    def _rewrite_all_fragments(
        self,
        state: DocumentState,
        output_dir: Path,
        final_text: str,
        records: list[FinalizedPageRecord] | None = None,
    ) -> bool:
        """Rewrite every per-page fragment from the FINAL assembled text.

        This is the single authoritative fragment-write pass, called AFTER
        ``strip_phantom_images`` AND AFTER the figure phase, so every
        ``pages/NNN.md`` file contains exactly the body that appears in the
        saved ``.md`` (post-strip, post-inline-figures).

        The earlier PP-1 flush writes raw (pre-strip) fragments for the
        byte-identity verification check.  This pass supersedes those files so
        that ``_stitch_fragments`` == ``final_text`` is guaranteed for every
        page — whether or not the page has figures, and whether or not the page
        carried phantom image references.

        Returns ``True`` when every fragment was written cleanly, ``False`` on
        any error so assemble keeps page sidecars and document metadata
        provisional instead of stamping a diverged run terminal/completed.
        """
        from ocr_output_contract import split_native_pages

        if records is not None:
            page_bodies = [rec.output.text for rec in records]
        else:
            page_bodies = split_native_pages(final_text)
        if not page_bodies:
            return True

        try:
            for idx, body in enumerate(page_bodies):
                page_num = idx + 1
                frag_path = self._page_fragment_path(output_dir, state, page_num)
                frag_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = frag_path.with_suffix(".md.tmp")
                tmp_path.write_text(body, encoding="utf-8")
                tmp_path.replace(frag_path)
            return True
        except Exception as exc:
            logger.warning(
                "PP-4 [%s]: authoritative fragment rewrite failed (%s); "
                "fragments may diverge from final .md",
                state.handle.path.name,
                exc,
            )
            return False

    def _stitch_fragments(self, state: DocumentState, output_dir: Path) -> str:
        """Reconstruct the document body from ``pages/NNN.md`` fragments.

        Reads every fragment in page order and joins them via the contract's
        ``assemble_pages`` with EXPLICIT page numbers, producing the canonical
        ``## Page N`` body.  The result is byte-identical to ``_canonical_body``
        when all fragments were written from the same ``canonical_page_texts``
        call.

        Falls back to an empty string when no fragments exist (should never
        happen after a successful flush pass, but defensively handled).
        """
        from ocr_output_contract import assemble_pages, doc_dir_for, relative_key

        scan_root = self._scan_root or state.handle.path.parent
        doc_dir = doc_dir_for(output_dir, relative_key(state.handle.path, scan_root))
        pages_dir = doc_dir / "pages"
        if not pages_dir.is_dir():
            return ""

        # Collect fragment files in lexicographic (== page) order.
        frag_files = sorted(pages_dir.glob("*.md"))
        if not frag_files:
            return ""

        texts: list[str] = []
        page_numbers: list[int] = []
        for frag_file in frag_files:
            try:
                page_num = int(frag_file.stem)
            except ValueError:
                logger.warning("stitch: ignoring non-numeric fragment %s", frag_file.name)
                continue
            texts.append(frag_file.read_text(encoding="utf-8"))
            page_numbers.append(page_num)

        if not texts:
            return ""
        return assemble_pages(texts, page_numbers=page_numbers)

    def _canonical_body(
        self, state: DocumentState, page_texts: list[str] | None = None
    ) -> tuple[str, bool]:
        """Assemble the document body with canonical ``## Page N`` headers.

        Replaces socr's legacy ``\\n\\n---\\n\\n`` join: the saved ``.md`` now
        carries one ``## Page N`` header per page (via the contract's
        ``assemble_pages``), so the contract's ``split_native_pages`` round-trips
        it and the manifest/replay is bit-consistent with the saved file.
        Validates the resulting marker count against ``handle.page_count`` and
        logs loudly on mismatch (the legacy ``---``-only or dropped-marker case)
        rather than silently corrupting the per-page structure.

        Returns ``(body, has_content)`` where ``has_content`` reflects whether
        any page carries real text — an all-empty document yields header-only
        markup, which must NOT count as content (else an empty doc would be
        recorded as success).
        """
        from ocr_output_contract import PAGE_MARKER_RE, assemble_pages

        from socr.core.manifest import canonical_page_texts, is_page_failed_marker

        texts = page_texts if page_texts is not None else canonical_page_texts(state)
        # Failure markers are honesty, not content: an all-failed document
        # must still be recorded as having produced nothing.
        has_content = any(t.strip() and not is_page_failed_marker(t) for t in texts)
        if not has_content:
            return "", False
        body = assemble_pages(texts)
        markers = len(PAGE_MARKER_RE.findall(body))
        if markers != state.handle.page_count:
            logger.warning(
                "assemble: produced %d '## Page N' marker(s) but the document has "
                "%d page(s); per-page structure may be incomplete",
                markers,
                state.handle.page_count,
            )
        return body, True

    def _write_document_failed_mark(self, pdf_path: Path, out_dir: Path, detail: str) -> bool:
        """Write ``<stem>.md`` = one ``[document failed: …]`` line. True if it landed.

        Uses the contract's own ``doc_dir_for`` / ``markdown_path_for``, so the file is at
        the exact path ``_write_metadata`` is about to record and a normal run would have
        used -- not a second convention that could drift from it.

        Non-fatal, like the metadata write beside it: a document that cannot be written to
        disk must still be REFUSED and recorded rather than crashing the batch. The return
        value is what keeps ``output_path`` honest -- it names the file only when the file
        is there.
        """
        from ocr_output_contract import doc_dir_for, markdown_path_for, relative_key

        try:
            scan_root = self._scan_root or pdf_path.parent
            rel_key = relative_key(pdf_path, scan_root)
            doc_dir = doc_dir_for(out_dir, rel_key)
            doc_dir.mkdir(parents=True, exist_ok=True)
            md_path = markdown_path_for(doc_dir, rel_key)
            if md_path.exists() and not _is_document_failed_stub(md_path):
                # NEVER destroy prior content. ``probe_page_loads`` can fail transiently --
                # a file being rewritten, a network mount hiccup -- and this path runs
                # before anything else looks at the input. Overwriting then replaced an
                # earlier successful run's real text with a one-line failure mark while its
                # ``pages/`` stayed on disk, so the document became a stale MIX: the meter
                # reports ``document_not_assembly``, and the text was gone until the next
                # run restored it. A window rather than a permanent loss, but silent, and
                # the loss was of the only copy in that directory.
                #
                # Refusing is the whole fix, and deliberately the smallest one. Writing the
                # stub alongside under another name would invent a second convention no
                # reader or tool knows, and reconciling the stale ``pages/`` is a larger
                # problem that PREDATES this change: the FAILED metadata record already
                # overwrites the earlier COMPLETED one here (#871), and that is not this
                # ticket's to redesign. The failure stays recorded in ``metadata.json``
                # exactly as before slice 2, and ``output_path`` stays empty, also as before.
                logger.warning(
                    "#1145: %s already holds text; the document-failed mark is NOT written "
                    "and the existing text is kept",
                    md_path,
                )
                return False
            # Two things in the detail can break the mark, and escaping only the first is
            # how the second got missed. ``]`` is the grammar's terminator: one in the
            # detail ends the mark early and the rest reads as prose. A NEWLINE is worse --
            # ``DOCUMENT_FAILED_MARK_RE`` excludes ``\r`` and ``\n``, so a multi-line
            # detail produces a file with no recognised mark in it at all, and the document
            # counts ``document_failed_unmarked`` exactly as it did before this change. The
            # detail interpolates a PyMuPDF error string, which socr does not author and
            # which is free to contain either.
            #
            # Flattened the way the page grammar flattens a reason
            # (``core/marks.clean_reason``): collapse all whitespace to single spaces, then
            # neutralise the terminator.
            flat = " ".join(detail.split()).replace("]", ")")
            md_path.write_text(f"[document failed: {flat}]\n", "utf-8")
            return True
        except OSError as exc:
            logger.debug("#1145: could not write the document mark for %s (%s)", pdf_path, exc)
            return False

    def _write_metadata(
        self,
        state: DocumentState,
        result: EngineResult,
        output_dir: Path,
        has_text: bool,
        provisional: bool = False,
        markdown_written: bool | None = None,
    ) -> None:
        """Write canonical per-doc + root-index ``metadata.json`` via the contract.

        Uses ``ocr-output-contract`` so socr's sidecars are byte-shape-identical
        to what the engine CLIs emit, keyed by the input-RELATIVE path (never the
        basename — two same-named PDFs in different dirs stay distinct). Both
        levels are kept in sync. Non-fatal: a metadata write must never lose OCR
        output.
        """
        from ocr_output_contract import (
            DocMetadata,
            RootIndex,
            Status,
            doc_dir_for,
            failure_checksum,
            markdown_path_for,
            relative_key,
            utc_timestamp,
        )

        try:
            pdf_path = state.handle.path
            scan_root = self._scan_root or pdf_path.parent
            rel_key = relative_key(pdf_path, scan_root)
            doc_dir = doc_dir_for(output_dir, rel_key)
            doc_dir.mkdir(parents=True, exist_ok=True)
            md_path = markdown_path_for(doc_dir, rel_key)

            if result.status == DocumentStatus.SUCCESS:
                status = Status.COMPLETED
            elif has_text:
                status = Status.PARTIAL
            else:
                status = Status.FAILED
            # Pre-figures record: never COMPLETED (figures pending), and
            # fingerprint-suffixed below so the resume gate cannot match it.
            if provisional and status == Status.COMPLETED:
                status = Status.PARTIAL

            # failure_checksum (round-3): the real sha256 digest if the input is
            # readable, else the contract's UNREADABLE_CHECKSUM sentinel
            # (``sha256:0...0``). This keeps a FAILED/unreadable record schema-
            # conformant (the conformance harness rejects a ``""`` / non-
            # ``sha256:`` checksum) AND never matches on resume (the sentinel or a
            # changed digest forces reprocess), all without raising and losing the
            # metadata record (SYS-02).
            meta = DocMetadata(
                status=status,
                checksum=failure_checksum(pdf_path),
                model=result.engine or "none",
                backend="socr",
                processing_time=result.processing_time,
                timestamp=utc_timestamp(),
                # #1145 slice 2: ``has_text`` decides the STATUS; whether a markdown file
                # exists is a separate question, and the unreadable-input refusal is the one
                # caller for which the two differ -- it writes a one-line document mark and
                # has no text at all. Defaulting to ``has_text`` leaves every other caller's
                # behaviour byte-identical.
                output_path=str(md_path)
                if (has_text if markdown_written is None else markdown_written)
                else "",
                pages=state.handle.page_count,
                error=result.error or None,
                # Run-config fingerprint: a re-run under a different model / task /
                # output-affecting flag is forced to reprocess instead of being
                # skipped by RootIndex.is_completed on input-checksum alone. By the
                # time _phase_assemble runs, process() has resolved AUTO into a
                # concrete primary_engine, so this matches the batch resume gate.
                # A provisional (pre-figures) record is suffix-marked so the
                # gate can never match it — a crash during figures must leave
                # a retryable record.
                fingerprint=self._run_fingerprint() + (":pre-figures" if provisional else ""),
            )
            from ocr_output_contract import write_doc_metadata

            # GH-993: the per-document file only. The root index keeps the contract
            # shape plus its latches; the counts are a per-document record.
            # #1080: a tool the operator ran without (--allow-missing) is named in
            # BOTH the per-document file and the root entry; absent, not empty,
            # when nothing was missing, like the latches below.
            run_extras: dict = {}
            if self.ran_without:
                run_extras["ran_without"] = list(self.ran_without)
            if self.config.native_only:
                run_extras["native_only"] = True
            doc_extras = dict(run_extras)
            if state.table_counts is not None:
                doc_extras["tables"] = dict(state.table_counts)
            if getattr(state, "gemini_run_stats", None):
                doc_extras["gemini_run_stats"] = dict(state.gemini_run_stats)
            if getattr(state, "paid_disabled", None):
                doc_extras["paid_disabled"] = dict(state.paid_disabled)
            blank_meta = self._shipped_blank_pages(state)
            if blank_meta:
                doc_extras["blank_pages"] = blank_meta
            coverage_meta = [
                n
                for n, p in sorted(state.pages.items())
                if (text_ink_unread_suspect(p) or text_coverage_unknown_suspect(p))
                and p.best_output
                and (p.best_output.engine or "").startswith(("native", "chart_asset"))
            ]
            if coverage_meta:
                doc_extras["text_coverage_pages"] = coverage_meta
            doc_meta = _LatchedDocMetadata(meta, doc_extras) if doc_extras else meta
            write_doc_metadata(doc_dir, rel_key, doc_meta)

            # P4-R (cold review round 3, finding 5): the root entry and its
            # pending-retry latch are ONE write, made by ``RootIndex.record``.
            #
            # Round 2 called ``record()`` -- which saves immediately -- and then
            # mutated the saved entry and saved again. Between those two saves
            # the index holds a RESUMABLE entry with NO latch (``partial``
            # counts: the gate accepts a partial entry whose checksum,
            # fingerprint and output all match), and an interruption or a
            # failure of the second save leaves it there permanently. The next
            # run's document gate then skips the whole file and the equation
            # page is never read -- the original finding-5 failure with a
            # smaller window.
            #
            # The latch rides in on ``to_entry`` instead, so ``record`` stays the
            # SOLE author of root metadata.json (the PP-5 invariant, pinned by
            # tests/test_pp5_resume_ledger.py) and there is still exactly one
            # save. The field is absent -- not false -- when nothing is pending,
            # so an older index without it reads identically.
            #
            # Fail-closed: if that save raises, NOTHING is recorded, the outer
            # handler logs it, and the next run reprocesses the document.
            pending: dict = dict(run_extras)
            # Keyed on the OUTCOME: a halt this run, or any page still left unprocessed
            # because of one (including a providerless re-run of a halted document).
            if state.pp2_halt_reason or any(
                p.not_processed_after_halt for p in state.pages.values()
            ):
                pending["halt_retry_pending"] = True
            if any(getattr(p, "equation_lane_retry_pending", False) for p in state.pages.values()):
                pending["equation_lane_retry_pending"] = True
            if any(
                getattr(p, "table_escalation_retry_pending", False) for p in state.pages.values()
            ):
                pending["table_escalation_retry_pending"] = True
            if any(getattr(p, "table_judge_retry_pending", False) for p in state.pages.values()):
                pending["table_judge_retry_pending"] = True
                # Cold review round 3, finding 1: the UNION of the rung kinds
                # every latched page is waiting on. The document is worth
                # reopening as soon as any one of them is back.
                #
                # Cold review round 4, new finding 1: UNKNOWN is the top element
                # of that union, not the empty set. A latched page restored from
                # a record written before this field existed carries no kinds and
                # means "some rung, we cannot say which". Unioning it as nothing
                # narrowed the document to the kinds the OTHER pages happened to
                # name, and a recovery of the unnamed rung was then missed
                # forever. If any latched page is unknown, the document is
                # unknown: the key is omitted, and the gate widens to any rung.
                latched_pages = [
                    p
                    for p in state.pages.values()
                    if getattr(p, "table_judge_retry_pending", False)
                ]
                any_unknown = any(
                    not (getattr(p, "table_judge_retry_rungs", []) or []) for p in latched_pages
                )
                doc_rungs = sorted(
                    {
                        kind
                        for p in latched_pages
                        for kind in (getattr(p, "table_judge_retry_rungs", []) or [])
                    }
                )
                if doc_rungs and not any_unknown:
                    pending["table_judge_retry_rungs"] = doc_rungs
            index_meta = _LatchedDocMetadata(meta, pending) if pending else meta
            RootIndex(output_dir).record(rel_key, index_meta)
        except Exception as exc:  # never lose output over a metadata write
            logger.warning("metadata write failed (non-fatal): %s", exc)

    def _guard_equation_sidecar_block(
        self,
        state: DocumentState,
        page_num: int,
        page_out,
        result,
        native_text: str,
        region_native_text: str | None = None,
    ) -> tuple[str, bool]:
        """Gate the ONE additive post-verdict step (cold review rounds 2-3).

        "Judged bytes are shipped bytes" is scoped by ruling to mean that no
        post-verdict step may ADD or ALTER content. Two enumerated SUBTRACTIVE
        sanitizers are exceptions (see ``_phase_agentic``'s docstring); this
        legacy GH-36b sidecar is the only additive one on the routed page path.

        It is guarded by REUSING the two guards PR #518 built for the P4-R
        region lane, not by re-implementing them here. Round 3 found the local
        copies were strictly weaker, which is the whole argument against copies:

        * **Assembly delimiter** — owned by ``contract_delimiter_violation`` at
          the ``process_equation_region`` choke point, which keys on the
          contract's OWN ``PAGE_MARKER_RE`` (case-insensitive, leading
          whitespace, trailing text) and also refuses a code fence that would
          break out of the sidecar block. A violation lands here as
          ``validation_ok=False``, so the LaTeX is already unattached; nothing
          is left for this method to do about it.
        * **Numeric presence** — ``region_presence_verdict``, the same one-way
          containment guard the region lane uses. It deliberately has NO
          exponent exclusion: #518 removed one because ``x^9`` let an invented 9
          through with an empty candidate multiset. It ABSTAINS
          (``PRESENCE_UNVERIFIABLE``) when the page has no numeric oracle or its
          text layer shows decode damage, so notation-only LaTeX on a prose page
          is not convicted.

        On an INVENTED verdict the LaTeX is refused and the sidecar is rebuilt
        with the crop PNG and the native text kept, so refusing costs no
        content. The reason handed to the rebuilt sidecar is digit-free on
        purpose: it is shipped text, and quoting the invented number there would
        put it back in the corpus by the back door. The numbers live in the
        ``equation_sidecar_refused`` audit event only.

        ``native_text`` is the FULL PAGE text and stays that way -- it is only
        used below to feed the numeric-presence oracle, which is deliberately
        page-scoped. ``region_native_text`` (GH-164) is the region's own native
        slice; it is what the refusal rebuild below falls back to, so a refused
        region never re-appends the whole page. Defaults to ``native_text``
        when omitted so any other caller keeps today's (page-scoped) behaviour.

        Returns ``(block_to_append, latex_attached)``.
        """
        from socr.core.audit_log import AuditEvent
        from socr.tables.escalation_canary import (
            PRESENCE_INVENTED,
            PRESENCE_UNVERIFIABLE,
            region_presence_verdict,
            text_value_tokens,
        )

        block = result.sidecar_block or ""
        latex_attached = bool(result.latex_attached)
        if not block or not latex_attached:
            return block, latex_attached

        ps = state.pages.get(page_num)
        encoding_suspect = bool(getattr(ps, "has_encoding_hygiene_suspect", False))
        corrupt_math = bool(getattr(ps, "has_corrupt_math", False))
        text_layer_damaged = encoding_suspect or corrupt_math
        verdict = region_presence_verdict(
            native_text,
            result.raw_latex or "",
            encoding_suspect=encoding_suspect,
            corrupt_math=corrupt_math,
        )
        # GH-543: the legacy GH-36b path had the same hole GH-522 closed on the
        # region lane -- only PRESENCE_INVENTED refused, so an encoding-suspect
        # or corrupt-math page that ABSTAINS still attached a crop-backed LaTeX
        # sidecar carrying numbers nobody could check.
        #
        # Scoped twice over, and both narrowings matter:
        #
        #  - only when the TEXT LAYER IS DAMAGED. UNVERIFIABLE also covers "the
        #    page has no numeric oracle", and there a numeral in the reading is
        #    usually NOTATION -- the 2 in `E = mc^2`, an equation tag -- not a
        #    data value. Refusing on that convicts notation-only LaTeX on prose
        #    pages, which `test_a_page_with_no_numbers_is_unverifiable_not_invented`
        #    deliberately protects. The damaged-text case is the one #522 and
        #    #543 are actually about: an oracle exists but cannot be trusted.
        #  - only when the reading HAS numeric tokens. A pure-symbol equation
        #    carries nothing that can be invented, and dropping it would discard
        #    safe LaTeX on exactly the pages already worst served.
        #
        # Read with `text_value_tokens`, the extractor `region_presence_verdict`
        # uses on the candidate, so the two cannot disagree about what a number
        # is.
        if verdict.status == PRESENCE_INVENTED:
            refusal = "latex carried numbers absent from the page source"
        elif (
            verdict.status == PRESENCE_UNVERIFIABLE
            and text_layer_damaged
            and text_value_tokens(result.raw_latex or "")
        ):
            refusal = f"latex carried numbers the presence guard could not check ({verdict.reason})"
        else:
            return block, latex_attached

        from socr.math.equation_latex import build_equation_sidecar

        fallback_text = native_text if region_native_text is None else region_native_text
        block, latex_attached = build_equation_sidecar(
            crop_path=(result.crop_ref or result.crop_path),
            native_text=fallback_text,
            raw_latex="",
            validation_ok=False,
            validation_reason=refusal,
        )
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="equation_sidecar_refused",
                engine="equation_latex",
                detail=(
                    f"region {result.region_index} LaTeX refused by the numeric-presence "
                    f"guard ({refusal}); the crop and the native text are kept, and the "
                    "page is NOT demoted"
                ),
                data={
                    "region_index": result.region_index,
                    "crop_path": result.crop_path,
                    "presence_status": verdict.status,
                    "presence_reason": verdict.reason,
                    "invented": list(verdict.invented),
                    "oracle_size": verdict.oracle_size,
                    "raw_latex": result.raw_latex,
                },
            )
        )
        return block, latex_attached

    def _save_markdown(self, state: DocumentState, text: str, output_dir: Path) -> Path:
        """Save the assembled markdown at the canonical contract path.

        Layout matches the family canon and the read-back path exactly:
        ``output_dir/<rel/dir>/<stem>/<stem>.md`` keyed by the input-relative
        path (via the shared contract helpers), so the written ``.md``, the
        per-doc ``metadata.json`` and ``output_path`` all agree.
        """
        from ocr_output_contract import (
            doc_dir_for,
            markdown_path_for,
            relative_key,
        )

        pdf_path = state.handle.path
        scan_root = self._scan_root or pdf_path.parent
        rel_key = relative_key(pdf_path, scan_root)
        doc_dir = doc_dir_for(output_dir, rel_key)
        doc_dir.mkdir(parents=True, exist_ok=True)
        md_path = markdown_path_for(doc_dir, rel_key)
        tmp_path = md_path.with_suffix(".md.tmp")
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(md_path)
        return md_path

    def _invalidate_root_entry_for_rerun(
        self, pdf_path: Path, out_dir: Path, *, keep_halt_latch: bool = False
    ) -> EngineResult | None:
        """Mark an existing root entry non-resumable before this run rewrites it.

        Returns None to proceed, or an ERROR result the caller must return.

        Only acts when a record already exists: a first run has nothing to
        invalidate. The replacement is written with ``Status.FAILED`` -- neither
        ``completed`` nor ``partial``, so ``_resume_skippable`` refuses it in
        both of its branches -- and carries an explicit error string saying a run
        is in progress, so nothing reads it as a result.

        If that write fails the run REFUSES to start. Proceeding would re-create
        the output the stale entry points at and hand the next run a skippable
        record describing work this run may never finish, which is the
        lost-retry outcome P4-R's latch exists to prevent. Refusing costs a
        re-run; proceeding silently loses an unread equation page.
        """
        from ocr_output_contract import (
            DocMetadata,
            RootIndex,
            Status,
            relative_key,
            safe_checksum,
            utc_timestamp,
        )

        try:
            checksum = safe_checksum(pdf_path)
            if checksum is None:
                return None
            scan_root = self._scan_root or pdf_path.parent
            rel_key = relative_key(pdf_path, scan_root)
            index = RootIndex(out_dir)
            if index.files.get(rel_key) is None:
                return None
        except Exception as exc:
            # Reading the index is not the write this guard protects; a broken
            # read leaves the run to the ordinary metadata path.
            logger.warning("root-entry invalidation check failed (non-fatal): %s", exc)
            return None

        marker = DocMetadata(
            status=Status.FAILED,
            checksum=checksum,
            model=self.config.primary_engine.value,
            backend="socr",
            processing_time=0.0,
            timestamp=utc_timestamp(),
            output_path="",
            pages=0,
            error="run in progress; the previous record was invalidated before reprocessing",
            fingerprint=self._run_fingerprint(),
        )
        # GH-1001: keep the halt latch on the in-progress marker, so a run that dies
        # before assemble does not erase it.
        if keep_halt_latch:
            marker = _LatchedDocMetadata(marker, {"halt_retry_pending": True})
        try:
            index.record(rel_key, marker)
        except Exception as exc:
            message = (
                f"refusing to reprocess {pdf_path.name}: the stale root index entry could "
                f"not be invalidated ({exc}). Proceeding would re-create the output that "
                "entry points at and let the next run skip this document."
            )
            logger.error(message)
            if not self.config.quiet:
                console.print(f"[red]{message}[/red]")
            return EngineResult(
                document_path=pdf_path,
                engine=self.config.primary_engine.value,
                status=DocumentStatus.ERROR,
                error=message,
            )
        return None

    def _report_inert_config(self) -> None:
        """Name any config field the run is ignoring, once per pipeline.

        GH-525: a config that sets an inert field must not be ignored in
        silence -- that is the same failure the rejected flags had, moved to
        the YAML layer.

        Once per PIPELINE, not per document: `process_batch` calls `process` for
        every PDF, so an unguarded warning repeated once per file and became
        noise an operator learns to skip. The config cannot change between those
        calls, so one line says everything repeating it would.

        Called from BOTH entry points (cubic P2 on #529). Calling it only from
        `process` meant an empty batch -- nothing to do, everything skipped --
        reported nothing, even though its fingerprint ignored the fields just
        the same. The guard makes the second call a no-op.
        """
        if self._warned_inert_config:
            return
        inert = _warn_inert_config(self.config)
        if not inert:
            return
        self._warned_inert_config = True
        message = (
            f"ignoring config field(s) {', '.join(inert)}: they gate nothing on "
            "any path (GH-142/GH-525) and are excluded from the run fingerprint, "
            "so setting them changes neither the output nor which pages are reused"
        )
        logger.warning("%s", message)
        if not self.config.quiet:
            console.print(f"  [yellow]{message}[/yellow]")

    def _phase_analyze(self, state: DocumentState) -> None:
        """Detect born-digital pages and apply to state."""
        if not self.config.quiet:
            console.print("\n[cyan]Phase 1:[/cyan] Analyze (born-digital detection)")

        assessment = self.bd_detector.detect(state.handle.path)
        self._last_assessment = assessment
        state.apply_born_digital(assessment)

        # GH-147 A2: born_digital.py refuses the native table lane for rotated
        # pages (transposed rowization) and retains prose instead. Surface that
        # refusal as a durable audit event -- apply_born_digital only carries
        # PageState fields, not events, so this is the one place per document
        # run where every refused page is known at once.
        #
        # Keyed on PageAssessment.native_table_lane_refused, set ONLY inside the
        # refusal branch in born_digital.py -- NOT re-derived from
        # ``text_is_rotated and has_tables``. ``has_tables`` is stamped before
        # the early non-born-digital returns, so that conjunction alone would
        # also fire on a rotated scanned/garbled page with a ruled table, where
        # the refusal branch never ran and there is no native text retained.
        from socr.core.audit_log import AuditEvent

        for pa in assessment.pages:
            if pa.native_table_lane_refused:
                state.events.append(
                    AuditEvent(
                        page_num=pa.page_num,
                        kind="landscape_page_refused",
                        engine="native",
                        detail=(
                            "native table reconstruction refused (dominant text direction "
                            "is rotated); prose retained, page routed to OCR"
                        ),
                    )
                )

        # #263: same shape for the rotated page with NO detected table, whose
        # native layer came back as one glyph run per line. Keyed on the flag
        # set inside the refusal branch in born_digital.py, never re-derived
        # from ``text_is_rotated`` here -- for the same reason the GH-147 loop
        # above is not re-derived.
        for pa in assessment.pages:
            if getattr(pa, "native_rotated_text_shredded", False):
                state.events.append(
                    AuditEvent(
                        page_num=pa.page_num,
                        kind="rotated_text_shredded",
                        engine="native",
                        detail=(
                            "native text layer refused (dominant text direction is rotated "
                            "and the extracted lines are pieces of one text run); "
                            "page routed to OCR"
                        ),
                    )
                )

        # #913: a minus sign still extracted as the digit "2" after #217's repair (or the
        # scan could not run, which is treated the same: unknown is not clean).
        # born_digital.py already set ``needs_ocr_enhancement``; this records the reason
        # and what actually happens to the page. Recomputed from the PDF on every run
        # (analyze always runs), so it is deliberately NOT in ``_RESUME_REPLAYED``:
        # replaying it as well would double-count.
        for pa in assessment.pages:
            n_minus = int(getattr(pa, "minus_as_digit_hits", 0) or 0)
            scan_failed = bool(getattr(pa, "minus_as_digit_scan_failed", False))
            if not (n_minus or scan_failed):
                continue
            if self.config.native_only:
                outcome = (
                    "page RETAINED as native text under --native-only and shipped WARNING "
                    "(native_minus_as_digit): the values are not verified"
                )
            else:
                outcome = (
                    "page routed to OCR, no content dropped (if no OCR rung wins, the "
                    "native text ships WARNING, never clean SUCCESS)"
                )
            what = (
                "the scan for minus signs extracted as the digit 2 FAILED, so the page is "
                "treated as affected"
                if scan_failed
                else f"{n_minus} minus sign(s) in the native text layer extract as the digit "
                "2 (a negative value reads as a different positive one)"
            )
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="minus_extracted_as_digit",
                    engine="native",
                    detail=f"{what}; {outcome}",
                    data={
                        "hits": n_minus,
                        "error": scan_failed,
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # #990: a control character directly before a number in the native text (a minus or
        # another symbol the extractor could not decode). Same route and same demotion as
        # #913, with its own kind so a reader can tell the two apart. Recomputed from the
        # PDF on every run, so deliberately NOT in ``_RESUME_REPLAYED``.
        for pa in assessment.pages:
            n_ctrl = int(getattr(pa, "control_byte_digit_hits", 0) or 0)
            ctrl_failed = bool(getattr(pa, "control_byte_scan_failed", False))
            if not (n_ctrl or ctrl_failed):
                continue
            if self.config.native_only:
                outcome = (
                    "page RETAINED as native text under --native-only and shipped WARNING "
                    "(native_minus_as_digit): the signs and symbols are not verified"
                )
            else:
                outcome = (
                    "page routed to OCR, no content dropped (if no OCR rung wins, the "
                    "native text ships WARNING, never clean SUCCESS)"
                )
            what = (
                "the scan for control characters before a number FAILED, so the page is "
                "treated as affected"
                if ctrl_failed
                else f"{n_ctrl} control character(s) sit directly before a number in the "
                "native text layer (an undecoded minus or symbol; a negative value can "
                "read as positive)"
            )
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="control_byte_before_digit",
                    engine="native",
                    detail=f"{what}; {outcome}",
                    data={
                        "hits": n_ctrl,
                        "error": ctrl_failed,
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # #961: a scan with an invisible baked-in OCR layer (render mode 3 over a page-sized
        # raster), or a failed scan (unknown is not clean). born_digital.py already set
        # ``needs_ocr_enhancement``. Recomputed from the PDF on every run, so deliberately
        # NOT in ``_RESUME_REPLAYED`` (same contract as ``minus_extracted_as_digit``).
        for pa in assessment.pages:
            hit = bool(getattr(pa, "invisible_text_over_raster", False))
            scan_failed = bool(getattr(pa, "invisible_text_scan_failed", False))
            if not (hit or scan_failed):
                continue
            if self.config.native_only:
                outcome = (
                    "page RETAINED as native text under --native-only and shipped WARNING "
                    "(native_invisible_text_scan): the old OCR text is not verified"
                )
            else:
                outcome = (
                    "page routed to OCR, no content dropped (if no OCR rung wins, the "
                    "native text ships WARNING, never clean SUCCESS)"
                )
            what = (
                "the scan for invisible text over a raster FAILED, so the page is treated as a scan"
                if scan_failed
                else "the page is a full-page raster carrying invisible text (an old baked-in "
                "OCR layer), not born-digital text"
            )
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="invisible_text_scan",
                    engine="native",
                    detail=f"{what}; {outcome}",
                    data={
                        "error": scan_failed,
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # #960: math the native text layer garbled, or a failed scan (unknown is not clean).
        # born_digital.py already set ``needs_ocr_enhancement``. Recomputed from the PDF on
        # every run, so deliberately NOT in ``_RESUME_REPLAYED`` (same contract as
        # ``invisible_text_scan``).
        for pa in assessment.pages:
            signals = dict(getattr(pa, "garbled_math_signals", None) or {})
            scan_failed = bool(getattr(pa, "garbled_math_scan_failed", False))
            if not (signals or scan_failed):
                continue
            if self.config.native_only:
                outcome = (
                    "page RETAINED as native text under --native-only and shipped WARNING "
                    "(native_garbled_math): the mathematics is not verified"
                )
            else:
                outcome = (
                    "page routed to OCR, no content dropped (if no OCR rung wins, the "
                    "native text ships WARNING, never clean SUCCESS)"
                )
            what = (
                "the scan for garbled math FAILED, so the page is treated as affected"
                if scan_failed
                else "the native text layer garbled the page's mathematics ("
                + ", ".join(f"{k}={v}" for k, v in signals.items())
                + ")"
            )
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="garbled_math_native",
                    engine="native",
                    detail=f"{what}; {outcome}",
                    data={
                        "signals": signals,
                        "error": scan_failed,
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # #1503: vector strikethrough redlines or interleaved two-column prose in the
        # native text layer, or a failed scan (unknown is not clean). Recomputed from the
        # PDF on every run, so deliberately NOT in ``_RESUME_REPLAYED``.
        for pa in assessment.pages:
            strike_hits = int(getattr(pa, "native_strikethrough_hits", 0) or 0)
            interleaved_cols = int(getattr(pa, "native_interleaved_columns", 0) or 0)
            scan_failed = bool(getattr(pa, "native_prose_layout_scan_failed", False))
            if not (strike_hits or interleaved_cols or scan_failed):
                continue
            if self.config.native_only:
                outcome = (
                    "page RETAINED as native text under --native-only and shipped WARNING "
                    "(native_prose_layout_corrupt): the prose layout is not verified"
                )
            else:
                outcome = (
                    "page routed to OCR, no content dropped (if no OCR rung wins, the "
                    "native text ships WARNING, never clean SUCCESS)"
                )
            if scan_failed:
                what = "the scan for native prose layout corruption FAILED, so the page is treated as affected"
            else:
                parts: list[str] = []
                if strike_hits:
                    parts.append(f"strikethrough_hits={strike_hits}")
                if interleaved_cols:
                    parts.append(f"interleaved_column_switches={interleaved_cols}")
                what = "the native text layer has layout corruption (" + ", ".join(parts) + ")"
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="native_prose_layout_redline",
                    engine="native",
                    detail=f"{what}; {outcome}",
                    data={
                        "strikethrough_hits": strike_hits,
                        "interleaved_columns": interleaved_cols,
                        "error": scan_failed,
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # GH-994: a "Table N" caption plus table structure on a page detection found no table
        # on. The page keeps its native text and ships WARNING (``table_not_reconstructed``);
        # nothing is re-routed. Recomputed from the PDF every run, so deliberately NOT in
        # ``_RESUME_REPLAYED`` (same contract as ``invisible_text_scan``).
        for pa in assessment.pages:
            if not getattr(pa, "table_not_reconstructed", False):
                continue
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="table_not_reconstructed",
                    engine="native",
                    detail=(
                        "the page has a 'Table N' caption and table structure (ruled lines, "
                        "aligned numeric columns, or the GH-64 label|value shape) but table "
                        "detection found no table, so the grid was flattened to prose; the "
                        "text is unchanged and the page ships WARNING (table_not_reconstructed)"
                    ),
                    data={
                        "gh64_columnar_shape": bool(
                            getattr(pa, "possible_table_structure_not_reconstructed", False)
                        ),
                        "native_only": bool(self.config.native_only),
                    },
                )
            )

        # TICKET-A1b (#634): cache native words for every page detection found
        # at least one table on, so S1 selection can call
        # ``row_corroboration.corroborate_rows`` before the structure-class
        # floor discards a candidate. Scoped to ``detected_table_count > 0``
        # (GH-520 detection, not reconstruction) -- a page with no detected
        # table has nothing for the fallback to score against. Best-effort:
        # any failure to open/read the PDF leaves ``native_words`` at its
        # default empty list, which only ever makes the fallback abstain.
        #
        # B1 (#591): also cache for a page ``born_digital`` classified
        # ``not is_born_digital`` -- ``apply_born_digital`` never copies
        # ``pa.native_text`` onto ``PageState`` for such a page (state.py
        # ``apply_born_digital``: the assignment is gated on
        # ``if pa.is_born_digital``), so a genuinely scanned-with-a-real-text-
        # -layer page (measured: Fed 1989-11-14 p3, 295 native words, 0
        # detected tables) would otherwise reach
        # ``UNVERIFIABLE_TABLE_SCANNED`` with NO native words at all -- not
        # "no prose to recover", but no data to look at in the first place.
        # #652 round 10 deleted the vocabulary-overlap guard this comment used
        # to name; the reader that needs these words now is #649's native
        # recovery (``manifest.native_prose_floor_text``), which ships the
        # page's own text layer around its withheld bands. Widening this
        # filter is what lets that recovery run on the exact fixture it exists
        # to protect -- without these words it returns None and the page ships
        # the bare marker.
        try:
            from socr.core.pdf import open_pdf

            pages_needing_words = [
                pa.page_num
                for pa in assessment.pages
                # #881: a page that never loaded has no words to cache, and
                # reading it would raise and cost every later page its words.
                if not getattr(pa, "load_error", "")
                and (pa.detected_table_count > 0 or not pa.is_born_digital)
            ]
            if pages_needing_words:
                from socr.core.margin_stamps import strip_margin_stamp_words
                from socr.tables.structure_check import words_for_table_truncation

                doc = open_pdf(state.handle.path)
                try:
                    for page_num in pages_needing_words:
                        ps = state.pages.get(page_num)
                        if ps is None or not (0 <= page_num - 1 < len(doc)):
                            continue
                        page_obj = doc[page_num - 1]
                        ps.native_words = strip_margin_stamp_words(
                            page_obj, page_obj.get_text("words")
                        )
                        ps.table_truncation_words = words_for_table_truncation(
                            page_obj, ps.native_words
                        )
                finally:
                    doc.close()
                # #652 P2a: evaluate the bbox sanity verdict HERE, the one
                # moment the words and the detected bboxes are both in hand,
                # and record it on the page. ``_table_bbox_sane`` reads the
                # recorded value on a resumed run, where the words are gone
                # but the bboxes come back from the sidecar -- without it the
                # check has no evidence and (now) fails closed, which would
                # floor a page the live run spliced. Left ``None`` for a page
                # with no detected bbox: there is nothing to be sane about,
                # and that is the state the predicate reads as "no objection".
                from socr.core.manifest import table_bbox_sanity_verdict

                for page_num in pages_needing_words:
                    ps = state.pages.get(page_num)
                    if ps is None or not (getattr(ps, "detected_table_bboxes", None) or []):
                        continue
                    ps.table_bbox_sane = table_bbox_sanity_verdict(ps)
        except Exception:
            logger.warning(
                "TICKET-A1b: failed to cache native words for %s", state.handle.path, exc_info=True
            )
        # #1266 merge gate: a born-digital page the lane heuristic flags as table-bearing but
        # with no complete detector box gets its words in a SEPARATE live-only field, read
        # only by ``boxless_failed_table_text`` (the box-less failed-table route).
        # ``native_words`` above keeps its exact population, so every other consumer
        # (``_truncated_grid_reading_ids``, the chart floor, ``_table_bbox_sane``, the #1144
        # recovery) sees what it saw. Runs AFTER the native-words and bbox-verdict loops and
        # under its own guards, per page: a read failure here costs only that page's box-less
        # words (the route then fails closed), never another page's ``native_words`` (#881).
        self._cache_boxless_table_words(state, assessment)

        self._emit_native_table_structure_events(state, assessment)

        # GH-195: surface a rejected text-strategy grid. GH-144 A2 rejects a
        # find_tables(strategy="text") grid when a lane boundary split a native
        # numeric token (0.67 -> "0" + ".67") and rebuilds the table with the
        # word-geometry rowizer. That is a real content-loss event on the
        # original rendering path — before A2 existed the page shipped the wrong
        # numbers as a silent SUCCESS — and until now it was visible only as a
        # logger.warning inside reconstruct.py. A log line is not a surface.
        #
        # This IS a demotion, at page and document level (round 2 of the #254
        # review). An earlier version of this comment argued the opposite — that
        # the fallback rowizer being lossless in isolation (GH-144 A1 §2 control)
        # meant the page must not be flagged — and the review did not accept it:
        # #195 requires the rejection to reach page status and document status,
        # not only metadata and the CLI.
        #
        # The demotion is STATUS-ONLY and the page keeps its rebuilt text. What
        # it says is "this page's layout is adversarial to the text strategy and
        # a grid had to be thrown away and rebuilt" — worth spot-checking, and
        # operationally different from a clean first-pass render. See
        # ``_winning_page_output``'s ``grid_rejected`` term for the page surface
        # and ``text_grid_rejected_pages`` in ``_phase_assemble`` for the
        # document one.
        for pa in assessment.pages:
            rejections = getattr(pa, "text_grid_rejections", None) or []
            if not rejections:
                continue
            destroyed_total = sum(int(r.get("destroyed_count", 0)) for r in rejections)
            values: list[str] = []
            for rec in rejections:
                values.extend(str(v) for v in rec.get("values", []))
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="text_grid_rejected",
                    engine="native",
                    detail=(
                        f"{len(rejections)} text-strategy table grid(s) rejected: a lane "
                        f"boundary split {destroyed_total} native numeric token(s) "
                        f"({', '.join(values)}). Rebuilt with the lossless word-geometry "
                        "rowizer — the shipped values are correct, but this page's layout "
                        "is adversarial to find_tables(strategy='text')."
                    ),
                    data={
                        "rejected_grids": len(rejections),
                        "destroyed_tokens": destroyed_total,
                        "values": values,
                    },
                )
            )
        _rejected_pages = sorted(
            pa.page_num for pa in assessment.pages if getattr(pa, "text_grid_rejections", None)
        )
        if _rejected_pages and not self.config.quiet:
            console.print(
                f"  [yellow]{len(_rejected_pages)} page(s) had a text-strategy table grid "
                f"rejected for numeric-token destruction and rebuilt losslessly: "
                f"{_rejected_pages}[/yellow]"
            )

        # GH-418 step 1: the word-geometry rowizer's ``_rowize_segment`` drops
        # a word further than the snap radius from every column lane -- the
        # same bare ``elif`` with no ``else`` that stops a prose page being
        # gridded whole, but which also silently deletes qualifiers such as
        # ``n.a.`` and ``†`` from genuine data rows. Panel ruling (three-seat,
        # unanimous, docs/log/2026-09-16_418-design.md): surface it first,
        # repair later. No cell, column count or markdown byte changes here --
        # this only makes the existing loss visible.
        for pa in assessment.pages:
            drops = getattr(pa, "orphan_word_drops", None) or []
            if not drops:
                continue
            words = [str(rec.get("word", "")) for rec in drops]
            state.events.append(
                AuditEvent(
                    page_num=pa.page_num,
                    kind="orphan_word_dropped",
                    engine="native",
                    detail=(
                        f"{len(drops)} word(s) dropped by the word-geometry table rowizer "
                        f"(further than the snap radius from every column lane): "
                        f"{', '.join(words)}. The rowized grid carries no cell with this "
                        "content; whether that grid ships is decided later and recorded "
                        "by the page's selection events, not by this one."
                    ),
                    data={"dropped_count": len(drops), "words": words},
                )
            )
        _orphan_drop_pages = sorted(
            pa.page_num for pa in assessment.pages if getattr(pa, "orphan_word_drops", None)
        )
        if _orphan_drop_pages and not self.config.quiet:
            _orphan_drop_total = sum(
                len(pa.orphan_word_drops)
                for pa in assessment.pages
                if getattr(pa, "orphan_word_drops", None)
            )
            console.print(
                f"  [yellow]{_orphan_drop_total} word(s) dropped by the table rowizer on "
                f"{len(_orphan_drop_pages)} page(s) (further than the snap radius from every "
                f"column lane): {_orphan_drop_pages}[/yellow]"
            )

        self._emit_tr3_detection_events(state, assessment)

        bd_count = assessment.born_digital_count
        if not self.config.quiet:
            if bd_count:
                # Count pages needing enhancement vs trusted native text.
                enhancement_count = sum(
                    1 for pa in assessment.pages if pa.is_born_digital and pa.needs_ocr_enhancement
                )
                native_count = bd_count - enhancement_count
                scanned_count = assessment.scanned_count
                console.print(f"  {bd_count}/{assessment.page_count} pages born-digital")
                if self.config.native_first and (native_count or enhancement_count):
                    if native_count:
                        console.print(f"    {native_count} trusted native text")
                    if enhancement_count:
                        console.print(f"    {enhancement_count} native-layer recovery needed")
                    if scanned_count:
                        console.print(f"    {scanned_count} scanned (no text layer)")
            else:
                console.print("  No born-digital pages detected")

    def _surface_doc_event(
        self, state, kind: str, reason: str, *, log_label: str, console_label: str
    ) -> None:
        """Warn, print and record a document-level (page 0) qwen-rung audit event."""
        from socr.core.audit_log import AuditEvent

        logger.warning("agentic: %s: %s", log_label, reason)
        if not self.config.quiet:
            console.print(f"  [yellow]{console_label}: {reason}[/yellow]")
        state.events.append(
            AuditEvent(
                page_num=0,
                kind=kind,
                engine="qwen",
                detail=reason,
                data={"qwen_model": self.config.qwen_model, "reason": reason},
            )
        )

    def _report_unservable_engines(self, unservable: list) -> None:
        """Say so, once per pipeline, when the operator ASKED for a rung that cannot run.

        #842. Only when ``enabled_engines`` was narrowed on purpose. The default
        lists every ``EngineType``, including the two this path has no engine
        for, so warning then would fire on every run about engines nobody asked
        for -- the noise GH-525 learned to avoid. An explicit list naming one of
        them is a configuration that will silently do less than it says, and
        that must be visible.
        """
        if not unservable or self._warned_unservable_engines:
            return
        # ``AUTO`` is a selection sentinel, not an engine anyone "enables", so it
        # is left out of the comparison: a config listing every real engine but
        # not AUTO asked for everything too, and must stay quiet (PR #883 review).
        real_engines = set(EngineType) - {EngineType.AUTO}
        if set(self.config.enabled_engines) >= real_engines:
            return
        self._warned_unservable_engines = True
        names = ", ".join(e.value for e in unservable)
        message = (
            f"enabled_engines names {names}, which the agentic ladder cannot run "
            "(no CLI engine is registered for it; the vLLM server is reached through "
            "--qwen-backend vllm instead). It is left out of the ladder (#842)"
        )
        logger.warning("%s", message)
        if not self.config.quiet:
            console.print(f"  [yellow]{message}[/yellow]")

    def _write_manifest(
        self,
        state: DocumentState,
        output_dir: Path,
        saved_body: str | None = None,
        records: list[FinalizedPageRecord] | None = None,
    ) -> bool:
        """Write a reproducibility manifest + blob cache for `socr replay`.

        Non-fatal: returns ``False`` on failure so assemble keeps metadata
        provisional instead of publishing ``completed`` without a manifest.
        """
        try:
            from ocr_output_contract import doc_dir_for, relative_key

            from socr.core.cache import BlobStore
            from socr.core.manifest import build_manifest

            pdf_path = state.handle.path
            scan_root = self._scan_root or pdf_path.parent
            doc_dir = doc_dir_for(output_dir, relative_key(pdf_path, scan_root))
            store = BlobStore(doc_dir / "cache")
            manifest = build_manifest(
                state,
                store,
                dpi=self.config.render_dpi,
                fingerprint_inputs=self._fingerprint_inputs(state),
                saved_body=saved_body,
                records=records,
                doc_dir=doc_dir,
            )
            manifest.ran_without = list(self.ran_without)
            manifest.save(doc_dir / "manifest.json")
            if not self.config.quiet:
                console.print(f"  [dim]Manifest: {doc_dir / 'manifest.json'} (replayable)[/dim]")
            return True
        except Exception as exc:
            logger.warning("manifest write failed (non-fatal): %s", exc)
            return False

    def _record_ledger_audit_reject(
        self, state: DocumentState, page_num: int, winning: dict
    ) -> None:
        """GH-161: make a refused resume of a judge-rejected page VISIBLE.

        Every other condition in ``_load_terminal_page`` refuses silently, and for
        those that is defensible: a missing sidecar or a fingerprint change is
        bookkeeping, not a quality verdict.  This one is a quality verdict — the
        ledger holds a page whose content every judge rejected — so refusing it
        silently would trade one silent failure (restoring rejected text) for
        another (reprocessing it with no record that the ledger was poisoned).

        The event reaches three surfaces without any new plumbing: the page's
        ``pages/NNN.json`` sidecar (``page_events``, filtered by ``page_num``),
        the run's ``audit_log.json`` (``_write_audit_log`` reads
        ``state.events``), and — via that writer's summary line plus the console
        line below — the CLI.  Document status is deliberately untouched: the page
        is about to be re-OCR'd, so the document's outcome must reflect the FRESH
        result, not a stale verdict that no longer describes what shipped.

        Idempotent: the gate runs twice for an OCR page (the pre-pass over
        ``ocr_pages`` and again in the main loop), so a duplicate event for the
        same page is suppressed rather than double-counted in the audit summary.
        """
        try:
            from socr.core.audit_log import AuditEvent

            kind = "resume_ledger_audit_reject"
            if any(
                getattr(ev, "page_num", None) == page_num and getattr(ev, "kind", "") == kind
                for ev in state.events
            ):
                return
            engine = str(winning.get("engine", "") or "")
            status = str(winning.get("status", "") or "unknown")
            state.events.append(
                AuditEvent(
                    page_num=page_num,
                    kind=kind,
                    engine=engine,
                    detail=(
                        f"terminal ledger entry was {status} with audit_passed=False "
                        "(the judge refused this content); refusing the resume skip "
                        "and re-OCRing the page"
                    ),
                    data={
                        "status": str(winning.get("status", "")),
                        "audit_passed": winning.get("audit_passed"),
                        "skip_reason": str(winning.get("skip_reason", "") or ""),
                    },
                )
            )
            if not self.config.quiet:
                console.print(
                    f"  [yellow]p{page_num}: ledger entry judge-rejected "
                    f"(audit_passed=false) — re-OCRing[/yellow]"
                )
        except Exception as exc:  # surfacing must never break a run
            logger.debug("GH-161: could not record ledger audit reject for p%d (%s)", page_num, exc)

    def _refuse_unreadable_input(self, pdf_path: Path, out_dir: Path) -> EngineResult | None:
        """Refuse, and RECORD, a PDF none of whose pages can be loaded (#871).

        Without this, the first page load raised out of ``_phase_analyze`` and the
        run died with a raw traceback: no ``metadata.json``, no root-index entry,
        no document status -- the failure surfaced at no level at all, only in a
        job log a human happened to read.

        Returns ``None`` whenever at least one page loads; partially-damaged
        documents are NOT handled here. Otherwise writes a FAILED record through
        the ordinary ``_write_metadata`` path -- so ``metadata.json`` and the root
        index both carry it -- and returns an ERROR result naming the cause. The
        resume gate refuses a FAILED entry, so the next run retries the file.
        """
        from socr.core.pdf import probe_page_loads

        probe = probe_page_loads(pdf_path)
        if not probe.unreadable:
            return None

        detail = (
            f"{FailureMode.UNREADABLE_INPUT.value}: 0 of {probe.declared} declared "
            f"page(s) could be loaded ({probe.first_error or 'no pages declared'})"
        )
        # ``page_count`` passed explicitly AND marked known: letting the handle
        # count for itself goes through ``open_pdf(repair=True)``, which reports 0
        # on a damaged page tree (recording a 64-page document as empty) and
        # RAISES on a file ``fitz`` cannot open at all -- re-creating the very
        # traceback this refusal exists to replace (PR #878 review).
        state = DocumentState(
            handle=DocumentHandle(path=pdf_path, page_count=probe.declared, page_count_known=True)
        )
        result = EngineResult(
            document_path=pdf_path,
            engine="none",
            status=DocumentStatus.ERROR,
            failure_mode=FailureMode.UNREADABLE_INPUT,
            error=detail,
        )
        # #1145 slice 2: a failed document must SAY SO where a reader looks.
        #
        # Until now this path wrote no ``.md`` at all and left ``output_path`` empty
        # (measured on ``2022__costain_nuno_thomas/metadata.json``). The failure was
        # recorded in ``metadata.json`` and the root index -- which is what #871 fixed --
        # but a reader or a downstream tool that opens the document's markdown found
        # nothing, and "no file" is indistinguishable from "not processed yet". The
        # document-level analogue of this ticket's page rule: every artifact socr did not
        # CHECK carries one visible mark at the top, and for a document whose pages could
        # not be loaded the whole artifact is that mark.
        #
        # Deliberately NOT a status change: the record stays FAILED, so the resume gate
        # still refuses it and the next run retries the file. Only ``output_path`` and the
        # file itself are new.
        # ORDER IS LOAD-BEARING (#1145 slice 2, review round 3). ``_write_metadata`` swallows
        # every exception -- a metadata write must never lose OCR output -- so if it is lost,
        # or the process is killed between the two writes, the stub is on disk with no
        # ``failed`` status beside it, and ``library.has_installable_text`` reads a markdown
        # file with no refusal evidence and INSTALLS it. The failure record is therefore
        # written FIRST, so the window where the stub exists without its status does not
        # exist. ``output_path`` is then filled in by the second call, which is additive.
        self._write_metadata(state, result, out_dir, has_text=False, markdown_written=False)
        written = self._write_document_failed_mark(pdf_path, out_dir, detail)
        if written:
            self._write_metadata(state, result, out_dir, has_text=False, markdown_written=True)
        if not self.config.quiet:
            console.print(f"[red]Unreadable PDF:[/red] {pdf_path.name} -- {detail}")
        return result

    def _write_audit_log(
        self, state: DocumentState, doc_dir: Path, records: list | None = None
    ) -> bool:
        """Write audit_log.json next to the output; surface a one-line summary.

        Returns ``True`` when both ``audit_log.json`` and ``tables_trust.json``
        succeeded, ``False`` on error so assemble keeps metadata provisional.

        ``records``: #659 round 3, threaded through to ``_write_tables_trust``
        so ``LABEL_UNVERIFIED_KIND`` resolves off the final winning candidate.

        #659 round 5 (Astra P2): ``_write_tables_trust`` runs regardless of
        whether THIS run produced any events. A genuinely clean rerun with an
        empty ``audit.events`` used to return before ever reaching it, so a
        prior run's ``tables_trust.json`` in the same directory survived --
        the trust sidecar's own retirement (round 4's fix) never got a
        chance to fire. Only the audit_log.json write and its console line
        are conditional on there being something to write.
        """
        try:
            from socr.core.audit_log import build_run_audit

            audit = build_run_audit(state)
            audit_path = doc_dir / "audit_log.json"
            if audit.events:
                audit.save(audit_path)
                if not self.config.quiet:
                    console.print(f"  [dim]Audit log: {audit_path} ({audit.summary_line()})[/dim]")
            elif audit_path.exists() and not getattr(state, "resumed_pages", None):
                if getattr(state, "status", None) is DocumentStatus.SUCCESS:
                    # Only remove a stale audit_log.json on a genuinely fresh, clean
                    # SUCCESS run (no resumed pages whose un-replayed prior-run events
                    # could be silently lost).
                    audit_path.unlink()
                else:
                    # Fresh non-SUCCESS run with zero new events: preserve the prior
                    # run's audit log under audit_log.prev.json so evidence is kept
                    # without misattributing old events to the new failed run.
                    audit_path.replace(doc_dir / "audit_log.prev.json")
            return self._write_tables_trust(state, audit, doc_dir, records=records) is not False
        except Exception as exc:  # never lose output over an audit-log write
            logger.warning("audit log write failed (non-fatal): %s", exc)
            return False

    def _write_tables_trust(
        self, state: DocumentState, audit, doc_dir: Path, records: list | None = None
    ) -> bool:
        """GH-95: write tables_trust.json beside audit_log.json.

        Separate file rather than an inline callout in the assembled markdown:
        the ``.md`` is produced by ``_rewrite_all_fragments``, whose byte-identity
        with whole-doc assembly is guarded by golden tests, and #95 accepts a
        sidecar. Prose-only pages therefore stay unmarked in the corpus.

        Non-fatal by the same rule as the audit log: returns ``False`` on failure
        so assemble keeps metadata provisional instead of stamping ``completed``
        next to a stale trust file.

        ``records``: #659 round 3, same reason as ``_tables_trust_note``'s
        parameter of the same name -- lets ``LABEL_UNVERIFIED_KIND`` resolve
        off the final winning candidate instead of raw event history.
        """
        try:
            from socr.core.tables_trust import (
                build_tables_trust,
                row_corroborated_pages_from_records,
            )

            label_pages = (
                frozenset(self._label_unverified_pages(records)) if records is not None else None
            )
            ditto_pages = (
                frozenset(self._ditto_unresolved_pages(records)) if records is not None else None
            )
            row_corrob_pages = (
                row_corroborated_pages_from_records(records) if records is not None else None
            )
            trust = build_tables_trust(
                state.handle.filename,
                audit.events,
                label_unverified_pages=label_pages,
                ditto_unresolved_pages=ditto_pages,
                row_corroborated_pages=row_corrob_pages,
                native_cell_advisory=not self.config.native_cell_gating,
            )
            trust_path = doc_dir / "tables_trust.json"
            if not trust.pages and not trust.advisory_native_cell_pages:
                # #659 round 4 (Astra P2): every table trusted on THIS run.
                # A prior run's ``tables_trust.json`` in the same directory
                # (e.g. an earlier attempt whose label doubt has since
                # retired via ``label_unverified_pages``) must not survive as
                # a stale artifact -- the file's own contract is "absent
                # means clean", so an untrusted_pages entry left behind after
                # retirement lies about the CURRENT run. Remove it if
                # present; a genuinely clean run where the file never
                # existed is unaffected (no-op, matching the pre-#659
                # "nothing to write" behaviour).
                if trust_path.exists():
                    trust_path.unlink()
                return True
            trust.save(trust_path)
            if not self.config.quiet:
                console.print(f"  [yellow]Table trust:[/yellow] {trust.summary_line()}")
            return True
        except Exception as exc:
            logger.warning("tables_trust.json write failed (non-fatal): %s", exc)
            return False

    def _print_ran_without(self) -> None:
        """#1080: the end-of-run line naming the tools this run went without."""
        if self.ran_without:
            console.print(
                f"[yellow]Ran without:[/yellow] {', '.join(self.ran_without)} "
                "(--allow-missing; see 'socr preflight')"
            )

    def _print_summary(self, result: EngineResult, state: DocumentState) -> None:
        """Print a final summary line."""
        if result.success:
            status_str = "[green]Success[/green]"
        else:
            status_str = f"[red]{result.status.value}[/red]"

        from socr.core.cli_diagnostics import format_timings_summary_line

        extra = format_timings_summary_line(rollup_page_timings(state))
        console.print(f"\n{status_str} | {result.engine} | {result.processing_time:.1f}s{extra}")
        self._print_ran_without()
        if state.pages_needing_repair:
            console.print(
                f"[yellow]{len(state.pages_needing_repair)} page(s) still failing[/yellow]"
            )
        if result.error:
            console.print(f"[dim]{result.error}[/dim]")
