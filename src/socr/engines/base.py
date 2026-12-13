"""Base engine adapters for socr.

Two engine families:
  - BaseEngine: CLI-based, one subprocess per document (standard mode)
  - BaseHTTPEngine: HTTP API, per-page processing (HPC mode with vLLM)
"""

import logging
import re
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path

from ocr_output_contract import (
    doc_dir_for,
    markdown_path_for,
    relative_key,
    resolve_output_root,
    split_native_pages,
)

from socr.core.config import PipelineConfig
from socr.core.normalizer import OutputNormalizer
from socr.core.result import (
    DocumentStatus,
    EngineResult,
    FailureMode,
    FigureInfo,
    PageOutput,
    PageStatus,
)

logger = logging.getLogger(__name__)

_normalizer = OutputNormalizer()


#: Placeholders an engine CLI writes INSTEAD of text when it failed a page (GH-1020).
#: Each is matched against a whole stripped LINE, never as a substring, so a
#: page that quotes the marker inside a sentence is not touched. Sources (sibling repos):
#:  - qwen-ocr-cli ``qwen_ocr/processor.py::_ocr_pages`` writes
#:    ``*[OCR failed for page {idx}]*`` (``idx`` = 1-based position in the image dir) and
#:    records the real reason in ``DocResult.page_errors`` / metadata.json ``error``.
#:  - qwen-ocr-cli ``processor.py::_write_document`` and mistral-ocr-cli
#:    ``mistral_ocr/processor.py`` write ``*[OCR Failed]*`` for a document with no pages.
#: Other CLIs (gemini, marker, glm, deepseek, nougat) write no placeholder: they
#: skip the page file and exit non-zero, already handled as CLI_ERROR/EMPTY_OUTPUT.
CLI_FAILURE_PLACEHOLDERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*\[OCR failed for page \d+\]\*"),
    re.compile(r"\*\[OCR Failed\]\*"),
)


#: gemini-ocr-cli logs an empty model answer (HTTP 200, no text) as
#: ``Error processing <dir>/<stem>.png: Empty response: finish_reason...`` and then
#: writes its failure placeholder for that page (Rorqual job 23180840, p.60).
#: The same message carries the finish reason. A refusal (``RECITATION``, ``SAFETY``,
#: ...) is reported this way too, but it is the model declining, handled as such below;
#: only a finish reason that is absent, ``STOP`` or unspecified is an empty answer.
_EMPTY_RESPONSE_STDERR = re.compile(r"empty response", re.IGNORECASE)
_FINISH_REASON = re.compile(r"finish_reason=(?:FinishReason\.)?(\w+)")
_EMPTY_ANSWER_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_UNSPECIFIED"})


def apply_nonzero_cli_note(output: PageOutput, cli_note: str) -> PageOutput:
    """Demote a SUCCESS PageOutput when an unexplained non-zero CLI exit occurred (#1458).

    Non-empty cleaned text is preserved as WARNING / audit_passed=False /
    CLI_ERROR with ``error=cli_note``, without losing salvageable bytes on
    disk. The non-SUCCESS check sits inside each judge's ``assess()``
    (``output.status != SUCCESS`` rejects), so a demoted page is still judged
    and then rejected -- never judged back to SUCCESS. An empty cleaned
    output (e.g. a blank-page sentinel) cannot be trusted from a crashed CLI
    and fails as ERROR / CLI_ERROR.
    """
    if (output.text or "").strip():
        return replace(
            output,
            status=PageStatus.WARNING,
            failure_mode=FailureMode.CLI_ERROR,
            audit_passed=False,
            error=cli_note,
        )
    return replace(
        output,
        text="",
        status=PageStatus.ERROR,
        failure_mode=FailureMode.CLI_ERROR,
        audit_passed=False,
        error=f"CLI reported blank page on non-zero exit for page {output.page_num} ({cli_note})",
    )


def reports_empty_response(stderr: str, stem: str) -> bool:
    """True when the CLI's stderr says the model's answer for page ``stem`` was empty."""
    for line in stderr.splitlines():
        if f"{stem}.png" not in line or not _EMPTY_RESPONSE_STDERR.search(line):
            continue
        reason = _FINISH_REASON.search(line)
        if reason is None or reason.group(1) in _EMPTY_ANSWER_FINISH_REASONS:
            return True
    return False


def is_cli_failure_placeholder(text: str | None) -> bool:
    """True when ``text`` carries a CLI failure marker on a line of its own.

    A marker line anywhere means part of the page is missing (the CLI failed the page, or
    one section of an aggregate), so the whole page is a failure, never a partial SUCCESS.
    A marker quoted inside a sentence is not a line of its own and is left alone. A page
    whose entire text is a marker string is classed as a failure too; that is not a
    plausible real page.
    There is deliberately no code-fence exemption: fence tracking can be fooled (a toggled
    fence hides a real marker), and a paper whose content is itself a literal marker line
    is effectively impossible, so this fails closed. Callers check the raw text AND the
    cleaned text and fail if either matches.
    """
    if not text:
        return False
    return any(
        p.fullmatch(line.strip()) for line in text.splitlines() for p in CLI_FAILURE_PLACEHOLDERS
    )


def sanitize_filename(name: str) -> str:
    """Sanitize a filename for use as a directory name."""
    return "".join(c if c.isalnum() or c in "._- " else "_" for c in name).strip()


def _upright_rotation_for(page) -> int:
    """Rotation in degrees that makes ``page``'s dominant text read horizontally.

    Returns 0 whenever the page is already horizontal, has no directional
    evidence, or cannot be inspected -- rendering unrotated is the status quo, so
    a failure here must never be worse than not having tried (fail-open by
    design; the caller has no fallback if this raises mid-render).
    """
    from socr.core.born_digital import upright_rotation_for

    return upright_rotation_for(page)


class BaseEngine(ABC):
    """Abstract base class for CLI-based OCR engines.

    Each engine wraps a sibling CLI tool (gemini-ocr, nougat-ocr, etc.). Every
    engine now emits the family-wide *canonical* output structure via the shared
    ``ocr-output-contract`` package, so read-back is the same for all of them:

        ``<output_dir>/<rel/dir>/<stem>/<stem>.md``

    where ``<rel/dir>`` mirrors the input's path relative to the scanned root.
    socr passes a single file (the PDF, or a page-image directory) and reads the
    one aggregated ``<stem>.md`` back via the contract's path helpers — no
    per-engine layout special-casing and no ``rglob`` guessing.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Engine identifier (matches EngineType value)."""
        ...

    @property
    @abstractmethod
    def cli_command(self) -> str:
        """The CLI binary name (e.g., 'gemini-ocr', 'nougat-ocr')."""
        ...

    @property
    def model_version(self) -> str:
        """Model version string. Override in subclasses that know their model."""
        return ""

    def resolved_model_version(self, config: PipelineConfig) -> str:
        """The model id ACTUALLY used for this run, for the manifest fingerprint.

        The static :attr:`model_version` property is a hardcoded literal that
        does not track ``--model`` overrides (e.g. gemini hardcodes
        ``gemini-3-flash-preview`` while the CLI is invoked with
        ``config.gemini_model``). The manifest fingerprint must reflect the
        RESOLVED model so a model swap invalidates the cache.

        Resolution: read ``config.<name>_model`` when the engine exposes a
        configurable model attribute; fall back to the static literal otherwise.
        """
        configured = getattr(config, f"{self.name}_model", None)
        if isinstance(configured, str) and configured.strip():
            return configured
        return self.model_version

    def fingerprint_determinants(self, config: PipelineConfig) -> tuple[str, str | None]:
        """Return ``(backend, task)`` for the run fingerprint.

        Mirrors the resolved-model logic: a swap of backend or task must
        invalidate the cache. Engines without a configurable backend report
        ``"socr"`` (the orchestrator's umbrella backend) and ``None`` task.
        """
        backend = getattr(config, f"{self.name}_backend", None)
        task = getattr(config, f"{self.name}_task", None)
        backend_str = backend if isinstance(backend, str) and backend.strip() else "socr"
        task_str = task if isinstance(task, str) and task.strip() else None
        return backend_str, task_str

    def is_available(self) -> bool:
        """Check if the CLI tool is installed and callable."""
        try:
            result = subprocess.run(
                [self.cli_command, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, FileNotFoundError):
            return False

    def process_document(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> EngineResult:
        """Process a PDF document via CLI subprocess.

        Calls the CLI once on the whole PDF, reads the output markdown.
        Returns EngineResult with a single PageOutput containing the full text.
        """
        start_time = time.time()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir)
            cmd = self._build_command(pdf_path, tmp_out, config)

            logger.info(f"[{self.name}] Running: {' '.join(cmd)}")

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=config.timeout,
                )

                if result.returncode != 0:
                    stderr = result.stderr.strip() if result.stderr else "Unknown error"
                    logger.error(f"[{self.name}] CLI failed: {stderr}")
                    return EngineResult(
                        document_path=pdf_path,
                        engine=self.name,
                        status=DocumentStatus.ERROR,
                        failure_mode=FailureMode.CLI_ERROR,
                        error=f"CLI exited {result.returncode}: {stderr[:500]}",
                        processing_time=time.time() - start_time,
                        model_version=self.resolved_model_version(config),
                    )

                # Read output markdown
                markdown = self._read_output(pdf_path, tmp_out)
                if markdown is None:
                    return EngineResult(
                        document_path=pdf_path,
                        engine=self.name,
                        status=DocumentStatus.ERROR,
                        failure_mode=FailureMode.EMPTY_OUTPUT,
                        error="CLI produced no output markdown",
                        processing_time=time.time() - start_time,
                        model_version=self.resolved_model_version(config),
                    )

                if is_cli_failure_placeholder(markdown):
                    return EngineResult(
                        document_path=pdf_path,
                        engine=self.name,
                        status=DocumentStatus.ERROR,
                        failure_mode=FailureMode.CLI_ERROR,
                        error="CLI wrote a failure placeholder instead of text",
                        processing_time=time.time() - start_time,
                        model_version=self.resolved_model_version(config),
                    )

                elapsed = time.time() - start_time
                return EngineResult(
                    document_path=pdf_path,
                    engine=self.name,
                    status=DocumentStatus.SUCCESS,
                    pages=[
                        PageOutput(
                            page_num=0,
                            text=markdown,
                            status=PageStatus.SUCCESS,
                            engine=self.name,
                            processing_time=elapsed,
                        )
                    ],
                    processing_time=elapsed,
                    model_version=self.resolved_model_version(config),
                )

            except subprocess.TimeoutExpired:
                return EngineResult(
                    document_path=pdf_path,
                    engine=self.name,
                    status=DocumentStatus.ERROR,
                    failure_mode=FailureMode.TIMEOUT,
                    error=f"Timeout after {config.timeout}s",
                    processing_time=time.time() - start_time,
                    model_version=self.resolved_model_version(config),
                )

    def process_pages(
        self,
        pdf_path: Path,
        page_nums: list[int],
        config: PipelineConfig,
        dpi: int = 200,
        subprocess_timeout: float | None = None,
    ) -> list[PageOutput]:
        """Process specific pages by rendering to images and calling the CLI.

        Renders each page to a PNG image, saves to a temp directory, calls the
        CLI on the directory, and reads back per-page markdown. Returns one
        PageOutput per page with the actual OCR text (no page_num=0 hack).

        Args:
            pdf_path: Path to the source PDF.
            page_nums: 1-indexed page numbers to process.
            config: Pipeline configuration.
            dpi: Render DPI for page images.
            subprocess_timeout: wall-clock bound for THIS CLI call, in
                seconds. ``None`` (the default) falls back to
                ``config.timeout`` -- the whole-document bound, unchanged
                behaviour for every non-agentic caller. GH-172: the agentic
                per-page loop passes its own soft per-provider deadline here
                instead, so a wedged CLI subprocess is killed at the SAME
                bound the loop already reports as its timeout, rather than
                surviving up to ``config.timeout`` (1800s) after the caller
                has moved on. ``subprocess.run(..., timeout=...)`` already
                kills the process on expiry -- this only tightens the bound,
                it does not change the kill mechanism, which was already
                real (unlike the ``ThreadPoolExecutor`` abandonment this
                ticket exists to fix elsewhere).

        Returns:
            List of PageOutput, one per page_num, in the same order.
        """
        import fitz
        from socr.core.pdf import open_pdf
        from PIL import Image

        start_time = time.time()

        with tempfile.TemporaryDirectory() as tmpdir:
            images_dir = Path(tmpdir) / "images"
            images_dir.mkdir()
            cli_out = Path(tmpdir) / "out"

            # Render pages to numbered PNG images
            page_num_to_stem: dict[int, str] = {}
            with open_pdf(pdf_path) as doc:
                for page_num in page_nums:
                    stem = f"page_{page_num:04d}"
                    page_num_to_stem[page_num] = stem
                    page = doc[page_num - 1]
                    # GH-304: a landscape table typeset sideways is handed to the model
                    # rotated, and it reads the axes wrong -- on the reference page qwen
                    # returned the table TRANSPOSED, using row-group labels as column
                    # headers. socr already detects the rotation; it just never acted on
                    # it here. The angle is derived from the page's own writing direction.
                    mat = fitz.Matrix(dpi / 72, dpi / 72)
                    rotation = _upright_rotation_for(page)
                    if rotation:
                        mat = mat.prerotate(rotation)
                    pix = page.get_pixmap(matrix=mat)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    img.save(images_dir / f"{stem}.png")

            # Call CLI on the image directory
            cmd = self._build_command(images_dir, cli_out, config)
            logger.info(f"[{self.name}] Processing {len(page_nums)} pages: {' '.join(cmd)}")

            effective_timeout = (
                subprocess_timeout if subprocess_timeout is not None else config.timeout
            )
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                )
            except subprocess.TimeoutExpired:
                return [
                    PageOutput(
                        page_num=pn,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=f"Timeout after {effective_timeout}s",
                    )
                    for pn in page_nums
                ]

            # Engine CLIs follow a uniform exit policy: nonzero if ANY page
            # failed, while the successful pages' files are already on disk.
            # A wholesale error here would discard those partial results (one
            # RECITATION-blocked page used to nuke a whole 7-page batch, #40).
            # Instead, always read back per page below and fail only the pages
            # that produced nothing, carrying the CLI exit info into their error.
            from socr.routing.cascade_policy import (
                extract_cli_actionable_error,
                parse_token_usage,
            )

            cli_error_note = ""
            if result.returncode != 0:
                detail = extract_cli_actionable_error(
                    result.stderr or "",
                    result.stdout or "",
                    returncode=result.returncode,
                )
                cli_error_note = f"CLI exited {result.returncode}: {detail}"
                logger.warning(f"[{self.name}] {cli_error_note} — attempting per-page salvage")
            else:
                combined = f"{result.stdout or ''}\n{result.stderr or ''}".lower()
                if "no supported files found" in combined or "no supported files" in combined:
                    tail = extract_cli_actionable_error(
                        result.stderr or "",
                        result.stdout or "",
                        returncode=result.returncode,
                    )
                    cli_error_note = (
                        tail or "CLI exit 0 but input was not accepted (no output files)"
                    )
                    logger.warning(f"[{self.name}] {cli_error_note}")
            inp_tok, out_tok = parse_token_usage(result.stderr or "", result.stdout or "")

            # Read per-page output: CLI writes {cli_out}/{stem}/{stem}.md
            elapsed = time.time() - start_time
            outputs: list[PageOutput] = []
            # A page can come back empty because the model REFUSED, not failed.
            # Gemini's recitation/copyright filter blocks verbatim output of
            # memorized (famous) text and skips that page's file, logging
            # "finish_reason=...RECITATION" to stderr. Detect it so repair can
            # escalate to an open model instead of uselessly retrying Gemini.
            stderr_text = result.stderr or ""
            recitation_in_stderr = "RECITATION" in stderr_text

            # Aggregated read-back (qwen and other canon engines that fold a
            # dir-of-images into ONE '## Page N' doc instead of per-page files).
            # Returns {page_num: text} mapped to socr's original page numbers, or
            # an all-pages count-mismatch error, or None when no aggregate exists.
            aggregate, aggregate_error = self._read_aggregated_pages(
                cli_out, images_dir, page_num_to_stem
            )
            if aggregate_error is not None:
                # A miscounted aggregate cannot be mapped to socr's page numbers
                # safely, so this stays all-pages; carry the CLI exit info too.
                if cli_error_note:
                    aggregate_error = f"{aggregate_error} ({cli_error_note})"
                return [
                    PageOutput(
                        page_num=pn,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.EMPTY_OUTPUT,
                        audit_passed=False,
                        error=aggregate_error,
                    )
                    for pn in page_nums
                ]

            has_cli_reported_page_failure = False
            has_unexplained_page_failure = False
            for page_num in page_nums:
                stem = page_num_to_stem[page_num]
                text = self._read_page_output(stem, cli_out, scan_root=images_dir)
                # Fall back to the aggregated split when there is no per-page file.
                if not text and aggregate is not None:
                    text = aggregate.get(page_num)
                # A page file holding nothing or only whitespace is an empty answer: never
                # a SUCCESS page with no text. Judged on the raw bytes: an engine's own
                # sentinel (Marker's ``[MISSING_PAGE_EMPTY:n]``) is not a provider failure.
                empty_answer = reports_empty_response(stderr_text, stem) or (
                    text is not None and not text.strip()
                )

                if empty_answer:
                    if reports_empty_response(stderr_text, stem):
                        has_cli_reported_page_failure = True
                    else:
                        has_unexplained_page_failure = True
                    logger.warning(
                        f"[{self.name}] page {page_num}: empty answer"
                        + (f" ({cli_error_note})" if cli_error_note else "")
                    )
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=FailureMode.EMPTY_RESPONSE,
                            audit_passed=False,
                            error=(
                                f"empty answer for page {page_num}"
                                + (f" ({cli_error_note})" if cli_error_note else "")
                            ),
                        )
                    )
                elif text and (
                    is_cli_failure_placeholder(text)
                    or is_cli_failure_placeholder(self._clean_output(text, self.name))
                ):
                    # GH-1020: the CLI reported this page as failed and wrote a marker
                    # instead of text. It is a failure, not content: no judge call, the
                    # ladder moves on, and the marker never reaches the output.
                    has_cli_reported_page_failure = True
                    logger.warning(
                        f"[{self.name}] page {page_num}: CLI wrote a failure placeholder"
                        + (f" ({cli_error_note})" if cli_error_note else "")
                    )
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=FailureMode.CLI_ERROR,
                            audit_passed=False,
                            error=(
                                f"CLI reported OCR failure for page {page_num}"
                                + (f" ({cli_error_note})" if cli_error_note else "")
                            ),
                        )
                    )
                elif (
                    text
                    and not self._clean_output(text, self.name).strip()
                    and not (OutputNormalizer.is_engine_blank_page_sentinel(text))
                ):
                    # The engine answered, but cleaning left nothing (a bare code fence,
                    # think tags, ...). Not an empty provider answer -- the provider said
                    # something -- and not a page: fail it, never SUCCESS with no text.
                    has_unexplained_page_failure = True
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=FailureMode.EMPTY_OUTPUT,
                            audit_passed=False,
                            error=(
                                f"answer for page {page_num} held no text after cleaning"
                                + (f" ({cli_error_note})" if cli_error_note else "")
                            ),
                        )
                    )
                elif text:
                    text = self._clean_output(text, self.name)
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            text=text,
                            status=PageStatus.SUCCESS,
                            engine=self.name,
                            processing_time=elapsed / len(page_nums),
                            audit_passed=True,
                            llm_input_tokens=inp_tok,
                            llm_output_tokens=out_tok,
                        )
                    )
                elif recitation_in_stderr and stem in stderr_text:
                    has_cli_reported_page_failure = True
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=FailureMode.RECITATION,
                            audit_passed=False,
                            error=(
                                "model refused (RECITATION: copyright/recitation "
                                "filter blocked verbatim output)"
                                + (f" ({cli_error_note})" if cli_error_note else "")
                            ),
                        )
                    )
                else:
                    has_unexplained_page_failure = True
                    outputs.append(
                        PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=(
                                FailureMode.CLI_ERROR
                                if cli_error_note
                                else FailureMode.EMPTY_OUTPUT
                            ),
                            audit_passed=False,
                            error=(
                                f"No output for page {page_num}"
                                + (f" ({cli_error_note})" if cli_error_note else "")
                            ),
                            llm_input_tokens=inp_tok,
                            llm_output_tokens=out_tok,
                        )
                    )

            # #1458: Under #40's uniform exit policy a multi-page batch can exit 1
            # because the CLI explicitly reported a per-page failure (RECITATION,
            # a CLI failure placeholder, or an empty-response line in stderr) with
            # no unexplained missing/truncated pages, leaving valid siblings to be
            # salvaged as SUCCESS. Signal kills (e.g. 137) or unexplained failures
            # are never masked: demote every SUCCESS page in all other cases.
            explained_partial_exit = (
                result.returncode == 1
                and has_cli_reported_page_failure
                and not has_unexplained_page_failure
            )
            if cli_error_note and not explained_partial_exit:
                outputs = [
                    apply_nonzero_cli_note(o, cli_error_note)
                    if o.status == PageStatus.SUCCESS
                    else o
                    for o in outputs
                ]

            return outputs

    def _read_page_output(
        self, stem: str, output_dir: Path, scan_root: Path | None = None
    ) -> str | None:
        """Read output markdown for a single page image, canonical-first.

        Each rendered page image ``<stem>.png`` lives under ``scan_root`` and the
        engine was invoked with ``-o <output_dir>``. For a per-page-writing engine
        the canon places its output at ``doc_dir_for(output_dir, "<stem>.png")``,
        i.e. ``<output_dir>/<stem>_png/<stem>.md`` (``doc_dir_for`` disambiguates
        the non-PDF ``.png`` extension as ``<stem>_png``; the page image has no
        subdirectory, so the mirrored rel dir is empty). We resolve that exact
        path via the contract's helpers FIRST (keyed on the ``.png`` rel key, so
        the ``_png`` folder is computed correctly — never hand-built).

        socr ships independently of the sibling engine CLIs, so a not-yet-
        converged (or legacy) engine may write a non-canonical layout. To avoid
        silently yielding an EMPTY page for the DEFAULT per-page pipeline path,
        we keep a GUARDED legacy fallback ladder after the canonical path:

          1. canonical ``<output_dir>/<stem>_png/<stem>.md``  (preferred)
          2. flat ``<output_dir>/<stem>.md``
          3. sanitized-stem variants (``<sanitized>/<sanitized>.md`` + flat)
          4. a LOUD, stem-filtered ``rglob`` net (warns expected-vs-found)

        Each non-canonical hit is logged as an anomaly so divergence surfaces
        rather than passing silently. ``scan_root`` defaults to ``output_dir``
        for backwards compatibility, but callers should pass the image directory
        the page was rendered into so the relative key matches what the engine
        mirrored.
        """
        root = scan_root if scan_root is not None else output_dir
        rel_key = relative_key(root / f"{stem}.png", root)
        doc_dir = doc_dir_for(output_dir, rel_key)
        md_path = markdown_path_for(doc_dir, rel_key)
        if md_path.exists():
            return md_path.read_text(encoding="utf-8")

        legacy = self._legacy_page_md(stem, output_dir, expected=md_path)
        if legacy is not None:
            return legacy.read_text(encoding="utf-8")
        return None

    def _legacy_page_md(self, stem: str, output_dir: Path, *, expected: Path) -> Path | None:
        """Guarded legacy read-back for a single page (non-canonical layouts).

        Tries flat and sanitized-stem variants, then a stem-filtered ``rglob``
        net. Returns the resolved path (logging the anomaly) or ``None``. The
        rglob net requires the filename stem to match the page stem so a stray
        aggregate ``images.md`` (qwen's pre-canon layout) cannot be mistaken for
        a specific page; it also guards against symlinks escaping ``output_dir``.
        """
        sanitized = sanitize_filename(stem)
        candidates = [
            output_dir / f"{stem}.md",
            output_dir / sanitized / f"{sanitized}.md",
            output_dir / f"{sanitized}.md",
        ]
        for cand in candidates:
            if cand != expected and cand.exists():
                logger.warning(
                    f"[{self.name}] Canonical page output {expected} missing; "
                    f"using non-canonical {cand} (legacy layout fallback)"
                )
                return cand

        # Stem-filtered rglob net: only files whose stem matches the page stem
        # (canonical or sanitized), so an aggregate/stray .md is never returned.
        wanted_stems = {stem, sanitized}
        for md_file in sorted(output_dir.rglob("*.md")):
            if md_file.stem not in wanted_stems:
                continue
            if not md_file.resolve().is_relative_to(output_dir.resolve()):
                logger.warning(f"[{self.name}] Skipping symlink outside output dir: {md_file}")
                continue
            logger.warning(
                f"[{self.name}] Canonical page output {expected} missing; "
                f"using non-canonical {md_file} via stem-filtered rglob fallback"
            )
            return md_file
        return None

    def _read_aggregated_pages(
        self,
        cli_out: Path,
        images_dir: Path,
        page_num_to_stem: dict[int, str],
    ) -> tuple[dict[int, str] | None, str | None]:
        """Recover per-page text from a canon engine's AGGREGATED output.

        Some canon engines (qwen) treat the rendered page-image directory as ONE
        document and emit a single ``<images_dir.stem>/<images_dir.stem>.md`` with
        ``## Page N`` headers, rather than one ``.md`` per input image. socr's
        per-page read-back then finds no per-page files and would record every
        page as ``EMPTY_OUTPUT``. This recovers the pages by splitting that
        aggregate on the canonical headers and mapping each section back to the
        original socr page number.

        Returns ``(mapping, None)`` where ``mapping`` is ``{original_page_num:
        text}``; ``(None, None)`` when no aggregate exists (per-page engines);
        or ``(None, error)`` when the aggregate's page count does not match the
        number of rendered images (a corrupt/truncated aggregate — fail ALL pages
        rather than silently mis-aligning the mapping).

        Mapping rule (ordering-safe): qwen orders its ``## Page N`` sections by the
        SORTED image filenames it saw, so we map the k-th split section to the
        page whose rendered image is k-th in filename-sorted order — NOT to
        ``page_nums[k-1]`` (``page_nums`` may be non-contiguous / non-ascending).
        """
        # Locate the aggregate by the contract's canonical helpers (no glob).
        # A canon engine invoked as ``<engine> process <images_dir> -o <cli_out>``
        # treats the pure page-image dir as ONE document and writes its aggregate
        # at ``resolve_output_root(images_dir, cli_out)/<images_dir_stem>/<images_dir_stem>.md``.
        # Round-3 fix: resolve the root through ``resolve_output_root`` keyed on
        # the IMAGES dir (rather than hardcoding ``cli_out`` as the root) so the
        # path matches the engine's own computation exactly even if ``-o``
        # resolution semantics change. With ``-o cli_out`` given,
        # ``resolve_output_root(images_dir, cli_out) == cli_out``; the engine's
        # ``scan_root`` for a single image-dir document is ``images_dir.parent``,
        # so its ``rel_key`` is the dir name and ``doc_dir_for`` mirrors it.
        agg_root = resolve_output_root(images_dir, cli_out)
        rel_key = relative_key(images_dir, images_dir.parent)
        agg_doc_dir = doc_dir_for(agg_root, rel_key)
        agg_md = markdown_path_for(agg_doc_dir, rel_key)
        if not agg_md.exists():
            return None, None

        try:
            blob = agg_md.read_text(encoding="utf-8")
        except OSError as exc:
            return None, f"aggregate read failed: {exc}"

        sections = split_native_pages(self._clean_output(blob, self.name))
        if is_cli_failure_placeholder(blob):
            # GH-1020: check the RAW file before cleaning, which strips frontmatter and
            # can hide a marker. Keep the raw section wherever it carries one so the
            # caller's check sees it; if the sections no longer line up, fail every page.
            raw_sections = split_native_pages(blob)
            if len(raw_sections) == len(sections):
                sections = [
                    raw if is_cli_failure_placeholder(raw) else clean
                    for raw, clean in zip(raw_sections, sections, strict=True)
                ]
            else:
                sections = [blob] * len(sections)
        # Engine-saw order: the SAME filename sort the canon engine applies to the
        # image dir. Each rendered image stem is page_{orig:04d}, so a filename
        # sort yields ascending original page order — robust to a non-ascending
        # page_nums request.
        engine_order = sorted(page_num_to_stem.items(), key=lambda kv: f"{kv[1]}.png")
        ordered_page_nums = [orig for orig, _stem in engine_order]

        if len(sections) != len(ordered_page_nums):
            return (
                None,
                (
                    f"aggregated output page count mismatch at {agg_md}: "
                    f"split {len(sections)} section(s) but rendered "
                    f"{len(ordered_page_nums)} image(s)"
                ),
            )
        return {orig: sections[i] for i, orig in enumerate(ordered_page_nums)}, None

    @abstractmethod
    def _build_command(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> list[str]:
        """Build the CLI command for this engine."""
        ...

    def _read_output(self, pdf_path: Path, output_dir: Path) -> str | None:
        """Read the aggregated markdown from the CLI's output dir, canonical-first.

        Every engine now emits the canonical structure (via
        ``ocr-output-contract``): ``<output_dir>/<stem>/<stem>.md`` for a
        single-file PDF input. We resolve that path with the contract helpers
        FIRST, then fall back through a GUARDED legacy ladder so a not-yet-
        converged or legacy engine surfaces (logged) rather than silently
        yielding an empty document:

          1. canonical ``<output_dir>/<stem>/<stem>.md``  (preferred)
          2. flat ``<output_dir>/<stem>.md``
          3. sanitized-stem variants (``<sanitized>/<sanitized>.md`` + flat)
          4. a LOUD, stem-filtered ``rglob`` net (no longer returns the first
             arbitrary ``.md`` — only one whose stem matches the doc stem)
        """
        scan_root = pdf_path.parent
        rel_key = relative_key(pdf_path, scan_root)
        doc_dir = doc_dir_for(output_dir, rel_key)
        md_path = markdown_path_for(doc_dir, rel_key)
        if md_path.exists():
            return self._clean_unless_failed(md_path.read_text(encoding="utf-8"))

        legacy = self._legacy_page_md(pdf_path.stem, output_dir, expected=md_path)
        if legacy is not None:
            return self._clean_unless_failed(legacy.read_text(encoding="utf-8"))
        return None

    def _clean_unless_failed(self, raw: str) -> str:
        """Clean ``raw`` -- but hand back the RAW text when it carries a failure marker.

        GH-1020: ``_clean_output`` strips frontmatter, which can hide a marker line, so the
        check runs on the raw file and its verdict rides on the returned text.
        """
        return raw if is_cli_failure_placeholder(raw) else self._clean_output(raw, self.name)

    @staticmethod
    def _clean_output(text: str, engine: str = "") -> str:
        """Remove frontmatter, metadata headers, and normalize CLI output.

        Handles:
          - YAML frontmatter (--- ... ---)
          - Metadata headers (# OCR Results + **Original File:** + **Processed:** + ---)
          - Engine-specific artifact cleanup (via OutputNormalizer)
          - Generic markdown normalization (line endings, whitespace, unicode)
        """
        # Strip YAML frontmatter
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                text = parts[2].strip()

        # Strip metadata header block (mistral-ocr format):
        # # OCR Results\n\n**Original File:**...\n**Full Path:**...\n**Processed:**...\n\n---
        # Requires at least one metadata line to avoid stripping real "# OCR Results" headings
        text = re.sub(
            r"^#\s*OCR Results\s*\n+"
            r"(?:\*\*(?:Original File|Full Path|Processed|Processing Time):\*\*[^\n]*\n)+"
            r"\s*(?:---\s*\n)?",
            "",
            text,
        ).strip()

        # Apply engine-specific + generic normalization
        text = _normalizer.normalize(text, engine=engine)

        return text


class BaseHTTPEngine(ABC):
    """Abstract base class for HTTP API engines (vLLM, HPC mode).

    These engines call a local vLLM server per-page via OpenAI-compatible API.
    They are NOT CLI-based — they use httpx to talk to a running server.
    """

    def __init__(self) -> None:
        self._initialized: bool = False

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    def model_version(self) -> str:
        """Model version string. Override in subclasses."""
        return ""

    @abstractmethod
    def initialize(self) -> bool:
        """Connect to the server and verify it's ready."""
        ...

    def is_available(self) -> bool:
        """Check if the engine can be initialized."""
        return self._initialized or self.initialize()

    @abstractmethod
    def process_image(self, image: "Image.Image", page_num: int = 1) -> PageOutput:
        """Process a single page image and return structured output."""
        ...

    def describe_figure(
        self,
        image: "Image.Image",
        figure_type: str = "unknown",
        context: str = "",
    ) -> FigureInfo:
        """Describe a figure image. Override in subclasses that support this."""
        return FigureInfo(
            figure_num=0,
            page_num=0,
            figure_type=figure_type,
            description="Figure description not supported by this engine",
        )

    def close(self) -> None:
        """Clean up resources."""
        pass

    @staticmethod
    def _create_success_result(
        page_num: int,
        text: str,
        engine: str = "",
        confidence: float = 0.0,
        processing_time: float = 0.0,
    ) -> PageOutput:
        return PageOutput(
            page_num=page_num,
            text=text,
            status=PageStatus.SUCCESS,
            engine=engine,
            processing_time=processing_time,
            confidence=confidence,
        )

    @staticmethod
    def _create_error_result(
        page_num: int,
        error: str,
        failure_mode: FailureMode = FailureMode.API_ERROR,
    ) -> PageOutput:
        return PageOutput(
            page_num=page_num,
            status=PageStatus.ERROR,
            failure_mode=failure_mode,
            error=error,
            # PageOutput defaults audit_passed=True; an ERROR output claiming
            # a passing audit gets promoted to best_output by apply_result
            # and ships as clean (review finding, issue #39).
            audit_passed=False,
        )
