"""Cohere Parse engine adapter.

Calls the Cohere Parse REST API (``POST https://api.cohere.com/v2/parse``,
default model ``parse-v5.1``) directly via stdlib ``urllib.request`` whenever
``COHERE_API_KEY`` is set — no external CLI or SDK is required. Rotates
sideways landscape pages upright before rendering to PNG so tables arrive in
reading orientation.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from socr.core.born_digital import upright_rotation_for
from socr.core.config import PipelineConfig
from socr.core.pdf import open_pdf
from socr.core.result import (
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.engines.base import BaseEngine

logger = logging.getLogger(__name__)

COHERE_PARSE_API_URL = "https://api.cohere.com/v2/parse"
DEFAULT_COHERE_PARSE_MODEL = "parse-v5.1"
_MAX_ERROR_BODY_CHARS = 300


def _cohere_api_key() -> str:
    return (os.environ.get("COHERE_API_KEY") or "").strip()


def _cohere_api_url() -> str:
    return (os.environ.get("COHERE_PARSE_API_URL") or COHERE_PARSE_API_URL).strip()


def _render_upright_page_png_bytes(pdf_path: Path, page_num: int, dpi: int) -> bytes:
    """Render ``page_num`` (1-indexed) upright as PNG bytes."""
    import fitz

    with open_pdf(pdf_path) as doc:
        single = fitz.open()
        try:
            single.insert_pdf(doc, from_page=page_num - 1, to_page=page_num - 1)
            page = single[0]
            rot = upright_rotation_for(page)
            if rot:
                page.set_rotation((page.rotation + rot) % 360)
            scale = max(int(dpi), 250) / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            return bytes(pix.tobytes("png"))
        finally:
            single.close()


def _call_cohere_parse_api(
    png_bytes: bytes,
    *,
    api_key: str,
    model: str,
    timeout: float,
    api_url: str | None = None,
) -> dict[str, Any]:
    """POST a single-page PNG to Cohere's ``/v2/parse`` endpoint and parse JSON."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = json.dumps(
        {
            "model": model,
            "document": {
                "type": "image_url",
                "image_url": f"data:image/png;base64,{b64}",
            },
            "output_format": "markdown",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url or _cohere_api_url(),
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Cohere Parse API returned non-object JSON: {type(parsed).__name__}")
    return parsed


def _extract_cohere_markdown(data: dict[str, Any]) -> str:
    """Extract concatenated page markdown from a Cohere ``/v2/parse`` response."""
    pages = data.get("pages")
    if isinstance(pages, list):
        parts: list[str] = []
        for entry in pages:
            if not isinstance(entry, dict):
                continue
            md = entry.get("markdown")
            if isinstance(md, dict):
                content = md.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content.strip())
            elif isinstance(md, str) and md.strip():
                parts.append(md.strip())
        if parts:
            return "\n\n".join(parts)
    top_md = data.get("markdown")
    if isinstance(top_md, str):
        return top_md.strip()
    if isinstance(top_md, dict) and isinstance(top_md.get("content"), str):
        return top_md["content"].strip()
    return ""


def _sanitize_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if body:
        body = " ".join(body.split())[:_MAX_ERROR_BODY_CHARS]
        return f"Cohere Parse HTTP {exc.code}: {body}"
    return f"Cohere Parse HTTP {exc.code}: {exc.reason}"


class CohereEngine(BaseEngine):
    """Direct Cohere Parse REST API adapter (no external CLI or SDK required)."""

    @property
    def name(self) -> str:
        return "cohere"

    @property
    def cli_command(self) -> str:
        return "cohere-parse"

    @property
    def model_version(self) -> str:
        return DEFAULT_COHERE_PARSE_MODEL

    def resolved_model_version(self, config: PipelineConfig) -> str:
        return (getattr(config, "cohere_model", "") or self.model_version).strip()

    def is_available(self) -> bool:
        return bool(_cohere_api_key())

    def _build_command(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> list[str]:
        return [
            self.cli_command,
            str(pdf_path),
            "-o",
            str(output_dir),
            "--model",
            self.resolved_model_version(config),
        ]

    def process_pages(
        self,
        pdf_path: Path,
        page_nums: list[int],
        config: PipelineConfig,
        dpi: int = 200,
        subprocess_timeout: float | None = None,
    ) -> list[PageOutput]:
        """OCR individual pages directly via ``POST https://api.cohere.com/v2/parse``."""
        api_key = _cohere_api_key()
        if not api_key:
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error="COHERE_API_KEY not set",
                )
                for pn in page_nums
            ]

        model = self.resolved_model_version(config)
        total_budget = (
            float(subprocess_timeout) if subprocess_timeout is not None else float(config.timeout)
        )
        deadline = time.monotonic() + total_budget
        outputs: list[PageOutput] = []

        for page_num in page_nums:
            page_start = time.time()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=f"Cohere Parse timeout budget ({total_budget:.0f}s) exhausted",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            try:
                png_bytes = _render_upright_page_png_bytes(pdf_path, page_num, dpi=dpi)
            except Exception as exc:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=f"Cohere page render failed: {exc}",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            try:
                data = _call_cohere_parse_api(
                    png_bytes,
                    api_key=api_key,
                    model=model,
                    timeout=max(1.0, remaining),
                )
            except (TimeoutError, socket.timeout):
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=f"Cohere Parse timed out after {remaining:.1f}s",
                        processing_time=time.time() - page_start,
                    )
                )
                continue
            except urllib.error.HTTPError as exc:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_sanitize_http_error(exc),
                        processing_time=time.time() - page_start,
                    )
                )
                continue
            except (urllib.error.URLError, OSError, ValueError) as exc:
                timed_out = isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout))
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT if timed_out else FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=f"Cohere Parse request failed: {exc}",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            raw_md = _extract_cohere_markdown(data)
            cleaned = self._clean_output(raw_md, engine=self.name) if raw_md else ""
            if not cleaned.strip():
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.EMPTY_OUTPUT,
                        audit_passed=False,
                        error="Cohere Parse API returned empty markdown",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            outputs.append(
                PageOutput(
                    page_num=page_num,
                    text=cleaned,
                    status=PageStatus.SUCCESS,
                    engine=self.name,
                    audit_passed=True,
                    processing_time=time.time() - page_start,
                )
            )

        return outputs

    def process_document(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> EngineResult:
        """Process all pages of ``pdf_path`` via the direct Cohere Parse API."""
        start_time = time.time()
        try:
            with open_pdf(pdf_path) as doc:
                page_count = len(doc)
        except Exception as exc:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.CLI_ERROR,
                error=f"Failed to open PDF: {exc}",
                processing_time=time.time() - start_time,
            )

        pages = self.process_pages(
            pdf_path,
            list(range(1, page_count + 1)),
            config,
            dpi=config.render_dpi,
        )
        ok = sum(1 for p in pages if p.status == PageStatus.SUCCESS)
        if ok == page_count:
            status = DocumentStatus.SUCCESS
        elif ok > 0:
            status = DocumentStatus.PARTIAL
        else:
            status = DocumentStatus.ERROR
        first_err = next((p.error for p in pages if p.error), "")
        first_fm = next(
            (p.failure_mode for p in pages if p.failure_mode != FailureMode.NONE),
            FailureMode.NONE,
        )
        return EngineResult(
            document_path=pdf_path,
            engine=self.name,
            status=status,
            pages=pages,
            failure_mode=first_fm if status != DocumentStatus.SUCCESS else FailureMode.NONE,
            error=first_err if status != DocumentStatus.SUCCESS else "",
            processing_time=time.time() - start_time,
        )
