"""Mistral OCR engine adapter.

Calls the Mistral OCR REST API (``POST https://api.mistral.ai/v1/ocr``) directly
via stdlib ``urllib.request`` whenever ``MISTRAL_API_KEY`` is set — no external
``mistral-ocr`` CLI binary is required. Rotates sideways landscape pages upright
before upload so tables arrive in reading orientation.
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

MISTRAL_OCR_API_URL = "https://api.mistral.ai/v1/ocr"
_MAX_ERROR_BODY_CHARS = 300


def _mistral_api_key() -> str:
    return (os.environ.get("MISTRAL_API_KEY") or "").strip()


def _mistral_api_url() -> str:
    return (os.environ.get("MISTRAL_OCR_API_URL") or MISTRAL_OCR_API_URL).strip()


def _extract_upright_page_pdf_bytes(pdf_path: Path, page_num: int) -> bytes:
    """Return a single-page PDF for ``page_num`` (1-indexed), rotated upright."""
    import fitz

    with open_pdf(pdf_path) as doc:
        single = fitz.open()
        try:
            single.insert_pdf(doc, from_page=page_num - 1, to_page=page_num - 1)
            page = single[0]
            rot = upright_rotation_for(page)
            if rot:
                page.set_rotation((page.rotation + rot) % 360)
            return single.tobytes()
        finally:
            single.close()


def _call_mistral_ocr_api(
    pdf_bytes: bytes,
    *,
    api_key: str,
    model: str,
    timeout: float,
    api_url: str | None = None,
) -> dict[str, Any]:
    """POST a single-page PDF to Mistral's ``/v1/ocr`` endpoint and parse JSON."""
    b64 = base64.b64encode(pdf_bytes).decode("ascii")
    payload = json.dumps(
        {
            "model": model,
            "document": {
                "type": "document_url",
                "document_url": f"data:application/pdf;base64,{b64}",
            },
            "include_image_base64": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url or _mistral_api_url(),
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
        raise ValueError(f"Mistral OCR API returned non-object JSON: {type(parsed).__name__}")
    return parsed


def _sanitize_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if body:
        body = " ".join(body.split())[:_MAX_ERROR_BODY_CHARS]
        return f"Mistral OCR HTTP {exc.code}: {body}"
    return f"Mistral OCR HTTP {exc.code}: {exc.reason}"


class MistralEngine(BaseEngine):
    """Direct Mistral OCR REST API adapter (no external CLI required)."""

    @property
    def name(self) -> str:
        return "mistral"

    @property
    def cli_command(self) -> str:
        return "mistral-ocr"

    @property
    def model_version(self) -> str:
        return "mistral-ocr-latest"

    def resolved_model_version(self, config: PipelineConfig) -> str:
        return (config.mistral_model or self.model_version).strip()

    def is_available(self) -> bool:
        return bool(_mistral_api_key())

    def _build_command(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> list[str]:
        cmd = [
            self.cli_command,
            str(pdf_path),
            "-o",
            str(output_dir),
            "--model",
            self.resolved_model_version(config),
        ]
        if config.workers > 1:
            cmd.extend(["-w", str(config.workers)])
        if config.save_figures:
            cmd.append("--include-images")
        else:
            cmd.append("--no-images")
        if config.quiet:
            cmd.append("-q")
        if config.verbose:
            cmd.append("-v")
        if config.reprocess:
            cmd.append("--reprocess")
        return cmd

    def process_pages(
        self,
        pdf_path: Path,
        page_nums: list[int],
        config: PipelineConfig,
        dpi: int = 200,
        subprocess_timeout: float | None = None,
    ) -> list[PageOutput]:
        """OCR individual pages directly via ``POST https://api.mistral.ai/v1/ocr``."""
        api_key = _mistral_api_key()
        if not api_key:
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error="MISTRAL_API_KEY not set",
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
                        error=f"Mistral OCR timeout budget ({total_budget:.0f}s) exhausted",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            try:
                pdf_bytes = _extract_upright_page_pdf_bytes(pdf_path, page_num)
            except Exception as exc:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=f"Mistral page extract failed: {exc}",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            try:
                data = _call_mistral_ocr_api(
                    pdf_bytes,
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
                        error=f"Mistral OCR timed out after {remaining:.1f}s",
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
                        failure_mode=(FailureMode.TIMEOUT if timed_out else FailureMode.CLI_ERROR),
                        audit_passed=False,
                        error=f"Mistral OCR request failed: {exc}",
                        processing_time=time.time() - page_start,
                    )
                )
                continue

            pages_payload = data.get("pages") or []
            raw_parts = [str(p.get("markdown") or "") for p in pages_payload if isinstance(p, dict)]
            raw_md = "\n\n".join(part for part in raw_parts if part.strip())
            cleaned = self._clean_output(raw_md, engine=self.name)
            elapsed = time.time() - page_start

            if not cleaned.strip():
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        text="",
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.EMPTY_OUTPUT,
                        audit_passed=False,
                        error=f"Mistral OCR returned empty markdown for page {page_num}",
                        processing_time=elapsed,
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
                    processing_time=elapsed,
                )
            )

        return outputs

    def process_document(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> EngineResult:
        """Process a full PDF via per-page Mistral OCR API calls."""
        start_time = time.time()
        with open_pdf(pdf_path) as doc:
            total_pages = len(doc)
        pages = self.process_pages(pdf_path, list(range(1, total_pages + 1)), config)
        elapsed = time.time() - start_time
        ok_pages = [p for p in pages if p.status == PageStatus.SUCCESS]
        if not ok_pages:
            first_err = next((p.error for p in pages if p.error), "Mistral OCR failed")
            first_mode = next(
                (p.failure_mode for p in pages if p.failure_mode is not None),
                FailureMode.CLI_ERROR,
            )
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                pages=pages,
                failure_mode=first_mode,
                error=first_err,
                processing_time=elapsed,
                model_version=self.resolved_model_version(config),
            )
        status = (
            DocumentStatus.SUCCESS if len(ok_pages) == len(pages) else DocumentStatus.AUDIT_FAILED
        )
        return EngineResult(
            document_path=pdf_path,
            engine=self.name,
            status=status,
            pages=pages,
            processing_time=elapsed,
            model_version=self.resolved_model_version(config),
        )
