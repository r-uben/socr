"""Gemini OCR engine adapter.

Primary transport: ``gemini-ocr <path> -o <dir> [--model] [--task convert|extract|table]``
Direct HTTPS fallback: when ``gemini-ocr`` is absent or not runnable on ``PATH``
(e.g. headless Linux HPC compute nodes) and ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``
is configured, calls ``POST /v1beta/models/{model}:generateContent`` directly over
HTTPS with ``x-goog-api-key``.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
from ocr_output_contract import assemble_pages

from socr.core.born_digital import upright_rotation_for
from socr.core.config import DEFAULT_GEMINI_MODEL, PipelineConfig
from socr.core.normalizer import OutputNormalizer
from socr.core.ollama_utils import TotalDeadlineExceeded, call_with_total_deadline
from socr.core.pdf import open_pdf
from socr.core.providers import (
    GEMINI_COST_PER_PAGE_USD,
    cloud_forbidden_by,
    gemini_tokens_to_usd,
)
from socr.core.result import (
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.engines.base import BaseEngine, is_cli_failure_placeholder
from socr.routing.cascade_policy import extract_cli_actionable_error
from socr.routing.gemini_quota import (
    GEMINI_SKIP_MAX_PAID_PREFIX,
    PAID_DISABLED_SKIP_REASON,
    gemini_quota_failure_class,
)

logger = logging.getLogger(__name__)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LOW_THINKING_MODEL_RE = re.compile(r"gemini-(?:3(?:\.\d+)?-flash|4(?:\.\d+)?-)", re.IGNORECASE)
_SPENDING_CAP_HINT_RE = re.compile(
    r"spending\s+cap|monthly\s+spending|budget\s+exhaust|payment\s+required",
    re.IGNORECASE,
)

_BLOCKING_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_RECITATION",
        "IMAGE_PROHIBITED_CONTENT",
    }
)

#: Appended to every task prompt (mirrors gemini-ocr-cli#3 / socr#1343):
#: Gemini 4 Hydrogen estimated bar heights on unlabeled charts unless instructed
#: to transcribe printed numbers only.
_PRINTED_NUMBERS_RULE = (
    "\n\nNumbers rule: transcribe only numbers that are printed on the page. "
    "Never estimate or read values off bars, lines, points or other chart marks. "
    "Never compute, total or fill in values. For a chart, transcribe its title, "
    "axis ticks, labels, legend and annotations exactly as printed."
)

_BASE_OCR_PROMPTS: dict[str, str] = {
    "convert": (
        "Convert this document into well-structured markdown.\n\n"
        "- Maintain headings, paragraphs, lists, and tables (use markdown table format).\n"
        "- Represent equations in LaTeX syntax.\n"
        "- Preserve figure captions as [Figure N: <caption>]. Do not describe figure contents.\n"
        "- Output only the resulting markdown, no commentary."
    ),
    "extract": (
        "Extract all visible text from this document exactly as it appears.\n"
        "Output only the extracted text, preserving line breaks and spacing."
    ),
    "describe_figure": (
        "Analyze this figure/chart/diagram in detail:\n"
        "1. What type of visualization is this? (bar chart, line graph, flowchart, etc.)\n"
        "2. What are the axes, labels, or key components?\n"
        "3. What data or information does it convey?\n"
        "4. What are the main findings or takeaways?\n\n"
        "Provide a structured description."
    ),
    "table": (
        "Extract all tables from this document and convert them to markdown format.\n"
        "Preserve all data, headers, and structure. Output only the markdown tables."
    ),
}

OCR_PROMPTS: dict[str, str] = {
    task: prompt + _PRINTED_NUMBERS_RULE for task, prompt in _BASE_OCR_PROMPTS.items()
}


def _gemini_api_key() -> str:
    """Return a stripped Gemini API key from the environment, or ``""``."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    return ""


def _redact_api_keys(text: str) -> str:
    """Redact any configured Gemini/Google API keys (case-insensitively) before logging or truncation."""
    redacted = text or ""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        raw = (os.environ.get(var) or "").strip()
        if raw:
            redacted = re.sub(re.escape(raw), "[REDACTED]", redacted, flags=re.IGNORECASE)
    return redacted


def _safe_err(text: str, *, limit: int = 500) -> str:
    """Redact secrets before enforcing the bounded error length."""
    return _redact_api_keys(text)[:limit]


def _cloud_policy_refusal(config: PipelineConfig) -> str:
    """Return the policy reason forbidding paid Gemini egress on *config*, else ``""``."""
    forbidden = cloud_forbidden_by(config)
    if forbidden:
        return f"Gemini cloud OCR forbidden by {forbidden}"
    max_paid = getattr(config, "max_paid_pages", None)
    if max_paid is not None and int(max_paid) <= 0:
        return "Gemini cloud OCR forbidden by max_paid_pages=0"
    return ""


def _post_gemini_api(
    url: str,
    *,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: float,
) -> httpx.Response:
    """Module-local HTTP seam (redirects disabled so ``x-goog-api-key`` never forwards)."""
    return httpx.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout_sec,
        follow_redirects=False,
    )


def _render_upright_page_png_bytes(pdf_path: Path, page_num: int, dpi: int) -> bytes:
    """Render 1-indexed *page_num* upright as PNG bytes at *dpi*."""
    import fitz

    with open_pdf(pdf_path) as doc:
        single = fitz.open()
        try:
            single.insert_pdf(doc, from_page=page_num - 1, to_page=page_num - 1)
            page = single[0]
            rot = upright_rotation_for(page)
            if rot:
                page.set_rotation((page.rotation + rot) % 360)
            scale = max(int(dpi), 72) / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            return bytes(pix.tobytes("png"))
        finally:
            single.close()


def _build_generation_config(model: str) -> dict[str, Any]:
    """Build REST ``generationConfig`` (LOW thinking on Gemini 3.x Flash and 4.x)."""
    cfg: dict[str, Any] = {"temperature": 0.1}
    if _LOW_THINKING_MODEL_RE.search(model):
        cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
    return cfg


def _finish_reason_name(raw_finish: Any) -> str:
    if raw_finish is None:
        return ""
    text = _redact_api_keys(str(raw_finish)).strip()
    if text.startswith("FinishReason."):
        text = text.split(".", 1)[1]
    return text.strip().upper()


def _int_or_none(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def _extract_usage_tokens(data: dict[str, Any]) -> tuple[int | None, int | None, float]:
    """Return ``(input_tokens, output_plus_thinking_tokens, cost_usd)`` from *data*."""
    usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        return None, None, GEMINI_COST_PER_PAGE_USD
    inp = _int_or_none(usage.get("promptTokenCount"))
    cand = _int_or_none(usage.get("candidatesTokenCount"))
    thoughts = _int_or_none(usage.get("thoughtsTokenCount"))
    if inp is None and cand is None and thoughts is None:
        return None, None, GEMINI_COST_PER_PAGE_USD
    in_tok = inp or 0
    out_tok = (cand or 0) + (thoughts or 0)
    return in_tok, out_tok, gemini_tokens_to_usd(in_tok, out_tok)


def _extract_candidate_text(cand0: dict[str, Any]) -> tuple[str | None, int, str]:
    """Validate every non-thought part in *cand0* and return ``(text, non_thought_count, err)``.

    Never coerces non-string ``text`` fields or silently drops malformed sibling
    parts alongside valid text parts (silent data loss is P0).
    """
    content = cand0.get("content")
    if content is None:
        return "", 0, ""
    if not isinstance(content, dict):
        return None, 0, "Gemini HTTPS response carried non-object candidate.content"
    parts = content.get("parts")
    if parts is None:
        return "", 0, ""
    if not isinstance(parts, list):
        return None, 0, "Gemini HTTPS response carried non-list candidate.content.parts"

    chunks: list[str] = []
    non_thought_count = 0
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            return None, 0, f"Gemini HTTPS response part[{idx}] is not an object"
        thought_flag = part.get("thought", False)
        if not isinstance(thought_flag, bool):
            return None, 0, f"Gemini HTTPS response part[{idx}].thought is not a boolean"
        if thought_flag:
            continue
        non_thought_count += 1
        if "text" not in part or not isinstance(part["text"], str):
            return (
                None,
                non_thought_count,
                f"Gemini HTTPS response part[{idx}] lacks a string text payload",
            )
        chunks.append(part["text"])
    return "".join(chunks), non_thought_count, ""


def _format_http_error(status_code: int, body_text: str) -> str:
    """Redact secrets before truncation and preserve spending-cap / quota cues."""
    clean_body = _redact_api_keys(body_text)
    cap_match = _SPENDING_CAP_HINT_RE.search(clean_body)
    detail = _safe_err(extract_cli_actionable_error(f"HTTP {status_code}: {clean_body}"))
    if cap_match and not _SPENDING_CAP_HINT_RE.search(detail):
        cue = cap_match.group(0)
        head = detail[: max(0, 500 - len(cue) - 3)]
        detail = f"{head} ({cue})"
    return detail


class GeminiEngine(BaseEngine):
    """Adapter for ``gemini-ocr`` CLI with direct HTTPS ``generateContent`` fallback."""

    def __init__(self) -> None:
        super().__init__()
        self._cli_usable_cache: bool | None = None

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def cli_command(self) -> str:
        return "gemini-ocr"

    @property
    def model_version(self) -> str:
        return DEFAULT_GEMINI_MODEL

    def _cli_available(self, *, timeout_sec: float = 10.0) -> bool:
        """True when ``gemini-ocr`` is installed on ``PATH`` and ``--version`` succeeds.

        Memoized per ``GeminiEngine`` instance so per-page agentic calls and
        ``process_document`` -> ``process_pages`` delegation probe ``--version``
        at most once rather than paying a subprocess probe on every page.
        """
        if self._cli_usable_cache is not None:
            return self._cli_usable_cache
        if timeout_sec <= 0:
            return False
        from socr.engines import base as _base_mod

        try:
            res = _base_mod.subprocess.run(
                [self.cli_command, "--version"],
                capture_output=True,
                text=True,
                timeout=min(10.0, timeout_sec),
            )
            usable = res.returncode == 0
        except (subprocess.SubprocessError, OSError):
            usable = False
        self._cli_usable_cache = usable
        return usable

    def is_available(self) -> bool:
        """Available whenever a non-empty Gemini API key is configured (CLI or HTTPS)."""
        return bool(_gemini_api_key())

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
            "--task",
            config.gemini_task,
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
        total_budget = (
            float(subprocess_timeout) if subprocess_timeout is not None else float(config.timeout)
        )
        deadline = time.monotonic() + total_budget

        refusal = _cloud_policy_refusal(config)
        if refusal:
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.MODEL_UNAVAILABLE,
                    audit_passed=False,
                    error=_safe_err(refusal),
                )
                for pn in page_nums
            ]

        api_key = _gemini_api_key()
        if not api_key:
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error="GEMINI_API_KEY not set",
                )
                for pn in page_nums
            ]

        allowed_pages = list(page_nums)
        capped_pages: list[int] = []
        max_paid = getattr(config, "max_paid_pages", None)
        if max_paid is not None:
            limit = max(0, int(max_paid))
            allowed_pages = list(page_nums[:limit])
            capped_pages = list(page_nums[limit:])

        outputs: list[PageOutput] = []
        if allowed_pages:
            probe_remaining = deadline - time.monotonic()
            # Resolve transport ONCE per invocation: never fall back after running CLI.
            if self._cli_available(timeout_sec=probe_remaining):
                cli_remaining = max(0.001, deadline - time.monotonic())
                outputs.extend(
                    super().process_pages(
                        pdf_path,
                        allowed_pages,
                        config,
                        dpi=dpi,
                        subprocess_timeout=cli_remaining,
                    )
                )
            else:
                outputs.extend(
                    self._process_pages_https(
                        pdf_path=pdf_path,
                        page_nums=allowed_pages,
                        config=config,
                        api_key=api_key,
                        dpi=dpi,
                        deadline=deadline,
                        total_budget=total_budget,
                    )
                )

        if capped_pages:
            cap_msg = f"{GEMINI_SKIP_MAX_PAID_PREFIX} ({max(0, int(max_paid or 0))} allowed)"
            outputs.extend(
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.MODEL_UNAVAILABLE,
                    audit_passed=False,
                    skip_reason=cap_msg,
                    error=cap_msg,
                )
                for pn in capped_pages
            )

        return outputs

    def _process_pages_https(
        self,
        *,
        pdf_path: Path,
        page_nums: list[int],
        config: PipelineConfig,
        api_key: str,
        dpi: int,
        deadline: float,
        total_budget: float,
    ) -> list[PageOutput]:
        model = self.resolved_model_version(config).strip()
        if not _MODEL_ID_RE.fullmatch(model):
            err = _safe_err(f"Invalid Gemini model identifier: {model!r}")
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error=err,
                )
                for pn in page_nums
            ]

        url = f"{_GEMINI_API_BASE}/{model}:generateContent"
        prompt = OCR_PROMPTS.get(config.gemini_task, OCR_PROMPTS["convert"])
        gen_cfg = _build_generation_config(model)
        outputs: list[PageOutput] = []
        quota_exhausted = False

        for page_num in page_nums:
            if quota_exhausted:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        skip_reason=PAID_DISABLED_SKIP_REASON,
                        error=PAID_DISABLED_SKIP_REASON,
                    )
                )
                continue

            page_start = time.monotonic()
            remaining = deadline - page_start
            if remaining <= 0:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=f"Gemini HTTPS timeout budget ({total_budget:.1f}s) exhausted",
                        processing_time=0.0,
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
                        error=_safe_err(f"Gemini page render failed: {exc}"),
                        processing_time=time.monotonic() - page_start,
                    )
                )
                continue

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=f"Gemini HTTPS timeout budget ({total_budget:.1f}s) exhausted",
                        processing_time=time.monotonic() - page_start,
                    )
                )
                continue

            payload: dict[str, Any] = {
                "contents": [
                    {
                        "parts": [
                            {
                                "inline_data": {
                                    "mime_type": "image/png",
                                    "data": base64.b64encode(png_bytes).decode("ascii"),
                                }
                            },
                            {"text": prompt},
                        ]
                    }
                ],
                "generationConfig": gen_cfg,
            }

            try:
                resp = call_with_total_deadline(
                    lambda _rem=remaining, _payload=payload: _post_gemini_api(
                        url,
                        api_key=api_key,
                        payload=_payload,
                        timeout_sec=_rem,
                    ),
                    remaining,
                    label=f"gemini HTTPS ({model}) p{page_num}",
                )
            except (TotalDeadlineExceeded, httpx.TimeoutException, TimeoutError, socket.timeout):
                # The HTTP POST was already dispatched (and abandoned by the deadline
                # wrapper if still in flight), so Google may bill the request. Charge
                # the measured per-page floor so budget gates and spend rollups never
                # undercount timed-out in-flight requests.
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.TIMEOUT,
                        audit_passed=False,
                        error=_safe_err(f"Gemini HTTPS ({model}) timed out after {remaining:.1f}s"),
                        processing_time=time.monotonic() - page_start,
                        cost_usd=GEMINI_COST_PER_PAGE_USD,
                    )
                )
                continue
            except (httpx.HTTPError, OSError) as exc:
                safe_exc = _safe_err(f"{type(exc).__name__}: {exc}")
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(f"Gemini HTTPS ({model}) transport error: {safe_exc}"),
                        processing_time=time.monotonic() - page_start,
                    )
                )
                continue

            elapsed = time.monotonic() - page_start
            if resp.status_code != 200:
                err_msg = _format_http_error(resp.status_code, resp.text or "")
                if gemini_quota_failure_class(err_msg) == "exhausted":
                    quota_exhausted = True
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=err_msg,
                        processing_time=elapsed,
                    )
                )
                continue

            try:
                data = resp.json()
                if not isinstance(data, dict):
                    raise ValueError(f"non-object JSON ({type(data).__name__})")
            except ValueError as exc:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(f"Gemini HTTPS malformed JSON: {exc}"),
                        processing_time=elapsed,
                    )
                )
                continue

            in_tok, out_tok, cost_usd = _extract_usage_tokens(data)

            feedback = data.get("promptFeedback")
            block_reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
            if block_reason:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(
                            f"safety-block: candidate was blocked "
                            f"(promptFeedback.blockReason={block_reason})"
                        ),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            candidates = data.get("candidates")
            if (
                not isinstance(candidates, list)
                or not candidates
                or not isinstance(candidates[0], dict)
            ):
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error="Gemini HTTPS response contained no candidates",
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            cand0 = candidates[0]
            finish_name = _finish_reason_name(cand0.get("finishReason"))

            if "RECITATION" in finish_name:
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
                        ),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            if finish_name in _BLOCKING_FINISH_REASONS:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(
                            f"safety-block: candidate was blocked (finish_reason={finish_name})"
                        ),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            if finish_name != "STOP":
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(
                            f"Gemini HTTPS non-STOP completion: "
                            f"finish_reason={finish_name or 'MISSING'}"
                        ),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            raw_text, non_thought_count, part_err = _extract_candidate_text(cand0)
            if raw_text is None:
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=_safe_err(part_err),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            if not raw_text.strip():
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.EMPTY_RESPONSE,
                        audit_passed=False,
                        error=(
                            f"Empty response: finish_reason=STOP, len(parts)={non_thought_count}"
                        ),
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            cleaned = self._clean_output(raw_text, self.name)
            if is_cli_failure_placeholder(raw_text) or is_cli_failure_placeholder(cleaned):
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=f"Gemini returned failure placeholder for page {page_num}",
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            if not cleaned.strip() and not OutputNormalizer.is_engine_blank_page_sentinel(raw_text):
                outputs.append(
                    PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.EMPTY_OUTPUT,
                        audit_passed=False,
                        error=f"answer for page {page_num} held no text after cleaning",
                        processing_time=elapsed,
                        llm_input_tokens=in_tok,
                        llm_output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )
                )
                continue

            outputs.append(
                PageOutput(
                    page_num=page_num,
                    text=cleaned,
                    status=PageStatus.SUCCESS,
                    engine=self.name,
                    processing_time=elapsed,
                    audit_passed=True,
                    llm_input_tokens=in_tok,
                    llm_output_tokens=out_tok,
                    cost_usd=cost_usd,
                )
            )

        return outputs

    def process_document(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> EngineResult:
        start_time = time.monotonic()
        total_budget = float(config.timeout)
        deadline = start_time + total_budget
        raw_model = self.resolved_model_version(config).strip()
        model = raw_model if _MODEL_ID_RE.fullmatch(raw_model) else _safe_err(raw_model, limit=120)

        refusal = _cloud_policy_refusal(config)
        if refusal:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.MODEL_UNAVAILABLE,
                error=_safe_err(refusal),
                processing_time=time.monotonic() - start_time,
                model_version=model,
                audit_passed=False,
            )

        api_key = _gemini_api_key()
        if not api_key:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.CLI_ERROR,
                error="GEMINI_API_KEY not set",
                processing_time=time.monotonic() - start_time,
                model_version=model,
                audit_passed=False,
            )

        max_paid = getattr(config, "max_paid_pages", None)
        cli_ok = self._cli_available(timeout_sec=deadline - time.monotonic())
        if cli_ok and max_paid is None:
            return super().process_document(pdf_path, output_dir, config)

        try:
            with open_pdf(pdf_path) as doc:
                page_count = len(doc)
        except Exception as exc:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.CLI_ERROR,
                error=_safe_err(f"Failed to open PDF: {exc}"),
                processing_time=time.monotonic() - start_time,
                model_version=model,
                audit_passed=False,
            )

        if page_count <= 0:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.EMPTY_OUTPUT,
                error="PDF has zero pages",
                processing_time=time.monotonic() - start_time,
                model_version=model,
                audit_passed=False,
            )

        if cli_ok and max_paid is not None and page_count <= int(max_paid):
            return super().process_document(pdf_path, output_dir, config)

        if not cli_ok and config.save_figures:
            logger.warning(
                "[%s] HTTPS fallback does not extract embedded PDF images standalone; "
                "use UnifiedPipeline figure extraction",
                self.name,
            )

        remaining = max(0.001, deadline - time.monotonic())
        pages = self.process_pages(
            pdf_path=pdf_path,
            page_nums=list(range(1, page_count + 1)),
            config=config,
            dpi=config.render_dpi,
            subprocess_timeout=remaining,
        )
        elapsed = time.monotonic() - start_time
        ok_pages = [p for p in pages if p.status == PageStatus.SUCCESS]
        total_cost = sum(float(p.cost_usd or 0.0) for p in pages)
        first_err = next((p.error for p in pages if p.error), "")
        first_fm = next(
            (p.failure_mode for p in pages if p.failure_mode != FailureMode.NONE),
            FailureMode.CLI_ERROR,
        )

        if not ok_pages:
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=first_fm,
                error=first_err or "Gemini HTTPS OCR produced no pages",
                processing_time=elapsed,
                model_version=model,
                cost=total_cost,
                audit_passed=False,
            )

        # Preserve every page slot in the assembled document so a failed middle page
        # never vanishes silently from the markdown (silent data loss is P0).
        assembled_bodies = [
            p.text
            if p.status == PageStatus.SUCCESS
            else f"[page {p.page_num} failed: {p.error or p.failure_mode.value}]"
            for p in pages
        ]
        assembled = assemble_pages(
            assembled_bodies,
            page_numbers=[p.page_num for p in pages],
        )
        all_ok = len(ok_pages) == page_count
        return EngineResult(
            document_path=pdf_path,
            engine=self.name,
            status=DocumentStatus.SUCCESS if all_ok else DocumentStatus.AUDIT_FAILED,
            failure_mode=FailureMode.NONE if all_ok else first_fm,
            error=None if all_ok else (first_err or "One or more pages failed Gemini HTTPS OCR"),
            pages=[
                PageOutput(
                    page_num=0,
                    text=assembled,
                    status=PageStatus.SUCCESS if all_ok else PageStatus.WARNING,
                    engine=self.name,
                    processing_time=elapsed,
                    audit_passed=all_ok,
                    cost_usd=total_cost,
                )
            ],
            processing_time=elapsed,
            model_version=model,
            cost=total_cost,
            pages_processed=len(ok_pages),
            audit_passed=all_ok,
        )
