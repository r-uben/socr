"""Gemini vision API for figure descriptions.

NOT used for OCR — OCR goes through gemini-ocr-cli.
This module is only used by the orchestrator's figure pass to describe
extracted figure images via the Gemini generateContent API.
"""

import base64
import io
import os
from dataclasses import dataclass

import httpx
from PIL import Image

from socr.core.ollama_utils import (
    TotalDeadlineExceeded,
    call_with_total_deadline,
    ollama_endpoint,
    raise_for_status_redacted,
    safe_host_label,
)
from socr.core.config import DEFAULT_GEMINI_MODEL
from socr.core.result import FigureInfo
from socr.engines._figure_prompt import (
    CAPTION_MARKER as _CAPTION_MARKER,  # noqa: F401  re-exported for tests
)
from socr.engines._figure_prompt import (
    build_figure_prompt as _build_figure_prompt,
)
from socr.engines._figure_prompt import (
    wrap_caption as _wrap_caption,
)


@dataclass
class GeminiAPIConfig:
    """Configuration for the Gemini vision API."""

    api_key: str = ""
    model: str = DEFAULT_GEMINI_MODEL
    timeout: float = 120.0
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    def __post_init__(self) -> None:
        if not self.api_key:
            self.api_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get(
                "GOOGLE_API_KEY", ""
            )


_FIGURE_ERROR_PREFIXES: tuple[str, ...] = (
    "Gemini API error",
    "Gemini API not available",
    "Ollama figure error:",
    "Unable to generate description",
)


def is_figure_error_description(text: str | None) -> bool:
    """True when *text* is a vision-client error sentinel rather than a real caption."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    return any(stripped.startswith(prefix) for prefix in _FIGURE_ERROR_PREFIXES)


class GeminiAPIEngine:
    """Gemini vision API for figure descriptions only.

    Used by the orchestrator's figure pass. NOT an OCR engine.
    """

    def __init__(self, config: GeminiAPIConfig | None = None) -> None:
        self.config = config or GeminiAPIConfig()
        self._client: httpx.Client | None = None
        self._initialized: bool = False

    @property
    def name(self) -> str:
        return "gemini-api"

    def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.config.api_key} if self.config.api_key else {}

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=httpx.Timeout(self.config.timeout, connect=30.0),
                headers=self._auth_headers(),
            )
        return self._client

    def _build_url(self) -> str:
        return f"{self.config.base_url}/models/{self.config.model}:generateContent"

    def initialize(self) -> bool:
        """Check API key availability and basic connectivity."""
        if self._initialized:
            return True
        if not self.config.api_key:
            return False
        try:
            client = self._get_client()
            url = f"{self.config.base_url}/models"
            response = client.get(url, headers=self._auth_headers(), timeout=15.0)
            if response.status_code == 200:
                self._initialized = True
                return True
            return False
        except Exception:
            return False

    def describe_figure(
        self,
        image: Image.Image,
        figure_type: str = "unknown",
        context: str = "",
    ) -> FigureInfo:
        """Describe a figure image using the Gemini vision API."""
        if not self._initialized and not self.initialize():
            return FigureInfo(
                figure_num=0,
                page_num=0,
                figure_type=figure_type,
                description="Gemini API not available",
            )

        try:
            img_base64 = _image_to_base64(image)
            prompt = _build_figure_prompt(figure_type, context)

            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": img_base64,
                                }
                            },
                            {"text": prompt},
                        ]
                    }
                ],
                "generationConfig": {
                    "maxOutputTokens": 1024,
                    "temperature": 0.1,
                },
            }

            client = self._get_client()
            response = client.post(
                self._build_url(),
                json=payload,
                headers=self._auth_headers(),
            )

            if response.status_code != 200:
                return FigureInfo(
                    figure_num=0,
                    page_num=0,
                    figure_type=figure_type,
                    description=f"Gemini API error ({response.status_code})",
                    engine=self.name,
                )

            raw = _extract_text(response.json()) or "Unable to generate description"
            detected_type = _detect_figure_type(raw, figure_type)
            # Only wrap genuine model output — not the fallback error string.
            description = _wrap_caption(raw) if raw != "Unable to generate description" else raw

            return FigureInfo(
                figure_num=0,
                page_num=0,
                figure_type=detected_type,
                description=description,
                engine=self.name,
            )

        except Exception as e:
            return FigureInfo(
                figure_num=0,
                page_num=0,
                figure_type=figure_type,
                description=f"Gemini API error: {type(e).__name__}: {e}",
                engine=self.name,
            )

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    def __del__(self) -> None:
        self.close()


#: Total deadline for ONE ``OllamaFigureEngine`` HTTP call. Named, not changed:
#: ``ask`` returns ``None`` on ANY failure, so a caller that must tell a timeout
#: from a refusal has to compare its own elapsed time against this (#1050 step 2,
#: round 2 item C -- the swallowed exception meant real timeouts never armed the
#: cascade halt).
FIGURE_ASK_TIMEOUT_SEC: float = 120.0


class OllamaFigureEngine:
    """Local-first figure description engine using Ollama.

    Uses qwen3-vl:30b-a3b-instruct (non-thinking MoE) via Ollama's /api/chat
    endpoint. Intended as the primary figure-description tier, with GeminiAPIEngine
    as fallback on empty result or error.
    """

    def __init__(
        self,
        model: str = "qwen3-vl:30b-a3b-instruct",
        host: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self._last_available = False

    @property
    def name(self) -> str:
        return "ollama-figure"

    def is_available(self) -> bool:
        """Return True if Ollama is reachable and this model is in its tag list."""
        try:
            url, extra = ollama_endpoint(self.host, "/api/tags")
            resp = call_with_total_deadline(
                lambda: httpx.get(url, **extra, timeout=3.0),
                3.0,
                label=f"ollama figure {safe_host_label(self.host)}/api/tags",
            )
            if resp.status_code != 200:
                return self._remember_availability(False)
            data = resp.json()
            models = data.get("models", [])
            return self._remember_availability(any(m.get("name", "") == self.model for m in models))
        except TotalDeadlineExceeded:
            # GH-968: a deadline overrun, or a fail-fast because an earlier probe
            # is still draining, says nothing about the daemon (the same way a
            # timeout is never "unavailable" in ``probe_failure_reason``). Report
            # the last DEFINITIVE answer rather than a fresh False.
            return self._last_available
        except Exception:
            return self._remember_availability(False)

    def _remember_availability(self, value: bool) -> bool:
        self._last_available = value
        return value

    def describe_figure(
        self,
        image: Image.Image,
        figure_type: str = "unknown",
        context: str = "",
    ) -> FigureInfo:
        """Describe a figure image using Ollama's /api/chat endpoint."""
        try:
            buf = io.BytesIO()
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")
            image.save(buf, format="JPEG", quality=90)
            img_b64 = base64.b64encode(buf.getvalue()).decode()

            prompt = _build_figure_prompt(figure_type, context)
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [img_b64],
                    }
                ],
                "stream": False,
            }
            url, extra = ollama_endpoint(self.host, "/api/chat")
            resp = call_with_total_deadline(
                lambda: httpx.post(url, **extra, json=payload, timeout=FIGURE_ASK_TIMEOUT_SEC),
                FIGURE_ASK_TIMEOUT_SEC,
                label=f"ollama figure {safe_host_label(self.host)}/api/chat ({self.model})",
            )
            raise_for_status_redacted(resp)
            raw = resp.json()["message"]["content"].strip()

            detected_type = _detect_figure_type(raw, figure_type)
            return FigureInfo(
                figure_num=0,
                page_num=0,
                figure_type=detected_type,
                description=_wrap_caption(raw),
                engine=self.name,
            )
        except Exception as e:
            return FigureInfo(
                figure_num=0,
                page_num=0,
                figure_type=figure_type,
                description=f"Ollama figure error: {type(e).__name__}: {e}",
                engine=self.name,
            )

    def ask(self, image: Image.Image, prompt: str) -> str | None:
        """Send *prompt* with *image*; return the RAW answer, or ``None`` on failure.

        One exception to "any failure": ``TotalDeadlineExceeded`` PROPAGATES
        (#1050 step 2). A fail-fast from the outstanding-call guard is the only
        signal a caller has that the backend is wedged rather than merely
        unhelpful, and folding it into ``None`` hid that from every caller.
        Callers that must never raise -- the number-free figure describer --
        catch it themselves.

        Unlike ``describe_figure`` this neither wraps the text in the caption marker nor
        folds an error into the description string: the number-free describer must be able
        to tell "the model said nothing usable" from prose, and does its own labelling.
        """
        try:
            buf = io.BytesIO()
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")
            image.save(buf, format="JPEG", quality=90)
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [base64.b64encode(buf.getvalue()).decode()],
                    }
                ],
                "stream": False,
            }
            url, extra = ollama_endpoint(self.host, "/api/chat")
            resp = call_with_total_deadline(
                lambda: httpx.post(url, **extra, json=payload, timeout=FIGURE_ASK_TIMEOUT_SEC),
                FIGURE_ASK_TIMEOUT_SEC,
                label=f"ollama figure {safe_host_label(self.host)}/api/chat ({self.model})",
            )
            raise_for_status_redacted(resp)
            return resp.json()["message"]["content"].strip() or None
        except TotalDeadlineExceeded:
            # #1050 step 2 round 4 (Argon #4): a fail-fast from ``_OUTSTANDING``
            # raises this in under a millisecond, and folding it into the
            # ``None`` below hid a wedge from every caller. Re-raised so a
            # caller that must tell a timeout from a refusal can.
            raise
        except Exception:
            return None

    def close(self) -> None:
        pass  # stateless HTTP — nothing to close


class LocalFirstFigureEngine:
    """Composite engine: try Ollama first, fall back to Gemini per-call.

    Used by the orchestrator's _get_vision_engine() when Ollama is available.
    On each describe_figure call:
    1. Call OllamaFigureEngine.
    2. If the result has a non-empty description that is not an error prefix,
       return it.
    3. Otherwise fall back to GeminiAPIEngine (if provided).
    """

    _OLLAMA_ERROR_PREFIX = "Ollama figure error:"

    def __init__(
        self,
        ollama: "OllamaFigureEngine",
        gemini: "GeminiAPIEngine | None" = None,
    ) -> None:
        self._ollama = ollama
        self._gemini = gemini

    @property
    def name(self) -> str:
        return "local-first-figure"

    def describe_figure(
        self,
        image: Image.Image,
        figure_type: str = "unknown",
        context: str = "",
    ) -> FigureInfo:
        """Describe via Ollama; fall back to Gemini on empty or error."""
        info = self._ollama.describe_figure(image, figure_type=figure_type, context=context)
        if info.description and not info.description.startswith(self._OLLAMA_ERROR_PREFIX):
            return info

        # Ollama returned empty or an error — try Gemini
        if self._gemini is not None:
            return self._gemini.describe_figure(image, figure_type=figure_type, context=context)

        # No Gemini fallback available — return what Ollama gave us
        return info

    def close(self) -> None:
        self._ollama.close()
        if self._gemini is not None:
            self._gemini.close()


def _detect_figure_type(description: str, default: str) -> str:
    desc_lower = description.lower()
    for fig_type, keywords in {
        "chart": ["bar chart", "pie chart", "chart"],
        "graph": ["line graph", "scatter plot", "graph", "plot"],
        "table": ["table", "tabular"],
        "diagram": ["diagram", "flowchart", "schematic", "architecture"],
        "map": ["map", "geographic", "spatial"],
        "equation": ["equation", "formula", "mathematical"],
    }.items():
        if any(kw in desc_lower for kw in keywords):
            return fig_type
    return default


def _image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buffered, format="JPEG", quality=90)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _extract_text(data: dict) -> str:
    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts:
        return ""
    return parts[0].get("text", "").strip()
