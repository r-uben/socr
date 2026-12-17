"""Tests for CohereEngine (POST /v2/parse, parse-v5.1) and cloud ladder ordering."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import fitz

from socr.core.config import EngineType, PipelineConfig
from socr.core.providers import (
    GEMINI_COST_PER_PAGE_USD,
    PROFILE_COHERE,
    PROFILE_MISTRAL,
    cost_of,
    provider_ladder,
)
from socr.core.result import FailureMode, PageStatus
from socr.engines.cohere import CohereEngine
from socr.engines.registry import get_engine


def _make_simple_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((40, 60), "Table 1")
    page.insert_text((40, 90), "Alpha 1.2 3.4")
    doc.save(pdf)
    doc.close()
    return pdf


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_cohere_availability_and_registry(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    eng = get_engine(EngineType.COHERE)
    assert isinstance(eng, CohereEngine)
    assert eng.is_available() is False

    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    assert eng.is_available() is True


def test_cohere_cloud_ladder_order_and_strict_local():
    ladder = provider_ladder(
        {EngineType.QWEN, EngineType.COHERE, EngineType.MISTRAL, EngineType.GEMINI}
    )
    assert [p.engine for p in ladder] == [
        EngineType.QWEN,
        EngineType.COHERE,
        EngineType.MISTRAL,
        EngineType.GEMINI,
    ]
    assert [p.cost_per_page_usd for p in ladder] == [
        0.0,
        0.001,
        0.004,
        GEMINI_COST_PER_PAGE_USD,
    ]
    assert PROFILE_COHERE.cost_per_page_usd == 0.001
    assert PROFILE_MISTRAL.cost_per_page_usd == 0.004
    assert cost_of(EngineType.COHERE, 4) == 0.004

    local_only = provider_ladder(
        {EngineType.QWEN, EngineType.COHERE, EngineType.MISTRAL, EngineType.GEMINI},
        max_cost_per_page=0.0,
        zero_cap_pinned=True,
    )
    assert [p.engine for p in local_only] == [EngineType.QWEN]


def test_cohere_process_pages_converts_html_table_and_sends_string_image_url(
    tmp_path: Path, monkeypatch
):
    pdf = _make_simple_pdf(tmp_path)
    monkeypatch.setenv("COHERE_API_KEY", "fake-cohere-key")
    captured: dict = {}

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "id": "req-1",
                "pages": [
                    {
                        "index": 0,
                        "type": "markdown",
                        "markdown": {
                            "content": (
                                "### Table 1\n\n"
                                "<table><thead><tr><th>Var</th><th>A</th><th>B</th></tr></thead>"
                                "<tbody><tr><td>Alpha</td><td>1.2</td><td>3.4</td></tr></tbody></table>"
                            )
                        },
                    }
                ],
            }
        )

    eng = CohereEngine()
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        outs = eng.process_pages(pdf, [1], PipelineConfig(), dpi=200)

    assert len(outs) == 1
    out = outs[0]
    assert out.status == PageStatus.SUCCESS
    assert out.engine == "cohere"
    assert "<table" not in out.text
    assert "| Var | A | B |" in out.text
    assert "| Alpha | 1.2 | 3.4 |" in out.text

    assert captured["url"] == "https://api.cohere.com/v2/parse"
    assert captured["auth"] == "Bearer fake-cohere-key"
    assert captured["body"]["model"] == "parse-v5.1"
    assert captured["body"]["document"]["type"] == "image_url"
    assert isinstance(captured["body"]["document"]["image_url"], str)
    assert captured["body"]["document"]["image_url"].startswith("data:image/png;base64,")


def test_cohere_process_pages_fails_closed_on_http_error_and_empty_body(
    tmp_path: Path, monkeypatch
):
    pdf = _make_simple_pdf(tmp_path)
    monkeypatch.setenv("COHERE_API_KEY", "fake-cohere-key")
    eng = CohereEngine()

    err = urllib.error.HTTPError(
        "https://api.cohere.com/v2/parse",
        429,
        "Too Many Requests",
        {},
        io.BytesIO(b'{"message":"rate limit exceeded"}'),
    )
    with patch("urllib.request.urlopen", side_effect=err):
        outs = eng.process_pages(pdf, [1], PipelineConfig(), dpi=200)
    assert outs[0].status == PageStatus.ERROR
    assert outs[0].failure_mode == FailureMode.CLI_ERROR
    assert "429" in outs[0].error

    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse({"pages": []})):
        outs_empty = eng.process_pages(pdf, [1], PipelineConfig(), dpi=200)
    assert outs_empty[0].status == PageStatus.ERROR
    assert outs_empty[0].failure_mode == FailureMode.EMPTY_OUTPUT
