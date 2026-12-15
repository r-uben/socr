"""Unit tests for direct Mistral OCR REST API support in MistralEngine."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import fitz
import pytest

from socr.core.config import PipelineConfig
from socr.core.result import DocumentStatus, FailureMode, PageStatus
from socr.engines.mistral import MistralEngine, _extract_upright_page_pdf_bytes


def _make_pdf(path: Path, pages: int = 1, *, sideways: bool = False) -> Path:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=486, height=720)
        if sideways:
            # Write text rotated 90 degrees CCW so upright_rotation_for returns 90.
            for row in range(6):
                page.insert_text(
                    fitz.Point(80 + row * 40, 620),
                    f"Table Row {row} Value {row * 10 + i}",
                    fontsize=11,
                    rotate=90,
                )
        else:
            page.insert_text(fitz.Point(72, 100), f"Page {i + 1} content", fontsize=12)
    doc.save(path)
    doc.close()
    return path


def test_is_available_requires_only_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    engine = MistralEngine()
    assert engine.is_available() is False

    monkeypatch.setenv("MISTRAL_API_KEY", "   ")
    assert engine.is_available() is False

    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")
    assert engine.is_available() is True


def test_extract_upright_page_rotates_sideways_landscape(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "sideways.pdf", pages=1, sideways=True)
    raw = _extract_upright_page_pdf_bytes(pdf, 1)
    with fitz.open(stream=raw, filetype="pdf") as single:
        assert len(single) == 1
        assert single[0].rotation == 90


def test_process_pages_success_and_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", pages=2, sideways=True)
    monkeypatch.setenv("MISTRAL_API_KEY", "secret-key-never-leak")
    seen_models: list[str] = []
    seen_rotations: list[int] = []

    def fake_call(pdf_bytes: bytes, *, api_key: str, model: str, timeout: float, api_url=None):
        assert api_key == "secret-key-never-leak"
        seen_models.append(model)
        with fitz.open(stream=pdf_bytes, filetype="pdf") as d:
            seen_rotations.append(d[0].rotation)
        return {"pages": [{"index": 0, "markdown": "| A | B |\n|---|---|\n| 1 | 2 |"}]}

    monkeypatch.setattr("socr.engines.mistral._call_mistral_ocr_api", fake_call)
    cfg = PipelineConfig(mistral_model="mistral-ocr-latest")
    out = MistralEngine().process_pages(pdf, [1, 2], cfg, subprocess_timeout=60.0)

    assert len(out) == 2
    assert all(p.status == PageStatus.SUCCESS and p.audit_passed for p in out)
    assert all("| 1 | 2 |" in p.text for p in out)
    assert seen_models == ["mistral-ocr-latest", "mistral-ocr-latest"]
    assert seen_rotations == [90, 90]


def test_process_pages_http_error_does_not_leak_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", pages=1)
    secret = "super-secret-mistral-token"
    monkeypatch.setenv("MISTRAL_API_KEY", secret)

    def fake_call(*args, **kwargs):
        raise urllib.error.HTTPError(
            url="https://api.mistral.ai/v1/ocr",
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b'{"message":"rate limit exceeded"}'),
        )

    monkeypatch.setattr("socr.engines.mistral._call_mistral_ocr_api", fake_call)
    out = MistralEngine().process_pages(pdf, [1], PipelineConfig())

    assert len(out) == 1
    assert out[0].status == PageStatus.ERROR
    assert out[0].failure_mode == FailureMode.CLI_ERROR
    assert "429" in (out[0].error or "")
    assert secret not in (out[0].error or "")


def test_process_pages_timeout_and_empty_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", pages=2)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    calls = {"n": 0}

    def fake_call(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        return {"pages": [{"index": 0, "markdown": "   "}]}

    monkeypatch.setattr("socr.engines.mistral._call_mistral_ocr_api", fake_call)
    out = MistralEngine().process_pages(pdf, [1, 2], PipelineConfig(), subprocess_timeout=30.0)

    assert out[0].status == PageStatus.ERROR
    assert out[0].failure_mode == FailureMode.TIMEOUT
    assert out[1].status == PageStatus.ERROR
    assert out[1].failure_mode == FailureMode.EMPTY_OUTPUT


def test_process_document_partial_and_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", pages=2)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    calls = {"n": 0}

    def fake_call(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"pages": [{"index": 0, "markdown": "Page 1 ok"}]}
        return {"pages": [{"index": 0, "markdown": ""}]}

    monkeypatch.setattr("socr.engines.mistral._call_mistral_ocr_api", fake_call)
    res = MistralEngine().process_document(pdf, tmp_path / "out", PipelineConfig())

    assert res.status == DocumentStatus.AUDIT_FAILED
    assert len(res.pages) == 2
    assert res.pages[0].status == PageStatus.SUCCESS
    assert res.pages[1].status == PageStatus.ERROR
