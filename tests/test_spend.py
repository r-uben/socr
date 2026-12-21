"""Tests for socr spend CLI and Gemini table-judge API token/cost accounting."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
from click.testing import CliRunner

from socr.cli import cli
from socr.core.config import PipelineConfig
from socr.core.providers import (
    _GEMINI_USD_PER_M_INPUT_TOKENS,
    _GEMINI_USD_PER_M_OUTPUT_TOKENS,
)
from socr.judge.table_rung_gemini import judge_table_gemini
from socr.spend import summarize_spend


def test_summarize_spend_aggregates_docs_providers_and_unknown_pages(tmp_path: Path) -> None:
    doc_a = tmp_path / "doc_a" / "doc_a"
    (doc_a / "pages").mkdir(parents=True)
    (doc_a / "manifest.json").write_text("{}", encoding="utf-8")
    (doc_a / "pages" / "00001.json").write_text(
        json.dumps({"page_cost_usd": 0.0, "provider": "qwen-local-instruct"}),
        encoding="utf-8",
    )
    (doc_a / "pages" / "00002.json").write_text(
        json.dumps({"page_cost_usd": 0.025, "provider": "gemini"}),
        encoding="utf-8",
    )
    (doc_a / "pages" / "00003.json").write_text(
        json.dumps({"page_cost_usd": None, "provider": "gemini"}),
        encoding="utf-8",
    )

    doc_b = tmp_path / "doc_b" / "doc_b"
    (doc_b / "pages").mkdir(parents=True)
    (doc_b / "manifest.json").write_text("{}", encoding="utf-8")
    (doc_b / "pages" / "00001.json").write_text(
        json.dumps({"page_cost_usd": 0.01, "provider": "mistral"}),
        encoding="utf-8",
    )

    summary = summarize_spend(tmp_path)
    assert summary.total_docs == 2
    assert summary.total_pages == 4
    assert summary.paid_docs == 2
    assert summary.paid_pages == 2
    assert summary.unknown_cost_pages == 1
    assert abs(summary.total_cost_usd - 0.035) < 1e-9
    assert abs(summary.by_provider["gemini"] - 0.025) < 1e-9
    assert abs(summary.by_provider["mistral"] - 0.01) < 1e-9

    runner = CliRunner()
    res = runner.invoke(cli, ["spend", str(tmp_path), "--json", "--top", "1"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["total_cost_usd"] == 0.035
    assert len(payload["top_docs"]) == 1
    assert payload["top_docs"][0]["name"] == "doc_a"

    res_text = runner.invoke(cli, ["spend", str(tmp_path), "--top", "5"])
    assert res_text.exit_code == 0, res_text.output
    assert "$0.0350" in res_text.output
    assert "gemini" in res_text.output


def test_gemini_table_judge_api_records_usage_metadata_cost(tmp_path: Path, monkeypatch) -> None:
    crop = tmp_path / "crop.png"
    crop.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    config = PipelineConfig()

    verdict_json = json.dumps({"verdict": "PASS", "confidence": "high", "findings": []})
    fake_resp = httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": verdict_json}]}}],
            "usageMetadata": {
                "promptTokenCount": 2000,
                "candidatesTokenCount": 150,
                "thoughtsTokenCount": 50,
            },
        },
    )

    with (
        patch(
            "socr.judge.table_rung_gemini._run_gemini_cli",
            side_effect=FileNotFoundError("agy not found"),
        ),
        patch(
            "socr.judge.table_rung_gemini._post_gemini_api",
            return_value=fake_resp,
        ),
    ):
        result = judge_table_gemini(crop, "| a |\n|---|\n| 1 |", None, config)

    assert result.ok is True
    assert result.input_tokens == 2000
    assert result.output_tokens == 200
    expected_usd = (
        2000 * _GEMINI_USD_PER_M_INPUT_TOKENS + 200 * _GEMINI_USD_PER_M_OUTPUT_TOKENS
    ) / 1_000_000.0
    assert abs(result.cost_usd - expected_usd) < 1e-12
