"""``--strict-local`` must cover the qwen BACKEND, not only the model name.

``qwen-ocr --backend api`` sends pages to DashScope or OpenRouter, and its ``auto`` falls
back to ``api`` when no local server answers and a cloud key is set. The policy check read
only the model name, so ``--strict-local --qwen-backend api`` ran, and ``auto`` could
upload a page if Ollama went down mid-run.

A typed ``--max-cost-per-page 0`` forbids cloud calls the same way, so every case runs
under both policies, against the same config with no policy.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import fitz
import pytest

from socr.core.config import EngineType, PipelineConfig
from socr.core.providers import PROFILE_QWEN_LOCAL, cloud_pinned_qwen_refusal
from socr.core.result import DocumentStatus
from socr.engines.qwen import QwenEngine
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.preflight import check_model_server

_POLICIES = [
    pytest.param({"strict_local": True}, id="strict-local"),
    pytest.param({"max_cost_per_page": 0.0, "max_cost_per_page_pinned": True}, id="zero-cap"),
]


@pytest.fixture(autouse=True)
def _no_vllm_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)


@pytest.fixture
def cli_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every ``qwen-ocr`` command line, with a local model that looks installed."""
    calls: list[list[str]] = []

    def _run(cmd, **_kwargs):
        calls.append([str(part) for part in cmd])
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="stub")

    monkeypatch.setattr(subprocess, "run", _run)
    monkeypatch.setattr("socr.engines.qwen._check_ollama_model", lambda _name: None)
    return calls


def _cfg(**kwargs) -> PipelineConfig:
    return PipelineConfig(
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        quiet=True,
        **kwargs,
    )


def _pdf(tmp_path: Path) -> Path:
    path = tmp_path / "doc.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "A line of text")
        doc.save(path)
    return path


def _backends(calls: list[list[str]]) -> list[str]:
    return [cmd[cmd.index("--backend") + 1] for cmd in calls if "--backend" in cmd]


class _State:
    def __init__(self) -> None:
        self.events: list = []


@pytest.mark.parametrize("policy", _POLICIES)
def test_auto_is_sent_to_the_cli_as_ollama(policy, tmp_path, cli_calls) -> None:
    pdf = _pdf(tmp_path)
    QwenEngine().process_pages(pdf, [1], _cfg(**policy))
    assert _backends(cli_calls) == ["ollama"]

    cli_calls.clear()
    QwenEngine().process_pages(pdf, [1], _cfg())
    assert _backends(cli_calls) == ["auto"], "without a policy the CLI still chooses"


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_configured_vllm_server_is_still_used(policy, tmp_path, cli_calls, monkeypatch) -> None:
    pdf = _pdf(tmp_path)
    QwenEngine().process_pages(pdf, [1], _cfg(qwen_backend="vllm", **policy))
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:9/v1")
    QwenEngine().process_pages(pdf, [1], _cfg(**policy))
    assert _backends(cli_calls) == ["vllm", "vllm"]


@pytest.mark.parametrize("backend", ["auto", "ollama", "vllm"])
@pytest.mark.parametrize("policy", _POLICIES)
def test_local_backends_are_not_refused(policy, backend) -> None:
    assert cloud_pinned_qwen_refusal(_cfg(qwen_backend=backend, **policy)) == ""


@pytest.mark.parametrize("local_model_installed", [True, False])
@pytest.mark.parametrize("policy", _POLICIES)
def test_the_api_rung_is_dropped_and_the_reason_is_recorded(
    policy, local_model_installed, monkeypatch
) -> None:
    """The refusal must surface even where the local model is missing."""
    monkeypatch.setattr(QwenEngine, "is_available", lambda _self: local_model_installed)

    def _ladder(**kwargs):
        pipe, state = UnifiedPipeline(_cfg(qwen_backend="api", **kwargs)), _State()
        kept = pipe._refuse_cloud_pinned_qwen_rung(state, pipe._available_engines_for_agentic())
        return kept, state.events

    kept, events = _ladder(**policy)
    assert kept == []
    assert [event.kind for event in events] == ["qwen_cloud_pin_refused"]
    assert "api" in events[0].detail

    kept, events = _ladder()
    assert kept == ([PROFILE_QWEN_LOCAL] if local_model_installed else [])
    assert events == []


@pytest.mark.parametrize("policy", _POLICIES)
def test_process_never_starts_the_api_backend(policy, tmp_path, cli_calls, monkeypatch) -> None:
    monkeypatch.setattr(QwenEngine, "is_available", lambda _self: True)
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda *_a, **_k: "")
    pdf = _pdf(tmp_path)

    def _process(label: str, **kwargs):
        cli_calls.clear()
        config = _cfg(
            qwen_backend="api",
            native_first=False,
            judge_backend="heuristic",
            table_judge_ladder=False,
            save_figures=False,
            **kwargs,
        )
        UnifiedPipeline(config).process(pdf, tmp_path / label)
        return _backends(cli_calls)

    assert "api" in _process("open"), "the control must reach the CLI"
    assert _process("closed", **policy) == []


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_direct_engine_call_is_refused(policy, tmp_path, cli_calls) -> None:
    """``socr benchmark`` calls the engine without the routing ladder."""
    result = QwenEngine().process_document(
        _pdf(tmp_path), tmp_path / "out", _cfg(qwen_backend="api", **policy)
    )
    assert result.status is DocumentStatus.ERROR
    assert "api" in (result.error or "")
    assert cli_calls == []


@pytest.mark.parametrize("policy", _POLICIES)
def test_preflight_names_the_conflict_without_probing(policy, monkeypatch) -> None:
    probes: list[str] = []

    def _probe(url, **_kwargs) -> bool:
        probes.append(url)
        return True

    monkeypatch.setattr("socr.preflight.probe_openai_server_idle", _probe)

    check = check_model_server(_cfg(qwen_backend="api", **policy))
    assert check.missing
    assert "api" in check.detail
    assert probes == []

    assert check_model_server(_cfg(qwen_backend="api")).ok
    assert len(probes) == 1
