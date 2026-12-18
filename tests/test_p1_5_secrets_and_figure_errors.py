"""P1-5 regression tests: secrets hygiene and API error figure-caption suppression.

1. GeminiAPIEngine sends its key via ``x-goog-api-key`` header, never in the URL query string.
2. VLLMManager passes ``VLLM_API_KEY`` via subprocess ``env``, never in ``argv``.
3. Vision API error sentinels (e.g. ``Gemini API error (429)``) are never shipped as figure captions.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from socr.engines.gemini_api import (
    GeminiAPIConfig,
    GeminiAPIEngine,
    is_figure_error_description,
)
from socr.engines.vllm_manager import ServerConfig, VLLMServerManager


def test_gemini_api_sends_key_in_header_not_url() -> None:
    secret = "test-secret-key-xyz"
    eng = GeminiAPIEngine(GeminiAPIConfig(api_key=secret, model="gemini-4-hydrogen"))
    url = eng._build_url()
    assert secret not in url
    assert "key=" not in url

    mock_client = MagicMock()
    mock_resp = MagicMock(status_code=200)
    mock_client.get.return_value = mock_resp
    eng._client = mock_client

    assert eng.initialize() is True
    called_url = mock_client.get.call_args.args[0]
    called_headers = mock_client.get.call_args.kwargs.get("headers") or {}
    assert secret not in called_url
    assert "key=" not in called_url
    assert called_headers.get("x-goog-api-key") == secret


def test_vllm_manager_passes_api_key_in_env_not_argv() -> None:
    secret = "vllm-secret-token-abc"
    mgr = VLLMServerManager(verbose=False)
    cfg = ServerConfig(model="Qwen/Qwen3-VL-30B-A3B-Instruct", api_key=secret)

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs.get("env") or {})
        proc = MagicMock()
        proc.poll.return_value = None
        proc.pid = 12345
        return proc

    with (
        patch("socr.engines.vllm_manager.subprocess.Popen", side_effect=fake_popen),
        patch.object(mgr, "_wait_for_ready", return_value=True),
    ):
        assert mgr.start(cfg) is True

    assert "--api-key" not in captured["cmd"]
    assert secret not in " ".join(captured["cmd"])
    assert captured["env"].get("VLLM_API_KEY") == secret


def test_is_figure_error_description_flags_sentinels_and_allows_real_captions() -> None:
    assert is_figure_error_description("Gemini API error (429)") is True
    assert is_figure_error_description("Gemini API error: ReadTimeout: timed out") is True
    assert is_figure_error_description("Gemini API not available") is True
    assert is_figure_error_description("Ollama figure error: ConnectError: refused") is True
    assert is_figure_error_description("Unable to generate description") is True

    assert is_figure_error_description("") is False
    assert is_figure_error_description("Line chart showing GDP growth from 1990 to 2020.") is False
