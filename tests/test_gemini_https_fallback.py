"""Tests for GeminiEngine direct HTTPS generateContent fallback (headless Linux / HPC)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import fitz
import httpx
import pytest

from socr.core.config import DEFAULT_GEMINI_MODEL, EngineType, PipelineConfig
from socr.core.providers import (
    GEMINI_COST_PER_PAGE_USD,
    PROFILE_GEMINI,
    PROFILE_QWEN_LOCAL,
    gemini_tokens_to_usd,
    resolved_provenance,
)
from socr.core.result import DocumentStatus, FailureMode, PageOutput, PageStatus
from socr.engines.gemini import GeminiEngine
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.routing.gemini_quota import (
    PAID_DISABLED_SKIP_REASON,
    gemini_attempt_failure_kind,
    gemini_empty_response_message,
    gemini_quota_failure_class,
)


def _make_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for body in pages:
        page = doc.new_page(width=500, height=700)
        y = 60
        for line in body.splitlines() or [""]:
            page.insert_text((50, y), line, fontsize=10)
            y += 16
    doc.save(str(path))
    doc.close()
    return path


def _gemini_ok_response(
    text: str,
    *,
    prompt_tokens: int = 1200,
    candidates_tokens: int = 800,
    thoughts_tokens: int = 400,
    include_thought_part: bool = False,
    finish_reason: str = "STOP",
) -> httpx.Response:
    parts: list[dict] = []
    if include_thought_part:
        parts.append({"text": "INTERNAL_THOUGHT_MUST_NEVER_SHIP", "thought": True})
    if text:
        parts.append({"text": text})
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": finish_reason,
                    "content": {"parts": parts},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": candidates_tokens,
                "thoughtsTokenCount": thoughts_tokens,
                "totalTokenCount": prompt_tokens + candidates_tokens + thoughts_tokens,
            },
        },
    )


def test_is_available_handles_missing_and_broken_cli_and_whitespace_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    eng = GeminiEngine()
    assert eng.is_available() is False

    # Whitespace-only GEMINI_API_KEY must not mask a valid GOOGLE_API_KEY.
    monkeypatch.setenv("GEMINI_API_KEY", "   \t  ")
    assert eng.is_available() is False
    monkeypatch.setenv("GOOGLE_API_KEY", "valid-google-key")

    for exc in (
        FileNotFoundError("gemini-ocr not found"),
        PermissionError("permission denied"),
        OSError(8, "Exec format error"),
    ):
        fresh = GeminiEngine()
        with patch("socr.engines.base.subprocess.run", side_effect=exc) as mock_probe:
            assert fresh._cli_available() is False
            # Second call on the same instance must reuse the cached probe result.
            assert fresh._cli_available() is False
            assert mock_probe.call_count == 1
            assert fresh.is_available() is True


def test_cli_transport_stays_primary_and_never_double_bills_on_cli_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", ["Sample economic text " * 10])
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")
    eng = GeminiEngine()

    def _fake_subprocess(cmd, *args, **kwargs):
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="gemini-ocr 0.3.4\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="CLI error on page")

    with (
        patch("socr.engines.base.subprocess.run", side_effect=_fake_subprocess),
        patch("socr.engines.gemini._post_gemini_api") as mock_http,
    ):
        outs = eng.process_pages(pdf, [1], PipelineConfig(timeout=30), dpi=150)

    mock_http.assert_not_called()
    assert len(outs) == 1
    assert outs[0].status == PageStatus.ERROR
    assert outs[0].failure_mode == FailureMode.CLI_ERROR


def test_https_fallback_strips_thoughts_sends_low_thinking_and_meters_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", ["Proposition 1: Equilibrium rate r* = 0.025."])
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-secret-999")
    captured: dict = {}

    def _fake_post(url: str, *, api_key: str, payload: dict, timeout_sec: float) -> httpx.Response:
        captured["url"] = url
        captured["api_key"] = api_key
        captured["payload"] = payload
        captured["timeout_sec"] = timeout_sec
        return _gemini_ok_response(
            "### Proposition 1\n\nEquilibrium rate $r^* = 0.025$.",
            prompt_tokens=1500,
            candidates_tokens=600,
            thoughts_tokens=900,
            include_thought_part=True,
        )

    eng = GeminiEngine()
    cfg = PipelineConfig(gemini_model=DEFAULT_GEMINI_MODEL, timeout=45)
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", side_effect=_fake_post),
    ):
        outs = eng.process_pages(pdf, [1], cfg, dpi=150)

    assert len(outs) == 1
    out = outs[0]
    assert out.status == PageStatus.SUCCESS
    assert out.audit_passed is True
    assert "INTERNAL_THOUGHT_MUST_NEVER_SHIP" not in out.text
    assert "Equilibrium rate $r^* = 0.025$." in out.text
    assert out.llm_input_tokens == 1500
    assert out.llm_output_tokens == 1500  # 600 candidates + 900 thoughts
    assert out.cost_usd == pytest.approx(gemini_tokens_to_usd(1500, 1500))

    assert f"/models/{DEFAULT_GEMINI_MODEL}:generateContent" in captured["url"]
    assert "google-secret-999" not in captured["url"]
    assert captured["api_key"] == "google-secret-999"
    gen_cfg = captured["payload"]["generationConfig"]
    assert gen_cfg["temperature"] == 0.1
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "LOW"}
    prompt_parts = captured["payload"]["contents"][0]["parts"]
    prompt_text = next(p["text"] for p in prompt_parts if "text" in p)
    assert "transcribe only numbers that are printed on the page" in prompt_text

    # Negative token metadata must never yield negative spend; post-dispatch timeout
    # must meter GEMINI_COST_PER_PAGE_USD so abandoned in-flight calls are accounted.
    neg_usage = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "Clean text with malformed usage."}]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": -5000,
                "candidatesTokenCount": -1000,
                "thoughtsTokenCount": -200,
            },
        },
    )
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", return_value=neg_usage),
    ):
        neg_out = GeminiEngine().process_pages(pdf, [1], cfg, dpi=150)[0]
    assert neg_out.status == PageStatus.SUCCESS
    assert neg_out.cost_usd == pytest.approx(GEMINI_COST_PER_PAGE_USD)
    assert neg_out.cost_usd > 0.0

    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch(
            "socr.engines.gemini._post_gemini_api",
            side_effect=httpx.ReadTimeout("timed out after dispatch"),
        ),
    ):
        timed_out = GeminiEngine().process_pages(pdf, [1], cfg, dpi=150)[0]
    assert timed_out.status == PageStatus.ERROR
    assert timed_out.failure_mode == FailureMode.TIMEOUT
    assert timed_out.cost_usd == pytest.approx(GEMINI_COST_PER_PAGE_USD)


def test_https_completion_guards_reject_truncation_refusals_thoughts_only_and_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", ["Table 1: GDP growth 2.4 3.1"])
    monkeypatch.setenv("GEMINI_API_KEY", "secret-abc")
    eng = GeminiEngine()
    cfg = PipelineConfig(timeout=30)

    def _run_with(resp: httpx.Response) -> PageOutput:
        with (
            patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
            patch("socr.engines.gemini._post_gemini_api", return_value=resp),
        ):
            return eng.process_pages(pdf, [1], cfg, dpi=150)[0]

    # 1. MAX_TOKENS truncation with non-empty text MUST fail closed and keep token accounting.
    trunc = _run_with(
        _gemini_ok_response(
            "| Year | GDP |\n|---|---|\n| 2020 | 2.4 |",
            prompt_tokens=1000,
            candidates_tokens=2000,
            thoughts_tokens=500,
            finish_reason="MAX_TOKENS",
        )
    )
    assert trunc.status == PageStatus.ERROR
    assert trunc.failure_mode == FailureMode.CLI_ERROR
    assert trunc.audit_passed is False
    assert trunc.text == ""
    assert trunc.llm_input_tokens == 1000
    assert trunc.llm_output_tokens == 2500
    assert trunc.cost_usd == pytest.approx(gemini_tokens_to_usd(1000, 2500))

    # 2. Missing / unknown finishReason with non-empty text MUST fail closed.
    unknown_finish = _run_with(_gemini_ok_response("Some text", finish_reason="OTHER"))
    assert unknown_finish.status == PageStatus.ERROR
    assert unknown_finish.failure_mode == FailureMode.CLI_ERROR

    # 3. promptFeedback block with no candidates -> safety-block error.
    blocked_prompt = _run_with(
        httpx.Response(
            200,
            json={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []},
        )
    )
    assert blocked_prompt.status == PageStatus.ERROR
    assert gemini_attempt_failure_kind(blocked_prompt) == "safety"

    # 4. RECITATION finishReason -> FailureMode.RECITATION.
    recit = _run_with(_gemini_ok_response("", finish_reason="RECITATION"))
    assert recit.status == PageStatus.ERROR
    assert recit.failure_mode == FailureMode.RECITATION
    assert gemini_attempt_failure_kind(recit) == "safety"

    # 5. Thought-only STOP -> FailureMode.EMPTY_RESPONSE (triggers _retry_empty_answers).
    thought_only = _run_with(
        _gemini_ok_response("", include_thought_part=True, finish_reason="STOP")
    )
    assert thought_only.status == PageStatus.ERROR
    assert thought_only.failure_mode == FailureMode.EMPTY_RESPONSE
    assert gemini_empty_response_message(thought_only.error or "")

    # 6. Non-empty raw answer that cleans to empty (code fence only) -> EMPTY_OUTPUT, not EMPTY_RESPONSE.
    fence_only = _run_with(_gemini_ok_response("```markdown\n```", finish_reason="STOP"))
    assert fence_only.status == PageStatus.ERROR
    assert fence_only.failure_mode == FailureMode.EMPTY_OUTPUT

    # 7. CLI failure placeholder line -> CLI_ERROR.
    placeholder = _run_with(_gemini_ok_response("*[OCR failed for page 1]*", finish_reason="STOP"))
    assert placeholder.status == PageStatus.ERROR
    assert placeholder.failure_mode == FailureMode.CLI_ERROR

    # 8. Valid text part alongside a malformed/non-string sibling part MUST fail closed (no silent loss).
    mixed_parts = _run_with(
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "Valid leading paragraph."},
                                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                            ]
                        },
                    }
                ]
            },
        )
    )
    assert mixed_parts.status == PageStatus.ERROR
    assert mixed_parts.failure_mode == FailureMode.CLI_ERROR
    assert mixed_parts.text == ""

    non_str_part = _run_with(
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": 12345}]},
                    }
                ]
            },
        )
    )
    assert non_str_part.status == PageStatus.ERROR
    assert non_str_part.failure_mode == FailureMode.CLI_ERROR


def test_https_batch_stops_on_spending_cap_redacts_keys_and_validates_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", ["Page one", "Page two", "Page three"])
    monkeypatch.setenv("GEMINI_API_KEY", "PRIMARY_SECRET_KEY_123")
    monkeypatch.setenv("GOOGLE_API_KEY", "SECONDARY_SECRET_KEY_456")
    eng = GeminiEngine()

    calls = {"n": 0}
    long_noise = "x" * 700
    cap_body = (
        f'{{"error": {{"code": 429, "message": "{long_noise} '
        'PRIMARY_SECRET_KEY_123 SECONDARY_SECRET_KEY_456 exceeded monthly spending cap"}}}'
    )

    def _cap_post(url: str, *, api_key: str, payload: dict, timeout_sec: float) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, text=cap_body)

    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", side_effect=_cap_post),
    ):
        outs = eng.process_pages(pdf, [1, 2, 3], PipelineConfig(timeout=30), dpi=150)

    # Spending cap on page 1 must prevent HTTP calls on pages 2 and 3.
    assert calls["n"] == 1
    assert len(outs) == 3
    assert outs[0].failure_mode == FailureMode.CLI_ERROR
    assert "PRIMARY_SECRET_KEY_123" not in (outs[0].error or "")
    assert "SECONDARY_SECRET_KEY_456" not in (outs[0].error or "")
    assert gemini_quota_failure_class(outs[0].error or "") == "exhausted"
    assert outs[1].skip_reason == PAID_DISABLED_SKIP_REASON
    assert outs[2].skip_reason == PAID_DISABLED_SKIP_REASON

    # Invalid model ID containing the live API key must fail closed before HTTP AND redact the key.
    bad_cfg = PipelineConfig(
        gemini_model="gemini-4/../evil?key=primary_secret_key_123",
        timeout=30,
    )
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api") as mock_http,
    ):
        bad_outs = eng.process_pages(pdf, [1], bad_cfg, dpi=150)
        bad_doc = eng.process_document(pdf, tmp_path / "bad_out", bad_cfg)
    mock_http.assert_not_called()
    assert bad_outs[0].status == PageStatus.ERROR
    assert bad_outs[0].failure_mode == FailureMode.CLI_ERROR
    assert "PRIMARY_SECRET_KEY_123" not in (bad_outs[0].error or "").upper()
    assert "PRIMARY_SECRET_KEY_123" not in (bad_doc.model_version or "").upper()
    assert "PRIMARY_SECRET_KEY_123" not in (bad_doc.error or "").upper()

    # Unknown finishReason echoing a lowercase/mixed-case secret must be redacted before uppercasing.
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch(
            "socr.engines.gemini._post_gemini_api",
            return_value=_gemini_ok_response(
                "Some text",
                finish_reason="ERR_primary_secret_key_123",
            ),
        ),
    ):
        leaked_finish = eng.process_pages(pdf, [1], PipelineConfig(timeout=30), dpi=150)[0]
    assert leaked_finish.status == PageStatus.ERROR
    assert "PRIMARY_SECRET_KEY_123" not in (leaked_finish.error or "").upper()


def test_standalone_positive_max_paid_pages_caps_https_calls_and_preflight_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from socr.preflight import check_engine_cli
    from socr.routing.gemini_quota import GEMINI_SKIP_MAX_PAID_PREFIX

    pdf = _make_pdf(tmp_path / "doc.pdf", ["Page one", "Page two", "Page three"])
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    eng = GeminiEngine()

    with patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")):
        chk = check_engine_cli(
            PipelineConfig(
                primary_engine=EngineType.GEMINI,
                enabled_engines=[EngineType.GEMINI],
            )
        )
    assert chk.ok is True

    calls = {"n": 0}

    def _ok_post(url: str, *, api_key: str, payload: dict, timeout_sec: float) -> httpx.Response:
        calls["n"] += 1
        return _gemini_ok_response(f"Transcribed page call {calls['n']}.")

    cfg = PipelineConfig(max_paid_pages=1, max_paid_pages_pinned=True, timeout=30)
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", side_effect=_ok_post),
    ):
        doc_res = eng.process_document(pdf, tmp_path / "out", cfg)

    assert calls["n"] == 1
    assert doc_res.status == DocumentStatus.AUDIT_FAILED
    assert doc_res.audit_passed is False
    assert GEMINI_SKIP_MAX_PAID_PREFIX in (doc_res.error or "")


def test_https_refuses_strict_local_pinned_zero_cap_and_zero_paid_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "doc.pdf", ["Page one"])
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    eng = GeminiEngine()

    for cfg in (
        PipelineConfig(strict_local=True),
        PipelineConfig(max_cost_per_page=0.0, max_cost_per_page_pinned=True),
        PipelineConfig(max_paid_pages=0, max_paid_pages_pinned=True),
    ):
        with (
            patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
            patch("socr.engines.gemini._post_gemini_api") as mock_http,
        ):
            outs = eng.process_pages(pdf, [1], cfg, dpi=150)
            doc_res = eng.process_document(pdf, tmp_path / "out", cfg)
        mock_http.assert_not_called()
        assert outs[0].status == PageStatus.ERROR
        assert outs[0].failure_mode == FailureMode.MODEL_UNAVAILABLE
        assert doc_res.status == DocumentStatus.ERROR
        assert doc_res.failure_mode == FailureMode.MODEL_UNAVAILABLE


def test_process_document_https_parity_and_resolved_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(
        tmp_path / "doc.pdf",
        ["First page prose", "Second page prose", "Third page prose"],
    )
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    cfg = PipelineConfig(gemini_model="gemini-custom-test", timeout=30)

    assert resolved_provenance(PROFILE_GEMINI, cfg) == ("gemini-api", "gemini-custom-test")
    # Non-string gemini_model (e.g. malformed YAML object) must fall back safely without crashing.
    bad_type_cfg = PipelineConfig()
    bad_type_cfg.gemini_model = 12345  # type: ignore[assignment]
    assert resolved_provenance(PROFILE_GEMINI, bad_type_cfg) == (
        "gemini-api",
        DEFAULT_GEMINI_MODEL,
    )

    responses = [
        _gemini_ok_response("First page prose transcribed cleanly."),
        _gemini_ok_response("Second page prose transcribed cleanly."),
        _gemini_ok_response("Third page prose transcribed cleanly."),
    ]
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", side_effect=responses),
    ):
        res = GeminiEngine().process_document(pdf, tmp_path / "out", cfg)

    assert res.status == DocumentStatus.SUCCESS
    assert res.model_version == "gemini-custom-test"
    assert len(res.pages) == 1 and res.pages[0].page_num == 0
    assert "## Page 1" in res.markdown
    assert "## Page 2" in res.markdown
    assert "## Page 3" in res.markdown

    # Partial failure on middle page 2 MUST keep an explicit [page 2 failed: ...] marker
    # under ## Page 2 rather than silently dropping page 2 from the assembled markdown.
    partial_responses = [
        _gemini_ok_response("First page prose transcribed cleanly."),
        httpx.Response(503, text="service unavailable on page two"),
        _gemini_ok_response("Third page prose transcribed cleanly."),
    ]
    with (
        patch("socr.engines.base.subprocess.run", side_effect=FileNotFoundError("no cli")),
        patch("socr.engines.gemini._post_gemini_api", side_effect=partial_responses),
    ):
        partial_res = GeminiEngine().process_document(pdf, tmp_path / "out2", cfg)
    assert partial_res.status == DocumentStatus.AUDIT_FAILED
    assert partial_res.audit_passed is False
    assert "## Page 1" in partial_res.markdown
    assert "## Page 2" in partial_res.markdown
    assert "[page 2 failed:" in partial_res.markdown
    assert "## Page 3" in partial_res.markdown

    # When gemini-ocr CLI is healthy and page_count <= max_paid_pages, whole-PDF CLI
    # execution (BaseEngine.process_document) stays unchanged.
    capped_ok_cfg = PipelineConfig(max_paid_pages=5, max_paid_pages_pinned=True, timeout=30)
    with (
        patch(
            "socr.engines.base.subprocess.run",
            return_value=subprocess.CompletedProcess(["gemini-ocr", "--version"], 0, "0.3.4", ""),
        ),
        patch.object(
            GeminiEngine.__bases__[0],
            "process_document",
            return_value=DocumentStatus.SUCCESS,
        ) as mock_super_doc,
        patch("socr.engines.gemini._post_gemini_api") as mock_http,
    ):
        GeminiEngine().process_document(pdf, tmp_path / "out3", capped_ok_cfg)
    mock_super_doc.assert_called_once()
    mock_http.assert_not_called()


def test_process_shipping_boundary_escalates_qwen_reject_to_gemini_https_without_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paired shipping-boundary test through UnifiedPipeline.process():

    With gemini-ocr CLI absent on PATH, setting GEMINI_API_KEY unlocks rung-2
    Gemini escalation over direct HTTPS when rung-1 Qwen fails the page judge.
    """
    from socr.judge.judge import JudgeVerdict

    prose_head = (
        "Theorem 1 states that equilibrium inflation satisfies the baseline "
        "quarterly monetary policy rule with slope 0.284 and discount 0.990 "
        "where central bank expectations remain firmly anchored under commitment "
        "and discretion in every calibrated macroeconomic regime studied here."
    )
    import textwrap

    native_lines = [
        *textwrap.wrap(prose_head, width=80),
        "Terms alpha \x02 beta and gamma \x02 delta and epsilon \x02 zeta and eta \x02 theta.",
    ]
    clean_gemini_md = f"{prose_head}\n\nTerms alpha and beta and gamma and delta and epsilon and zeta and eta and theta."
    bd_pdf = _make_pdf(tmp_path / "paper.pdf", ["\n".join(native_lines)])

    def _fake_vlm_assess(self, image_path, markdown_text):
        if "0.284" in markdown_text and len(markdown_text.split()) >= 40:
            return JudgeVerdict(
                faithful=True,
                confidence=0.98,
                issues=[],
                suggested_action="accept",
            )
        return JudgeVerdict(
            faithful=False,
            confidence=0.95,
            issues=["truncated reading missing regression terms"],
            suggested_action="escalate_engine",
        )

    def _run_arm(name: str, *, with_gemini_key: bool):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        if with_gemini_key:
            monkeypatch.setenv("GEMINI_API_KEY", "hpc-secret-key-xyz")

        cfg = PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN, EngineType.GEMINI],
            native_first=True,
            enable_gemma_cloud=False,
            table_judge_ladder=False,
            judge_backend="vlm",
            equation_region_lane=False,
            recover_corrupt_math=False,
            max_cost_per_page=0.05,
            max_cost_per_page_pinned=True,
            save_figures=False,
            describe_figure_crops=False,
            quiet=True,
        )
        pipe = UnifiedPipeline(cfg)

        def _fake_qwen_pages(self, pdf_path, page_nums, config, dpi=200, subprocess_timeout=None):
            return [
                PageOutput(
                    page_num=pn,
                    text="too short",
                    status=PageStatus.SUCCESS,
                    engine="qwen",
                    audit_passed=True,
                )
                for pn in page_nums
            ]

        def _no_gemini_cli(cmd, *args, **kwargs):
            raise FileNotFoundError(f"{cmd[0]} not installed on HPC node")

        with (
            patch.object(
                UnifiedPipeline,
                "_resolve_judge_model",
                return_value="qwen3.8:27b",
            ),
            patch("socr.judge.ollama_judge.OllamaVisionJudge.judge", _fake_vlm_assess),
            patch("socr.engines.qwen.QwenEngine.is_available", return_value=True),
            patch("socr.engines.qwen.QwenEngine.process_pages", _fake_qwen_pages),
            patch("socr.engines.base.subprocess.run", side_effect=_no_gemini_cli),
            patch(
                "socr.engines.gemini._post_gemini_api",
                return_value=_gemini_ok_response(
                    clean_gemini_md,
                    prompt_tokens=1100,
                    candidates_tokens=900,
                    thoughts_tokens=300,
                ),
            ) as mock_http,
        ):
            out_dir = tmp_path / name
            result = pipe.process(bd_pdf, out_dir)
            return result, out_dir, mock_http.call_count

    res_no_key, dir_no_key, calls_no_key = _run_arm("no_key", with_gemini_key=False)
    res_with_key, dir_with_key, calls_with_key = _run_arm("with_key", with_gemini_key=True)

    assert calls_no_key == 0
    assert res_no_key.status == DocumentStatus.AUDIT_FAILED
    assert "\ufffd" in res_no_key.markdown

    assert calls_with_key == 1
    assert res_with_key.status == DocumentStatus.SUCCESS
    assert "0.284" in res_with_key.markdown
    assert "\ufffd" not in res_with_key.markdown

    import json

    sidecar = json.loads((dir_with_key / "paper" / "pages" / "00001.json").read_text())
    assert sidecar["engine"] == "gemini"
    assert sidecar["status"] == "success"
    assert sidecar["audit_passed"] is True
    expected_metered_cost = gemini_tokens_to_usd(1100, 1200)
    assert res_with_key.cost == pytest.approx(expected_metered_cost)
    assert sidecar["cost_usd"] == pytest.approx(expected_metered_cost)
    manifest = json.loads((dir_with_key / "paper" / "manifest.json").read_text())
    p1_entries = manifest.get("entries") or manifest.get("pages") or {}
    p1 = p1_entries.get("1") or p1_entries.get(1)
    journal = p1["journal"]
    assert [row["engine"] for row in journal] == ["qwen", "gemini"]
    assert journal[1]["accepted"] is True
    assert journal[1]["cost_usd"] == pytest.approx(expected_metered_cost)
    assert journal[1]["llm_input_tokens"] == 1100
    assert journal[1]["llm_output_tokens"] == 1200
