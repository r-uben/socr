"""Tests for VLMPageJudge cross-page truncation false-rejection override.

Local VLM judges routinely reject clean academic page transcriptions because the
last sentence continues onto the next page (e.g. Christiano et al. pp. 24 & 35).
When every judge issue is purely an end-of-page truncation/header complaint AND
the transcription actually reaches the tail words of the page's native text
layer, VLMPageJudge accepts instead of escalating or demoting to garbled native.
"""

from __future__ import annotations

from pathlib import Path

from socr.core.config import EngineType
from socr.core.providers import ProviderProfile
from socr.core.result import PageOutput, PageStatus
from socr.judge.judge import JudgeVerdict
from socr.pipeline.agentic import route_page
from socr.pipeline.judges import VLMPageJudge

_QWEN_PROFILE = ProviderProfile(
    engine=EngineType.QWEN,
    tier="local",
    cost_per_page_usd=0.0,
    supports_per_page=True,
    id="qwen",
    backend="ollama",
    model="qwen3-vl:30b-a3b-instruct",
)
_GEMINI_PROFILE = ProviderProfile(
    engine=EngineType.GEMINI,
    tier="cloud",
    cost_per_page_usd=0.02,
    supports_per_page=True,
    id="gemini",
    backend="gemini-api",
    model="gemini-4-hydrogen",
)


class _StubJudge:
    def __init__(self, verdict: JudgeVerdict) -> None:
        self._verdict = verdict
        self.model = "stub-judge"

    def judge(self, image_path: Path, ocr_text: str) -> JudgeVerdict:
        return self._verdict


def _native_page_ending_mid_sentence() -> str:
    return (
        "Section 3.4 discusses welfare costs under optimal policy.\n"
        "In our benchmark calibration the Ramsey equilibrium achieves lower volatility.\n"
        "We also find that households would pay 0.19 percent"
    )


def test_false_end_of_page_truncation_is_overridden_when_output_reaches_native_tail() -> None:
    verdict = JudgeVerdict(
        faithful=False,
        issues=[
            "The final sentence is truncated: 'We also find that households would pay 0.19 percent' is incomplete and cuts off mid-phrase.",
            "The page number '119' is missing from the transcription.",
        ],
        confidence=0.9,
        suggested_action="escalate_engine",
    )
    judge = VLMPageJudge(
        _StubJudge(verdict),
        render_image=lambda _n: Path("/tmp/p35.png"),
        native_text_for_page=lambda _n: _native_page_ending_mid_sentence(),
    )
    out = PageOutput(
        page_num=35,
        text=_native_page_ending_mid_sentence(),
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    decision = judge.assess(out, _QWEN_PROFILE)
    assert decision.accept is True
    assert "cross-page boundary" in decision.reason


def test_genuine_mid_page_truncation_is_not_overridden() -> None:
    verdict = JudgeVerdict(
        faithful=False,
        issues=["The page is truncated partway down and missing the final paragraph."],
        confidence=0.95,
        suggested_action="escalate_engine",
    )
    judge = VLMPageJudge(
        _StubJudge(verdict),
        render_image=lambda _n: Path("/tmp/p35.png"),
        native_text_for_page=lambda _n: _native_page_ending_mid_sentence(),
    )
    truncated_out = PageOutput(
        page_num=35,
        text="Section 3.4 discusses welfare costs under optimal policy.",
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    decision = judge.assess(truncated_out, _QWEN_PROFILE)
    assert decision.accept is False


def test_real_math_defect_alongside_truncation_is_not_overridden() -> None:
    verdict = JudgeVerdict(
        faithful=False,
        issues=[
            "The final sentence is truncated at the end of the page.",
            "Equation (3.21) is incorrect: missing subscript w on psi.",
        ],
        confidence=0.9,
        suggested_action="escalate_engine",
    )
    judge = VLMPageJudge(
        _StubJudge(verdict),
        render_image=lambda _n: Path("/tmp/p24.png"),
        native_text_for_page=lambda _n: _native_page_ending_mid_sentence(),
    )
    out = PageOutput(
        page_num=24,
        text=_native_page_ending_mid_sentence(),
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    decision = judge.assess(out, _QWEN_PROFILE)
    assert decision.accept is False


def test_empty_or_scanned_native_layer_never_overrides_truncation() -> None:
    verdict = JudgeVerdict(
        faithful=False,
        issues=["The final sentence is truncated at the end of the page."],
        confidence=0.9,
        suggested_action="escalate_engine",
    )
    judge = VLMPageJudge(
        _StubJudge(verdict),
        render_image=lambda _n: Path("/tmp/p1.png"),
        native_text_for_page=lambda _n: "",
    )
    out = PageOutput(
        page_num=1,
        text="We also find that households would pay 0.19 percent",
        status=PageStatus.SUCCESS,
        engine="qwen",
    )
    assert judge.assess(out, _QWEN_PROFILE).accept is False


def test_route_page_accepts_rung1_on_false_truncation_and_escalates_on_real_truncation() -> None:
    verdict = JudgeVerdict(
        faithful=False,
        issues=["The final sentence is truncated and cuts off mid-phrase."],
        confidence=0.9,
        suggested_action="escalate_engine",
    )
    judge = VLMPageJudge(
        _StubJudge(verdict),
        render_image=lambda _n: Path("/tmp/p35.png"),
        native_text_for_page=lambda _n: _native_page_ending_mid_sentence(),
    )
    calls_complete: list[str] = []

    def run_complete(profile: ProviderProfile, page_num: int) -> PageOutput:
        calls_complete.append(profile.engine.value)
        return PageOutput(
            page_num=page_num,
            text=_native_page_ending_mid_sentence(),
            status=PageStatus.SUCCESS,
            engine=profile.engine.value,
        )

    res_complete = route_page(35, [_QWEN_PROFILE, _GEMINI_PROFILE], run_complete, judge)
    assert res_complete.accepted is True
    assert calls_complete == ["qwen"], "complete page must accept on rung 1 with 0 cloud calls"

    calls_truncated: list[str] = []

    def run_truncated(profile: ProviderProfile, page_num: int) -> PageOutput:
        calls_truncated.append(profile.engine.value)
        return PageOutput(
            page_num=page_num,
            text="Section 3.4 discusses welfare costs under optimal policy.",
            status=PageStatus.SUCCESS,
            engine=profile.engine.value,
        )

    res_truncated = route_page(35, [_QWEN_PROFILE, _GEMINI_PROFILE], run_truncated, judge)
    assert res_truncated.accepted is False
    assert calls_truncated == ["qwen", "gemini"], "truly truncated output must still escalate"
