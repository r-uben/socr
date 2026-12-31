"""PR 6: margin-stamp-clean native tail check, tautological judge loop guard, and rung-2 API model fingerprint.

Covers:
1. ``UnifiedPipeline._native_tail_text`` + ``VLMPageJudge``:
   - Perpendicular publisher download watermarks appended at the end of OUP/Wiley
     content streams (``Bank of England user on 07 December 2026``) are stripped
     before ``_output_reaches_native_tail`` checks cross-page continuations,
     while genuine mid-page truncation and native math-glyph mismatches remain
     fail-closed.
2. ``VLMPageJudge`` tautological rejection guard:
   - Purely self-contradictory ``'X' instead of 'X'`` judge rejections (e.g. GKP
     2020 p. 18's 17-line loop on headless vLLM) raise ``JudgeReplyUnparseableError``
     (recorded as ``JUDGE_CALL_ERROR`` / ``JUDGE_OUTCOME_EXCEPTION`` with raw
     reply preserved), while any non-identical pair or genuine defect stays a
     completed rejection.
3. ``UnifiedPipeline._run_fingerprint``:
   - Hashes ``SOCR_GEMINI_TABLE_JUDGE_MODEL`` when ``table_judge_ladder`` is
     enabled (never hashing ``GEMINI_API_KEY``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import fitz
import pytest

from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import PROFILE_GEMINI, PROFILE_QWEN_LOCAL
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_EXCEPTION,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState
from socr.judge.judge import (
    JUDGE_CALL_ERROR,
    JUDGE_CALL_VERDICT,
    JudgeReplyUnparseableError,
    JudgeVerdict,
)
from socr.judge.ollama_judge import OllamaVisionJudge
from socr.pipeline.agentic import route_page
from socr.pipeline.judges import VLMPageJudge
from socr.pipeline.orchestrator import UnifiedPipeline


def test_loaded_source_is_this_checkout() -> None:
    import socr

    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


class _StubJudge:
    def __init__(self, verdict: JudgeVerdict) -> None:
        self._verdict = verdict
        self.model = "Qwen/Qwen3-VL-30B-A3B-Instruct"

    def judge(self, image_path: Path, ocr_text: str) -> JudgeVerdict:
        return self._verdict


def _build_oup_stamped_pdf(tmp_path: Path, *, with_greek_theta: bool = False) -> tuple[Path, str]:
    """Born-digital page ending mid-sentence + right-margin rotated OUP download stamp."""
    pdf = tmp_path / "oup_p23.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    body_lines = [
        "5.1 Moral hazard and crisis dynamics",
        "In our baseline calibration the recovery parameter "
        + ("θ = 0.73" if with_greek_theta else "alpha = 0.36"),
        "governs the degree of moral hazard and, therefore, the incidence of financial",
    ]
    for idx, line in enumerate(body_lines):
        fn = "china-s" if with_greek_theta and "θ" in line else "helv"
        page.insert_text((72, 120 + idx * 20), line, fontsize=10, fontname=fn)

    # Appended AFTER body text in content stream along outer right margin (x=595, rotated 90 deg)
    stamp = (
        "Downloaded from https://academic.oup.com/restud/advance-article/doi/10.1093/restud/rdag042 "
        "by Bank of England user on 07 December 2026"
    )
    page.insert_text((595, 700), stamp, fontsize=7, rotate=90)
    doc.save(str(pdf))
    doc.close()
    return pdf, "\n".join(body_lines)


def test_margin_stamp_does_not_defeat_false_truncation_override_through_pipeline_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf, complete_body = _build_oup_stamped_pdf(tmp_path)
    state = DocumentState(DocumentHandle(pdf))
    with fitz.open(str(pdf)) as doc:
        raw_native = doc[0].get_text("text")
    assert raw_native.strip().endswith("December 2026")
    state.pages[1].native_text = raw_native

    cfg = PipelineConfig(
        quiet=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="vlm",
    )
    pipe = UnifiedPipeline(cfg)
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "stub-vlm:1b")
    monkeypatch.setattr(pipe, "_make_page_renderer", lambda _st: lambda _pn: tmp_path / "p1.png")

    verdict = JudgeVerdict(
        faithful=False,
        issues=[
            "The transcription is truncated at the end of the page, cutting off the last sentence of the paragraph in section 5.1."
        ],
        confidence=0.88,
        suggested_action="retry_same",
        raw='{"faithful": false}',
    )
    monkeypatch.setattr(OllamaVisionJudge, "judge", lambda self, img, txt: verdict)

    page_judge = pipe._build_page_judge(state)

    complete_out = PageOutput(
        page_num=1, text=complete_body, status=PageStatus.SUCCESS, engine="qwen"
    )
    cut_out = PageOutput(
        page_num=1,
        text="5.1 Moral hazard and crisis dynamics\nIn our baseline calibration the recovery parameter",
        status=PageStatus.SUCCESS,
        engine="qwen",
    )

    assert page_judge.assess(complete_out, PROFILE_QWEN_LOCAL).accept is True
    assert page_judge.assess(cut_out, PROFILE_QWEN_LOCAL).accept is False


def test_margin_stamp_tail_override_still_enforces_native_math_glyph_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overriding a false truncation complaint must still run audit_page_math_against_native."""
    pdf, _ = _build_oup_stamped_pdf(tmp_path, with_greek_theta=True)
    state = DocumentState(DocumentHandle(pdf))
    with fitz.open(str(pdf)) as doc:
        state.pages[1].native_text = doc[0].get_text("text")

    cfg = PipelineConfig(
        quiet=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="vlm",
    )
    pipe = UnifiedPipeline(cfg)
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "stub-vlm:1b")
    monkeypatch.setattr(pipe, "_make_page_renderer", lambda _st: lambda _pn: tmp_path / "p1.png")

    verdict = JudgeVerdict(
        faithful=False,
        issues=["The transcription is truncated at the end of the page."],
        confidence=0.88,
        suggested_action="retry_same",
        raw='{"faithful": false}',
    )
    monkeypatch.setattr(OllamaVisionJudge, "judge", lambda self, img, txt: verdict)
    page_judge = pipe._build_page_judge(state)

    # Reaches the tail ("incidence of financial") but drops printed Greek θ -> substituted with 'o'!
    bad_math_body = (
        "5.1 Moral hazard and crisis dynamics\n"
        "In our baseline calibration the recovery parameter o = 0.73\n"
        "governs the degree of moral hazard and, therefore, the incidence of financial"
    )
    out = PageOutput(page_num=1, text=bad_math_body, status=PageStatus.SUCCESS, engine="qwen")
    decision = page_judge.assess(out, PROFILE_QWEN_LOCAL)
    assert decision.accept is False
    assert "math glyph mismatch" in decision.reason


def test_tautological_judge_loop_records_error_and_marks_exception_outcome() -> None:
    gkp_p18_issues = [
        "The value for the parameter 'b' (Inv. Technology) is incorrectly transcribed as '-0.83%' instead of '-0.83%'.",
        "The value for the parameter 'a' (Inv. Technology) is incorrectly transcribed as '0.53' instead of '0.53'.",
    ] * 8
    raw_json = '{"faithful": false, "issues": ["tautology"]}'
    records: list[dict] = []
    judge = VLMPageJudge(
        _StubJudge(
            JudgeVerdict(
                faithful=False,
                issues=gkp_p18_issues,
                confidence=0.85,
                suggested_action="retry_same",
                raw=raw_json,
            )
        ),
        render_image=lambda _n: Path("/tmp/p18.png"),
        record_call=records.append,
    )

    out = PageOutput(
        page_num=18, text="b = -0.83%, a = 0.53", status=PageStatus.SUCCESS, engine="qwen"
    )
    with pytest.raises(JudgeReplyUnparseableError):
        judge.assess(out, PROFILE_QWEN_LOCAL)
    assert len(records) == 1
    assert records[0]["outcome"] == JUDGE_CALL_ERROR
    assert records[0]["reply"] == raw_json

    # Through route_page: stamps JUDGE_OUTCOME_EXCEPTION (missing verdict), not JUDGE_OUTCOME_COMPLETED.
    routed = route_page(
        18,
        [PROFILE_QWEN_LOCAL],
        lambda prof, pn: PageOutput(
            page_num=pn,
            text="b = -0.83%, a = 0.53",
            status=PageStatus.SUCCESS,
            engine=prof.engine.value,
        ),
        judge,
    )
    assert routed.accepted is False
    assert routed.attempts[0].output.judge_outcome == JUDGE_OUTCOME_EXCEPTION


@pytest.mark.parametrize(
    "issues",
    [
        # Distinct values (real sign error)
        ["The value for 'b' is transcribed as '-0.83%' instead of '0.83%'."],
        # Distinct values (Greenwood p. 55 truncation + equation defect)
        [
            "The final sentence is truncated mid-word ('no' instead of 'no crisis')",
            "The equation for PPV is missing the variable 'c' in the linear term",
        ],
        # One tautological line mixed with one real equation complaint
        [
            "The value for 'a' is transcribed as '0.53' instead of '0.53'.",
            "Equation (2.10) drops xi_{t+1} from the expectation.",
        ],
    ],
)
def test_non_tautological_or_mixed_rejections_stay_completed_verdicts(issues: list[str]) -> None:
    records: list[dict] = []
    judge = VLMPageJudge(
        _StubJudge(
            JudgeVerdict(
                faithful=False,
                issues=issues,
                confidence=0.9,
                suggested_action="escalate_engine",
                raw='{"faithful": false}',
            )
        ),
        render_image=lambda _n: Path("/tmp/p1.png"),
        record_call=records.append,
    )
    routed = route_page(
        1,
        [PROFILE_QWEN_LOCAL],
        lambda prof, pn: PageOutput(
            page_num=pn, text="sample reading", status=PageStatus.SUCCESS, engine=prof.engine.value
        ),
        judge,
    )
    assert routed.accepted is False
    assert records[0]["outcome"] == JUDGE_CALL_VERDICT
    assert routed.attempts[0].output.judge_outcome == JUDGE_OUTCOME_COMPLETED


def test_run_fingerprint_tracks_headless_gemini_table_judge_model_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from socr.pipeline import orchestrator as orch

    monkeypatch.setattr(orch, "_socr_source_digest", lambda: "pinned-digest")
    base_kw = dict(
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="heuristic",
    )

    monkeypatch.setenv("SOCR_GEMINI_TABLE_JUDGE_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-alpha")
    fp_enabled_a = UnifiedPipeline(
        PipelineConfig(table_judge_ladder=True, **base_kw)
    )._run_fingerprint()

    # Changing GEMINI_API_KEY must NEVER change or enter the fingerprint.
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-beta")
    fp_enabled_same_model = UnifiedPipeline(
        PipelineConfig(table_judge_ladder=True, **base_kw)
    )._run_fingerprint()
    assert fp_enabled_a == fp_enabled_same_model

    # Changing SOCR_GEMINI_TABLE_JUDGE_MODEL MUST invalidate the fingerprint when ladder is enabled.
    monkeypatch.setenv("SOCR_GEMINI_TABLE_JUDGE_MODEL", "gemini-4.0-pro")
    fp_enabled_b = UnifiedPipeline(
        PipelineConfig(table_judge_ladder=True, **base_kw)
    )._run_fingerprint()
    assert fp_enabled_a != fp_enabled_b

    # When table_judge_ladder is disabled, SOCR_GEMINI_TABLE_JUDGE_MODEL must NOT move the fingerprint.
    monkeypatch.setenv("SOCR_GEMINI_TABLE_JUDGE_MODEL", "gemini-3.8-flash")
    fp_disabled_a = UnifiedPipeline(
        PipelineConfig(table_judge_ladder=False, **base_kw)
    )._run_fingerprint()
    monkeypatch.setenv("SOCR_GEMINI_TABLE_JUDGE_MODEL", "gemini-4.0-pro")
    fp_disabled_b = UnifiedPipeline(
        PipelineConfig(table_judge_ladder=False, **base_kw)
    )._run_fingerprint()
    assert fp_disabled_a == fp_disabled_b
