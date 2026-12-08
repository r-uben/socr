"""Cold review round 3 on the P3+P5 branch (`fix/p3-p5-judged-bytes-ship`).

The round-2 review re-tested every fix and found four of them incomplete. These
are the cold reviewer's own canaries, adapted to run in-repo and to exercise the
production seams rather than local helpers:

1. **Operational-failure laundering.** The crop lane is reachable on ladder
   exhaustion with a non-empty operational failure (a truncated provider read).
   The re-judge rewrote the candidate to SUCCESS/NONE before judging and then
   promoted that state while the old `error` string stood. A crop repairs
   tables; it does not repair a truncated read.
2. **Guard reuse.** `origin/main` already carries PR #518's guards, and the
   local re-implementations were weaker: the delimiter regex missed the
   contract's own case-insensitive / leading-whitespace / trailing-text forms,
   and the LaTeX tokenizer's exponent exclusion is the exact hole #518 closed
   (an invented 9 hiding in `x^9`).
3. **Judge-event ownership.** A swapped instance-global sink cannot isolate a
   judge that TIMED OUT: its worker keeps running and its late event reached
   `state.events`, or another re-judge's scratch list.
4. **Metering attribution and durability.** A heuristic re-judge was journalled
   as the winning OCR engine at that engine's page price, and the extra spend
   did not survive a terminal resume.

Hermetic: no provider, no network, no live model. The equation cases patch the
crop reader (`latex_for_crop`) so the REAL `process_equation_region` chain runs.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

fitz = pytest.importorskip("fitz")

from ocr_output_contract import PAGE_MARKER_RE  # noqa: E402

from socr.core.audit_log import AuditEvent  # noqa: E402
from socr.core.config import EngineType, PipelineConfig  # noqa: E402
from socr.core.document import DocumentHandle  # noqa: E402
from socr.core.manifest import SOCR_MARKER_RE  # noqa: E402
from socr.core.providers import PROFILE_GEMINI  # noqa: E402
from socr.core.result import (  # noqa: E402
    DocumentStatus,
    EngineResult,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState  # noqa: E402
from socr.pipeline.agentic import AcceptDecision  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)?")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text or ""))


class _AcceptSuccessOnly:
    """Stand-in for the composed judge: accepts only a SUCCESS-status reading."""

    def assess(self, output, provider):
        return AcceptDecision(
            accept=output.status is PageStatus.SUCCESS,
            reason="success status" if output.status is PageStatus.SUCCESS else "not success",
        )


def _state(tmp_path: Path, text: str = "old"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pdf = tmp_path / "doc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "source page")
    doc.save(pdf)
    doc.close()
    state = DocumentState(DocumentHandle(pdf))
    bo = PageOutput(
        page_num=1,
        text=text,
        status=PageStatus.SUCCESS,
        engine="gemini",
        provider_id=PROFILE_GEMINI.id,
        cost_usd=PROFILE_GEMINI.cost_per_page_usd,
    )
    ps = state.pages[1]
    ps.is_born_digital = False
    ps.attempts.append(bo)
    ps.best_output = bo
    return state, ps, bo


# ---------------------------------------------------------------------------
# 2 — the equation seam reuses main's guards, and they are stronger
# ---------------------------------------------------------------------------


def _drive_equation_seam(
    tmp_path: Path, raw_latex: str, native_text: str, *, encoding_suspect: bool = False
):
    """Run the REAL GH-36b seam with only the crop reader stubbed.

    `process_equation_region` (PR #518's choke point) therefore runs for real,
    including its assembly-contract gate.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    pipeline = UnifiedPipeline(PipelineConfig(quiet=True))
    state = MagicMock(spec=DocumentState)
    state.events = [
        AuditEvent(
            page_num=1,
            kind="equation_region_detected",
            engine="",
            detail="",
            data={"crop_path": str(tmp_path / "eq_p1_r0.png")},
        )
    ]
    page_state = MagicMock()
    page_state.native_text = native_text
    page_state.has_corrupt_math = False
    page_state.has_encoding_hygiene_suspect = encoding_suspect
    state.pages = {1: page_state}

    out = PageOutput(page_num=1, text=native_text, status=PageStatus.SUCCESS, engine="qwen")
    with patch("socr.math.equation_latex.latex_for_crop", return_value=raw_latex):
        pipeline._attach_equation_latex_sidecars(state, [out])
    return out, state


class TestEquationGuardsAreMainsGuards:
    @pytest.mark.parametrize("latex", [r"x^9", r"10^9", r"x^{9}"])
    def test_exponent_digit_must_not_evade_the_presence_guard(
        self, tmp_path: Path, latex: str
    ) -> None:
        """PR #518 removed the exponent exclusion from the tokenizer precisely
        because `x^9` let an invented 9 through. Re-adding one at a second seam
        would reopen the closed hole."""
        # The scratch directory name must carry no digits: it lands in the
        # crop path inside the sidecar, and a digit there would be mistaken for
        # the invented one this test is looking for.
        out, state = _drive_equation_seam(
            tmp_path / "exponent",
            raw_latex=latex,
            native_text="The estimate is 42.8 per cent in 2024.",
        )
        assert "```latex" not in out.text, f"an invented 9 hid inside {latex!r} and was attached"
        assert any(e.kind == "equation_sidecar_refused" for e in state.events)

    @pytest.mark.parametrize(
        "marker", ["## page 2", "    ## Page 2", "## Page 2 trailing"], ids=[0, 1, 2]
    )
    def test_guard_matches_the_actual_page_contract(self, tmp_path: Path, marker: str) -> None:
        """The contract's own regex is case-insensitive, allows leading
        whitespace and trailing text. A guard that misses those forms lets a
        model reading split the document."""
        assert PAGE_MARKER_RE.search(marker), "control: the contract splits on this"
        out, _state = _drive_equation_seam(
            tmp_path / f"m{abs(hash(marker))}",
            raw_latex=f"y = 2x + 1\n{marker}",
            native_text="The line is y equals 2 x plus 1.",
        )
        assert not PAGE_MARKER_RE.search(out.text), (
            "a model-authored page boundary reached the shipped body"
        )

    def test_a_grounded_sidecar_is_still_attached(self, tmp_path: Path) -> None:
        out, state = _drive_equation_seam(
            tmp_path / "clean",
            raw_latex="x = 42.8",
            native_text="The estimate is 42.8 per cent.",
        )
        assert "42.8" in out.text
        assert "```latex" in out.text, "the guard must not refuse a grounded sidecar"
        assert not any(e.kind == "equation_sidecar_refused" for e in state.events)

    def test_a_page_with_no_numbers_is_unverifiable_not_invented(self, tmp_path: Path) -> None:
        """`region_presence_verdict` abstains when the page has no numeric
        oracle, so notation-only LaTeX on a prose page is not convicted."""
        out, state = _drive_equation_seam(
            tmp_path / "abstain",
            raw_latex=r"E = mc^2",
            native_text="E equals m c squared linearised",
        )
        assert "```latex" in out.text
        assert not any(e.kind == "equation_sidecar_refused" for e in state.events)

    def test_a_damaged_text_layer_refuses_a_numeric_reading(self, tmp_path: Path) -> None:
        """GH-543: the legacy seam had GH-522's hole.

        Only PRESENCE_INVENTED refused here, so an encoding-suspect page --
        where an oracle EXISTS but cannot be trusted -- still attached a
        crop-backed LaTeX sidecar carrying numbers nobody could check. Probing
        the fix showed nothing covered it: removing the refusal entirely left
        the whole equation suite green.
        """
        out, state = _drive_equation_seam(
            tmp_path / "damaged",
            raw_latex=r"y = 2x + 0.9137",
            native_text="regression on 42 observations",
            encoding_suspect=True,
        )

        assert "```latex" not in out.text, (
            "an unchecked numeric reading was attached on a page whose text layer is damaged"
        )
        refused = [e for e in state.events if e.kind == "equation_sidecar_refused"]
        assert len(refused) == 1, "the refusal must be recorded, not silent"
        assert "could not check" in refused[0].detail, (
            f"the refusal is recorded as the wrong KIND of refusal: {refused[0].detail!r}"
        )
        assert "![equation crop]" in out.text, "the crop must stay as evidence"

    def test_a_damaged_text_layer_still_attaches_a_symbol_only_reading(
        self, tmp_path: Path
    ) -> None:
        """The scoping control: nothing in it can be invented."""
        out, state = _drive_equation_seam(
            tmp_path / "damaged_symbols",
            raw_latex=r"\alpha + \beta = \gamma",
            native_text="regression on 42 observations",
            encoding_suspect=True,
        )

        assert "```latex" in out.text, (
            "a symbol-only reading was refused on a damaged page; it carries no "
            "value that could be invented"
        )
        assert not any(e.kind == "equation_sidecar_refused" for e in state.events)


# ---------------------------------------------------------------------------
# 2b — the fabricated-ref sanitizer adds only marker prose
# ---------------------------------------------------------------------------


class TestImageRefSanitizerIsSubtractiveOutsideMarkers:
    def test_image_ref_exception_is_really_subtractive(self, tmp_path: Path) -> None:
        """The round-2 version of this test was vacuous: its MagicMock state had
        no usable handle, the URL-index lookup raised, and only phantom deletion
        ran. With the index forced empty the fabricated-ref gate really runs --
        and it REPLACES the ref with socr's own marker.

        The invariant is therefore about CONTENT: every token added lies inside
        a recognised socr marker span, and no content token changes."""
        pipeline = UnifiedPipeline(PipelineConfig(quiet=True, save_figures=False))
        state = MagicMock()
        state.events = []
        state.pages = {}
        before = "Revenue 42.8.\n\n![chart](https://example.invalid/invented999.png)"
        out = PageOutput(page_num=1, text=before, status=PageStatus.SUCCESS, engine="qwen")

        with patch.object(pipeline, "_source_url_index", return_value=frozenset()):
            pipeline._sanitize_agentic_page_image_refs(state, 1, out, tmp_path)

        assert out.text != before, "the fixture must actually trigger the fabricated-ref gate"
        outside_markers = SOCR_MARKER_RE.sub(" ", out.text)
        assert _tokens(outside_markers) <= _tokens(before), (
            "content outside socr's own markers must be subtractive only"
        )
        assert "invented999" not in out.text


# ---------------------------------------------------------------------------
# 3 — judge-event ownership per invocation
# ---------------------------------------------------------------------------


class TestJudgeEventOwnership:
    def test_timed_out_worker_late_event_is_dropped(self, tmp_path: Path) -> None:
        """An abandoned ``_TimeoutJudge`` worker must not append late audit events."""
        from socr.judge.judge import PageJudgeTimeoutError

        state, _ps, bo = _state(tmp_path, text="candidate")
        pipeline = UnifiedPipeline(PipelineConfig(quiet=True, judge_backend="heuristic"))
        release = threading.Event()
        finished = threading.Event()

        class _LateEventJudge:
            def assess(self, output, provider):
                release.wait(timeout=2)
                pipeline._record_judge_event(
                    state,
                    AuditEvent(
                        page_num=1, kind="late_candidate_hard_fail", engine="gemini", detail="x"
                    ),
                )
                finished.set()
                return AcceptDecision(accept=False, reason="late hard fail")

        judge = pipeline._TimeoutJudge(_LateEventJudge(), timeout_sec=0.01, owner=pipeline)
        with pytest.raises(PageJudgeTimeoutError):
            judge.assess(bo, PROFILE_GEMINI)
        release.set()
        assert finished.wait(timeout=2)
        assert "late_candidate_hard_fail" not in [e.kind for e in state.events]

    def test_on_time_worker_event_is_recorded(self, tmp_path: Path) -> None:
        """Control: an on-time worker's event still reaches ``state.events``."""
        state, _ps, bo = _state(tmp_path, text="candidate")
        pipeline = UnifiedPipeline(PipelineConfig(quiet=True, judge_backend="heuristic"))

        class _FastJudge:
            def assess(self, output, provider):
                pipeline._record_judge_event(
                    state,
                    AuditEvent(page_num=1, kind="on_time_event", engine="gemini", detail="ok"),
                )
                return AcceptDecision(accept=True, reason="ok")

        judge = pipeline._TimeoutJudge(_FastJudge(), timeout_sec=5.0, owner=pipeline)
        decision = judge.assess(bo, PROFILE_GEMINI)
        assert decision.accept is True
        assert "on_time_event" in [e.kind for e in state.events]
