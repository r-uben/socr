"""Regression guards for native-floor U+FFFD leaks and #1647 bucket/sidecar parity.

Covers:
1. ``native+math`` routing & selection exclusion when native text carries C0 control
   bytes, literal U+FFFD, minus-as-digit / control-byte-before-digit hits, or a
   flattened unreconstructed table, while preserving ``native+math`` for genuine
   mojibake-only corrupt-math pages.
2. ``SelectionProvenance.JUDGE_REJECTED_MODEL_KEPT`` keeping deterministic-audit-clean
   VLM-refused readings under ``PageStatus.WARNING`` / ``#1129`` disclosure over
   positively byte/glyph-damaged native floors, while abstaining on clean native
   layers, scan-failed-only flags, truncated/middle-dropped readings, math/overbar
   drops, failed formula scans, grids, and runaway loops.
3. Neutralizing raw C0 bytes and U+FFFD inside ``#1129``'s unaccepted-page banner,
   stripping trailing SSRN/download footers for tail checks, rejecting raw empty-issue
   ``faithful=false`` VLM replies as ``JudgeReplyUnparseableError``, and preventing
   ``#1647`` double-counting / ``judge_timeout_candidate`` sidecar leakage when a kept
   model reading coexists with a timed-out rung.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import fitz
import pytest

from socr.core import manifest as _manifest
from socr.core.config import EngineType, PipelineConfig
from socr.core.damaged_layer import REPLACEMENT_CHAR
from socr.core.document import DocumentHandle
from socr.core.manifest import SelectionProvenance, _select_page_output_tagged
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import (
    DocumentStatus,
    FailureMode,
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_TIMEOUT,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState
from socr.judge.judge import JUDGE_CALL_ERROR, JudgeReplyUnparseableError, JudgeVerdict
from socr.pipeline import orchestrator as orch
from socr.pipeline.agentic import VLMPageJudge
from socr.pipeline.orchestrator import UnifiedPipeline

_PROSE_PARAGRAPH = (
    "Monetary policy shocks propagate through financial intermediaries and alter risk "
    "premia across corporate bond markets, with persistent effects on real investment "
    "and aggregate output over subsequent quarters."
)

_TAIL_SENTENCE = (
    "Under equilibrium borrowing constraints, households maximize discounted utility "
    "subject to the collateral co-"
)


def test_loaded_source_is_this_checkout() -> None:
    import socr

    src = Path(__file__).resolve().parents[1] / "src"
    assert Path(socr.__file__).resolve().is_relative_to(src), socr.__file__


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        UnifiedPipeline, "_available_engines_for_agentic", lambda self: [PROFILE_QWEN_LOCAL]
    )
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")


def _make_pdf(path: Path, lines: list[str]) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    y = 72.0
    for line in lines:
        page.insert_text((54, y), line, fontname="helv", fontsize=10)
        y += 14.0
    doc.save(path)
    doc.close()
    return path


class _StubQwenEngine:
    name = "qwen"

    def __init__(self, page_text: str) -> None:
        self.page_text = page_text
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
        self.calls += 1
        return [
            PageOutput(
                page_num=n,
                text=self.page_text,
                status=PageStatus.SUCCESS,
                engine="qwen",
            )
            for n in page_nums
        ]


class _FixedVLMBackend:
    model = "Qwen/Qwen3-VL-30B-A3B-Instruct"

    def __init__(self, verdict: JudgeVerdict) -> None:
        self._verdict = verdict

    def judge(self, image_path, text: str) -> JudgeVerdict:
        return self._verdict


def _base_config(**overrides) -> PipelineConfig:
    params = dict(
        agentic=True,
        quiet=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        native_first=True,
        write_manifest=True,
        dual_pass_tables=False,
        table_judge_ladder=False,
        detect_equations=False,
        save_figures=False,
    )
    params.update(overrides)
    return PipelineConfig(**params)


def test_balke_control_byte_corrupt_math_routes_to_whole_page_ocr_while_mojibake_keeps_hybrid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pages with >=4 C0 control bytes must go to whole-page OCR (0 U+FFFD), whereas
    delimiter/operator mojibake without control bytes keeps the crop-backed hybrid."""
    import socr.math.recover as math_recover

    balke_lines = [
        _PROSE_PARAGRAPH[:95],
        _PROSE_PARAGRAPH[95:],
        "Constant \x020.284 and \x020.133 and \x020.412 and \x020.519 in the regression.",
        _TAIL_SENTENCE,
    ]
    balke_pdf = _make_pdf(tmp_path / "balke.pdf", balke_lines)

    mojibake_lines = [
        _PROSE_PARAGRAPH[:95],
        _PROSE_PARAGRAPH[95:],
        "PðA or BÞ ¼ PðAÞ þ PðBÞ",
    ]
    mojibake_pdf = _make_pdf(tmp_path / "mojibake.pdf", mojibake_lines)

    clean_qwen_text = (
        f"{_PROSE_PARAGRAPH}\n\n"
        "Constant -0.284 and -0.133 and -0.412 and -0.519 in the regression.\n\n"
        f"{_TAIL_SENTENCE}"
    )

    monkeypatch.setattr(
        math_recover,
        "latex_for_image",
        lambda *a, **kw: r"P(A \text{ or } B) = P(A) + P(B)",
    )

    def _run(pdf: Path, tag: str, *, block_enabled: bool):
        eng = _StubQwenEngine(clean_qwen_text)
        with monkeypatch.context() as m:
            m.setattr(orch, "get_engine", lambda _et: eng)
            if not block_enabled:
                import socr.core.structure_selection as struct_sel
                import socr.pipeline.lane_equations as lane_eq

                m.setattr(struct_sel, "native_blocks_corrupt_math_hybrid", lambda *a, **kw: False)
                m.setattr(lane_eq, "native_blocks_corrupt_math_hybrid", lambda *a, **kw: False)
            pipe = UnifiedPipeline(_base_config(judge_backend="heuristic"))
            pipe._resolve_crop_vlm_model = lambda: None
            out_dir = tmp_path / f"out_{tag}"
            res = pipe.process(pdf, output_dir=out_dir)
            sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
            page_md = next(out_dir.rglob("pages/00001.md")).read_text()
            return res, sidecar, page_md, eng.calls

    # Same-process difference pin on Balke-shaped C0 page:
    res_off, sc_off, md_off, calls_off = _run(balke_pdf, "balke_off", block_enabled=False)
    res_on, sc_on, md_on, calls_on = _run(balke_pdf, "balke_on", block_enabled=True)

    assert sc_off["engine"] == "native+math"
    assert calls_off == 0
    assert md_off.count(REPLACEMENT_CHAR) == 4

    assert sc_on["engine"] == "qwen"
    assert calls_on == 1
    assert REPLACEMENT_CHAR not in md_on
    assert REPLACEMENT_CHAR not in res_on.markdown
    assert "-0.284" in md_on

    # Genuine mojibake-only corrupt-math page still uses native+math:
    _res_mj, sc_mj, md_mj, calls_mj = _run(mojibake_pdf, "mojibake_on", block_enabled=True)
    assert sc_mj["engine"] == "native+math"
    assert calls_mj == 0
    assert "corrupt_math_hybrid_shipped" in {e["kind"] for e in sc_mj["audit_events"]}
    assert REPLACEMENT_CHAR not in md_mj


def test_stale_resumed_corrupt_math_hybrid_with_control_bytes_blocked_at_selection_and_appends(
    tmp_path: Path,
) -> None:
    pdf = _make_pdf(tmp_path / "stale.pdf", [_PROSE_PARAGRAPH])
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = "Body prose with \x020.47 damaged sign."
    p.needs_ocr_enhancement = True
    p.control_byte_digit_hits = 1
    hybrid = PageOutput(
        page_num=1,
        text=p.native_text + "\n![Corrupt equation crop](equations/r1.png)",
        status=PageStatus.WARNING,
        engine="native+math",
        audit_passed=False,
        failure_mode=FailureMode.AUDIT_FAILED,
    )
    p.attempts.append(hybrid)
    p.corrupt_math_hybrid = hybrid

    out, tag = _select_page_output_tagged(state, 1)
    assert tag is SelectionProvenance.NATIVE_FALLBACK
    assert "Corrupt equation crop" not in out.text


def test_compound_soft_refusal_keeps_clean_model_reading_warning_over_control_byte_native_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through process(): a complete, math-clean VLM reading refused over compound soft
    complaints ships WARNING (0 U+FFFD, #1129 banner, page_judge=FAIL) instead of falling
    back onto a U+FFFD native layer, even with a trailing SSRN footer and quoted C0/U+FFFD
    in the judge reason."""
    pdf = _make_pdf(
        tmp_path / "soft_refusal.pdf",
        [
            _PROSE_PARAGRAPH[:95],
            _PROSE_PARAGRAPH[95:],
            "The estimated coefficient is \x020.47 with volatility \x031.12 in the baseline.",
            _TAIL_SENTENCE,
            "Electronic copy available at: https://ssrn.com/abstract=1727068",
        ],
    )
    clean_reading = (
        f"{_PROSE_PARAGRAPH}\n\n"
        "The estimated coefficient is -0.47 with volatility -1.12 in the baseline.\n\n"
        f"{_TAIL_SENTENCE}"
    )
    eng = _StubQwenEngine(clean_reading)
    monkeypatch.setattr(orch, "get_engine", lambda _et: eng)

    compound_verdict = JudgeVerdict(
        faithful=False,
        issues=[
            "The page is truncated at the bottom; the last sentence is cut off mid-word ('co-').",
            f"Equation label formatting nitpick near raw glyph \x02 and {REPLACEMENT_CHAR}.",
        ],
        confidence=0.8,
        raw='{"faithful": false, "issues": ["cut off", "nitpick"]}',
    )

    pipe = UnifiedPipeline(_base_config())
    orig_build = pipe._build_page_judge

    def _build_vlm_judge(state: DocumentState):
        return VLMPageJudge(
            _FixedVLMBackend(compound_verdict),
            render_image=lambda _n: tmp_path / "dummy.png",
            native_text_for_page=lambda n: state.pages[n].native_text or "",
            native_tail_text_for_page=lambda n: UnifiedPipeline._native_tail_text(state, n),
        )

    assert orig_build is not None
    pipe._build_page_judge = _build_vlm_judge
    out_dir = tmp_path / "out_soft"
    result = pipe.process(pdf, output_dir=out_dir)

    page_md = next(out_dir.rglob("pages/00001.md")).read_text()
    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
    audit_log = json.loads(next(out_dir.rglob("audit_log.json")).read_text())
    metadata = json.loads((out_dir / "soft_refusal" / "metadata.json").read_text())

    # Zero U+FFFD anywhere in shipped Markdown (including neutralized #1129 banner!):
    assert REPLACEMENT_CHAR not in page_md
    assert REPLACEMENT_CHAR not in result.markdown
    assert "-0.47" in page_md and "-1.12" in page_md
    assert page_md.splitlines()[0].startswith(
        "> [page unaccepted: socr kept this model reading but the page judge did not accept it"
    )
    assert "U+0002" in page_md.splitlines()[0] and "U+FFFD" in page_md.splitlines()[0]

    # Every layer surfaces WARNING / AUDIT_FAILED (never silent SUCCESS):
    assert result.status is DocumentStatus.AUDIT_FAILED
    assert sidecar["status"] == PageStatus.WARNING.value
    assert sidecar["audit_passed"] is False
    assert sidecar["failure_mode"] == FailureMode.AUDIT_FAILED.value
    assert sidecar["disposition"] == {
        "ending": "model_output",
        "primary_reason": "unaccepted_output_kept",
    }
    clauses = {c["check"]: c["result"] for c in sidecar["verdict"]["clauses"]}
    assert clauses.get("page_judge") == "FAIL"
    assert "control_bytes" not in clauses
    assert "native_glyphs" not in clauses

    events = audit_log["events"] if isinstance(audit_log, dict) else audit_log
    kinds = {e["kind"] for e in events}
    assert "judge_rejected_model_kept" in kinds
    assert "native_fallback" not in kinds
    assert metadata["status"] != "success"
    assert "judge_rejected_model_kept" in (metadata.get("error") or "")


@pytest.mark.parametrize(
    "case",
    [
        "clean_native",
        "scan_failed_only",
        "tail_truncated",
        "middle_dropped",
        "dropped_repeated_vocab_paragraph",
        "missing_greek",
        "missing_overbar_via_vlm_judge",
        "formula_scan_failed",
        "table_grid_candidate",
        "flattened_table_page",
        "runaway_candidate",
        "candidate_has_ufffd",
    ],
)
def test_damaged_floor_rescue_abstains_on_unsafe_candidates_or_clean_native(
    tmp_path: Path, case: str
) -> None:
    pdf = _make_pdf(tmp_path / f"{case}.pdf", [_PROSE_PARAGRAPH, _TAIL_SENTENCE])
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    p = state.pages[1]
    p.is_born_digital = True
    base_native = (
        f"{_PROSE_PARAGRAPH}\n"
        "Additional intermediate paragraph discussing collateral constraints and leverage "
        "dynamics across heterogeneous banking sectors in equilibrium.\n"
        f"{_TAIL_SENTENCE}"
    )
    p.native_text = base_native + ("\nValue \x020.47" if case != "clean_native" else "")
    p.needs_ocr_enhancement = True
    if case == "clean_native":
        pass
    elif case == "scan_failed_only":
        p.native_text = base_native
        p.garbled_math_scan_failed = True
        p.minus_as_digit_scan_failed = True
    else:
        p.control_byte_digit_hits = 1

    candidate_text = (
        f"{_PROSE_PARAGRAPH}\n\n"
        "Additional intermediate paragraph discussing collateral constraints and leverage "
        "dynamics across heterogeneous banking sectors in equilibrium.\n\n"
        f"{_TAIL_SENTENCE}\nValue -0.47"
    )
    det_checked = False
    det_failed = False

    if case == "tail_truncated":
        candidate_text = _PROSE_PARAGRAPH
    elif case == "middle_dropped":
        # Reaches the tail words, but drops >20% of distinct alphabetic words on the page:
        candidate_text = (
            "Short opening sentence with enough words to clear twenty total words easily "
            "without matching the page vocabulary at all here today.\n"
            "subject to the collateral co-"
        )
    elif case == "dropped_repeated_vocab_paragraph":
        # Long page where a middle paragraph reuses vocabulary already present in
        # paragraph 1 (distinct-word recall stays 1.0 and tail words remain intact),
        # but total alphabetic length drops below 0.85x native:
        repeated_mid = f"{_PROSE_PARAGRAPH} {_PROSE_PARAGRAPH}"
        p.native_text = f"{_PROSE_PARAGRAPH}\n{repeated_mid}\n{_TAIL_SENTENCE}\nValue \x020.47"
        candidate_text = f"{_PROSE_PARAGRAPH}\n\n{_TAIL_SENTENCE}\nValue -0.47"
    elif case == "missing_greek":
        p.native_text += " with parameter ϕ in equilibrium."
    elif case == "missing_overbar_via_vlm_judge":
        judge = VLMPageJudge(
            _FixedVLMBackend(
                JudgeVerdict(
                    faithful=False,
                    issues=["minor formatting complaint"],
                    confidence=0.7,
                    raw='{"faithful": false, "issues": ["minor formatting complaint"]}',
                )
            ),
            render_image=lambda _n: tmp_path / "img.png",
            native_text_for_page=lambda _n: p.native_text,
            native_overbars_for_page=lambda _n: Counter({"x": 2}),
        )
        probe_out = PageOutput(
            page_num=1, text=candidate_text, status=PageStatus.SUCCESS, engine="qwen"
        )
        dec = judge.assess(probe_out, PROFILE_QWEN_LOCAL)
        assert not dec.accept
        assert probe_out.deterministic_math_checked is True
        assert probe_out.deterministic_math_failed is True
        det_checked = probe_out.deterministic_math_checked
        det_failed = probe_out.deterministic_math_failed
    elif case == "formula_scan_failed":
        p.formula_scan_failed = True
    elif case == "table_grid_candidate":
        candidate_text += "\n\n| Col A | Col B |\n| --- | --- |\n| 1.0 | 2.0 |"
    elif case == "flattened_table_page":
        p.table_not_reconstructed = True
    elif case == "runaway_candidate":
        candidate_text += "\n" + ("repeated_clause = x_t + y_t; " * 40)
    elif case == "candidate_has_ufffd":
        candidate_text += f" {REPLACEMENT_CHAR}0.47"

    attempt = PageOutput(
        page_num=1,
        text=candidate_text,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        judge_accepted=False,
        judge_outcome=JUDGE_OUTCOME_COMPLETED,
        judge_reason="minor formatting complaint",
        deterministic_math_checked=det_checked,
        deterministic_math_failed=det_failed,
    )
    p.attempts.append(attempt)

    _out, tag = _select_page_output_tagged(state, 1)
    assert tag is not SelectionProvenance.JUDGE_REJECTED_MODEL_KEPT


@pytest.mark.parametrize("mode", ["glyph_short", "judge_rejected"])
def test_kept_model_reading_with_sibling_timeout_attempt_never_double_counts_or_persists_rejudge(
    tmp_path: Path, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    """#1647 Part 1 + sidecar parity: when a kept model reading ships on a page that also
    recorded a timed-out attempt on another rung, neither ``native_untrusted_judge_timeout``
    nor ``judge_timeout_candidate`` may be emitted."""
    pdf = _make_pdf(tmp_path / f"timeout_{mode}.pdf", [_PROSE_PARAGRAPH, _TAIL_SENTENCE])
    state = DocumentState(handle=DocumentHandle.from_path(pdf))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = f"{_PROSE_PARAGRAPH}\n{_TAIL_SENTENCE}\n\x020.47"
    p.needs_ocr_enhancement = True
    p.garbled_math_signals = {"unlisted_math_font_chars": 5}
    p.control_byte_digit_hits = 1

    from socr.core.manifest import native_untrusted_judge_timeout

    timed_out = PageOutput(
        page_num=1,
        text=f"{_PROSE_PARAGRAPH}\n{_TAIL_SENTENCE}\nCoefficient: -0.47 (marker rung)",
        status=PageStatus.SUCCESS,
        engine="marker",
        audit_passed=False,
        judge_outcome=JUDGE_OUTCOME_TIMEOUT,
        judge_reason="judge raised: timed out",
    )
    kept_attempt = PageOutput(
        page_num=1,
        text=f"{_PROSE_PARAGRAPH}\n{_TAIL_SENTENCE}\n-0.47",
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        judge_accepted=False,
        judge_outcome=JUDGE_OUTCOME_COMPLETED,
        judge_reason=(
            "native math glyph mismatch: missing native Greek symbols: phi"
            if mode == "glyph_short"
            else "minor line-wrap complaint"
        ),
        native_glyph_missing=("phi" if mode == "glyph_short" else ""),
    )
    p.attempts.extend([timed_out, kept_attempt])
    p.best_output = timed_out
    assert native_untrusted_judge_timeout(p) is True, "setup canary: distinct timed-out bytes"

    pipe = UnifiedPipeline(_base_config())
    pipe._scan_root = tmp_path
    out_dir = tmp_path / f"out_timeout_{mode}"
    caplog.clear()
    res = pipe._phase_assemble(state, out_dir)
    assert "sidecar flush failed" not in caplog.text

    expected_kind = (
        "glyph_short_model_kept" if mode == "glyph_short" else "judge_rejected_model_kept"
    )
    kinds = {e.kind for e in state.events}
    assert expected_kind in kinds
    assert "native_untrusted_judge_timeout" not in kinds
    assert "native_fallback" not in kinds
    assert res.status is DocumentStatus.AUDIT_FAILED

    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
    assert sidecar["terminal"] is True
    assert "judge_timeout_candidate" not in sidecar


def test_vlm_judge_empty_issues_raw_json_refusal_raises_unparseable_error(tmp_path: Path) -> None:
    records: list[dict] = []
    judge = VLMPageJudge(
        _FixedVLMBackend(
            JudgeVerdict(
                faithful=False,
                issues=[],
                confidence=0.5,
                raw='{"faithful": false, "issues": []}',
            )
        ),
        render_image=lambda _n: tmp_path / "img.png",
        record_call=records.append,
    )
    out = PageOutput(page_num=1, text=_PROSE_PARAGRAPH, status=PageStatus.SUCCESS, engine="qwen")
    with pytest.raises(JudgeReplyUnparseableError, match="empty issues"):
        judge.assess(out, PROFILE_QWEN_LOCAL)
    assert len(records) == 1
    assert records[0]["outcome"] == JUDGE_CALL_ERROR


def test_mixed_mojibake_and_control_byte_page_tries_whole_page_then_keeps_crop_floor_on_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through process(): a mixed page (real ``ðÞþ¼`` equation mojibake + a C0 control byte)
    routes to whole-page OCR first so an accepted VLM reading ships clean (0 U+FFFD), and
    when the VLM reading is refused and fails damaged-floor gates, retains the crop-backed
    ``native+math`` floor rather than dropping the equation crop."""
    import socr.math.recover as math_recover

    mixed_pdf = _make_pdf(
        tmp_path / "mixed.pdf",
        [
            _PROSE_PARAGRAPH[:95],
            _PROSE_PARAGRAPH[95:],
            "PðA or BÞ ¼ PðAÞ þ PðBÞ",
            "Estimated slope \x020.47 in equilibrium.",
            _TAIL_SENTENCE,
        ],
    )
    monkeypatch.setattr(
        math_recover,
        "latex_for_image",
        lambda *a, **kw: r"P(A \text{ or } B) = P(A) + P(B)",
    )

    # 1. Whole-page VLM reading is truncated & refused -> must keep CORRUPT_MATH_HYBRID crop!
    truncated_qwen = _StubQwenEngine("Truncated opening sentence only.")
    monkeypatch.setattr(orch, "get_engine", lambda _et: truncated_qwen)
    refusal_verdict = JudgeVerdict(
        faithful=False,
        issues=["The page is truncated and omits the equation and final paragraph."],
        confidence=0.9,
        raw='{"faithful": false, "issues": ["truncated"]}',
    )
    pipe_refused = UnifiedPipeline(_base_config())
    pipe_refused._resolve_crop_vlm_model = lambda: None
    pipe_refused._build_page_judge = lambda state: VLMPageJudge(
        _FixedVLMBackend(refusal_verdict),
        render_image=lambda _n: tmp_path / "dummy.png",
        native_text_for_page=lambda n: state.pages[n].native_text or "",
        native_tail_text_for_page=lambda n: UnifiedPipeline._native_tail_text(state, n),
    )
    out_refused = tmp_path / "out_mixed_refused"
    res_refused = pipe_refused.process(mixed_pdf, output_dir=out_refused)
    sc_refused = json.loads(next(out_refused.rglob("pages/00001.json")).read_text())
    md_refused = next(out_refused.rglob("pages/00001.md")).read_text()

    assert truncated_qwen.calls == 1, "whole-page OCR tried first"
    assert sc_refused["engine"] == "native+math"
    assert sc_refused["disposition"] == {
        "ending": "model_output",
        "primary_reason": "corrupt_math_hybrid",
    }
    assert "![Corrupt equation crop](equations/corrupt_math_p00001_r001.png)" in md_refused
    assert (
        "![Corrupt equation crop](equations/corrupt_math_p00001_r001.png)" in res_refused.markdown
    )

    # 2. Whole-page VLM reading succeeds -> clean whole-page reading wins with 0 U+FFFD!
    clean_full = (
        f"{_PROSE_PARAGRAPH}\n\n"
        r"$$P(A \text{ or } B) = P(A) + P(B)$$"
        "\n\nEstimated slope -0.47 in equilibrium.\n\n"
        f"{_TAIL_SENTENCE}"
    )
    clean_qwen = _StubQwenEngine(clean_full)
    monkeypatch.setattr(orch, "get_engine", lambda _et: clean_qwen)
    pipe_ok = UnifiedPipeline(_base_config(judge_backend="heuristic"))
    pipe_ok._resolve_crop_vlm_model = lambda: None
    out_ok = tmp_path / "out_mixed_ok"
    res_ok = pipe_ok.process(mixed_pdf, output_dir=out_ok)
    sc_ok = json.loads(next(out_ok.rglob("pages/00001.json")).read_text())
    md_ok = next(out_ok.rglob("pages/00001.md")).read_text()

    assert clean_qwen.calls == 1
    assert sc_ok["engine"] == "qwen"
    assert REPLACEMENT_CHAR not in md_ok
    assert REPLACEMENT_CHAR not in res_ok.markdown


def test_formula_scan_failure_abstention_survives_to_dict_from_dict_resume(
    tmp_path: Path,
) -> None:
    """If a formula geometry scan fails during VLMPageJudge.assess, the abstention must be
    persisted on PageOutput (to_dict -> from_dict) so a fresh PageState on resume still
    abstains rather than shipping JUDGE_REJECTED_MODEL_KEPT."""
    native_text = f"{_PROSE_PARAGRAPH}\n{_TAIL_SENTENCE}\nValue \x020.47"
    reading_text = f"{_PROSE_PARAGRAPH}\n{_TAIL_SENTENCE}\nValue -0.47"

    def _raising_overbars(_page_num: int):
        raise RuntimeError("corrupt PDF drawing stream")

    judge = VLMPageJudge(
        _FixedVLMBackend(
            JudgeVerdict(
                faithful=False,
                issues=["minor line-wrap complaint"],
                confidence=0.7,
                raw='{"faithful": false, "issues": ["minor line-wrap complaint"]}',
            )
        ),
        render_image=lambda _n: tmp_path / "img.png",
        native_text_for_page=lambda _n: native_text,
        native_overbars_for_page=_raising_overbars,
    )
    out = PageOutput(
        page_num=1,
        text=reading_text,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=False,
        judge_accepted=False,
        judge_outcome=JUDGE_OUTCOME_COMPLETED,
        judge_reason="minor line-wrap complaint",
    )
    decision = judge.assess(out, PROFILE_QWEN_LOCAL)
    assert not decision.accept
    assert out.deterministic_math_checked is True
    assert out.deterministic_math_failed is True

    restored = PageOutput.from_dict(out.to_dict())
    assert restored.deterministic_math_checked is True
    assert restored.deterministic_math_failed is True

    pdf = _make_pdf(tmp_path / "resume_scan_fail.pdf", [_PROSE_PARAGRAPH, _TAIL_SENTENCE])
    fresh_state = DocumentState(handle=DocumentHandle.from_path(pdf))
    ps = fresh_state.pages[1]
    ps.is_born_digital = True
    ps.native_text = native_text
    ps.needs_ocr_enhancement = True
    ps.control_byte_digit_hits = 1
    assert ps.formula_scan_failed is False
    ps.attempts.append(restored)

    _selected, tag = _select_page_output_tagged(fresh_state, 1)
    assert tag is SelectionProvenance.NATIVE_FALLBACK
