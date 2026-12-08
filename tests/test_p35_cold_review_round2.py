"""Cold review round 2 on the P3+P5 branch (`fix/p3-p5-judged-bytes-ship`).

Round 1 made the crop reread's patched text go back through the judge. Round 2
found that the re-judge was not wired into the page's state, its events, or its
metering, and that the P3 invariant was still overclaimed:

1. **BLOCKING** — an ACCEPTING re-judge copied only the text. The page kept
   `audit_passed=False`, `native_table_structure_failed=True` and the
   fail-closed floor PNG that ladder exhaustion had stamped, so
   `_grid_authored_attempt` still refused it and the page shipped the
   structure-class floor instead of the bytes the judge had just accepted. An
   accepting re-judge must promote through the same state transitions
   `route_page`'s acceptance uses.
2. **BLOCKING** — "judged bytes are shipped bytes" is scoped by ruling: no
   post-verdict step may ADD or ALTER content. Two SUBTRACTIVE sanitizers are
   enumerated exceptions and stay; the equation sidecar is an ADDITIVE step and
   must be guarded.
3. **BLOCKING** — the composed judge closes over `state.events`, so a REFUSED
   re-judge left its `native_table_verifier_hard_fail` behind and
   `tables_trust.json` marked the shipped (accepted, clean) bytes untrusted.
4. **SHOULD-FIX** — the extra judge call was neither metered nor journalled.
5. **SHOULD-FIX** — `docs/ARCHITECTURE.md` described an ordering the code does
   not implement (docs only; no test).

Every case pins a DIFFERENCE between two runs of the real pipeline in one
process (CLAUDE.md / #257), never an absolute status tuple. Hermetic: provider
ladder, judge model resolver, backend probes, the OCR call and the crop reader
are all patched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

fitz = pytest.importorskip("fitz")

from ocr_output_contract import split_native_pages  # noqa: E402

from socr.core.config import EngineType, PipelineConfig  # noqa: E402
from socr.core.providers import PROFILE_GEMINI, PROFILE_QWEN_LOCAL  # noqa: E402
from socr.core.result import PageOutput, PageStatus  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402
from socr.tables import locate_tables as _real_locate_tables  # noqa: E402

_ROWS = [
    ("Total effect of decisions", ["42.8", "30.5", "2.6"]),
    ("September energy package", ["43.2", "26.8", "3.7"]),
    ("Energy price guarantee", ["24.8", "26.8", "3.7"]),
    ("Energy bill relief scheme", ["18.4", "9.1", "5.5"]),
]


def _md(rows: list[tuple[str, list[str]]]) -> str:
    out = ["| | c1 | c2 | c3 |", "| --- | --- | --- | --- |"]
    for label, values in rows:
        out.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(out)


_PERFECT = _md(_ROWS)

#: One digit the native value guard proves wrong -> CERTAIN_FAIL on every rung.
_CERTAIN_FAIL = _md(
    [
        ("Total effect of decisions", ["42.8", "30.5", "2.6"]),
        ("September energy package", ["43.2", "26.8", "3.7"]),
        ("Energy price guarantee", ["24.8", "26.8", "9.9"]),
        ("Energy bill relief scheme", ["18.4", "9.1", "5.5"]),
    ]
)


def _build_fixture_pdf(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    pg = doc.new_page()
    y = 200.0
    for label, values in _ROWS:
        pg.insert_text((60.0, y), label, fontsize=9)
        for x, v in zip((300.0, 360.0, 420.0), values):
            pg.insert_text((x, y), v, fontsize=9)
        y += 18.0
    pg.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    pg.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    pdf_path = tmp_path / "doc.pdf"
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _run_pipeline(
    tmp_path: Path,
    *,
    candidate_text: str = _PERFECT,
    force_score_signal: bool | None = None,
    escalate_ambiguous_tables: bool = False,
):
    """One real agentic run over a one-page table document."""
    pdf_path = _build_fixture_pdf(tmp_path)
    out_dir = tmp_path / "out"

    config = PipelineConfig(
        primary_engine=EngineType.QWEN,
        agentic=True,
        judge_backend="heuristic",
        judge_model=None,
        enabled_engines=[EngineType.QWEN, EngineType.GEMINI],
        quiet=True,
        save_figures=False,
        write_manifest=False,
        native_first=True,
        escalate_ambiguous_tables=escalate_ambiguous_tables,
        table_judge_ladder=False,  # docs/log/2026-09-03_p1-prep-latch-and-audit.md
    )
    pipeline = UnifiedPipeline(config)

    def _stub_run_engine_on_pages(
        state,
        page_nums,
        enhancement_pages,
        engine_type,
        label,
        profile=None,
        **_kwargs,
    ):
        return [
            PageOutput(
                page_num=page_nums[0],
                text=candidate_text,
                status=PageStatus.SUCCESS,
                engine="qwen",
                confidence=0.9,
            )
        ]

    original_scoring = UnifiedPipeline._surface_table_scoring

    def _spy_scoring(self, state, page_num, ps, bo):
        real = original_scoring(self, state, page_num, ps, bo)
        return real if force_score_signal is None else force_score_signal

    phase_states: list = []
    original_assemble = UnifiedPipeline._phase_assemble

    def _spy_assemble(self, state, output_dir):
        phase_states.append(state)
        return original_assemble(self, state, output_dir)

    with (
        patch.object(
            pipeline,
            "_available_engines_for_agentic",
            return_value=[PROFILE_QWEN_LOCAL, PROFILE_GEMINI],
        ),
        patch.object(pipeline, "_resolve_judge_model", return_value=""),
        patch.object(pipeline, "_is_agentic_trusted_native", return_value=False),
        # Exact-pass native grids ship before route_page.
        # #1267 round 5 (R2): the row-binding check judges every table row, the header included, and
        # this fixture's text layer does not print its column headings, so it would mark the page.
        # This test pins the judged bytes path, not row binding (tests/test_gh1267_*).
        patch.object(pipeline, "_run_row_binding_check", return_value=False),
        patch.object(pipeline, "_plan_native_table_first", return_value=None),
        patch.object(pipeline, "_probe_backend_idle", return_value=True),
        patch("socr.pipeline.orchestrator.probe_ollama_idle", return_value=True),
        patch("socr.pipeline.orchestrator.probe_openai_server_idle", return_value=True),
        patch.object(
            UnifiedPipeline,
            "_run_engine_on_pages",
            autospec=True,
            side_effect=lambda self, *a, **k: _stub_run_engine_on_pages(*a, **k),
        ),
        patch.object(UnifiedPipeline, "_surface_table_scoring", _spy_scoring),
        patch.object(UnifiedPipeline, "_phase_assemble", _spy_assemble),
        patch("socr.tables.locate_tables", MagicMock(side_effect=_real_locate_tables)),
    ):
        result = pipeline.process(pdf_path, out_dir)

    state = phase_states[0]
    # ``config`` and ``pdf_path`` are returned so a later round can resume the
    # page this run left on disk with the SAME run fingerprint. Additive.
    return {
        "result": result,
        "out_dir": out_dir,
        "state": state,
        "ps": state.pages[1],
        "config": config,
        "pdf_path": pdf_path,
    }


def _final_page_one(out_dir: Path) -> str:
    md = [p for p in out_dir.rglob("*.md") if "pages" not in p.parts and p.name != "README.md"]
    assert md, f"no final assembled markdown under {out_dir}"
    pages = split_native_pages(md[0].read_text(encoding="utf-8"))
    assert pages
    return pages[0]


def _page_shape(ps) -> tuple:
    """The SUCCESS-shaped page state a first-time acceptance leaves behind."""
    bo = ps.best_output
    return (
        bo.audit_passed,
        bo.status,
        bo.failure_mode,
        bool(getattr(ps, "native_table_structure_failed", False)),
        bool(getattr(ps, "d3_floor_png_ref", "")),
        bool(getattr(ps, "scanned_table_evidence_failed", False)),
    )


def _page_event_kinds(state) -> list[str]:
    return [e.kind for e in state.events if getattr(e, "page_num", None) == 1]


# ---------------------------------------------------------------------------
# Finding 2 — post-verdict helpers: subtractive exceptions, guarded additions
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)?")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text or ""))


class TestPostVerdictHelpersAreSubtractive:
    """Enumerated exceptions to "judged bytes are shipped bytes": a post-verdict
    step may REMOVE content, never add or alter it."""

    def test_image_ref_sanitizer_only_removes_tokens(self, tmp_path: Path) -> None:
        from socr.core.state import DocumentState

        pipeline = UnifiedPipeline(
            PipelineConfig(
                quiet=True,
                save_figures=False,
                table_judge_ladder=False,  # docs/log/2026-09-03_p1-prep-latch-and-audit.md
            )
        )
        state = MagicMock(spec=DocumentState)
        state.events = []
        state.pages = {}
        before = (
            "Revenue rose to 42.8 in 2024.\n\n"
            "![chart](https://i.imgur.com/fabricated9999.png)\n\n"
            "![missing](image-url)\n\n"
            "| a | b |\n| --- | --- |\n| 1.5 | 2.5 |\n"
        )
        out = PageOutput(page_num=1, text=before, status=PageStatus.SUCCESS, engine="qwen")
        pipeline._sanitize_agentic_page_image_refs(state, 1, out, tmp_path)
        assert _tokens(out.text) <= _tokens(before), (
            "the image-ref sanitizer must be subtractive: no token may appear in "
            "its output that was not in its input"
        )

    def test_repetition_guard_only_removes_tokens(self) -> None:
        from socr.core.state import DocumentState

        state = MagicMock(spec=DocumentState)
        state.events = []
        row = "| Energy price guarantee | 24.8 | 26.8 | 3.7 |"
        before = "| a | b |\n| --- | --- |\n" + "\n".join([row] * 40) + "\n| tail | 9.9 |"
        out = PageOutput(page_num=1, text=before, status=PageStatus.SUCCESS, engine="qwen")
        UnifiedPipeline._guard_agentic_page_table_repetition(state, 1, out, False)
        assert out.text != before, "the fixture must actually trigger the guard"
        assert _tokens(out.text) <= _tokens(before), (
            "the repetition guard must be subtractive: every kept line is "
            "byte-identical to one that was already there"
        )


# The equation-sidecar guard cases that stood here stubbed
# ``process_equation_region`` outright, which bypassed the very choke point that
# owns the delimiter rule. Round 3 replaced them with cases that patch only the
# crop reader, so PR #518's real ``contract_delimiter_violation`` and
# ``region_presence_verdict`` run: see
# ``tests/test_p35_cold_review_round3.py::TestEquationGuardsAreMainsGuards``.
# The coverage moved and got stronger; it was not dropped.
#
# (Findings 1, 3, and 4 tested the Stage-1 inline crop re-judge lane retired in
# GH-1468 / W5-01.)
