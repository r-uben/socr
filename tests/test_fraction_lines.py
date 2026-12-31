"""Symbols on the wrong side of a fraction line, and the page judge that refuses them."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

import socr
from socr.core.born_digital import DocumentAssessment, PageAssessment
from socr.core.config import EngineType, PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import PROFILE_MARKER, PROFILE_QWEN_LOCAL
from socr.core.result import PageOutput, PageStatus
from socr.core.state import DocumentState
from socr.core.structure_selection import missing_glyph_phrase
from socr.judge.judge import JudgeVerdict
from socr.math.fraction_lines import misplaced_in_fractions, native_fractions
from socr.pipeline.judges import VLMPageJudge
from socr.pipeline.orchestrator import UnifiedPipeline

_X, _Y = 100, 200  # the left end of the line under test


def test_loaded_source_is_this_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


def _page():
    return fitz.open().new_page()


def _put(page, text, dx, dy, size=10):
    page.insert_text((_X + dx, _Y + dy), text, fontsize=size, fontname="helv")


def _rule(page, x0=0, x1=30, dy=0):
    page.draw_line((_X + x0, _Y + dy), (_X + x1, _Y + dy), width=0.5)


def _symbols(text):
    return Counter(text.split())


def _fraction(top, bottom):
    return _symbols(top), _symbols(bottom)


def test_letters_and_digits_above_and_below_the_line() -> None:
    page = _page()
    _put(page, "1-a", 5, -4.5)
    _rule(page)
    _put(page, "M", 5, 9.6)
    _put(page, "t", 14, 11, size=7)
    assert native_fractions(page) == [_fraction("1 a", "M t")]


def _wage_page(page):
    """Boissay et al. (2026), equation (18): 1-a over M_t W_t/P_t."""
    _put(page, "1-a", 5, -4.5)
    _rule(page)
    _put(page, "M", 0, 10.6)
    _put(page, "t", 9, 12.1, size=7)
    _rule(page, 16, 26, 8)
    _put(page, "W", 16, 6.3, size=7)
    _put(page, "P", 17, 14.2, size=7)


def test_a_fraction_inside_a_denominator_belongs_to_the_outer_one() -> None:
    page = _page()
    _wage_page(page)
    found = native_fractions(page)
    assert _fraction("1 a", "M t W P") in found and _fraction("W", "P") in found
    assert len(found) == 2


def test_the_text_lines_around_a_fraction_are_not_part_of_it() -> None:
    page = _page()
    _put(page, "a", 10, -4.5)
    _rule(page)
    _put(page, "b", 10, 9.6)
    _put(page, "x", 10, -20)  # apart from the fraction
    _put(page, "y", 10, 25)
    _put(page, "a line of running text", -30, -13.5)  # near, but wider than the line
    assert native_fractions(page) == [_fraction("a", "b")]


def test_the_subscript_under_an_exponent_is_not_in_its_denominator() -> None:
    """``A_t^{1/a}``: the t hangs right below the small fraction."""
    page = _page()
    _put(page, "1", 1, -1.2, size=5)
    _rule(page, 0, 5)
    _put(page, "a", 1, 4.6, size=5)
    _put(page, "t", 1, 10.4, size=7)
    assert native_fractions(page) == [_fraction("1", "a")]


def test_a_superscript_next_to_the_line_does_not_hide_the_letter_it_sits_on() -> None:
    page = _page()
    _put(page, "p", 9, -4.9, size=7)
    _put(page, "X", 2, -4.5)
    _put(page, "t", 9, -3, size=7)
    _rule(page, 0, 15)
    _put(page, "N", 2, 9.9)
    _put(page, "p", 9, 4.8, size=7)
    assert native_fractions(page) == [_fraction("X p t", "N p")]


def test_a_line_with_text_on_one_side_only_is_not_a_fraction() -> None:
    page = _page()
    _put(page, "a", 10, -4.5)
    _rule(page)
    _put(page, "b", 110, -4.5)
    _rule(page, 100, 130)
    _put(page, "c", 110, 9.6)
    assert native_fractions(page) == [_fraction("b", "c")]  # and the other is still read


def test_a_denominator_that_is_itself_a_fraction_is_read_to_its_end() -> None:
    page = _page()
    _put(page, "a", 10, -4.5)
    _rule(page)
    _put(page, "W", 10, 9.6)
    _rule(page, 8, 22, 14.1)
    _put(page, "P", 10, 23.7)
    assert _fraction("a", "W P") in native_fractions(page)


def test_a_macron_between_two_rows_is_not_a_fraction_line() -> None:
    page = _page()
    _put(page, "i", 0.5, -4.5)
    _put(page, "¯", 0, 6.2)
    _put(page, "l", 0.5, 9.6)
    assert native_fractions(page) == []


def test_a_scan_failure_checks_nothing() -> None:
    assert native_fractions(object()) == []


_WAGE = _fraction("1 alpha", "M t W t P t")
_WAGE_FOUND = "fraction (1 alpha)/(M P W t t t) with P W t t outside its denominator"


@pytest.mark.parametrize(
    ("native", "reading", "found"),
    [
        # The two errors of the benchmark, as the model wrote them.
        (
            _WAGE,
            r"\left(\frac{1-\alpha}{\mathscr{M}_{t}} \frac{W_{t}}{P_{t}}\right)^{2}",
            [_WAGE_FOUND],
        ),
        (
            _fraction("M", "M t"),
            r"1 - \frac{\mathscr{M}_t}{\mathscr{M}}",
            ["fraction (M)/(M t) upside down"],
        ),
        # Printed as written.
        (_WAGE, r"\frac{1-\alpha}{\mathcal{M}_t \frac{W_t}{P_t}}", []),
        (_fraction("M", "M t"), r"\dfrac{M}{M_t}", []),
        # The rest of a sum counts like the rest of a product.
        (
            _fraction("1", "lambda f 1"),
            r"\pi^{\frac{1}{\lambda_f}-1}",
            ["fraction (1)/(1 f lambda) with 1 outside its denominator"],
        ),
        # The same value written another way.
        (_fraction("a", "b c"), r"\frac{a}{b}/c", []),
        (_fraction("a", "b c"), r"\frac{a}{b} \frac{1}{c}", []),
        (_fraction("a c", "b"), r"\frac{a}{b} c", []),
        (_fraction("a", "b"), "a/b", []),
        # What follows is another factor, relation, row or sentence.
        (_fraction("a", "b c"), r"\frac{a}{b} d", []),
        (_fraction("a", "b c"), r"\frac{a}{b} \frac{c}{d}", []),
        (_fraction("a", "b c"), r"\frac{a}{b} = c", []),
        (_fraction("a", "b c"), r"\frac{a}{b} \\ c", []),
        (_fraction("a", "b c"), r"\frac{a}{b}$ c", []),
        (_fraction("a", "b c"), r"{\frac{a}{b}} c", []),
        # Names, short forms and nesting are read.
        (
            _fraction("m a x l", "2 i"),
            r"\frac{2 \imath}{\max \ell}",
            ["fraction (a l m x)/(2 i) upside down"],
        ),
        (_fraction("1", "2"), r"\frac 2 1", ["fraction (1)/(2) upside down"]),
        (_fraction("a", "b"), r"\frac{\frac{b}{a}}{c}", ["fraction (a)/(b) upside down"]),
        (_fraction("a", "b"), r"\frac{\{b}{a}", ["fraction (a)/(b) upside down"]),
        (_fraction("a", "b"), r"\frac{b}{a", ["fraction (a)/(b) upside down"]),
        (_fraction("a", "b"), r"\frac", []),
        (_fraction("a", "b"), r"\fracba", []),
        (_fraction("a", "b c"), r"\frac{d}{b} c", []),
    ],
)
def test_what_counts_as_misplaced(native, reading, found) -> None:
    assert misplaced_in_fractions([native], reading) == found


def test_each_fraction_answers_for_one_printed_fraction() -> None:
    both = [_fraction("a", "b"), _fraction("b", "a")]
    assert misplaced_in_fractions(both, r"\frac{b}{a} + \frac{a}{b}") == []
    assert misplaced_in_fractions(both[:1] * 2, r"\frac{b}{a} + \frac{a}{b}") == [
        "fraction (a)/(b) upside down"
    ]
    assert misplaced_in_fractions(both[:1] * 2, r"\frac{b}{a}") == ["fraction (a)/(b) upside down"]
    assert misplaced_in_fractions([], r"\frac{b}{a}") == []


class _FaithfulJudge:
    """The vision model finds nothing wrong, so only the checks around it refuse."""

    model = host = "stub"

    def __init__(self, *_a, **_kw) -> None: ...

    def judge(self, _image, _text):
        return JudgeVerdict(faithful=True, issues=[], confidence=1.0)


def _assess(text, *, native="plain", bars=()):
    out = PageOutput(page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen")
    decision = VLMPageJudge(
        _FaithfulJudge(),
        lambda _n: Path("p.png"),
        native_text_for_page=lambda _n: native,
        native_overbars_for_page=lambda _n: Counter(bars),
        native_fractions_for_page=lambda _n: [_fraction("M", "M t")],
    ).assess(out, PROFILE_QWEN_LOCAL)
    return decision.accept, out.native_glyph_missing, decision.reason


_FLIPPED = "fraction (M)/(M t) upside down"


def test_the_judge_refuses_a_fraction_upside_down_and_says_so() -> None:
    accept, wrong, reason = _assess(r"\frac{M_t}{M}")
    assert (accept, wrong) == (False, _FLIPPED) and _FLIPPED in reason
    assert _assess(r"\frac{M}{M_t}")[:2] == (True, "")
    assert missing_glyph_phrase(_FLIPPED) == _FLIPPED


def test_every_error_of_a_page_is_named() -> None:
    assert _assess(r"\frac{M_t}{M}", bars=["R"])[1] == f"overbar over R x1; {_FLIPPED}"
    assert _assess(r"\frac{M_t}{M}", native="ϕ")[1] == f"phi and {_FLIPPED}"


def test_the_judge_leaves_a_reading_with_a_table_alone() -> None:
    table = "\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert _assess(r"\frac{M_t}{M}" + table)[0] is True


@pytest.mark.parametrize("garbled", [True, False])
def test_fractions_are_checked_only_where_the_reading_can_still_ship(tmp_path, garbled) -> None:
    page = _page()
    _wage_page(page)
    path = tmp_path / "paper.pdf"
    page.parent.save(path)
    state = DocumentState(handle=DocumentHandle.from_path(path))
    p = state.pages[1]
    p.is_born_digital, p.native_text = True, "M"
    p.garbled_math_signals = {"unlisted_math_font_chars": 9} if garbled else {}
    assert bool(UnifiedPipeline._native_fractions(state, 1)) is garbled


_NATIVE = "garbled native layer of a page about the marginal product of capital"
_RIGHT = r"Model reading of the marginal product: $\frac{1-a}{M_t \frac{W}{P}}$ falls."
_WRONG = r"Model reading of the marginal product: $\frac{1-a}{M_t} \frac{W}{P}$ falls."


def _run(tmp_path, monkeypatch, tag, *readings):
    """The whole page loop with the real judge chain; engines and vision model are stubs."""
    pdf = tmp_path / f"{tag}.pdf"
    page = _page()
    page.insert_text((72, 100), "The marginal product of capital falls with the real wage.")
    _wage_page(page)
    page.parent.save(pdf)
    engines = [EngineType.QWEN, EngineType.MARKER]
    by_engine = dict(zip(engines, readings, strict=True))

    def engine(_self, _state, pages, _fallback, engine_type, *_a, **_kw):
        return [
            PageOutput(
                page_num=n, text=by_engine[engine_type], status=PageStatus.SUCCESS,
                engine=engine_type.value, audit_passed=True,
            )
            for n in pages
        ]  # fmt: skip

    ladder = [PROFILE_QWEN_LOCAL, PROFILE_MARKER]
    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: ladder)
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "stub")
    monkeypatch.setattr(UnifiedPipeline, "_run_engine_on_pages", engine)
    monkeypatch.setattr("socr.judge.ollama_judge.OllamaVisionJudge", _FaithfulJudge)
    pipeline = UnifiedPipeline(
        PipelineConfig(
            agentic=True, judge_backend="vlm", primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN, enabled_engines=engines,
            save_figures=False, dual_pass_tables=False, detect_equations=False,
            table_judge_ladder=False, quiet=True,
        )
    )  # fmt: skip
    pipeline.bd_detector = MagicMock()
    pipeline.bd_detector.detect.return_value = DocumentAssessment(
        path=pdf,
        pages=[
            PageAssessment(
                page_num=1, is_born_digital=True, native_text=_NATIVE, confidence=0.9,
                needs_ocr_enhancement=True, garbled_math_signals={"unlisted_math_font_chars": 9},
            )
        ],
    )  # fmt: skip
    pipeline.process(pdf, tmp_path / f"out_{tag}")
    pages = next((tmp_path / f"out_{tag}").glob("*/pages"))
    events = json.loads((pages.parent / "audit_log.json").read_text())["events"]
    return next(pages.glob("*.md")).read_text(), [e["kind"] for e in events]


def test_the_next_reader_replaces_a_reading_with_a_misplaced_wage(tmp_path, monkeypatch) -> None:
    body, _ = _run(tmp_path, monkeypatch, "second", _WRONG, _RIGHT)
    assert _RIGHT in body and _WRONG not in body


def test_when_every_reader_errs_the_reading_ships_with_the_error_named(
    tmp_path, monkeypatch
) -> None:
    body, kinds = _run(tmp_path, monkeypatch, "wrong", _WRONG, _WRONG)
    clean, clean_kinds = _run(tmp_path, monkeypatch, "right", _RIGHT, _RIGHT)
    assert _WRONG in body and _NATIVE not in body
    assert "with P W outside its denominator" in body
    assert "outside its denominator" not in clean
    assert "glyph_short_model_kept" in kinds and "glyph_short_model_kept" not in clean_kinds
