"""Overbars counted letter by letter, and the page judge that uses the count."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

import socr
from socr.core.config import PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import PageOutput, PageStatus
from socr.core.state import DocumentState
from socr.core.structure_selection import missing_glyph_phrase
from socr.judge.judge import JudgeVerdict
from socr.math.overbars import missing_overbars, native_overbars, reading_overbars
from socr.pipeline.judges import VLMPageJudge
from socr.pipeline.orchestrator import UnifiedPipeline

_X, _Y = 100, 200


def test_loaded_source_is_this_checkout() -> None:
    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


def _page():
    return fitz.open().new_page()


def _put(page, text, dx=0.0, dy=0.0, size=10):
    page.insert_text((_X + dx, _Y + dy), text, fontsize=size, fontname="helv")


def _rule(page, x0, x1, height):
    """A drawn line *height* points above the letters' baseline."""
    page.draw_line((_X + x0, _Y - height), (_X + x1, _Y - height), width=0.5)


def test_the_three_ways_a_bar_is_drawn_count_alike() -> None:
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 8.3)
    _put(page, "x", dx=40)
    _put(page, "_", dx=40, dy=-6.8)
    _put(page, "K", dx=80)
    _put(page, "¯", dx=81.5, dy=-2)
    _put(page, "R", dx=120)
    assert native_overbars(page) == Counter(R=1, x=1, K=1)


def _fraction(numerator, denominator, width, height=9.8, size=10):
    page = _page()
    _put(page, denominator, size=size)
    _rule(page, 0, width, height)
    if numerator:
        _put(page, numerator, dy=-height - 2.5, size=size)
    return page


def test_a_fraction_rule_is_not_a_bar() -> None:
    assert not native_overbars(_fraction("Y", "Y", 7))  # tall enough to be told by height
    assert not native_overbars(_fraction("1", "D", 7, height=8.5))  # told by the numerator
    assert native_overbars(_fraction("", "D", 7, height=8.5)) == Counter(D=1)


def test_underscores_set_end_to_end_are_one_rule() -> None:
    """Gertler and Kiyotaki (2015) rule their fractions this way."""
    page = _page()
    _put(page, "R")
    _put(page, "____", dx=-8, dy=-8.3)
    assert not native_overbars(page)


def test_two_underscore_bars_at_nearly_one_height_are_two_bars() -> None:
    """The right-hand one sits a fraction of a point higher, across a rounding boundary."""
    page = _page()
    _put(page, "R")
    _put(page, "_", dx=1, dy=-7.9)
    _put(page, "x", dx=200)
    _put(page, "_", dx=200, dy=-8.2)
    assert native_overbars(page) == Counter(R=1, x=1)


def test_underscore_bars_on_two_text_lines_stay_apart() -> None:
    page = _page()
    for dx, line in ((0, 0), (60, 30)):
        _put(page, "R", dx=dx, dy=line)
        _put(page, "_", dx=dx + 1, dy=line - 8)
    assert native_overbars(page) == Counter(R=2)


def test_a_rule_joins_across_another_underscore_and_a_small_step() -> None:
    page = _page()
    _put(page, "R")
    for dx, dy in ((-8, -7.9), (-2.5, -8.2), (3, -7.9), (8.5, -8.2)):
        _put(page, "_", dx=dx, dy=dy)
    _put(page, "x", dx=200)
    _put(page, "_", dx=200, dy=-8.1)
    assert native_overbars(page) == Counter(x=1)


def test_the_text_line_above_is_not_a_numerator() -> None:
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 8.3)
    _put(page, "running text of the line above", dx=-40, dy=-12)
    assert native_overbars(page) == Counter(R=1)


def test_a_barred_denominator_keeps_its_bar_under_the_fraction_rule() -> None:
    """Equation (40) of Gertler and Kiyotaki (2015): the bar the shipped reading lost."""
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 8.3)
    _rule(page, -1, 8, 10.0)
    _put(page, "R", dy=-12.5)
    assert native_overbars(page) == Counter(R=1)


def test_a_superscript_in_a_denominator_is_not_barred() -> None:
    page = _page()
    _put(page, "Q")
    _put(page, "r", dx=8, dy=-3.6, size=6)
    _rule(page, 0, 10.5, 9.8)
    assert not native_overbars(page)


def test_a_line_through_the_letter_is_not_a_bar() -> None:
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 3)
    assert not native_overbars(page)


def test_a_fraction_in_an_exponent_keeps_its_numerator_beside_a_large_bracket() -> None:
    page = _page()
    _put(page, "D", size=6)
    _rule(page, 0, 4.4, 5.2)
    _put(page, "1", dx=0.5, dy=-7, size=6)
    assert not native_overbars(page)
    _put(page, ")", dx=-3.5, dy=-7)
    assert not native_overbars(page)


def test_a_line_running_past_the_letter_is_not_a_bar() -> None:
    page = _page()
    _put(page, "R")
    _rule(page, -30, 40, 8.3)
    assert not native_overbars(page)


def test_a_zero_width_or_zero_size_character_is_dropped() -> None:
    from socr.math.overbars import _glyphs_and_lines

    char = {"c": "\u200b", "bbox": (1, 0, 1, 9), "origin": (1, 8)}
    span = {"size": 10, "chars": [char, {**char, "c": "R", "bbox": (1, 0, 7, 9)}]}
    line = {"dir": (1.0, 0.0), "spans": [{**span, "size": 0}, span]}
    page = SimpleNamespace(
        get_text=lambda *_a, **_k: {"blocks": [{"lines": [line]}]},
        get_drawings=lambda: [],
    )
    assert [g.char for g in _glyphs_and_lines(page)[0]] == ["R"]


def test_a_chart_label_is_left_out_and_a_barred_letter_in_a_note_is_not(monkeypatch) -> None:
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 8.3)
    box = fitz.Rect(0, 0, 400, 400)
    label = ([box], [])
    monkeypatch.setattr("socr.math.figure_greek.chart_label_areas", lambda _p: label)
    assert not native_overbars(page)
    label[1].append(fitz.Rect(50, 180, 400, 205))
    assert native_overbars(page) == Counter(R=1)


def test_a_scan_failure_checks_nothing() -> None:
    assert native_overbars(object()) == Counter()


@pytest.mark.parametrize(
    ("reading", "found"),
    [
        (r"\bar{\phi}_t + \bar\varphi", ["phi", "phi"]),
        (r"\overline{R}_{t+1} \widebar{R}", ["R", "R"]),
        (r"\overline{\text{stance}} \overline{\text { stance }}", ["s t a n c e"] * 2),
        (r"\hat{\bar{w}} + \bar{\hat{w}}", ["w", "w"]),
        (r"\bar{\mathcal{M}} \bar{\boldsymbol{\pi}}", ["M", "pi"]),
        (r"\bar{\imath} \bar xy", ["i", "x"]),
        ("R\u0304 and \u0233", ["R", "y"]),
        (r"\bar{\foo}", [""]),
        (r"\barrier R \underline{R} \tilde{R}", []),
    ],
)
def test_bars_in_a_reading(reading, found) -> None:
    assert reading_overbars(reading) == [frozenset(letters.split()) for letters in found]


def test_what_counts_as_short() -> None:
    native = Counter(phi=3, x=1)
    assert missing_overbars(native, r"\bar{\phi} \bar{\phi} \phi \bar{x}") == {"phi": 1}
    assert missing_overbars(native, r"\bar{\phi} \bar{\phi} \bar{\phi} \bar{x} \bar{x}") == {}
    # A bar over something unnamed may be the missing one.
    assert missing_overbars(native, r"\bar{\phi} \bar{\phi} \bar{\foo} \bar{x}") == {}
    assert missing_overbars(Counter(), r"R") == {}


def test_one_bar_over_a_word_answers_for_one_letter_of_it() -> None:
    """Grimm et al. (2026) centre a short bar on ``ts``; the text layer puts it on the s."""
    assert missing_overbars(Counter(s=1), r"\bar{ts}_t") == {}
    assert missing_overbars(Counter(s=2), r"\bar{ts}_t") == {"s": 1}
    # The letter written alone is matched first, so the word is left for the other one.
    assert missing_overbars(Counter(s=1, t=1), r"\bar{ts} \bar{s}") == {}


class _Judge:
    model = "stub"

    def judge(self, _image, _text):
        return JudgeVerdict(faithful=True, issues=[], confidence=1.0)


def _assess(text, *, native="plain", bars=None):
    out = PageOutput(page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen")
    decision = VLMPageJudge(
        _Judge(),
        lambda _n: Path("p.png"),
        native_text_for_page=lambda _n: native,
        native_overbars_for_page=None if bars is None else lambda _n: Counter(bars),
    ).assess(out, PROFILE_QWEN_LOCAL)
    return decision.accept, out.native_glyph_missing, decision.reason


def test_the_judge_refuses_a_reading_short_of_a_bar_and_says_which() -> None:
    accept, missing, reason = _assess(r"\bar{x} \phi", bars={"phi": 1, "x": 1})
    assert (accept, missing) == (False, "overbar over phi x1")
    assert "overbar over phi x1" in reason
    assert _assess(r"\bar{x} \bar{\phi}", bars={"phi": 1, "x": 1})[0] is True
    assert _assess(r"\phi")[0] is True


def test_the_judge_leaves_a_reading_with_a_table_alone() -> None:
    table = "R\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert _assess(table, bars={"R": 1})[0] is True


def test_a_missing_letter_and_a_missing_bar_are_both_named() -> None:
    accept, missing, _reason = _assess("R", native="ϕ", bars={"R": 1})
    assert (accept, missing) == (False, "phi and overbar over R x1")
    # Two missing letters already cost the reading its place; the bar does not restore it.
    assert _assess("R", native="ϕ ς", bars={"R": 1})[1] == ""


def test_the_finding_reads_as_words() -> None:
    assert missing_glyph_phrase("phi") == "the Greek letter phi"
    assert missing_glyph_phrase("overbar over phi x1") == "overbar over phi x1"


@pytest.mark.parametrize(
    ("change", "checked"),
    [
        ({}, True),
        ({"garbled_math_signals": {}}, False),
        ({"prior_ocr_layer": True}, False),
        ({"native_table_structure_defective": True}, False),
    ],
)
def test_bars_are_checked_only_where_a_short_reading_can_still_ship(
    tmp_path, change, checked
) -> None:
    """Elsewhere a refusal would trade the reading for the native layer or for no text."""
    page = _page()
    _put(page, "R")
    _rule(page, 0, 7, 8.3)
    path = tmp_path / "paper.pdf"
    page.parent.save(path)
    state = DocumentState(handle=DocumentHandle.from_path(path))
    p = state.pages[1]
    p.is_born_digital, p.native_text = True, "R"
    p.garbled_math_signals = {"unlisted_math_font_chars": 9}
    for name, value in change.items():
        setattr(p, name, value)
    assert UnifiedPipeline._native_overbars(state, 1) == (Counter(R=1) if checked else Counter())


def test_the_pipeline_gives_its_page_judge_the_bars(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "stub")
    monkeypatch.setattr(
        UnifiedPipeline, "_native_overbars", staticmethod(lambda _state, n: Counter(R=n))
    )
    path = tmp_path / "paper.pdf"
    _page().parent.save(path)
    state = DocumentState(handle=DocumentHandle.from_path(path))
    judge = UnifiedPipeline(PipelineConfig(judge_backend="vlm", quiet=True))._build_page_judge(
        state
    )
    while not isinstance(judge, VLMPageJudge):
        judge = judge._inner
    assert judge._native_overbars_for_page(3) == Counter(R=3)
