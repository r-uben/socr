"""Regression tests for the runaway VLM output guard.

Covers the three real hallucination patterns from the 14-paper v2 audit:
1. BCMS p. 10: 902 consecutive integers (99..1000) inside ``Text in figure``.
2. Aoki p. 22: an equation clause repeated 411 times on a single line.
3. Greenwood p. 17: 78 comma-separated consecutive invented years (2022..2099).
"""

from __future__ import annotations

from socr.audit.heuristics import HeuristicsChecker
from socr.core.text_recovery import clean_reading, has_runaway_repetition


def test_clean_reading_rejects_consecutive_integer_hallucination() -> None:
    raw = "15\n10\n5\n0\n" + "\n".join(str(n) for n in range(99, 150))
    assert clean_reading(raw) is None
    assert has_runaway_repetition(raw) is not None


def test_clean_reading_rejects_inline_equation_loop() -> None:
    clause = r"\pi = \bar{\pi} \quad \text{and} \quad "
    raw = "$$" + clause * 15 + "$$"
    assert clean_reading(raw) is None
    assert has_runaway_repetition(raw) is not None


def test_clean_reading_preserves_normal_figure_axis_labels() -> None:
    raw = "15\n10\n5\n0\n1990m1 2000m1 2010m1 2020m1\nYear month"
    assert clean_reading(raw) == raw
    assert has_runaway_repetition(raw) is None


def test_heuristic_auditor_flags_inline_loop_and_consecutive_year_run() -> None:
    auditor = HeuristicsChecker()

    aoki_loop = "Some prose.\n\n" + (r"\pi = \bar{\pi} \quad \text{and} \quad " * 15)
    assert auditor._check_hallucination_loops(aoki_loop) is True

    greenwood_years = "Sample: 1940-2012, " + ", ".join(str(y) for y in range(2022, 2060))
    assert auditor._check_hallucination_loops(greenwood_years) is True

    bcms_block = "> Text in figure (OCR, not verified):\n>\n" + "\n".join(
        f"> {n}" for n in range(99, 135)
    )
    assert auditor._check_hallucination_loops(bcms_block) is True


def test_runaway_guard_does_not_false_positive_on_tables_or_separators() -> None:
    auditor = HeuristicsChecker()

    # Pipe-table with 30 consecutive row numbers must not trigger.
    table = "\n".join(
        ["| Obs | Val |", "| --- | --- |"] + [f"| {i} | {i * 0.1:.1f} |" for i in range(1, 35)]
    )
    assert has_runaway_repetition(table) is None
    assert auditor._check_hallucination_loops(table) is False

    # Long markdown separator line must not trigger inline loop detection.
    sep_line = "| " + " | ".join(["---"] * 40) + " |"
    assert has_runaway_repetition(sep_line) is None

    # Normal spaced axis ticks / years.
    prose = "The sample covers 1990, 1995, 2000, 2005, 2010, 2015, and 2020."
    assert has_runaway_repetition(prose) is None
    assert auditor._check_hallucination_loops(prose) is False


def test_validate_latex_structure_rejects_runaway_equation_loop() -> None:
    """Live spot-check regression guard (Aoki p. 22): syntactically valid LaTeX
    that repeats an equation clause 10+ times must be rejected by 1A validation."""
    from socr.math.validate_latex import validate_latex_structure

    loop_latex = r"\pi = \bar{\pi} \quad \text{and} \quad " * 20
    ok, reason = validate_latex_structure(loop_latex)
    assert ok is False
    assert "runaway repetition" in reason

    clean_ok, _ = validate_latex_structure(r"\pi = \bar{\pi} \quad \text{and} \quad y = \bar{y}")
    assert clean_ok is True


def test_validate_latex_structure_rejects_multiline_equation_loop() -> None:
    """Live spot-check regression guard (Aoki p. 22 region r009): a 6-line
    equation block repeated 10+ times with ``\\\\`` line breaks must be rejected."""
    from socr.math.validate_latex import validate_latex_structure

    block = (
        r"\Delta \pi_{GB,t} \\"
        "\n"
        r"\tau_{d,t} \\"
        "\n"
        r"\overline{\pi} \\"
        "\n"
        r"\pi_{GB,t} \\"
        "\n"
        r"\tau_{d,t} \\"
        "\n"
        r"\overline{\pi} \\"
        "\n"
    )
    multiline_loop = block * 12 + r"\pi_{GB,t}"
    assert has_runaway_repetition(multiline_loop) is not None
    ok, reason = validate_latex_structure(multiline_loop)
    assert ok is False
    assert "multiline_loop" in reason

    # Two repeats of a short aligned block must not false-trigger.
    ok_short, _ = validate_latex_structure(block * 2 + r"\pi_{GB,t}")
    assert ok_short is True
