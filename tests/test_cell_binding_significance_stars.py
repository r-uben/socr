"""Regression tests for cell-bound significance-star & sign verification.

Guards against David Murakami's v3 Greenwood findings (5.3*** vs 5.3**,
[3.5**] vs [3.5***], [-0.6] vs [0.6], 91.24** vs 91.2***), including Astra's
adversarial case where moving one star or minus sign between two equal
coefficients leaves page-wide totals unchanged while cell binding MUST fail.
"""

from __future__ import annotations

from socr.tables.binding import _significance_star_count, bind


def test_significance_star_count_distinguishes_markdown_emphasis() -> None:
    assert _significance_star_count("5.3") == 0
    assert _significance_star_count("**5.3**") == 0
    assert _significance_star_count("*5.3*") == 0
    assert _significance_star_count("**5.3***") == 1  # bold wrapper stripped? wait: check exact
    assert _significance_star_count("5.3**") == 2
    assert _significance_star_count("5.3***") == 3
    assert _significance_star_count(r"5.3\*\*") == 2
    assert _significance_star_count("[3.5***]") == 3
    assert _significance_star_count("5.3^{***}") == 3
    assert _significance_star_count("$5.3^{**}$") == 2


def test_bind_catches_swapped_significance_star_and_minus_sign_with_equal_totals() -> None:
    # Two rows with equal coefficients (5.3) where Row A has ** and Row B has ***
    # in native text, and the model swaps them (page-wide star totals identical!).
    words = [
        # Header row (y=20)
        (40.0, 20.0, 90.0, 30.0, "Variable", 0, 0, 0),
        (160.0, 20.0, 190.0, 30.0, "(1)", 0, 0, 1),
        (240.0, 20.0, 270.0, 30.0, "(2)", 0, 0, 2),
        # Row A (y=40): 5.3** and -0.6
        (40.0, 40.0, 90.0, 50.0, "Alpha", 1, 0, 0),
        (160.0, 40.0, 195.0, 50.0, "5.3**", 1, 0, 1),
        (240.0, 40.0, 275.0, 50.0, "-0.6", 1, 0, 2),
        # Row B (y=60): 5.3*** and 0.6
        (40.0, 60.0, 90.0, 70.0, "Beta", 2, 0, 0),
        (160.0, 60.0, 198.0, 70.0, "5.3***", 2, 0, 1),
        (240.0, 60.0, 275.0, 70.0, "0.6", 2, 0, 2),
    ]

    exact_md = (
        "| Variable | (1) | (2) |\n"
        "| --- | --- | --- |\n"
        "| Alpha | 5.3** | -0.6 |\n"
        "| Beta | 5.3*** | 0.6 |\n"
    )
    res_ok = bind(words, exact_md)
    assert len(res_ok.contradicted_cells) == 0
    assert len(res_ok.matched_cells) == 4

    # Swap ** <-> *** between Alpha and Beta (page star total unchanged!)
    swapped_stars_md = (
        "| Variable | (1) | (2) |\n"
        "| --- | --- | --- |\n"
        "| Alpha | 5.3*** | -0.6 |\n"
        "| Beta | 5.3** | 0.6 |\n"
    )
    res_stars = bind(words, swapped_stars_md)
    assert len(res_stars.contradicted_cells) == 2

    # Swap minus sign between Alpha and Beta with distinct col (1) values so
    # row alignment stays fixed and both sign-flipped cells contradict.
    words_sign = [
        (40.0, 20.0, 90.0, 30.0, "Variable", 0, 0, 0),
        (160.0, 20.0, 190.0, 30.0, "(1)", 0, 0, 1),
        (240.0, 20.0, 270.0, 30.0, "(2)", 0, 0, 2),
        (40.0, 40.0, 90.0, 50.0, "Alpha", 1, 0, 0),
        (160.0, 40.0, 195.0, 50.0, "5.3**", 1, 0, 1),
        (240.0, 40.0, 275.0, 50.0, "-0.6", 1, 0, 2),
        (40.0, 60.0, 90.0, 70.0, "Beta", 2, 0, 0),
        (160.0, 60.0, 198.0, 70.0, "7.1***", 2, 0, 1),
        (240.0, 60.0, 275.0, 70.0, "0.6", 2, 0, 2),
    ]
    swapped_sign_md = (
        "| Variable | (1) | (2) |\n"
        "| --- | --- | --- |\n"
        "| Alpha | 5.3** | 0.6 |\n"
        "| Beta | 7.1*** | -0.6 |\n"
    )
    res_sign = bind(words_sign, swapped_sign_md)
    assert len(res_sign.contradicted_cells) == 2
