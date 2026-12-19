"""Regression tests ensuring chart pages are not misrouted as tables or scans.

Covers three root causes surfaced by David Murakami's v2 audit:
1. ``_encoding_corruption_ratio`` must not flag clean hyphenated compound words
   (``year-average-over-year-average``), 15-letter words with trailing
   punctuation (``confidentiality.``), or quarter ratios (``Q4/Q4``).
2. ``_detect_tables`` must drop empty/legend-only ``find_tables()`` boxes
   (<=10 words, 0 digits) inside chart clusters on caption-less chart-dominant
   pages (e.g. bar-chart gridlines with a legend inside).
3. ``detect_interleaved_two_column_prose`` must exclude text blocks covered by
   detected chart clusters so 2x3 multi-panel figures do not trip
   ``interleaved_column_switches``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import fitz

from socr.core.born_digital import BornDigitalDetector
from socr.core.native_prose_layout import detect_interleaved_two_column_prose


def test_encoding_corruption_ignores_hyphenated_compounds_and_quarter_ratios() -> None:
    det = BornDigitalDetector()
    text = (
        "Exhibit III.1 Growth Forecasts GDP growth on a Q4/Q4 basis. "
        "Forecasts made post-1996 are not shown for reasons of confidentiality. "
        "GDP growth on a year-average-over-year-average basis (Q4/Q4 not available). "
        "GDP growth on a fiscal-year-average-over-fiscal-year-average basis. "
        "Actual forecasted one-year previously and two-years previously."
    )
    assert det._encoding_corruption_ratio(text) == 0.0

    # Genuine fused run-on words and eaten-digit slashes must still trigger.
    corrupted = (
        "This sentence has many words plus ofFinancial (/997) and /53 "
        "and Foranyvalueofleverageabovetheaggregatelevel and normal words "
        "to reach twenty alpha tokens easily in one paragraph."
    )
    assert det._encoding_corruption_ratio(corrupted) > 0.05


def test_detect_tables_drops_legend_only_chart_gridline_box() -> None:
    det = BornDigitalDetector()
    page = MagicMock()
    chart_bbox = (66.0, 129.0, 546.0, 287.0)
    det._detected_regions_this_page = (1, [chart_bbox])
    page.rect = fitz.Rect(0, 0, 612, 792)

    legend_words = [
        (80.0, 140.0, 110.0, 150.0, "actual", 0, 0, 0),
        (115.0, 140.0, 165.0, 150.0, "forecasted", 0, 0, 1),
        (170.0, 140.0, 210.0, 150.0, "one-year", 0, 0, 2),
        (215.0, 140.0, 265.0, 150.0, "previously", 0, 0, 3),
    ]
    page.get_text.side_effect = lambda mode="text", clip=None: (
        legend_words if mode == "words" else "Exhibit III.1\nGrowth Forecasts\n"
    )

    with (
        patch(
            "socr.tables.reconstruct.chart_region_clusters",
            return_value=[(chart_bbox, 25)],
        ),
        patch("socr.core.native_extraction._page_is_chart_dominant", return_value=True),
        patch("socr.core.native_extraction._has_table_caption", return_value=False),
        patch(
            "socr.core.native_extraction._core_margin_rects",
            return_value=[fitz.Rect(*chart_bbox)],
        ),
        patch("socr.core.native_extraction._cluster_has_marks_outside_table", return_value=False),
        patch("socr.tables.reconstruct.has_recurring_numeric_columns", return_value=False),
    ):
        assert det._detect_tables(page) is False

    # Same box with numeric cells must be KEPT as a table (fail-closed).
    numeric_words = legend_words + [(270.0, 140.0, 295.0, 150.0, "3.45", 0, 0, 4)]
    page.get_text.side_effect = lambda mode="text", clip=None: (
        numeric_words if mode == "words" else "Exhibit III.1\nGrowth Forecasts\n"
    )
    with (
        patch(
            "socr.tables.reconstruct.chart_region_clusters",
            return_value=[(chart_bbox, 25)],
        ),
        patch("socr.core.native_extraction._page_is_chart_dominant", return_value=True),
        patch("socr.core.native_extraction._has_table_caption", return_value=False),
        patch(
            "socr.core.native_extraction._core_margin_rects",
            return_value=[fitz.Rect(*chart_bbox)],
        ),
        patch("socr.core.native_extraction._cluster_has_marks_outside_table", return_value=False),
        patch("socr.tables.reconstruct.has_recurring_numeric_columns", return_value=False),
    ):
        assert det._detect_tables(page) is True


def test_interleaved_two_column_prose_excludes_multipanel_chart_blocks() -> None:
    page = MagicMock()
    # Six alternating left/right chart-panel blocks (e.g. GKP p. 32 Figure 7).
    blocks = [
        (60.0, 100.0, 240.0, 180.0, "1. Investment 2004 2007q3 2008q4 2016", 0, 0),
        (330.0, 100.0, 520.0, 180.0, "2. XLF Index 2004 2007q3 2008q4 2016", 1, 0),
        (60.0, 240.0, 240.0, 320.0, "3. Spreads 2004 2007q3 2008q4 2016", 2, 0),
        (330.0, 240.0, 520.0, 320.0, "4. GDP 2004 2007q3 2008q4 2016", 3, 0),
        (60.0, 380.0, 240.0, 460.0, "5. Labor 2004 2007q3 2008q4 2016", 4, 0),
        (330.0, 380.0, 520.0, 460.0, "6. Consumption 2004 2007q3 2008q4 2016", 5, 0),
    ]
    page.get_text.return_value = blocks
    clusters = [
        ((60.0, 100.0, 240.0, 180.0), 15),
        ((330.0, 100.0, 520.0, 180.0), 15),
        ((60.0, 240.0, 240.0, 320.0), 15),
        ((330.0, 240.0, 520.0, 320.0), 15),
        ((60.0, 380.0, 240.0, 460.0), 15),
        ((330.0, 380.0, 520.0, 460.0), 15),
    ]

    with (
        patch("socr.core.native_prose_layout._dominant_text_direction", return_value=(1.0, 0.0)),
        patch("socr.tables.reconstruct.chart_region_clusters", return_value=clusters),
    ):
        assert detect_interleaved_two_column_prose(page) == 0

    # Without chart clusters, genuine interleaved two-column prose still triggers.
    with (
        patch("socr.core.native_prose_layout._dominant_text_direction", return_value=(1.0, 0.0)),
        patch("socr.tables.reconstruct.chart_region_clusters", return_value=[]),
    ):
        assert detect_interleaved_two_column_prose(page) >= 3
