"""Regression tests for filtering degenerate single-column find_tables() boxes.

Guards against the BCGM REStud p. 24 regression (David v3 report) where
``pymupdf_layout`` emitted a 46x1 (``col_count=1``) box covering Table 1 plus
every body paragraph and footnote below it, causing the withheld-table floor to
wipe out all surrounding prose.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from socr.core.born_digital import BornDigitalDetector


def test_detect_table_regions_drops_single_column_layout_boxes() -> None:
    page = MagicMock()
    page.find_tables.return_value = SimpleNamespace(
        tables=[
            SimpleNamespace(bbox=(77.8, 87.0, 458.4, 651.2), col_count=1, row_count=46),
        ]
    )
    count, boxes = BornDigitalDetector._detect_table_regions(page)
    assert count == 0
    assert boxes == []


def test_detect_table_regions_keeps_multi_column_and_unannotated_tables() -> None:
    page = MagicMock()
    page.find_tables.return_value = SimpleNamespace(
        tables=[
            SimpleNamespace(bbox=(77.8, 84.1, 458.4, 321.3), col_count=3, row_count=14),
            SimpleNamespace(bbox=(77.8, 350.0, 458.4, 480.0)),  # mock without col_count
            SimpleNamespace(bbox=(77.8, 87.0, 458.4, 651.2), col_count=1, row_count=46),
        ]
    )
    count, boxes = BornDigitalDetector._detect_table_regions(page)
    assert count == 2
    assert boxes == [
        (77.8, 84.1, 458.4, 321.3),
        (77.8, 350.0, 458.4, 480.0),
    ]
