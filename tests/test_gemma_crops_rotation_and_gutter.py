"""Regression tests for Gemma crop planning on rotated pages and edge gutters."""

from __future__ import annotations

from pathlib import Path

import fitz

from socr.routing.gemma_crops import _two_column_clips, plan_gemma_page_crops


def test_rotated_sideways_landscape_page_fails_closed_to_full_page(tmp_path: Path) -> None:
    pdf = tmp_path / "sideways.pdf"
    doc = fitz.open()
    page = doc.new_page(width=486, height=720)
    # Two vertical bands of 90-degree-rotated text (separated by a large y gap
    # in portrait space that previously triggered a horizontal T/B split right
    # across the landscape table's columns).
    for row in range(5):
        page.insert_text(
            fitz.Point(100 + row * 40, 220), f"RightHalf {row}", fontsize=11, rotate=90
        )
        page.insert_text(fitz.Point(100 + row * 40, 620), f"LeftHalf {row}", fontsize=11, rotate=90)
    doc.save(pdf)
    doc.close()

    with fitz.open(pdf) as opened:
        plan = plan_gemma_page_crops(opened[0])

    assert plan.full_page_unverified is True
    assert [label for label, _rect in plan.clips] == ["full"]


def test_two_column_clips_rejects_edge_gutter_and_accepts_interior_gutter() -> None:
    doc = fitz.open()
    try:
        page = doc.new_page(width=486, height=720)
        # Edge gutter near right margin (91.6% of page width, like greenwood p. 12)
        assert _two_column_clips(page, 445.17, []) is None
        # Edge gutter near left margin (10% of page width)
        assert _two_column_clips(page, 48.6, []) is None
        # True interior two-column gutter (50% of page width)
        clips = _two_column_clips(page, 243.0, [])
        assert clips is not None
        assert [label for label, _rect in clips] == ["L", "R"]
    finally:
        doc.close()
