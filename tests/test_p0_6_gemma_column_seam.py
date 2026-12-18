"""P0-6 regression tests: Gemma L/R column seam must never deduplicate identical edge lines."""

from __future__ import annotations

from socr.routing.gemma_guards import merge_crop_texts


def test_merge_crop_texts_preserves_identical_edge_line_across_left_right_columns() -> None:
    left = "Left column intro.\nShared edge line."
    right = "Shared edge line.\nRight column body."

    merged = merge_crop_texts([left, right], labels=["L", "R"])
    assert merged.count("Shared edge line.") == 2


def test_merge_crop_texts_still_dedupes_vertical_top_bottom_overlap_seam() -> None:
    top = "Top half intro.\nOverlapping seam line."
    bottom = "Overlapping seam line.\nBottom half body."

    merged = merge_crop_texts([top, bottom], labels=["T", "B"])
    assert merged.count("Overlapping seam line.") == 1

    # Default (no labels) keeps vertical overlap dedupe for backward compatibility.
    merged_default = merge_crop_texts([top, bottom])
    assert merged_default.count("Overlapping seam line.") == 1
