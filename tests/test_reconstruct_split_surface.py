"""W2-03: Split surface and facade equivalence checks for ``socr.tables.reconstruct``."""

from __future__ import annotations

import importlib


def test_split_submodules_own_expected_symbols() -> None:
    chart_clusters = importlib.import_module("socr.tables.chart_clusters")
    lane_gate = importlib.import_module("socr.tables.lane_gate")
    rowizer = importlib.import_module("socr.tables.rowizer")
    reconstruct = importlib.import_module("socr.tables.reconstruct")

    chart_symbols = (
        "chart_region_bboxes",
        "chart_region_clusters",
        "sized_drawing_clusters",
        "_union_find_clusters",
        "_drawing_bboxes",
        "_expanded_clusters",
        "_word_in_any_bbox",
        "_drawing_item_bbox",
    )
    for name in chart_symbols:
        fn = getattr(chart_clusters, name)
        assert fn.__module__ == "socr.tables.chart_clusters", name
        assert getattr(reconstruct, name) is fn, name

    lane_symbols = (
        "has_numeric_columns",
        "has_recurring_numeric_columns",
        "_adjacent_lane_of",
        "_seeded_lane_of",
        "_numeric_columns_on_anchor",
        "_has_row_labels",
        "_numeric_lane_centers",
        "_lanes_after_merge",
        "_promote_stub_lanes",
    )
    for name in lane_symbols:
        fn = getattr(lane_gate, name)
        assert fn.__module__ == "socr.tables.lane_gate", name
        assert getattr(reconstruct, name) is fn, name

    rowizer_symbols = (
        "rowize_from_word_list",
        "rowize_from_words",
        "rowize_from_words_chart_aware",
        "_rowize_word_group",
        "_rowize_segment",
        "_clean_grid",
        "_grid_to_markdown",
        "_looks_tabular",
        "_is_data_row",
        "_is_header_row",
        "_collapse_header_prefix",
        "_fold_marginal_bands",
        "_rotate_point",
        "_rotate_word_bbox",
        "_rotate_rect",
        "_words_center",
    )
    for name in rowizer_symbols:
        fn = getattr(rowizer, name)
        assert fn.__module__ == "socr.tables.rowizer", name
        assert getattr(reconstruct, name) is fn, name

    reconstruct_owned = (
        "reconstruct_table_regions",
        "_reconstruct_table_regions_for_words",
        "starts_a_number",
        "detached_sign_pairs",
        "_reattach_detached_signs",
        "_destroyed_numeric_tokens",
        "_numeric_row_bbox",
        "_row_union_bbox",
        "_extend_scope_for_header",
    )
    for name in reconstruct_owned:
        fn = getattr(reconstruct, name)
        assert fn.__module__ == "socr.tables.reconstruct", name

    assert reconstruct.MIN_TABLE_ROWS == lane_gate.MIN_TABLE_ROWS
    assert reconstruct.MIN_COLS == lane_gate.MIN_COLS


def test_reconstruct_facade_forwards_monkeypatches_to_submodules(monkeypatch) -> None:
    reconstruct = importlib.import_module("socr.tables.reconstruct")
    rowizer = importlib.import_module("socr.tables.rowizer")

    sentinel = lambda _words: None  # noqa: E731
    monkeypatch.setattr(reconstruct, "_detect_column_gutter", sentinel)
    assert rowizer._detect_column_gutter is sentinel
