"""GH-372: booktabs table rules must not reclassify the table as a chart.

On Cochrane–Piazzesi p18, Table 6's own >1pt booktabs rules clustered into a
blob above the chart area threshold, and the thick-stroke branch of
``_has_filled_rects_or_thick_strokes`` fired on them — so every word in the
table was excluded from the rowizer and the "chart region" crop shipped a
screenshot of the table. A rule-shaped stroke (bbox many times longer than it
is thick) must not qualify a cluster as a chart on its own; fills, coloured
strokes, and thick strokes with real two-dimensional extent still do.
"""

from __future__ import annotations

import pytest

fitz = pytest.importorskip("fitz")

from socr.tables.reconstruct import (
    _CHART_MIN_CLUSTER_AREA_PT2,
    _RULE_THINNESS_RATIO,
    _has_filled_rects_or_thick_strokes,
    chart_region_bboxes,
)

BLACK = (0, 0, 0)
GREY = (0.5, 0.5, 0.5)

# Full-width rule geometry: x-span and the y positions of three booktabs-style
# rules. 25pt apart keeps them within the 30pt cluster gap, and the merged
# cluster bbox (468pt x ~50pt) clears the 14 400pt² chart area threshold, so
# only the mark check separates table from chart — exactly the p18 shape.
RULE_X0, RULE_X1 = 72.0, 540.0
RULE_YS = (100.0, 125.0, 150.0)
HEAVY_RULE_WIDTH = 1.2  # >1pt: what the thick-stroke branch keys on


def _page_with_booktabs_rules(doc):
    page = doc.new_page()
    for y in RULE_YS:
        page.draw_line(
            fitz.Point(RULE_X0, y), fitz.Point(RULE_X1, y), color=BLACK, width=HEAVY_RULE_WIDTH
        )
    # A few table words between the rules, as on a real table page.
    page.insert_text(fitz.Point(90, 115), "Maturity   Coefficient   Std. Error")
    page.insert_text(fitz.Point(90, 140), "2 years    0.42          0.11")
    return page


def test_booktabs_rules_alone_do_not_make_a_chart_region() -> None:
    doc = fitz.open()
    page = _page_with_booktabs_rules(doc)
    assert chart_region_bboxes(page) == []
    doc.close()


def test_rule_shaped_thick_stroke_is_not_a_chart_mark() -> None:
    doc = fitz.open()
    page = _page_with_booktabs_rules(doc)
    cluster = (RULE_X0, RULE_YS[0], RULE_X1, RULE_YS[-1])
    assert _has_filled_rects_or_thick_strokes(page, cluster) is False
    doc.close()


def test_rules_plus_filled_bars_still_detected_as_chart() -> None:
    """A genuine chart whose axis is a thick rule still qualifies via its bars."""
    doc = fitz.open()
    page = _page_with_booktabs_rules(doc)
    for i, x in enumerate((120.0, 200.0, 280.0)):
        page.draw_rect(
            fitz.Rect(x, 148.0 - 20.0 * (i + 1), x + 40.0, 148.0),
            fill=(0.2, 0.4, 0.8),
        )
    assert chart_region_bboxes(page) != []
    doc.close()


def test_thick_stroke_with_real_extent_still_detected_as_chart() -> None:
    """A thick drawn line with genuine two-dimensional extent is a data mark."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_line(fitz.Point(100, 500), fitz.Point(400, 200), color=BLACK, width=2.0)
    assert chart_region_bboxes(page) != []
    doc.close()


# ---------------------------------------------------------------------------
# GH-377: several booktabs rules packed into ONE get_drawings() path.
#
# #376 taught the thick-stroke branch to reject a rule-shaped stroke via
# _RULE_THINNESS_RATIO applied to d["rect"] -- the drawing's own union AABB.
# That works when each rule is its own drawing (flat rect). Some PDF writers
# instead emit all the parallel rules of one table as line items inside a
# SINGLE path (one page.new_shape() with several draw_line() calls, one
# finish()/commit()). d["rect"] is then the union of all those rules'
# bboxes -- tall enough relative to its width that thickness/span clears
# _RULE_THINNESS_RATIO even though every individual item is still a flat
# rule. The union-rect check cannot tell "one fat rectangle" from "three
# thin rules stacked" apart; only per-item geometry can.
# ---------------------------------------------------------------------------

PACKED_RULE_YS = (100.0, 125.0, 150.0)


def _page_with_packed_rule_cluster(doc):
    """One get_drawings() path containing PACKED_RULE_YS as separate line items."""
    page = doc.new_page()
    shape = page.new_shape()
    for y in PACKED_RULE_YS:
        shape.draw_line(fitz.Point(RULE_X0, y), fitz.Point(RULE_X1, y))
    # closePath=False: without it PyMuPDF appends a synthetic closing
    # segment between the last and first sub-path points, which would not
    # match the real booktabs-table shape this fixture models.
    shape.finish(color=BLACK, width=HEAVY_RULE_WIDTH, closePath=False)
    shape.commit()
    page.insert_text(fitz.Point(90, 97), "Maturity   Coefficient   Std. Error")
    page.insert_text(fitz.Point(90, 115), "2 years    0.42          0.11")
    page.insert_text(fitz.Point(90, 140), "5 years    0.58          0.09")
    page.insert_text(fitz.Point(90, 165), "10 years   0.71          0.14")
    return page


def _item_thinness_ratio(item) -> float:
    """thickness/span for a single get_drawings() 'items' entry, line-only.

    The fixture only exercises 'l' (line) items -- the drawing-path shape
    PyMuPDF actually emits for draw_line() calls sharing one Shape/finish().
    """
    kind = item[0]
    assert kind == "l", f"unexpected item kind {kind!r} in packed-rule fixture"
    p1, p2 = item[1], item[2]
    dx, dy = abs(p2.x - p1.x), abs(p2.y - p1.y)
    span, thickness = max(dx, dy), min(dx, dy)
    return thickness / span if span > 0.0 else 0.0


def test_packed_rule_fixture_is_one_drawing_of_rule_shaped_items() -> None:
    """Self-validate the fixture's geometry before trusting it as a regression."""
    doc = fitz.open()
    page = _page_with_packed_rule_cluster(doc)

    # find_tables()'s default "lines" strategy sees no ruled grid here (same
    # as a real booktabs table with no vertical rules).
    assert len(page.find_tables().tables) == 0

    drawings = page.get_drawings()
    assert len(drawings) == 1, "fixture must pack all rules into one path"
    d = drawings[0]
    assert d.get("type") not in ("f", "fs"), "fixture must be stroke-only, no fill"
    color = d.get("color")
    assert color == BLACK or color == (0.0, 0.0, 0.0)
    assert d.get("width", 0.0) > 1.0

    items = d.get("items") or []
    assert len(items) == len(PACKED_RULE_YS)
    for item in items:
        assert item[0] == "l"
        assert _item_thinness_ratio(item) <= _RULE_THINNESS_RATIO, (
            "each packed rule must individually be rule-shaped"
        )

    rect = d["rect"]
    span = max(rect.x1 - rect.x0, rect.y1 - rect.y0)
    thickness = min(rect.x1 - rect.x0, rect.y1 - rect.y0)
    union_ratio = thickness / span if span > 0.0 else 0.0
    assert union_ratio > _RULE_THINNESS_RATIO, (
        "fixture must reproduce the union-rect false positive: the union AABB "
        "of the packed rules must itself clear the ratio gate"
    )

    area = (rect.x1 - rect.x0) * (rect.y1 - rect.y0)
    assert area >= _CHART_MIN_CLUSTER_AREA_PT2, "cluster must clear the chart area gate"
    doc.close()


def test_packed_rule_cluster_is_not_a_chart_mark() -> None:
    """GH-377: per-item geometry must reject a packed multi-rule drawing.

    On the unmodified GH-377 head this fails: the union rect (thickness/span
    over _RULE_THINNESS_RATIO) makes the width > 1.0 branch return True even
    though every individual stroke item is still a flat rule.
    """
    doc = fitz.open()
    page = _page_with_packed_rule_cluster(doc)
    rect = page.get_drawings()[0]["rect"]
    cluster = (rect.x0, rect.y0, rect.x1, rect.y1)
    assert _has_filled_rects_or_thick_strokes(page, cluster) is False
    doc.close()


def test_packed_rule_cluster_chart_region_bboxes_is_empty() -> None:
    """Public-boundary pin: chart_region_bboxes must not eat a packed-rule table.

    Fails on the unmodified GH-377 head for the same reason as
    test_packed_rule_cluster_is_not_a_chart_mark.
    """
    doc = fitz.open()
    page = _page_with_packed_rule_cluster(doc)
    assert chart_region_bboxes(page) == []
    doc.close()


def test_packed_rule_cluster_keeps_table_words_through_extract_structured() -> None:
    """Rowizer-caller pin (measured where the issue asks: chart_region_bboxes'
    only consumer in the extraction path, BornDigitalDetector.extract_structured).

    reconstruct_table_regions is forced to [] so the text-strategy grid path is
    bypassed and the word-geometry chart-aware rowizer -- the thing
    chart_region_bboxes actually gates -- is what handles this page.

    On the unmodified GH-377 head: the packed rule cluster is misclassified as
    a chart, so extract_structured() emits an
    "![chart region ...](...)" placeholder and the table words are diluted
    out of the markdown table (this was manually confirmed against head
    53b67b865d0a00d0f28e76ec70159de4978447e9). After the fix, no chart
    placeholder should appear, every native word token must survive, and the
    data rows must render as markdown table rows.
    """
    from unittest.mock import patch

    from socr.core.born_digital import BornDigitalDetector

    doc = fitz.open()
    page = _page_with_packed_rule_cluster(doc)
    native_tokens = [w[4] for w in page.get_text("words")]

    with patch("socr.tables.reconstruct.reconstruct_table_regions", return_value=[]):
        out = BornDigitalDetector().extract_structured(page)

    assert "chart region" not in out, "packed booktabs rules must not become a chart placeholder"
    for token in native_tokens:
        assert token in out, f"native word token {token!r} was dropped from extract_structured()"
    assert "| 2 years | 0.42 | 0.11 |" in out
    assert "| 5 years | 0.58 | 0.09 |" in out
    assert "| 10 years | 0.71 | 0.14 |" in out
    doc.close()


def test_packed_path_with_one_2d_item_still_detected_as_chart() -> None:
    """A non-rule item INSIDE the same packed path must still qualify the cluster.

    Guards the per-item check's polarity: GH-377 rejects a packed drawing only
    when EVERY stroke item is rule-shaped. An inverted "every item must have
    2-D extent" implementation would pass the packed-rule tests above but fail
    here, because the diagonal shares one get_drawings() path with the rules.
    """
    doc = fitz.open()
    page = doc.new_page()
    shape = page.new_shape()
    for y in PACKED_RULE_YS:
        shape.draw_line(fitz.Point(RULE_X0, y), fitz.Point(RULE_X1, y))
    # One genuine 2-D mark (a trend-line-like diagonal) in the SAME path.
    shape.draw_line(fitz.Point(RULE_X0, 300.0), fitz.Point(RULE_X1, 100.0))
    shape.finish(color=BLACK, width=HEAVY_RULE_WIDTH, closePath=False)
    shape.commit()

    drawings = page.get_drawings()
    assert len(drawings) == 1, "fixture must keep rules and diagonal in one path"

    rect = drawings[0]["rect"]
    cluster = (rect.x0, rect.y0, rect.x1, rect.y1)
    assert _has_filled_rects_or_thick_strokes(page, cluster) is True
    assert chart_region_bboxes(page) != []
    doc.close()


# ---------------------------------------------------------------------------
# GH-1502: black/grey filled hairline table rules & corner joints (type='f')
# must not trigger phantom ![chart region 1] placeholders on pure-table pages.
# ---------------------------------------------------------------------------


def _page_with_filled_table_rules(doc):
    """Build a pure-table page whose horizontal rules, vertical dividers, and
    0.5pt corner joints are black filled rectangles (matching Fed Greenbook PDFs)."""
    page = doc.new_page()
    # Horizontal filled rules (0.8pt tall)
    for y in (120.0, 145.0, 245.0):
        page.draw_rect(fitz.Rect(90.0, y, 520.0, y + 0.8), color=None, fill=BLACK)
    # Vertical cell dividers (0.7pt wide) + 0.5pt x 0.5pt corner cap joints
    for x in (240.0, 320.0, 400.0):
        page.draw_rect(fitz.Rect(x, 120.0, x + 0.7, 245.8), color=None, fill=BLACK)
        page.draw_rect(fitz.Rect(x, 120.0, x + 0.5, 120.5), color=None, fill=BLACK)
    # Table text inside the grid (5 numeric rows so born-digital table detection fires)
    rows = [
        (137, "Indicator", "2005", "2006", "2007"),
        (162, "Real GDP", "3.4", "2.8", "2.5"),
        (182, "Core PCE", "2.1", "2.2", "2.0"),
        (202, "Unemployment", "5.1", "4.6", "4.5"),
        (222, "Payroll growth", "1.8", "1.5", "1.3"),
        (240, "Industrial prod", "3.2", "2.9", "2.4"),
    ]
    for y, lbl, c1, c2, c3 in rows:
        page.insert_text(fitz.Point(95, y), lbl)
        page.insert_text(fitz.Point(260, y), c1)
        page.insert_text(fitz.Point(340, y), c2)
        page.insert_text(fitz.Point(420, y), c3)
    page.insert_text(
        fitz.Point(95, 290),
        "Note: Percent change from previous period, seasonally adjusted annual rate.",
    )
    return page


def test_gh1502_filled_hairline_table_rules_and_joints_do_not_make_chart_region() -> None:
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    assert chart_region_bboxes(page) == []
    assert _has_filled_rects_or_thick_strokes(page, (90.0, 120.0, 520.0, 245.8)) is False
    doc.close()


def test_gh1502_packed_filled_table_rules_in_one_path_do_not_make_chart_region() -> None:
    doc = fitz.open()
    page = doc.new_page()
    shape = page.new_shape()
    for y in (120.0, 145.0, 170.0, 195.0):
        shape.draw_rect(fitz.Rect(90.0, y, 520.0, y + 0.8))
    shape.finish(color=None, fill=BLACK)
    shape.commit()
    assert chart_region_bboxes(page) == []
    doc.close()


def test_gh1502_positive_controls_black_bar_and_chromatic_fill_still_detected() -> None:
    # 1. Genuine black bar-chart bar (> 2pt in both dimensions) still qualifies.
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    page.draw_rect(fitz.Rect(140.0, 150.0, 155.0, 194.0), color=None, fill=BLACK)
    assert chart_region_bboxes(page) != []
    doc.close()

    # 2. Chromatic thin filled line-chart stroke still qualifies.
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    page.draw_rect(fitz.Rect(140.0, 155.0, 260.0, 156.2), color=None, fill=(0.1, 0.3, 0.8))
    assert chart_region_bboxes(page) != []
    doc.close()

    # 3. Filled axis-aligned step polygon built from 'l' segments still qualifies.
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    shape = page.new_shape()
    pts = [
        fitz.Point(140.0, 240.0),
        fitz.Point(140.0, 180.0),
        fitz.Point(200.0, 180.0),
        fitz.Point(200.0, 200.0),
        fitz.Point(260.0, 200.0),
        fitz.Point(260.0, 240.0),
    ]
    shape.draw_polyline(pts)
    shape.finish(color=None, fill=BLACK, closePath=True)
    shape.commit()
    assert chart_region_bboxes(page) != []
    doc.close()

    # 4. Small black filled dot marker (3pt diameter, 'c' arcs) still qualifies.
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    page.draw_circle(fitz.Point(180.0, 190.0), 1.5, color=None, fill=BLACK)
    assert chart_region_bboxes(page) != []
    doc.close()


def test_gh1502_pipeline_ships_no_phantom_chart_region_on_filled_rule_table(
    tmp_path, monkeypatch
) -> None:
    """Shipping-boundary pin: UnifiedPipeline.process(..., native_only=True) on a
    pure-table page with black filled hairline rules emits NO ``![chart region``
    link and NO ``chart_region_preserved`` event."""
    import json

    from socr.core.config import EngineType, PipelineConfig
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf_path = tmp_path / "greenbook_filled_rules.pdf"
    doc = fitz.open()
    _page_with_filled_table_rules(doc)
    doc.save(pdf_path)
    doc.close()

    out_dir = tmp_path / "out"
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
        )
    )
    monkeypatch.setattr(pipe, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "")
    pipe.process(pdf_path, out_dir)

    doc_dir = out_dir / "greenbook_filled_rules"
    md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "![chart region" not in md
    audit = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert not any(e.get("kind") == "chart_region_preserved" for e in audit.get("events", []))

    # Paired positive control: same page + a genuine black bar emits both the link and event.
    pdf_bar = tmp_path / "greenbook_with_bar.pdf"
    doc_b = fitz.open()
    pg_b = _page_with_filled_table_rules(doc_b)
    pg_b.draw_rect(fitz.Rect(140.0, 150.0, 155.0, 244.0), color=None, fill=BLACK)
    doc_b.save(pdf_bar)
    doc_b.close()

    out_bar = tmp_path / "out_bar"
    pipe_b = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
        )
    )
    monkeypatch.setattr(pipe_b, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe_b, "_resolve_judge_model", lambda *a, **k: "")
    pipe_b.process(pdf_bar, out_bar)

    doc_dir_b = out_bar / "greenbook_with_bar"
    md_b = (doc_dir_b / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "![chart region" in md_b
    audit_b = json.loads((doc_dir_b / "audit_log.json").read_text(encoding="utf-8"))
    assert any(e.get("kind") == "chart_region_preserved" for e in audit_b.get("events", []))


# ---------------------------------------------------------------------------
# GH-1514: grey-stroked ``fs``/``s`` table rules must not trigger chart regions.
#
# #1512 stopped thin neutral ``f``/``fs`` fills from counting, but a grey
# stroke still fell through to the non-black colour check and returned True
# for any colour other than exact black. The stroke check is now
# chroma-aware, so neutral grey strokes only qualify via the width branch
# (thick 2D-extent marks still do) while chromatic strokes still qualify.
# ---------------------------------------------------------------------------


def _page_with_grey_stroked_table_rules(doc):
    """Pure-table page whose rules are grey-stroked filled rectangles (``fs``).

    Mirrors ``_page_with_filled_table_rules`` but each 0.8pt filled rule and
    divider carries a neutral grey stroke, the GH-1514 shape: the black
    fill alone is a thin neutral rule (rejected by GH-1502), so only the
    grey stroke can fire the stroke-colour branch.
    """
    page = doc.new_page()
    for y in (120.0, 145.0, 245.0):
        page.draw_rect(fitz.Rect(90.0, y, 520.0, y + 0.8), color=GREY, fill=BLACK)
    for x in (240.0, 320.0, 400.0):
        page.draw_rect(fitz.Rect(x, 120.0, x + 0.7, 245.8), color=GREY, fill=BLACK)
    rows = [
        (137, "Indicator", "2005", "2006", "2007"),
        (162, "Real GDP", "3.4", "2.8", "2.5"),
        (182, "Core PCE", "2.1", "2.2", "2.0"),
        (202, "Unemployment", "5.1", "4.6", "4.5"),
        (222, "Payroll growth", "1.8", "1.5", "1.3"),
        (240, "Industrial prod", "3.2", "2.9", "2.4"),
    ]
    for y, lbl, c1, c2, c3 in rows:
        page.insert_text(fitz.Point(95, y), lbl)
        page.insert_text(fitz.Point(260, y), c1)
        page.insert_text(fitz.Point(340, y), c2)
        page.insert_text(fitz.Point(420, y), c3)
    page.insert_text(
        fitz.Point(95, 290),
        "Note: Percent change from previous period, seasonally adjusted annual rate.",
    )
    return page


def test_gh1514_grey_stroked_fs_rules_do_not_make_chart_region() -> None:
    """Grey-stroked ``fs`` thin rules must not become a chart region.

    Fails on the pre-fix head: the stroke branch returned True for grey
    (non-black), so chart_region_bboxes returned a region.
    """
    doc = fitz.open()
    page = _page_with_grey_stroked_table_rules(doc)
    assert chart_region_bboxes(page) == []
    assert _has_filled_rects_or_thick_strokes(page, (90.0, 120.0, 520.0, 245.8)) is False
    doc.close()


def test_gh1514_grey_s_thin_rules_do_not_make_chart_region() -> None:
    """Stroke-only grey thin rules (``s``) must not become a chart region."""
    doc = fitz.open()
    page = doc.new_page()
    for y in (120.0, 145.0, 170.0, 195.0):
        page.draw_line(fitz.Point(RULE_X0, y), fitz.Point(RULE_X1, y), color=GREY, width=0.8)
    page.insert_text(fitz.Point(90, 137), "Indicator   2005   2006")
    assert chart_region_bboxes(page) == []
    assert _has_filled_rects_or_thick_strokes(page, (72.0, 120.0, 540.0, 195.0)) is False
    doc.close()


def test_gh1514_positive_controls_chromatic_and_grey_thick_2d_still_detected() -> None:
    """Chromatic strokes and grey thick 2D marks must still qualify."""
    # 1. Chromatic thin stroke-only line chart still qualifies via colour.
    doc = fitz.open()
    page = doc.new_page()
    for y in (120.0, 145.0, 170.0, 195.0):
        page.draw_line(
            fitz.Point(RULE_X0, y),
            fitz.Point(RULE_X1, y),
            color=(0.2, 0.4, 0.8),
            width=0.8,
        )
    assert chart_region_bboxes(page) != []
    assert _has_filled_rects_or_thick_strokes(page, (72.0, 120.0, 540.0, 195.0)) is True
    doc.close()

    # 2. Chromatic-stroked ``fs`` thin rule (black fill) still qualifies.
    doc = fitz.open()
    page = doc.new_page()
    for y in (120.0, 145.0, 170.0, 195.0):
        page.draw_rect(fitz.Rect(90.0, y, 520.0, y + 0.8), color=(0.2, 0.4, 0.8), fill=BLACK)
    assert chart_region_bboxes(page) != []
    doc.close()

    # 3. Grey thick 2D-extent diagonal still qualifies via the width branch.
    doc = fitz.open()
    page = doc.new_page()
    page.draw_line(fitz.Point(100, 500), fitz.Point(400, 200), color=GREY, width=2.0)
    assert chart_region_bboxes(page) != []
    doc.close()


def test_gh1514_pipeline_ships_no_phantom_chart_region_on_grey_stroked_rules(
    tmp_path, monkeypatch
) -> None:
    """Shipping-boundary pin: ``process(native_only=True)`` on a grey-stroked
    ``fs`` table emits NO ``![chart region`` link and NO
    ``chart_region_preserved`` event; a paired page with a genuine bar emits both."""
    import json

    from socr.core.config import EngineType, PipelineConfig
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf_path = tmp_path / "grey_stroked_fs.pdf"
    doc = fitz.open()
    _page_with_grey_stroked_table_rules(doc)
    doc.save(pdf_path)
    doc.close()

    out_dir = tmp_path / "out"
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
        )
    )
    monkeypatch.setattr(pipe, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "")
    pipe.process(pdf_path, out_dir)

    doc_dir = out_dir / "grey_stroked_fs"
    md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "![chart region" not in md
    audit = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert not any(e.get("kind") == "chart_region_preserved" for e in audit.get("events", []))

    # Paired positive control: same grey page + a genuine black bar emits both.
    pdf_bar = tmp_path / "grey_stroked_fs_with_bar.pdf"
    doc_b = fitz.open()
    pg_b = _page_with_grey_stroked_table_rules(doc_b)
    pg_b.draw_rect(fitz.Rect(140.0, 150.0, 155.0, 244.0), color=None, fill=BLACK)
    doc_b.save(pdf_bar)
    doc_b.close()

    out_bar = tmp_path / "out_bar"
    pipe_b = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
        )
    )
    monkeypatch.setattr(pipe_b, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe_b, "_resolve_judge_model", lambda *a, **k: "")
    pipe_b.process(pdf_bar, out_bar)

    doc_dir_b = out_bar / "grey_stroked_fs_with_bar"
    md_b = (doc_dir_b / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "![chart region" in md_b
    audit_b = json.loads((doc_dir_b / "audit_log.json").read_text(encoding="utf-8"))
    assert any(e.get("kind") == "chart_region_preserved" for e in audit_b.get("events", []))


# ---------------------------------------------------------------------------
# GH-1515: thin monochrome spike/histogram bars must keep their chart region.
#
# #1512 suppressed every filled drawing whose primitives are thin
# ``re``/``qu`` rectangles, which also suppressed needle charts: many
# parallel 1.0pt-wide black bars sharing one baseline with varying heights.
# A population of parallel thin bars with varying extents is chart ink; a
# single thin rule or uniform-height dividers are not.
# ---------------------------------------------------------------------------


def _page_with_thin_spike_bars(doc, *, n: int = 12, width: float = 1.0):
    """*n* parallel black 1.0pt-wide vertical bars on one baseline, varying heights."""
    page = doc.new_page()
    baseline = 300.0
    heights = [40.0 + (i % 6) * 25.0 for i in range(n)]
    for i in range(n):
        x = 100.0 + i * 25.0
        page.draw_rect(
            fitz.Rect(x, baseline - heights[i], x + width, baseline), color=None, fill=BLACK
        )
    page.insert_text(fitz.Point(95, 330), "Spike chart values over time")
    return page


def test_gh1515_thin_monochrome_spike_bars_are_chart_region() -> None:
    doc = fitz.open()
    page = _page_with_thin_spike_bars(doc)
    assert chart_region_bboxes(page) != []
    doc.close()


def test_gh1515_uniform_height_thin_bars_are_not_spikes() -> None:
    """Uniform-height parallel thin bars share a baseline but do not vary: not spikes."""
    doc = fitz.open()
    page = doc.new_page()
    baseline = 300.0
    for i in range(8):
        x = 100.0 + i * 40.0
        page.draw_rect(fitz.Rect(x, baseline - 80.0, x + 1.0, baseline), color=None, fill=BLACK)
    assert chart_region_bboxes(page) == []
    doc.close()


def test_gh1515_horizontal_thin_spike_bars_are_chart_region() -> None:
    doc = fitz.open()
    page = doc.new_page()
    for i in range(10):
        w = 40.0 + (i % 5) * 25.0
        y = 100.0 + i * 25.0
        page.draw_rect(fitz.Rect(100.0, y, 100.0 + w, y + 1.0), color=None, fill=BLACK)
    assert chart_region_bboxes(page) != []
    doc.close()


def test_gh1515_thin_filled_straight_rule_is_not_chart_but_diagonal_is() -> None:
    """A thin filled ``l`` path tracing one straight line is a rule; a thin
    diagonal ``l`` path is chart ink even when its rect is thin."""
    # Straight thin filled line: excluded.
    doc = fitz.open()
    page = doc.new_page()
    shape = page.new_shape()
    shape.draw_line(fitz.Point(RULE_X0, 120.0), fitz.Point(RULE_X1, 120.0))
    shape.finish(color=None, fill=BLACK, closePath=False)
    shape.commit()
    assert _has_filled_rects_or_thick_strokes(page, (RULE_X0, 120.0, RULE_X1, 120.0)) is False
    doc.close()

    # Thin diagonal filled line on the filled-rules page: chart ink.
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    shape = page.new_shape()
    shape.draw_line(fitz.Point(140.0, 200.0), fitz.Point(260.0, 199.0))
    shape.finish(color=None, fill=BLACK, closePath=True)
    shape.commit()
    assert chart_region_bboxes(page) != []
    doc.close()


def test_gh1515_thickness_boundary_pins() -> None:
    """The 1.5pt filled-rule gate is pinned: 1.2pt no chart, 2.0pt chart.

    Both fail if ``_FILLED_RULE_MAX_THICKNESS_PT`` moves to 1.0 (the 1.2pt
    arm would read as chart) or to 10.0 (the 2.0pt arm would read as a rule).
    """
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(90.0, 120.0, 520.0, 121.2), color=None, fill=BLACK)
    assert _has_filled_rects_or_thick_strokes(page, (90.0, 120.0, 520.0, 121.2)) is False
    doc.close()

    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(140.0, 150.0, 200.0, 152.0), color=None, fill=BLACK)
    assert _has_filled_rects_or_thick_strokes(page, (140.0, 150.0, 200.0, 152.0)) is True
    doc.close()


def test_gh1515_pipeline_preserves_thin_spike_chart_region(tmp_path, monkeypatch) -> None:
    """Shipping boundary: ``process(native_only=True)`` keeps the spike chart region."""
    import json

    from socr.core.config import EngineType, PipelineConfig
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf_path = tmp_path / "thin_spikes.pdf"
    doc = fitz.open()
    page = _page_with_filled_table_rules(doc)
    baseline = 300.0
    heights = [40.0 + (i % 6) * 25.0 for i in range(12)]
    for i in range(12):
        x = 100.0 + i * 25.0
        page.draw_rect(
            fitz.Rect(x, baseline - heights[i], x + 1.0, baseline), color=None, fill=BLACK
        )
    assert chart_region_bboxes(page) != []
    doc.save(pdf_path)
    doc.close()

    out_dir = tmp_path / "out"
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_only=True,
            quiet=True,
            judge_backend="heuristic",
        )
    )
    monkeypatch.setattr(pipe, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "")
    pipe.process(pdf_path, out_dir)

    doc_dir = out_dir / "thin_spikes"
    md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "![chart region" in md
    audit = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert any(e.get("kind") == "chart_region_preserved" for e in audit.get("events", []))
