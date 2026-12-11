"""#635 Stage 1: the geometric bar reader, on charts whose counts are known.

Every chart here is DRAWN by the test, so the answer is not an oracle taken
from a document someone read -- it is the number the drawing was made from.
The corpus fixture gets one test of its own at the end, skipped when the file
is absent, and its counts live in ``docs/plans/chart-data/GOLDENS.md``.

The pins are differences, never absolutes measured on one machine: the same
chart at a different page scale, the same reading run twice, the same counts
with and without an acceptance hook.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import fitz
import pytest

from socr.figures.chart_reader import (
    ACCEPT,
    DASHED_STROKE,
    INTEGER,
    NO_OPINION,
    PRESENT,
    PRESENCE_UNRESOLVED,
    REJECT,
    REJECTED,
    UNRESOLVED,
    UNRESOLVED_MARKER,
    UNVERIFIED,
    VERIFIED,
    crop_digest,
    panel_block,
    read_chart_page,
    verify_panel,
)

DOTPLOT_PDF = Path.home() / "Data/socr/fixtures/dotplot/dotplot-p20.pdf"


# ---------------------------------------------------------------------------
# A chart builder: the drawing, from the counts
# ---------------------------------------------------------------------------

SOLID = "September"
DASHED = "June"


def build_chart(
    path: Path,
    solid: list[int] | None,
    dashed: list[int] | None,
    *,
    scale: float = 1.0,
    bins: list[str] | None = None,
    extra_bars: list[tuple[float, float, int]] = (),
    ticks: tuple[int, ...] = (2, 4, 6, 8, 10),
    heading: str = "PANEL A",
    omit_dashed_risers: bool = False,
    dash_width: float | None = None,
    descent_gap: float = 0.0,
    extra_runs: list[tuple[float, float, int]] = (),
    dashed_compound_path: bool = False,
    dashed_curve_at: int | None = None,
    dashed_curve_level: bool = False,
    dashed_swatch_as_curve: bool = False,
    solid_swatch_as_curve: bool = False,
) -> tuple[fitz.Document, list]:
    """Draw a two-series histogram and return ``(doc, [full-page bbox])``.

    The y scale is two units per tick, so an odd count sits exactly between two
    printed ticks -- the case the reader must resolve from the fit rather than
    from a tick it can see. ``extra_bars`` adds raw ``(x0, x1, count)`` bars for
    the overlap cases. ``dashed_compound_path`` draws the ENTIRE staircase
    (every run and riser) as ONE compound path, the way the Fed SEP pages draw
    it (#739) -- PyMuPDF then reports it as one drawing with several ``items``,
    never as several drawings each with one. ``dashed_curve_at`` inserts a
    curve ('c') item after that many runs, standing in for a genuinely
    undecomposable piece the reader must still refuse. ``dashed_curve_level``
    puts that curve's two control points ON the segment's own level instead
    of offset from it, so all four of the curve's points are collinear and
    level -- the #746 case, whose bbox is indistinguishable from an ordinary
    horizontal run by coordinates alone. ``dashed_swatch_as_curve`` draws the
    LEGEND's own dashed swatch (not a series outline) the same degenerate way
    -- the #807 regression, where the swatch naming a whole series vanished
    rather than the series being surfaced as unresolved. ``solid_swatch_as_curve``
    draws that legend swatch as an undashed (solid) curve instead (#1464).
    """
    labels = bins or ["1.0", "2.0", "3.0", "4.0", "5.0"]
    n = len(labels)
    x0, x1 = 100.0 * scale, 400.0 * scale
    base = 400.0 * scale
    unit = 10.0 * scale  # points per participant; ticks are every 2 units
    bin_w = 50.0 * scale
    bin_x0 = 110.0 * scale
    centres = [bin_x0 + bin_w * (i + 0.5) for i in range(n)]

    doc = fitz.open()
    page = doc.new_page(width=612 * scale, height=792 * scale)

    # Frame: the axis the bars rest on, plus a tick ladder attached to it.
    page.draw_line(fitz.Point(x0, base), fitz.Point(x1, base), width=0.4 * scale)
    for value in ticks:
        y = base - value * unit
        page.draw_line(fitz.Point(x0, y), fitz.Point(x0 + 10 * scale, y), width=0.4 * scale)
        page.insert_text(fitz.Point(x1 + 5 * scale, y + 2 * scale), str(value), fontsize=5 * scale)

    # x bin labels, printed below the axis and centred on their bins.
    for centre, label in zip(centres, labels, strict=True):
        width = len(label) * 1.4 * scale
        page.insert_text(fitz.Point(centre - width, base + 10 * scale), label, fontsize=5 * scale)

    # Panel heading, drawn inside the plot and above the highest tick.
    page.insert_text(fitz.Point(x0 + 15 * scale, base - 104 * scale), heading, fontsize=6 * scale)

    # Legend: a filled swatch and a dashed swatch, each named by the text set
    # beside it. Both sit clear of every bin's printed label centre.
    sw_x0, sw_x1 = x0 + 195 * scale, x0 + 203 * scale
    sy = base - 100 * scale
    page.draw_rect(
        fitz.Rect(sw_x0, sy - 2 * scale, sw_x1, sy + 2 * scale),
        color=(0, 0, 0),
        fill=(0.4, 0.6, 0.8),
        width=0.3 * scale,
    )
    page.insert_text(fitz.Point(sw_x1 + 4 * scale, sy + 1.5 * scale), SOLID, fontsize=5 * scale)
    dy = base - 90 * scale
    if dashed_swatch_as_curve or solid_swatch_as_curve:
        # Same swatch position, drawn as a 'c' item: dashed collinear (#807)
        # or solid curved (#1464).
        shape = page.new_shape()
        offset = 0.0 if dashed_swatch_as_curve else 2 * scale
        c1 = fitz.Point((sw_x0 + sw_x1) / 2, dy - offset)
        c2 = fitz.Point((sw_x0 + sw_x1) / 2, dy + offset)
        shape.draw_bezier(fitz.Point(sw_x0, dy), c1, c2, fitz.Point(sw_x1, dy))
        finish_kw: dict = {"width": 3 * scale, "color": (0, 0.4, 0.7), "closePath": False}
        if dashed_swatch_as_curve:
            finish_kw["dashes"] = "[2 2] 0"
        shape.finish(**finish_kw)
        shape.commit()
    else:
        page.draw_line(
            fitz.Point(sw_x0, dy),
            fitz.Point(sw_x1, dy),
            width=3 * scale,
            dashes="[2 2] 0",
            color=(0, 0.4, 0.7),
        )
    page.insert_text(fitz.Point(sw_x1 + 4 * scale, dy + 1.5 * scale), DASHED, fontsize=5 * scale)

    if solid is not None:
        for i, count in enumerate(solid):
            if count <= 0:
                continue
            left = centres[i] - bin_w * 0.4
            right = centres[i] + bin_w * 0.4
            page.draw_rect(
                fitz.Rect(left, base - count * unit, right, base),
                color=(0, 0, 0),
                fill=(0.4, 0.6, 0.8),
                width=0.3 * scale,
            )
    for bx0, bx1, count in extra_bars:
        page.draw_rect(
            fitz.Rect(bx0 * scale, base - count * unit, bx1 * scale, base),
            color=(0, 0, 0),
            fill=(0.4, 0.6, 0.8),
            width=0.3 * scale,
        )

    dash = {
        "width": dash_width if dash_width is not None else 1.5 * scale,
        "dashes": "[2 2] 0",
        "color": (0, 0.4, 0.7),
    }
    if dashed is not None:
        edges = [bin_x0 + bin_w * i for i in range(n + 1)]
        levels = [base - c * unit for c in dashed]
        prev = base
        shape = page.new_shape() if dashed_compound_path else None
        seg_count = 0

        def riser_end(y: float) -> float:
            # ``descent_gap`` stops a descent short of the axis, which is how a
            # test says "the outline nearly reached the axis" without moving a
            # single level.
            return base - descent_gap if y == base else y

        def draw_seg(p1: fitz.Point, p2: fitz.Point) -> None:
            # Every run and riser of one outline, as separate ``page.draw_line``
            # calls, is several drawings each with one item -- and that was
            # never the shape the Fed SEP pages ship (#739). ``shape`` collects
            # every segment under ONE drawing's ``items`` instead, so a test
            # asking for ``dashed_compound_path`` exercises the actual defect.
            nonlocal seg_count
            if shape is None:
                page.draw_line(p1, p2, **dash)
                return
            if dashed_curve_at is not None and seg_count == dashed_curve_at:
                offset = 0.0 if dashed_curve_level else 5 * scale
                mid = fitz.Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2 - offset)
                shape.draw_bezier(p1, mid, mid, p2)
            else:
                shape.draw_line(p1, p2)
            seg_count += 1

        for i, level in enumerate(levels):
            if level != prev and not omit_dashed_risers:
                ends = (riser_end(level), riser_end(prev))
                draw_seg(fitz.Point(edges[i], min(*ends)), fitz.Point(edges[i], max(*ends)))
            if level != base:
                draw_seg(fitz.Point(edges[i], level), fitz.Point(edges[i + 1], level))
            prev = level
        if prev != base and not omit_dashed_risers:
            ends = (riser_end(prev), riser_end(base))
            draw_seg(fitz.Point(edges[n], min(*ends)), fitz.Point(edges[n], max(*ends)))
        if shape is not None:
            # closePath=False: a staircase outline is not a loop, and letting
            # Shape close it back to its start point would append a bogus
            # extra segment no page actually draws.
            shape.finish(**dash, closePath=False)
            shape.commit()
    for rx0, rx1, count in extra_runs:
        page.draw_line(
            fitz.Point(rx0 * scale, base - count * unit),
            fitz.Point(rx1 * scale, base - count * unit),
            **dash,
        )

    doc.save(str(path))
    reopened = fitz.open(str(path))
    return reopened, [reopened[0].rect]


#: One filled bar, over the first bin, in the solid series' own style.
#:
#: ``read_bins`` refuses a panel where no bar stands on the axis, because the
#: only tests available without one ask where a row is printed and never
#: whether the row IS the labels -- four rounds of the #735 review each found a
#: page that satisfied such a test with a caption (see that module's docstring).
#: A drawing whose point is the DASHED series therefore has to put something on
#: the axis for the bin labels to be corroborated by. It is scaffolding: no
#: test below is ABOUT its count, though one asserts it -- the straddling-bar
#: test compares the whole panel's total against ``sum(WITNESS)`` to show the
#: ambiguous bar contributed nothing. Where the drawing's point is that nothing
#: rests on the axis it is deliberately absent and the panel is expected to
#: refuse.
WITNESS = [2, 0, 0, 0, 0]


def counts(panel, name: str) -> list[str]:
    for s in panel.series:
        if s.name == name:
            return [c.rendered for c in s.cells]
    raise AssertionError(f"no series {name!r} in {[s.name for s in panel.series]}")


def read_one(tmp_path: Path, solid, dashed, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc, bboxes = build_chart(tmp_path / "c.pdf", solid, dashed, **kw)
    reading = read_chart_page(doc[0], bboxes, page_num=1)
    assert 1 in reading.panels, reading.refusals.get(1)
    return reading.panels[1]


# ---------------------------------------------------------------------------
# The counts themselves
# ---------------------------------------------------------------------------


def test_two_series_read_back_the_counts_they_were_drawn_from(tmp_path: Path) -> None:
    panel = read_one(tmp_path, [0, 4, 2, 0, 1], [1, 3, 3, 2, 0])
    assert counts(panel, SOLID) == ["0", "4", "2", "0", "1"]
    assert counts(panel, DASHED) == ["1", "3", "3", "2", "0"]
    assert panel.label == "PANEL A"
    assert [b.label for b in panel.bins] == ["1.0", "2.0", "3.0", "4.0", "5.0"]


def test_odd_counts_between_printed_ticks_resolve(tmp_path: Path) -> None:
    """Every tick is even; an odd bar's top falls between two of them."""
    panel = read_one(tmp_path, [1, 3, 5, 7, 9], [9, 7, 5, 3, 1])
    assert counts(panel, SOLID) == ["1", "3", "5", "7", "9"]
    assert counts(panel, DASHED) == ["9", "7", "5", "3", "1"]


def test_an_empty_bin_is_zero_and_says_what_observed_it(tmp_path: Path) -> None:
    panel = read_one(tmp_path, [3, 0, 3, 0, 3], [0, 2, 0, 2, 0])
    assert counts(panel, SOLID) == ["3", "0", "3", "0", "3"]
    assert counts(panel, DASHED) == ["0", "2", "0", "2", "0"]
    zeros = [c for s in panel.series for c in s.cells if c.status == INTEGER and c.count == 0]
    assert zeros, "no zero was read"
    assert all(c.empty_bin_observed for c in zeros), "a zero was emitted without an observation"


def test_a_series_with_no_marks_is_unresolved_never_a_row_of_zeros(tmp_path: Path) -> None:
    """The 2021 case. Absent and all-zero are not distinguishable here."""
    panel = read_one(tmp_path, [1, 2, 3, 2, 1], None)
    named = {s.name: s for s in panel.series}
    assert named[SOLID].presence == PRESENT
    assert named[DASHED].presence == PRESENCE_UNRESOLVED
    assert named[DASHED].cells == (), "an undrawn series was given cells"
    body = panel_block(verify_panel(panel, "k", None))
    assert DASHED not in body.split("| Series |")[1], "an undrawn series got a table row"
    assert "unresolved" in body


def test_two_bars_in_one_bin_are_unresolved_not_summed(tmp_path: Path) -> None:
    panel = read_one(
        tmp_path,
        [0, 4, 0, 0, 0],
        None,
        extra_bars=[(165.0, 195.0, 3)],
    )
    assert counts(panel, SOLID)[1] == UNRESOLVED_MARKER
    cell = [c for c in panel.series[0].cells if c.bin_label == "2.0"][0]
    assert cell.status == UNRESOLVED and cell.count is None


def test_a_bar_owning_no_bin_makes_the_bins_it_touches_unresolved(tmp_path: Path) -> None:
    """A bar straddling a boundary covers no label centre; nothing is guessed.

    The straddling bar corroborates no row, so the panel needs ``WITNESS`` on
    the axis to have bins at all; the guard being pinned is what happens to the
    straddling bar, which is untouched by it.
    """
    panel = read_one(tmp_path, WITNESS, None, extra_bars=[(205.0, 215.0, 5)])
    rendered = counts(panel, SOLID)
    assert UNRESOLVED_MARKER in rendered, rendered
    assert "5" not in rendered, "an unplaceable bar was still assigned a bin"


# ---------------------------------------------------------------------------
# The reading does not depend on how it is rendered
# ---------------------------------------------------------------------------


def test_page_scale_does_not_move_a_count(tmp_path: Path) -> None:
    small = read_one(tmp_path / "a", [1, 4, 0, 7, 2], [2, 2, 5, 0, 1])
    big = read_one(tmp_path / "b", [1, 4, 0, 7, 2], [2, 2, 5, 0, 1], scale=1.7)
    assert counts(small, SOLID) == counts(big, SOLID)
    assert counts(small, DASHED) == counts(big, DASHED)
    assert small.calibration.points_per_unit != big.calibration.points_per_unit


def test_crop_dpi_changes_provenance_and_not_one_count(tmp_path: Path) -> None:
    doc, bboxes = build_chart(tmp_path / "c.pdf", [2, 0, 6, 1, 0], [1, 1, 4, 0, 0])
    page = doc[0]
    low = {1: crop_digest(page, bboxes[0], 72)}
    high = {1: crop_digest(page, bboxes[0], 216)}
    a = read_chart_page(page, bboxes, page_num=1, crop_digests=low).panels[1]
    b = read_chart_page(page, bboxes, page_num=1, crop_digests=high).panels[1]
    assert counts(a, SOLID) == counts(b, SOLID) == ["2", "0", "6", "1", "0"]
    assert counts(a, DASHED) == counts(b, DASHED) == ["1", "1", "4", "0", "0"]
    assert a.crop_dpi == 72 and b.crop_dpi == 216
    assert a.crop_sha256 and b.crop_sha256 and a.crop_sha256 != b.crop_sha256


def test_reading_the_same_page_twice_is_byte_identical(tmp_path: Path) -> None:
    doc, bboxes = build_chart(tmp_path / "c.pdf", [3, 0, 1, 5, 0], [0, 2, 2, 4, 1])
    first = panel_block(
        verify_panel(read_chart_page(doc[0], bboxes, page_num=1).panels[1], "k", None)
    )
    second = panel_block(
        verify_panel(read_chart_page(doc[0], bboxes, page_num=1).panels[1], "k", None)
    )
    assert first == second
    assert hashlib.sha256(first.encode()).hexdigest() == hashlib.sha256(second.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Acceptance: the totals live in the caller
# ---------------------------------------------------------------------------


def test_without_a_hook_the_derivation_is_published_unverified(tmp_path: Path) -> None:
    panel = verify_panel(read_one(tmp_path, [1, 2, 3, 0, 0], None), "survey", None)
    assert panel.verification == UNVERIFIED
    body = panel_block(panel)
    assert "UNVERIFIED" in body
    assert "| 1 | 2 | 3 | 0 | 0 |" in body


def test_an_accepting_hook_marks_the_derivation_verified(tmp_path: Path) -> None:
    seen: list[tuple] = []

    def hook(survey: str, horizon: str, payload: dict) -> str:
        seen.append((survey, horizon, payload))
        return ACCEPT if sum(payload[SOLID].values()) == 6 else REJECT

    panel = verify_panel(read_one(tmp_path, [1, 2, 3, 0, 0], None), "survey-2018", hook)
    assert panel.verification == VERIFIED
    assert seen == [
        ("survey-2018", "PANEL A", {SOLID: {"1.0": 1, "2.0": 2, "3.0": 3, "4.0": 0, "5.0": 0}})
    ]
    assert "| 1 | 2 | 3 | 0 | 0 |" in panel_block(panel)


def test_a_rejecting_hook_withholds_the_counts_and_keeps_the_image(tmp_path: Path) -> None:
    panel = verify_panel(read_one(tmp_path, [1, 2, 3, 0, 0], None), "s", lambda *_a: REJECT)
    assert panel.verification == REJECTED
    body = panel_block(panel)
    assert "REJECTED" in body
    assert "| Series |" not in body, "a rejected derivation still published its counts"
    assert "preserved" in body, "rejecting the derivation rejected the image"


def test_a_hook_with_no_opinion_leaves_the_derivation_unverified(tmp_path: Path) -> None:
    panel = verify_panel(read_one(tmp_path, [1, 0, 0, 0, 0], None), "s", lambda *_a: NO_OPINION)
    assert panel.verification == UNVERIFIED


def test_a_hook_that_raises_never_takes_the_reading_with_it(tmp_path: Path) -> None:
    def boom(*_a):
        raise RuntimeError("caller bug")

    panel = verify_panel(read_one(tmp_path, [1, 0, 0, 0, 0], None), "s", boom)
    assert panel.verification == UNVERIFIED
    assert "RuntimeError" in panel.verification_detail
    assert "| 1 | 0 | 0 | 0 | 0 |" in panel_block(panel)


def test_a_wrong_total_hook_cannot_change_a_single_count(tmp_path: Path) -> None:
    """Pin the DIFFERENCE: the same reading, three verdicts, one set of counts."""
    plain = read_one(tmp_path, [2, 2, 2, 0, 0], None)
    verdicts = [
        verify_panel(plain, "s", None),
        verify_panel(plain, "s", lambda *_a: ACCEPT),
        verify_panel(plain, "s", lambda *_a: REJECT),
    ]
    assert {v.verification for v in verdicts} == {UNVERIFIED, VERIFIED, REJECTED}
    assert {tuple(counts(v, SOLID)) for v in verdicts} == {("2", "2", "2", "0", "0")}


# ---------------------------------------------------------------------------
# Refusals are outcomes, not errors
# ---------------------------------------------------------------------------


def test_a_page_with_no_drawings_is_refused_not_read(tmp_path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(fitz.Point(100, 100), "a scan would look like nothing to this reader")
    reading = read_chart_page(page, [page.rect], page_num=1)
    assert reading.panels == {}
    assert "raster" in reading.refusals[1]


def test_a_chart_with_no_legend_binds_no_series(tmp_path: Path) -> None:
    doc, bboxes = build_chart(tmp_path / "c.pdf", [1, 2, 3, 0, 0], None)
    page = doc[0]
    stripped = fitz.open()
    out = stripped.new_page(width=page.rect.width, height=page.rect.height)
    out.show_pdf_page(out.rect, doc, 0, clip=fitz.Rect(0, 320, page.rect.x1, page.rect.y1))
    reading = read_chart_page(stripped[0], [stripped[0].rect], page_num=1)
    assert reading.panels == {}, "a legend-less chart was read anyway"
    assert "legend" in reading.refusals[1], reading.refusals


# ---------------------------------------------------------------------------
# The corpus page
# ---------------------------------------------------------------------------

DOTPLOT_EXPECTED = {
    "2018": {
        "September projections": [0, 4, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "June projections": [2, 5, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    },
    "2019": {
        "September projections": [0, 1, 1, 1, 4, 4, 4, 1, 0, 0, 0, 0, 0],
        "June projections": [1, 1, 0, 1, 4, 4, 3, 1, 0, 0, 0, 0, 0],
    },
    "2020": {
        "September projections": [0, 1, 0, 1, 1, 4, 2, 6, 1, 0, 0, 0, 0],
        "June projections": [1, 0, 0, 2, 0, 2, 5, 3, 0, 2, 0, 0, 0],
    },
    "2021": {"September projections": [0, 1, 0, 1, 4, 1, 5, 2, 1, 1, 0, 0, 0]},
    "Longer run": {
        "September projections": [0, 0, 3, 4, 6, 1, 1, 0, 0, 0, 0, 0, 0],
        "June projections": [0, 1, 1, 5, 5, 1, 1, 0, 0, 0, 0, 0, 0],
    },
}


@pytest.mark.skipif(not DOTPLOT_PDF.exists(), reason="dotplot corpus fixture is not present")
def test_dotplot_fixture_five_panels() -> None:
    """The corpus page, against docs/plans/chart-data/GOLDENS.md.

    Machine-read and awaiting human annotation; the goldens file writes each
    bar's top out against the printed ticks so the annotation can be made
    without this code.
    """
    from socr.tables.reconstruct import chart_region_bboxes

    doc = fitz.open(str(DOTPLOT_PDF))
    page = doc[0]
    bboxes = chart_region_bboxes(page)
    reading = read_chart_page(page, bboxes, page_num=20)
    assert reading.refusals == {}, reading.refusals
    assert len(reading.panels) == 5

    got = {}
    for idx in sorted(reading.panels):
        panel = reading.panels[idx]
        assert [b.label for b in panel.bins][0] == "1.88-2.12"
        assert len(panel.bins) == 13
        got[panel.label] = {
            s.name: [c.count for c in s.cells] for s in panel.series if s.presence == PRESENT
        }
    assert got == DOTPLOT_EXPECTED

    absent = [
        s for p in reading.panels.values() for s in p.series if s.presence == PRESENCE_UNRESOLVED
    ]
    assert len(absent) == 1 and absent[0].name == "June projections"
    assert reading.panels[4].label == "2021"


@pytest.mark.skipif(not DOTPLOT_PDF.exists(), reason="dotplot corpus fixture is not present")
def test_dotplot_calibration_supports_every_integer_uniquely() -> None:
    from socr.tables.reconstruct import chart_region_bboxes

    doc = fitz.open(str(DOTPLOT_PDF))
    page = doc[0]
    reading = read_chart_page(page, chart_region_bboxes(page), page_num=20)
    for panel in reading.panels.values():
        cal = panel.calibration
        assert cal.checked_ticks == 9
        assert cal.residual < cal.half_count_points
        for s in panel.series:
            for c in s.cells:
                if c.status != INTEGER or c.top_y is None:
                    continue
                lo, hi = c.interval
                assert lo <= c.count <= hi
                assert hi - lo < 1.0, "an interval wide enough for two integers was resolved"


# ---------------------------------------------------------------------------
# The pipeline: what a reader of the document actually gets
# ---------------------------------------------------------------------------


def _pipeline_helpers():
    import test_gh635_chart_table_skeletons as stage0

    return stage0


def _readable_chart_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "chart.pdf"
    doc, _b = build_chart(pdf, [0, 4, 2, 0, 1], [1, 3, 3, 2, 0])
    doc.close()
    return pdf


CANDIDATE = (
    "Preamble sentence unique alpha\n\n"
    "### PANEL A\n\n"
    "| Percent range | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |\n"
    "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    "| **Participants** |  |  |  |  |  |\n"
)


def test_the_pipeline_ships_the_counts_where_the_empty_grid_stood(tmp_path: Path) -> None:
    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    _pipe, state, result = stage0._run(pdf, tmp_path / "out", CANDIDATE)
    body = result.pages[0].text or ""

    assert "| September | 0 | 4 | 2 | 0 | 1 |" in body, body
    assert "| June | 1 | 3 | 3 | 2 | 0 |" in body, body
    assert "**Participants**" not in body, "the empty grid still ships"
    assert "counts not extracted" not in body, "Stage 0's note shipped over a real reading"
    assert "chart_region_p1_1.png" in body, "the crop was dropped"

    from socr.figures.chart_reader import CHART_DERIVATION

    events = [e for e in state.events if e.kind == CHART_DERIVATION]
    assert len(events) == 1
    data = events[0].data
    for key in (
        "reader_version",
        "crop_sha256",
        "crop_dpi",
        "crop_clip",
        "calibration",
        "bins",
        "series",
        "verification",
        "source_checksum",
    ):
        assert key in data, key
    assert data["calibration"]["tick_pairs"], "no calibration tick pair was persisted"
    cell = data["series"][0]["cells"][1]
    assert cell["interval"] and cell["bar_bbox"] and cell["top_y"] is not None
    assert state.pages[1].chart_derivations == 1


def test_the_derivation_is_surfaced_on_the_page_and_the_cli(tmp_path: Path) -> None:
    import json as _json
    from unittest.mock import MagicMock, patch

    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline import orchestrator as orch
    from socr.pipeline.orchestrator import UnifiedPipeline

    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    out_dir = tmp_path / "out"
    pipeline = stage0._make_pipeline()
    pipeline.config.quiet = False
    state = stage0._make_state(pdf, "Preamble sentence unique alpha")
    pipeline._last_assessment = state._last_assessment
    printed = MagicMock()
    with (
        patch.object(orch, "console", printed),
        patch(
            "socr.pipeline.orchestrator.route_page",
            return_value=stage0._accepted_decision(CANDIDATE),
        ),
        patch.object(
            UnifiedPipeline, "_available_engines_for_agentic", return_value=[PROFILE_QWEN_LOCAL]
        ),
        patch.object(UnifiedPipeline, "_resolve_judge_model", return_value=""),
    ):
        pipeline._phase_agentic(state, out_dir)
        pipeline._phase_assemble(state, out_dir)

    sidecar = _json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
    notes = " ".join((sidecar.get("winning_output") or {}).get("audit_notes") or [])
    assert "READ from the page's own vector geometry" in notes

    said = [line for line in stage0._cli_lines(printed) if "chart derivation(s)" in line]
    assert said, stage0._cli_lines(printed)
    assert "1 chart derivation(s)" in said[0]
    assert "0 verified / 1 unverified / 0 rejected" in said[0]
    assert "UNRESOLVED" in said[0]


def test_a_second_assembly_reproduces_the_same_bytes(tmp_path: Path) -> None:
    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    _p1, _s1, first = stage0._run(pdf, tmp_path / "a", CANDIDATE)
    _p2, _s2, second = stage0._run(pdf, tmp_path / "b", CANDIDATE)
    assert (first.pages[0].text or "") == (second.pages[0].text or "")


def test_the_derivation_provenance_survives_a_resume(tmp_path: Path) -> None:
    import json

    from socr.core.result import PageOutput
    from socr.figures.chart_reader import CHART_DERIVATION

    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    out_dir = tmp_path / "out"
    pipeline, state, _result = stage0._run(pdf, out_dir, CANDIDATE)
    before = [e for e in state.events if e.kind == CHART_DERIVATION]
    assert len(before) == 1

    meta = json.loads(next(out_dir.rglob("pages/00001.json")).read_text())
    restored = stage0._make_state(pdf, "Preamble sentence unique alpha")
    page_out = PageOutput.from_dict(meta["winning_output"])
    pipeline._restore_terminal_page_state(restored, 1, page_out, out_dir)

    after = [e for e in restored.events if e.kind == CHART_DERIVATION]
    assert len(after) == 1
    assert after[0].data["series"] == before[0].data["series"]
    assert after[0].data["calibration"] == before[0].data["calibration"]
    assert restored.pages[1].chart_derivations == 1


def test_a_rejecting_hook_publishes_no_counts_through_the_pipeline(tmp_path: Path) -> None:
    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    plain = stage0._run(pdf, tmp_path / "a", CANDIDATE)[2].pages[0].text or ""

    pipeline = stage0._make_pipeline()
    pipeline.config.chart_constraint_hook = lambda *_a: REJECT
    state = stage0._make_state(pdf, "Preamble sentence unique alpha")
    pipeline._last_assessment = state._last_assessment
    from unittest.mock import patch

    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline.orchestrator import UnifiedPipeline

    with (
        patch(
            "socr.pipeline.orchestrator.route_page",
            return_value=stage0._accepted_decision(CANDIDATE),
        ),
        patch.object(
            UnifiedPipeline, "_available_engines_for_agentic", return_value=[PROFILE_QWEN_LOCAL]
        ),
        patch.object(UnifiedPipeline, "_resolve_judge_model", return_value=""),
    ):
        pipeline._phase_agentic(state, tmp_path / "b")
        rejected = (pipeline._phase_assemble(state, tmp_path / "b").pages[0].text) or ""

    assert "| September | 0 | 4 | 2 | 0 | 1 |" in plain
    assert "| September |" not in rejected, "a rejected derivation published its counts"
    assert "REJECTED" in rejected
    assert "chart_region_p1_1.png" in rejected, "rejecting the derivation dropped the image"


def test_the_recorded_crop_digest_names_the_file_the_pipeline_writes(tmp_path: Path) -> None:
    """Provenance must name the crop that ships, not one it rendered privately."""
    import hashlib as _hashlib

    from socr.figures.extractor import RENDER_DPI
    from socr.tables.reconstruct import chart_region_bboxes

    stage0 = _pipeline_helpers()
    pdf = _readable_chart_pdf(tmp_path)
    doc = fitz.open(str(pdf))
    bboxes = chart_region_bboxes(doc[0])
    assert bboxes, "the synthetic chart was not detected as a region"
    recorded, dpi, _clip = crop_digest(doc[0], bboxes[0], RENDER_DPI)
    assert recorded and dpi == RENDER_DPI

    pipeline = stage0._make_pipeline()
    assets = pipeline._render_chart_region_crops(pdf, 1, bboxes, tmp_path / "figures")
    assert assets and assets[0].rendered, assets
    on_disk = (tmp_path / "figures" / assets[0].filename).read_bytes()
    assert _hashlib.sha256(on_disk).hexdigest() == recorded


# ---------------------------------------------------------------------------
# Round 2: the four findings of the adversarial review at f3dbf60
# ---------------------------------------------------------------------------

# Bin geometry of ``build_chart`` at scale 1: bins start at x=110 and are 50pt
# wide, so their printed label centres are 135, 185, 235, 285, 335.
_CENTRES = [110.0 + 50.0 * (i + 0.5) for i in range(5)]


def test_a_bar_covering_two_bin_centres_is_refused_not_published_in_both(tmp_path: Path) -> None:
    """A histogram bar spans one bin. Owning two is an evidence failure.

    The DIFFERENCE is the bar's width and nothing else -- same builder, same
    height, same process. Narrow enough to cover one printed label centre, the
    count is published once. Wide enough to cover two, the reader must refuse
    both bins rather than state the same height twice and invent the second
    seven participants.
    """
    narrow = read_one(
        tmp_path / "narrow",
        WITNESS,
        None,
        extra_bars=[(_CENTRES[1] - 20.0, _CENTRES[1] + 20.0, 7)],
    )
    wide = read_one(
        tmp_path / "wide",
        WITNESS,
        None,
        extra_bars=[(_CENTRES[1] - 20.0, _CENTRES[2] + 20.0, 7)],
    )
    got_narrow = counts(narrow, SOLID)
    got_wide = counts(wide, SOLID)

    assert got_narrow[1] == "7", got_narrow
    assert got_narrow[2] == "0", got_narrow
    assert got_wide[1] == "UNRESOLVED", got_wide
    assert got_wide[2] == "UNRESOLVED", got_wide

    def total(panel) -> int:
        return sum(
            c.count or 0 for series in panel.series for c in series.cells if series.name == SOLID
        )

    # Both panels publish the witness; only the narrow one publishes the bar.
    assert total(narrow) - total(wide) == 7, (total(narrow), total(wide))
    assert total(wide) == sum(WITNESS), "a bar of ambiguous bin contributed a count"
    said = [
        c.detail
        for series in wide.series
        if series.name == SOLID
        for c in series.cells
        if c.status != INTEGER
    ]
    assert said and all("does not cover exactly one bin" in d for d in said), said


def test_a_staircase_that_never_descends_is_not_a_drawn_zero(tmp_path: Path) -> None:
    """A gap in the outline and an outline drawn down to the axis differ.

    Same levels, same bins, same process: the DIFFERENCE is whether the page
    draws the risers. With them, the uncovered bin between two levels is the
    axis and the reader says so. Without them, the outline may simply have
    stopped being drawn, and "it ended" and "it fell to zero" are the same
    picture -- so the bin is UNRESOLVED, not a fabricated zero.
    """
    levels = [4, 0, 4, 0, 0]
    drawn = read_one(tmp_path / "drawn", WITNESS, levels)
    gapped = read_one(tmp_path / "gapped", WITNESS, levels, omit_dashed_risers=True)
    got_drawn = counts(drawn, DASHED)
    got_gapped = counts(gapped, DASHED)

    assert got_drawn[0] == "4" and got_drawn[2] == "4", got_drawn
    assert got_drawn[1] == "0", got_drawn
    assert got_gapped[1] == "UNRESOLVED", got_gapped
    assert got_gapped[0] == "4" and got_gapped[2] == "4", got_gapped

    zero = [c for s in drawn.series if s.name == DASHED for c in s.cells][1]
    assert "descending to the axis" in zero.detail, zero.detail
    refused = [c for s in gapped.series if s.name == DASHED for c in s.cells][1]
    assert "no riser of the outline is drawn descending to the axis" in refused.detail
    assert "1.0" in refused.detail and "3.0" in refused.detail, refused.detail
    assert "every riser" not in refused.detail, "a check that did not run is still claimed"


def test_a_riser_that_joins_the_wrong_levels_still_refuses_the_series(tmp_path: Path) -> None:
    """Control for the test above: the existing riser check is still live."""
    doc, bboxes = build_chart(tmp_path / "broken.pdf", WITNESS, [4, 0, 4, 0, 0])
    page = doc[0]
    page.draw_line(
        fitz.Point(160.0, 340.0),
        fitz.Point(160.0, 310.0),
        width=1.5,
        dashes="[2 2] 0",
        color=(0, 0.4, 0.7),
    )
    out = tmp_path / "broken2.pdf"
    doc.save(str(out))
    reopened = fitz.open(str(out))
    reading = read_chart_page(reopened[0], [reopened[0].rect], page_num=1)
    got = counts(reading.panels[1], DASHED)
    assert set(got) == {"UNRESOLVED"}, got


def test_page_marks_emits_one_mark_per_item_not_per_drawing(tmp_path: Path) -> None:
    """#739: a compound path is several items under ONE ``get_drawings()`` entry.

    The Fed SEP pages draw a whole staircase this way -- nine path items under
    one bounding rect that is neither a run nor a riser. ``page_marks`` must
    decompose it back into one :class:`Mark` per item, each carrying the
    parent drawing's own ``width`` and ``dashed`` down with it.
    """
    from socr.figures.chart_reader import page_marks

    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    shape = page.new_shape()
    shape.draw_line(fitz.Point(10, 50), fitz.Point(40, 50))  # run
    shape.draw_line(fitz.Point(40, 50), fitz.Point(40, 30))  # riser
    shape.draw_line(fitz.Point(40, 30), fitz.Point(70, 30))  # run
    shape.finish(width=1.5, dashes="[2 2] 0", color=(0, 0.4, 0.7), closePath=False)
    shape.commit()
    doc.save(str(tmp_path / "compound.pdf"))
    reopened = fitz.open(str(tmp_path / "compound.pdf"))
    drawings = reopened[0].get_drawings()
    assert len(drawings) == 1, "the fixture is one compound path, not three drawings"

    marks = page_marks(reopened[0])
    assert len(marks) == 3, "one Mark per item, not one Mark for the whole path"
    assert all(m.dashed and m.width == 1.5 for m in marks), (
        "width and dashed live on the drawing, not the item -- every mark cut "
        "from it must still carry them"
    )
    runs = [m for m in marks if m.horizontal]
    risers = [m for m in marks if m.vertical and not m.horizontal]
    assert len(runs) == 2 and len(risers) == 1, (marks,)
    assert (runs[0].x0, runs[0].x1) == (10.0, 40.0)
    assert (risers[0].y0, risers[0].y1) == (30.0, 50.0)


def test_a_compound_staircase_path_now_resolves(tmp_path: Path) -> None:
    """The regression this ticket exists for.

    Drawn as ONE compound path (``dashed_compound_path``), the way the Fed SEP
    pages draw a staircase, the outline used to arrive as a single bounding
    box neither horizontal nor vertical and ``read_dashed_series`` refused the
    whole series. Decomposed per item, the same drawing resolves.
    """
    panel = read_one(tmp_path, WITNESS, [4, 0, 4, 0, 0], dashed_compound_path=True, dash_width=1.5)
    assert counts(panel, DASHED) == ["4", "0", "4", "0", "0"]


def test_a_curve_inside_a_compound_path_still_refuses(tmp_path: Path) -> None:
    """What must NOT change: a genuinely undecomposable piece still refuses.

    Decomposing a compound path into its own items must not turn a curve into
    a run or a riser it never was -- only a SYNTHETIC fixture can exercise
    this once #739 lands, because no corpus page has any curve or diagonal
    item left to refuse (see the brief: 0 diagonals, 0 curves measured).
    """
    doc, bboxes = build_chart(
        tmp_path / "curved.pdf",
        WITNESS,
        [4, 0, 4, 0, 0],
        dashed_compound_path=True,
        dashed_curve_at=1,
    )
    reading = read_chart_page(doc[0], bboxes, page_num=1)
    got = counts(reading.panels[1], DASHED)
    assert set(got) == {"UNRESOLVED"}, got
    detail = next(s for s in reading.panels[1].series if s.name == DASHED).detail
    assert "cannot decompose" in detail


def test_a_collinear_level_curve_still_refuses(tmp_path: Path) -> None:
    """#746: a curve whose four control points are themselves level.

    ``_item_bbox`` bounds a curve by all four control points, so an ordinary
    curve -- endpoints level, control points off the level -- already yields a
    bbox with real height and refuses. But nothing stopped a curve whose
    control points are ALSO collinear and level from producing a zero-height
    bbox indistinguishable from an ordinary horizontal run: the operator said
    curve, and the reader must still refuse it, not read a run from geometry
    the page never drew as one.
    """
    doc, bboxes = build_chart(
        tmp_path / "curved-level.pdf",
        WITNESS,
        [4, 0, 4, 0, 0],
        dashed_compound_path=True,
        dashed_curve_at=1,
        dashed_curve_level=True,
    )
    reading = read_chart_page(doc[0], bboxes, page_num=1)
    got = counts(reading.panels[1], DASHED)
    assert set(got) == {"UNRESOLVED"}, got
    detail = next(s for s in reading.panels[1].series if s.name == DASHED).detail
    assert "cannot decompose" in detail


def test_a_plain_run_still_reads(tmp_path: Path) -> None:
    """What must NOT change in the other direction: a plain 'l' run still reads.

    A guard broad enough to refuse every curve must not become a guard that
    refuses horizontals in general -- an ordinary dashed staircase, drawn with
    no curve item at all, must still read its counts.
    """
    panel = read_one(tmp_path, WITNESS, [4, 0, 4, 0, 0], dashed_compound_path=True)
    assert counts(panel, DASHED) == ["4", "0", "4", "0", "0"]


def _assert_unresolved_legend_swatch(panel, unresolved_name: str) -> None:
    """Assert the readable solid series stays PRESENT while *unresolved_name* is surfaced."""
    solid = next(s for s in panel.series if s.name == SOLID)
    assert solid.presence == PRESENT

    target = next((s for s in panel.series if s.name == unresolved_name), None)
    assert target is not None, f"{unresolved_name!r} vanished instead of being surfaced"
    assert target.presence == PRESENCE_UNRESOLVED
    assert target.style == ""
    assert target.style != DASHED_STROKE
    assert target.detail

    dumped = panel.to_dict()
    dumped_names = {s["name"]: s for s in dumped["series"]}
    assert unresolved_name in dumped_names, "unresolved series missing from to_dict() output"
    assert dumped_names[unresolved_name]["presence"] == PRESENCE_UNRESOLVED
    assert dumped_names[unresolved_name]["style"] == ""

    md = panel_block(panel)
    assert unresolved_name in md
    assert PRESENCE_UNRESOLVED in md


def test_an_unresolvable_legend_swatch_surfaces_instead_of_vanishing(tmp_path: Path) -> None:
    """#807: refusing a curve swatch must not make its whole series vanish.

    The #746 guard refuses a mark whose OWN geometry is a curve. Applied to
    the legend, that includes the swatch itself: if the dashed series is
    named by a swatch drawn as a collinear, level curve, ``read_legend`` can
    no longer classify it as a dashed run and, before this fix, dropped it
    outright -- no ``LegendEntry``, so ``read_dashed_series`` was never
    called, so the panel published no row and no refusal for it at all. That
    is worse than the original bug: it is silent content loss, not a wrong
    count. The series must be SEEN as unresolved, in both the published
    markdown and the JSON-serializable reading -- never simply absent.
    """
    doc, bboxes = build_chart(
        tmp_path / "curved-swatch.pdf",
        WITNESS,
        [4, 0, 4, 0, 0],
        dashed_swatch_as_curve=True,
    )
    reading = read_chart_page(doc[0], bboxes, page_num=1)
    _assert_unresolved_legend_swatch(reading.panels[1], DASHED)


def test_a_solid_curved_legend_swatch_surfaces_instead_of_vanishing(tmp_path: Path) -> None:
    """#1464: a solid (non-dashed) curved legend swatch must surface as unresolved.

    Without dashes, ``style`` is empty; ``read_legend`` must still carry
    ``shape_unreadable`` past the ``if not style:`` guard so the series name
    reaches ``unresolved`` through ``read_chart_page`` rather than vanishing.
    """
    doc, bboxes = build_chart(
        tmp_path / "solid-curved-swatch.pdf",
        WITNESS,
        None,
        solid_swatch_as_curve=True,
    )
    reading = read_chart_page(doc[0], bboxes, page_num=1)
    _assert_unresolved_legend_swatch(reading.panels[1], DASHED)


def test_a_degenerate_quad_does_not_assert_a_segment(tmp_path: Path) -> None:
    """#808: the same geometric hole #746 fixed for curves, for a ``'qu'`` item.

    PyMuPDF reports an UNFILLED quad -- one that is stroked, not painted --
    as a single ``'qu'`` item whose bbox is the four corners' own extent
    (``_item_bbox``, untouched, same as it bounds a curve by all four
    control points). Four corners that are themselves collinear and level
    yield a zero-height bbox indistinguishable, by coordinates alone, from
    an ordinary horizontal run -- the #746 case, one operator over. A quad
    whose corners are NOT collinear collapses first, at draw time, into
    ``'l'`` items (measured directly: PyMuPDF only keeps a filled OR a
    non-degenerate stroked quad as ``'qu'`` when nothing simpler describes
    it), so the corpus census finding zero filled and zero dashed quads
    across 195 real ``'qu'`` items is not a coincidence this reader created --
    it is upstream of it.
    """
    from socr.figures.chart_reader import page_marks

    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    shape = page.new_shape()
    # Four DISTINCT points, collinear and level -- collapsing two corners to
    # the same point lets PyMuPDF simplify the whole thing to 'l' items
    # before it ever reaches this reader (measured), which would test
    # PyMuPDF's own upstream simplification, not this reader's guard.
    quad = fitz.Quad(fitz.Point(10, 50), fitz.Point(25, 50), fitz.Point(15, 50), fitz.Point(40, 50))
    shape.draw_quad(quad)
    shape.finish(width=2.0, dashes="[2 2] 0", color=(0, 0.4, 0.7), closePath=True)
    shape.commit()
    doc.save(str(tmp_path / "degenerate-quad.pdf"))
    reopened = fitz.open(str(tmp_path / "degenerate-quad.pdf"))
    marks = page_marks(reopened[0])
    quads = [m for m in marks if not m.asserts_segment]
    assert len(quads) == 1, marks
    m = quads[0]
    assert (m.x0, m.y0, m.x1, m.y1) == (10.0, 50.0, 40.0, 50.0)
    assert not m.horizontal
    assert not m.vertical


def test_a_filled_non_segment_mark_still_rests_as_a_bar() -> None:
    """What must NOT change: a filled mark that asserts no segment still reads.

    PyMuPDF never actually keeps a FILLED quad as a ``'qu'`` item -- measured
    directly, it always decomposes a filled quad into its four ``'l'`` edges
    at draw time, which is consistent with the corpus census (0 filled quads
    across 195 real ones) being upstream of this reader, not a gap in it.
    There is therefore no PDF fixture that reaches this reader with
    ``filled=True, asserts_segment=False`` today -- but ``_resting_bars`` is
    the contract that must hold regardless: it selects a filled mark by its
    bbox resting on the axis and nothing else, so forcing ``.horizontal``/
    ``.vertical`` False for every non-segment-asserting item cannot cost a
    filled bar its count if PyMuPDF, or a future operator, ever did emit one.
    """
    from socr.figures.chart_reader import Frame, Mark, _resting_bars

    frame = Frame(baseline=100.0, x0=0.0, x1=200.0, tick_ys=(80.0, 60.0))
    bar = Mark(
        filled=True,
        dashed=False,
        width=1.0,
        x0=10.0,
        y0=70.0,
        x1=40.0,
        y1=100.0,
        asserts_segment=False,
    )
    assert not bar.horizontal
    assert not bar.vertical
    assert _resting_bars(frame, residual=0.0, marks=[bar]) == [bar]


def test_a_zero_length_path_stub_is_not_a_mark(tmp_path: Path) -> None:
    """A PDF path's opening moveto, restated as a zero-length line to itself.

    Every dashed staircase on the SEP corpus opens with exactly this item --
    ``('l', p, p)`` -- ahead of its real runs and risers. It paints nothing, so
    it must not count as an undecomposable piece the reader is forced to
    refuse over.
    """
    from socr.figures.chart_reader import page_marks

    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    shape = page.new_shape()
    shape.draw_line(fitz.Point(10, 50), fitz.Point(10, 50))  # zero-length stub
    shape.draw_line(fitz.Point(10, 50), fitz.Point(40, 50))  # the real run
    shape.finish(width=1.5, dashes="[2 2] 0", color=(0, 0.4, 0.7), closePath=False)
    shape.commit()
    doc.save(str(tmp_path / "stub.pdf"))
    reopened = fitz.open(str(tmp_path / "stub.pdf"))
    marks = page_marks(reopened[0])
    assert len(marks) == 1, "the zero-length stub must not become a Mark"
    assert marks[0].horizontal


def test_a_pure_fill_contributes_no_stroke_widening(tmp_path: Path) -> None:
    """The uncertainty bound rests on what PyMuPDF reports, not on a guess.

    A stroked rectangle's ``rect`` is its centreline, so measuring the bar top
    to it is exact and half the stroke width is a real bound. An unstroked fill
    reports width 0, so it widens nothing.
    """
    from socr.figures.chart_reader import page_marks

    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    page.draw_rect(fitz.Rect(20, 50, 60, 150), color=(0, 0, 0), fill=(0.5, 0.5, 0.5), width=2.0)
    page.draw_rect(fitz.Rect(80, 50, 120, 150), color=None, fill=(0.5, 0.5, 0.5))
    doc.save(str(tmp_path / "f.pdf"))
    marks = page_marks(fitz.open(str(tmp_path / "f.pdf"))[0])
    stroked = next(m for m in marks if m.width > 0)
    plain = next(m for m in marks if m.width == 0)
    assert (stroked.y0, stroked.y1) == (50.0, 150.0), "rect is the centreline, not the painted edge"
    assert stroked.tolerance == 1.0, "half the stroke width is the bound"
    assert plain.tolerance == 0.0, "a pure fill contributes no edge uncertainty"


def test_stage0_is_byte_identical_when_derivations_is_omitted() -> None:
    """Pin the DIFFERENCE: the same call with the argument absent, None and {}."""
    from socr.figures.chart_data import suppress_chart_table_skeletons

    text = (
        "Preamble\n\n"
        "| Percent range | 1.0 | 2.0 |\n"
        "| :--- | :---: | :---: |\n"
        "| **Participants** |  |  |\n"
    )
    kw = {
        "page_num": 1,
        "interiors": {1: ["PANEL A"]},
        "crop_names": {1: "chart_region_p1_1.png"},
    }
    absent = suppress_chart_table_skeletons(text, **kw)
    none = suppress_chart_table_skeletons(text, **kw, derivations=None)
    empty = suppress_chart_table_skeletons(text, **kw, derivations={})
    assert absent[0] == none[0] == empty[0]


def test_turning_the_acceptance_hook_on_invalidates_the_resume_ledger() -> None:
    """The hook is the only safety valve, and resume must not skip past it.

    Without the hook in the run fingerprint, a run that publishes a table
    UNVERIFIED and a later run whose hook REJECTS it share a fingerprint, so
    the per-page ledger gate skips the page and the rejected table stays in the
    document. Pinned as differences, not as a value: absent vs present, and one
    hook vs another, against the same pipeline otherwise untouched.
    """
    stage0 = _pipeline_helpers()

    def reject(survey_key: str, horizon: str, series: dict) -> str:
        return "reject"

    def accept(survey_key: str, horizon: str, series: dict) -> str:
        return "accept"

    bare = stage0._make_pipeline()
    off = bare._run_fingerprint()

    rejecting = stage0._make_pipeline()
    rejecting.config.chart_constraint_hook = reject
    on = rejecting._run_fingerprint()

    accepting = stage0._make_pipeline()
    accepting.config.chart_constraint_hook = accept
    other = accepting._run_fingerprint()

    again = stage0._make_pipeline()
    again.config.chart_constraint_hook = reject
    stable = again._run_fingerprint()

    assert off != on, "turning a rejecting hook on did not invalidate terminal pages"
    assert on != other, "swapping one hook for another did not invalidate terminal pages"
    assert on == stable, "the same hook produced two fingerprints"


def test_the_cli_does_not_count_derivations_that_never_reached_the_document(
    tmp_path: Path,
) -> None:
    """A derivation ships only where an empty grid was bound to its region.

    The DIFFERENCE is one extra CHART_DERIVATION event for a region no
    suppression bound, with the document otherwise identical. The published
    line must not move; the unpublished reading must be reported separately
    rather than counted as though it were in the .md.
    """
    from unittest.mock import MagicMock, patch

    from socr.core.audit_log import AuditEvent
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.figures.chart_reader import CHART_DERIVATION
    from socr.pipeline import orchestrator as orch
    from socr.pipeline.orchestrator import UnifiedPipeline

    stage0 = _pipeline_helpers()

    def run(inject: bool) -> list[str]:
        here = tmp_path / ("b" if inject else "a")
        here.mkdir(parents=True, exist_ok=True)
        pdf = _readable_chart_pdf(here)
        out_dir = tmp_path / ("out_b" if inject else "out_a")
        pipeline = stage0._make_pipeline()
        pipeline.config.quiet = False
        state = stage0._make_state(pdf, "Preamble sentence unique alpha")
        pipeline._last_assessment = state._last_assessment
        printed = MagicMock()
        with (
            patch.object(orch, "console", printed),
            patch(
                "socr.pipeline.orchestrator.route_page",
                return_value=stage0._accepted_decision(CANDIDATE),
            ),
            patch.object(
                UnifiedPipeline, "_available_engines_for_agentic", return_value=[PROFILE_QWEN_LOCAL]
            ),
            patch.object(UnifiedPipeline, "_resolve_judge_model", return_value=""),
        ):
            pipeline._phase_agentic(state, out_dir)
            if inject:
                shipped = next(e for e in state.events if e.kind == CHART_DERIVATION)
                state.events.append(
                    AuditEvent(
                        page_num=shipped.page_num,
                        kind=CHART_DERIVATION,
                        engine="chart_reader",
                        detail="a second region, read but bound to no empty grid",
                        data={**(shipped.data or {}), "region_index": 99},
                    )
                )
            pipeline._phase_assemble(state, out_dir)
        return stage0._cli_lines(printed)

    plain = [ln for ln in run(False) if "chart derivation(s)" in ln]
    with_unbound = [ln for ln in run(True) if "chart derivation(s)" in ln]

    assert plain and "1 chart derivation(s) in the document" in plain[0], plain
    assert not any("NOT published" in ln for ln in plain), plain
    published = [ln for ln in with_unbound if "in the document" in ln]
    assert published and "1 chart derivation(s) in the document" in published[0], with_unbound
    withheld = [ln for ln in with_unbound if "NOT published" in ln]
    assert withheld and "1 further chart derivation(s)" in withheld[0], with_unbound


# ---------------------------------------------------------------------------
# Round 3: the descent rule across the whole undrawn stretch
# ---------------------------------------------------------------------------


def test_a_gap_two_bins_wide_needs_the_descent_just_as_much(tmp_path: Path) -> None:
    """The evidence for a bin mid-gap is the descent at the END of the gap.

    Levels over the first and last bin and nothing between them. The DIFFERENCE
    is whether the page draws the risers: with them every bin of the stretch is
    the axis, without them none of it is. Asking only the immediate neighbours
    would leave the middle of any gap wider than one bin publishing a zero out
    of a stretch the outline is never drawn crossing.
    """
    levels = [4, 0, 0, 0, 4]
    drawn = read_one(tmp_path / "drawn", WITNESS, levels)
    gapped = read_one(tmp_path / "gapped", WITNESS, levels, omit_dashed_risers=True)
    got_drawn = counts(drawn, DASHED)
    got_gapped = counts(gapped, DASHED)

    assert got_drawn[1:4] == ["0", "0", "0"], got_drawn
    assert got_gapped[1:4] == ["UNRESOLVED"] * 3, got_gapped
    assert got_drawn[0] == got_gapped[0] == "4", (got_drawn, got_gapped)

    middle = [c for s in gapped.series if s.name == DASHED for c in s.cells][2]
    assert "1.0" in middle.detail and "5.0" in middle.detail, middle.detail
    assert "no neighbouring bin carries a level" not in middle.detail


def test_a_neighbour_the_reader_could_not_resolve_is_missing_evidence(tmp_path: Path) -> None:
    """An unresolved neighbour is evidence MISSING, not evidence not required.

    Both arms refuse, which is right, and the DIFFERENCE is the detail -- the
    audit trail behind the refusal. One run over the neighbouring bin and the
    reader says the descent was never drawn. Two runs over it and the reader
    says that bin's own level is not established, instead of asserting, as it
    once did, that no neighbouring bin carries a level at all.
    """
    one = read_one(tmp_path / "one", WITNESS, [0, 4, 0, 0, 0], omit_dashed_risers=True)
    two = read_one(
        tmp_path / "two",
        WITNESS,
        [0, 4, 0, 0, 0],
        omit_dashed_risers=True,
        # A second level over bin 2's own span (110 + 50i, 50 wide), drawn
        # short of its right edge so the level either side of the riser stays
        # unambiguous and it is the BIN that is ambiguous, not the outline.
        extra_runs=[(_CENTRES[1] - 23.0, _CENTRES[1] + 20.0, 6)],
    )
    got_one = counts(one, DASHED)
    got_two = counts(two, DASHED)

    assert got_one[1] == "4", got_one
    assert got_two[1] == "UNRESOLVED", "the ambiguous bin must refuse"
    assert got_one[2] == got_two[2] == "UNRESOLVED", (got_one, got_two)

    said_one = [c for s in one.series if s.name == DASHED for c in s.cells][2].detail
    said_two = [c for s in two.series if s.name == DASHED for c in s.cells][2].detail
    assert "no riser of the outline is drawn descending" in said_one, said_one
    assert "is not itself established" in said_two, said_two
    assert "no neighbouring bin carries a level" not in said_two
    assert said_one != said_two, "two different drawings, one provenance string"


def test_a_complete_staircase_is_not_over_refused(tmp_path: Path) -> None:
    """Control: the rule under-refuses nothing that the page actually draws."""
    panel = read_one(tmp_path / "ok", WITNESS, [0, 4, 6, 2, 0])
    got = counts(panel, DASHED)
    assert got[1:4] == ["4", "6", "2"], got
    assert got[4] == "0", got
    zero = [c for s in panel.series if s.name == DASHED for c in s.cells][4]
    assert "descending to the axis beside 4.0" in zero.detail, zero.detail


def test_a_stroke_too_thick_to_locate_the_axis_cannot_certify_a_zero(tmp_path: Path) -> None:
    """The descent is held to the same half-count bound as every height.

    The DIFFERENCE is the dashed stroke width and nothing else: same levels,
    same descents drawn all the way to the axis, same calibration. A thin
    stroke locates the axis well inside half a participant and the empty bin is
    zero. A stroke thicker than the per-participant pitch cannot, so it may not
    certify the one number such a panel would otherwise publish.
    """
    thin = read_one(tmp_path / "thin", WITNESS, [0, 4, 0, 0, 0], dash_width=1.5)
    fat = read_one(tmp_path / "fat", WITNESS, [0, 4, 0, 0, 0], dash_width=14.0)
    got_thin = counts(thin, DASHED)
    got_fat = counts(fat, DASHED)

    assert got_thin[2] == "0", got_thin
    assert got_fat[2] == "UNRESOLVED", got_fat
    why = [c for s in fat.series if s.name == DASHED for c in s.cells][2].detail
    assert "not below half a count" in why, why


def test_the_half_count_bound_is_the_calibration_not_the_stroke_width(tmp_path: Path) -> None:
    """Same 14pt stroke, twice the page scale: half a count doubles and the
    same drawing becomes readable. The bound is a ratio the page supplies, not
    a width this module holds."""
    tight = read_one(tmp_path / "tight", WITNESS, [0, 4, 0, 0, 0], dash_width=14.0)
    roomy = read_one(tmp_path / "roomy", WITNESS, [0, 4, 0, 0, 0], dash_width=14.0, scale=2.0)
    assert counts(tight, DASHED)[2] == "UNRESOLVED", counts(tight, DASHED)
    assert counts(roomy, DASHED)[2] == "0", counts(roomy, DASHED)


def test_a_descent_that_stops_short_of_the_axis_is_not_a_zero(tmp_path: Path) -> None:
    """The DIFFERENCE is how far short the descent stops, in units of the
    mark's own edge uncertainty. Inside half a stroke width is anti-aliasing
    and path rounding; a full stroke width is an unfinished path."""
    near = read_one(tmp_path / "near", WITNESS, [0, 4, 0, 0, 0], descent_gap=0.7)
    far = read_one(tmp_path / "far", WITNESS, [0, 4, 0, 0, 0], descent_gap=3.0)
    assert counts(near, DASHED)[2] == "0", counts(near, DASHED)
    assert counts(far, DASHED)[2] == "UNRESOLVED", counts(far, DASHED)


def test_two_hooks_from_one_factory_are_indistinguishable(tmp_path: Path) -> None:
    """The stated limit of the fingerprint, pinned so it cannot drift silently.

    Hook identity is ``module.qualname``, so two hooks a caller builds from one
    factory both read ``make.<locals>.hook`` and the fingerprint cannot tell
    them apart. Documented in the config docstring; pinned here so that if the
    identity scheme ever changes, this test is what says the docstring is now
    wrong.
    """
    stage0 = _pipeline_helpers()

    def make(verdict: str):
        def hook(survey_key: str, horizon: str, series: dict) -> str:
            return verdict

        return hook

    def fingerprint(hook):
        pipeline = stage0._make_pipeline()
        pipeline.config.chart_constraint_hook = hook
        return pipeline._run_fingerprint()

    assert fingerprint(make("accept")) == fingerprint(make("reject"))


# ---------------------------------------------------------------------------
# Round 4: the on-axis witness, and the walk at the page edge
# ---------------------------------------------------------------------------


def test_a_run_near_the_axis_cannot_witness_a_zero_when_the_stroke_cannot_tell(
    tmp_path: Path,
) -> None:
    """The second witness is bounded like the first.

    One drawing: a level six tenths of a participant above the axis over the
    middle bins, no risers anywhere. The DIFFERENCE is the dashed stroke width.
    A stroke thicker than the per-participant pitch cannot tell that level from
    the axis, and the bins on either side must not take it as proof that the
    outline is down -- the same panel refuses the level itself for the same
    uncertainty, so accepting it here would publish a number the reader's own
    message says it cannot support.
    """
    span = (_CENTRES[1] - 24.0, _CENTRES[3] + 24.0, 0.6)
    thin = read_one(tmp_path / "thin", WITNESS, None, dash_width=1.5, extra_runs=[span])
    fat = read_one(tmp_path / "fat", WITNESS, None, dash_width=14.0, extra_runs=[span])
    got_thin = counts(thin, DASHED)
    got_fat = counts(fat, DASHED)

    # The witness itself is refused in both arms, for uncertainty in the fat
    # one and for a height that is not the axis in the thin one.
    assert got_thin[2] == "UNRESOLVED" and got_fat[2] == "UNRESOLVED", (got_thin, got_fat)
    # So neither arm may publish a zero on the strength of it.
    assert got_fat[0] == "UNRESOLVED" and got_fat[4] == "UNRESOLVED", got_fat
    assert got_thin[0] == "UNRESOLVED" and got_thin[4] == "UNRESOLVED", got_thin

    why = [c for s in fat.series if s.name == DASHED for c in s.cells][0].detail
    assert "not below half a count" in why, why
    assert "runs on the axis over" not in why, why


def test_the_on_axis_witness_still_works_when_the_stroke_can_locate_the_axis(
    tmp_path: Path,
) -> None:
    """Control for the bound above: the same witness, drawn ON the axis.

    The DIFFERENCE is the stroke width alone. A thin stroke places the run on
    the axis well inside half a participant, and the bins beside it are zero on
    that witness by name. A stroke thicker than the pitch cannot, and they
    refuse. The bound removes the unsupportable readings and keeps the rest.
    """
    span = (_CENTRES[1] - 24.0, _CENTRES[3] + 24.0, 0)
    thin = read_one(tmp_path / "thin", WITNESS, None, dash_width=1.5, extra_runs=[span])
    fat = read_one(tmp_path / "fat", WITNESS, None, dash_width=14.0, extra_runs=[span])
    got_thin = counts(thin, DASHED)
    got_fat = counts(fat, DASHED)

    assert got_thin[0] == "0" and got_thin[4] == "0", got_thin
    assert got_fat[0] == "UNRESOLVED" and got_fat[4] == "UNRESOLVED", got_fat
    said = [c for s in thin.series if s.name == DASHED for c in s.cells][0].detail
    assert "runs on the axis over" in said, said


def test_a_gap_against_the_page_edge_is_decided_by_the_side_that_speaks(
    tmp_path: Path,
) -> None:
    """Walking off the end of the bins asks nothing and proves nothing.

    The first two bins are empty and the outline is drawn over the last three.
    The left walk runs out of bins and contributes neither evidence nor a
    requirement; the bins are decided by the one direction that has something
    to say. The DIFFERENCE is the risers: drawn, both bins are the axis on the
    strength of a descent two bins away, with nothing at all inside their own
    intervals; omitted, both refuse.
    """
    levels = [0, 0, 4, 4, 4]
    drawn = read_one(tmp_path / "drawn", WITNESS, levels)
    gapped = read_one(tmp_path / "gapped", WITNESS, levels, omit_dashed_risers=True)
    got_drawn = counts(drawn, DASHED)
    got_gapped = counts(gapped, DASHED)

    assert got_drawn[:2] == ["0", "0"], got_drawn
    assert got_gapped[:2] == ["UNRESOLVED", "UNRESOLVED"], got_gapped
    assert got_drawn[2:] == got_gapped[2:] == ["4", "4", "4"], (got_drawn, got_gapped)
    said = [c for s in drawn.series if s.name == DASHED for c in s.cells][0].detail
    assert "descending to the axis beside 3.0" in said, said


def test_half_a_count_is_recomputed_from_the_calibration_at_every_scale(
    tmp_path: Path,
) -> None:
    """Nothing in the bound is a point value: the same drawing at twice the
    page scale reports twice the points per participant and twice half a
    count, so the veto tracks the ratio the page supplies."""
    one = read_one(tmp_path / "one", WITNESS, [0, 4, 0, 0, 0])
    two = read_one(tmp_path / "two", WITNESS, [0, 4, 0, 0, 0], scale=2.0)
    assert abs(two.calibration.points_per_unit / one.calibration.points_per_unit - 2.0) < 0.01
    assert abs(two.calibration.half_count_points / one.calibration.half_count_points - 2.0) < 0.01


def test_a_panel_with_no_bar_standing_on_its_axis_has_no_bins(tmp_path: Path) -> None:
    """The scaffolding above is load-bearing, so it is pinned as a difference.

    The same dashed staircase twice: with ``WITNESS`` on the axis the outline
    reads, and with nothing on the axis the panel is refused outright. Nothing
    about the outline changes between the two drawings -- what changes is
    whether any bar corroborates the row of bin labels, which is the only
    evidence this reader has for which row that is (#735).
    """
    doc, bboxes = build_chart(tmp_path / "none.pdf", None, [0, 4, 6, 2, 0])
    bare = read_chart_page(doc[0], bboxes, page_num=1)
    assert 1 not in bare.panels, bare.panels
    assert "not corroborated" in bare.refusals[1], bare.refusals

    witnessed = read_one(tmp_path / "witnessed", WITNESS, [0, 4, 6, 2, 0])
    assert counts(witnessed, DASHED)[1:4] == ["4", "6", "2"], counts(witnessed, DASHED)


def _categorical(path: Path, *, two_word_entry: bool):
    """Five bins with a second label line, one entry of which may run to two words.

    The ONLY difference between the two drawings is whether the first column's
    second-line entry is ``America`` or ``North America``. Every bar, every bin
    label and every other category word is identical.
    """
    labels = ["1.0", "2.0", "3.0", "4.0", "5.0"]
    doc, _bboxes = build_chart(path, [2, 3, 4, 5, 6], None, bins=labels)
    page = doc[0]
    first = "North America" if two_word_entry else "America"
    for centre, word in zip(
        [135.0, 185.0, 235.0, 285.0, 335.0],
        [first, "Europe", "Asia", "Africa", "Oceania"],
        strict=True,
    ):
        width = fitz.get_text_length(word, fontsize=5)
        page.insert_text(fitz.Point(centre - width / 2, 420.0), word, fontsize=5)
    annotated = path.with_name(path.stem + "-second-line.pdf")
    doc.save(str(annotated))
    reopened = fitz.open(str(annotated))
    return reopened, [reopened[0].rect]


def test_a_two_word_entry_does_not_delete_the_whole_second_label_line(tmp_path: Path) -> None:
    """One word longer in one column, and the other four columns keep their words.

    Requiring a second line to carry exactly one token per column threw the
    entire line away as soon as one entry ran to two words: the panel published
    bare ``1.0``..``5.0``, dropping five identifiers the page had printed, and
    refused nothing (#735 round 6 review). The line is read as a partition of
    its own tokens instead, so the two-word entry stays with its own column and
    the rest are untouched.
    """
    single_doc, single_boxes = _categorical(tmp_path / "single.pdf", two_word_entry=False)
    single = read_chart_page(single_doc[0], single_boxes, page_num=1)
    multi_doc, multi_boxes = _categorical(tmp_path / "multi.pdf", two_word_entry=True)
    multi = read_chart_page(multi_doc[0], multi_boxes, page_num=1)

    one, many = single.panels.get(1), multi.panels.get(1)
    assert one is not None, single.refusals
    assert many is not None, multi.refusals
    assert [b.label for b in one.bins] == [
        "1.0-America",
        "2.0-Europe",
        "3.0-Asia",
        "4.0-Africa",
        "5.0-Oceania",
    ]
    assert [b.label for b in many.bins] == [
        "1.0-North America",
        "2.0-Europe",
        "3.0-Asia",
        "4.0-Africa",
        "5.0-Oceania",
    ]
    # The counts are the same drawing in both, and the only label that moves is
    # the one whose entry gained a word.
    assert [c.count for s in one.series for c in s.cells] == [2, 3, 4, 5, 6]
    assert [c.count for s in many.series for c in s.cells] == [2, 3, 4, 5, 6]
    assert [b.label for b in one.bins][1:] == [b.label for b in many.bins][1:]


def test_chart_reader_split_preserves_module_boundaries_and_reexports() -> None:
    """W2-05: chart_reader split owns distinct layers, keeps acyclic imports, and re-exports."""
    import ast
    import importlib

    import socr.figures.chart_reader as cr

    geom = importlib.import_module("socr.figures.chart_geometry")
    axes_legend = importlib.import_module("socr.figures.chart_axes_legend")
    series = importlib.import_module("socr.figures.chart_series")

    expected_owners = [
        (
            geom,
            "socr.figures.chart_geometry",
            (
                "Mark",
                "Frame",
                "WordRow",
                "Bin",
                "page_marks",
                "find_frames",
                "region_word_rows",
                "read_bins",
            ),
        ),
        (
            axes_legend,
            "socr.figures.chart_axes_legend",
            ("YCalibration", "LegendEntry", "calibrate_y", "read_legend"),
        ),
        (
            series,
            "socr.figures.chart_series",
            ("Cell", "SeriesReading", "read_solid_series", "read_dashed_series"),
        ),
        (
            cr,
            "socr.figures.chart_reader",
            (
                "PanelReading",
                "PageReading",
                "read_chart_page",
                "verify_panel",
                "panel_block",
                "crop_digest",
            ),
        ),
    ]
    for mod, mod_name, names in expected_owners:
        for name in names:
            obj = getattr(mod, name)
            assert obj.__module__ == mod_name, f"{name} should be defined in {mod_name}"
            assert getattr(cr, name) is obj, f"chart_reader.{name} must re-export {mod_name}.{name}"

    def imported_modules(mod) -> set[str]:
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        return mods

    assert "socr.figures.chart_reader" not in imported_modules(geom)
    assert "socr.figures.chart_axes_legend" not in imported_modules(geom)
    assert "socr.figures.chart_series" not in imported_modules(geom)
    assert "socr.figures.chart_reader" not in imported_modules(axes_legend)
    assert "socr.figures.chart_series" not in imported_modules(axes_legend)
    assert "socr.figures.chart_reader" not in imported_modules(series)
