"""#635 Stage 1: read a vector bar chart's counts off the page's own drawings.

Stage 0 (``figures.chart_data``) proved that the empty markdown grid a model
emits for a chart panel is a derivation of that panel, and withheld it. What
shipped in its place said, truthfully, that the counts were not extracted.
This module extracts them -- from the PDF's vector drawing operators, never
from a raster and never from a model.

The reading is geometric end to end:

* the **panel** is one of ``chart_region_bboxes``'s regions, named by the
  unique interior label Stage 0 already isolates;
* the **y scale** is fitted to the tick MARKS the page stroked, each paired
  with the numeric word drawn beside it, and validated against every other
  tick and against the axis line;
* the **bins** are the printed two-line tick labels, and their intervals are
  the midpoints between consecutive label centres -- no uniform-spacing
  assumption, no tolerance to choose;
* a **series** is a drawing STYLE (a filled rectangle, or a dashed stroked
  path) bound to a name by the figure's own legend -- the swatch geometry
  beside the legend text. Never a colour name;
* a **count** is an interval, not a number: the measured height, widened by
  the calibration's own residual and by half the mark's stroke width, divided
  by the fitted points-per-participant. An integer is emitted only when the
  interval admits exactly one non-negative integer. Otherwise the cell is
  ``UNRESOLVED``, and it stays ``UNRESOLVED`` -- no residual is ever allocated
  to make a column sum.

Scope for this round: **vector** charts only. A scanned or rasterised chart
has no drawing operators, ``read_chart_page`` finds no frame, and the page
keeps Stage 0's "counts not extracted" note. A raster fallback (pixel column
profiling) is deliberately NOT built here.

Two things this module refuses, because they are how a chart reader comes to
publish a confident wrong number:

* a fixed pixel, colour-distance or model-confidence cutoff. Every tolerance
  below is derived from the drawing being measured -- the stroke width the
  page chose, the tick spacing it printed, the residual the fit actually left;
* unconditional rounding. ``3.6`` participants is not four participants; it is
  a calibration that did not close, and the cell says so.

A zero is a reading, not a default. A bin is zero only when the series is
PRESENT in the panel, the bin lies inside the drawn plot, and the panel's
geometry positively shows nothing there -- for a bar series, a histogram whose
bars rest on the axis so a zero bar is invisible by construction; for a
staircase, an outline the page draws descending to the axis where it meets the
bin from a neighbouring level. Where a neighbouring level simply stops instead,
the bin is ``UNRESOLVED``: an outline that ended and an outline that fell to
zero are the same picture. A series with no marks at all is ``unresolved`` presence, never a
column of zeros: the 2021 panel of the corpus fixture draws no June outline,
and "the series is absent" and "every June bin is zero" are not distinguishable
from that panel alone.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

from socr.figures import (
    chart_axes_legend as _chart_axes_legend,
    chart_geometry as _chart_geometry,
    chart_series as _chart_series,
)

from socr.figures.chart_axes_legend import (
    _NUM_RE as _NUM_RE,
    DASHED_STROKE as DASHED_STROKE,
    SOLID_FILL as SOLID_FILL,
    LegendEntry as LegendEntry,
    YCalibration as YCalibration,
    _numeric as _numeric,
    calibrate_y as calibrate_y,
    read_legend as read_legend,
)
from socr.figures.chart_geometry import (
    _ATOM_JOIN as _ATOM_JOIN,
    _RANGE_DASHES as _RANGE_DASHES,
    Bin as Bin,
    Frame as Frame,
    Mark as Mark,
    WordRow as WordRow,
    _aligned as _aligned,
    _alnum_tokens as _alnum_tokens,
    _attesting_bars as _attesting_bars,
    _bin_edges as _bin_edges,
    _dashed as _dashed,
    _in_box as _in_box,
    _item_bbox as _item_bbox,
    _join_atoms as _join_atoms,
    _ladders_agree as _ladders_agree,
    _numeric_row as _numeric_row,
    _resting_bars as _resting_bars,
    _span_groups as _span_groups,
    _stroked_horizontals as _stroked_horizontals,
    find_frames as find_frames,
    page_marks as page_marks,
    read_bins as read_bins,
    region_word_rows as region_word_rows,
)
from socr.figures.chart_series import (
    ABSENT as ABSENT,
    INTEGER as INTEGER,
    PRESENCE_UNRESOLVED as PRESENCE_UNRESOLVED,
    PRESENT as PRESENT,
    UNRESOLVED as UNRESOLVED,
    UNRESOLVED_MARKER as UNRESOLVED_MARKER,
    Cell as Cell,
    SeriesReading as SeriesReading,
    _doubted_by as _doubted_by,
    _owned_bins as _owned_bins,
    _resolve as _resolve,
    read_dashed_series as read_dashed_series,
    read_solid_series as read_solid_series,
)

logger = logging.getLogger(__name__)

#: Bumped whenever a change could move a published count. Persisted per cell.
READER_VERSION = "635-stage1/9"

#: Audit event kinds.
CHART_DERIVATION = "chart_counts_derived"
CHART_DERIVATION_REFUSED = "chart_counts_not_derived"

#: Acceptance-hook verdicts.
ACCEPT = "accept"
REJECT = "reject"
NO_OPINION = "no_opinion"

#: Verification outcome of one panel's derivation.
VERIFIED = "verified"
UNVERIFIED = "unverified"
REJECTED = "rejected"


# ---------------------------------------------------------------------------
# Panels and the page reading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelReading:
    """One chart region, read."""

    page_num: int
    region_index: int
    label: str
    bins: tuple[Bin, ...]
    series: tuple[SeriesReading, ...]
    calibration: YCalibration
    frame: Frame
    crop_filename: str = ""
    crop_sha256: str = ""
    crop_dpi: int = 0
    crop_clip: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    source_checksum: str = ""
    count_unit: str = ""
    bin_unit: str = ""
    legend_from_region: int = 0
    verification: str = UNVERIFIED
    verification_detail: str = ""
    internal_issues: tuple[str, ...] = ()

    @property
    def readable(self) -> bool:
        return any(s.presence == PRESENT for s in self.series)

    @property
    def unresolved_cells(self) -> int:
        return sum(1 for s in self.series for c in s.cells if c.status != INTEGER)

    @property
    def resolved_cells(self) -> int:
        return sum(1 for s in self.series for c in s.cells if c.status == INTEGER)

    def to_dict(self) -> dict:
        return {
            "reader_version": READER_VERSION,
            "page_num": self.page_num,
            "region_index": self.region_index,
            "panel": self.label,
            "source_checksum": self.source_checksum,
            "crop": self.crop_filename,
            "crop_sha256": self.crop_sha256,
            "crop_dpi": self.crop_dpi,
            "crop_clip": list(self.crop_clip),
            "bin_unit": self.bin_unit,
            "count_unit": self.count_unit,
            "legend_from_region": self.legend_from_region,
            "bins": [b.to_dict() for b in self.bins],
            "calibration": self.calibration.to_dict(),
            "frame": {
                "baseline": self.frame.baseline,
                "x0": self.frame.x0,
                "x1": self.frame.x1,
                "tick_ys": list(self.frame.tick_ys),
            },
            "series": [s.to_dict() for s in self.series],
            "verification": self.verification,
            "verification_detail": self.verification_detail,
            "internal_issues": list(self.internal_issues),
        }


@dataclass
class PageReading:
    """Every chart region on one page, read or refused."""

    page_num: int
    panels: dict[int, PanelReading] = field(default_factory=dict)
    refusals: dict[int, str] = field(default_factory=dict)


def _panel_label(frame: Frame, rows: list[WordRow], shared: set[str]) -> str:
    """The panel's own heading.

    The topmost row that (a) no other panel draws, (b) is drawn wholly inside
    the plot's horizontal span, and (c) sits above the highest tick. That is
    where a panel heading goes, and the three conditions between them exclude
    the figure's axis titles (drawn in every panel, and overhanging the plot
    where the tick labels are), the tick labels themselves, and the legend
    (below the heading).

    (c) is read off the row's VERTICAL CENTRE, not its bottom edge. PyMuPDF's
    word bbox carries the font's own line-height padding (ascent and descent)
    below the glyphs' ink, and that padding is a font constant unrelated to
    where the tick is drawn: on two SEP releases (#750) the heading row's
    padded bottom edge dips 0.45pt past the top tick even though the glyphs
    themselves -- and the row's centre -- sit clearly above it, on the other
    21 releases the same padding stays clear of the tick by 0.34-9.38pt only
    because the axis happened to be drawn a little further down. Comparing
    against the centre removes that font-padding noise instead of adding a
    tolerance to absorb it -- there is no threshold to name.
    """
    top_tick = min(frame.tick_ys) if frame.tick_ys else frame.baseline
    for row in rows:
        text = row.text.strip()
        if not text or text in shared:
            continue
        if row.cy > top_tick:
            continue
        if not (frame.x0 <= row.x0 and row.x1 <= frame.x1):
            continue
        return text
    return ""


def _titles(frame: Frame, rows: list[WordRow], bins: list[Bin]) -> tuple[str, str]:
    """``(count unit, bin unit)`` as the page draws them, or empty strings.

    The count unit is the topmost multi-token row above the highest tick that
    is NOT drawn wholly inside the plot -- an axis annotation overhangs the
    plot on the side its tick labels are set, which is exactly what tells it
    apart from a panel heading set inside the frame. The bin unit is the first
    row below the printed bin labels that is narrower than the bin row itself.
    Both are read off the page; neither is named anywhere in this module.
    """
    top_tick = min(frame.tick_ys) if frame.tick_ys else frame.baseline
    count_unit = ""
    for row in rows:
        if row.y1 > top_tick or len(_alnum_tokens(row)) < 2:
            continue
        if frame.x0 <= row.x0 and row.x1 <= frame.x1:
            continue
        count_unit = row.text.strip()
        break
    bin_unit = ""
    if bins:
        rightmost = max(b.centre for b in bins)
        for row in [r for r in rows if r.y0 > frame.baseline]:
            picks = _alnum_tokens(row)
            if picks and len(picks) < len(bins) and row.x0 < rightmost:
                bin_unit = row.text.strip()
                break
    return count_unit, bin_unit


def read_chart_page(
    page,
    bboxes,
    *,
    page_num: int,
    source_checksum: str = "",
    crop_names: dict[int, str] | None = None,
    crop_digests: dict[int, tuple[str, int, tuple[float, float, float, float]]] | None = None,
) -> PageReading:
    """Read every chart region on *page*. Never raises.

    A region that cannot be read -- no vector frame, no calibration, no bins,
    no legend that names its styles -- is recorded as a refusal with the reason,
    and its crop and Stage 0 note stand unchanged. Refusing is the safe outcome
    and is not an error.
    """
    reading = PageReading(page_num=page_num)
    if not bboxes:
        return reading
    marks = page_marks(page)
    if not marks:
        for idx in range(1, len(bboxes) + 1):
            reading.refusals[idx] = (
                "the page draws no vector operators (a raster chart is out of "
                "scope for this reader)"
            )
        return reading

    try:
        page_bottom = float(page.rect.y1)
    except Exception:  # pragma: no cover - defensive
        page_bottom = max((float(b.y1) for b in bboxes), default=0.0)
    rows_by_region = {
        idx: region_word_rows(page, bboxes, idx, page_bottom) for idx in range(1, len(bboxes) + 1)
    }
    counts: dict[str, int] = {}
    for rows in rows_by_region.values():
        for text in {r.text.strip() for r in rows}:
            counts[text] = counts.get(text, 0) + 1
    shared = {t for t, n in counts.items() if n > 1}

    frames: dict[int, Frame] = {}
    cals: dict[int, YCalibration] = {}
    bins_by_region: dict[int, list[Bin]] = {}
    marks_by_region: dict[int, list[Mark]] = {}
    legends: dict[int, list[LegendEntry]] = {}
    swatches: dict[int, list[Mark]] = {}
    unresolved_swatches: dict[int, list[tuple[str, str]]] = {}

    for idx, box in enumerate(bboxes, start=1):
        own = [m for m in marks if _in_box(m, box)]
        marks_by_region[idx] = own
        found = find_frames(own)
        if not found:
            reading.refusals[idx] = (
                "no vector plot frame (a stroked axis with a tick ladder) is drawn in "
                "this region; a raster chart is out of scope for this reader"
            )
            continue
        # Two plot frames in one region is one region too few. Everything read
        # below is attributed to ONE frame -- the title above it, the legend
        # beside it, the labels under it, the marks inside it -- and none of
        # those attributions is checked against which frame the ink belongs to.
        # A region bridging two charts therefore publishes the lower chart's
        # bars under the upper chart's title, at a residual of 0.0, because the
        # residual only tests that one ladder fits one scale (#735). The
        # reader cannot split the region: the region index is the identity the
        # crops and the Stage 0 notes are keyed on. So it refuses, and the
        # detector is left to separate them.
        if len(found) > 1:
            reading.refusals[idx] = (
                f"this region encloses {len(found)} plot frames, with axes at y="
                + ", ".join(f"{f.baseline:.2f}" for f in found)
                + "; which frame any title, legend, label or mark in the region "
                "belongs to is not established by the drawing, so nothing in it is read"
            )
            continue
        frame = found[0]
        rows = rows_by_region[idx]
        cal = calibrate_y(frame, rows)
        if cal is None:
            reading.refusals[idx] = (
                "fewer than two of the region's ticks carry a numeric label beside them, "
                "so no y scale could be fitted"
            )
            continue
        # The calibration gates the PANEL, not just the heights measured
        # against it. ``_resolve`` already refuses a measured height whose
        # uncertainty is not below half a count, but a panel publishes cells it
        # never measures -- an empty bin is read as a zero from the absence of
        # a mark, and that reading takes the calibration entirely on trust. So
        # a panel whose scale did not close to better than half a participant
        # publishes nothing at all: the fit is not a scale, and a bin with no
        # bar under it is not evidence of zero when the fit that placed the
        # axis was out by whole participants. On the SEP pages a frame picked
        # up across five merged panels fitted at a residual of 211pt against a
        # 2.1pt half-count and still emitted hard zeros (#735).
        if cal.residual >= cal.half_count_points:
            reading.refusals[idx] = (
                f"the y scale fitted to this region's {cal.checked_ticks} labelled ticks "
                f"closes only to {cal.residual:.3f}pt, which is not below the "
                f"{cal.half_count_points:.3f}pt half a count occupies here, so no cell of "
                "this panel -- including an empty bin that would otherwise read zero -- "
                "is supported by it"
            )
            continue
        bins = read_bins(frame, rows, own, cal.residual)
        if len(bins) < 2:
            reading.refusals[idx] = (
                "the row of text the bars standing on this region's axis attest is not "
                "drawn inside the axis' own span, or no row below that axis carries only "
                "numbers, or no bar stands on that axis at all and nothing drawn on the "
                "page says which row below it carries the labels, so the region's x "
                "bins are not corroborated by its own drawing"
            )
            continue
        frames[idx] = frame
        cals[idx] = cal
        bins_by_region[idx] = bins
        entries, marks_used, unresolved = read_legend(frame, own, rows, bins)
        legends[idx] = entries
        swatches[idx] = marks_used
        unresolved_swatches[idx] = unresolved

    # Figure-level legend binding. Two regions belong to one FIGURE when they
    # print the same bin labels in the same order and calibrate against the
    # same tick values -- the page's own evidence that they are panels of one
    # chart. A legend found in one member then names the styles for the whole
    # group, and the region it came from is recorded per panel. A group whose
    # members carry two DIFFERENT legends binds nothing: which one governs is
    # not established, and guessing it is how one panel's series names end up
    # on another panel's bars.
    groups: dict[tuple, list[int]] = {}
    for idx in frames:
        key = (
            tuple(b.label for b in bins_by_region[idx]),
            tuple(sorted(v for v, _y in cals[idx].pairs)),
        )
        groups.setdefault(key, []).append(idx)
    group_legend: dict[int, tuple[list[LegendEntry], int]] = {}
    group_units: dict[int, tuple[str, str]] = {}
    for members in groups.values():
        found = [(idx, legends[idx]) for idx in members if legends[idx]]
        if found:
            shapes = {tuple(sorted((e.style, e.name) for e in entries)) for _idx, entries in found}
            if len(shapes) == 1:
                source_idx, entries = found[0]
                for idx in members:
                    group_legend[idx] = (entries, source_idx)
        # The axis titles are drawn once per panel, but a panel's bbox is cut
        # at its plot, so on a stacked figure a panel's own title can fall in
        # the slab of the panel above it. The titles are a property of the
        # FIGURE, so they are resolved over the group by the same evidence that
        # binds its legend -- and only when the members that do print one all
        # print the SAME one.
        seen_counts = {
            _titles(frames[idx], rows_by_region[idx], bins_by_region[idx])[0] for idx in members
        } - {""}
        seen_bins = {
            _titles(frames[idx], rows_by_region[idx], bins_by_region[idx])[1] for idx in members
        } - {""}
        units = (
            next(iter(seen_counts)) if len(seen_counts) == 1 else "",
            next(iter(seen_bins)) if len(seen_bins) == 1 else "",
        )
        for idx in members:
            group_units[idx] = units

    for idx in sorted(frames):
        bound = group_legend.get(idx)
        if bound is None:
            reading.refusals[idx] = (
                "no legend on this figure binds a series name to a drawing style, so the "
                "panel's marks cannot be attributed to a named series"
            )
            continue
        entries, legend_region = bound
        frame, cal, bins = frames[idx], cals[idx], bins_by_region[idx]
        data_marks = [m for m in marks_by_region[idx] if m not in swatches[idx]]
        series: list[SeriesReading] = []
        for entry in entries:
            if entry.style == SOLID_FILL:
                series.append(read_solid_series(entry.name, frame, cal, bins, data_marks))
            elif entry.style == DASHED_STROKE:
                series.append(read_dashed_series(entry.name, frame, cal, bins, data_marks))
        # A swatch the legend could not classify names a series just as surely
        # as one it could -- dropping it here would repeat #807 one level up,
        # publishing fewer series than the legend drew with nothing recording
        # the missing one. It is attached to the SAME region that donated the
        # group's entries, since that is the drawing the name was read from.
        named = {s.name for s in series}
        for name, detail in unresolved_swatches.get(legend_region, []):
            if name in named:
                continue
            series.append(
                SeriesReading(
                    name=name, style=DASHED_STROKE, presence=PRESENCE_UNRESOLVED, detail=detail
                )
            )
            named.add(name)
        if not any(s.presence == PRESENT for s in series):
            reading.refusals[idx] = (
                "the legend names series this panel draws no marks for, so nothing was read"
            )
            continue
        rows = rows_by_region[idx]
        label = _panel_label(frame, rows, shared)
        if not label:
            reading.refusals[idx] = (
                "no row above this panel's highest tick, drawn wholly inside the plot's "
                "horizontal span and not shared with another panel, could be found to serve "
                "as its heading, so the panel's identity is not established and its readings "
                "cannot be attached to a year"
            )
            continue
        count_unit, bin_unit = group_units.get(idx, ("", ""))
        digest = (crop_digests or {}).get(idx, ("", 0, (0.0, 0.0, 0.0, 0.0)))
        panel = PanelReading(
            page_num=page_num,
            region_index=idx,
            label=label,
            bins=tuple(bins),
            series=tuple(series),
            calibration=cal,
            frame=frame,
            crop_filename=(crop_names or {}).get(idx, ""),
            crop_sha256=digest[0],
            crop_dpi=digest[1],
            crop_clip=digest[2],
            source_checksum=source_checksum,
            count_unit=count_unit,
            bin_unit=bin_unit,
            legend_from_region=legend_region,
        )
        reading.panels[idx] = _internally_checked(panel)
    return reading


# ---------------------------------------------------------------------------
# Acceptance
# ---------------------------------------------------------------------------

#: The caller hook: ``(survey_key, horizon, {series name: {bin label: count}})``
#: -> ``ACCEPT`` / ``REJECT`` / ``NO_OPINION``. Totals live in the CALLER. This
#: module never holds an expected total, for any survey, series or horizon.
ConstraintHook = Callable[[str, str, dict[str, dict[str, int]]], str]


def _internally_checked(panel: PanelReading) -> PanelReading:
    """The checks this module can make without any caller knowledge.

    Every emitted count is a non-negative integer, and every bin of a PRESENT
    series has a status -- complete observed-bin accounting, so a panel cannot
    quietly omit a bin it failed to look at. A failure here does not discard
    the reading; it is recorded and the panel stays unverified, because the
    evidence a reader needs to judge it is the reading itself.
    """
    issues: list[str] = []
    for s in panel.series:
        if s.presence != PRESENT:
            continue
        if len(s.cells) != len(panel.bins):
            issues.append(
                f"series “{s.name}” accounts for {len(s.cells)} of {len(panel.bins)} bins"
            )
        for c in s.cells:
            if c.status == INTEGER and (c.count is None or c.count < 0):
                issues.append(f"series “{s.name}” bin {c.bin_label} emitted a non-integer count")
    if not issues:
        return panel
    return PanelReading(**{**panel.__dict__, "internal_issues": tuple(issues)})


def verify_panel(
    panel: PanelReading,
    survey_key: str,
    hook: ConstraintHook | None,
) -> PanelReading:
    """Apply the caller's acceptance hook to one panel.

    Without a hook the derivation is labelled ``unverified`` -- published,
    marked, and never presented as checked. A hook that REJECTS rejects the
    DERIVATION: the counts are withheld from the published table and the crop
    stands. It never rejects the image, and it never causes a number to be
    adjusted to satisfy it.
    """
    if panel.internal_issues:
        return PanelReading(
            **{
                **panel.__dict__,
                "verification": REJECTED,
                "verification_detail": "; ".join(panel.internal_issues),
            }
        )
    if hook is None:
        return PanelReading(
            **{
                **panel.__dict__,
                "verification": UNVERIFIED,
                "verification_detail": "no acceptance hook was supplied",
            }
        )
    payload = {s.name: s.counts for s in panel.series if s.presence == PRESENT}
    try:
        verdict = str(hook(survey_key, panel.label, payload) or NO_OPINION)
    except Exception as exc:
        logger.warning("#635: acceptance hook raised on p%d: %s", panel.page_num, exc)
        return PanelReading(
            **{
                **panel.__dict__,
                "verification": UNVERIFIED,
                "verification_detail": f"the acceptance hook raised {type(exc).__name__}",
            }
        )
    if verdict == ACCEPT:
        detail = "the caller's acceptance hook accepted this derivation"
        return PanelReading(
            **{**panel.__dict__, "verification": VERIFIED, "verification_detail": detail}
        )
    if verdict == REJECT:
        return PanelReading(
            **{
                **panel.__dict__,
                "verification": REJECTED,
                "verification_detail": "the caller's acceptance hook rejected this derivation",
            }
        )
    return PanelReading(
        **{
            **panel.__dict__,
            "verification": UNVERIFIED,
            "verification_detail": "the caller's acceptance hook had no opinion",
        }
    )


# ---------------------------------------------------------------------------
# Published artifact
# ---------------------------------------------------------------------------


def derivation_prefix(page_num: int, region_index: int) -> str:
    return f"> **Chart region {region_index} on page {page_num} — counts read from the source**"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").strip()


def panel_block(panel: PanelReading) -> str:
    """The markdown this panel publishes where its empty grid stood.

    A rejected derivation publishes no table: the note says the counts were
    derived and refused, and names the constraint that refused them. The crop
    is referenced either way -- rejecting a derivation never rejects the image.
    """
    present = [s for s in panel.series if s.presence == PRESENT]
    unknown = [s for s in panel.series if s.presence != PRESENT]
    head = derivation_prefix(panel.page_num, panel.region_index)
    if panel.label:
        head += f" ({_escape(panel.label)})"
    if panel.verification == REJECTED:
        return (
            f"{head} — the counts derived from this chart's vector geometry were "
            f"REJECTED ({panel.verification_detail}) and are not published. The chart "
            f"image `{panel.crop_filename}` is preserved."
        )
    flag = {
        VERIFIED: "verified against the caller's acceptance constraint",
        UNVERIFIED: f"UNVERIFIED ({panel.verification_detail})",
    }[panel.verification]
    units = ""
    if panel.count_unit or panel.bin_unit:
        units = (
            f" Columns are the chart's printed bins"
            f"{f' ({_escape(panel.bin_unit)})' if panel.bin_unit else ''}; "
            f"cells are counts"
            f"{f' ({_escape(panel.count_unit)})' if panel.count_unit else ''}."
        )
    absent = ""
    if unknown:
        absent = " " + " ".join(
            f"Series “{_escape(s.name)}”: {s.presence} — {s.detail}." for s in unknown
        )
    lines = [
        f"{head} — read from this page's own vector drawings by socr chart reader "
        f"{READER_VERSION}; {flag}.{units}{absent} The chart image "
        f"`{panel.crop_filename}` is preserved.",
        "",
        "| Series | " + " | ".join(_escape(b.label) for b in panel.bins) + " |",
        "| :--- | " + " | ".join("---:" for _b in panel.bins) + " |",
    ]
    for s in present:
        by_label = {c.bin_label: c for c in s.cells}
        cells = [
            by_label[b.label].rendered if b.label in by_label else UNRESOLVED_MARKER
            for b in panel.bins
        ]
        lines.append(f"| {_escape(s.name)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Crop provenance
# ---------------------------------------------------------------------------


def crop_digest(page, bbox, dpi: int) -> tuple[str, int, tuple[float, float, float, float]]:
    """``(sha256, dpi, clip)`` for the crop the pipeline will write for *bbox*.

    Rendered with the SAME matrix, rotation and clip ``_render_chart_region_crops``
    uses, so the digest names the file that ships. Returns an empty digest on
    any failure -- provenance that could not be computed says so rather than
    naming a file it did not see.
    """
    clip = (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))
    try:
        import fitz

        from socr.core.born_digital import upright_rotation_for

        mat = fitz.Matrix(dpi / 72, dpi / 72)
        rotation = upright_rotation_for(page, clip=bbox)
        if rotation:
            mat = mat.prerotate(rotation)
        pix = page.get_pixmap(matrix=mat, clip=bbox)
        return hashlib.sha256(pix.tobytes("png")).hexdigest(), dpi, clip
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("chart_reader: crop digest failed: %s", exc)
        return "", dpi, clip


_reexport_sources = (_chart_geometry, _chart_axes_legend, _chart_series)
sys.modules[__name__].__class__ = _chart_geometry._ReexportFacadeModule
