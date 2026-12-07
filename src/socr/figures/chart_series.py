"""#635 Stage 1: series tracing and count extraction (solid bars and dashed staircases)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from socr.figures.chart_axes_legend import DASHED_STROKE, SOLID_FILL, YCalibration
from socr.figures.chart_geometry import Bin, Frame, Mark, _resting_bars

logger = logging.getLogger("socr.figures.chart_reader")

#: Cell statuses.
INTEGER = "integer"
UNRESOLVED = "unresolved"
#: The literal the published table carries for an unresolved cell.
UNRESOLVED_MARKER = "UNRESOLVED"

#: Series presence in a panel.
PRESENT = "present"
ABSENT = "absent"
PRESENCE_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Cell:
    """One (series, bin) reading, with everything needed to check it."""

    bin_label: str
    status: str
    count: int | None
    interval: tuple[float, float]
    detail: str
    bar_bbox: tuple[float, float, float, float] | None = None
    top_y: float | None = None
    baseline_y: float | None = None
    empty_bin_observed: bool = False

    def to_dict(self) -> dict:
        return {
            "bin_label": self.bin_label,
            "status": self.status,
            "count": self.count,
            "interval": list(self.interval),
            "detail": self.detail,
            "bar_bbox": list(self.bar_bbox) if self.bar_bbox else None,
            "top_y": self.top_y,
            "baseline_y": self.baseline_y,
            "empty_bin_observed": self.empty_bin_observed,
        }

    @property
    def rendered(self) -> str:
        return UNRESOLVED_MARKER if self.status != INTEGER else str(self.count)


@dataclass(frozen=True)
class SeriesReading:
    """One series in one panel."""

    name: str
    style: str
    presence: str
    cells: tuple[Cell, ...] = ()
    detail: str = ""

    @property
    def counts(self) -> dict[str, int]:
        return {c.bin_label: c.count for c in self.cells if c.status == INTEGER}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "style": self.style,
            "presence": self.presence,
            "detail": self.detail,
            "cells": [c.to_dict() for c in self.cells],
        }


def _resolve(
    height: float, uncertainty: float, cal: YCalibration
) -> tuple[int | None, tuple[float, float], str]:
    """Turn a measured height into an integer count, or refuse.

    The interval is the height widened by *uncertainty* on each side and
    divided by the fitted points per participant. An integer is emitted only
    when exactly one non-negative integer lies inside -- which is what the
    calibration-derived bound guarantees when the uncertainty is below half a
    count, and what it correctly stops guaranteeing when it is not.
    """
    unit = abs(cal.points_per_unit)
    if unit <= 0:  # pragma: no cover - calibrate_y refuses a zero slope
        return None, (0.0, 0.0), "the calibration has no scale"
    if uncertainty >= cal.half_count_points:
        lo, hi = (height - uncertainty) / unit, (height + uncertainty) / unit
        return (
            None,
            (lo, hi),
            (
                f"measured uncertainty {uncertainty:.3f}pt is not below half a count "
                f"({cal.half_count_points:.3f}pt), so no integer is uniquely supported"
            ),
        )
    lo = (height - uncertainty) / unit
    hi = (height + uncertainty) / unit
    candidates = [n for n in range(max(0, math.floor(lo)), math.floor(hi) + 1) if lo <= n <= hi]
    if len(candidates) != 1:
        return (
            None,
            (lo, hi),
            (
                f"the count interval [{lo:.3f}, {hi:.3f}] supports "
                f"{len(candidates)} non-negative integers, not one"
            ),
        )
    return candidates[0], (lo, hi), ""


def _owned_bins(mark: Mark, bins: list[Bin]) -> list[int]:
    """The bins whose printed label centre lies inside *mark*'s footprint.

    This is the whole of bin assignment, and it is deliberately not a
    containment test against a derived interval. A histogram's mark spans its
    bin, so the bin's label centre is inside it and the neighbouring centres --
    a full bin away on either side -- are not. A mark that spans several bins,
    as a staircase's level does, owns exactly those. A mark that owns NOTHING
    is a mark this reader cannot place, and every bin it touches is unresolved
    rather than quietly read as empty.
    """
    return [i for i, b in enumerate(bins) if mark.x0 <= b.centre <= mark.x1]


def _doubted_by(strays: list[Mark], b: Bin) -> bool:
    """A mark this reader could not place overlaps this bin's interval."""
    return any(m.x1 > b.lo and m.x0 < b.hi for m in strays)


def read_solid_series(
    name: str,
    frame: Frame,
    cal: YCalibration,
    bins: list[Bin],
    marks: list[Mark],
) -> SeriesReading:
    """A bar series: filled rectangles standing on the axis."""
    bars = _resting_bars(frame, cal.residual, marks)
    if not bars:
        return SeriesReading(
            name=name,
            style=SOLID_FILL,
            presence=PRESENCE_UNRESOLVED,
            detail=(
                "no filled bar of this series is drawn anywhere in the panel, so the "
                "series being absent and every bin being zero are not distinguishable "
                "from this panel's geometry"
            ),
        )
    owned: dict[int, list[Mark]] = {}
    strays: list[Mark] = []
    for bar in bars:
        mine = _owned_bins(bar, bins)
        # A histogram bar spans exactly one bin by construction, so owning
        # none and owning several are the same evidence failure: the drawing
        # does not establish which bin this bar counts. Publishing it in every
        # bin it covers would state its height once per bin and invent the
        # difference. (The dashed reader does NOT share this rule -- a
        # staircase level legitimately runs across several bins.)
        if len(mine) != 1:
            strays.append(bar)
            continue
        owned.setdefault(mine[0], []).append(bar)
    cells: list[Cell] = []
    for i, b in enumerate(bins):
        here = owned.get(i, [])
        if _doubted_by(strays, b):
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=(
                        "a bar overlaps this bin but does not cover exactly one bin's "
                        "printed label centre -- it covers none, or it spans several -- "
                        "so which bin it belongs to is not established"
                    ),
                    baseline_y=frame.baseline,
                )
            )
            continue
        if len(here) > 1:
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=f"{len(here)} bars of this series cover this bin's label centre",
                    baseline_y=frame.baseline,
                )
            )
            continue
        if not here:
            inside = frame.x0 <= b.lo and b.hi <= frame.x1
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=INTEGER if inside else UNRESOLVED,
                    count=0 if inside else None,
                    interval=(0.0, 0.0),
                    detail=(
                        "the bin lies inside the drawn plot and carries no bar; this "
                        "series' bars rest on the axis, so a zero bar is invisible by "
                        "construction and the empty bin is the observation"
                        if inside
                        else "the bin is not wholly inside the drawn plot, so it was not observed"
                    ),
                    baseline_y=frame.baseline,
                    empty_bin_observed=inside,
                )
            )
            continue
        bar = here[0]
        height = frame.baseline - bar.y0
        uncertainty = cal.residual + bar.tolerance
        count, interval, why = _resolve(height, uncertainty, cal)
        cells.append(
            Cell(
                bin_label=b.label,
                status=INTEGER if count is not None else UNRESOLVED,
                count=count,
                interval=interval,
                detail=why,
                bar_bbox=(bar.x0, bar.y0, bar.x1, bar.y1),
                top_y=bar.y0,
                baseline_y=frame.baseline,
            )
        )
    return SeriesReading(name=name, style=SOLID_FILL, presence=PRESENT, cells=tuple(cells))


def read_dashed_series(
    name: str,
    frame: Frame,
    cal: YCalibration,
    bins: list[Bin],
    marks: list[Mark],
) -> SeriesReading:
    """A staircase series: a dashed outline over the bins.

    The outline is a level function of x. Its horizontal runs give the level
    where they run; everywhere else inside the drawn plot the level is the
    axis, because the axis is already stroked there and an outline lying on it
    adds no ink. That reading is not assumed -- it is CHECKED against every
    vertical riser: a riser must join the level on its left to the level on its
    right. One riser that does not means the outline was not reconstructed, and
    the whole series goes ``UNRESOLVED`` rather than publishing a staircase the
    page does not draw.

    That check is about the risers that exist. A bin no run covers needs the
    opposite: the page must SHOW the outline at the axis beside it, either by
    the riser that brings it down or by a neighbouring run already drawn on the
    axis. Where the neighbouring level is there and neither witness is, the bin
    is ``UNRESOLVED`` -- see the empty-bin branch below. Both witnesses are
    held to the same half-count bound ``_resolve`` holds every height to, so a
    stroke too thick to locate the axis certifies nothing by either route.
    """
    inside = [
        m
        for m in marks
        if m.dashed and frame.x0 <= m.x0 and m.x1 <= frame.x1 and m.y1 <= frame.baseline + 1e-6
    ]
    if not inside:
        return SeriesReading(
            name=name,
            style=DASHED_STROKE,
            presence=PRESENCE_UNRESOLVED,
            detail=(
                "no dashed outline of this series is drawn anywhere in the panel, so "
                "the series being absent and every bin being zero are not "
                "distinguishable from this panel's geometry"
            ),
        )
    runs = [m for m in inside if m.horizontal]
    risers = [m for m in inside if m.vertical and not m.horizontal]
    # An outline is read as runs and risers, so every piece of it drawn inside
    # the plot has to BE one. A generator is free to emit the whole staircase
    # as a single compound path, and the drawing then reports one bounding box
    # that is neither horizontal nor vertical -- the Fed SEP pages do exactly
    # this, nine path items under one rectangle. Dropping such a piece and
    # reading on is how the reader came to publish a hard zero in every bin of
    # a series the page visibly draws a staircase for (#735): with no run and
    # no riser left, every bin falls to the axis and every zero looks observed.
    # The outline was not reconstructed, so nothing about it is established.
    unread = [m for m in inside if not m.horizontal and not m.vertical]
    if unread:
        m = min(unread, key=lambda m: (m.x0, m.y0))
        why = (
            f"the outline is drawn as a path this reader cannot decompose -- the piece "
            f"spanning [{m.x0:.2f}, {m.y0:.2f}] to [{m.x1:.2f}, {m.y1:.2f}] is neither a "
            "horizontal run nor a vertical riser, so the levels it draws are not "
            "recoverable from the drawing operators"
        )
        return SeriesReading(
            name=name,
            style=DASHED_STROKE,
            presence=PRESENT,
            cells=tuple(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=why,
                    baseline_y=frame.baseline,
                )
                for b in bins
            ),
            detail=why,
        )

    def level_at(x: float) -> float:
        covering = [m for m in runs if m.x0 - m.tolerance <= x <= m.x1 + m.tolerance]
        if not covering:
            return frame.baseline
        return min(covering, key=lambda m: abs(m.cx - x)).cy

    # A riser is probed half a bin to either side, not a hair's breadth: the
    # runs it joins START at it, so a probe inside their own stroke tolerance
    # lands on both of them at once and the step disappears. Half a bin is the
    # nearest distance at which a histogram outline's level is unambiguous --
    # its levels change only at bin edges -- and it is derived from the bins
    # the page printed, not chosen.
    probe = min(b.hi - b.lo for b in bins) / 2.0 if bins else 0.0
    broken = ""
    for v in risers:
        step = max(v.tolerance, cal.residual)
        left, right = level_at(v.x0 - probe), level_at(v.x0 + probe)
        ends = sorted((v.y0, v.y1))
        if not (
            abs(min(left, right) - ends[0]) <= step and abs(max(left, right) - ends[1]) <= step
        ):
            broken = (
                f"a riser of the outline at x={v.x0:.2f} spans "
                f"[{v.y0:.2f}, {v.y1:.2f}] but joins levels {left:.2f} and {right:.2f}"
            )
            break
    if broken:
        return SeriesReading(
            name=name,
            style=DASHED_STROKE,
            presence=PRESENT,
            cells=tuple(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=broken,
                    baseline_y=frame.baseline,
                )
                for b in bins
            ),
            detail=broken,
        )

    strays = [m for m in runs if not _owned_bins(m, bins)]
    cover = {i: [m for m in runs if i in _owned_bins(m, bins)] for i in range(len(bins))}

    def descent_at(x: float, seg: Mark) -> str:
        """``""`` when the outline is drawn coming down to the axis at *x*.

        Otherwise the reason it is not established, in the page's own terms.
        Every bound here is measured off the drawing -- the riser's own half
        stroke width, the run's, and the calibration residual -- and it is held
        to the SAME half-count rule ``_resolve`` holds every height to. Without
        that, a stroke thicker than the per-participant pitch would let a
        descent stopping most of a participant above the axis count as reaching
        it: the one number such a panel published would be the one number its
        own geometry could not support.
        """
        slack = max(seg.tolerance, cal.residual)
        coarse = False
        stopped = False
        for v in risers:
            bound = max(v.tolerance, slack)
            if abs(v.cx - x) > bound:
                continue
            if abs(max(v.y0, v.y1) - frame.baseline) > bound:
                stopped = True
                continue
            if bound >= cal.half_count_points:
                coarse = True
                continue
            return ""
        if coarse:
            return (
                "a riser is drawn there, but its own edge uncertainty is not below half "
                "a count, so it does not establish that the outline reached the axis"
            )
        if stopped:
            return "the riser drawn there stops short of the axis"
        return "no riser of the outline is drawn descending to the axis there"

    cells: list[Cell] = []
    for i, b in enumerate(bins):
        covering = cover[i]
        if _doubted_by(strays, b):
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=(
                        "a run of the outline overlaps this bin but covers no bin's "
                        "printed label centre, so its bin is not established"
                    ),
                    baseline_y=frame.baseline,
                )
            )
            continue
        if len(covering) > 1:
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=UNRESOLVED,
                    count=None,
                    interval=(0.0, 0.0),
                    detail=(
                        "the outline draws more than one level over this bin, so the "
                        "bin's own level is not a single measurement"
                    ),
                    baseline_y=frame.baseline,
                )
            )
            continue
        if not covering:
            observed = frame.x0 <= b.lo and b.hi <= frame.x1
            # An uncovered bin is the axis only where the page SHOWS the
            # outline coming down to it, and the question is about the whole
            # undrawn stretch, not about two array indices: the evidence for a
            # bin in the MIDDLE of a gap is the descent at the far end of that
            # gap, which is one bin away or five. So walk out in each direction
            # to the nearest bin the outline says anything about, and ask that
            # one. A bin whose own level this reader could not resolve is
            # evidence MISSING, never evidence not required -- it is exactly
            # the case where the drawing is least trustworthy. The detail
            # describes what was drawn, because these details are the audit
            # trail behind every published zero.
            missing: list[str] = []
            supported: list[str] = []
            for step in (-1, 1):
                j = i + step
                while 0 <= j < len(bins) and not cover[j] and not _doubted_by(strays, bins[j]):
                    j += step
                if not 0 <= j < len(bins):
                    continue
                near = cover[j]
                if len(near) != 1 or _doubted_by(strays, bins[j]):
                    missing.append(
                        f"the level over {bins[j].label} is not itself established, so "
                        "it cannot witness a descent to the axis"
                    )
                    continue
                seg = near[0]
                # The walk's other admissible witness: the outline already
                # drawn ON the axis over the neighbour, which needs no descent
                # because it never left. It is held to the same half-count rule
                # as the descent beside it -- a stroke too thick to locate the
                # axis within half a participant cannot certify a zero by this
                # route either, or the reader would publish, out of one panel,
                # a number witnessed by a level it refused in that same panel.
                on_axis = max(seg.tolerance, cal.residual)
                if abs(seg.cy - frame.baseline) <= on_axis:
                    if on_axis >= cal.half_count_points:
                        missing.append(
                            f"the level over {bins[j].label} is drawn within its own edge "
                            "uncertainty of the axis, but that uncertainty is not below "
                            "half a count, so it does not establish that the outline is "
                            "on the axis"
                        )
                    else:
                        supported.append(f"the outline runs on the axis over {bins[j].label}")
                    continue
                why = descent_at(seg.x1 if j < i else seg.x0, seg)
                if why:
                    missing.append(
                        f"where the outline leaves the level over {bins[j].label}, {why}"
                    )
                else:
                    supported.append(
                        f"the outline is drawn descending to the axis beside {bins[j].label}"
                    )
            if observed and missing:
                cells.append(
                    Cell(
                        bin_label=b.label,
                        status=UNRESOLVED,
                        count=None,
                        interval=(0.0, 0.0),
                        detail=(
                            "the outline draws no level over this bin, and "
                            + "; ".join(missing)
                            + ", so the outline stopping short of this bin and the "
                            "outline falling to zero over it are the same picture"
                        ),
                        baseline_y=frame.baseline,
                    )
                )
                continue
            cells.append(
                Cell(
                    bin_label=b.label,
                    status=INTEGER if observed else UNRESOLVED,
                    count=0 if observed else None,
                    interval=(0.0, 0.0),
                    detail=(
                        (
                            "the outline draws no level over this bin while the axis is "
                            "stroked across it, and "
                            + (
                                "; ".join(supported)
                                if supported
                                else "the outline draws no level anywhere on either side "
                                "of it for it to descend from"
                            )
                            + ", so the level here is the axis"
                        )
                        if observed
                        else "the bin is not wholly inside the drawn plot, so it was not observed"
                    ),
                    baseline_y=frame.baseline,
                    empty_bin_observed=observed,
                )
            )
            continue
        seg = covering[0]
        height = frame.baseline - seg.cy
        uncertainty = cal.residual + seg.tolerance
        count, interval, why = _resolve(height, uncertainty, cal)
        cells.append(
            Cell(
                bin_label=b.label,
                status=INTEGER if count is not None else UNRESOLVED,
                count=count,
                interval=interval,
                detail=why,
                bar_bbox=(max(seg.x0, b.lo), seg.cy, min(seg.x1, b.hi), frame.baseline),
                top_y=seg.cy,
                baseline_y=frame.baseline,
            )
        )
    return SeriesReading(name=name, style=DASHED_STROKE, presence=PRESENT, cells=tuple(cells))
