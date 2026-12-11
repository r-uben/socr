"""#635 Stage 1: y-axis calibration and legend binding."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from socr.figures.chart_geometry import Bin, Frame, Mark, WordRow

logger = logging.getLogger("socr.figures.chart_reader")

#: Drawing styles a series can be drawn in.
SOLID_FILL = "solid_fill"
DASHED_STROKE = "dashed_stroke"

_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)$")


@dataclass(frozen=True)
class YCalibration:
    """Points per unit, fitted to the labelled ticks and checked against the rest.

    ``residual`` is the largest absolute disagreement, in points, between the
    fit and any observation used to check it -- every labelled tick plus the
    axis line, which the fit must place at zero. It is carried into every
    count interval, so a calibration that barely closed produces wide
    intervals and therefore ``UNRESOLVED`` cells, rather than confident wrong
    integers.
    """

    points_per_unit: float
    zero_y: float
    pairs: tuple[tuple[float, float], ...]
    residual: float
    checked_ticks: int

    @property
    def half_count_points(self) -> float:
        """Δy/(2Δn): the distance on the page that half a count occupies."""
        return abs(self.points_per_unit) / 2.0

    def value(self, y: float) -> float:
        return (self.zero_y - y) / abs(self.points_per_unit)

    def to_dict(self) -> dict:
        return {
            "points_per_unit": self.points_per_unit,
            "zero_y": self.zero_y,
            "tick_pairs": [list(p) for p in self.pairs],
            "residual_points": self.residual,
            "ticks_checked": self.checked_ticks,
            "half_count_points": self.half_count_points,
        }


def _numeric(text: str) -> float | None:
    stripped = text.strip().replace(",", "")
    return float(stripped) if _NUM_RE.match(stripped) else None


def calibrate_y(frame: Frame, rows: list[WordRow]) -> YCalibration | None:
    """Fit value -> y from the numeric words drawn beside the stroked ticks.

    A tick's label is the numeric word whose vertical centre is nearest that
    tick and which is drawn OUTSIDE the plot's horizontal span -- where an
    axis label goes and where no bar, outline or bin label can be. The pairing
    window is half the smallest gap between two ticks, so a label can never be
    claimed by the wrong tick, and there is no tolerance to pick.

    Fitted by least squares over at least two labelled ticks, then CHECKED:
    against every labelled tick, and against the axis line, which a scale read
    off a chart whose bars rest on the axis must place at zero. The largest
    disagreement becomes ``residual``.
    """
    ticks = list(frame.tick_ys)
    if len(ticks) < 2:
        return None
    gaps = [b - a for a, b in zip(ticks, ticks[1:], strict=False)]
    window = min(abs(g) for g in gaps) / 2.0
    if window <= 0:
        return None
    candidates = [
        r for r in rows if (r.x1 < frame.x0 or r.x0 > frame.x1) and _numeric(r.text) is not None
    ]
    pairs: list[tuple[float, float]] = []
    for tick in ticks:
        near = [r for r in candidates if abs(r.cy - tick) <= window]
        if len(near) != 1:
            continue
        value = _numeric(near[0].text)
        if value is None:  # pragma: no cover - filtered above
            continue
        pairs.append((value, tick))
    if len(pairs) < 2:
        logger.debug("chart_reader: fewer than two labelled ticks; no calibration")
        return None
    n = len(pairs)
    mean_v = sum(v for v, _y in pairs) / n
    mean_y = sum(y for _v, y in pairs) / n
    denom = sum((v - mean_v) ** 2 for v, _y in pairs)
    if denom <= 0:
        return None
    slope = sum((v - mean_v) * (y - mean_y) for v, y in pairs) / denom
    if slope >= 0:
        # y grows downward on a PDF page, so a larger value must sit HIGHER.
        logger.debug("chart_reader: y scale is not inverted; refusing")
        return None
    zero_y = mean_y - slope * mean_v
    residual = max(abs(y - (zero_y + slope * v)) for v, y in pairs)
    residual = max(residual, abs(frame.baseline - zero_y))
    return YCalibration(
        points_per_unit=abs(slope),
        zero_y=zero_y,
        pairs=tuple(pairs),
        residual=residual,
        checked_ticks=n,
    )


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendEntry:
    """A series name bound to the drawing STYLE of the swatch beside it."""

    name: str
    style: str
    swatch: tuple[float, float, float, float]

    def to_dict(self) -> dict:
        return {"name": self.name, "style": self.style, "swatch": list(self.swatch)}


def read_legend(frame: Frame, marks: list[Mark], rows: list[WordRow], bins: list[Bin]):
    """Legend entries in this panel: ``(entries, swatch marks, unresolved names)``.

    A legend swatch is a mark that does NOT rest on the axis, is not a data
    mark, and has a word-row drawn beside it naming it. The name is that row's
    text, as drawn. The style comes from the swatch's geometry -- a filled
    rectangle, or a dashed stroke -- never from its colour, which no part of
    this module reads.

    A DATA mark is one that spans at least a whole bin AND covers that bin's
    printed label centre: that conjunction is what a histogram bar or a
    staircase level over a bin does, and it is what a swatch does not. Either
    half alone rejects real evidence. Requiring only the second discarded the
    legend outright on the Fed SEP pages from Dec 2020 to Dec 2023, whose
    legend is set inside the plot directly above a bin label, so both swatches
    covered a label centre and the whole figure lost its series names (#735).
    Requiring only the first sits on a knife edge, since a staircase run one
    bin wide is drawn a shade narrower than the interval derived from the
    label centres it lies between.

    Naming is held to two geometric conditions, both read off the page:

    * the name is drawn BESIDE the swatch -- their painted extents overlap
      vertically. Half the swatch's stroke width, which this used to ask for,
      is a window of nothing at all for the zero-height dashed rule a legend
      uses for a dashed series: it is 0.23pt on the 2025 SEP pages, the text
      baseline sits 0.29pt off, and the dashed series was lost on the strength
      of a stroke width (#735);
    * the token nearest the swatch on that row is drawn INSIDE the plot's
      horizontal span. That is the same discriminator ``calibrate_y`` uses in
      reverse: an axis tick label is set OUTSIDE the span, where no bar,
      outline or bin label can be. Without it a staircase run, which is a data
      mark the width test alone lets through, takes the y tick label standing
      far to its right on the same line for a series name.

    A swatch drawn as a shape this reader cannot decompose into a run or a
    riser -- a curve, most concretely -- is positionally and by naming a
    legend candidate exactly like any other, but its style cannot be read off
    a bbox that may not reflect what the operator drew (#746). Dropping it
    the way a genuine data riser is dropped would make the series it names
    vanish with nothing recording that it was ever drawn (#807: found after
    #746 shipped, by a curved swatch specifically). So it is not entered as a
    styled :class:`LegendEntry` -- its style is not established -- it is
    named in ``unresolved`` instead, for the caller to surface as an
    unresolved series rather than silence.
    """
    if not bins:
        return [], [], []
    entries: list[LegendEntry] = []
    swatches: list[Mark] = []
    unresolved: list[tuple[str, str]] = []
    narrowest = min(b.hi - b.lo for b in bins)
    for m in marks:
        if abs(m.y1 - frame.baseline) <= max(m.tolerance, 1e-6):
            continue
        # A swatch is a horizontal sample of the series' ink: a filled rectangle
        # or a stroked run. The vertical risers of a staircase are neither, and
        # excluding them here is what stops a tick label standing to their right
        # from being read as a series name. A mark that is none of filled,
        # horizontal or vertical is not a riser -- it is a shape this reader
        # cannot decompose (a curve, most concretely) -- so it is carried
        # through, rather than dropped here, to be named ``unresolved`` below
        # if it turns out to sit where a swatch does (#807).
        shape_unreadable = not m.filled and not m.horizontal and not m.vertical
        if not (m.filled or m.horizontal) and not shape_unreadable:
            continue
        if (m.x1 - m.x0) >= narrowest and any(m.x0 <= b.centre <= m.x1 for b in bins):
            continue
        style = SOLID_FILL if m.filled else (DASHED_STROKE if m.dashed else "")
        if not style and not shape_unreadable:
            continue
        # A candidate name is a row drawn to the swatch's right whose nearest
        # token to it is INSIDE the plot's horizontal span. A y tick label
        # standing far to the right on the same line is also "to the right",
        # and the span is what tells the two apart -- the same discriminator
        # ``calibrate_y`` uses in reverse to find a tick's label.
        named = []
        for r in rows:
            if r.x0 <= m.x1:
                continue
            beside = min(
                (tok for tok in r.tokens if tok[0] > m.x1), key=lambda tok: tok[0], default=None
            )
            if beside is not None and frame.x0 <= beside[0] <= frame.x1:
                named.append(r)
        # The name is the row the swatch is set AGAINST: the one whose own
        # painted extent contains the swatch's centre. Legend rows in a stacked
        # legend are drawn almost x-aligned, so which row a swatch belongs to
        # is a vertical fact and only a vertical fact -- ordering the
        # candidates by their left edge picked the wrong line of the SEP
        # legends by a third of a point (#735). Where two rows contain it the
        # nearer one to the swatch's right edge is taken.
        named = [r for r in named if r.y0 <= m.cy <= r.y1]
        if not named:
            continue
        label = min(named, key=lambda r: r.x0)
        # The name is what is drawn beside the swatch, and only that. A word
        # row is every word the page set at that height, so a y tick label at
        # the far edge joins the legend's own row: the SEP 2022 pages would
        # have published a series called "September projections 20", a name
        # the page never wrote. The same span test that admitted the row picks
        # the tokens out of it.
        name = " ".join(
            text for cx, _w, text in label.tokens if cx > m.x1 and frame.x0 <= cx <= frame.x1
        ).strip()
        if not name:
            continue
        if shape_unreadable:
            unresolved.append(
                (
                    name,
                    "this series' legend swatch is drawn as a path this reader cannot "
                    "decompose into a run or a riser (a curve, or another shape whose "
                    "bounding box may not reflect what the operator drew), so its style "
                    "and its data marks were not read",
                )
            )
            continue
        entries.append(LegendEntry(name=name, style=style, swatch=(m.x0, m.y0, m.x1, m.y1)))
        swatches.append(m)
    # A style named twice in one legend names nothing.
    styles = [e.style for e in entries]
    if len(set(styles)) != len(styles):
        logger.debug("chart_reader: legend binds one style to two names; refusing")
        return [], swatches, unresolved
    return entries, swatches, unresolved
