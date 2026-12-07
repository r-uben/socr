"""PDF text direction, page furniture relegation, and upright rotation helpers.

Extracted from :mod:`socr.core.born_digital` (W3-04). All public and internal
symbols remain re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("socr.core.born_digital")


#: Left-to-right text. Exempt from relegation on every page — see
#: ``block_is_page_furniture``.
_HORIZONTAL = (1.0, 0.0)

#: Decimal places used when comparing PyMuPDF line directions. They are unit
#: vectors, so three places distinguish the axis-aligned cases (1,0) / (0,1) /
#: (0,-1) while absorbing float noise in text set at a slight angle.
_DIR_PRECISION = 3


def dominant_text_direction(blocks: list) -> tuple[float, float]:
    """The page's prevailing writing direction, from its own line dirs.

    Derived from the page, never assumed to be horizontal: a rotated scan or a
    CJK vertical layout has a different prevailing direction, and hard-coding
    ``(1, 0)`` would classify every line on such a page as furniture.
    """
    tally: dict[tuple[float, float], int] = {}
    for block in blocks:
        for line in block.get("lines", []) or []:
            d = line.get("dir", (1.0, 0.0))
            key = (round(float(d[0]), _DIR_PRECISION), round(float(d[1]), _DIR_PRECISION))
            tally[key] = tally.get(key, 0) + 1
    if not tally:
        return (1.0, 0.0)
    return max(tally.items(), key=lambda kv: kv[1])[0]


def block_is_page_furniture(block: dict, dominant: tuple[float, float]) -> bool:
    """True when a block runs against the page's prevailing text direction.

    Publisher stamps ride the page margin rotated 90 degrees — "Downloaded from
    https://academic.oup.com/..." on every page of a JSTOR/OUP download. Spliced
    into prose they wreck its reading order.

    Callers RELEGATE such blocks to the end of the page; they must not delete
    them. Rotated text is not proof of worthlessness — a chart's axis labels and a
    rotated table header are also counter-directional, and are content. Direction
    is evidence about layout only (#145 review).

    Direction is the discriminator because it is a fact about the block rather
    than a guess about its words: matching on "Downloaded from" would be a
    publisher-specific string list that rots, while a stamp set at 90 degrees to
    the body text is structurally distinguishable on any page, in any language.

    A block with no directional lines is NOT furniture — absence of evidence must
    not delete text (#145).

    HORIZONTAL TEXT IS NEVER FURNITURE, even when it is the minority direction on
    its page. A page whose table is set landscape has a ROTATED dominant
    direction, and without this exemption the rule deletes the one horizontal
    block on it — which on the reference document is the running head carrying
    the page number, and a page number is citable content. Suppressing a stray
    publisher stamp is worth little; deleting a page number is precisely the loss
    this module exists to prevent, so the asymmetry is deliberate.
    """
    dirs = [
        (
            round(float(line.get("dir", dominant)[0]), _DIR_PRECISION),
            round(float(line.get("dir", dominant)[1]), _DIR_PRECISION),
        )
        for line in block.get("lines", []) or []
    ]
    if not dirs:
        return False
    return all(d != dominant and d != _HORIZONTAL for d in dirs)


def upright_rotation_degrees(direction: tuple[float, float]) -> int:
    """Degrees to rotate a page so its dominant text reads horizontally.

    DERIVED from the page's own writing direction, never guessed. ``direction``
    is the unit vector ``dominant_text_direction`` returns, so the angle that
    restores it to ``(1, 0)`` is simply its negated bearing. A guess is not an
    acceptable substitute: on the reference document ``(0, -1)`` needs 90 and
    ``prerotate(270)`` yields an upside-down page, which is no better for a model
    than the sideways original.

    Returns 0 for horizontal text and for the all-zero vector, matching
    :func:`text_direction_is_rotated`: absence of directional evidence must not
    cause a rotation (#145).

    Snapped to a right angle. Text set at a slight skew shares this code path,
    and rotating by an arbitrary angle would resample the glyphs for no gain --
    the model tolerates a few degrees of skew, and only the quadrant matters.
    """
    import math

    dx, dy = float(direction[0]), float(direction[1])
    if dx == 0.0 and dy == 0.0:
        return 0
    bearing = math.degrees(math.atan2(dy, dx))
    return int(round(-bearing / 90.0) * 90) % 360


def upright_rotation_for(page, clip=None) -> int:
    """Rotation in degrees making ``page``'s text read horizontally.

    With ``clip=None``, inspects the whole page's text direction. With a clip
    (a fitz.Rect or tuple bbox), inspects text direction within that region.

    When a clip is provided:
    - If the clip contains text lines, returns the rotation for the clip's
      dominant direction, ignoring the page-wide direction.
    - If the clip contains no text lines, falls back to the page-level rotation.
    - If clipped inspection raises an exception, returns 0 immediately (fail-open)
      rather than falling back to the page-derived rotation.

    Returns 0 whenever the page/clip is uninspectable, has no directional
    evidence, or cannot be inspected -- rendering unrotated is the status quo, so
    a failure here must never be worse than not having tried (fail-open by design).
    """
    try:
        if clip is None:
            blocks = page.get_text("dict").get("blocks", [])
        else:
            blocks = page.get_text("dict", clip=clip).get("blocks", [])
    except Exception:
        if clip is not None:
            return 0
        else:
            return 0

    if clip is not None:
        has_clipped_line = False
        for block in blocks:
            for line in block.get("lines", []) or []:
                text = "".join(span.get("text", "") for span in line.get("spans", []) or [])
                if text.strip():
                    has_clipped_line = True
                    break
            if has_clipped_line:
                break

        if not has_clipped_line:
            try:
                blocks = page.get_text("dict").get("blocks", [])
            except Exception:
                return 0

    if not blocks:
        return 0

    # GH-310: the fail-open guard wrapped only get_text. dominant_text_direction
    # and upright_rotation_degrees sat outside it, so a malformed ``dir`` -- or
    # any raise in either -- propagated out of a helper documented as
    # fail-open, aborting the crop extract() (whose call precedes _render_crop's
    # own error boundary, so its never-raises contract failed) and the OCR
    # render loop that now delegates here.
    #
    # One wrap, in the shared helper, covers every caller: #309 hoisted this, so
    # a second try at each call site would be the duplication that hoist removed.
    try:
        return upright_rotation_degrees(dominant_text_direction(blocks))
    except Exception:
        # Logged, not swallowed (GH-424 review). Fail-open must not mean
        # invisible: if either helper regresses, every page renders unrotated
        # and nothing anywhere says why. Debug level keeps a malformed `dir` on
        # one page from being noise, while `exc_info` keeps it diagnosable.
        logger.debug("upright_rotation_for: direction inspection failed", exc_info=True)
        return 0


def text_direction_is_rotated(direction: tuple[float, float]) -> bool:
    """True when a page's dominant text direction runs off the horizontal axis.

    ``abs(dy) >= abs(dx)`` is an axis comparison — which axis the text run lies
    closer to — not a numeric threshold; it reuses the same unit-vector line
    directions as ``dominant_text_direction`` and introduces no new constant.

    Ties (45 degrees, where ``abs(dx) == abs(dy)``) fail closed to rotated: the
    y-clustering rowizer that assembles reading order from line positions is
    provably wrong at 45 degrees, so a tied direction must not be treated as
    safely horizontal.

    The exact all-zero vector ``(0.0, 0.0)`` stays horizontal, per the
    absence-of-evidence precedent (#145, see ``block_is_page_furniture`` above:
    "A block with no directional lines is NOT furniture — absence of evidence
    must not delete text"). A page with no directional evidence at all must not
    be routed as rotated on the strength of that absence.
    """
    if direction == (0.0, 0.0):
        return False
    return abs(direction[1]) >= abs(direction[0])


def rotated_text_is_shredded(blocks: list, direction: tuple[float, float]) -> bool:
    """True when a rotated page's extracted lines are pieces of ONE text run.

    #263. On a rotated page the extractor sometimes breaks a single caption
    into one "line" per glyph run and emits them in y-order, i.e. reversed.
    The reference page (Kaminska-Mumtaz-Sustek p38) ships 177 characters over
    47 lines, 32 of them two characters or fewer::

        MC / O / F / round / a / ields / y / n / i / anges / h / c / requency

    Read off that page's own ``get_text("dict")``, every one of those lines
    carries ``dir=(0.0, -1.0)`` and ``bbox`` x-extent ``491.8 .. 503.7`` --
    the SAME column -- with y-extents that butt directly against each other
    (``94.5..113.7``, ``113.7..122.8``, ``122.5..130.1``, ...). They are not
    lines. They are one line the extractor cut up, and the cuts are visible in
    the geometry: two genuine lines of rotated text sit side by side in
    *different* columns and each spans the column's whole length, whereas two
    pieces of one run share a column and are adjacent along it.

    So the predicate compares each break against the page's own type size:

    * two lines are considered at all only when their extents PERPENDICULAR to
      the text direction overlap -- they sit on the same baseline column;
    * the break between them is **spurious** when their separation ALONG the
      text direction is non-negative (they do not overlap, so they are not
      stacked lines) and no larger than the thinner line's own perpendicular
      extent, which is that line's glyph height on this page. A gap smaller
      than one glyph height on a shared baseline is an inter-word space, not a
      line break;
    * every other pair is a genuine break.

    The verdict is ``spurious > genuine``: a comparison between two counts the
    page itself produces. There is no threshold to tune, and nothing here is
    calibrated against a corpus.

    A fraction-of-short-lines test was measured and REJECTED. Over the 11
    rotated born-digital pages in the reference corpus it cannot separate the
    defect from a chart: Pflueger-Rinaldi p37 extracts 67 short lines out of 95
    and is perfectly sound -- they are axis tick labels (``0 5 10 15 20``) --
    while its caption reads back verbatim. This predicate fires on 1 of those
    11 pages, the one known-damaged page, and on none of the other 10.

    ``blocks`` is ``page.get_text("dict")["blocks"]``; ``direction`` is the
    page's dominant text direction. Fewer than two comparable lines means no
    break to judge, and the answer is False -- the same absence-of-evidence
    rule the rest of this module follows (#145).
    """
    along = 1 if abs(direction[1]) >= abs(direction[0]) else 0
    perp = 1 - along
    spans: list[tuple[float, float, float, float]] = []
    for block in blocks or []:
        for line in block.get("lines", []) or []:
            bbox = line.get("bbox")
            if not bbox:
                continue
            text = "".join(span.get("text", "") for span in line.get("spans", []) or [])
            if not text.strip():
                continue
            line_dir = (
                round(float(line.get("dir", direction)[0]), _DIR_PRECISION),
                round(float(line.get("dir", direction)[1]), _DIR_PRECISION),
            )
            if line_dir != direction:
                continue
            spans.append((bbox[perp], bbox[perp + 2], bbox[along], bbox[along + 2]))
    if len(spans) < 2:
        return False
    # Column first, then position down the column: consecutive entries are the
    # pairs a reader would see as adjacent.
    spans.sort(key=lambda s: ((s[0] + s[1]) / 2.0, s[2]))
    spurious = genuine = 0
    for (p0, p1, a0, a1), (q0, q1, b0, b1) in zip(spans, spans[1:]):
        if min(p1, q1) - max(p0, q0) <= 0:
            genuine += 1  # different columns: a real line break
            continue
        separation = max(b0 - a1, a0 - b1)
        glyph_height = min(p1 - p0, q1 - q0)
        if 0 <= separation <= glyph_height:
            spurious += 1
        else:
            genuine += 1
    return spurious > genuine
