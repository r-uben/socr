"""Vector chart-cluster detection and bounding-box expansion (TR-2)."""

from __future__ import annotations

import statistics

from socr.core.box_clusters import cluster_box_indices
from socr.tables.lane_gate import _SPLIT_GAP_MIN_PT

# ---------------------------------------------------------------------------
# Chart-clip helpers (TR-2)
# ---------------------------------------------------------------------------
# Minimum area (pt²) for a vector drawing cluster to be considered a chart.
# Reuses the same constant as figures/extractor.py CHART_MIN_CLUSTER_AREA.
# Defined here independently to avoid a cross-module import cycle.
_CHART_MIN_CLUSTER_AREA_PT2: float = 120.0 * 120.0  # 14 400 pt²

# Gap (pt) used when clustering drawing bboxes into chart regions.
# Reuses the same value as figures/extractor.py CLUSTER_GAP = 30.
_CHART_CLUSTER_GAP_PT: float = 30.0


def _to_rgb(channel) -> tuple[float, float, float] | None:
    """One declared colour as RGB, or ``None`` when its shape is unknown.

    PyMuPDF hands back whatever space the operator declared: one number for
    grey, three for RGB, four for CMYK. Comparing those as tuples would call
    CMYK white a different colour from RGB white, so each is converted into the
    one space. The CMYK conversion is the standard one; nothing here is tuned.
    """
    try:
        values = [float(c) for c in channel]
    except (TypeError, ValueError):
        return None
    if len(values) == 1:
        grey = values[0]
        return (grey, grey, grey)
    if len(values) == 3:
        return (values[0], values[1], values[2])
    if len(values) == 4:
        cyan, magenta, yellow, black = values
        return (
            (1.0 - cyan) * (1.0 - black),
            (1.0 - magenta) * (1.0 - black),
            (1.0 - yellow) * (1.0 - black),
        )
    return None


def _same_colour(a, b) -> bool:
    """Two declared colours are the same ink, compared in one space."""
    left, right = _to_rgb(a), _to_rgb(b)
    if left is None or right is None:
        return False
    return all(round(x, 6) == round(y, 6) for x, y in zip(left, right, strict=True))


#: An unpainted PDF page shows white, so that is the ground until a drawing
#: paints another one over the whole page.
_DEFAULT_GROUND: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _page_ground(page, drawings) -> tuple[float, float, float]:
    """The colour this page shows where nothing is drawn on top of it.

    A generator that wants a dark page paints one opaque fill over the whole of
    it; the last such fill is what a reader sees behind everything else. With
    no such fill the ground is the page's own white. Derived from the drawings
    themselves -- no constant, and no measurement of the rendered pixels.
    """
    try:
        page_rect = page.rect
    except Exception:  # pragma: no cover - defensive
        return _DEFAULT_GROUND
    ground = _DEFAULT_GROUND
    for d in drawings:
        if "f" not in str(d.get("type") or ""):
            continue
        fill = d.get("fill")
        rect = d.get("rect")
        if fill is None or rect is None:
            continue
        alpha = d.get("fill_opacity")
        if alpha is not None and float(alpha) < 1.0:
            continue
        covers = (
            rect.x0 <= page_rect.x0
            and rect.y0 <= page_rect.y0
            and rect.x1 >= page_rect.x1
            and rect.y1 >= page_rect.y1
        )
        if covers:
            as_rgb = _to_rgb(fill)
            if as_rgb is not None:
                ground = as_rgb
    return ground


def _paints_nothing(d, ground: tuple[float, float, float]) -> bool:
    """True when the drawing lays down no ink the page can show.

    A drawing paints only through the channels it declares: a fill if its
    operator fills, a stroke if its operator strokes. A channel shows nothing
    when it is absent, when its opacity is zero, or when its colour is the
    GROUND the drawing sits on -- the colour the page shows there anyway. That
    ground is derived from the page's own drawings by ``_page_ground`` and
    defaults to white, so there is no threshold and no colour literal standing
    in for a page that was never looked at. White is not privileged: on a page
    painted dark, a white shape is ink and a shape in the page's own dark
    colour is not, which is the opposite of what a white test would say.

    This matters because clustering asks which drawings are near each other.
    An invisible container rectangle drawn around a panel is not near the next
    panel's ink in any sense a reader can see, yet it touches it: the Fed SEP
    projection pages wrap each dot-plot panel in a white-on-white rectangle
    whose slabs sit half a point apart, and counting those as ink merged all
    five panels into one region (#735).
    """
    kind = str(d.get("type") or "")
    fill, stroke = d.get("fill"), d.get("color")
    fill_alpha = d.get("fill_opacity")
    stroke_alpha = d.get("stroke_opacity")
    fill_alpha = 1.0 if fill_alpha is None else float(fill_alpha)
    stroke_alpha = 1.0 if stroke_alpha is None else float(stroke_alpha)

    def shows(channel, painted: bool, alpha: float) -> bool:
        if not painted or channel is None or alpha <= 0:
            return False
        return not _same_colour(channel, ground)

    return not (shows(fill, "f" in kind, fill_alpha) or shows(stroke, "s" in kind, stroke_alpha))


def _drawing_bboxes(page) -> list[tuple[float, float, float, float]]:
    """Return (x0, y0, x1, y1) for every non-degenerate VISIBLE drawing on *page*.

    A drawing that paints nothing (see ``_paints_nothing``) is not ink and is
    excluded: it can neither anchor a cluster nor bridge two.

    Returns [] on error or when there are no drawings.
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    ground = _page_ground(page, drawings)
    boxes: list[tuple[float, float, float, float]] = []
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        if _paints_nothing(d, ground):
            continue
        x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
        if x1 > x0 or y1 > y0:  # skip zero-area point/line markers
            boxes.append((x0, y0, x1, y1))
    return boxes


def _union_find_clusters(
    boxes: list[tuple[float, float, float, float]],
    gap: float,
) -> list[tuple[float, float, float, float]]:
    """Cluster *boxes* by proximity (boxes within *gap* pt of each other merge).

    Returns the merged bbox for each cluster as (x0, y0, x1, y1).
    """
    merged: list[tuple[float, float, float, float]] = []
    for indices in cluster_box_indices(boxes, gap):
        x0 = min(boxes[i][0] for i in indices)
        y0 = min(boxes[i][1] for i in indices)
        x1 = max(boxes[i][2] for i in indices)
        y1 = max(boxes[i][3] for i in indices)
        merged.append((x0, y0, x1, y1))
    return merged


# GH-372 / GH-377: a stroke whose bbox is many times longer than it is thick is
# a RULE (a booktabs \toprule/\midrule, a tabular frame line), not a data mark.
# LaTeX's heaviest table rule (\heavyrulewidth = 0.08em ≈ 1pt at text sizes)
# spanning even half a column (≥ 200pt) gives a thickness/span ratio ≤ 0.005,
# and a stroked line's bbox is thinner still; the flattest thick stroke that
# should count as a chart mark on its own (a drawn line segment with real
# vertical extent) sits well above 0.02. Only the thick-stroke branch consults
# this — fills and coloured strokes are deliberately untouched, so a chart
# whose axis is a thick rule still qualifies through its other marks.
# GH-377: the ratio is evaluated per path item rather than on the drawing's union
# rect, because some PDF generators pack all parallel rules of a table into a single
# drawing path whose overall bounding box appears fat even though every individual
# stroke item is flat. The drawing-rect ratio is retained only as a fallback when
# item records are absent or cannot be safely interpreted.
# Known limitation, accepted: a chart whose ONLY mark is a single flat
# axis-aligned thick stroke (no fill, no colour, no frame for GH-150 A1's
# framed-cluster path) is geometrically indistinguishable from a table rule
# and is now missed — that shape is judged rarer than the booktabs tables
# this gate protects (GH-372).
_RULE_THINNESS_RATIO: float = 0.02


def _point_coords(p: object) -> tuple[float, float] | None:
    """Safely extract (x, y) coordinates from a Point object or tuple/list."""
    try:
        if hasattr(p, "x") and hasattr(p, "y"):
            return float(p.x), float(p.y)
        if isinstance(p, (tuple, list)) and len(p) >= 2:
            return float(p[0]), float(p[1])
        return None
    except Exception:
        return None


def _rect_coords(r: object) -> tuple[float, float, float, float] | None:
    """Safely extract (x0, y0, x1, y1) bounds from a Rect object or tuple/list."""
    try:
        if hasattr(r, "x0") and hasattr(r, "y0") and hasattr(r, "x1") and hasattr(r, "y1"):
            x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        elif hasattr(r, "rect"):
            return _rect_coords(r.rect)
        elif isinstance(r, (tuple, list)) and len(r) >= 4:
            x0, y0, x1, y1 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        else:
            return None
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
    except Exception:
        return None


def _drawing_item_bbox(item: object) -> tuple[float, float, float, float] | None:
    """Return axis-aligned bounding box (x0, y0, x1, y1) for a drawing item.

    Handles PyMuPDF drawing path records:
    - 'l': line segment ("l", p1, p2)
    - 're': rectangle ("re", rect, ...)
    - 'qu': quad ("qu", quad, ...)
    - 'c': cubic Bézier curve ("c", p1, p2, p3, p4)

    Returns None if item is malformed or an unsupported record kind. Never raises.
    """
    try:
        if not isinstance(item, (tuple, list)) or not item:
            return None
        kind = item[0]
        if kind == "l" and len(item) >= 3:
            pts = [_point_coords(item[1]), _point_coords(item[2])]
            if any(p is None for p in pts):
                return None
            xs = [p[0] for p in pts]  # type: ignore[index]
            ys = [p[1] for p in pts]  # type: ignore[index]
            return min(xs), min(ys), max(xs), max(ys)
        if kind == "re" and len(item) >= 2:
            return _rect_coords(item[1])
        if kind == "qu" and len(item) >= 2:
            q = item[1]
            if hasattr(q, "rect"):
                return _rect_coords(q.rect)
            if hasattr(q, "ul") and hasattr(q, "ur") and hasattr(q, "ll") and hasattr(q, "lr"):
                pts = [
                    _point_coords(q.ul),
                    _point_coords(q.ur),
                    _point_coords(q.ll),
                    _point_coords(q.lr),
                ]
                if any(p is None for p in pts):
                    return None
                xs = [p[0] for p in pts]  # type: ignore[index]
                ys = [p[1] for p in pts]  # type: ignore[index]
                return min(xs), min(ys), max(xs), max(ys)
            if isinstance(q, (tuple, list)) and len(q) == 4:
                if all(isinstance(v, (int, float)) for v in q):
                    return _rect_coords(q)
                pts = [_point_coords(p) for p in q]
                if any(p is None for p in pts):
                    return None
                xs = [p[0] for p in pts]  # type: ignore[index]
                ys = [p[1] for p in pts]  # type: ignore[index]
                return min(xs), min(ys), max(xs), max(ys)
            return None
        if kind == "c" and len(item) >= 5:
            pts = [
                _point_coords(item[1]),
                _point_coords(item[2]),
                _point_coords(item[3]),
                _point_coords(item[4]),
            ]
            if any(p is None for p in pts):
                return None
            xs = [p[0] for p in pts]  # type: ignore[index]
            ys = [p[1] for p in pts]  # type: ignore[index]
            return min(xs), min(ys), max(xs), max(ys)
        return None
    except Exception:
        return None


# Maximum thickness (pt) of a neutral/black filled rectangle that is still a
# table rule or border corner joint rather than a chart bar or area fill (#1502).
# Fed Greenbook filled table rules measure <= 0.96pt (booktabs heavy rules ~1.2pt);
# 1.5pt rejects table rules while keeping >=2pt monochrome chart bars and dot markers.
_FILLED_RULE_MAX_THICKNESS_PT: float = 1.5


def _is_chromatic_fill(fill) -> bool:
    """True when *fill* is a non-grayscale colour (e.g. a coloured chart curve or bar)."""
    rgb = _to_rgb(fill)
    if rgb is None:
        return False
    return (max(rgb) - min(rgb)) > 0.05


def _has_non_rule_fill_mark(d: dict, rect) -> bool:
    """True when a filled drawing carries genuine 2D chart ink rather than hairline
    black/grey table rules or border corner joints (GH-1502).

    Only suppresses a filled drawing when every primitive is an explicit thin
    rectangle/quad (``re``/``qu``) with ``min(w, h) <= _FILLED_RULE_MAX_THICKNESS_PT``.
    Filled polygons built from line/curve primitives (``l``/``c``, e.g. step-area
    charts or small black dot markers) are judged by the whole path rect so they
    are never discarded as zero-thickness edges.
    """
    if _is_chromatic_fill(d.get("fill")):
        return True
    rect_is_2d = min(rect.x1 - rect.x0, rect.y1 - rect.y0) > _FILLED_RULE_MAX_THICKNESS_PT
    items = d.get("items")
    if not items:
        return rect_is_2d
    for item in items:
        if not item or item[0] not in ("re", "qu"):
            return rect_is_2d
        bbox_item = _drawing_item_bbox(item)
        if bbox_item is None:
            return rect_is_2d
        ix0, iy0, ix1, iy1 = bbox_item
        if min(ix1 - ix0, iy1 - iy0) > _FILLED_RULE_MAX_THICKNESS_PT:
            return True
    return False


def _has_filled_rects_or_thick_strokes(page, bbox: tuple[float, float, float, float]) -> bool:
    """Return True if the drawing cluster in *bbox* contains chart-like marks.

    Chart-like = filled rectangles (bars, area fills) or strokes wider than
    hairline. Self-contained approximation of the extractor's data-marks
    signal (kept import-free to avoid cycles from figures/extractor.py
    ``_has_vector_data_marks``) — NOT a mirror: the semantics already differ
    (any ``'f'``/``'fs'`` non-rule fill, any chromatic stroke colour --
    neutral grey/black excluded per GH-1514 -- width > 1.0 plus at least
    one non-rule-shaped path item (with legacy rect fallback), vs. the
    extractor's coloured-fill-or-thick-stroke check with a neutral-colour
    carve-out). As of GH-150 A1, ``has_chart_marks`` additionally accepts
    framed thin-stroke clusters via ``_has_framed_data_cluster``, which this
    function does not implement.
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return False
    x0, y0, x1, y1 = bbox
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        # Check the drawing overlaps the cluster bbox
        if rect.x0 > x1 or rect.x1 < x0 or rect.y0 > y1 or rect.y1 < y0:
            continue
        d_type = d.get("type", "")
        # Filled rect (bars, area fills) — unless every filled primitive is a
        # neutral/black hairline table rule or border corner joint (GH-1502).
        if d_type in ("f", "fs") and _has_non_rule_fill_mark(d, rect):
            return True
        # Chromatic stroke (non-grey colour = chart line). Neutral grey
        # strokes (grey-stroked table rules) must not qualify via colour
        # alone; a grey thick 2D-extent mark still qualifies via the width
        # branch below (GH-1514).
        color = d.get("color") or d.get("stroke_color")
        if _is_chromatic_fill(color):
            return True
        # Thick stroke (> 1pt width) or non-black neutral grey stroke (GH-1514) —
        # unless every path item is rule-shaped.  GH-372: a booktabs table's own
        # >1pt rules cleared this branch, reclassifying the whole table as a chart.
        # GH-1514: grey-stroked table rules are also rule-shaped and rejected here,
        # while genuine 2D grey diagonal/curved hairline chart lines still qualify.
        # GH-377: evaluate geometry per item rather than on d["rect"] (the
        # union AABB of all items in the path) so multiple parallel rules
        # packed into a single get_drawings() path do not look like one fat mark.
        width = d.get("width", 0.0) or 0.0
        is_nonblack_stroke = bool(color and color != (0, 0, 0) and color != (0.0, 0.0, 0.0))
        if width > 1.0 or is_nonblack_stroke:
            items = d.get("items")
            if not items:
                span = max(rect.x1 - rect.x0, rect.y1 - rect.y0)
                thickness = min(rect.x1 - rect.x0, rect.y1 - rect.y0)
                if span > 0.0 and thickness / span > _RULE_THINNESS_RATIO:
                    return True
            else:
                has_valid_items = False
                fallback_to_rect = False
                for item in items:
                    bbox_item = _drawing_item_bbox(item)
                    if bbox_item is None:
                        fallback_to_rect = True
                        break
                    has_valid_items = True
                    ix0, iy0, ix1, iy1 = bbox_item
                    ispan = max(ix1 - ix0, iy1 - iy0)
                    ithickness = min(ix1 - ix0, iy1 - iy0)
                    if ispan > 0.0 and ithickness / ispan > _RULE_THINNESS_RATIO:
                        return True
                if fallback_to_rect or not has_valid_items:
                    span = max(rect.x1 - rect.x0, rect.y1 - rect.y0)
                    thickness = min(rect.x1 - rect.x0, rect.y1 - rect.y0)
                    if span > 0.0 and thickness / span > _RULE_THINNESS_RATIO:
                        return True
    return False


def chart_region_bboxes(page) -> list[object]:
    """Return ``fitz.Rect`` bboxes covering chart-drawing clusters on *page*.

    Uses the same union-find clustering as ``figures/extractor.py`` but is
    self-contained to avoid import cycles.  Each qualifying cluster
    (area >= ``_CHART_MIN_CLUSTER_AREA_PT2`` AND has chart-like marks) is
    expanded by the page's own median inter-word-row gap so that nearby text
    labels (axis tick values, year labels below bars) fall inside the returned
    bbox and are excluded from the table rowizer.

    The margin is derived from the page's word geometry — no fixed pt constant.
    Returns ``[]`` when there are no qualifying chart clusters or on error.

    Framed thin-stroke clusters that ``has_chart_marks`` accepts through
    ``_has_framed_data_cluster`` are deliberately not boxed here. #1269 measured 6 Fed
    pages where the two differ: the chart reader refused every region even when given
    the census boxes, and on one page the census frames were text boxes, so widening
    this would delete prose. The difference is recorded per page as
    ``chart_floor_abstention.census_chart_marks``.

    Never raises.
    """
    return [expanded for _core, expanded in chart_region_clusters(page)]


def chart_region_clusters(page) -> list[tuple[tuple[float, float, float, float], object]]:
    """``(drawing cluster, expanded bbox)`` per chart region, in ``chart_region_bboxes`` order.

    The cluster is the union of the region's own drawings (no margin); the bbox is that cluster
    expanded as ``chart_region_bboxes`` documents, to the page's left edge included. A caller
    that needs where the chart is DRAWN, rather than where its labels might be, wants the
    cluster (#1276: the crop must not run across the neighbouring column). Never raises.
    """
    return _expanded_clusters(page, require_marks=True)


def sized_drawing_clusters(page) -> list[tuple[tuple[float, float, float, float], object]]:
    """``(drawing cluster, expanded bbox)`` for EVERY drawing cluster large enough to be a chart.

    :func:`chart_region_clusters` without its mark gate (#1393). That gate
    (``_has_filled_rects_or_thick_strokes``) is what keeps ruled tables out of the chart
    inventory, and it also drops a chart drawn only with thin strokes (a line chart): Fed p000
    has six panels and the inventory holds the one bar chart. A caller that has to account for
    the charts the inventory MISSES needs the clusters it threw away; deciding which of them
    are charts is that caller's job. Never raises.
    """
    return _expanded_clusters(page, require_marks=False)


def _expanded_clusters(
    page, *, require_marks: bool
) -> list[tuple[tuple[float, float, float, float], object]]:
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return []

    boxes = _drawing_bboxes(page)
    if not boxes:
        return []

    clusters = _union_find_clusters(boxes, _CHART_CLUSTER_GAP_PT)

    # Compute the page's median inter-word-row gap for the expansion margin.
    # Falls back to _SPLIT_GAP_MIN_PT when the page has too few word rows.
    try:
        words = page.get_text("words")
    except Exception:
        words = []
    ys_all = sorted({round(w[1]) for w in words}) if words else []
    if len(ys_all) >= 2:
        gaps = [ys_all[i + 1] - ys_all[i] for i in range(len(ys_all) - 1)]
        row_margin = statistics.median(gaps)
    else:
        row_margin = _SPLIT_GAP_MIN_PT

    result: list[tuple[tuple[float, float, float, float], object]] = []
    for cx0, cy0, cx1, cy1 in clusters:
        area = (cx1 - cx0) * (cy1 - cy0)
        if area < _CHART_MIN_CLUSTER_AREA_PT2:
            continue
        if require_marks and not _has_filled_rects_or_thick_strokes(page, (cx0, cy0, cx1, cy1)):
            continue
        # Expand the bbox to capture nearby text labels.
        #
        # Vertical expansion: one row-height margin above and below to capture
        # year labels (below the bars) and chart title (above).
        #
        # Horizontal expansion: axis tick labels appear to the LEFT of the
        # chart's vertical axis line (the leftmost drawing element).  Tick
        # labels are typically 1-3 characters wide (~10-25pt at small fonts)
        # and positioned a few pt to the left of the axis.  A single
        # row_margin may not reach them (e.g. tick labels at x=54 with
        # chart x0=73 and row_margin=13 → expanded x0=60 still misses x=54).
        # To reliably capture them, extend x0 to 0 (page left edge): tick
        # labels are the only content to the left of the axis in the chart's
        # y-band, so this is safe.  On the right side, row_margin is enough.
        pw = page.rect.width
        ph = page.rect.height
        expanded = fitz.Rect(
            0.0,  # left: extend to page left edge to capture axis tick labels
            max(0.0, cy0 - row_margin),
            min(pw, cx1 + row_margin),
            min(ph, cy1 + row_margin),
        )
        result.append(((cx0, cy0, cx1, cy1), expanded))
    return result


def _word_in_any_bbox(w: tuple, bboxes: list) -> bool:
    """Return True if word *w* falls inside any of the given ``fitz.Rect`` bboxes.

    Only the word's top-left corner (x0, y0) is checked — the standard
    convention for PyMuPDF word-in-region tests.
    """
    wx, wy = w[0], w[1]
    for b in bboxes:
        if b.x0 <= wx <= b.x1 and b.y0 <= wy <= b.y1:
            return True
    return False
