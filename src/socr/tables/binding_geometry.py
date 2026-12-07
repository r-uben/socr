"""Reconstruct native table rows, numeric lanes, and column header paths."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from socr.tables.grid_parser import Grid, _SPEC_NUMBER_RE
from socr.tables.native_verifier import (
    _WELL_SEPARATED_GAP_PT,
    _cluster_x_positions,
    _lane_count_from_words,
    _normalize_binding_numeric_token,
    _well_separated_lanes_in_row,
    is_numeric_token,
    strip_presentation,
)


# --------------------------------------------------------------------------
# Native geometry — row bands, lanes, row paths
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _NativeRow:
    y: float
    row_path: tuple[str, ...]
    is_parent: bool  # value-less panel/section row (zero numeric tokens)
    # lane -> (token text, ambiguous) for every numeric token in this row,
    # keyed by the lane index it clustered into (may be ambiguous).
    lane_tokens: dict[int, tuple[str, bool]]
    multiset: Counter  # N2-normalized numeric tokens in this row, for A2 anchoring
    band_ambiguous: bool  # this row's own y-band is not well-separated from a neighbour
    # GH-367: native word bboxes so adjudication can crop the paint bind()
    # compared against, without re-deriving geometry. Diagnostic only —
    # never consulted by conviction logic.
    lane_bboxes: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    label_bbox: tuple[float, float, float, float] | None = None
    # GH-624b: (basefont, rounded size, bold) for this row's label text, from
    # the optional ``spans`` argument to ``bind()``. None when no spans were
    # supplied, or when the label's own spans disagree on font -- either way
    # font evidence abstains rather than guesses (see ``_label_font_signature``).
    label_font: tuple[str, int, bool] | None = None
    # GH-692 P2: the UNROUNDED companion to ``label_font``'s size bucket.
    # ``label_font``'s ``round(size)`` is correct for font EQUALITY (bucketing
    # near-identical sizes as "the same font" is the point), but the widened
    # merge's one-em indent tolerance is a GEOMETRIC distance, and a rounded
    # value is the wrong thing to measure a distance with -- see
    # ``_label_font_size``. Same abstain policy as ``label_font``.
    label_font_size: float | None = None


# PyMuPDF span ``flags`` bit for bold (see ``get_text("dict")`` docs): bit 4.
_SPAN_FLAGS_BOLD_BIT = 2**4


def _span_is_bold(span: dict) -> bool:
    """Bold via the documented PyMuPDF signals only -- no heuristic of our own."""
    flags = span.get("flags") or 0
    basefont = (span.get("font") or "").lower()
    return bool(flags & _SPAN_FLAGS_BOLD_BIT) or "bold" in basefont


def _bbox_overlaps(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """True when two ``(x0, y0, x1, y1)`` boxes overlap in both x and y (strict)."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0)


def _overlapping_label_spans(
    spans: list[dict], label_bbox: tuple[float, float, float, float] | None
) -> list[dict]:
    """Spans from *spans* that carry text/bbox and overlap *label_bbox*.

    Shared by ``_label_font_signature`` (font/rounded-size/bold bucket, for
    equality) and ``_label_font_size`` (the unrounded size, for geometric
    distance) so both read exactly the same evidence for the same row --
    only what each does with a span's ``size`` field differs.
    """
    if not spans or label_bbox is None:
        return []
    overlapping = []
    for span in spans:
        bbox = span.get("bbox")
        text = (span.get("text") or "").strip()
        if not bbox or not text:
            continue
        if not _bbox_overlaps(tuple(bbox), label_bbox):
            continue
        overlapping.append(span)
    return overlapping


def _label_font_signature(
    spans: list[dict], label_bbox: tuple[float, float, float, float] | None
) -> tuple[str, int, bool] | None:
    """(basefont, rounded size, bold) for the spans overlapping *label_bbox*.

    None on no spans, no overlap, disagreement among the overlapping spans,
    or an overlapping span that is MISSING a font attribute -- ambiguous or
    absent span evidence abstains rather than guesses, same as a missing
    ``spans`` argument (GH-624b design constraint 2). An overlapping span
    that carries text/bbox but not font/size/flags must never fall back to
    the invented defaults (``""``/``0``/``False``) that a second such
    incomplete span could then spuriously "agree" with -- Astra P1's
    round-4 finding: absence of evidence is not evidence of sameness.
    """
    overlapping = _overlapping_label_spans(spans, label_bbox)
    if not overlapping:
        return None
    signatures: set[tuple[str, int, bool]] = set()
    for span in overlapping:
        font = span.get("font")
        size = span.get("size")
        flags = span.get("flags")
        if not font or size is None or flags is None:
            return None
        signatures.add((font, round(size), _span_is_bold(span)))
    if len(signatures) != 1:
        return None
    return next(iter(signatures))


def _label_font_size(
    spans: list[dict], label_bbox: tuple[float, float, float, float] | None
) -> float | None:
    """The UNROUNDED font point size for the spans overlapping *label_bbox*.

    GH-692 P2 (Astra, confirmed by execution): ``_label_font_signature``'s
    ``round(size)`` bucket is correct for font EQUALITY, but reusing that
    same rounded value as a GEOMETRIC one-em distance is wrong -- a label at
    size 6.49 rounds to 6 (a genuinely merging 6.25pt continuation then
    reads as exceeding a 6pt tolerance) and a label at 6.51 rounds to 7 (a
    genuine 6.75pt nested child then reads as fitting inside a 7pt
    tolerance). This mirrors ``_label_font_signature``'s own overlap and
    abstain-on-disagreement logic exactly (same spans, same bbox, same
    "ambiguous or absent evidence is not evidence of sameness" posture) so
    the two never see different evidence for the same row -- it just keeps
    the size unrounded for callers that need a distance, not a bucket.
    """
    overlapping = _overlapping_label_spans(spans, label_bbox)
    if not overlapping:
        return None
    sizes: set[float] = set()
    for span in overlapping:
        size = span.get("size")
        if size is None:
            return None
        sizes.add(size)
    if len(sizes) != 1:
        return None
    return next(iter(sizes))


def _union_word_bbox(words: list) -> tuple[float, float, float, float] | None:
    if not words:
        return None
    return (
        min(w[0] for w in words),
        min(w[1] for w in words),
        max(w[2] for w in words),
        max(w[3] for w in words),
    )


def _row_label(words_in_band: list, lane_of: dict[float, int]) -> str:
    """The stub label: every word before the row's first bound data-lane
    token. A numeric row stub (e.g. a year used as the row's own label) is
    not in ``lane_of`` (see :func:`_native_lane_geometry`), so it lands here
    as label text instead of being swallowed as a phantom data column
    (MAJOR 4)."""
    return _row_label_and_bbox(words_in_band, lane_of)[0]


def _row_label_and_bbox(
    words_in_band: list, lane_of: dict[float, int]
) -> tuple[str, tuple[float, float, float, float] | None]:
    sorted_words = sorted(words_in_band, key=lambda w: w[0])
    first_data_x = next((w[0] for w in sorted_words if lane_of.get(w[0]) is not None), None)
    label_words = [w for w in sorted_words if first_data_x is None or w[0] < first_data_x]
    label = " ".join(w[4] for w in label_words).strip()
    return label, _union_word_bbox(label_words)


def _boxes_vertically_overlap(left: tuple, right: tuple) -> bool:
    """True when two ``(x0, y0, x1, y1, ...)`` word boxes overlap in y.

    Strict: boxes that merely touch are not overlapping. Same predicate the
    numeric-marker fold below already uses on extracted boxes; no distance
    tolerance is introduced.
    """
    return min(left[3], right[3]) > max(left[1], right[1])


def _boxes_horizontally_overlap(left: tuple, right: tuple) -> bool:
    """True when two ``(x0, y0, x1, y1, ...)`` word boxes overlap in x.

    Strict, same convention as :func:`_boxes_vertically_overlap`. Used by
    the line-identity fold below to refuse merging two GROUPS whose words
    occupy the same x-range: a torn printed line's two halves are disjoint
    in x (one half ends where the other begins), while two stacked table
    rows sharing spurious line-identity metadata typically each have their
    own label lane and value lane and so overlap in x. No tolerance or
    threshold — the x-ranges themselves are the evidence.

    This is necessary but NOT sufficient, and GH-600 overstated it as
    holding "by construction". Two stacked rows can be x-disjoint — one row
    carrying content only on the left, the next only on the right — and
    such a pair passes this check while being a row collapse. What refuses
    that shape is the single-word restriction documented in
    :func:`_assign_bands` (GH-862), not this function.
    """
    return min(left[2], right[2]) > max(left[0], right[0])


def _assign_bands(words: list) -> tuple[list[float], dict[float, int]]:
    """Assign rowizer-compatible y groups without chaining adjacent rows.

    ``rowize_from_word_list`` uses ``round(y0)`` as its row key. Keep that
    exact partition as the STARTING point here: unlike x-lane clustering, it
    cannot make a run of nearby printed rows collapse into one band. But two
    words on the SAME printed line can round to different integer tops when
    their true tops straddle a ``.5`` boundary (GH-600), tearing one printed
    line into two ``round(y0)`` groups -- including when both halves carry a
    number, which the fold below used to refuse to touch.

    Fold group B into group A when (1) B's PyMuPDF ``(block_no, line_no)``
    metadata points to exactly ONE other group A, corroborated by an exact
    bbox intersection against one of A's own words, AND (2) A holds STRICTLY
    MORE words on that shared line identity than B does. Both are evidence
    already present in the data -- word membership and a word count -- not a
    distance tolerance or proximity radius. Folding is symmetric in numeric
    content (either group may carry numbers) and resolved by union-find so a
    chain of shared-line groups collapses transitively into one band.

    The word-count majority direction is what makes this safe to generalize
    past the old numeric-free-only restriction. Two round(y0) groups that
    are genuinely separate table rows but happen to carry identical
    ``(block_no, line_no)`` metadata (a synthetic/degenerate input; real
    PyMuPDF extraction keys separate visual lines separately) can satisfy
    the uniqueness-plus-overlap test in BOTH directions if their row content
    physically overlaps in y -- see
    ``test_vertical_band_ambiguity_from_word_extents_not_lane_gap_constant``.
    Requiring the destination to hold strictly more words breaks that tie:
    two same-size rows never fold into each other, so the pre-existing
    row-extent-overlap ambiguity flag still fires for them. A genuinely torn
    printed line is the opposite shape -- one or a few words diverge from a
    line whose OTHER words agree, so the majority side is unambiguous.

    Symmetric folding was also measured safe against catastrophic
    over-merging on real PDF metadata: a column of 29 stacked "-"
    placeholders sharing one PyMuPDF ``(block_no, line_no)`` (MPR corpus)
    each round to a DIFFERENT ``round(y0)`` and are each one printed row;
    naively keying on ``(block_no, line_no)`` alone would collapse all 29
    into one row. Here they are not merged, because each dash's line-mates
    resolve to 28 OTHER candidate destinations, not a unique one -- the same
    uniqueness guard that protects the original marker fold protects this
    generalization too.

    A group is still never folded when doing so is ambiguous. On the
    measured fixture (doc04 p3 ``1t`` under ``ROTATED PCs``) the subscript
    is a different ``(block_no, line_no)`` from its parent, its box top sits
    inside the parent height (also true of a short overlapping annotation
    such as ``(a)``), and the page's shorter-glyph height class mixes the
    ``1t`` with an on-line ``∗``, so the line-identity destination set has
    more than one member and the fold abstains rather than guess.

    A MULTI-word group is folded only across an ADJACENT band key (GH-862).
    Two or more words already form their own horizontal run, and a horizontal
    run of words at a shared top IS what a table row is; re-attaching one run
    to another across a real vertical gap is a row collapse, not the repair of
    a torn line. ``1`` is the quantum of the ``round(y0)`` key function, so it
    is the widest span a rounding tear can produce — a derived quantity, not a
    tuned tolerance. A LONE displaced word may still fold further, because a
    raised marker (GH-330) legitimately lands several keys away; that is a
    DIFFERENT repair sharing this code path, and applying the tear rule to it
    indiscriminately is what makes a single-rule fix fail one shape or the
    other. Together the two arms refuse the shapes GH-600's x-guard let
    through: a third group bridging two rows that the x-guard refuses
    pairwise, and two stacked rows that happen to be x-disjoint because one
    carries content only on the left and the next only on the right. The
    residual cost is a LONE displaced word that is really its own short row
    (a one-word section label stacked under a data row) — that shape folds
    here and folded before GH-862 too; it is not closed by this change.

    Measured residual (GH-600 corpus scan, table-region words only): this
    fold resolves part of the torn printed lines found; the
    residual is concentrated in rotated text (a word run where consecutive
    words share x0 and vary in y0 instead of the reverse) -- there the "same
    printed line" words do not vertically overlap by construction, so this
    fold's evidence cannot corroborate them. That is the SAME rotated-content
    boundary this docstring already documents above, not a new one. Nearly
    all rotated-text residual in the corpus scan was on SEP dot-plot /
    projection-table pages, a known chart-content class handled outside
    native table binding (see GH-734/GH-739).
    """
    rows_by_y: dict[int, list] = {}
    for word in words:
        rows_by_y.setdefault(round(word[1]), []).append(word)

    if not rows_by_y:
        return [], {}

    # A metadata line may contain words split across more than one
    # round(y0) group. Retain every such group so folding is allowed only
    # when the line identity has a UNIQUE other destination.
    line_to_groups: dict[tuple[object, object], set[int]] = {}
    for y_key, row_words in rows_by_y.items():
        for word in row_words:
            line_to_groups.setdefault((word[5], word[6]), set()).add(y_key)

    parent: dict[int, int] = {y_key: y_key for y_key in rows_by_y}

    def _find(y_key: int) -> int:
        root = y_key
        while parent[root] != root:
            root = parent[root]
        while parent[y_key] != root:
            parent[y_key], y_key = root, parent[y_key]
        return root

    def _union(a: int, b: int) -> None:
        root_a, root_b = _find(a), _find(b)
        if root_a != root_b:
            parent[root_a] = root_b

    for y_key, row_words in rows_by_y.items():
        candidates = set()
        for word in row_words:
            for other_key in line_to_groups.get((word[5], word[6]), ()):
                if other_key == y_key:
                    continue
                if len(rows_by_y[other_key]) <= len(row_words):
                    continue  # only fold into a STRICTLY larger group
                # GH-862: a MULTI-word group is a horizontal run, and a
                # horizontal run of words at a shared top is what a table row
                # IS -- so it may only be re-attached across an ADJACENT band
                # key. 1 is the quantum of the round(y0) key function itself,
                # so it is the widest span a rounding tear can produce; it is
                # not a tuned tolerance. A LONE displaced word may fold
                # further, because a raised marker legitimately lands several
                # keys away (GH-330) -- that is a different repair sharing
                # this code path, and applying the tear rule to it is what
                # broke the superscript fixtures.
                if len(row_words) > 1 and abs(other_key - y_key) > 1:
                    continue
                # A displaced word is part of the same printed line when its
                # extracted box intersects one of the other group's own
                # words. This exact geometry guard keeps default/synthetic
                # metadata on distant headers and panel rows from being
                # treated as line evidence; no proximity radius is
                # introduced.
                if any(
                    _boxes_vertically_overlap(word, other_word)
                    for other_word in rows_by_y[other_key]
                ):
                    candidates.add(other_key)
        # A torn printed line's two halves are disjoint in x by
        # construction; two stacked table rows sharing spurious line
        # identity each have their own label/value lanes and so overlap in
        # x. Refuse any candidate whose words x-overlap the source group's
        # words -- that shape is two rows, not one torn line, regardless of
        # what the line-identity metadata and word count say.
        destinations = {
            other_key
            for other_key in candidates
            if not any(
                _boxes_horizontally_overlap(word, other_word)
                for word in row_words
                for other_word in rows_by_y[other_key]
            )
        }
        if len(destinations) == 1:
            _union(y_key, destinations.pop())

    group_keys = sorted({_find(y_key) for y_key in rows_by_y})
    group_to_band = {group_key: idx for idx, group_key in enumerate(group_keys)}
    y_to_band = {y_key: group_to_band[_find(y_key)] for y_key in rows_by_y}
    return [float(group_key) for group_key in group_keys], y_to_band


def _lane_well_separated(centers: list[float], idx: int) -> bool:
    if len(centers) < 2:
        return True
    neighbours = [abs(centers[idx] - c) for j, c in enumerate(centers) if j != idx]
    return min(neighbours) >= _WELL_SEPARATED_GAP_PT


def _ambiguous_bands(bands: dict[int, list], ordered_band_idxs: list[int]) -> set[int]:
    """Return bands whose word extents overlap an adjacent band's extent.

    Row ambiguity is a property of the extracted word boxes, not of their
    center pitch.  Compare only consecutive bands in reading order and use a
    strict overlap test, so boxes that merely touch are still unambiguous.
    Numeric-bearing bands use their numeric words for the extent: a displaced
    annotation marker folded into its owning line must not extend that line's
    binding band into a neighbouring row.  A value-less band uses all of its
    words because it has no numeric binding extent.
    """
    extents = {}
    for bidx in ordered_band_idxs:
        numeric_words = [word for word in bands[bidx] if is_numeric_token(word[4])]
        extent_words = numeric_words or bands[bidx]
        extents[bidx] = (
            min(word[1] for word in extent_words),
            max(word[3] for word in extent_words),
        )
    ambiguous: set[int] = set()
    for left_idx, right_idx in zip(ordered_band_idxs, ordered_band_idxs[1:]):
        left_y0, left_y1 = extents[left_idx]
        right_y0, right_y1 = extents[right_idx]
        if min(left_y1, right_y1) > max(left_y0, right_y0):
            ambiguous.update((left_idx, right_idx))
    return ambiguous


def _presentation_normalized_for_lanes(words: list) -> list:
    """Return *words* with each numeric token's TEXT replaced by its
    presentation-stripped form (``strip_presentation``); every other word,
    and every word's position, is untouched.

    ``_lane_count_from_words`` (imported from ``native_verifier``, shared
    with its other callers there and never modified here) selects numeric
    tokens with ``_NUM_TOKEN_RE.match`` on the RAW text. Row and header
    parsing in *this* module select numerics with ``is_numeric_token``,
    which strips presentation FIRST. Left to clash, a decorated native
    value — ``**23,126**`` (markdown bold), ``0.05∗∗`` (a Unicode
    significance star), ``$1.10`` (a currency prefix) — is exactly the
    ordinary shape of a typeset econometrics table (GH-103, GH-206), and
    would fail the raw predicate, drop out of ``_lane_count_from_words``
    entirely, and collapse the whole table's lane count to zero: the
    oracle abstains (fails safe, never falsely convicts) but on precisely
    the table shape it exists to check, reintroducing inside this module
    the same drop-class those two issues were filed to eliminate.

    Only TEXT is rewritten; x0/x1/y0/y1 — what lane clustering keys on —
    stay exactly as given, so the returned ``lane_of`` dict remains indexed
    by the caller's original, unmodified x-positions.
    """
    normalized = []
    for wd in words:
        text = wd[4]
        if is_numeric_token(text):
            stripped = strip_presentation(text)
            if _SPEC_NUMBER_RE.match(stripped):
                # Footnote markers like (1) sit beside row labels; they must not
                # become data lanes (RESF p.59 T2 and similar).
                wd = (wd[0], wd[1], wd[2], wd[3], "", *wd[5:])
            elif stripped != text:
                wd = (wd[0], wd[1], wd[2], wd[3], stripped, *wd[5:])
        normalized.append(wd)
    return normalized


def _native_lane_geometry(
    words: list, n_cand_cols: int | None = None
) -> tuple[int, dict[float, int], list[float]]:
    """Cluster numeric tokens into lanes, then drop any lane that is a STUB
    lane rather than a data lane (MAJOR 4).

    Lane clustering runs on a presentation-normalized copy of *words* (see
    ``_presentation_normalized_for_lanes``), so a decorated native value
    clusters into a lane under the SAME predicate (``is_numeric_token``)
    that row and header parsing use to select numeric tokens elsewhere in
    this module — the raw ``_lane_count_from_words`` predicate alone is
    NOT predicate-consistent with them (it does not know about
    markdown/Unicode presentation marks; ``is_numeric_token`` does).

    A numeric row label (e.g. a year used as the row's own stub, "2020")
    clusters into its own lane exactly like a genuine data column would —
    geometry alone cannot tell them apart. What distinguishes them: a stub
    is, in EVERY row where it appears, the leftmost word of that row —
    nothing, text or number, precedes it. A genuine data lane is preceded
    by the row's label text in at least one row (a row with a blank label
    is not proof either way, since it defers to the OTHER rows sharing that
    lane). Surviving lanes are re-indexed 0..k-1 left to right and their
    centres recomputed from the same x-positions this function clustered
    internally, so this is also the single place lane geometry is derived
    from — callers must not separately recompute lane centres with a
    different numeric predicate.
    """
    raw_count, raw_lane_of = _lane_count_from_words(_presentation_normalized_for_lanes(words))
    if raw_count == 0:
        return 0, {}, []

    _band_centers, y_to_band = _assign_bands(words)
    bands: dict[int, list] = {}
    for w in words:
        bands.setdefault(y_to_band[round(w[1])], []).append(w)

    always_leftmost: dict[int, bool] = {}
    for band_words in bands.values():
        if not band_words:
            continue
        leftmost_x = min(bw[0] for bw in band_words)
        for wd in band_words:
            li = raw_lane_of.get(wd[0])
            if li is None:
                continue
            here = wd[0] == leftmost_x
            always_leftmost[li] = (
                here if li not in always_leftmost else (always_leftmost[li] and here)
            )

    stub_candidates = {li for li, always in always_leftmost.items() if always}

    # The rowizer discovers lanes from every numeric word in its segment, but
    # its emitted grid is subsequently cleaned.  A numeric word that occurs in
    # an isolated band (for example a page number in a captured running head)
    # therefore has no data-cell counterpart: it cannot make a rowizer data
    # column.  Keep only lanes that participate in a band with at least two
    # numeric lanes.  The multi-lane requirement is structural evidence of a
    # table row, not a distance or density threshold; if no such band exists,
    # retain all lanes so a legitimate one-column table still binds.
    data_lanes: set[int] = set(range(raw_count))
    if n_cand_cols is not None and raw_count > n_cand_cols:
        data_lanes = set()
        for band_words in bands.values():
            band_lanes = {
                raw_lane_of[word[0]]
                for word in band_words
                if is_numeric_token(word[4])
                and not _SPEC_NUMBER_RE.match(strip_presentation(word[4]))
                and word[0] in raw_lane_of
            }
            if len(band_lanes) > 1:
                data_lanes.update(band_lanes)
        if not data_lanes:
            data_lanes = set(range(raw_count))

    # Lanes outside a multi-lane data band are the native equivalent of the
    # all-empty columns removed by ``_clean_grid``.  This is geometry-only
    # exclusion: candidate width may confirm the resulting count, but never
    # identifies one lane among several otherwise plausible lanes.
    surviving_raw = [i for i in range(raw_count) if i in data_lanes]
    if n_cand_cols is not None and len(surviving_raw) > n_cand_cols:
        surviving_set = set(surviving_raw)
        remaining_stub_candidates = stub_candidates & surviving_set
        if len(surviving_raw) == n_cand_cols + 1 and len(remaining_stub_candidates) == 1:
            surviving_raw = [i for i in surviving_raw if i not in remaining_stub_candidates]

    all_centers = _cluster_x_positions(sorted(set(raw_lane_of.keys())))
    remap = {raw: new for new, raw in enumerate(surviving_raw)}
    centers = [all_centers[i] for i in surviving_raw]
    lane_of = {x: remap[li] for x, li in raw_lane_of.items() if li in remap}
    lane_count = len(surviving_raw)

    # Indented sub-rows often shift numeric x slightly into extra lane clusters
    # (same 3 columns → 6 native lanes). Collapse to candidate width when known.
    if n_cand_cols is not None and lane_count > n_cand_cols and lane_count == 2 * n_cand_cols:
        order = sorted(range(lane_count), key=lambda i: centers[i])
        merge_map: dict[int, int] = {}
        new_centers = [0.0] * n_cand_cols
        counts = [0] * n_cand_cols
        for rank, old_li in enumerate(order):
            new_li = min(n_cand_cols - 1, (rank * n_cand_cols) // lane_count)
            merge_map[old_li] = new_li
            new_centers[new_li] += centers[old_li]
            counts[new_li] += 1
        centers = [
            (new_centers[i] / counts[i]) if counts[i] else centers[min(i, lane_count - 1)]
            for i in range(n_cand_cols)
        ]
        lane_of = {x: merge_map[li] for x, li in lane_of.items() if li in merge_map}
        lane_count = n_cand_cols

    return lane_count, lane_of, centers


def _native_rows(
    words: list, n_cand_cols: int | None = None, spans: list[dict] | None = None
) -> tuple[list[_NativeRow], list[float], list[int]]:
    """Parse native words into row bands with row paths and per-lane tokens.

    Header detection stops at the first band that is not "header-like".
    A band is header-like when (a) it has zero numeric tokens, or its
    numeric tokens are all spec-number decoration like "(1)", AND (b) at
    least one of its words sits over the data-lane x-span rather than only
    at the stub (row-label) position. (b) is what keeps a panel/section row
    ("Panel A:", flush against the stub column) from being mistaken for a
    column header merely because it happens to precede the first data row —
    C1 requires those value-less parent rows stay on the data side so their
    row path can prefix the rows beneath them.
    """
    band_centers, y_to_band = _assign_bands(words)
    if not band_centers:
        return [], [], []

    bands: dict[int, list] = {}
    for w in words:
        y_key = round(w[1])
        bands.setdefault(y_to_band[y_key], []).append(w)
    for b in bands.values():
        b.sort(key=lambda w: w[0])

    lane_count, lane_of, lane_centers = _native_lane_geometry(words, n_cand_cols)

    ordered_band_idxs = sorted(bands, key=lambda i: band_centers[i])

    def _is_header_band(band_words: list) -> bool:
        numeric = [w[4] for w in band_words if is_numeric_token(w[4])]
        genuine = [t for t in numeric if not _SPEC_NUMBER_RE.match(strip_presentation(t))]
        if genuine:
            return False
        if not lane_centers:
            return True
        lo, hi = lane_centers[0] - _WELL_SEPARATED_GAP_PT, lane_centers[-1] + _WELL_SEPARATED_GAP_PT
        return any(w[2] > lo and w[0] < hi for w in band_words)

    # --- find where the header region ends ---
    data_start = 0
    for pos, bidx in enumerate(ordered_band_idxs):
        if not _is_header_band(bands[bidx]):
            data_start = pos
            break
    else:
        data_start = len(ordered_band_idxs)

    header_positions = ordered_band_idxs[:data_start]
    data_positions = ordered_band_idxs[data_start:]
    ambiguous_bands = _ambiguous_bands(bands, ordered_band_idxs)

    rows: list[_NativeRow] = []
    prefix_stack: list[tuple[float, str]] = []  # (indent x0, label)

    for bidx in data_positions:
        band_words = bands[bidx]
        numeric_words = [
            w
            for w in band_words
            if is_numeric_token(w[4]) and not _SPEC_NUMBER_RE.match(strip_presentation(w[4]))
        ]
        data_words = [w for w in band_words if lane_of.get(w[0]) is not None]
        label, label_bbox = _row_label_and_bbox(band_words, lane_of)
        band_ambiguous = bidx in ambiguous_bands

        if not data_words and label:
            # value-less parent/panel row: push onto the indent stack and
            # keep it as its own row (C1's "value-less parent rows are kept").
            indent = min(w[0] for w in band_words)
            while prefix_stack and prefix_stack[-1][0] >= indent:
                prefix_stack.pop()
            row_path = tuple(p[1] for p in prefix_stack) + (label,)
            prefix_stack.append((indent, label))
            rows.append(
                _NativeRow(
                    y=band_centers[bidx],
                    row_path=row_path,
                    is_parent=True,
                    lane_tokens={},
                    multiset=Counter(),
                    band_ambiguous=band_ambiguous,
                    lane_bboxes={},
                    label_bbox=label_bbox,
                    label_font=_label_font_signature(spans, label_bbox),
                    label_font_size=_label_font_size(spans, label_bbox),
                )
            )
            continue

        row_path = tuple(p[1] for p in prefix_stack) + (label,)

        row_tokens = [(w[0], w[4], w) for w in numeric_words]
        row_lane_ids = {lane_of[x] for x, _, _ in row_tokens if x in lane_of}
        if len(row_lane_ids) >= 2:
            clean_lanes = set(
                _well_separated_lanes_in_row([(x, text) for x, text, _ in row_tokens], lane_of)
            )
        else:
            # `_well_separated_lanes_in_row` needs >= 2 lanes present in the
            # row to judge row-internal jitter and returns [] otherwise — a
            # lone data token isn't ambiguous merely because it's alone in
            # its row. Fall back to whether ITS lane is well separated from
            # its neighbours in the page-wide lane grid instead.
            clean_lanes = {li for li in row_lane_ids if _lane_well_separated(lane_centers, li)}

        lane_tokens: dict[int, tuple[str, bool]] = {}
        lane_bboxes: dict[int, tuple[float, float, float, float]] = {}
        multiset: Counter = Counter()
        for x, text, word in row_tokens:
            li = lane_of.get(x)
            if li is None:
                continue  # stub token (e.g. a numeric row label) — not a data cell
            token_ambiguous = band_ambiguous or li not in clean_lanes
            if li in lane_tokens:
                # two tokens landed in the same (band, lane) cell: collision.
                lane_tokens[li] = (lane_tokens[li][0], True)
            else:
                lane_tokens[li] = (text, token_ambiguous)
                lane_bboxes[li] = (word[0], word[1], word[2], word[3])
            multiset[_normalize_binding_numeric_token(text)] += 1

        rows.append(
            _NativeRow(
                y=band_centers[bidx],
                row_path=row_path,
                is_parent=False,
                lane_tokens=lane_tokens,
                multiset=multiset,
                band_ambiguous=band_ambiguous,
                lane_bboxes=lane_bboxes,
                label_bbox=label_bbox,
                label_font=_label_font_signature(spans, label_bbox),
                label_font_size=_label_font_size(spans, label_bbox),
            )
        )

    return rows, band_centers, header_positions


def _native_header_words(
    words: list, band_centers: list[float], header_band_idxs: list[int]
) -> list:
    """Return the raw word tuples belonging to header bands, in reading order."""
    out = []
    for w in words:
        y_key = round(w[1])
        idx = min(range(len(band_centers)), key=lambda i: abs(band_centers[i] - y_key))
        if idx in header_band_idxs:
            out.append(w)
    return out


# --------------------------------------------------------------------------
# Column header paths (A4 — spans proven by native geometry + candidate text)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnHeaderPath:
    lane: int
    path: tuple[str, ...]
    spans_lanes: int  # 1 = ordinary; >= 2 = a proven spanning header covers this many lanes
    unverifiable: bool = (
        False  # geometry suggested a span but the candidate text did not confirm it
    )


def _lane_boundaries(lane_centers: list[float]) -> list[tuple[float, float]]:
    """Half-open [lo, hi) x-ranges around each lane centre, midpoint-split."""
    n = len(lane_centers)
    bounds = []
    for i, c in enumerate(lane_centers):
        lo = -float("inf") if i == 0 else (lane_centers[i - 1] + c) / 2
        hi = float("inf") if i == n - 1 else (c + lane_centers[i + 1]) / 2
        bounds.append((lo, hi))
    return bounds


def _lanes_covered(
    word_x0: float, word_x1: float, boundaries: list[tuple[float, float]]
) -> list[int]:
    return [i for i, (lo, hi) in enumerate(boundaries) if word_x1 > lo and word_x0 < hi]


def _candidate_header_confirms_span(grid: Grid, native_text: str, lane0: int, span: int) -> bool:
    """A4 confirmation: candidate has SOME header row whose cell at lane0+1
    (col 0 is the stub) normalises to the same text as the native spanning
    word, with the following (span - 1) candidate cells in that same row
    blank (supporting, not sufficient alone — the native geometry already
    proved the span; this only checks the candidate agrees at that
    position)."""
    if not grid.header_rows:
        return False
    col0 = lane0 + 1
    for header in grid.header_rows:
        if col0 >= len(header):
            continue
        if _norm_header_text(header[col0]) != _norm_header_text(native_text):
            continue
        if all(
            col >= len(header) or header[col].strip() == "" for col in range(col0 + 1, col0 + span)
        ):
            return True
    return False


def _norm_header_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).casefold()


def build_column_header_paths(
    words: list, grid: Grid | None, lane_centers: list[float], header_band_words: list
) -> list[ColumnHeaderPath]:
    """Build one :class:`ColumnHeaderPath` per native lane (A4).

    A span is asserted only when a native header word's bbox demonstrably
    overlaps >= 2 lane intervals AND (if a grid is supplied) the candidate's
    normalised header token at that position matches. Otherwise the lane's
    path is built from whatever native header word solely covers it, and if
    a geometric span was seen but not confirmed, the path is marked
    ``unverifiable`` rather than inventing the merge.
    """
    n_lanes = len(lane_centers)
    if n_lanes == 0:
        return []
    boundaries = _lane_boundaries(lane_centers)

    # Group header words by band (row), top to bottom = root to leaf.
    band_groups: dict[float, list] = {}
    for w in header_band_words:
        band_groups.setdefault(round(w[1]), []).append(w)
    ordered_bands = [band_groups[y] for y in sorted(band_groups)]

    per_lane_path: list[list[str]] = [[] for _ in range(n_lanes)]
    per_lane_span: list[int] = [1] * n_lanes
    per_lane_unverifiable: list[bool] = [False] * n_lanes

    for band_words in ordered_bands:
        band_words = sorted(band_words, key=lambda w: w[0])
        # Assign each lane's contribution at this header level.
        level_text: list[str | None] = [None] * n_lanes
        for w in band_words:
            covered = _lanes_covered(w[0], w[2], boundaries)
            if not covered:
                continue
            if len(covered) >= 2:
                proven = grid is None or _candidate_header_confirms_span(
                    grid, w[4], covered[0], len(covered)
                )
                for li in covered:
                    if level_text[li] is not None:
                        continue  # another word already claimed this lane at this level
                    if proven:
                        level_text[li] = w[4]
                        per_lane_span[li] = max(per_lane_span[li], len(covered))
                    else:
                        per_lane_unverifiable[li] = True
            else:
                li = covered[0]
                if level_text[li] is None:
                    level_text[li] = w[4]
        for li in range(n_lanes):
            if level_text[li]:
                per_lane_path[li].append(level_text[li])

    return [
        ColumnHeaderPath(
            lane=li,
            path=tuple(per_lane_path[li]),
            spans_lanes=per_lane_span[li],
            unverifiable=per_lane_unverifiable[li],
        )
        for li in range(n_lanes)
    ]
