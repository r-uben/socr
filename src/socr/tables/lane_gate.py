"""Numeric lane detection, clustering, and structural table gating."""

from __future__ import annotations

from collections import defaultdict

from socr.core.table_grid import NUM_TOKEN_RE as _NUM_TOKEN_RE
from socr.core.table_grid import NUMERIC_RE as _NUMERIC_RE

# A reconstructed grid is kept only if it still looks like a table after cleaning:
# enough rows, at least two columns, and a real share of numeric cells (econ
# tables are mostly numbers). These guard against text-strategy firing on prose.
_MIN_ROWS = 3
_MIN_COLS = 2
_MIN_NUMERIC_FRAC = 0.20
# Majority of non-empty rows must be real data rows (>=2 numeric cells) for a
# text-strategy grid to be trusted. Rejects whole-page over-capture on
# prose/references pages that merely contain a small embedded table.
_MIN_DATA_ROW_FRAC = 0.5

# The structural table gate. A real data table puts numbers in vertical lanes and
# each data ROW populates several lanes at once (FabPr | 0.253 | 0.124 | 0.179 |
# 0.211). A reference list scatters numbers one-per-line, so no row co-occupies
# multiple numeric lanes. These distinguish a grid from prose/references without
# the cost (or truncation risk) of running text-strategy first. Validated on real
# pages: a table page yields ~10-50 multi-column rows; a references page yields 0.
_LANE_X_TOL_PT = 6.0  # numeric tokens within this x distance share a lane
_MIN_LANES_PER_ROW = 3  # a data row must populate this many numeric lanes
_MIN_TABLE_ROWS = 3  # and there must be this many such rows
# GH-994: public names for the two table-evidence minimums, so ``core.born_digital`` can
# apply the same thresholds without importing private symbols across packages.
MIN_TABLE_ROWS = _MIN_TABLE_ROWS
MIN_COLS = _MIN_COLS

# Width of the bin that ``round`` maps an x into: adjacent quantised positions
# differ by exactly this, so two raw coordinates further apart than this were
# never separated by the rounding alone. Derived from the same rounding call
# rather than written as a literal -- but it IS an explicit span boundary, and
# is named as one: the rounding-bin width, not a threshold-free quantity.
_ROUNDING_BIN_PT = float(round(1.0)) - float(round(0.0))

# Minimum absolute gap (pt) for a region split. Prevents splitting on sub-pixel
# y-jitter in densely-set headers where word baselines may vary by 1-2 pt.
_SPLIT_GAP_MIN_PT = 10.0


# Words within this factor × _LANE_X_TOL_PT of the nearest data-column x are
# assigned to that column; words further left go into the label cell.
# Using 3× the lane tolerance gives a comfortable snap radius for slight PDF
# text-positioning variation while keeping labels out of the first data column.
_LANE_SNAP_MULT = 3


def has_numeric_columns(page) -> bool:
    """True if the page's numeric tokens form a real grid (not a reference list).

    Clusters numeric token x-positions into lanes, then counts rows that populate
    at least ``_MIN_LANES_PER_ROW`` lanes at once. Cheap (text only, no table
    inference) and truncation-free, so it is the gate before the expensive
    text-strategy call. Never raises.

    GH-248: co-occupancy alone does not separate a table from corrupt-layer
    scatter — scatter carries as many numeric tokens, each in its own lane, and
    co-occupies just as readily. The discriminator is lane REUSE: the same
    x-lanes recurring across data rows. That filter is what this function adds,
    and stating only the co-occupancy half is how the bug returns from the docs
    (GH-348).

    Two kinds of caller, and the distinction matters:

    - ``BornDigitalDetector._detect_tables`` uses it as the SECOND PASS, reached
      only when ``find_tables()`` finds nothing. That is the GH-248 path.
    - ``reconstruct_table_regions`` and the rowizers call it FIRST, as a
      structural gate before any reconstruction work (``if not
      has_numeric_columns(page): return []``). That gate runs BEFORE this
      module's own ``find_tables(strategy="text")`` call, and is not
      conditional on it -- the opposite order from the detector above, where
      the heuristic runs only after a ``find_tables`` miss.

    Naming only the first would be the same one-sided attribution GH-348 exists
    to remove.
    """
    try:
        words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
    except Exception:  # pragma: no cover - defensive
        return False
    return has_recurring_numeric_columns(words)


def has_recurring_numeric_columns(
    words: list,
    min_lanes_per_row: int = _MIN_LANES_PER_ROW,
    *,
    seeded_lanes: bool = False,
) -> bool:
    """``has_numeric_columns``' test on a WORD LIST rather than a page.

    Factored out for #703 so a caller that already holds
    ``page.get_text("words")`` can ask the same question without re-extracting
    (the same factoring ``native_verifier._lane_count_from_words`` did for its
    own page-level twin), and so a caller can ask for a weaker row arity than
    the detector's ``_MIN_LANES_PER_ROW``.

    *min_lanes_per_row* is how many COLUMN-LIKE lanes a band must populate at
    once to count as a data row; "column-like" (recurrence over at least
    ``_MIN_TABLE_ROWS`` bands) is unchanged and not a caller's choice.

    *seeded_lanes* selects how x positions are grouped into lanes:

    ``False`` (default) keeps this function byte-identical to
    ``has_numeric_columns`` for its existing callers -- greedy adjacency, in
    which any x position within ``_LANE_X_TOL_PT`` of the previous one extends
    the current lane.

    ``True`` uses recurrence-seeded lanes instead (``_seeded_lane_of``), where
    only x positions that themselves recur down the page may found a lane and a
    one-off position can never merge two of them. Adjacency chaining is
    acceptable when the answer is used POSITIVELY (a merged lane can only lower
    the lane count, so the detector stays conservative about claiming a grid),
    but #703 uses a NEGATIVE verdict to switch a loss guard off -- there an
    under-count is the unsafe direction, and one unrelated footnote numeral
    landing between two real columns was enough to collapse them into one lane
    and disable A2's shortfall term on a genuinely numeric table.
    """
    numeric_words = [w for w in words if _NUM_TOKEN_RE.match(w[4]) and _NUMERIC_RE.search(w[4])]
    if len(numeric_words) < min_lanes_per_row * _MIN_TABLE_ROWS:
        return False

    # GH-349: try BOTH edges as the column anchor. Keying lanes on x0 alone
    # assumes left alignment. A right-aligned numeric column has a stable x1 and
    # a varying x0 -- "1" against "1000.00" differ by far more than
    # _LANE_X_TOL_PT -- so its tokens split into separate lanes, none of which
    # reaches the reuse threshold, and a real 3-column borderless table returns
    # False. That is the booktabs page this gate exists for.
    #
    # This does NOT weaken reuse (measured: dropping to 2 rows readmits 2 of the
    # 4 Glaeser noise pages). The same >= _MIN_TABLE_ROWS recurrence is required;
    # only the anchor changes. Scatter has neither a stable left nor a stable
    # right edge, so it still fails on both.
    return any(
        _numeric_columns_on_anchor(
            numeric_words, edge, min_lanes_per_row, seeded_lanes=seeded_lanes
        )
        for edge in (0, 2)
    )


def _adjacent_lane_of(xs: list[float]) -> dict[float, int]:
    """Greedy adjacency clustering: the original ``has_numeric_columns`` lanes.

    Every x position joins the running lane when it is within
    ``_LANE_X_TOL_PT`` of the PREVIOUS one, so a chain of near-neighbours can
    span far more than the tolerance and a single intermediate position can
    merge two clusters. Kept unchanged for the detector's positive use.
    """
    lanes: list[list[float]] = []
    for x in xs:
        if lanes and x - lanes[-1][-1] <= _LANE_X_TOL_PT:
            lanes[-1].append(x)
        else:
            lanes.append([x])
    return {x: i for i, lane in enumerate(lanes) for x in lane}


def _seeded_lane_of(nums: list[tuple[float, float]], xs: list[float]) -> dict[float, int]:
    """Recurrence-seeded clustering (#703): only a recurring x founds a lane,
    and two columns that appear together on a row are never merged.

    Four steps, none of which introduces a threshold of its own:

    1. **Quantise.** An x is reduced to a POSITION with ``round``, the same
       rounding the band key already applies to y. Sub-point extraction jitter
       within one printed column therefore lands on one position; anything
       coarser is left to step 3's tolerance.
    1b. **Rejoin the halves the rounding split.** Jitter of a hundredth of a
       point across a bin BOUNDARY (12.49 / 12.51) lands one printed column on
       two positions and halves its evidence, so a four-row column can leave
       neither half on ``_MIN_TABLE_ROWS`` bands and found nothing. Before
       qualifying, a position under the minimum joins a group whose members'
       ORIGINAL x coordinates span at most ``_ROUNDING_BIN_PT`` -- one point,
       the rounding-bin width, an explicit span boundary and the same quantity
       step 1 already uses -- and whose bands are DISJOINT from its own: same
       column, different rows. The group's union then qualifies the seed.
       Grouping instead within ``_LANE_X_TOL_PT`` was measured and rejected:
       it distributes scattered positions over six points and reopens two
       inspected non-table pages (BoE 2018 p3, ECB 2000 p3).
    2. **Qualify.** A position is recurring when tokens sit on at least
       ``_MIN_TABLE_ROWS`` bands at the position ITSELF, or at the group step
       1b joined it to -- the occupancy of its own representative, never the
       union over a neighbourhood. Round 3 counted the neighbourhood, so a footnote
       value printed once between two columns borrowed both columns' support
       (21 + 20 bands -> 22), outranked both, and founded the only centre.
       A position occurring once now cannot found a lane at any ranking.
    3. **Found.** Recurring positions are taken in order of decreasing
       occupancy (ties by x) and each founds a lane unless it is within
       ``_LANE_X_TOL_PT`` of one already founded AND does not CO-OCCUR with it:
       two recurring positions carrying distinct numerals on the same band are
       separate columns by direct evidence whatever their x distance, because
       one column cannot hold two cells of the same row. Co-occurrence
       therefore overrides the tolerance; without that, two genuine columns
       printed 5pt apart merged into one centre on eighteen dense rows.

       Co-occurrence carries NO count of its own -- one shared band already
       settles the question. Requiring it to recur over ``_MIN_TABLE_ROWS``
       bands divides a column's evidence exactly the way step 1's rounding
       can: a column whose anchor jitters across the boundary is two positions
       sharing the neighbour's rows between them, and neither half reaches the
       count even when four rows carry a cell in both columns.
    4. **Assign.** Every other x joins the nearest centre within the tolerance
       (ties by lane order); an x within reach of no centre is dropped and
       contributes to no row's lane set.

    The returned mapping is keyed on the ORIGINAL x values and need not cover
    all of *xs*.
    """
    position = {x: float(round(x)) for x in xs}

    # Step 1b: rejoin the halves of a column whose anchor straddles a bin
    # boundary. Only a position UNDER the recurrence minimum may join, only a
    # group whose raw x coordinates span at most one rounding bin, and only
    # when their bands are disjoint (one column cannot hold two cells of a
    # row). Deterministic in the input order: groups are founded by the
    # recurring positions in x order, joiners taken by decreasing occupancy.
    occupancy: dict[float, set] = {}
    raw_at: dict[float, list[float]] = {}
    for x, y in nums:
        occupancy.setdefault(position[x], set()).add(y)
        raw_at.setdefault(position[x], []).append(x)

    def _raw_span(members: list[float]) -> float:
        raw = [v for pos in members for v in raw_at[pos]]
        return max(raw) - min(raw)

    groups: list[list[float]] = [
        [pos] for pos in sorted(occupancy) if len(occupancy[pos]) >= _MIN_TABLE_ROWS
    ]
    for pos in sorted(occupancy, key=lambda seed: (-len(occupancy[seed]), seed)):
        if len(occupancy[pos]) >= _MIN_TABLE_ROWS:
            continue
        eligible = [
            group
            for group in groups
            if _raw_span([*group, pos]) <= _ROUNDING_BIN_PT
            and all(not (occupancy[pos] & occupancy[other]) for other in group)
        ]
        if eligible:
            nearest = min(eligible, key=lambda g: min(abs(pos - other) for other in g))
            nearest.append(pos)
        else:
            groups.append([pos])
    representative = {pos: group[0] for group in groups for pos in group}
    position = {x: representative[position[x]] for x in xs}

    bands_at: dict[float, set] = {}
    for x, y in nums:
        bands_at.setdefault(position[x], set()).add(y)
    recurring = {pos for pos, ys in bands_at.items() if len(ys) >= _MIN_TABLE_ROWS}

    # Same-band co-occurrence between recurring positions: direct evidence of
    # two cells of one row, i.e. of two columns.
    together: dict[tuple[float, float], int] = {}
    band_positions: dict[float, set] = {}
    for x, y in nums:
        if position[x] in recurring:
            band_positions.setdefault(y, set()).add(position[x])
    for present in band_positions.values():
        ordered = sorted(present)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                together[(a, b)] = together.get((a, b), 0) + 1

    def _distinct_columns(a: float, b: float) -> bool:
        return together.get((a, b) if a < b else (b, a), 0) > 0

    centres: list[float] = []
    for pos in sorted(recurring, key=lambda seed: (-len(bands_at[seed]), seed)):
        if all(
            abs(pos - centre) > _LANE_X_TOL_PT or _distinct_columns(pos, centre)
            for centre in centres
        ):
            centres.append(pos)

    lane_of: dict[float, int] = {}
    for x in xs:
        pos = position[x]
        if pos in centres:
            lane_of[x] = centres.index(pos)
            continue
        reachable = [
            (abs(pos - centre), lane)
            for lane, centre in enumerate(centres)
            if abs(pos - centre) <= _LANE_X_TOL_PT
        ]
        if reachable:
            lane_of[x] = min(reachable)[1]
    return lane_of


def _numeric_columns_on_anchor(
    numeric_words: list,
    edge: int,
    min_lanes_per_row: int = _MIN_LANES_PER_ROW,
    *,
    seeded_lanes: bool = False,
) -> bool:
    """``has_numeric_columns``' lane test, keyed on one edge (0 = x0, 2 = x1)."""
    nums = [(w[edge], round(w[1])) for w in numeric_words]

    xs = sorted({x for x, _ in nums})
    lane_of = _seeded_lane_of(nums, xs) if seeded_lanes else _adjacent_lane_of(xs)

    row_lanes: dict[float, set] = {}
    for x, y in nums:
        if x in lane_of:
            row_lanes.setdefault(y, set()).add(lane_of[x])

    # GH-248: a lane only counts if it behaves like a COLUMN -- i.e. it recurs down
    # the page. A borderless table reuses the same x positions row after row; a
    # corrupt text layer manufactures numeric-looking tokens that scatter into many
    # nearly-unique lanes, and the co-occupancy count alone read that scatter as a
    # grid. Measured on the mirrored-OCR reproduction (Glaeser/Sacerdote/Scheinkman
    # pp. 6, 17, 36, 38): 43-66 spurious tokens across 22-30 lanes, roughly two per
    # lane, versus a real regression table putting one token in each of a handful of
    # lanes on every data row.
    #
    # Deliberately NO new constant: a lane is column-like when it appears on at least
    # ``_MIN_TABLE_ROWS`` rows -- the same count already required of the grid itself.
    # The gate then asks for ``_MIN_TABLE_ROWS`` rows that each populate
    # ``_MIN_LANES_PER_ROW`` *column-like* lanes, which is the original predicate with
    # "lane" tightened to "column".
    lane_rows: dict[int, set] = {}
    for y, lanes_here in row_lanes.items():
        for lane in lanes_here:
            lane_rows.setdefault(lane, set()).add(y)
    column_lanes = {lane for lane, ys in lane_rows.items() if len(ys) >= _MIN_TABLE_ROWS}

    grid_rows = sum(1 for ls in row_lanes.values() if len(ls & column_lanes) >= min_lanes_per_row)
    return grid_rows >= _MIN_TABLE_ROWS


def _has_row_labels(words: list) -> bool:
    """True when a majority of this word-group's y-rows carry a non-numeric
    (label) token that sits POSITIONALLY to the left of the band's own
    leftmost numeric lane.

    This is the structural signature of an independent table's own label
    column, as distinct from a bare block of value columns that would result
    from mis-splitting a SINGLE table's wide inter-column gap (e.g. the gap
    between a "Mean" column-group and an "SD" column-group). Reuses
    ``_MIN_DATA_ROW_FRAC`` for "majority" rather than inventing a second
    threshold with the same meaning, and gates on ``_MIN_TABLE_ROWS`` as an
    absolute floor (per the GH-152 plan's TICKET-A1 ruling) so a handful of
    rows cannot satisfy the fraction alone.

    GH-783: a token that fails ``_NUM_TOKEN_RE`` (e.g. a value carrying a
    significance marker, ``0.253***``, or ``n.a.``) used to count as a
    "label" no matter WHERE it sat, so a value-only band whose cells happen
    to carry such markers read as having its own label column. Requiring the
    non-numeric token to sit left of the band's leftmost numeric LANE is
    what distinguishes an actual label cell from a decorated value sharing a
    value lane: a decorated value's x0 lands inside (or right of) the
    numeric lanes it is dressing up, never to their left.

    "Leftmost numeric lane" is a CLUSTER, not a single token's x0: numeric
    x0s are grouped with ``_adjacent_lane_of`` (the same greedy-adjacency
    clustering ``has_numeric_columns`` uses) and only a lane that recurs
    across at least ``_MIN_TABLE_ROWS`` distinct rows counts -- a one-off
    numeric token stranded in the label column (e.g. a single row's ID
    number) would otherwise found its own "lane" and drag the boundary left,
    making every OTHER row's genuine text label read as sitting to the
    right of it and so invisible to this positional check.
    """
    rows: dict[int, list] = defaultdict(list)
    for w in words:
        rows[round(w[1])].append(w)
    if not rows:
        return False

    numeric_words = [w for w in words if _NUM_TOKEN_RE.match(w[4]) and _NUMERIC_RE.search(w[4])]
    if not numeric_words:
        # No numeric lane to be positioned relative to -- a label-only band
        # has no value column to distinguish itself from, so it cannot be
        # shown to be an independent table's OWN label column here (it is
        # rejected elsewhere for having zero numeric lanes; see the
        # docstring on ``rowize_from_word_list``).
        return False

    xs = sorted({w[0] for w in numeric_words})
    lane_of = _adjacent_lane_of(xs)
    lane_rows: dict[int, set] = defaultdict(set)
    for w in numeric_words:
        lane_rows[lane_of[w[0]]].add(round(w[1]))
    recurring_lanes = [lane for lane, ys in lane_rows.items() if len(ys) >= _MIN_TABLE_ROWS]
    if not recurring_lanes:
        # No numeric lane behaves like a COLUMN here (recurs down the page),
        # so there is nothing column-like to be left of.
        return False
    leftmost_lane = min(recurring_lanes)
    leftmost_lane_x0 = min(w[0] for w in numeric_words if lane_of[w[0]] == leftmost_lane)

    labeled = sum(
        1
        for row_words in rows.values()
        if any(
            w[0] < leftmost_lane_x0 and not (_NUM_TOKEN_RE.match(w[4]) and _NUMERIC_RE.search(w[4]))
            for w in row_words
        )
    )
    return labeled >= _MIN_TABLE_ROWS and labeled / len(rows) >= _MIN_DATA_ROW_FRAC


def _numeric_lane_centers(num_words: list) -> list[float] | None:
    """Cluster numeric-token x-positions into lanes; return each lane's centre.

    Byte-faithful extraction of ``_rowize_segment``'s own lane-cluster block
    (same algorithm as ``has_numeric_columns``), so a caller that needs a
    segment's data-lane geometry without running the rest of
    ``_rowize_segment`` — GH-144 A2b's header-prepend step — uses the
    identical placement logic ``_rowize_segment`` uses for itself. Returns
    ``None`` when fewer than ``_MIN_COLS`` lanes are found.
    """
    num_xs = sorted(set(w[0] for w in num_words))
    lanes_x: list[list[float]] = []
    for x in num_xs:
        if lanes_x and x - lanes_x[-1][-1] <= _LANE_X_TOL_PT:
            lanes_x[-1].append(x)
        else:
            lanes_x.append([x])

    if len(lanes_x) < _MIN_COLS:
        return None

    return [sum(xs) / len(xs) for xs in lanes_x]


# GH-360: square and round brackets only. ``\u27e8\u27e9`` and ``{}`` were advertised
# here and in the docstring below, but a run only ever extends across words
# ``_is_numeric_word`` accepts, and that predicate rejects ``\u27e80.00\u27e9`` and ``{1}``
# outright -- so those two pairs could never merge anything. Listing them
# claimed a capability the code does not have.
_OPENERS = {"[": "]", "(": ")"}


def _merge_unclosed_bracket_words(row_ws: list) -> list:
    """Rejoin a bracketed value that PyMuPDF split across word boundaries.

    GH-331. ``get_text("words")`` splits on whitespace, so a confidence interval
    printed as ``[0.01, 0.35]`` arrives as two words -- ``[0.01,`` and ``0.35]``.
    Lane assignment then places them by their own x positions and they land in
    different columns, so the interval ships torn in half with a blank between:

        | Small T | (0.15) | (0.34) | [0.01, |  | 0.35] |

    A reader taking ``[0.01,`` as the value gets a truncated number with no signal
    that anything is missing, which is the silent-loss class this repo forbids.

    The rule is bracket balance, not punctuation: a word carrying an unclosed
    opener absorbs following words on the same row until the bracket closes. That
    covers ``[a, b]`` intervals and ``(a, b)`` pairs without special-casing the
    comma, and it cannot run away -- an opener that never closes on the row is
    left exactly as it was. Only those two pairs: a run extends across
    ``_is_numeric_word`` words only, and that predicate rejects angle-bracket
    and brace notation, so listing them here would promise a merge that can
    never happen (GH-360).
    """
    merged: list = []
    i = 0
    while i < len(row_ws):
        w = row_ws[i]
        text = w[4]
        depth = sum(text.count(o) - text.count(c) for o, c in _OPENERS.items())
        if depth <= 0:
            merged.append(w)
            i += 1
            continue
        # Only a run whose every word is numeric may merge. An unclosed bracket in
        # PROSE -- a table note reading "(as in Gertler and Karadi, 2015)." -- would
        # otherwise be swallowed into one token and lost, which is silent content
        # loss and strictly worse than the split this repairs. A numeric interval
        # like `[0.01,` + `0.35]` qualifies; a sentence never does.
        if not _is_numeric_word(w):
            merged.append(w)
            i += 1
            continue
        j = i + 1
        parts = [text]
        numeric_run = True
        while j < len(row_ws) and depth > 0:
            nxt_w = row_ws[j]
            if not _is_numeric_word(nxt_w):
                numeric_run = False
                break
            parts.append(nxt_w[4])
            depth += sum(nxt_w[4].count(o) - nxt_w[4].count(c) for o, c in _OPENERS.items())
            j += 1
        if depth > 0 or not numeric_run:  # unclosed, or prose -- leave untouched
            merged.append(w)
            i += 1
            continue
        # One word spanning the whole run, positioned at the opener's x.
        last = row_ws[j - 1]
        merged.append((w[0], w[1], last[2], max(w[3], last[3]), " ".join(parts), *w[5:]))
        i = j
    return merged


def _is_numeric_word(word: tuple) -> bool:
    """True if a PyMuPDF word tuple's text is a numeric token (``0.67``,
    ``(0.14)``, ``45%``)."""
    return bool(_NUM_TOKEN_RE.match(word[4]) and _NUMERIC_RE.search(word[4]))


def _promote_stub_lanes(lane_centers: list[float], seg_ys, rows_by_y) -> list[float]:
    """Drop leading lanes that are row-identifier STUBS, not data columns.

    GH-331. The label boundary was the leftmost NUMERIC lane, which assumes that
    lane is the first data column. On a table with a numeric stub -- Cochrane's
    ``n`` column holding 2, 3, 4, 5 -- it is not, so every row label sits to its
    RIGHT, is snapped into the first data lane, and displaces the row. Measured
    across the corpus: 18/18 orphaned-stub rows on one page, 37/51 on another,
    the signature on 5 separate papers.

    The discriminator is the bug's own evidence. A numeric STUB has row-label text
    physically to its right; a numeric DATA lane never has label text between it
    and the next lane on a row that carries data. So promote the leftmost lane
    into the label region exactly when a non-numeric word sits strictly between it
    and the next lane, clear of both by the snap radius.

    Rows with no numeric token are skipped: a header band floats stray glyphs
    mid-gap (measured on Cochrane p15) and would otherwise promote a real data
    lane.

    No new constant. "Strictly between" is the existing snap geometry, and when
    adjacent lanes sit closer than twice the snap margin the interval is empty and
    the rule is inert by construction -- which is what leaves densely-spaced tables
    untouched.
    """
    snap = _LANE_X_TOL_PT * _LANE_SNAP_MULT
    data_rows = [rows_by_y[y] for y in seg_ys if any(_is_numeric_word(w) for w in rows_by_y[y])]
    j = 0

    # GH-342: promote the LEADING stub only, once. The loop was open-ended on
    # "any recurring non-numeric text in the gap", and recurrence does not
    # distinguish a stub column from ordinary gutter marks: a "n.a." or a dagger
    # footnote appearing on three data rows in a wide data-to-data gap satisfies
    # the same test, moves data_start_x again, and swallows a real data column
    # into the label cell.
    #
    # The first gap is the stub's by construction -- everything left of the
    # first numeric lane is label territory. Past that, every gap lies BETWEEN
    # two data lanes, where the same evidence means something different. One
    # promotion, then stop.
    def _rows_populating(center: float) -> int:
        return sum(
            1
            for row in data_rows
            if any(abs(w[0] - center) <= snap and _is_numeric_word(w) for w in row)
        )

    while j + 1 < len(lane_centers) and len(lane_centers) - (j + 1) >= _MIN_COLS:
        if j >= 1:
            break
        # GH-342: the lane being promoted must itself BE a stub -- populated on
        # fewer data rows than the lane after it. That is what a stub is
        # (GH-331: row identifiers on block-start rows only), and it is the test
        # the old code never made: it promoted on "there is recurring
        # non-numeric text in the gap", which a "n.a." or dagger footnote in an
        # ordinary wide data-to-data gutter satisfies just as well. The result
        # was a real data column swallowed into the label cell.
        if _rows_populating(lane_centers[j]) >= _rows_populating(lane_centers[j + 1]):
            break
        # GH-419: sparsity alone does not make a stub. A leftmost DATA column
        # that is simply sparse -- populated on fewer rows than its neighbour --
        # passes the comparison above, and if the gutter after it carries the
        # usual recurring marks ("n.a.", a dagger) the whole real column is
        # swallowed into the label cell. #416 capped that blast to one promotion
        # (`j >= 1`) but never refused a false FIRST one, and its comment ("the
        # first gap is the stub's by construction") is wrong on exactly this
        # path: the first gap lies between two numeric lanes.
        #
        # The extra evidence is stub-specific, not another sparsity test. A stub
        # holds the row identifier, so the row's LABEL sits to its right -- that
        # is the whole premise in the docstring above, and it means nothing
        # label-like sits to its LEFT. A sparse data column has its label
        # already to the left, which is what tells the two shapes apart. Reuses
        # the same snap geometry; no new constant.
        # Two refinements, both from the #438 review:
        #
        # 1. Test the word's LEFT edge (w[0]), not its right. `_rowize_segment`
        #    decides label membership with `w[0] < data_start_x - snap_margin`,
        #    so a word that starts left of the lane but reaches into the snap
        #    margin IS label text there. Keying on w[2] ignored exactly those,
        #    letting the lane be promoted and swallow its values anyway.
        # 2. Recurrence, not one sighting -- the same standard the gap test
        #    below already applies, and for the same reason. A lone
        #    left-margin footnote or significance marker is not a label column,
        #    and treating it as one would refuse a GENUINE stub and hand back
        #    the #331 label loss this promotion exists to prevent. Reuses
        #    `_MIN_TABLE_ROWS`; no new constant.
        rows_with_label_left = sum(
            1
            for row in data_rows
            if any(w[0] < lane_centers[j] - snap and not _is_numeric_word(w) for w in row)
        )
        if rows_with_label_left >= _MIN_TABLE_ROWS:
            break
        lo, hi = lane_centers[j] + snap, lane_centers[j + 1] - snap
        if lo >= hi:
            break
        # Recurrence, not one sighting: a lone stray word between two data lanes
        # (a footnote marker, a loose glyph) must not move the boundary, or a real
        # data column is swallowed into the label. Reuses `_MIN_TABLE_ROWS`, the
        # existing minimum evidence for a table, rather than a new constant.
        rows_with_text = sum(
            1 for row in data_rows if any(lo < w[0] < hi and not _is_numeric_word(w) for w in row)
        )
        if rows_with_text < _MIN_TABLE_ROWS:
            break
        j += 1
    return lane_centers[j:]


def _lane_words(seg_ys, rows_by_y) -> tuple[list, list]:
    """Numeric words to cluster column lanes on, AFTER bracket merging.

    GH-360. The comma-split repair (``_merge_unclosed_bracket_words``) runs per
    row when cells are built, but lanes used to be clustered on the RAW words.
    So an interval printed ``[0.01, 0.35]`` contributed two lanes -- one at the
    opener's x, one at the closer's -- while the merged token that actually
    ships sits at the OPENER's x alone. The closer's lane then survives as a
    column every repaired row leaves blank. ``_clean_grid`` only drops a column
    that is empty on EVERY row, so a page mixing repaired intervals with a real
    value near that x ships a phantom column.

    Clustering on the merged words is the fix, but a merged token carries a
    space (``[0.01, 0.35]``) and ``_NUM_TOKEN_RE`` is anchored, so testing the
    merged text would silently drop every interval lane instead. The ticket
    forbids widening the predicate, and widening it is not what is wanted here:
    a merged token is numeric exactly when the opener it starts with was, and
    it occupies exactly that opener's lane. So the predicate is applied to the
    merged word's LEADING component, which for an unmerged word is the whole
    word and leaves its behaviour identical.
    """
    merged_rows = [
        _merge_unclosed_bracket_words(sorted(rows_by_y[y], key=lambda w: w[0])) for y in seg_ys
    ]
    merged_words = [w for row in merged_rows for w in row]
    lane_ws = [w for w in merged_words if _is_lane_numeric(w)]
    return lane_ws, merged_words


def _is_lane_numeric(w) -> bool:
    """Numeric test for lane clustering, applied to a possibly-merged word.

    A merged token carries a space (``[0.01, 0.35]``) and ``_NUM_TOKEN_RE`` is
    anchored, so testing the merged text would drop every interval lane. GH-360
    forbids widening the predicate, and widening it is not what is wanted: a
    merged token is numeric exactly when the opener it starts with was, and it
    occupies exactly that opener's lane. For an unmerged word the leading
    component is the whole word, so behaviour is unchanged.
    """
    head = w[4].split()[0] if w[4].split() else w[4]
    return bool(_NUM_TOKEN_RE.match(head)) and bool(_NUMERIC_RE.search(head))


def _lanes_after_merge(seg_words: list, seg_ys, rows_by_y) -> list[float] | None:
    """Column lanes clustered on the MERGED words, minus nothing that is occupied.

    GH-360, second half. Clustering on merged words alone removes the phantom
    lane, but it also removes a lane that a NON-numeric word legitimately sits
    in -- on the corpus, a lone header ``T`` above an otherwise data-less column
    whose lane existed only because interval closers landed there. Words outside
    every lane's snap radius are discarded (the pre-existing drop tracked by
    #418), so pruning that lane deleted ``T``: a phantom column traded for lost
    content, which is not a fix.

    So a raw lane is dropped only when NOTHING occupies it after merging. Lanes
    the merged numeric words describe are kept as the base; any raw lane that no
    base lane covers is restored if some merged word -- numeric or not -- snaps
    to it and to no base lane. On the measured corpus this removes the phantom
    column on both affected pages and loses no token on either.
    """
    lane_ws, merged_words = _lane_words(seg_ys, rows_by_y)
    base = _numeric_lane_centers(lane_ws)
    if base is None:
        return None
    raw = _numeric_lane_centers(
        [w for w in seg_words if _NUM_TOKEN_RE.match(w[4]) and _NUMERIC_RE.search(w[4])]
    )
    if not raw:
        return base
    snap = _LANE_X_TOL_PT * _LANE_SNAP_MULT

    def _covered(x: float, lanes) -> bool:
        return any(abs(c - x) <= snap for c in lanes)

    rescued = [
        c
        for c in raw
        if not _covered(c, base)
        and any(abs(w[0] - c) <= snap and not _covered(w[0], base) for w in merged_words)
    ]
    return sorted(base + rescued) if rescued else base
