"""Two-column aligned-run detection and baseline band clustering.

Extracted from :mod:`socr.core.born_digital` (W3-04). All symbols remain
re-exported from ``socr.core.born_digital``.
"""

from __future__ import annotations

import statistics

#: GH-592 (C1): a tab-aligned two-column list (e.g. a "PRESENT:" attendee
#: roster where the honorific and the name were typeset as two separate
#: columns) native-extracts as one column's lines in full, then the other's --
#: 11 bare "Mr."/"Ms." lines, then 11 names, on the Fed 1989-11-14 minutes p1
#: fixture. The seam is a horizontal gap comparable to a single word space
#: between the two columns, unlike a genuine multi-column prose layout (a
#: journal page), whose gutter is many word spaces wide.
#:
#: Measured (see docs/log/2026-09-06_C1-aligned-runs.md): on the Fed fixture,
#: the 11 honorific->name gaps range 0.92-1.76 word spaces (median word space
#: 6.42pt at this page's font size); on three real two-column papers' body
#: text (Fama-French 1997, Morris-Shin 1998, Grossman-Stiglitz 1980), the
#: narrowest column gap measured is 2.30 word spaces. The margin here is
#: real but not wide (~15% on each side) -- see ``LABEL_COLUMN_WIDTH_SHARE``
#: below for the discriminator that actually protects genuine two-column
#: prose from a false merge; the gap threshold alone is not sufficient (see
#: the Astra false-merge finding in the log).
ALIGNED_RUN_GAP_MAX_WORD_SPACES = 2.0

#: A gap-and-bijection match is not enough: two independent, unrelated prose
#: sentences placed in adjacent narrow columns can satisfy both (see the
#: Astra false-merge finding in docs/log/2026-09-06_C1-aligned-runs.md --
#: "We stopped the trial." / "We approved the drug." merged into one
#: semantically destroyed line). A genuine label column ("Mr."/"Ms.") is
#: always much NARROWER than the value column it labels; two independent
#: prose columns are not -- each is close to full column width. Require the
#: left block's median line width to be at most this share of the right
#: block's median line width.
#:
#: Measured (see the log) restricted to the actual candidate block range
#: `_try_aligned_run` evaluates -- not a whole-page approximation, which
#: gives a spuriously extreme number: Fed fixture ratio 0.51 (label column
#: median width 18.0pt vs. name column median width 35.28pt); Astra's
#: synthetic false-merge repro 1.0; the same three real papers' column-width
#: ratios (whole-page approximation, since no candidate run ever forms
#: there) all 0.97-1.03. Set with ~27% margin above the Fed ceiling (0.51)
#: and ~33% margin below the real-paper floor (0.97), erring toward the
#: lower (more conservative -- rejects more borderline cases) side of that
#: range per the "fail toward not merging" directive.
LABEL_COLUMN_WIDTH_SHARE = 0.65

#: Width asymmetry alone identifies "the left block is narrow", not "the
#: left block is a label column" (GH-592 Astra RESIDUAL finding, see the
#: log): four short "Note" labels beside four independent short sentences of
#: very different lengths can be narrow-left/wide-right AND pass the
#: bijection AND the gap check, yet still be unrelated content. What a
#: genuine label's VALUE column looks like structurally is a plain list of
#: short, independent entries -- never a WRAPPED PARAGRAPH, because a
#: wrapped paragraph's lines (all but the last) each run up against the
#: column's own measure (the greedy line-wrap fills every line until the
#: next word would overflow). A list of independent values does not do this
#: -- each entry ends wherever its own content ends, unrelated to the
#: column's width. If a majority of the right block's lines land within
#: ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` median word-widths of the
#: block's own widest line, treat it as wrapped body prose and do not merge.
#:
#: Two word-widths is deliberately generous: a wrapped line falls short of
#: the measure by at most the width of the one word that didn't fit (plus a
#: trailing space); a tighter tolerance would UNDER-count fill and let more
#: wrapped-paragraph cases slip past this guard, which is the wrong
#: direction per "fail toward not merging".
RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS = 2.0

#: See ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` above for the mechanics.
#: Measured (see the log), at that tolerance, over the actual candidate
#: right block: Fed fixture's name column fills at 0.182 (only its own
#: widest line and one long "Corrigan, Vice Chairman" outlier are anywhere
#: near the measure -- the other 9 bare names are not); a real Fed-minutes
#: paragraph wrapped to 4 lines fills at 0.75; Astra's exact residual repro
#: (four short, very unequal independent sentences) fills at exactly 0.50 --
#: at the boundary, and NOT caught by this guard with a strict ">"
#: comparison (see "Deviations"/residual note in the log: this is
#: acknowledged and accepted, not silently loosened to catch it). 0.5 reads
#: as "a majority" (strictly more than half) and sits with a wide margin
#: above the Fed positive (0.182) and exactly at, not above, Astra's
#: residual -- catching the real-body-prose case (0.75) without disturbing
#: the Fed merge.
MEASURE_FILL_SHARE_MAX = 0.5

#: A "run" must have at least this many paired rows before two x-disjoint
#: line groups are treated as an aligned run rather than a coincidental
#: single pair.
#:
#: GH-592 round 2 (see docs/log/2026-09-10_592-line-level-bijection.md):
#: moving the run search to LINE granularity means ``_find_aligned_runs``
#: can and does try a candidate of exactly 2 rows (the floor this constant
#: sets) as its own standalone run, not merely as a stepping stone inside a
#: bigger block. At 2 rows, ``LABEL_COLUMN_WIDTH_SHARE`` and
#: ``MEASURE_FILL_SHARE_MAX`` are computed over a median of exactly TWO
#: values -- which is just their average -- so a single outlier row (e.g.
#: one long name beside four short ones) can swing the average enough to
#: pass a check the same column fails when measured over its true, larger
#: extent. Reproduced directly: the width-ratio and fill-share regression
#: fixtures in tests/test_born_digital_aligned_runs.py (a uniform 0.8 ratio
#: that must never merge, and a wrapped paragraph beside a label that must
#: never merge) both falsely merged a 2-row TAIL subset containing the
#: fixture's one deliberately-long outlier line, at ``_ALIGNED_RUN_MIN_ROWS
#: = 2``, even though the same guards correctly reject the fixtures' full
#: (4- and 5-row) extent. A median over 3+ values needs TWO outliers on the
#: same side to move -- one long line among the rest can no longer swing it
#: alone. Raised to 3 for this reason; the real 1968-10-29 / 1977-11-15 /
#: 1990-11-13 Fed fixtures (11-16-row runs) are unaffected, and all
#: existing positive/negative fixtures pass at this floor. Not one of the
#: three geometry constants this round's dispatch protected (2.0 / 0.65 /
#: 0.5) -- this is the minimum-evidence floor the guards need to be
#: statistically meaningful, not a geometric threshold.
_ALIGNED_RUN_MIN_ROWS = 3

#: How many consecutive failed extensions to tolerate while growing a
#: candidate run before giving up on it. The Fed fixture's run only reaches
#: bijection (11 honorific lines vs. 11 name lines) once all five dict blocks
#: making up the two columns are included -- an odd running total (block 6
#: alone, then +block 7, then +block 8, then +block 9) cannot split evenly
#: and fails three extensions in a row before the fourth (+block 10) succeeds.
#: Not a measured value; a bound on search cost, set with margin over that
#: one observed case.
_ALIGNED_RUN_FAIL_STREAK_LIMIT = 4


def _median_word_space_width(words: list) -> float | None:
    """Median horizontal gap between adjacent words sharing the same line.

    Used as the yardstick for ``ALIGNED_RUN_GAP_MAX_WORD_SPACES``: "comparable
    to a word space" is meaningless without measuring what a word space on
    THIS page actually is. Returns ``None`` when there is not enough evidence
    (fewer than one measurable gap) -- callers must then skip aligned-run
    detection entirely rather than guess a default.
    """
    by_line: dict[tuple[int, int], list] = {}
    for w in words:
        key = (w[5], w[6])
        by_line.setdefault(key, []).append(w)

    gaps: list[float] = []
    for line_words in by_line.values():
        ordered = sorted(line_words, key=lambda w: w[0])
        for a, b in zip(ordered, ordered[1:]):
            gap = b[0] - a[2]
            if gap > 0:
                gaps.append(gap)

    if not gaps:
        return None
    gaps.sort()
    mid = len(gaps) // 2
    if len(gaps) % 2:
        return gaps[mid]
    return (gaps[mid - 1] + gaps[mid]) / 2.0


def _median_word_width(words: list) -> float | None:
    """Median glyph width (x1 - x0) of individual words on the page.

    A different yardstick from ``_median_word_space_width`` (the gap
    BETWEEN words) -- this measures the SIZE of a typical word, used by
    ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` to decide how close to a
    block's own widest line a line must land to count as "filling the
    measure" (see the GH-592 Astra residual finding in
    docs/log/2026-09-06_C1-aligned-runs.md). Returns ``None`` when there are
    no words to measure.
    """
    widths = [w[2] - w[0] for w in words if w[2] > w[0]]
    if not widths:
        return None
    widths.sort()
    mid = len(widths) // 2
    if len(widths) % 2:
        return widths[mid]
    return (widths[mid - 1] + widths[mid]) / 2.0


def _line_word_extents(words: list) -> dict[tuple[int, int], tuple[float, float]]:
    """Per-(block_no, line_no) trimmed (x0, x1) from WORD boxes, not line bbox.

    A dict-walk line's own bbox includes trailing-space glyphs baked into the
    span text (e.g. "Mr.  " with two trailing spaces renders a bbox wider than
    the visible "Mr."), which inflates the apparent right edge of a column
    label enough to make it overlap the next column's left edge. Word boxes
    strip that trailing whitespace, so the gap this module measures is the
    true visual gap between glyphs.
    """
    extents: dict[tuple[int, int], tuple[float, float]] = {}
    for w in words:
        x0, _y0, x1, _y1 = w[0], w[1], w[2], w[3]
        key = (w[5], w[6])
        if key in extents:
            prev_x0, prev_x1 = extents[key]
            extents[key] = (min(prev_x0, x0), max(prev_x1, x1))
        else:
            extents[key] = (x0, x1)
    return extents


#: Consecutive x0 values within this many points are treated as the same
#: column seed when clustering (see ``_cluster_two_bands``). Not a measured
#: threshold -- font/rendering jitter of a shared column start is well under
#: a point in the fixtures examined; this is a generous multiple of that.
_COLUMN_SEED_TOLERANCE = 3.0


def _cluster_two_bands(values: list[float]) -> tuple[float, float] | None:
    """Split ``values`` into two column bands, robust to a minority outlier.

    Splitting on the largest gap in sorted values (tried first, see
    docs/log/2026-09-06_C1-aligned-runs.md) breaks two ways here: a leading
    label glued onto one row widens that row's own edge into its own
    almost-cluster, and a long right-hand entry (a name plus a title) can
    open a wider gap than the true column boundary. Both failures are about
    outliers and variance, not the column boundary itself.

    Instead: group consecutive sorted values within ``_COLUMN_SEED_TOLERANCE``
    of each other, take the two LARGEST resulting groups as the two column
    seeds (their means), and classify every value -- including anything left
    over, i.e. the very outliers that broke the gap split -- by which seed
    it is numerically nearest to. A column's seed is defined by where most of
    its rows sit, so one odd row does not move it.
    """
    if len(values) < 2:
        return None
    ordered = sorted(values)
    groups: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] <= _COLUMN_SEED_TOLERANCE:
            groups[-1].append(v)
        else:
            groups.append([v])
    if len(groups) < 2:
        return None
    groups.sort(key=len, reverse=True)
    seed_a = sum(groups[0]) / len(groups[0])
    seed_b = sum(groups[1]) / len(groups[1])
    if seed_a == seed_b:
        return None
    return (seed_a, seed_b) if seed_a < seed_b else (seed_b, seed_a)


def _split_two_columns(items: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """Partition ``items`` into a left and a right column by nearest seed.

    The single definition of "which column is this line in", shared by
    ``_try_aligned_run`` (which applies the four guards to the partition) and
    by ``_run_column_lanes`` (which reports the accepted run's lanes back to
    the emission scope). Clusters on the trimmed LEFT edge (``x0``) only --
    see ``_try_aligned_run`` for why a column's start position is the stable
    quantity and its right edge is not. Returns ``None`` when the x-positions
    do not separate into two clusters at all.
    """
    seeds = _cluster_two_bands([it["x0"] for it in items])
    if seeds is None:
        return None
    seed_left, seed_right = seeds
    left = [it for it in items if abs(it["x0"] - seed_left) <= abs(it["x0"] - seed_right)]
    right = [it for it in items if abs(it["x0"] - seed_left) > abs(it["x0"] - seed_right)]
    return left, right


def _run_column_lanes(items: list[dict]) -> tuple[tuple[float, float], ...] | None:
    """The two x-start LANES an accepted run occupies, as ``(min, max)`` pairs.

    A lane is the observed spread of its own column's line START positions --
    nothing else. It is a measurement of the run, not a tolerance: the run's
    own rows define both ends, so a column whose rows all start at the same x
    yields a degenerate lane that admits only that exact x. That fails closed
    (a line that does not match stays in the caller's block order), which is
    the safe direction.

    Deliberately NOT the column's right edge: a lane bounded on the right by
    content length would exclude a genuine roster row that happens to be
    longer than every row the run accepted -- e.g. 1990-11-13's declined
    "Gillum, Deputy Assistant Secretary", which is wider than any line in the
    run below it. Start position is stable across rows; end position is not
    (the same reason ``_try_aligned_run`` clusters on ``x0``).
    """
    split = _split_two_columns(items)
    if split is None:
        return None
    left, right = split
    if not left or not right:
        return None
    return (
        (min(it["x0"] for it in left), max(it["x0"] for it in left)),
        (min(it["x0"] for it in right), max(it["x0"] for it in right)),
    )


def _starts_in_a_lane(x0: float, lanes: tuple[tuple[float, float], ...]) -> bool:
    """True when ``x0`` starts inside one of the run's own column lanes."""
    return any(low <= x0 <= high for low, high in lanes)


def _band_center(band: list[dict]) -> float:
    """The vertical center of a baseline band, averaged over its own lines."""
    return sum((it["y0"] + it["y1"]) / 2.0 for it in band) / len(band)


def _run_row_pitch(bands: list[list[dict]], start: int, end: int) -> float | None:
    """The largest vertical step between two CONSECUTIVE rows the run accepted.

    The run's own row spacing, measured from the run itself -- not a constant
    and not a tolerance. It is the yardstick for "the next band down is the
    next row of this list": a band further from the run's edge than the run's
    own widest row step is separated from it by something, most obviously the
    blank space that ends the list. ``None`` when the run is a single band and
    has no step to measure.
    """
    centers = [_band_center(band) for band in bands[start : end + 1]]
    if len(centers) < 2:
        return None
    return max(b - a for a, b in zip(centers, centers[1:]))


def _normalized_label(text: str) -> str:
    """A label's text with runs of whitespace collapsed, for role comparison."""
    return " ".join(text.split())


def _run_label_vocabulary(items: list[dict]) -> frozenset[str] | None:
    """The set of whole LABEL texts the accepted run actually observed.

    Derived from the run's own left column -- never a hardcoded list of
    honorifics. It is the evidence that a declined line plays the same ROLE
    as the run's labels, which geometry alone cannot establish: an
    independent two-column sentence pair can occupy the run's lanes with the
    run's spacing and still be unrelated prose (GH-592 Astra design note).
    """
    split = _split_two_columns(items)
    if split is None:
        return None
    left, _right = split
    if not left:
        return None
    return frozenset(_normalized_label(it["text"]) for it in left)


def _adoptable_pair(
    band: list[dict],
    lanes: tuple[tuple[float, float], ...],
    vocabulary: frozenset[str],
    word_space_width: float,
    gap_max_word_spaces: float,
) -> list[dict] | None:
    """The one label/value pair in ``band`` that belongs to a run, or None.

    Applied to the band IMMEDIATELY adjacent to a run boundary, and only
    there. Requires, in order:

    * exactly one candidate line starting in each of the run's two lanes --
      "unique pair"; two candidates in a lane is ambiguity, not evidence.
      Every other line in the band (1977-11-15's ``PRESENT:``) is left where
      block order puts it;
    * the pair is baseline-aligned (their vertical extents overlap) and
      separated by the same horizontal gap ``_try_aligned_run`` requires;
    * the label is narrower than its value by the same ``LABEL_COLUMN_WIDTH_SHARE``
      ratio the run's rows satisfy. Applied to this row's own two widths, so a
      value LONGER than any name the run accepted (1990-11-13's "Gillum,
      Deputy Assistant Secretary") is not evidence against the pairing;
    * the label's WHOLE text is one the run already observed.

    ``MEASURE_FILL_SHARE_MAX`` is deliberately not applied: it is a
    distribution statistic over a whole right block (what share of its lines
    run to the block's own maximum width), and a single line's fill share is
    always 1.0. Using it per row rejects every candidate on arithmetic rather
    than evidence.
    """
    lane_left, lane_right = lanes
    in_left = [it for it in band if lane_left[0] <= it["x0"] <= lane_left[1]]
    in_right = [it for it in band if lane_right[0] <= it["x0"] <= lane_right[1]]
    if len(in_left) != 1 or len(in_right) != 1:
        return None
    label, value = in_left[0], in_right[0]
    if label is value:
        return None
    if label["y1"] <= value["y0"] or value["y1"] <= label["y0"]:
        return None
    gap = value["x0"] - label["x1"]
    if gap <= 0 or gap > gap_max_word_spaces * word_space_width:
        return None
    label_width = label["x1"] - label["x0"]
    value_width = value["x1"] - value["x0"]
    if value_width <= 0 or label_width > LABEL_COLUMN_WIDTH_SHARE * value_width:
        return None
    if _normalized_label(label["text"]) not in vocabulary:
        return None
    return [label, value]


def _relocation_keeps_reading_order(
    anchor_position: int,
    run_first_position: int,
    unit_keys: set[tuple[int, int]],
    unit_y0: float,
    unit_y1: float,
    all_lines: list[dict],
    consumed_run: dict[tuple[int, int], int],
    run_span: dict[int, tuple[float, float]],
) -> bool:
    """True when the move preserves the measured order of the content it crosses.

    Block order itself DOES change -- that is the point of the move. What must
    survive is the relative order the page establishes between the unit and
    every line the move steps over.

    GH-709 round 6. Adopting a pair beside a boundary heading emits the
    heading, the pair and the run's own rows as one unit at the heading's key
    in block order. That move carries the run's rows across every line lying
    between the run's first line and the heading. Each such line changes sides:
    it prints before the whole unit, or after it.

    The move is sound exactly when each crossed line ends up on the side the
    PAGE already puts it -- wholly above the unit if it now prints first,
    wholly below if it now prints last. Astra's wide-heading page is the
    positive case: the two heading lines the run steps over are printed above
    the heading's last line, so the run landing beneath them is vertical order
    restored, not destroyed. A crossed line that belongs to another run is
    judged by that run's whole vertical extent, because the other run's group
    travels with it.

    The comparison is between measured y extents, with no tolerance: a line
    that overlaps the unit vertically has no unambiguous side and refuses.
    """
    low, high = sorted((anchor_position, run_first_position))
    unit_prints_after = anchor_position < run_first_position
    for it in all_lines[low : high + 1]:
        key = (it["bi"], it["li"])
        if key in unit_keys:
            continue
        other = consumed_run.get(key)
        top, bottom = run_span[other] if other is not None else (it["y0"], it["y1"])
        if unit_prints_after:
            if top < unit_y1:
                return False
        elif bottom > unit_y0:
            return False
    return True


def _beside_heading_lines(
    extras: list[dict],
    label: dict,
    bands: list[list[dict]],
    index: int,
) -> list[dict] | None:
    """``extras`` when every one is a heading printed BESIDE the pair.

    GH-709 (Astra design note). ``_adoptable_pair`` moves a declined label/value
    pair into a run's emitted group and leaves every other line of that band
    where block order puts it. When the other line is the section heading
    printed BESIDE the pair -- ``STAFF:`` in the same baseline band as the first
    staff row -- that separation prints the member above the heading that
    introduces it. The tokens all survive and the section affiliation does not,
    which is the loss GH-592 exists to prevent.

    WHAT MOVES is the round-5 ruling (Astra review of 2a868bc), and it inverts
    rounds 1-4. Those pulled the extra to the pair, forming one unit placed at
    the boundary band's position relative to the run. That is what made a
    heading's independence load-bearing: to move its last line safely you had
    to prove the lines above it were not part of it, and no test does. Three
    attempts failed on real PyMuPDF geometry -- shared block membership, a
    shared left edge, and a left-aligned stack crossing the label lane -- and
    each was defeated by an ordinary heading a page may legitimately contain.

    So the extra never moves. It stays exactly where the caller's block order
    puts it, and so does everything above it; the PAIR travels to the extra and
    is emitted immediately after it. A heading of any line count therefore
    stays intact and still precedes its member, and no claim about the lines
    above the extra is needed, because none of them is touched. This also
    removes the abstention Astra measured a real cost for: refusing every
    intersecting line above kept the synthetic heading whole but displaced
    ``Burns, Chairman`` eleven lines down the 1977-11-15 roster, away from his
    own label.

    Each extra must still qualify, and each on evidence:

    * it lies wholly LEFT of the label, so its reading position within the row
      is unambiguous and it overlaps neither the label nor the value;
    * it is baseline-aligned with the label (their vertical extents overlap),
      so it is printed on that row rather than merely near it;
    * nothing in the band immediately BELOW may be its own continuation. That
      side still matters under the round-5 rule: the pair is inserted directly
      after the extra, so a heading that carries on downward would have the
      label and value pushed between its own two lines.

    A continuation cannot avoid being printed over the same horizontal ground
    as the line it continues: however it is aligned inside its column -- flush,
    indented, centred, hanging -- its x-extent INTERSECTS. So the test is
    horizontal intersection with the band below, across every block, with no
    tolerance of its own.

    There is deliberately no test on the band ABOVE. Rounds 1-4 needed one and
    could not build one that survived review; round 5 does not need one, since
    the extra is not being moved away from whatever is above it.
    """
    for extra in extras:
        if extra["x1"] > label["x0"]:
            return None
        if extra["y1"] <= label["y0"] or label["y1"] <= extra["y0"]:
            return None
        below = index + 1
        if below < len(bands):
            for other in bands[below]:
                if other["x1"] > extra["x0"] and extra["x1"] > other["x0"]:
                    return None
    return extras


def _try_aligned_run(
    items: list[dict],
    word_space_width: float,
    gap_max_word_spaces: float,
    word_width: float,
) -> list[str] | None:
    """Test whether ``items`` (all lines in a candidate block range) form one
    aligned two-column run, returning the merged row texts if so, else None.

    Clusters lines by their trimmed LEFT edge (``x0``), not right edge: a
    column's start position is stable across its own rows regardless of how
    long each row's content is (a name plus a title vs. a bare name), where
    the row's right edge is not. See ``_cluster_two_bands`` for how a
    mixed-content leading row (this ticket's "PRESENT: Mr." row, whose own
    left edge is nowhere near its column's other rows) still ends up
    correctly classified.

    A narrow gap plus a perfect bijection is NOT sufficient evidence of a
    label/value pair (GH-592 Astra finding): two independent, unrelated
    prose sentences placed in adjacent narrow columns can satisfy both, and
    merging them silently swaps their second halves -- every word is
    preserved, the meaning is destroyed. See ``LABEL_COLUMN_WIDTH_SHARE``'s
    derivation for the additional width-ratio check this requires.

    A narrow-left/wide-right width asymmetry is not sufficient either (GH-592
    Astra RESIDUAL finding): a short label repeated down the left plus a
    ragged list of unrelated, unequal-length sentences on the right can pass
    both prior checks too. See ``RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS`` /
    ``MEASURE_FILL_SHARE_MAX`` for the wrapped-body-prose discriminator this
    requires, and the log for the specific contrived case this does not
    catch (documented as an accepted residual, not silently loosened).
    """
    if len(items) < _ALIGNED_RUN_MIN_ROWS * 2:
        return None

    split = _split_two_columns(items)
    if split is None:
        return None
    left, right = split
    if len(left) < _ALIGNED_RUN_MIN_ROWS or len(left) != len(right):
        return None

    # GH-592 Astra finding: a narrow gap plus a perfect bijection is not
    # enough evidence -- two independent, unrelated prose columns (each
    # close to full column width) can satisfy both, and merging them
    # destroys meaning even though every word is preserved. A genuine label
    # column is always much narrower than the value column it labels; two
    # prose columns are not. See LABEL_COLUMN_WIDTH_SHARE's derivation.
    left_width = statistics.median([it["x1"] - it["x0"] for it in left])
    right_width = statistics.median([it["x1"] - it["x0"] for it in right])
    if right_width <= 0 or left_width > LABEL_COLUMN_WIDTH_SHARE * right_width:
        return None

    # GH-592 Astra RESIDUAL finding: width asymmetry alone identifies "the
    # left block is narrow", not "the left block is a label column" -- a
    # majority of the right block's own lines running up against its own
    # widest line is the signature of a WRAPPED PARAGRAPH (the greedy
    # line-wrap fills every line but the last), not a list of independent
    # short values. See RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS /
    # MEASURE_FILL_SHARE_MAX's derivation.
    if word_width > 0:
        right_widths = [it["x1"] - it["x0"] for it in right]
        max_right_width = max(right_widths)
        tol = RIGHT_BLOCK_FILL_TOLERANCE_WORD_WIDTHS * word_width
        fill_share = sum(1 for w in right_widths if (max_right_width - w) <= tol) / len(
            right_widths
        )
        if fill_share > MEASURE_FILL_SHARE_MAX:
            return None

    left.sort(key=lambda it: it["y0"])
    right.sort(key=lambda it: it["y0"])

    merged: list[str] = []
    for l, r in zip(left, right):
        # Same row: the two lines' vertical extents must actually overlap, not
        # merely land at the same sorted rank.
        if l["y1"] <= r["y0"] or r["y1"] <= l["y0"]:
            return None
        # Left must genuinely sit to the left of right (x-disjoint), by a gap
        # comparable to -- not many times -- a word space. A justified
        # multi-column prose gutter fails this by an order of magnitude.
        gap = r["x0"] - l["x1"]
        if gap <= 0 or gap > gap_max_word_spaces * word_space_width:
            return None
        merged.append(f"{l['text'].rstrip()} {r['text'].rstrip()}".rstrip())

    return merged


def _find_aligned_runs(
    bands: list[list[dict]],
    word_space_width: float,
    word_width: float,
) -> list[tuple[int, int, list[str]]]:
    """Find maximal contiguous band ranges that are aligned two-column runs.

    ``bands[i]`` is the list of line records (``{"text", "y0", "y1", "x0",
    "x1"}``, already restricted to lines with at least one word) for the
    i-th baseline band (see ``_line_baseline_bands``), in baseline (y) order.

    GH-592 round 2: this walks by BASELINE BAND, not by PyMuPDF text block
    (round 1 / C1) -- a band is one visual row's worth of lines regardless of
    which block(s) they came from, so the accumulated left/right line counts
    can reach a bijection within a few bands even when the underlying blocks
    split a two-column list unevenly. The growth/fail-streak search itself,
    and the four guards ``_try_aligned_run`` applies, are unchanged from
    round 1.

    Returns ``(start, end, merged_row_texts)`` triples, ``end`` inclusive,
    positions into ``bands``; ranges never overlap.
    """
    n = len(bands)
    runs: list[tuple[int, int, list[str]]] = []
    pos = 0
    while pos < n:
        items = list(bands[pos])
        best: tuple[int, list[str]] | None = None
        fail_streak = 0
        end = pos
        while end + 1 < n and fail_streak < _ALIGNED_RUN_FAIL_STREAK_LIMIT:
            end += 1
            items = items + bands[end]
            candidate = _try_aligned_run(
                items, word_space_width, ALIGNED_RUN_GAP_MAX_WORD_SPACES, word_width
            )
            if candidate is not None:
                best = (end, candidate)
                fail_streak = 0
            else:
                fail_streak += 1
        if best is not None:
            end_pos, merged_lines = best
            runs.append((pos, end_pos, merged_lines))
            pos = end_pos + 1
        else:
            pos += 1
    return runs


#: Fraction of the page's own median line HEIGHT used as the tolerance for
#: "these two lines are the same visual row" in ``_line_baseline_bands``.
#: Measured on the 1968-10-29 Fed fixture (see
#: docs/log/2026-09-10_592-line-level-bijection.md): a genuine same-row pair
#: (a "Mr." line and its name line) has y-center deltas of 0.1-0.9pt against
#: a median line height of ~13.4pt, while the step to the NEXT row's center
#: is ~11.2-13pt -- same-row deltas are under 7% of a line height, the
#: next-row step is over 80%. Naively grouping by y-EXTENT overlap (tried
#: first) chains transitively across the whole 11-row list into one band,
#: because this typewriter text's line height (~13.5pt) exceeds its own row
#: spacing (~11.5pt) -- every line's box already overlaps its neighbour's.
#: Comparing y-CENTER deltas against half a line height sits with wide
#: margin below the next-row step and well above the same-row jitter.
_ROW_BAND_CENTER_TOLERANCE_FRACTION = 0.5


def _median_line_height(flat_lines: list[dict]) -> float | None:
    """Median line-box height (``y1 - y0``) across ``flat_lines``.

    The yardstick ``_line_baseline_bands`` scales its row-center tolerance
    by -- see ``_ROW_BAND_CENTER_TOLERANCE_FRACTION`` for why an
    extent-overlap test does not work for this. Returns ``None`` when there
    are no measurable lines.
    """
    heights = [it["y1"] - it["y0"] for it in flat_lines if it["y1"] > it["y0"]]
    if not heights:
        return None
    heights.sort()
    mid = len(heights) // 2
    if len(heights) % 2:
        return heights[mid]
    return (heights[mid - 1] + heights[mid]) / 2.0


def _line_baseline_bands(flat_lines: list[dict]) -> list[list[dict]]:
    """Group lines into bands by proximity of their vertical CENTER, not block.

    GH-592 round 2 (see docs/log/2026-09-07_D3-fed-table-lane-remeasure.md's
    "#592" section): the source PDF can split a visual two-column list's
    honorific and name columns across an UNEQUAL number of PyMuPDF text
    blocks (e.g. the 1968-10-29 Fed minutes' "Mr." column is 3 blocks
    totalling 11 lines while its name column is 3 *different* blocks
    totalling 12 lines) -- a block-granularity walk (round 1, C1/#631) grows
    the candidate item set one whole block at a time and never lands on a
    block-range boundary where the accumulated left/right line counts are
    equal, so the bijection precondition in ``_try_aligned_run`` never holds
    within the fail-streak budget.

    Grouping by actual vertical position instead of block membership makes a
    baseline row the unit of growth: each band here corresponds to one
    visual row, independent of which block(s) contributed its lines. Uses
    the CENTER of each line's y-extent, clustered against the previous
    line's center within ``_ROW_BAND_CENTER_TOLERANCE_FRACTION`` of the
    page's median line height -- not extent overlap (see that constant's
    derivation for why overlap chains the whole list into one band on this
    typewriter-spaced text).
    """
    if not flat_lines:
        return []
    line_height = _median_line_height(flat_lines) or 0.0
    tolerance = line_height * _ROW_BAND_CENTER_TOLERANCE_FRACTION

    ordered = sorted(flat_lines, key=lambda it: (it["y0"] + it["y1"]) / 2.0)
    bands: list[list[dict]] = [[ordered[0]]]
    last_center = (ordered[0]["y0"] + ordered[0]["y1"]) / 2.0
    for item in ordered[1:]:
        center = (item["y0"] + item["y1"]) / 2.0
        if center - last_center <= tolerance:
            bands[-1].append(item)
        else:
            bands.append([item])
        last_center = center
    return bands
