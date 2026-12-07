"""Align candidate rows and columns to native table geometry."""

from __future__ import annotations

import re

from socr.tables.binding_geometry import _NativeRow
from socr.tables.grid_parser import (
    _candidate_row_multiset,
    _is_group_header_row,
    _is_label_only_row,
)
from socr.tables.native_verifier import (
    _normalize_binding_numeric_token,
    _normalize_cell,
    is_numeric_token,
    label_key,
)


# --------------------------------------------------------------------------
# A2 — row anchor/interpolation binding
# --------------------------------------------------------------------------


def model_row_is_header_tier(native_row: _NativeRow, cand_row: tuple[str, ...] | list[str]) -> bool:
    """A blank-label model row whose cells are column headings over a native year row.

    ``Sep 2017 | Dec 2030`` against the native tokens ``2017 | 2030``: a heading
    tier the model wrote below an empty header row, not a data row with missing
    numbers. It is recognised only when every native lane token has, in order,
    one non-empty model cell whose whitespace tokens hold exactly that number
    (normalised) plus at least one word, and the model row has no other
    non-empty cell. Anything else -- a different year, a cell that is only a
    number, a stray extra cell -- is not a tier and is judged as before.

    Recognising a tier means the row is neither matched nor contradicted: the
    caller counts it ambiguous, so the table can never be VERIFIED on it.
    """
    if native_row.is_parent or not native_row.lane_tokens:
        return False
    if cand_row and cand_row[0].strip():
        return False
    cells = [c for c in cand_row[1:] if _normalize_cell(c).strip()]
    natives = [text for _lane, (text, _amb) in sorted(native_row.lane_tokens.items())]
    if len(cells) != len(natives):
        return False
    for cell, native in zip(cells, natives, strict=True):
        tokens = [t for t in re.split(r"\s+", _normalize_cell(cell).strip()) if t]
        numeric = [t for t in tokens if is_numeric_token(t)]
        if len(numeric) != 1 or len(tokens) < 2:
            return False
        if _normalize_binding_numeric_token(numeric[0]) != _normalize_binding_numeric_token(native):
            return False
    return True


def _bind_rows(
    native_rows: list[_NativeRow], grid_rows: tuple[tuple[str, ...], ...]
) -> dict[int, int]:
    """Return {candidate_row_idx: native_row_idx} for rows A2 can bind.

    Numeric rows are anchored and interpolated in compressed sequences that
    omit value-less rows.  Once an interval's numeric order is established,
    value-less rows in the corresponding original-row interval may be paired
    by order only when both sides have the same number of value-less rows.
    This keeps an empty candidate row from being used as padding for a native
    numeric row (or vice versa).

    Rows outside the returned mapping are reported by :func:`bind`; whether
    that makes row binding unverifiable is determined from numeric-row
    coverage, while the two value-less row populations are exposed as
    content-free counters.
    """
    cand_multisets = [_candidate_row_multiset(r) for r in grid_rows]
    native_multisets = [nr.multiset for nr in native_rows]

    # Compress both sequences before doing any anchoring or interpolation.
    # An empty multiset is a panel, units, note, or other value-less row; it
    # has no numeric identity with which to establish an interval boundary.
    cand_numeric_idxs = [idx for idx, multiset in enumerate(cand_multisets) if multiset]
    native_numeric_idxs = [idx for idx, multiset in enumerate(native_multisets) if multiset]
    cand_numeric_multisets = [cand_multisets[idx] for idx in cand_numeric_idxs]
    native_numeric_multisets = [native_multisets[idx] for idx in native_numeric_idxs]

    # Index numeric multisets by their canonical (sorted) tuple form.
    native_by_key: dict[tuple, list[int]] = {}
    for i, ms in enumerate(native_numeric_multisets):
        key = tuple(sorted(ms.items()))
        native_by_key.setdefault(key, []).append(i)

    cand_by_key: dict[tuple, list[int]] = {}
    for i, ms in enumerate(cand_numeric_multisets):
        key = tuple(sorted(ms.items()))
        cand_by_key.setdefault(key, []).append(i)

    # Coordinates here are positions in the compressed numeric sequences,
    # not positions in the original row lists.  This is the key distinction:
    # an inserted candidate units row must not change which numeric rows are
    # in the interval between two anchors.
    anchors: list[tuple[int, int]] = []  # (compressed cand idx, compressed native idx)
    for i, ms in enumerate(cand_numeric_multisets):
        key = tuple(sorted(ms.items()))
        native_matches = native_by_key.get(key, [])
        cand_matches = cand_by_key.get(key, [])
        if len(native_matches) == 1 and len(cand_matches) == 1:
            anchors.append((i, native_matches[0]))

    anchors.sort()
    # Keep only a monotonically increasing subsequence of native indices
    # (a non-monotonic anchor is a false anchor — drop it rather than guess).
    monotonic: list[tuple[int, int]] = []
    last_native = -1
    for cand_idx, native_idx in anchors:
        if native_idx > last_native:
            monotonic.append((cand_idx, native_idx))
            last_native = native_idx

    binding: dict[int, int] = {
        cand_numeric_idxs[cand_idx]: native_numeric_idxs[native_idx]
        for cand_idx, native_idx in monotonic
    }

    n_cand_numeric = len(cand_numeric_idxs)
    n_native_numeric = len(native_numeric_idxs)
    boundaries = [(-1, -1)] + monotonic + [(n_cand_numeric, n_native_numeric)]
    for k in range(len(boundaries) - 1):
        c0, nv0 = boundaries[k]
        c1, nv1 = boundaries[k + 1]
        cand_numeric_interval = range(c0 + 1, c1)
        native_numeric_interval = range(nv0 + 1, nv1)
        numeric_interval_is_ordered = len(cand_numeric_interval) == len(native_numeric_interval)
        if numeric_interval_is_ordered:
            for off, ci in enumerate(cand_numeric_interval):
                binding[cand_numeric_idxs[ci]] = native_numeric_idxs[native_numeric_interval[off]]

        # The compressed interval's endpoints are numeric rows in the
        # original sequences.  The slices between those endpoints therefore
        # contain only value-less rows.  Pairing is allowed only after the
        # numeric interval itself has an order-preserving interpretation and
        # the value-less populations have the same cardinality.  In
        # particular, an empty candidate row can never consume a native row
        # that carries numbers just to make the original row counts equal.
        cand_start = -1 if c0 < 0 else cand_numeric_idxs[c0]
        cand_end = len(grid_rows) if c1 == n_cand_numeric else cand_numeric_idxs[c1]
        native_start = -1 if nv0 < 0 else native_numeric_idxs[nv0]
        native_end = len(native_rows) if nv1 == n_native_numeric else native_numeric_idxs[nv1]
        cand_valueless_interval = [
            idx for idx in range(cand_start + 1, cand_end) if not cand_multisets[idx]
        ]
        native_valueless_interval = [
            idx for idx in range(native_start + 1, native_end) if not native_multisets[idx]
        ]
        if numeric_interval_is_ordered and len(cand_valueless_interval) == len(
            native_valueless_interval
        ):
            for cand_idx, native_idx in zip(cand_valueless_interval, native_valueless_interval):
                binding[cand_idx] = native_idx
        # Otherwise the value-less rows stay unbound and are counted by bind().

    # A candidate parent can contain invented values even though the native
    # parent is value-less.  Preserve the existing parent-row invention
    # diagnostic for that narrow, label-confirmed shape when the compressed
    # numeric sequences have different lengths because of the candidate's
    # lane layout.  This is not a general row-count equalisation fallback:
    # every pair must be label-compatible, and an empty candidate row is
    # explicitly never allowed to consume a numeric native row.
    remaining_candidates = [idx for idx in range(len(grid_rows)) if idx not in binding]
    remaining_native = [idx for idx in range(len(native_rows)) if idx not in binding.values()]
    if len(remaining_candidates) == len(remaining_native):
        fallback_pairs = list(zip(remaining_candidates, remaining_native))

        def _fallback_pair_allowed(cand_idx: int, native_idx: int) -> bool:
            candidate_multiset = cand_multisets[cand_idx]
            native_row = native_rows[native_idx]
            candidate_label = grid_rows[cand_idx][0].strip()
            native_label = native_row.row_path[-1].strip() if native_row.row_path else ""
            labels_match = bool(candidate_label and native_label) and label_key(
                candidate_label
            ) == label_key(native_label)
            if not labels_match:
                return False
            if not candidate_multiset:
                # In particular, do not pair a value-less candidate with a
                # numeric native merely because the unresolved lists align.
                return bool(not native_row.multiset)
            return bool(native_row.multiset or native_row.is_parent)

        has_parent_invention = any(
            cand_multisets[cand_idx]
            and not native_rows[native_idx].multiset
            and native_rows[native_idx].is_parent
            for cand_idx, native_idx in fallback_pairs
        )
        if has_parent_invention and all(
            _fallback_pair_allowed(cand_idx, native_idx) for cand_idx, native_idx in fallback_pairs
        ):
            for cand_idx, native_idx in fallback_pairs:
                binding[cand_idx] = native_idx

    return binding


def _best_lane_column_map(
    native_rows: list[_NativeRow],
    grid_rows: tuple[tuple[str, ...], ...],
    row_binding: dict[int, int],
    lane_count: int,
    n_cand_cols: int,
) -> dict[int, int]:
    """The single monotone, injective lane -> (0-based data column) map that
    maximises numeric agreement across rows ``_bind_rows`` already anchored.

    Used only when ``lane_count != n_cand_cols`` (``bind`` has already set
    ``column_binding_unverifiable``) to salvage column-level signal from an
    otherwise-abandoned table. Same DP shape as
    ``benchmark.table_exactness._best_lane_column_map`` — map / skip-lane /
    skip-column, monotone and injective, so a genuine column transposition
    is never explained away as a match — but scored from this module's own
    native lane tokens and candidate cells rather than that module's
    ``LabeledRow``, since binding.py's row/lane representation is its own.

    The map is used ONLY to identify which lanes/columns the DP could not
    place anywhere — the ones with no counterpart under ANY admissible
    assignment of the rest — never to claim a value match or contradiction
    for the lanes/columns it DOES place: the table stays
    ``column_binding_unverifiable`` regardless of what this returns.
    """
    if lane_count == 0 or n_cand_cols == 0:
        return {}

    score = [[0] * n_cand_cols for _ in range(lane_count)]
    for cand_idx, native_idx in row_binding.items():
        native_row = native_rows[native_idx]
        if native_row.is_parent:
            continue
        cand_row = grid_rows[cand_idx]
        for lane, (native_text, ambiguous) in native_row.lane_tokens.items():
            if ambiguous or not (0 <= lane < lane_count):
                continue
            for col_idx in range(n_cand_cols):
                col = col_idx + 1
                cand_text = cand_row[col].strip() if col < len(cand_row) else ""
                # #766: decode entities/strip presentation BEFORE the numeric
                # gate, same as the #690 fix to `_candidate_row_multiset` --
                # otherwise `&minus;1.5` fails `is_numeric_token` on its raw
                # form and the DP never scores a lane that genuinely matches,
                # so it gets mapped elsewhere (or left unmapped) instead.
                cand_normalized = _normalize_cell(cand_text) if cand_text else ""
                if not cand_normalized or not is_numeric_token(cand_normalized):
                    continue
                if _normalize_binding_numeric_token(
                    native_text
                ) == _normalize_binding_numeric_token(cand_normalized):
                    score[lane][col_idx] += 1

    dp = [[0] * (n_cand_cols + 1) for _ in range(lane_count + 1)]
    choice = [[""] * (n_cand_cols + 1) for _ in range(lane_count + 1)]
    for i in range(lane_count + 1):
        for j in range(n_cand_cols + 1):
            if i == 0 and j == 0:
                continue
            best, best_choice = -1, ""
            if i > 0 and j > 0:
                candidate = dp[i - 1][j - 1] + score[i - 1][j - 1]
                if candidate > best:
                    best, best_choice = candidate, "map"
            if j > 0 and dp[i][j - 1] > best:
                best, best_choice = dp[i][j - 1], "skip_column"
            if i > 0 and dp[i - 1][j] > best:
                best, best_choice = dp[i - 1][j], "skip_lane"
            dp[i][j] = best
            choice[i][j] = best_choice

    mapping: dict[int, int] = {}
    i, j = lane_count, n_cand_cols
    while i > 0 or j > 0:
        move = choice[i][j]
        if move == "map":
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif move == "skip_column":
            j -= 1
        else:
            i -= 1
    return mapping


def _wrapped_label_merge_plan(
    native_rows: list, rows: tuple[tuple[str, ...], ...]
) -> tuple[int, ...]:
    """#624b: candidate row indices that are a wrapped label merging onto
    ``rows[i + 1]``, proven against native geometry.

    A text-only rule is unsafe: this same label-only-row-followed-by-
    data-row SHAPE is also how a legitimate value-less parent row (a
    section/panel heading) or a units/footnote annotation sits above its
    first data row (see ``test_invented_digits_on_parent_heading_row_are_model_unbound``,
    ``test_candidate_valueless_units_row_absorbed_in_header_preserves_numeric_row_binding``)
    -- nothing in the candidate's own cell text tells those apart from a
    genuinely wrapped label with no lexicon or source-geometry access. This
    is also why the merge cannot live in ``parse_grid`` (markdown text only,
    no native words) -- it must run in ``bind()``, once native geometry
    exists.

    The native page does tell them apart. Run the ordinary anchor/
    interpolation binding once on the UNMERGED rows: a legitimate parent or
    units row binds to its own native counterpart (or is reported unbound
    with the next row's OWN label already matching native exactly -- nothing
    to gain by merging). A genuinely wrapped label's neighbour instead binds
    to a native row whose real label is LONGER than the neighbour's own
    label alone -- the source line the candidate split in two. Only THAT
    proven case merges: the merge is accepted only when the merged text is
    an exact ``label_key`` match for the native row it explains, never
    merely because the neighbour's own label came up short.

    GH-624b: that single-baseline proof (``row_path[-1]``) cannot see the
    case where NATIVE ITSELF prints the label across two baselines (a
    section heading is represented identically -- see the module's
    ``gh 624b parked`` history). Widening the proof to the native row's
    FULL ``row_path`` joined would catch that case, but is isomorphic to a
    legitimate parent-heading-row-plus-child and merges the heading too
    (``test_bound_parent_row_increments_row_labels_checked``). The owner
    ruled ``bind()`` may consume font evidence as the missing
    discriminator: a wrapped label's two printed lines are the SAME run of
    text (same face/size/weight); a heading is typographically distinct
    from its child. So the widened match only fires when BOTH native rows
    it explains -- the label-only row's own native band, and the
    following row's own native band -- carry equal, unambiguous
    ``label_font`` signatures (from the optional ``spans`` argument to
    ``bind()``). No spans, or disagreeing/ambiguous fonts, means no
    widened merge -- fail closed, matching every guard fixture, which
    supplies no font data at all.

    GH-692: font equality alone is NOT sufficient either -- a genuine
    section heading can reuse its child's exact typeface, and the joined-
    ``row_path`` proof above is satisfied by every parent-heading-plus-
    child pair, not only a wrapped label. The remaining discriminator is
    indentation: a wrapped label's second baseline is the same stub cell
    continuing onto a second printed line (same, shallower, or only
    slightly deeper left edge than the first line -- within one em of the
    label's own font size, tolerating extraction jitter and an ordinary
    hanging indent); a real child row nested under a heading starts a full
    indentation step (more than one em) to the right of it. See the
    ``label_bbox`` comparison guarding ``font_widened`` below.
    """
    if not rows:
        return (), {}

    trial_binding = _bind_rows(native_rows, rows)
    merge_at: list[int] = []
    # GH-624b round 4 (Astra P1): the label this merge was PROVEN against --
    # ``row_path[-1]`` for the narrow proof, the full joined ``row_path`` for
    # the widened one -- keyed by the pre-merge candidate index. The ordinary
    # post-merge label check (in ``bind()``) must compare the merged label
    # against THIS, not against the native row it ends up bound to's own
    # ``row_path[-1]``: after the merge, ``_bind_rows`` rebinds the merged
    # candidate row onto the native DATA band (the one carrying the numeric
    # value), whose own leaf label is deliberately shorter than the merged
    # text -- comparing against that leaf manufactures a contradiction out
    # of the very merge that proved the two texts describe the same row.
    proven_native_label: dict[int, str] = {}
    i = 0
    while i < len(rows):
        row = rows[i]
        if (
            _is_label_only_row(row)
            and i + 1 < len(rows)
            and not _is_label_only_row(rows[i + 1])
            and not _is_group_header_row(rows, i)
        ):
            next_row = rows[i + 1]
            native_idx = trial_binding.get(i + 1)
            native_label = (
                native_rows[native_idx].row_path[-1].strip()
                if native_idx is not None and native_rows[native_idx].row_path
                else ""
            )
            merged_label = f"{row[0].strip()} {next_row[0].strip()}".strip()
            proven = bool(native_label) and label_key(merged_label) == label_key(native_label)
            next_alone_already_matches = bool(native_label) and label_key(
                next_row[0].strip()
            ) == label_key(native_label)

            # GH-624b widened proof: native itself split the label across two
            # baselines. ``next_alone_already_matches`` is True in BOTH the
            # wrapped-label case and the heading case (the parked issue
            # comment measured this: the two fixtures are isomorphic on every
            # text/geometry signal), so it cannot gate the widened branch --
            # font evidence is the only discriminator, never text sameness.
            font_widened = False
            native_label_wide = ""
            native_idx_this = trial_binding.get(i)
            if (
                native_idx is not None
                and native_idx_this is not None
                and native_rows[native_idx_this].is_parent
                and native_rows[native_idx].row_path
            ):
                native_label_wide = " ".join(
                    p.strip() for p in native_rows[native_idx].row_path
                ).strip()
                wide_proven = bool(native_label_wide) and label_key(merged_label) == label_key(
                    native_label_wide
                )
                if wide_proven:
                    font_a = native_rows[native_idx_this].label_font
                    font_b = native_rows[native_idx].label_font
                    font_widened = font_a is not None and font_a == font_b
                    # GH-692: font equality is necessary but not sufficient --
                    # a genuine section heading can reuse its child's exact
                    # typeface, and this widened proof (the merged text
                    # matching the native row's own joined ``row_path``) is
                    # satisfied by EVERY parent-heading-plus-child pair, not
                    # only by a genuinely wrapped label (``_native_rows``
                    # hands a data row whatever is on the indent-prefix stack
                    # regardless of the data row's own indent, so the joined
                    # match alone proves nothing about which case this is).
                    # The two cases still differ on indentation: a wrapped
                    # label's second printed baseline is the SAME stub cell
                    # continuing onto a second line, so it starts at the same
                    # (or a shallower) left edge as the first line; a real
                    # child row nested under a section heading starts to the
                    # right of it -- the same indent relationship
                    # ``_native_rows`` itself requires before a value-less
                    # row is ever treated as another row's ancestor. Bbox
                    # evidence abstains (no widened merge) on a missing
                    # bbox rather than guess, matching the module's
                    # fail-closed rule for ambiguous geometry.
                    #
                    # GH-692 round 2 (Astra/owner measured): exact x0
                    # equality is too strict -- real extracted continuation
                    # lines carry sub-point jitter (glyph left side
                    # bearing, kerning, float rounding through the
                    # extraction path), and a small hanging indent is a
                    # standard continuation-line convention; neither should
                    # refuse a genuinely wrapped label. A one-EM tolerance
                    # (the label's own font point size) is the data-derived
                    # answer: one em is the standard typographic unit for
                    # an indentation step, comfortably larger than
                    # jitter/hanging-indent offsets and comfortably smaller
                    # than a genuine nesting level (a distinct indentation
                    # column, not a sub-character shift). Only an indent
                    # step LARGER than one em is treated as a real nested
                    # child; this does not claim to bound a nesting level
                    # that is itself smaller than one em, which this
                    # module has no way to observe.
                    #
                    # GH-692 P2 (Astra, confirmed by execution): this MUST
                    # be the row's unrounded ``label_font_size``, never
                    # ``label_font``'s ``round(size)`` bucket -- that
                    # rounding is correct for FONT EQUALITY (bucketing
                    # near-identical sizes together is the point) but wrong
                    # for a GEOMETRIC distance: a 6.49pt label rounds to
                    # 6 (a genuinely merging 6.25pt continuation would then
                    # read as exceeding tolerance) and a 6.51pt label
                    # rounds to 7 (a genuine 6.75pt nested child would then
                    # read as fitting inside it). Missing/ambiguous raw
                    # size abstains (no widened merge), same fail-closed
                    # posture as a missing bbox.
                    #
                    # Known gap (owner review, not fixed here): this only
                    # refuses when the child sits to the RIGHT of the
                    # heading. A centred or left-shifted heading over a
                    # shallower child produces a negative ``indent_delta``,
                    # which never exceeds ``one_em`` and so never refuses --
                    # the prefix stack in ``_native_rows`` gives no
                    # independent protection here, since a data row inherits
                    # whatever ``is_parent`` context is on the stack
                    # regardless of its own x0. Not known to occur in any
                    # measured corpus; see
                    # docs/log/2026-09-17_692-same-font-heading-merge.md.
                    if font_widened:
                        heading_bbox = native_rows[native_idx_this].label_bbox
                        child_bbox = native_rows[native_idx].label_bbox
                        if heading_bbox is None or child_bbox is None:
                            font_widened = False
                        else:
                            indent_delta = child_bbox[0] - heading_bbox[0]
                            one_em = native_rows[native_idx_this].label_font_size
                            if one_em is None or indent_delta > one_em:
                                font_widened = False

            if proven and not next_alone_already_matches:
                merge_at.append(i)
                proven_native_label[i] = native_label
                i += 2
                continue
            if font_widened:
                merge_at.append(i)
                proven_native_label[i] = native_label_wide
                i += 2
                continue
        i += 1

    return tuple(merge_at), proven_native_label


def _native_label_with_trailing_wrap(native_rows: list, native_idx: int) -> str:
    """The native row's label joined with a wrapped second printed line, or ``""``.

    The mirror of #624b's merge: there the MODEL splits a label the page prints
    on one line; here the PAGE prints a label across two baselines (the numbers
    sit on the first) and the model, correctly, writes one label. The second
    line is read by ``_native_rows`` as a value-less row directly below the data
    row. It is taken as the continuation only on the evidence #692 requires of a
    wrapped label against a nested heading: both lines carry the same
    unambiguous font signature, and the second starts no further left than the first and no more than one em to
    the right of it. No font data, a missing bbox or a number on the second
    line gives ``""`` -- the label then compares as it always did. The caller
    still requires the joined text to equal the model's label, so this can only
    remove a contradiction the model's own wording proves false.
    """
    if native_idx + 1 >= len(native_rows):
        return ""
    this, nxt = native_rows[native_idx], native_rows[native_idx + 1]
    if this.is_parent or not nxt.is_parent or nxt.multiset or not this.row_path or not nxt.row_path:
        return ""
    if this.label_font is None or this.label_font != nxt.label_font:
        return ""
    if this.label_bbox is None or nxt.label_bbox is None or this.label_font_size is None:
        return ""
    if not 0 <= nxt.label_bbox[0] - this.label_bbox[0] <= this.label_font_size:
        return ""  # a wrap never starts left of its first line
    return f"{this.row_path[-1].strip()} {nxt.row_path[-1].strip()}".strip()


def _apply_wrapped_label_merges(
    rows: tuple[tuple[str, ...], ...],
    merge_at: tuple[int, ...],
    proven_native_label: dict[int, str] | None = None,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[int, str]]:
    """Collapse each ``rows[i]`` named in *merge_at* onto ``rows[i + 1]``.

    *merge_at* comes from :func:`_wrapped_label_merge_plan` run against the
    full-column candidate rows; applying the same index plan to a
    column-projected parallel row tuple (``grid.rows`` after
    ``_project_candidate_data_columns``) keeps both grids row-aligned with
    ``row_binding``, since column 0 (the label column) survives projection
    unchanged.

    Also re-keys *proven_native_label* (pre-merge candidate index -> the
    label the merge was proven against) to the POST-merge output index, so
    ``bind()``'s label-contradiction check can look up the right label for a
    merged row without re-deriving it (Astra P1, GH-624b round 4).
    """
    merge_set = set(merge_at)
    proven_native_label = proven_native_label or {}
    merged: list[tuple[str, ...]] = []
    merge_events: list[str] = []
    label_overrides: dict[int, str] = {}
    i = 0
    out_idx = 0
    while i < len(rows):
        if i in merge_set:
            next_row = rows[i + 1]
            merged_label = f"{rows[i][0].strip()} {next_row[0].strip()}".strip()
            merged.append((merged_label,) + next_row[1:])
            merge_events.append(merged_label)
            if i in proven_native_label:
                label_overrides[out_idx] = proven_native_label[i]
            out_idx += 1
            i += 2
            continue
        merged.append(rows[i])
        out_idx += 1
        i += 1

    return tuple(merged), tuple(merge_events), label_overrides
