"""Conservative repairs to native text lines backed by PDF geometry.

Only decimal punctuation with a zero-advance period glyph is repaired. Column
reordering is restricted to pages with two overlapping text columns and a
clear right-before-left stream order.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class NativePageProjection:
    """One page's ordered lines and occurrence-keyed line repairs."""

    lines: list[tuple]
    changed: bool
    repairs: dict[tuple[int, int], tuple[str, str]]
    reordered: bool
    unresolved_candidates: tuple[str, ...] = ()
    reorder_aborted: bool = False


def _raw_lines(page, fitz):
    return page.get_text("rawdict", flags=fitz.TEXTFLAGS_TEXT).get("blocks", [])


def _line_text(line):
    return "".join(
        char.get("c", "") for span in line.get("spans", []) for char in span.get("chars", [])
    )


def _dict_line_text(line):
    return "".join(span.get("text", "") for span in line.get("spans", []))


def _line_chars(line):
    return [
        {
            **char,
            "_font": span.get("font"),
            "_size": span.get("size"),
            "_baseline": (span.get("origin") or (None, None))[1],
        }
        for span in line.get("spans", [])
        for char in span.get("chars", [])
    ]


_REFERENCE_LABEL = re.compile(
    r"\b(?:Exhibit|Table|Section|Figure|Box|Part|Note|Step|Item|Page|Pages|Chapter|Chart|Panel|Line|Col|Column|Appendix|Footnote)\s+\d+$",
    re.I,
)
_SPACED_DECIMAL_SHAPE = re.compile(r"\d\s+\.\s*\d|\d\.\s+\d")
_INLINE_SUBSCRIPT_HEAD_RE = re.compile(r"^([A-Za-z0-9+\-,]{1,4})(?=$|[*.),;:\s—–\-])")


def _span_str(span: dict, *, raw: bool = False) -> str:
    if raw and "chars" in span:
        return "".join(ch.get("c", "") for ch in span.get("chars", ()))
    return str(span.get("text", ""))


def spans_with_inline_subscripts(
    spans: list[dict], *, line_dir=None, raw: bool = False
) -> tuple[list[dict], bool]:
    """Mark lowered script-size subscript spans after an italic variable (``i_t`` vs ``it``).

    Fixes born-digital prose pages (e.g. Bernanke 2010 p. 3 ``"In this equation, i_t is
    the prescribed value"`` where italic 10.98pt ``i`` + lowered 7.02pt ``t`` flattened
    to the English pronoun ``"it"``) while leaving raised footnote superscripts
    (``dy < 0``) and ordinary prose untouched.
    """
    if line_dir is not None and (line_dir[0] < 0.99 or abs(line_dir[1]) > 0.01):
        return spans, False
    if len(spans) < 2:
        return spans, False
    out = [dict(s) for s in spans]
    changed = False
    for idx in range(1, len(out)):
        prev, cur = out[idx - 1], out[idx]
        if not (int(prev.get("flags", 0)) & 2):
            continue
        sa = float(prev.get("size") or 0.0)
        sb = float(cur.get("size") or 0.0)
        if sa <= 0.0 or sb <= 0.0:
            continue
        ratio = sb / sa
        if not (0.45 <= ratio <= 0.80):
            continue
        p_orig = prev.get("origin")
        c_orig = cur.get("origin")
        p_bbox = prev.get("bbox")
        c_bbox = cur.get("bbox")
        if not (p_orig and c_orig and p_bbox and c_bbox):
            continue
        dy = float(c_orig[1]) - float(p_orig[1])
        dx = float(c_bbox[0]) - float(p_bbox[2])
        if not (0.08 * sa <= dy <= 0.45 * sa and -2.0 <= dx <= 0.35 * sa):
            continue
        ta = _span_str(prev, raw=raw)
        tb = _span_str(cur, raw=raw)
        if not ta or ta[-1].isspace() or not ta[-1].isalpha():
            continue
        m = _INLINE_SUBSCRIPT_HEAD_RE.match(tb)
        if m is None:
            continue
        sub = m.group(1)
        rest = tb[m.end(1) :]
        formatted = f"_{sub}{rest}" if len(sub) == 1 else f"_{{{sub}}}{rest}"
        if raw and "chars" in cur:
            prefix_chars = [
                {"c": ch, "bbox": c_bbox, "origin": c_orig}
                for ch in ("_" if len(sub) == 1 else "_{")
            ]
            sub_chars = list(cur["chars"][: len(sub)])
            close_chars = [] if len(sub) == 1 else [{"c": "}", "bbox": c_bbox, "origin": c_orig}]
            rest_chars = list(cur["chars"][len(sub) :])
            cur["chars"] = prefix_chars + sub_chars + close_chars + rest_chars
        else:
            cur["text"] = formatted
        changed = True
    return out, changed


def _repair_line_with_candidates(line, inhibited_line, word_spaces, sentence_dot_gaps=None):
    chars = _line_chars(line)
    inhibited = _line_chars(inhibited_line) if inhibited_line else []
    text = _line_text(line)
    default_nonspaces = [c.get("c", "") for c in chars if c.get("c") != " "]
    inhibited_nonspaces = [c.get("c", "") for c in inhibited if c.get("c") != " "]
    matching_nonspaces = default_nonspaces == inhibited_nonspaces

    remove: set[int] = set()
    unresolved: list[str] = []
    for i, char in enumerate(chars):
        if char.get("c") != ".":
            continue
        x0, _y0, x1, _y1 = char.get("bbox", (0, 0, 1, 0))
        if abs(x1 - x0) > 0.01 or i == 0 or i + 1 >= len(chars):
            continue
        left = i - 1
        right = i + 1
        if chars[left].get("c") == " ":
            left -= 1
        if chars[right].get("c") == " ":
            right += 1
        if left < 0 or right >= len(chars):
            continue
        if line.get("dir", (1, 0))[0] < 0.99 or abs(line.get("dir", (1, 0))[1]) > 0.01:
            continue
        related = (chars[left], char, chars[right])
        if len({item.get("_font") for item in related}) != 1:
            continue
        sizes = [item.get("_size") for item in related]
        baselines = [item.get("_baseline") for item in related]
        if any(value is None for value in sizes + baselines):
            continue
        if max(sizes) - min(sizes) > 0.01 or max(baselines) - min(baselines) > 0.01:
            continue
        if not (chars[left].get("c", "").isdigit() and chars[right].get("c", "").isdigit()):
            continue
        prior_digits = 1
        cursor = left - 1
        while cursor >= 0 and chars[cursor].get("c", "").isdigit():
            prior_digits += 1
            cursor -= 1
        prefix = "".join(c.get("c", "") for c in chars[: left + 1]).strip()
        if prior_digits >= 4 or _REFERENCE_LABEL.search(prefix):
            # A year followed by a sentence/list marker is a common false
            # positive (``2024. 1``), and ambiguity must preserve the source.
            continue
        spaces = [j for j in range(left + 1, right) if chars[j].get("c") == " "]
        if not spaces:
            continue
        # Synthetic post-dot space: disappearance under INHIBIT_SPACES is direct
        # evidence. Match the exact decimal token so no other occurrence changes.
        dot_ordinal = sum(c.get("c") != " " for c in chars[:i])
        dot_position_matches = (
            matching_nonspaces
            and dot_ordinal < len(inhibited_nonspaces)
            and inhibited_nonspaces[dot_ordinal] == "."
        )
        inhibited_dot_index = next(
            (
                k
                for k, c in enumerate(inhibited)
                if c.get("c") != " "
                and sum(x.get("c") != " " for x in inhibited[:k]) == dot_ordinal
            ),
            None,
        )
        if dot_position_matches and inhibited_dot_index is not None:
            inhibited_left = inhibited[inhibited_dot_index - 1] if inhibited_dot_index else {}
            inhibited_right = (
                inhibited[inhibited_dot_index + 1]
                if inhibited_dot_index + 1 < len(inhibited)
                else {}
            )
            synthetic = inhibited_left.get("c") != " " and inhibited_right.get("c") != " "
        else:
            synthetic = False
        # Both the inhibited-space and surviving-space paths need tight
        # geometry. INHIBIT_SPACES alone can erase a real sentence gap.
        left_box = chars[left].get("bbox", (0, 0, 0, 0))
        right_box = chars[right].get("bbox", (0, 0, 0, 0))
        gap = right_box[0] - left_box[2]
        font = char.get("_font")
        word_space = word_spaces.get(font) if isinstance(word_spaces, dict) else word_spaces
        space_width = sum(
            max(0.0, c.get("bbox", (0, 0, 0, 0))[2] - c.get("bbox", (0, 0, 0, 0))[0])
            for c in (chars[j] for j in spaces)
        )
        flush = True
        if i + 1 in spaces:
            space_box = chars[i + 1].get("bbox", (0, 0, 0, 0))
            flush = space_box[0] - x1 <= max(0.01, word_space * 0.05) if word_space else False
        elif i - 1 in spaces:
            space_box = chars[i - 1].get("bbox", (0, 0, 0, 0))
            flush = x0 - space_box[2] <= max(0.01, word_space * 0.05) if word_space else False
        tight_gap = (
            word_space is not None
            and gap > 0
            and gap < 1.35 * word_space
            and abs(gap - space_width) <= 0.25 * word_space
            and flush
        )
        pre_dot_space = i - 1 in spaces
        post_dot_space = i + 1 in spaces
        # A pre-dot space cannot represent an English sentence boundary. For a
        # post-dot space, require affirmative proof that MuPDF synthesized it:
        # surviving/explicit spaces after sentence periods must remain intact.
        post_space_starts_at_dot = False
        if post_dot_space:
            space_box = chars[i + 1].get("bbox", (0, 0, 0, 0))
            post_space_starts_at_dot = space_box[0] - x1 <= 0.1 * float(char.get("_size") or 0.0)
        font_sentence_gap = (sentence_dot_gaps or {}).get(font)
        proven_post_decimal = (
            font_sentence_gap is not None
            and word_space is not None
            and font_sentence_gap >= 1.5 * word_space
            and gap <= 0.70 * font_sentence_gap
        )
        if (pre_dot_space and tight_gap) or (
            post_dot_space
            and synthetic
            and tight_gap
            and post_space_starts_at_dot
            and proven_post_decimal
        ):
            remove.update(spaces)
        elif text not in unresolved:
            unresolved.append(text)

    repaired = "".join(c.get("c", "") for j, c in enumerate(chars) if j not in remove)
    return repaired, tuple(unresolved)


def _repair_line(line, inhibited_line, word_space, sentence_dot_gaps=None):
    """Compatibility wrapper returning only the repaired line text."""
    return _repair_line_with_candidates(line, inhibited_line, word_space, sentence_dot_gaps)[0]


def _space_widths(blocks):
    widths: dict[str, list[float]] = {}
    for block in blocks:
        for line in block.get("lines", []):
            for char in _line_chars(line):
                if char.get("c") == " ":
                    box = char.get("bbox", (0, 0, 0, 0))
                    if box[2] > box[0]:
                        widths.setdefault(char.get("_font", ""), []).append(box[2] - box[0])
    return {font: statistics.median(values) for font, values in widths.items()}


def _sentence_dot_gaps(blocks):
    """Measure same-font sentence-period gaps from this page's own text layer."""
    gaps: dict[str, list[float]] = {}
    for block in blocks:
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            chars = _line_chars(line)
            for index, char in enumerate(chars):
                box = char.get("bbox", (0, 0, 1, 0))
                if char.get("c") != "." or abs(box[2] - box[0]) > 0.01 or index == 0:
                    continue
                left_index = index - 1
                right_index = index + 1
                while right_index < len(chars) and chars[right_index].get("c") == " ":
                    right_index += 1
                if right_index >= len(chars):
                    continue
                left, right = chars[left_index], chars[right_index]
                if not left.get("c", "").isalpha() or not right.get("c", "").isupper():
                    continue
                between = chars[index + 1 : right_index]
                if not between or any(item.get("c") != " " for item in between):
                    continue
                font = char.get("_font")
                if not font or any(item.get("_font") != font for item in (left, *between, right)):
                    continue
                gap = right["bbox"][0] - left["bbox"][2]
                if gap > 0:
                    gaps.setdefault(font, []).append(gap)
    return {font: statistics.median(values) for font, values in gaps.items()}


def _has_spaced_decimal_candidate(line):
    """Check for a zero-width dot adjacent to a digit and a space."""
    chars = _line_chars(line)
    for index, char in enumerate(chars):
        box = char.get("bbox", (0, 0, 1, 0))
        if char.get("c") != "." or abs(box[2] - box[0]) > 0.01:
            continue
        left_index, right_index = index - 1, index + 1
        had_space = False
        while left_index >= 0 and chars[left_index].get("c") == " ":
            had_space = True
            left_index -= 1
        while right_index < len(chars) and chars[right_index].get("c") == " ":
            had_space = True
            right_index += 1
        if (
            had_space
            and left_index >= 0
            and right_index < len(chars)
            and chars[left_index].get("c", "").isdigit()
            and chars[right_index].get("c", "").isdigit()
        ):
            return True
    return False


def _native_projection(page, fitz, *, has_tables=None):
    """Return projected line entries and whether their content/order changed."""
    dict_blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT).get("blocks", [])
    textual_candidate = any(
        block.get("type", 0) == 0
        and any(
            _SPACED_DECIMAL_SHAPE.search(_dict_line_text(line)) for line in block.get("lines", [])
        )
        for block in dict_blocks
    )
    blocks = _raw_lines(page, fitz) if textual_candidate else dict_blocks
    needs_decimal_check = textual_candidate and any(
        block.get("type", 0) == 0
        and any(_has_spaced_decimal_candidate(line) for line in block.get("lines", []))
        for block in blocks
    )
    inhibited = []
    word_space = None
    sentence_dot_gaps = None
    if needs_decimal_check:
        inhibited = page.get_text(
            "rawdict", flags=fitz.TEXTFLAGS_TEXT | fitz.TEXT_INHIBIT_SPACES
        ).get("blocks", [])
        word_space = _space_widths(blocks)
        sentence_dot_gaps = _sentence_dot_gaps(blocks)
    entries = []
    repairs: dict[tuple[int, int], tuple[str, str]] = {}
    unresolved_candidates: list[str] = []
    decimal_changed = False
    subscript_changed = False
    text_block_index = 0
    for block in blocks:
        if block.get("type", 0) != 0:
            continue
        block_index = text_block_index
        text_block_index += 1
        other = inhibited[block_index] if block_index < len(inhibited) else {}
        for line_index, line in enumerate(block.get("lines", [])):
            other_lines = other.get("lines", [])
            other_line = other_lines[line_index] if line_index < len(other_lines) else {}
            sub_spans, line_has_sub = spans_with_inline_subscripts(
                line.get("spans", []),
                line_dir=line.get("dir"),
                raw=textual_candidate,
            )
            if line_has_sub:
                line = {**line, "spans": sub_spans}
                subscript_changed = True
            original_line = _line_text(line) if textual_candidate else _dict_line_text(line)
            if needs_decimal_check and _has_spaced_decimal_candidate(line):
                text, unresolved = _repair_line_with_candidates(
                    line, other_line, word_space, sentence_dot_gaps
                )
                for candidate in unresolved:
                    if candidate not in unresolved_candidates:
                        unresolved_candidates.append(candidate)
            else:
                text = original_line
            decimal_changed |= text != original_line
            if text != original_line:
                repairs[(block_index, line_index)] = (original_line, text)
            if text:
                spans = [
                    span
                    for span in line.get("spans", [])
                    if (
                        "".join(char.get("c", "") for char in span.get("chars", [])).strip()
                        if textual_candidate
                        else span.get("text", "").strip()
                    )
                ]
                main = max(
                    spans,
                    key=lambda span: (
                        len(span.get("chars", []))
                        if textual_candidate
                        else len(span.get("text", ""))
                    ),
                    default={},
                )
                entries.append(
                    (
                        text,
                        tuple(line.get("bbox", (0, 0, 0, 0))),
                        block_index,
                        float(main.get("size", 0.0)),
                        str(main.get("font", "")),
                        float((main.get("origin") or (0.0, line.get("bbox", (0, 0, 0, 0))[3]))[1]),
                        line_index,
                    )
                )
    reorder_status = {}
    ordered = _reorder_columns(entries, page, has_tables=has_tables, status=reorder_status)
    reordered = ordered is not entries
    return NativePageProjection(
        ordered,
        decimal_changed or subscript_changed or reordered,
        repairs,
        reordered,
        tuple(unresolved_candidates),
        bool(reorder_status.get("aborted", False)),
    )


def native_page_projection(page, *, has_tables=None):
    """Build the shared extraction projection for one PDF page."""
    import fitz

    return _native_projection(page, fitz, has_tables=has_tables)


def native_text_lines(page, *, projection=None):
    """Return text, bbox, block, font size, font, and baseline per line."""
    import fitz

    result = projection or native_page_projection(page)
    return result.lines


def native_decimal_candidates(page) -> tuple[str, ...]:
    """Return credible spaced-decimal lines that the repair rules abstained on."""
    import fitz

    blocks = _raw_lines(page, fitz)
    needs_check = any(
        block.get("type", 0) == 0
        and any(_has_spaced_decimal_candidate(line) for line in block.get("lines", []))
        for block in blocks
    )
    if not needs_check:
        return ()
    inhibited = page.get_text("rawdict", flags=fitz.TEXTFLAGS_TEXT | fitz.TEXT_INHIBIT_SPACES).get(
        "blocks", []
    )
    word_space = _space_widths(blocks)
    sentence_dot_gaps = _sentence_dot_gaps(blocks)
    candidates = []
    text_block_index = 0
    for block in blocks:
        if block.get("type", 0) != 0:
            continue
        block_index = text_block_index
        text_block_index += 1
        other = inhibited[block_index] if block_index < len(inhibited) else {}
        other_lines = other.get("lines", [])
        for line_index, line in enumerate(block.get("lines", [])):
            if not _has_spaced_decimal_candidate(line):
                continue
            inhibited_line = other_lines[line_index] if line_index < len(other_lines) else {}
            original = _line_text(line)
            _repaired, unresolved = _repair_line_with_candidates(
                line, inhibited_line, word_space, sentence_dot_gaps
            )
            candidates.extend(unresolved)
    return tuple(candidates)


def _reorder_columns(entries, page, *, has_tables=None, status=None):
    """Reorder only a proven two-column stream emitted right side first."""
    if len(entries) < 6:
        return entries
    try:
        from socr.tables.column_gutter import detect_column_gutter

        words = page.get_text("words")
        gutter = detect_column_gutter(words)
    except Exception:
        return entries
    if gutter is None:
        return entries
    barriers = [e for e in entries if e[1][0] < gutter < e[1][2]]
    candidates = [e for e in entries if e not in barriers and len(e[0].split()) >= 3]
    left = [e for e in candidates if e[1][2] <= gutter]
    right = [e for e in candidates if e[1][0] >= gutter]
    if len(left) < 3 or len(right) < 3:
        return entries
    if (
        statistics.median(len(e[0].split()) for e in left) < 3
        or statistics.median(len(e[0].split()) for e in right) < 3
    ):
        return entries
    overlap_top = max(min(e[1][1] for e in left), min(e[1][1] for e in right))
    overlap_bottom = min(max(e[1][3] for e in left), max(e[1][3] for e in right))
    if overlap_bottom <= overlap_top:
        return entries
    # Text baselines at the same printed row can differ by sub-point bbox
    # rounding. Extend the shared band by one measured line height so the last
    # aligned row remains inside it.
    overlap_bottom += statistics.median(e[1][3] - e[1][1] for e in candidates)
    left_run = [e for e in left if e[1][3] > overlap_top and e[1][1] < overlap_bottom]
    right_run = [e for e in right if e[1][3] > overlap_top and e[1][1] < overlap_bottom]
    if len(left_run) < 3 or len(right_run) < 3:
        return entries
    if any(e[1][3] > overlap_top and e[1][1] < overlap_bottom for e in barriers):
        return entries
    first_left = min(i for i, e in enumerate(entries) if e in left_run)
    first_right = min(i for i, e in enumerate(entries) if e in right_run)
    # An isolated right-aligned date above already-ordered columns is outside
    # the overlapping band and therefore cannot trigger this test.
    if first_right >= first_left:
        return entries
    band_y0, band_y1 = overlap_top, overlap_bottom
    participants = {
        e for e in entries if e not in barriers and e[1][3] > band_y0 and e[1][1] < band_y1
    }
    confined = [
        e for e in entries if e not in barriers and (e[1][2] <= gutter or e[1][0] >= gutter)
    ]
    measured_line_height = statistics.median(e[1][3] - e[1][1] for e in candidates)

    # Extend the proven overlap through adjacent lines in either column. This
    # captures a longer column tail and a heading immediately above either
    # column while leaving full-width lines outside the reordered band.
    while True:
        extension = None
        extension_side = None
        extension_gap = float("inf")
        for entry in confined:
            if entry in participants:
                continue
            y0, y1 = entry[1][1], entry[1][3]
            if y1 <= band_y0:
                gap = band_y0 - y1
                blocked = any(
                    barrier[1][1] < band_y0 and barrier[1][3] > y1 for barrier in barriers
                )
                side = "above"
            elif y0 >= band_y1:
                gap = y0 - band_y1
                blocked = any(
                    barrier[1][1] < y0 and barrier[1][3] > band_y1 for barrier in barriers
                )
                side = "below"
            else:
                continue
            if not blocked and gap <= measured_line_height and gap < extension_gap:
                extension, extension_side, extension_gap = entry, side, gap
        if extension is None:
            break
        participants.add(extension)
        if extension_side == "above":
            band_y0 = extension[1][1]
        else:
            band_y1 = extension[1][3]

    participants.update(e for e in confined if e[1][3] > band_y0 and e[1][1] < band_y1)
    participant_indexes = [i for i, entry in enumerate(entries) if entry in participants]
    if not participant_indexes:
        return entries
    first_participant, last_participant = min(participant_indexes), max(participant_indexes)
    if any(
        entry not in participants and first_participant < i < last_participant
        for i, entry in enumerate(entries)
    ):
        # Reordering around an unclassified line would strand part of a column
        # in stream order. Preserve the whole source order when the band cannot
        # be isolated cleanly.
        if status is not None:
            status["aborted"] = True
        return entries
    left_band = [e for e in participants if e[1][2] <= gutter]
    right_band = [e for e in participants if e[1][0] >= gutter]
    # Keep every line in its column, including short numeric labels that were
    # intentionally excluded from the prose-only proof above.
    ordered = sorted(left_band, key=lambda e: (e[5], e[1][0])) + sorted(
        right_band, key=lambda e: (e[5], e[1][0])
    )
    # Table detection is the expensive final guard; run it only after the page
    # has passed the cheap reversed-column geometry and stream-order checks.
    if has_tables is None:
        try:
            if getattr(page.find_tables(), "tables", []):
                return entries
        except Exception:
            return entries
    elif has_tables:
        return entries
    result = []
    emitted = False
    for entry in entries:
        if entry in participants:
            if not emitted:
                result.extend(ordered)
                emitted = True
            continue
        result.append(entry)
    return result if emitted else entries


def native_page_text(page, *, projection=None):
    """Native text projection shared by extraction and paragraph analysis."""
    import fitz

    projection = projection or _native_projection(page, fitz)
    original = page.get_text("text")
    if not projection.changed:
        return original
    projected = "\n".join(item[0] for item in projection.lines)
    if original.endswith("\n") and not projected.endswith("\n"):
        projected += "\n"
    return projected
