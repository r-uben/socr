"""Output guards for the Gemma cloud OCR rung."""

from __future__ import annotations

import re

from socr.core.result import FailureMode, PageOutput, PageStatus

# Approximate chars per token for post-hoc truncation when the CLI has no cap flag.
_CHARS_PER_TOKEN = 4

_IMAGE_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)", re.IGNORECASE)
_EQUATION_RE = re.compile(
    r"\$\$[\s\S]+?\$\$|\$[^$\n]+\$|\\\(|\\\[|```(?:math|latex)",
    re.IGNORECASE,
)
_TRUNCATION_MARKER = "[truncated: gemma output token cap]"


def max_output_chars(max_tokens: int) -> int:
    return max(256, int(max_tokens) * _CHARS_PER_TOKEN)


def truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    """Return ``(text, was_truncated)``."""
    limit = max_output_chars(max_tokens)
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + f"\n\n{_TRUNCATION_MARKER}\n", True


def has_repeated_text_loop(text: str, *, min_repeats: int = 3) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < min_repeats:
        return False
    run = 1
    prev = lines[0]
    for ln in lines[1:]:
        if ln == prev:
            run += 1
            if run >= min_repeats:
                return True
        else:
            prev = ln
            run = 1
    return False


def has_image_url_loop(text: str, *, min_repeats: int = 3) -> bool:
    urls = _IMAGE_URL_RE.findall(text)
    if len(urls) < min_repeats:
        return False
    from collections import Counter

    return any(c >= min_repeats for c in Counter(urls).values())


def flag_equations_unverified(text: str) -> tuple[str, list[str]]:
    if not _EQUATION_RE.search(text):
        return text, []
    note = "gemma equations unverified — verify against source image before citing"
    if note in text:
        return text, [note]
    return f"{text.rstrip()}\n\n> [{note}]\n", [note]


def merge_crop_texts(parts: list[str], *, labels: list[str] | None = None) -> str:
    """Join crop OCR fragments, deduping lines duplicated at vertical overlap seams.

    Non-overlapping horizontal two-column joins (``"L"`` -> ``"R"``) are
    concatenated directly without seam deduplication so an identical line at the
    bottom of the left column and top of the right column is never dropped.
    """
    if not parts:
        return ""
    merged = parts[0]
    for idx, nxt in enumerate(parts[1:], start=1):
        prev_label = labels[idx - 1] if labels and idx - 1 < len(labels) else ""
        curr_label = labels[idx] if labels and idx < len(labels) else ""
        if prev_label == "L" and curr_label == "R":
            merged = merged.rstrip() + "\n\n" + nxt.lstrip()
        else:
            merged = _merge_crop_pair_dedupe_seam(merged, nxt)
    return merged


def _merge_crop_pair_dedupe_seam(top: str, bottom: str) -> str:
    top_lines = top.splitlines()
    bot_lines = bottom.splitlines()
    if not top_lines:
        return bottom
    if not bot_lines:
        return top
    max_overlap = min(len(top_lines), len(bot_lines), 24)
    for k in range(max_overlap, 0, -1):
        if top_lines[-k:] == bot_lines[:k]:
            return "\n".join(top_lines + bot_lines[k:])
    return top.rstrip() + "\n\n" + bottom.lstrip()


def apply_gemma_output_guards(
    text: str,
    *,
    page_num: int,
    max_output_tokens: int,
    full_page_unverified: bool = False,
) -> PageOutput:
    """Validate Gemma OCR text; return SUCCESS or ERROR ``PageOutput``."""
    cleaned, truncated = truncate_to_token_budget(text, max_output_tokens)
    if truncated:
        return PageOutput(
            page_num=page_num,
            text="",
            status=PageStatus.ERROR,
            engine="gemma",
            failure_mode=FailureMode.TRUNCATED,
            error="gemma output rejected: exceeded output token cap",
            audit_passed=False,
        )
    if has_image_url_loop(cleaned):
        return PageOutput(
            page_num=page_num,
            text="",
            status=PageStatus.ERROR,
            engine="gemma",
            failure_mode=FailureMode.GARBAGE,
            error="gemma output rejected: repeated image URL loop",
            audit_passed=False,
        )
    if has_repeated_text_loop(cleaned):
        return PageOutput(
            page_num=page_num,
            text="",
            status=PageStatus.ERROR,
            engine="gemma",
            failure_mode=FailureMode.GARBAGE,
            error="gemma output rejected: repeated text loop",
            audit_passed=False,
        )
    flagged_text, notes = flag_equations_unverified(cleaned)
    audit_notes = list(notes)
    audit_passed = not full_page_unverified
    if full_page_unverified:
        note = "gemma full-page read unverified — layout-safe crop not found"
        audit_notes.append(note)
        if note not in flagged_text:
            flagged_text = f"{flagged_text.rstrip()}\n\n> [{note}]\n"
    return PageOutput(
        page_num=page_num,
        text=flagged_text,
        status=PageStatus.SUCCESS,
        engine="gemma",
        audit_passed=audit_passed,
        audit_notes=audit_notes,
    )
