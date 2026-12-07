"""Asset target normalization and figure-link preservation for offline recovery."""

from __future__ import annotations

import re
from pathlib import Path

_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

_FAILED_TABLE_IMG_RE = re.compile(r"figures/failed_table_p\d+\.png$", re.IGNORECASE)

_ASSET_SUBDIRS = ("figures", "equations")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _normalize_figure_target(raw_path: str, doc_dir: Path | None = None) -> str:
    """Normalize a figure/asset target to a doc-relative POSIX path.

    ``sidecar["figure_refs"][i]["image_path"]`` records the absolute filesystem path
    from the host that ran Stage 1 (e.g. ``/scratch/.../<doc>/figures/figure_1_p1.png``).
    Writing that raw path into markdown leaks cluster paths and breaks deduplication
    against relative ``figures/<name>`` links already in ``old_text``.

    Fail closed against fabricating dead or cross-document links:
      * Non-``file:`` URI schemes (``https:``, ``data:``, etc.) and protocol-relative
        URLs (``//...``) are returned verbatim; ``file:///...`` is unwrapped first.
      * Relative paths are returned verbatim without collapsing ``//`` or ``./``.
      * When *doc_dir* is given, cross-host paths under ``figures/`` or ``equations/``
        are rewritten only when the parent directory matches ``doc_dir.name`` AND the
        target file actually exists under *doc_dir*.
    """
    raw = raw_path.strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        return raw
    if raw.lower().startswith("file://"):
        from urllib.parse import unquote, urlparse

        parsed = urlparse(raw)
        if parsed.netloc not in ("", "localhost") or not parsed.path:
            return raw
        candidate_raw = unquote(parsed.path)
    elif _URI_SCHEME_RE.match(raw):
        return raw
    else:
        candidate_raw = raw

    p = Path(candidate_raw)
    if not p.is_absolute():
        return raw

    if doc_dir is not None:
        for candidate, base in ((p, doc_dir), (p.resolve(), doc_dir.resolve())):
            try:
                return candidate.relative_to(base).as_posix()
            except ValueError:
                continue

    parts = p.parts
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] in _ASSET_SUBDIRS:
            rel = Path(*parts[idx:]).as_posix()
            if doc_dir is not None:
                parent_name = parts[idx - 1] if idx > 0 else ""
                if parent_name != doc_dir.name or not (doc_dir / rel).is_file():
                    return raw
            return rel

    if doc_dir is not None and (doc_dir / "figures" / p.name).is_file():
        return f"figures/{p.name}"
    return raw


def _normalize_body_image_links(body: str, doc_dir: Path | None = None) -> str:
    """Rewrite absolute filesystem image targets in *body* to doc-relative paths."""

    def _rewrite(match: re.Match[str]) -> str:
        raw_target = match.group(2).strip()
        target = _normalize_figure_target(raw_target, doc_dir=doc_dir)
        if not target or target == raw_target:
            return match.group(0)
        return f"![{match.group(1)}]({target})"

    return _IMAGE_REF_RE.sub(_rewrite, body)


def _preserve_figure_links(
    new_body: str,
    old_text: str,
    sidecar: dict,
    *,
    keep_failed_table_image: bool,
    doc_dir: Path | None = None,
) -> str:
    """Preserve existing non-table figure image links so recovering tables never drops charts."""
    from socr.figures.chart_regions import unresolved_placement_prefix

    page_num = sidecar.get("page_num", "")
    new_body = _normalize_body_image_links(new_body, doc_dir=doc_dir)
    existing_targets = {
        _normalize_figure_target(m.group(2), doc_dir=doc_dir)
        for m in _IMAGE_REF_RE.finditer(new_body)
    }
    to_append: list[str] = []

    try:
        pn_int: int | None = int(page_num)
    except (TypeError, ValueError):
        pn_int = None
    if pn_int is not None:
        placement_pfx = unresolved_placement_prefix(pn_int)
        for line in old_text.splitlines():
            s = line.strip()
            if s.startswith(placement_pfx) and placement_pfx not in new_body:
                to_append.append(s)
                break

    for match in _IMAGE_REF_RE.finditer(old_text):
        full_md = match.group(0)
        raw_target = match.group(2).strip()
        target = _normalize_figure_target(raw_target, doc_dir=doc_dir)
        if not target or target in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(target):
            if not keep_failed_table_image:
                continue
            full_md = f"![Page {page_num} image]({target})"
        elif target != raw_target:
            full_md = f"![{match.group(1)}]({target})"
        existing_targets.add(target)
        to_append.append(full_md)

    for ref in sidecar.get("figure_refs") or []:
        if not isinstance(ref, dict):
            continue
        raw_rel = str(ref.get("path") or ref.get("rel_path") or ref.get("image_path") or "").strip()
        rel = _normalize_figure_target(raw_rel, doc_dir=doc_dir)
        if not rel or rel in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(rel):
            if not keep_failed_table_image:
                continue
            caption = f"Page {page_num} image"
        else:
            raw_caption = str(
                ref.get("caption") or ref.get("description") or f"Figure on page {page_num}"
            ).strip()
            caption = " ".join(raw_caption.split()).replace("[", "\\[").replace("]", "\\]")
        existing_targets.add(rel)
        to_append.append(f"![{caption}]({rel})")

    if not to_append:
        return new_body
    return new_body.rstrip() + "\n\n" + "\n\n".join(to_append)
