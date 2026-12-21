"""Aggregate recorded API spend across one or more socr output directories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DocSpend:
    """Recorded spend for one processed document."""

    name: str
    path: str
    pages: int
    paid_pages: int
    cost_usd: float
    unknown_cost_pages: int = 0


@dataclass
class SpendSummary:
    """Aggregated spend across a socr output tree."""

    root: str
    total_docs: int = 0
    total_pages: int = 0
    paid_docs: int = 0
    paid_pages: int = 0
    unknown_cost_pages: int = 0
    total_cost_usd: float = 0.0
    by_provider: dict[str, float] = field(default_factory=dict)
    docs: list[DocSpend] = field(default_factory=list)

    def to_dict(self, *, top: int = 10) -> dict:
        ranked = sorted(self.docs, key=lambda d: (-d.cost_usd, d.name))
        if top > 0:
            ranked = ranked[:top]
        return {
            "root": self.root,
            "total_docs": self.total_docs,
            "total_pages": self.total_pages,
            "paid_docs": self.paid_docs,
            "paid_pages": self.paid_pages,
            "unknown_cost_pages": self.unknown_cost_pages,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "by_provider": {
                k: round(v, 6) for k, v in sorted(self.by_provider.items(), key=lambda kv: -kv[1])
            },
            "top_docs": [
                {
                    "name": d.name,
                    "pages": d.pages,
                    "paid_pages": d.paid_pages,
                    "cost_usd": round(d.cost_usd, 6),
                    "unknown_cost_pages": d.unknown_cost_pages,
                }
                for d in ranked
            ],
        }


def _discover_doc_dirs(root: Path) -> list[Path]:
    """Find every unique document output directory under *root* (deduped by manifest)."""
    if (root / "manifest.json").is_file() or (root / "pages").is_dir():
        return [root]
    seen: set[Path] = set()
    doc_dirs: list[Path] = []
    for mf in sorted(root.rglob("manifest.json")):
        parent = mf.parent.resolve()
        if parent not in seen:
            seen.add(parent)
            doc_dirs.append(mf.parent)
    return doc_dirs


def summarize_spend(root: Path) -> SpendSummary:
    """Walk *root* and sum recorded per-page and per-document API spend."""
    root = Path(root)
    summary = SpendSummary(root=str(root))
    if not root.exists():
        return summary

    for doc_dir in _discover_doc_dirs(root):
        pages_dir = doc_dir / "pages"
        page_files = sorted(pages_dir.glob("*.json")) if pages_dir.is_dir() else []
        doc_cost = 0.0
        paid_pages = 0
        unknown_pages = 0
        page_count = 0

        for pf in page_files:
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            page_count += 1
            raw_cost = data.get("page_cost_usd")
            if raw_cost is None and "page_cost_usd" in data:
                unknown_pages += 1
                continue
            if raw_cost is None:
                raw_cost = data.get("cost_usd", 0.0)
            try:
                c = float(raw_cost or 0.0)
            except (TypeError, ValueError):
                c = 0.0
            if c > 0.0:
                doc_cost += c
                paid_pages += 1
                provider = str(data.get("provider") or data.get("engine") or "unknown").strip()
                summary.by_provider[provider] = summary.by_provider.get(provider, 0.0) + c

        # Fallback to metadata.json if no per-page sidecars were present yet.
        if page_count == 0:
            meta_f = doc_dir / "metadata.json"
            if meta_f.is_file():
                try:
                    meta = json.loads(meta_f.read_text(encoding="utf-8"))
                    page_count = int(meta.get("pages") or 0)
                    c = float(meta.get("cost_usd") or 0.0)
                    if c > 0.0:
                        doc_cost = c
                        provider = str(meta.get("model") or meta.get("backend") or "unknown")
                        summary.by_provider[provider] = summary.by_provider.get(provider, 0.0) + c
                except (OSError, ValueError, TypeError):
                    pass

        summary.total_docs += 1
        summary.total_pages += page_count
        summary.paid_pages += paid_pages
        summary.unknown_cost_pages += unknown_pages
        summary.total_cost_usd += doc_cost
        if doc_cost > 0.0:
            summary.paid_docs += 1
        summary.docs.append(
            DocSpend(
                name=doc_dir.name,
                path=str(doc_dir),
                pages=page_count,
                paid_pages=paid_pages,
                cost_usd=doc_cost,
                unknown_cost_pages=unknown_pages,
            )
        )

    return summary
