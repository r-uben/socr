"""Manifest ledger records: fingerprints, asset refs, entries, timings.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ocr_output_contract import split_native_pages

from socr.core.disposition import PageDisposition
from socr.core.document import DocumentHandle
from socr.core.state import DocumentState

# Bump these when the corresponding logic changes in a way that should
# invalidate cached pages. They are part of every page fingerprint.
# v2 (issue #38): normalizer — HTML tables converted to markdown instead of
# tag-stripped into fused digit-streams, math-preserving NFKC; assembly —
# attempts fallback, explicit failure markers, flagged native fallback.
# Pages cached under v1 carry the fabricated-number corruption and MUST be
# invalidated.
# v3 (issue #92): native-layer cleaning at the born-digital extraction boundary —
# zero-width spaces / soft hyphens stripped, exotic spaces normalized. This changes
# the saved native bytes for any born-digital page that carried publisher invisibles
# (native text bypasses OutputNormalizer), so pages cached under v2 must reprocess.
#
# MANIFEST_SCHEMA_VERSION is a document-shape version (distinct from the
# fingerprint versions above, which trigger re-OCR), currently kept but not
# branched on anywhere in this file -- every optional field on ``Manifest`` /
# ``ManifestEntry`` (``timings_s``, ``agentic_ladder``, and now ``assets``,
# GH-170) is instead detected by presence, the same pattern already used here
# for every prior addition. ``ManifestEntry.assets`` -- content hash + logical
# path for every visual asset (figure/chart/equation crop PNG) a page's saved
# text references -- follows that pattern: a manifest written before GH-170
# simply omits the key, and ``stale_assets`` treats that as "nothing recorded
# to verify", NOT "verified intact" — it does not fail closed on pre-existing
# caches (see GH-170 decision log), but it also cannot catch a broken image
# link in one. Only manifests written from now on get the new guarantee. Not
# bumping the version number here is deliberate: nothing reads it, so bumping
# it would be purely cosmetic while creating a spurious top-level diff for
# every unrelated golden/byte-identity fixture in the tree.
MANIFEST_SCHEMA_VERSION = "1"


NORMALIZER_VERSION = "3"


ASSEMBLY_VERSION = "3"


# VI-B1: exclusive per-page stage keys. Nested children (extract under route
# for OCR; ladder / adjudication under tables) are subtracted from the parent.
# ``timings_s.total`` is the independent page wall, not this sum.
PAGE_TIMING_EXCLUSIVE_KEYS: tuple[str, ...] = (
    "route",
    "extract",
    "tables",
    "ladder",
    "adjudication",
    "figures",
    "equations",
    "flush",
)


def coerce_page_timings(raw) -> dict[str, float]:
    """Keep only finite non-negative numeric exclusive keys (and ``total``)."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key in (*PAGE_TIMING_EXCLUSIVE_KEYS, "total"):
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            out[key] = float(value)
    return out


def exclusive_timings_sum(timings: dict[str, float] | None) -> float:
    """Sum of exclusive stage keys. Does not read ``total`` (independent wall)."""
    if not timings:
        return 0.0
    return sum(float(timings.get(key, 0.0) or 0.0) for key in PAGE_TIMING_EXCLUSIVE_KEYS)


def rollup_page_timings(state: DocumentState) -> dict[str, float]:
    """Sum per-page ``timings_s`` into one document dict."""
    acc = {key: 0.0 for key in PAGE_TIMING_EXCLUSIVE_KEYS}
    acc["total"] = 0.0
    for ps in state.pages.values():
        timings = coerce_page_timings(getattr(ps, "timings_s", None) or {})
        if not timings:
            continue
        for key in PAGE_TIMING_EXCLUSIVE_KEYS:
            acc[key] += float(timings.get(key, 0.0) or 0.0)
        acc["total"] += float(timings.get("total", 0.0) or 0.0)
    return acc


#: Every span socr itself authors INSIDE a page body: the fail-closed page
#: markers and the ``[socr: …]`` notes a sanitizer leaves where it removed
#: something. These are socr's own prose about what it did, not document
#: content, which is what makes them the one exception to "no post-verdict step
#: adds content": a subtractive step that replaces an invented image reference
#: with a note has removed content and added a receipt for the removal.
#:
#: There is ONE recognizer. A second copy would drift, and a drifted copy is how
#: a real addition gets waved through as "just a marker" -- which is why #1145
#: moved it, with every other mark shape, to ``core/marks.py`` and re-exports it
#: here so no caller's import changed.


def compute_image_hash(handle: DocumentHandle, page_num: int, dpi: int) -> str:
    """SHA-256 of the rendered page bytes at a given DPI.

    Hashing the *rendered* image (not the PDF bytes) means a PyMuPDF upgrade that
    changes rasterization invalidates the cache entry, as it should.
    """
    img = handle.render_page(page_num, dpi=dpi)
    return hashlib.sha256(img.tobytes()).hexdigest()


@dataclass
class PageFingerprint:
    """Everything that determines what a page's OCR output should be."""

    pdf_file_hash: str
    page_num: int
    render_dpi: int
    engine: str
    model_version: str = ""
    image_hash: str = ""  # empty for native-text pages (no rasterization involved)
    prompt_hash: str = ""
    normalizer_version: str = NORMALIZER_VERSION
    assembly_version: str = ASSEMBLY_VERSION

    def key(self) -> str:
        """Stable hash of the fingerprint — the invalidation identity of a page."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class AssetRef:
    """One visual asset (figure/chart/equation crop) a page's saved text references.

    ``logical_path`` is doc-dir-relative POSIX, matching the destination actually
    embedded in the page's markdown image link (e.g. ``"figures/figure_1_page3.png"``)
    — not a canonical filename guess, so it stays correct if the embedding scheme
    changes. ``content_hash`` is the sha256 of the asset's bytes at manifest-build
    time, so replay can tell a missing asset from a since-modified one instead of
    silently emitting a document whose figure link resolves to nothing or to the
    wrong picture (GH-170).
    """

    logical_path: str
    content_hash: str

    def to_dict(self) -> dict:
        return {"logical_path": self.logical_path, "content_hash": self.content_hash}

    @classmethod
    def from_dict(cls, d: dict) -> AssetRef:
        return cls(logical_path=d["logical_path"], content_hash=d["content_hash"])


@dataclass
class ManifestEntry:
    """One page's record: fingerprint + pointer to its frozen output blob."""

    page_num: int
    blob_ref: str  # content hash of the winning PageOutput in the BlobStore
    fingerprint: PageFingerprint
    journal: list[dict] = field(default_factory=list)  # provenance: attempts tried
    disposition: PageDisposition | None = None
    # GH-170: visual assets this page's saved text references. Empty on a
    # manifest predating GH-170 (or a page with no images) -- see
    # ``stale_assets`` for how that distinction is preserved on replay.
    assets: list[AssetRef] = field(default_factory=list)
    #: #1374: the page's shipped body is the LINE-ORDER floor body (its notice line). Omitted
    #: when False, so every manifest written before this field is byte-identical.
    floor_line_order_body: bool = False
    #: #1381: the page's earlier OCR layer was confirmed by an exact, independent fresh reading.
    #: Omitted when False, so every manifest written before this field is byte-identical.
    prior_ocr_layer_agreement: bool = False

    def to_dict(self) -> dict:
        d = {
            "page_num": self.page_num,
            "blob_ref": self.blob_ref,
            "fingerprint": asdict(self.fingerprint),
            "journal": self.journal,
        }
        if self.disposition is not None:
            d["disposition"] = self.disposition.to_dict()
        if self.assets:
            # Omitted when empty (matches the ``timings_s``/``agentic_ladder``
            # convention on ``Manifest`` itself): a page with no images produces
            # the exact same JSON as before GH-170, so every golden/byte-identity
            # fixture that never had figures is untouched by this field existing.
            d["assets"] = [a.to_dict() for a in self.assets]
        if self.floor_line_order_body:
            d["floor_line_order_body"] = True
        if self.prior_ocr_layer_agreement:
            d["prior_ocr_layer_agreement"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ManifestEntry:
        disp_dict = d.get("disposition")
        disposition = PageDisposition.from_dict(disp_dict) if disp_dict is not None else None
        return cls(
            page_num=d["page_num"],
            blob_ref=d["blob_ref"],
            assets=[AssetRef.from_dict(a) for a in d.get("assets", [])],
            fingerprint=PageFingerprint(**d["fingerprint"]),
            journal=d.get("journal", []),
            disposition=disposition,
            floor_line_order_body=d.get("floor_line_order_body") is True,
            prior_ocr_layer_agreement=d.get("prior_ocr_layer_agreement") is True,
        )


@dataclass
class Manifest:
    """Document-level reproducibility record."""

    pdf_filename: str
    pdf_file_hash: str
    page_count: int
    render_dpi: int
    entries: dict[int, ManifestEntry] = field(default_factory=dict)
    schema_version: str = MANIFEST_SCHEMA_VERSION
    # Agentic routing ladder snapshot (B3): ordered list of providers tried,
    # with their cost/tier info. None when run was NOT in agentic mode.
    agentic_ladder: list[dict] | None = None
    # Judge model used for agentic routing (B3) — "" when heuristic judge was used.
    agentic_judge_model: str = ""
    # VI-B1: document rollup of per-page exclusive stage timings. None when no
    # page recorded ``timings_s`` (pre-B1 sidecar / non-agentic run).
    timings_s: dict[str, float] | None = None
    # #1080: preflight checks the operator ran without (--allow-missing). Omitted
    # when empty, like the fields above, so a run that missed nothing is
    # byte-identical to one written before this field existed.
    ran_without: list[str] = field(default_factory=list)
    #: Gemini OCR rollup for the run (accepted vs call attempts and failure buckets).
    gemini_run_stats: dict | None = None
    #: Present once when paid Gemini OCR was disabled mid-run (quota/spending cap).
    paid_disabled: dict | None = None

    def to_dict(self) -> dict:
        d = {
            "schema_version": self.schema_version,
            "pdf_filename": self.pdf_filename,
            "pdf_file_hash": self.pdf_file_hash,
            "page_count": self.page_count,
            "render_dpi": self.render_dpi,
            "entries": {str(k): v.to_dict() for k, v in sorted(self.entries.items())},
        }
        if self.agentic_ladder is not None:
            d["agentic_ladder"] = self.agentic_ladder
        if self.agentic_judge_model:
            d["agentic_judge_model"] = self.agentic_judge_model
        if self.timings_s:
            d["timings_s"] = self.timings_s
        if self.ran_without:
            d["ran_without"] = list(self.ran_without)
        if self.gemini_run_stats:
            d["gemini_run_stats"] = dict(self.gemini_run_stats)
        if self.paid_disabled:
            d["paid_disabled"] = dict(self.paid_disabled)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Manifest:
        raw_timings = d.get("timings_s")
        timings_s = coerce_page_timings(raw_timings) or None if raw_timings is not None else None
        return cls(
            pdf_filename=d["pdf_filename"],
            pdf_file_hash=d["pdf_file_hash"],
            page_count=d["page_count"],
            render_dpi=d["render_dpi"],
            schema_version=d.get("schema_version", MANIFEST_SCHEMA_VERSION),
            entries={int(k): ManifestEntry.from_dict(v) for k, v in d.get("entries", {}).items()},
            agentic_ladder=d.get("agentic_ladder"),
            agentic_judge_model=d.get("agentic_judge_model", ""),
            timings_s=timings_s,
            ran_without=list(d.get("ran_without") or []),
            gemini_run_stats=d.get("gemini_run_stats"),
            paid_disabled=d.get("paid_disabled"),
        )

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> Manifest:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class _WholeDoc:
    """The whole-document attempt chosen to recover per-page text from."""

    texts: dict[int, str]
    engine: str
    audit_passed: bool


def _whole_doc_page_texts(state: DocumentState) -> _WholeDoc | None:
    """Per-page texts recovered from a whole-document CLI attempt.

    CLI engines that process a whole PDF in one shot return a single
    ``PageOutput(page_num=0)`` stored in ``state.whole_doc_attempts``; the
    per-page ``best_output`` slots are never populated. Without this, the
    manifest would freeze empty pages and ``replay`` would reconstruct an empty
    document even though the saved ``.md`` has the full text (the historical
    replay/manifest bug).

    We recover per-page text by splitting the winning whole-doc markdown on the
    canonical ``## Page N`` headers via the shared contract splitter. socr now
    emits ``## Page N`` bodies (via the contract's ``assemble_pages``), so a
    well-formed whole-doc blob round-trips. A blob with no markers (a legacy or
    non-converged engine) splits to a single page; the caller reconciles the
    split count against ``handle.page_count`` rather than trusting it blindly.

    Returns ``None`` when there is no usable whole-doc attempt (so the per-page
    path is used unchanged). The chosen attempt's REAL ``engine`` and
    ``audit_passed`` are carried through so the synthetic per-page output is NOT
    fabricated as a passing page when the only attempt FAILED audit.
    """
    if not state.whole_doc_attempts:
        return None
    passing = [w for w in state.whole_doc_attempts if w.audit_passed]
    chosen = passing[-1] if passing else state.whole_doc_attempts[-1]
    text = chosen.text or ""
    if not text.strip():
        return None
    pages = split_native_pages(text)
    return _WholeDoc(
        texts={i: t for i, t in enumerate(pages, start=1)},
        engine=chosen.engine or "cli",
        audit_passed=bool(chosen.audit_passed),
    )
