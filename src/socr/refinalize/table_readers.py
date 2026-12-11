"""Validate reader identities and verify table consensus across independent readings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from socr.core.html_tables import convert_html_tables
from socr.core.marks import SOCR_MARKER_RE
from socr.core.table_counts import carries_withheld_marker
from socr.core.tables_trust import NON_RESOLVABLE_DISTRUST_KINDS
from socr.refinalize import read_json as _read_json
from socr.refinalize.assets import _IMAGE_REF_RE
from socr.refinalize.table_preservation import (
    _clean_reading_for_ship,
    _corroborates_non_table_content,
    _splice_tables_into_existing,
    _strip_table_marks_from_existing,
)
from socr.tables.crop_ocr import (
    extract_markdown_table_blocks,
    has_unclosed_markup,
    normalize_html_table_for_comparison,
)
from socr.tables.second_reader import Agreement, compare_readings

#: Subdirectory names searched under ``--readings-dir`` for independent readers.
READER_SUBDIRS: dict[str, str] = {
    "ocria": "out_ocria",
    "lighton": "out_lighton",
    "paddleocr": "out_paddleocr",
    "qwen3vl": "out_qwen3vl",
    "gemini": "out_gemini",
}

#: Expected canonical base-model family for each reader directory under ``--readings-dir``.
#: Readings whose ``model`` resolves to an unknown or mismatched family fail closed so
#: custom serving aliases cannot bypass family-independence checks.
_READER_FAMILIES: dict[str, str] = {
    "ocria": "qwen",
    "lighton": "lighton",
    "paddleocr": "ernie",
    "qwen3vl": "qwen",
    "gemini": "gemini",
}

#: Allowlist of pure vision-OCR engine names eligible to act as one side of an
#: ``existing+*`` two-reader pair. Generic host ``vllm`` is accepted ONLY when
#: ``provider_model`` or ``provider_id`` identifies a concrete vision model.
_PURE_VISION_ENGINES: frozenset[str] = frozenset(
    {
        "qwen",
        "gemini",
        "mistral",
        "gemma",
        "glm",
        "deepseek",
        "deepseek-vllm",
        "ocria",
        "lighton",
        "paddleocr",
    }
)

#: Canonical base-model family map used to enforce genuine reader independence.
#: Base architectures verified from HuggingFace ``config.json``:
#:   * ``llamaindex/OCRia-1`` uses ``Qwen3_5ForConditionalGeneration`` (Qwen 3.5 VLM),
#:     so ``ocria`` and ``qwen`` share base family ``"qwen"`` and are NOT independent.
#:   * ``lightonai/LightOnOCR-2-1B`` uses ``LightOnOCRForConditionalGeneration``
#:     (``model_type="mistral3"`` Pixtral-style vision encoder, trained by LightOn).
#:   * ``PaddlePaddle/PaddleOCR-VL-1.8`` uses ``PaddleOCRVLForConditionalGeneration``
#:     (NaViT dynamic vision encoder + ``ERNIE-4.5-0.3B`` decoder), so ``paddleocr``
#:     and ``ernie`` share base family ``"ernie"`` and are independent of ``qwen``,
#:     ``lighton``, and ``gemini``.
_MODEL_FAMILY_MAP: tuple[tuple[str, str], ...] = (
    ("ocria", "qwen"),
    ("qwen", "qwen"),
    ("lighton", "lighton"),
    ("paddleocr", "ernie"),
    ("paddle-ocr", "ernie"),
    ("pp-ocr", "ernie"),
    ("ppocr", "ernie"),
    ("pp-structure", "ernie"),
    ("ernie", "ernie"),
    ("gemini", "gemini"),
    ("deepseek", "deepseek"),
    ("mistral", "mistral"),
    ("gemma", "gemma"),
    ("glm", "glm"),
    ("claude", "claude"),
    ("gpt", "openai"),
    ("openai", "openai"),
)


@dataclass(frozen=True)
class VerifiedTableMatch:
    """Result of live bidirectional verification between two independent vision readings."""

    tier: str
    winner_source: str
    winner_pair: str
    reader_a_model: str
    reader_b_model: str
    body_markdown: str
    keep_existing_body: bool = False
    dissenting_readers: tuple[dict[str, Any], ...] = ()


def _model_family(identity: str) -> str:
    """Return canonical base-model family for *identity*, or ``""`` when unrecognized."""
    low = identity.strip().lower()
    if not low:
        return ""
    for tok, family in _MODEL_FAMILY_MAP:
        if tok in low:
            return family
    return ""


def _models_independent(model_a: str, model_b: str) -> bool:
    """True only when *model_a* and *model_b* both resolve to recognized, distinct families."""
    fam_a = _model_family(model_a)
    fam_b = _model_family(model_b)
    if not fam_a or not fam_b:
        return False
    return fam_a != fam_b


def _existing_vision_identity(sidecar: dict) -> str:
    """Return a concrete vision-model identity for an existing shipped page, or ``""`` when
    the page was not produced by an allowlisted vision engine with a recognized family (fail
    closed on ``native``, ``native+math``, ``marker``, ``nougat``, bare ``vllm`` without
    ``provider_model``, and unrecognized serving aliases)."""
    win = sidecar.get("winning_output") or {}
    engine = str(win.get("engine") or sidecar.get("engine") or "").strip().lower()
    provider_model = str(win.get("provider_model") or "").strip()
    provider_id = str(win.get("provider_id") or "").strip()
    if engine in _PURE_VISION_ENGINES:
        ident = provider_model or provider_id or engine
        return ident if _model_family(ident) else ""
    if engine == "vllm":
        ident = provider_model or provider_id
        low = ident.lower()
        if (
            ident
            and not any(bad in low for bad in ("native", "marker", "nougat", "pymupdf"))
            and _model_family(ident)
        ):
            return ident
    return ""


def _parse_reading_status(
    rec: dict | None,
    *,
    expected_checksum: str,
    expected_doc: str,
    expected_page: int,
    min_tables: int,
    expected_family: str = "",
) -> tuple[str, str, str, str, int]:
    """Validate one reading JSON record and classify table-count shortfalls separately.

    Returns ``(status, raw_text, norm_tables, model, table_count)`` where ``status`` is:
      * ``"ok"`` — passed every identity, family, ``finish_reason``, markup, and
        ``min_tables`` check; eligible for consensus pairing.
      * ``"missing_tables"`` — passed every integrity check (valid identity, family,
        clean ``finish_reason``, non-empty text, closed markup) but emitted fewer than
        ``max(1, min_tables)`` tables; ineligible to pair, counted as an ``UNKNOWN``
        dissenting reader because dropping a table is itself a disagreement.
      * ``"invalid"`` — failed an identity, family, ``finish_reason``, emptiness, or
        closed-markup check; ignored completely.
    """
    if not isinstance(rec, dict):
        return "invalid", "", "", "", 0
    rec_chk = str(rec.get("input_checksum") or "").strip()
    if not expected_checksum or rec_chk != expected_checksum:
        return "invalid", "", "", "", 0
    rec_doc = str(rec.get("doc") or "").strip()
    if rec_doc != expected_doc:
        return "invalid", "", "", "", 0
    raw_page = rec.get("page") if rec.get("page") is not None else rec.get("page_num")
    if isinstance(raw_page, bool) or raw_page is None:
        return "invalid", "", "", "", 0
    try:
        if int(raw_page) != expected_page:
            return "invalid", "", "", "", 0
    except (TypeError, ValueError):
        return "invalid", "", "", "", 0
    model = str(rec.get("model") or "").strip()
    fam = _model_family(model)
    if not model or not fam:
        return "invalid", "", "", "", 0
    if expected_family and fam != expected_family:
        return "invalid", "", "", "", 0
    raw_fr = rec.get("finish_reason")
    if raw_fr is not None:
        fr_str = str(raw_fr).strip().lower()
        if fr_str and fr_str != "stop":
            return "invalid", "", "", "", 0
    raw = rec.get("text")
    if not isinstance(raw, str) or not raw.strip():
        return "invalid", "", "", "", 0
    if has_unclosed_markup(raw):
        return "invalid", "", "", "", 0
    norm = normalize_html_table_for_comparison(raw)
    tables = extract_markdown_table_blocks(norm) if norm.strip() else []
    if len(tables) < max(1, min_tables):
        return "missing_tables", raw, norm, model, len(tables)
    return "ok", raw, norm, model, len(tables)


def _has_competing_independent_pair(dissent_norms: list[tuple[str, str]]) -> bool:
    """True when dissenting readers themselves contain two distinct, independent vision
    readers that bidirectionally agree on a different table reading (a 2-vs-2 split)."""
    for idx, (norm_i, model_i) in enumerate(dissent_norms):
        for norm_j, model_j in dissent_norms[idx + 1 :]:
            if _models_independent(model_i, model_j) and _bi_agree(norm_i, norm_j):
                return True
    return False


#: Separator-ambiguous numeric token (e.g. ``9,399`` or ``9.399``) where swapping
#: ``,`` <-> ``.`` changes magnitude by 1000x. Excludes multi-separator values such
#: as ``1,234.56`` or ``1,234,567`` and post-letter stops such as ``foo.123``.
_SEP_AMBIGUOUS_RE = re.compile(r"(?<![\d.,A-Za-z])(\d+)([,.])(\d{3})(?![\d.,])")
#: Plain decimal-dot token (e.g. ``9.40``, ``8.125``, ``.40``), excluding mixed
#: thousands+decimal values such as ``1,234.56`` and post-letter stops.
_DOT_DECIMAL_RE = re.compile(r"(?<![\d.,A-Za-z])(\d+\.\d+|\.\d+)(?![\d.,])")
_MD_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _parse_md_table_grid(block: str) -> tuple[list[list[str]], int]:
    """Parse one Markdown pipe-table block into ``(rows, body_start_idx)``."""
    rows: list[list[str]] = []
    body_start = 0
    for line in block.splitlines():
        s = line.strip()
        if not s.startswith("|") or s.count("|") < 2:
            continue
        inner = s[1:-1] if s.endswith("|") else s[1:]
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", inner)]
        if cells and all(_MD_SEP_CELL_RE.match(c) for c in cells if c) and any(cells):
            body_start = len(rows)
            continue
        rows.append(cells)
    return rows, body_start


def _is_similar_decimal_scale(p_str: str, as_decimal: float, as_thousands: float) -> bool:
    """True when *p_str* is closer on a log (ratio) scale to *as_decimal* than to *as_thousands*.

    Uses the geometric mean ``sqrt(as_decimal * as_thousands)`` (returning ``True`` when
    ``p == 0.0`` or ``as_decimal <= 0.0``).
    """
    p = float(p_str)
    if p == 0.0 or as_decimal <= 0.0:
        return True
    # Geometric mean between as_decimal and as_thousands (1000x as_decimal): p^2 < as_decimal * as_thousands.
    return p * p < as_decimal * as_thousands


def _strip_existing_scaffolding(text: str) -> str:
    """Strip socr warning banners, inline marks, and image links from *text*."""
    lines = [ln for ln in (text or "").splitlines() if not ln.lstrip().startswith("> [")]
    return _IMAGE_REF_RE.sub(" ", SOCR_MARKER_RE.sub(" ", "\n".join(lines)))


def _table_grids(text: str) -> list[list[list[str]]]:
    """Extract parsed cell grids from Markdown or HTML tables in *text*."""
    if not text.strip():
        return []
    md_text = convert_html_tables(text)
    grids: list[list[list[str]]] = []
    for block in extract_markdown_table_blocks(md_text):
        rows, _body_start = _parse_md_table_grid(block)
        if rows:
            grids.append(rows)
    return grids


def _tables_align(ship_grids: list[list[list[str]]], old_grids: list[list[list[str]]]) -> bool:
    """True when both sides have >= 1 table with identical table, row, and column counts."""
    if not ship_grids or len(ship_grids) != len(old_grids):
        return False
    for ship_rows, old_rows in zip(ship_grids, old_grids, strict=True):
        if len(ship_rows) != len(old_rows):
            return False
        if any(len(s_row) != len(o_row) for s_row, o_row in zip(ship_rows, old_rows, strict=True)):
            return False
    return True


def _sep_swap_conflict(ship_text: str, old_text: str, *, positional: bool = False) -> str:
    """Return a conflict message if *ship_text* swaps ``.`` <-> ``,`` relative to *old_text*."""
    ship_tokens = _SEP_AMBIGUOUS_RE.findall(ship_text)
    if not ship_tokens:
        return ""
    old_tokens = _SEP_AMBIGUOUS_RE.findall(old_text)
    if not old_tokens:
        return ""
    if (
        positional
        and len(ship_tokens) == len(old_tokens)
        and [(i, f) for i, _s, f in ship_tokens] == [(i, f) for i, _s, f in old_tokens]
    ):
        for (int_part, sep, frac_part), (_oi, old_sep, _of) in zip(
            ship_tokens, old_tokens, strict=True
        ):
            if sep != old_sep:
                return (
                    f"existing reading has {int_part}{old_sep}{frac_part} "
                    f"where consensus pair has {int_part}{sep}{frac_part}"
                )
    ship_counts = Counter(ship_tokens)
    old_counts = Counter(old_tokens)
    for (int_part, sep, frac_part), ship_n in sorted(ship_counts.items()):
        swapped = "." if sep == "," else ","
        if (
            ship_n > old_counts[(int_part, sep, frac_part)]
            and old_counts[(int_part, swapped, frac_part)]
            > ship_counts[(int_part, swapped, frac_part)]
        ):
            return (
                f"existing reading has {int_part}{swapped}{frac_part} "
                f"where consensus pair has {int_part}{sep}{frac_part}"
            )
    return ""


def _existing_sep_conflict_reason(ship_norm: str, existing_text: str) -> str:
    """Detect when *existing_text* on disk disagrees with *ship_norm* on ``.`` vs ``,``.

    Compares cell-by-cell when existing and shipped tables align (same table count and
    per-row dimensions), falling back to a page-wide multiset check otherwise.
    """
    if not existing_text.strip() or not ship_norm.strip():
        return ""
    ship_cleaned = convert_html_tables(_strip_existing_scaffolding(ship_norm))
    old_cleaned = convert_html_tables(_strip_existing_scaffolding(existing_text))
    ship_grids = _table_grids(ship_cleaned)
    old_grids = _table_grids(old_cleaned)
    if _tables_align(ship_grids, old_grids):
        for ship_rows, old_rows in zip(ship_grids, old_grids, strict=True):
            for s_row, o_row in zip(ship_rows, old_rows, strict=True):
                for s_cell, o_cell in zip(s_row, o_row, strict=True):
                    reason = _sep_swap_conflict(s_cell, o_cell, positional=True)
                    if reason:
                        return reason
        return ""
    return _sep_swap_conflict(ship_cleaned, old_cleaned)


def _table_separator_ambiguity_reason(ship_norm: str) -> str:
    """Detect ``d,ddd`` values in *ship_norm* that conflict with same-column dot-decimal peers."""
    for rows in _table_grids(ship_norm):
        col_dots: dict[int, list[str]] = {}
        for row in rows:
            for c_idx, cell in enumerate(row):
                dots = _DOT_DECIMAL_RE.findall(cell)
                if dots:
                    col_dots.setdefault(c_idx, []).extend(dots)

        for row in rows:
            for c_idx, cell in enumerate(row):
                for m in _SEP_AMBIGUOUS_RE.finditer(cell):
                    if m.group(2) != ",":
                        continue
                    int_part, frac_part = m.group(1), m.group(3)
                    token_str = f"{int_part},{frac_part}"
                    if int_part == "0":
                        return (
                            f"separator-ambiguous value {token_str!r} has leading zero before comma"
                        )
                    as_decimal = float(f"{int_part}.{frac_part}")
                    as_thousands = float(f"{int_part}{frac_part}")
                    for p_str in col_dots.get(c_idx, ()):
                        if _is_similar_decimal_scale(p_str, as_decimal, as_thousands):
                            return (
                                f"separator-ambiguous value {token_str!r} "
                                f"in column with dot-decimal peer {p_str!r}"
                            )
    return ""


def _separator_ambiguity_reason(ship_norm: str, *, existing_text: str = "") -> str:
    """Return a non-empty reason when *ship_norm* has an unresolved ``.`` vs ``,`` conflict."""
    return _existing_sep_conflict_reason(
        ship_norm, existing_text
    ) or _table_separator_ambiguity_reason(ship_norm)


def _find_dissenting_readers(
    ship_norm: str,
    loaded: dict[str, tuple[str, str, str]],
    *,
    used_keys: frozenset[str],
    existing_norm: str = "",
    existing_identity: str = "",
    shortfall_readers: dict[str, tuple[str, int]] | None = None,
    min_tables: int = 1,
    pair_models: tuple[str, str] | None = None,
    existing_text: str = "",
) -> tuple[bool, tuple[dict[str, Any], ...]]:
    """Compare *ship_norm* against every other valid loaded vision reading (and an
    existing vision reading when replacing it) plus clean table-shortfall readers.

    When only two independent readers agree (no third independent agreeing reader and no
    prior dissenting reader), also guards against separator-ambiguous ``d,ddd`` / ``d.ddd``
    values conflicting with dot-decimal table peers or the existing reading on disk.

    Returns ``(contested, dissents)``. When ``contested`` is ``True``, the dissenting
    readers contain an independent bidirectionally agreeing pair of their own (a 2-vs-2
    split) and the caller must fail closed rather than shipping either side by tier order.
    """
    candidates: list[tuple[str, str, str]] = [
        (key, norm, model) for key, (_raw, norm, model) in loaded.items() if key not in used_keys
    ]
    if existing_norm and existing_identity and "existing" not in used_keys:
        candidates.append(("existing", existing_norm, existing_identity))

    dissents: list[dict[str, Any]] = []
    dissent_norms: list[tuple[str, str]] = []
    has_third_independent_agree = False
    for key, cand_norm, cand_model in sorted(candidates, key=lambda item: item[0]):
        fwd = compare_readings(ship_norm, cand_norm, chart_picture=False)
        bwd = compare_readings(cand_norm, ship_norm, chart_picture=False)
        if fwd.outcome is Agreement.AGREE and bwd.outcome is Agreement.AGREE:
            if (
                pair_models
                and len(pair_models) == 2
                and _models_independent(cand_model, pair_models[0])
                and _models_independent(cand_model, pair_models[1])
            ):
                has_third_independent_agree = True
            continue
        if Agreement.DISAGREE in (fwd.outcome, bwd.outcome):
            outcome = Agreement.DISAGREE.value
        else:
            outcome = fwd.outcome.value if fwd.outcome is not Agreement.AGREE else bwd.outcome.value
        dissent_norms.append((cand_norm, cand_model))
        dissents.append(
            {
                "reader": key,
                "model": cand_model,
                "outcome": outcome,
                "diff_count": len(fwd.differences) + len(bwd.differences),
            }
        )

    if _has_competing_independent_pair(dissent_norms):
        return True, ()

    for key, (cand_model, n_tables) in sorted((shortfall_readers or {}).items()):
        if key in used_keys:
            continue
        dissents.append(
            {
                "reader": key,
                "model": cand_model,
                "outcome": Agreement.UNKNOWN.value,
                "diff_count": 0,
                "reason": f"dropped table(s): found {n_tables} < {max(1, min_tables)}",
            }
        )
    if not dissents and not has_third_independent_agree:
        sep_reason = _separator_ambiguity_reason(ship_norm, existing_text=existing_text)
        if sep_reason:
            dissents.append(
                {
                    "reader": "separator_guard",
                    "model": "deterministic",
                    "outcome": Agreement.UNKNOWN.value,
                    "diff_count": 0,
                    "reason": sep_reason,
                }
            )
    dissents.sort(key=lambda item: str(item["reader"]))
    return False, tuple(dissents)


def _bi_agree(norm_a: str, norm_b: str) -> bool:
    if not norm_a.strip() or not norm_b.strip():
        return False
    return (
        compare_readings(norm_a, norm_b, chart_picture=False).outcome is Agreement.AGREE
        and compare_readings(norm_b, norm_a, chart_picture=False).outcome is Agreement.AGREE
    )


def _load_reader_json(
    readings_dir: Path,
    reader_key: str,
    doc_name: str,
    page_num: int,
    *,
    rel_doc: str = "",
) -> dict | None:
    subdir = readings_dir / READER_SUBDIRS[reader_key]
    candidates: list[Path] = []
    if rel_doc and rel_doc != doc_name:
        candidates.append(subdir / rel_doc / f"{page_num:05d}.json")
    candidates.extend(
        [
            subdir / f"{doc_name}__p{page_num:05d}.json",
            subdir / doc_name / f"{page_num:05d}.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            try:
                return _read_json(candidate)
            except (OSError, ValueError):
                return None
    return None


def verify_page_from_readings(
    doc_name: str,
    page_num: int,
    sidecar: dict,
    *,
    bucket: str,
    checksum: str,
    readings_dir: Path,
    min_tables: int = 1,
    rel_doc: str = "",
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> VerifiedTableMatch | None:
    """Run live strict bidirectional verification across independent vision readers.

    Only accepts pairs whose models are verified independent, whose parsed table counts
    meet *min_tables*, and (for whole-page replacements) whose body preserves existing
    non-table prose, numbers, and math equations.
    """
    loaded: dict[str, tuple[str, str, str]] = {}
    shortfall: dict[str, tuple[str, int]] = {}
    for key in READER_SUBDIRS:
        rec = _load_reader_json(readings_dir, key, doc_name, page_num, rel_doc=rel_doc)
        status, raw, norm, model, n_tables = _parse_reading_status(
            rec,
            expected_checksum=checksum,
            expected_doc=doc_name,
            expected_page=page_num,
            min_tables=min_tables,
            expected_family=_READER_FAMILIES.get(key, ""),
        )
        if status == "ok":
            loaded[key] = (raw, norm, model)
        elif status == "missing_tables":
            shortfall[key] = (model, n_tables)

    old_text = str((sidecar.get("winning_output") or {}).get("text") or "")
    has_non_resolvable_distrust = any(
        e.get("kind") in NON_RESOLVABLE_DISTRUST_KINDS for e in (sidecar.get("audit_events") or [])
    )
    existing_identity = _existing_vision_identity(sidecar)
    existing_norm = ""
    if (
        bucket == "unverified"
        and existing_identity
        and not has_non_resolvable_distrust
        and old_text.strip()
        and not carries_withheld_marker(old_text)
    ):
        cand_norm = normalize_html_table_for_comparison(old_text)
        if len(extract_markdown_table_blocks(cand_norm)) >= max(1, min_tables):
            existing_norm = cand_norm

    def _try_pair(
        tier: str,
        key_a: str,
        key_b: str,
        *,
        ship_key: str,
    ) -> VerifiedTableMatch | None:
        if key_a not in loaded or key_b not in loaded:
            return None
        raw_a, na, ma = loaded[key_a]
        raw_b, nb, mb = loaded[key_b]
        if not _models_independent(ma, mb):
            return None
        if not _bi_agree(na, nb):
            return None
        raw_ship = raw_a if ship_key == key_a else raw_b
        raw_partner = raw_b if ship_key == key_a else raw_a
        ship_norm = na if ship_key == key_a else nb
        ship_model = ma if ship_key == key_a else mb
        partner_model = mb if ship_key == key_a else ma
        cleaned = _clean_reading_for_ship(raw_ship)
        contested, dissents = _find_dissenting_readers(
            ship_norm,
            loaded,
            used_keys=frozenset({key_a, key_b}),
            existing_norm=existing_norm,
            existing_identity=existing_identity,
            shortfall_readers=shortfall,
            min_tables=min_tables,
            pair_models=(ship_model, partner_model),
            existing_text=old_text,
        )
        if contested:
            return None
        if bucket == "unverified":
            # Splice ONLY the verified table block(s) into the existing page so 100% of
            # existing prose, footnotes, equations, and figure links stay byte-for-byte intact.
            spliced = _splice_tables_into_existing(old_text, cleaned, page_num)
            if spliced is None:
                return None
            return VerifiedTableMatch(
                tier=tier,
                winner_source=ship_key,
                winner_pair=f"{key_a}+{key_b}",
                reader_a_model=ship_model,
                reader_b_model=partner_model,
                body_markdown=spliced,
                keep_existing_body=True,
                dissenting_readers=dissents,
            )
        if not _corroborates_non_table_content(
            old_text,
            cleaned,
            raw_partner,
            page_num,
            ship_raw=raw_ship,
            running_furniture_pages=running_furniture_pages,
        ):
            return None
        return VerifiedTableMatch(
            tier=tier,
            winner_source=ship_key,
            winner_pair=f"{key_a}+{key_b}",
            reader_a_model=ship_model,
            reader_b_model=partner_model,
            body_markdown=cleaned,
            dissenting_readers=dissents,
        )

    def _try_existing(tier: str, reader_key: str, winner_pair: str) -> VerifiedTableMatch | None:
        if not existing_norm or reader_key not in loaded:
            return None
        _rk, nk, mk = loaded[reader_key]
        if not _models_independent(existing_identity, mk):
            return None
        if not _bi_agree(nk, existing_norm):
            return None
        contested, dissents = _find_dissenting_readers(
            existing_norm,
            loaded,
            used_keys=frozenset({"existing", reader_key}),
            shortfall_readers=shortfall,
            min_tables=min_tables,
            pair_models=(existing_identity, mk),
            existing_text=old_text,
        )
        if contested:
            return None
        return VerifiedTableMatch(
            tier=tier,
            winner_source="existing",
            winner_pair=winner_pair,
            reader_a_model=existing_identity,
            reader_b_model=mk,
            body_markdown=_strip_table_marks_from_existing(old_text, page_num),
            keep_existing_body=True,
            dissenting_readers=dissents,
        )

    # 1. Free OCRia-1 + LightOnOCR-2 strict bidirectional agreement ($0)
    match = _try_pair("1_strict_ab", "ocria", "lighton", ship_key="ocria")
    if match is not None:
        return match

    # 2. Free independent ERNIE reader PaddleOCR-VL-1.8 ($0; ERNIE-4.5-0.3B + NaViT,
    #    independent of Qwen [OCRia-1/Qwen3-VL] and LightOnOCR-2). Always ships the
    #    single-pass full-page partner's body so 2-stage layout-crop overlaps cannot
    #    duplicate non-table footnotes or page furniture.
    for cand in (
        _try_pair("2a_ocria_paddleocr_agree", "ocria", "paddleocr", ship_key="ocria"),
        _try_pair("2b_lighton_paddleocr_agree", "lighton", "paddleocr", ship_key="lighton"),
        _try_pair("2c_qwen3vl_paddleocr_agree", "qwen3vl", "paddleocr", ship_key="qwen3vl"),
        _try_existing("2d_existing_paddleocr_agree", "paddleocr", "existing+paddleocr"),
    ):
        if cand is not None:
            return cand

    # 3. Free 3rd reader Qwen3-VL-30B strict consensus ($0; never paired with OCRia-1
    #    because both share the Qwen base-model family)
    for cand in (
        _try_pair("3b_lighton_qwen3vl_agree", "lighton", "qwen3vl", ship_key="qwen3vl"),
        _try_existing("3d_existing_qwen3vl_agree", "qwen3vl", "existing+qwen3vl"),
    ):
        if cand is not None:
            return cand

    # 4. Existing unverified vision page agrees with OCRia-1 or LightOnOCR-2 ($0)
    for key in ("ocria", "lighton"):
        cand = _try_existing("4_existing_agrees", key, f"existing+{key}")
        if cand is not None:
            return cand

    # 5. Paid tail reader Gemini paired strictly with an independent vision reader
    for cand in (
        _try_pair("5a_gemini_ocria_agree", "gemini", "ocria", ship_key="gemini"),
        _try_pair("5b_gemini_lighton_agree", "gemini", "lighton", ship_key="gemini"),
        _try_pair("5c_gemini_qwen3vl_agree", "gemini", "qwen3vl", ship_key="gemini"),
        _try_pair("5d_gemini_paddleocr_agree", "gemini", "paddleocr", ship_key="gemini"),
        _try_existing("5e_gemini_existing_agree", "gemini", "gemini+existing"),
    ):
        if cand is not None:
            return cand

    return None
