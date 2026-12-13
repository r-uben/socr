"""GH-1506 + GH-1511 refinalize hardening regressions.

* GH-1506: ``refinalize/tables.py::_write_audit_and_trust`` must deduplicate
  by ``(page_num, kind)``, not by page alone. Filtering every incoming event
  by page dropped ``qwen3vl_table_header_unverified`` whenever
  ``table_two_reader_verified`` was already in ``audit_log.json``.
* GH-1511: ``refinalize/table_preservation.py::_SIDEBAR_MARKUP_RUN_RE`` must
  use quote-aware ``div`` tag matching so ``<div-like>`` is preserved and
  ``<div title="a>b">`` does not leak ``b">`` into shipped markdown.
"""

from __future__ import annotations

import json
from pathlib import Path

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND

_P64_SWAPPED = (
    "Net Flows into Long-Term Mutual Funds\n"
    "(Billions of dollars, monthly rates)\n\n"
    "| Fund Type | 2000 | 2001 | May | Assets June | July^e |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: |\n"
    "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
    "| Equity | 25.8 | 2.7 | 4.8 | -54.0 | 3,089 |\n"
    "| Hybrid | -2.6 | 0.8 | 1.3 | -4.8 | 341 |\n"
    "| Bond | -4.1 | 7.1 | 11.7 | 29.9 | 1,004 |\n"
)
_P64_CORRECT = _P64_SWAPPED.replace(
    "| Fund Type | 2000 | 2001 | May | Assets June | July^e |",
    "| Fund Type | 2000 | 2001 | May | July^e | Assets June |",
)


def _write_reading(
    readings_dir: Path,
    subdir: str,
    doc_name: str,
    page_num: int,
    *,
    text: str,
    model: str,
) -> None:
    target = readings_dir / subdir / f"{doc_name}__p{page_num:05d}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "png": f"{doc_name}__p{page_num:05d}.png",
                "doc": doc_name,
                "page": page_num,
                "model": model,
                "text": text,
                "finish_reason": "stop",
                "input_checksum": "sha256:abc123",
            }
        ),
        encoding="utf-8",
    )


def _make_finished_doc(root: Path, doc_name: str) -> Path:
    page_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )
    audit_events = [{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}]
    doc_dir = root / doc_name
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "cache").mkdir(parents=True, exist_ok=True)
    (pages_dir / "00001.md").write_text(page_text, encoding="utf-8")
    (doc_dir / f"{doc_name}.md").write_text(f"## Page 1\n\n{page_text}\n", encoding="utf-8")
    win = {
        "page_num": 1,
        "text": page_text,
        "status": "error",
        "engine": "qwen",
        "failure_mode": "table_withheld",
        "audit_passed": False,
    }
    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": "error",
        "failure_mode": "table_withheld",
        "audit_passed": False,
        "engine": "qwen",
        "input_checksum": "sha256:abc123",
        "figure_refs": [],
        "verdict": {
            "page_num": 1,
            "clauses": [
                {
                    "check": "table_structure",
                    "result": "FAIL",
                    "scope": "table",
                    "reason": "withheld",
                }
            ],
        },
        "winning_output": win,
        "audit_events": audit_events,
    }
    (pages_dir / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (doc_dir / "manifest.json").write_text(
        json.dumps({"entries": {"1": {"blob_ref": "old-ref"}}}, indent=2), encoding="utf-8"
    )
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "event_count": len(audit_events),
                "counts": {},
                "events": audit_events,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "untrusted_page_count": 1,
                "untrusted_pages": [1],
                "table_flags_n": 1,
                "counts_by_kind": {"table_ladder_withheld": 1},
                "resolved_by_escalation": [],
                "patch_eligible_pages": [],
                "pages": {
                    "1": {
                        "flagged": True,
                        "reasons": ["table_ladder_withheld"],
                        "patch_eligible": False,
                        "details": [],
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (doc_dir / "metadata.json").write_text(
        json.dumps(
            {
                "version": "1",
                "key": f"{doc_name}.pdf",
                "status": "partial",
                "checksum": "sha256:abc123",
                "pages": 1,
                "error": "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)",
                "tables": {
                    "shipped_text": 0,
                    "verified_text": 0,
                    "unverified_text": 0,
                    "withheld": 1,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return doc_dir


def _inject_verified_into_audit_log(doc_dir: Path, doc_name: str) -> None:
    """Mimic the #1505 backfill shape: audit_log already carries the verified
    event for the page while the sidecar does not (audit ahead of sidecar)."""
    audit_path = doc_dir / "audit_log.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    events = list(audit.get("events") or [])
    events.append(
        {
            "page_num": 1,
            "kind": TABLE_TWO_READER_VERIFIED_KIND,
            "engine": "vllm",
            "detail": "table(s) verified via bidirectional two-reader consensus",
            "data": {"tier": "2c_qwen3vl_paddleocr_agree", "winner_pair": "qwen3vl+paddleocr"},
        }
    )
    counts: dict[str, int] = {}
    for e in events:
        counts[str(e.get("kind") or "")] = counts.get(str(e.get("kind") or ""), 0) + 1
    audit_path.write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "event_count": len(events),
                "counts": counts,
                "events": events,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_gh1506_qwen_distrust_survives_preexisting_verified_in_audit_log(tmp_path: Path) -> None:
    """#1506 pin: apply on a doc whose audit_log already has the page verified
    must still append the qwen distrust event and keep the page untrusted."""
    from socr.refinalize.tables import refinalize_document

    doc_name = "fed-meetings-2002-08-13-greenbook-part2"
    doc_dir = _make_finished_doc(tmp_path / "out", doc_name)
    _inject_verified_into_audit_log(doc_dir, doc_name)

    readings_dir = tmp_path / "readings"
    _write_reading(
        readings_dir,
        "out_qwen3vl",
        doc_name,
        1,
        text=_P64_SWAPPED,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        doc_name,
        1,
        text=_P64_CORRECT,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )

    # Substitution must actually have happened (guards the GH-1506 note about
    # str.replace silently no-op on the header line).
    assert _P64_CORRECT != _P64_SWAPPED

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    kinds = [e.get("kind") for e in alog.get("events", [])]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in kinds, kinds
    # Verified must not be duplicated: initial injected (1) + rebuilt (1) deduped.
    assert kinds.count(TABLE_TWO_READER_VERIFIED_KIND) == 1, kinds
    assert kinds.count(QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND) == 1, kinds

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust["pages"]["1"]["reasons"]

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert any(e.get("kind") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for e in sc["audit_events"])


def test_gh1506_write_audit_dedupes_by_page_and_kind_not_page_alone(tmp_path: Path) -> None:
    """Direct shipping-file pin: _write_audit_and_trust dedupes by
    (page_num, kind) so a different kind on an already-verified page is appended."""
    from socr.refinalize.tables import _write_audit_and_trust

    doc_dir = tmp_path / "doc"
    doc_dir.mkdir()
    verified = {
        "page_num": 1,
        "kind": TABLE_TWO_READER_VERIFIED_KIND,
        "engine": "vllm",
        "detail": "v",
        "data": {},
    }
    qwen = {
        "page_num": 1,
        "kind": QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
        "engine": "vllm",
        "detail": "d",
        "data": {"tier": "t"},
    }
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": "doc.pdf",
                "event_count": 1,
                "counts": {TABLE_TWO_READER_VERIFIED_KIND: 1},
                "events": [verified],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    trust = _write_audit_and_trust(
        doc_dir,
        {"key": "doc.pdf"},
        [verified, qwen, dict(verified), dict(qwen)],
        label_unverified_pages=frozenset(),
        ditto_unresolved_pages=frozenset(),
        row_corroborated_pages={},
    )
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    kinds = [e.get("kind") for e in alog["events"]]
    assert kinds.count(TABLE_TWO_READER_VERIFIED_KIND) == 1, kinds
    assert kinds.count(QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND) == 1, kinds
    assert trust.untrusted_pages == [1]


def test_gh1511_div_like_preserved(tmp_path: Path) -> None:
    """#1511: <div-like> and <div-foo ...> are NOT div tags and must survive shipping."""
    from socr.refinalize.table_preservation import _clean_reading_for_ship

    raw = 'alpha <div-like> beta <div-foo class="x"> gamma'
    cleaned = _clean_reading_for_ship(raw)
    assert "<div-like>" in cleaned
    assert "<div-foo" in cleaned
    assert "alpha" in cleaned and "gamma" in cleaned


def test_gh1511_quoted_gt_fully_consumed(tmp_path: Path) -> None:
    """#1511: a quoted '>' must not end the div tag and leak attribute debris."""
    from socr.refinalize.table_preservation import _clean_reading_for_ship

    assert _clean_reading_for_ship('<div title="a>b">body</div>') == "body"
    assert _clean_reading_for_ship("<div title='a>b'>body</div>") == "body"
    # Mixed: quoted attr plus normal attr.
    assert _clean_reading_for_ship('<div class="x" title="a>b">body</div>') == "body"
    # Positive controls: plain divs still strip.
    assert _clean_reading_for_ship("<div>body</div>") == "body"
    assert _clean_reading_for_ship('<div class="x">body</div>') == "body"
    assert _clean_reading_for_ship("<div/>body") == "body"


def test_gh1511_malformed_quoted_div_never_swallows_intervening_numbers() -> None:
    """Astra P0: malformed quoted attributes cannot cross intervening tags and drop numbers."""
    from socr.refinalize.table_preservation import _clean_reading_for_ship

    raw = '<div title="a>Revenue 42</div><div title="b>Trailing'
    cleaned = _clean_reading_for_ship(raw)
    assert "Revenue 42" in cleaned
