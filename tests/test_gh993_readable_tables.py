"""GH-993: readable tables per paper, derived from what socr already records.

The end-to-end cases drive ``process()`` hermetically on the GH-359 harness (ruled-grid
PDF, scripted table-judge rungs, provider and judge-model patched) and reach each class
of table through the real ladder: PASS (verified text), a reader FAIL with a mismatching
blind adjudicator (WITHHELD: marker only), an infra failure (UNVERIFIED text kept).
No case pins an outcome measured on one machine: each asserts either the metadata
against the artifacts the same run wrote, or a DIFFERENCE between two runs that change
exactly one thing.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from test_gh359_ladder_terminals import (
    _fail,
    _make_config,
    _not_s1,
    _pass,
    _process,
    _QueueRung,
)
from test_gh359_ladder_terminals import _TABLE_MD

from socr.core.table_counts import TableCounts, count_from_sidecars, count_page_tables
from socr.pipeline.orchestrator import UnifiedPipeline


@pytest.fixture(autouse=True)
def _no_words_check(monkeypatch):
    """#1294: this file's stub readings carry only part of the page (a table without the
    page's title or prose), so the words check would mark every page for words the stub
    left out. It is tested in ``test_gh1294_layer_words``; here it is switched off so these
    tests keep pinning what they are about."""
    from socr.core import verdict

    monkeypatch.setattr(verdict, "page_missing_words", lambda output, p: None)


_CAPTION = "Grid of reported values for the four columns below."


def _ruled_pdf_as_read(tmp_path: Path, name: str = "doc.pdf") -> Path:
    """#1185 round 2 (approved fixture change): ``_ruled_pdf``'s grid printing the table the
    stub reading ships (header ``c0..c3``), plus a caption without digits, so the page is a
    born-digital layer that agrees with its reading; the shared builder (48 characters,
    refused as too short) is untouched."""
    import fitz

    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    cols = [100, 220, 300, 380]
    rows = [100 + i * 22 for i in range(4)]
    cells = [["c0", "c1", "c2", "c3"], *[[f"{r}{c}" for c in range(4)] for r in (1, 2, 3)]]
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            page.insert_text((x + 4, y + 12), cells[r][c], fontsize=9)
    for yy in rows:
        page.draw_line((100, yy), (460, yy))
    for xx in cols + [460]:
        page.draw_line((xx, rows[0]), (xx, rows[-1]))
    page.insert_text((100, 70), _CAPTION, fontsize=9)
    pdf_path = tmp_path / name
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _run(tmp_path: Path, result, *, quiet: bool = True):
    pdf = _ruled_pdf_as_read(tmp_path, "doc.pdf")
    pipeline = UnifiedPipeline(_make_config(quiet=quiet))
    # The native scoring diagnostic (``table_not_scorable``) is a property of the ruled
    # fixture's geometry, not of the ladder verdict under test; left on, it would flag
    # every page and nothing could be "verified". It is a trust event like any other,
    # so a flagged-page case is covered separately on ``count_page_tables``.
    pipeline._surface_table_scoring = lambda *args, **kwargs: None
    # #1267: scope narrowed. The fixture's text layer does not print the model's values, so the
    # row-binding check would mark every table UNVERIFIABLE and hide the ladder counts under test.
    pipeline._run_row_binding_check = lambda *args, **kwargs: False
    out = tmp_path / "out"
    # #1251: the reading carries the caption, the layer's words: a judge's acceptance is not a
    # check, so the page is CHECKED by its layer and the table counts are what is under test.
    _process(pipeline, pdf, out, [_QueueRung([result])], reading=f"{_CAPTION}\n\n{_TABLE_MD}")
    return out / "doc"


def _tables(doc_dir: Path) -> dict:
    return json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))["tables"]


def test_verified_withheld_and_unverified_tables_are_counted(tmp_path: Path) -> None:
    verified = _tables(_run(tmp_path / "v", _pass("high")))
    withheld = _tables(_run(tmp_path / "w", _fail()))
    unverified = _tables(_run(tmp_path / "u", _not_s1()))

    assert verified == {"shipped_text": 1, "verified_text": 1, "unverified_text": 0, "withheld": 0}
    assert withheld == {"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1}
    assert unverified == {
        "shipped_text": 1,
        "verified_text": 0,
        "unverified_text": 1,
        "withheld": 0,
    }


def test_withholding_one_more_table_moves_the_counts_by_exactly_one(tmp_path: Path) -> None:
    """Difference pin: same document, only the reader verdict changes."""
    kept = _tables(_run(tmp_path / "kept", _pass("high")))
    cut = _tables(_run(tmp_path / "cut", _fail()))
    assert cut["withheld"] - kept["withheld"] == 1, (kept, cut)
    assert kept["shipped_text"] - cut["shipped_text"] == 1, (kept, cut)
    assert kept["verified_text"] - cut["verified_text"] == 1, (kept, cut)


@pytest.mark.parametrize(
    "result", [_pass("high"), _fail(), _not_s1()], ids=["verified", "withheld", "unverified"]
)
def test_metadata_block_matches_what_an_independent_reader_derives(tmp_path: Path, result) -> None:
    """The block equals the counts derived from the sidecars and the trust file."""
    doc_dir = _run(tmp_path, result)
    derived = count_from_sidecars(doc_dir)
    assert derived is not None and _tables(doc_dir) == derived.to_dict()


def test_root_index_keeps_the_contract_shape(tmp_path: Path) -> None:
    doc_dir = _run(tmp_path, _pass("high"))
    root = json.loads((doc_dir.parent / "metadata.json").read_text(encoding="utf-8"))
    assert "tables" not in json.dumps(root)


def test_cli_line_is_printed_once_per_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    _run(tmp_path, _pass("high"), quiet=False)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "tables:" in ln]
    assert [ln.strip() for ln in lines] == [
        "tables: 1 as text (1 verified, 0 unverified), 0 withheld"
    ], lines


def test_the_verified_table_page_is_checked_by_its_own_text_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1185 round 2 (approved fixture change): prove the control page's reading was compared
    with its own layer, compared numbers, agreed and raised no clause -- so "verified" above
    is a CHECKED page, not a skipped check."""
    from gh1185_agreement_spy import assert_agreed_on, spy_agreement

    calls = spy_agreement(monkeypatch)
    _run(tmp_path, _pass("high"))
    assert_agreed_on(calls, "| 10 | 11 | 12 | 13 |")


def _assemble_with_final_body(tmp_path: Path, final_page: str) -> dict:
    """Assemble a clean one-page doc whose figure phase returns ``final_page`` as the body.

    The counts are first derived from the pre-figure records, which hold a clean page
    with no table; only the re-derivation from the final records sees ``final_page``.
    """
    from unittest.mock import patch

    import fitz
    from ocr_output_contract import assemble_pages

    from socr.core.config import EngineType, PipelineConfig
    from socr.core.document import DocumentHandle
    from socr.core.result import PageOutput, PageStatus
    from socr.core.state import DocumentState

    pdf_path = tmp_path / "paper.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((60, 60), "Clean native page text for final-body testing.")
    doc.save(pdf_path)
    doc.close()
    state = DocumentState(handle=DocumentHandle.from_path(pdf_path))
    output = PageOutput(
        page_num=1,
        text="Clean selected page text.",
        status=PageStatus.SUCCESS,
        engine="native",
        audit_passed=True,
    )
    state.pages[1].attempts.append(output)
    state.pages[1].best_output = output
    invalid_final = assemble_pages([final_page])
    pipeline = UnifiedPipeline(
        PipelineConfig(
            save_figures=True,
            write_manifest=True,
            quiet=True,
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            judge_backend="heuristic",
        )
    )
    out_dir = tmp_path / "out"
    with patch.object(pipeline, "_describe_and_embed_figures", return_value=invalid_final):
        pipeline._phase_assemble(state, out_dir)

    return json.loads((out_dir / "paper" / "metadata.json").read_text())["tables"]


def test_final_body_guard_withholding_is_counted(tmp_path: Path) -> None:
    block = _assemble_with_final_body(
        tmp_path, r"| A | \multicolumn{2}{c}{B} |" + "\n| --- | --- |\n| 1 | 2 |"
    )
    assert block["withheld"] == 1 and block["shipped_text"] == 0, block


def test_valid_caption_table_added_after_the_first_count_reaches_metadata(tmp_path: Path) -> None:
    """The final recount differs from the first (0 -> 1 table) with NO emission failure,
    which is the case where nothing else rewrites metadata.json."""
    block = _assemble_with_final_body(tmp_path, _TABLE_MD)
    assert block["shipped_text"] == 1, block


# ---------------------------------------------------------------------------
# Per-page derivation: each class of table, with exact expected counts.
# ---------------------------------------------------------------------------

_MARKER = "[page 2 failed: unverifiable table — see image]\n\n![Failed table page 2](f.png)"


def test_page_classes_are_counted_exactly() -> None:
    t = _TABLE_MD
    assert count_page_tables(t, "success", "none") == TableCounts(1, 1, 0, 0)
    # WARNING with text kept: shipped, not verified.
    assert count_page_tables(t, "warning", "table_rejected") == TableCounts(1, 0, 0, 0)
    assert count_page_tables(t, "warning", "table_unverified") == TableCounts(1, 0, 1, 0)
    # A SUCCESS page carrying a distrust flag is not verified.
    flagged = count_page_tables(t, "success", "none", trust_reasons=["native_table_verifier_warn"])
    assert flagged == TableCounts(1, 0, 0, 0)
    assert count_page_tables(_MARKER, "error", "table_withheld") == TableCounts(0, 0, 0, 1)
    # Regional splice: prose, one table kept as text, one withheld.
    assert count_page_tables(f"prose\n\n{t}\n\n{_MARKER}", "error", "x") == TableCounts(1, 0, 0, 1)
    # Prose is not a table.
    assert count_page_tables("just words | with a pipe", "success", "none") == TableCounts()


def test_prose_recovery_page_withholds_at_least_one_not_one_per_run() -> None:
    from socr.core.manifest import SCANNED_PROSE_RECOVERED_FLAG

    marker = "[page 4 failed: unverifiable table — see image]"
    text = "\n\n".join(
        [SCANNED_PROSE_RECOVERED_FLAG.format(page_num=4), "words", marker, "more words", marker]
    )
    assert count_page_tables(text, "error", "x").withheld == 1


def test_sidecar_reader_returns_none_without_sidecars(tmp_path: Path) -> None:
    assert count_from_sidecars(tmp_path) is None


def test_a_field_unknown_on_any_input_is_unknown_in_the_sum() -> None:
    from socr.core.table_counts import sum_counts

    total = sum_counts([TableCounts(1, 1, 0, 0), TableCounts(2, None, None, 1)])
    assert total == TableCounts(3, None, None, 1)


def _sidecar_doc(root: Path, name: str = "d") -> Path:
    doc_dir = root / name
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "metadata.json").write_text(json.dumps({"status": "completed", "pages": 2}))
    for n in (1, 2):
        (doc_dir / "pages" / f"{n:05d}.json").write_text(
            json.dumps(
                {
                    "page_num": n,
                    "status": "success",
                    "failure_mode": "none",
                    "winning_output": {"page_num": n, "text": _TABLE_MD},
                }
            )
        )
    return doc_dir


def test_baseline_sidecar_doc_is_fully_known(tmp_path: Path) -> None:
    assert count_from_sidecars(_sidecar_doc(tmp_path)).to_dict() == {
        "shipped_text": 2,
        "verified_text": 2,
        "unverified_text": 0,
        "withheld": 0,
    }


@pytest.mark.parametrize("garbage", ["{not json", "[]", '{"pages": 7}', '{"pages": {"x": {}}}'])
def test_unreadable_trust_file_makes_verified_unknown_not_overstated(
    tmp_path: Path, garbage: str
) -> None:
    doc_dir = _sidecar_doc(tmp_path)
    (doc_dir / "tables_trust.json").write_text(garbage)
    counts = count_from_sidecars(doc_dir)
    assert counts.verified_text is None and counts.unverified_text is None, counts
    # What does not depend on the trust file stays known.
    assert counts.shipped_text == 2 and counts.withheld == 0


@pytest.mark.parametrize("garbage", ["{not json", "[]", '{"status": "success"}'])
def test_a_corrupt_sidecar_makes_the_whole_document_unknown(tmp_path: Path, garbage: str) -> None:
    doc_dir = _sidecar_doc(tmp_path)
    (doc_dir / "pages" / "00002.json").write_text(garbage)
    # Not shipped_text == 1: a total over the pages that parsed reads as complete.
    assert count_from_sidecars(doc_dir) is None


def test_library_counts_unknown_documents_and_excludes_them_from_totals(tmp_path: Path) -> None:
    from test_gh964_library import _fake_doc, _pdf, _write_cfg

    from socr import library as lib

    cfg = lib.load_library_config(_write_cfg(tmp_path))
    for stem in ("good", "corrupt_sidecar", "corrupt_trust"):
        _pdf(cfg.pdf_dir / f"{stem}.pdf")
    for stem in ("good", "corrupt_sidecar", "corrupt_trust"):
        shutil.rmtree(_fake_doc(cfg.text_dir, stem) / "pages")
        src = _sidecar_doc(tmp_path / "src", stem)
        shutil.copytree(src / "pages", cfg.text_dir / stem / "pages")
        shutil.copy(src / "metadata.json", cfg.text_dir / stem / "metadata.json")
    (cfg.text_dir / "corrupt_sidecar" / "pages" / "00002.json").write_text("{not json")
    (cfg.text_dir / "corrupt_trust" / "tables_trust.json").write_text("{not json")

    summary = lib.refresh_index(cfg)
    docs = json.loads(cfg.manifest.read_text())["documents"]

    assert docs["corrupt_sidecar"]["tables"] is None
    assert docs["corrupt_trust"]["tables"]["verified_text"] is None
    assert docs["corrupt_trust"]["tables"]["shipped_text"] == 2
    assert docs["good"]["tables"]["verified_text"] == 2
    assert summary["tables"] == {
        "shipped_text": 2,
        "verified_text": 2,
        "unverified_text": 0,
        "withheld": 0,
    }
    assert summary["tables_recorded_documents"] == 1
    assert summary["tables_unknown_documents"] == 2


# ---------------------------------------------------------------------------
# socr library: per-paper entry and corpus total
# ---------------------------------------------------------------------------


def _library_with_three_documents(tmp_path: Path):
    from test_gh964_library import _fake_doc, _pdf, _write_cfg

    from socr import library as lib

    cfg = lib.load_library_config(_write_cfg(tmp_path))
    for stem in ("recorded", "legacy", "bare"):
        _pdf(cfg.pdf_dir / f"{stem}.pdf")
    # 1. written by this pipeline version: the block is in metadata.json
    rec = _fake_doc(cfg.text_dir, "recorded")
    meta = json.loads((rec / "metadata.json").read_text())
    meta["tables"] = {"shipped_text": 4, "verified_text": 3, "unverified_text": 1, "withheld": 2}
    (rec / "metadata.json").write_text(json.dumps(meta))
    # 2. written before the block existed: derived from the sidecar
    old = _fake_doc(cfg.text_dir, "legacy")
    (old / "metadata.json").write_text(json.dumps({"status": "completed", "pages": 1}))
    (old / "pages" / "00000.json").write_text(
        json.dumps(
            {
                "page_num": 1,
                "status": "success",
                "failure_mode": "none",
                "winning_output": {"page_num": 1, "text": _TABLE_MD},
            }
        )
    )
    # 3. nothing to derive from: not recorded, which is not zero
    _fake_doc(cfg.text_dir, "bare")
    return lib, cfg


def test_manifest_has_a_per_paper_tables_entry_and_summary_a_corpus_total(tmp_path: Path) -> None:
    lib, cfg = _library_with_three_documents(tmp_path)
    summary = lib.refresh_index(cfg)
    docs = json.loads(cfg.manifest.read_text())["documents"]

    assert docs["recorded"]["tables"] == {
        "shipped_text": 4,
        "verified_text": 3,
        "unverified_text": 1,
        "withheld": 2,
    }
    assert docs["legacy"]["tables"] == {
        "shipped_text": 1,
        "verified_text": 1,
        "unverified_text": 0,
        "withheld": 0,
    }
    assert docs["bare"]["tables"] is None
    # The total is over the documents that have counts; the denominator is reported.
    assert summary["tables"] == {
        "shipped_text": 5,
        "verified_text": 4,
        "unverified_text": 1,
        "withheld": 2,
    }
    assert summary["tables_recorded_documents"] == 2


# ---------------------------------------------------------------------------
# Review round 2 (cubic on PR #997)
# ---------------------------------------------------------------------------


def test_table_unverified_page_without_a_trust_entry_is_not_verified() -> None:
    """Item 1: `success` with no tables_trust entry, but the failure mode says unverified."""
    assert count_page_tables(_TABLE_MD, "success", "table_unverified") == TableCounts(1, 0, 1, 0)


def test_leftover_sidecar_of_a_removed_page_is_not_counted(tmp_path: Path) -> None:
    """Item 2: reprocessing a shorter document leaves old sidecars behind."""
    doc_dir = _sidecar_doc(tmp_path)
    (doc_dir / "pages" / "00003.json").write_text(
        json.dumps(
            {
                "page_num": 3,
                "status": "success",
                "failure_mode": "none",
                "winning_output": {"page_num": 3, "text": _TABLE_MD},
            }
        )
    )
    assert count_from_sidecars(doc_dir).shipped_text == 2


def test_recorded_page_without_a_sidecar_makes_the_document_unknown(tmp_path: Path) -> None:
    doc_dir = _sidecar_doc(tmp_path)
    (doc_dir / "pages" / "00002.json").unlink()
    assert count_from_sidecars(doc_dir) is None


def test_unrecorded_page_count_makes_the_document_unknown(tmp_path: Path) -> None:
    doc_dir = _sidecar_doc(tmp_path)
    (doc_dir / "metadata.json").write_text(json.dumps({"status": "completed"}))
    assert count_from_sidecars(doc_dir) is None


@pytest.mark.parametrize(
    "trust",
    ['{"pages": ["a", "b"]}', '{"pages": {"1": 5}}', '{"pages": {"1": {"reasons": 3}}}', "7"],
)
def test_malformed_trust_file_does_not_abort_the_refresh(tmp_path: Path, trust: str) -> None:
    """Item 3: valid JSON of the wrong shape; the document is unknown, the refresh goes on."""
    from test_gh964_library import _fake_doc, _pdf, _write_cfg

    from socr import library as lib

    cfg = lib.load_library_config(_write_cfg(tmp_path))
    for stem in ("bad", "fine"):
        _pdf(cfg.pdf_dir / f"{stem}.pdf")
        shutil.rmtree(_fake_doc(cfg.text_dir, stem) / "pages")
        src = _sidecar_doc(tmp_path / "src", stem)
        shutil.copytree(src / "pages", cfg.text_dir / stem / "pages")
        shutil.copy(src / "metadata.json", cfg.text_dir / stem / "metadata.json")
    (cfg.text_dir / "bad" / "tables_trust.json").write_text(trust)

    summary = lib.refresh_index(cfg)
    docs = json.loads(cfg.manifest.read_text())["documents"]
    assert docs["fine"]["tables"]["verified_text"] == 2
    assert docs["bad"]["tables"]["verified_text"] is None
    assert summary["tables_recorded_documents"] == 1
    assert summary["tables_unknown_documents"] == 1


def test_a_pdf_with_no_text_yet_is_counted_unknown(tmp_path: Path) -> None:
    """Item 4: the missing-text branch used to skip the unknown counter."""
    from test_gh964_library import _pdf, _write_cfg

    from socr import library as lib

    cfg = lib.load_library_config(_write_cfg(tmp_path))
    _pdf(cfg.pdf_dir / "pending.pdf")
    summary = lib.refresh_index(cfg)
    assert summary["tables_unknown_documents"] == 1
    assert summary["tables_recorded_documents"] == 0


@pytest.mark.parametrize(
    "disk_state",
    [
        "{not json",
        "[]",
        '{"status": "success"}',
        '{"page_num": 2, "status": "success"}',
        None,
    ],
    ids=["invalid-json", "non-object", "no-winning-output", "page-num-no-winning", "missing"],
)
def test_count_from_sidecars_uses_override_when_disk_sidecar_corrupted_or_missing(
    tmp_path: Path, disk_state: str | None
) -> None:
    """GH-1419: ``sidecar_overrides`` supersedes a corrupted or missing disk sidecar for its
    page, while any other required page without an override still fails closed to ``None``."""
    doc_dir = _sidecar_doc(tmp_path)
    p2 = doc_dir / "pages" / "00002.json"
    if disk_state is None:
        p2.unlink()
    else:
        p2.write_text(disk_state, encoding="utf-8")

    # Premise: without an override for page 2, counts are unknown.
    assert count_from_sidecars(doc_dir) is None

    demoted_p1 = {
        "page_num": 1,
        "status": "warning",
        "failure_mode": "table_rejected",
        "winning_output": {"page_num": 1, "text": _TABLE_MD},
    }
    # Overriding page 1 leaves corrupted/missing page 2 unrecovered -> still None.
    assert count_from_sidecars(doc_dir, sidecar_overrides={1: demoted_p1}) is None

    demoted_p2 = {
        "page_num": 2,
        "status": "warning",
        "failure_mode": "table_rejected",
        "winning_output": {"page_num": 2, "text": _TABLE_MD},
    }
    # Overriding page 2 succeeds and reflects the override's demoted status.
    assert count_from_sidecars(doc_dir, sidecar_overrides={2: demoted_p2}) == TableCounts(
        shipped_text=2,
        verified_text=1,
        unverified_text=0,
        withheld=0,
    )


def test_count_from_sidecars_accepts_overrides_when_pages_dir_has_no_disk_sidecars(
    tmp_path: Path,
) -> None:
    """GH-1419: when all wanted pages are supplied in ``sidecar_overrides``, an empty ``pages/``
    directory still yields exact counts."""
    doc_dir = tmp_path / "d"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "metadata.json").write_text(json.dumps({"status": "completed", "pages": 1}))
    override = {
        "page_num": 1,
        "status": "success",
        "failure_mode": "none",
        "winning_output": {"page_num": 1, "text": _TABLE_MD},
    }
    assert count_from_sidecars(doc_dir) is None
    assert count_from_sidecars(doc_dir, sidecar_overrides={1: override}) == TableCounts(
        shipped_text=1,
        verified_text=1,
        unverified_text=0,
        withheld=0,
    )


def test_count_from_sidecars_fails_closed_on_duplicate_page_claim(tmp_path: Path) -> None:
    """GH-1419 (Astra P0): two disk sidecars claiming the same required page_num
    must fail closed (return None) rather than letting the later file overwrite
    distrust/withheld events from the earlier file."""
    doc_dir = tmp_path / "d"
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)
    (doc_dir / "metadata.json").write_text(json.dumps({"status": "completed", "pages": 2}))
    (pages_dir / "00001.json").write_text(
        json.dumps(
            {
                "page_num": 1,
                "status": "warning",
                "failure_mode": "table_rejected",
                "winning_output": {"page_num": 1, "text": ""},
                "audit_events": [{"kind": "table_withheld_for_unverified_content", "page_num": 1}],
            }
        )
    )
    (pages_dir / "00002.json").write_text(
        json.dumps(
            {
                "page_num": 2,
                "status": "success",
                "failure_mode": "none",
                "winning_output": {"page_num": 2, "text": _TABLE_MD},
            }
        )
    )
    (pages_dir / "00003.json").write_text(
        json.dumps(
            {
                "page_num": 1,
                "status": "success",
                "failure_mode": "none",
                "winning_output": {"page_num": 1, "text": _TABLE_MD},
            }
        )
    )
    assert count_from_sidecars(doc_dir) is None
