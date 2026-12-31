"""Document-attested TeX ligature recovery and fail-closed WARNING on unresolved slots."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

import socr
from socr.core.config import EngineType, PipelineConfig
from socr.core.glyph_recovery import count_unresolved_tex_ligatures
from socr.core.pdf import open_pdf, reset_repair_cache
from socr.core.result import DocumentStatus
from socr.pipeline.orchestrator import UnifiedPipeline


def test_loaded_source_is_this_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


def _make_broken_ligature_pdf(path: Path, *, include_clean_witness_font: bool) -> Path:
    """Build a 1-page PDF where font ``tiro`` lacks ``/ToUnicode`` and draws WinAnsi
    bytes ``0x85`` (``…`` for ``fi``), ``0x87`` (``‡`` for ``fl``), and ``0xA4``
    (``¤`` for ``ff``), while optional heading font ``helv`` prints clean ASCII
    witnesses (``profits``, ``inflation``, ``effects``).
    """
    reset_repair_cache()
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    if include_clean_witness_font:
        page.insert_text(
            (72, 80),
            "Abstract on bank profits, inflation, financial stability, and policy effects.",
            fontname="helv",
            fontsize=12,
        )
    page.insert_text(
        (72, 140),
        "Section 1. Monetary policy transmission across credit markets and household deposits in equilibrium.",
        fontname="tiro",
        fontsize=11,
    )

    t_name = None
    for entry in doc.get_page_fonts(0, full=True):
        xref, _ext, _ftype, basefont, name = entry[:5]
        if "Times" in str(basefont) or name == "tiro":
            doc.xref_set_key(xref, "ToUnicode", "null")
            t_name = name
    assert t_name is not None

    broken_line = (
        b"Banks earn pro\x85ts from \x85rms under in\x87ation and di\xa4erent policy e\xa4ects."
    )
    stream = (
        page.read_contents()
        + f"\nBT /{t_name} 11 Tf 72 600 Td <{broken_line.hex()}> Tj ET\n".encode("latin-1")
    )
    doc.update_stream(page.get_contents()[0], stream)
    doc.save(path)
    doc.close()
    return path


def _native_cfg() -> PipelineConfig:
    return PipelineConfig(
        native_only=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="heuristic",
        table_judge_ladder=False,
        save_figures=False,
        quiet=True,
    )


def test_attested_tex_ligatures_recover_via_open_pdf_and_ship_clean_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_broken_ligature_pdf(tmp_path / "attested.pdf", include_clean_witness_font=True)
    with fitz.open(pdf) as raw_doc:
        raw_txt = raw_doc[0].get_text()
        assert count_unresolved_tex_ligatures(raw_txt) >= 4

    with open_pdf(pdf) as repaired_doc:
        rep_txt = repaired_doc[0].get_text()
        assert count_unresolved_tex_ligatures(rep_txt) == 0
        assert (
            "Banks earn profits from firms under inflation and different policy effects." in rep_txt
        )

    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: [])
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")
    res = UnifiedPipeline(_native_cfg()).process(pdf, tmp_path / "out_attested")
    assert res.status is DocumentStatus.SUCCESS
    assert (
        "Banks earn profits from firms under inflation and different policy effects."
        in res.markdown
    )


def test_unattested_tex_ligatures_never_ship_silent_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Differential pin: identical broken line without clean document witnesses must NOT
    ship silent ``SUCCESS``; ``encoding_hygiene_suspect`` marks the page/doc ``WARNING``
    under ``--native-only`` and requests OCR enhancement otherwise.
    """
    unattested = _make_broken_ligature_pdf(
        tmp_path / "unattested.pdf", include_clean_witness_font=False
    )
    attested = _make_broken_ligature_pdf(tmp_path / "control.pdf", include_clean_witness_font=True)
    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: [])
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")

    res_unattested = UnifiedPipeline(_native_cfg()).process(unattested, tmp_path / "out_unatt")
    res_attested = UnifiedPipeline(_native_cfg()).process(attested, tmp_path / "out_ctrl")

    unatt_sidecar = json.loads(
        next((tmp_path / "out_unatt").glob("*/pages/00001.json")).read_text()
    )
    ctrl_sidecar = json.loads(next((tmp_path / "out_ctrl").glob("*/pages/00001.json")).read_text())

    assert res_attested.status is DocumentStatus.SUCCESS
    assert ctrl_sidecar["status"] == "success"
    assert res_unattested.status is not DocumentStatus.SUCCESS
    assert res_unattested.audit_passed is False
    assert unatt_sidecar["status"] == "warning"
