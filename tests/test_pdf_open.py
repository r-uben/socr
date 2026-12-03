"""Every reader must open a PDF the same way, or the lanes disagree (#244).

#217 repairs the missing ToUnicode map on the ``fitz.Document`` object it is
handed. socr opens the same file in ~30 places, so wiring the repair into only
some of them leaves the native lane reading ``−0.12`` while table extraction,
opening its own handle, still reads ``20.12`` from the same page.

Hermetic: no corpus (copyrighted, public repo), no network, no provider.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import socr.core.pdf as pdf_module
from socr.core.glyph_recovery import GlyphRepairReport
from socr.core.pdf import apply_glyph_recovery, open_pdf, reset_repair_cache

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "socr"

# Modules that legitimately still call fitz.open directly, with the reason.
# ``fitz.open()`` with no argument creates a NEW EMPTY document and is never a
# read of an existing file, so it is excluded structurally rather than by name.
RAW_OPEN_ALLOWED = {
    # Splits a PDF into page ranges by copying pages. Byte-level, no text read.
    "core/chunker.py",
    # The helper itself.
    "core/pdf.py",
}


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_repair_cache()
    yield
    reset_repair_cache()


class TestSingleEntryPoint:
    """The boundary, enforced structurally rather than by convention."""

    def test_no_module_opens_a_pdf_file_outside_the_helper(self):
        offenders = []
        for path in SRC.rglob("*.py"):
            rel = path.relative_to(SRC).as_posix()
            if rel in RAW_OPEN_ALLOWED:
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not (
                    isinstance(func, ast.Attribute)
                    and func.attr == "open"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "fitz"
                ):
                    continue
                if not node.args:
                    continue  # fitz.open() -> a new empty document, not a read
                offenders.append(f"{rel}:{node.lineno}")
        assert not offenders, (
            "these open a PDF file outside socr.core.pdf.open_pdf, so they read "
            "unrepaired text and will disagree with the native lane:\n  " + "\n  ".join(offenders)
        )

    def test_the_allowlist_names_files_that_exist(self):
        """A stale allowlist entry would silently widen the boundary."""
        missing = [rel for rel in RAW_OPEN_ALLOWED if not (SRC / rel).exists()]
        assert not missing


class TestRepairCache:
    def test_clean_file_is_scanned_once(self, tmp_path, monkeypatch):
        calls = []

        def fake_repair(doc):
            calls.append(doc)
            return GlyphRepairReport()

        monkeypatch.setattr(pdf_module, "repair_symbol_font_text", fake_repair)
        target = tmp_path / "clean.pdf"
        target.write_bytes(b"%PDF-1.4\n")

        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)

        assert len(calls) == 1, "a clean file was rescanned on every open"

    def test_affected_file_is_derived_once_but_applied_every_time(self, tmp_path, monkeypatch):
        """The two halves are separable, and conflating them was the #246 defect.

        DERIVING the plan walks every page's text and is expensive. APPLYING it
        is a few object writes and must happen on every open, because each open
        is a fresh Document that has not been touched. Caching only the "clean"
        answer meant an affected document re-derived on every open, and the
        agentic loop opens each document several times per page.
        """
        derived, replayed = [], []

        def fake_repair(doc):
            derived.append(doc)
            return GlyphRepairReport(repaired_fonts=["F"], mapped_glyph_count=3, cmaps={7: b"CMAP"})

        monkeypatch.setattr(pdf_module, "repair_symbol_font_text", fake_repair)
        monkeypatch.setattr(pdf_module, "replay_cmaps", lambda doc, cmaps: replayed.append(cmaps))
        target = tmp_path / "affected.pdf"
        target.write_bytes(b"%PDF-1.4\n")

        first = apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)

        assert len(derived) == 1, "the expensive derivation was repeated"
        assert replayed == [{7: b"CMAP"}, {7: b"CMAP"}], "later opens went unrepaired"
        assert first.repaired

    def test_a_modified_affected_file_is_rederived(self, tmp_path, monkeypatch):
        """A cached plan holds object xrefs, so it is only valid for the same bytes."""
        derived = []
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (derived.append(doc), GlyphRepairReport(repaired_fonts=["F"]))[1],
        )
        monkeypatch.setattr(pdf_module, "replay_cmaps", lambda doc, cmaps: None)
        target = tmp_path / "affected.pdf"
        target.write_bytes(b"%PDF-1.4\n")
        apply_glyph_recovery(object(), target)

        target.write_bytes(b"%PDF-1.4\n% different bytes\n")
        apply_glyph_recovery(object(), target)

        assert len(derived) == 2

    def test_a_file_needing_attention_is_not_cached_as_clean(self, tmp_path, monkeypatch):
        """Nothing repaired but glyphs unmapped is the worst case, not a clean one."""
        calls = []

        def fake_repair(doc):
            calls.append(doc)
            return GlyphRepairReport(unmapped_glyphs=["H99999"])

        monkeypatch.setattr(pdf_module, "repair_symbol_font_text", fake_repair)
        target = tmp_path / "unmapped.pdf"
        target.write_bytes(b"%PDF-1.4\n")

        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)

        assert len(calls) == 2

    def test_a_modified_file_is_rescanned(self, tmp_path, monkeypatch):
        """Cache identity includes size, so an edited file is not stale-clean."""
        calls = []
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (calls.append(doc), GlyphRepairReport())[1],
        )
        target = tmp_path / "edited.pdf"
        target.write_bytes(b"%PDF-1.4\n")
        apply_glyph_recovery(object(), target)

        target.write_bytes(b"%PDF-1.4\n% now longer\n")
        apply_glyph_recovery(object(), target)

        assert len(calls) == 2

    def test_a_failing_repair_does_not_raise(self, tmp_path, monkeypatch):
        """A document that cannot be repaired must still be readable."""
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        target = tmp_path / "bad.pdf"
        target.write_bytes(b"%PDF-1.4\n")

        report = apply_glyph_recovery(object(), target)
        assert not report.repaired

    def test_a_failing_repair_is_not_cached_as_clean(self, tmp_path, monkeypatch):
        """A failure is not evidence the file is fine."""
        calls = []

        def boom(doc):
            calls.append(doc)
            raise RuntimeError("boom")

        monkeypatch.setattr(pdf_module, "repair_symbol_font_text", boom)
        target = tmp_path / "bad.pdf"
        target.write_bytes(b"%PDF-1.4\n")

        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)

        assert len(calls) == 2

    def test_a_missing_file_is_not_cached(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (calls.append(doc), GlyphRepairReport())[1],
        )
        target = tmp_path / "gone.pdf"

        apply_glyph_recovery(object(), target)
        apply_glyph_recovery(object(), target)

        assert len(calls) == 2


class TestOpenPdf:
    def test_repair_can_be_skipped(self, tmp_path, monkeypatch):
        """Image-only and page-split paths should not pay for a font scan."""
        calls = []
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (calls.append(doc), GlyphRepairReport())[1],
        )
        monkeypatch.setattr(pdf_module.fitz, "open", lambda path: object())

        open_pdf(tmp_path / "x.pdf", repair=False)
        assert calls == []

    def test_repair_is_the_default(self, tmp_path, monkeypatch):
        """A caller who does not think about it must get the safe behaviour."""
        calls = []
        monkeypatch.setattr(
            pdf_module,
            "repair_symbol_font_text",
            lambda doc: (calls.append(doc), GlyphRepairReport())[1],
        )
        monkeypatch.setattr(pdf_module.fitz, "open", lambda path: object())

        open_pdf(tmp_path / "x.pdf")
        assert len(calls) == 1

    def test_open_pdf_preserves_struct_tree_actual_text_on_normal_tagged_pdf(
        self, tmp_path, monkeypatch
    ):
        """Normal tagged PDFs below the MCID threshold must keep /StructTreeRoot
        intact so MuPDF preserves /StructElem /ActualText overrides (such as a
        minus sign encoded over a symbol glyph)."""
        import fitz

        pdf_path = tmp_path / "normal_tagged.pdf"
        with fitz.open() as src:
            page = src.new_page()
            # Minimal tagged page whose /StructElem maps MCID 0 ("X") -> ActualText "-1.5".
            page_xref = page.xref
            font_xref = src.get_new_xref()
            src.update_object(font_xref, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
            src.xref_set_key(page_xref, "Resources", f"<< /Font << /F1 {font_xref} 0 R >> >>")
            content_xref = src.get_new_xref()
            src.update_object(content_xref, "<< >>")
            src.update_stream(
                content_xref, b"/Span <</MCID 0>> BDC BT /F1 12 Tf 72 720 Td (X) Tj ET EMC\n"
            )
            src.xref_set_key(page_xref, "Contents", f"{content_xref} 0 R")
            src.xref_set_key(page_xref, "StructParents", "0")

            elem_xref = src.get_new_xref()
            parent_tree_xref = src.get_new_xref()
            struct_xref = src.get_new_xref()
            src.update_object(
                elem_xref,
                f"<< /Type /StructElem /S /Span /P {struct_xref} 0 R "
                f"/Pg {page_xref} 0 R /K 0 /ActualText (-1.5) >>",
            )
            src.update_object(parent_tree_xref, f"<< /Nums [ 0 [ {elem_xref} 0 R ] ] >>")
            src.update_object(
                struct_xref,
                f"<< /Type /StructTreeRoot /K [ {elem_xref} 0 R ] "
                f"/ParentTree {parent_tree_xref} 0 R >>",
            )
            src.xref_set_key(src.pdf_catalog(), "StructTreeRoot", f"{struct_xref} 0 R")
            src.save(pdf_path)

        scan_calls = 0
        orig_scan = pdf_module._first_page_exceeding_mcid_threshold

        def spy_scan(doc, threshold):
            nonlocal scan_calls
            scan_calls += 1
            return orig_scan(doc, threshold)

        monkeypatch.setattr(pdf_module, "_first_page_exceeding_mcid_threshold", spy_scan)

        with open_pdf(pdf_path, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "xref"
            assert doc[0].get_text("text").strip() == "-1.5"

        # Second open uses the negative cache instead of rescanning every page stream.
        with open_pdf(pdf_path, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "xref"
            assert doc[0].get_text("text").strip() == "-1.5"
        assert scan_calls == 1

    def test_open_pdf_strips_struct_tree_when_mcid_threshold_exceeded(
        self, tmp_path, monkeypatch, caplog
    ):
        """MuPDF walks /StructTreeRoot quadratically on pages with thousands of
        /MCID tags. When a page reaches _MCID_HANG_THRESHOLD, open_pdf must clear
        /StructTreeRoot in memory (for both repair=True before glyph recovery runs
        and repair=False for rendering), cache the decision per file identity, and
        leave the source PDF bytes on disk untouched."""
        import logging

        import fitz

        pdf_path = tmp_path / "dense_mcid_tagged.pdf"
        with fitz.open() as src:
            page = src.new_page()
            page.insert_text((72, 72), "Quarterly inflation 2.4 percent.")
            # Append a content stream carrying _MCID_HANG_THRESHOLD marked-content tags.
            mcid_stream = b"".join(
                f"/P <</MCID {i}>> BDC EMC\n".encode("ascii")
                for i in range(pdf_module._MCID_HANG_THRESHOLD)
            )
            extra_xref = src.get_new_xref()
            src.update_object(extra_xref, "<< >>")
            src.update_stream(extra_xref, mcid_stream)
            orig_type, orig_val = src.xref_get_key(page.xref, "Contents")
            inner = orig_val.strip()[1:-1].strip() if orig_type == "array" else orig_val.strip()
            src.xref_set_key(page.xref, "Contents", f"[ {inner} {extra_xref} 0 R ]")
            struct_xref = src.get_new_xref()
            src.update_object(struct_xref, "<< /Type /StructTreeRoot >>")
            src.xref_set_key(src.pdf_catalog(), "StructTreeRoot", f"{struct_xref} 0 R")
            src.save(pdf_path)

        before_bytes = pdf_path.read_bytes()
        with fitz.open(pdf_path) as raw_doc:
            assert raw_doc.xref_get_key(raw_doc.pdf_catalog(), "StructTreeRoot")[0] == "xref"

        scan_calls = 0
        orig_scan = pdf_module._first_page_exceeding_mcid_threshold

        def spy_scan(doc, threshold):
            nonlocal scan_calls
            scan_calls += 1
            return orig_scan(doc, threshold)

        monkeypatch.setattr(pdf_module, "_first_page_exceeding_mcid_threshold", spy_scan)

        # 1. repair=True: /StructTreeRoot must ALREADY be cleared before glyph recovery runs.
        seen_during_repair: list[tuple[str, str]] = []

        def spy_repair(doc):
            seen_during_repair.append(doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot"))
            return GlyphRepairReport()

        monkeypatch.setattr(pdf_module, "repair_symbol_font_text", spy_repair)
        with caplog.at_level(logging.WARNING, logger="socr.core.pdf"):
            with open_pdf(pdf_path, repair=True) as doc:
                assert seen_during_repair == [("null", "null")]
                assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "null"
                assert "Quarterly inflation 2.4 percent." in doc[0].get_text("text")
                assert doc[0].get_pixmap(dpi=72).width > 0
        assert any("dropping /StructTreeRoot in memory" in rec.message for rec in caplog.records)

        # 2. repair=False (rendering / rasterisation) reuses the cached decision and still strips.
        with open_pdf(pdf_path, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "null"
            assert doc[0].get_pixmap(dpi=72).width > 0
        assert scan_calls == 1

        # 3. Source file on disk is untouched.
        assert pdf_path.read_bytes() == before_bytes
        with fitz.open(pdf_path) as raw_doc:
            assert raw_doc.xref_get_key(raw_doc.pdf_catalog(), "StructTreeRoot")[0] == "xref"

    def test_open_pdf_ignores_literal_mcid_strings_and_strips_dense_form_xobject(self, tmp_path):
        """Literal ``/MCID`` text strings must not trip the gate, while dense
        ``<< /MCID N >> BDC`` blocks inside a Form XObject (``/Fm0 Do``) must."""
        import fitz

        # 1. Tagged PDF with >threshold literal "/MCID" strings inside PDF text operators:
        #    must NOT strip /StructTreeRoot (and must keep /StructElem /ActualText).
        literal_pdf = tmp_path / "literal_mcid.pdf"
        with fitz.open() as src:
            page = src.new_page()
            page_xref = page.xref
            font_xref = src.get_new_xref()
            src.update_object(font_xref, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
            src.xref_set_key(page_xref, "Resources", f"<< /Font << /F1 {font_xref} 0 R >> >>")
            literals = b" ".join(b"/MCID" for _ in range(pdf_module._MCID_HANG_THRESHOLD + 50))
            content_xref = src.get_new_xref()
            src.update_object(content_xref, "<< >>")
            src.update_stream(
                content_xref,
                b"/Span <</MCID 0>> BDC BT /F1 12 Tf 72 720 Td (X) Tj ET EMC\n"
                b"BT /F1 6 Tf 72 680 Td (" + literals + b") Tj ET\n",
            )
            src.xref_set_key(page_xref, "Contents", f"{content_xref} 0 R")
            src.xref_set_key(page_xref, "StructParents", "0")
            elem_xref = src.get_new_xref()
            parent_tree_xref = src.get_new_xref()
            struct_xref = src.get_new_xref()
            src.update_object(
                elem_xref,
                f"<< /Type /StructElem /S /Span /P {struct_xref} 0 R "
                f"/Pg {page_xref} 0 R /K 0 /ActualText (-1.5) >>",
            )
            src.update_object(parent_tree_xref, f"<< /Nums [ 0 [ {elem_xref} 0 R ] ] >>")
            src.update_object(
                struct_xref,
                f"<< /Type /StructTreeRoot /K [ {elem_xref} 0 R ] "
                f"/ParentTree {parent_tree_xref} 0 R >>",
            )
            src.xref_set_key(src.pdf_catalog(), "StructTreeRoot", f"{struct_xref} 0 R")
            src.save(literal_pdf)

        with open_pdf(literal_pdf, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "xref"
            assert "-1.5" in doc[0].get_text("text")

        # 2. Tagged PDF where all _MCID_HANG_THRESHOLD marked-content blocks live inside
        #    a referenced Form XObject (/Fm0 Do), with 0 inline /MCIDs in page /Contents.
        xobj_pdf = tmp_path / "xobj_mcid.pdf"
        with fitz.open() as src:
            page = src.new_page()
            page_xref = page.xref
            xobj_xref = src.get_new_xref()
            src.update_object(
                xobj_xref,
                "<< /Type /XObject /Subtype /Form /BBox [ 0 0 100 100 ] /Resources << >> >>",
            )
            mcid_stream = b"".join(
                f"/P <</MCID {i}>> BDC EMC\n".encode("ascii")
                for i in range(pdf_module._MCID_HANG_THRESHOLD)
            )
            src.update_stream(xobj_xref, mcid_stream)
            src.xref_set_key(page_xref, "Resources", f"<< /XObject << /Fm0 {xobj_xref} 0 R >> >>")
            content_xref = src.get_new_xref()
            src.update_object(content_xref, "<< >>")
            src.update_stream(content_xref, b"q /Fm0 Do Q\n")
            src.xref_set_key(page_xref, "Contents", f"{content_xref} 0 R")
            struct_xref = src.get_new_xref()
            src.update_object(struct_xref, "<< /Type /StructTreeRoot >>")
            src.xref_set_key(src.pdf_catalog(), "StructTreeRoot", f"{struct_xref} 0 R")
            src.save(xobj_pdf)

        with open_pdf(xobj_pdf, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "null"

        # 3. Tagged PDF whose BDC property dicts carry PDF hex strings (e.g.
        #    /ActualText <FEFF2212>) must still be counted and stripped above threshold.
        hex_pdf = tmp_path / "hex_actualtext_mcid.pdf"
        with fitz.open() as src:
            page = src.new_page()
            mcid_hex_stream = b"".join(
                f"/Span <</MCID {i} /ActualText <FEFF2212>>> BDC EMC\n".encode("ascii")
                for i in range(pdf_module._MCID_HANG_THRESHOLD)
            )
            content_xref = src.get_new_xref()
            src.update_object(content_xref, "<< >>")
            src.update_stream(content_xref, mcid_hex_stream)
            src.xref_set_key(page.xref, "Contents", f"{content_xref} 0 R")
            struct_xref = src.get_new_xref()
            src.update_object(struct_xref, "<< /Type /StructTreeRoot >>")
            src.xref_set_key(src.pdf_catalog(), "StructTreeRoot", f"{struct_xref} 0 R")
            src.save(hex_pdf)

        with open_pdf(hex_pdf, repair=False) as doc:
            assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[0] == "null"

    def test_open_pdf_tolerates_untagged_and_damaged_catalog(self, tmp_path, monkeypatch, caplog):
        """Untagged PDFs and handles with unreadable catalogs still open cleanly."""
        import logging

        import fitz

        pdf_path = tmp_path / "untagged.pdf"
        with fitz.open() as src:
            src.new_page().insert_text((72, 72), "Plain untagged page.")
            src.save(pdf_path)

        with open_pdf(pdf_path, repair=False) as doc:
            assert "Plain untagged page." in doc[0].get_text("text")

        class _BrokenCatalogDoc:
            is_pdf = True

            def pdf_catalog(self):
                raise RuntimeError("corrupt catalog")

        monkeypatch.setattr(pdf_module.fitz, "open", lambda path: _BrokenCatalogDoc())
        with caplog.at_level(logging.DEBUG, logger="socr.core.pdf"):
            doc = open_pdf(pdf_path, repair=False)
        assert isinstance(doc, _BrokenCatalogDoc)
        assert any("corrupt catalog" in rec.message for rec in caplog.records)
