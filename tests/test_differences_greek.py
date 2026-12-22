"""Greek letters named only in a font's ``/Differences`` array, and the check that uses them."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

import socr
from socr.core.glyph_recovery import DIFFERENCES_GREEK, repair_symbol_font_text
from socr.core.pdf import open_pdf, reset_repair_cache
from socr.math.verify_math import audit_page_math_against_native, rejects_reading

#: As in Gertler, Kiyotaki and Prestipino (2020): the range starts above code 2, and the map
#: skips the capitals and the script kappa.
_OWN_MAP = """/CIDInit /ProcSet findresource begin 12 dict begin begincmap
/CMapName /Own def /CMapType 2 def
1 begincodespacerange <03> <7a> endcodespacerange
2 beginbfchar
<03> <03B4>
<41> <0041>
endbfchar
1 beginbfrange
<05> <07> <0051>
endbfrange
endcmap CMapName currentdict /CMap defineresource pop end end"""

_NAMES = "/Differences [2 /Gamma1 /delta /Lambda1 /Omega1 23 /kappa1 33 /Xi1 /parenleftbig]"


def _pdf(codes: bytes, *, own_map: str | None = _OWN_MAP, encoding: str = "dict") -> fitz.Document:
    """One line drawn with *codes* in a font that names its glyphs in ``/Differences``."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A", fontname="helv")
    font = page.get_fonts()[0][0]
    body = f"<< /Type /Encoding {_NAMES} >>"
    if encoding == "indirect array":
        array = doc.get_new_xref()
        doc.update_object(array, _NAMES.removeprefix("/Differences "))
        body = f"<< /Type /Encoding /Differences {array} 0 R >>"
    if encoding == "indirect dict":
        xref = doc.get_new_xref()
        doc.update_object(xref, body)
        body = f"{xref} 0 R"
    doc.xref_set_key(font, "Encoding", body)
    if own_map is not None:
        stream = doc.get_new_xref()
        doc.update_object(stream, "<<>>")
        doc.update_stream(stream, own_map.encode("latin-1"))
        doc.xref_set_key(font, "ToUnicode", f"{stream} 0 R")
    content = f"BT /helv 12 Tf 72 700 Td <{codes.hex()}> Tj ET".encode()
    doc.update_stream(page.get_contents()[0], content)
    return fitz.open("pdf", doc.tobytes())


def _text(doc: fitz.Document) -> str:
    return doc[0].get_text().strip("\n")


def test_loaded_source_is_this_checkout() -> None:
    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("encoding", ["dict", "indirect dict", "indirect array"])
def test_letters_the_own_map_leaves_out_are_decoded(encoding) -> None:
    codes = b"A\x02A\x04A\x17A!"
    before = _text(_pdf(codes, encoding=encoding))
    assert not set(before) & set("ΓΛϰΞ"), "the fixture no longer shows the defect"
    doc = _pdf(codes, encoding=encoding)
    report = repair_symbol_font_text(doc)
    assert _text(doc) == "AΓAΛAϰAΞ"
    assert report.repaired and not report.needs_attention
    (completed,) = report.completed_cmaps.values()
    assert b"<00> <FF>" in completed, "code 2 lies outside the font's own <03> <7a> range"


def test_the_publishers_own_entries_win() -> None:
    """Code 5 is named Omega1, but the font's own range maps it."""
    doc = _pdf(b"A\x03\x05A\x02")
    repair_symbol_font_text(doc)
    assert _text(doc) == "AδQAΓ"


def test_a_font_with_no_map_is_decoded_from_its_names() -> None:
    doc = _pdf(b"A\x02\x03A", own_map=None)
    repair_symbol_font_text(doc)
    assert _text(doc) == "AΓδA"


def test_big_brackets_keep_the_garble_that_routes_the_page() -> None:
    codes = b'A"A'
    before = _text(_pdf(codes))
    doc = _pdf(codes + b"\x02")
    repair_symbol_font_text(doc)
    assert _text(doc) == before + "Γ"


@pytest.mark.parametrize("own_map", ["not a map", _OWN_MAP.replace("endcmap", "")])
def test_a_map_with_no_end_is_left_alone(own_map) -> None:
    before = _text(_pdf(b"A\x02A", own_map=own_map))
    doc = _pdf(b"A\x02A", own_map=own_map)
    assert not repair_symbol_font_text(doc).repaired
    assert _text(doc) == before


def test_a_later_open_replays_the_same_letters(tmp_path, monkeypatch) -> None:
    path = tmp_path / "paper.pdf"
    path.write_bytes(_pdf(b"A\x02A\x17").tobytes())
    reset_repair_cache()
    first = _text(open_pdf(path))

    def _no_second_scan(_doc):
        raise AssertionError("the plan was derived twice")

    monkeypatch.setattr("socr.core.pdf.repair_symbol_font_text", _no_second_scan)
    assert _text(open_pdf(path)) == first == "AΓAϰ"


def test_every_letter_belongs_to_a_family_the_math_check_knows() -> None:
    for name, char in DIFFERENCES_GREEK.items():
        (family,) = audit_page_math_against_native("no symbols", char).missing_greek
        assert name.removesuffix("1") == family


@pytest.mark.parametrize(
    ("native", "reading", "refused"),
    [
        ("p = ω·ϰ", r"p = \omega \cdot x", True),
        ("(1−ϰ)G", r"(1-\chi)G", True),
        ("(1−ϰ)G", r"(1-\kappa)G", False),
        ("a κ b", "a k b", False),  # a plain kappa may be a k
        ("Δ3 log Y", r"3 \log Y", True),
        ("Δ3 log Y", "∆3 log Y", False),
        ("Δ3 log Y", r"\triangle_3 \log Y", False),
        ("Σ x", r"\sum x", False),
        ("Π x", r"\prod x", False),
        ("Σ x", r"\summary x", True),
        ("Ω x", "\u2126 x", False),
    ],
)
def test_what_a_lone_missing_letter_refuses(native, reading, refused) -> None:
    audit = audit_page_math_against_native(reading, native)
    assert rejects_reading(audit, native) is refused


def test_a_monotype_symbol_font_keeps_its_own_repair() -> None:
    """The minus repair (#217) builds a map; the Greek letters are added to it afterwards."""
    from test_glyph_recovery import StubDoc

    class _Doc(StubDoc):
        def xref_get_key(self, xref, key):
            if key == "Encoding":
                return ("dict", "<<>>")
            if key == "Encoding/Differences":
                return ("array", "[ 2 /Delta1 ]")
            if key == "ToUnicode" and xref in self.activated:
                return ("xref", f"{self.activated[xref]} 0 R")
            return super().xref_get_key(xref, key)

        def xref_stream(self, xref):
            return self.attached[xref]

    font = (212, "pfa", "Type1", "ABCDEF+Universal-GreekwithMathPi", "F1", "")
    doc = _Doc(fonts=[font], chars_by_font={"Universal-GreekwithMathP": "2\x02"})
    repair_symbol_font_text(doc)
    final = StubDoc._cmap_entries(doc.attached[doc.activated[212]])
    assert (final[0x32], final[0x02]) == ("−", "Δ")
