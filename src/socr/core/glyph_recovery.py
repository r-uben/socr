"""Recover text from embedded symbol fonts that ship no ToUnicode map (#217).

## The failure

Some publisher PDFs (AER-era typesetting is the observed case) embed Type1 symbol
fonts with **no ``/ToUnicode`` CMap and an empty ``/Differences`` array**. A PDF
text extractor has nothing to decode with, so it hands back the raw byte as
Latin-1. The character the reader sees on the page and the character the text
layer yields are then completely different:

===========  ==================  ==================================================
byte shipped  the page prints     consequence
===========  ==================  ==================================================
``2``         ``−`` (minus)       ``-0.12`` extracts as ``20.12`` -- **sign flip**
``1``         ``+``               ``+0.4`` extracts as ``10.4``
``5``         ``=``
``~`` ``!``   ``(`` ``)``         standard-error brackets destroyed
``p``         ``π``               inflation reads as the letter p
``m``         ``μ``
===========  ==================  ==================================================

The sign flip is the dangerous one: a negative coefficient ships as a large
positive number, faithfully, under a SUCCESS status, with nothing flagged. That
is the exact "a wrong number is worse than a missing one" failure this repo
treats as unacceptable.

## The recovery

The map is not lost -- it is in the font program. Each embedded Type1 font carries
its own encoding vector (``dup <code> /<glyphname> put``) mapping character code
to *glyph name*. So:

    code --(embedded encoding vector)--> glyph name --(GLYPH_UNICODE)--> character

``repair_symbol_font_text`` reads that vector out of every embedded font that has
no ToUnicode, builds the CMap the publisher omitted, and writes it into the
in-memory document. Every downstream reader -- ``get_text("text")``,
``"words"``, ``"dict"``, ``"rawdict"``, table extraction, the benchmark scorer --
then returns correct text with no call-site changes.

## Why the table is a table

The glyph names follow Monotype's ``H<number>`` convention, which *looks*
arithmetic and is not. Within a single font ``H9253`` is gamma (number minus
8306) while ``H9004`` is Delta (minus 8088), and the tail of the Greek block
decodes to accented vowels that are not what the glyph draws. A formula would
silently invent characters, so every entry below was established by rendering the
glyph from the page and identifying it visually.

Entries were produced independently by three agents on different vendors and then
reconciled: 24 of 29 were unanimous; the rest are noted at their entry. Anything
not in this table is left untouched and reported, never guessed -- see
``GlyphRepairReport.unmapped_glyphs``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import fitz

logger = logging.getLogger(__name__)

# Verified glyph-name -> character. Keyed by glyph NAME, not by (font, code), so
# the table applies to any document embedding these fonts rather than only the
# one it was derived from.
#
# Provenance: rendered from
# 2000__romer_romer__federal_reserve_information_and_behaviour_of_interest_rates
# and identified visually by three independent agents (Claude / Gemini / Grok).
GLYPH_UNICODE: dict[str, str] = {
    # --- operators and delimiters (the sign-flip class) ---
    "H11001": "+",
    "H11002": "−",  # MINUS SIGN -- the #217 headline defect
    "H11005": "=",
    "H20849": "(",
    "H20850": ")",
    # --- uppercase Greek ---
    "H9004": "Δ",  # Delta -- note the offset differs from the H92xx block
    # --- lowercase Greek ---
    "H9251": "α",  # alpha
    "H9252": "β",  # beta
    "H9253": "γ",  # gamma
    "H9254": "δ",  # delta
    "H9257": "η",  # eta
    "H9258": "θ",  # theta
    "H9260": "κ",  # kappa
    "H9261": "λ",  # lambda
    "H9262": "μ",  # mu
    "H9263": "ν",  # nu
    "H9266": "π",  # pi
    "H9267": "ρ",  # rho
    "H9271": "υ",  # upsilon
    "H9274": "ψ",  # psi
    "H9275": "ω",  # omega
    # Reconciled 2/3, and both readings are the same letter in a different
    # variant form -- phi vs script phi, epsilon vs lunate epsilon. Arithmetic on
    # the glyph number decodes these two to accented vowels, which is not what
    # the glyph draws; the rendered form decided them.
    "H9278": "ϕ",  # phi symbol
    "H9280": "ϵ",  # lunate epsilon
    # --- combining marks ---
    "H6126": "̄",  # COMBINING MACRON (an overbar, e.g. a sample mean)
}

# Greek letters a PDF names in its own ``/Differences`` array under a name MuPDF does not
# decode. MathTime and its relatives name an upright capital with a trailing ``1``; the
# extractor hands back the raw code instead (a control byte, or ``!`` for a printed Xi).
#
# Provenance: every name was rendered from the 14-paper benchmark and from the papers
# library and identified by eye (``docs/log/2026-12-22_differences-greek-names.md``). None
# was decoded correctly anywhere in either.
#
# Large brackets and operators (``parenleftbig``, ``summationdisplay``) fail the same way
# and are left out ON PURPOSE: their garbled text is the signal that sends a page with
# displayed equations to a model (``_math_extension_garbled_count``, #1517). Repairing the
# characters would not repair the flattened layout, and would hide it.
DIFFERENCES_GREEK: dict[str, str] = {
    "Gamma1": "Γ",
    "Delta1": "Δ",
    "Theta1": "Θ",
    "Lambda1": "Λ",
    "Xi1": "Ξ",
    "Pi1": "Π",
    "Sigma1": "Σ",
    "Phi1": "Φ",
    "Psi1": "Ψ",
    "Omega1": "Ω",
    "kappa1": "ϰ",
}

# ``dup <code> /<glyphname> put`` -- the Type1 encoding-vector idiom.
_ENCODING_ENTRY = re.compile(r"dup\s+(\d+)\s*/([A-Za-z0-9._]+)\s+put")

# A ``/Differences`` array: numbers set the next code, names take consecutive codes.
_DIFFERENCES_TOKEN = re.compile(r"(\d+)(?=[\s/\]])|/([^\s/\[\]<>()]+)")

# The two ways a ToUnicode CMap maps codes, one by one and by range.
_BFCHAR_BLOCK = re.compile(r"beginbfchar(.*?)endbfchar", re.DOTALL)
_BFRANGE_BLOCK = re.compile(r"beginbfrange(.*?)endbfrange", re.DOTALL)
_BFCHAR_ENTRY = re.compile(r"<\s*([0-9A-Fa-f]+)\s*>\s*<[0-9A-Fa-f\s]*>")
_BFRANGE_ENTRY = re.compile(
    r"<\s*([0-9A-Fa-f]+)\s*>\s*<\s*([0-9A-Fa-f]+)\s*>\s*(?:<[^>]*>|\[[^\]]*\])"
)

# Glyph names that carry no text and need no mapping, so they are not reported as
# unmapped. ``.notdef`` is the Type1 placeholder for "no glyph".
_NON_TEXT_GLYPHS = frozenset({"space", ".notdef"})

# Monotype's symbol-font naming scheme (``H11002``, ``H9266``): the namespace of
# the broken class, whether or not GLYPH_UNICODE covers the particular glyph.
_MONOTYPE_SYMBOL_NAME = re.compile(r"H\d+")


@dataclass
class GlyphRepairReport:
    """What ``repair_symbol_font_text`` did, so it can be surfaced rather than magic.

    A repair silently changing extracted text would be its own failure mode: the
    numbers would improve and nobody could tell which pages were touched or
    whether anything was left broken.
    """

    repaired_fonts: list[str] = field(default_factory=list)
    mapped_glyph_count: int = 0
    #: Glyph names found in a repaired font that the table does not cover. These
    #: characters are left EXACTLY as the extractor produced them -- guessing a
    #: substitution would be fabrication -- and are reported so the page can be
    #: treated as suspect.
    unmapped_glyphs: list[str] = field(default_factory=list)
    #: font xref -> the CMap bytes attached to it. Kept so the same plan can be
    #: replayed onto a later, freshly-opened copy of the same file without
    #: re-deriving it: the derivation walks every page's text and is the
    #: expensive half, while replaying is a handful of object writes (#246).
    #: Object xrefs are a property of the file's bytes, so a plan is only valid
    #: for a file whose identity is unchanged -- see ``socr.core.pdf``.
    cmaps: dict[int, bytes] = field(default_factory=dict)
    #: font xref -> the CMap that REPLACES the font's own, which it contains in full plus the
    #: codes the publisher left out. Separate from ``cmaps`` because a replay must attach it
    #: to a font that already has a ToUnicode.
    completed_cmaps: dict[int, bytes] = field(default_factory=dict)

    @property
    def repaired(self) -> bool:
        return bool(self.repaired_fonts)

    @property
    def complete(self) -> bool:
        """True when every glyph in every repaired font was covered by the table."""
        return self.repaired and not self.unmapped_glyphs

    @property
    def needs_attention(self) -> bool:
        """True when some drawn glyph is still the wrong character.

        Deliberately independent of :attr:`repaired`. If *nothing* drawn is in
        the table, no CMap is attached and ``repaired`` is False -- yet that is
        the most corrupted document there is. Gating the alarm on "did we attach
        something" would keep the worst case silent.
        """
        return bool(self.unmapped_glyphs)


def _parse_type1_encoding(font_buffer: bytes) -> dict[int, str]:
    """Character code -> glyph name, read from an embedded Type1 font program."""
    try:
        text = font_buffer.decode("latin-1", "replace")
    except Exception:  # pragma: no cover - decode with 'replace' does not raise
        return {}
    return {int(code): name for code, name in _ENCODING_ENTRY.findall(text)}


def _is_affected_font(encoding: dict[int, str]) -> bool:
    """Whether this font is the broken class at all, from its glyph names alone.

    A font with no ToUnicode is NOT automatically broken. Plenty of ordinary text
    fonts ship without one and encode perfectly standard glyph names — ``A``,
    ``ampersand``, ``bracketleft``, ``Adieresis`` — which the extractor already
    decodes correctly through the standard encoding. Nothing there needs
    recovering and nothing there is at risk.

    Treating "absent from GLYPH_UNICODE" as "unrecoverable" conflated the two and
    was wrong twice over: it reported ~7% of an ordinary paper library as
    containing unrecoverable characters when those papers were fine, and because
    a document needing attention is never cached, it made every one of them
    rescan on every open (#246).

    The defect this module exists for is specific and recognisable: Monotype's
    ``H<number>`` symbol fonts, whose names mean nothing to a standard decoder. A
    font is affected iff at least one glyph it encodes carries such a name.
    Membership in GLYPH_UNICODE is deliberately NOT the test: a subsetted symbol
    font can draw only glyphs the table does not cover yet be exactly as
    corrupted, and gating on "can we recover something" would make the most
    corrupted document the quietest one. Such a font is repaired where the table
    allows and its drawn unknowns are reported, never silently skipped.
    """
    return any(_MONOTYPE_SYMBOL_NAME.fullmatch(name) for name in encoding.values())


def _build_tounicode_cmap(mapping: dict[int, str]) -> bytes:
    """Build the ``/ToUnicode`` CMap the publisher omitted.

    ``mapping`` is character code -> replacement text. Values are emitted as
    UTF-16BE, which is what the CMap ``bfchar`` format requires.
    """
    entries = "".join(
        f"<{code:02X}> <{''.join(f'{ord(c):04X}' for c in text)}>\n"
        for code, text in sorted(mapping.items())
    )
    return (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\nbegincmap\n"
        "/CMapName /SOCR-Recovered def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(mapping)} beginbfchar\n{entries}endbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\n"
        "end\nend"
    ).encode("latin-1")


def _used_codes_by_font(doc: fitz.Document) -> dict[str, set[int]]:
    """Base font name -> the character codes actually drawn on some page.

    A symbol font encodes far more glyphs than any one paper draws. Reporting an
    encoded-but-never-drawn glyph as unmapped would mark every document suspect
    forever, which is an alarm nobody can act on. Only glyphs that reach the page
    matter, so usage is measured before anything is rewritten.

    Called only when the document actually has a font missing its ToUnicode map,
    so a clean document pays nothing for this pass.
    """
    used: dict[str, set[int]] = {}
    for page_num in range(doc.page_count):
        try:
            blocks = doc[page_num].get_text("rawdict").get("blocks", [])
        except Exception as exc:
            logger.debug("[glyph] page %d rawdict failed: %s", page_num, exc)
            continue
        for block in blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    name = str(span.get("font", ""))
                    if not name:
                        continue
                    bucket = used.setdefault(name, set())
                    for char in span.get("chars", []):
                        text = char.get("c") or ""
                        if text:
                            bucket.add(ord(text[0]))
    return used


def _matches_font(subset_name: str, span_name: str) -> bool:
    """Whether a rawdict span font name refers to this font.

    ``get_page_fonts`` reports the subset-tagged name (``SRQIVV+Universal-Greek``)
    while rawdict spans report an untagged, sometimes truncated form
    (``Universal-GreekwithMathP``), so the two cannot be compared directly.
    """
    base = subset_name.split("+", 1)[-1]
    return base.startswith(span_name) or span_name.startswith(base)


def _font_has_tounicode(doc: fitz.Document, xref: int) -> bool:
    try:
        kind, _ = doc.xref_get_key(xref, "ToUnicode")
    except Exception:
        return True  # cannot tell -> do not touch it
    return kind != "null"


def _attach_cmap(doc: fitz.Document, font_xref: int, cmap: bytes) -> None:
    """Point *font_xref* at a new stream holding *cmap*."""
    stream_xref = doc.get_new_xref()
    doc.update_object(stream_xref, "<<>>")
    doc.update_stream(stream_xref, cmap)
    doc.xref_set_key(font_xref, "ToUnicode", f"{stream_xref} 0 R")


def _differences(doc: fitz.Document, xref: int) -> dict[int, str]:
    """Character code -> glyph name, from the font's ``/Encoding /Differences`` array."""
    kind, value = doc.xref_get_key(xref, "Encoding")
    if kind == "xref":
        kind, value = doc.xref_get_key(int(value.split()[0]), "Differences")
    elif kind == "dict":
        kind, value = doc.xref_get_key(xref, "Encoding/Differences")
    else:
        return {}
    if kind == "xref":
        value = doc.xref_object(int(value.split()[0]))
    elif kind != "array":
        return {}
    names: dict[int, str] = {}
    code = 0
    for number, name in _DIFFERENCES_TOKEN.findall(value):
        if number:
            code = int(number)
        else:
            names[code] = name
            code += 1
    return names


def _codes_in_cmap(cmap: str) -> set[int]:
    """The character codes a ``/ToUnicode`` CMap gives a text for."""
    codes: set[int] = set()
    for block in _BFCHAR_BLOCK.findall(cmap):
        codes.update(int(code, 16) for code in _BFCHAR_ENTRY.findall(block))
    for block in _BFRANGE_BLOCK.findall(cmap):
        for first, last in _BFRANGE_ENTRY.findall(block):
            codes.update(range(int(first, 16), int(last, 16) + 1))
    return codes


def _complete_cmap(own: bytes, mapping: dict[int, str]) -> bytes | None:
    """The font's *own* CMap with *mapping* added, or None when it has no end to add before."""
    head, end, tail = own.rpartition(b"endcmap")
    if not end:
        return None
    added = _build_tounicode_cmap(mapping)
    # The publisher's code range can start above the codes it left out, so the added block
    # brings its own range along. MuPDF decodes without it; the CMap format requires it.
    start, stop = added.index(b"1 begincodespacerange"), added.index(b"endcmap")
    return head + b"\n" + added[start:stop] + end + tail


def _decode_differences_greek(doc: fitz.Document, report: GlyphRepairReport) -> None:
    """Decode the ``DIFFERENCES_GREEK`` letters the publisher's own map does not cover.

    A code the publisher does map keeps the publisher's text. Adds no entry to
    ``unmapped_glyphs``: a name outside the table is no worse than before this pass.
    """
    seen: set[int] = set()
    for page_num in range(doc.page_count):
        try:
            page_fonts = doc.get_page_fonts(page_num, full=True)
        except Exception as exc:
            logger.debug("[glyph] page %d font list failed: %s", page_num, exc)
            continue
        for entry in page_fonts:
            xref, basefont = entry[0], str(entry[3])
            if xref in seen:
                continue
            seen.add(xref)
            try:
                mapping = {
                    code: DIFFERENCES_GREEK[name]
                    for code, name in _differences(doc, xref).items()
                    if name in DIFFERENCES_GREEK
                }
                if not mapping:
                    continue
                kind, value = doc.xref_get_key(xref, "ToUnicode")
                if kind == "null":
                    cmap = _build_tounicode_cmap(mapping)
                    _attach_cmap(doc, xref, cmap)
                    report.cmaps[xref] = cmap
                elif kind == "xref":
                    own = doc.xref_stream(int(value.split()[0])) or b""
                    covered = _codes_in_cmap(own.decode("latin-1"))
                    mapping = {c: text for c, text in mapping.items() if c not in covered}
                    completed = _complete_cmap(own, mapping) if mapping else None
                    if completed is None:
                        continue
                    _attach_cmap(doc, xref, completed)
                    report.completed_cmaps[xref] = completed
                else:
                    continue
            except Exception as exc:
                logger.warning("[glyph] %s: /Differences not decoded (%s)", basefont, exc)
                continue
            report.repaired_fonts.append(basefont)
            report.mapped_glyph_count += len(mapping)
            logger.info(
                "[glyph] %s: decoded %d Greek letter(s) named in /Differences",
                basefont,
                len(mapping),
            )


def replay_cmaps(doc: fitz.Document, cmaps: dict[int, bytes]) -> None:
    """Re-apply an already-derived plan to a freshly-opened copy of the file.

    Skips any font that already carries a ToUnicode, so replaying onto a
    document that was somehow repaired already cannot double-attach.
    """
    for font_xref, cmap in cmaps.items():
        try:
            if _font_has_tounicode(doc, font_xref):
                continue
            _attach_cmap(doc, font_xref, cmap)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[glyph] replay onto xref %d failed (%s)", font_xref, exc)


def replay_completed_cmaps(doc: fitz.Document, completed_cmaps: dict[int, bytes]) -> None:
    """Re-apply the maps that replace a font's own one (``completed_cmaps``).

    Each holds everything the font's own map did, so attaching it again changes nothing.
    Run after :func:`replay_cmaps`, in the order the repair built them.
    """
    for font_xref, cmap in completed_cmaps.items():
        try:
            _attach_cmap(doc, font_xref, cmap)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[glyph] replay onto xref %d failed (%s)", font_xref, exc)


def repair_symbol_font_text(doc: fitz.Document) -> GlyphRepairReport:
    """Give every embedded font that lacks a ToUnicode map the one it should have.

    Mutates *doc* in memory only; the file on disk is never written. Fonts that
    already carry a ToUnicode map keep every entry of it -- the publisher's own map wins.
    Only a Greek letter it leaves out (``DIFFERENCES_GREEK``) is added to it.

    Returns a :class:`GlyphRepairReport`. Callers must surface it: a page whose
    report is ``repaired`` but not ``complete`` still contains characters this
    module could not identify.
    """
    report = GlyphRepairReport()
    seen: set[int] = set()
    unmapped: set[str] = set()
    used_by_font: dict[str, set[int]] | None = None

    for page_num in range(doc.page_count):
        try:
            page_fonts = doc.get_page_fonts(page_num, full=True)
        except Exception as exc:
            logger.debug("[glyph] page %d font list failed: %s", page_num, exc)
            continue

        for entry in page_fonts:
            xref, basefont = entry[0], str(entry[3])
            if xref in seen:
                continue
            seen.add(xref)

            if _font_has_tounicode(doc, xref):
                continue
            try:
                _name, _ext, _type, buffer = doc.extract_font(xref)
            except Exception as exc:
                logger.debug("[glyph] %s: font not extractable (%s)", basefont, exc)
                continue
            if not buffer:
                continue

            encoding = _parse_type1_encoding(buffer)
            if not encoding:
                continue

            # Cheap gate, from glyph names only — no page text is read. An
            # ordinary font that merely lacks a ToUnicode is not this defect and
            # is neither repaired nor reported (#246).
            if not _is_affected_font(encoding):
                continue

            # Measured lazily and once: only a document that actually has a
            # broken font pays for the usage pass.
            if used_by_font is None:
                used_by_font = _used_codes_by_font(doc)
            drawn = {
                code
                for span_name, codes in used_by_font.items()
                if _matches_font(basefont, span_name)
                for code in codes
            }

            mapping: dict[int, str] = {}
            for code, glyph in encoding.items():
                if glyph in _NON_TEXT_GLYPHS:
                    continue
                replacement = GLYPH_UNICODE.get(glyph)
                if replacement is None:
                    # Only a glyph that reaches the page is a real gap. Encoded
                    # but never drawn is noise, and it is left unmapped either
                    # way -- guessing a substitution would be fabrication.
                    if code in drawn:
                        unmapped.add(glyph)
                    continue
                mapping[code] = replacement
            if not mapping:
                # Nothing in this font is recoverable. Not a repair -- but the
                # unmapped glyphs collected above are still reported, so the
                # most corrupted case is not the quietest one.
                continue

            try:
                cmap = _build_tounicode_cmap(mapping)
                _attach_cmap(doc, xref, cmap)
            except Exception as exc:
                logger.warning("[glyph] %s: could not attach ToUnicode (%s)", basefont, exc)
                continue

            report.repaired_fonts.append(basefont)
            report.mapped_glyph_count += len(mapping)
            report.cmaps[xref] = cmap
            logger.info(
                "[glyph] %s: recovered %d glyph(s) from the embedded encoding vector",
                basefont,
                len(mapping),
            )

    report.unmapped_glyphs = sorted(unmapped)
    # Last, so a map built above counts as the font's own and is completed, not replaced.
    _decode_differences_greek(doc, report)
    _decode_attested_tex_ligatures(doc, report)
    return report


_TEX_LIGATURE_CANDIDATES = ("ffi", "ffl", "fi", "fl", "ff")
_TEX_LIGATURE_SLOT_CHARS = frozenset(
    "\u00a2\u00a3\u00a4\u00a5\u00a6\u00a7\u00ab\u00bb\u00b6\u00b7\u00bf"
    "\u2020\u2021\u2026\u2039\u203a"
) | frozenset(chr(c) for c in range(0x0B, 0x10))
_TEX_LIGATURE_SLOT_CLASS = "".join(re.escape(c) for c in sorted(_TEX_LIGATURE_SLOT_CHARS))
_UNRESOLVED_TEX_LIGATURE_RE = re.compile(
    rf"[A-Za-z]+[{_TEX_LIGATURE_SLOT_CLASS}]\s?[a-z]+|(?<!\S)[{_TEX_LIGATURE_SLOT_CLASS}][a-z]{{2,}}"
)
_ATTESTABLE_LIGATURE_TOKEN_RE = re.compile(
    rf"[A-Za-z]+[{_TEX_LIGATURE_SLOT_CLASS}][a-z]+|(?<!\S)[{_TEX_LIGATURE_SLOT_CLASS}][a-z]{{1,}}"
)


def count_unresolved_tex_ligatures(text: str) -> int:
    """Count intra-word or word-initial TeX ligature slot glyphs remaining in *text*."""
    if not text or not any(ch in text for ch in _TEX_LIGATURE_SLOT_CHARS):
        return 0
    return len(_UNRESOLVED_TEX_LIGATURE_RE.findall(text))


def _char_to_single_byte_code(ch: str) -> int | None:
    try:
        raw = ch.encode("cp1252")
        return raw[0] if len(raw) == 1 else None
    except UnicodeEncodeError:
        return ord(ch) if ord(ch) < 0x100 else None


def _decode_attested_tex_ligatures(doc: fitz.Document, report: GlyphRepairReport) -> None:
    """Decode TeX ligature slots on ``ToUnicode``-free fonts when uniquely attested by the PDF.

    Embedded TrueType TeX fonts such as ``TTdcr10``/``TTdcbx10`` (Aoki, Munakata and Sudo 2019)
    omit ``/ToUnicode``, carry a format-3.0 ``post`` table with zero glyph names, and map
    ``fi``/``fl``/``ff`` to WinAnsi symbol bytes (``0x85`` ``…``, ``0x87`` ``‡``, ``0xA4`` ``¤``).
    When another font in the same PDF (title, abstract, headings, references) prints clean
    ASCII words that uniquely witness a 1-to-1 ``(font, byte) -> ligature`` mapping with zero
    competing candidates and zero standalone punctuation uses, attach a ``/ToUnicode`` CMap so
    every reader opened via ``open_pdf`` sees identical repaired words.
    """
    cand_xrefs: dict[int, str] = {}
    for page_num in range(doc.page_count):
        try:
            page_fonts = doc.get_page_fonts(page_num, full=True)
        except Exception:
            continue
        for entry in page_fonts:
            xref, basefont = entry[0], str(entry[3])
            if xref not in cand_xrefs and not _font_has_tounicode(doc, xref):
                cand_xrefs[xref] = basefont
    if not cand_xrefs:
        return

    page_texts: list[str] = []
    for page_num in range(doc.page_count):
        try:
            page_texts.append(doc[page_num].get_text())
        except Exception:
            page_texts.append("")
    full_text = "\n".join(page_texts)
    if not any(ch in full_text for ch in _TEX_LIGATURE_SLOT_CHARS):
        return
    if not _ATTESTABLE_LIGATURE_TOKEN_RE.search(full_text):
        return

    clean_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", full_text)}
    if not clean_words:
        return

    unique_bases = sorted(set(cand_xrefs.values()))
    tokens_by_base: dict[str, set[str]] = {b: set() for b in unique_bases}
    standalone_chars_by_base: dict[str, set[str]] = {b: set() for b in unique_bases}
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    for page_num, ptxt in enumerate(page_texts):
        if not any(ch in ptxt for ch in _TEX_LIGATURE_SLOT_CHARS):
            continue
        try:
            blocks = doc[page_num].get_text("dict", flags=flags).get("blocks", ())
        except Exception:
            continue
        for block in blocks:
            for line in block.get("lines", ()):
                for span in line.get("spans", ()):
                    stxt = str(span.get("text") or "")
                    if not any(ch in stxt for ch in _TEX_LIGATURE_SLOT_CHARS):
                        continue
                    sfont = str(span.get("font") or "")
                    for base in unique_bases:
                        if not _matches_font(base, sfont):
                            continue
                        for m in _ATTESTABLE_LIGATURE_TOKEN_RE.finditer(stxt):
                            tokens_by_base[base].add(m.group(0))
                        for raw_tok in stxt.split():
                            stripped_tok = raw_tok.strip(".,;:!?()[]\"'")
                            if stripped_tok in _TEX_LIGATURE_SLOT_CHARS:
                                standalone_chars_by_base[base].add(stripped_tok)

    mapping_by_base: dict[str, dict[int, str]] = {}
    for base, toks in tokens_by_base.items():
        if not toks:
            continue
        by_char: dict[str, set[str]] = {}
        for tok in toks:
            present = [ch for ch in _TEX_LIGATURE_SLOT_CHARS if ch in tok]
            if len(present) == 1:
                by_char.setdefault(present[0], set()).add(tok)
        claimed_ligs: set[str] = set()
        solved_codes: dict[int, str] = {}
        for ch, ch_toks in sorted(by_char.items()):
            if ch in standalone_chars_by_base[base]:
                continue
            code = _char_to_single_byte_code(ch)
            if code is None:
                continue
            hits_by_lig: dict[str, set[str]] = {}
            for lig in _TEX_LIGATURE_CANDIDATES:
                matched = {
                    tok.replace(ch, lig).lower()
                    for tok in ch_toks
                    if tok.replace(ch, lig).lower() in clean_words
                }
                if matched:
                    hits_by_lig[lig] = matched
            if len(hits_by_lig) != 1:
                continue
            lig, matched_words = next(iter(hits_by_lig.items()))
            if lig in claimed_ligs:
                continue
            if len(matched_words) >= 2 or any(len(w) >= 6 for w in matched_words):
                claimed_ligs.add(lig)
                solved_codes[code] = lig
        if solved_codes:
            mapping_by_base[base] = solved_codes

    for xref, basefont in cand_xrefs.items():
        mapping = mapping_by_base.get(basefont)
        if not mapping or _font_has_tounicode(doc, xref):
            continue
        try:
            cmap = _build_tounicode_cmap(mapping)
            _attach_cmap(doc, xref, cmap)
        except Exception as exc:
            logger.warning("[glyph] %s: could not attach TeX ligature CMap (%s)", basefont, exc)
            continue
        report.repaired_fonts.append(basefont)
        report.mapped_glyph_count += len(mapping)
        report.cmaps[xref] = cmap
        logger.info(
            "[glyph] %s: decoded %d document-attested TeX ligature(s)",
            basefont,
            len(mapping),
        )


#: #913: two spans count as the same size when their font sizes differ by at most this
#: many points. Measured on the #913 hit set (134 pages): a fake minus is typeset at the
#: size of the number it precedes, to the sub-point; a superscript 2 is smaller by whole
#: points, so this separates them without a ratio.
MINUS_AS_DIGIT_SIZE_TOLERANCE_PT = 0.5


def count_minus_as_digit_hits(page: fitz.Page) -> int:
    """Count places where a minus sign was extracted as the digit ``2`` (#913).

    #217 repairs a symbol font whose CMap it can rebuild. A font it cannot repair
    still hands back the raw byte, so ``-0.12`` ships as ``20.12`` under SUCCESS.
    Run this on the page AFTER that repair: it counts what is still wrong.

    A hit is a one-character span ``2`` followed, on the same line, by a span that
    starts with a digit (or ``.`` and a digit) in a DIFFERENT font at the same size
    (``MINUS_AS_DIGIT_SIZE_TOLERANCE_PT``). A real ``2`` is typeset in its number's
    own font and span; a mis-mapped minus is its own span, drawn from a symbol font.
    A superscript ``2`` is a smaller size and an ordinary ``2.5`` is one span.
    """
    hits = 0
    # The default flags also decode every image on the page (~16x the cost of the text
    # alone, measured on a 411-page book); spans are all that is read here.
    # Only the image flag is dropped. Dropping the others changes which glyphs come
    # back as "2" (measured: Orphanides p14 lost its hit without
    # TEXT_CID_FOR_UNKNOWN_UNICODE), so the detector must keep the measured extraction.
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            spans = line["spans"]
            for a, b in zip(spans, spans[1:]):
                if a["text"] != "2" or a["font"] == b["font"]:
                    continue
                if abs(a["size"] - b["size"]) > MINUS_AS_DIGIT_SIZE_TOLERANCE_PT:
                    continue
                nxt = b["text"].lstrip()
                if nxt[:1].isdigit() or (nxt[:1] == "." and nxt[1:2].isdigit()):
                    hits += 1
    return hits


#: #990: a C0 control character other than tab, newline and carriage return, before a digit
#: or ``.digit``, with at most one space between (10 of the 35 measured trusted-native hits
#: are ``<byte> <digit>``: a copyright sign before a year, a binary minus set with thin
#: spacing; without the space they are missed). ``\d`` is any Unicode decimal digit, as in
#: the measurement: a page of mis-decoded Indic digits (Ramey p80) is missed by ``[0-9]``.
#: Those three are layout whitespace; every other C0 code in a text layer is a glyph the
#: extractor could not decode. Measured on the trusted-native
#: population: it stands for a minus sign (``\x01``/``\x02``/``\x04``) and for other symbols
#: (copyright, alpha, sigma, brackets). The same code means different glyphs in different
#: documents, so it cannot be mapped to a minus; the page has to be read by a model.
_CONTROL_BYTE_BEFORE_DIGIT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f] ?\.?\d")


def count_control_byte_before_digit_hits(text: str) -> int:
    """Count control characters sitting directly before a number in native text (#990).

    Run on the page text AFTER #217's repair: it counts what is still wrong. A control
    byte not followed by a digit (optionally after one space), or a tab/newline/CR before
    one, is not a hit.
    """
    return len(_CONTROL_BYTE_BEFORE_DIGIT.findall(text))
