"""TeX OT1 spacing-accent composition for born-digital layers and VLM Markdown.

TeX OT1 fonts print accented prose names as a spacing diacritic beside a base
letter (``Gal´ı`` for ``Galí``, ``Jord`a`` for ``Jordà``, ``Zakrajˇsek`` for
``Zakrajšek``, ``Espa˜na`` for ``España``, ``Demirg¨uc¸-Kunt`` for
``Demirgüç-Kunt``).

Deliberately excludes ``¯`` (U+00AF macron) and ``ˆ`` (U+02C6 circumflex) so
math steady-state overbars (``¯rk``, ``¯i``) and math hats (``ˆR``, ``ˆı``) are
never folded into prose letters. Composition also requires NFC to collapse the
pair into a single precomposed Unicode letter (``len(nfc) == 1``), structurally
excluding math variables lacking precomposed forms (``˜p``, ``˜w``).
"""

from __future__ import annotations

import re
import unicodedata

_OT1_PREFIX_COMBINING: dict[str, str] = {
    "\u00b4": "\u0301",  # ´ acute
    "\u0060": "\u0300",  # ` grave
    "\u00a8": "\u0308",  # ¨ diaeresis
    "\u02dc": "\u0303",  # ˜ small tilde
    "\u02c7": "\u030c",  # ˇ caron
    "\u02da": "\u030a",  # ˚ ring above
}
_OT1_PREFIX_RE = re.compile(r"([\u00b4\u0060\u00a8\u02dc\u02c7\u02da])([A-Za-z\u0131\u0237])")
_OT1_CEDILLA_AFTER_RE = re.compile(r"([A-Za-z])\u00b8")
_OT1_CEDILLA_BEFORE_RE = re.compile(r"\u00b8([A-Za-z])")
_PROTECTED_MD_SPANS_RE = re.compile(
    r"(```[\s\S]*?```|(?<![A-Za-z])`[^`\n]+`|\$\$[\s\S]*?\$\$|(?<!\$)\$(?!\$)[^$\n]+\$(?!\$))"
)


def _compose_ot1_segment(text: str) -> str:
    if not text:
        return text

    def _sub_cedilla(m: re.Match[str]) -> str:
        nfc = unicodedata.normalize("NFC", m.group(1) + "\u0327")
        return nfc if len(nfc) == 1 else m.group(0)

    def _sub_prefix(m: re.Match[str]) -> str:
        diac, letter = m.group(1), m.group(2)
        if diac == "`":
            start, end = m.start(), m.end()
            prev_is_alpha = start > 0 and text[start - 1].isalpha()
            if not prev_is_alpha:
                tail = text[end : end + 25].split("\n", 1)[0]
                if "`" in tail or "'" in tail:
                    return m.group(0)
        base = "i" if letter == "\u0131" else ("j" if letter == "\u0237" else letter)
        nfc = unicodedata.normalize("NFC", base + _OT1_PREFIX_COMBINING[diac])
        return nfc if len(nfc) == 1 else m.group(0)

    out = _OT1_CEDILLA_AFTER_RE.sub(_sub_cedilla, text)
    out = _OT1_CEDILLA_BEFORE_RE.sub(_sub_cedilla, out)
    return _OT1_PREFIX_RE.sub(_sub_prefix, out)


def compose_tex_spacing_accents(text: str, *, markdown: bool = False) -> str:
    """Compose TeX OT1 spacing accents with their base letter outside code/math spans."""
    if not text:
        return text
    if not any(ch in text for ch in "\u00b4\u0060\u00a8\u02dc\u02c7\u02da\u00b8"):
        return text
    if not markdown:
        return _compose_ot1_segment(text)
    parts = _PROTECTED_MD_SPANS_RE.split(text)
    return "".join(
        part if idx % 2 == 1 else _compose_ot1_segment(part) for idx, part in enumerate(parts)
    )
