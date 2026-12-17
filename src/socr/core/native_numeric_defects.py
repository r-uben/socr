"""Detect page-local defects that make native numeric text unsafe to trust."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import hypot
from typing import Any


@dataclass(frozen=True)
class NativeNumericDefect:
    code: str
    disposition: str
    locator: str
    detail: str
    bbox: tuple[float, float, float, float] | None = None
    font: str = ""
    sign_char: str = ""
    font_size: float = 0.0


@dataclass(frozen=True)
class NativeNumericDefectReport:
    defects: tuple[NativeNumericDefect, ...] = ()
    scan_failed: bool = False

    @property
    def has_unresolved(self) -> bool:
        return self.scan_failed or any(
            d.disposition in {"unresolved", "scan_failed"} for d in self.defects
        )

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(d.code for d in self.defects))

    def to_dicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for defect in self.defects:
            d: dict[str, Any] = {
                "code": defect.code,
                "disposition": defect.disposition,
                "locator": defect.locator,
                "detail": defect.detail,
            }
            if defect.bbox is not None:
                d["bbox"] = list(defect.bbox)
            if defect.font:
                d["font"] = defect.font
            if defect.sign_char:
                d["sign_char"] = defect.sign_char
            if defect.font_size:
                d["font_size"] = defect.font_size
            out.append(d)
        return out

    @classmethod
    def from_dicts(
        cls, values: list[dict[str, Any]], scan_failed: bool = False
    ) -> NativeNumericDefectReport:
        defects: list[NativeNumericDefect] = []
        for value in values:
            item = dict(value)
            if isinstance(item.get("bbox"), list):
                item["bbox"] = tuple(float(v) for v in item["bbox"])
            defects.append(NativeNumericDefect(**item))
        return cls(tuple(defects), scan_failed)


def has_unresolved_native_numeric_defect(page: Any) -> bool:
    """Accept assessments, states, and their serialized dictionaries."""

    def field(name: str, default: Any) -> Any:
        return page.get(name, default) if isinstance(page, dict) else getattr(page, name, default)

    if field("native_numeric_defect_scan_failed", False):
        return True
    for defect in field("native_numeric_defects", ()) or ():
        disposition = (
            defect.get("disposition")
            if isinstance(defect, dict)
            else getattr(defect, "disposition", None)
        )
        if disposition in {"unresolved", "scan_failed"}:
            return True
    return False


def _rects_intersect(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def _table_box_uses_font_char(
    page: Any, box_bbox: tuple[float, float, float, float], font: str, sign_char: str
) -> bool:
    """Fail-closed check: does any span inside *box_bbox* use *(font, sign_char)*?"""
    import fitz

    try:
        blocks = page.get_text("dict", clip=fitz.Rect(box_bbox)).get("blocks", ())
    except Exception:
        return True  # fail closed if table span inspection fails
    for block in blocks:
        for line in block.get("lines", ()):
            for span in line.get("spans", ()):
                if str(span.get("font") or "") == font and sign_char in str(span.get("text") or ""):
                    return True
    return False


def table_layer_is_admissible_evidence(ps: Any, page: Any) -> bool:
    """Table-scoped native-evidence admission for ``SourceEvidenceTableJudge``.

    Preserves the page-wide vetoes (``prior_ocr_layer_suspect`` and
    ``native_numeric_defect_scan_failed``). When the ONLY disqualification on a
    born-digital page is one or more locatable unresolved numeric defects whose
    full glyph bbox (detached sign + trailing number) lies strictly outside
    every independently located table bbox (expanded by one font-size margin)
    and whose ``(font, sign_char)`` does not occur inside any table bbox, the
    table's own native text layer remains admissible evidence for table checks
    while the page-wide equation warning stays intact.

    Any missing/unlocatable defect bbox, missing/ambiguous table location, or
    inspection error fails closed (returns ``False``).
    """
    if ps is None:
        return False
    if getattr(ps, "prior_ocr_layer_suspect", False):
        return False
    if getattr(ps, "native_numeric_defect_scan_failed", False):
        return False
    defects = getattr(ps, "native_numeric_defects", ()) or ()
    unresolved = [
        d
        for d in defects
        if (d.get("disposition") if isinstance(d, dict) else getattr(d, "disposition", None))
        in {"unresolved", "scan_failed"}
    ]
    if not unresolved:
        return True
    if page is None:
        return False

    try:
        from socr.tables.locate import locate_tables

        boxes = locate_tables(page)
    except Exception:
        return False
    if not boxes:
        return False

    for d in unresolved:
        raw_bbox = d.get("bbox") if isinstance(d, dict) else getattr(d, "bbox", None)
        if not raw_bbox or len(raw_bbox) != 4:
            return False  # unlocatable defect fails closed
        d_bbox = (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )
        font_size = float(
            (d.get("font_size") if isinstance(d, dict) else getattr(d, "font_size", 0.0)) or 0.0
        )
        x_margin = max(font_size, 1.0)
        y_margin = x_margin * _BASELINE_TOLERANCE
        font = str((d.get("font") if isinstance(d, dict) else getattr(d, "font", "")) or "")
        sign_char = str(
            (d.get("sign_char") if isinstance(d, dict) else getattr(d, "sign_char", "")) or ""
        )
        for box in boxes:
            bx0, by0, bx1, by1 = box.bbox
            expanded = (bx0 - x_margin, by0 - y_margin, bx1 + x_margin, by1 + y_margin)
            if _rects_intersect(d_bbox, expanded):
                return False
            if font and sign_char and _table_box_uses_font_char(page, box.bbox, font, sign_char):
                return False
    return True


_SIGNS = frozenset("-‐–−")
_PREFIXES = frozenset("([${€£,:;")
# Tolerances are proportions of font size: tight contact, slight overlap, baseline drift.
_BASELINE_TOLERANCE = 0.25
_MAX_GAP = 0.15
_MAX_OVERLAP = 0.25


@dataclass(frozen=True)
class _Glyph:
    text: str
    start: float
    end: float
    baseline: float
    size: float
    direction: tuple[float, float]
    locator: str
    sign_line: bool
    line: tuple[int, int]
    order: int
    rect: tuple[float, float, float, float]
    font: str


def detect_detached_sign_defects(page: Any) -> tuple[NativeNumericDefect, ...]:
    """Find isolated sign glyphs adjacent to numbers across physical PDF lines."""
    import fitz

    glyphs: list[_Glyph] = []
    for bi, block in enumerate(page.get_text("rawdict")["blocks"]):
        for li, line in enumerate(block.get("lines", ())):
            dx, dy = line.get("dir", (1.0, 0.0))
            norm = hypot(dx, dy)
            if not norm:
                raise ValueError("zero text writing direction")
            dx, dy = dx / norm, dy / norm
            direction = (round(dx, 3), round(dy, 3))
            line_text = "".join(c["c"] for s in line.get("spans", ()) for c in s["chars"])
            sign_line = any(c in _SIGNS for c in line_text) and all(
                c in _SIGNS or c.isspace() for c in line_text
            )
            for si, span in enumerate(line.get("spans", ())):
                for ci, char in enumerate(span["chars"]):
                    text = char["c"]
                    if not text or text.isspace():
                        continue
                    ox, oy = char["origin"]
                    # The recovered quad removes the ascent/descent that makes the
                    # axis-aligned bounding box overstate advance on rotated text.
                    quad = fitz.recover_char_quad((dx, dy), span, char)
                    width = max(
                        0.0,
                        (quad.ur.x - quad.ul.x) * dx + (quad.ur.y - quad.ul.y) * dy,
                    )
                    start = ox * dx + oy * dy
                    qrect = quad.rect
                    glyphs.append(
                        _Glyph(
                            text,
                            start,
                            start + width,
                            -ox * dy + oy * dx,
                            float(span["size"]),
                            direction,
                            f"block {bi}, line {li}, span {si}, char {ci}",
                            sign_line,
                            (bi, li),
                            len(glyphs),
                            (float(qrect.x0), float(qrect.y0), float(qrect.x1), float(qrect.y1)),
                            str(span.get("font") or ""),
                        )
                    )

    def contact(left: _Glyph, right: _Glyph) -> bool:
        size = max(left.size, right.size)
        return -size * _MAX_OVERLAP <= right.start - left.end <= size * _MAX_GAP

    defects: list[NativeNumericDefect] = []
    for sign in glyphs:
        if not sign.sign_line or sign.text not in _SIGNS:
            continue
        neighbours = [
            g
            for g in glyphs
            if g is not sign
            and g.direction == sign.direction
            and abs(g.baseline - sign.baseline) <= max(g.size, sign.size) * _BASELINE_TOLERANCE
        ]
        right = [
            g for g in neighbours if g.start >= sign.end - max(g.size, sign.size) * _MAX_OVERLAP
        ]
        if not right:
            continue
        neighbour = min(right, key=lambda g: abs(g.start - sign.end))
        if not contact(sign, neighbour):
            continue
        # Follow physical glyphs so a decimal split across font spans still starts a number.
        suffix = neighbour.text
        current = neighbour
        trail = [sign, neighbour]
        while True:
            following = [
                g
                for g in neighbours
                if g is not current
                and (suffix != "." or g.text.isdigit())
                and (
                    g.start > current.start
                    or (
                        current.text == "."
                        and g.start == current.start
                        and g.text.isdigit()
                        and (g.line != current.line or g.order > current.order)
                    )
                )
                and g.start >= current.end - max(g.size, current.size) * _MAX_OVERLAP
            ]
            if not following:
                break
            next_glyph = min(following, key=lambda g: abs(g.start - current.end))
            if not contact(current, next_glyph) or not (
                next_glyph.text.isdigit() or (next_glyph.text == "." and "." not in suffix)
            ):
                break
            suffix += next_glyph.text
            current = next_glyph
            trail.append(next_glyph)
        if not (suffix[:1].isdigit() or (suffix[:1] == "." and suffix[1:2].isdigit())):
            continue
        left = [
            g for g in neighbours if g.end <= sign.start + max(g.size, sign.size) * _MAX_OVERLAP
        ]
        previous = min(left, key=lambda g: abs(sign.start - g.end)) if left else None
        if previous is None or not contact(previous, sign) or previous.text in _PREFIXES:
            code = "detached_sign_unary"
        elif previous.text.isdigit():
            code = "detached_sign_range"
        else:
            code = "detached_sign_ambiguous"
        union_bbox = (
            min(g.rect[0] for g in trail),
            min(g.rect[1] for g in trail),
            max(g.rect[2] for g in trail),
            max(g.rect[3] for g in trail),
        )
        defects.append(
            NativeNumericDefect(
                code,
                "unresolved",
                sign.locator,
                f"Detached {sign.text!r} before {suffix!r}",
                bbox=union_bbox,
                font=sign.font,
                sign_char=sign.text,
                font_size=max(g.size for g in trail),
            )
        )
    return tuple(defects)


def detect_native_numeric_defects(page: Any) -> NativeNumericDefectReport:
    """Scan a page and fail closed if extraction or detection fails."""
    sign_defects: tuple[NativeNumericDefect, ...] = ()
    sign_failed = False
    try:
        sign_defects = detect_detached_sign_defects(page)
    except Exception:
        sign_failed = True
    fraction_defects: tuple[NativeNumericDefect, ...] = ()
    fraction_failed = False
    try:
        from socr.core.native_fraction_defects import detect_native_fraction_defects

        fraction_defects = tuple(
            NativeNumericDefect(d.code, d.disposition, d.locator, d.detail)
            for d in detect_native_fraction_defects(page)
        )
    except Exception:
        fraction_failed = True
    return NativeNumericDefectReport(
        sign_defects + fraction_defects, scan_failed=sign_failed or fraction_failed
    )
