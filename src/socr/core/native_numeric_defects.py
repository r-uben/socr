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

    def to_dicts(self) -> list[dict[str, str]]:
        return [asdict(defect) for defect in self.defects]

    @classmethod
    def from_dicts(
        cls, values: list[dict[str, str]], scan_failed: bool = False
    ) -> NativeNumericDefectReport:
        return cls(tuple(NativeNumericDefect(**value) for value in values), scan_failed)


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
        defects.append(
            NativeNumericDefect(
                code, "unresolved", sign.locator, f"Detached {sign.text!r} before {suffix!r}"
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
