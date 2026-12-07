"""Pure PDF text-direction and upright-rotation helpers.

Leaf module extracted from ``socr.core.born_digital`` so lightweight callers can
inspect page/clip orientation without importing the full born-digital detector.
"""

from __future__ import annotations

import logging
import sys
import types

# Preserve the original logger name so existing log-capture guards
# (e.g. ``logger="socr.core.born_digital"``) continue to observe rotation diagnostics.
logger = logging.getLogger("socr.core.born_digital")

#: Decimal places used when comparing PyMuPDF line directions. They are unit
#: vectors, so three places distinguish the axis-aligned cases (1,0) / (0,1) /
#: (0,-1) while absorbing float noise in text set at a slight angle.
_DIR_PRECISION = 3


def dominant_text_direction(blocks: list) -> tuple[float, float]:
    """The page's prevailing writing direction, from its own line dirs.

    Derived from the page, never assumed to be horizontal: a rotated scan or a
    CJK vertical layout has a different prevailing direction, and hard-coding
    ``(1, 0)`` would classify every line on such a page as furniture.
    """
    tally: dict[tuple[float, float], int] = {}
    for block in blocks:
        for line in block.get("lines", []) or []:
            d = line.get("dir", (1.0, 0.0))
            key = (round(float(d[0]), _DIR_PRECISION), round(float(d[1]), _DIR_PRECISION))
            tally[key] = tally.get(key, 0) + 1
    if not tally:
        return (1.0, 0.0)
    return max(tally.items(), key=lambda kv: kv[1])[0]


def upright_rotation_degrees(direction: tuple[float, float]) -> int:
    """Degrees to rotate a page so its dominant text reads horizontally.

    DERIVED from the page's own writing direction, never guessed. ``direction``
    is the unit vector ``dominant_text_direction`` returns, so the angle that
    restores it to ``(1, 0)`` is simply its negated bearing. A guess is not an
    acceptable substitute: on the reference document ``(0, -1)`` needs 90 and
    ``prerotate(270)`` yields an upside-down page, which is no better for a model
    than the sideways original.

    Returns 0 for horizontal text and for the all-zero vector, matching
    :func:`text_direction_is_rotated`: absence of directional evidence must not
    cause a rotation (#145).

    Snapped to a right angle. Text set at a slight skew shares this code path,
    and rotating by an arbitrary angle would resample the glyphs for no gain --
    the model tolerates a few degrees of skew, and only the quadrant matters.
    """
    import math

    dx, dy = float(direction[0]), float(direction[1])
    if dx == 0.0 and dy == 0.0:
        return 0
    bearing = math.degrees(math.atan2(dy, dx))
    return int(round(-bearing / 90.0) * 90) % 360


def upright_rotation_for(page, clip=None) -> int:
    """Rotation in degrees making ``page``'s text read horizontally.

    With ``clip=None``, inspects the whole page's text direction. With a clip
    (a fitz.Rect or tuple bbox), inspects text direction within that region.

    When a clip is provided:
    - If the clip contains text lines, returns the rotation for the clip's
      dominant direction, ignoring the page-wide direction.
    - If the clip contains no text lines, falls back to the page-level rotation.
    - If clipped inspection raises an exception, returns 0 immediately (fail-open)
      rather than falling back to the page-derived rotation.

    Returns 0 whenever the page/clip is uninspectable, has no directional
    evidence, or cannot be inspected -- rendering unrotated is the status quo, so
    a failure here must never be worse than not having tried (fail-open by design).
    """
    try:
        if clip is None:
            blocks = page.get_text("dict").get("blocks", [])
        else:
            blocks = page.get_text("dict", clip=clip).get("blocks", [])
    except Exception:
        if clip is not None:
            return 0
        else:
            return 0

    if clip is not None:
        has_clipped_line = False
        for block in blocks:
            for line in block.get("lines", []) or []:
                text = "".join(span.get("text", "") for span in line.get("spans", []) or [])
                if text.strip():
                    has_clipped_line = True
                    break
            if has_clipped_line:
                break

        if not has_clipped_line:
            try:
                blocks = page.get_text("dict").get("blocks", [])
            except Exception:
                return 0

    if not blocks:
        return 0

    # GH-310: the fail-open guard wrapped only get_text. dominant_text_direction
    # and upright_rotation_degrees sat outside it, so a malformed ``dir`` -- or
    # any raise in either -- propagated out of a helper documented as
    # fail-open, aborting the crop extract() (whose call precedes _render_crop's
    # own error boundary, so its never-raises contract failed) and the OCR
    # render loop that now delegates here.
    #
    # One wrap, in the shared helper, covers every caller: #309 hoisted this, so
    # a second try at each call site would be the duplication that hoist removed.
    try:
        return upright_rotation_degrees(dominant_text_direction(blocks))
    except Exception:
        # Logged, not swallowed (GH-424 review). Fail-open must not mean
        # invisible: if either helper regresses, every page renders unrotated
        # and nothing anywhere says why. Debug level keeps a malformed `dir` on
        # one page from being noise, while `exc_info` keeps it diagnosable.
        logger.debug("upright_rotation_for: direction inspection failed", exc_info=True)
        return 0


_FORWARDED_REEXPORTS: frozenset[str] = frozenset(
    {"dominant_text_direction", "upright_rotation_degrees", "upright_rotation_for"}
)


class _RotationReexportModule(types.ModuleType):
    """Mirror monkeypatches of re-exported rotation helpers into ``pdf_rotation``."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name in _FORWARDED_REEXPORTS:
            setattr(sys.modules[__name__], name, value)


def bind_reexport_module(module_name: str) -> None:
    """Install attribute-write forwarding on a module re-exporting these helpers.

    Preserves tests that patch ``socr.core.born_digital.dominant_text_direction``
    (or peer rotation helpers) while keeping ``upright_rotation_for``'s body
    unchanged in this leaf module.
    """
    module = sys.modules.get(module_name)
    if module is not None and not isinstance(module, _RotationReexportModule):
        module.__class__ = _RotationReexportModule
