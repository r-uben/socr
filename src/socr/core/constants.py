"""Leaf physical/rendering constants shared across socr packages."""

from __future__ import annotations

# Detection raster resolution. Enough to resolve thin rules without large images;
# the crop pass later re-renders at its own (higher) DPI.
DETECT_DPI = 150
