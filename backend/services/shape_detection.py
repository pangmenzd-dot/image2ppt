"""Reserved: simple shape detection (rectangles, rounded rects, lines, circles).

Not implemented in the MVP. Important constraint for the future implementation:
if a detected shape becomes an editable SVG/canvas object, it MUST also be
removed (masked + inpainted) or redrawn out of the clean background, otherwise
moving/editing the overlay shape will reveal the original shape baked into the
background image.
"""

from __future__ import annotations

import numpy as np


def detect_shapes(image: np.ndarray) -> list[dict]:
    """Return shape layers: {"id", "type": "rect|ellipse|line", "x", "y", "w", "h", ...}."""
    return []
