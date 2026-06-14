"""Text removal: build mask from OCR polygons, dilate, inpaint (TELEA)."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_DILATE_PX = 4


def build_text_mask(shape: tuple[int, int], ocr_items: list[dict], dilate_px: int = DEFAULT_DILATE_PX) -> np.ndarray:
    """White polygons on black, dilated to cover anti-aliasing and shadows."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for item in ocr_items:
        poly = np.array(item["polygon"], dtype=np.int32)
        cv2.fillPoly(mask, [poly], 255)
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel)
    return mask


def inpaint(image: np.ndarray, mask: np.ndarray, radius: int = 5) -> np.ndarray:
    return cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)


def estimate_text_color(image: np.ndarray, bbox: list[int]) -> str:
    """Estimate text color inside bbox via Otsu split; minority cluster ~= glyph pixels.

    Falls back to dark gray when the region is degenerate.
    """
    x, y, w, h = bbox
    H, W = image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    roi = image[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
        return "#333333"
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = th == 255
    # glyphs are usually the minority of pixels in a text line bbox
    text_mask = fg if fg.sum() <= (~fg).sum() else ~fg
    if text_mask.sum() < 10:
        return "#333333"
    b, g, r = (int(np.median(roi[:, :, c][text_mask])) for c in range(3))
    return f"#{r:02x}{g:02x}{b:02x}"


def advanced_inpaint_provider(image: np.ndarray, mask: np.ndarray, provider: str = "opencv") -> np.ndarray:
    """Reserved hook for future IOPaint / LaMa / image-editing APIs.

    Only "opencv" is implemented in the MVP.
    """
    if provider == "opencv":
        return inpaint(image, mask)
    raise NotImplementedError(f"inpaint provider '{provider}' not implemented yet")
