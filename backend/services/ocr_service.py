"""OCR service: PaddleOCR -> RapidOCR -> Mock, first available wins.

Each backend returns a unified list of dicts:
    {"text": str, "bbox": [x, y, w, h], "polygon": [[x,y]...], "confidence": float}
All coordinates are in original image pixel space.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_paddle_engine = None
_rapid_engine = None
_backend_name: str | None = None


def _try_init_paddle():
    global _paddle_engine
    try:
        from paddleocr import PaddleOCR

        _paddle_engine = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
        return True
    except Exception as e:
        logger.info("PaddleOCR unavailable: %s", e)
        return False


def _try_init_rapid():
    global _rapid_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _rapid_engine = RapidOCR()
        return True
    except Exception as e:
        logger.info("RapidOCR unavailable: %s", e)
        return False


def get_backend_name() -> str:
    _ensure_backend()
    return _backend_name or "mock"


def _ensure_backend():
    global _backend_name
    if _backend_name is not None:
        return
    if _try_init_paddle():
        _backend_name = "paddleocr"
    elif _try_init_rapid():
        _backend_name = "rapidocr"
    else:
        _backend_name = "mock"
    logger.info("OCR backend: %s", _backend_name)


def _polygon_to_bbox(poly: list[list[float]]) -> list[int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x, y = min(xs), min(ys)
    return [int(x), int(y), int(max(xs) - x), int(max(ys) - y)]


def _run_paddle(image: np.ndarray) -> list[dict]:
    result = _paddle_engine.ocr(image, cls=True)
    items = []
    for page in result or []:
        for line in page or []:
            poly, (text, conf) = line[0], line[1]
            poly = [[float(x), float(y)] for x, y in poly]
            items.append(
                {"text": text, "bbox": _polygon_to_bbox(poly), "polygon": poly, "confidence": float(conf)}
            )
    return items


def _run_rapid(image: np.ndarray) -> list[dict]:
    result, _ = _rapid_engine(image)
    items = []
    for poly, text, conf in result or []:
        poly = [[float(x), float(y)] for x, y in poly]
        items.append(
            {"text": text, "bbox": _polygon_to_bbox(poly), "polygon": poly, "confidence": float(conf)}
        )
    return items


def _run_mock(image: np.ndarray) -> list[dict]:
    """Fixed sample boxes so the pipeline can be exercised without any OCR install."""
    h, w = image.shape[:2]
    samples = [
        ("示例标题文字", 0.08, 0.10, 0.5, 0.10, 0.99),
        ("这是一行正文内容", 0.08, 0.30, 0.45, 0.06, 0.95),
        ("低置信度文字示例", 0.08, 0.45, 0.4, 0.06, 0.42),
    ]
    items = []
    for text, rx, ry, rw, rh, conf in samples:
        x, y, bw, bh = int(rx * w), int(ry * h), int(rw * w), int(rh * h)
        poly = [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]
        items.append({"text": text, "bbox": [x, y, bw, bh], "polygon": poly, "confidence": conf})
    return items


def recognize(image: np.ndarray) -> list[dict]:
    """Run OCR on a BGR image (np.ndarray), return unified line items."""
    _ensure_backend()
    if _backend_name == "paddleocr":
        return _run_paddle(image)
    if _backend_name == "rapidocr":
        return _run_rapid(image)
    return _run_mock(image)
