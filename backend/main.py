from __future__ import annotations

import base64
import logging
import uuid
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from services import image_cleaner, ocr_service, svg_builder
from services.pptx_exporter import export_pptx

logging.basicConfig(level=logging.INFO)

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

FONT_SIZE_RATIO = 0.78
LOW_CONFIDENCE = 0.7

app = FastAPI(title="PPT image -> editable layers (MVP)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


class CanvasModel(BaseModel):
    width: int
    height: int


class LayerModel(BaseModel):
    id: str
    type: str = "text"
    text: str
    x: float
    y: float
    w: float
    h: float
    fontSize: float
    fontFamily: str = svg_builder.FONT_FALLBACK
    fontWeight: int = 400
    color: str = "#333333"
    confidence: float = 1.0
    editable: bool = True


class ExportRequest(BaseModel):
    canvas: CanvasModel
    backgroundUrl: str
    layers: list[LayerModel]


class ProcessUrlRequest(BaseModel):
    imageUrl: str


def _imwrite(path: Path, image: np.ndarray) -> None:
    # cv2.imwrite cannot handle non-ASCII paths on Windows
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"failed to encode {path.name}")
    path.write_bytes(buf.tobytes())


def _background_path_from_url(url: str) -> Path:
    # expected form: /outputs/{job_id}/clean-background.png
    rel = url.split("/outputs/", 1)[-1]
    path = (OUTPUTS_DIR / rel).resolve()
    if not path.is_relative_to(OUTPUTS_DIR.resolve()) or not path.exists():
        raise HTTPException(400, f"invalid backgroundUrl: {url}")
    return path


@app.get("/api/health")
def health():
    return {"status": "ok", "ocrBackend": ocr_service.get_backend_name()}


@app.post("/api/process")
async def process(file: UploadFile = File(...), dilate_px: int = image_cleaner.DEFAULT_DILATE_PX):
    data = await file.read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "cannot decode image, expecting PNG/JPG")
    return _process_image(image, dilate_px)


def _process_image(image: np.ndarray, dilate_px: int) -> dict:
    """Core processing pipeline shared by /api/process and /api/process-url."""
    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True)
    h, w = image.shape[:2]

    _imwrite(job_dir / "original.png", image)

    ocr_items = ocr_service.recognize(image)
    mask = image_cleaner.build_text_mask((h, w), ocr_items, dilate_px=dilate_px)
    clean = image_cleaner.inpaint(image, mask)
    _imwrite(job_dir / "text-mask.png", mask)
    _imwrite(job_dir / "clean-background.png", clean)

    layers = []
    for i, item in enumerate(ocr_items, start=1):
        x, y, bw, bh = item["bbox"]
        layers.append(
            {
                "id": f"text_{i:03d}",
                "type": "text",
                "text": item["text"],
                "x": x,
                "y": y,
                "w": bw,
                "h": bh,
                "fontSize": round(bh * FONT_SIZE_RATIO),
                "fontFamily": svg_builder.FONT_FALLBACK,
                "fontWeight": 400,
                "color": image_cleaner.estimate_text_color(image, item["bbox"]),
                "confidence": round(item["confidence"], 3),
                "editable": True,
            }
        )

    canvas = {"width": w, "height": h}
    overlay_svg = svg_builder.build_overlay_svg(canvas, layers)
    (job_dir / "overlay.svg").write_text(overlay_svg, encoding="utf-8")

    return {
        "jobId": job_id,
        "ocrBackend": ocr_service.get_backend_name(),
        "canvas": canvas,
        "originalUrl": f"/outputs/{job_id}/original.png",
        "backgroundUrl": f"/outputs/{job_id}/clean-background.png",
        "maskUrl": f"/outputs/{job_id}/text-mask.png",
        "overlaySvg": overlay_svg,
        "layers": layers,
    }


@app.post("/api/process-url")
def process_url(req: ProcessUrlRequest, dilate_px: int = image_cleaner.DEFAULT_DILATE_PX):
    try:
        with urlopen(req.imageUrl, timeout=30) as resp:
            data = resp.read()
    except Exception as e:
        raise HTTPException(400, f"failed to download image: {e}")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "cannot decode image, expecting PNG/JPG")

    return _process_image(image, dilate_px)


@app.post("/api/export-svg")
def export_svg(req: ExportRequest):
    bg_path = _background_path_from_url(req.backgroundUrl)
    job_dir = bg_path.parent
    canvas = req.canvas.model_dump()
    layers = [l.model_dump() for l in req.layers]

    overlay = svg_builder.build_overlay_svg(canvas, layers)
    (job_dir / "overlay.svg").write_text(overlay, encoding="utf-8")

    b64 = base64.b64encode(bg_path.read_bytes()).decode()
    combined = svg_builder.build_combined_svg(canvas, f"data:image/png;base64,{b64}", layers)
    (job_dir / "full-combined.svg").write_text(combined, encoding="utf-8")

    return {
        "overlayUrl": f"/outputs/{job_dir.name}/overlay.svg",
        "combinedUrl": f"/outputs/{job_dir.name}/full-combined.svg",
    }


@app.post("/api/export-pptx")
def export_pptx_endpoint(req: ExportRequest):
    bg_path = _background_path_from_url(req.backgroundUrl)
    job_dir = bg_path.parent
    out = export_pptx(
        req.canvas.model_dump(), bg_path, [l.model_dump() for l in req.layers], job_dir / "result.pptx"
    )
    return {"pptxUrl": f"/outputs/{job_dir.name}/{out.name}"}


# Serve the website static files (must be last so API routes take precedence)
app.mount("/", StaticFiles(directory=ROOT_DIR, html=True), name="website")
