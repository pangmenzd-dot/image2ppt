"""Export PPTX: clean background as full-bleed picture + editable text boxes on top."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Pt

EMU_PER_INCH = 914400
SLIDE_W_IN = 13.333  # 16:9
SLIDE_H_IN = 7.5


def export_pptx(canvas: dict, background_path: Path, layers: list[dict], out_path: Path) -> Path:
    img_w, img_h = canvas["width"], canvas["height"]

    prs = Presentation()
    prs.slide_width = Emu(int(SLIDE_W_IN * EMU_PER_INCH))
    prs.slide_height = Emu(int(SLIDE_H_IN * EMU_PER_INCH))
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    slide.shapes.add_picture(str(background_path), 0, 0, prs.slide_width, prs.slide_height)

    scale_x = prs.slide_width / img_w
    scale_y = prs.slide_height / img_h
    # px font-size -> pt, scaled by horizontal slide scale (px-to-EMU) then EMU-to-pt
    font_scale = scale_x * 72 / EMU_PER_INCH

    for layer in layers:
        if layer.get("type") != "text":
            continue
        left = Emu(int(layer["x"] * scale_x))
        top = Emu(int(layer["y"] * scale_y))
        width = Emu(int(max(layer["w"], 10) * scale_x))
        height = Emu(int(max(layer["h"], 10) * scale_y))
        box = slide.shapes.add_textbox(left, top, width, height)
        tf = box.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        para = tf.paragraphs[0]
        run = para.add_run()
        run.text = layer["text"]
        font = run.font
        font.size = Pt(max(6, round(layer["fontSize"] * font_scale)))
        font.name = "Microsoft YaHei"
        font.bold = layer.get("fontWeight", 400) >= 600
        color = layer.get("color", "#333333").lstrip("#")
        if len(color) == 6:
            font.color.rgb = RGBColor.from_string(color.upper())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path
