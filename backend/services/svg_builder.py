"""Build overlay / combined SVG from layer JSON.

Text stays as <text> elements (editable). textToPath is reserved but off by default.
"""

from __future__ import annotations

import html

FONT_FALLBACK = "Microsoft YaHei, SimHei, Noto Sans CJK SC, sans-serif"


def _text_element(layer: dict) -> str:
    text = html.escape(layer["text"])
    font_family = html.escape(layer.get("fontFamily", FONT_FALLBACK))
    # SVG text is positioned by baseline; approximate baseline at y + fontSize
    baseline_y = layer["y"] + layer["fontSize"]
    return (
        f'  <text id="{layer["id"]}" x="{layer["x"]}" y="{baseline_y}" '
        f'font-size="{layer["fontSize"]}" font-family="{font_family}" '
        f'font-weight="{layer.get("fontWeight", 400)}" fill="{layer["color"]}" '
        f'xml:space="preserve">{text}</text>'
    )


def build_overlay_svg(canvas: dict, layers: list[dict], text_to_path: bool = False) -> str:
    if text_to_path:
        raise NotImplementedError("textToPath is reserved for a future version")
    w, h = canvas["width"], canvas["height"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    ]
    for layer in layers:
        if layer.get("type") == "text":
            parts.append(_text_element(layer))
    parts.append("</svg>")
    return "\n".join(parts)


def build_combined_svg(canvas: dict, background_data_uri: str, layers: list[dict]) -> str:
    w, h = canvas["width"], canvas["height"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'  <image x="0" y="0" width="{w}" height="{h}" xlink:href="{background_data_uri}"/>',
    ]
    for layer in layers:
        if layer.get("type") == "text":
            parts.append(_text_element(layer))
    parts.append("</svg>")
    return "\n".join(parts)
