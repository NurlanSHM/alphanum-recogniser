"""Rasterise stroke clusters for the classifier and for image export."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

from .segment import CharCluster
from .strokes import InkDocument

DEFAULT_CROP_SIZE = 64
MAX_EXPORT_SIZE = 8192
MAX_CROP_DIMENSION = 4096
MAX_CROP_PIXELS = MAX_CROP_DIMENSION * MAX_CROP_DIMENSION


def render_cluster(
    cluster: CharCluster,
    *,
    size: int = DEFAULT_CROP_SIZE,
    padding: int = 2,
) -> Image.Image:
    """Render one character cluster as a centred, white-on-black crop."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("size must be an integer")
    if isinstance(padding, bool) or not isinstance(padding, int):
        raise ValueError("padding must be an integer")
    if padding < 0:
        raise ValueError("padding must not be negative")
    if size <= 2 * padding:
        raise ValueError("size must be larger than twice the padding")

    box = cluster.bbox
    margin = max(2.0, max((stroke.width for stroke in cluster.strokes), default=1.0))
    x0 = math.floor(box.x1 - margin)
    y0 = math.floor(box.y1 - margin)
    width = max(1, math.ceil(box.x2 + margin) - x0)
    height = max(1, math.ceil(box.y2 + margin) - y0)
    if (
        width > MAX_CROP_DIMENSION
        or height > MAX_CROP_DIMENSION
        or width * height > MAX_CROP_PIXELS
    ):
        raise ValueError(
            f"cluster crop is limited to {MAX_CROP_DIMENSION}x{MAX_CROP_DIMENSION} pixels"
        )

    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)

    for stroke in cluster.strokes:
        points = [(point.x - x0, point.y - y0) for point in stroke.points]
        line_width = max(1, int(round(stroke.width)))
        if len(points) == 1:
            x, y = points[0]
            radius = max(0.5, stroke.width / 2.0)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        elif len(points) > 1:
            draw.line(points, fill=255, width=line_width, joint="curve")
            # Match the round caps shown on the canvas: Pillow line ends are
            # flat at the endpoints, which turns a tiny horizontal dab into a
            # tall narrow bar instead of a round period/quote mark.
            radius = max(0.5, line_width / 2.0)
            for x, y in (points[0], points[-1]):
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=255
                )

    content = canvas.getbbox()
    if content is None:
        return Image.new("L", (size, size), 0)

    glyph = canvas.crop(content)
    target = size - 2 * padding
    scale = target / max(glyph.width, glyph.height)
    new_width = max(1, int(round(glyph.width * scale)))
    new_height = max(1, int(round(glyph.height * scale)))
    glyph = glyph.resize((new_width, new_height), Image.Resampling.LANCZOS)

    centre_x, centre_y = _mass_centre(glyph)
    offset_x = int(round(size / 2.0 - centre_x))
    offset_y = int(round(size / 2.0 - centre_y))
    offset_x = max(0, min(size - new_width, offset_x))
    offset_y = max(0, min(size - new_height, offset_y))

    result = Image.new("L", (size, size), 0)
    result.paste(glyph, (offset_x, offset_y))
    return result


def render_document(
    document: InkDocument,
    *,
    scale: float = 1.0,
    background: int = 255,
    color: int = 0,
) -> Image.Image:
    """Render the whole document as a normal black-on-white image."""
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("scale must be a finite number greater than zero")
    scale = float(scale)

    width = max(1, int(round(document.width * scale)))
    height = max(1, int(round(document.height * scale)))
    if width > MAX_EXPORT_SIZE or height > MAX_EXPORT_SIZE:
        raise ValueError(f"export is limited to {MAX_EXPORT_SIZE}x{MAX_EXPORT_SIZE} pixels")

    image = Image.new("L", (width, height), background)
    draw = ImageDraw.Draw(image)

    for stroke in document.strokes:
        points = [(point.x * scale, point.y * scale) for point in stroke.points]
        line_width = max(1, int(round(stroke.width * scale)))
        if len(points) == 1:
            x, y = points[0]
            radius = max(0.5, stroke.width * scale / 2.0)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        elif len(points) > 1:
            draw.line(points, fill=color, width=line_width, joint="curve")
            radius = max(0.5, line_width / 2.0)
            for x, y in (points[0], points[-1]):
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=color
                )

    return image


def save_png(document: InkDocument, path: str | Path, **kwargs: object) -> Path:
    """Render and save a document as PNG, returning the written path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    render_document(document, **kwargs).save(target, format="PNG")
    return target


def _mass_centre(image: Image.Image) -> tuple[float, float]:
    pixels = image.load()
    total = 0.0
    weighted_x = 0.0
    weighted_y = 0.0
    for y in range(image.height):
        for x in range(image.width):
            value = pixels[x, y]
            if value:
                total += value
                weighted_x += x * value
                weighted_y += y * value
    if total <= 0:
        return image.width / 2.0, image.height / 2.0
    return weighted_x / total, weighted_y / total
