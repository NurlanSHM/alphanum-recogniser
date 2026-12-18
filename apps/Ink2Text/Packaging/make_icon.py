#!/usr/bin/env python3
"""Regenerate AppIcon.icns for the Ink2Text.app bundle.

Requires Pillow (already in requirements.txt) and macOS iconutil. Run from
anywhere:

    python apps/Ink2Text/Packaging/make_icon.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE = 1024
OUTPUT = Path(__file__).with_name("AppIcon.icns")
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
    "/System/Library/Fonts/Supplemental/Apple Chancery.ttf",
)
ICONSET_SIZES = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


def find_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def render_icon() -> Image.Image:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))

    shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_draw.rounded_rectangle((100, 118, 924, 942), radius=188, fill=(0, 0, 0, 90))
    shadow = shadow.filter(ImageFilter.GaussianBlur(26))
    image.alpha_composite(shadow)

    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (100, 100, 924, 924), radius=188, fill=(246, 241, 231, 255)
    )
    draw.rounded_rectangle(
        (112, 112, 912, 912), radius=176, outline=(214, 203, 186, 255), width=8
    )
    draw.line((190, 706, 834, 706), fill=(203, 191, 171, 255), width=10)

    font = find_font(470)
    text = "Aa"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width = right - left
    height = bottom - top
    x = (SIZE - width) / 2 - left
    y = 430 - height / 2 - top
    draw.text((x, y), text, font=font, fill=(27, 27, 27, 255))

    points = [(250, 748), (360, 794), (520, 810), (690, 786), (790, 742)]
    draw.line(points, fill=(27, 27, 27, 255), width=20, joint="curve")
    for px, py in (points[0], points[-1]):
        draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(27, 27, 27, 255))
    return image


def main() -> None:
    icon = render_icon()
    with tempfile.TemporaryDirectory() as temporary:
        iconset = Path(temporary) / "AppIcon.iconset"
        iconset.mkdir()
        for filename, size in ICONSET_SIZES:
            icon.resize((size, size), Image.Resampling.LANCZOS).save(iconset / filename)
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(OUTPUT)],
            check=True,
        )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
