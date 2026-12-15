#!/usr/bin/env python3
"""Generate the CharNet Studio application icon.

Run indirectly from ``build_app.sh``, or manually with:

    python3 macos/make_icon.py macos/build/AppIcon.icns

The script produces an ``.icns`` file for the app bundle. It uses Pillow, which
is already required by CharNet Studio for image preprocessing.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError as exc:  # pragma: no cover - build-time dependency
    raise SystemExit("Pillow is required to generate the app icon.") from exc


SIZE = 1024
MARGIN = 100
PANEL = SIZE - 2 * MARGIN
RADIUS = 185
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/Chalkduster.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, size - 1, size - 1), radius=radius, fill=255
    )
    return mask


def _vertical_gradient(
    size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]
) -> Image.Image:
    gradient = Image.new("RGB", (1, size))
    pixels = gradient.load()
    for y in range(size):
        t = y / max(size - 1, 1)
        pixels[0, y] = tuple(
            round(start + (end - start) * t) for start, end in zip(top, bottom)
        )
    return gradient.resize((size, size), Image.Resampling.BILINEAR)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_panel() -> Image.Image:
    panel = Image.new("RGBA", (PANEL, PANEL), (0, 0, 0, 0))
    background = _vertical_gradient(PANEL, (15, 23, 42), (30, 41, 59))
    panel.paste(background, (0, 0), _rounded_mask(PANEL, RADIUS))

    # A faint 32 x 32 style grid, clipped to the rounded panel.
    grid = Image.new("RGBA", (PANEL, PANEL), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    step = PANEL // 16
    for x in range(0, PANEL, step):
        draw.line((x, 0, x, PANEL), fill=(148, 163, 184, 26), width=1)
    for y in range(0, PANEL, step):
        draw.line((0, y, PANEL, y), fill=(148, 163, 184, 26), width=1)
    panel.alpha_composite(Image.composite(grid, Image.new("RGBA", grid.size), _rounded_mask(PANEL, RADIUS)))

    # Soft highlight in the upper-left corner.
    highlight = Image.new("RGBA", (PANEL, PANEL), (0, 0, 0, 0))
    ImageDraw.Draw(highlight).ellipse(
        (-PANEL // 3, -PANEL // 2, PANEL, PANEL // 2),
        fill=(56, 189, 248, 28),
    )
    highlight = highlight.filter(ImageFilter.GaussianBlur(90))
    panel.alpha_composite(Image.composite(highlight, Image.new("RGBA", highlight.size), _rounded_mask(PANEL, RADIUS)))
    return panel


def _draw_glyph(panel: Image.Image) -> None:
    font = _font(520)
    text = "A"
    probe = ImageDraw.Draw(panel)
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font)
    x = (PANEL - (right - left)) / 2 - left
    y = 330 - top

    glow = Image.new("RGBA", panel.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((x, y), text, font=font, fill=(56, 189, 248, 180))
    glow = glow.filter(ImageFilter.GaussianBlur(28))
    panel.alpha_composite(glow)

    ImageDraw.Draw(panel).text((x, y), text, font=font, fill=(248, 250, 252, 255))

    # A small handwritten underline and three connected nodes.
    draw = ImageDraw.Draw(panel)
    underline_y = 720
    draw.rounded_rectangle(
        (PANEL / 2 - 120, underline_y, PANEL / 2 + 120, underline_y + 12),
        radius=6,
        fill=(56, 189, 248, 210),
    )

    node_y = 800
    node_xs = (PANEL / 2 - 96, PANEL / 2, PANEL / 2 + 96)
    for start, end in zip(node_xs, node_xs[1:]):
        draw.line((start, node_y, end, node_y), fill=(167, 139, 250, 170), width=6)
    for x_node in node_xs:
        draw.ellipse(
            (x_node - 11, node_y - 11, x_node + 11, node_y + 11),
            fill=(226, 232, 240, 255),
            outline=(56, 189, 248, 255),
            width=4,
        )


def build_icon() -> Image.Image:
    icon = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))

    shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (MARGIN, MARGIN + 12, MARGIN + PANEL, MARGIN + PANEL + 12),
        radius=RADIUS,
        fill=(0, 0, 0, 150),
    )
    icon.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(26)))

    panel = _draw_panel()
    _draw_glyph(panel)
    icon.alpha_composite(panel, (MARGIN, MARGIN))
    return icon


def write_icns(icon: Image.Image, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="charnet-icon-", dir=output.parent) as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir()
        for size in (16, 32, 128, 256, 512):
            icon.resize((size, size), Image.Resampling.LANCZOS).save(
                iconset / f"icon_{size}x{size}.png"
            )
            icon.resize((size * 2, size * 2), Image.Resampling.LANCZOS).save(
                iconset / f"icon_{size}x{size}@2x.png"
            )
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(output)],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        nargs="?",
        default="macos/build/AppIcon.icns",
        help="destination .icns path",
    )
    parser.add_argument(
        "--preview",
        metavar="PNG",
        help="also write a 1024px PNG preview",
    )
    args = parser.parse_args()

    icon = build_icon()
    output = Path(args.output)
    if shutil.which("iconutil") is None:
        raise SystemExit("iconutil was not found; this script requires macOS.")
    write_icns(icon, output)
    print(f"Wrote {output}")

    if args.preview:
        preview = Path(args.preview)
        preview.parent.mkdir(parents=True, exist_ok=True)
        icon.save(preview)
        print(f"Wrote {preview}")


if __name__ == "__main__":
    main()
