"""Offline synthetic glyphs for the 94 non-space printable ASCII classes.

EMNIST ByClass supervises digits and letters.  The synthetic source renders
punctuation and symbols (and optionally letters too) with local fonts and
label-preserving augmentation so the fixed 95-way classifier can be trained
for the complete printable ASCII set without collecting new data.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..recognition.charset import INDEX, PRINTABLE_ASCII, SPACE, is_predictable
from .preprocess import augment_glyph, fit_glyph, input_array

SYNTHETIC_CLASSES: tuple[str, ...] = tuple(
    char for char in PRINTABLE_ASCII if char != SPACE
)
assert len(SYNTHETIC_CLASSES) == 94, len(SYNTHETIC_CLASSES)

DEFAULT_SYNTHETIC_SAMPLES = 120_000
SYNTHETIC_CANVAS = 112
DEFAULT_FONT_SIZE = 64

DEFAULT_FONT_CANDIDATES: tuple[str, ...] = (
    # macOS print and handwriting-style families.
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Noteworthy.ttc",
    "/System/Library/Fonts/MarkerFelt.ttc",
    "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
    "/System/Library/Fonts/Supplemental/Chalkduster.ttf",
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    # Linux and Windows font fallbacks.
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "C:\\Windows\\Fonts\\consola.ttf",
    "C:\\Windows\\Fonts\\times.ttf",
    "C:\\Windows\\Fonts\\cour.ttf",
    "C:\\Windows\\Fonts\\comic.ttf",
    "C:\\Windows\\Fonts\\segoepr.ttf",
)


def _integer_argument(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field} must be an integer")
    return int(value)


def _font_sequence(extra: object) -> tuple[str | Path, ...]:
    if isinstance(extra, (str, bytes, bytearray)) or not isinstance(extra, Sequence):
        raise ValueError("fonts must be a sequence of font paths")
    selected = tuple(extra)
    for item in selected:
        if not isinstance(item, (str, Path)):
            raise ValueError("fonts must contain only string or Path entries")
    return selected


def available_fonts(extra: Sequence[str | Path] = ()) -> tuple[str, ...]:
    """Return existing local font files, preferring the platform defaults."""
    checked = _font_sequence(extra)
    seen: set[str] = set()
    fonts: list[str] = []
    for candidate in (*DEFAULT_FONT_CANDIDATES, *(str(item) for item in checked)):
        path = Path(candidate).expanduser()
        key = str(path)
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        fonts.append(key)
    return tuple(fonts)


@lru_cache(maxsize=128)
def _load_font(
    font_path: str | None, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1 has a fixed-size default bitmap font.
        return ImageFont.load_default()


def _draw_centred(
    char: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    stroke_width: int,
    canvas_size: int,
) -> Image.Image:
    scratch = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    left, top, right, bottom = scratch.textbbox(
        (0, 0), char, font=font, stroke_width=stroke_width
    )
    width = max(1, right - left)
    height = max(1, bottom - top)
    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    origin_x = (canvas_size - width) / 2.0 - left
    origin_y = (canvas_size - height) / 2.0 - top
    ImageDraw.Draw(canvas).text(
        (origin_x, origin_y),
        char,
        fill=255,
        font=font,
        stroke_width=stroke_width,
    )
    return canvas


def render_raw_glyph(
    char: str,
    *,
    font_path: str | None = None,
    font_size: int = DEFAULT_FONT_SIZE,
    stroke_width: int = 0,
    canvas_size: int = SYNTHETIC_CANVAS,
) -> Image.Image:
    """Render one non-space printable ASCII glyph, centred on a blank square.

    The result is a raw black-on-black canvas (ink is white) analogous to an
    EMNIST sample before ``fit_glyph`` and normalisation.
    """
    if not isinstance(char, str) or not is_predictable(char):
        raise ValueError("char must be one printable, non-space ASCII character")
    font_size = _integer_argument(font_size, "font_size")
    stroke_width = _integer_argument(stroke_width, "stroke_width")
    canvas_size = _integer_argument(canvas_size, "canvas_size")
    if font_path is not None:
        if not isinstance(font_path, (str, Path)):
            raise ValueError("font_path must be a string, Path, or None")
        font_path = str(font_path)
    if font_size < 8:
        raise ValueError("font_size must be at least 8")
    if stroke_width < 0:
        raise ValueError("stroke_width must not be negative")
    if canvas_size < max(16, font_size):
        raise ValueError("canvas_size must be at least the font size and 16")

    raw = _draw_centred(
        char,
        _load_font(font_path, font_size),
        stroke_width=stroke_width,
        canvas_size=canvas_size,
    )
    if raw.getbbox() is None and font_path is not None:
        raw = _draw_centred(
            char,
            _load_font(None, font_size),
            stroke_width=stroke_width,
            canvas_size=canvas_size,
        )
    return raw


def render_glyph(
    char: str,
    *,
    font_path: str | None = None,
    font_size: int = DEFAULT_FONT_SIZE,
    stroke_width: int = 0,
) -> Image.Image:
    """Render one glyph pre-framed as a centred 64x64 white-on-black crop."""
    return fit_glyph(
        render_raw_glyph(
            char,
            font_path=font_path,
            font_size=font_size,
            stroke_width=stroke_width,
        )
    )


class SyntheticAscii:
    """Deterministic dataset of rendered printable ASCII glyphs.

    Each index maps to a balanced class order, a seeded font/stroke variation,
    and (when training) a random affine/stroke-weight augmentation.  Samples
    are generated on the fly as normalised NumPy arrays so this module stays
    torch-free; ``train.py`` wraps it for PyTorch data loading.
    """

    def __init__(
        self,
        length: int = DEFAULT_SYNTHETIC_SAMPLES,
        *,
        train: bool = True,
        augment: bool = True,
        seed: int = 0,
        fonts: Sequence[str | Path] = (),
        classes: Sequence[str] | None = None,
    ) -> None:
        length = _integer_argument(length, "length")
        seed = _integer_argument(seed, "seed")
        if length < 1:
            raise ValueError("length must be positive")
        if classes is None:
            selected = SYNTHETIC_CLASSES
        elif isinstance(classes, (str, bytes, bytearray)) or not isinstance(
            classes, Sequence
        ):
            raise ValueError("classes must be a sequence of characters")
        else:
            selected = tuple(classes)
        if not selected:
            raise ValueError("classes must not be empty")
        for char in selected:
            if not isinstance(char, str) or not is_predictable(char):
                raise ValueError("classes must be printable, non-space ASCII")
        if len(set(selected)) != len(selected):
            raise ValueError("classes must not contain duplicates")
        font_paths = _font_sequence(fonts)

        self.length = length
        self.train = bool(train)
        self.augment = bool(augment) and self.train
        self.seed = seed
        self.classes = selected
        self._order = np.random.default_rng(self.seed).permutation(len(selected))
        self.fonts: tuple[str | None, ...] = tuple(available_fonts(font_paths)) or (None,)

    def __len__(self) -> int:
        return self.length

    def char_at(self, index: int) -> str:
        return self.classes[int(self._order[int(index) % len(self._order)])]

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        position = int(index)
        if position < 0:
            position += self.length
        if not 0 <= position < self.length:
            raise IndexError("synthetic sample index out of range")

        char = self.char_at(position)
        salt = 0 if self.train else 500_009
        rng = np.random.default_rng(self.seed * 1_000_003 + position + salt)
        font_path = self.fonts[int(rng.integers(len(self.fonts)))]

        if self.augment:
            font_size = int(rng.integers(44, 84))
            stroke_width = (0, 0, 0, 1, 1, 2)[int(rng.integers(6))]
            raw = render_raw_glyph(
                char,
                font_path=font_path,
                font_size=font_size,
                stroke_width=stroke_width,
            )
            raw = augment_glyph(raw, rng)
        else:
            raw = render_raw_glyph(
                char,
                font_path=font_path,
                font_size=DEFAULT_FONT_SIZE,
                stroke_width=0,
            )
        return input_array(raw), INDEX[char]
