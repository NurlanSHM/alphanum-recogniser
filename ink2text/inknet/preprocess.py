"""Shared crop framing, normalisation, and augmentation for training data.

Both the EMNIST loader and the synthetic ASCII glyph dataset route their
images through these helpers so real and rendered samples reach InkNet with
the same framing as the live renderer.  This module uses NumPy and Pillow
only; torch stays in ``model.py`` and ``train.py``.
"""

from __future__ import annotations

import math
import numbers

import numpy as np
from PIL import Image, ImageFilter

INPUT_SIZE = 64
NORM_MEAN = 0.1307
NORM_STD = 0.3081


def _integer_argument(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field} must be an integer")
    return int(value)


def fit_glyph(image: Image.Image, size: int = INPUT_SIZE, padding: int = 2) -> Image.Image:
    """Crop to ink, scale to fit, and centre by mass in a white-on-black square.

    Mirrors the final steps of ``ink2text.recognition.render.render_cluster`` so training
    crops and live crops have the same framing.
    """
    size = _integer_argument(size, "size")
    padding = _integer_argument(padding, "padding")
    if padding < 0:
        raise ValueError("padding must not be negative")
    if size <= 2 * padding:
        raise ValueError("size must be larger than twice the padding")

    array = np.asarray(image.convert("L"))
    if not (array > 0).any():
        return Image.new("L", (size, size), 0)

    grayscale = image.convert("L")
    glyph = grayscale.crop(grayscale.getbbox())

    target = size - 2 * padding
    scale = target / max(glyph.width, glyph.height)
    new_width = max(1, int(round(glyph.width * scale)))
    new_height = max(1, int(round(glyph.height * scale)))
    glyph = glyph.resize((new_width, new_height), Image.Resampling.LANCZOS)

    values = np.asarray(glyph, dtype=np.float64)
    total = float(values.sum())
    if total <= 0:
        centre_x, centre_y = new_width / 2.0, new_height / 2.0
    else:
        grid_y, grid_x = np.indices(values.shape)
        centre_x = float((grid_x * values).sum() / total)
        centre_y = float((grid_y * values).sum() / total)

    offset_x = int(round(size / 2.0 - centre_x))
    offset_y = int(round(size / 2.0 - centre_y))
    offset_x = max(0, min(size - new_width, offset_x))
    offset_y = max(0, min(size - new_height, offset_y))

    canvas = Image.new("L", (size, size), 0)
    canvas.paste(glyph, (offset_x, offset_y))
    return canvas


def glyph_array(image: Image.Image) -> np.ndarray:
    """Normalise an already-framed grayscale crop to a (1, 64, 64) array."""
    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    array = (array - NORM_MEAN) / NORM_STD
    return np.asarray(array, dtype=np.float32)[np.newaxis, :, :]


def input_array(image: Image.Image) -> np.ndarray:
    """Fit an arbitrary grayscale glyph to 64x64 and normalise it."""
    return glyph_array(fit_glyph(image))


def augment_glyph(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply one random stroke-weight, affine, and aspect variation to a glyph.

    The affine warp runs before :func:`fit_glyph` in the training datasets, so
    isotropic scale and translation are normalised away while rotation, shear,
    and the independent horizontal/vertical scale (aspect variation) survive.
    """
    original = image
    roll = rng.random()
    if roll < 0.16:
        image = image.filter(ImageFilter.MaxFilter(3))
    elif roll < 0.25:
        image = image.filter(ImageFilter.MinFilter(3))
        if image.getbbox() is None:
            image = original
    elif roll < 0.33:
        image = image.filter(ImageFilter.GaussianBlur(0.6))
        if image.getbbox() is None:
            image = original

    translate_x = float(rng.uniform(-0.06, 0.06)) * image.width
    translate_y = float(rng.uniform(-0.06, 0.06)) * image.height
    angle = float(rng.uniform(-10.0, 10.0))
    scale = float(rng.uniform(0.88, 1.08))
    aspect = float(rng.uniform(0.84, 1.18))
    scale_x = scale * math.sqrt(aspect)
    scale_y = scale / math.sqrt(aspect)
    shear_x = float(rng.uniform(-7.0, 7.0))
    return _affine_glyph(
        image,
        angle=angle,
        translate_x=translate_x,
        translate_y=translate_y,
        scale_x=scale_x,
        scale_y=scale_y,
        shear_x=shear_x,
    )


def _affine_glyph(
    image: Image.Image,
    *,
    angle: float,
    translate_x: float,
    translate_y: float,
    scale_x: float,
    scale_y: float,
    shear_x: float,
) -> Image.Image:
    """Rotate, shear, scale, and shift a grayscale crop with Pillow."""
    source = image.convert("L")
    width, height = source.size
    centre_x = width / 2.0
    centre_y = height / 2.0

    radians = math.radians(angle)
    cos_angle = math.cos(radians)
    sin_angle = math.sin(radians)
    rotation = np.array(
        [[cos_angle, -sin_angle], [sin_angle, cos_angle]],
        dtype=np.float64,
    )
    shear = np.array(
        [[1.0, -math.tan(math.radians(shear_x))], [0.0, 1.0]],
        dtype=np.float64,
    )
    anisotropic = np.diag([scale_x, scale_y])
    forward = anisotropic @ rotation @ shear
    inverse = np.linalg.inv(forward)

    offset_x = centre_x + translate_x
    offset_y = centre_y + translate_y
    a, b = float(inverse[0, 0]), float(inverse[0, 1])
    d, e = float(inverse[1, 0]), float(inverse[1, 1])
    c = centre_x - a * offset_x - b * offset_y
    f = centre_y - d * offset_x - e * offset_y

    return source.transform(
        (width, height),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )
