"""Shared crop framing, normalisation, and augmentation for training data.

Both the EMNIST loader and the synthetic ASCII glyph dataset route their
images through these helpers so real and rendered samples reach InkNet with
the same framing as the live renderer.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .model import INPUT_SIZE, NORM_MEAN, NORM_STD


def fit_glyph(image: Image.Image, size: int = INPUT_SIZE, padding: int = 2) -> Image.Image:
    """Crop to ink, scale to fit, and centre by mass in a white-on-black square.

    Mirrors the final steps of ``ink2text.recognition.render.render_cluster`` so training
    crops and live crops have the same framing.
    """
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


def glyph_tensor(image: Image.Image) -> torch.Tensor:
    """Normalise an already-framed grayscale crop to an InkNet input tensor."""
    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    array = (array - NORM_MEAN) / NORM_STD
    return torch.from_numpy(array).unsqueeze(0)


def input_tensor(image: Image.Image) -> torch.Tensor:
    """Fit an arbitrary grayscale glyph to 64x64 and normalise it."""
    return glyph_tensor(fit_glyph(image))


def augment_glyph(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply one random stroke-weight and affine variation to a glyph."""
    original = image
    roll = rng.random()
    if roll < 0.15:
        image = image.filter(ImageFilter.MaxFilter(3))
    elif roll < 0.23:
        image = image.filter(ImageFilter.MinFilter(3))
        if image.getbbox() is None:
            image = original
    elif roll < 0.30:
        image = image.filter(ImageFilter.GaussianBlur(0.5))
        if image.getbbox() is None:
            image = original

    translate_x = float(rng.uniform(-0.07, 0.07)) * image.width
    translate_y = float(rng.uniform(-0.07, 0.07)) * image.height
    return TF.affine(
        image,
        angle=float(rng.uniform(-8.0, 8.0)),
        translate=[translate_x, translate_y],
        scale=float(rng.uniform(0.9, 1.1)),
        shear=[float(rng.uniform(-5.0, 5.0)), 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )
