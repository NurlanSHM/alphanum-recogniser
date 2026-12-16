"""InkNet model definition, checkpoint loading, and ONNX export.

Together with ``inknet/train.py`` this is the only part of Ink2Text that
imports torch. The recognition, bridge, and CLI modules can run without torch
when the model is not loaded.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from ..recognition.charset import CLASSES, NUM_CLASSES
from ..recognition.decode import Candidate

INPUT_SIZE = 64
NORM_MEAN = 0.1307
NORM_STD = 0.3081


class InkNet(nn.Module):
    """Compact 95-class handwriting classifier with a fixed 64x64 input."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image))


class _ProbabilityWrapper(nn.Module):
    """Normalise raw 0-1 pixels and return softmax probabilities."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(NORM_MEAN))
        self.register_buffer("std", torch.tensor(NORM_STD))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        normalised = (image - self.mean) / self.std
        return torch.softmax(self.model(normalised), dim=1)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchClassifier:
    """Load an InkNet checkpoint and expose the classifier protocol."""

    available = True

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: torch.device | str | None = None,
        top_k: int = 5,
        input_size: int = INPUT_SIZE,
    ) -> None:
        if input_size != INPUT_SIZE:
            raise ValueError(f"InkNet expects a {INPUT_SIZE}x{INPUT_SIZE} input")

        self.device = torch.device(device) if device is not None else default_device()
        self.top_k = max(1, top_k)
        self.charset: tuple[str, ...] = CLASSES

        payload = torch.load(
            Path(checkpoint).expanduser(),
            map_location=self.device,
            weights_only=False,
        )
        state = _extract_state_dict(payload)

        metadata_charset = payload.get("charset") if isinstance(payload, dict) else None
        if metadata_charset is not None:
            charset = tuple(str(char) for char in metadata_charset)
            if charset != CLASSES:
                raise ValueError("checkpoint charset does not match the 95 ASCII classes")
            self.charset = charset

        self.model = InkNet(len(self.charset))
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, images: list[Image.Image]) -> list[list[Candidate]]:
        if not images:
            return []

        results: list[list[Candidate]] = []
        batch_size = 64
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            batch = torch.stack([_to_tensor(image) for image in chunk]).to(self.device)
            with torch.inference_mode():
                probabilities = torch.softmax(self.model(batch), dim=1)
                values, indices = torch.topk(
                    probabilities,
                    k=min(self.top_k, probabilities.shape[1]),
                    dim=1,
                )
            values = values.cpu().tolist()
            indices = indices.cpu().tolist()
            for row_values, row_indices in zip(values, indices):
                results.append(
                    [
                        (self.charset[int(index)], float(value))
                        for value, index in zip(row_values, row_indices)
                    ]
                )
        return results


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    state: object = payload
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                state = candidate
                break
    if not isinstance(state, dict):
        raise ValueError("checkpoint does not contain a state dictionary")
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    array = (array - NORM_MEAN) / NORM_STD
    return torch.from_numpy(array).unsqueeze(0)


def export_onnx(
    model: nn.Module,
    path: str | Path,
    *,
    opset: int = 17,
    input_size: int = INPUT_SIZE,
) -> Path:
    """Export an InkNet to ONNX with normalisation and softmax in the graph."""
    if input_size != INPUT_SIZE:
        raise ValueError(f"InkNet expects a {INPUT_SIZE}x{INPUT_SIZE} input")

    wrapper = _ProbabilityWrapper(model).cpu().eval()
    dummy = torch.rand(1, 1, INPUT_SIZE, INPUT_SIZE)
    target = str(Path(path).expanduser())

    kwargs = {
        "input_names": ["image_0_1"],
        "output_names": ["probabilities"],
        "opset_version": opset,
        "dynamic_axes": {
            "image_0_1": {0: "batch"},
            "probabilities": {0: "batch"},
        },
    }

    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        try:
            torch.onnx.export(wrapper, dummy, target, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy, target, **kwargs)

    return Path(target)
