"""InkNet model definition, checkpoint loading, and ONNX export.

Together with ``inknet/train.py`` this is the only part of Ink2Text that
imports torch. The recognition, bridge, and CLI modules can run without torch
when the model is not loaded.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from ..recognition.charset import CLASSES, NUM_CLASSES
from ..recognition.decode import Candidate
from .preprocess import INPUT_SIZE, NORM_MEAN, NORM_STD


class BasicAttention(nn.Module):
    """Lightweight channel and spatial attention for one feature stage.

    Channel attention learns which feature maps matter (squeeze-and-excite),
    while spatial attention learns where strokes are informative.  Both gates
    are sigmoid-scaled and multiply the input, so the block stays compatible
    with Core ML/ONNX operators and trains from scratch without changing the
    model contract.
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = features.mean(dim=(2, 3), keepdim=True)
        channel_gate = torch.sigmoid(self.channel_mlp(pooled))
        features = features * channel_gate

        average = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)
        spatial_gate = torch.sigmoid(
            self.spatial_conv(torch.cat((average, maximum), dim=1))
        )
        return features * spatial_gate


class ResidualConv(nn.Module):
    """One stride-preserving residual convolution with batch norm."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(features)) + features)


class InkNet(nn.Module):
    """Compact 95-class handwriting classifier with a fixed 64x64 input."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResidualConv(32),
            BasicAttention(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualConv(64),
            BasicAttention(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResidualConv(128),
            BasicAttention(128),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 4 * 4, 256),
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
    cache_predictions = True

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: torch.device | str | None = None,
        top_k: int = NUM_CLASSES,
        input_size: int = INPUT_SIZE,
        allow_legacy: bool = False,
    ) -> None:
        if input_size != INPUT_SIZE:
            raise ValueError(f"InkNet expects a {INPUT_SIZE}x{INPUT_SIZE} input")

        self.device = torch.device(device) if device is not None else default_device()
        self.top_k = max(1, top_k)
        self.charset: tuple[str, ...] = CLASSES

        payload = _load_checkpoint(
            Path(checkpoint).expanduser(),
            self.device,
            allow_legacy=allow_legacy,
        )
        state = _extract_state_dict(payload)

        metadata_charset = payload.get("charset") if isinstance(payload, dict) else None
        if metadata_charset is not None:
            if not isinstance(metadata_charset, (list, tuple)) or not all(
                isinstance(char, str) for char in metadata_charset
            ):
                raise ValueError("checkpoint charset must be a list of characters")
            charset = tuple(metadata_charset)
            if charset != CLASSES:
                raise ValueError("checkpoint charset does not match the 95 ASCII classes")
            self.charset = charset

        self.model = InkNet(len(self.charset))
        try:
            self.model.load_state_dict(state)
        except RuntimeError as error:
            raise ValueError(
                "checkpoint is incompatible with the current InkNet architecture "
                "(4x4 pooled head with residual attention); retrain "
                "checkpoints saved before Beta 0.39"
            ) from error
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


def _load_checkpoint(
    path: Path,
    map_location: torch.device,
    *,
    allow_legacy: bool = False,
) -> object:
    """Load a checkpoint with ``weights_only=True`` by default.

    Checkpoints written by ``ink2text.inknet.train`` contain only tensors and
    primitive metadata, so the restricted loader is sufficient.  Foreign or
    older files that pickle arbitrary objects are rejected unless the caller
    explicitly opts in to ``allow_legacy`` for a trusted local file.
    """
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except FileNotFoundError:
        raise
    except Exception as error:
        if allow_legacy:
            warnings.warn(
                "loading checkpoint with weights_only=False because allow_legacy=True; "
                "only use trusted checkpoint files",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                return torch.load(
                    path,
                    map_location=map_location,
                    weights_only=False,
                )
            except FileNotFoundError:
                raise
            except Exception as legacy_error:
                raise ValueError(
                    f"could not load checkpoint {path}: {legacy_error}"
                ) from legacy_error
        raise ValueError(
            f"could not safely load checkpoint {path} with weights_only=True; "
            "use a checkpoint saved by ink2text.inknet.train, a plain state "
            "dictionary, or allow_legacy=True for a trusted file"
        ) from error


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    state: object = payload
    if isinstance(payload, dict):
        wrapper_keys = [
            key
            for key in ("model_state_dict", "state_dict", "model")
            if key in payload
        ]
        dict_keys = [
            key for key in wrapper_keys if isinstance(payload[key], dict)
        ]
        if len(dict_keys) > 1 or (dict_keys and len(wrapper_keys) > 1):
            raise ValueError(
                "checkpoint contains multiple or ambiguous state dictionary keys: "
                + ", ".join(wrapper_keys)
            )
        if dict_keys:
            state = payload[dict_keys[0]]
        elif wrapper_keys and not all(
            isinstance(value, torch.Tensor) for value in payload.values()
        ):
            raise ValueError(
                f"checkpoint {wrapper_keys[0]!r} must be a state dictionary"
            )
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint does not contain a state dictionary")
    extracted: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("checkpoint state keys must be strings")
        if not key:
            raise ValueError("checkpoint state keys must not be empty")
        if not isinstance(value, torch.Tensor):
            raise ValueError("checkpoint state values must be tensors")
        name = key[7:] if key.startswith("module.") else key
        if not name:
            raise ValueError("checkpoint state keys must not be empty")
        if name in extracted:
            raise ValueError(
                f"checkpoint state contains duplicate key {name!r} after prefix normalization"
            )
        extracted[name] = value
    return extracted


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


def export_coreml(
    model: nn.Module,
    path: str | Path,
    *,
    minimum_deployment_target: str = "iOS17",
    compute_precision: str = "float32",
    input_size: int = INPUT_SIZE,
) -> Path:
    """Export an InkNet to a Core ML ``.mlpackage`` bundle.

    The package takes a single 1x64x64 grayscale crop in ``[0, 1]`` named
    ``image_0_1`` and returns 95 probabilities named ``probabilities``.
    Normalisation and softmax are part of the graph, matching the ONNX
    contract. Core ML accepts a fixed batch shape here; callers batch by
    calling ``prediction`` per crop.
    """
    if input_size != INPUT_SIZE:
        raise ValueError(f"InkNet expects a {INPUT_SIZE}x{INPUT_SIZE} input")
    target_path = Path(path).expanduser()
    if target_path.suffix != ".mlpackage":
        raise ValueError("Core ML export path must end in .mlpackage")

    try:
        import coremltools as ct
    except ImportError as error:
        raise RuntimeError(
            "Core ML export requires the optional coremltools package. "
            "Install requirements-coreml.txt with Python 3.12 on macOS."
        ) from error

    deployment = getattr(ct.target, minimum_deployment_target, None)
    if deployment is None:
        raise ValueError(
            f"unknown Core ML deployment target {minimum_deployment_target!r}; "
            "use a ct.target name such as iOS17"
        )
    precision = getattr(ct.precision, compute_precision.upper(), None)
    if precision is None:
        raise ValueError("compute_precision must be 'float32' or 'float16'")

    wrapper = _ProbabilityWrapper(model).cpu().eval()
    dummy = torch.zeros(1, 1, INPUT_SIZE, INPUT_SIZE)
    try:
        with torch.inference_mode():
            program = torch.export.export(wrapper, (dummy,))
        if hasattr(program, "run_decompositions"):
            program = program.run_decompositions({})
        mlmodel = ct.convert(
            program,
            convert_to="mlprogram",
            minimum_deployment_target=deployment,
            inputs=[
                ct.TensorType(
                    name="image_0_1",
                    shape=(1, 1, INPUT_SIZE, INPUT_SIZE),
                )
            ],
            outputs=[ct.TensorType(name="probabilities")],
            compute_precision=precision,
        )
    except Exception as error:  # noqa: BLE001 - optional backend has many error types
        raise RuntimeError(f"Core ML export failed: {error}") from error

    mlmodel.short_description = (
        "InkNet handwritten printable-ASCII character classifier "
        "(64x64 grayscale crop, 95 probabilities)."
    )
    mlmodel.input_description["image_0_1"] = (
        "64x64 grayscale glyph crop, raw pixel values in [0, 1]"
    )
    mlmodel.output_description["probabilities"] = (
        "Softmax probabilities for the 95 printable ASCII classes"
    )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=target_path.name + ".",
            suffix=".tmp",
            dir=target_path.parent,
        )
    )
    try:
        bundle = temporary / "model.mlpackage"
        mlmodel.save(str(bundle))
        if target_path.exists():
            if target_path.is_dir():
                shutil.rmtree(target_path)
            else:
                target_path.unlink()
        os.replace(bundle, target_path)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target_path


def build_export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ink2text.inknet.model",
        description="Export a trained InkNet checkpoint to ONNX and/or Core ML.",
    )
    parser.add_argument("--checkpoint", required=True, help="InkNet checkpoint path")
    parser.add_argument("--onnx", metavar="PATH", help="write an ONNX model here")
    parser.add_argument(
        "--coreml",
        metavar="PATH.mlpackage",
        help="write a Core ML mlprogram package here",
    )
    parser.add_argument(
        "--minimum-deployment-target",
        default="iOS17",
        help="Core ML target name such as iOS17 (default: iOS17)",
    )
    parser.add_argument(
        "--compute-precision",
        choices=("float32", "float16"),
        default="float32",
        help="Core ML compute precision (default: float32)",
    )
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="opt in to loading a trusted legacy pickle checkpoint",
    )
    return parser


def export_main(argv: list[str] | None = None) -> int:
    parser = build_export_parser()
    args = parser.parse_args(argv)
    if not args.onnx and not args.coreml:
        parser.error("specify --onnx and/or --coreml")

    classifier = TorchClassifier(
        args.checkpoint,
        device="cpu",
        allow_legacy=args.allow_legacy,
    )
    if args.onnx:
        written = export_onnx(classifier.model, args.onnx)
        print(f"Wrote ONNX model to {written}")
    if args.coreml:
        written = export_coreml(
            classifier.model,
            args.coreml,
            minimum_deployment_target=args.minimum_deployment_target,
            compute_precision=args.compute_precision,
        )
        print(f"Wrote Core ML model to {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(export_main())
