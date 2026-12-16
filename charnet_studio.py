#!/usr/bin/env python3
"""CharNet Studio - one-file character recognition studio.

Combines the old main.py (drawing app), live_web.py (live network view),
train.py (training), draw_web.py (SVG diagram) and export.py (ONNX) into a
single, self-contained application.

Usage:
    python charnet_studio.py                  # open the studio
    python charnet_studio.py --train          # train from the terminal
    python charnet_studio.py --export-onnx    # export the current weights
    python charnet_studio.py --train --export-onnx --epochs 20

The GUI has three columns:
    - draw + predict + correct
    - live, zoomable network visualisation
    - training controls, accuracy chart and log
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import os
import queue
import re
import shutil
import ssl
import string
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageTk
from torch.utils.data import DataLoader

# The NIST downloader used by torchvision can hit an unreliable certificate
# chain on some Python installs. The Hugging Face mirror is tried first; SSL
# verification is only relaxed for the torchvision fallback below.


# ============================================================================
# Configuration
# ============================================================================

APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "charnet32.pth"
CORRECTION_PATH = APP_DIR / "charnet32_corrections.pt"
DATA_DIR = APP_DIR / "data"

EMNIST_SPLIT = "balanced"
EMNIST_MIRROR = "https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/main"
EMNIST_RAW_FILES = (
    "emnist-balanced-train-images-idx3-ubyte",
    "emnist-balanced-train-labels-idx1-ubyte",
    "emnist-balanced-test-images-idx3-ubyte",
    "emnist-balanced-test-labels-idx1-ubyte",
)

# EMNIST-balanced merges upper/lower-case lookalikes. Sorted() matches the
# exact order torchvision uses for this split (digits, A-Z, a,b,d,...).
CHAR_CLASSES = sorted(
    set(string.digits + string.ascii_letters)
    - {"c", "i", "j", "k", "l", "m", "o", "p", "s", "u", "v", "w", "x", "y", "z"}
)
NUM_CLASSES = len(CHAR_CLASSES)
assert NUM_CLASSES == 47, NUM_CLASSES

EMNIST_TRANSPOSE = True

BATCH_SIZE = 128
LEARNING_RATE = 0.001
DEFAULT_EPOCHS = 15
WEIGHT_DECAY = 1e-4

NORM_MEAN = 0.1307
NORM_STD = 0.3081

CANVAS_SIZE = 280
MODEL_SIZE = 32
GLYPH_BOX = 20
BRUSH_WIDTH = 18
MIN_BRUSH = 7
MAX_BRUSH = 32

TOP_K = 5
FEATURE_DIM = 128

CORRECTION_LIMIT = 200
CORRECTION_THRESHOLD = 0.90
CORRECTION_BLEND = 0.90
CORRECTION_TEMPERATURE = 0.03
CORRECTION_DUPLICATE = 0.995

# Training bounds: typing 10**9 into a spinbox used to start a run that could
# never finish, and huge batches/learning rates crashed or produced NaNs.
MAX_EPOCHS = 1000
MAX_BATCH_SIZE = 8192
MIN_LR = 1e-9
MAX_LR = 1.0

# Palette - the UI is deliberately monochrome; only the network keeps colour.
APP_BG = "#050505"
CARD_BG = "#101011"
CARD_BG_ALT = "#18181a"
CANVAS_BG = "#050505"
BORDER = "#2b2b2e"
TEXT = "#f5f5f5"
MUTED = "#a1a1aa"
FAINT = "#71717a"
ACCENT = "#fafafa"
ACCENT_SOFT = "#d4d4d8"
AMBER = "#d4d4d8"

# Network-only colours
NET_POS = "#22d3ee"
NET_NEG = "#fb7185"
NET_TOP = "#34d399"
NET_ACTIVE = "#38bdf8"
NET_ACTIVE_SOFT = "#7dd3fc"
NODE_BASE = "#223049"
NODE_EDGE = "#33445f"
EDGE_BASE = "#172236"

# Kept as aliases used by the network visualisation.
CYAN = NET_POS
GREEN = NET_TOP
RED = NET_NEG

UI_FONT = ("Helvetica", 11)
UI_FONT_SMALL = ("Helvetica", 9)
UI_FONT_BOLD = ("Helvetica", 12, "bold")
MONO_FONT = ("Menlo", 9)


# ============================================================================
# Model
# ============================================================================

class CharNet32(nn.Module):
    """Small CNN that recognises 47 digits/letters from a 32x32 image."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                       # 16 x 16

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                       # 8 x 8

            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                       # 4 x 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64 * 4 * 4, FEATURE_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(FEATURE_DIM, num_classes),
        )

    def _forward_impl(self, x):
        x = self.features(x)
        flat = self.classifier[1](self.classifier[0](x))  # flatten + dropout
        hidden = self.classifier[3](self.classifier[2](flat))
        logits = self.classifier[5](self.classifier[4](hidden))
        return logits, flat, hidden

    def forward(self, x):
        return self._forward_impl(x)[0]

    def forward_with_activations(self, x):
        return self._forward_impl(x)


# ============================================================================
# Dataset helpers
# ============================================================================

def _upright(img):
    return img.transpose(Image.Transpose.TRANSPOSE)


def _training_transform():
    steps = []
    if EMNIST_TRANSPOSE:
        steps.append(transforms.Lambda(_upright))
    steps.extend([
        transforms.RandomAffine(
            degrees=10,
            translate=(0.08, 0.08),
            scale=(0.90, 1.10),
            shear=7,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        ),
        transforms.Pad(2),                       # 28 -> 32
        transforms.ToTensor(),
        transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
    ])
    return transforms.Compose(steps)


def _evaluation_transform():
    steps = []
    if EMNIST_TRANSPOSE:
        steps.append(transforms.Lambda(_upright))
    steps.extend([
        transforms.Pad(2),
        transforms.ToTensor(),
        transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
    ])
    return transforms.Compose(steps)


def _idx_header(path: Path, images: bool) -> bool:
    """Return True when *path* looks like a complete IDX file, not a stub."""
    expected = b"\x00\x00\x08\x03" if images else b"\x00\x00\x08\x01"
    minimum = 4096 if images else 64
    try:
        if path.stat().st_size < minimum:
            return False
        with open(path, "rb") as handle:
            return handle.read(4) == expected
    except OSError:
        return False


def _emnist_file_is_valid(path: Path) -> bool:
    return _idx_header(path, "images" in path.name)


def _ensure_emnist_files() -> None:
    """Fetch EMNIST-balanced IDX files when missing or corrupt.

    A killed download used to leave zero-byte files behind, which the old
    ``exists()`` check then accepted forever. Every file is now validated by
    its IDX header and decompressed into a temporary file before the final
    rename, so an interrupted run cannot poison the cache.
    """
    raw_folder = DATA_DIR / "EMNIST" / "raw"
    raw_folder.mkdir(parents=True, exist_ok=True)

    invalid = [
        name for name in EMNIST_RAW_FILES
        if not _emnist_file_is_valid(raw_folder / name)
    ]
    if not invalid:
        return

    for name in invalid:
        (raw_folder / name).unlink(missing_ok=True)

    print("Downloading EMNIST-balanced from mirror...")
    for name in invalid:
        url = f"{EMNIST_MIRROR}/{name}.gz"
        gz_path = raw_folder / f"{name}.gz"
        out_path = raw_folder / name

        print("  ", name, flush=True)
        torch.hub.download_url_to_file(url, str(gz_path))

        fd, part_name = tempfile.mkstemp(
            dir=raw_folder, prefix=name + ".", suffix=".part"
        )
        os.close(fd)
        part_path = Path(part_name)
        try:
            with gzip.open(gz_path, "rb") as source:
                with open(part_path, "wb") as destination:
                    shutil.copyfileobj(source, destination)

            if not _emnist_file_is_valid(part_path):
                raise RuntimeError(
                    f"Downloaded {name} is not a valid IDX file; "
                    "the mirror returned a corrupt or truncated file."
                )
            os.replace(part_path, out_path)
        finally:
            part_path.unlink(missing_ok=True)
            gz_path.unlink(missing_ok=True)



def _load_emnist(train: bool, transform):
    try:
        _ensure_emnist_files()
    except Exception as error:
        print("Mirror download failed:", error)
        print("Falling back to torchvision's downloader...\n")
        # torchvision downloads from the NIST server, whose certificate chain
        # is broken on some Python installs. Relax verification only here.
        default_context = ssl._create_default_https_context
        ssl._create_default_https_context = ssl._create_unverified_context
        try:
            dataset = _torchvision_emnist(train, transform)
        finally:
            ssl._create_default_https_context = default_context
    else:
        dataset = _torchvision_emnist(train, transform)

    targets = torch.as_tensor(dataset.targets)
    if targets.numel() and int(targets.min()) == 1:
        dataset.targets = targets - 1

    return dataset


def _torchvision_emnist(train: bool, transform):
    return torchvision.datasets.EMNIST(
        root=str(DATA_DIR),
        split=EMNIST_SPLIT,
        train=train,
        download=True,
        transform=transform,
    )


def build_emnist_datasets():
    return (
        _load_emnist(True, _training_transform()),
        _load_emnist(False, _evaluation_transform()),
    )


# ============================================================================
# Training
# ============================================================================

class TrainingCancelled(Exception):
    """Raised inside the training loop when the user presses Stop."""


def validate_training_args(epochs: int, batch_size: int, lr: float) -> None:
    """Reject settings that would produce a broken or destructive run."""
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("Epochs must be a positive integer.")
    if epochs > MAX_EPOCHS:
        raise ValueError(f"Epochs must be at most {MAX_EPOCHS}.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")
    if batch_size > MAX_BATCH_SIZE:
        raise ValueError(f"Batch size must be at most {MAX_BATCH_SIZE}.")
    try:
        lr_ok = math.isfinite(lr) and MIN_LR <= lr <= MAX_LR
    except TypeError:
        lr_ok = False
    if not lr_ok:
        raise ValueError(
            f"Learning rate must be a finite number between {MIN_LR:g} "
            f"and {MAX_LR:g}."
        )


def _fsync_directory(path: Path) -> None:
    """Best-effort fsync of a directory so a rename survives power loss."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _atomic_write(path, writer, backup: bool = False) -> Path:
    """Write through a unique temporary file, then rename into place.

    Each caller gets its own temporary name, so two windows or threads can no
    longer clobber each other's ``<target>.tmp`` file. Data is flushed and
    fsynced before the rename, and an existing target can be copied to a
    ``*_backup`` file first.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(temporary_path)
        with open(temporary_path, "rb") as handle:
            os.fsync(handle.fileno())
        if backup and path.exists():
            shutil.copy2(path, path.with_name(f"{path.stem}_backup{path.suffix}"))
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def save_state_dict(state, path, backup: bool = False) -> Path:
    """Write a state dict atomically and return the final path."""
    return _atomic_write(path, lambda target: torch.save(state, target), backup)



def evaluate(model, loader, device, should_stop=None) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            if should_stop is not None and should_stop():
                raise TrainingCancelled
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / max(total, 1)


def preflight_save_path(path: Path) -> None:
    """Fail before a long run starts if the checkpoint directory is unwritable."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, probe_name = tempfile.mkstemp(
            dir=path.parent, prefix=".charnet-write-test-"
        )
        os.close(descriptor)
        Path(probe_name).unlink(missing_ok=True)
    except OSError as error:
        raise OSError(
            f"Cannot write to {path.parent}: {error}. "
            "Move the project to a writable folder or free some disk space."
        ) from error


def train_model(
    device,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    save_path=MODEL_PATH,
    report=None,
    should_stop=None,
    seed: int | None = None,
    initial_state=None,
    backup: bool = True,
):
    """Train CharNet32 and report progress through ``report``.

    ``report`` receives dictionaries such as::

        {"type": "epoch", "epoch": 1, "loss": 0.42, ...}

    ``should_stop`` is polled before dataset loading, before every batch and
    during evaluation, so Stop is honoured in every phase.

    Every improvement is written to ``<name>_best<suffix>`` immediately, and
    a resumable checkpoint (weights + optimizer + epoch) to
    ``<name>_resume<suffix>``. A crash or a closed window therefore keeps all
    completed epochs. The final model is saved atomically and the previous
    file is copied to ``<name>_backup<suffix>`` first.

    ``initial_state`` lets the GUI continue from the currently loaded model
    instead of starting from random weights.
    """
    validate_training_args(epochs, batch_size, lr)

    report = report or (lambda event: None)
    save_path = Path(save_path)
    best_path = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")
    resume_path = save_path.with_name(
        f"{save_path.stem}_resume{save_path.suffix}"
    )

    def emit(kind: str, **payload):
        report({"type": kind, **payload})

    def check_stop():
        if should_stop is not None and should_stop():
            raise TrainingCancelled

    if seed is not None:
        torch.manual_seed(seed)

    preflight_save_path(save_path)
    check_stop()

    emit("log", message=f"Loading EMNIST-{EMNIST_SPLIT} ({NUM_CLASSES} classes)...")
    train_dataset, test_dataset = build_emnist_datasets()
    check_stop()

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError(
            "The EMNIST dataset is empty. Delete data/EMNIST and try again."
        )

    emit(
        "log",
        message=(
            f"Dataset ready: {len(train_dataset):,} train / "
            f"{len(test_dataset):,} test images."
        ),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=512, shuffle=False, num_workers=0
    )

    model = CharNet32().to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
        emit("log", message="Starting from the currently loaded weights.")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )

    emit("log", message=f"Training {epochs} epoch(s) on {device}...")

    best_accuracy = -1.0
    best_state = None

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            total_batches = len(train_loader)

            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                check_stop()

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        "Training produced a non-finite loss. Lower the "
                        "learning rate; the saved checkpoint was not touched."
                    )

                total_loss += loss_value
                predictions = outputs.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

                if batch_index % 20 == 0 or batch_index == total_batches:
                    emit(
                        "batch",
                        epoch=epoch,
                        epochs=epochs,
                        batch=batch_index,
                        total_batches=total_batches,
                        loss=loss_value,
                        accuracy=100.0 * correct / max(total, 1),
                    )

            scheduler.step()

            train_accuracy = 100.0 * correct / max(total, 1)
            average_loss = total_loss / max(total_batches, 1)
            test_accuracy = evaluate(
                model, test_loader, device, should_stop=should_stop
            )
            if not math.isfinite(test_accuracy):
                raise FloatingPointError(
                    "Evaluation produced a non-finite accuracy; aborting "
                    "before the checkpoint is replaced."
                )

            if test_accuracy > best_accuracy:
                best_accuracy = test_accuracy
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                try:
                    save_state_dict(best_state, best_path)
                    save_state_dict(
                        {
                            "state_dict": best_state,
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "test_accuracy": best_accuracy,
                        },
                        resume_path,
                    )
                except Exception as error:
                    emit("log", message=f"Could not save best checkpoint: {error}")
                else:
                    emit(
                        "best",
                        path=str(best_path),
                        epoch=epoch,
                        test_accuracy=best_accuracy,
                    )

            current_lr = optimizer.param_groups[0]["lr"]

            emit(
                "epoch",
                epoch=epoch,
                epochs=epochs,
                loss=average_loss,
                train_accuracy=train_accuracy,
                test_accuracy=test_accuracy,
                learning_rate=current_lr,
            )
    except (TrainingCancelled, KeyboardInterrupt):
        if best_state is not None:
            interrupted_path = save_path.with_name(
                f"{save_path.stem}_stopped{save_path.suffix}"
            )
            try:
                save_state_dict(best_state, interrupted_path)
            except Exception as error:
                emit("log", message=f"Could not save interrupted checkpoint: {error}")
            else:
                emit(
                    "checkpoint",
                    path=str(interrupted_path),
                    test_accuracy=best_accuracy,
                )
        raise

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_state = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }

    model.eval()
    save_state_dict(best_state, save_path, backup=backup)

    emit("done", path=str(save_path), test_accuracy=max(best_accuracy, 0.0))
    return model, max(best_accuracy, 0.0)



def load_model(device, path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"{path.name} is not a valid checkpoint: {error}") from error

    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a state dict.")

    # Accept common checkpoint wrappers and DataParallel prefixes.
    for key in ("state_dict", "model_state_dict"):
        nested = state.get(key)
        if isinstance(nested, dict):
            state = nested
            break

    state = {
        str(key).removeprefix("module."): value
        for key, value in state.items()
        if torch.is_tensor(value)
    }

    if not state:
        raise ValueError("Checkpoint contains no tensors.")

    for key, value in state.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(
                f"Checkpoint contains non-finite weights ({key}). "
                "The file is corrupt or training diverged."
            )

    model = CharNet32().to(device)
    try:
        model.load_state_dict(state)
    except RuntimeError as error:
        raise ValueError(
            f"{path.name} does not match CharNet32: {error}"
        ) from error
    model.eval()
    return model



def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# ============================================================================
# Canvas preprocessing
# ============================================================================

def preprocess_image(image: Image.Image):
    """Crop, scale to a 20px glyph, centre by mass and pad to 32x32.

    This is the single preprocessing path used by both drawing and training
    inspection, so the model sees exactly what it was trained on.
    """
    bbox = image.getbbox()
    if bbox is None:
        return None

    glyph = image.crop(bbox)
    width, height = glyph.size
    scale = GLYPH_BOX / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resample = (
        Image.Resampling.LANCZOS if scale > 1 else Image.Resampling.BOX
    )
    glyph = glyph.resize((new_width, new_height), resample)
    glyph = glyph.point(lambda pixel: 0 if pixel < 20 else pixel)

    data = torch.frombuffer(
        bytearray(glyph.tobytes()), dtype=torch.uint8
    ).clone().reshape(new_height, new_width).float()

    total_mass = data.sum().item()
    if total_mass > 0:
        xs = torch.arange(new_width, dtype=torch.float32)
        ys = torch.arange(new_height, dtype=torch.float32)
        centre_x = float((data.sum(dim=0) * xs).sum() / total_mass)
        centre_y = float((data.sum(dim=1) * ys).sum() / total_mass)
    else:
        centre_x = new_width / 2
        centre_y = new_height / 2

    offset_x = int(round(13.5 - centre_x))
    offset_y = int(round(13.5 - centre_y))
    offset_x = max(0, min(28 - new_width, offset_x))
    offset_y = max(0, min(28 - new_height, offset_y))

    centred = Image.new("L", (28, 28), 0)
    centred.paste(glyph, (offset_x, offset_y))

    padded = Image.new("L", (MODEL_SIZE, MODEL_SIZE), 0)
    padded.paste(centred, (2, 2))

    tensor = torch.frombuffer(
        bytearray(padded.tobytes()), dtype=torch.uint8
    ).clone().float()
    tensor = tensor.reshape(1, 1, MODEL_SIZE, MODEL_SIZE) / 255.0
    return (tensor - NORM_MEAN) / NORM_STD


def tensor_to_preview(tensor: torch.Tensor, size: int = 64) -> Image.Image:
    raw = tensor.detach().cpu()[0, 0]
    raw = (raw * NORM_STD + NORM_MEAN).clamp(0, 1).mul(255).to(torch.uint8)
    image = Image.fromarray(raw.numpy())
    return image.resize((size, size), Image.Resampling.NEAREST)


# ============================================================================
# Correction memory
# ============================================================================

def model_fingerprint(model) -> str:
    """Stable hash of a model's weights, used to detect stale corrections."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(
            value.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


class CorrectionMemory:
    """Feature prototypes that nudge predictions without changing weights."""

    def __init__(self, path=CORRECTION_PATH):
        self.path = Path(path)
        self.features: list[torch.Tensor] = []
        self.labels: list[int] = []
        self.fingerprint = None
        self.load_error = None
        self._load()

    @property
    def count(self) -> int:
        return len(self.features)

    def _backup_corrupt(self) -> None:
        try:
            backup = self.path.with_name(self.path.name + ".corrupt")
            shutil.copy2(self.path, backup)
        except OSError:
            return

    def _load(self):
        if not self.path.exists():
            return

        try:
            data = torch.load(
                self.path, map_location="cpu", weights_only=True
            )
            features = data.get("features", [])
            labels = data.get("labels", [])
            fingerprint = data.get("fingerprint")
            if isinstance(fingerprint, str):
                self.fingerprint = fingerprint

            if isinstance(features, torch.Tensor):
                features = [features[index] for index in range(features.size(0))]
            if isinstance(labels, torch.Tensor):
                labels = labels.tolist()

            skipped = 0
            for feature, label in zip(features, labels):
                label = int(label)
                if not 0 <= label < NUM_CLASSES:
                    skipped += 1
                    continue
                vector = torch.as_tensor(feature, dtype=torch.float32).reshape(-1)
                if vector.numel() != FEATURE_DIM:
                    skipped += 1
                    continue
                if not torch.isfinite(vector).all() or float(vector.norm()) == 0.0:
                    skipped += 1
                    continue
                self.features.append(F.normalize(vector, dim=0))
                self.labels.append(label)

            self.features = self.features[-CORRECTION_LIMIT:]
            self.labels = self.labels[-CORRECTION_LIMIT:]
            if skipped:
                self.load_error = (
                    f"{skipped} invalid correction prototype(s) were skipped."
                )
                self._backup_corrupt()
        except Exception as error:
            self.load_error = f"Could not load corrections: {error}"
            self._backup_corrupt()
            self.features = []
            self.labels = []

    def save(self, fingerprint: str | None = None):
        if fingerprint is not None:
            self.fingerprint = fingerprint
        if self.features:
            features = torch.stack(self.features).cpu()
            labels = torch.tensor(self.labels, dtype=torch.long)
        else:
            features = torch.empty(0, FEATURE_DIM)
            labels = torch.empty(0, dtype=torch.long)

        payload = {
            "features": features,
            "labels": labels,
            "fingerprint": self.fingerprint,
        }
        save_state_dict(payload, self.path)

    def reset(self):
        self.path.unlink(missing_ok=True)
        self.features = []
        self.labels = []
        self.fingerprint = None
        self.load_error = None

    def add(self, feature: torch.Tensor, label: int):
        feature = feature.detach().cpu().reshape(-1)
        if feature.numel() != FEATURE_DIM:
            raise ValueError(
                f"Correction must have {FEATURE_DIM} features, "
                f"got {feature.numel()}."
            )
        if not torch.isfinite(feature).all() or float(feature.norm()) == 0.0:
            raise ValueError("Cannot store a non-finite or empty correction.")
        feature = F.normalize(feature, dim=0)

        if self.features:
            memory = torch.stack(self.features)
            similar = (memory @ feature) >= CORRECTION_DUPLICATE
            same_label = torch.tensor(self.labels, dtype=torch.long) == int(label)
            # Only replace near-duplicates of the same class. Exact duplicates
            # are corrections of the same drawing, so the newest label wins.
            exact = torch.tensor(
                [torch.equal(item, feature) for item in self.features]
            )
            keep = ~(similar & same_label) & ~exact
            self.features = [
                item for item, item_keep in zip(self.features, keep.tolist())
                if item_keep
            ]
            self.labels = [
                item for item, item_keep in zip(self.labels, keep.tolist())
                if item_keep
            ]

        self.features.append(feature)
        self.labels.append(int(label))

        if len(self.features) > CORRECTION_LIMIT:
            self.features = self.features[-CORRECTION_LIMIT:]
            self.labels = self.labels[-CORRECTION_LIMIT:]

    def blend(self, probabilities: torch.Tensor, features: torch.Tensor):
        if not self.features:
            return probabilities
        if (
            not torch.isfinite(probabilities).all()
            or not torch.isfinite(features).all()
        ):
            return probabilities


        device = probabilities.device
        memory = torch.stack(
            [feature.to(device) for feature in self.features]
        )
        labels = torch.tensor(
            self.labels, dtype=torch.long, device=device
        )

        similarity = features @ memory.T
        class_similarity = torch.full(
            (features.size(0), NUM_CLASSES), -1.0, device=device
        )

        for label in torch.unique(labels).tolist():
            mask = labels == label
            class_similarity[:, label] = similarity[:, mask].max(dim=1).values

        best_similarity = class_similarity.max(dim=1).values
        neighbour_probabilities = torch.softmax(
            class_similarity / CORRECTION_TEMPERATURE, dim=1
        )

        strength = CORRECTION_BLEND * (
            (best_similarity - CORRECTION_THRESHOLD)
            / (1.0 - CORRECTION_THRESHOLD)
        ).clamp(0, 1)

        return (
            (1.0 - strength.unsqueeze(1)) * probabilities
            + strength.unsqueeze(1) * neighbour_probabilities
        )


# ============================================================================
# Small utilities
# ============================================================================

def mix_color(first: str, second: str, amount: float) -> str:
    amount = max(0.0, min(1.0, amount))
    a = tuple(int(first[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(second[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(
        f"{round(x + (y - x) * amount):02x}" for x, y in zip(a, b)
    )


def human_params(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    return f"{count / 1_000:.0f}K"


# ============================================================================
# Rounded, monochrome UI primitives
# ============================================================================

def _widget_bg(widget) -> str:
    try:
        return str(widget.cget("bg"))
    except (tk.TclError, AttributeError):
        return CARD_BG


def rounded_rect_points(x1, y1, x2, y2, radius, steps=8):
    """Points for a crisp rounded rectangle (no smooth-polygon wobble)."""
    radius = max(0.0, min(float(radius), (x2 - x1) / 2, (y2 - y1) / 2))
    points = []
    corners = (
        (x2 - radius, y1 + radius, -90, 0),
        (x2 - radius, y2 - radius, 0, 90),
        (x1 + radius, y2 - radius, 90, 180),
        (x1 + radius, y1 + radius, 180, 270),
    )
    for cx, cy, start, end in corners:
        for step in range(steps + 1):
            angle = math.radians(start + (end - start) * step / steps)
            points.extend((
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle),
            ))
    return points


class Tooltip:
    """A small delayed tooltip used by info dots and buttons."""

    def __init__(self, widget, text, delay=320, wraplength=280):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.wraplength = wraplength
        self._after_id = None
        self._window = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        self._after_id = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._window is not None or not self.widget.winfo_exists():
            return

        window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        try:
            window.attributes("-topmost", True)
        except tk.TclError:
            pass

        border = tk.Frame(window, bg=BORDER, bd=0)
        border.pack()
        label = tk.Label(
            border, text=self.text, bg=CARD_BG_ALT, fg=TEXT,
            font=("Helvetica", 9), justify="left",
            wraplength=self.wraplength, padx=10, pady=7,
        )
        label.pack(padx=1, pady=1)

        window.update_idletasks()
        width = window.winfo_reqwidth()
        height = window.winfo_reqheight()
        x = self.widget.winfo_rootx() + self.widget.winfo_width() // 2
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        x = min(max(8, x - width // 2),
                self.widget.winfo_screenwidth() - width - 8)
        y = min(y, self.widget.winfo_screenheight() - height - 8)
        window.geometry(f"+{x}+{y}")
        self._window = window

    def _hide(self, _event=None):
        self._cancel()
        if self._window is not None:
            try:
                self._window.destroy()
            except tk.TclError:
                pass
            self._window = None


class InfoDot(tk.Canvas):
    """A tiny circled i with an explanatory tooltip."""

    def __init__(self, master, text, size=15, **kwargs):
        super().__init__(
            master, width=size, height=size, bg=_widget_bg(master),
            highlightthickness=0, bd=0, cursor="question_arrow",
            takefocus=0, **kwargs,
        )
        self._size = size
        self.create_oval(
            2, 2, size - 2, size - 2, outline=FAINT, width=1,
        )
        self.create_text(
            size / 2, size / 2, text="i", fill=MUTED,
            font=("Helvetica", 8, "bold"),
        )
        Tooltip(self, text)


class RoundedPanel(tk.Frame):
    """A rounded card/panel whose content lives in ``.inner``."""

    def __init__(
        self, master, fill=CARD_BG, outline=BORDER, radius=20,
        padding=12, bg=None, **kwargs,
    ):
        outer_bg = bg if bg is not None else _widget_bg(master)
        super().__init__(
            master, bg=outer_bg, bd=0, highlightthickness=0, **kwargs
        )
        self.fill = fill
        self.outline = outline
        self.radius = radius
        self.padding = padding
        self.outer_bg = outer_bg

        self.canvas = tk.Canvas(
            self, bg=outer_bg, highlightthickness=0, bd=0,
        )
        self.canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.canvas.tk.call("lower", self.canvas._w)

        self.inner = tk.Frame(
            self, bg=fill, bd=0, highlightthickness=0,
        )
        self.inner.pack(
            fill="both", expand=True, padx=padding, pady=padding,
        )
        self.canvas.tk.call("lower", self.canvas._w)
        self.canvas.bind("<Configure>", self._redraw)
        self.bind("<Configure>", self._redraw)

    def _redraw(self, _event=None):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width < 4 or height < 4:
            return
        self.canvas.delete("panel")
        points = rounded_rect_points(
            1, 1, width - 1, height - 1, self.radius
        )
        self.canvas.create_polygon(
            points, fill=self.fill, outline=self.outline,
            width=1, tags=("panel",),
        )


class RoundedButton(tk.Canvas):
    """Canvas button with genuinely rounded corners and hover states."""

    PALETTE = {
        "primary": {
            "fill": "#f5f5f5", "hover": "#ffffff", "press": "#d4d4d8",
            "text": "#09090b", "border": "#f5f5f5",
        },
        "secondary": {
            "fill": "#1b1b1e", "hover": "#26262a", "press": "#151517",
            "text": TEXT, "border": "#36363b",
        },
        "ghost": {
            "fill": CARD_BG, "hover": "#1c1c1f", "press": "#151517",
            "text": MUTED, "border": "",
        },
        "char": {
            "fill": "#1b1b1e", "hover": "#2a2a2e", "press": "#151517",
            "text": TEXT, "border": "#2f2f34",
        },
        "danger": {
            "fill": "#1b1b1e", "hover": "#26262a", "press": "#151517",
            "text": TEXT, "border": "#4a4a4f",
        },
    }

    def __init__(
        self, master, text="", command=None, style="secondary",
        width=None, height=None, radius=10, font=UI_FONT,
        padding=(14, 7), tooltip=None, **kwargs,
    ):
        outer_bg = kwargs.pop("bg", None) or _widget_bg(master)
        super().__init__(
            master, bg=outer_bg, highlightthickness=0, bd=0,
            width=1, height=1, takefocus=1, cursor="hand2", **kwargs,
        )
        self._text = text
        self._command = command
        self._style = style
        self._radius = radius
        self._font = font
        self._font_obj = tkfont.Font(font=font)
        self._padding = padding
        self._char_width = width
        self._fixed_height = height
        self._state = "normal"
        self._hover = False
        self._pressed = False
        self._outer_bg = outer_bg

        self._apply_size()
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", lambda event: self._draw())
        self.bind("<FocusIn>", lambda event: self._draw())
        self.bind("<FocusOut>", lambda event: self._draw())
        self.bind("<Return>", self._keyboard_activate)
        self.bind("<space>", self._keyboard_activate)
        if tooltip:
            Tooltip(self, tooltip)
        self._draw()

    def _keyboard_activate(self, _event=None):
        """Activate the button and stop the event reaching the root binding."""
        if self._state != "disabled":
            self._activate()
        return "break"

    def _apply_size(self):
        text_width = self._font_obj.measure(self._text)
        min_width = 0
        if self._char_width:
            min_width = (
                self._char_width * self._font_obj.measure("0")
                + self._padding[0] * 2
            )
        width = max(min_width, text_width + self._padding[0] * 2)
        height = self._fixed_height or (
            self._font_obj.metrics("linespace") + self._padding[1] * 2
        )
        super().configure(width=max(1, width), height=max(1, height))

    def _colors(self):
        palette = self.PALETTE.get(self._style, self.PALETTE["secondary"])
        if self._state == "disabled":
            return "#18181a", FAINT, "#27272b"
        if self._pressed:
            return palette["press"], palette["text"], palette["border"]
        if self._hover:
            return palette["hover"], palette["text"], palette["border"]
        return palette["fill"], palette["text"], palette["border"]

    def _draw(self):
        width = self.winfo_width()
        height = self.winfo_height()
        if width < 3 or height < 3:
            return
        fill, foreground, border = self._colors()
        self.delete("all")
        points = rounded_rect_points(
            1, 1, width - 1, height - 1,
            min(self._radius, (height - 2) / 2),
        )
        self.create_polygon(
            points, fill=fill, outline=border or fill, width=1,
        )
        self.create_text(
            width / 2, height / 2, text=self._text, fill=foreground,
            font=self._font,
        )
        if self.focus_get() is self:
            self.create_polygon(
                rounded_rect_points(
                    3, 3, width - 3, height - 3,
                    max(2, min(self._radius - 2, (height - 6) / 2)),
                ),
                fill="", outline=ACCENT_SOFT, width=1,
            )

    def _on_enter(self, _event=None):
        if self._state == "disabled":
            return
        self._hover = True
        self.configure(cursor="hand2")
        self._draw()

    def _on_leave(self, _event=None):
        self._hover = False
        self._pressed = False
        self._draw()

    def _on_press(self, _event=None):
        if self._state == "disabled":
            return
        self._pressed = True
        self._draw()

    def _on_release(self, event):
        was_pressed = self._pressed
        self._pressed = False
        self._draw()
        if (
            was_pressed and self._state != "disabled"
            and 0 <= event.x <= self.winfo_width()
            and 0 <= event.y <= self.winfo_height()
        ):
            self._activate()

    def _activate(self):
        if self._state != "disabled" and self._command is not None:
            self._command()

    def configure(self, **kwargs):
        if not hasattr(self, "_text"):
            return super().configure(**kwargs)

        if "text" in kwargs:
            self._text = kwargs.pop("text")
        if "state" in kwargs:
            self._state = kwargs.pop("state")
        if "command" in kwargs:
            self._command = kwargs.pop("command")
        if "style" in kwargs:
            self._style = kwargs.pop("style")
        if "width" in kwargs:
            self._char_width = kwargs.pop("width")
        if "height" in kwargs:
            self._fixed_height = kwargs.pop("height")
        if "font" in kwargs:
            self._font = kwargs.pop("font")
            self._font_obj = tkfont.Font(font=self._font)
        if "padding" in kwargs:
            self._padding = kwargs.pop("padding")
        if "bg" in kwargs:
            self._outer_bg = kwargs.pop("bg")
        if kwargs:
            super().configure(**kwargs)
        super().configure(bg=self._outer_bg)
        self._apply_size()
        self._draw()

    config = configure

    def cget(self, key):
        if hasattr(self, "_text"):
            if key == "text":
                return self._text
            if key == "state":
                return self._state
            if key == "command":
                return self._command
        return super().cget(key)


class RoundedBadge(tk.Canvas):
    """Small rounded status pill."""

    def __init__(
        self, master, text, fg=TEXT, bg="#1c1c1f", outline=BORDER,
        font=("Helvetica", 8, "bold"), padding=(9, 4), radius=11,
        **kwargs,
    ):
        outer_bg = _widget_bg(master)
        super().__init__(
            master, bg=outer_bg, highlightthickness=0, bd=0,
            takefocus=0, **kwargs,
        )
        self._text = text
        self._fg = fg
        self._fill = bg
        self._outline = outline
        self._font = font
        self._font_obj = tkfont.Font(font=font)
        self._padding = padding
        self._radius = radius
        self._outer_bg = outer_bg
        self._apply_size()
        self.bind("<Configure>", lambda event: self._draw())
        self._draw()

    def _apply_size(self):
        width = self._font_obj.measure(self._text) + self._padding[0] * 2
        height = (
            self._font_obj.metrics("linespace") + self._padding[1] * 2
        )
        super().configure(width=max(1, width), height=max(1, height))

    def _draw(self):
        width = self.winfo_width()
        height = self.winfo_height()
        if width < 3 or height < 3:
            return
        self.delete("all")
        self.create_polygon(
            rounded_rect_points(
                1, 1, width - 1, height - 1,
                min(self._radius, (height - 2) / 2),
            ),
            fill=self._fill, outline=self._outline, width=1,
        )
        self.create_text(
            width / 2, height / 2, text=self._text, fill=self._fg,
            font=self._font,
        )

    def configure(self, **kwargs):
        if not hasattr(self, "_text"):
            return super().configure(**kwargs)
        if "text" in kwargs:
            self._text = kwargs.pop("text")
        if "fg" in kwargs:
            self._fg = kwargs.pop("fg")
        if "bg" in kwargs:
            self._fill = kwargs.pop("bg")
        if "highlightbackground" in kwargs:
            self._outline = kwargs.pop("highlightbackground")
        if kwargs:
            super().configure(**kwargs)
        super().configure(bg=self._outer_bg)
        self._apply_size()
        self._draw()

    config = configure

    def cget(self, key):
        if hasattr(self, "_text"):
            if key == "text":
                return self._text
            if key == "fg":
                return self._fg
        return super().cget(key)


class ToggleSwitch(tk.Canvas):
    """Rounded label + pill switch bound to a BooleanVar."""

    def __init__(
        self, master, text, variable, command=None,
        font=UI_FONT_SMALL, **kwargs,
    ):
        self._font_obj = tkfont.Font(font=font)
        width = self._font_obj.measure(text) + 52
        super().__init__(
            master, width=width, height=24, bg=_widget_bg(master),
            highlightthickness=0, bd=0, cursor="hand2", takefocus=1,
            **kwargs,
        )
        self._text = text
        self._variable = variable
        self._command = command
        self._font = font
        self.bind("<Button-1>", self._toggle)
        self.bind("<Return>", self._keyboard_toggle)
        self.bind("<space>", self._keyboard_toggle)
        self._trace = variable.trace_add("write", self._on_change)
        self.bind("<Configure>", lambda event: self._draw())
        self._draw()

    def _keyboard_toggle(self, _event=None):
        self._toggle()
        return "break"

    def _on_change(self, *_args):
        self._draw()

    def _toggle(self, _event=None):
        self._variable.set(not self._variable.get())
        if self._command is not None:
            self._command()

    def _draw(self):
        width = self.winfo_width()
        height = self.winfo_height()
        if width < 3 or height < 3:
            return
        self.delete("all")
        on = bool(self._variable.get())
        self.create_text(
            0, height / 2, text=self._text, anchor="w",
            fill=TEXT if on else MUTED, font=self._font,
        )
        x2 = width - 1
        x1 = x2 - 38
        y1, y2 = 4, height - 4
        fill = TEXT if on else CARD_BG_ALT
        outline = TEXT if on else BORDER
        self.create_polygon(
            rounded_rect_points(x1, y1, x2, y2, (y2 - y1) / 2),
            fill=fill, outline=outline, width=1,
        )
        knob_x = x2 - 9 if on else x1 + 9
        self.create_oval(
            knob_x - 6, height / 2 - 6, knob_x + 6, height / 2 + 6,
            fill="#09090b" if on else MUTED, outline="",
        )


class _OnnxWrapper(nn.Module):
    """Normalises raw 0-1 pixels and returns class probabilities."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(NORM_MEAN))
        self.register_buffer("std", torch.tensor(NORM_STD))

    def forward(self, image):
        normalised = (image - self.mean) / self.std
        return torch.softmax(self.model(normalised), dim=1)


def export_onnx(model: nn.Module, path, opset: int = 17):
    """Export a CharNet32 instance to ONNX on CPU (safe for MPS models).

    The graph takes ``image_0_1`` (N x 1 x 32 x 32, raw 0-1 pixels) and
    returns ``probabilities`` (N x 47, softmax). Saved correction prototypes
    are not part of the export.
    """
    class_count = int(model.classifier[5].out_features)
    cpu_model = CharNet32(class_count)
    cpu_model.load_state_dict({
        key: value.detach().cpu() for key, value in model.state_dict().items()
    })
    cpu_model.eval()
    wrapper = _OnnxWrapper(cpu_model).eval()

    dummy = torch.rand(1, 1, MODEL_SIZE, MODEL_SIZE)
    path = str(path)

    kwargs = dict(
        input_names=["image_0_1"],
        output_names=["probabilities"],
        opset_version=opset,
        dynamic_axes={
            "image_0_1": {0: "batch"},
            "probabilities": {0: "batch"},
        },
    )

    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        try:
            torch.onnx.export(wrapper, dummy, path, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy, path, **kwargs)

    return path


# ============================================================================
# Confidence bars
# ============================================================================

class ConfidenceBars(tk.Canvas):
    """Animated top-k confidence rows drawn directly on a canvas."""

    ROW_HEIGHT = 24

    def __init__(self, master, rows: int = TOP_K, **kwargs):
        super().__init__(
            master,
            height=rows * self.ROW_HEIGHT + 4,
            bg=CARD_BG,
            highlightthickness=0,
            bd=0,
            **kwargs,
        )
        self.rows = rows
        self.chars = ["-"] * rows
        self.current = [0.0] * rows
        self.target = [0.0] * rows
        self._animation = None
        self.bind("<Configure>", lambda event: self._draw())

    def set(self, pairs):
        pairs = list(pairs)[:self.rows]
        self.chars = [char for char, _ in pairs]
        self.chars += ["-"] * (self.rows - len(self.chars))
        self.target = [float(probability) for _, probability in pairs]
        self.target += [0.0] * (self.rows - len(self.target))
        self._start_animation()

    def reset(self):
        self._stop_animation()
        self.chars = ["-"] * self.rows
        self.current = [0.0] * self.rows
        self.target = [0.0] * self.rows
        self._draw()

    def _stop_animation(self):
        if self._animation is not None:
            self.after_cancel(self._animation)
            self._animation = None

    def _start_animation(self):
        self._stop_animation()
        self._animation = self.after(16, self._animate)

    def _animate(self):
        self._animation = None
        moving = False

        for index in range(self.rows):
            difference = self.target[index] - self.current[index]
            if abs(difference) > 0.004:
                self.current[index] += difference * 0.38
                moving = True
            else:
                self.current[index] = self.target[index]

        self._draw()
        if moving:
            self._animation = self.after(16, self._animate)

    def _draw(self):
        self.delete("all")
        width = max(self.winfo_width(), 260)
        track_left = 40
        track_right = width - 50
        track_width = max(40, track_right - track_left)

        for row in range(self.rows):
            top = row * self.ROW_HEIGHT + 4
            centre = top + self.ROW_HEIGHT / 2 - 2
            probability = max(0.0, min(1.0, self.current[row]))
            is_top = row == 0 and self.chars[row] != "-"

            char_color = TEXT if is_top else MUTED
            self.create_text(
                4, centre, text=self.chars[row], anchor="w",
                fill=char_color, font=("Helvetica", 13, "bold"),
            )

            self.create_rectangle(
                track_left, centre - 5, track_right, centre + 5,
                fill=CARD_BG_ALT, outline="",
            )

            fill_right = track_left + track_width * probability
            if fill_right > track_left + 1:
                self.create_rectangle(
                    track_left, centre - 5, fill_right, centre + 5,
                    fill=TEXT if is_top else ACCENT_SOFT, outline="",
                )

            self.create_text(
                width - 2, centre, text=f"{probability * 100:.1f}%",
                anchor="e", fill=MUTED, font=("Menlo", 9),
            )


# ============================================================================
# Training chart
# ============================================================================

class TrainingChart(tk.Canvas):
    """Small accuracy history chart with train and test lines."""

    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            height=126,
            bg=CARD_BG_ALT,
            highlightthickness=1,
            highlightbackground=BORDER,
            bd=0,
            **kwargs,
        )
        self.history = []  # (train_accuracy, test_accuracy)
        self.bind("<Configure>", lambda event: self._draw())

    def reset(self):
        self.history = []
        self._draw()

    def add(self, train_accuracy: float, test_accuracy: float):
        self.history.append((train_accuracy, test_accuracy))
        self._draw()

    def _draw(self):
        self.delete("all")
        width = max(self.winfo_width(), 240)
        height = max(self.winfo_height(), 100)

        left, right = 30, width - 10
        top, bottom = 12, height - 18
        plot_width = right - left
        plot_height = bottom - top

        for value in (0, 50, 100):
            y = bottom - plot_height * value / 100
            self.create_line(
                left, y, right, y,
                fill="#232326", dash=(2, 4) if value else (),
            )
            self.create_text(
                left - 4, y, text=str(value), anchor="e",
                fill=FAINT, font=("Menlo", 7),
            )

        # Legend
        self.create_line(left, 8, left + 12, 8, fill=TEXT, width=2)
        self.create_text(left + 16, 8, text="train", anchor="w",
                         fill=MUTED, font=("Helvetica", 7))
        self.create_line(left + 54, 8, left + 66, 8, fill=ACCENT_SOFT, width=2)
        self.create_text(left + 70, 8, text="test", anchor="w",
                         fill=MUTED, font=("Helvetica", 7))

        if not self.history:
            self.create_text(
                width / 2, height / 2 + 4,
                text="Accuracy history appears here",
                fill=FAINT, font=("Helvetica", 9),
            )
            return

        count = len(self.history)
        def point(index, value):
            if count == 1:
                x = left + plot_width / 2
            else:
                x = left + plot_width * index / (count - 1)
            y = bottom - plot_height * value / 100
            return x, y

        train_points = []
        test_points = []
        for index, (train_accuracy, test_accuracy) in enumerate(self.history):
            train_points.extend(point(index, train_accuracy))
            test_points.extend(point(index, test_accuracy))

        if count > 1:
            self.create_line(*train_points, fill=TEXT, width=2)
            self.create_line(*test_points, fill=ACCENT_SOFT, width=2)

        for index, (train_accuracy, test_accuracy) in enumerate(self.history):
            for value, color in (
                (train_accuracy, TEXT), (test_accuracy, ACCENT_SOFT)
            ):
                x, y = point(index, value)
                self.create_oval(
                    x - 2.5, y - 2.5, x + 2.5, y + 2.5,
                    fill=color, outline=CARD_BG_ALT,
                )

        last_train, last_test = self.history[-1]
        self.create_text(
            right, bottom + 8,
            text=f"{last_train:.1f}% / {last_test:.1f}%",
            anchor="e", fill=MUTED, font=("Menlo", 7),
        )


# ============================================================================
# Live network view
# ============================================================================

@dataclass
class NetworkEdge:
    item: int
    src_layer: int
    src_local: int
    dst_layer: int
    dst_local: int
    weight: float


class NetworkView(tk.Canvas):
    """Sampled 1024 -> 128 -> 47 network diagram.

    Interactions:
      * hover a node to inspect its activation
      * click a node to trace only its connections
      * drag anywhere (or right/middle-drag) to pan
      * scroll to zoom
    """

    WORLD_W = 600
    WORLD_H = 640
    INPUT_SAMPLES = 30
    HIDDEN_SAMPLES = 26

    def __init__(self, master, model=None, **kwargs):
        super().__init__(
            master,
            bg=CANVAS_BG,
            highlightthickness=1,
            highlightbackground=BORDER,
            bd=0,
            **kwargs,
        )
        self._model = None
        self._w1 = None
        self._w2 = None
        self._idx0 = None
        self._idx1 = None
        self._idx2 = None
        self._pts = []
        self._edges: list[NetworkEdge] = []
        self._node_items = [[], [], []]
        self._node_meta = {}
        self._out_labels = []
        self._node_colors = {}
        self._text_base = {}
        self._act = None
        self._last_args = None
        self._selected = None
        self._tooltip = None
        self._zoom = 1.0
        self._edge_max = 1.0
        self._pan_last = None
        self._panning = False
        self._left_start = None
        self._left_dragged = False
        self._bind_events()
        self.set_model(model)

    # ------------------------------------------------------------------
    # Scene construction
    # ------------------------------------------------------------------

    def set_model(self, model):
        self._model = model
        self._selected = None
        self._act = None
        self._last_args = None
        self._hide_tooltip()
        self.delete("all")
        self._edges = []
        self._node_items = [[], [], []]
        self._node_meta = {}
        self._out_labels = []
        self._node_colors = {}
        self._text_base = {}

        if model is None:
            self._show_placeholder()
            return

        with torch.no_grad():
            self._w1 = model.classifier[2].weight.detach().cpu()
            self._w2 = model.classifier[5].weight.detach().cpu()

        input_count = self._w1.shape[1]
        hidden_count = self._w1.shape[0]
        self._idx0 = torch.linspace(
            0, input_count - 1, min(self.INPUT_SAMPLES, input_count)
        ).long()
        self._idx1 = torch.linspace(
            0, hidden_count - 1, min(self.HIDDEN_SAMPLES, hidden_count)
        ).long()
        self._idx2 = torch.arange(self._w2.shape[0])
        self._edge_max = max(
            float(self._w1.abs().max()),
            float(self._w2.abs().max()),
            1e-6,
        )

        self._build_scene()
        self._zoom = 1.0
        self._pan_last = None
        self._panning = False
        self._left_start = None
        self._left_dragged = False
        self.configure(cursor="")

    def _show_placeholder(self):
        self.configure(scrollregion=(0, 0, self.WORLD_W, self.WORLD_H))
        self.create_text(
            self.WORLD_W / 2, self.WORLD_H / 2 - 14,
            text="No model loaded",
            fill=TEXT, font=("Helvetica", 16, "bold"),
        )
        self.create_text(
            self.WORLD_W / 2, self.WORLD_H / 2 + 18,
            text="Train a model or place charnet32.pth next to this file.",
            fill=MUTED, font=("Helvetica", 10),
        )

    def _layer_points(self, column: int, count: int):
        top = 64
        bottom = self.WORLD_H - 28
        if count <= 1:
            return [(self._x_positions[column], (top + bottom) / 2)]
        step = (bottom - top) / (count - 1)
        return [
            (self._x_positions[column], top + index * step)
            for index in range(count)
        ]

    def _build_scene(self):
        self.delete("all")
        self._x_positions = (70, 294, 540)

        # A generous grid means panning never reveals an empty void.
        margin = 520
        for x in range(-margin, self.WORLD_W + margin + 1, 40):
            self.create_line(
                x, -margin, x, self.WORLD_H + margin,
                fill="#0e0e10", tags=("grid",),
            )
        for y in range(-margin, self.WORLD_H + margin + 1, 40):
            self.create_line(
                -margin, y, self.WORLD_W + margin, y,
                fill="#0e0e10", tags=("grid",),
            )

        self._pts = [
            self._layer_points(0, len(self._idx0)),
            self._layer_points(1, len(self._idx1)),
            self._layer_points(2, len(self._idx2)),
        ]

        self._build_edges()
        self._build_nodes()
        self._build_headers()
        self.tag_lower("grid")

    def _build_edges(self):
        for dst_local, dst_global in enumerate(self._idx1.tolist()):
            row = self._w1[dst_global, self._idx0]
            count = min(2, row.numel())
            strongest = torch.topk(row.abs(), k=count).indices.tolist()
            for src_local in strongest:
                weight = float(row[src_local])
                x1, y1 = self._pts[0][src_local]
                x2, y2 = self._pts[1][dst_local]
                item = self.create_line(
                    x1, y1, x2, y2,
                    fill=EDGE_BASE, width=0.9, tags=("edge",),
                )
                self._edges.append(NetworkEdge(
                    item, 0, src_local, 1, dst_local, weight
                ))

        for dst_local, dst_global in enumerate(self._idx2.tolist()):
            row = self._w2[dst_global, self._idx1]
            count = min(2, row.numel())
            strongest = torch.topk(row.abs(), k=count).indices.tolist()
            for src_local in strongest:
                weight = float(row[src_local])
                x1, y1 = self._pts[1][src_local]
                x2, y2 = self._pts[2][dst_local]
                item = self.create_line(
                    x1, y1, x2, y2,
                    fill=EDGE_BASE, width=0.9, tags=("edge",),
                )
                self._edges.append(NetworkEdge(
                    item, 1, src_local, 2, dst_local, weight
                ))

    def _build_nodes(self):
        for layer, points in enumerate(self._pts):
            for local, (x, y) in enumerate(points):
                radius = 4.2 if layer < 2 else 4.4
                item = self.create_oval(
                    x - radius, y - radius, x + radius, y + radius,
                    fill=NODE_BASE, outline=NODE_EDGE, width=1,
                    tags=("node",),
                )
                self._node_items[layer].append(item)
                global_index = (
                    int(self._idx0[local]) if layer == 0
                    else int(self._idx1[local]) if layer == 1
                    else int(self._idx2[local])
                )
                self._node_meta[item] = (layer, local, global_index)
                self._node_colors[item] = NODE_BASE
                self.tag_bind(
                    item, "<Enter>",
                    lambda event, item=item: self._show_tooltip(item),
                )
                self.tag_bind(item, "<Leave>", lambda event: self._hide_tooltip())

                if layer == 2:
                    char = CHAR_CLASSES[global_index]
                    label = self.create_text(
                        x + 13, y, text=char, anchor="w",
                        fill=MUTED, font=("Menlo", 8, "bold"),
                    )
                    self._out_labels.append(label)
                    self._text_base[label] = ("Menlo", 8, "bold")

        self._paint()

    def _build_headers(self):
        headers = (
            ("CNN features", f"{len(self._idx0)} of 1024"),
            ("Hidden layer", f"{len(self._idx1)} of 128"),
            ("Outputs", "47 classes"),
        )
        for index, (title, subtitle) in enumerate(headers):
            x = self._x_positions[index]
            title_item = self.create_text(
                x, 22, text=title, fill=TEXT,
                font=("Helvetica", 11, "bold"), anchor="center",
            )
            subtitle_item = self.create_text(
                x, 40, text=subtitle, fill=FAINT,
                font=("Helvetica", 8), anchor="center",
            )
            self._text_base[title_item] = ("Helvetica", 11, "bold")
            self._text_base[subtitle_item] = ("Helvetica", 8, "normal")

    # ------------------------------------------------------------------
    # Activation painting
    # ------------------------------------------------------------------

    def update_activations(self, features, hidden, probabilities):
        if self._model is None or not self._node_items[0]:
            return

        features = features.detach().cpu().reshape(-1)
        hidden = hidden.detach().cpu().reshape(-1)
        probabilities = probabilities.detach().cpu().reshape(-1)

        feature_max = max(float(features.max()), 1e-6)
        hidden_max = max(float(hidden.max()), 1e-6)
        probability_max = max(float(probabilities.max()), 1e-6)

        a0 = [
            max(0.0, min(1.0, float(features[int(index)]) / feature_max))
            for index in self._idx0
        ]
        a1 = [
            max(0.0, min(1.0, float(hidden[int(index)]) / hidden_max))
            for index in self._idx1
        ]
        probs = [
            max(0.0, min(1.0, float(probabilities[int(index)])))
            for index in self._idx2
        ]

        self._act = (a0, a1, probs, probability_max)
        self._last_args = (features, hidden, probabilities)
        self._paint()
        self._apply_selection()

    def clear_activations(self):
        self._act = None
        self._last_args = None
        self._selected = None
        self._hide_tooltip()
        if self._model is not None and self._node_items[0]:
            self._paint()

    def _paint(self):
        if not self._node_items[0]:
            return

        if self._act is None:
            for layer in (0, 1):
                for item in self._node_items[layer]:
                    self.itemconfig(item, fill=NODE_BASE, outline=NODE_EDGE, width=1)
                    self._node_colors[item] = NODE_BASE
            for local, item in enumerate(self._node_items[2]):
                self.itemconfig(item, fill=NODE_BASE, outline=NODE_EDGE, width=1)
                self._node_colors[item] = NODE_BASE
                self.itemconfig(self._out_labels[local], fill=MUTED)

            for edge in self._edges:
                strength = min(1.0, abs(edge.weight) / self._edge_max)
                color = mix_color(
                    EDGE_BASE,
                    NET_POS if edge.weight >= 0 else NET_NEG,
                    0.18 + 0.42 * strength,
                )
                self.itemconfig(edge.item, fill=color, width=0.9)
            return

        a0, a1, probs, probability_max = self._act

        for layer, activations in ((0, a0), (1, a1)):
            for local, item in enumerate(self._node_items[layer]):
                value = activations[local]
                fill = mix_color(NODE_BASE, NET_POS, value)
                outline = NET_ACTIVE_SOFT if value > 0.62 else NODE_EDGE
                self.itemconfig(
                    item, fill=fill, outline=outline,
                    width=1.4 if value > 0.62 else 1,
                )
                self._node_colors[item] = fill

        top_index = max(range(len(probs)), key=lambda index: probs[index])
        for local, item in enumerate(self._node_items[2]):
            probability = probs[local]
            relative = min(1.0, (probability / probability_max) ** 1.5)
            is_top = local == top_index and probability > 0
            fill = NET_TOP if is_top else mix_color(
                NODE_BASE, NET_ACTIVE, relative * 0.85
            )
            self.itemconfig(
                item, fill=fill,
                outline=NET_TOP if is_top else NODE_EDGE,
                width=1.8 if is_top else 1,
            )
            self._node_colors[item] = fill
            self.itemconfig(
                self._out_labels[local],
                fill="#bbf7d0" if is_top else (
                    NET_ACTIVE_SOFT if probability > 0.05 else MUTED
                ),
            )

        for edge in self._edges:
            activation = a0[edge.src_local] if edge.src_layer == 0 else a1[edge.src_local]
            signal = activation * edge.weight
            strength = min(1.0, abs(signal) * 9.0)
            if abs(signal) < 0.005:
                color = EDGE_BASE
                width = 0.9
            else:
                color = mix_color(
                    EDGE_BASE,
                    NET_POS if signal > 0 else NET_NEG,
                    0.25 + 0.75 * strength,
                )
                width = 0.9 + 1.8 * strength
            self.itemconfig(edge.item, fill=color, width=width)

    def _apply_selection(self):
        if self._selected is None:
            return

        selected_layer, selected_local = self._selected

        for edge in self._edges:
            connected = (
                (edge.src_layer == selected_layer and edge.src_local == selected_local)
                or (edge.dst_layer == selected_layer and edge.dst_local == selected_local)
            )
            if connected:
                color = NET_ACTIVE if edge.weight >= 0 else NET_NEG
                self.itemconfig(edge.item, fill=color, width=2.1)
            else:
                self.itemconfig(edge.item, fill="#10141c", width=0.7)

        for layer, items in enumerate(self._node_items):
            for local, item in enumerate(items):
                if layer == selected_layer and local == selected_local:
                    self.itemconfig(item, outline="#f8fafc", width=2.2)
                else:
                    self.itemconfig(item, outline=NODE_EDGE, width=1)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def _bind_events(self):
        self.bind("<ButtonPress-1>", self._on_left_press)
        self.bind("<B1-Motion>", self._on_left_motion)
        self.bind("<ButtonRelease-1>", self._on_left_release)
        self.bind("<MouseWheel>", self._on_zoom)
        self.bind("<Button-4>", lambda event: self._zoom_at(event.x, event.y, 1.1))
        self.bind("<Button-5>", lambda event: self._zoom_at(event.x, event.y, 1 / 1.1))
        self.bind("<ButtonPress-2>", self._start_pan)
        self.bind("<B2-Motion>", self._drag_pan)
        self.bind("<ButtonRelease-2>", self._end_pan)
        self.bind("<ButtonPress-3>", self._start_pan)
        self.bind("<B3-Motion>", self._drag_pan)
        self.bind("<ButtonRelease-3>", self._end_pan)
        self.bind("<Leave>", lambda event: self._hide_tooltip())

    def _show_tooltip(self, item):
        meta = self._node_meta.get(item)
        if meta is None or self._panning:
            return

        self._hide_tooltip()
        layer, local, global_index = meta

        if layer == 0:
            value = self._act[0][local] if self._act else None
            title = f"CNN feature #{global_index}"
            detail = f"activation {value:.3f}" if value is not None else "no input yet"
        elif layer == 1:
            value = self._act[1][local] if self._act else None
            title = f"Hidden unit #{global_index}"
            detail = f"activation {value:.3f}" if value is not None else "no input yet"
        else:
            char = CHAR_CLASSES[global_index]
            probability = self._act[2][global_index] if self._act else None
            title = f"Output '{char}'"
            detail = (
                f"probability {probability * 100:.1f}%"
                if probability is not None else "no input yet"
            )

        coords = self.coords(item)
        x = (coords[0] + coords[2]) / 2 + 13
        y = (coords[1] + coords[3]) / 2 - 10

        text = self.create_text(
            x + 8, y + 6, text=f"{title}\n{detail}", anchor="nw",
            fill=TEXT, font=("Menlo", 9), tags=("tooltip",),
        )
        bbox = self.bbox(text)
        if bbox:
            rectangle = self.create_rectangle(
                bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4,
                fill="#0b1728", outline=BORDER, tags=("tooltip",),
            )
            self.tag_raise(rectangle)
        self.tag_raise(text)
        self._tooltip = text

    def _hide_tooltip(self):
        if self._tooltip is not None:
            self.delete("tooltip")
            self._tooltip = None

    def _on_click(self, event):
        if self._model is None:
            return

        current = self.find_withtag("current")
        meta = self._node_meta.get(current[0]) if current else None

        if meta is None:
            self._selected = None
            self._paint()
            return

        layer, local, _ = meta
        if self._selected == (layer, local):
            self._selected = None
        else:
            self._selected = (layer, local)

        self._paint()
        self._apply_selection()

    def _on_zoom(self, event):
        if self._model is None:
            return
        delta = event.delta
        factor = 1.1 if delta > 0 else 1 / 1.1
        if abs(delta) > 5:
            factor = 1.1 ** (delta / 120.0)
        self._zoom_at(event.x, event.y, factor)

    def _zoom_at(self, x, y, factor):
        if self._model is None:
            return
        new_zoom = self._zoom * factor
        if not 0.55 <= new_zoom <= 4.0:
            return

        self._hide_tooltip()
        self.scale("all", x, y, factor, factor)
        self._zoom = new_zoom
        self._rescale_texts()

    def _rescale_texts(self):
        for item, (family, size, weight) in self._text_base.items():
            try:
                self.itemconfig(
                    item,
                    font=(family, max(6, round(size * self._zoom)), weight),
                )
            except tk.TclError:
                continue

    def _on_left_press(self, event):
        if self._model is None:
            return
        self._left_start = (event.x, event.y)
        self._pan_last = (event.x, event.y)
        self._left_dragged = False
        self._hide_tooltip()

    def _on_left_motion(self, event):
        if self._model is None or self._left_start is None:
            return
        dx_total = event.x - self._left_start[0]
        dy_total = event.y - self._left_start[1]
        if not self._left_dragged:
            if abs(dx_total) + abs(dy_total) < 5:
                return
            self._left_dragged = True
            self._panning = True
            self.configure(cursor="fleur")
            self._hide_tooltip()

        last_x, last_y = self._pan_last
        dx = event.x - last_x
        dy = event.y - last_y
        if dx or dy:
            self.move("all", dx, dy)
            self._pan_last = (event.x, event.y)

    def _on_left_release(self, event):
        dragged = self._left_dragged
        self._left_start = None
        self._left_dragged = False
        self._panning = False
        self.configure(cursor="")
        if not dragged and self._model is not None:
            self._on_click(event)

    def _start_pan(self, event):
        if self._model is None:
            return
        self._hide_tooltip()
        self._pan_last = (event.x, event.y)
        self._panning = True
        self.configure(cursor="fleur")

    def _drag_pan(self, event):
        if self._model is None or self._pan_last is None:
            return
        last_x, last_y = self._pan_last
        dx = event.x - last_x
        dy = event.y - last_y
        if dx or dy:
            self.move("all", dx, dy)
            self._pan_last = (event.x, event.y)
        self._hide_tooltip()

    def _end_pan(self, _event=None):
        self._pan_last = None
        self._panning = False
        self.configure(cursor="")

    def reset_view(self):
        if self._model is None:
            return
        last_args = self._last_args
        self.set_model(self._model)
        if last_args is not None:
            self.update_activations(*last_args)

    # ------------------------------------------------------------------
    # SVG export
    # ------------------------------------------------------------------

    def export_svg(self, path):
        if self._model is None:
            raise ValueError("No model is loaded.")

        items = [
            item for item in self.find_all()
            if "tooltip" not in self.gettags(item)
            and "grid" not in self.gettags(item)
        ]
        bbox = self.bbox(*items) if items else None
        if bbox:
            x, y, right, bottom = bbox
            margin = 16
            view_x = x - margin
            view_y = y - margin
            view_w = max(1, right - x + margin * 2)
            view_h = max(1, bottom - y + margin * 2)
        else:
            view_x = view_y = 0
            view_w, view_h = self.WORLD_W, self.WORLD_H

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{view_w:.0f}" height="{view_h:.0f}" '
            f'viewBox="{view_x:.1f} {view_y:.1f} '
            f'{view_w:.1f} {view_h:.1f}" '
            f'style="background:{CANVAS_BG}">',
            "<title>CharNet32 network</title>",
        ]

        for item in items:
            tags = self.gettags(item)
            if "tooltip" in tags or "grid" in tags:
                continue

            kind = self.type(item)
            coords = self.coords(item)

            if kind == "line":
                color = self.itemcget(item, "fill")
                width = self.itemcget(item, "width")
                parts.append(
                    f'<line x1="{coords[0]:.1f}" y1="{coords[1]:.1f}" '
                    f'x2="{coords[2]:.1f}" y2="{coords[3]:.1f}" '
                    f'stroke="{color}" stroke-width="{width}"/>'
                )
            elif kind == "oval":
                fill = self.itemcget(item, "fill")
                outline = self.itemcget(item, "outline")
                radius = max((coords[2] - coords[0]) / 2, 1)
                cx = (coords[0] + coords[2]) / 2
                cy = (coords[1] + coords[3]) / 2
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
                    f'fill="{fill}" stroke="{outline}"/>'
                )
            elif kind == "text":
                fill = self.itemcget(item, "fill")
                text = (
                    self.itemcget(item, "text")
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                anchor = self.itemcget(item, "anchor")
                text_anchor = {
                    "w": "start", "e": "end", "center": "middle",
                }.get(anchor, "start")
                font = self.itemcget(item, "font")
                match = re.search(r"(\d+)", str(font))
                size = int(match.group(1)) if match else 9
                weight = "bold" if "bold" in str(font).lower() else "normal"
                parts.append(
                    f'<text x="{coords[0]:.1f}" y="{coords[1]:.1f}" '
                    f'fill="{fill}" font-family="Menlo, monospace" '
                    f'font-size="{size}" font-weight="{weight}" '
                    f'text-anchor="{text_anchor}" '
                    f'dominant-baseline="middle">{text}</text>'
                )

        parts.append("</svg>")
        Path(path).write_text("\n".join(parts), encoding="utf-8")
        return path


# ============================================================================
# Main application
# ============================================================================

class CharNetStudio:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.device = get_device()
        self.model = None
        self.weights_path = MODEL_PATH
        self.corrections = CorrectionMemory()

        self.strokes = []
        self.redo_stack = []
        self.cleared_strokes = []
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None
        self.last_tensor = None
        self.last_features = None
        self.last_prediction = None
        self.auto_job = None
        self.preview_photo = None
        self.last_live_predict = 0.0
        self.correction_dialog = None
        self.weights_loading = False
        self.export_busy = False

        self.training_queue = queue.Queue()
        self.training_active = False
        self.training_epochs = DEFAULT_EPOCHS
        self.stop_event = threading.Event()
        self.training_thread = None
        self.best_accuracy = None

        self._configure_window()
        self._build_styles()
        self._build_ui()
        self._bind_shortcuts()
        self._load_initial_model()
        self._update_corrections_label()
        self._set_training_active(False)
        self._log_startup()
        self.root.after(80, self._poll_training)

    # ------------------------------------------------------------------
    # Window and theme
    # ------------------------------------------------------------------

    def _configure_window(self):
        self.root.title("CharNet Studio")
        self.root.configure(bg=APP_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width = min(1380, max(960, screen_w - 80))
        height = min(900, max(620, screen_h - 120))
        width = min(width, max(800, screen_w - 20))
        height = min(height, max(560, screen_h - 80))
        # Never force a window larger than the screen: the old 1260x860
        # minimum pushed controls and the status bar off 1280x800 laptops.
        self.root.minsize(min(1100, width), min(680, height))

        x = (screen_w - width) // 2
        y = max(26, (screen_h - height) // 2 - 18)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def _build_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.root.option_add("*TCombobox*Listbox.background", CARD_BG_ALT)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#09090b")
        self.root.option_add("*TCombobox*Listbox.font", "Helvetica 11")

        style.configure(
            ".", background=CARD_BG, foreground=TEXT, font=UI_FONT,
            focuscolor=CARD_BG,
        )
        style.configure("TFrame", background=CARD_BG)
        style.configure("App.TFrame", background=APP_BG)
        style.configure("TLabel", background=CARD_BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=CARD_BG, foreground=MUTED,
                        font=UI_FONT_SMALL)
        style.configure("Faint.TLabel", background=CARD_BG, foreground=FAINT,
                        font=("Helvetica", 8))
        style.configure("Value.TLabel", background=CARD_BG, foreground=TEXT,
                        font=("Menlo", 10, "bold"))
        style.configure("Accent.TLabel", background=CARD_BG, foreground=TEXT)

        style.configure(
            "TButton", background="#1b1b1e", foreground=TEXT,
            borderwidth=0, focusthickness=0, padding=(10, 6),
            font=UI_FONT, width=0,
        )
        style.map(
            "TButton",
            background=[("active", "#26262a"), ("pressed", "#151517"),
                        ("disabled", "#18181a")],
            foreground=[("disabled", FAINT)],
        )
        style.configure(
            "Accent.TButton", background=TEXT, foreground="#09090b",
            borderwidth=0, padding=(10, 7),
            font=("Helvetica", 11, "bold"), width=0,
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#ffffff"), ("pressed", ACCENT_SOFT),
                        ("disabled", "#26262a")],
            foreground=[("disabled", FAINT)],
        )
        style.configure(
            "Danger.TButton", background="#1b1b1e", foreground=TEXT,
            borderwidth=0, padding=(10, 7), width=0,
        )
        style.map(
            "Danger.TButton",
            background=[("active", "#26262a"), ("pressed", "#151517"),
                        ("disabled", "#18181a")],
            foreground=[("disabled", FAINT)],
        )
        style.configure(
            "Ghost.TButton", background=CARD_BG, foreground=MUTED,
            borderwidth=0, padding=(7, 4), font=("Helvetica", 9), width=0,
        )
        style.map(
            "Ghost.TButton",
            background=[("active", "#1c1c1f")],
            foreground=[("active", TEXT)],
        )
        style.configure(
            "Char.TButton", background="#1b1b1e", foreground=TEXT,
            borderwidth=0, padding=(4, 5), font=("Helvetica", 11, "bold"),
        )
        style.map(
            "Char.TButton",
            background=[("active", TEXT), ("pressed", ACCENT_SOFT)],
            foreground=[("active", "#09090b"), ("pressed", "#09090b")],
        )

        style.configure(
            "TEntry", fieldbackground=CARD_BG_ALT, foreground=TEXT,
            insertcolor=TEXT, bordercolor=BORDER, lightcolor=BORDER,
            darkcolor=BORDER, padding=5,
        )
        style.configure(
            "TCombobox", fieldbackground=CARD_BG_ALT, background=CARD_BG_ALT,
            foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=4,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", CARD_BG_ALT), ("disabled", "#141416")],
            foreground=[("readonly", TEXT), ("disabled", FAINT)],
            arrowcolor=[("disabled", FAINT)],
        )
        style.configure(
            "TSpinbox", fieldbackground=CARD_BG_ALT, foreground=TEXT,
            arrowcolor=MUTED, bordercolor=BORDER, lightcolor=BORDER,
            darkcolor=BORDER, padding=4,
        )
        style.configure(
            "TCheckbutton", background=CARD_BG, foreground=MUTED,
            focuscolor=CARD_BG, font=UI_FONT_SMALL,
            indicatorbackground=CARD_BG_ALT, indicatorforeground=TEXT,
            indicatorrelief="flat",
        )
        style.map(
            "TCheckbutton",
            background=[("active", CARD_BG)],
            indicatorbackground=[("selected", TEXT), ("active", CARD_BG_ALT)],
            indicatorforeground=[("selected", "#09090b")],
            foreground=[("active", TEXT)],
        )
        style.configure(
            "TProgressbar", troughcolor=CARD_BG_ALT, background=TEXT,
            bordercolor=CARD_BG_ALT, lightcolor=TEXT, darkcolor=TEXT,
            thickness=8,
        )
        style.configure("TSeparator", background=BORDER)
        style.configure(
            "TScrollbar", background="#2a2a2e", troughcolor=CARD_BG_ALT,
            bordercolor=CARD_BG_ALT, arrowcolor=MUTED,
        )

    def _bind_shortcuts(self):
        self.root.bind("<Return>", self._shortcut_predict)
        self.root.bind("<Escape>", self._shortcut_clear)
        self.root.bind("<Command-z>", self._shortcut_undo)
        self.root.bind("<Control-z>", self._shortcut_undo)
        self.root.bind("<Command-Shift-Z>", self._shortcut_redo)
        self.root.bind("<Control-Shift-Z>", self._shortcut_redo)

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    def _card(self, parent):
        card = RoundedPanel(
            parent, fill=CARD_BG, outline=BORDER, radius=20,
            padding=12, bg=APP_BG,
        )
        return card, card.inner

    def _heading(self, parent, title, subtitle=None):
        row = tk.Frame(parent, bg=CARD_BG)
        row.pack(fill="x")
        tk.Label(
            row, text=title, bg=CARD_BG, fg=TEXT,
            font=("Helvetica", 13, "bold"),
        ).pack(side="left")
        if subtitle:
            tk.Label(
                row, text=subtitle, bg=CARD_BG, fg=FAINT,
                font=("Helvetica", 8),
            ).pack(side="right", pady=(4, 0))
        return row

    def _badge(self, parent, text, foreground, background, border):
        return RoundedBadge(
            parent, text, fg=foreground, bg=background, outline=border,
        )

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        self._build_header()

        left = tk.Frame(self.root, bg=APP_BG)
        left.grid(row=1, column=0, sticky="nsw", padx=(16, 6), pady=(2, 0))
        self._build_left_column(left)

        center = tk.Frame(self.root, bg=APP_BG)
        center.grid(row=1, column=1, sticky="nsew", padx=6, pady=(2, 0))
        self._build_center_column(center)

        right = tk.Frame(self.root, bg=APP_BG)
        right.grid(row=1, column=2, sticky="nse", padx=(6, 16), pady=(2, 0))
        self._build_right_column(right)

        self._build_status_bar()

    def _build_header(self):
        header = tk.Frame(self.root, bg=APP_BG)
        header.grid(row=0, column=0, columnspan=3, sticky="ew",
                    padx=16, pady=(12, 10))
        header.grid_columnconfigure(0, weight=1)

        brand = tk.Frame(header, bg=APP_BG)
        brand.grid(row=0, column=0, sticky="w")

        tk.Label(
            brand, text="\u25c8", bg=APP_BG, fg=ACCENT,
            font=("Helvetica", 26),
        ).pack(side="left", padx=(0, 10))

        titles = tk.Frame(brand, bg=APP_BG)
        titles.pack(side="left")
        tk.Label(
            titles, text="CharNet Studio", bg=APP_BG, fg=TEXT,
            font=("Helvetica", 20, "bold"),
        ).pack(anchor="w")
        tk.Label(
            titles,
            text="EMNIST-balanced  \u00b7  47 characters  \u00b7  draw, inspect, train",
            bg=APP_BG, fg=MUTED, font=("Helvetica", 9),
        ).pack(anchor="w")

        right = tk.Frame(header, bg=APP_BG)
        right.grid(row=0, column=1, sticky="e")

        device_name = "MPS" if self.device.type == "mps" else (
            "CUDA" if self.device.type == "cuda" else "CPU"
        )
        self.device_badge = self._badge(
            right, f"DEVICE  {device_name}", TEXT,
            CARD_BG_ALT, BORDER,
        )
        self.device_badge.pack(side="left", padx=4)

        self.model_badge = self._badge(
            right, "NO MODEL", MUTED, CARD_BG_ALT, BORDER,
        )
        self.model_badge.pack(side="left", padx=4)

        self.load_button = RoundedButton(
            right, text="Load weights", style="secondary",
            command=self._load_weights,
            tooltip="Open a different .pth checkpoint without restarting.",
        )
        self.load_button.pack(side="left", padx=(10, 0))

        self.export_button = RoundedButton(
            right, text="Export ONNX", style="secondary",
            command=self._export_onnx,
            tooltip="Save the current network as an ONNX file for deployment.",
        )
        self.export_button.pack(side="left", padx=(6, 0))

        tk.Frame(self.root, bg=BORDER, height=1).grid(
            row=0, column=0, columnspan=3, sticky="sew", padx=16,
        )

    def _build_left_column(self, parent):
        # Drawing card -------------------------------------------------
        card, body = self._card(parent)
        card.pack(fill="x", pady=(0, 10))

        self._heading(body, "Draw", "auto-crop + centre")

        draw_panel = RoundedPanel(
            body, fill=CANVAS_BG, outline=BORDER, radius=16,
            padding=4, bg=CARD_BG,
        )
        draw_panel.pack(pady=(10, 8))
        self.canvas = tk.Canvas(
            draw_panel.inner, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg=CANVAS_BG, highlightthickness=0, cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._start_drawing)
        self.canvas.bind("<B1-Motion>", self._draw_line)
        self.canvas.bind("<ButtonRelease-1>", self._stop_drawing)

        tools = tk.Frame(body, bg=CARD_BG)
        tools.pack(fill="x")

        RoundedButton(
            tools, text="Undo", style="secondary", padding=(11, 5),
            command=self.undo, tooltip="Undo the last stroke (Cmd/Ctrl+Z).",
        ).pack(side="left", padx=(0, 4))
        RoundedButton(
            tools, text="Redo", style="secondary", padding=(11, 5),
            command=self.redo,
            tooltip="Restore the last undone stroke (Shift+Cmd/Ctrl+Z).",
        ).pack(side="left", padx=(0, 4))
        RoundedButton(
            tools, text="Clear", style="secondary", padding=(11, 5),
            command=self.clear, tooltip="Clear the canvas (Esc).",
        ).pack(side="left")

        RoundedButton(
            tools, text="Predict", style="primary", padding=(13, 6),
            command=self.predict,
            tooltip="Run this drawing through the network (Enter).",
        ).pack(side="right")

        self.auto_predict = tk.BooleanVar(value=True)

        brush_row = tk.Frame(body, bg=CARD_BG)
        brush_row.pack(fill="x", pady=(6, 0))

        tk.Label(
            brush_row, text="Brush", bg=CARD_BG, fg=MUTED,
            font=UI_FONT_SMALL,
        ).pack(side="left")
        InfoDot(
            brush_row,
            "Stroke thickness in pixels. Thicker strokes survive the "
            "32x32 downscale better.",
        ).pack(side="left", padx=(3, 0))

        self.brush_width = BRUSH_WIDTH
        self.brush_var = tk.IntVar(value=BRUSH_WIDTH)
        self.brush_scale = tk.Scale(
            brush_row, from_=MIN_BRUSH, to=MAX_BRUSH,
            orient="horizontal", variable=self.brush_var,
            command=self._on_brush_change, showvalue=False,
            bg=CARD_BG, fg=TEXT, troughcolor=CARD_BG_ALT,
            activebackground=TEXT, highlightthickness=0, bd=0,
            sliderrelief="flat", length=92,
        )
        self.brush_scale.pack(side="left", padx=7)

        self.brush_label = tk.Label(
            brush_row, text=f"{BRUSH_WIDTH}px", bg=CARD_BG, fg=MUTED,
            font=("Menlo", 9), width=4,
        )
        self.brush_label.pack(side="left")

        ToggleSwitch(
            brush_row, text="Auto predict", variable=self.auto_predict,
            command=self._on_auto_toggle,
        ).pack(side="right")

        tk.Label(
            body,
            text="Draw large; strokes are cropped and centred automatically.",
            bg=CARD_BG, fg=FAINT, font=("Helvetica", 8),
        ).pack(anchor="w", pady=(4, 0))

        # Prediction card ----------------------------------------------
        card, body = self._card(parent)
        card.pack(fill="x")

        head = self._heading(body, "Prediction")
        self.corrections_label = tk.Label(
            head, text="0 corrections", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 8),
        )
        self.corrections_label.pack(side="right", pady=(4, 0))
        self.reset_corrections_button = RoundedButton(
            head, text="Reset", style="ghost",
            padding=(7, 3), font=("Helvetica", 9),
            command=self.reset_corrections,
            tooltip="Delete all saved correction prototypes.",
        )
        self.reset_corrections_button.pack(side="right", padx=(0, 6))

        top = tk.Frame(body, bg=CARD_BG)
        top.pack(fill="x", pady=(5, 2))

        self.prediction_label = tk.Label(
            top, text="\u2014", bg=CARD_BG, fg=TEXT,
            font=("Helvetica", 46, "bold"), width=2, anchor="center",
        )
        self.prediction_label.pack(side="left")

        self.preview_canvas = tk.Canvas(
            top, width=70, height=70, bg=CANVAS_BG,
            highlightthickness=1, highlightbackground=BORDER, bd=0,
        )
        self.preview_canvas.pack(side="left", padx=(6, 9))

        confidence = tk.Frame(top, bg=CARD_BG)
        confidence.pack(side="left", fill="y")
        tk.Label(
            confidence, text="CONFIDENCE", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 7, "bold"),
        ).pack(anchor="w", pady=(10, 0))
        self.confidence_label = tk.Label(
            confidence, text="\u2014", bg=CARD_BG, fg=ACCENT,
            font=("Menlo", 17, "bold"),
        )
        self.confidence_label.pack(anchor="w")
        tk.Label(
            confidence, text="model input \u2192", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 7),
        ).pack(anchor="w")

        self.bars = ConfidenceBars(body, rows=TOP_K, width=290)
        self.bars.pack(fill="x", pady=(0, 6))

        feedback = tk.Frame(body, bg=CARD_BG)
        feedback.pack(fill="x")
        self.correct_button = RoundedButton(
            feedback, text="\u2713 Correct", style="secondary",
            command=self.mark_correct,
            tooltip="Reinforce this prediction as a correction prototype.",
        )
        self.correct_button.pack(side="left", expand=True, fill="x",
                                padx=(0, 4))
        self.wrong_button = RoundedButton(
            feedback, text="\u2717 Wrong", style="secondary",
            command=self.mark_wrong,
            tooltip="Pick the true character and save a correction.",
        )
        self.wrong_button.pack(side="left", expand=True, fill="x",
                               padx=(4, 0))

        self._set_feedback_enabled(False)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _on_brush_change(self, value):
        self.brush_width = int(float(value))
        self.brush_label.config(text=f"{self.brush_width}px")

    def _on_auto_toggle(self):
        if not self.auto_predict.get():
            self._cancel_auto_predict()

    def _start_drawing(self, event):
        self._cancel_auto_predict()
        self._invalidate_prediction()
        self.last_live_predict = 0.0
        self.cleared_strokes = []

        self.redo_stack = []
        stroke = {
            "width": self.brush_width,
            "points": [(event.x, event.y)],
        }
        self.strokes.append(stroke)

        self.last_x = event.x
        self.last_y = event.y
        self._paint_dot(event.x, event.y, self.brush_width, stroke=True)

    def _draw_line(self, event):
        if self.last_x is None or not self.strokes:
            return

        stroke = self.strokes[-1]
        stroke["points"].append((event.x, event.y))

        radius = stroke["width"] / 2
        self.canvas.create_line(
            self.last_x, self.last_y, event.x, event.y,
            fill="white", width=stroke["width"],
            capstyle=tk.ROUND, joinstyle=tk.ROUND, tags=("stroke",),
        )
        self.canvas.create_oval(
            event.x - radius, event.y - radius,
            event.x + radius, event.y + radius,
            fill="white", outline="white", tags=("stroke",),
        )
        self.draw.line(
            [(self.last_x, self.last_y), (event.x, event.y)],
            fill=255, width=stroke["width"],
        )
        self.draw.ellipse(
            [event.x - radius, event.y - radius,
             event.x + radius, event.y + radius],
            fill=255,
        )

        self.last_x = event.x
        self.last_y = event.y
        self._maybe_live_preview()

    def _maybe_live_preview(self):
        """Refresh the network/prediction while the user is still drawing."""
        if self.model is None or self.image.getbbox() is None:
            return
        if not self.auto_predict.get():
            return
        if getattr(self, "live_network", None) is not None:
            if not self.live_network.get():
                return

        interval = 0.12 if self.device.type in ("mps", "cuda") else 0.25
        now = time.monotonic()
        if now - self.last_live_predict < interval:
            return
        self.last_live_predict = now
        self.predict()

    def _stop_drawing(self, event):
        self.last_x = None
        self.last_y = None
        if self.auto_predict.get() and self.image.getbbox() is not None:
            self._schedule_predict()

    def _paint_dot(self, x, y, width, stroke=False):
        radius = width / 2
        tags = ("stroke",) if stroke else ()
        self.canvas.create_oval(
            x - radius, y - radius, x + radius, y + radius,
            fill="white", outline="white", tags=tags,
        )
        self.draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius], fill=255
        )

    def _schedule_predict(self):
        self._cancel_auto_predict()
        self.auto_job = self.root.after(350, self.predict)

    def _cancel_auto_predict(self):
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None

    def undo(self):
        self.last_x = None
        self.last_y = None
        if not self.strokes:
            if self.cleared_strokes:
                self.strokes = self.cleared_strokes
                self.cleared_strokes = []
                self.redo_stack = []
                self._render_strokes()
                self._invalidate_prediction()
                if self.auto_predict.get():
                    self._schedule_predict()
                else:
                    self._set_status("Restored the cleared drawing.", "muted")
            return
        self._cancel_auto_predict()
        self.cleared_strokes = []
        self.redo_stack.append(self.strokes.pop())
        self._render_strokes()
        self._invalidate_prediction()
        if self.image.getbbox() is not None and self.auto_predict.get():
            self._schedule_predict()
        else:
            self._set_status("Undo", "muted")

    def redo(self):
        self.last_x = None
        self.last_y = None
        if not self.redo_stack:
            return
        self._cancel_auto_predict()
        self.strokes.append(self.redo_stack.pop())
        self._render_strokes()
        self._invalidate_prediction()
        if self.image.getbbox() is not None and self.auto_predict.get():
            self._schedule_predict()

    def _render_strokes(self):
        self.canvas.delete("stroke")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

        for stroke in self.strokes:
            points = stroke["points"]
            width = stroke["width"]
            if len(points) == 1:
                self._paint_dot(points[0][0], points[0][1], width, stroke=True)
                continue

            self.draw.line(points, fill=255, width=width, joint="curve")
            radius = width / 2
            for point in points:
                self.draw.ellipse(
                    [point[0] - radius, point[1] - radius,
                     point[0] + radius, point[1] + radius],
                    fill=255,
                )
            flat = [coordinate for point in points for coordinate in point]
            self.canvas.create_line(
                *flat, fill="white", width=width,
                capstyle=tk.ROUND, joinstyle=tk.ROUND,
                smooth=True, splinesteps=8, tags=("stroke",),
            )

    def clear(self):
        self._cancel_auto_predict()
        self.cleared_strokes = self.strokes
        self.canvas.delete("stroke")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.strokes = []
        self.redo_stack = []
        self.last_x = None
        self.last_y = None
        self._invalidate_prediction()
        self._set_status("Canvas cleared \u00b7 Cmd/Ctrl+Z restores it.", "muted")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, prefix=None):
        self.auto_job = None

        if self.model is None:
            self._set_status("No model loaded. Press Start training first.", "warn")
            return

        if self.image.getbbox() is None:
            self._set_status("Draw a character first.", "warn")
            return

        tensor = preprocess_image(self.image)
        if tensor is None:
            return

        try:
            with torch.inference_mode():
                inputs = tensor.to(self.device)
                logits, cnn_features, hidden = (
                    self.model.forward_with_activations(inputs)
                )
                probabilities = torch.softmax(logits, dim=1)
                probabilities = self.corrections.blend(
                    probabilities, F.normalize(hidden, dim=1)
                )
                if not torch.isfinite(probabilities).all():
                    raise ValueError(
                        "Prediction contained NaN/Inf. The checkpoint or "
                        "correction prototypes are invalid."
                    )
        except Exception as error:
            self._set_status(f"Prediction failed: {error}", "error")
            return

        self.last_tensor = tensor.detach().cpu()
        self.last_features = F.normalize(hidden, dim=1)[0].detach().cpu()
        self.last_prediction = int(probabilities[0].argmax().item())

        top_probabilities, top_indices = probabilities[0].topk(TOP_K)
        pairs = [
            (CHAR_CLASSES[int(index)], float(probability))
            for probability, index in zip(top_probabilities, top_indices)
        ]

        best = self.last_prediction
        character = CHAR_CLASSES[best]
        confidence = float(top_probabilities[0]) * 100.0

        self.prediction_label.config(text=character)
        self.confidence_label.config(text=f"{confidence:.1f}%")
        self.bars.set(pairs)
        self._set_feedback_enabled(True)

        if getattr(self, "live_network", None) is None or self.live_network.get():
            self.network.update_activations(
                cnn_features[0].detach().cpu(),
                hidden[0].detach().cpu(),
                probabilities[0].detach().cpu(),
            )

        try:
            preview = tensor_to_preview(tensor)
            self.preview_photo = ImageTk.PhotoImage(preview)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(
                35, 35, image=self.preview_photo
            )
        except Exception:
            pass

        if character.isdigit():
            kind = "Digit"
        elif character.isupper():
            kind = "Uppercase"
        else:
            kind = "Lowercase"

        message = f"{kind} '{character}'  \u00b7  {confidence:.1f}% confidence"
        if prefix:
            message = f"{prefix}  \u00b7  {message}"
        self._set_status(message, "accent")

    def _invalidate_prediction(self):
        self.last_tensor = None
        self.last_features = None
        self.last_prediction = None
        self.prediction_label.config(text="\u2014")
        self.confidence_label.config(text="\u2014")
        self.bars.reset()
        self.preview_canvas.delete("all")
        self._set_feedback_enabled(False)
        if hasattr(self, "network"):
            self.network.clear_activations()

    def _set_feedback_enabled(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        if hasattr(self, "correct_button"):
            self.correct_button.config(state=state)
            self.wrong_button.config(state=state)

    # ------------------------------------------------------------------
    # Feedback and corrections
    # ------------------------------------------------------------------

    def mark_correct(self):
        if self.last_prediction is None or self.last_features is None:
            self._set_status("Make a prediction first.", "warn")
            return
        self._teach(
            self.last_prediction,
            prefix="Reinforced \u2713",
        )

    def mark_wrong(self):
        if self.last_prediction is None or self.last_features is None:
            self._set_status("Make a prediction first.", "warn")
            return
        self._open_correction_dialog()

    def _open_correction_dialog(self):
        if self.correction_dialog is not None:
            try:
                if self.correction_dialog.winfo_exists():
                    self.correction_dialog.lift()
                    self.correction_dialog.focus_force()
                    return
            except tk.TclError:
                pass
            self.correction_dialog = None

        predicted = CHAR_CLASSES[self.last_prediction]

        dialog = tk.Toplevel(self.root)
        self.correction_dialog = dialog
        dialog.title("Correct the prediction")
        dialog.configure(bg=CARD_BG)
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        dialog.bind(
            "<Destroy>",
            lambda event: self._clear_correction_dialog(event.widget),
            add="+",
        )

        body = tk.Frame(dialog, bg=CARD_BG, padx=18, pady=16)
        body.pack(fill="both", expand=True)

        tk.Label(
            body,
            text=f"Predicted \u201c{predicted}\u201d. What did you draw?",
            bg=CARD_BG, fg=TEXT, font=("Helvetica", 13, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        groups = (
            ("Digits", [char for char in CHAR_CLASSES if char.isdigit()]),
            ("Uppercase", [char for char in CHAR_CLASSES if char.isupper()]),
            ("Lowercase", [
                char for char in CHAR_CLASSES
                if char.islower()
            ]),
        )

        def apply(char):
            dialog.destroy()
            label = CHAR_CLASSES.index(char)
            self._teach(label, prefix=f"Corrected to '{char}' \u2713")

        for title, chars in groups:
            tk.Label(
                body, text=title.upper(), bg=CARD_BG, fg=FAINT,
                font=("Helvetica", 8, "bold"),
            ).pack(anchor="w", pady=(6, 3))

            grid = tk.Frame(body, bg=CARD_BG)
            grid.pack(fill="x")
            columns = 11
            for index, char in enumerate(chars):
                button = RoundedButton(
                    grid, text=char, style="char", width=3,
                    padding=(4, 4), radius=8,
                    font=("Helvetica", 11, "bold"),
                    command=lambda char=char: apply(char),
                )
                button.grid(
                    row=index // columns, column=index % columns,
                    padx=2, pady=2, sticky="ew",
                )

        RoundedButton(
            body, text="Cancel", style="secondary",
            command=dialog.destroy,
        ).pack(anchor="e", pady=(12, 0))

        dialog.bind("<Escape>", lambda event: dialog.destroy())
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (
            self.root.winfo_width() - dialog.winfo_width()
        ) // 2
        y = self.root.winfo_rooty() + (
            self.root.winfo_height() - dialog.winfo_height()
        ) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _clear_correction_dialog(self, widget=None):
        if widget is None or widget is self.correction_dialog:
            self.correction_dialog = None

    def _teach(self, label: int, prefix: str):
        if self.last_features is None:
            return

        try:
            self.corrections.add(self.last_features, label)
            fingerprint = (
                model_fingerprint(self.model) if self.model is not None else None
            )
            self.corrections.save(fingerprint=fingerprint)
        except Exception as error:
            self._set_status(f"Could not store correction: {error}", "error")
            return

        self._update_corrections_label()
        self.predict(prefix=prefix)

    def reset_corrections(self):
        if self.corrections.count == 0:
            return

        if not messagebox.askyesno(
            "Reset corrections",
            "Delete all saved correction prototypes?",
            parent=self.root,
        ):
            return

        try:
            self.corrections.reset()
        except OSError as error:
            self._set_status(f"Could not clear corrections: {error}", "error")
            return

        self._update_corrections_label()
        if self.last_tensor is not None and self.image.getbbox() is not None:
            self.predict(prefix="Corrections reset")
        else:
            self._invalidate_prediction()
        self._set_status("Corrections reset.", "muted")

    def _update_corrections_label(self):
        count = self.corrections.count
        self.corrections_label.config(
            text=f"{count} correction{'s' if count != 1 else ''}"
        )
        if hasattr(self, "reset_corrections_button"):
            self.reset_corrections_button.config(
                state="normal" if count else "disabled"
            )

    # ------------------------------------------------------------------
    # Shortcuts
    # ------------------------------------------------------------------

    def _typing(self, event) -> bool:
        return isinstance(
            event.widget,
            (
                ttk.Entry, ttk.Combobox, ttk.Spinbox, tk.Text, tk.Entry,
                tk.Spinbox, RoundedButton, ToggleSwitch,
            ),
        )

    def _shortcut_predict(self, event):
        if self._typing(event):
            return "break"
        self.predict()

    def _shortcut_clear(self, event):
        if self._typing(event):
            return "break"
        self.clear()

    def _shortcut_undo(self, event):
        if self._typing(event):
            return "break"
        self.undo()

    def _shortcut_redo(self, event):
        if self._typing(event):
            return "break"
        self.redo()

    # ------------------------------------------------------------------
    # Center column: live network
    # ------------------------------------------------------------------

    def _build_center_column(self, parent):
        card, body = self._card(parent)
        card.pack(fill="both", expand=True)

        head = self._heading(body, "Live Network", "sampled 1024 \u2192 128 \u2192 47")

        controls = tk.Frame(head, bg=CARD_BG)
        controls.pack(side="right")

        self.live_network = tk.BooleanVar(value=True)
        ToggleSwitch(
            controls, text="Live", variable=self.live_network,
            command=self._on_live_toggle,
        ).pack(side="left", padx=(0, 8))
        RoundedButton(
            controls, text="Reset view", style="ghost",
            padding=(8, 4), font=("Helvetica", 9),
            command=lambda: self.network.reset_view(),
            tooltip="Return the network to its original zoom and position.",
        ).pack(side="left", padx=2)
        RoundedButton(
            controls, text="Save SVG", style="ghost",
            padding=(8, 4), font=("Helvetica", 9),
            command=self._save_network_svg,
            tooltip="Save the current network diagram as a vector file.",
        ).pack(side="left", padx=2)

        network_panel = RoundedPanel(
            body, fill=CANVAS_BG, outline=BORDER, radius=16,
            padding=5, bg=CARD_BG,
        )
        network_panel.pack(fill="both", expand=True, pady=(9, 6))
        self.network = NetworkView(
            network_panel.inner, model=self.model, width=520, height=620,
        )
        self.network.pack(fill="both", expand=True)

        footer = tk.Frame(body, bg=CARD_BG)
        footer.pack(fill="x")

        legend = tk.Frame(footer, bg=CARD_BG)
        legend.pack(side="left")
        for label, color in (
            ("positive", CYAN), ("negative", RED), ("top class", GREEN)
        ):
            tk.Label(
                legend, text="\u25cf", bg=CARD_BG, fg=color,
                font=("Helvetica", 8),
            ).pack(side="left", padx=(0, 3))
            tk.Label(
                legend, text=label, bg=CARD_BG, fg=FAINT,
                font=("Helvetica", 8),
            ).pack(side="left", padx=(0, 8))

        tk.Label(
            footer,
            text="drag to pan  \u00b7  scroll to zoom  \u00b7  click to trace",
            bg=CARD_BG, fg=FAINT, font=("Helvetica", 8),
        ).pack(side="right")

    def _on_live_toggle(self):
        if not self.live_network.get():
            self.network.clear_activations()
            self._set_status("Live activations paused.", "muted")
        else:
            self._set_status("Live activations resumed.", "accent")
            if self.last_tensor is not None and self.image.getbbox() is not None:
                self.predict()

    # ------------------------------------------------------------------
    # Right column: training
    # ------------------------------------------------------------------

    def _build_right_column(self, parent):
        card, body = self._card(parent)
        card.pack(fill="both", expand=True)

        train_head = self._heading(
            body, "Train", "EMNIST-balanced \u00b7 47 classes"
        )
        InfoDot(
            train_head,
            "Training runs in a background thread. The current model stays "
            "usable while a new one trains.",
        ).pack(side="left", padx=(6, 0), pady=(3, 0))

        settings = tk.Frame(body, bg=CARD_BG)
        settings.pack(fill="x", pady=(10, 8))
        for column in range(3):
            settings.grid_columnconfigure(column, weight=1)

        setting_heads = (
            (
                "EPOCHS",
                "One epoch is one complete pass over the training data. "
                "More epochs can improve accuracy but take longer.",
            ),
            (
                "BATCH",
                "Batch size is the number of drawings processed before each "
                "weight update. Larger batches are faster but use more memory.",
            ),
            (
                "LEARNING RATE",
                "How far the weights move on each update. Smaller values learn "
                "slowly; larger values can become unstable.",
            ),
        )
        for column, (title, tip) in enumerate(setting_heads):
            head = tk.Frame(settings, bg=CARD_BG)
            head.grid(
                row=0, column=column, sticky="w",
                padx=(0 if column == 0 else 5, 0),
            )
            tk.Label(
                head, text=title, bg=CARD_BG, fg=FAINT,
                font=("Helvetica", 7, "bold"),
            ).pack(side="left")
            InfoDot(head, tip).pack(side="left", padx=(3, 0))

        self.epochs_var = tk.StringVar(value=str(DEFAULT_EPOCHS))
        self.batch_var = tk.StringVar(value=str(BATCH_SIZE))
        self.lr_var = tk.StringVar(value=str(LEARNING_RATE))

        self.epochs_spin = ttk.Spinbox(
            settings, from_=1, to=200, textvariable=self.epochs_var,
            width=6,
        )
        self.epochs_spin.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        self.batch_combo = ttk.Combobox(
            settings, values=("32", "64", "128", "256"),
            textvariable=self.batch_var, state="readonly", width=5,
        )
        self.batch_combo.grid(row=1, column=1, sticky="ew", padx=(5, 0),
                              pady=(2, 0))

        self.lr_combo = ttk.Combobox(
            settings, values=("0.0003", "0.001", "0.003"),
            textvariable=self.lr_var, width=8,
        )
        self.lr_combo.grid(row=1, column=2, sticky="ew", padx=(5, 0),
                           pady=(2, 0))

        buttons = tk.Frame(body, bg=CARD_BG)
        buttons.pack(fill="x", pady=(0, 8))
        self.start_button = RoundedButton(
            buttons, text="Start training", style="primary",
            command=self._start_training,
            tooltip="Train in the background; the current model stays usable.",
        )
        self.start_button.pack(side="left", expand=True, fill="x",
                               padx=(0, 4))
        self.stop_button = RoundedButton(
            buttons, text="Stop", style="danger",
            command=self._stop_training,
            tooltip=(
                "Stop after the current batch. Completed epochs are saved "
                "to a separate *_stopped checkpoint; the loaded model is kept."
            ),
        )
        self.stop_button.pack(side="left", padx=(4, 0))

        self.continue_training = tk.BooleanVar(value=False)
        ToggleSwitch(
            body, text="Continue from current weights",
            variable=self.continue_training, font=("Helvetica", 9),
        ).pack(anchor="w", pady=(0, 6))

        tk.Label(
            body,
            text=(
                "epoch = one full pass  \u00b7  batch = images per update  "
                "\u00b7  lr = step size"
            ),
            bg=CARD_BG, fg=FAINT, font=("Helvetica", 8),
            wraplength=278, justify="left",
        ).pack(anchor="w", pady=(0, 7))

        self.progress = ttk.Progressbar(
            body, mode="determinate", maximum=100, value=0,
        )
        self.progress.pack(fill="x")

        self.progress_label = tk.Label(
            body, text="Idle", bg=CARD_BG, fg=MUTED,
            font=("Menlo", 8), anchor="w",
        )
        self.progress_label.pack(fill="x", pady=(3, 6))

        stats_panel = RoundedPanel(
            body, fill=CARD_BG_ALT, outline=BORDER, radius=12,
            padding=9, bg=CARD_BG,
        )
        stats_panel.pack(fill="x")
        stats = stats_panel.inner
        for column in range(4):
            stats.grid_columnconfigure(column, weight=1)

        self.loss_var = tk.StringVar(value="\u2014")
        self.train_acc_var = tk.StringVar(value="\u2014")
        self.test_acc_var = tk.StringVar(value="\u2014")
        self.best_acc_var = tk.StringVar(value="\u2014")

        for column, (title, variable, color) in enumerate((
            ("LOSS", self.loss_var, TEXT),
            ("TRAIN", self.train_acc_var, TEXT),
            ("TEST", self.test_acc_var, ACCENT_SOFT),
            ("BEST", self.best_acc_var, MUTED),
        )):
            tk.Label(
                stats, text=title, bg=CARD_BG_ALT, fg=FAINT,
                font=("Helvetica", 7, "bold"),
            ).grid(row=0, column=column, sticky="w")
            tk.Label(
                stats, textvariable=variable, bg=CARD_BG_ALT, fg=color,
                font=("Menlo", 10, "bold"),
            ).grid(row=1, column=column, sticky="w")

        chart_row = tk.Frame(body, bg=CARD_BG)
        chart_row.pack(fill="x", pady=(8, 3))
        tk.Label(
            chart_row, text="ACCURACY", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 7, "bold"),
        ).pack(side="left")
        tk.Label(
            chart_row, text="per epoch", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 8),
        ).pack(side="right")

        self.chart = TrainingChart(body, width=280)
        self.chart.pack(fill="x", pady=(0, 8))

        log_head = tk.Frame(body, bg=CARD_BG)
        log_head.pack(fill="x", pady=(0, 3))
        tk.Label(
            log_head, text="LOG", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 7, "bold"),
        ).pack(side="left")

        log_panel = RoundedPanel(
            body, fill=CARD_BG_ALT, outline=BORDER, radius=12,
            padding=2, bg=CARD_BG,
        )
        log_panel.pack(fill="both", expand=True)
        log_frame = log_panel.inner

        self.log_text = tk.Text(
            log_frame, height=7, width=1, bg=CARD_BG_ALT, fg=MUTED,
            insertbackground=TEXT, relief="flat", wrap="word",
            font=("Menlo", 8), padx=7, pady=5, bd=0,
            highlightthickness=0, state="disabled",
        )
        self.log_text.pack(side="left", fill="both", expand=True,
                           padx=1, pady=1)

        scrollbar = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.log_text.yview,
        )
        scrollbar.pack(side="right", fill="y", pady=1, padx=(0, 1))
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.tag_configure("info", foreground=MUTED)
        self.log_text.tag_configure("good", foreground=TEXT)
        self.log_text.tag_configure("warn", foreground="#fbbf24")
        self.log_text.tag_configure("error", foreground="#fca5a5")
        self.log_text.tag_configure("accent", foreground=TEXT)

        self.model_info_label = tk.Label(
            body, text="\u2014", bg=CARD_BG, fg=FAINT,
            font=("Helvetica", 8), anchor="w",
        )
        self.model_info_label.pack(fill="x", pady=(6, 0))

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=APP_BG)
        bar.grid(row=2, column=0, columnspan=3, sticky="ew",
                 padx=16, pady=(8, 8))

        self.status_var = tk.StringVar(value="Ready.")
        self.status_label = tk.Label(
            bar, textvariable=self.status_var, bg=APP_BG, fg=MUTED,
            font=("Helvetica", 9), anchor="w",
        )
        self.status_label.pack(side="left")

        tk.Label(
            bar,
            text="Enter predict  \u00b7  Esc clear  \u00b7  \u2318Z undo",
            bg=APP_BG, fg=FAINT, font=("Helvetica", 8),
        ).pack(side="right")

    def _set_status(self, message: str, tone: str = "muted"):
        colors = {
            "muted": MUTED,
            "accent": TEXT,
            "good": TEXT,
            "warn": "#fbbf24",
            "error": "#fca5a5",
        }
        if tone == "error":
            message = "\u2715 " + message
        elif tone == "warn":
            message = "\u26a0 " + message
        self.status_var.set(message)
        self.status_label.config(fg=colors.get(tone, MUTED))

    # ------------------------------------------------------------------
    # Training control
    # ------------------------------------------------------------------

    def _start_training(self):
        if self.training_active:
            return

        try:
            epochs = int(self.epochs_var.get())
            batch_size = int(self.batch_var.get())
            learning_rate = float(self.lr_var.get())
        except ValueError:
            messagebox.showerror(
                "Invalid settings",
                "Epochs and batch size must be positive integers, and the "
                "learning rate must be greater than zero.",
                parent=self.root,
            )
            return

        try:
            validate_training_args(epochs, batch_size, learning_rate)
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error), parent=self.root)
            return

        self.training_active = True
        self.training_epochs = epochs
        self.stop_event = threading.Event()
        self._set_training_active(True)
        self.chart.reset()
        self.progress["value"] = 0
        self.progress_label.config(text=f"Preparing \u00b7 0/{epochs} epochs")
        self.loss_var.set("\u2014")
        self.train_acc_var.set("\u2014")
        self.test_acc_var.set("\u2014")
        self.best_accuracy = None
        self.best_acc_var.set("\u2014")
        self._log("Training started.", "accent")

        initial_state = None
        if self.continue_training.get() and self.model is not None:
            initial_state = {
                key: value.detach().cpu().clone()
                for key, value in self.model.state_dict().items()
            }
            self._log("Continuing from the currently loaded weights.", "info")

        def worker():
            try:
                train_model(
                    self.device,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=learning_rate,
                    save_path=MODEL_PATH,
                    report=self.training_queue.put,
                    should_stop=self.stop_event.is_set,
                    initial_state=initial_state,
                )
            except TrainingCancelled:
                self.training_queue.put({"type": "cancelled"})
            except Exception as error:
                self.training_queue.put({
                    "type": "error",
                    "message": f"{type(error).__name__}: {error}",
                })

        self.training_thread = threading.Thread(
            target=worker, name="charnet-training", daemon=True
        )
        self.training_thread.start()
        self._set_status("Training in progress \u00b7 predictions use the current model.", "accent")

    def _stop_training(self):
        if not self.training_active:
            return
        self.stop_event.set()
        self.stop_button.config(state="disabled",
                                text="Stopping...")
        self._log("Stop requested; finishing the current batch.", "warn")
        self._set_status("Stopping training after the current batch...", "warn")

    def _set_training_active(self, active: bool):
        if hasattr(self, "stop_button"):
            self.start_button.config(
                state="disabled" if active else "normal"
            )
            self.stop_button.config(
                state="normal" if active else "disabled",
                text="Stop",
            )
            state = "disabled" if active else "normal"
            self.epochs_spin.config(state=state)
            self.batch_combo.config(state="disabled" if active else "readonly")
            self.lr_combo.config(state="disabled" if active else "normal")
            if hasattr(self, "load_button"):
                self.load_button.config(
                    state="disabled" if active or self.weights_loading else "normal"
                )
            if hasattr(self, "export_button"):
                self.export_button.config(state=state)

    def _poll_training(self):
        # Bound the work per Tk callback: a long run can queue thousands of
        # batch events, and draining them all in one callback freezes the UI.
        drained = 0
        while drained < 200:
            try:
                event = self.training_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_training_event(event)
            drained += 1
        delay = 1 if drained >= 200 else 80
        self.root.after(delay, self._poll_training)

    def _handle_training_event(self, event):
        kind = event.get("type")

        if kind == "log":
            self._log(event.get("message", ""), "info")

        elif kind == "batch":
            epoch = event["epoch"]
            epochs = event["epochs"]
            batch = event["batch"]
            total_batches = max(event["total_batches"], 1)
            fraction = ((epoch - 1) + batch / total_batches) / epochs
            self.progress["value"] = fraction * 100
            self.progress_label.config(
                text=(
                    f"Epoch {epoch}/{epochs}  \u00b7  "
                    f"batch {batch}/{total_batches}"
                )
            )
            self.loss_var.set(f"{event['loss']:.4f}")
            self.train_acc_var.set(f"{event['accuracy']:.1f}%")

        elif kind == "epoch":
            epoch = event["epoch"]
            epochs = event["epochs"]
            self.progress["value"] = epoch / epochs * 100
            self.progress_label.config(
                text=f"Epoch {epoch}/{epochs} complete"
            )
            self.loss_var.set(f"{event['loss']:.4f}")
            self.train_acc_var.set(f"{event['train_accuracy']:.1f}%")
            self.test_acc_var.set(f"{event['test_accuracy']:.1f}%")
            self.chart.add(
                event["train_accuracy"], event["test_accuracy"]
            )
            if (
                self.best_accuracy is None
                or event["test_accuracy"] > self.best_accuracy
            ):
                self.best_accuracy = event["test_accuracy"]
                self.best_acc_var.set(f"{self.best_accuracy:.1f}%")
            self._log(
                f"Epoch {epoch}/{epochs}: loss {event['loss']:.4f} \u00b7 "
                f"train {event['train_accuracy']:.2f}% \u00b7 "
                f"test {event['test_accuracy']:.2f}%",
                "good",
            )

        elif kind == "done":
            self.progress["value"] = 100
            self.progress_label.config(text="Training complete")
            self._log(
                f"Saved weights to {Path(event['path']).name} \u00b7 "
                f"test accuracy {event['test_accuracy']:.2f}%",
                "good",
            )
            if self._finish_training(load=True):
                self._set_status(
                    f"Training complete \u00b7 test accuracy "
                    f"{event['test_accuracy']:.2f}%",
                    "good",
                )
            else:
                self._set_status(
                    "Training finished, but the new weights could not be "
                    "loaded. See the log.",
                    "error",
                )

        elif kind == "checkpoint":
            self._log(
                f"Saved completed epochs to {Path(event['path']).name} "
                f"\u00b7 test accuracy {event['test_accuracy']:.2f}%",
                "warn",
            )

        elif kind == "best":
            self._log(
                f"Epoch {event.get('epoch', '?')} improved to "
                f"{event['test_accuracy']:.2f}% \u00b7 saved "
                f"{Path(event['path']).name}",
                "good",
            )

        elif kind == "weights_loaded":
            self.weights_loading = False
            self._apply_loaded_model(event["model"], Path(event["path"]))
            self.load_button.config(state="normal")

        elif kind == "weights_error":
            self.weights_loading = False
            self.load_button.config(state="normal")
            message = event.get("message", "Unknown error")
            self._log(f"Could not load weights: {message}", "error")
            messagebox.showerror("Load failed", message, parent=self.root)
            self._set_status("Weights could not be loaded. See the log.", "error")

        elif kind == "cancelled":
            self._log("Training cancelled; the previous weights were kept.", "warn")
            self.progress_label.config(text="Cancelled")
            self._finish_training(load=False)
            self._set_status("Training cancelled.", "warn")

        elif kind == "error":
            message = event.get("message", "Unknown error")
            self._log(f"Training failed: {message}", "error")
            self.progress_label.config(text="Failed")
            self._finish_training(load=False)
            self._set_status("Training failed. See the log.", "error")

    def _finish_training(self, load: bool) -> bool:
        self.training_active = False
        self._set_training_active(False)

        if not load:
            return True

        try:
            model = load_model(self.device)
        except Exception as error:
            self._log(f"Could not load new weights: {error}", "error")
            return False

        if model is None:
            self._log("Training finished but no weights were found.", "error")
            return False

        self.model = model
        self.weights_path = MODEL_PATH
        self.network.set_model(model)
        self._update_model_badge()
        self._update_model_info()
        self._invalidate_prediction()

        if self.corrections.count:
            self._check_stale_corrections(model)

        if self.image.getbbox() is not None:
            self.predict(prefix="New model")

        return True

    def _check_stale_corrections(self, model) -> None:
        """Offer to drop prototypes captured against different weights."""
        if not self.corrections.count:
            return
        stored = self.corrections.fingerprint
        if stored is None:
            self._log(
                "Corrections were saved before model fingerprinting; reset "
                "them if predictions look wrong.",
                "warn",
            )
            return
        try:
            current = model_fingerprint(model)
        except Exception:
            return
        if stored == current:
            return

        clear = messagebox.askyesno(
            "Model changed",
            "The saved corrections were captured with different model "
            "weights, so they may be stale.\n\nClear them now?",
            parent=self.root,
        )
        if clear:
            try:
                self.corrections.reset()
            except OSError as error:
                self._log(f"Could not clear corrections: {error}", "error")
            else:
                self._update_corrections_label()
                self._log("Corrections cleared for the new model.", "info")

    # ------------------------------------------------------------------
    # Model state and logging
    # ------------------------------------------------------------------

    def _load_initial_model(self):
        try:
            self.model = load_model(self.device)
        except Exception as error:
            self.model = None
            self._startup_error = str(error)
        else:
            self._startup_error = None

        self.network.set_model(self.model)
        self._update_model_badge()
        self._update_model_info()
        if self.model is None:
            self.weights_path = MODEL_PATH

    def _load_weights(self):
        if self.training_active:
            self._set_status("Stop training before loading different weights.", "warn")
            return
        if self.weights_loading:
            return

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Load weights",
            initialdir=str(APP_DIR),
            filetypes=[
                ("PyTorch weights", "*.pth *.pt"),
                ("All files", "*"),
            ],
        )
        if not path:
            return

        # Loading runs on a worker thread: a multi-gigabyte checkpoint used to
        # freeze the whole Tk event loop with no progress or cancel.
        self.weights_loading = True
        self.load_button.config(state="disabled")
        self._log(f"Loading {Path(path).name}...", "info")
        self._set_status(f"Loading {Path(path).name}...", "muted")
        threading.Thread(
            target=self._load_weights_worker,
            args=(path,),
            name="charnet-load-weights",
            daemon=True,
        ).start()

    def _load_weights_worker(self, path: str):
        try:
            model = load_model(self.device, path)
        except Exception as error:
            self.training_queue.put({
                "type": "weights_error",
                "message": f"{type(error).__name__}: {error}",
                "path": path,
            })
            return

        if model is None:
            self.training_queue.put({
                "type": "weights_error",
                "message": f"File not found:\n{path}",
                "path": path,
            })
            return

        self.training_queue.put({
            "type": "weights_loaded",
            "model": model,
            "path": path,
        })

    def _apply_loaded_model(self, model, path: Path):
        self.model = model
        self.weights_path = Path(path)
        self.network.set_model(model)
        self._update_model_badge()
        self._update_model_info()
        self._invalidate_prediction()
        self._log(f"Loaded {self.weights_path.name}.", "good")
        self._set_status(f"Loaded {self.weights_path.name}.", "good")

        self._check_stale_corrections(model)

        if self.image.getbbox() is not None:
            self.predict(prefix="Loaded weights")

    def _update_model_badge(self):
        if self.model is None:
            self.model_badge.config(
                text="NO MODEL", fg=MUTED, bg=CARD_BG_ALT,
                highlightbackground=BORDER,
            )
        else:
            self.model_badge.config(
                text="MODEL READY", fg=TEXT, bg="#1f1f22",
                highlightbackground="#4a4a4f",
            )

    def _update_model_info(self):
        if self.model is None:
            self.model_info_label.config(
                text=f"No weights \u00b7 {self.weights_path.name} missing"
            )
            return

        device_name = "MPS" if self.device.type == "mps" else (
            "CUDA" if self.device.type == "cuda" else "CPU"
        )
        self.model_info_label.config(
            text=(
                f"{human_params(count_parameters(self.model))} parameters  "
                f"\u00b7  {device_name}  \u00b7  {self.weights_path.name}"
            )
        )

    def _log_startup(self):
        device_name = "MPS" if self.device.type == "mps" else (
            "CUDA" if self.device.type == "cuda" else "CPU"
        )
        self._log("CharNet Studio ready.", "accent")
        self._log(f"Device: {device_name}", "info")

        if self.model is not None:
            self._log(
                f"Loaded {self.weights_path.name} "
                f"({human_params(count_parameters(self.model))} parameters).",
                "good",
            )
            self._set_status("Model loaded \u00b7 draw a character to begin.", "muted")
        else:
            if getattr(self, "_startup_error", None):
                self._log(
                    f"Could not load {MODEL_PATH.name}: {self._startup_error}",
                    "error",
                )
            else:
                self._log(
                    f"No {MODEL_PATH.name} found. Press Start training.",
                    "warn",
                )
            self._set_status("No model loaded \u00b7 train one to start predicting.", "warn")

        if self.corrections.count:
            self._log(
                f"{self.corrections.count} correction prototype(s) loaded.",
                "info",
            )
        if self.corrections.load_error:
            self._log(self.corrections.load_error, "error")
            self._log(
                "The unreadable corrections file was copied to "
                f"{self.corrections.path.name}.corrupt; it will not be "
                "overwritten silently.",
                "warn",
            )

    def _log(self, message: str, tag: str = "info"):
        if not hasattr(self, "log_text"):
            return
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{timestamp}  {message}\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Export and shutdown
    # ------------------------------------------------------------------

    def _export_onnx(self):
        if self.export_busy:
            return
        if self.model is None:
            messagebox.showinfo(
                "No model", "Train or load a model before exporting.",
                parent=self.root,
            )
            return

        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export ONNX",
            initialdir=str(APP_DIR),
            initialfile="charnet32.onnx",
            defaultextension=".onnx",
            filetypes=[("ONNX model", "*.onnx")],
        )
        if not path:
            return

        self.export_busy = True
        self.export_button.config(state="disabled")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            export_onnx(self.model, path)
        except Exception as error:
            self._log(f"ONNX export failed: {error}", "error")
            messagebox.showerror(
                "Export failed", str(error), parent=self.root
            )
        else:
            self._log(f"Exported {Path(path).name}.", "good")
            messagebox.showinfo(
                "Export complete",
                "Saved:\n"
                f"{path}\n\n"
                "Input: image_0_1, N x 1 x 32 x 32, raw 0-1 pixels from "
                "preprocess_image.\n"
                "Output: probabilities, N x 47 softmax scores.\n"
                "Taught corrections are not included.",
                parent=self.root,
            )
        finally:
            self.export_busy = False
            self.export_button.config(
                state="disabled" if self.training_active else "normal"
            )
            self.root.config(cursor="")

    def _save_network_svg(self):
        if self.model is None:
            messagebox.showinfo(
                "No model", "Train or load a model before exporting.",
                parent=self.root,
            )
            return

        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save network SVG",
            initialdir=str(APP_DIR),
            initialfile="network_web.svg",
            defaultextension=".svg",
            filetypes=[("SVG image", "*.svg")],
        )
        if not path:
            return

        try:
            self.network.export_svg(path)
        except Exception as error:
            messagebox.showerror(
                "Export failed", str(error), parent=self.root
            )
        else:
            self._log(f"Saved network diagram to {Path(path).name}.", "good")
            self._set_status(f"Saved {Path(path).name}.", "good")

    def _on_close(self):
        if self.training_active:
            if not messagebox.askyesno(
                "Training in progress",
                "Stop training and quit? Completed epochs are checkpointed "
                "before the window closes.",
                parent=self.root,
            ):
                return
            self.stop_event.set()
            self._set_status("Saving the last completed epoch...", "muted")
            thread = self.training_thread
            if thread is not None and thread.is_alive():
                self.root.update_idletasks()
                thread.join(timeout=5.0)

        self.root.destroy()


# ============================================================================
# Command line
# ============================================================================

def _console_report(event):
    kind = event.get("type")

    if kind == "log":
        print(event.get("message", ""), flush=True)
    elif kind == "batch":
        print(
            f"\r  epoch {event['epoch']}/{event['epochs']} "
            f"\u00b7 batch {event['batch']}/{event['total_batches']} "
            f"\u00b7 loss {event['loss']:.4f}",
            end="", flush=True,
        )
    elif kind == "epoch":
        print(
            f"\rEpoch {event['epoch']}/{event['epochs']} \u00b7 "
            f"loss {event['loss']:.4f} \u00b7 "
            f"train {event['train_accuracy']:.2f}% \u00b7 "
            f"test {event['test_accuracy']:.2f}%",
            flush=True,
        )
    elif kind == "done":
        print(f"Saved {event['path']}", flush=True)
    elif kind == "checkpoint":
        print(
            f"Saved interrupted checkpoint {event['path']} "
            f"({event['test_accuracy']:.2f}% test)",
            flush=True,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="CharNet Studio: draw, inspect and train a 47-class "
                    "character recogniser.",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="train from the terminal instead of opening the GUI",
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help=f"training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"mini-batch size (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr", type=float, default=LEARNING_RATE,
        help=f"learning rate (default: {LEARNING_RATE})",
    )
    parser.add_argument(
        "--output", default=str(MODEL_PATH),
        help=f"training output path (default: {MODEL_PATH.name})",
    )
    parser.add_argument(
        "--export-onnx", nargs="?", const=str(APP_DIR / "charnet32.onnx"),
        metavar="PATH",
        help="export weights to ONNX and exit",
    )
    parser.add_argument(
        "--weights", default=None,
        help=(
            "weights used for export (default: the --output checkpoint when "
            f"--train is used, otherwise {MODEL_PATH.name})"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="optional random seed",
    )
    return parser.parse_args()


def resolve_export_weights(args) -> Path:
    """Pick the checkpoint to export after considering training options."""
    if args.weights is not None:
        return Path(args.weights)
    if args.train:
        return Path(args.output)
    return MODEL_PATH


def main():
    args = parse_args()

    if args.train:
        try:
            validate_training_args(args.epochs, args.batch_size, args.lr)
        except ValueError as error:
            raise SystemExit(f"error: {error}")

        device = get_device()
        print("=" * 58)
        print("  CHARNET STUDIO - TRAINING")
        print("=" * 58)
        print(f"Device: {device}")
        print(f"Classes: {NUM_CLASSES}")
        print(" ".join(CHAR_CLASSES))
        print()

        try:
            train_model(
                device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_path=args.output,
                report=_console_report,
                seed=args.seed,
            )
        except TrainingCancelled:
            print("Training cancelled.")
            return
        except KeyboardInterrupt:
            print("\nTraining cancelled.")
            return

    if args.export_onnx is not None:
        device = torch.device("cpu")
        weights = resolve_export_weights(args)
        model = load_model(device, weights)
        if model is None:
            raise SystemExit(f"Weights not found: {weights}")
        export_onnx(model, args.export_onnx)
        print(f"Exported {args.export_onnx}")
        return

    if args.train:
        return

    root = tk.Tk()
    CharNetStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
