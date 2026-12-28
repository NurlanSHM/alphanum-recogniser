"""Train InkNet on EMNIST ByClass and save a bridge-ready checkpoint.

EMNIST ByClass has 62 classes (digits, upper-case, lower-case) while InkNet
outputs the 95 printable ASCII classes.  Each ByClass label is mapped into the
95-character index space so the output layer stays fixed and space, punctuation,
and symbols can be added later without changing the architecture.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import numbers
import os
import random
import ssl
import struct
import string
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    WeightedRandomSampler,
    get_worker_info,
)

from ..recognition.charset import CLASSES, INDEX, NUM_CLASSES
from .model import INPUT_SIZE, NORM_MEAN, NORM_STD, InkNet, default_device
from .preprocess import (
    augment_glyph,
    fit_glyph as fit_glyph,
    glyph_array,
    input_array,
)
from .synthetic import (
    DEFAULT_SYNTHETIC_SAMPLES,
    SYNTHETIC_CLASSES,
    SyntheticAscii,
    available_fonts,
)


def glyph_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an already-framed grayscale crop into a torch tensor."""
    return torch.from_numpy(glyph_array(image))


def input_tensor(image: Image.Image) -> torch.Tensor:
    """Fit and normalise a crop into an InkNet input tensor."""
    return torch.from_numpy(input_array(image))


EMNIST_MIRROR = "https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/main"

# Label order used by EMNIST ByClass (and torchvision's EMNIST split).
BYCLASS_CHARS = string.digits + string.ascii_uppercase + string.ascii_lowercase
assert len(BYCLASS_CHARS) == 62

BYCLASS_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "test-images-idx3-ubyte",
    "test-labels-idx1-ubyte",
)

MAX_DOWNLOAD_BYTES = 1024 * 1024 * 1024
DEFAULT_EPOCHS = 8
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LABEL_SMOOTHING = 0.05
DEFAULT_BALANCE_POWER = 0.75
DEFAULT_SELECTION_METRIC = "macro_f1"


# ---------------------------------------------------------------------------
# IDX files and download
# ---------------------------------------------------------------------------


def _valid_idx(path: Path, *, images: bool) -> bool:
    if not path.is_file():
        return False
    magic = b"\x00\x00\x08\x03" if images else b"\x00\x00\x08\x01"
    try:
        with path.open("rb") as handle:
            header = handle.read(8)
            if len(header) < 8 or header[:4] != magic:
                return False
            count = struct.unpack(">I", header[4:8])[0]
            if count == 0:
                return False
            if images:
                dims = handle.read(8)
                if len(dims) < 8:
                    return False
                rows, cols = struct.unpack(">II", dims)
                if rows == 0 or cols == 0:
                    return False
                expected = 16 + count * rows * cols
            else:
                expected = 8 + count
        return path.stat().st_size == expected
    except OSError:
        return False


def _download_gz(url: str, target: Path, timeout: float = 120.0) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Ink2Text-Trainer"})
        with urllib.request.urlopen(
            request, timeout=timeout, context=_ssl_context()
        ) as response, gzip.GzipFile(fileobj=response) as stream, partial.open(
            "wb"
        ) as output:
            written = 0
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_DOWNLOAD_BYTES:
                    raise ValueError("download is larger than expected")
                output.write(chunk)
        os.replace(partial, target)
    except (OSError, ValueError, urllib.error.URLError) as error:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download {url}: {error}. Place the extracted IDX file at "
            f"{target} and run again."
        ) from error


def _ssl_context() -> ssl.SSLContext:
    """Use certifi when the interpreter lacks a system certificate bundle."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except (ImportError, OSError):
        return ssl.create_default_context()


def ensure_byclass(data_dir: Path, mirror: str = EMNIST_MIRROR) -> Path:
    """Download and verify the four EMNIST ByClass IDX files if needed."""
    raw = data_dir / "EMNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in BYCLASS_FILES:
        target = raw / f"emnist-byclass-{name}"
        images = "images" in name
        if _valid_idx(target, images=images):
            continue
        url = f"{mirror.rstrip('/')}/emnist-byclass-{name}.gz"
        print(f"Downloading {url}", flush=True)
        _download_gz(url, target)
        if not _valid_idx(target, images=images):
            target.unlink(missing_ok=True)
            raise RuntimeError(f"downloaded file failed IDX validation: {target}")
    return raw


def load_idx_images(path: Path) -> np.ndarray:
    """Load an IDX image file upright: (count, 28, 28) uint8."""
    with path.open("rb") as handle:
        header = handle.read(16)
        if len(header) != 16:
            raise ValueError(f"IDX image file is truncated: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 0x00000803:
            raise ValueError(f"not an IDX image file: {path}")
        if count == 0:
            raise ValueError(f"IDX image file contains no samples: {path}")
        if rows == 0 or cols == 0:
            raise ValueError(f"IDX image dimensions must be positive: {path}")
        raw = handle.read()
    expected = count * rows * cols
    if len(raw) != expected:
        raise ValueError(f"IDX image file has wrong size: {path}")
    images = np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, cols)
    # EMNIST stores each glyph transposed relative to normal reading orientation.
    return np.transpose(images, (0, 2, 1)).copy()


def load_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"IDX label file is truncated: {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 0x00000801:
            raise ValueError(f"not an IDX label file: {path}")
        if count == 0:
            raise ValueError(f"IDX label file contains no samples: {path}")
        raw = handle.read()
    if len(raw) != count:
        raise ValueError(f"IDX label file has wrong size: {path}")
    return np.frombuffer(raw, dtype=np.uint8).copy()


def balance_weights(targets: np.ndarray, power: float) -> torch.Tensor:
    """Return per-sample sampling weights that soften EMNIST class imbalance.

    A sample's weight is ``class_count ** -power`` normalised to mean one over
    the supplied targets. ``power=0`` keeps natural class frequencies and
    ``power=1`` makes every present class equally likely to be drawn.
    """
    if (
        isinstance(power, bool)
        or not isinstance(power, (int, float))
        or not math.isfinite(float(power))
        or float(power) < 0.0
    ):
        raise ValueError("balance power must be a finite non-negative number")
    values = np.asarray(targets)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("targets must be a non-empty 1D array")
    if values.dtype == bool or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("targets must be integers")
    if int(values.min()) < 0 or int(values.max()) >= NUM_CLASSES:
        raise ValueError(f"targets must be in range 0...{NUM_CLASSES - 1}")
    if float(power) == 0.0:
        return torch.ones(values.size, dtype=torch.float64)
    tensor = torch.from_numpy(values.astype(np.int64, copy=False))
    counts = torch.bincount(tensor, minlength=NUM_CLASSES).to(torch.float64)
    weights = counts[tensor].pow(-float(power))
    return weights * (float(values.size) / float(weights.sum()))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class EmnistByClass(Dataset):
    """EMNIST ByClass with targets already mapped into the 95-class space."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        train: bool = True,
        augment: bool = True,
        limit: int | None = None,
        seed: int = 0,
    ) -> None:
        raw = Path(data_dir) / "EMNIST" / "raw"
        prefix = "train" if train else "test"
        images = load_idx_images(raw / f"emnist-byclass-{prefix}-images-idx3-ubyte")
        labels = load_idx_labels(raw / f"emnist-byclass-{prefix}-labels-idx1-ubyte")
        if len(images) != len(labels):
            raise ValueError("EMNIST image and label counts do not match")

        mapped = np.empty(len(labels), dtype=np.int64)
        for position, label in enumerate(labels.tolist()):
            if not 0 <= label < len(BYCLASS_CHARS):
                raise ValueError(f"unexpected EMNIST ByClass label: {label}")
            mapped[position] = INDEX[BYCLASS_CHARS[label]]

        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            count = min(int(limit), len(images))
            rng = np.random.default_rng(seed + (0 if train else 1))
            chosen = np.sort(rng.choice(len(images), size=count, replace=False))
            images = images[chosen]
            mapped = mapped[chosen]

        self.images = images
        self.targets = mapped
        self.augment = augment
        self._base_seed = seed + (7 if train else 11)
        self._rng = np.random.default_rng(self._base_seed)
        self._rng_identity: tuple[int | None, int | None] = (None, None)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.images[index])
        if self.augment:
            image = self._augment(image)
        return input_tensor(image), int(self.targets[index])

    def _augment(self, image: Image.Image) -> Image.Image:
        # Kept as a method so tests and callers can exercise the loader's
        # deterministic RNG stream directly.
        return augment_glyph(image, self._worker_rng())

    def _worker_rng(self) -> np.random.Generator:
        """Return a per-worker generator seeded from DataLoader's worker info."""
        info = get_worker_info()
        if info is None:
            identity: tuple[int | None, int | None] = (None, None)
            if self._rng_identity != identity:
                self._rng = np.random.default_rng(self._base_seed)
                self._rng_identity = identity
            return self._rng

        seed_value = int(info.seed)
        identity = (int(info.id), seed_value)
        if self._rng_identity != identity:
            seed = (self._base_seed + seed_value + 1009 * int(info.id)) % (2**64)
            self._rng = np.random.default_rng(seed)
            self._rng_identity = identity
        return self._rng


class _TorchSynthetic(Dataset):
    """Wrap the torch-free synthetic dataset for PyTorch data loading."""

    def __init__(self, source: SyntheticAscii) -> None:
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.source[index]
        return torch.from_numpy(image), target


def _seed_worker(worker_id: int) -> None:
    """Seed global RNGs deterministically for each DataLoader worker."""
    info = get_worker_info()
    if info is None:
        return
    seed = int(info.seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    confusion_limit: int = 25,
) -> dict[str, object]:
    """Compute overall, per-class, and confusion-pair metrics.

    Returns top-1/top-5 accuracy, macro and weighted precision/recall/F1 over
    classes present in the evaluation split, per-class detail, unseen class
    characters, and the most frequent non-diagonal confusion pairs.
    """
    if isinstance(confusion_limit, bool) or not isinstance(
        confusion_limit, numbers.Integral
    ):
        raise ValueError("confusion_limit must be an integer")
    confusion_limit = int(confusion_limit)
    if confusion_limit < 0:
        raise ValueError("confusion_limit must not be negative")

    model.eval()
    total = 0
    top1 = 0
    top5 = 0
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    with torch.inference_mode():
        for images, targets in loader:
            if not isinstance(images, torch.Tensor) or not isinstance(
                targets, torch.Tensor
            ):
                raise ValueError("evaluation batches must contain image and target tensors")
            images = images.to(device)
            targets = targets.to(device)
            if targets.ndim != 1:
                raise ValueError("evaluation targets must be a 1D tensor")
            if (
                targets.dtype == torch.bool
                or targets.is_floating_point()
                or targets.is_complex()
            ):
                raise ValueError("evaluation targets must be an integer tensor")
            if targets.numel() and (
                int(targets.min().item()) < 0
                or int(targets.max().item()) >= NUM_CLASSES
            ):
                raise ValueError(
                    f"evaluation targets must be in range 0...{NUM_CLASSES - 1}"
                )
            logits = model(images)
            if not isinstance(logits, torch.Tensor):
                raise ValueError("model must return a logits tensor")
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(
                    f"model logits must have shape (batch, {NUM_CLASSES})"
                )
            if logits.shape[0] != targets.shape[0]:
                raise ValueError("model logits batch size must match targets")
            if logits.dtype == torch.bool or not logits.is_floating_point():
                raise ValueError("model logits must be floating point")
            if logits.device != targets.device:
                raise ValueError("model logits must be on the same device as targets")
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("model logits must be finite")
            k = min(5, int(logits.shape[1]))
            top = torch.topk(logits, k=k, dim=1).indices
            hits = top == targets.unsqueeze(1)
            top1 += int(hits[:, 0].sum().item())
            top5 += int(hits.any(dim=1).sum().item())
            total += int(targets.numel())

            predictions = top[:, 0].cpu().numpy().astype(np.int64)
            expected = targets.cpu().numpy().astype(np.int64)
            flat = expected * NUM_CLASSES + predictions
            confusion += np.bincount(
                flat, minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

    seen = [index for index in range(NUM_CLASSES) if confusion[index].sum() > 0]
    unseen = [CLASSES[index] for index in range(NUM_CLASSES) if index not in seen]
    if total == 0:
        return {
            "top1": 0.0,
            "top5": 0.0,
            "count": 0,
            "classes_evaluated": 0,
            "classes_unseen": unseen,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "confusions": [],
        }

    per_class: dict[str, dict[str, object]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    weighted_f1_total = 0.0
    for index in seen:
        support = int(confusion[index].sum())
        true_positive = int(confusion[index, index])
        predicted = int(confusion[:, index].sum())
        false_positive = predicted - true_positive
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )
        recall = true_positive / support if support > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        char = CLASSES[index]
        per_class[char] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        weighted_f1_total += f1 * support

    pairs: list[tuple[int, int, int]] = []
    for expected_index in seen:
        row = confusion[expected_index]
        for predicted_index in np.nonzero(row)[0]:
            if int(predicted_index) == expected_index:
                continue
            pairs.append(
                (int(row[predicted_index]), expected_index, int(predicted_index))
            )
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    confusions = [
        {
            "expected": CLASSES[expected_index],
            "predicted": CLASSES[predicted_index],
            "count": count,
        }
        for count, expected_index, predicted_index in pairs[:confusion_limit]
    ]

    return {
        "top1": round(top1 / total, 6),
        "top5": round(top5 / total, 6),
        "count": total,
        "classes_evaluated": len(seen),
        "classes_unseen": unseen,
        "macro_precision": round(sum(precisions) / len(seen), 6),
        "macro_recall": round(sum(recalls) / len(seen), 6),
        "macro_f1": round(sum(f1_scores) / len(seen), 6),
        "weighted_f1": round(weighted_f1_total / total, 6),
        "per_class": per_class,
        "confusions": confusions,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    metadata: dict[str, object],
) -> None:
    _validate_metadata(metadata)
    payload = {
        "model_state_dict": model.state_dict(),
        "charset": list(CLASSES),
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _validate_metadata(value: object, field: str = "metadata") -> None:
    """Reject metadata that would require unsafe pickle loading later.

    Checkpoints written by the trainer must be loadable with
    ``torch.load(..., weights_only=True)``, which accepts only tensors and
    primitive Python containers/values.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} must contain only finite floats")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_metadata(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} keys must be strings for safe checkpoints")
            _validate_metadata(item, f"{field}.{key}")
        return
    raise ValueError(
        f"{field} must contain only primitive values for safe checkpoint loading"
    )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{seconds:02d}s"


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data).expanduser()
    synthetic_size = int(getattr(args, "synthetic", DEFAULT_SYNTHETIC_SAMPLES))
    synthetic_only = bool(getattr(args, "synthetic_only", False))
    fonts = list(getattr(args, "font", []) or [])
    balance_power = float(getattr(args, "balance_power", DEFAULT_BALANCE_POWER))
    selection_metric = str(
        getattr(args, "selection_metric", DEFAULT_SELECTION_METRIC)
    )
    if selection_metric not in ("top1", "macro_f1"):
        raise ValueError(f"unsupported selection metric: {selection_metric}")

    if not synthetic_only:
        ensure_byclass(data_dir, args.mirror)
        if args.download_only:
            print("EMNIST ByClass files are ready.", flush=True)
            return data_dir
    elif args.download_only:
        raise ValueError("--download-only cannot be combined with --synthetic-only")

    device = torch.device(args.device) if args.device else default_device()
    print(f"Device: {device}", flush=True)

    synthetic_train = (
        SyntheticAscii(
            synthetic_size,
            train=True,
            augment=not args.no_augment,
            seed=args.seed,
            fonts=fonts,
        )
        if synthetic_size > 0
        else None
    )
    synthetic_test_count = 0
    if synthetic_only:
        assert synthetic_train is not None
        test_size = max(1, min(5000, synthetic_size // 5))
        synthetic_test = SyntheticAscii(
            test_size,
            train=False,
            augment=False,
            seed=args.seed + 1009,
            fonts=fonts,
        )
        synthetic_test_count = len(synthetic_test)
        train_data: Dataset = _TorchSynthetic(synthetic_train)
        test_data: Dataset = _TorchSynthetic(synthetic_test)
        dataset_name = "Synthetic printable ASCII (94 non-space classes)"
        emnist_train_count = 0
        synthetic_train_count = len(synthetic_train)
    else:
        emnist_train = EmnistByClass(
            data_dir,
            train=True,
            augment=not args.no_augment,
            limit=args.limit_train,
            seed=args.seed,
        )
        emnist_test = EmnistByClass(
            data_dir,
            train=False,
            augment=False,
            limit=args.limit_test,
            seed=args.seed,
        )
        emnist_train_count = len(emnist_train)
        if synthetic_train is not None:
            train_data = ConcatDataset(
                [emnist_train, _TorchSynthetic(synthetic_train)]
            )
            synthetic_train_count = len(synthetic_train)
            synthetic_test = SyntheticAscii(
                max(1, min(5000, synthetic_size // 5)),
                train=False,
                augment=False,
                seed=args.seed + 1009,
                fonts=fonts,
            )
            synthetic_test_count = len(synthetic_test)
            dataset_name = "EMNIST ByClass + synthetic printable ASCII"
        else:
            train_data = emnist_train
            synthetic_test = None
            synthetic_train_count = 0
            dataset_name = "EMNIST ByClass (62 classes mapped into 95 ASCII slots)"
        test_data = emnist_test

    train_sampler: WeightedRandomSampler | None = None
    balance_description = "off (natural shuffle)"
    if not synthetic_only and balance_power > 0:
        assert emnist_train is not None
        emnist_count = len(emnist_train)
        weights = torch.ones(len(train_data), dtype=torch.float64)
        weights[:emnist_count] = balance_weights(
            emnist_train.targets, balance_power
        )
        generator = torch.Generator()
        generator.manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(
            weights,
            num_samples=len(train_data),
            replacement=True,
            generator=generator,
        )
        balance_description = f"EMNIST weighted (power {balance_power:g})"

    print(
        f"Train samples: {len(train_data):,} "
        f"(EMNIST {emnist_train_count:,}, synthetic {synthetic_train_count:,}) | "
        f"Test samples: {len(test_data):,} | "
        f"Augmentation: {'off' if args.no_augment else 'on'}",
        flush=True,
    )
    print(
        f"Class balance: {balance_description} | "
        f"Selection metric: {selection_metric}",
        flush=True,
    )
    if synthetic_test_count and not synthetic_only:
        print(f"Synthetic holdout: {synthetic_test_count:,}", flush=True)

    worker_init = _seed_worker if args.workers > 0 else None
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        drop_last=False,
        worker_init_fn=worker_init,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        worker_init_fn=worker_init,
    )
    synthetic_test_loader = (
        DataLoader(
            _TorchSynthetic(synthetic_test),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            worker_init_fn=worker_init,
        )
        if synthetic_test is not None and not synthetic_only
        else None
    )

    model = InkNet(NUM_CLASSES).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    output = Path(args.output).expanduser()
    report_path = (
        Path(args.report).expanduser()
        if args.report
        else output.with_suffix(".report.json")
    )
    history: list[dict[str, object]] = []
    best_score = -1.0
    best_epoch = 0
    best_test: dict[str, object] | None = None
    best_synthetic_test: dict[str, object] | None = None
    metrics: dict[str, object] = {}
    synthetic_metrics: dict[str, object] | None = None
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        running_loss = 0.0
        seen = 0
        batches = 0

        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch = int(targets.numel())
            running_loss += float(loss.item()) * batch
            seen += batch
            batches += 1

            if args.log_every > 0 and step % args.log_every == 0:
                elapsed = time.perf_counter() - epoch_started
                rate = seen / elapsed if elapsed > 0 else 0.0
                print(
                    f"Epoch {epoch}/{args.epochs} batch {step}/{len(train_loader)} "
                    f"loss {running_loss / max(1, seen):.4f} "
                    f"{rate:.0f} samples/s elapsed {_format_duration(elapsed)}",
                    flush=True,
                )

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        metrics = evaluate(model, test_loader, device)
        if synthetic_test_loader is not None:
            synthetic_metrics = evaluate(model, synthetic_test_loader, device)
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "test_top1": metrics["top1"],
            "test_top5": metrics["top5"],
            "test_macro_f1": metrics.get("macro_f1"),
            "test_macro_recall": metrics.get("macro_recall"),
        }
        if synthetic_metrics is not None:
            entry["synthetic_top1"] = synthetic_metrics["top1"]
            entry["synthetic_top5"] = synthetic_metrics["top5"]
            entry["synthetic_macro_f1"] = synthetic_metrics.get("macro_f1")
        history.append(entry)
        line = (
            f"Epoch {epoch} done in {_format_duration(time.perf_counter() - epoch_started)} | "
            f"loss {train_loss:.4f} | top-1 {metrics['top1']:.2%} | top-5 {metrics['top5']:.2%}"
        )
        if "macro_f1" in metrics:
            line += f" | macro F1 {float(metrics['macro_f1']):.2%}"
        if synthetic_metrics is not None:
            line += (
                f" | synthetic top-1 {synthetic_metrics['top1']:.2%}"
                f" top-5 {synthetic_metrics['top5']:.2%}"
            )
        print(line, flush=True)

        score = float(metrics.get(selection_metric, 0.0))
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_test = metrics
            best_synthetic_test = synthetic_metrics
            metadata: dict[str, object] = {
                "dataset": dataset_name,
                "architecture": (
                    "InkNet-v4 (4x4 pooled head, residual convs, 3-stage CBAM "
                    f"attention, {parameter_count} parameters)"
                ),
                "input_size": INPUT_SIZE,
                "normalization": {"mean": NORM_MEAN, "std": NORM_STD},
                "epochs_completed": epoch,
                "selection_metric": selection_metric,
                "best_metric_value": round(score, 6),
                "balance_power": balance_power,
                "best_test_top1": metrics["top1"],
                "best_test_top5": metrics["top5"],
                "train_samples": len(train_data),
                "test_samples": len(test_data),
                "emnist_train_samples": emnist_train_count,
                "synthetic_train_samples": synthetic_train_count,
                "synthetic_test_samples": synthetic_test_count,
                "synthetic_only": synthetic_only,
                "supervised_classes": (
                    list(SYNTHETIC_CLASSES)
                    if synthetic_train_count
                    else list(BYCLASS_CHARS)
                ),
                "fonts": list(available_fonts(fonts)) or ["Pillow default"],
                "augmentation": not args.no_augment,
                "label_smoothing": args.label_smoothing,
                "seed": args.seed,
                "created": datetime.now(timezone.utc).isoformat(),
            }
            if "macro_f1" in metrics:
                metadata["best_test_macro_f1"] = metrics["macro_f1"]
            if "macro_recall" in metrics:
                metadata["best_test_macro_recall"] = metrics["macro_recall"]
            if synthetic_metrics is not None:
                metadata["best_synthetic_test_top1"] = synthetic_metrics["top1"]
                metadata["best_synthetic_test_top5"] = synthetic_metrics["top5"]
            save_checkpoint(output, model, metadata)
            print(
                f"Saved checkpoint to {output} "
                f"(best {selection_metric} {score:.2%})",
                flush=True,
            )

    report = {
        "output": str(output),
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "best_score": round(best_score, 6),
        "best_test_top1": (
            best_test["top1"] if best_test is not None else 0.0
        ),
        "best_test_top5": (
            best_test["top5"] if best_test is not None else 0.0
        ),
        "best_test": best_test,
        "final_test": metrics,
        "final_synthetic_test": synthetic_metrics,
        "best_synthetic_test": best_synthetic_test,
        "history": history,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "args": vars(args),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, report_path)
    print(f"Wrote report to {report_path}", flush=True)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ink2text.inknet.train",
        description=(
            "Train an InkNet checkpoint on EMNIST ByClass and synthetic "
            "printable ASCII glyphs (94 non-space classes in a 95-way output)."
        ),
    )
    parser.add_argument(
        "--data",
        default=str(Path(__file__).resolve().parents[2] / "data"),
        help="data directory containing EMNIST/raw",
    )
    parser.add_argument("--output", default="inknet_byclass.pth", help="checkpoint path")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=DEFAULT_LABEL_SMOOTHING,
        help=(
            "cross-entropy label smoothing "
            f"(default {DEFAULT_LABEL_SMOOTHING}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--balance-power",
        type=float,
        default=DEFAULT_BALANCE_POWER,
        help=(
            "EMNIST class-balance sampling power: 0 keeps natural class "
            "frequencies, 1 samples every class equally "
            f"(default {DEFAULT_BALANCE_POWER})"
        ),
    )
    parser.add_argument(
        "--select-metric",
        dest="selection_metric",
        choices=("top1", "macro_f1"),
        default=DEFAULT_SELECTION_METRIC,
        help=(
            "primary test metric used to select the best checkpoint "
            f"(default {DEFAULT_SELECTION_METRIC})"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", help="torch device, for example mps or cpu")
    parser.add_argument("--limit-train", type=int, help="train on a random EMNIST subset")
    parser.add_argument("--limit-test", type=int, help="evaluate on a random EMNIST subset")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--mirror", default=EMNIST_MIRROR)
    parser.add_argument("--report", help="metrics JSON path")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--synthetic",
        type=int,
        default=DEFAULT_SYNTHETIC_SAMPLES,
        help=(
            "number of synthetic printable-ASCII training glyphs "
            f"(default {DEFAULT_SYNTHETIC_SAMPLES}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="skip EMNIST and train/evaluate on synthetic glyphs only",
    )
    parser.add_argument(
        "--font",
        action="append",
        default=[],
        metavar="PATH",
        help="extra local font file for synthetic glyphs (repeatable)",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be greater than zero")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must not be negative")
    if not 0.0 <= args.label_smoothing < 1.0:
        parser.error("--label-smoothing must be between 0 and 1")
    if not math.isfinite(args.balance_power) or args.balance_power < 0:
        parser.error("--balance-power must be a finite non-negative number")
    if args.selection_metric not in ("top1", "macro_f1"):
        parser.error("--select-metric must be top1 or macro_f1")
    if args.workers < 0:
        parser.error("--workers must not be negative")
    if args.limit_train is not None and args.limit_train < 1:
        parser.error("--limit-train must be positive")
    if args.limit_test is not None and args.limit_test < 1:
        parser.error("--limit-test must be positive")
    if args.log_every < 0:
        parser.error("--log-every must not be negative")
    if args.synthetic < 0:
        parser.error("--synthetic must not be negative")
    if args.synthetic_only and args.synthetic == 0:
        parser.error("--synthetic-only requires --synthetic greater than zero")
    if args.synthetic_only and args.download_only:
        parser.error("--download-only cannot be combined with --synthetic-only")
    if args.synthetic_only and (
        args.limit_train is not None or args.limit_test is not None
    ):
        parser.error("--limit-train/--limit-test cannot be used with --synthetic-only")
    for font in args.font:
        if not Path(font).expanduser().is_file():
            parser.error(f"--font file not found: {font}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    try:
        train(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
