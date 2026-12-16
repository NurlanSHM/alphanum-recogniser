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
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from ..recognition.charset import CLASSES, INDEX, NUM_CLASSES
from .model import INPUT_SIZE, NORM_MEAN, NORM_STD, InkNet, default_device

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
                expected = 16 + count * rows * cols
            else:
                expected = 8 + count
        return path.stat().st_size >= expected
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
        raw = handle.read()
    expected = count * rows * cols
    if len(raw) != expected:
        raise ValueError(f"IDX image file is truncated: {path}")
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
        raw = handle.read()
    if len(raw) != count:
        raise ValueError(f"IDX label file is truncated: {path}")
    return np.frombuffer(raw, dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Preprocessing shared with the renderer's crop style
# ---------------------------------------------------------------------------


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

    glyph = image.convert("L").crop(image.convert("L").getbbox())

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


def input_tensor(image: Image.Image) -> torch.Tensor:
    glyph = fit_glyph(image)
    array = np.asarray(glyph, dtype=np.float32) / 255.0
    array = (array - NORM_MEAN) / NORM_STD
    return torch.from_numpy(array).unsqueeze(0)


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
        self._rng = np.random.default_rng(seed + (7 if train else 11))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.images[index])
        if self.augment:
            image = self._augment(image)
        return input_tensor(image), int(self.targets[index])

    def _augment(self, image: Image.Image) -> Image.Image:
        rng = self._rng

        # Vary stroke weight: a thick marker and a fine pen should both look
        # like the real canvas. Never return a blank crop.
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


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    total = 0
    top1 = 0
    top5 = 0
    class_correct = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_total = np.zeros(NUM_CLASSES, dtype=np.int64)

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            k = min(5, logits.shape[1])
            top = torch.topk(logits, k=k, dim=1).indices
            hits = top == targets.unsqueeze(1)
            top1 += int(hits[:, 0].sum().item())
            top5 += int(hits.any(dim=1).sum().item())
            total += int(targets.numel())

            predictions = top[:, 0].cpu().numpy()
            expected = targets.cpu().numpy()
            for predicted, target in zip(predictions.tolist(), expected.tolist()):
                class_total[target] += 1
                if predicted == target:
                    class_correct[target] += 1

    if total == 0:
        return {
            "top1": 0.0,
            "top5": 0.0,
            "count": 0,
            "per_class": {},
        }

    per_class = {
        CLASSES[index]: round(
            float(class_correct[index]) / float(class_total[index]), 6
        )
        for index in range(NUM_CLASSES)
        if class_total[index] > 0
    }
    return {
        "top1": round(top1 / total, 6),
        "top5": round(top5 / total, 6),
        "count": total,
        "per_class": per_class,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    metadata: dict[str, object],
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "charset": list(CLASSES),
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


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
    ensure_byclass(data_dir, args.mirror)
    if args.download_only:
        print("EMNIST ByClass files are ready.", flush=True)
        return data_dir

    device = torch.device(args.device) if args.device else default_device()
    print(f"Device: {device}", flush=True)

    train_data = EmnistByClass(
        data_dir,
        train=True,
        augment=not args.no_augment,
        limit=args.limit_train,
        seed=args.seed,
    )
    test_data = EmnistByClass(
        data_dir,
        train=False,
        augment=False,
        limit=args.limit_test,
        seed=args.seed,
    )
    print(
        f"Train samples: {len(train_data):,} | Test samples: {len(test_data):,} | "
        f"Augmentation: {'off' if args.no_augment else 'on'}",
        flush=True,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model = InkNet(NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    criterion = nn.CrossEntropyLoss()

    output = Path(args.output).expanduser()
    report_path = (
        Path(args.report).expanduser()
        if args.report
        else output.with_suffix(".report.json")
    )
    history: list[dict[str, object]] = []
    best_top1 = -1.0
    best_epoch = 0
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
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "test_top1": metrics["top1"],
                "test_top5": metrics["top5"],
            }
        )
        print(
            f"Epoch {epoch} done in {_format_duration(time.perf_counter() - epoch_started)} | "
            f"loss {train_loss:.4f} | top-1 {metrics['top1']:.2%} | top-5 {metrics['top5']:.2%}",
            flush=True,
        )

        if float(metrics["top1"]) > best_top1:
            best_top1 = float(metrics["top1"])
            best_epoch = epoch
            metadata = {
                "dataset": "EMNIST ByClass (62 classes mapped into 95 ASCII slots)",
                "input_size": INPUT_SIZE,
                "normalization": {"mean": NORM_MEAN, "std": NORM_STD},
                "epochs_completed": epoch,
                "best_test_top1": metrics["top1"],
                "best_test_top5": metrics["top5"],
                "train_samples": len(train_data),
                "test_samples": len(test_data),
                "augmentation": not args.no_augment,
                "seed": args.seed,
                "created": datetime.now(timezone.utc).isoformat(),
            }
            save_checkpoint(output, model, metadata)
            print(f"Saved checkpoint to {output} (best top-1 {best_top1:.2%})", flush=True)

    report = {
        "output": str(output),
        "best_epoch": best_epoch,
        "best_test_top1": best_top1,
        "best_test_top5": max(
            (entry["test_top5"] for entry in history), default=0.0
        ),
        "final_test": metrics,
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
        description="Train an InkNet checkpoint on EMNIST ByClass (62 -> 95 classes).",
    )
    parser.add_argument(
        "--data",
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="data directory containing EMNIST/raw",
    )
    parser.add_argument("--output", default="inknet_byclass.pth", help="checkpoint path")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", help="torch device, for example mps or cpu")
    parser.add_argument("--limit-train", type=int, help="train on a random subset")
    parser.add_argument("--limit-test", type=int, help="evaluate on a random subset")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--mirror", default=EMNIST_MIRROR)
    parser.add_argument("--report", help="metrics JSON path")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--download-only", action="store_true")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be greater than zero")
    if args.weight_decay < 0:
        parser.error("--weight-decay must not be negative")
    if args.workers < 0:
        parser.error("--workers must not be negative")
    if args.limit_train is not None and args.limit_train < 1:
        parser.error("--limit-train must be positive")
    if args.limit_test is not None and args.limit_test < 1:
        parser.error("--limit-test must be positive")
    if args.log_every < 0:
        parser.error("--log-every must not be negative")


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
