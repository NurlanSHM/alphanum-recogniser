import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ink2text.inknet import train as trainer
from ink2text.inknet.model import InkNet, TorchClassifier
from ink2text.recognition.charset import CLASSES, INDEX, NUM_CLASSES


def _write_images(path: Path, images: np.ndarray) -> None:
    count, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, count, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def _write_labels(path: Path, labels: list[int]) -> None:
    header = struct.pack(">II", 0x00000801, len(labels))
    path.write_bytes(header + bytes(labels))


def _mass_centre(image: Image.Image) -> tuple[float, float]:
    values = np.asarray(image, dtype=np.float64)
    total = values.sum()
    grid_y, grid_x = np.indices(values.shape)
    return float((grid_x * values).sum() / total), float((grid_y * values).sum() / total)


class EmnistLayoutTests(unittest.TestCase):
    def test_idx_images_transpose_to_upright(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "images.idx"
            stored = np.zeros((2, 3, 4), dtype=np.uint8)
            stored[0] = np.arange(12, dtype=np.uint8).reshape(3, 4)
            stored[1] = 1
            _write_images(path, stored)

            loaded = trainer.load_idx_images(path)

            self.assertEqual(loaded.shape, (2, 4, 3))
            np.testing.assert_array_equal(loaded[0], stored[0].T)
            np.testing.assert_array_equal(loaded[1], stored[1].T)

    def test_idx_labels_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.idx"
            _write_labels(path, [0, 10, 61])
            self.assertEqual(trainer.load_idx_labels(path).tolist(), [0, 10, 61])

    def test_idx_rejects_bad_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "bad.idx"
            bad.write_bytes(b"not an idx file")
            with self.assertRaises(ValueError):
                trainer.load_idx_images(bad)
            with self.assertRaises(ValueError):
                trainer.load_idx_labels(bad)
            self.assertFalse(trainer._valid_idx(bad, images=True))
            self.assertFalse(trainer._valid_idx(root / "missing.idx", images=False))

    def test_byclass_characters_map_into_95_class_space(self) -> None:
        self.assertEqual(len(trainer.BYCLASS_CHARS), 62)
        self.assertEqual(trainer.BYCLASS_CHARS[0], "0")
        self.assertEqual(trainer.BYCLASS_CHARS[10], "A")
        self.assertEqual(trainer.BYCLASS_CHARS[36], "a")
        for char in trainer.BYCLASS_CHARS:
            self.assertIn(char, INDEX)
            self.assertTrue(0 <= INDEX[char] < NUM_CLASSES)
        self.assertEqual(INDEX["0"], 16)
        self.assertEqual(INDEX["A"], 33)
        self.assertEqual(INDEX["a"], 65)
        self.assertNotIn(" ", trainer.BYCLASS_CHARS)


class FitGlyphTests(unittest.TestCase):
    def test_centres_ink_with_padding(self) -> None:
        image = Image.new("L", (28, 28), 0)
        draw = ImageDraw.Draw(image)
        draw.rectangle((2, 3, 8, 12), fill=255)

        glyph = trainer.fit_glyph(image)

        self.assertEqual(glyph.size, (64, 64))
        values = np.asarray(glyph)
        ys, xs = np.nonzero(values)
        self.assertGreaterEqual(int(xs.min()), 2)
        self.assertLessEqual(int(xs.max()), 62)
        self.assertGreaterEqual(int(ys.min()), 2)
        self.assertLessEqual(int(ys.max()), 62)
        width = int(xs.max()) - int(xs.min()) + 1
        height = int(ys.max()) - int(ys.min()) + 1
        self.assertTrue(max(width, height) in (59, 60, 61), (width, height))

        centre_x, centre_y = _mass_centre(glyph)
        self.assertAlmostEqual(centre_x, 32.0, delta=1.5)
        self.assertAlmostEqual(centre_y, 32.0, delta=1.5)

    def test_blank_stays_blank(self) -> None:
        glyph = trainer.fit_glyph(Image.new("L", (28, 28), 0))
        self.assertEqual(np.asarray(glyph).sum(), 0)

    def test_input_tensor_shape_and_normalisation(self) -> None:
        image = Image.new("L", (28, 28), 0)
        ImageDraw.Draw(image).rectangle((8, 4, 20, 24), fill=255)
        tensor = trainer.input_tensor(image)
        self.assertEqual(tuple(tensor.shape), (1, 64, 64))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreater(float(tensor.max()), (1.0 - 0.1307) / 0.3081 - 1e-3)


class DatasetTests(unittest.TestCase):
    def _make_root(self, directory: str) -> Path:
        root = Path(directory)
        raw = root / "EMNIST" / "raw"
        raw.mkdir(parents=True)
        rng = np.random.default_rng(3)
        for prefix, count in (("train", 16), ("test", 6)):
            images = (rng.random((count, 28, 28)) > 0.82).astype(np.uint8) * 255
            labels = [index % len(trainer.BYCLASS_CHARS) for index in range(count)]
            _write_images(raw / f"emnist-byclass-{prefix}-images-idx3-ubyte", images)
            _write_labels(raw / f"emnist-byclass-{prefix}-labels-idx1-ubyte", labels)
        return root

    def test_dataset_maps_targets_and_limits_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self._make_root(directory)
            full = trainer.EmnistByClass(root, train=True, augment=False)
            self.assertEqual(len(full), 16)
            expected = [INDEX[trainer.BYCLASS_CHARS[index % 62]] for index in range(16)]
            self.assertEqual(full.targets.tolist(), expected)

            first = trainer.EmnistByClass(root, train=True, augment=False, limit=5, seed=4)
            second = trainer.EmnistByClass(root, train=True, augment=False, limit=5, seed=4)
            self.assertEqual(len(first), 5)
            self.assertEqual(first.targets.tolist(), second.targets.tolist())

            image, target = first[0]
            self.assertEqual(tuple(image.shape), (1, 64, 64))
            self.assertIn(target, expected)

            with self.assertRaises(ValueError):
                trainer.EmnistByClass(root, train=True, limit=0)

    def test_augmentation_keeps_shape_and_ink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self._make_root(directory)
            dataset = trainer.EmnistByClass(root, train=True, augment=True, seed=1)
            dataset.images[:] = 0
            dataset.images[:, 8:20, 8:20] = 255
            for index in range(len(dataset)):
                image, _ = dataset[index]
                self.assertEqual(tuple(image.shape), (1, 64, 64))
                self.assertGreater(float(image.max()), 0.0)


class CheckpointTests(unittest.TestCase):
    def test_saved_checkpoint_loads_in_classifier(self) -> None:
        torch.manual_seed(0)
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inknet_test.pth"
            trainer.save_checkpoint(
                path,
                model,
                {
                    "dataset": "unit-test",
                    "epochs_completed": 1,
                    "best_test_top1": 0.5,
                },
            )

            classifier = TorchClassifier(path, device="cpu")
            self.assertTrue(classifier.available)
            self.assertEqual(classifier.charset, CLASSES)
            self.assertEqual(len(classifier.charset), 95)
            with torch.inference_mode():
                output = classifier.model(torch.zeros(2, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (2, NUM_CLASSES))

    def test_cli_rejects_invalid_arguments(self) -> None:
        parser = trainer.build_parser()
        for argv in (
            ["--epochs", "0"],
            ["--batch-size", "0"],
            ["--lr", "0"],
            ["--weight-decay", "-1"],
            ["--workers", "-1"],
            ["--limit-train", "0"],
            ["--log-every", "-1"],
        ):
            args = parser.parse_args(argv)
            with self.assertRaises(SystemExit):
                trainer.validate_args(parser, args)


if __name__ == "__main__":
    unittest.main()
