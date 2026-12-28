import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from ink2text.inknet import model as inknet_model
from ink2text.inknet import synthetic as synth
from ink2text.inknet import train as trainer
from ink2text.inknet.model import (
    BasicAttention,
    InkNet,
    ResidualConv,
    TorchClassifier,
    export_coreml,
    export_main,
    export_onnx,
)
from ink2text.inknet.preprocess import NORM_MEAN, NORM_STD, _affine_glyph
from ink2text.recognition.charset import CLASSES, INDEX, NUM_CLASSES


class _OpaqueMetadata:
    """Object that requires unsafe pickle loading and must not round-trip."""


def _make_dataset_root(directory: str) -> Path:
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

    def test_idx_validation_matches_loader_sizes_and_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_path = root / "images.idx"
            labels_path = root / "labels.idx"
            _write_images(images_path, np.ones((2, 3, 4), dtype=np.uint8))
            _write_labels(labels_path, [0, 1])
            self.assertTrue(trainer._valid_idx(images_path, images=True))
            self.assertTrue(trainer._valid_idx(labels_path, images=False))

            images_path.write_bytes(images_path.read_bytes() + b"\x00")
            labels_path.write_bytes(labels_path.read_bytes() + b"\x00")
            self.assertFalse(trainer._valid_idx(images_path, images=True))
            self.assertFalse(trainer._valid_idx(labels_path, images=False))
            with self.assertRaisesRegex(ValueError, "wrong size"):
                trainer.load_idx_images(images_path)
            with self.assertRaisesRegex(ValueError, "wrong size"):
                trainer.load_idx_labels(labels_path)

            zero_count = root / "empty.idx"
            zero_count.write_bytes(struct.pack(">IIII", 0x00000803, 0, 28, 28))
            self.assertFalse(trainer._valid_idx(zero_count, images=True))
            with self.assertRaisesRegex(ValueError, "no samples"):
                trainer.load_idx_images(zero_count)

            zero_labels = root / "empty-labels.idx"
            zero_labels.write_bytes(struct.pack(">II", 0x00000801, 0))
            self.assertFalse(trainer._valid_idx(zero_labels, images=False))
            with self.assertRaisesRegex(ValueError, "no samples"):
                trainer.load_idx_labels(zero_labels)

            for count, rows, cols in ((2, 0, 4), (2, 3, 0)):
                empty_axis = root / f"images-{rows}-{cols}.idx"
                empty_axis.write_bytes(
                    struct.pack(">IIII", 0x00000803, count, rows, cols)
                )
                with self.subTest(rows=rows, cols=cols):
                    self.assertFalse(trainer._valid_idx(empty_axis, images=True))
                    with self.assertRaisesRegex(ValueError, "dimensions"):
                        trainer.load_idx_images(empty_axis)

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
        custom = trainer.fit_glyph(
            Image.new("L", (10, 30), 0), size=32, padding=4
        )
        self.assertEqual(custom.size, (32, 32))
        self.assertEqual(np.asarray(custom).sum(), 0)

    def test_tiny_and_non_square_crops_are_framed_and_centred(self) -> None:
        tiny = trainer.fit_glyph(Image.new("L", (1, 1), 255))
        self.assertEqual(tiny.size, (64, 64))
        ys, xs = np.nonzero(np.asarray(tiny))
        self.assertGreaterEqual(int(xs.min()), 2)
        self.assertLessEqual(int(xs.max()), 61)
        self.assertGreaterEqual(int(ys.min()), 2)
        self.assertLessEqual(int(ys.max()), 61)
        centre_x, centre_y = _mass_centre(tiny)
        self.assertAlmostEqual(centre_x, 31.5, delta=1.0)
        self.assertAlmostEqual(centre_y, 31.5, delta=1.0)

        non_square = Image.new("L", (8, 24), 0)
        ImageDraw.Draw(non_square).rectangle((0, 0, 7, 23), fill=255)
        framed = trainer.fit_glyph(non_square)
        ys, xs = np.nonzero(np.asarray(framed))
        width = int(xs.max()) - int(xs.min()) + 1
        height = int(ys.max()) - int(ys.min()) + 1
        self.assertEqual(height, 60)
        self.assertLess(width, height)
        self.assertGreaterEqual(int(xs.min()), 2)
        self.assertLessEqual(int(xs.max()), 61)
        self.assertGreaterEqual(int(ys.min()), 2)
        self.assertLessEqual(int(ys.max()), 61)

    def test_affine_glyph_supports_anisotropic_aspect_scaling(self) -> None:
        source = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(source).rectangle((24, 8, 40, 55), fill=255)
        original = source.getbbox()
        assert original is not None
        original_ratio = (original[3] - original[1]) / (original[2] - original[0])

        wide = _affine_glyph(
            source,
            angle=0.0,
            translate_x=0.0,
            translate_y=0.0,
            scale_x=1.5,
            scale_y=0.75,
            shear_x=0.0,
        )

        box = wide.getbbox()
        assert box is not None
        ratio = (box[3] - box[1]) / (box[2] - box[0])
        self.assertLess(ratio, original_ratio * 0.8)

    def test_fit_glyph_validates_integer_size_and_padding(self) -> None:
        image = Image.new("L", (8, 8), 0)
        invalid = [
            {"size": 64.0},
            {"size": 64.5},
            {"size": True},
            {"size": "64"},
            {"size": 0},
            {"size": 4, "padding": 2},
            {"padding": -1},
            {"padding": 1.5},
            {"padding": True},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    trainer.fit_glyph(image, **kwargs)

    def test_input_tensor_shape_and_normalisation(self) -> None:
        image = Image.new("L", (28, 28), 0)
        ImageDraw.Draw(image).rectangle((8, 4, 20, 24), fill=255)
        tensor = trainer.input_tensor(image)
        self.assertEqual(tuple(tensor.shape), (1, 64, 64))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreater(float(tensor.max()), (1.0 - 0.1307) / 0.3081 - 1e-3)


class DatasetTests(unittest.TestCase):
    def _make_root(self, directory: str) -> Path:
        return _make_dataset_root(directory)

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

    def test_synthetic_torch_wrapper_converts_arrays_for_loading(self) -> None:
        source = synth.SyntheticAscii(
            2, train=False, augment=False, classes=("!", "~")
        )
        wrapped = trainer._TorchSynthetic(source)

        image, target = wrapped[0]

        self.assertIsInstance(image, torch.Tensor)
        self.assertEqual(tuple(image.shape), (1, 64, 64))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(target, source[0][1])

    def test_worker_seeding_uses_worker_info(self) -> None:
        info = SimpleNamespace(id=1, seed=12345)
        with (
            patch.object(trainer, "get_worker_info", return_value=info),
            patch.object(trainer.random, "seed") as random_seed,
            patch.object(trainer.np.random, "seed") as numpy_seed,
            patch.object(trainer.torch, "manual_seed") as torch_seed,
        ):
            trainer._seed_worker(1)

        random_seed.assert_called_once_with(12345)
        numpy_seed.assert_called_once_with(12345)
        torch_seed.assert_called_once_with(12345)

        with (
            patch.object(trainer, "get_worker_info", return_value=None),
            patch.object(trainer.torch, "manual_seed") as torch_seed,
        ):
            trainer._seed_worker(0)
        torch_seed.assert_not_called()

    def test_emnist_worker_rng_is_worker_specific_and_repeatable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _make_dataset_root(directory)

            def draws(worker_id: int, seed: int) -> list[float]:
                info = SimpleNamespace(id=worker_id, seed=seed)
                with patch.object(trainer, "get_worker_info", return_value=info):
                    dataset = trainer.EmnistByClass(
                        root, train=True, augment=True, seed=5
                    )
                    rng = dataset._worker_rng()
                    return [float(rng.random()) for _ in range(4)]

            first = draws(0, 1000)
            second = draws(1, 1001)
            repeat = draws(0, 1000)

        self.assertNotEqual(first, second)
        self.assertEqual(first, repeat)


class BalanceWeightsTests(unittest.TestCase):
    def test_natural_power_keeps_unit_weights(self) -> None:
        targets = np.array([0, 0, 0, 0, 7, 7], dtype=np.int64)
        weights = trainer.balance_weights(targets, 0.0)
        self.assertEqual(weights.dtype, torch.float64)
        self.assertEqual(weights.tolist(), [1.0] * len(targets))

    def test_uniform_power_equalises_total_class_weight(self) -> None:
        targets = np.array([0] * 4 + [1] * 1 + [2] * 2, dtype=np.int64)
        weights = trainer.balance_weights(targets, 1.0)
        totals = [float(weights[targets == index].sum()) for index in range(3)]
        for total in totals:
            self.assertAlmostEqual(total, 7.0 / 3.0, places=6)
        self.assertAlmostEqual(float(weights.sum()), 7.0, places=6)

    def test_fractional_power_softens_imbalance(self) -> None:
        targets = np.array([0] * 4 + [1] * 1, dtype=np.int64)
        natural_ratio = 4.0 / 1.0
        softened = trainer.balance_weights(targets, 0.5)
        class_totals = [
            float(softened[targets == index].sum()) for index in range(2)
        ]
        ratio = class_totals[0] / class_totals[1]
        self.assertGreater(ratio, 1.0)
        self.assertLess(ratio, natural_ratio)

    def test_balance_weights_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([0, 1]), -0.1)
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([0, 1]), float("nan"))
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([0, 1]), True)
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([], dtype=np.int64), 0.5)
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([[0, 1]], dtype=np.int64), 0.5)
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([0.0, 1.0]), 0.5)
        with self.assertRaises(ValueError):
            trainer.balance_weights(np.array([0, NUM_CLASSES]), 0.5)


class ModelArchitectureTests(unittest.TestCase):
    def test_classifier_head_is_compact_and_has_expected_parameter_count(self) -> None:
        model = InkNet(NUM_CLASSES)

        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(parameters, 841_972)
        attention = [
            module for module in model.modules() if isinstance(module, BasicAttention)
        ]
        self.assertEqual(len(attention), 3)
        residual = [
            module for module in model.modules() if isinstance(module, ResidualConv)
        ]
        self.assertEqual(len(residual), 3)
        self.assertIsInstance(model.features[3], ResidualConv)
        self.assertIsInstance(model.features[4], BasicAttention)
        self.assertIsInstance(model.features[-1], torch.nn.AdaptiveAvgPool2d)
        self.assertEqual(tuple(model.classifier[2].weight.shape), (256, 2048))
        with torch.inference_mode():
            output = model(torch.zeros(2, 1, 64, 64))
        self.assertEqual(tuple(output.shape), (2, NUM_CLASSES))

    def test_residual_conv_preserves_identity_path(self) -> None:
        residual = ResidualConv(8).eval()
        with torch.no_grad():
            residual.conv.weight.zero_()
            residual.conv.bias.zero_()
            residual.norm.weight.fill_(1.0)
            residual.norm.bias.zero_()
            residual.norm.running_mean.zero_()
            residual.norm.running_var.fill_(1.0)
        features = torch.rand(2, 8, 4, 4)
        with torch.inference_mode():
            output = residual(features)
        self.assertEqual(tuple(output.shape), tuple(features.shape))
        torch.testing.assert_close(output, features)

    def test_attention_modules_gate_channels_and_spatial_locations(self) -> None:
        torch.manual_seed(0)
        attention = BasicAttention(32).eval()
        features = torch.randn(2, 32, 8, 8)
        with torch.inference_mode():
            attended = attention(features)

        self.assertEqual(tuple(attended.shape), tuple(features.shape))
        self.assertTrue(bool(torch.isfinite(attended).all()))
        self.assertFalse(torch.allclose(attended, features))

    def test_onnx_export_preserves_contract_and_opset(self) -> None:
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inknet.onnx"
            exported = export_onnx(model, path)
            graph = onnx.load(str(exported))
            onnx.checker.check_model(graph)

        self.assertEqual(exported, path)
        default_opsets = [
            operator.version
            for operator in graph.opset_import
            if operator.domain in ("", "ai.onnx")
        ]
        self.assertEqual(default_opsets, [17])
        input_shape = graph.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual(input_shape[0].dim_param, "batch")
        self.assertEqual(
            [dimension.dim_value for dimension in input_shape[1:]],
            [1, 64, 64],
        )
        output_shape = graph.graph.output[0].type.tensor_type.shape.dim
        self.assertEqual(output_shape[0].dim_param, "batch")
        self.assertEqual(output_shape[1].dim_value, NUM_CLASSES)

    def test_coreml_export_reports_missing_optional_dependency(self) -> None:
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inknet.mlpackage"
            with (
                patch.dict(sys.modules, {"coremltools": None}),
                self.assertRaisesRegex(RuntimeError, "coremltools"),
            ):
                export_coreml(model, path)

    def test_coreml_export_validates_path_and_target(self) -> None:
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "mlpackage"):
                export_coreml(model, Path(directory) / "inknet.onnx")
        if importlib.util.find_spec("coremltools") is not None:
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "deployment target"):
                    export_coreml(
                        model,
                        Path(directory) / "inknet.mlpackage",
                        minimum_deployment_target="NotATarget",
                    )

    @unittest.skipUnless(
        importlib.util.find_spec("coremltools") is not None,
        "coremltools is an optional export dependency",
    )
    def test_coreml_export_has_expected_contract(self) -> None:
        import coremltools as ct

        torch.manual_seed(0)
        model = InkNet(NUM_CLASSES).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = export_coreml(model, Path(directory) / "inknet.mlpackage")
            loaded = ct.models.MLModel(str(path))
            spec = loaded.get_spec()

            input_spec = spec.description.input[0]
            output_spec = spec.description.output[0]
            self.assertEqual(input_spec.name, "image_0_1")
            self.assertEqual(
                list(input_spec.type.multiArrayType.shape), [1, 1, 64, 64]
            )
            self.assertEqual(output_spec.name, "probabilities")
            self.assertEqual(list(output_spec.type.multiArrayType.shape), [1, 95])
            self.assertIn("95", spec.description.metadata.shortDescription)
            self.assertEqual(input_spec.type.multiArrayType.dataType, 65568)

            sample = np.random.default_rng(0).random(
                (1, 1, 64, 64), dtype=np.float32
            )
            prediction = loaded.predict({"image_0_1": sample})
            probabilities = np.asarray(prediction["probabilities"])
            self.assertEqual(probabilities.shape, (1, 95))
            self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=4)
            normalised = (sample - NORM_MEAN) / NORM_STD
            with torch.inference_mode():
                expected = torch.softmax(
                    model(torch.from_numpy(normalised)), dim=1
                ).numpy()
            np.testing.assert_allclose(probabilities, expected, atol=1e-5, rtol=1e-4)

    @unittest.skipUnless(
        importlib.util.find_spec("coremltools") is not None,
        "coremltools is an optional export dependency",
    )
    def test_export_cli_writes_coreml_from_checkpoint(self) -> None:
        import coremltools as ct

        torch.manual_seed(0)
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "inknet_test.pth"
            output = Path(directory) / "inknet.mlpackage"
            trainer.save_checkpoint(
                checkpoint,
                model,
                {"dataset": "unit-test", "epochs_completed": 1},
            )
            with redirect_stdout(io.StringIO()):
                code = export_main(
                    [
                        "--checkpoint",
                        str(checkpoint),
                        "--coreml",
                        str(output),
                    ]
                )
            self.assertEqual(code, 0)
            spec = ct.models.MLModel(str(output)).get_spec()
            self.assertEqual(spec.description.input[0].name, "image_0_1")
            self.assertEqual(
                list(spec.description.output[0].type.multiArrayType.shape), [1, 95]
            )

    def test_export_cli_writes_onnx_from_checkpoint(self) -> None:
        torch.manual_seed(0)
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "inknet_test.pth"
            output = Path(directory) / "inknet.onnx"
            trainer.save_checkpoint(
                checkpoint,
                model,
                {"dataset": "unit-test", "epochs_completed": 1},
            )
            with redirect_stdout(io.StringIO()):
                code = export_main(
                    [
                        "--checkpoint",
                        str(checkpoint),
                        "--onnx",
                        str(output),
                    ]
                )
            self.assertEqual(code, 0)
            graph = onnx.load(str(output))
            onnx.checker.check_model(graph)
            self.assertEqual(graph.graph.input[0].name, "image_0_1")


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
            self.assertTrue(classifier.cache_predictions)
            self.assertEqual(classifier.charset, CLASSES)
            self.assertEqual(len(classifier.charset), 95)
            with torch.inference_mode():
                output = classifier.model(torch.zeros(2, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (2, NUM_CLASSES))

    def test_unsafe_pickle_requires_explicit_legacy_opt_in(self) -> None:
        torch.manual_seed(0)
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "charset": list(CLASSES),
                    "metadata": _OpaqueMetadata(),
                },
                path,
            )

            with self.assertRaises(ValueError):
                TorchClassifier(path, device="cpu")
            with self.assertWarns(RuntimeWarning):
                classifier = TorchClassifier(path, device="cpu", allow_legacy=True)
            self.assertEqual(classifier.charset, CLASSES)
            with torch.inference_mode():
                output = classifier.model(torch.zeros(1, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (1, NUM_CLASSES))

    def test_save_rejects_non_primitive_metadata(self) -> None:
        model = InkNet(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.pth"
            with self.assertRaises(ValueError):
                trainer.save_checkpoint(path, model, {"bad": _OpaqueMetadata()})
            with self.assertRaises(ValueError):
                trainer.save_checkpoint(path, model, {1: "bad-key"})
            for bad in (float("nan"), float("inf"), float("-inf")):
                for metadata in ({"value": bad}, {"nested": [bad]}, {"a": {"b": bad}}):
                    with self.subTest(metadata=metadata):
                        with self.assertRaises(ValueError):
                            trainer.save_checkpoint(path, model, metadata)
            self.assertFalse(path.exists())

    def test_save_round_trips_finite_primitive_metadata(self) -> None:
        model = InkNet(NUM_CLASSES)
        metadata = {
            "dataset": "unit-test",
            "count": 2,
            "top1": 0.75,
            "enabled": True,
            "missing": None,
            "values": [1, 2.5],
            "nested": {"label": "ok"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "finite.pth"
            trainer.save_checkpoint(path, model, metadata)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["metadata"], metadata)
            TorchClassifier(path, device="cpu")

    def test_extract_state_dict_rejects_ambiguous_and_duplicate_keys(self) -> None:
        state = {"weight": torch.ones(1)}
        with self.assertRaisesRegex(ValueError, "multiple|ambiguous"):
            inknet_model._extract_state_dict(
                {"model_state_dict": state, "state_dict": state}
            )
        with self.assertRaisesRegex(ValueError, "state dictionary"):
            inknet_model._extract_state_dict(
                {"model_state_dict": None, "metadata": {}}
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inknet_model._extract_state_dict(
                {"weight": torch.ones(1), "module.weight": torch.zeros(1)}
            )
        for payload in (
            {},
            {"weight": "not-a-tensor"},
            {1: torch.ones(1)},
            {"": torch.ones(1)},
            {"module.": torch.ones(1)},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    inknet_model._extract_state_dict(payload)

        normalized = inknet_model._extract_state_dict(
            {"module.weight": torch.ones(1), "bias": torch.zeros(1)}
        )
        self.assertEqual(set(normalized), {"weight", "bias"})
        plain = inknet_model._extract_state_dict({"model": torch.ones(1)})
        self.assertEqual(set(plain), {"model"})

    def test_previous_head_checkpoint_reports_architecture_change(self) -> None:
        model = InkNet(NUM_CLASSES)
        state = model.state_dict()
        state["classifier.2.weight"] = torch.zeros(256, 128 * 8 * 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old_head.pth"
            torch.save(
                {
                    "model_state_dict": state,
                    "charset": list(CLASSES),
                    "metadata": {"architecture": "InkNet-v1"},
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "incompatible"):
                TorchClassifier(path, device="cpu")

    def test_cli_defaults_data_to_repository_root(self) -> None:
        parser = trainer.build_parser()
        args = parser.parse_args([])

        self.assertEqual(
            Path(args.data).resolve(), Path(__file__).resolve().parents[1] / "data"
        )

    def test_cli_rejects_invalid_arguments(self) -> None:
        parser = trainer.build_parser()
        for argv in (
            ["--epochs", "0"],
            ["--batch-size", "0"],
            ["--lr", "0"],
            ["--lr", "nan"],
            ["--lr", "inf"],
            ["--weight-decay", "-1"],
            ["--weight-decay", "nan"],
            ["--weight-decay", "inf"],
            ["--label-smoothing", "-0.1"],
            ["--label-smoothing", "1.0"],
            ["--label-smoothing", "nan"],
            ["--balance-power", "-0.1"],
            ["--balance-power", "nan"],
            ["--balance-power", "inf"],
            ["--workers", "-1"],
            ["--limit-train", "0"],
            ["--log-every", "-1"],
            ["--synthetic", "-1"],
            ["--synthetic", "0", "--synthetic-only"],
            ["--synthetic-only", "--download-only"],
            ["--synthetic-only", "--limit-train", "5"],
            ["--synthetic-only", "--limit-test", "5"],
            ["--font", "/definitely/not/a/font.ttf"],
        ):
            args = parser.parse_args(argv)
            with self.assertRaises(SystemExit):
                trainer.validate_args(parser, args)

    def test_cli_rejects_unknown_selection_metric(self) -> None:
        parser = trainer.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--select-metric", "weighted_f1"])

    def test_cli_defaults_enable_synthetic_mix(self) -> None:
        parser = trainer.build_parser()
        args = parser.parse_args([])
        trainer.validate_args(parser, args)
        self.assertEqual(args.synthetic, trainer.DEFAULT_SYNTHETIC_SAMPLES)
        self.assertFalse(args.synthetic_only)
        self.assertEqual(args.label_smoothing, trainer.DEFAULT_LABEL_SMOOTHING)
        self.assertEqual(args.balance_power, trainer.DEFAULT_BALANCE_POWER)
        self.assertEqual(args.selection_metric, trainer.DEFAULT_SELECTION_METRIC)
        self.assertEqual(args.font, [])


class _ListDataset(Dataset):
    def __init__(self, targets: list[int]) -> None:
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return torch.zeros(1, 64, 64), self.targets[index]


class _FixedLogitModel(torch.nn.Module):
    def __init__(self, rows: list[torch.Tensor]) -> None:
        super().__init__()
        self.rows = torch.stack(rows)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.rows[: images.shape[0]]


def _logit_row(predicted: int, target: int) -> torch.Tensor:
    row = torch.full((NUM_CLASSES,), -10.0)
    row[predicted] = 10.0
    if predicted != target:
        row[target] = 5.0
    return row


class MetricsTests(unittest.TestCase):
    def test_evaluate_reports_per_class_and_confusion_metrics(self) -> None:
        targets = [INDEX["A"], INDEX["A"], INDEX["B"], INDEX["C"]]
        predicted = [INDEX["A"], INDEX["B"], INDEX["B"], INDEX["B"]]
        model = _FixedLogitModel(
            [
                _logit_row(prediction, target)
                for prediction, target in zip(predicted, targets)
            ]
        )
        loader = DataLoader(_ListDataset(targets), batch_size=4)

        metrics = trainer.evaluate(
            model, loader, torch.device("cpu"), confusion_limit=10
        )

        self.assertEqual(metrics["count"], 4)
        self.assertEqual(metrics["top1"], 0.5)
        self.assertEqual(metrics["top5"], 1.0)
        self.assertEqual(metrics["classes_evaluated"], 3)
        self.assertEqual(len(metrics["classes_unseen"]), NUM_CLASSES - 3)
        self.assertNotIn("A", metrics["classes_unseen"])
        self.assertIn("!", metrics["classes_unseen"])
        self.assertEqual(
            metrics["per_class"]["A"],
            {"precision": 1.0, "recall": 0.5, "f1": 0.666667, "support": 2},
        )
        self.assertEqual(
            metrics["per_class"]["B"],
            {"precision": 0.333333, "recall": 1.0, "f1": 0.5, "support": 1},
        )
        self.assertEqual(
            metrics["per_class"]["C"],
            {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
        )
        self.assertEqual(metrics["macro_precision"], 0.444444)
        self.assertEqual(metrics["macro_recall"], 0.5)
        self.assertEqual(metrics["macro_f1"], 0.388889)
        self.assertEqual(metrics["weighted_f1"], 0.458333)
        self.assertEqual(
            metrics["confusions"],
            [
                {"expected": "A", "predicted": "B", "count": 1},
                {"expected": "C", "predicted": "B", "count": 1},
            ],
        )

        limited = trainer.evaluate(
            model,
            DataLoader(_ListDataset(targets), batch_size=4),
            torch.device("cpu"),
            confusion_limit=1,
        )
        self.assertEqual(len(limited["confusions"]), 1)

        none = trainer.evaluate(
            model,
            DataLoader(_ListDataset(targets), batch_size=4),
            torch.device("cpu"),
            confusion_limit=0,
        )
        self.assertEqual(none["confusions"], [])
        with self.assertRaises(ValueError):
            trainer.evaluate(
                model,
                DataLoader(_ListDataset(targets), batch_size=4),
                torch.device("cpu"),
                confusion_limit=-1,
            )
        for bad_limit in (True, 1.5, "5", None):
            with self.subTest(confusion_limit=bad_limit):
                with self.assertRaises(ValueError):
                    trainer.evaluate(
                        model,
                        DataLoader(_ListDataset(targets), batch_size=4),
                        torch.device("cpu"),
                        confusion_limit=bad_limit,
                    )

    def test_evaluate_rejects_invalid_targets(self) -> None:
        model = _FixedLogitModel([_logit_row(INDEX["A"], INDEX["A"])])
        for bad_target in (-1, NUM_CLASSES, 1.5, True):
            with self.subTest(target=bad_target):
                loader = DataLoader(_ListDataset([bad_target]), batch_size=1)
                with self.assertRaises(ValueError):
                    trainer.evaluate(model, loader, torch.device("cpu"))

        class _TwoDimensionalTargets(Dataset):
            def __len__(self) -> int:
                return 1

            def __getitem__(self, index: int):
                return torch.zeros(1, 1), torch.tensor([INDEX["A"]])

        with self.assertRaises(ValueError):
            trainer.evaluate(
                model,
                DataLoader(_TwoDimensionalTargets(), batch_size=1),
                torch.device("cpu"),
            )

    def test_evaluate_rejects_malformed_model_logits(self) -> None:
        loader = DataLoader(_ListDataset([INDEX["A"]]), batch_size=1)

        class _NonTensorModel(torch.nn.Module):
            def forward(self, images: torch.Tensor):
                return [[0.0] * NUM_CLASSES]

        class _ListModel(torch.nn.Module):
            def __init__(self, rows):
                super().__init__()
                self.rows = rows

            def forward(self, images: torch.Tensor):
                return self.rows(images)

        malformed = [
            _NonTensorModel(),
            _ListModel(lambda images: torch.zeros(1, NUM_CLASSES - 1)),
            _ListModel(lambda images: torch.zeros(NUM_CLASSES)),
            _ListModel(lambda images: torch.zeros(2, NUM_CLASSES)),
            _ListModel(
                lambda images: torch.zeros(1, NUM_CLASSES, dtype=torch.long)
            ),
        ]
        nan_row = _logit_row(INDEX["A"], INDEX["A"])
        nan_row[0] = float("nan")
        inf_row = _logit_row(INDEX["A"], INDEX["A"])
        inf_row[0] = float("inf")
        malformed.extend(
            [
                _FixedLogitModel([nan_row]),
                _FixedLogitModel([inf_row]),
            ]
        )
        for candidate in malformed:
            with self.subTest(model=type(candidate).__name__):
                with self.assertRaises(ValueError):
                    trainer.evaluate(candidate, loader, torch.device("cpu"))

    def test_evaluate_handles_empty_loader(self) -> None:
        model = _FixedLogitModel([_logit_row(0, 0)])
        metrics = trainer.evaluate(
            model, DataLoader(_ListDataset([]), batch_size=2), torch.device("cpu")
        )
        self.assertEqual(metrics["count"], 0)
        self.assertEqual(metrics["top1"], 0.0)
        self.assertEqual(metrics["per_class"], {})
        self.assertEqual(metrics["confusions"], [])
        self.assertEqual(len(metrics["classes_unseen"]), NUM_CLASSES)


class TrainingPipelineTests(unittest.TestCase):
    def test_synthetic_only_training_writes_checkpoint_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "synthetic.pth"
            report = root / "synthetic.report.json"

            with redirect_stdout(io.StringIO()):
                code = trainer.main(
                    [
                        "--synthetic-only",
                        "--synthetic",
                        "12",
                        "--epochs",
                        "1",
                        "--batch-size",
                        "6",
                        "--device",
                        "cpu",
                        "--log-every",
                        "0",
                        "--no-augment",
                        "--output",
                        str(output),
                        "--report",
                        str(report),
                    ]
                )

            self.assertEqual(code, 0)
            self.assertTrue(output.is_file())
            self.assertTrue(report.is_file())
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["best_epoch"], 1)
            self.assertEqual(data["final_test"]["count"], 2)
            self.assertEqual(data["best_test_top1"], data["final_test"]["top1"])
            self.assertEqual(data["best_test"], data["final_test"])
            self.assertIn("per_class", data["final_test"])
            self.assertIn("confusions", data["final_test"])
            self.assertIsNone(data["best_synthetic_test"])
            self.assertEqual(data["history"][0]["epoch"], 1)

            payload = torch.load(output, map_location="cpu", weights_only=False)
            metadata = payload["metadata"]
            self.assertTrue(metadata["synthetic_only"])
            self.assertIn("InkNet-v4", metadata["architecture"])
            self.assertEqual(metadata["label_smoothing"], 0.05)
            self.assertEqual(metadata["emnist_train_samples"], 0)
            self.assertEqual(metadata["synthetic_train_samples"], 12)
            self.assertEqual(metadata["synthetic_test_samples"], 2)
            self.assertEqual(len(metadata["supervised_classes"]), 94)
            self.assertTrue(metadata["fonts"])
            classifier = TorchClassifier(output, device="cpu")
            self.assertEqual(classifier.charset, CLASSES)

    def test_report_keeps_best_epoch_metrics_when_later_epochs_regress(self) -> None:
        best = {"top1": 0.75, "top5": 0.9, "count": 2}
        final = {"top1": 0.5, "top5": 0.8, "count": 2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "best.pth"
            report = root / "best.report.json"

            with (
                patch.object(trainer, "evaluate", side_effect=[best, final]),
                redirect_stdout(io.StringIO()),
            ):
                code = trainer.main(
                    [
                        "--synthetic-only",
                        "--synthetic",
                        "12",
                        "--epochs",
                        "2",
                        "--batch-size",
                        "6",
                        "--device",
                        "cpu",
                        "--log-every",
                        "0",
                        "--no-augment",
                        "--output",
                        str(output),
                        "--report",
                        str(report),
                    ]
                )

            self.assertEqual(code, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["best_epoch"], 1)
            self.assertEqual(data["best_test_top1"], 0.75)
            self.assertEqual(data["best_test_top5"], 0.9)
            self.assertEqual(data["best_test"], best)
            self.assertEqual(data["final_test"], final)
            metadata = torch.load(output, map_location="cpu", weights_only=False)[
                "metadata"
            ]
            self.assertEqual(metadata["epochs_completed"], 1)
            self.assertEqual(metadata["best_test_top1"], 0.75)
            self.assertEqual(metadata["best_test_top5"], 0.9)
            self.assertEqual(metadata["selection_metric"], "macro_f1")
            self.assertEqual(metadata["balance_power"], trainer.DEFAULT_BALANCE_POWER)

    def test_report_selects_best_epoch_by_macro_f1_by_default(self) -> None:
        first = {
            "top1": 0.9,
            "top5": 0.99,
            "macro_f1": 0.6,
            "macro_recall": 0.55,
        }
        second = {
            "top1": 0.8,
            "top5": 0.97,
            "macro_f1": 0.75,
            "macro_recall": 0.7,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "macro.pth"
            report = root / "macro.report.json"

            with (
                patch.object(trainer, "evaluate", side_effect=[first, second]),
                redirect_stdout(io.StringIO()),
            ):
                code = trainer.main(
                    [
                        "--synthetic-only",
                        "--synthetic",
                        "12",
                        "--epochs",
                        "2",
                        "--batch-size",
                        "6",
                        "--device",
                        "cpu",
                        "--log-every",
                        "0",
                        "--no-augment",
                        "--output",
                        str(output),
                        "--report",
                        str(report),
                    ]
                )

            self.assertEqual(code, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["best_epoch"], 2)
            self.assertEqual(data["selection_metric"], "macro_f1")
            self.assertEqual(data["best_score"], 0.75)
            self.assertEqual(data["best_test"], second)
            self.assertEqual(data["best_test_top1"], 0.8)
            self.assertEqual(data["history"][0]["test_macro_f1"], 0.6)
            metadata = torch.load(output, map_location="cpu", weights_only=False)[
                "metadata"
            ]
            self.assertEqual(metadata["epochs_completed"], 2)
            self.assertEqual(metadata["best_metric_value"], 0.75)
            self.assertEqual(metadata["best_test_macro_f1"], 0.75)

    def test_report_can_select_best_epoch_by_top1(self) -> None:
        first = {"top1": 0.9, "top5": 0.99, "macro_f1": 0.6, "macro_recall": 0.55}
        second = {"top1": 0.8, "top5": 0.97, "macro_f1": 0.75, "macro_recall": 0.7}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "top1.pth"
            report = root / "top1.report.json"

            with (
                patch.object(trainer, "evaluate", side_effect=[first, second]),
                redirect_stdout(io.StringIO()),
            ):
                code = trainer.main(
                    [
                        "--synthetic-only",
                        "--synthetic",
                        "12",
                        "--epochs",
                        "2",
                        "--batch-size",
                        "6",
                        "--device",
                        "cpu",
                        "--log-every",
                        "0",
                        "--no-augment",
                        "--select-metric",
                        "top1",
                        "--output",
                        str(output),
                        "--report",
                        str(report),
                    ]
                )

            self.assertEqual(code, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["best_epoch"], 1)
            self.assertEqual(data["selection_metric"], "top1")
            self.assertEqual(data["best_score"], 0.9)
            self.assertEqual(data["best_test"], first)

    def test_mixed_training_reports_synthetic_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "data" / "EMNIST" / "raw"
            raw.mkdir(parents=True)
            rng = np.random.default_rng(3)
            for prefix, count in (("train", 4), ("test", 4)):
                images = (rng.random((count, 28, 28)) > 0.82).astype(np.uint8) * 255
                labels = [0, 1, 2, 3]
                _write_images(
                    raw / f"emnist-byclass-{prefix}-images-idx3-ubyte", images
                )
                _write_labels(
                    raw / f"emnist-byclass-{prefix}-labels-idx1-ubyte", labels
                )
            output = root / "mixed.pth"
            report = root / "mixed.report.json"

            with redirect_stdout(io.StringIO()):
                code = trainer.main(
                    [
                        "--data",
                        str(root / "data"),
                        "--synthetic",
                        "10",
                        "--epochs",
                        "1",
                        "--batch-size",
                        "7",
                        "--limit-train",
                        "4",
                        "--limit-test",
                        "4",
                        "--device",
                        "cpu",
                        "--log-every",
                        "0",
                        "--no-augment",
                        "--output",
                        str(output),
                        "--report",
                        str(report),
                    ]
                )

            self.assertEqual(code, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["final_test"]["count"], 4)
            self.assertEqual(data["final_synthetic_test"]["count"], 2)
            self.assertIsNotNone(data["best_synthetic_test"])
            self.assertIn("synthetic_top1", data["history"][0])
            metadata = torch.load(
                output, map_location="cpu", weights_only=False
            )["metadata"]
            self.assertFalse(metadata["synthetic_only"])
            self.assertEqual(metadata["emnist_train_samples"], 4)
            self.assertEqual(metadata["synthetic_train_samples"], 10)
            self.assertEqual(metadata["train_samples"], 14)
            self.assertEqual(metadata["test_samples"], 4)
            self.assertIn("synthetic", metadata["dataset"])
            self.assertEqual(len(metadata["supervised_classes"]), 94)
            self.assertEqual(metadata["balance_power"], trainer.DEFAULT_BALANCE_POWER)
            self.assertEqual(metadata["selection_metric"], "macro_f1")
            self.assertIn("best_metric_value", metadata)
            self.assertIn("synthetic_macro_f1", data["history"][0])


if __name__ == "__main__":
    unittest.main()
