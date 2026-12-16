#!/usr/bin/env python3
"""Stress and edge-case checks for CharNet Studio.

Run it from the repository root:

    /usr/local/bin/python3 tests/test_stress_edge_cases.py -v

The suite is intentionally display-free where possible.  It covers the
defects previously reproduced as ``expectedFailure`` tests plus additional
edge cases around checkpoints, training, correction memory, the CLI and the
GUI.

Nothing here writes to the real ``charnet32.pth`` or
``charnet32_corrections.pt``.  Training/checkpoint tests use temporary
directories and synthetic tensors.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image, ImageDraw
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import charnet_studio as cs  # noqa: E402


def synthetic_dataset(count: int = 64, seed: int = 0) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(count, 1, cs.MODEL_SIZE, cs.MODEL_SIZE, generator=generator)
    labels = torch.randint(0, cs.NUM_CLASSES, (count,), generator=generator)
    return TensorDataset(images, labels)


def unit_feature(index: int) -> torch.Tensor:
    vector = torch.zeros(cs.FEATURE_DIM)
    vector[index % cs.FEATURE_DIM] = 1.0
    return vector


class TkCase(unittest.TestCase):
    """Base class that skips cleanly when no display/Tk is available."""

    def make_root(self):
        try:
            import tkinter as tk
        except Exception as error:  # pragma: no cover - environment dependent
            self.skipTest(f"tkinter unavailable: {error}")

        try:
            root = tk.Tk()
        except tk.TclError as error:  # pragma: no cover - CI/headless
            self.skipTest(f"Tk display unavailable: {error}")

        root.withdraw()
        self.addCleanup(self._destroy, root)
        return root

    @staticmethod
    def _destroy(root):
        try:
            root.destroy()
        except Exception:
            pass


class TrainingArgumentStress(unittest.TestCase):
    def test_invalid_values_are_rejected(self):
        invalid = (
            (0, 128, 0.001),
            (-1, 128, 0.001),
            (1, 0, 0.001),
            (1, -8, 0.001),
            (1, 128, 0.0),
            (1, 128, -0.1),
            (1, 128, float("nan")),
            (1, 128, float("inf")),
            (1.5, 128, 0.001),
            ("3", 128, 0.001),
            (3, "128", 0.001),
        )
        for epochs, batch, lr in invalid:
            with self.subTest(epochs=epochs, batch=batch, lr=lr):
                with self.assertRaises(ValueError):
                    cs.validate_training_args(epochs, batch, lr)

    def test_extreme_values_are_rejected(self):
        """A one-line typo must not start an effectively infinite run."""
        for epochs, batch, lr in (
            (10**9, 128, 0.001),
            (1, 10**9, 0.001),
            (1, 128, 1e9),
            (1, 128, 1e-300),
        ):
            with self.subTest(epochs=epochs, batch=batch, lr=lr):
                with self.assertRaises(ValueError):
                    cs.validate_training_args(epochs, batch, lr)


class CheckpointStress(unittest.TestCase):
    def test_malformed_checkpoints_raise_quickly(self):
        payloads = (
            b"",
            b"hello",
            b"PK\x03\x04",
            b"\x00" * 4096,
            os.urandom(16 * 1024),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, payload in enumerate(payloads):
                path = Path(directory) / f"bad-{index}.pth"
                path.write_bytes(payload)
                with self.subTest(index=index, size=len(payload)):
                    started = time.perf_counter()
                    with self.assertRaises(Exception):
                        cs.load_model(torch.device("cpu"), path)
                    self.assertLess(time.perf_counter() - started, 5.0)

    def test_atomic_save_preserves_original_when_replace_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            original = cs.CharNet32().state_dict()
            cs.save_state_dict(original, path)
            before = path.read_bytes()

            with mock.patch.object(
                cs.os, "replace", side_effect=OSError("simulated disk failure")
            ):
                with self.assertRaises(OSError):
                    cs.save_state_dict(cs.CharNet32().state_dict(), path)

            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_concurrent_saves_do_not_collide(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            cs.save_state_dict(cs.CharNet32().state_dict(), path)

            original_replace = cs.os.replace
            barrier = threading.Barrier(2, timeout=5)
            errors: list[str] = []

            def synchronised_replace(source, destination):
                barrier.wait()
                return original_replace(source, destination)

            def worker():
                try:
                    cs.save_state_dict(cs.CharNet32().state_dict(), path)
                except Exception as error:  # noqa: BLE001 - reported below
                    errors.append(f"{type(error).__name__}: {error}")

            with mock.patch.object(cs.os, "replace", side_effect=synchronised_replace):
                threads = [threading.Thread(target=worker) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

            self.assertEqual(errors, [])
            self.assertIsNotNone(cs.load_model(torch.device("cpu"), path))

    def test_nan_checkpoint_is_rejected(self):
        model = cs.CharNet32()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        state["classifier.5.weight"][0, 0] = float("nan")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nan.pth"
            torch.save(state, path)
            with self.assertRaises((ValueError, RuntimeError)):
                cs.load_model(torch.device("cpu"), path)


class PreprocessStress(unittest.TestCase):
    def test_extreme_canvas_shapes_are_finite_and_centred(self):
        cases = {
            "one_pixel": (1, 0, 0),
            "small_dot": (280, 60, 60),
            "full_canvas": (cs.CANVAS_SIZE, None, None),
            "huge": (3000, 1500, 1500),
        }
        for name, (size, x, y) in cases.items():
            with self.subTest(name=name):
                image = Image.new("L", (size, size), 0)
                draw = ImageDraw.Draw(image)
                if x is None:
                    draw.rectangle((0, 0, size, size), fill=255)
                else:
                    draw.point((x, y), fill=255)
                tensor = cs.preprocess_image(image)
                self.assertIsNotNone(tensor)
                self.assertEqual(
                    tuple(tensor.shape), (1, 1, cs.MODEL_SIZE, cs.MODEL_SIZE)
                )
                self.assertTrue(bool(torch.isfinite(tensor).all()))
                self.assertGreater(float(tensor.max()), 0.0)

    def test_blank_and_tiny_noise_inputs(self):
        self.assertIsNone(cs.preprocess_image(Image.new("L", (280, 280), 0)))
        self.assertIsNone(cs.preprocess_image(Image.new("L", (1, 1), 0)))

        image = Image.effect_noise((512, 512), 64).convert("L")
        tensor = cs.preprocess_image(image)
        self.assertIsNotNone(tensor)
        self.assertTrue(bool(torch.isfinite(tensor).all()))

    def test_repeated_preprocessing_is_not_pathological(self):
        image = Image.new("L", (280, 280), 0)
        ImageDraw.Draw(image).ellipse((50, 50, 230, 230), fill=255)

        started = time.perf_counter()
        for _ in range(1000):
            tensor = cs.preprocess_image(image)
        elapsed = time.perf_counter() - started
        self.assertIsNotNone(tensor)
        self.assertLess(elapsed, 10.0)

    def test_preview_is_always_uint8_and_sized(self):
        tensor = torch.randn(1, 1, cs.MODEL_SIZE, cs.MODEL_SIZE) * 5
        preview = cs.tensor_to_preview(tensor, size=37)
        self.assertEqual(preview.size, (37, 37))
        self.assertEqual(preview.mode, "L")


class CorrectionStress(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.path = Path(self.tempdir.name) / "corrections.pt"

    def test_limit_survives_save_and_reload(self):
        memory = cs.CorrectionMemory(self.path)
        generator = torch.Generator().manual_seed(3)
        for index in range(1000):
            memory.add(torch.randn(cs.FEATURE_DIM, generator=generator), index % cs.NUM_CLASSES)

        self.assertLessEqual(memory.count, cs.CORRECTION_LIMIT)
        self.assertEqual(memory.count, cs.CORRECTION_LIMIT)

        memory.save()
        reloaded = cs.CorrectionMemory(self.path)
        self.assertEqual(reloaded.count, memory.count)

        probabilities = torch.rand(1, cs.NUM_CLASSES)
        probabilities /= probabilities.sum()
        features = torch.randn(1, cs.FEATURE_DIM)
        started = time.perf_counter()
        for _ in range(500):
            blended = reloaded.blend(probabilities, features)
        self.assertLess(time.perf_counter() - started, 10.0)
        self.assertTrue(bool(torch.isfinite(blended).all()))
        self.assertAlmostEqual(float(blended.sum()), 1.0, places=4)

    def test_nan_prototype_is_skipped_and_reported(self):
        feature = torch.zeros(1, cs.FEATURE_DIM)
        feature[0, 0] = float("nan")
        torch.save(
            {"features": feature, "labels": torch.tensor([5])}, self.path
        )
        memory = cs.CorrectionMemory(self.path)
        self.assertEqual(memory.count, 0)
        self.assertIsNotNone(memory.load_error)
        self.assertTrue(
            self.path.with_name(self.path.name + ".corrupt").exists()
        )

        probabilities = torch.rand(1, cs.NUM_CLASSES)
        probabilities /= probabilities.sum()
        out = memory.blend(probabilities, torch.randn(1, cs.FEATURE_DIM))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_near_duplicate_keeps_prototypes_for_both_labels(self):
        memory = cs.CorrectionMemory(self.path)
        memory.add(unit_feature(0), 0)
        almost_same = unit_feature(0)
        almost_same[1] = 0.001
        memory.add(almost_same, 26)
        self.assertEqual(set(memory.labels), {0, 26})

    def test_empty_store_and_reset_are_safe(self):
        memory = cs.CorrectionMemory(self.path)
        self.assertEqual(memory.count, 0)
        memory.save()
        self.assertTrue(self.path.exists())
        memory.reset()
        self.assertFalse(self.path.exists())
        self.assertEqual(memory.count, 0)


class TrainingStress(unittest.TestCase):
    def test_event_stream_and_done_checkpoint(self):
        dataset = synthetic_dataset(64)
        events: list[dict] = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                model, accuracy = cs.train_model(
                    torch.device("cpu"),
                    epochs=2,
                    batch_size=32,
                    lr=0.001,
                    save_path=path,
                    report=events.append,
                )

            kinds = [event["type"] for event in events]
            self.assertEqual(kinds.count("epoch"), 2)
            self.assertEqual(kinds.count("done"), 1)
            self.assertNotIn("error", kinds)
            self.assertTrue(path.exists())
            self.assertIsNotNone(cs.load_model(torch.device("cpu"), path))
            self.assertGreaterEqual(accuracy, 0.0)
            self.assertIsInstance(model, cs.CharNet32)

            for event in events:
                if event["type"] == "epoch":
                    self.assertGreaterEqual(event["test_accuracy"], 0.0)
                    self.assertLessEqual(event["test_accuracy"], 100.0)
                    self.assertTrue(math.isfinite(event["loss"]))

    def test_cancel_after_first_epoch_preserves_existing_checkpoint(self):
        dataset = synthetic_dataset(128)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            cs.save_state_dict(cs.CharNet32().state_dict(), path)
            before = path.read_bytes()
            events: list[dict] = []
            calls = 0

            def should_stop():
                nonlocal calls
                calls += 1
                return calls > 7  # epoch 1 (4 train + 1 eval), then stop

            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                with self.assertRaises(cs.TrainingCancelled):
                    cs.train_model(
                        torch.device("cpu"),
                        epochs=2,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                        report=events.append,
                        should_stop=should_stop,
                    )

            stopped = path.with_name("model_stopped.pth")
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(stopped.exists())
            self.assertIn("checkpoint", [event["type"] for event in events])
            self.assertIn("epoch", [event["type"] for event in events])

    def test_cancel_before_first_epoch_writes_nothing(self):
        dataset = synthetic_dataset(64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            stopped = path.with_name("model_stopped.pth")
            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                with self.assertRaises(cs.TrainingCancelled):
                    cs.train_model(
                        torch.device("cpu"),
                        epochs=2,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                        should_stop=lambda: True,
                    )
            self.assertFalse(path.exists())
            self.assertFalse(stopped.exists())

    def test_empty_dataset_is_a_clear_error(self):
        empty = TensorDataset(
            torch.empty(0, 1, cs.MODEL_SIZE, cs.MODEL_SIZE),
            torch.empty(0, dtype=torch.long),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(empty, empty)
            ):
                with self.assertRaises(ValueError):
                    cs.train_model(
                        torch.device("cpu"),
                        epochs=1,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                    )
            self.assertFalse(path.exists())

    def test_final_save_backs_up_existing_weights(self):
        dataset = synthetic_dataset(32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            path.write_bytes(b"previous-weights")
            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                cs.train_model(
                    torch.device("cpu"),
                    epochs=1,
                    batch_size=32,
                    lr=0.001,
                    save_path=path,
                )
            backup = path.with_name("model_backup.pth")
            self.assertTrue(backup.exists())
            self.assertEqual(backup.read_bytes(), b"previous-weights")
            self.assertIsNotNone(cs.load_model(torch.device("cpu"), path))
            self.assertTrue(path.with_name("model_best.pth").exists())
            self.assertTrue(path.with_name("model_resume.pth").exists())

    def test_save_failure_does_not_replace_original(self):
        dataset = synthetic_dataset(32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            cs.save_state_dict(cs.CharNet32().state_dict(), path)
            before = path.read_bytes()

            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ), mock.patch.object(
                cs, "save_state_dict", side_effect=OSError("disk full")
            ):
                with self.assertRaises(OSError):
                    cs.train_model(
                        torch.device("cpu"),
                        epochs=1,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                    )

            self.assertEqual(path.read_bytes(), before)


class LegacyTrainerStress(unittest.TestCase):
    def test_zero_epochs_must_not_overwrite_weights(self):
        import main as legacy

        dataset = synthetic_dataset(32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            path.write_bytes(b"keep-me")
            with mock.patch.object(
                legacy, "build_emnist_datasets", return_value=(dataset, dataset)
            ), mock.patch("builtins.print"):
                with self.assertRaises(ValueError):
                    legacy.train_model(
                        torch.device("cpu"),
                        epochs=0,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                    )
            self.assertEqual(path.read_bytes(), b"keep-me")

    def test_negative_epochs_must_not_overwrite_weights(self):
        import main as legacy

        dataset = synthetic_dataset(32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            path.write_bytes(b"keep-me")
            with mock.patch.object(
                legacy, "build_emnist_datasets", return_value=(dataset, dataset)
            ), mock.patch("builtins.print"):
                with self.assertRaises(ValueError):
                    legacy.train_model(
                        torch.device("cpu"),
                        epochs=-3,
                        batch_size=32,
                        lr=0.001,
                        save_path=path,
                    )
            self.assertEqual(path.read_bytes(), b"keep-me")


class DataIntegrityStress(unittest.TestCase):
    def test_corrupt_emnist_files_are_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "EMNIST" / "raw"
            raw.mkdir(parents=True)
            for name in cs.EMNIST_RAW_FILES:
                (raw / name).write_bytes(b"")

            with mock.patch.object(cs, "DATA_DIR", root), mock.patch.object(
                cs.torch.hub,
                "download_url_to_file",
                side_effect=RuntimeError("download was attempted"),
            ):
                with self.assertRaises(RuntimeError):
                    cs._ensure_emnist_files()


class OnnxExportStress(unittest.TestCase):
    def test_export_is_valid_and_matches_probabilities(self):
        try:
            import onnx
            from onnx.reference import ReferenceEvaluator
        except Exception as error:  # pragma: no cover - optional dependency
            self.skipTest(f"onnx unavailable: {error}")

        model = cs.CharNet32().eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            started = time.perf_counter()
            try:
                cs.export_onnx(model, path)
            except Exception as error:  # pragma: no cover - exporter variance
                self.skipTest(f"ONNX exporter unavailable: {error}")
            self.assertLess(time.perf_counter() - started, 10.0)

            exported = onnx.load(str(path))
            onnx.checker.check_model(exported)
            inputs = [item.name for item in exported.graph.input]
            outputs = [item.name for item in exported.graph.output]
            self.assertEqual(inputs, ["image_0_1"])
            self.assertEqual(outputs, ["probabilities"])

            sample = torch.rand(1, 1, cs.MODEL_SIZE, cs.MODEL_SIZE)
            evaluator = ReferenceEvaluator(exported)
            result = evaluator.run(None, {"image_0_1": sample.numpy()})[0]
            normalised = (sample - cs.NORM_MEAN) / cs.NORM_STD
            expected = torch.softmax(model(normalised), dim=1).detach().numpy()
            self.assertEqual(result.shape, (1, cs.NUM_CLASSES))
            self.assertLess(float(abs(result - expected).max()), 1e-4)
            self.assertAlmostEqual(float(result.sum()), 1.0, places=4)


class CliStress(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ROOT / "charnet_studio.py"), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_help_exits_cleanly(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--train", result.stdout)

    def test_invalid_epochs_exit_before_loading_data(self):
        result = self.run_cli("--train", "--epochs", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Epochs", result.stderr + result.stdout)

    def test_export_missing_weights_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_cli(
                "--export-onnx",
                str(Path(directory) / "out.onnx"),
                "--weights",
                str(Path(directory) / "missing.pth"),
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Weights not found", result.stderr)


class MacOSScriptStress(unittest.TestCase):
    def test_shell_scripts_parse(self):
        for name in ("build_app.sh", "launcher.sh", "verify_app.sh"):
            path = ROOT / "macos" / name
            with self.subTest(script=name):
                result = subprocess.run(
                    ["bash", "-n", str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(sys.platform == "darwin", "plutil is macOS-only")
    def test_info_plist_is_valid(self):
        result = subprocess.run(
            ["plutil", "-lint", str(ROOT / "macos" / "Info.plist")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class GuiStress(TkCase):
    def make_app(self):
        root = self.make_root()
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        original_memory = cs.CorrectionMemory
        patches = [
            mock.patch.object(cs, "get_device", return_value=torch.device("cpu")),
            mock.patch.object(
                cs, "load_model", return_value=cs.CharNet32().eval()
            ),
            mock.patch.object(
                cs,
                "CorrectionMemory",
                side_effect=lambda: original_memory(Path(tempdir.name) / "c.pt"),
            ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        app = cs.CharNetStudio(root)
        root.update_idletasks()
        return root, app

    @staticmethod
    def draw(app, points=((100, 100), (130, 140), (160, 180))):
        app.strokes = [{"width": 18, "points": list(points)}]
        app._render_strokes()

    def test_rapid_predict_and_button_spam(self):
        root, app = self.make_app()
        self.draw(app)
        started = time.perf_counter()
        for _ in range(1000):
            app.predict()
        root.update()
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 10.0)
        self.assertIsNotNone(app.last_prediction)
        self.assertEqual(app.prediction_label.cget("text"), cs.CHAR_CLASSES[app.last_prediction])
        self.assertTrue(len(app.network._edges) > 0)

    def test_large_stroke_history_undo_redo(self):
        root, app = self.make_app()
        app.auto_predict.set(False)
        points = [
            (140 + int(100 * math.cos(index / 100)),
             140 + int(100 * math.sin(index / 100)))
            for index in range(20_000)
        ]
        app.strokes = [{"width": 18, "points": points}]
        started = time.perf_counter()
        app._render_strokes()
        root.update_idletasks()
        self.assertLess(time.perf_counter() - started, 5.0)

        app.strokes = [
            {"width": 18, "points": [(index % 280, (index * 7) % 280)]}
            for index in range(500)
        ]
        app._render_strokes()
        for _ in range(250):
            app.undo()
            app.redo()
        self.assertEqual(len(app.strokes), 500)
        self.assertEqual(app.redo_stack, [])

    def test_clear_removes_everything(self):
        root, app = self.make_app()
        self.draw(app)
        app.predict()
        app.clear()
        self.assertEqual(app.strokes, [])
        self.assertEqual(app.redo_stack, [])
        self.assertIsNone(app.image.getbbox())
        self.assertIsNone(app.last_prediction)

    def test_undo_restores_cleared_drawing(self):
        root, app = self.make_app()
        app.auto_predict.set(False)
        self.draw(app)
        app.clear()
        self.assertIsNone(app.image.getbbox())
        app.undo()
        self.assertEqual(len(app.strokes), 1)
        self.assertIsNotNone(app.image.getbbox())

    def test_repeated_model_swaps_do_not_accumulate_items(self):
        root, app = self.make_app()
        before = len(app.network.find_all())
        for _ in range(50):
            app.network.set_model(cs.CharNet32())
        self.assertEqual(len(app.network.find_all()), before)
        self.assertGreater(len(app.network._edges), 0)
        self.assertEqual(len(app.network._node_meta), 30 + 26 + cs.NUM_CLASSES)

    def test_log_flood_does_not_raise(self):
        root, app = self.make_app()
        started = time.perf_counter()
        for index in range(5000):
            app._log(f"synthetic line {index}", "info")
        self.assertLess(time.perf_counter() - started, 10.0)
        self.assertIn("synthetic line 4999", app.log_text.get("1.0", "end"))

    def test_correction_spam_is_bounded(self):
        root, app = self.make_app()
        self.draw(app)
        app.predict()
        for _ in range(50):
            app.mark_correct()
        self.assertLessEqual(app.corrections.count, cs.CORRECTION_LIMIT)
        self.assertGreaterEqual(app.corrections.count, 1)

    # Fixed: canvas-button Return now stops propagation.
    def test_enter_on_canvas_button_runs_only_the_button(self):
        root = self.make_root()
        root.deiconify()
        calls: list[str] = []
        button = cs.RoundedButton(
            root, text="Start", command=lambda: calls.append("button")
        )
        button.pack()
        root.bind("<Return>", lambda event: calls.append("root"))
        root.update()
        button.focus_force()
        root.update()
        button.event_generate("<Return>", when="now")
        root.update()
        self.assertEqual(calls, ["button"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
