"""Fast, display-free tests for the logic in charnet_studio.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image, ImageDraw
from torch.utils.data import TensorDataset

import charnet_studio as cs


class ClassAndModelTests(unittest.TestCase):
    def test_classes_match_emnist_balanced_order(self):
        self.assertEqual(cs.NUM_CLASSES, 47)
        self.assertEqual(
            "".join(cs.CHAR_CLASSES),
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt",
        )

    def test_forward_shapes_and_activations(self):
        model = cs.CharNet32()
        inputs = torch.randn(2, 1, cs.MODEL_SIZE, cs.MODEL_SIZE)

        logits, flat, hidden = model.forward_with_activations(inputs)

        self.assertEqual(tuple(logits.shape), (2, cs.NUM_CLASSES))
        self.assertEqual(tuple(flat.shape), (2, 64 * 4 * 4))
        self.assertEqual(tuple(hidden.shape), (2, cs.FEATURE_DIM))
        self.assertEqual(tuple(model(inputs).shape), (2, cs.NUM_CLASSES))


class TrainingArgumentTests(unittest.TestCase):
    def test_rejects_invalid_settings(self):
        for epochs, batch_size, lr in (
            (0, 128, 0.001),
            (-1, 128, 0.001),
            (1, 0, 0.001),
            (1, -5, 0.001),
            (1, 128, 0.0),
            (1, 128, -0.1),
            (1, 128, float("nan")),
            (1, 128, float("inf")),
            (1.5, 128, 0.001),
        ):
            with self.subTest(epochs=epochs, batch_size=batch_size, lr=lr):
                with self.assertRaises(ValueError):
                    cs.validate_training_args(epochs, batch_size, lr)

    def test_accepts_valid_settings(self):
        cs.validate_training_args(1, 1, 1e-9)
        cs.validate_training_args(15, 128, 0.001)

    def test_export_weights_follow_training_output(self):
        args = SimpleNamespace(train=False, weights=None, output="custom.pth")
        self.assertEqual(cs.resolve_export_weights(args), cs.MODEL_PATH)

        args.train = True
        self.assertEqual(cs.resolve_export_weights(args), Path("custom.pth"))

        args.weights = "explicit.pth"
        self.assertEqual(cs.resolve_export_weights(args), Path("explicit.pth"))


class PreprocessTests(unittest.TestCase):
    def test_blank_image_returns_none(self):
        blank = Image.new("L", (cs.CANVAS_SIZE, cs.CANVAS_SIZE), 0)
        self.assertIsNone(cs.preprocess_image(blank))

    def test_drawn_glyph_has_model_shape(self):
        image = Image.new("L", (cs.CANVAS_SIZE, cs.CANVAS_SIZE), 0)
        ImageDraw.Draw(image).ellipse((60, 50, 220, 230), fill=255)

        tensor = cs.preprocess_image(image)

        self.assertEqual(tuple(tensor.shape), (1, 1, cs.MODEL_SIZE, cs.MODEL_SIZE))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreater(float(tensor.max()), 1.0)
        self.assertLess(float(tensor.min()), -0.4)

    def test_preview_dimensions(self):
        tensor = torch.zeros(1, 1, cs.MODEL_SIZE, cs.MODEL_SIZE)
        preview = cs.tensor_to_preview(tensor, size=48)
        self.assertEqual(preview.size, (48, 48))
        self.assertEqual(preview.mode, "L")


class CorrectionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "corrections.pt"

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def one_hot(index):
        vector = torch.zeros(cs.FEATURE_DIM)
        vector[index] = 1.0
        return vector

    def test_save_load_and_duplicate_replacement(self):
        memory = cs.CorrectionMemory(self.path)
        memory.add(self.one_hot(0), 5)
        memory.add(self.one_hot(1), 7)
        memory.save()

        reloaded = cs.CorrectionMemory(self.path)
        self.assertEqual(reloaded.count, 2)
        self.assertEqual(reloaded.labels, [5, 7])

        reloaded.add(self.one_hot(0), 9)
        self.assertEqual(reloaded.count, 2)
        self.assertIn(9, reloaded.labels)
        self.assertNotIn(5, reloaded.labels)

    def test_blend_favours_matching_prototype(self):
        memory = cs.CorrectionMemory(self.path)
        memory.add(self.one_hot(0), 5)

        probabilities = torch.full((1, cs.NUM_CLASSES), 1.0 / cs.NUM_CLASSES)
        blended = memory.blend(probabilities, self.one_hot(0).unsqueeze(0))

        self.assertAlmostEqual(float(blended.sum()), 1.0, places=5)
        self.assertEqual(int(blended.argmax()), 5)
        self.assertGreater(float(blended[0, 5]), 0.5)

    def test_reset_removes_file(self):
        memory = cs.CorrectionMemory(self.path)
        memory.add(self.one_hot(3), 1)
        memory.save()
        self.assertTrue(self.path.exists())

        memory.reset()

        self.assertFalse(self.path.exists())
        self.assertEqual(memory.count, 0)


class CheckpointTests(unittest.TestCase):
    def test_save_state_dict_is_atomic_and_loadable(self):
        model = cs.CharNet32()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            cs.save_state_dict(model.state_dict(), path)

            self.assertTrue(path.exists())
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

            loaded = cs.load_model(torch.device("cpu"), path)
            self.assertIsNotNone(loaded)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[key]))

    def test_load_model_unwraps_wrapped_checkpoints(self):
        model = cs.CharNet32()
        state = {
            "state_dict": {
                "module." + key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrapped.pth"
            torch.save(state, path)
            loaded = cs.load_model(torch.device("cpu"), path)
            self.assertIsNotNone(loaded)


class TrainingRunTests(unittest.TestCase):
    @staticmethod
    def dataset():
        torch.manual_seed(0)
        images = torch.randn(64, 1, cs.MODEL_SIZE, cs.MODEL_SIZE)
        labels = torch.randint(0, cs.NUM_CLASSES, (64,))
        return TensorDataset(images, labels)

    def test_one_epoch_saves_done_checkpoint(self):
        dataset = self.dataset()
        events = []

        with tempfile.TemporaryDirectory() as directory:
            save_path = Path(directory) / "charnet32.pth"

            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                model, accuracy = cs.train_model(
                    torch.device("cpu"),
                    epochs=1,
                    batch_size=32,
                    lr=0.001,
                    save_path=save_path,
                    report=events.append,
                )

            self.assertTrue(save_path.exists())
            self.assertFalse(save_path.with_name(save_path.name + ".tmp").exists())
            self.assertIsInstance(model, cs.CharNet32)
            self.assertGreaterEqual(accuracy, 0.0)
            done = [event for event in events if event["type"] == "done"]
            self.assertEqual(len(done), 1)
            self.assertEqual(Path(done[0]["path"]), save_path)
            self.assertIsNotNone(cs.load_model(torch.device("cpu"), save_path))

    def _run_cancelled(self, interrupt):
        dataset = self.dataset()

        calls = 0

        def should_stop():
            nonlocal calls
            calls += 1
            if calls > 5:
                raise interrupt
            return False

        events = []

        with tempfile.TemporaryDirectory() as directory:
            save_path = Path(directory) / "charnet32.pth"
            interrupted = Path(directory) / "charnet32_stopped.pth"

            with mock.patch.object(
                cs, "build_emnist_datasets", return_value=(dataset, dataset)
            ):
                with self.assertRaises(type(interrupt)):
                    cs.train_model(
                        torch.device("cpu"),
                        epochs=2,
                        batch_size=32,
                        lr=0.001,
                        save_path=save_path,
                        report=events.append,
                        should_stop=should_stop,
                    )

            self.assertFalse(save_path.exists())
            self.assertTrue(interrupted.exists())
            self.assertIn("checkpoint", [event["type"] for event in events])
            self.assertIn("epoch", [event["type"] for event in events])

    def test_gui_cancel_after_epoch_saves_separate_checkpoint(self):
        self._run_cancelled(cs.TrainingCancelled())

    def test_keyboard_interrupt_also_saves_checkpoint(self):
        self._run_cancelled(KeyboardInterrupt())


if __name__ == "__main__":
    unittest.main()
