"""Synthetic printable-ASCII glyph dataset tests."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from ink2text.inknet import synthetic as synth
from ink2text.recognition.charset import CLASSES, INDEX, SPACE


class SyntheticCharsetTests(unittest.TestCase):
    def test_classes_cover_every_non_space_printable_ascii(self) -> None:
        self.assertEqual(len(synth.SYNTHETIC_CLASSES), 94)
        self.assertNotIn(SPACE, synth.SYNTHETIC_CLASSES)
        self.assertEqual(
            set(synth.SYNTHETIC_CLASSES), set(CLASSES) - {SPACE}
        )
        for char in synth.SYNTHETIC_CLASSES:
            self.assertEqual(CLASSES[INDEX[char]], char)

    def test_available_fonts_filters_missing_and_dedupes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "not-a-real-font.ttf"
            fake.write_bytes(b"placeholder")
            fonts = synth.available_fonts(
                [
                    fake,
                    fake,
                    Path(directory) / "missing.ttf",
                ]
            )
        self.assertEqual(fonts.count(str(fake)), 1)
        self.assertNotIn(str(Path(directory) / "missing.ttf"), fonts)

    def test_default_candidates_cover_multiple_styles(self) -> None:
        candidates = synth.DEFAULT_FONT_CANDIDATES
        self.assertEqual(len(candidates), len(set(candidates)))
        self.assertGreaterEqual(len(candidates), 30)
        self.assertTrue(any("Noteworthy" in path for path in candidates))
        self.assertTrue(any("Bradley Hand" in path for path in candidates))
        self.assertTrue(any("DejaVuSans.ttf" in path for path in candidates))

    def test_default_synthetic_sample_budget_is_scaled(self) -> None:
        self.assertEqual(synth.DEFAULT_SYNTHETIC_SAMPLES, 120_000)

    def test_available_fonts_rejects_invalid_collections(self) -> None:
        for invalid in ("font.ttf", b"font.ttf", 3, [123], ["ok.ttf", None]):
            with self.subTest(extra=invalid):
                with self.assertRaises(ValueError):
                    synth.available_fonts(invalid)


class SyntheticRenderTests(unittest.TestCase):
    def test_every_printable_class_renders_ink(self) -> None:
        for char in synth.SYNTHETIC_CLASSES:
            with self.subTest(char=char):
                image = synth.render_glyph(char)
                self.assertEqual(image.mode, "L")
                self.assertEqual(image.size, (64, 64))

                values = np.asarray(image, dtype=np.float64)
                self.assertGreater(float(values.max()), 128)
                ys, xs = np.nonzero(values)
                self.assertGreaterEqual(int(xs.min()), 0)
                self.assertLessEqual(int(xs.max()), 63)
                self.assertGreaterEqual(int(ys.min()), 0)
                self.assertLessEqual(int(ys.max()), 63)
                width = int(xs.max()) - int(xs.min()) + 1
                height = int(ys.max()) - int(ys.min()) + 1
                self.assertTrue(max(width, height) >= 50, (width, height))

    def test_raw_glyph_is_centred_and_can_vary_weight(self) -> None:
        light = synth.render_raw_glyph("A", font_size=64, stroke_width=0)
        bold = synth.render_raw_glyph("A", font_size=64, stroke_width=1)
        self.assertEqual(light.size, (synth.SYNTHETIC_CANVAS,) * 2)
        self.assertGreater(np.asarray(bold).sum(), np.asarray(light).sum())

        raw = synth.render_raw_glyph("g", font_size=72)
        ys, xs = np.nonzero(np.asarray(raw))
        self.assertAlmostEqual(
            (int(xs.min()) + int(xs.max())) / 2.0, raw.width / 2.0, delta=8
        )
        self.assertAlmostEqual(
            (int(ys.min()) + int(ys.max())) / 2.0, raw.height / 2.0, delta=8
        )

    def test_render_validates_inputs(self) -> None:
        for char in ("", " ", "AB", "é", "\n", 1, None):
            with self.subTest(char=char):
                with self.assertRaises(ValueError):
                    synth.render_raw_glyph(char)
        with self.assertRaises(ValueError):
            synth.render_raw_glyph("A", font_size=4)
        with self.assertRaises(ValueError):
            synth.render_raw_glyph("A", stroke_width=-1)
        with self.assertRaises(ValueError):
            synth.render_raw_glyph("A", font_size=32, canvas_size=24)
        for kwargs in (
            {"font_size": 64.0},
            {"font_size": True},
            {"stroke_width": 1.5},
            {"stroke_width": True},
            {"canvas_size": 112.5},
            {"font_path": 123},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    synth.render_raw_glyph("A", **kwargs)

    def test_unreadable_font_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "broken.ttf"
            fake.write_bytes(b"not a font")
            image = synth.render_glyph("?", font_path=str(fake))
            path_image = synth.render_glyph("?", font_path=fake)
        self.assertIsNotNone(image.getbbox())
        self.assertEqual(image.tobytes(), path_image.tobytes())

    def test_render_canvas_accepts_exact_minimum_and_rejects_smaller(self) -> None:
        image = synth.render_raw_glyph("A", font_size=8, canvas_size=16)
        self.assertEqual(image.size, (16, 16))
        self.assertIsNotNone(image.getbbox())
        with self.assertRaisesRegex(ValueError, "canvas_size"):
            synth.render_raw_glyph("A", font_size=8, canvas_size=15)

    def test_dataset_deduplicates_explicit_font_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fallback.ttf"
            fake.write_bytes(b"not a font")
            dataset = synth.SyntheticAscii(
                4,
                train=False,
                augment=True,
                fonts=[str(fake), fake],
            )
            image, target = dataset[0]
        self.assertEqual(dataset.fonts.count(str(fake)), 1)
        self.assertFalse(dataset.augment)
        self.assertEqual(image.shape, (1, 64, 64))
        self.assertIn(CLASSES[target], synth.SYNTHETIC_CLASSES)


class SyntheticDatasetTests(unittest.TestCase):
    def test_default_order_supervises_every_synthetic_class(self) -> None:
        dataset = synth.SyntheticAscii(synth.DEFAULT_SYNTHETIC_SAMPLES)
        counts = Counter(
            INDEX[dataset.char_at(index)]
            for index in range(synth.DEFAULT_SYNTHETIC_SAMPLES)
        )

        expected = {INDEX[char] for char in synth.SYNTHETIC_CLASSES}
        self.assertEqual(set(counts), expected)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_balanced_deterministic_and_normalised(self) -> None:
        dataset = synth.SyntheticAscii(188, train=True, augment=True, seed=5)
        self.assertEqual(len(dataset), 188)

        labels: list[int] = []
        for index in range(len(dataset)):
            image, target = dataset[index]
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(tuple(image.shape), (1, 64, 64))
            self.assertEqual(image.dtype, np.float32)
            labels.append(target)
        self.assertEqual(
            Counter(labels),
            Counter({INDEX[char]: 2 for char in synth.SYNTHETIC_CLASSES}),
        )

        again = synth.SyntheticAscii(188, train=True, augment=True, seed=5)
        first_image, first_target = dataset[7]
        second_image, second_target = again[7]
        self.assertEqual(first_target, second_target)
        self.assertTrue(np.array_equal(first_image, second_image))
        self.assertGreater(float(first_image.max()), 0.5)

        # Negative indices follow Python sequence semantics.
        self.assertEqual(dataset[-1][1], dataset[187][1])

    def test_eval_dataset_is_not_augmented_or_seed_varied(self) -> None:
        dataset = synth.SyntheticAscii(
            10, train=False, augment=True, seed=3, classes=("0", "!", "~")
        )
        self.assertFalse(dataset.augment)
        other = synth.SyntheticAscii(
            10, train=False, augment=True, seed=4, classes=("0", "!", "~")
        )
        self.assertEqual(len(other), 10)
        counts = Counter(dataset[i][1] for i in range(10))
        self.assertEqual(sorted(counts.values()), [3, 3, 4])
        self.assertEqual(
            set(counts), {INDEX["0"], INDEX["!"], INDEX["~"]}
        )

    def test_dataset_validates_arguments(self) -> None:
        with self.assertRaises(ValueError):
            synth.SyntheticAscii(0)
        with self.assertRaises(ValueError):
            synth.SyntheticAscii(2, classes=())
        with self.assertRaises(ValueError):
            synth.SyntheticAscii(2, classes=("A", "A"))
        for invalid in (" ", "é", "AB", "", 1, None):
            with self.subTest(char=invalid):
                with self.assertRaises(ValueError):
                    synth.SyntheticAscii(2, classes=(invalid,))

        for bad_length in (1.5, 2.0, True, False, "2", None):
            with self.subTest(length=bad_length):
                with self.assertRaises(ValueError):
                    synth.SyntheticAscii(bad_length)
        for bad_seed in (1.5, 0.0, True, "0", None):
            with self.subTest(seed=bad_seed):
                with self.assertRaises(ValueError):
                    synth.SyntheticAscii(2, seed=bad_seed)
        for bad_classes in ("AB", "A", b"A", (["A"],), {"A"}, 7):
            with self.subTest(classes=bad_classes):
                with self.assertRaises(ValueError):
                    synth.SyntheticAscii(2, classes=bad_classes)
        for bad_fonts in ("font.ttf", b"font.ttf", ["ok.ttf", 4], 7):
            with self.subTest(fonts=bad_fonts):
                with self.assertRaises(ValueError):
                    synth.SyntheticAscii(2, fonts=bad_fonts)

        dataset = synth.SyntheticAscii(3, train=False, augment=False)
        with self.assertRaises(IndexError):
            _ = dataset[3]


if __name__ == "__main__":
    unittest.main()
