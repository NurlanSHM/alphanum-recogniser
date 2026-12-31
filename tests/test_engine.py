"""Whole-canvas engine: segmentation, classification, locking, and text assembly."""

from __future__ import annotations

import unittest

from ink2text.recognition.decode import LockStore
from ink2text.recognition.engine import (
    Engine,
    RecognitionOptions,
    UnavailableClassifier,
    _lock_key_parts,
)
from ink2text.recognition.segment import (
    DEFAULT_CHAR_GAP_RATIO,
    DEFAULT_LINE_GAP_RATIO,
    DEFAULT_SPACE_RATIO,
)
from ink2text.recognition.personalize import CorrectionMemory

from _helpers import FakeClassifier, make_document, make_polyline, make_stroke


class EngineTests(unittest.TestCase):
    def test_single_character_stays_unlocked_while_word_is_active(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "H")
        self.assertFalse(result.lines[0].characters[0].locked)

    def test_current_word_stays_unlocked_and_earlier_words_lock(self):
        first_document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
        )
        second_document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
            make_stroke("c", 10, 200, 10, 280),
        )
        classifier = FakeClassifier(
            [[("H", 0.99)], [("i", 0.98)]],
            [[("H", 0.99)], [("i", 0.98)], [("!", 0.97)]],
        )
        engine = Engine(classifier)

        first = engine.recognize(
            first_document, RecognitionOptions(stable_frames=1)
        )
        self.assertEqual(first.text, "H i")
        self.assertTrue(first.lines[0].characters[0].locked)
        self.assertFalse(first.lines[0].characters[1].locked)

        second = engine.recognize(
            second_document, RecognitionOptions(stable_frames=1)
        )
        self.assertEqual(second.text, "H i\n!")
        self.assertTrue(second.lines[0].characters[0].locked)
        self.assertTrue(second.lines[0].characters[1].locked)
        self.assertFalse(second.lines[1].characters[0].locked)

    def test_space_and_line_breaks(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
            make_stroke("c", 10, 200, 10, 280),
        )
        engine = Engine(FakeClassifier([[("H", 0.99)], [("i", 0.98)], [("!", 0.97)]]))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "H i\n!")

    def test_locked_character_survives_new_evidence(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
        )
        classifier = FakeClassifier(
            [[("H", 0.99)], [("i", 0.98)]],
            [[("A", 0.99)], [("i", 0.98)]],
            [[("A", 0.99)], [("i", 0.98)]],
        )
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(document)
        second = engine.recognize(document)

        self.assertEqual(first.text, "H i")
        self.assertTrue(first.lines[0].characters[0].locked)
        self.assertEqual(second.text, "H i")
        self.assertTrue(second.lines[0].characters[0].stale)

    def test_document_ids_isolate_locks(self):
        first_document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
            document_id="first",
        )
        second_document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
            document_id="second",
        )
        classifier = FakeClassifier(
            [[("H", 0.99)], [("i", 0.98)]],
            [[("A", 0.99)], [("i", 0.98)]],
        )
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(first_document)
        second = engine.recognize(second_document)

        self.assertEqual(first.text, "H i")
        self.assertEqual(first.lines[0].characters[0].char, "H")
        self.assertEqual(second.text, "A i")
        self.assertEqual(second.lines[0].characters[0].char, "A")
        self.assertFalse(second.lines[0].characters[0].stale)

    def test_unavailable_classifier_warns(self):
        engine = Engine(UnavailableClassifier())
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document)

        self.assertIn("recognition model is not loaded", result.warnings)
        self.assertIn("no model candidates", " ".join(result.warnings))
        self.assertEqual(result.text, "?")

    def test_short_classifier_response_raises_and_empty_crop_batch_skips_model(self):
        class ShortClassifier:
            available = True
            calls = 0

            def predict(self, images):
                self.calls += 1
                return []

        classifier = ShortClassifier()
        engine = Engine(classifier)
        self.assertEqual(engine._predict([]), [])
        self.assertEqual(classifier.calls, 0)
        document = make_document(make_stroke("a", 10, 10, 10, 90))
        with self.assertRaisesRegex(RuntimeError, "classifier returned 0 results for 1 crops"):
            engine.recognize(document)

    def test_manual_override_locks_and_releases(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-1"
        )
        classifier = FakeClassifier([[("O", 0.99)]], [[("O", 0.99)]], [[("O", 0.99)]])
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=2))

        engine.lock_character("doc-1", "c:a", "0")
        first = engine.recognize(document)
        second = engine.recognize(document)

        self.assertEqual(first.text, "0")
        self.assertTrue(first.lines[0].characters[0].locked)
        self.assertFalse(first.lines[0].characters[0].stale)
        self.assertEqual(second.text, "0")
        self.assertFalse(second.lines[0].characters[0].stale)

        engine.unlock_character("doc-1", "c:a")
        third = engine.recognize(document)
        self.assertEqual(third.text, "O")
        self.assertFalse(third.lines[0].characters[0].locked)

    def test_manual_override_is_scoped_by_document_id(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-2"
        )
        engine = Engine(
            FakeClassifier([[("O", 0.99)]]),
            lock_store=LockStore(threshold=0.95, stable_frames=1),
        )
        engine.lock_character("doc-1", "c:a", "0")

        result = engine.recognize(document)

        self.assertEqual(result.text, "O")
        self.assertNotEqual(result.text, "0")

    def test_manual_lock_validates_characters(self):
        engine = Engine(FakeClassifier())
        with self.assertRaises(ValueError):
            engine.lock_character("doc", "c:a", " ")
        with self.assertRaises(ValueError):
            engine.lock_character("doc", "", "A")
        with self.assertRaises(ValueError):
            engine.unlock_character("doc", "")

    def test_manual_lock_learns_correction_for_later_documents(self):
        classifier = FakeClassifier(
            [[("O", 0.99)]],
            [[("O", 0.55), ("Q", 0.20)]],
            [[("O", 0.55), ("Q", 0.20)]],
        )
        corrections = CorrectionMemory()
        engine = Engine(classifier, corrections=corrections, lock_store=LockStore(stable_frames=2))
        first = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-1")
        later = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-2")
        third = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-3")

        self.assertEqual(engine.recognize(first).text, "O")
        engine.lock_character("doc-1", "c:a", "0")

        self.assertEqual(engine.correction_stats()["count"], 1)
        remembered = engine.recognize(later)
        self.assertEqual(remembered.text, "0")
        self.assertGreater(remembered.lines[0].characters[0].confidence, 0.9)

        engine.unlock_character("doc-1", "c:a")
        self.assertEqual(engine.correction_stats()["count"], 0)
        self.assertEqual(engine.recognize(third).text, "O")

    def test_lock_without_prior_crop_does_not_learn(self):
        engine = Engine(FakeClassifier([[("O", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-1")

        engine.lock_character("doc-1", "c:a", "0")

        self.assertEqual(engine.correction_stats()["count"], 0)
        self.assertEqual(engine.recognize(document).text, "0")

    def test_clear_corrections_forgets_learning_but_keeps_locks(self):
        classifier = FakeClassifier(
            [[("O", 0.99)]],
            [[("O", 0.55), ("Q", 0.20)]],
            [[("O", 0.55), ("Q", 0.20)]],
        )
        engine = Engine(classifier, corrections=CorrectionMemory())
        document = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-1")
        later = make_document(make_stroke("a", 10, 10, 10, 90), document_id="doc-2")
        engine.recognize(document)
        engine.lock_character("doc-1", "c:a", "0")
        self.assertEqual(engine.correction_stats()["count"], 1)

        engine.clear_corrections()
        self.assertEqual(engine.correction_stats(), {"count": 0, "characters": []})
        self.assertEqual(engine.recognize(document).text, "0")
        self.assertEqual(engine.recognize(later).text, "O")

    def test_lock_keys_escape_delimiters_without_collisions(self):
        self.assertEqual(_lock_key_parts("doc-1", "c:a"), "doc-1:c:a")
        self.assertEqual(
            _lock_key_parts("doc-1", "c:h-hump,h-stem"),
            "doc-1:c:h-hump,h-stem",
        )
        self.assertEqual(_lock_key_parts("", "c:a"), "c:a")
        self.assertNotEqual(
            _lock_key_parts("a", "c:b:c:d"),
            _lock_key_parts("a:c:b", "c:d"),
        )
        self.assertEqual(
            _lock_key_parts("a", "c:b:c:d"),
            "a:c:b%3Ac%3Ad",
        )
        self.assertEqual(
            _lock_key_parts("a:c:b", "c:d"),
            "a%3Ac%3Ab:c:d",
        )
        self.assertNotEqual(
            _lock_key_parts("", "c:x"),
            _lock_key_parts("c", "x"),
        )
        self.assertNotEqual(
            _lock_key_parts("a%3Ab", "c:x"),
            _lock_key_parts("a:b", "c:x"),
        )

    def test_lock_key_parts_validates_document_and_character_identifiers(self):
        for document_id, character_id in (
            (None, "c:a"),
            (1, "c:a"),
            ("doc", ""),
            ("doc", None),
        ):
            with self.subTest(document_id=document_id, character_id=character_id):
                with self.assertRaises(ValueError):
                    _lock_key_parts(document_id, character_id)
        self.assertEqual(_lock_key_parts("", "a:b"), "x:a%3Ab")

    def test_options_validation(self):
        with self.assertRaises(ValueError):
            RecognitionOptions(top_k=0)
        with self.assertRaises(ValueError):
            RecognitionOptions(lock_threshold=1.5)
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"unknown": True})
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"top_k": 0})

    def test_direct_options_reject_wrong_types_and_non_finite_values(self):
        invalid = [
            {"top_k": True},
            {"top_k": 5.0},
            {"top_k": "5"},
            {"lock_threshold": True},
            {"lock_threshold": "0.9"},
            {"lock_threshold": float("nan")},
            {"lock_threshold": float("inf")},
            {"stable_frames": True},
            {"stable_frames": 2.0},
            {"stable_frames": "2"},
            {"space_ratio": True},
            {"space_ratio": "0.6"},
            {"char_gap_ratio": float("nan")},
            {"line_gap_ratio": float("inf")},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RecognitionOptions(**kwargs)

        options = RecognitionOptions(
            top_k=1,
            lock_threshold=1,
            stable_frames=10,
            space_ratio=2,
            char_gap_ratio=0,
            line_gap_ratio=1,
        )
        self.assertEqual(options.top_k, 1)

    def test_default_options_match_segmentation_defaults(self):
        options = RecognitionOptions()
        self.assertEqual(options.space_ratio, DEFAULT_SPACE_RATIO)
        self.assertEqual(options.char_gap_ratio, DEFAULT_CHAR_GAP_RATIO)
        self.assertEqual(options.line_gap_ratio, DEFAULT_LINE_GAP_RATIO)

    def test_options_accept_boundaries_and_from_dict_defaults_and_errors(self):
        self.assertEqual(RecognitionOptions.from_dict(None), RecognitionOptions())
        options = RecognitionOptions.from_dict(
            {
                "top_k": 20,
                "lock_threshold": 1.0,
                "stable_frames": 10,
                "context": False,
                "space_ratio": 2.0,
                "char_gap_ratio": 0.0,
                "line_gap_ratio": 1.0,
            }
        )
        self.assertEqual(options.top_k, 20)
        self.assertEqual(options.stable_frames, 10)
        self.assertFalse(options.context)
        self.assertEqual(options.space_ratio, 2.0)

        with self.assertRaisesRegex(ValueError, "top_k must be between 1 and 20"):
            RecognitionOptions(top_k=21)
        with self.assertRaisesRegex(ValueError, "stable_frames must be between 1 and 10"):
            RecognitionOptions(stable_frames=11)
        for payload in ([], "options", {"top_k": 21}, {"context": 1}, {"top_k": "5"}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    RecognitionOptions.from_dict(payload)
        with self.assertRaisesRegex(ValueError, "prediction_cache_size"):
            Engine(FakeClassifier(), prediction_cache_size=-1)

    def test_crop_prediction_cache_reuses_unchanged_characters(self):
        classifier = FakeClassifier([[("H", 0.99)]], [[("i", 0.98)]])
        classifier.cache_predictions = True
        engine = Engine(classifier, prediction_cache_size=8)
        first = make_document(make_stroke("a", 10, 10, 10, 90))
        second = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 120, 90),
        )

        result = engine.recognize(first, RecognitionOptions(stable_frames=1))
        self.assertEqual(result.text, "H")
        self.assertEqual(classifier.image_counts, [1])

        repeated = engine.recognize(first, RecognitionOptions(stable_frames=1))
        self.assertEqual(repeated.text, "H")
        self.assertEqual(classifier.image_counts, [1])

        extended = engine.recognize(second, RecognitionOptions(stable_frames=1))
        self.assertEqual(extended.text, "H i")
        self.assertEqual(classifier.calls, 2)
        self.assertEqual(classifier.image_counts, [1, 1])

    def test_prediction_cache_is_opt_in_and_bounded(self):
        plain = FakeClassifier([[("H", 0.99)]], [[("A", 0.99)]])
        document = make_document(make_stroke("a", 10, 10, 10, 90))
        engine = Engine(plain, lock_store=LockStore(stable_frames=10))

        self.assertEqual(engine.recognize(document).text, "H")
        self.assertEqual(engine.recognize(document).text, "A")
        self.assertEqual(plain.calls, 2)

        classifier = FakeClassifier(
            [[("H", 0.99)]],
            [[("i", 0.98)]],
            [[("!", 0.97)]],
        )
        classifier.cache_predictions = True
        bounded = Engine(
            classifier,
            lock_store=LockStore(stable_frames=10),
            prediction_cache_size=1,
        )
        first = make_document(make_stroke("a", 10, 10, 10, 90))
        second = make_document(make_stroke("b", 100, 10, 100, 50))
        third = make_document(make_stroke("c", 200, 10, 230, 90))

        self.assertEqual(bounded.recognize(first).text, "H")
        self.assertEqual(bounded.recognize(second).text, "i")
        self.assertEqual(bounded.recognize(third).text, "!")
        self.assertEqual(bounded.recognize(first).text, "!")
        self.assertEqual(classifier.image_counts, [1, 1, 1, 1])

        disabled = FakeClassifier([[("H", 0.99)]], [[("A", 0.99)]])
        disabled.cache_predictions = True
        engine = Engine(
            disabled,
            lock_store=LockStore(stable_frames=10),
            prediction_cache_size=0,
        )
        self.assertEqual(engine.recognize(document).text, "H")
        self.assertEqual(engine.recognize(document).text, "A")
        self.assertEqual(disabled.calls, 2)

    def test_prediction_cache_accepts_more_crops_than_its_capacity(self):
        classifier = FakeClassifier(
            [[("H", 0.99)], [("i", 0.98)]],
            [[("H", 0.99)]],
        )
        classifier.cache_predictions = True
        engine = Engine(classifier, prediction_cache_size=1)
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 120, 90),
        )

        first = engine.recognize(document, RecognitionOptions(stable_frames=1))
        self.assertEqual(first.text, "H i")
        self.assertEqual(classifier.image_counts, [2])

        repeated = engine.recognize(document, RecognitionOptions(stable_frames=1))
        self.assertEqual(repeated.text, "H i")
        self.assertEqual(classifier.image_counts, [2, 1])

    def test_prediction_cache_deduplicates_identical_crops_in_one_request(self):
        from PIL import Image

        classifier = FakeClassifier([[("H", 0.99)]])
        classifier.cache_predictions = True
        engine = Engine(classifier, prediction_cache_size=1)
        crop = Image.new("L", (64, 64), 0)

        first, second = engine._predict([crop, crop])

        self.assertEqual(first, [("H", 0.99)])
        self.assertEqual(second, [("H", 0.99)])
        self.assertEqual(classifier.calls, 1)
        self.assertEqual(classifier.image_counts, [1])

    def test_prediction_cache_tracks_a_replaced_classifier(self):
        first = FakeClassifier([[("H", 0.99)]])
        first.cache_predictions = True
        replacement = FakeClassifier([[("A", 0.99)]])
        replacement.cache_predictions = True
        engine = Engine(first)
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        self.assertEqual(engine.recognize(document).text, "H")
        engine.classifier = replacement
        self.assertEqual(engine.recognize(document).text, "A")

    def test_result_json_shape(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        payload = engine.recognize(document).to_json()

        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["text"], "H")
        self.assertEqual(payload["lines"][0]["characters"][0]["char"], "H")
        self.assertIn("bbox", payload["lines"][0])

    def test_case_alternative_outside_top_k_is_preserved_for_geometry(self):
        short = make_stroke("c", 10, 52, 10, 90)
        tall = make_stroke("l", 50, 10, 50, 90)
        document = make_document(short, tall)
        classifier = FakeClassifier(
            [
                [
                    ("C", 0.55),
                    ("X", 0.54),
                    ("Y", 0.53),
                    ("Z", 0.52),
                    ("Q", 0.51),
                    ("c", 0.50),
                ],
                [("l", 0.99)],
            ]
        )
        engine = Engine(classifier)

        result = engine.recognize(
            document, RecognitionOptions(top_k=5, stable_frames=1)
        )

        self.assertEqual(result.text, "cl")
        first = result.lines[0].characters[0]
        self.assertEqual(first.char, "c")
        self.assertEqual(first.candidates[0][0], "C")
        self.assertIn(("c", 0.50), first.candidates[5:])
        self.assertAlmostEqual(first.confidence, 0.50)

    def test_lookalike_digit_outside_top_k_is_preserved_for_geometry(self):
        short = make_stroke("z", 10, 52, 10, 90)
        tall = make_stroke("l", 50, 10, 50, 90)
        document = make_document(short, tall)
        classifier = FakeClassifier(
            [
                [("Z", 0.55), ("2", 0.05)],
                [("l", 0.99)],
            ]
        )
        engine = Engine(classifier)

        result = engine.recognize(
            document, RecognitionOptions(top_k=1, stable_frames=1)
        )

        self.assertEqual(result.text, "2l")
        first = result.lines[0].characters[0]
        self.assertEqual(first.char, "2")
        self.assertEqual(first.candidates[0][0], "Z")
        self.assertEqual(first.candidates[1], ("2", 0.05))
        self.assertAlmostEqual(first.confidence, 0.05)

    def test_line_geometry_resolves_case_without_touching_confidence(self):
        short = make_stroke("c", 10, 52, 10, 90)
        tall = make_stroke("l", 50, 10, 50, 90)
        document = make_document(short, tall)
        classifier = FakeClassifier(
            [[("C", 0.55), ("c", 0.50)], [("l", 0.99)]],
            [[("C", 0.55), ("c", 0.50)], [("l", 0.99)]],
        )
        engine = Engine(classifier)

        shaped = engine.recognize(document, RecognitionOptions(stable_frames=1))
        self.assertEqual(shaped.text, "cl")
        self.assertEqual(shaped.lines[0].characters[0].confidence, 0.50)
        self.assertEqual(
            shaped.lines[0].characters[0].candidates[0][0],
            "C",
        )

        plain = engine.recognize(
            document,
            RecognitionOptions(context=False, stable_frames=1),
        )
        self.assertEqual(plain.text, "Cl")


    @staticmethod
    def _word_with_dot():
        return make_document(
            make_polyline(
                "o",
                [
                    (10, 62), (17, 47), (26, 44), (34, 54),
                    (32, 74), (20, 85), (7, 76), (10, 62),
                ],
            ),
            make_stroke("dot", 45, 86, 45, 86),
        )

    def test_punctuation_rescue_uses_raw_probability_and_keeps_locks_open(self):
        document = self._word_with_dot()
        raw_dot = [
            ("x", 0.50), ("H", 0.30), ("N", 0.10),
            ("m", 0.05), ("k", 0.03), (".", 0.01), (",", 0.005),
        ]
        classifier = FakeClassifier([[("o", 0.99)], raw_dot])
        engine = Engine(classifier)

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "o.")
        dot = result.lines[0].characters[1]
        self.assertEqual(dot.char, ".")
        self.assertAlmostEqual(dot.confidence, 0.01)
        self.assertEqual(dot.candidates[0], ("x", 0.50))
        self.assertIn((".", 0.01), dot.candidates[5:])
        self.assertFalse(dot.locked)

    def test_context_false_disables_punctuation_rescue(self):
        document = self._word_with_dot()
        raw_dot = [
            ("x", 0.50), ("H", 0.30), ("N", 0.10),
            ("m", 0.05), ("k", 0.03), (".", 0.01),
        ]
        classifier = FakeClassifier([[("o", 0.99)], raw_dot])
        engine = Engine(classifier)

        result = engine.recognize(
            document, RecognitionOptions(context=False, stable_frames=1)
        )

        self.assertEqual(result.text, "ox")
        self.assertNotIn(".", [char for char, _ in result.lines[0].characters[1].candidates])

    def test_punctuation_rescue_never_fabricates_missing_raw_target(self):
        document = self._word_with_dot()
        raw_dot = [
            ("x", 0.50), ("H", 0.30), ("N", 0.10),
            ("m", 0.05), ("k", 0.03),
        ]
        engine = Engine(FakeClassifier([[("o", 0.99)], raw_dot]))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "ox")
        self.assertNotIn(".", [char for char, _ in result.lines[0].characters[1].candidates])

    def test_quote_pair_rescue_recovers_double_quote_from_raw_support(self):
        document = make_document(
            make_stroke("q1", 60, 20, 60, 40, width=6),
            make_stroke("q2", 74, 20, 74, 40, width=6),
        )
        classifier = FakeClassifier(
            [
                [
                    ("H", 0.50), ("N", 0.30), ("W", 0.10),
                    ("]", 0.05), ('"', 0.02),
                ]
            ]
        )
        engine = Engine(classifier)

        result = engine.recognize(
            document, RecognitionOptions(top_k=2, stable_frames=1)
        )

        self.assertEqual(result.text, '"')
        quote = result.lines[0].characters[0]
        self.assertEqual(quote.char, '"')
        self.assertAlmostEqual(quote.confidence, 0.02)
        self.assertEqual(quote.candidates[0], ("H", 0.50))
        self.assertIn(('"', 0.02), quote.candidates[2:])


if __name__ == "__main__":
    unittest.main()
