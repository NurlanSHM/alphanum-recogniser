"""Whole-canvas engine: segmentation, classification, locking, and text assembly."""

from __future__ import annotations

import unittest

from ink2text.recognition.decode import LockStore
from ink2text.recognition.engine import (
    Engine,
    RecognitionOptions,
    UnavailableClassifier,
)
from ink2text.recognition.personalize import CorrectionMemory

from _helpers import FakeClassifier, make_document, make_stroke


class EngineTests(unittest.TestCase):
    def test_single_character_is_locked(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "H")
        self.assertTrue(result.lines[0].characters[0].locked)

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
        document = make_document(make_stroke("a", 10, 10, 10, 90))
        classifier = FakeClassifier(
            [[("H", 0.99)]],
            [[("A", 0.99)]],
            [[("A", 0.99)]],
        )
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(document)
        second = engine.recognize(document)

        self.assertEqual(first.text, "H")
        self.assertEqual(second.text, "H")
        self.assertTrue(second.lines[0].characters[0].stale)

    def test_document_ids_isolate_locks(self):
        first_document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="first"
        )
        second_document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="second"
        )
        classifier = FakeClassifier([[("H", 0.99)]], [[("A", 0.99)]])
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(first_document)
        second = engine.recognize(second_document)

        self.assertEqual(first.text, "H")
        self.assertEqual(second.text, "A")

    def test_unavailable_classifier_warns(self):
        engine = Engine(UnavailableClassifier())
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document)

        self.assertIn("recognition model is not loaded", result.warnings)
        self.assertIn("no model candidates", " ".join(result.warnings))
        self.assertEqual(result.text, "?")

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

    def test_options_validation(self):
        with self.assertRaises(ValueError):
            RecognitionOptions(top_k=0)
        with self.assertRaises(ValueError):
            RecognitionOptions(lock_threshold=1.5)
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"unknown": True})
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"top_k": 0})

    def test_result_json_shape(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        payload = engine.recognize(document).to_json()

        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["text"], "H")
        self.assertEqual(payload["lines"][0]["characters"][0]["char"], "H")
        self.assertIn("bbox", payload["lines"][0])


if __name__ == "__main__":
    unittest.main()
