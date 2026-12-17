"""Candidate normalisation, context decoding, and confidence locking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ink2text.recognition.decode import (
    ContextModel,
    LockStore,
    decode,
    load_context,
    normalize_candidates,
)


class DecodeTests(unittest.TestCase):
    def test_normalize_filters_and_deduplicates(self):
        candidates = normalize_candidates(
            [("O", 0.6), ("0", 0.4), (" ", 0.99), ("O", 0.7), ("!", 0.2)],
            top_k=3,
        )

        self.assertEqual(candidates, [("O", 0.7), ("0", 0.4), ("!", 0.2)])

    def test_digit_context_prefers_zero(self):
        candidates = [
            [("O", 0.6), ("0", 0.4)],
            [("1", 0.99)],
        ]
        result = decode(candidates, context=ContextModel())

        self.assertEqual(result, ["0", "1"])

    def test_word_context_prefers_dictionary(self):
        candidates = [
            [("e", 0.55), ("c", 0.5)],
            [("a", 0.9)],
            [("t", 0.9)],
        ]
        result = decode(candidates, context=ContextModel(frozenset({"cat"})))

        self.assertEqual(result, ["c", "a", "t"])

    def test_load_context_derives_trigrams_from_words(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "words.txt"
            path.write_text("the\ntheir\nthem\n", encoding="utf-8")
            context = load_context(path)

        self.assertIn("the", context.trigrams)
        self.assertGreater(context.trigrams["the"], 0)
        candidates = [
            [("t", 0.99)],
            [("h", 0.99)],
            [("e", 0.60), ("a", 0.60)],
            [("x", 0.99)],
        ]
        result = decode(candidates, context=context)

        self.assertEqual(result, ["t", "h", "e", "x"])

    def test_bundled_context_loads_words_and_trigrams(self):
        context = load_context()

        self.assertIn("the", context.words)
        self.assertGreater(context.trigrams["the"], 0)

    def test_trigram_context_ignores_case_and_token_boundaries(self):
        context = ContextModel(trigrams={"the": 0.5})

        self.assertEqual(context.score_sequence(list("THE")), 0.5)
        self.assertEqual(
            context.score_sequence(["t", "h", "e"], spaces_before=[False, False, True]),
            0.0,
        )

    def test_class_prior_respects_token_boundaries(self):
        context = ContextModel(class_penalty=0.5)

        self.assertEqual(context.score_sequence(list("A1")), -0.5)
        self.assertEqual(
            context.score_sequence(["A", "1"], spaces_before=[False, True]),
            0.0,
        )

    def test_case_prior_prefers_consistent_case(self):
        context = ContextModel(case_penalty=0.5)

        self.assertEqual(context.score_sequence(list("Hello")), 0.0)
        self.assertEqual(context.score_sequence(list("hello")), 0.0)
        self.assertEqual(context.score_sequence(list("HEllo")), -0.5)
        self.assertEqual(context.score_sequence(list("heLLo")), -1.0)
        self.assertEqual(
            context.score_sequence(["a", "B"], spaces_before=[False, True]),
            0.0,
        )

    def test_case_prior_separates_confusable_l_and_I(self):
        candidates = [
            [("h", 0.99)],
            [("e", 0.99)],
            [("I", 0.55), ("l", 0.50)],
            [("l", 0.99)],
            [("o", 0.99)],
        ]
        result = decode(candidates, context=ContextModel(case_penalty=0.5))

        self.assertEqual(result, ["h", "e", "l", "l", "o"])

    def test_decode_scores_each_expansion_once(self):
        class CountingContext:
            def __init__(self) -> None:
                self.calls = 0

            def score_sequence(
                self, chars: list[str], spaces_before: list[bool] | None = None
            ) -> float:
                self.calls += 1
                return 0.0

        context = CountingContext()
        result = decode(
            [[("A", 0.9), ("B", 0.1)], [("C", 0.8)]],
            context=context,  # type: ignore[arg-type]
        )

        self.assertEqual(result, ["A", "C"])
        self.assertEqual(context.calls, 4)

    def test_locked_candidate_is_forced(self):
        result = decode([[("O", 0.99)]], locked={0: "0"})

        self.assertEqual(result, ["0"])

    def test_lock_store_locks_then_reports_stale(self):
        store = LockStore(threshold=0.95, stable_frames=2)

        self.assertEqual(store.observe("c1", "H", 0.99), ("H", False, False))
        self.assertEqual(store.observe("c1", "H", 0.99), ("H", True, False))
        self.assertEqual(store.locked_char("c1"), "H")

        char, locked, stale = store.observe(
            "c1", "H", 0.0, evidence_char="A", evidence_confidence=0.99
        )
        self.assertEqual(char, "H")
        self.assertTrue(locked)
        self.assertTrue(stale)

        store.release("c1")
        self.assertFalse(store.is_locked("c1"))

    def test_lock_store_requires_stability(self):
        store = LockStore(threshold=0.95, stable_frames=2)

        store.observe("c1", "H", 0.99)
        store.observe("c1", "A", 0.99)
        _, locked, _ = store.observe("c1", "A", 0.99)

        self.assertTrue(locked)

    def test_lock_store_threshold(self):
        store = LockStore(threshold=0.95, stable_frames=1)

        _, locked, _ = store.observe("c1", "H", 0.94)

        self.assertFalse(locked)

    def test_manual_lock_overrides_model_and_is_never_stale(self):
        store = LockStore(threshold=0.95, stable_frames=2)

        store.force_lock("c1", "0")

        self.assertEqual(store.locked_char("c1"), "0")
        self.assertTrue(store.is_locked("c1"))
        self.assertEqual(
            store.observe("c1", "O", 0.0, evidence_char="O", evidence_confidence=0.99),
            ("0", True, False),
        )
        self.assertEqual(store.snapshot()["c1"]["manual"], True)

        store.release("c1")
        self.assertFalse(store.is_locked("c1"))

    def test_manual_lock_rejects_unpredictable_chars_and_blank_ids(self):
        store = LockStore()
        for char_id, char in [("", "A"), ("c1", " "), ("c1", "\n"), ("c1", "AB"), ("c1", "")]:
            with self.subTest(char_id=char_id, char=char):
                with self.assertRaises(ValueError):
                    store.force_lock(char_id, char)


if __name__ == "__main__":
    unittest.main()
