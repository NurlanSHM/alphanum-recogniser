"""Candidate normalisation, context decoding, and confidence locking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ink2text.recognition.decode import (
    ContextModel,
    LockStore,
    ascii_swapcase,
    decode,
    load_context,
    normalize_candidates,
    preserve_case_alternatives,
    preserve_lookalike_alternatives,
    rescue_candidates,
)
from ink2text.recognition.geometry import (
    DIGIT_SHORT_PENALTY,
    DIGIT_WEAK_SHORT_PENALTY,
    LOWER_DOT_BONUS,
    LOWER_DOT_COMMA_BONUS,
    LOWER_MARK_COMMA_BONUS,
    LOWER_MARK_DOT_BONUS,
    LOWERCASE_SHORT_BONUS,
    LOWERCASE_TALL_PENALTY,
    LOWERCASE_WEAK_SHORT_BONUS,
    STRONG_SHORT_RATIO,
    TINY_RATIO,
    SHORT_RATIO,
    STANDALONE_DOT_BONUS,
    STANDALONE_DOT_COMMA_BONUS,
    TALL_RATIO,
    UPPER_TICK_BONUS,
    UPPERCASE_SHORT_PENALTY,
    UPPERCASE_WEAK_SHORT_PENALTY,
    PunctuationHint,
    geometry_adjustments,
    merge_adjustments,
    punctuation_hints,
)
from ink2text.recognition.segment import segment
from ink2text.recognition.strokes import BBox

from _helpers import make_document, make_polyline, make_stroke


class DecodeTests(unittest.TestCase):
    def test_normalize_filters_and_deduplicates(self):
        candidates = normalize_candidates(
            [("O", 0.6), ("0", 0.4), (" ", 0.99), ("O", 0.7), ("!", 0.2)],
            top_k=3,
        )

        self.assertEqual(candidates, [("O", 0.7), ("0", 0.4), ("!", 0.2)])

    def test_normalize_accepts_mapping_rows_and_drops_malformed_values(self):
        raw = [
            {"char": "A", "confidence": 0.4},
            {"char": "B", "confidence": 1.7},
            {"char": "C", "confidence": 0.9},
            {"char": "C", "confidence": 0.2},
            ["D", 0.3],
            ("E", 0.8, "ignored-extra-element"),
            ("F",),
            ("AB", 0.95),
            (" ", 0.99),
            ("F", float("nan")),
            ("G", float("inf")),
            ("H", -0.1),
            ("I", 0.0),
            ("J", True),
            ("K", "0.5"),
            None,
            42,
        ]

        self.assertEqual(
            normalize_candidates(raw, top_k=10),
            [("B", 1.0), ("C", 0.9), ("E", 0.8), ("A", 0.4), ("D", 0.3)],
        )
        self.assertEqual(normalize_candidates(raw, top_k=0), [("B", 1.0)])
        self.assertEqual(normalize_candidates(raw, top_k=-4), [("B", 1.0)])
        for payload in (None, "A", {"char": "A"}, 7):
            with self.subTest(payload=payload):
                self.assertEqual(normalize_candidates(payload), [])

    def test_ascii_swapcase_only_flips_ascii_letters(self):
        self.assertEqual(ascii_swapcase("W"), "w")
        self.assertEqual(ascii_swapcase("w"), "W")
        self.assertIsNone(ascii_swapcase("0"))
        self.assertIsNone(ascii_swapcase("!"))
        self.assertIsNone(ascii_swapcase("é"))
        self.assertIsNone(ascii_swapcase("AB"))

    def test_preserve_case_alternatives_keeps_top_k_and_appends_raw_pairs(self):
        raw = [
            ("W", 0.9),
            ("A", 0.8),
            ("B", 0.7),
            ("C", 0.6),
            ("D", 0.5),
            ("w", 0.02),
            ("a", 0.03),
        ]
        base = normalize_candidates(raw, top_k=5)
        self.assertEqual([char for char, _ in base], ["W", "A", "B", "C", "D"])

        preserved = preserve_case_alternatives(base, raw, top_k=5)

        self.assertEqual(
            [char for char, _ in preserved],
            ["W", "A", "B", "C", "D", "a", "w"],
        )
        self.assertEqual(preserved[:5], base)
        self.assertAlmostEqual(preserved[5][1], 0.03)
        self.assertAlmostEqual(preserved[6][1], 0.02)
        # Pairs already present in the top-k are not duplicated, and pairs
        # missing from the raw prediction are never fabricated.
        already = [("C", 0.6), ("c", 0.5), ("a", 0.4)]
        self.assertEqual(
            preserve_case_alternatives(
                normalize_candidates(already, top_k=3), already, top_k=3
            ),
            [("C", 0.6), ("c", 0.5), ("a", 0.4)],
        )
        missing = [("C", 0.6), ("a", 0.1), ("b", 0.09)]
        self.assertEqual(
            preserve_case_alternatives(
                normalize_candidates(missing, top_k=3), missing, top_k=3
            ),
            [("C", 0.6), ("a", 0.1), ("b", 0.09)],
        )

    def test_preserve_lookalike_alternatives_appends_raw_confusion_partners(self):
        raw = [
            ("1", 0.70),
            ("X", 0.10),
            ("Y", 0.09),
            ("Z", 0.08),
            ("Q", 0.07),
            ("l", 0.06),
            ("I", 0.05),
            ("|", 0.04),
            ("x", 0.03),
        ]
        base = normalize_candidates(raw, top_k=5)
        self.assertEqual([char for char, _ in base], ["1", "X", "Y", "Z", "Q"])

        preserved = preserve_lookalike_alternatives(base, raw, top_k=5)

        self.assertEqual(
            [char for char, _ in preserved],
            ["1", "X", "Y", "Z", "Q", "l", "I", "|", "x"],
        )
        self.assertEqual(preserved[:5], base)
        self.assertAlmostEqual(preserved[5][1], 0.06)
        self.assertAlmostEqual(preserved[6][1], 0.05)
        self.assertAlmostEqual(preserved[7][1], 0.04)
        self.assertAlmostEqual(preserved[8][1], 0.03)

        # Case-only rescue keeps its original contract and does not pull in
        # cross-class look-alikes such as O for a top digit.
        digit_raw = [("0", 0.60), ("O", 0.50), ("o", 0.11)]
        digit_base = normalize_candidates(digit_raw, top_k=1)
        self.assertEqual(preserve_case_alternatives(digit_base, digit_raw, 1), digit_base)
        self.assertEqual(
            preserve_lookalike_alternatives(digit_base, digit_raw, 1),
            [("0", 0.60), ("O", 0.50), ("o", 0.11)],
        )

        # Partners already in the top-k are not duplicated; partners missing
        # from the raw prediction are never fabricated.
        already = [
            ("0", 0.60),
            ("O", 0.50),
            ("A", 0.40),
            ("B", 0.30),
            ("C", 0.20),
            ("o", 0.11),
        ]
        base_already = normalize_candidates(already, top_k=5)
        self.assertEqual(
            preserve_lookalike_alternatives(base_already, already, top_k=5),
            base_already + [("o", 0.11)],
        )
        missing = [("0", 0.60), ("X", 0.10), ("x", 0.09)]
        base_missing = normalize_candidates(missing, top_k=1)
        self.assertEqual(
            preserve_lookalike_alternatives(base_missing, missing, top_k=1),
            base_missing,
        )

    def test_lookalike_rescue_lets_word_context_correct_zero_for_o(self):
        raw_rows = [
            [("h", 0.99)],
            [("e", 0.99)],
            [("l", 0.99)],
            [("l", 0.99)],
            [("0", 0.60), ("O", 0.12), ("o", 0.07)],
        ]
        lattice = [
            preserve_lookalike_alternatives(
                normalize_candidates(raw, top_k=1), raw, top_k=1
            )
            for raw in raw_rows
        ]
        self.assertNotIn("o", [char for char, _ in lattice[-1][:1]])

        result = decode(lattice, context=ContextModel(frozenset({"hello"})))

        self.assertEqual(result, ["h", "e", "l", "l", "o"])

    def test_rescue_candidates_appends_raw_supported_targets_only(self):
        raw = [("H", 0.9), ("N", 0.08), ('"', 0.01), ("m", 0.005)]
        base = normalize_candidates(raw, top_k=2)
        self.assertEqual([char for char, _ in base], ["H", "N"])

        rescued = rescue_candidates(base, raw, ['"', '"', ".", "m"], top_k=2)

        self.assertEqual(rescued[:2], base)
        self.assertEqual(rescued[2:], [('"', 0.01), ("m", 0.005)])
        # Missing targets are never fabricated, and empty inputs stay empty.
        self.assertNotIn(".", [char for char, _ in rescued])
        self.assertEqual(rescue_candidates(base, [], [".", ","], top_k=2), base)
        self.assertEqual(rescue_candidates([], raw, [".", ","], top_k=2), [])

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
        context = ContextModel(
            trigrams={"the": 0.5},
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
        )

        self.assertEqual(context.score_sequence(list("THE")), 0.5)
        self.assertEqual(
            context.score_sequence(["t", "h", "e"], spaces_before=[False, False, True]),
            0.0,
        )

    def test_context_model_normalizes_explicit_trigrams_and_unknown_weight(self):
        context = ContextModel(
            frozenset({"hello"}),
            trigrams={"ABC": 0.4},
            unknown_trigram=-0.25,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
            mixed_case_penalty=0.0,
        )
        self.assertEqual(context.trigrams, {"abc": 0.4})
        self.assertEqual(context.score_sequence(list("abc")), 0.4)
        self.assertEqual(context.score_sequence(list("abx")), -0.25)
        self.assertEqual(context.score_sequence(list("ab")), 0.0)
        self.assertEqual(context.score_sequence([]), 0.0)

    def test_context_scoring_pads_spaces_and_handles_prefix_and_mixed_case(self):
        context = ContextModel(
            frozenset({"hello", "hi"}),
            trigrams={"zzz": 0.0},
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
            class_penalty=0.5,
            case_penalty=0.0,
            mixed_case_penalty=2.0,
            prefix_bonus=3.0,
        )
        self.assertEqual(
            context.score_sequence(["1", "A"], spaces_before=[False]),
            -0.5,
        )
        self.assertEqual(
            context.score_sequence(["1", "A"], spaces_before=[False, True]),
            0.0,
        )
        self.assertEqual(
            context.score_sequence(list("he")) - context.score_sequence(list("hex")),
            context.prefix_bonus,
        )
        self.assertEqual(
            context.score_sequence(list("hel")) - context.score_sequence(list("hex")),
            context.prefix_bonus * 2,
        )
        self.assertEqual(
            context.score_sequence(list("hELLx")),
            -context.mixed_case_penalty,
        )
        self.assertEqual(context.score_sequence(list("'hello'!")), context.word_bonus)

        unscaled = ContextModel(
            frozenset({"hello"}),
            trigrams={"zzz": 0.0},
            prefix_scaled=False,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
        )
        self.assertEqual(
            unscaled.score_sequence(list("he")),
            unscaled.score_sequence(list("hel")),
        )

    def test_class_prior_respects_token_boundaries(self):
        context = ContextModel(
            class_penalty=0.5,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
            mixed_case_penalty=0.0,
        )

        self.assertEqual(context.score_sequence(list("A1")), -0.5)
        self.assertEqual(
            context.score_sequence(["A", "1"], spaces_before=[False, True]),
            0.0,
        )

    def test_case_prior_prefers_consistent_case(self):
        context = ContextModel(
            case_penalty=0.5,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
            mixed_case_penalty=0.0,
        )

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
        context = ContextModel(
            case_penalty=0.5,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=0.0,
            mixed_case_penalty=0.0,
        )
        result = decode(candidates, context=context)

        self.assertEqual(result, ["h", "e", "l", "l", "o"])

    def test_lowercase_context_overrides_uppercase_model_bias(self):
        candidates = [
            [("C", 0.8), ("c", 0.5)],
            [("A", 0.8), ("a", 0.5)],
            [("T", 0.8), ("t", 0.5)],
        ]
        result = decode(candidates, context=ContextModel(frozenset({"cat"})))

        self.assertEqual(result, ["c", "a", "t"])

    def test_titlecase_word_survives_case_prior(self):
        candidates = [
            [("H", 0.99), ("h", 0.01)],
            [("e", 0.8), ("E", 0.5)],
            [("l", 0.8), ("L", 0.5)],
            [("l", 0.8), ("L", 0.5)],
            [("o", 0.8), ("O", 0.5)],
        ]
        result = decode(candidates, context=ContextModel(frozenset({"hello"})))

        self.assertEqual(result, ["H", "e", "l", "l", "o"])

    def test_all_caps_word_survives_case_prior(self):
        candidates = [
            [("H", 0.99), ("h", 0.01)],
            [("E", 0.99), ("e", 0.01)],
            [("L", 0.99), ("l", 0.01)],
            [("L", 0.99), ("l", 0.01)],
            [("O", 0.99), ("o", 0.01)],
        ]
        result = decode(candidates, context=ContextModel(frozenset({"hello"})))

        self.assertEqual(result, ["H", "E", "L", "L", "O"])

    def test_mid_sentence_capital_is_penalised(self):
        context = ContextModel(
            frozenset({"hello", "world"}),
            trigrams={"zzz": 0.0},
        )
        spaces = [False] * 5 + [True] + [False] * 4

        lower = context.score_sequence(list("helloworld"), spaces)
        title = context.score_sequence(list("helloWorld"), spaces)

        self.assertAlmostEqual(lower - title, context.mid_sentence_initial_uppercase_penalty)

    def test_sentence_initial_capital_is_cheaper_than_mid_sentence(self):
        context = ContextModel(frozenset({"hello"}), trigrams={"zzz": 0.0})
        spaces = [False, True, False, False, False, False]

        start = context.score_sequence(list("Hello"))
        mid = context.score_sequence(["x", "H", "e", "l", "l", "o"], spaces)

        self.assertAlmostEqual(
            start - mid,
            context.mid_sentence_initial_uppercase_penalty
            - context.initial_uppercase_penalty,
        )

    def test_standalone_sentence_punctuation_resets_sentence_start(self):
        context = ContextModel(
            frozenset(),
            trigrams={"zzz": 0.0},
            class_penalty=0.0,
            case_penalty=0.0,
            uppercase_penalty=0.0,
            initial_uppercase_penalty=0.0,
            mid_sentence_initial_uppercase_penalty=1.0,
            mixed_case_penalty=0.0,
        )
        spaces = [False] * 5 + [True, True] + [False] * 4
        standalone = context.score_sequence(list("Hello!World"), spaces)
        resumed = context.score_sequence(list("HelloxWorld"), spaces)
        comma = context.score_sequence(list("Hello,World"), spaces)

        self.assertAlmostEqual(standalone, 0.0)
        self.assertAlmostEqual(
            resumed,
            -context.mid_sentence_initial_uppercase_penalty,
        )
        self.assertAlmostEqual(comma, resumed)

    def test_prefix_bonus_guides_partial_words(self):
        context = ContextModel(frozenset({"hello"}), trigrams={"zzz": 0.0})

        prefix = context.score_sequence(list("hel"))
        other = context.score_sequence(list("hex"))

        self.assertAlmostEqual(prefix - other, 6.0)

    def test_standalone_i_bonus_separates_i_from_one(self):
        candidates = [[("1", 0.6), ("I", 0.5)]]

        result = decode(candidates, context=ContextModel(trigrams={"zzz": 0.0}))

        self.assertEqual(result, ["I"])

        result = decode(
            candidates,
            context=ContextModel(standalone_i=False, trigrams={"zzz": 0.0}),
        )
        self.assertEqual(result, ["1"])

    def test_words_are_normalised_to_lowercase(self):
        context = ContextModel(frozenset({"Cat"}))

        self.assertIn("cat", context.words)
        self.assertGreater(
            context.score_sequence(list("cat")),
            context.score_sequence(list("CAT")),
        )

    def test_bundled_word_lists_match_and_include_modern_vocabulary(self):
        root = Path(__file__).resolve().parents[1]
        python_words = root / "ink2text/recognition/data/words.txt"
        swift_words = (
            root
            / "apps/Ink2Text/Sources/Ink2TextNative/Resources/words.txt"
        )

        self.assertEqual(python_words.read_bytes(), swift_words.read_bytes())
        context = load_context(python_words)
        self.assertIn("the", context.words)
        self.assertIn("computer", context.words)
        self.assertIn("iphone", context.words)
        self.assertIn("don't", context.words)
        self.assertGreater(len(context.words), 100_000)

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

    def test_lock_store_lifecycle_snapshot_copies_and_evidence_staleness(self):
        store = LockStore(threshold=0.9, stable_frames=2)
        self.assertIsNone(store.locked_char("missing"))
        self.assertFalse(store.is_locked("missing"))
        store.release("missing")

        self.assertEqual(store.observe("alpha", "H", 0.95), ("H", False, False))
        self.assertEqual(store.observe("alpha", "H", 0.89), ("H", False, False))
        self.assertEqual(store.observe("alpha", "H", 0.9), ("H", True, False))

        self.assertEqual(
            store.observe("alpha", "H", 0.9, evidence_confidence=0.9),
            ("H", True, False),
        )
        self.assertEqual(
            store.observe("alpha", "H", 0.99, evidence_char="A"),
            ("H", True, True),
        )
        self.assertEqual(
            store.observe("alpha", "H", 0.99, evidence_confidence=0.89),
            ("H", True, True),
        )

        snapshot = store.snapshot()
        snapshot["alpha"]["hits"] = 999
        snapshot["extra"] = {"char": "X"}
        self.assertEqual(store.snapshot()["alpha"]["hits"], 3)
        self.assertNotIn("extra", store.snapshot())

        store.clear()
        self.assertEqual(store.snapshot(), {})
        self.assertEqual(store.observe("alpha", "H", 0.99), ("H", False, False))

        store.force_lock("manual", "0")
        self.assertEqual(
            store.observe(
                "manual", "A", 0.0, evidence_char="A", evidence_confidence=0.0
            ),
            ("0", True, False),
        )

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

    def test_lock_store_validates_configuration_and_observations(self):
        invalid_configs = [
            {"threshold": True},
            {"threshold": "0.95"},
            {"threshold": float("nan")},
            {"threshold": 1.1},
            {"stable_frames": True},
            {"stable_frames": 2.0},
            {"stable_frames": "2"},
            {"stable_frames": 0},
        ]
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LockStore(**kwargs)

        store = LockStore(threshold=0.95, stable_frames=2)
        self.assertEqual(store.observe("c1", "H", 0.99), ("H", False, False))
        before = store.snapshot()
        invalid_observations = [
            ("", "H", 0.99, {}),
            (123, "H", 0.99, {}),
            ("c1", "AB", 0.99, {}),
            ("c1", " ", 0.99, {}),
            ("c1", "\n", 0.99, {}),
            ("c1", 1, 0.99, {}),
            ("c1", "H", 1.2, {}),
            ("c1", "H", float("nan"), {}),
            ("c1", "H", True, {}),
            ("c1", "H", 0.99, {"evidence_char": "HO"}),
            ("c1", "H", 0.99, {"evidence_char": 123}),
            ("c1", "H", 0.99, {"evidence_confidence": -0.1}),
            ("c1", "H", 0.99, {"threshold": 1.1}),
            ("c1", "H", 0.99, {"threshold": True}),
            ("c1", "H", 0.99, {"threshold": float("nan")}),
            ("c1", "H", 0.99, {"stable_frames": 0}),
            ("c1", "H", 0.99, {"stable_frames": True}),
            ("c1", "H", 0.99, {"stable_frames": 1.0}),
        ]
        for char_id, char, confidence, extra in invalid_observations:
            with self.subTest(char_id=char_id, char=char, confidence=confidence, extra=extra):
                with self.assertRaises(ValueError):
                    store.observe(char_id, char, confidence, **extra)
        self.assertEqual(store.snapshot(), before)

        self.assertEqual(
            store.observe("c1", "H", 0.5, threshold=0.5, stable_frames=1),
            ("H", True, False),
        )

        reset_store = LockStore(threshold=0.95, stable_frames=2)
        reset_store.observe("c1", "H", 0.99)
        self.assertEqual(reset_store.observe("c1", "", 0.0), ("", False, False))
        self.assertEqual(reset_store.observe("c1", "H", 0.99), ("H", False, False))


class GeometryPriorTests(unittest.TestCase):
    def test_single_uniform_and_tiny_lines_are_neutral(self):
        tall = BBox(0, 0, 12, 80)
        equal = BBox(20, 0, 12, 80)
        small = BBox(40, 0, 12, 8)
        self.assertEqual(geometry_adjustments([tall]), [{}])
        self.assertEqual(geometry_adjustments([tall, equal]), [{}, {}])
        # Raising the reference above all other boxes still requires a short
        # box in the plausible x-height band, not only tiny punctuation.
        mixed = geometry_adjustments([tall, small])
        self.assertEqual(mixed[1], {})
        self.assertNotEqual(
            geometry_adjustments([BBox(0, 0, 12, 40), BBox(20, 0, 12, 80)])[0],
            {},
        )

    def test_short_glyphs_favour_lowercase_and_tall_glyphs_penalise_xheight(self):
        boxes = [
            BBox(0, 0, 12, 80),
            BBox(20, 0, 12, 40),
            BBox(40, 0, 12, 72),
            BBox(60, 0, 12, 10),
            BBox(80, 0, 12, 62),
        ]
        adjustments = geometry_adjustments(boxes)
        self.assertEqual(set(adjustments[0]), set("acemnorsuvwxz"))
        self.assertEqual(adjustments[0]["o"], -LOWERCASE_TALL_PENALTY)
        self.assertNotIn("O", adjustments[0])
        self.assertEqual(adjustments[1]["C"], -UPPERCASE_SHORT_PENALTY)
        self.assertEqual(adjustments[1]["0"], -DIGIT_SHORT_PENALTY)
        self.assertEqual(adjustments[1]["c"], LOWERCASE_SHORT_BONUS)
        self.assertNotIn("l", adjustments[1])
        # 72/80 = 0.9 is still a full-height glyph; 10/80 is punctuation-sized;
        # 62/80 = 0.775 matches font x-height glyphs and gets the weak band.
        self.assertEqual(adjustments[2]["e"], -LOWERCASE_TALL_PENALTY)
        self.assertEqual(adjustments[3], {})
        self.assertEqual(
            adjustments[4]["C"], -UPPERCASE_WEAK_SHORT_PENALTY
        )
        self.assertEqual(
            adjustments[4]["0"], -DIGIT_WEAK_SHORT_PENALTY
        )
        self.assertEqual(
            adjustments[4]["c"], LOWERCASE_WEAK_SHORT_BONUS
        )
        self.assertLess(STRONG_SHORT_RATIO, SHORT_RATIO)
        self.assertLess(SHORT_RATIO, TALL_RATIO)
        self.assertGreaterEqual(SHORT_RATIO, 0.78)
        self.assertGreater(TINY_RATIO, 0.0)

    def test_decoder_uses_geometry_without_rewriting_locked_or_raw_order(self):
        candidates = [
            [("C", 0.55), ("c", 0.50)],
            [("l", 0.99)],
        ]
        geometry = geometry_adjustments(
            [BBox(0, 0, 12, 40), BBox(20, 0, 12, 80)]
        )
        self.assertEqual(decode(candidates), ["C", "l"])
        self.assertEqual(decode(candidates, geometry=geometry), ["c", "l"])
        self.assertEqual(
            decode(candidates, geometry=geometry, locked={0: "C"}),
            ["C", "l"],
        )
        self.assertEqual(
            normalize_candidates(candidates[0], top_k=2),
            [("C", 0.55), ("c", 0.50)],
        )

    def test_preserved_case_alternative_can_win_geometry_after_top_k_cutoff(self):
        raw = [
            ("C", 0.55),
            ("X", 0.54),
            ("Y", 0.53),
            ("Z", 0.52),
            ("Q", 0.51),
            ("c", 0.50),
        ]
        base = normalize_candidates(raw, top_k=5)
        self.assertNotIn("c", [char for char, _ in base])

        candidates = preserve_case_alternatives(base, raw, top_k=5)
        geometry = geometry_adjustments(
            [BBox(0, 0, 12, 40), BBox(20, 0, 12, 80)]
        )
        self.assertEqual(candidates[:5], base)
        self.assertEqual(candidates[5], ("c", 0.50))
        self.assertEqual(
            decode([candidates, [("l", 0.99)]], geometry=geometry),
            ["c", "l"],
        )


    def _line_clusters(self, *strokes):
        lines = segment(make_document(*strokes))
        self.assertEqual(len(lines), 1)
        return lines[0]

    @staticmethod
    def _o_loop():
        return make_polyline(
            "o",
            [
                (10, 62), (17, 47), (26, 44), (34, 54),
                (32, 74), (20, 85), (7, 76), (10, 62),
            ],
        )

    def test_punctuation_hints_detect_dot_comma_tick_and_quote_pair(self):
        line = self._line_clusters(
            self._o_loop(), make_stroke("dot", 45, 86, 45, 86)
        )
        hints = punctuation_hints(line.characters, line.bbox)
        self.assertEqual(hints[0], PunctuationHint())
        self.assertEqual(
            hints[1],
            PunctuationHint(
                {".": LOWER_DOT_BONUS, ",": LOWER_DOT_COMMA_BONUS},
                (".", ","),
            ),
        )

        line = self._line_clusters(
            self._o_loop(),
            make_polyline("comma", [(45, 82), (44, 86), (43, 90)], width=4),
        )
        hints = punctuation_hints(line.characters, line.bbox)
        self.assertEqual(
            hints[1],
            PunctuationHint(
                {".": LOWER_MARK_DOT_BONUS, ",": LOWER_MARK_COMMA_BONUS},
                (".", ","),
            ),
        )

        line = self._line_clusters(
            make_stroke("l", 10, 10, 10, 80),
            make_stroke("tick", 17, 25, 17, 38, width=4),
        )
        self.assertEqual(
            [character.id for character in line.characters],
            ["c:l", "c:tick"],
        )
        hints = punctuation_hints(line.characters, line.bbox)
        self.assertEqual(
            hints[1],
            PunctuationHint({"'": UPPER_TICK_BONUS}, ("'",)),
        )

        line = self._line_clusters(
            make_stroke("q1", 60, 20, 60, 40, width=6),
            make_stroke("q2", 74, 20, 74, 40, width=6),
        )
        self.assertEqual(
            [character.id for character in line.characters],
            ["c:q1,q2"],
        )
        hints = punctuation_hints(line.characters, line.bbox)
        self.assertEqual(hints[0].rescue, ('"',))
        self.assertGreater(hints[0].adjustments['"'], 0.0)

    def test_standalone_dot_hint_and_letter_shapes_stay_neutral(self):
        line = self._line_clusters(make_stroke("dot", 50, 50, 50, 50))
        self.assertEqual(
            punctuation_hints(line.characters, line.bbox),
            [
                PunctuationHint(
                    {
                        ".": STANDALONE_DOT_BONUS,
                        ",": STANDALONE_DOT_COMMA_BONUS,
                    },
                    (".", ","),
                )
            ],
        )

        line = self._line_clusters(
            make_stroke("h-stem", 10, 10, 10, 90),
            make_polyline("c", [(28, 50), (18, 60), (28, 80)]),
            make_polyline("u", [(42, 50), (42, 75), (52, 80), (62, 50)]),
        )
        hints = punctuation_hints(line.characters, line.bbox)
        self.assertTrue(all(hint == PunctuationHint() for hint in hints))

    def test_merge_adjustments_adds_hint_weights(self):
        base = [{"c": 1.0}, {}, {".": 0.5}]
        hints = [
            PunctuationHint(),
            PunctuationHint({"'": UPPER_TICK_BONUS}, ("'",)),
            PunctuationHint({".": LOWER_DOT_BONUS}, (".",)),
        ]
        self.assertEqual(
            merge_adjustments(base, hints),
            [
                {"c": 1.0},
                {"'": UPPER_TICK_BONUS},
                {".": 0.5 + LOWER_DOT_BONUS},
            ],
        )


if __name__ == "__main__":
    unittest.main()
