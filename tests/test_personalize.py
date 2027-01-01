"""Local correction memory: feature extraction, persistence, and reranking."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from ink2text.recognition.personalize import (
    FEATURE_SIZE,
    CorrectionMemory,
    _validate_feature,
    cosine_similarity,
    extract_feature,
)


def _feature(active: int = 0) -> list[float]:
    values = [0.0] * FEATURE_SIZE
    values[active % FEATURE_SIZE] = 1.0
    return values


class FeatureTests(unittest.TestCase):
    def test_extract_feature_is_compact_and_unit_range(self):
        image = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(image).rectangle((12, 8, 50, 56), fill=255)
        feature = extract_feature(image)

        self.assertEqual(len(feature), FEATURE_SIZE)
        self.assertGreater(max(feature), 0.5)
        self.assertGreaterEqual(min(feature), 0.0)
        self.assertLessEqual(max(feature), 1.0)

    def test_extract_feature_tracks_shape_changes(self):
        left = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(left).rectangle((8, 10, 24, 54), fill=255)
        right = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(right).rectangle((34, 10, 50, 54), fill=255)
        blank = Image.new("L", (64, 64), 0)

        self.assertGreater(cosine_similarity(extract_feature(left), extract_feature(left)), 0.999)
        self.assertEqual(cosine_similarity(extract_feature(left), extract_feature(blank)), 0.0)
        self.assertLess(
            cosine_similarity(extract_feature(left), extract_feature(right)),
            0.99,
        )

    def test_cosine_similarity_validates_lengths(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 0.0])

    def test_validate_feature_rejects_blank_short_long_and_out_of_range_values(self):
        with self.assertRaisesRegex(ValueError, "feature must contain ink"):
            _validate_feature([0.0] * FEATURE_SIZE)
        for feature in (
            [1.0] + [0.0] * FEATURE_SIZE,
            [0.0] * (FEATURE_SIZE - 1),
            [float("nan")] + [0.0] * (FEATURE_SIZE - 1),
            [float("inf")] + [0.0] * (FEATURE_SIZE - 1),
            [-0.1] + [0.0] * (FEATURE_SIZE - 1),
            [1.1] + [0.0] * (FEATURE_SIZE - 1),
            [True] + [0.0] * (FEATURE_SIZE - 1),
            "not-a-feature",
            None,
        ):
            with self.subTest(feature=str(feature)[:24]):
                with self.assertRaises(ValueError):
                    _validate_feature(feature)

        validated = _validate_feature([0.0] * (FEATURE_SIZE - 1) + [1.0])
        self.assertEqual(len(validated), FEATURE_SIZE)
        self.assertEqual(validated[-1], 1.0)


class CorrectionMemoryTests(unittest.TestCase):
    def test_record_stats_remove_and_clear(self):
        memory = CorrectionMemory()
        memory.record("doc:c1", _feature(0), "0", created=10.0)
        memory.record("doc:c2", _feature(1), "0", created=11.0)
        memory.record("doc:c3", _feature(2), "O", created=12.0)

        self.assertEqual(len(memory), 3)
        self.assertEqual(
            memory.stats(),
            {
                "count": 3,
                "characters": [
                    {"char": "0", "count": 2},
                    {"char": "O", "count": 1},
                ],
            },
        )

        self.assertTrue(memory.remove("doc:c1"))
        self.assertFalse(memory.remove("doc:missing"))
        self.assertEqual(memory.stats()["count"], 2)

        memory.clear()
        self.assertEqual(len(memory), 0)
        self.assertEqual(memory.stats(), {"count": 0, "characters": []})

    def test_record_validates_values(self):
        memory = CorrectionMemory()
        invalid = [
            ("", _feature(0), "0"),
            ("doc:c", _feature(0), " "),
            ("doc:c", _feature(0), "AB"),
            ("doc:c", [0.0] * FEATURE_SIZE, "0"),
            ("doc:c", [0.5] * (FEATURE_SIZE - 1), "0"),
            ("doc:c", [2.0] + [0.0] * (FEATURE_SIZE - 1), "0"),
            ("doc:c", [True] + [0.0] * (FEATURE_SIZE - 1), "0"),
        ]
        for source, feature, char in invalid:
            with self.subTest(source=source, char=char):
                with self.assertRaises(ValueError):
                    memory.record(source, feature, char)
        for created in (True, "5", 10**400, float("inf"), float("nan")):
            with self.subTest(created=created):
                with self.assertRaises(ValueError):
                    memory.record("doc:c", _feature(0), "0", created=created)
        self.assertEqual(len(memory), 0)

    def test_replaces_same_source_and_prunes_oldest(self):
        memory = CorrectionMemory(max_prototypes=2)
        memory.record("doc:c1", _feature(0), "O")
        memory.record("doc:c2", _feature(1), "O")
        memory.record("doc:c1", _feature(2), "0")

        self.assertEqual(len(memory), 2)
        self.assertEqual(memory.rerank([("O", 0.9)], _feature(2), top_k=3)[0][0], "0")
        self.assertEqual(memory.rerank([("O", 0.9)], _feature(0), top_k=3)[0][0], "O")

        memory.record("doc:c3", _feature(3), "8")
        self.assertEqual(memory.rerank([("O", 0.9)], _feature(1), top_k=3)[0][0], "O")
        self.assertEqual(memory.rerank([("O", 0.9)], _feature(0), top_k=3)[0][0], "O")

    def test_persists_and_reloads_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "corrections.json"
            memory = CorrectionMemory(path)
            memory.record("doc-1:c:a", _feature(5), "0", created=123.0)

            self.assertTrue(path.is_file())
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], 1)
            self.assertEqual(raw["prototypes"][0]["source"], "doc-1:c:a")
            self.assertEqual(raw["prototypes"][0]["feature"][5], 255)

            reloaded = CorrectionMemory(path)
            self.assertEqual(len(reloaded), 1)
            ranked = reloaded.rerank([("O", 0.55)], _feature(5), top_k=3)
            self.assertEqual(ranked[0][0], "0")
            self.assertGreater(ranked[0][1], 0.9)

            reloaded.remove("doc-1:c:a")
            self.assertEqual(CorrectionMemory(path).stats()["count"], 0)

    def test_corrupt_file_is_ignored_without_crashing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            path.write_text("{not json", encoding="utf-8")
            memory = CorrectionMemory(path)
            self.assertEqual(len(memory), 0)
            self.assertIsNotNone(memory.load_error)

            path.write_text(json.dumps({"version": 99, "prototypes": []}), encoding="utf-8")
            self.assertEqual(len(CorrectionMemory(path)), 0)

    def test_load_rejects_non_integer_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            for version in (True, 1.0, "1"):
                with self.subTest(version=version):
                    path.write_text(
                        json.dumps({"version": version, "prototypes": []}),
                        encoding="utf-8",
                    )
                    memory = CorrectionMemory(path)
                    self.assertEqual(len(memory), 0)
                    self.assertIsNotNone(memory.load_error)

    def test_load_rejects_malformed_store_and_skips_invalid_prototypes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            for payload in ([], {"version": 1, "prototypes": {}}, {"version": 1}):
                with self.subTest(payload=type(payload).__name__):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    memory = CorrectionMemory(path)
                    self.assertEqual(len(memory), 0)
                    self.assertIsNotNone(memory.load_error)

            valid_feature = [0] * FEATURE_SIZE
            valid_feature[4] = 128
            raw = {
                "version": 1,
                "prototypes": [
                    "not-an-object",
                    {"source": "", "char": "0", "feature": valid_feature, "created": 1},
                    {"source": "s", "char": " ", "feature": valid_feature, "created": 1},
                    {"source": "s2", "char": "0", "feature": [True] * FEATURE_SIZE, "created": 1},
                    {"source": "s3", "char": "0", "feature": [256] + valid_feature[1:], "created": 1},
                    {"source": "s4", "char": "0", "feature": [0] * FEATURE_SIZE, "created": 1},
                    {"source": "valid", "char": "0", "feature": valid_feature, "created": 2},
                ],
            }
            path.write_text(json.dumps(raw), encoding="utf-8")
            memory = CorrectionMemory(path)
            self.assertEqual(len(memory), 1)
            self.assertEqual(memory.stats()["characters"], [{"char": "0", "count": 1}])
            self.assertIsNone(memory.load_error)

    def test_load_skips_prototypes_with_invalid_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            valid_feature = [int(round(value * 255)) for value in _feature(2)]
            invalid_feature = [int(round(value * 255)) for value in _feature(3)]
            raw = {
                "version": 1,
                "prototypes": [
                    {
                        "source": "bad-overflow",
                        "char": "1",
                        "feature": invalid_feature,
                        "created": 10**400,
                    },
                    {
                        "source": "bad-bool",
                        "char": "2",
                        "feature": invalid_feature,
                        "created": True,
                    },
                    {
                        "source": "bad-string",
                        "char": "3",
                        "feature": invalid_feature,
                        "created": "5",
                    },
                    {
                        "source": "bad-null",
                        "char": "4",
                        "feature": invalid_feature,
                        "created": None,
                    },
                    {
                        "source": "ok",
                        "char": "0",
                        "feature": valid_feature,
                        "created": 10.0,
                    },
                ],
            }
            path.write_text(json.dumps(raw), encoding="utf-8")

            memory = CorrectionMemory(path)

            self.assertEqual(len(memory), 1)
            self.assertEqual(
                memory.stats()["characters"], [{"char": "0", "count": 1}]
            )

    def test_rerank_boosts_matching_prototype_and_honours_top_k(self):
        memory = CorrectionMemory()
        memory.record("doc:c", _feature(7), "0")
        candidates = [("O", 0.55), ("Q", 0.20), ("o", 0.10)]

        ranked = memory.rerank(candidates, _feature(7), top_k=3)

        self.assertEqual(ranked[0][0], "0")
        self.assertGreater(ranked[0][1], 0.9)
        self.assertEqual([char for char, _ in ranked], ["0", "O", "Q"])
        truncated = memory.rerank(candidates, _feature(7), top_k=2)
        self.assertEqual(len(truncated), 2)
        self.assertEqual(truncated[0][0], "0")

    def test_rerank_confidence_is_capped_below_auto_lock_threshold(self):
        memory = CorrectionMemory()
        memory.record("doc:c", _feature(7), "0")

        ranked = memory.rerank([("O", 0.55)], _feature(7), top_k=3)

        self.assertEqual(ranked[0][0], "0")
        self.assertGreater(ranked[0][1], 0.90)
        self.assertLess(ranked[0][1], 0.95)

    def test_rerank_prefers_repeated_matching_prototypes(self):
        memory = CorrectionMemory()
        memory.record("doc:other", _feature(7), "O")
        memory.record("doc:c1", _feature(7), "0")
        memory.record("doc:c2", _feature(7), "0")

        ranked = memory.rerank([("O", 0.55), ("0", 0.40)], _feature(7), top_k=3)

        self.assertEqual(ranked[0][0], "0")
        self.assertGreater(ranked[0][1], 0.90)
        self.assertLess(ranked[0][1], 0.95)

    def test_rerank_keeps_stronger_model_evidence(self):
        memory = CorrectionMemory()
        memory.record("doc:c", _feature(7), "0")

        ranked = memory.rerank([("0", 0.995), ("O", 0.004)], _feature(7), top_k=3)

        self.assertEqual(ranked[0], ("0", 0.995))

    def test_rerank_deduplicates_candidates_and_clamps_top_k(self):
        memory = CorrectionMemory()
        memory.record("doc:c", _feature(7), "0")
        candidates = [("O", 0.55), ("O", 0.70), ("Q", 0.20), ("o", 0.10)]

        ranked = memory.rerank(candidates, _feature(7), top_k=0)

        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][0], "0")
        self.assertGreater(ranked[0][1], 0.90)
        deduplicated = memory.rerank(candidates, _feature(7), top_k=3)
        self.assertEqual(deduplicated[1], ("O", 0.70))

        without_memory = memory.rerank(
            [("O", 0.55), ("O", 0.70), ("Q", 0.20)],
            _feature(0),
            top_k=-3,
        )
        self.assertEqual(without_memory, [("O", 0.55)])
        self.assertEqual(
            memory.rerank([], _feature(7), top_k=5), [("0", 0.94)]
        )

    def test_rerank_ignores_unmatched_features_and_empty_memory(self):
        empty = CorrectionMemory()
        candidates = [("O", 0.55), ("Q", 0.20)]
        self.assertEqual(empty.rerank(candidates, _feature(0), top_k=5), candidates)

        memory = CorrectionMemory()
        memory.record("doc:c", _feature(0), "0")
        self.assertEqual(memory.rerank(candidates, _feature(10), top_k=5), candidates)
        self.assertEqual(memory.rerank(candidates, None, top_k=5), candidates)

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            CorrectionMemory(min_similarity=1.5)
        with self.assertRaises(ValueError):
            CorrectionMemory(max_prototypes=0)
        with self.assertRaises(ValueError):
            CorrectionMemory(min_similarity=-0.01)

    def test_save_failure_is_recorded_and_successful_save_clears_error(self):
        memory = CorrectionMemory()
        with tempfile.TemporaryDirectory() as directory:
            occupied = Path(directory) / "occupied"
            occupied.mkdir()
            memory.path = occupied
            memory.record("doc:c", _feature(0), "0")
            self.assertIsNotNone(memory.load_error)

            memory.path = Path(directory) / "store.json"
            memory.clear()
            self.assertIsNone(memory.load_error)
            self.assertEqual(len(memory), 0)
            self.assertTrue((Path(directory) / "store.json").is_file())

    def test_save_failure_removes_temporary_file_and_preserves_previous_store(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            memory = CorrectionMemory(path)
            memory.record("doc:first", _feature(0), "0", created=1.0)
            previous = path.read_text(encoding="utf-8")

            with mock.patch(
                "ink2text.recognition.personalize.os.replace",
                side_effect=OSError("disk full"),
            ):
                memory.record("doc:second", _feature(1), "O", created=2.0)

            self.assertIsNotNone(memory.load_error)
            self.assertEqual(path.read_text(encoding="utf-8"), previous)
            self.assertEqual([entry.name for entry in Path(directory).iterdir()], [path.name])


if __name__ == "__main__":
    unittest.main()
