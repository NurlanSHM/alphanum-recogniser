"""Local handwriting evaluation: fixtures, metrics, parity, and baselines."""

from __future__ import annotations

import io
import json
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from ink2text import evaluation
from ink2text.evaluation import (
    EvaluationFixture,
    FixtureError,
    compare_engines,
    compare_to_baseline,
    evaluate_classifier,
    format_summary,
    load_fixtures,
    options_to_dict,
    options_to_swift_dict,
    run_native_evaluator,
    score_predictions,
    summarize_engine_results,
)
from ink2text.recognition.engine import RecognitionOptions

from _helpers import FakeClassifier, make_document, make_stroke


def _document_json(*strokes):
    return make_document(*strokes).to_json()


def _fixture_line(record_id, expected, strokes=None, **extra):
    document = _document_json(
        *(strokes or (make_stroke("a", 10, 10, 10, 90),))
    )
    payload = {"expected": expected, "document": document}
    if record_id is not None:
        payload["id"] = record_id
    payload.update(extra)
    return json.dumps(payload)


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _native_helper(directory: Path, transform: str = "") -> Path:
    script = directory / "fake-native-eval"
    script.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import argparse, json, sys",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--model')",
                "parser.add_argument('--input')",
                "parser.add_argument('--output')",
                "parser.add_argument('--options-json')",
                "args = parser.parse_args()",
                "rows = []",
                "with open(args.input, encoding='utf-8') as handle:",
                "    for index, line in enumerate(handle):",
                "        line = line.strip()",
                "        if not line:",
                "            continue",
                "        record = json.loads(line)",
                "        fixture_id = record.get('id') or f'fixture-{index + 1:04d}'",
                "        text = record['expected']",
                transform,
                "        rows.append({",
                "            'id': fixture_id,",
                "            'text': text,",
                "            'warnings': [],",
                "            'latency_ms': 1.5,",
                "        })",
                "with open(args.output, 'w', encoding='utf-8') as handle:",
                "    for row in rows:",
                "        handle.write(json.dumps(row) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


class FixtureLoadingTests(unittest.TestCase):
    def test_loads_fixture_metadata_and_isolates_document_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.fixtures.jsonl"
            document = _document_json(make_stroke("a", 10, 10, 10, 90))
            record = {
                "id": "sample-1",
                "expected": "H i\n!",
                "document": document,
                "tags": ["real", "multiline"],
                "source": "local notebook",
                "notes": "kept outside git",
            }
            _write_lines(path, ["", json.dumps(record), ""])

            fixtures = load_fixtures(path)

        self.assertEqual(len(fixtures), 1)
        fixture = fixtures[0]
        self.assertEqual(fixture.id, "sample-1")
        self.assertEqual(fixture.expected, "H i\n!")
        self.assertEqual(fixture.tags, ("real", "multiline"))
        self.assertEqual(fixture.source, "local notebook")
        self.assertEqual(fixture.notes, "kept outside git")
        self.assertEqual(fixture.document.document_id, "sample-1")
        self.assertEqual(len(fixture.document.strokes), 1)

    def test_default_ids_are_sequential_and_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.fixtures.jsonl"
            _write_lines(
                path,
                [
                    _fixture_line(None, "H"),
                    "",
                    _fixture_line("custom", "H"),
                    _fixture_line(None, "H"),
                ],
            )
            fixtures = load_fixtures(path)
        self.assertEqual([f.id for f in fixtures], ["fixture-0001", "custom", "fixture-0003"])

    def test_rejects_malformed_fixtures(self):
        cases = [
            ("not json", "invalid JSON"),
            (json.dumps([1, 2]), "must be a JSON object"),
            (
                json.dumps({"expected": "H", "document": {}, "extra": 1}),
                "unknown fixture field",
            ),
            (json.dumps({"document": {}}), "missing required field 'expected'"),
            (json.dumps({"expected": "H"}), "missing required field 'document'"),
            (
                json.dumps({"id": "", "expected": "H", "document": {}}),
                "id must be a non-empty string",
            ),
            (
                json.dumps({"expected": "H\u00e9", "document": {}}),
                "not printable ASCII",
            ),
            (
                json.dumps({"expected": "H\t", "document": {}}),
                "not printable ASCII",
            ),
            (
                json.dumps(
                    {
                        "expected": "H",
                        "document": {
                            "canvas": {"width": 400, "height": 300},
                            "strokes": [],
                        },
                        "tags": "not-a-list",
                    }
                ),
                "tags must be an array",
            ),
            (
                json.dumps(
                    {
                        "expected": "H",
                        "document": {
                            "canvas": {"width": 0, "height": 300},
                            "strokes": [],
                        },
                    }
                ),
                "invalid document",
            ),
        ]
        for text, message in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.jsonl"
                path.write_text(text + "\n", encoding="utf-8")
                with self.assertRaisesRegex(FixtureError, message):
                    load_fixtures(path)

    def test_rejects_duplicate_ids_empty_files_and_missing_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dupes.jsonl"
            _write_lines(path, [_fixture_line("same", "H"), _fixture_line("same", "H")])
            with self.assertRaisesRegex(FixtureError, "duplicate fixture id"):
                load_fixtures(path)

            empty = Path(directory) / "empty.jsonl"
            empty.write_text("\n\n", encoding="utf-8")
            with self.assertRaisesRegex(FixtureError, "contains no fixtures"):
                load_fixtures(empty)

            with self.assertRaisesRegex(FixtureError, "file not found"):
                load_fixtures(Path(directory) / "missing.jsonl")

    def test_handles_unicode_line_separators_and_limits_fixture_id_length(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "separator.jsonl"
            record = json.loads(_fixture_line("sample-1", "H"))
            record["notes"] = "before\u2028after"
            path.write_text(
                json.dumps(record, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            fixtures = load_fixtures(path)
            self.assertEqual(len(fixtures), 1)
            self.assertEqual(fixtures[0].notes, "before\u2028after")

            too_long = Path(directory) / "long-id.jsonl"
            too_long.write_text(_fixture_line("x" * 201, "H") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(FixtureError, "at most 200 characters"):
                load_fixtures(too_long)

            boundary = Path(directory) / "boundary-id.jsonl"
            boundary.write_text(
                _fixture_line("x" * 200, "H") + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(load_fixtures(boundary)), 1)


class OptionSerializationTests(unittest.TestCase):
    def test_options_dicts_include_all_values_and_omit_absent_overrides(self):
        options = RecognitionOptions(
            top_k=7,
            lock_threshold=0.9,
            stable_frames=3,
            context=False,
            space_ratio=0.5,
            char_gap_ratio=0.1,
            line_gap_ratio=1.2,
        )
        self.assertEqual(
            options_to_dict(options),
            {
                "top_k": 7,
                "lock_threshold": 0.9,
                "stable_frames": 3,
                "context": False,
                "space_ratio": 0.5,
                "char_gap_ratio": 0.1,
                "line_gap_ratio": 1.2,
            },
        )
        self.assertEqual(
            options_to_swift_dict(options),
            {
                "top_k": 7,
                "lock_threshold": 0.9,
                "stable_frames": 3,
                "context": False,
                "space_ratio": 0.5,
                "char_gap_ratio": 0.1,
                "line_gap_ratio": 1.2,
            },
        )

        defaults = RecognitionOptions()
        self.assertEqual(
            set(options_to_swift_dict(defaults)),
            {
                "top_k",
                "context",
                "space_ratio",
                "char_gap_ratio",
                "line_gap_ratio",
            },
        )
        self.assertNotIn("lock_threshold", options_to_swift_dict(defaults))
        self.assertNotIn("stable_frames", options_to_swift_dict(defaults))


class ScoreTests(unittest.TestCase):
    def test_perfect_multiline_and_spacing_metrics(self):
        metrics = score_predictions(["Hi there\nok", "A"], ["Hi there\nok", "A"])

        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["exact_match"], 2)
        self.assertEqual(metrics["exact_match_rate"], 1.0)
        self.assertEqual(metrics["cer"], 0.0)
        self.assertEqual(metrics["distance"], 0)
        self.assertEqual(metrics["characters"], len("Hi there\nokA"))
        self.assertEqual(metrics["classes_evaluated"], 10)
        self.assertEqual(len(metrics["per_class"]), 95)
        self.assertEqual(metrics["per_class"][" "]["support"], 1)
        self.assertNotIn("\n", metrics["per_class"])
        self.assertEqual(metrics["spacing"]["expected"], 1)
        self.assertEqual(metrics["spacing"]["matched"], 1)
        self.assertEqual(metrics["spacing"]["f1"], 1.0)
        self.assertEqual(metrics["line_breaks"]["expected"], 1)
        self.assertEqual(metrics["line_breaks"]["f1"], 1.0)
        self.assertEqual(metrics["line_count_exact"], 2)
        self.assertEqual(metrics["confusions"], [])

    def test_substitutions_update_per_class_metrics_and_confusions(self):
        metrics = score_predictions(["cat"], ["cot"])

        self.assertEqual(metrics["cer"], 0.333333)
        self.assertEqual(metrics["character_accuracy"], 0.666667)
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["per_class"]["c"]["f1"], 1.0)
        self.assertEqual(metrics["per_class"]["a"]["support"], 1)
        self.assertEqual(metrics["per_class"]["a"]["matched"], 0)
        self.assertEqual(metrics["per_class"]["a"]["recall"], 0.0)
        self.assertEqual(metrics["per_class"]["o"]["predicted"], 1)
        self.assertEqual(metrics["per_class"]["o"]["precision"], 0.0)
        self.assertNotIn("a", metrics["classes_unseen"])
        self.assertIn("o", metrics["classes_unseen"])
        self.assertEqual(metrics["confusions"], [{"expected": "a", "predicted": "o", "count": 1}])
        self.assertEqual(metrics["macro_f1"], 0.666667)

    def test_insertions_and_deletions_count_toward_cer(self):
        metrics = score_predictions(["ab"], ["xaby"])

        self.assertEqual(metrics["distance"], 2)
        self.assertEqual(metrics["cer"], 1.0)
        self.assertEqual(metrics["per_class"]["a"]["f1"], 1.0)
        self.assertEqual(metrics["per_class"]["b"]["f1"], 1.0)
        self.assertEqual(metrics["per_class"]["x"]["predicted"], 1)
        self.assertEqual(metrics["per_class"]["y"]["predicted"], 1)

        deleted = score_predictions(["ab"], [""])
        self.assertEqual(deleted["distance"], 2)
        self.assertEqual(deleted["per_class"]["a"]["recall"], 0.0)
        self.assertEqual(deleted["spacing"]["expected"], 0)

    def test_spacing_and_line_break_regressions_are_visible(self):
        missing_space = score_predictions(["Hi there"], ["Hithere"])
        self.assertEqual(missing_space["spacing"]["expected"], 1)
        self.assertEqual(missing_space["spacing"]["predicted"], 0)
        self.assertEqual(missing_space["spacing"]["f1"], 0.0)

        extra_space = score_predictions(["a b"], ["a  b"])
        self.assertEqual(extra_space["spacing"]["predicted"], 2)
        self.assertEqual(extra_space["spacing"]["matched"], 1)
        self.assertEqual(extra_space["spacing"]["precision"], 0.5)

        wrong_break = score_predictions(["A\nB"], ["A B"])
        self.assertEqual(wrong_break["line_breaks"]["expected"], 1)
        self.assertEqual(wrong_break["line_breaks"]["matched"], 0)
        self.assertEqual(wrong_break["line_breaks"]["f1"], 0.0)
        self.assertEqual(wrong_break["line_count_exact"], 0)
        self.assertIn(
            {"expected": "\n", "predicted": " ", "count": 1},
            wrong_break["confusions"],
        )

    def test_empty_and_invalid_inputs(self):
        empty = score_predictions([], [])
        self.assertEqual(empty["count"], 0)
        self.assertEqual(len(empty["per_class"]), 95)
        self.assertEqual(empty["spacing"]["expected"], 0)
        with self.assertRaises(ValueError):
            score_predictions(["a"], [])
        with self.assertRaises(ValueError):
            score_predictions(["a"], ["a"], confusion_limit=-1)


class EngineEvaluationTests(unittest.TestCase):
    def _fixtures(self, directory: str, strokes, expected: str):
        path = Path(directory) / "fixture.jsonl"
        _write_lines(path, [_fixture_line("doc", expected, strokes)])
        return load_fixtures(path)

    def test_classifier_pipeline_matches_spaces_and_line_breaks(self):
        with tempfile.TemporaryDirectory() as directory:
            fixtures = self._fixtures(
                directory,
                (
                    make_stroke("h", 10, 10, 10, 90),
                    make_stroke("i", 120, 10, 120, 90),
                    make_stroke("bang", 10, 220, 10, 300),
                ),
                "H i\n!",
            )
            classifier = FakeClassifier(
                [[("H", 0.99)], [("i", 0.98)], [("!", 0.97)]]
            )
            metrics, results = evaluate_classifier(
                fixtures,
                classifier,
                RecognitionOptions(stable_frames=1),
                context=None,
            )

        self.assertEqual(results[0]["predicted"], "H i\n!")
        self.assertTrue(results[0]["exact"])
        self.assertEqual(metrics["exact_match"], 1)
        self.assertEqual(metrics["spacing"]["matched"], 1)
        self.assertEqual(metrics["line_breaks"]["matched"], 1)

    def test_classifier_errors_are_attributed_to_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            fixtures = self._fixtures(
                directory,
                (
                    make_stroke("a", 10, 10, 10, 90),
                    make_stroke("b", 50, 10, 50, 90),
                ),
                "Hi",
            )
            classifier = FakeClassifier([[("H", 0.99)], [("o", 0.98)]])
            metrics, results = evaluate_classifier(
                fixtures,
                classifier,
                RecognitionOptions(stable_frames=1),
                context=None,
            )

        self.assertEqual(results[0]["predicted"], "Ho")
        self.assertFalse(results[0]["exact"])
        self.assertEqual(results[0]["distance"], 1)
        self.assertEqual(metrics["confusions"], [{"expected": "i", "predicted": "o", "count": 1}])


class BaselineTests(unittest.TestCase):
    def _report(self, fixtures_ids, expected, predicted):
        return {
            "fixture_ids": fixtures_ids,
            "metrics": score_predictions(expected, predicted),
        }

    def test_equal_or_improved_metrics_pass(self):
        baseline = self._report(["a", "b"], ["cat", "dog"], ["cat", "dog"])
        current = self._report(["b", "a"], ["cat", "dog"], ["cat", "dog"])
        result = compare_to_baseline(current, baseline)
        self.assertTrue(result["ok"])
        self.assertTrue(result["compatible"])
        self.assertEqual(result["regressions"], [])

    def test_regressions_and_dataset_changes_fail(self):
        baseline = self._report(["a", "b"], ["cat", "dog"], ["cat", "dog"])
        worse = self._report(
            ["a", "b"], ["cat", "dog"], ["cot", "doh"]
        )
        result = compare_to_baseline(worse, baseline)
        self.assertFalse(result["ok"])
        names = {row["metric"] for row in result["regressions"]}
        self.assertIn("cer", names)
        self.assertIn("exact_match_rate", names)
        self.assertIn("macro_f1", names)

        changed = self._report(["a", "c"], ["cat", "dog"], ["cat", "dog"])
        mismatch = compare_to_baseline(changed, baseline)
        self.assertFalse(mismatch["compatible"])
        self.assertFalse(mismatch["ok"])
        self.assertEqual(mismatch["regressions"][-1]["metric"], "fixture_ids")

        tolerant = compare_to_baseline(
            self._report(["a", "b"], ["cat", "dog"], ["cot", "dog"]),
            baseline,
            tolerance=0.6,
        )
        self.assertTrue(tolerant["ok"])

        with self.assertRaises(ValueError):
            compare_to_baseline(worse, baseline, tolerance=-0.1)

    def test_rejects_malformed_fixture_ids_and_tolerances(self):
        baseline = self._report(["a"], ["cat"], ["cat"])

        bad_ids = [
            "a",
            None,
            4,
            ["a", 4],
            ["a", ""],
            ["a", "a"],
        ]
        for fixture_ids in bad_ids:
            with self.subTest(fixture_ids=fixture_ids):
                report = self._report(["a"], ["cat"], ["cat"])
                report["fixture_ids"] = fixture_ids
                with self.assertRaisesRegex(ValueError, "fixture_ids"):
                    compare_to_baseline(report, baseline)

        with self.assertRaisesRegex(ValueError, "fixture_ids"):
            compare_to_baseline({"metrics": baseline["metrics"]}, baseline)
        with self.assertRaisesRegex(ValueError, "must be objects"):
            compare_to_baseline([], baseline)

        for tolerance in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(ValueError, "tolerance"):
                    compare_to_baseline(baseline, baseline, tolerance=tolerance)
        for tolerance in (True, "0.1"):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(ValueError, "tolerance"):
                    compare_to_baseline(baseline, baseline, tolerance=tolerance)

    def test_rejects_malformed_metrics_and_keeps_legacy_missing_metrics(self):
        baseline = self._report(["a"], ["cat"], ["cat"])
        for value in (float("nan"), float("inf"), True, "0.0"):
            with self.subTest(value=value):
                report = self._report(["a"], ["cat"], ["cat"])
                report["metrics"]["cer"] = value
                with self.assertRaisesRegex(ValueError, "finite number"):
                    compare_to_baseline(report, baseline)

        malformed_parent = self._report(["a"], ["cat"], ["cat"])
        malformed_parent["metrics"]["spacing"] = "bad"
        with self.assertRaisesRegex(ValueError, "not an object"):
            compare_to_baseline(malformed_parent, baseline)

        with self.assertRaisesRegex(ValueError, "no comparable metrics"):
            compare_to_baseline(
                {"fixture_ids": ["a"], "metrics": {}},
                {"fixture_ids": ["a"], "metrics": {}},
            )

        legacy = self._report(["a"], ["cat"], ["cat"])
        del legacy["metrics"]["spacing"]
        result = compare_to_baseline(baseline, legacy)
        self.assertTrue(result["ok"])
        self.assertNotIn("spacing.f1", [row["metric"] for row in result["checks"]])


class NativeParityTests(unittest.TestCase):
    def _fixture_file(self, directory: str) -> Path:
        path = Path(directory) / "fixtures.jsonl"
        _write_lines(
            path,
            [
                _fixture_line("one", "H"),
                _fixture_line("two", "Hi"),
            ],
        )
        return path

    def test_runs_native_helper_and_compares_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_path = self._fixture_file(directory)
            fixtures = load_fixtures(fixtures_path)
            helper = _native_helper(root)
            model = root / "model.mlpackage"
            model.mkdir()
            options = RecognitionOptions(top_k=3, stable_frames=1, context=False)

            predictions = run_native_evaluator(
                fixtures_path, fixtures, helper, model, options
            )
            self.assertEqual(set(predictions), {"one", "two"})
            self.assertEqual(predictions["one"]["text"], "H")

            native_metrics, native_results = summarize_engine_results(fixtures, predictions)
            self.assertEqual(native_metrics["exact_match"], 2)
            python_results = [
                {"id": "one", "predicted": "H"},
                {"id": "two", "predicted": "Ho"},
            ]
            parity = compare_engines(fixtures, python_results, native_results)
            self.assertEqual(parity["mismatch_count"], 1)
            self.assertEqual(parity["exact"], 1)
            self.assertEqual(parity["mismatches"][0]["id"], "two")
            self.assertEqual(parity["mismatches"][0]["distance"], 1)

    def test_native_output_with_unicode_line_separator_is_parsed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_path = self._fixture_file(directory)
            fixtures = load_fixtures(fixtures_path)
            helper = root / "unicode-native"
            helper.write_text(
                "\n".join(
                    [
                        f"#!{sys.executable}",
                        "import argparse, json",
                        "parser = argparse.ArgumentParser()",
                        "parser.add_argument('--model')",
                        "parser.add_argument('--input')",
                        "parser.add_argument('--output')",
                        "parser.add_argument('--options-json')",
                        "args = parser.parse_args()",
                        "rows = [",
                        "    {'id': 'one', 'text': 'H' + chr(0x2028) + 'i'},",
                        "    {'id': 'two', 'text': 'Hi'},",
                        "]",
                        "with open(args.output, 'w', encoding='utf-8') as handle:",
                        "    for row in rows:",
                        "        handle.write(",
                        "            json.dumps(row, ensure_ascii=False) + '\\n'",
                        "        )",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            helper.chmod(helper.stat().st_mode | stat.S_IXUSR)
            model = root / "model.mlpackage"
            model.mkdir()

            predictions = run_native_evaluator(
                fixtures_path,
                fixtures,
                helper,
                model,
                RecognitionOptions(),
            )

            self.assertEqual(set(predictions), {"one", "two"})
            self.assertEqual(predictions["one"]["text"], "H\u2028i")

    def test_rejects_bad_helpers_models_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_path = self._fixture_file(directory)
            fixtures = load_fixtures(fixtures_path)
            model = root / "model.mlpackage"
            model.mkdir()
            with self.assertRaisesRegex(ValueError, "native evaluator not found"):
                run_native_evaluator(
                    fixtures_path, fixtures, root / "missing", model, RecognitionOptions()
                )
            helper = _native_helper(root)
            with self.assertRaisesRegex(ValueError, "Core ML model not found"):
                run_native_evaluator(
                    fixtures_path,
                    fixtures,
                    helper,
                    root / "missing.mlpackage",
                    RecognitionOptions(),
                )
            bad_helper = root / "bad-helper"
            bad_helper.write_text("#!/bin/sh\nexit 4\n", encoding="utf-8")
            bad_helper.chmod(0o755)
            with self.assertRaisesRegex(RuntimeError, "exit code 4"):
                run_native_evaluator(
                    fixtures_path, fixtures, bad_helper, model, RecognitionOptions()
                )

    def test_summarize_validates_prediction_rows(self):
        fixture = EvaluationFixture(
            id="one",
            expected="H",
            document=make_document(make_stroke("a", 10, 10, 10, 90)),
        )
        with self.assertRaisesRegex(ValueError, "predictions must be an object"):
            summarize_engine_results([fixture], [])
        with self.assertRaisesRegex(ValueError, "not an object"):
            summarize_engine_results([fixture], {"one": "H"})
        with self.assertRaisesRegex(ValueError, "not a string"):
            summarize_engine_results([fixture], {"one": {"text": 4}})
        for warnings in ("none", [1], None):
            with self.subTest(warnings=warnings):
                with self.assertRaisesRegex(ValueError, "warnings"):
                    summarize_engine_results(
                        [fixture], {"one": {"text": "H", "warnings": warnings}}
                    )
        for latency in (float("nan"), float("inf"), True, "1.5"):
            with self.subTest(latency=latency):
                with self.assertRaisesRegex(ValueError, "latency"):
                    summarize_engine_results(
                        [fixture], {"one": {"text": "H", "latency_ms": latency}}
                    )

        metrics, results = summarize_engine_results(
            [fixture], {"one": {"text": "H"}}
        )
        self.assertEqual(metrics["exact_match"], 1)
        self.assertEqual(results[0]["warnings"], [])
        self.assertEqual(results[0]["latency_ms"], 0.0)

        metrics, results = summarize_engine_results(
            [fixture],
            {"one": {"text": "H", "warnings": ["kept"], "latency_ms": 1.25}},
        )
        self.assertEqual(metrics["exact_match"], 1)
        self.assertEqual(results[0]["warnings"], ["kept"])
        self.assertEqual(results[0]["latency_ms"], 1.25)

    def test_compare_engines_validates_both_result_lists(self):
        fixture = EvaluationFixture(
            id="one",
            expected="H",
            document=make_document(make_stroke("a", 10, 10, 10, 90)),
        )
        good = [{"id": "one", "predicted": "H"}]
        with self.assertRaisesRegex(ValueError, "Python results are missing"):
            compare_engines([fixture], [], good)
        with self.assertRaisesRegex(ValueError, "native results are missing"):
            compare_engines([fixture], good, [])
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            compare_engines(
                [fixture],
                [{"id": "one", "predicted": "H"}, {"id": "one", "predicted": "H"}],
                good,
            )
        with self.assertRaisesRegex(ValueError, "unexpected fixture"):
            compare_engines(
                [fixture],
                good + [{"id": "two", "predicted": "H"}],
                good,
            )
        for row, pattern in (
            ("bad", "not an object"),
            ({"id": "", "predicted": "H"}, "non-empty string id"),
            ({"id": "one", "predicted": 4}, "no predicted string"),
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, pattern):
                    compare_engines([fixture], [row], good)
        with self.assertRaisesRegex(ValueError, "mismatch_limit"):
            compare_engines([fixture], good, good, mismatch_limit=-1)

    def test_compare_engines_counts_distances_and_applies_mismatch_limit(self):
        fixtures = [
            EvaluationFixture(
                id=fixture_id,
                expected=expected,
                document=make_document(make_stroke("a", 10, 10, 10, 90)),
            )
            for fixture_id, expected in (("one", "A"), ("two", "B"), ("three", "C"))
        ]
        python_results = [
            {"id": "three", "predicted": "C"},
            {"id": "one", "predicted": "X"},
            {"id": "two", "predicted": "B"},
        ]
        native_results = [
            {"id": "one", "predicted": "A"},
            {"id": "two", "predicted": "By"},
            {"id": "three", "predicted": "Cz"},
        ]

        parity = compare_engines(fixtures, python_results, native_results)
        self.assertEqual(parity["mismatch_count"], 3)
        self.assertEqual(parity["character_edit_distance"], 3)
        self.assertEqual(parity["mismatches_truncated"], 0)
        self.assertEqual(
            [item["id"] for item in parity["mismatches"]],
            ["one", "two", "three"],
        )

        limited = compare_engines(
            fixtures, python_results, native_results, mismatch_limit=1
        )
        self.assertEqual(len(limited["mismatches"]), 1)
        self.assertEqual(limited["mismatches"][0]["id"], "one")
        self.assertEqual(limited["mismatches_truncated"], 2)

        hidden = compare_engines(
            fixtures, python_results, native_results, mismatch_limit=0
        )
        self.assertEqual(hidden["mismatches"], [])
        self.assertEqual(hidden["mismatches_truncated"], 3)

        empty = compare_engines([], [], [])
        self.assertEqual(empty["count"], 0)
        self.assertEqual(empty["exact_rate"], 0.0)
        self.assertEqual(empty["mismatches"], [])

        for limit in (True, 1.5, "1"):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "mismatch_limit"):
                    compare_engines(fixtures, python_results, native_results, mismatch_limit=limit)

    def test_summary_reports_parity_and_baseline(self):
        report = {
            "count": 1,
            "engine": "python-torch",
            "metrics": score_predictions(["Hi"], ["Ho"]),
            "results": [
                {
                    "id": "a",
                    "expected": "Hi",
                    "predicted": "Ho",
                    "exact": False,
                    "cer": 0.5,
                    "warnings": [],
                }
            ],
            "parity": {
                "count": 1,
                "exact": 0,
                "exact_rate": 0.0,
                "mismatch_count": 1,
                "character_edit_distance": 1,
                "mismatches": [{"id": "a", "python": "Ho", "native": "Hi"}],
                "mismatches_truncated": 0,
            },
            "baseline": {
                "ok": False,
                "regressions": [
                    {
                        "metric": "cer",
                        "baseline": 0.0,
                        "current": 0.5,
                    }
                ],
            },
        }
        summary = format_summary(report, show_classes=True)
        self.assertIn("Native parity: 0/1", summary)
        self.assertIn("Baseline comparison: REGRESSION", summary)
        self.assertIn("Per-class", summary)
        self.assertIn("Non-exact fixtures", summary)


class EvaluationCLITests(unittest.TestCase):
    def test_cli_writes_report_and_checks_parity_and_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_path = Path(directory) / "fixtures.jsonl"
            _write_lines(fixtures_path, [_fixture_line("one", "H")])
            helper = _native_helper(root)
            model = root / "model.mlpackage"
            model.mkdir()
            report_path = root / "eval.report.json"
            baseline_path = root / "baseline.report.json"
            classifier = FakeClassifier([[("H", 0.99)]])

            with mock.patch.object(
                evaluation, "_load_checkpoint_classifier", return_value=classifier
            ):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    code = evaluation.main(
                        [
                            str(fixtures_path),
                            "--checkpoint",
                            str(root / "model.pth"),
                            "--native-eval",
                            str(helper),
                            "--model",
                            str(model),
                            "--report",
                            str(report_path),
                            "--json",
                        ]
                    )
                self.assertEqual(code, 0)
                report = json.loads(stdout.getvalue())
                self.assertEqual(report["engine"], "python-torch")
                self.assertEqual(report["metrics"]["exact_match"], 1)
                self.assertEqual(report["native"]["engine"], "native-coreml")
                self.assertEqual(report["parity"]["mismatch_count"], 0)
                self.assertTrue(report_path.is_file())
                baseline_payload = json.loads(report_path.read_text(encoding="utf-8"))

                # Re-baseline a passing fixture, then degrade the expectation
                # with the same fixture id to trigger a regression failure.
                baseline_path.write_text(
                    json.dumps(baseline_payload), encoding="utf-8"
                )
                _write_lines(fixtures_path, [_fixture_line("one", "i")])
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    degraded = evaluation.main(
                        [
                            str(fixtures_path),
                            "--checkpoint",
                            str(root / "model.pth"),
                            "--baseline",
                            str(baseline_path),
                            "--report",
                            str(report_path),
                        ]
                    )
                self.assertEqual(degraded, 1)
                self.assertIn("REGRESSION", stdout.getvalue())
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertFalse(report["baseline"]["ok"])

    def test_cli_parity_mismatch_limit_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_path = Path(directory) / "fixtures.jsonl"
            _write_lines(fixtures_path, [_fixture_line("one", "H")])
            helper = _native_helper(
                root,
                "        if fixture_id == 'one': text = 'G'",
            )
            model = root / "model.mlpackage"
            model.mkdir()
            classifier = FakeClassifier([[("H", 0.99)]])
            with mock.patch.object(
                evaluation, "_load_checkpoint_classifier", return_value=classifier
            ):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    code = evaluation.main(
                        [
                            str(fixtures_path),
                            "--checkpoint",
                            str(root / "model.pth"),
                            "--native-eval",
                            str(helper),
                            "--model",
                            str(model),
                            "--parity-mismatch-limit",
                            "0",
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertIn("native parity", stdout.getvalue().lower())

                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    allowed = evaluation.main(
                        [
                            str(fixtures_path),
                            "--checkpoint",
                            str(root / "model.pth"),
                            "--native-eval",
                            str(helper),
                            "--model",
                            str(model),
                            "--max-parity-mismatches",
                            "1",
                        ]
                    )
                self.assertEqual(allowed, 0)

                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        evaluation.main([str(fixtures_path)])
                self.assertEqual(caught.exception.code, 2)

                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        evaluation.main(
                            [
                                str(fixtures_path),
                                "--native-eval",
                                str(helper),
                            ]
                        )

                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        evaluation.main(
                            [
                                str(fixtures_path),
                                "--checkpoint",
                                str(root / "model.pth"),
                                "--model",
                                str(model),
                            ]
                        )

    def test_cli_returns_two_for_missing_fixture_file(self):
        # Model validation happens before fixture loading, so use an existing
        # dummy model path to exercise the fixture error path.
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.mlpackage"
            model.mkdir()
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = evaluation.main(
                    [
                        str(Path(directory) / "missing.fixtures.jsonl"),
                        "--native-eval",
                        str(Path(directory) / "missing-helper"),
                        "--model",
                        str(model),
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("fixture file not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
