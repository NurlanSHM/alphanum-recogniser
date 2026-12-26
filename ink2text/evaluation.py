"""Offline evaluation harness for local handwriting fixtures.

This module is deliberately torch-free at import time. It loads JSONL fixtures
of whole-canvas stroke documents and expected text, scores them with the same
Python recognition pipeline used by the bridge, optionally compares the
results with the native Core ML evaluator, and supports baseline regression
checks.

Fixtures and reports can contain personal handwriting and text. Keep them
outside git; see ``docs/EVALUATION.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .recognition.charset import CLASSES, INDEX, PRINTABLE_ASCII
from .recognition.decode import load_context
from .recognition.engine import Engine, RecognitionOptions
from .recognition.personalize import CorrectionMemory
from .recognition.strokes import DocumentError, InkDocument
from .version import __version__

REPORT_SCHEMA = 1
DEFAULT_CONFUSION_LIMIT = 25
DEFAULT_PARITY_MISMATCH_LIMIT = 0
NATIVE_EVAL_PRODUCT = "ink2text-native-eval"

_FIXTURE_KEYS = {"id", "expected", "document", "tags", "source", "notes"}
MAX_FIXTURE_ID_LENGTH = 200


def _jsonl_lines(text: str) -> list[str]:
    """Split JSONL on LF only so JSON strings may contain U+2028/U+2029."""
    return text.split("\n")


class FixtureError(ValueError):
    """Raised when a local evaluation fixture file is malformed."""


@dataclass(frozen=True)
class EvaluationFixture:
    """One labelled whole-canvas document from a JSONL fixture file."""

    id: str
    expected: str
    document: InkDocument
    tags: tuple[str, ...] = ()
    source: str | None = None
    notes: str | None = None


def _validate_expected(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise FixtureError(f"{where}: expected must be a string")
    for index, char in enumerate(value):
        if char == "\n" or char in PRINTABLE_ASCII:
            continue
        raise FixtureError(
            f"{where}: expected[{index}] is not printable ASCII or newline: {char!r}"
        )
    return value


def load_fixtures(path: str | Path) -> list[EvaluationFixture]:
    """Load and validate a JSONL fixture file.

    Each non-empty line is one JSON object with a required ``expected`` string
    and ``document`` object (the protocol-1 request body). Optional fields are
    ``id``, ``tags``, ``source``, and ``notes``. Fixture documents are isolated
    by overriding ``document.document_id`` with the fixture id.
    """
    source_path = Path(path).expanduser()
    if not source_path.is_file():
        raise FixtureError(f"fixture file not found: {source_path}")

    fixtures: list[EvaluationFixture] = []
    seen_ids: set[str] = set()
    record_index = 0
    try:
        lines = _jsonl_lines(source_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as error:
        raise FixtureError(f"could not read fixture file {source_path}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        record_index += 1
        where = f"{source_path}:{line_number}"
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise FixtureError(f"{where}: invalid JSON: {error.msg}") from error
        if not isinstance(payload, dict):
            raise FixtureError(f"{where}: fixture must be a JSON object")
        unknown = sorted(set(payload) - _FIXTURE_KEYS)
        if unknown:
            raise FixtureError(
                f"{where}: unknown fixture field(s): {', '.join(unknown)}"
            )
        if "expected" not in payload:
            raise FixtureError(f"{where}: missing required field 'expected'")
        if "document" not in payload:
            raise FixtureError(f"{where}: missing required field 'document'")

        raw_id = payload.get("id")
        if raw_id is None:
            fixture_id = f"fixture-{record_index:04d}"
        else:
            if not isinstance(raw_id, str) or not raw_id:
                raise FixtureError(f"{where}: id must be a non-empty string")
            fixture_id = raw_id
        if len(fixture_id) > MAX_FIXTURE_ID_LENGTH:
            raise FixtureError(
                f"{where}: id must be at most {MAX_FIXTURE_ID_LENGTH} characters"
            )
        if fixture_id in seen_ids:
            raise FixtureError(f"{where}: duplicate fixture id: {fixture_id}")
        seen_ids.add(fixture_id)

        expected = _validate_expected(payload.get("expected"), where)

        raw_tags = payload.get("tags", [])
        if raw_tags is None:
            raw_tags = []
        if not isinstance(raw_tags, list) or any(
            not isinstance(tag, str) for tag in raw_tags
        ):
            raise FixtureError(f"{where}: tags must be an array of strings")
        tags = tuple(raw_tags)

        source = payload.get("source")
        if source is not None and not isinstance(source, str):
            raise FixtureError(f"{where}: source must be a string")
        notes = payload.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise FixtureError(f"{where}: notes must be a string")

        try:
            document = InkDocument.from_json(payload.get("document"))
        except (DocumentError, ValueError) as error:
            raise FixtureError(f"{where}: invalid document: {error}") from error
        document.document_id = fixture_id

        fixtures.append(
            EvaluationFixture(
                id=fixture_id,
                expected=expected,
                document=document,
                tags=tags,
                source=source,
                notes=notes,
            )
        )

    if not fixtures:
        raise FixtureError(f"fixture file contains no fixtures: {source_path}")
    return fixtures


@dataclass(frozen=True)
class _Edit:
    kind: str
    expected: str | None
    predicted: str | None


def _align(expected: str, predicted: str) -> list[_Edit]:
    """Compute a deterministic Levenshtein alignment of two strings."""
    rows = len(expected) + 1
    cols = len(predicted) + 1
    distances = [[0] * cols for _ in range(rows)]
    for row in range(rows):
        distances[row][0] = row
    for col in range(cols):
        distances[0][col] = col

    for row in range(1, rows):
        for col in range(1, cols):
            substitution = distances[row - 1][col - 1] + (
                0 if expected[row - 1] == predicted[col - 1] else 1
            )
            deletion = distances[row - 1][col] + 1
            insertion = distances[row][col - 1] + 1
            distances[row][col] = min(substitution, deletion, insertion)

    edits: list[_Edit] = []
    row = len(expected)
    col = len(predicted)
    while row > 0 or col > 0:
        if row > 0 and col > 0:
            substitution = distances[row - 1][col - 1] + (
                0 if expected[row - 1] == predicted[col - 1] else 1
            )
            if distances[row][col] == substitution:
                left = expected[row - 1]
                right = predicted[col - 1]
                edits.append(
                    _Edit("match" if left == right else "substitute", left, right)
                )
                row -= 1
                col -= 1
                continue
        if row > 0 and distances[row][col] == distances[row - 1][col] + 1:
            edits.append(_Edit("delete", expected[row - 1], None))
            row -= 1
            continue
        edits.append(_Edit("insert", None, predicted[col - 1]))
        col -= 1
    edits.reverse()
    return edits


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def _rounded(value: float) -> float:
    return round(value, 6)


def _signal_metrics(
    expected_count: int, predicted_count: int, matched_count: int
) -> dict[str, object]:
    precision = _ratio(matched_count, predicted_count)
    recall = _ratio(matched_count, expected_count)
    return {
        "expected": expected_count,
        "predicted": predicted_count,
        "matched": matched_count,
        "precision": _rounded(precision),
        "recall": _rounded(recall),
        "f1": _rounded(_f1(precision, recall)),
    }


def score_predictions(
    expected: Sequence[str],
    predicted: Sequence[str],
    *,
    confusion_limit: int = DEFAULT_CONFUSION_LIMIT,
) -> dict[str, object]:
    """Compute whole-string, 95-class, spacing, line-break, and confusion metrics."""
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted sequences must have the same length")
    if confusion_limit < 0:
        raise ValueError("confusion_limit must not be negative")

    if not expected:
        return {
            "count": 0,
            "characters": 0,
            "predicted_characters": 0,
            "distance": 0,
            "cer": 0.0,
            "character_accuracy": 0.0,
            "exact_match": 0,
            "exact_match_rate": 0.0,
            "classes_evaluated": 0,
            "classes_unseen": list(CLASSES),
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "weighted_f1": 0.0,
            "per_class": {
                char: {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": 0,
                    "predicted": 0,
                    "matched": 0,
                }
                for char in CLASSES
            },
            "confusions": [],
            "spacing": _signal_metrics(0, 0, 0),
            "line_breaks": _signal_metrics(0, 0, 0),
            "line_count_exact": 0,
            "line_count_exact_rate": 0.0,
        }

    total_distance = 0
    exact_matches = 0
    line_count_exact = 0
    total_expected_chars = 0
    total_predicted_chars = 0
    expected_chars = {char: 0 for char in CLASSES}
    predicted_chars = {char: 0 for char in CLASSES}
    matched_chars = {char: 0 for char in CLASSES}
    expected_spaces = 0
    predicted_spaces = 0
    matched_spaces = 0
    expected_newlines = 0
    predicted_newlines = 0
    matched_newlines = 0
    confusion_counts: dict[tuple[str, str], int] = {}

    for reference, hypothesis in zip(expected, predicted):
        total_expected_chars += len(reference)
        total_predicted_chars += len(hypothesis)
        if reference == hypothesis:
            exact_matches += 1
        if reference.count("\n") == hypothesis.count("\n"):
            line_count_exact += 1
        expected_spaces += reference.count(" ")
        predicted_spaces += hypothesis.count(" ")
        expected_newlines += reference.count("\n")
        predicted_newlines += hypothesis.count("\n")
        for char in reference:
            if char in INDEX:
                expected_chars[char] += 1
        for char in hypothesis:
            if char in INDEX:
                predicted_chars[char] += 1

        edits = _align(reference, hypothesis)
        total_distance += sum(1 for edit in edits if edit.kind != "match")
        for edit in edits:
            if edit.kind == "match":
                char = edit.expected or ""
                if char in INDEX:
                    matched_chars[char] += 1
                if char == " ":
                    matched_spaces += 1
                elif char == "\n":
                    matched_newlines += 1
            elif edit.kind == "substitute":
                left = edit.expected or ""
                right = edit.predicted or ""
                if left in INDEX and right in INDEX:
                    confusion_counts[(left, right)] = (
                        confusion_counts.get((left, right), 0) + 1
                    )
                elif left == "\n" or right == "\n":
                    confusion_counts[(left, right)] = (
                        confusion_counts.get((left, right), 0) + 1
                    )

    per_class: dict[str, dict[str, object]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0
    seen: list[str] = []
    unseen: list[str] = []
    for char in CLASSES:
        support = expected_chars[char]
        predicted_count = predicted_chars[char]
        matched = matched_chars[char]
        precision = _ratio(matched, predicted_count)
        recall = _ratio(matched, support)
        f1 = _f1(precision, recall)
        per_class[char] = {
            "precision": _rounded(precision),
            "recall": _rounded(recall),
            "f1": _rounded(f1),
            "support": support,
            "predicted": predicted_count,
            "matched": matched,
        }
        if support > 0:
            seen.append(char)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            weighted_precision += precision * support
            weighted_recall += recall * support
            weighted_f1 += f1 * support
        else:
            unseen.append(char)

    total = len(expected)
    macro_precision = sum(precisions) / len(seen) if seen else 0.0
    macro_recall = sum(recalls) / len(seen) if seen else 0.0
    macro_f1 = sum(f1_scores) / len(seen) if seen else 0.0
    support_total = sum(expected_chars.values())
    weighted_precision = (
        weighted_precision / support_total if support_total > 0 else 0.0
    )
    weighted_recall = weighted_recall / support_total if support_total > 0 else 0.0
    weighted_f1 = weighted_f1 / support_total if support_total > 0 else 0.0

    cer = total_distance / max(1, total_expected_chars)
    if total_expected_chars == 0:
        cer = 0.0 if total_distance == 0 else 1.0

    pairs = sorted(confusion_counts.items(), key=lambda item: (-item[1], item[0]))
    confusions = [
        {"expected": left, "predicted": right, "count": count}
        for (left, right), count in pairs[:confusion_limit]
    ]

    return {
        "count": total,
        "characters": total_expected_chars,
        "predicted_characters": total_predicted_chars,
        "distance": total_distance,
        "cer": _rounded(cer),
        "character_accuracy": _rounded(1.0 - cer),
        "exact_match": exact_matches,
        "exact_match_rate": _rounded(exact_matches / total),
        "classes_evaluated": len(seen),
        "classes_unseen": unseen,
        "macro_precision": _rounded(macro_precision),
        "macro_recall": _rounded(macro_recall),
        "macro_f1": _rounded(macro_f1),
        "weighted_precision": _rounded(weighted_precision),
        "weighted_recall": _rounded(weighted_recall),
        "weighted_f1": _rounded(weighted_f1),
        "per_class": per_class,
        "confusions": confusions,
        "spacing": _signal_metrics(
            expected_spaces, predicted_spaces, matched_spaces
        ),
        "line_breaks": _signal_metrics(
            expected_newlines, predicted_newlines, matched_newlines
        ),
        "line_count_exact": line_count_exact,
        "line_count_exact_rate": _rounded(line_count_exact / total),
    }


def options_to_dict(options: RecognitionOptions) -> dict[str, object]:
    return {
        "top_k": options.top_k,
        "lock_threshold": options.lock_threshold,
        "stable_frames": options.stable_frames,
        "context": options.context,
        "space_ratio": options.space_ratio,
        "char_gap_ratio": options.char_gap_ratio,
        "line_gap_ratio": options.line_gap_ratio,
    }


def options_to_swift_dict(options: RecognitionOptions) -> dict[str, object]:
    payload: dict[str, object] = {
        "top_k": options.top_k,
        "context": options.context,
        "space_ratio": options.space_ratio,
        "char_gap_ratio": options.char_gap_ratio,
        "line_gap_ratio": options.line_gap_ratio,
    }
    if options.lock_threshold is not None:
        payload["lock_threshold"] = options.lock_threshold
    if options.stable_frames is not None:
        payload["stable_frames"] = options.stable_frames
    return payload


def _document_for_fixture(fixture: EvaluationFixture) -> InkDocument:
    document = fixture.document
    return InkDocument(
        width=document.width,
        height=document.height,
        strokes=list(document.strokes),
        brush_size=document.brush_size,
        document_id=fixture.id,
    )


def evaluate_classifier(
    fixtures: Sequence[EvaluationFixture],
    classifier: object,
    options: RecognitionOptions | None = None,
    *,
    context: object | None = None,
    confusion_limit: int = DEFAULT_CONFUSION_LIMIT,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Run the whole-canvas Python engine on fixtures and return metrics/results.

    A fresh correction-free correction memory is used, and fixture documents
    are isolated by their fixture id. ``classifier`` follows the
    ``ink2text.recognition.engine.Classifier`` protocol.
    """
    options = options or RecognitionOptions()
    engine = Engine(
        classifier,
        context=context,
        corrections=CorrectionMemory(),
    )
    expected: list[str] = []
    predicted: list[str] = []
    results: list[dict[str, object]] = []
    for fixture in fixtures:
        result = engine.recognize(_document_for_fixture(fixture), options)
        expected.append(fixture.expected)
        predicted.append(result.text)
        results.append(
            {
                "id": fixture.id,
                "expected": fixture.expected,
                "predicted": result.text,
                "exact": result.text == fixture.expected,
                "warnings": list(result.warnings),
                "latency_ms": round(result.latency_ms, 3),
                "tags": list(fixture.tags),
            }
        )
    metrics = score_predictions(
        expected, predicted, confusion_limit=confusion_limit
    )
    for fixture, item in zip(fixtures, results):
        edits = _align(fixture.expected, item["predicted"])
        distance = sum(1 for edit in edits if edit.kind != "match")
        item["distance"] = distance
        item["cer"] = _rounded(
            distance / len(fixture.expected)
            if fixture.expected
            else (0.0 if distance == 0 else 1.0)
        )
    return metrics, results


def summarize_engine_results(
    fixtures: Sequence[EvaluationFixture],
    predictions: dict[str, dict[str, object]],
    *,
    confusion_limit: int = DEFAULT_CONFUSION_LIMIT,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Build metrics and per-fixture results from precomputed predictions."""
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be an object keyed by fixture id")
    expected: list[str] = []
    predicted: list[str] = []
    results: list[dict[str, object]] = []
    for fixture in fixtures:
        row = predictions.get(fixture.id)
        if row is None:
            raise ValueError(f"missing native prediction for fixture {fixture.id}")
        if not isinstance(row, dict):
            raise ValueError(f"prediction for fixture {fixture.id} is not an object")
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"prediction for fixture {fixture.id} is not a string")
        edits = _align(fixture.expected, text)
        distance = sum(1 for edit in edits if edit.kind != "match")
        warnings = row.get("warnings", [])
        if not isinstance(warnings, list) or not all(
            isinstance(warning, str) for warning in warnings
        ):
            raise ValueError(
                f"prediction warnings for fixture {fixture.id} must be a list of strings"
            )
        latency = row.get("latency_ms", 0.0)
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not math.isfinite(latency)
        ):
            raise ValueError(
                f"prediction latency for fixture {fixture.id} must be a finite number"
            )
        expected.append(fixture.expected)
        predicted.append(text)
        results.append(
            {
                "id": fixture.id,
                "expected": fixture.expected,
                "predicted": text,
                "exact": text == fixture.expected,
                "distance": distance,
                "cer": _rounded(
                    distance / len(fixture.expected)
                    if fixture.expected
                    else (0.0 if distance == 0 else 1.0)
                ),
                "warnings": list(warnings),
                "latency_ms": round(float(latency), 3),
                "tags": list(fixture.tags),
            }
        )
    metrics = score_predictions(
        expected, predicted, confusion_limit=confusion_limit
    )
    return metrics, results


def find_native_evaluator() -> Path:
    """Find a locally built native evaluation helper relative to the repo."""
    root = Path(__file__).resolve().parents[1]
    app = root / "apps" / "Ink2Text"
    candidates = (
        app / ".build" / "release" / NATIVE_EVAL_PRODUCT,
        app / ".build" / "debug" / NATIVE_EVAL_PRODUCT,
        app / ".build" / "arm64-apple-macosx" / "release" / NATIVE_EVAL_PRODUCT,
        app / ".build" / "arm64-apple-macosx" / "debug" / NATIVE_EVAL_PRODUCT,
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise ValueError(
        f"native evaluator not found. Build it with:\n"
        f"  cd apps/Ink2Text && swift build -c release --product {NATIVE_EVAL_PRODUCT}"
    )


def resolve_native_evaluator(value: str) -> Path:
    if value == "auto":
        return find_native_evaluator()
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(f"native evaluator not found: {path}")
    if not os.access(path, os.X_OK):
        raise ValueError(f"native evaluator is not executable: {path}")
    return path


def run_native_evaluator(
    fixtures_path: str | Path,
    fixtures: Sequence[EvaluationFixture],
    helper: str | Path,
    model: str | Path,
    options: RecognitionOptions,
) -> dict[str, dict[str, object]]:
    """Invoke the Swift native evaluator on a fixture file and parse its JSONL."""
    helper_path = (
        resolve_native_evaluator(str(helper))
        if str(helper) == "auto"
        else Path(helper).expanduser()
    )
    if not helper_path.is_file():
        raise ValueError(f"native evaluator not found: {helper_path}")
    if not os.access(helper_path, os.X_OK):
        raise ValueError(f"native evaluator is not executable: {helper_path}")
    model_path = Path(model).expanduser()
    if not model_path.exists():
        raise ValueError(f"Core ML model not found: {model_path}")

    with tempfile.TemporaryDirectory(prefix="ink2text-native-eval-") as directory:
        output_path = Path(directory) / "native.jsonl"
        command = [
            str(helper_path),
            "--model",
            str(model_path),
            "--input",
            str(Path(fixtures_path).expanduser()),
            "--output",
            str(output_path),
            "--options-json",
            json.dumps(options_to_swift_dict(options), separators=(",", ":")),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"native evaluator failed with exit code {completed.returncode}"
                + (f": {detail}" if detail else "")
            )
        if not output_path.is_file():
            raise RuntimeError("native evaluator did not write its output file")
        lines = _jsonl_lines(output_path.read_text(encoding="utf-8"))

    expected_ids = [fixture.id for fixture in fixtures]
    predictions: dict[str, dict[str, object]] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"native evaluator wrote invalid JSON on line {line_number}: {error.msg}"
            ) from error
        if not isinstance(row, dict):
            raise RuntimeError(f"native evaluator line {line_number} is not an object")
        fixture_id = row.get("id")
        if not isinstance(fixture_id, str) or fixture_id not in expected_ids:
            raise RuntimeError(
                "native evaluator returned unexpected fixture id "
                f"on line {line_number}: {fixture_id!r}"
            )
        if fixture_id in predictions:
            raise RuntimeError(f"native evaluator returned duplicate id: {fixture_id}")
        if not isinstance(row.get("text"), str):
            raise RuntimeError(
                f"native evaluator result for {fixture_id} has no text string"
            )
        predictions[fixture_id] = row
    missing = [fixture_id for fixture_id in expected_ids if fixture_id not in predictions]
    if missing:
        raise RuntimeError(
            "native evaluator omitted fixture(s): " + ", ".join(missing[:5])
            + (" ..." if len(missing) > 5 else "")
        )
    return predictions


def _result_texts(
    results: Sequence[dict[str, object]],
    fixtures: Sequence[EvaluationFixture],
    label: str,
) -> dict[str, str]:
    texts: dict[str, str] = {}
    for index, row in enumerate(results):
        if not isinstance(row, dict):
            raise ValueError(f"{label} result {index} is not an object")
        fixture_id = row.get("id")
        if not isinstance(fixture_id, str) or not fixture_id:
            raise ValueError(f"{label} result {index} has no non-empty string id")
        if fixture_id in texts:
            raise ValueError(f"{label} results contain duplicate id: {fixture_id}")
        text = row.get("predicted")
        if not isinstance(text, str):
            raise ValueError(f"{label} result for {fixture_id} has no predicted string")
        texts[fixture_id] = text
    expected_ids = {fixture.id for fixture in fixtures}
    missing = [fixture.id for fixture in fixtures if fixture.id not in texts]
    if missing:
        raise ValueError(
            f"{label} results are missing fixture(s): "
            + ", ".join(missing[:5])
            + (" ..." if len(missing) > 5 else "")
        )
    unexpected = sorted(set(texts) - expected_ids)
    if unexpected:
        raise ValueError(
            f"{label} results contain unexpected fixture id(s): "
            + ", ".join(unexpected[:5])
            + (" ..." if len(unexpected) > 5 else "")
        )
    return texts


def compare_engines(
    fixtures: Sequence[EvaluationFixture],
    python_results: Sequence[dict[str, object]],
    native_results: Sequence[dict[str, object]],
    *,
    mismatch_limit: int | None = None,
) -> dict[str, object]:
    """Compare per-fixture Python and native predicted texts."""
    if mismatch_limit is not None and (
        isinstance(mismatch_limit, bool)
        or not isinstance(mismatch_limit, int)
        or mismatch_limit < 0
    ):
        raise ValueError("mismatch_limit must be a non-negative integer")
    python_by_id = _result_texts(python_results, fixtures, "Python")
    native_by_id = _result_texts(native_results, fixtures, "native")
    mismatches: list[dict[str, object]] = []
    edit_distance = 0
    for fixture in fixtures:
        left = python_by_id[fixture.id]
        right = native_by_id[fixture.id]
        if left == right:
            continue
        distance = sum(
            1 for edit in _align(left, right) if edit.kind != "match"
        )
        edit_distance += distance
        mismatches.append(
            {
                "id": fixture.id,
                "python": left,
                "native": right,
                "distance": distance,
            }
        )
    total = len(fixtures)
    shown = mismatches if mismatch_limit is None else mismatches[:mismatch_limit]
    return {
        "count": total,
        "exact": total - len(mismatches),
        "exact_rate": _rounded((total - len(mismatches)) / total) if total else 0.0,
        "mismatch_count": len(mismatches),
        "character_edit_distance": edit_distance,
        "mismatches": shown,
        "mismatches_truncated": len(mismatches) - len(shown),
    }


_BASELINE_CHECKS: tuple[tuple[tuple[str, ...], str, bool], ...] = (
    (("cer",), "cer", True),
    (("character_accuracy",), "character_accuracy", False),
    (("exact_match_rate",), "exact_match_rate", False),
    (("macro_f1",), "macro_f1", False),
    (("weighted_f1",), "weighted_f1", False),
    (("spacing", "f1"), "spacing.f1", False),
    (("line_breaks", "f1"), "line_breaks.f1", False),
)


def _metric_value(metrics: object, path: tuple[str, ...]) -> float | None:
    value: object = metrics
    for key in path:
        if not isinstance(value, dict):
            raise ValueError(f"metric parent is not an object: {'.'.join(path)}")
        if key not in value:
            return None
        value = value[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"metric is not a finite number: {'.'.join(path)}")
    return float(value)


def _report_fixture_ids(report: dict[str, object], label: str) -> list[str]:
    raw_ids = report.get("fixture_ids")
    if not isinstance(raw_ids, list) or not all(
        isinstance(item, str) and item for item in raw_ids
    ):
        raise ValueError(f"{label} must contain a fixture_ids list of non-empty strings")
    if len(set(raw_ids)) != len(raw_ids):
        raise ValueError(f"{label} fixture_ids contain duplicates")
    return sorted(raw_ids)


def compare_to_baseline(
    report: dict[str, object],
    baseline: dict[str, object],
    *,
    tolerance: float = 0.0,
) -> dict[str, object]:
    """Check a report's primary metrics against an earlier local report."""
    if not isinstance(report, dict) or not isinstance(baseline, dict):
        raise ValueError("report and baseline must be objects")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("tolerance must be a finite non-negative number")
    current_ids = _report_fixture_ids(report, "report")
    baseline_ids = _report_fixture_ids(baseline, "baseline")
    compatible = current_ids == baseline_ids
    current_metrics = report.get("metrics")
    baseline_metrics = baseline.get("metrics")
    checks: list[dict[str, object]] = []
    regressions: list[dict[str, object]] = []
    if not isinstance(current_metrics, dict) or not isinstance(baseline_metrics, dict):
        raise ValueError("report and baseline must contain metrics objects")
    for path, name, lower_is_better in _BASELINE_CHECKS:
        current = _metric_value(current_metrics, path)
        previous = _metric_value(baseline_metrics, path)
        if current is None or previous is None:
            continue
        delta = _rounded(current - previous)
        if lower_is_better:
            regressed = current > previous + tolerance
        else:
            regressed = current < previous - tolerance
        row = {
            "metric": name,
            "baseline": _rounded(previous),
            "current": _rounded(current),
            "delta": delta,
            "lower_is_better": lower_is_better,
            "regressed": regressed,
        }
        checks.append(row)
        if regressed:
            regressions.append(row)
    if not checks:
        raise ValueError("report and baseline have no comparable metrics")
    if not compatible:
        regressions.append(
            {
                "metric": "fixture_ids",
                "baseline": baseline_ids,
                "current": current_ids,
                "delta": None,
                "regressed": True,
            }
        )
    return {
        "compatible": compatible,
        "tolerance": tolerance,
        "checks": checks,
        "regressions": regressions,
        "ok": compatible and not regressions,
    }


def _char_label(char: str) -> str:
    if char == " ":
        return "<space>"
    if char == "\n":
        return "<newline>"
    return char


def _pct(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def format_summary(report: dict[str, object], *, show_classes: bool = False) -> str:
    """Format a concise text summary of an evaluation report."""
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    lines = [
        f"Ink2Text evaluation: {report.get('count', 0)} fixture(s), "
        f"engine {report.get('engine', 'unknown')}",
        f"Exact match: {metrics.get('exact_match', 0)}/{metrics.get('count', 0)} "
        f"({_pct(metrics.get('exact_match_rate'))})",
        f"Character accuracy: {_pct(metrics.get('character_accuracy'))} | "
        f"CER: {_pct(metrics.get('cer'))} | "
        f"edit distance: {metrics.get('distance', 0)}/{metrics.get('characters', 0)}",
        f"Macro F1 (seen classes): {_pct(metrics.get('macro_f1'))} | "
        f"Weighted F1: {_pct(metrics.get('weighted_f1'))}",
    ]
    spacing = metrics.get("spacing")
    if isinstance(spacing, dict):
        lines.append(
            "Spacing: "
            f"P {_pct(spacing.get('precision'))} R {_pct(spacing.get('recall'))} "
            f"F1 {_pct(spacing.get('f1'))} "
            f"({spacing.get('matched', 0)}/{spacing.get('expected', 0)} expected, "
            f"{spacing.get('predicted', 0)} predicted)"
        )
    line_breaks = metrics.get("line_breaks")
    if isinstance(line_breaks, dict):
        lines.append(
            "Line breaks: "
            f"P {_pct(line_breaks.get('precision'))} "
            f"R {_pct(line_breaks.get('recall'))} "
            f"F1 {_pct(line_breaks.get('f1'))} "
            f"({line_breaks.get('matched', 0)}/{line_breaks.get('expected', 0)} expected, "
            f"{line_breaks.get('predicted', 0)} predicted) | "
            f"line-count exact {_pct(metrics.get('line_count_exact_rate'))}"
        )

    confusions = metrics.get("confusions", [])
    if isinstance(confusions, list) and confusions:
        lines.append("Top confusions (expected -> predicted):")
        for row in confusions[:10]:
            if isinstance(row, dict):
                lines.append(
                    f"  {_char_label(str(row.get('expected', '')))} -> "
                    f"{_char_label(str(row.get('predicted', '')))}: {row.get('count')}"
                )

    results = report.get("results", [])
    failures = [
        row for row in results if isinstance(row, dict) and not row.get("exact")
    ]
    if failures:
        lines.append(f"Non-exact fixtures: {len(failures)}")
        for row in failures[:20]:
            lines.append(
                f"  {row.get('id')}: expected {row.get('expected')!r} "
                f"predicted {row.get('predicted')!r} CER {_pct(row.get('cer'))}"
            )
            warnings = row.get("warnings")
            if isinstance(warnings, list) and warnings:
                lines.append(f"    warnings: {'; '.join(str(w) for w in warnings)}")
        if len(failures) > 20:
            lines.append(f"  ... and {len(failures) - 20} more")

    if show_classes:
        per_class = metrics.get("per_class", {})
        if isinstance(per_class, dict):
            lines.append("Per-class (95 printable ASCII classes with support):")
            for char in CLASSES:
                row = per_class.get(char)
                if not isinstance(row, dict) or not row.get("support"):
                    continue
                lines.append(
                    f"  {_char_label(char):>9} support {row.get('support', 0):>4} "
                    f"precision {_pct(row.get('precision'))} "
                    f"recall {_pct(row.get('recall'))} "
                    f"F1 {_pct(row.get('f1'))}"
                )

    parity = report.get("parity")
    if isinstance(parity, dict):
        lines.append(
            "Native parity: "
            f"{parity.get('exact', 0)}/{parity.get('count', 0)} exact "
            f"({_pct(parity.get('exact_rate'))}), "
            f"{parity.get('mismatch_count', 0)} mismatch(es), "
            f"character edit distance {parity.get('character_edit_distance', 0)}"
        )
        mismatches = parity.get("mismatches", [])
        if isinstance(mismatches, list):
            for row in mismatches[:10]:
                if isinstance(row, dict):
                    lines.append(
                        f"  {row.get('id')}: python {row.get('python')!r} "
                        f"native {row.get('native')!r}"
                    )
            if parity.get("mismatches_truncated"):
                lines.append(
                    f"  ... and {parity.get('mismatches_truncated')} more mismatch(es)"
                )

    baseline = report.get("baseline")
    if isinstance(baseline, dict):
        state = "ok" if baseline.get("ok") else "REGRESSION"
        lines.append(f"Baseline comparison: {state}")
        regressions = baseline.get("regressions", [])
        if isinstance(regressions, list):
            for row in regressions:
                if isinstance(row, dict):
                    lines.append(
                        f"  {row.get('metric')}: baseline {row.get('baseline')} "
                        f"current {row.get('current')}"
                    )
    return "\n".join(lines)


def _write_json(path: str | Path, payload: object) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def _load_checkpoint_classifier(
    checkpoint: str | Path, device: str | None = None
) -> object:
    path = Path(checkpoint).expanduser()
    if not path.is_file():
        raise ValueError(f"checkpoint not found: {path}")
    from .inknet.model import TorchClassifier

    return TorchClassifier(path, device=device)


def build_parser() -> argparse.ArgumentParser:
    defaults = RecognitionOptions()
    parser = argparse.ArgumentParser(
        prog="python -m ink2text.evaluation",
        description=(
            "Evaluate Ink2Text locally on labelled JSONL handwriting fixtures "
            "(no uploads; fixtures and reports stay on disk)."
        ),
    )
    parser.add_argument("fixtures", metavar="FIXTURES.jsonl", help="local fixture file")
    parser.add_argument("--checkpoint", help="InkNet .pth checkpoint for Python evaluation")
    parser.add_argument("--device", help="torch device for Python evaluation (cpu, mps, ...)")
    parser.add_argument(
        "--native-eval",
        metavar="PATH",
        help=(
            f"run the native Core ML evaluator as well ('auto' finds the local "
            f"build of {NATIVE_EVAL_PRODUCT})"
        ),
    )
    parser.add_argument("--model", help="Core ML .mlpackage or .mlmodelc for --native-eval")
    parser.add_argument("--report", help="write the full JSON report to this local path")
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    parser.add_argument(
        "--show-classes",
        action="store_true",
        help="print seen-class metrics in the summary",
    )
    parser.add_argument("--confusions", type=int, default=DEFAULT_CONFUSION_LIMIT)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--lock-threshold", type=float, default=defaults.lock_threshold)
    parser.add_argument("--stable-frames", type=int, default=defaults.stable_frames)
    parser.add_argument(
        "--context",
        action=argparse.BooleanOptionalAction,
        default=defaults.context,
        help="enable or disable context decoding (default: enabled)",
    )
    parser.add_argument("--space-ratio", type=float, default=defaults.space_ratio)
    parser.add_argument("--char-gap-ratio", type=float, default=defaults.char_gap_ratio)
    parser.add_argument("--line-gap-ratio", type=float, default=defaults.line_gap_ratio)
    parser.add_argument(
        "--baseline", metavar="REPORT.json", help="earlier report for regression checks"
    )
    parser.add_argument("--baseline-tolerance", type=float, default=0.0)
    parser.add_argument(
        "--max-parity-mismatches",
        type=int,
        default=DEFAULT_PARITY_MISMATCH_LIMIT,
        help="allowed Python/native text mismatches when --native-eval is used",
    )
    parser.add_argument(
        "--parity-mismatch-limit",
        type=int,
        default=50,
        help="maximum mismatches included in the parity report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.native_eval:
        parser.error("provide --checkpoint, --native-eval, or both")
    if args.native_eval and not args.model:
        parser.error("--native-eval requires --model")
    if args.model and not args.native_eval:
        parser.error("--model is only used with --native-eval")
    if args.native_eval and args.model:
        if not Path(args.model).expanduser().exists():
            parser.error(f"Core ML model not found: {args.model}")
    if args.confusions < 0:
        parser.error("--confusions must not be negative")
    if args.max_parity_mismatches < 0:
        parser.error("--max-parity-mismatches must not be negative")
    if args.parity_mismatch_limit < 0:
        parser.error("--parity-mismatch-limit must not be negative")
    if args.baseline_tolerance < 0:
        parser.error("--baseline-tolerance must not be negative")

    try:
        options = RecognitionOptions(
            top_k=args.top_k,
            lock_threshold=args.lock_threshold,
            stable_frames=args.stable_frames,
            context=args.context,
            space_ratio=args.space_ratio,
            char_gap_ratio=args.char_gap_ratio,
            line_gap_ratio=args.line_gap_ratio,
        )
    except ValueError as error:
        parser.error(str(error))

    try:
        fixtures = load_fixtures(args.fixtures)
        python_metrics: dict[str, object] | None = None
        python_results: list[dict[str, object]] | None = None
        native_section: dict[str, object] | None = None
        parity: dict[str, object] | None = None

        if args.checkpoint:
            classifier = _load_checkpoint_classifier(args.checkpoint, args.device)
            python_metrics, python_results = evaluate_classifier(
                fixtures,
                classifier,
                options,
                context=load_context(),
                confusion_limit=args.confusions,
            )

        if args.native_eval:
            native_predictions = run_native_evaluator(
                args.fixtures,
                fixtures,
                args.native_eval,
                args.model,
                options,
            )
            native_metrics, native_results = summarize_engine_results(
                fixtures,
                native_predictions,
                confusion_limit=args.confusions,
            )
            if python_metrics is not None and python_results is not None:
                parity = compare_engines(
                    fixtures,
                    python_results,
                    native_results,
                    mismatch_limit=args.parity_mismatch_limit,
                )
                native_section = {
                    "engine": "native-coreml",
                    "model": str(Path(args.model).expanduser()),
                    "metrics": native_metrics,
                    "results": native_results,
                }
            else:
                python_metrics = native_metrics
                python_results = native_results

        assert python_metrics is not None and python_results is not None
        primary_engine = (
            "python-torch"
            if args.checkpoint
            else "native-coreml"
        )
        report: dict[str, object] = {
            "schema": REPORT_SCHEMA,
            "tool": "ink2text.evaluation",
            "version": __version__,
            "created": datetime.now(timezone.utc).isoformat(),
            "fixtures": str(Path(args.fixtures).expanduser()),
            "fixture_ids": [fixture.id for fixture in fixtures],
            "count": len(fixtures),
            "engine": primary_engine,
            "options": options_to_dict(options),
            "metrics": python_metrics,
            "results": python_results,
        }
        if args.checkpoint:
            report["checkpoint"] = str(Path(args.checkpoint).expanduser())
        if native_section is not None:
            report["native"] = native_section
        if parity is not None:
            report["parity"] = parity

        baseline_result: dict[str, object] | None = None
        if args.baseline:
            baseline_path = Path(args.baseline).expanduser()
            if not baseline_path.is_file():
                raise ValueError(f"baseline report not found: {baseline_path}")
            try:
                baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid baseline JSON: {error.msg}") from error
            if not isinstance(baseline_payload, dict):
                raise ValueError("baseline report must be a JSON object")
            baseline_result = compare_to_baseline(
                report,
                baseline_payload,
                tolerance=args.baseline_tolerance,
            )
            report["baseline"] = baseline_result

        if args.report:
            _write_json(args.report, report)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(format_summary(report, show_classes=args.show_classes))

        exit_code = 0
        if baseline_result is not None and not baseline_result["ok"]:
            exit_code = 1
        if parity is not None and (
            int(parity["mismatch_count"]) > args.max_parity_mismatches
        ):
            exit_code = 1
        return exit_code
    except (FixtureError, ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
