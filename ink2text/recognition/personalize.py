"""On-device correction memory for personalising handwriting recognition.

When a user overrides a character manually, the engine records a compact
downsampled feature of that character's rendered crop in a local JSON file.
Later crops are compared with those prototypes and a matching label receives
a soft boost before beam decoding.  Only small feature vectors are stored;
raw pixels and text never leave the machine.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

from .charset import is_predictable

FEATURE_GRID = 12
FEATURE_SIZE = FEATURE_GRID * FEATURE_GRID
MEMORY_VERSION = 1
DEFAULT_MIN_SIMILARITY = 0.78
DEFAULT_MAX_PROTOTYPES = 500
MAX_RERANK_CONFIDENCE = 0.94
VOTE_TOLERANCE = 0.02

Candidate = tuple[str, float]


def extract_feature(image: Image.Image) -> tuple[float, ...]:
    """Downsample a 64x64 white-on-black crop into a compact unit-range vector."""
    small = image.convert("L").resize((FEATURE_GRID, FEATURE_GRID), Image.Resampling.BOX)
    values = tuple(round(value / 255.0, 6) for value in small.tobytes())
    if len(values) != FEATURE_SIZE:
        raise ValueError("unexpected feature size")
    return values


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("features must have the same length")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _validate_feature(feature: object) -> tuple[float, ...]:
    if not isinstance(feature, (list, tuple)) or len(feature) != FEATURE_SIZE:
        raise ValueError(f"feature must contain {FEATURE_SIZE} values")
    values: list[float] = []
    has_ink = False
    for value in feature:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("feature values must be numbers")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("feature values must be between 0 and 1")
        quantized = int(round(number * 255.0))
        if quantized:
            has_ink = True
        values.append(quantized / 255.0)
    if not has_ink:
        raise ValueError("feature must contain ink")
    return tuple(values)


@dataclass(frozen=True)
class Prototype:
    source: str
    char: str
    feature: tuple[float, ...]
    created: float

    def to_json(self) -> dict[str, object]:
        return {
            "source": self.source,
            "char": self.char,
            "feature": [int(round(value * 255.0)) for value in self.feature],
            "created": round(self.created, 3),
        }


def _finite_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("created must be a finite number")
    try:
        timestamp = float(value)
    except OverflowError as error:
        raise ValueError("created must be a finite number") from error
    if not math.isfinite(timestamp):
        raise ValueError("created must be a finite number")
    return timestamp


class CorrectionMemory:
    """Thread-safe local store of corrected character prototypes."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
    ) -> None:
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0 and 1")
        if max_prototypes < 1:
            raise ValueError("max_prototypes must be at least 1")
        self.path = Path(path).expanduser() if path is not None else None
        self.min_similarity = float(min_similarity)
        self.max_prototypes = int(max_prototypes)
        self.load_error: str | None = None
        self._mutex = threading.RLock()
        self._items: OrderedDict[str, Prototype] = OrderedDict()
        if self.path is not None:
            self._load()

    def __len__(self) -> int:
        with self._mutex:
            return len(self._items)

    def record(
        self,
        source: str,
        feature: Sequence[float],
        char: str,
        *,
        created: float | None = None,
    ) -> None:
        """Learn or replace one corrected crop prototype."""
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        if not isinstance(char, str) or not is_predictable(char):
            raise ValueError("char must be a single printable, non-space character")
        values = _validate_feature(feature)
        timestamp = time.time() if created is None else _finite_timestamp(created)

        with self._mutex:
            if source in self._items:
                del self._items[source]
            self._items[source] = Prototype(source, char, values, timestamp)
            while len(self._items) > self.max_prototypes:
                self._items.popitem(last=False)
            self._save()

    def remove(self, source: str) -> bool:
        """Drop one learned prototype; returns whether it existed."""
        with self._mutex:
            removed = self._items.pop(source, None) is not None
            if removed:
                self._save()
            return removed

    def clear(self) -> None:
        with self._mutex:
            self._items.clear()
            self.load_error = None
            self._save()

    def stats(self) -> dict[str, object]:
        with self._mutex:
            counts: dict[str, int] = {}
            for prototype in self._items.values():
                counts[prototype.char] = counts.get(prototype.char, 0) + 1
        characters = [
            {"char": char, "count": count}
            for char, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        ]
        return {"count": sum(counts.values()), "characters": characters}

    def rerank(
        self,
        candidates: Sequence[Candidate],
        feature: Sequence[float] | None,
        *,
        top_k: int,
    ) -> list[Candidate]:
        """Give the best matching corrected character a soft confidence floor."""
        limit = max(1, int(top_k))
        baseline = list(candidates)[:limit]
        if feature is None:
            return baseline

        with self._mutex:
            prototypes = list(self._items.values())
        if not prototypes:
            return baseline

        matches: dict[str, list[float]] = {}
        for prototype in prototypes:
            similarity = cosine_similarity(feature, prototype.feature)
            if similarity >= self.min_similarity:
                matches.setdefault(prototype.char, []).append(similarity)
        if not matches:
            return baseline

        top_similarity = max(max(scores) for scores in matches.values())
        contenders = [
            (char, scores)
            for char, scores in matches.items()
            if max(scores) >= top_similarity - VOTE_TOLERANCE
        ]
        best_char, best_scores = max(
            contenders,
            key=lambda item: (len(item[1]), max(item[1])),
        )
        best_similarity = max(best_scores)

        weight = (best_similarity - self.min_similarity) / max(
            1e-9, 1.0 - self.min_similarity
        )
        weight = min(1.0, max(0.0, weight))
        memory_confidence = min(
            MAX_RERANK_CONFIDENCE,
            weight * (0.80 + 0.19 * best_similarity),
        )

        scores: dict[str, float] = {}
        for char, confidence in baseline:
            scores[char] = max(scores.get(char, 0.0), float(confidence))
        if memory_confidence > scores.get(best_char, 0.0):
            scores[best_char] = round(memory_confidence, 6)
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:limit]

    def _load(self) -> None:
        assert self.path is not None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as error:
            self.load_error = str(error)
            return
        version = raw.get("version") if isinstance(raw, dict) else None
        if type(version) is not int or version != MEMORY_VERSION:
            self.load_error = "unsupported correction memory format"
            return
        prototypes = raw.get("prototypes")
        if not isinstance(prototypes, list):
            self.load_error = "correction memory prototypes must be a list"
            return

        with self._mutex:
            for item in prototypes:
                try:
                    if not isinstance(item, dict):
                        raise ValueError("prototype must be an object")
                    source = item.get("source")
                    char = item.get("char")
                    raw_feature = item.get("feature")
                    created = item.get("created", 0.0)
                    if not isinstance(source, str) or not source:
                        raise ValueError("prototype source is invalid")
                    if not isinstance(char, str) or not is_predictable(char):
                        raise ValueError("prototype char is invalid")
                    if not isinstance(raw_feature, list):
                        raise ValueError("prototype feature is invalid")
                    scaled: list[float] = []
                    for value in raw_feature:
                        if (
                            isinstance(value, bool)
                            or not isinstance(value, (int, float))
                            or not 0 <= value <= 255
                        ):
                            raise ValueError("prototype feature value is invalid")
                        scaled.append(float(value) / 255.0)
                    values = _validate_feature(scaled)
                    timestamp = _finite_timestamp(created)
                except (TypeError, ValueError):
                    continue
                if source in self._items:
                    del self._items[source]
                self._items[source] = Prototype(source, char, values, timestamp)
                while len(self._items) > self.max_prototypes:
                    self._items.popitem(last=False)

    def _save(self) -> None:
        if self.path is None:
            return
        payload = {
            "version": MEMORY_VERSION,
            "prototypes": [prototype.to_json() for prototype in self._items.values()],
        }
        temporary: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
            self.load_error = None
        except OSError as error:
            if temporary is not None:
                try:
                    temporary.unlink()
                except OSError:
                    pass
            self.load_error = str(error)
