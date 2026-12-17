"""Whole-canvas recognition: strokes in, positioned characters out."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from .charset import SPACE
from .decode import (
    Candidate,
    ContextModel,
    LockStore,
    decode,
    normalize_candidates,
)
from .personalize import CorrectionMemory, extract_feature
from .render import render_cluster
from .segment import LineCluster, segment
from .strokes import BBox, InkDocument
from ..version import PROTOCOL_VERSION, __version__


class Classifier(Protocol):
    """Minimal interface implemented by torch, ONNX, and test classifiers."""

    available: bool

    def predict(self, images: list[Image.Image]) -> list[list[Candidate]]:
        ...


class UnavailableClassifier:
    """Placeholder used when no checkpoint is configured."""

    available = False

    def predict(self, images: list[Image.Image]) -> list[list[Candidate]]:
        return [[] for _ in images]


@dataclass(frozen=True)
class RecognitionOptions:
    top_k: int = 5
    lock_threshold: float | None = None
    stable_frames: int | None = None
    context: bool = True
    space_ratio: float = 0.60
    char_gap_ratio: float = 0.30
    line_gap_ratio: float = 0.45

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        if self.lock_threshold is not None and not 0.0 <= self.lock_threshold <= 1.0:
            raise ValueError("lock_threshold must be between 0 and 1")
        if self.stable_frames is not None and not 1 <= self.stable_frames <= 10:
            raise ValueError("stable_frames must be between 1 and 10")
        if not isinstance(self.context, bool):
            raise ValueError("context must be a boolean")
        for name in ("space_ratio", "char_gap_ratio", "line_gap_ratio"):
            value = getattr(self, name)
            if not 0.0 <= value <= 2.0:
                raise ValueError(f"{name} must be between 0 and 2")

    @classmethod
    def from_dict(cls, payload: object) -> RecognitionOptions:
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise ValueError("options must be an object")

        allowed = {
            "top_k",
            "lock_threshold",
            "stable_frames",
            "context",
            "space_ratio",
            "char_gap_ratio",
            "line_gap_ratio",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown option(s): {', '.join(unknown)}")

        values: dict[str, object] = {}
        if "top_k" in payload:
            values["top_k"] = _as_int(payload["top_k"], "top_k")
        if "lock_threshold" in payload:
            values["lock_threshold"] = _as_float(payload["lock_threshold"], "lock_threshold")
        if "stable_frames" in payload:
            values["stable_frames"] = _as_int(payload["stable_frames"], "stable_frames")
        if "context" in payload:
            value = payload["context"]
            if not isinstance(value, bool):
                raise ValueError("context must be a boolean")
            values["context"] = value
        for name in ("space_ratio", "char_gap_ratio", "line_gap_ratio"):
            if name in payload:
                values[name] = _as_float(payload[name], name)

        return cls(**values)


@dataclass
class CharacterResult:
    char: str
    id: str
    bbox: BBox
    candidates: list[Candidate] = field(default_factory=list)
    confidence: float = 0.0
    locked: bool = False
    stale: bool = False

    def to_json(self) -> dict:
        return {
            "char": self.char,
            "id": self.id,
            "bbox": self.bbox.to_list(),
            "candidates": [
                {"char": char, "confidence": round(probability, 6)}
                for char, probability in self.candidates
            ],
            "confidence": round(self.confidence, 6),
            "locked": self.locked,
            "stale": self.stale,
        }


@dataclass
class LineResult:
    bbox: BBox
    characters: list[CharacterResult] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "bbox": self.bbox.to_list(),
            "characters": [character.to_json() for character in self.characters],
        }


@dataclass
class RecognitionResult:
    text: str
    lines: list[LineResult] = field(default_factory=list)
    latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "protocol": PROTOCOL_VERSION,
            "version": __version__,
            "text": self.text,
            "lines": [line.to_json() for line in self.lines],
            "latency_ms": round(self.latency_ms, 2),
            "warnings": list(self.warnings),
        }


class Engine:
    """Thread-safe recognition engine shared by the CLI, bridge, and UI."""

    def __init__(
        self,
        classifier: Classifier,
        *,
        context: ContextModel | None = None,
        lock_store: LockStore | None = None,
        corrections: CorrectionMemory | None = None,
    ) -> None:
        self.classifier = classifier
        self.context = context
        self.locks = lock_store or LockStore()
        self.corrections = (
            corrections if corrections is not None else CorrectionMemory()
        )
        self._features: OrderedDict[str, dict[str, tuple[float, ...]]] = OrderedDict()
        self._mutex = threading.RLock()

    def lock_character(self, document_id: str, character_id: str, char: str) -> None:
        """Lock one character from an explicit user choice and learn its crop."""
        with self._mutex:
            key = _lock_key_parts(document_id, character_id)
            self.locks.force_lock(key, char)
            feature = self._features.get(document_id, {}).get(character_id)
            if feature is not None:
                self.corrections.record(key, feature, char)

    def unlock_character(self, document_id: str, character_id: str) -> None:
        """Return one character to automatic decoding and forget its override."""
        with self._mutex:
            key = _lock_key_parts(document_id, character_id)
            self.locks.release(key)
            self.corrections.remove(key)

    def correction_stats(self) -> dict[str, object]:
        return self.corrections.stats()

    def clear_corrections(self) -> None:
        """Forget every locally learned correction prototype."""
        with self._mutex:
            self.corrections.clear()

    def _remember_features(
        self,
        document_id: str,
        features: dict[str, tuple[float, ...]],
    ) -> None:
        self._features[document_id] = features
        self._features.move_to_end(document_id)
        while len(self._features) > 8:
            self._features.popitem(last=False)

    def recognize(
        self,
        document: InkDocument,
        options: RecognitionOptions | None = None,
    ) -> RecognitionResult:
        options = options or RecognitionOptions()
        started = time.perf_counter()
        lock_threshold = (
            options.lock_threshold
            if options.lock_threshold is not None
            else self.locks.threshold
        )
        stable_frames = (
            options.stable_frames
            if options.stable_frames is not None
            else self.locks.stable_frames
        )

        with self._mutex:
            lines = segment(
                document,
                space_ratio=options.space_ratio,
                char_gap_ratio=options.char_gap_ratio,
                line_gap_ratio=options.line_gap_ratio,
            )
            clusters = [cluster for line in lines for cluster in line.characters]
            images = [render_cluster(cluster) for cluster in clusters]
            features = [extract_feature(image) for image in images]
            self._remember_features(
                document.document_id,
                {
                    cluster.id: feature
                    for cluster, feature in zip(clusters, features)
                },
            )
            raw = self.classifier.predict(images) if images else []
            if len(raw) != len(images):
                raise RuntimeError(
                    f"classifier returned {len(raw)} results for {len(images)} crops"
                )

            warnings: list[str] = []
            if not getattr(self.classifier, "available", True):
                warnings.append("recognition model is not loaded")

            line_results: list[LineResult] = []
            offset = 0
            missing = 0

            for line in lines:
                line_candidates: list[list[Candidate]] = []
                for index in range(len(line.characters)):
                    position = offset + index
                    candidates = normalize_candidates(raw[position], options.top_k)
                    if len(self.corrections):
                        candidates = self.corrections.rerank(
                            candidates, features[position], top_k=options.top_k
                        )
                        candidates = normalize_candidates(candidates, options.top_k)
                    line_candidates.append(candidates)
                offset += len(line.characters)

                locked = {
                    index: char
                    for index, cluster in enumerate(line.characters)
                    if (char := self.locks.locked_char(_lock_key(document, cluster.id)))
                    is not None
                }
                spaces = [cluster.space_before for cluster in line.characters]
                chars = decode(
                    line_candidates,
                    locked=locked,
                    context=self.context if options.context else None,
                    spaces_before=spaces,
                )

                characters: list[CharacterResult] = []
                for cluster, candidates, char in zip(line.characters, line_candidates, chars):
                    confidence = dict(candidates).get(char, 0.0)
                    evidence_char = candidates[0][0] if candidates else ""
                    evidence_confidence = candidates[0][1] if candidates else 0.0
                    if not candidates:
                        missing += 1

                    effective, is_locked, stale = self.locks.observe(
                        _lock_key(document, cluster.id),
                        char,
                        confidence,
                        evidence_char=evidence_char or None,
                        evidence_confidence=evidence_confidence,
                        threshold=lock_threshold,
                        stable_frames=stable_frames,
                    )
                    if is_locked:
                        char = effective

                    characters.append(
                        CharacterResult(
                            char=char,
                            id=cluster.id,
                            bbox=cluster.bbox,
                            candidates=candidates,
                            confidence=confidence,
                            locked=is_locked,
                            stale=stale,
                        )
                    )

                line_results.append(LineResult(line.bbox, characters))

            if missing:
                warnings.append(f"{missing} character(s) had no model candidates")

            text = _assemble_text(lines, line_results)
            latency = (time.perf_counter() - started) * 1000.0
            return RecognitionResult(text, line_results, latency, warnings)


def _lock_key(document: InkDocument, cluster_id: str) -> str:
    return _lock_key_parts(document.document_id, cluster_id)


def _lock_key_parts(document_id: str, cluster_id: str) -> str:
    if not isinstance(document_id, str):
        raise ValueError("document_id must be a string")
    if not isinstance(cluster_id, str) or not cluster_id:
        raise ValueError("character id must not be empty")
    if document_id:
        return f"{document_id}:{cluster_id}"
    return cluster_id


def _assemble_text(lines: list[LineCluster], results: list[LineResult]) -> str:
    rendered: list[str] = []
    for line, line_result in zip(lines, results):
        parts: list[str] = []
        for cluster, character in zip(line.characters, line_result.characters):
            if cluster.space_before and parts:
                parts.append(SPACE)
            parts.append(character.char)
        rendered.append("".join(parts))
    return "\n".join(rendered)


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)
