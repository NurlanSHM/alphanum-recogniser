"""Candidate decoding, context scoring, and confidence locking."""

from __future__ import annotations

import math
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .charset import is_predictable

Candidate = tuple[str, float]

DIGITS = frozenset("0123456789")
_TRIGRAM_WEIGHT = 0.25


def normalize_candidates(raw: object, top_k: int = 5) -> list[Candidate]:
    """Validate, deduplicate, and sort one character's candidates."""
    if not isinstance(raw, (list, tuple)):
        return []

    best: dict[str, float] = {}
    for item in raw:
        if isinstance(item, dict):
            char = item.get("char")
            probability = item.get("confidence")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            char, probability = item[0], item[1]
        else:
            continue

        if not isinstance(char, str) or len(char) != 1 or not is_predictable(char):
            continue
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            continue
        value = float(probability)
        if not math.isfinite(value) or value <= 0:
            continue
        value = min(1.0, value)
        if value > best.get(char, -1.0):
            best[char] = value

    ranked = sorted(best.items(), key=lambda pair: pair[1], reverse=True)
    return ranked[: max(1, top_k)]


@dataclass(frozen=True)
class ContextModel:
    """Soft context used to separate look-alike characters.

    Word matches and character trigram scores are optional.  The word list is
    intentionally optional so technical text (codes, IDs, symbols) is not
    punished for not being English.  When trigrams are omitted they are
    derived from the word list, giving a bundled n-gram prior without another
    data file.  Model probabilities remain the primary signal.
    """

    words: frozenset[str] = field(default_factory=frozenset)
    trigrams: dict[str, float] = field(default_factory=dict)
    unknown_trigram: float = 0.0
    word_bonus: float = 2.0
    class_penalty: float = 0.5
    case_penalty: float = 0.25

    def __post_init__(self) -> None:
        if self.trigrams:
            normalized = {
                trigram.lower(): score for trigram, score in self.trigrams.items()
            }
        elif self.words:
            normalized = _derive_trigram_scores(self.words)
        else:
            normalized = {}
        object.__setattr__(self, "trigrams", normalized)

    def score_sequence(self, chars: list[str], spaces_before: list[bool] | None = None) -> float:
        if not chars:
            return 0.0

        spaces = spaces_before or [False] * len(chars)
        score = 0.0

        run: list[str] = []
        for index, char in enumerate(chars):
            if index > 0 and spaces[index]:
                score += self._word_score("".join(run))
                run = []
            run.append(char)
        score += self._word_score("".join(run))

        token_start = 0
        for index in range(1, len(chars)):
            if spaces[index]:
                token_start = index
                continue
            previous = chars[index - 1]
            char = chars[index]
            if previous in DIGITS and char.isalpha():
                score -= self.class_penalty
            elif previous.isalpha() and char in DIGITS:
                score -= self.class_penalty
            elif previous.islower() and char.isupper():
                score -= self.case_penalty
            elif (
                previous.isupper()
                and char.islower()
                and index > token_start + 1
            ):
                score -= self.case_penalty

        if self.trigrams:
            for index in range(2, len(chars)):
                if spaces[index] or spaces[index - 1]:
                    continue
                key = "".join(chars[index - 2 : index + 1]).lower()
                score += self.trigrams.get(key, self.unknown_trigram)

        return score

    def _word_score(self, run: str) -> float:
        if not self.words or len(run) < 2:
            return 0.0
        stripped = run.strip(".,;:!?\"'()[]{}")
        if not stripped or not stripped.replace("'", "").isalpha():
            return 0.0
        if stripped.lower() in self.words:
            return self.word_bonus
        return 0.0


def _derive_trigram_scores(words: frozenset[str]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for word in words:
        normalized = word.lower()
        for index in range(len(normalized) - 2):
            counts[normalized[index : index + 3]] += 1
    return {
        trigram: round(math.log1p(count) * _TRIGRAM_WEIGHT, 6)
        for trigram, count in counts.items()
    }


def load_context(
    words_path: str | Path | None = None,
    trigrams: dict[str, float] | None = None,
) -> ContextModel:
    """Load a word list and derive character trigram scores when omitted."""
    path = Path(words_path) if words_path is not None else _default_words_path()
    words: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            word = line.strip().lower()
            if word and not word.startswith("#"):
                words.add(word)
    return ContextModel(frozenset(words), trigrams or {})


def _default_words_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "words.txt"


def decode(
    candidates: list[list[Candidate]],
    *,
    locked: dict[int, str] | None = None,
    context: ContextModel | None = None,
    spaces_before: list[bool] | None = None,
    beam_width: int = 8,
) -> list[str]:
    """Beam-search the candidate lattice, honouring locked characters."""
    if not candidates:
        return []

    locked = locked or {}
    spaces = spaces_before or [False] * len(candidates)
    beams: list[tuple[list[str], float]] = [([], 0.0)]

    for index, options in enumerate(candidates):
        chosen: list[Candidate]
        if index in locked:
            chosen = [(locked[index], 1.0)]
        else:
            chosen = options
        if not chosen:
            chosen = [("?", 1e-9)]

        expanded: list[tuple[list[str], float]] = []
        for chars, log_probability in beams:
            for char, probability in chosen:
                new_chars = [*chars, char]
                new_log = log_probability + math.log(max(probability, 1e-9))
                total = new_log
                if context is not None:
                    total += context.score_sequence(new_chars, spaces[: len(new_chars)])
                expanded.append((new_chars, new_log))

        expanded.sort(key=lambda item: _beam_score(item, context, spaces), reverse=True)
        beams = expanded[: max(1, beam_width)]

    best_chars = max(
        beams,
        key=lambda item: _beam_score(item, context, spaces),
    )[0]
    return best_chars


def _beam_score(
    beam: tuple[list[str], float],
    context: ContextModel | None,
    spaces: list[bool],
) -> float:
    chars, log_probability = beam
    if context is None:
        return log_probability
    return log_probability + context.score_sequence(chars, spaces[: len(chars)])


@dataclass
class _LockState:
    char: str = ""
    hits: int = 0
    locked: bool = False
    manual: bool = False


class LockStore:
    """Freeze characters once they are confident and stable across calls."""

    def __init__(self, threshold: float = 0.95, stable_frames: int = 2) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if stable_frames < 1:
            raise ValueError("stable_frames must be at least 1")
        self.threshold = threshold
        self.stable_frames = stable_frames
        self._state: dict[str, _LockState] = {}
        self._mutex = threading.RLock()

    def locked_char(self, char_id: str) -> str | None:
        with self._mutex:
            state = self._state.get(char_id)
            if state is not None and state.locked:
                return state.char
            return None

    def is_locked(self, char_id: str) -> bool:
        return self.locked_char(char_id) is not None

    def force_lock(self, char_id: str, char: str) -> None:
        """Lock a character from an explicit user choice.

        Manual locks are authoritative: model disagreement does not mark them
        stale and later observations never rewrite them.  Call ``release`` to
        return the character to automatic locking.
        """
        if not isinstance(char_id, str) or not char_id:
            raise ValueError("character id must not be empty")
        if not isinstance(char, str) or not is_predictable(char):
            raise ValueError("char must be a single printable, non-space character")
        with self._mutex:
            self._state[char_id] = _LockState(
                char=char, hits=1, locked=True, manual=True
            )

    def observe(
        self,
        char_id: str,
        char: str,
        confidence: float,
        *,
        evidence_char: str | None = None,
        evidence_confidence: float | None = None,
        threshold: float | None = None,
        stable_frames: int | None = None,
    ) -> tuple[str, bool, bool]:
        """Record one observation.

        Returns ``(effective_char, locked, stale)``.  A locked character is
        never replaced, but it is marked stale when the model disagrees.
        """
        threshold_value = self.threshold if threshold is None else threshold
        stable_value = self.stable_frames if stable_frames is None else stable_frames
        with self._mutex:
            state = self._state.setdefault(char_id, _LockState())

            if state.locked:
                if state.manual:
                    return state.char, True, False
                stale = confidence < threshold_value
                if evidence_char is not None and evidence_char != state.char:
                    stale = True
                if (
                    evidence_confidence is not None
                    and evidence_confidence < threshold_value
                ):
                    stale = True
                return state.char, True, stale

            if not char:
                state.hits = 0
                return "", False, False

            if char == state.char:
                state.hits += 1
            else:
                state.char = char
                state.hits = 1

            if confidence >= threshold_value and state.hits >= stable_value:
                state.locked = True

            return state.char, state.locked, False

    def release(self, char_id: str) -> None:
        with self._mutex:
            self._state.pop(char_id, None)

    def clear(self) -> None:
        with self._mutex:
            self._state.clear()

    def snapshot(self) -> dict[str, dict[str, object]]:
        with self._mutex:
            return {
                char_id: {
                    "char": state.char,
                    "locked": state.locked,
                    "hits": state.hits,
                    "manual": state.manual,
                }
                for char_id, state in self._state.items()
            }
