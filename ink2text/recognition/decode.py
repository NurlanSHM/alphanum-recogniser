"""Candidate decoding, context scoring, and confidence locking."""

from __future__ import annotations

import bisect
import math
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .charset import CONFUSION_PARTNERS, is_predictable

Candidate = tuple[str, float]

DIGITS = frozenset("0123456789")
_TRIGRAM_WEIGHT = 0.25
_PUNCTUATION = ".,;:!?\"'()[]{}"
_SENTENCE_MARKS = ".!?"
_SENTENCE_TRAILERS = "\"'()[]{} \t"


def _ranked_candidates(raw: object) -> list[Candidate]:
    """Validate, deduplicate, and sort one character's raw candidates."""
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

    return sorted(best.items(), key=lambda pair: pair[1], reverse=True)


def normalize_candidates(raw: object, top_k: int = 5) -> list[Candidate]:
    """Validate, deduplicate, sort, and truncate one character's candidates."""
    return _ranked_candidates(raw)[: max(1, top_k)]


def ascii_swapcase(char: str) -> str | None:
    """Return the opposite-case ASCII letter, or None for non-letters."""
    if len(char) != 1:
        return None
    code = ord(char)
    if 65 <= code <= 90:
        return chr(code + 32)
    if 97 <= code <= 122:
        return chr(code - 32)
    return None


def _lookalike_partners(char: str, *, include_confusables: bool) -> list[str]:
    """Return deterministic candidate partners for one top-k character."""
    partners: list[str] = []
    seen: set[str] = set()

    def add(partner: str | None) -> None:
        if partner is None or partner == char or partner in seen:
            return
        seen.add(partner)
        partners.append(partner)

    add(ascii_swapcase(char))
    if include_confusables:
        for partner in sorted(CONFUSION_PARTNERS.get(char, frozenset())):
            add(partner)
    return partners


def _preserve_alternatives(
    candidates: Sequence[Candidate],
    raw: object,
    top_k: int,
    *,
    include_confusables: bool,
) -> list[Candidate]:
    base = list(candidates)[: max(1, top_k)]
    if not base:
        return base

    ranked = _ranked_candidates(raw)
    if not ranked:
        return base
    best = dict(ranked)
    rank = {char: index for index, (char, _) in enumerate(ranked)}
    seen = {char for char, _ in base}
    rescued: list[Candidate] = []
    for char, _ in base:
        for partner in _lookalike_partners(
            char, include_confusables=include_confusables
        ):
            if partner in seen or partner not in best:
                continue
            seen.add(partner)
            rescued.append((partner, min(1.0, best[partner])))
    rescued.sort(key=lambda pair: (-pair[1], rank.get(pair[0], len(rank))))
    return base + rescued


def preserve_case_alternatives(
    candidates: Sequence[Candidate],
    raw: object,
    top_k: int = 5,
) -> list[Candidate]:
    """Keep top-k candidates and append model-supported swapcase alternatives.

    Classifiers return probabilities for all 95 classes, but the displayed
    top-k truncation can drop the lowercase partner of a confident uppercase
    prediction (or vice versa).  Context and geometry cannot choose a character
    that is missing from the lattice, so append the swapcase twin for each
    alphabetic top-k candidate when the raw model prediction contains it.
    Existing top-k entries keep their order and probabilities; alternatives
    use their real raw model confidence and are never fabricated.
    """
    return _preserve_alternatives(
        candidates, raw, top_k, include_confusables=False
    )


def preserve_lookalike_alternatives(
    candidates: Sequence[Candidate],
    raw: object,
    top_k: int = 5,
) -> list[Candidate]:
    """Keep top-k candidates and append raw-supported case and confusion partners.

    Extends :func:`preserve_case_alternatives` with the character groups in
    :data:`ink2text.recognition.charset.CONFUSION_SETS` (``O/0``, ``1/l/I/|``,
    ``Z/2``, ``S/5``, ``B/8``, ``g/q/9``, ``T/7``, and punctuation pairs).
    A confident digit or symbol prediction can push its look-alike letter past
    the displayed top-k cutoff even though the classifier produced a real
    probability for it.  Context, class priors, and geometry can only choose
    from the lattice, so every raw-supported partner of a top-k candidate is
    appended with its actual raw model confidence.  Existing top-k entries keep
    their order and probabilities; absent partners are never fabricated.
    """
    return _preserve_alternatives(
        candidates, raw, top_k, include_confusables=True
    )


def rescue_candidates(
    candidates: Sequence[Candidate],
    raw: object,
    chars: Sequence[str],
    top_k: int = 5,
) -> list[Candidate]:
    """Append raw-supported target characters omitted by top-k truncation.

    Punctuation shape cues can identify a likely period, comma, apostrophe,
    or double quote, but the classifier's max-fitted crop may rank that
    character below the top-k cutoff.  Only characters the raw model actually
    predicts are appended, using their real probabilities; existing entries
    keep their order and no probability is ever fabricated.
    """
    base = list(candidates)[: max(1, top_k)]
    if not base or not chars:
        return base

    ranked = _ranked_candidates(raw)
    if not ranked:
        return base
    best = dict(ranked)
    rank = {char: index for index, (char, _) in enumerate(ranked)}
    seen = {char for char, _ in base}
    rescued: list[Candidate] = []
    for char in dict.fromkeys(chars):
        if not isinstance(char, str) or char in seen or char not in best:
            continue
        seen.add(char)
        rescued.append((char, min(1.0, best[char])))
    rescued.sort(key=lambda pair: (-pair[1], rank.get(pair[0], len(rank))))
    return base + rescued


@dataclass(frozen=True)
class ContextModel:
    """Soft context used to separate look-alike characters.

    Word matches, prefix matches, and character trigram scores are optional.
    The word list is intentionally optional so technical text (codes, IDs,
    symbols) is not punished for not being English.  When trigrams are omitted
    they are derived from the word list, giving a bundled n-gram prior without
    another data file.  Model probabilities remain the primary signal.

    Case is scored as a soft prior rather than a hard rule.  Lowercase is
    favoured because the recogniser's training set is uppercase-heavy, but a
    token-initial capital is cheap at the start of a line and all-caps or
    titlecase words still win when the model is confident.
    """

    words: frozenset[str] = field(default_factory=frozenset, repr=False)
    trigrams: dict[str, float] = field(default_factory=dict)
    unknown_trigram: float = 0.0
    word_bonus: float = 8.0
    prefix_bonus: float = 3.0
    prefix_scaled: bool = True
    class_penalty: float = 1.0
    case_penalty: float = 1.0
    uppercase_penalty: float = 1.5
    initial_uppercase_penalty: float = 0.75
    mid_sentence_initial_uppercase_penalty: float = 1.5
    mixed_case_penalty: float = 2.0
    standalone_i: bool = True
    standalone_i_bonus: float = 1.0
    sorted_words: tuple[str, ...] = field(
        default_factory=tuple, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        normalized_words = frozenset(
            word.strip().lower() for word in self.words if word.strip()
        )
        object.__setattr__(self, "words", normalized_words)
        object.__setattr__(self, "sorted_words", tuple(sorted(normalized_words)))

        if self.trigrams:
            normalized = {
                trigram.lower(): score for trigram, score in self.trigrams.items()
            }
        elif normalized_words:
            normalized = _derive_trigram_scores(normalized_words)
        else:
            normalized = {}
        object.__setattr__(self, "trigrams", normalized)

    def score_sequence(self, chars: list[str], spaces_before: list[bool] | None = None) -> float:
        if not chars:
            return 0.0

        spaces = list(spaces_before or [False] * len(chars))
        if len(spaces) < len(chars):
            spaces.extend([False] * (len(chars) - len(spaces)))

        score = 0.0
        start = 0
        sentence_start = True
        for index in range(1, len(chars)):
            if not spaces[index]:
                continue
            token = chars[start:index]
            score += self._token_score(token, sentence_start)
            if any(char.isalpha() for char in token):
                sentence_start = _ends_sentence(token)
            elif _ends_sentence(token):
                sentence_start = True
            start = index
        score += self._token_score(chars[start:], sentence_start)

        token_start = 0
        for index in range(1, len(chars)):
            if spaces[index]:
                token_start = index
                continue
            previous = chars[index - 1]
            char = chars[index]
            if previous.isdigit() and char.isalpha():
                score -= self.class_penalty
            elif previous.isalpha() and char.isdigit():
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

    def _token_score(self, token: list[str], sentence_start: bool) -> float:
        run = "".join(token)
        letters = [char for char in run if char.isalpha()]
        if not letters:
            return 0.0

        score = 0.0
        alpha_indices = [index for index, char in enumerate(run) if char.isalpha()]
        single = len(letters) == 1
        initial_penalty = (
            self.initial_uppercase_penalty
            if sentence_start
            else self.mid_sentence_initial_uppercase_penalty
        )
        for index, char in enumerate(run):
            if not char.isalpha() or not char.isupper():
                continue
            if single and char == "I" and self.standalone_i:
                continue
            if index == alpha_indices[0]:
                score -= initial_penalty
            else:
                score -= self.uppercase_penalty

        if self.standalone_i and self.standalone_i_bonus and single and letters[0] == "I":
            score += self.standalone_i_bonus

        stripped = run.strip(_PUNCTUATION)
        if len(stripped) >= 2 and stripped.replace("'", "").isalpha():
            lower = stripped.lower()
            if lower in self.words:
                score += self.word_bonus
            elif self.prefix_bonus and self._is_prefix(lower):
                if self.prefix_scaled:
                    score += min(
                        self.word_bonus, self.prefix_bonus * (len(lower) - 1)
                    )
                else:
                    score += self.prefix_bonus

        if (
            self.mixed_case_penalty
            and len(stripped) >= 2
            and stripped.isalpha()
            and any(char.islower() for char in stripped)
            and any(char.isupper() for char in stripped)
            and not stripped.istitle()
        ):
            score -= self.mixed_case_penalty

        return score

    def _is_prefix(self, token: str) -> bool:
        if not self.sorted_words:
            return False
        index = bisect.bisect_left(self.sorted_words, token)
        return index < len(self.sorted_words) and self.sorted_words[index].startswith(
            token
        )


def _ends_sentence(token: list[str]) -> bool:
    run = "".join(token).rstrip(_SENTENCE_TRAILERS)
    return bool(run) and run[-1] in _SENTENCE_MARKS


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
    geometry: Sequence[Mapping[str, float] | None] | None = None,
) -> list[str]:
    """Beam-search the candidate lattice, honouring locked characters.

    ``geometry`` optionally supplies per-position, per-character soft score
    adjustments (see :mod:`ink2text.recognition.geometry`).  They are applied
    to the beam score only, leaving raw model probabilities and locking
    behaviour untouched.
    """
    if not candidates:
        return []

    locked = locked or {}
    spaces = spaces_before or [False] * len(candidates)
    beams: list[tuple[list[str], float, float]] = [([], 0.0, 0.0)]

    for index, options in enumerate(candidates):
        chosen: list[Candidate]
        if index in locked:
            chosen = [(locked[index], 1.0)]
        else:
            chosen = options
        if not chosen:
            chosen = [("?", 1e-9)]

        prefix_spaces = spaces[: index + 1]
        expanded: list[tuple[float, list[str], float]] = []
        for chars, log_probability, _ in beams:
            for char, probability in chosen:
                new_chars = [*chars, char]
                new_log = log_probability + math.log(max(probability, 1e-9))
                score = new_log
                if context is not None:
                    score += context.score_sequence(new_chars, prefix_spaces)
                if geometry is not None:
                    for position, chosen_char in enumerate(new_chars):
                        if position >= len(geometry):
                            break
                        mapping = geometry[position]
                        if mapping is not None:
                            score += float(mapping.get(chosen_char, 0.0))
                expanded.append((score, new_chars, new_log))

        expanded.sort(key=lambda item: item[0], reverse=True)
        beams = [
            (chars, log_probability, score)
            for score, chars, log_probability in expanded[: max(1, beam_width)]
        ]

    return max(beams, key=lambda item: item[2])[0]


@dataclass
class _LockState:
    char: str = ""
    hits: int = 0
    locked: bool = False
    manual: bool = False


def _validate_character_id(char_id: object) -> str:
    if not isinstance(char_id, str) or not char_id:
        raise ValueError("character id must not be empty")
    return char_id


def _validate_threshold(value: object, name: str = "threshold") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return threshold


def _validate_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return probability


def _validate_stable_frames(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("stable_frames must be an integer")
    if value < 1:
        raise ValueError("stable_frames must be at least 1")
    return value


class LockStore:
    """Freeze characters once they are confident and stable across calls."""

    def __init__(self, threshold: float = 0.95, stable_frames: int = 2) -> None:
        self.threshold = _validate_threshold(threshold)
        self.stable_frames = _validate_stable_frames(stable_frames)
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
        _validate_character_id(char_id)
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
        _validate_character_id(char_id)
        if not isinstance(char, str) or (
            char and not is_predictable(char)
        ):
            raise ValueError(
                "char must be empty or a single printable, non-space character"
            )
        confidence = _validate_probability(confidence, "confidence")
        if evidence_char is not None and (
            not isinstance(evidence_char, str) or not is_predictable(evidence_char)
        ):
            raise ValueError(
                "evidence_char must be a single printable, non-space character"
            )
        if evidence_confidence is not None:
            evidence_confidence = _validate_probability(
                evidence_confidence, "evidence_confidence"
            )
        if threshold is not None:
            threshold = _validate_threshold(threshold)
        if stable_frames is not None:
            stable_frames = _validate_stable_frames(stable_frames)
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
