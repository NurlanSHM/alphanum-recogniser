"""The 95 printable ASCII classes and look-alike groups.

Space is not predicted by the classifier. It is inserted from the geometry of
the drawing, so it is part of the character set but not a model output.
"""

from __future__ import annotations

PRINTABLE_ASCII = "".join(chr(code) for code in range(0x20, 0x7F))
SPACE = " "
NEWLINE = "\n"

CLASSES: tuple[str, ...] = tuple(PRINTABLE_ASCII)
NUM_CLASSES = len(CLASSES)
assert NUM_CLASSES == 95, NUM_CLASSES

INDEX: dict[str, int] = {char: index for index, char in enumerate(CLASSES)}

# Characters that are routinely confused in isolation.  The decoder rescues
# raw-supported partners of these groups as soft candidate alternatives and
# lets context/geometry rank them; none of them is a hard rule.
CONFUSION_SETS: tuple[tuple[str, ...], ...] = (
    ("0", "O", "o"),
    ("1", "l", "I", "|"),
    ("2", "Z", "z"),
    ("5", "S", "s"),
    ("6", "G", "b"),
    ("8", "B"),
    ("9", "g", "q"),
    ("7", "T"),
    ("-", "_"),
    (".", ","),
    ("'", '"', "`"),
    (":", ";"),
)

CONFUSION_PARTNERS: dict[str, frozenset[str]] = {}
for _group in CONFUSION_SETS:
    _members = frozenset(_group)
    for _char in _group:
        CONFUSION_PARTNERS[_char] = _members - {_char}


def is_printable(char: str) -> bool:
    """Return True when *char* is one of the 95 model classes."""
    return len(char) == 1 and char in INDEX


def is_predictable(char: str) -> bool:
    """Return True for characters the classifier is allowed to emit.

    Space and newline are produced by geometry, not by the model.
    """
    return is_printable(char) and char not in (SPACE, NEWLINE)
