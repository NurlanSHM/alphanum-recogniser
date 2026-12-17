"""Ink2Text recognition core.

The package is deliberately free of torch and Pillow at import time so the
same code can run inside the desktop app, a command-line tool, or the local
bridge process used by the native front end.  Recognition exports are loaded
lazily on first attribute access.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .version import DISPLAY_NAME, __version__

if TYPE_CHECKING:
    from .recognition.engine import Engine, RecognitionOptions, RecognitionResult
    from .recognition.strokes import InkDocument, Point, Stroke

__all__ = [
    "DISPLAY_NAME",
    "Engine",
    "InkDocument",
    "Point",
    "RecognitionOptions",
    "RecognitionResult",
    "Stroke",
    "__version__",
]

_LAZY_EXPORTS = {
    "Engine": (".recognition.engine", "Engine"),
    "RecognitionOptions": (".recognition.engine", "RecognitionOptions"),
    "RecognitionResult": (".recognition.engine", "RecognitionResult"),
    "InkDocument": (".recognition.strokes", "InkDocument"),
    "Point": (".recognition.strokes", "Point"),
    "Stroke": (".recognition.strokes", "Stroke"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
