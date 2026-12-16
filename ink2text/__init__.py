"""Ink2Text recognition core.

The package is deliberately free of torch at import time so the same code can
run inside the desktop app, a command-line tool, or the local bridge process
used by the native front end.
"""

from .recognition.engine import Engine, RecognitionOptions, RecognitionResult
from .recognition.strokes import InkDocument, Point, Stroke
from .version import DISPLAY_NAME, __version__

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
