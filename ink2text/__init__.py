"""Ink2Text recognition core.

The package is deliberately free of Tkinter and torch at import time so the
same code can run inside the desktop app, a command-line tool, or a local
bridge process used by a future native front end.
"""

from .engine import Engine, RecognitionOptions, RecognitionResult
from .strokes import InkDocument, Point, Stroke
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
