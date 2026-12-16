"""Platform-aware locations for settings, corrections, and bridge tokens."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Ink2Text"


def app_data_dir(name: str = APP_NAME) -> Path:
    """Return the per-user data directory without creating it."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / name


def ensure_app_data_dir(name: str = APP_NAME) -> Path:
    directory = app_data_dir(name)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
