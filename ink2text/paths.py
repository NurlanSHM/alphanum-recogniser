"""Platform-aware locations for settings, corrections, and bridge tokens."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

APP_NAME = "Ink2Text"


def _absolute_env_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    try:
        candidate = Path(raw)
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_absolute() else None


def _base_data_dir(
    platform: str,
    os_name: str,
    environ: Mapping[str, str],
    home: Path,
) -> Path:
    if platform == "darwin":
        return home / "Library" / "Application Support"
    if os_name == "nt":
        appdata = _absolute_env_path(environ.get("APPDATA"))
        return appdata if appdata is not None else home / "AppData" / "Roaming"
    xdg_data_home = _absolute_env_path(environ.get("XDG_DATA_HOME"))
    return xdg_data_home if xdg_data_home is not None else home / ".local" / "share"


def app_data_dir(name: str = APP_NAME) -> Path:
    """Return the per-user data directory without creating it."""
    return _base_data_dir(sys.platform, os.name, os.environ, Path.home()) / name


def ensure_app_data_dir(name: str = APP_NAME) -> Path:
    directory = app_data_dir(name)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
