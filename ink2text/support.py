"""Donation link foundation.

No payment processing lives in the app.  When a donation page exists, set
``DONATE_URL`` and the UI can open it in the system browser.  Nothing here
collects payment details or talks to a payment provider.
"""

from __future__ import annotations

import webbrowser

DONATE_URL = ""


def donate_url() -> str | None:
    """Return the configured donation URL, or None when unset."""
    url = DONATE_URL.strip()
    if not url:
        return None
    if not url.startswith(("https://", "http://")):
        raise ValueError("DONATE_URL must start with https:// or http://")
    return url


def open_donate_page() -> bool:
    """Open the donation page in the default browser.

    Returns False when no page is configured, so callers can hide or disable
    the Support control instead of showing a dead button.
    """
    url = donate_url()
    if url is None:
        return False
    return bool(webbrowser.open(url, new=2))
