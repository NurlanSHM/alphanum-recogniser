"""Optional support link configuration (no payment logic)."""

from __future__ import annotations

import unittest
from unittest import mock

from ink2text import support


class SupportTests(unittest.TestCase):
    def test_unset_donation_link_is_hidden(self):
        with mock.patch.object(support, "DONATE_URL", ""):
            self.assertIsNone(support.donate_url())
            self.assertFalse(support.open_donate_page())

    def test_donation_link_opens_browser(self):
        with mock.patch.object(support, "DONATE_URL", "https://example.com/support"):
            with mock.patch.object(support.webbrowser, "open", return_value=True) as opened:
                self.assertTrue(support.open_donate_page())
        opened.assert_called_once()

    def test_invalid_donation_link_is_rejected(self):
        with mock.patch.object(support, "DONATE_URL", "example.com"):
            with self.assertRaises(ValueError):
                support.donate_url()

    def test_whitespace_only_link_is_unset_and_http_links_are_allowed(self):
        with mock.patch.object(support, "DONATE_URL", "   \n\t"):
            self.assertIsNone(support.donate_url())
            self.assertFalse(support.open_donate_page())
        with mock.patch.object(support, "DONATE_URL", "  http://localhost/donate  "):
            self.assertEqual(support.donate_url(), "http://localhost/donate")

    def test_declined_browser_open_returns_false(self):
        with mock.patch.object(support, "DONATE_URL", "https://example.com/support"):
            with mock.patch.object(support.webbrowser, "open", return_value=False) as opened:
                self.assertFalse(support.open_donate_page())
        opened.assert_called_once_with("https://example.com/support", new=2)


if __name__ == "__main__":
    unittest.main()
