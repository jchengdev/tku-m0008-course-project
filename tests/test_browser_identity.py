import unittest
from unittest.mock import patch
from uuid import uuid4

from src.browser_identity import get_browser_identity, require_browser_identity


class StopRendering(Exception):
    pass


class BrowserIdentityTests(unittest.TestCase):
    def test_returns_component_browser_id_as_normalized_uuid(self):
        browser_id = str(uuid4()).upper()
        with patch(
            "src.browser_identity._browser_identity_component",
            return_value=browser_id,
        ):
            self.assertEqual(get_browser_identity(), browser_id.lower())

    def test_returns_none_until_browser_component_initializes(self):
        with patch(
            "src.browser_identity._browser_identity_component",
            return_value=None,
        ):
            self.assertIsNone(get_browser_identity())

    def test_reports_browser_storage_error(self):
        with (
            patch(
                "src.browser_identity._browser_identity_component",
                return_value={"error": "storage unavailable"},
            ),
            self.assertRaisesRegex(RuntimeError, "storage unavailable"),
        ):
            get_browser_identity()

    def test_require_browser_identity_displays_error_and_stops(self):
        with (
            patch(
                "src.browser_identity.get_browser_identity",
                side_effect=RuntimeError("storage unavailable"),
            ),
            patch("src.browser_identity.st.error") as show_error,
            patch(
                "src.browser_identity.st.stop",
                side_effect=StopRendering,
            ) as stop,
            self.assertRaises(StopRendering),
        ):
            require_browser_identity()

        show_error.assert_called_once_with(
            "Unable to prepare browser-specific retrieval confirmation: "
            "storage unavailable"
        )
        stop.assert_called_once()

    def test_require_browser_identity_waits_for_component_initialization(self):
        with (
            patch(
                "src.browser_identity.get_browser_identity",
                return_value=None,
            ),
            patch("src.browser_identity.st.info") as show_info,
            patch(
                "src.browser_identity.st.stop",
                side_effect=StopRendering,
            ) as stop,
            self.assertRaises(StopRendering),
        ):
            require_browser_identity()

        show_info.assert_called_once_with("Preparing browser storage for this app...")
        stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
