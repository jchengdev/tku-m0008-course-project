import os
import unittest
from unittest.mock import patch

from src.auth import resolve_api_key


class APIKeyResolutionTests(unittest.TestCase):
    def test_reads_api_key_from_streamlit_secrets(self):
        with (
            patch("src.auth.st.secrets", {"GOOGLE_API_KEY": " secret-key "}),
            patch.dict(os.environ, {}, clear=True),
            patch("src.auth.st.sidebar.text_input") as text_input,
        ):
            self.assertEqual(resolve_api_key(), "secret-key")

        text_input.assert_not_called()

    def test_falls_back_to_environment_without_sidebar_prompt(self):
        with (
            patch("src.auth.st.secrets", {}),
            patch.dict(os.environ, {"GOOGLE_API_KEY": " env-key "}, clear=True),
            patch("src.auth.st.sidebar.text_input") as text_input,
        ):
            self.assertEqual(resolve_api_key(), "env-key")

        text_input.assert_not_called()

    def test_missing_api_key_returns_empty_string_without_sidebar_prompt(self):
        with (
            patch("src.auth.st.secrets", {}),
            patch.dict(os.environ, {}, clear=True),
            patch("src.auth.st.sidebar.text_input") as text_input,
        ):
            self.assertEqual(resolve_api_key(), "")

        text_input.assert_not_called()


if __name__ == "__main__":
    unittest.main()
