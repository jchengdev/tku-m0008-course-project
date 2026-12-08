import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client.http.exceptions import ApiException

from src.sidebar import _get_collection_options
from src.ui_debug import render_index_vectors


class SidebarCollectionOptionsTests(unittest.TestCase):
    def test_locked_controls_reuse_selected_collection_without_qdrant_request(self):
        credentials = SimpleNamespace(api_key="test-key")
        session_state = {"bge_collection": "selected-collection"}

        with (
            patch("src.sidebar.st.session_state", session_state),
            patch("src.sidebar.list_compatible_collections") as list_collections,
        ):
            options = _get_collection_options(
                credentials,
                retrieval_source="bge",
                dimensions=1024,
                default_collection="default",
                disabled=True,
            )

        self.assertEqual(options, ["selected-collection"])
        list_collections.assert_not_called()

    def test_enabled_controls_refresh_compatible_collections(self):
        credentials = SimpleNamespace(api_key="test-key")
        with patch(
            "src.sidebar.list_compatible_collections",
            return_value=["default"],
        ) as list_collections:
            options = _get_collection_options(
                credentials,
                retrieval_source="pdf",
                dimensions=3072,
                default_collection="default",
                include_missing_default=True,
                disabled=False,
            )

        self.assertEqual(options, ["default"])
        list_collections.assert_called_once_with(
            credentials,
            3072,
            default_collection="default",
            include_missing_default=True,
        )


class DebugVectorRenderingTests(unittest.TestCase):
    def test_qdrant_sample_errors_do_not_block_chat_rendering(self):
        with (
            patch("src.ui_debug.st.expander", return_value=nullcontext()),
            patch(
                "src.ui_debug.get_index_debug_samples",
                side_effect=ApiException("Qdrant unavailable"),
            ),
            patch("src.ui_debug.st.error") as show_error,
        ):
            render_index_vectors(SimpleNamespace(vectorstore=object()))

        show_error.assert_called_once()
        self.assertIn("Unable to load randomized Qdrant samples", show_error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
