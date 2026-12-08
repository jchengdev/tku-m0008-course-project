import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client.http.exceptions import ApiException

from src.sidebar import _show_retrieval_source_selector, render_sidebar
from src.ui_debug import render_index_vectors


class SidebarRetrievalDefaultTests(unittest.TestCase):
    def test_bge_is_selected_by_default(self):
        session_state = {}

        with (
            patch("src.sidebar.st.session_state", session_state),
            patch("src.sidebar.st.sidebar", return_value=nullcontext()),
            patch("src.sidebar.st.selectbox", return_value="bge") as selectbox,
        ):
            selected = _show_retrieval_source_selector(
                bge_backend="remote",
            )

        self.assertEqual(selected, "bge")
        self.assertEqual(session_state["retrieval_source"], "bge")
        self.assertEqual(selectbox.call_args.kwargs["options"], ("bge", "pdf"))

    def test_processing_warning_is_shown_before_sidebar_settings(self):
        events = []
        with (
            patch("src.sidebar.st.sidebar", return_value=nullcontext()),
            patch(
                "src.sidebar.st.warning",
                side_effect=lambda message: events.append(("warning", message)),
            ),
            patch("src.sidebar.resolve_bge_embedding_config") as resolve_bge,
            patch("src.sidebar.resolve_api_key", return_value="test-api-key"),
            patch(
                "src.sidebar.resolve_qdrant_cloud_credentials",
                return_value=SimpleNamespace(api_key="test-key"),
            ),
            patch(
                "src.sidebar._show_retrieval_source_selector",
                side_effect=lambda **_kwargs: (
                    events.append(("settings", None)) or "bge"
                ),
            ),
            patch(
                "src.sidebar._cached_compatible_collections",
                return_value=["bge-collection"],
            ),
            patch(
                "src.sidebar._show_collection_selector",
                return_value="bge-collection",
            ),
            patch("src.sidebar._show_initialization_button_slot"),
            patch("src.sidebar._show_model_selector", return_value="model"),
            patch("src.sidebar._show_document_inventory"),
            patch("src.sidebar._show_debug_toggle", return_value=False),
        ):
            resolve_bge.return_value.backend = "remote"
            render_sidebar()

        self.assertEqual(events[0][0], "warning")
        self.assertIn("Avoid changing sidebar settings", events[0][1])
        self.assertEqual(events[1][0], "settings")

    def test_existing_pdf_selection_is_preserved(self):
        session_state = {"retrieval_source": "pdf"}

        with (
            patch("src.sidebar.st.session_state", session_state),
            patch("src.sidebar.st.sidebar", return_value=nullcontext()),
            patch("src.sidebar.st.selectbox", return_value="pdf") as selectbox,
        ):
            selected = _show_retrieval_source_selector(
                bge_backend="remote",
            )

        self.assertEqual(selected, "pdf")
        self.assertEqual(session_state["retrieval_source"], "pdf")
        self.assertEqual(selectbox.call_args.kwargs["options"], ("bge", "pdf"))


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
