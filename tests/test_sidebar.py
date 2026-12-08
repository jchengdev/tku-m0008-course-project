import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client.http.exceptions import ApiException

from src.sidebar import _show_retrieval_source_selector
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
