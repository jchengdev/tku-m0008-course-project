import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.retrieval.controller import initialize_selected_rag


class StopBeforeInitialization(Exception):
    pass


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class PDFInitializationConfirmationTests(unittest.TestCase):
    def test_pdf_route_waits_for_confirmation_before_initializing(self):
        sidebar = SimpleNamespace(
            retrieval_source="pdf",
            collection_name="gemini-test-collection",
            qdrant_credentials=SimpleNamespace(api_key="test-key"),
            bge_embedding_config=None,
            debug_mode=False,
            initialization_button_slot=SimpleNamespace(
                button=lambda *args, **kwargs: False
            ),
        )
        session_state = {
            "active_retrieval_index": ("pdf", "gemini-test-collection"),
        }

        with (
            patch(
                "src.retrieval.controller.st.session_state",
                SessionState(session_state),
            ),
            patch(
                "src.retrieval.controller.get_pdf_file_signature",
                return_value=(("guide.pdf", 1024, 123),),
            ),
            patch("src.retrieval.controller.get_rag_system") as rag_factory,
            patch("src.retrieval.controller.st.info") as info,
            patch.object(
                sidebar.initialization_button_slot,
                "button",
                return_value=False,
            ) as button,
            patch(
                "src.retrieval.controller.st.stop",
                side_effect=StopBeforeInitialization,
            ),
            self.assertRaises(StopBeforeInitialization),
        ):
            initialize_selected_rag(sidebar)

        rag_factory.assert_not_called()
        button.assert_called_once()
        info.assert_called_once_with(
            "Confirm to initialize the embeddings retrieval. "
            "No query is embedded until you submit a question."
        )
        button.assert_called_once_with(
            "Initialize retrieval",
            type="primary",
            disabled=False,
            key="initialize_retrieval",
        )


if __name__ == "__main__":
    unittest.main()
