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
                button=lambda: False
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

    def test_confirm_click_marks_initialization_in_progress_before_rerun(self):
        sidebar = SimpleNamespace(
            retrieval_source="pdf",
            collection_name="gemini-test-collection",
            qdrant_credentials=SimpleNamespace(api_key="test-key"),
            bge_embedding_config=None,
            debug_mode=False,
            initialization_button_slot=SimpleNamespace(
                button=lambda: True
            ),
        )
        session_state = SessionState(
            active_retrieval_index=("pdf", "gemini-test-collection")
        )

        with (
            patch(
                "src.retrieval.controller.st.session_state",
                session_state,
            ),
            patch(
                "src.retrieval.controller.get_pdf_file_signature",
                return_value=(("guide.pdf", 1024, 123),),
            ),
            patch("src.retrieval.controller.st.info"),
            patch.object(sidebar.initialization_button_slot, "button") as button,
            patch(
                "src.retrieval.controller.st.rerun",
                side_effect=StopBeforeInitialization,
            ) as rerun,
            patch("src.retrieval.controller.get_rag_system") as rag_factory,
        ):
            button.return_value = True
            with self.assertRaises(StopBeforeInitialization):
                initialize_selected_rag(sidebar)

        self.assertTrue(session_state.retrieval_initialization_in_progress)
        self.assertEqual(
            session_state.confirmed_retrieval_initialization_key,
            ("pdf", "gemini-test-collection", (("guide.pdf", 1024, 123),)),
        )
        rerun.assert_called_once()
        rag_factory.assert_not_called()

    def test_confirmed_initialization_renders_disabled_button(self):
        button_slot = SimpleNamespace(button=lambda: None)
        sidebar = SimpleNamespace(initialization_button_slot=button_slot)
        session_state = SessionState(
            confirmed_retrieval_initialization_key=("pdf", "collection", ()),
            retrieval_initialization_in_progress=True,
        )

        with (
            patch("src.retrieval.controller.st.session_state", session_state),
            patch.object(button_slot, "button") as button,
        ):
            from src.retrieval.controller import _confirm_retrieval_initialization

            _confirm_retrieval_initialization(sidebar, ("pdf", "collection", ()))

        button.assert_called_once_with(
            "Initializing retrieval...",
            type="primary",
            disabled=True,
            key="initialize_retrieval",
        )


if __name__ == "__main__":
    unittest.main()
