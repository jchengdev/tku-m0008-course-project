import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client.http.exceptions import ApiException

from src.retrieval.controller import (
    _InitializationRegistry,
    _is_initialization_confirmed,
    initialize_selected_rag,
)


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
            "Open the sidebar and confirm to initialize the embeddings retrieval. "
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
            active_retrieval_index=("pdf", "gemini-test-collection"),
            pending_query="Where can I find the application form?",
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
        button.assert_called_once_with(
            "Initialize retrieval",
            type="primary",
            disabled=False,
            key="initialize_retrieval",
        )

    def test_confirmed_initialization_renders_disabled_button(self):
        button_slot = SimpleNamespace(button=lambda: None)
        sidebar = SimpleNamespace(
            retrieval_source="pdf",
            initialization_button_slot=button_slot,
        )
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

    def test_qdrant_initialization_error_clears_in_progress_state(self):
        file_signature = (("guide.pdf", 1024, 123),)
        sidebar = SimpleNamespace(
            retrieval_source="pdf",
            collection_name="gemini-test-collection",
            qdrant_credentials=SimpleNamespace(api_key="test-key"),
            bge_embedding_config=None,
            debug_mode=False,
            initialization_button_slot=SimpleNamespace(
                button=unittest.mock.Mock()
            ),
        )
        session_state = SessionState(
            active_retrieval_index=("pdf", "gemini-test-collection"),
            confirmed_retrieval_initialization_key=(
                "pdf",
                "gemini-test-collection",
                file_signature,
            ),
            retrieval_initialization_in_progress=True,
        )

        with (
            patch("src.retrieval.controller.st.session_state", session_state),
            patch(
                "src.retrieval.controller.get_pdf_file_signature",
                return_value=file_signature,
            ),
            patch(
                "src.retrieval.controller._build_rag_system",
                side_effect=ApiException("Qdrant unavailable"),
            ),
            patch("src.retrieval.controller.st.error") as show_error,
            patch(
                "src.retrieval.controller.st.stop",
                side_effect=StopBeforeInitialization,
            ),self.assertRaises(StopBeforeInitialization)
        ):
            initialize_selected_rag(sidebar)

        self.assertFalse(session_state.retrieval_initialization_in_progress)
        show_error.assert_called_once()


class BGEInitializationStateTests(unittest.TestCase):
    def test_successful_initialization_is_remembered_for_browser(self):
        registry = _InitializationRegistry()
        browser_id = "browser-one"
        rag_system = object()
        sidebar = SimpleNamespace(
            retrieval_source="bge",
            collection_name="bge-test-collection",
            qdrant_credentials=SimpleNamespace(api_key="test-key"),
            bge_embedding_config=SimpleNamespace(
                backend="remote",
                endpoint_url="https://example.test",
                api_key="test-token",
            ),
            debug_mode=False,
            initialization_button_slot=SimpleNamespace(button=unittest.mock.Mock()),
        )
        initialization_key = (
            "bge",
            "bge-test-collection",
            "remote",
            "https://example.test",
        )
        session_state = SessionState(
            active_retrieval_index=("bge", "bge-test-collection"),
            confirmed_retrieval_initialization_key=initialization_key,
        )

        with (
            patch("src.retrieval.controller.st.session_state", session_state),
            patch("src.retrieval.controller._get_initialization_registry", return_value=registry),
            patch(
                "src.retrieval.controller._build_rag_system",
                return_value=(rag_system, ["bge-test-collection"]),
            ) as build_rag_system,
            patch(
                "src.retrieval.controller.st.spinner",
                return_value=nullcontext(),
            ),
        ):
            result = initialize_selected_rag(sidebar, browser_id)

        self.assertIs(result, rag_system)
        build_rag_system.assert_called_once()
        self.assertTrue(registry.contains(browser_id, initialization_key))

        other_tab_state = SessionState()
        other_tab_button = unittest.mock.Mock()
        sidebar.initialization_button_slot.button = other_tab_button
        with (
            patch("src.retrieval.controller.st.session_state", other_tab_state),
            patch("src.retrieval.controller._get_initialization_registry", return_value=registry),
            patch(
                "src.retrieval.controller._build_rag_system",
                return_value=(rag_system, ["bge-test-collection"]),
            ),
            patch(
                "src.retrieval.controller.get_collection_count"
            ) as collection_count,
            patch(
                "src.retrieval.controller.st.spinner",
                return_value=nullcontext(),
            ),
        ):
            other_tab_result = initialize_selected_rag(sidebar, browser_id)

        self.assertIs(other_tab_result, rag_system)
        collection_count.assert_not_called()
        other_tab_button.assert_not_called()

    def test_browser_registry_confirmation_is_shared_only_by_same_browser(self):
        registry = _InitializationRegistry()
        browser_id = "browser-one"
        initialization_key = ("bge", "collection", "remote", "https://example.test")
        registry.add(browser_id, initialization_key)

        with (
            patch("src.retrieval.controller._get_initialization_registry", return_value=registry),
            patch(
                "src.retrieval.controller.st.session_state",
                SessionState(),
            ),
        ):
            self.assertTrue(
                _is_initialization_confirmed(
                    "bge",
                    initialization_key,
                    browser_id,
                )
            )
            self.assertFalse(
                _is_initialization_confirmed(
                    "bge",
                    initialization_key,
                    "browser-two",
                )
            )

    def test_collection_growth_does_not_block_a_pending_prompt(self):
        rag_system = object()
        sidebar = SimpleNamespace(
            api_key="test-api-key",
            retrieval_source="bge",
            collection_name="bge-test-collection",
            qdrant_credentials=SimpleNamespace(api_key="test-qdrant-key"),
            bge_embedding_config=SimpleNamespace(
                backend="remote",
                endpoint_url="https://example.modal.run",
                api_key="test-endpoint-key",
            ),
            debug_mode=False,
            initialization_button_slot=SimpleNamespace(button=lambda: False),
        )
        session_state = SessionState(
            active_retrieval_index=("bge", "bge-test-collection"),
            confirmed_retrieval_initialization_key=(
                "bge",
                "bge-test-collection",
                100,
                "remote",
                "https://example.modal.run",
            ),
            pending_query="Where can I find the application form?",
        )

        with (
            patch("src.retrieval.controller.st.session_state", session_state),
            patch(
                "src.retrieval.controller.get_collection_count",
                return_value=101,
            ) as collection_count,
            patch(
                "src.retrieval.controller._build_rag_system",
                return_value=(rag_system, ["bge-test-collection"]),
            ) as build_rag_system,
            patch(
                "src.retrieval.controller.st.spinner",
                return_value=nullcontext(),
            ),
            patch("src.retrieval.controller.st.info") as info,
            patch("src.retrieval.controller.st.stop") as stop,
        ):
            initialized_rag = initialize_selected_rag(sidebar)

        self.assertIs(initialized_rag, rag_system)
        collection_count.assert_not_called()
        build_rag_system.assert_called_once()
        info.assert_not_called()
        stop.assert_not_called()
        self.assertEqual(
            session_state.retrieval_initialization_complete_key,
            (
                "bge",
                "bge-test-collection",
                "remote",
                "https://example.modal.run",
            ),
        )
        self.assertEqual(
            session_state.pending_query,
            "Where can I find the application form?",
        )


if __name__ == "__main__":
    unittest.main()
