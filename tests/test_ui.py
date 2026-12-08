import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from google.genai.errors import APIError
from qdrant_client.http.exceptions import ApiException

from src.ui import render_chat


class StopAfterRerun(Exception):
    pass


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class ChatRequestStateTests(unittest.TestCase):
    def test_backend_errors_clear_pending_request_state(self):
        backend_errors = (
            APIError(503, {"message": "Gemini unavailable"}),
            ApiException("Qdrant unavailable"),
        )

        for backend_error in backend_errors:
            with self.subTest(error=type(backend_error).__name__):
                session_state = SessionState(
                    messages=[{"role": "user", "content": "Find the form"}],
                    pending_query="Find the form",
                    rag_processing=True,
                )
                rag_system = Mock()
                rag_system.answer_question.side_effect = backend_error

                with (
                    patch("src.ui.st.session_state", session_state),
                    patch("src.ui.st.chat_message", return_value=nullcontext()),
                    patch("src.ui.st.status", return_value=Mock()),
                    patch("src.ui.st.empty", return_value=Mock()),
                    patch(
                        "src.ui.st.rerun",
                        side_effect=StopAfterRerun,
                    ) as rerun,
                ):
                    with self.assertRaises(StopAfterRerun):
                        render_chat(rag_system)

                self.assertFalse(session_state.rag_processing)
                self.assertNotIn("pending_query", session_state)
                self.assertIn(type(backend_error).__name__, session_state.rag_error)
                rerun.assert_called_once()


if __name__ == "__main__":
    unittest.main()
