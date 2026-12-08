import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from google.genai.errors import APIError
from qdrant_client.http.exceptions import ApiException

from src.ui import render_chat, show_page_header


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
    def test_submitted_prompt_renders_before_rag_processing(self):
        prompt = "Where can I find the application form?"
        events = []
        session_state = SessionState(
            messages=[
                {
                    "role": "assistant",
                    "content": "Previous answer",
                    "debug": {"trace": "large previous trace"},
                }
            ]
        )
        rag_system = Mock()

        def fail_after_prompt_is_rendered(*_args, **_kwargs):
            self.assertIn(f"markdown:{prompt}", events)
            events.append("rag")
            raise RuntimeError("Embedding failed")

        rag_system.answer_question.side_effect = fail_after_prompt_is_rendered

        with (
            patch("src.ui.st.session_state", session_state),
            patch("src.ui.st.chat_input", return_value=prompt),
            patch(
                "src.ui.st.chat_message",
                side_effect=lambda role: (
                    events.append(f"chat:{role}") or nullcontext()
                ),
            ),
            patch(
                "src.ui.st.markdown",
                side_effect=lambda content: events.append(f"markdown:{content}"),
            ),
            patch("src.ui.st.status", return_value=Mock()),
            patch("src.ui.st.empty", return_value=Mock()),
            patch("src.ui.render_debug_trace") as render_debug_trace,
            patch("src.ui.render_index_vectors") as render_index_vectors,
            patch("src.ui.st.rerun", side_effect=StopAfterRerun),
            self.assertRaises(StopAfterRerun),
        ):
            render_chat(rag_system, debug_mode=True)

        self.assertLess(events.index(f"markdown:{prompt}"), events.index("rag"))
        self.assertEqual(
            session_state.messages[-1],
            {"role": "user", "content": prompt},
        )
        render_debug_trace.assert_not_called()
        render_index_vectors.assert_not_called()
        self.assertNotIn("pending_query", session_state)
        self.assertIn("Embedding failed", session_state.rag_error)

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

                self.assertNotIn("pending_query", session_state)
                self.assertIn(type(backend_error).__name__, session_state.rag_error)
                rerun.assert_called_once()


class PageLayoutTests(unittest.TestCase):
    def test_sidebar_starts_collapsed(self):
        with (
            patch("src.ui.st.set_page_config") as set_page_config,
            patch("src.ui.st.title"),
            patch("src.ui.st.markdown"),
        ):
            show_page_header()

        self.assertEqual(
            set_page_config.call_args.kwargs["initial_sidebar_state"],
            "collapsed",
        )


if __name__ == "__main__":
    unittest.main()
