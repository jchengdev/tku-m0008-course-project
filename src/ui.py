import streamlit as st
from google.genai.errors import APIError
from qdrant_client.http.exceptions import ApiException

from src.config import (
    BGE_COLLECTION,
    DEFAULT_CHAT_MODEL,
    PAGE_ICON,
    PAGE_TITLE,
    PDF_DIRECTORY,
)
from src.rag import RAGSystem
from src.ui_debug import render_debug_trace, render_gemini_request, render_index_vectors


def show_page_header() -> None:
    """Configure Streamlit page settings and render the title/intro block."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        div[data-testid="stChatInput"] > div:focus-within {
            border-color: #4A90E2 !important;
            box-shadow: 0 0 0 1px #4A90E2 !important;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background-color: #E98A15;
            border-color: #E98A15;
            color: white;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
            background-color: #C96F00;
            border-color: #C96F00;
            color: white;
        }
        section[data-testid="stSidebar"] label:has(input[aria-label="Debug mode"]:checked) > div:first-of-type {
            background-color: #008C95 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.markdown(
        "Ask questions about **National Health Insurance (NHI)**, **ARC**, **health checkups**, "
        "and **administrative procedures** in Taiwan—grounded in indexed official sources."
    )


def show_api_key_message() -> None:
    """Prompt the user to configure GOOGLE_API_KEY."""
    st.info(
        "Please provide a `GOOGLE_API_KEY` via `.streamlit/secrets.toml`, "
        "or an environment variable to start."
    )


def show_qdrant_cloud_config_message() -> None:
    """Explain how to configure Qdrant Cloud before starting the app."""
    st.error(
        "Configure `QDRANT_API_KEY` in Streamlit secrets or an environment "
        "variable to connect to the configured Qdrant Cloud cluster."
    )


def show_missing_index_message(
    retrieval_source: str,
    bge_collection: str = BGE_COLLECTION,
) -> None:
    """Explain why the selected index is not ready yet."""
    if retrieval_source == "bge":
        st.info(
            f"No chunks are indexed in `{bge_collection}` yet. Keep the ingestor "
            "running, then refresh this app after it has uploaded its first batch."
        )
        return

    st.error(
        f"No PDF documents found in `{PDF_DIRECTORY}`. "
        "Please place official PDF files inside `data/files/` and refresh the page."
    )


def render_chat(
    rag_system: RAGSystem,
    chat_model: str = DEFAULT_CHAT_MODEL,
    debug_mode: bool = False,
) -> None:
    """Render chat history and handle prompts using the RAG system."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if error_message := st.session_state.pop("rag_error", None):
        st.error(error_message)

    pending_query = st.session_state.get("pending_query")
    submitted_query = False
    if pending_query is None:
        user_query = st.chat_input(
            "Ask about Taiwan NHI, ARC, health exams, or student procedures..."
        )
        if user_query:
            st.session_state.messages.append(
                {"role": "user", "content": user_query}
            )
            st.session_state.pending_query = user_query
            pending_query = user_query
            submitted_query = True

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if debug_mode and not submitted_query and message.get("debug"):
                render_debug_trace(message["debug"])

    if debug_mode and not submitted_query:
        render_index_vectors(rag_system)

    if pending_query is None:
        return

    user_query = pending_query
    with st.chat_message("assistant"):
        status = st.status("Starting document search...", expanded=True)
        response_placeholder = st.empty()
        streamed_parts = []

        def report_progress(message: str) -> None:
            status.write(message)

        def show_token(token: str) -> None:
            streamed_parts.append(token)
            response_placeholder.markdown("".join(streamed_parts))

        def show_gemini_request(messages: list[dict[str, str]]) -> None:
            render_gemini_request(status, chat_model, messages)

        try:
            response, debug_trace = rag_system.answer_question(
                user_query,
                debug=debug_mode,
                progress_callback=report_progress,
                token_callback=show_token,
                request_callback=show_gemini_request if debug_mode else None,
            )
        except (APIError, ApiException, RuntimeError, ValueError, OSError) as exc:
            status.update(
                label="The request failed.",
                state="error",
                expanded=True,
            )
            st.session_state.rag_error = (
                f"Request failed ({type(exc).__name__}): {exc}"
            )
            del st.session_state.pending_query
            st.rerun()

        if not streamed_parts:
            response_placeholder.markdown(response)
        status.update(
            label="Answer generated",
            state="complete",
            expanded=False,
        )
        if debug_mode and debug_trace:
            render_debug_trace(debug_trace)

    assistant_message = {"role": "assistant", "content": response}
    if debug_trace:
        assistant_message["debug"] = dict(debug_trace)
    st.session_state.messages.append(assistant_message)
    del st.session_state.pending_query
    st.rerun()
