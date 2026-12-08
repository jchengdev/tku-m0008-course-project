from collections.abc import Callable
from threading import Lock

import streamlit as st
from google.genai.errors import APIError
from qdrant_client.http.exceptions import ApiException

from src.rag import RAGSystem
from src.retrieval.collections import get_collection_count
from src.retrieval.factory import get_rag_system
from src.retrieval.gemini_pdf import get_pdf_file_signature
from src.sidebar import SidebarSettings
from src.ui import show_missing_index_message


class _InitializationRegistry:
    def __init__(self) -> None:
        self._initialized: set[tuple[str, tuple]] = set()
        self._lock = Lock()

    def contains(self, browser_id: str, initialization_key: tuple) -> bool:
        with self._lock:
            return (browser_id, initialization_key) in self._initialized

    def add(self, browser_id: str, initialization_key: tuple) -> None:
        with self._lock:
            self._initialized.add((browser_id, initialization_key))


@st.cache_resource
def _get_initialization_registry() -> _InitializationRegistry:
    return _InitializationRegistry()


def initialize_selected_rag(
    sidebar: SidebarSettings,
    browser_id: str | None = None,
) -> RAGSystem | None:
    """Confirm and initialize the selected retrieval resources."""
    if sidebar.retrieval_source == "bge":
        if sidebar.bge_embedding_config is None:
            raise ValueError("BGE embedding settings are required.")
        initialization_key = (
            "bge",
            sidebar.collection_name,
            sidebar.bge_embedding_config.backend,
            sidebar.bge_embedding_config.endpoint_url,
        )
        file_signature = ()
        selected_index = ("bge", sidebar.collection_name)
        if not _is_initialization_confirmed(
            sidebar.retrieval_source,
            initialization_key,
            browser_id,
        ):
            try:
                point_count = get_collection_count(
                    sidebar.qdrant_credentials,
                    sidebar.collection_name,
                )
            except ApiException as exc:
                st.error(f"Unable to check the selected Qdrant collection: {exc}")
                st.stop()
            if point_count == 0:
                show_missing_index_message("bge", sidebar.collection_name)
                st.stop()
    else:
        file_signature = get_pdf_file_signature()
        if not file_signature:
            show_missing_index_message("pdf", sidebar.collection_name)
            st.stop()
        selected_index = ("pdf", sidebar.collection_name)
        initialization_key = ("pdf", sidebar.collection_name, file_signature)

    _reset_chat_for_changed_index(selected_index)
    _confirm_retrieval_initialization(
        sidebar,
        initialization_key,
        browser_id,
    )

    initialization_status = None
    try:
        if sidebar.retrieval_source == "bge" and sidebar.debug_mode:
            with st.status(
                "Preparing BGE-M3 retrieval...",
                expanded=True,
            ) as initialization_status:

                def report_progress(message: str) -> None:
                    initialization_status.write(message)

                rag_system, _ = _build_rag_system(
                    sidebar,
                    file_signature,
                    report_progress,
                )
                initialization_status.update(
                    label="BGE-M3 retrieval is ready.",
                    state="complete",
                    expanded=False,
                )
        elif sidebar.retrieval_source == "bge":
            with st.spinner("Initializing retrieval..."):
                rag_system, _ = _build_rag_system(sidebar, file_signature)
        else:
            rag_system, _ = _build_rag_system(sidebar, file_signature)
    except (APIError, ApiException, OSError, RuntimeError, ValueError) as exc:
        st.session_state.retrieval_initialization_in_progress = False
        if initialization_status is not None:
            initialization_status.update(
                label=(
                    "BGE-M3 retrieval initialization failed."
                    if sidebar.retrieval_source == "bge"
                    else "PDF/Gemini retrieval initialization failed."
                ),
                state="error",
                expanded=True,
            )
        st.error(f"Unable to initialize the selected retrieval source: {exc}")
        st.stop()

    st.session_state.retrieval_initialization_complete_key = initialization_key
    if st.session_state.get("retrieval_initialization_in_progress", False):
        st.session_state.retrieval_initialization_in_progress = False
        st.rerun()
    if rag_system is None:
        show_missing_index_message(
            sidebar.retrieval_source,
            sidebar.collection_name,
        )
        return None
    if browser_id is not None:
        _get_initialization_registry().add(browser_id, initialization_key)
    return rag_system


def _reset_chat_for_changed_index(selected_index: tuple[str, str]) -> None:
    if st.session_state.get("active_retrieval_index") == selected_index:
        return
    st.session_state.messages = []
    st.session_state.pop("pending_query", None)
    st.session_state.pop("rag_error", None)
    st.session_state.active_retrieval_index = selected_index
    st.session_state.pop("confirmed_retrieval_initialization_key", None)


def _confirm_retrieval_initialization(
    sidebar: SidebarSettings,
    initialization_key: tuple,
    browser_id: str | None = None,
) -> None:
    confirmed = _is_initialization_confirmed(
        sidebar.retrieval_source,
        initialization_key,
        browser_id,
    )
    initialization_in_progress = st.session_state.get(
        "retrieval_initialization_in_progress",
        False,
    )
    if confirmed:
        if initialization_in_progress:
            sidebar.initialization_button_slot.button(
                "Initializing retrieval...",
                type="primary",
                disabled=True,
                key="initialize_retrieval",
            )
        return

    if st.session_state.get("pending_query") is not None:
        st.info(
            "The selected index needs initialization before your pending "
            "question can be processed."
        )
    else:
        st.info(
            "Open the sidebar and confirm to initialize the embeddings retrieval. "
            "No query is embedded until you submit a question."
        )
    if sidebar.initialization_button_slot.button(
        "Initialize retrieval",
        type="primary",
        disabled=st.session_state.get(
            "retrieval_initialization_in_progress",
            False,
        ),
        key="initialize_retrieval",
    ):
        st.session_state.confirmed_retrieval_initialization_key = initialization_key
        st.session_state.retrieval_initialization_in_progress = True
        st.rerun()
    st.stop()


def _is_initialization_confirmed(
    retrieval_source: str,
    initialization_key: tuple,
    browser_id: str | None = None,
) -> bool:
    if (
        browser_id is not None
        and _get_initialization_registry().contains(browser_id, initialization_key)
    ):
        return True
    confirmed_key = st.session_state.get("confirmed_retrieval_initialization_key")
    if confirmed_key == initialization_key:
        return True
    return (
        retrieval_source == "bge"
        and isinstance(confirmed_key, tuple)
        and len(confirmed_key) == 5
        and confirmed_key[:2] == initialization_key[:2]
        and confirmed_key[3:] == initialization_key[2:]
    )


def _build_rag_system(
    sidebar: SidebarSettings,
    file_signature: tuple[tuple[str, int, int], ...],
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[RAGSystem | None, list[str]]:
    return get_rag_system(
        sidebar.api_key,
        sidebar.qdrant_credentials,
        file_signature,
        sidebar.chat_model,
        retrieval_source=sidebar.retrieval_source,
        bge_embedding_config=sidebar.bge_embedding_config,
        collection_name=sidebar.collection_name,
        _progress_callback=progress_callback,
    )
