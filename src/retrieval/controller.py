from collections.abc import Callable

import streamlit as st

from src.rag import RAGSystem
from src.retrieval.bge import get_bge_collection_count
from src.retrieval.factory import get_rag_system
from src.retrieval.gemini_pdf import get_pdf_file_signature
from src.sidebar import SidebarSettings
from src.ui import show_missing_index_message


def initialize_selected_rag(sidebar: SidebarSettings) -> RAGSystem | None:
    """Confirm and initialize the selected retrieval resources."""
    if sidebar.retrieval_source == "bge":
        if sidebar.bge_embedding_config is None:
            raise ValueError("BGE embedding settings are required.")
        point_count = get_bge_collection_count(
            sidebar.qdrant_credentials,
            sidebar.bge_collection,
        )
        if point_count == 0:
            show_missing_index_message("bge", sidebar.bge_collection)
            st.stop()
        file_signature = ((sidebar.bge_collection, point_count, 0),)
        selected_index = ("bge", sidebar.bge_collection)
        initialization_key = (
            "bge",
            sidebar.bge_collection,
            point_count,
            sidebar.bge_embedding_config.backend,
            sidebar.bge_embedding_config.endpoint_url,
        )
    else:
        point_count = 0
        file_signature = get_pdf_file_signature()
        selected_index = ("pdf", "")
        initialization_key = ("pdf", file_signature)

    _reset_chat_for_changed_index(selected_index)
    if sidebar.retrieval_source == "bge":
        _confirm_bge_retrieval(sidebar, point_count)

    initialization_complete = (
        st.session_state.get("retrieval_initialization_complete_key")
        == initialization_key
    )
    if (
        not initialization_complete
        and not st.session_state.get("retrieval_initialization_in_progress", False)
    ):
        st.session_state.retrieval_initialization_in_progress = True
        st.rerun()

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
    except (OSError, RuntimeError, ValueError) as exc:
        st.session_state.retrieval_initialization_in_progress = False
        if initialization_status is not None:
            initialization_status.update(
                label="BGE-M3 retrieval initialization failed.",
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
            sidebar.bge_collection,
        )
        return None
    return rag_system


def _reset_chat_for_changed_index(selected_index: tuple[str, str]) -> None:
    if st.session_state.get("active_retrieval_index") == selected_index:
        return
    st.session_state.messages = []
    st.session_state.pop("pending_query", None)
    st.session_state.pop("rag_error", None)
    st.session_state.active_retrieval_index = selected_index
    st.session_state.pop("confirmed_bge_retrieval", None)


def _confirm_bge_retrieval(sidebar: SidebarSettings, point_count: int) -> None:
    embedding_config = sidebar.bge_embedding_config
    if embedding_config is None:
        raise ValueError("BGE embedding settings are required.")

    confirmation_key = (
        sidebar.retrieval_source,
        sidebar.bge_collection,
        embedding_config.backend,
        embedding_config.endpoint_url,
    )
    if st.session_state.get("confirmed_bge_retrieval") == confirmation_key:
        return

    if sidebar.debug_mode:
        st.info(
            f"Ready to search `{sidebar.bge_collection}` ({point_count:,} chunks) "
            f"using the {embedding_config.backend} BGE-M3 backend. "
            "Local mode may download several gigabytes and load the model "
            "into memory. No query will be embedded until you confirm."
        )
    else:
        st.info(
            "Confirm to initialize the embeddings retrieval. "
            "No query is embedded until you submit a question."
        )
    if st.button(
        "Initialize retrieval",
        type="primary",
        disabled=(
            st.session_state.get("rag_processing", False)
            or st.session_state.get("retrieval_initialization_in_progress", False)
        ),
        key="initialize_bge_retrieval",
    ):
        st.session_state.confirmed_bge_retrieval = confirmation_key
        st.rerun()
    st.stop()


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
        bge_collection=sidebar.bge_collection,
        _progress_callback=progress_callback,
    )
