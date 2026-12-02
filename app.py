import streamlit as st

from src.auth import resolve_api_key, resolve_qdrant_cloud_credentials
from src.rag import get_bge_collection_count, get_pdf_file_signature, get_rag_system
from src.ui import (
    render_chat,
    show_api_key_message,
    show_document_inventory,
    show_missing_index_message,
    show_model_selector,
    show_page_header,
    show_qdrant_cloud_config_message,
    show_retrieval_source_selector,
)
from src.ui_debug import show_debug_toggle


def main() -> None:
    api_key = resolve_api_key()
    show_page_header()
    model_disabled = st.session_state.get("rag_processing", False)
    retrieval_source = show_retrieval_source_selector(disabled=model_disabled)
    show_document_inventory(retrieval_source)
    if st.session_state.get("active_retrieval_source") != retrieval_source:
        st.session_state.messages = []
        st.session_state.pop("pending_query", None)
        st.session_state.pop("rag_error", None)
        st.session_state.active_retrieval_source = retrieval_source

    chat_model = show_model_selector(disabled=model_disabled)
    debug_mode = show_debug_toggle(disabled=model_disabled)

    if not api_key:
        show_api_key_message()
        st.stop()

    qdrant_credentials = resolve_qdrant_cloud_credentials()
    if qdrant_credentials is None:
        show_qdrant_cloud_config_message()
        st.stop()

    if retrieval_source == "bge":
        point_count = get_bge_collection_count(qdrant_credentials)
        if point_count == 0:
            show_missing_index_message(retrieval_source)
            st.stop()
        file_signature = ((retrieval_source, point_count, 0),)
    else:
        file_signature = get_pdf_file_signature()

    try:
        rag_system, _ = get_rag_system(
            api_key,
            qdrant_credentials,
            file_signature,
            chat_model,
            retrieval_source=retrieval_source,
        )
    except (RuntimeError, ValueError) as exc:
        st.error(f"Unable to initialize the selected retrieval source: {exc}")
        st.stop()
    if rag_system is None:
        show_missing_index_message(retrieval_source)
        st.stop()

    render_chat(rag_system, chat_model, debug_mode)


if __name__ == "__main__":
    main()
