import streamlit as st

from src.auth import resolve_api_key
from src.rag import get_rag_system
from src.ui import (
    render_chat,
    show_api_key_message,
    show_document_inventory,
    show_missing_pdfs_message,
    show_model_selector,
    show_page_header,
)
from src.ui_debug import show_debug_toggle


def main() -> None:
    api_key = resolve_api_key()
    show_page_header()
    show_document_inventory()
    model_disabled = st.session_state.get("rag_processing", False)
    chat_model = show_model_selector(disabled=model_disabled)
    debug_mode = show_debug_toggle(
        disabled=model_disabled
    )

    if not api_key:
        show_api_key_message()
        st.stop()

    rag_system, _indexed_files = get_rag_system(api_key, chat_model)
    if rag_system is None:
        show_missing_pdfs_message()
        st.stop()

    render_chat(rag_system, chat_model, debug_mode)


if __name__ == "__main__":
    main()
