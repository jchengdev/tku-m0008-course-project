import streamlit as st

from src.auth import resolve_api_key
from src.rag import get_rag_system
from src.ui import (
    render_chat,
    show_api_key_message,
    show_document_inventory,
    show_missing_pdfs_message,
    show_page_header,
)
from src.ui_debug import show_debug_toggle


def main() -> None:
    api_key = resolve_api_key()
    show_page_header()
    show_document_inventory()
    debug_mode = show_debug_toggle(
        disabled=st.session_state.get("rag_processing", False)
    )

    if not api_key:
        show_api_key_message()
        st.stop()

    rag_system, _indexed_files = get_rag_system(api_key)
    if rag_system is None:
        show_missing_pdfs_message()
        st.stop()

    render_chat(rag_system, debug_mode)


if __name__ == "__main__":
    main()
