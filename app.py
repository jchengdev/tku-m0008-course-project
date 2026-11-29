import streamlit as st

from src.auth import resolve_api_key
from src.rag import get_rag_chain
from src.ui import (
    render_chat,
    show_api_key_message,
    show_document_inventory,
    show_missing_pdfs_message,
    show_page_header,
)


def main() -> None:
    api_key = resolve_api_key()
    show_page_header()
    show_document_inventory()

    if not api_key:
        show_api_key_message()
        st.stop()

    rag_chain, _indexed_files = get_rag_chain(api_key)
    if rag_chain is None:
        show_missing_pdfs_message()
        st.stop()

    render_chat(rag_chain)


if __name__ == "__main__":
    main()
