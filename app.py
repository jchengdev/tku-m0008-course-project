import streamlit as st

from src.retrieval.controller import initialize_selected_rag
from src.sidebar import render_sidebar
from src.ui import render_chat, show_page_header


def main() -> None:
    show_page_header()
    sidebar = render_sidebar(disabled=_controls_disabled())
    rag_system = initialize_selected_rag(sidebar)
    if rag_system is None:
        return
    render_chat(rag_system, sidebar.chat_model, sidebar.debug_mode)


def _controls_disabled() -> bool:
    return (
        st.session_state.get("rag_processing", False)
        or st.session_state.get("retrieval_initialization_in_progress", False)
    )


if __name__ == "__main__":
    main()
