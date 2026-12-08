from src.browser_identity import require_browser_identity
from src.retrieval.controller import initialize_selected_rag
from src.sidebar import render_sidebar
from src.ui import render_chat, show_page_header


def main() -> None:
    show_page_header()
    browser_id = require_browser_identity()
    sidebar = render_sidebar()
    rag_system = initialize_selected_rag(sidebar, browser_id)
    if rag_system is None:
        return
    render_chat(rag_system, sidebar.chat_model, sidebar.debug_mode)


if __name__ == "__main__":
    main()
