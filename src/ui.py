import streamlit as st

from src.config import DATA_DIRECTORY, PAGE_ICON, PAGE_TITLE


def show_page_header() -> None:
    """Configure Streamlit page settings and render the title/intro block."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
    )
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.markdown(
        "Ask questions about **National Health Insurance (NHI)**, **ARC**, **health checkups**, "
        "and **administrative procedures** in Taiwan—grounded strictly in official PDF documents."
    )


def show_document_inventory() -> None:
    """Display available PDF documents in the sidebar."""
    with st.sidebar:
        st.subheader("📂 Loaded Official Documents")
        DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
        available_pdfs = sorted(DATA_DIRECTORY.glob("*.pdf"))
        if available_pdfs:
            for pdf in available_pdfs:
                st.write(f"- `{pdf.name}`")
        else:
            st.warning(
                f"No PDFs found in `{DATA_DIRECTORY.name}/`. Add official PDFs and rerun."
            )


def show_api_key_message() -> None:
    """Prompt the user to configure GOOGLE_API_KEY."""
    st.info(
        "Please provide a `GOOGLE_API_KEY` via `.streamlit/secrets.toml`, "
        "an environment variable, or the sidebar to start."
    )


def show_missing_pdfs_message() -> None:
    """Inform the user that no reference PDFs were found."""
    st.error(
        f"No PDF documents found in `{DATA_DIRECTORY}`. "
        "Please place official PDF files inside the `data/` folder and refresh the page."
    )


def render_chat(rag_chain) -> None:
    """Render chat history and handle new user prompts against the RAG chain."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Chat Input
    if user_query := st.chat_input(
        "Ask about Taiwan NHI, ARC, health exams, or student procedures..."
    ):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate RAG Response
        with st.chat_message("assistant"), st.spinner("Searching official documents..."):
            response = rag_chain.invoke(user_query)
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
