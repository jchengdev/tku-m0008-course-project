import streamlit as st

from src.auth import BGEEmbeddingConfig
from src.config import (
    BGE_COLLECTION,
    CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    PAGE_ICON,
    PAGE_TITLE,
    PDF_DIRECTORY,
)
from src.rag import RAGSystem
from src.ui_debug import (
    render_debug_trace,
    render_gemini_request,
    render_index_vectors,
)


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
        "and **administrative procedures** in Taiwan—grounded in indexed official sources."
    )


def show_retrieval_source_selector(*, disabled: bool = False) -> str:
    """Choose between the PDF/Gemini and crawled/BGE-M3 indexes."""
    with st.sidebar:
        return st.selectbox(
            "Retrieval index",
            options=("pdf", "bge"),
            format_func=lambda source: (
                "Local PDFs · Gemini embeddings"
                if source == "pdf"
                else "Crawled records · BGE-M3 (local)"
            ),
            key="retrieval_source",
            disabled=disabled,
            help=(
                "Choose which indexed collection and embedding model to use "
                "for retrieval."
            ),
        )


def show_bge_collection_selector(
    collections: list[str],
    *,
    disabled: bool = False,
) -> str:
    """Select a BGE-compatible Qdrant collection, defaulting to the ingestor's."""
    if not collections:
        raise ValueError("At least one BGE-compatible collection is required.")

    if st.session_state.get("bge_collection") not in collections:
        st.session_state.bge_collection = (
            BGE_COLLECTION if BGE_COLLECTION in collections else collections[0]
        )

    with st.sidebar:
        return st.selectbox(
            "Collection",
            options=collections,
            index=collections.index(st.session_state.bge_collection),
            key="bge_collection",
            disabled=disabled,
            help=(
                "Only collections with a 1,024-dimensional cosine vector are "
                "listed. The selected collection must have been embedded with "
                "the same BGE-M3 model and settings."
            ),
        )


def show_document_inventory(
    retrieval_source: str,
    bge_embedding_config: BGEEmbeddingConfig | None = None,
    bge_collection: str = BGE_COLLECTION,
) -> None:
    """Display information about the selected retrieval index."""
    with st.sidebar:
        if retrieval_source == "bge":
            st.subheader("🌐 Crawled document index")
            st.caption(f"Qdrant collection: `{bge_collection}`")
            if bge_embedding_config:
                st.caption(
                    f"BGE-M3 embeddings: `{bge_embedding_config.backend}` backend"
                )
            return

        st.subheader("📂 Loaded Official Documents")
        PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
        available_pdfs = sorted(PDF_DIRECTORY.glob("*.pdf"))
        if available_pdfs:
            for pdf in available_pdfs:
                st.write(f"- `{pdf.name}`")
        else:
            st.warning(
                f"No PDFs found in `{PDF_DIRECTORY.relative_to(PDF_DIRECTORY.parent.parent)}/`. "
                "Add PDFs there and rerun."
            )


def show_model_selector(*, disabled: bool = False) -> str:
    """Let the user select the Gemini chat model used for new responses."""
    labels = {
        "gemini-3.1-pro-preview": "Gemini 3.1 Pro (Preview)",
        "gemini-3-flash-preview": "Gemini 3 Flash (Preview)",
    }
    with st.sidebar:
        return st.selectbox(
            "Gemini chat model",
            options=CHAT_MODELS,
            index=CHAT_MODELS.index(DEFAULT_CHAT_MODEL),
            format_func=lambda model: labels.get(
                model, model.replace("-", " ").title()
            ),
            key="chat_model",
            disabled=disabled,
            help="Choose the Gemini model used to generate answers. Availability and quotas depend on your API project.",
        )


def show_api_key_message() -> None:
    """Prompt the user to configure GOOGLE_API_KEY."""
    st.info(
        "Please provide a `GOOGLE_API_KEY` via `.streamlit/secrets.toml`, "
        "an environment variable, or the sidebar to start."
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

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if debug_mode and message.get("debug"):
                render_debug_trace(message["debug"])

    if debug_mode:
        render_index_vectors(rag_system)

    pending_query = st.session_state.get("pending_query")
    if pending_query is None:
        if user_query := st.chat_input(
            "Ask about Taiwan NHI, ARC, health exams, or student procedures..."
        ):
            st.session_state.messages.append(
                {"role": "user", "content": user_query}
            )
            st.session_state.pending_query = user_query
            st.session_state.rag_processing = True
            st.rerun()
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
        except (RuntimeError, ValueError, OSError) as exc:
            status.update(
                label="The request failed.",
                state="error",
                expanded=True,
            )
            st.session_state.rag_error = (
                f"Request failed ({type(exc).__name__}): {exc}"
            )
            st.session_state.rag_processing = False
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
    st.session_state.rag_processing = False
    del st.session_state.pending_query
    st.rerun()
