from typing import Any

import streamlit as st

from src.config import DATA_DIRECTORY, PAGE_ICON, PAGE_TITLE
from src.rag import RAGSystem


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


def show_debug_toggle() -> bool:
    """Show the opt-in debug toggle and explain what it reveals."""
    with st.sidebar:
        debug_mode = st.toggle(
            "Debug mode",
            value=False,
            help="Show embedding vectors, retrieved chunks, model prompts, responses, and timings.",
        )
        if debug_mode:
            st.warning(
                "Debug details include your question, retrieved document text, and model prompt. "
                "Do not enable this on a shared or public deployment."
            )
    return debug_mode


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


def _render_debug_trace(trace: dict[str, Any]) -> None:
    """Display diagnostic details for one RAG request."""
    with st.expander("🔍 Debug details"):
        st.caption(
            "This trace contains request text and retrieved source content. "
            "API keys are not included."
        )
        st.write(
            {
                "embedding_seconds": round(trace["embedding_seconds"], 3),
                "chroma_search_seconds": round(trace["retrieval_seconds"], 3),
                "gemini_seconds": round(trace["model_seconds"], 3),
                "time_to_first_gemini_token_seconds": (
                    round(trace["time_to_first_token_seconds"], 3)
                    if trace["time_to_first_token_seconds"] is not None
                    else None
                ),
            }
        )

        with st.expander("Embedding request and query vector"):
            st.write("Text sent for embedding:", trace["question"])
            st.write("Vector dimensions:", len(trace["query_embedding"]))
            st.json(trace["query_embedding"])

        with st.expander("Chroma retrieval results"):
            for index, document in enumerate(trace["retrieved_documents"], start=1):
                st.markdown(
                    f"**{index}. {document['source']} — page {document['page']} "
                    f"(score: {document['score']})**"
                )
                st.write(document["content"])

        st.markdown("**Gemini request**")
        st.write(
            {
                "model": trace["model"],
                "temperature": trace["temperature"],
                "messages": trace["prompt_messages"],
            }
        )
        st.markdown("**Gemini response**")
        st.write(trace["response"])
        if trace["usage_metadata"]:
            st.write("Token usage:", trace["usage_metadata"])
        if trace["response_metadata"]:
            st.write("Response metadata:", trace["response_metadata"])


def _render_index_vectors(rag_system: RAGSystem) -> None:
    """Display a small sample of vectors currently stored in Chroma."""
    with st.expander("Chroma stored-vector samples"):
        samples = rag_system.get_index_debug_samples()
        if not samples:
            st.info("Chroma does not currently contain any indexed chunks.")
            return

        for index, sample in enumerate(samples, start=1):
            with st.expander(
                f"Vector {index}: {sample['source']} — page {sample['page']}"
            ):
                st.caption(f"Chunk ID: {sample['id']}")
                st.write("Stored text chunk:", sample["content"])
                st.write("Vector dimensions:", len(sample["embedding"]))
                st.json(sample["embedding"])


def render_chat(rag_system: RAGSystem, debug_mode: bool = False) -> None:
    """Render chat history and handle prompts using the RAG system."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if debug_mode and message.get("debug"):
                _render_debug_trace(message["debug"])

    if debug_mode:
        _render_index_vectors(rag_system)

    # User Chat Input
    if user_query := st.chat_input(
        "Ask about Taiwan NHI, ARC, health exams, or student procedures..."
    ):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate the answer while reporting retrieval/model progress and tokens.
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
                with status.expander("Gemini request (before sending)"):
                    st.write({"model": rag_system.llm.model, "messages": messages})

            try:
                response, debug_trace = rag_system.answer_question(
                    user_query,
                    debug=debug_mode,
                    progress_callback=report_progress,
                    token_callback=show_token,
                    request_callback=show_gemini_request,
                )
            except Exception:
                status.update(
                    label="The request failed. See the error details below.",
                    state="error",
                    expanded=True,
                )
                raise

            if not streamed_parts:
                response_placeholder.markdown(response)
            status.update(
                label="Answer generated",
                state="complete",
                expanded=False,
            )
            if debug_mode and debug_trace:
                _render_debug_trace(debug_trace)

        assistant_message = {"role": "assistant", "content": response}
        if debug_trace:
            assistant_message["debug"] = debug_trace
        st.session_state.messages.append(assistant_message)
