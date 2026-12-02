from typing import Any

import streamlit as st

from src.rag import RAGSystem
from src.rag_debug import RAGDebugTrace, get_index_debug_samples


def show_debug_toggle(*, disabled: bool = False) -> bool:
    """Show the opt-in debug toggle and explain what it reveals."""
    with st.sidebar:
        debug_mode = st.toggle(
            "Debug mode",
            value=False,
            key="debug_mode",
            disabled=disabled,
            help="Show embedding vectors, retrieved chunks, model prompts, responses, and timings.",
        )
        if debug_mode:
            st.warning(
                "Debug details include your question, retrieved document text, and model prompt. "
                "Do not enable this on a shared or public deployment."
            )
        if disabled:
            st.caption(
                "Debug mode is locked while retrieval resources or a response "
                "are being processed."
            )
    return debug_mode


def render_debug_trace(trace: RAGDebugTrace) -> None:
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

        with st.expander("Qdrant retrieval results"):
            for index, document in enumerate(trace["retrieved_documents"], start=1):
                source_label = (
                    f"{document['source']} — page {document['page']}"
                    if document["page"] is not None
                    else f"{document['title']} — {document['source']}".strip(" —")
                )
                st.markdown(
                    f"**{index}. {source_label} "
                    f"(score: {document['score']})**"
                )
                st.write(document["content"])

        st.markdown("**Gemini request**")
        st.write(
            {
                "model": trace["model"],
                "messages": trace["prompt_messages"],
            }
        )
        st.markdown("**Gemini response**")
        st.write(trace["response"])
        if trace["usage_metadata"]:
            st.write("Token usage:", trace["usage_metadata"])
        if trace["response_metadata"]:
            st.write("Response metadata:", trace["response_metadata"])


def render_index_vectors(rag_system: RAGSystem) -> None:
    """Display a small sample of vectors currently stored in Qdrant."""
    with st.expander("Qdrant stored-vector samples"):
        samples = get_index_debug_samples(rag_system.vectorstore)
        if not samples:
            st.info("Qdrant does not currently contain any indexed chunks.")
            return

        for index, sample in enumerate(samples, start=1):
            source_label = (
                f"{sample['source']} — page {sample['page']}"
                if sample["page"] is not None
                else f"{sample['title']} — {sample['source']}".strip(" —")
            )
            with st.expander(
                f"Vector {index}: {source_label}"
            ):
                st.caption(f"Chunk ID: {sample['id']}")
                st.write("Stored text chunk:", sample["content"])
                st.write("Vector dimensions:", len(sample["embedding"]))
                st.json(sample["embedding"])


def render_gemini_request(status: Any, model: str, messages: list[dict[str, str]]) -> None:
    """Show the outgoing Gemini prompt inside the active request status."""
    with status.expander("Gemini request (before sending)"):
        st.write({"model": model, "messages": messages})
