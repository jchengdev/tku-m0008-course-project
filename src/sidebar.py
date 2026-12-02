from dataclasses import dataclass, field

import streamlit as st

from src.auth import (
    BGEEmbeddingConfig,
    QdrantCloudCredentials,
    resolve_api_key,
    resolve_bge_embedding_config,
    resolve_qdrant_cloud_credentials,
)
from src.config import BGE_COLLECTION, CHAT_MODELS, DEFAULT_CHAT_MODEL, PDF_DIRECTORY
from src.retrieval.bge import list_bge_collections
from src.ui import show_api_key_message, show_qdrant_cloud_config_message


@dataclass(frozen=True)
class SidebarSettings:
    api_key: str = field(repr=False)
    qdrant_credentials: QdrantCloudCredentials = field(repr=False)
    retrieval_source: str
    bge_embedding_config: BGEEmbeddingConfig | None
    bge_collection: str
    chat_model: str
    debug_mode: bool


def render_sidebar(*, disabled: bool = False) -> SidebarSettings:
    """Render the sidebar controls and return the selected app settings."""
    bge_config_error = None
    try:
        bge_embedding_config = resolve_bge_embedding_config()
    except ValueError as exc:
        bge_config_error = str(exc)
        bge_embedding_config = None

    retrieval_source = _show_retrieval_source_selector(
        bge_backend=(
            bge_embedding_config.backend if bge_embedding_config else "local"
        ),
        disabled=disabled,
    )
    if retrieval_source == "bge" and bge_config_error is not None:
        st.error(f"Invalid BGE-M3 embedding configuration: {bge_config_error}")
        st.stop()

    api_key = resolve_api_key()
    if not api_key:
        show_api_key_message()
        st.stop()

    qdrant_credentials = resolve_qdrant_cloud_credentials()
    if qdrant_credentials is None:
        show_qdrant_cloud_config_message()
        st.stop()

    if retrieval_source == "bge":
        bge_collections = list_bge_collections(qdrant_credentials)
        if not bge_collections:
            st.info(
                "No Qdrant collections with a 1,024-dimensional cosine vector "
                "were found. Run the BGE-M3 ingestor first."
            )
            st.stop()
        bge_collection = _show_bge_collection_selector(
            bge_collections,
            disabled=disabled,
        )
        chat_model = _show_model_selector(disabled=disabled)
        _show_document_inventory(
            retrieval_source,
            bge_embedding_config,
            bge_collection,
        )
    else:
        bge_collection = BGE_COLLECTION
        chat_model = _show_model_selector(disabled=disabled)
        _show_document_inventory(retrieval_source)

    debug_mode = _show_debug_toggle(disabled=disabled)
    return SidebarSettings(
        api_key=api_key,
        qdrant_credentials=qdrant_credentials,
        retrieval_source=retrieval_source,
        bge_embedding_config=bge_embedding_config,
        bge_collection=bge_collection,
        chat_model=chat_model,
        debug_mode=debug_mode,
    )


def _show_retrieval_source_selector(
    *,
    bge_backend: str,
    disabled: bool = False,
) -> str:
    """Choose between the PDF/Gemini and crawled/BGE-M3 indexes."""
    with st.sidebar:
        return st.selectbox(
            "Retrieval index",
            options=("pdf", "bge"),
            format_func=lambda source: (
                "Local PDFs · Gemini embeddings"
                if source == "pdf"
                else f"Crawled records · BGE-M3 ({bge_backend})"
            ),
            key="retrieval_source",
            disabled=disabled,
            help=(
                "Choose which indexed collection and embedding model to use "
                "for retrieval."
            ),
        )


def _show_bge_collection_selector(
    collections: list[str],
    *,
    disabled: bool = False,
) -> str:
    """Select a BGE-compatible collection, defaulting to the ingestor's."""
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


def _show_document_inventory(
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


def _show_model_selector(*, disabled: bool = False) -> str:
    """Select the Gemini chat model used for new responses."""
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


def _show_debug_toggle(*, disabled: bool = False) -> bool:
    """Show the opt-in debug toggle and explain its behavior."""
    with st.sidebar:
        st.divider()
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
