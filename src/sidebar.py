from dataclasses import dataclass, field

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from src.auth import (
    BGEEmbeddingConfig,
    QdrantCloudCredentials,
    resolve_api_key,
    resolve_bge_embedding_config,
    resolve_qdrant_cloud_credentials,
)
from src.config import (
    BGE_COLLECTION,
    BGE_EMBEDDING_DIMENSIONS,
    CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    EMBEDDING_DIMENSIONS,
    PDF_DIRECTORY,
    QDRANT_COLLECTION,
)
from src.retrieval.collections import (
    get_collection_summary,
    list_compatible_collections,
)
from src.ui import show_api_key_message, show_qdrant_cloud_config_message


@dataclass(frozen=True)
class SidebarSettings:
    api_key: str = field(repr=False)
    qdrant_credentials: QdrantCloudCredentials = field(repr=False)
    retrieval_source: str
    bge_embedding_config: BGEEmbeddingConfig | None
    collection_name: str
    chat_model: str
    debug_mode: bool
    initialization_button_slot: DeltaGenerator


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
        collection_names = _get_collection_options(
            qdrant_credentials,
            retrieval_source="bge",
            dimensions=BGE_EMBEDDING_DIMENSIONS,
            default_collection=BGE_COLLECTION,
            disabled=disabled,
        )
        if not collection_names:
            st.info(
                "No Qdrant collections with a 1,024-dimensional cosine vector "
                "were found. Run the BGE-M3 ingestor first."
            )
            st.stop()
        collection_name = _show_collection_selector(
            collection_names,
            retrieval_source="bge",
            default_collection=BGE_COLLECTION,
            dimensions=BGE_EMBEDDING_DIMENSIONS,
            disabled=disabled,
        )
        initialization_button_slot = _show_initialization_button_slot()
        chat_model = _show_model_selector(disabled=disabled)
        _show_document_inventory(
            retrieval_source,
            bge_embedding_config,
        )
    else:
        collection_names = _get_collection_options(
            qdrant_credentials,
            retrieval_source="pdf",
            dimensions=EMBEDDING_DIMENSIONS,
            default_collection=QDRANT_COLLECTION,
            include_missing_default=True,
            disabled=disabled,
        )
        collection_name = _show_collection_selector(
            collection_names,
            retrieval_source="pdf",
            default_collection=QDRANT_COLLECTION,
            dimensions=EMBEDDING_DIMENSIONS,
            disabled=disabled,
        )
        initialization_button_slot = _show_initialization_button_slot()
        chat_model = _show_model_selector(disabled=disabled)
        _show_document_inventory(
            retrieval_source,
        )

    if st.session_state.get("debug_mode", False) and not disabled:
        _show_collection_summary(qdrant_credentials, collection_name)

    debug_mode = _show_debug_toggle(disabled=disabled)
    return SidebarSettings(
        api_key=api_key,
        qdrant_credentials=qdrant_credentials,
        retrieval_source=retrieval_source,
        bge_embedding_config=bge_embedding_config,
        collection_name=collection_name,
        chat_model=chat_model,
        debug_mode=debug_mode,
        initialization_button_slot=initialization_button_slot,
    )


def _get_collection_options(
    qdrant_credentials: QdrantCloudCredentials,
    *,
    retrieval_source: str,
    dimensions: int,
    default_collection: str,
    disabled: bool,
    include_missing_default: bool = False,
) -> list[str]:
    """Reuse the selected collection while controls are locked for a request."""
    selected_collection = st.session_state.get(f"{retrieval_source}_collection")
    if disabled and selected_collection:
        return [selected_collection]

    return list_compatible_collections(
        qdrant_credentials,
        dimensions,
        default_collection=default_collection,
        include_missing_default=include_missing_default,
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


def _show_collection_selector(
    collections: list[str],
    *,
    retrieval_source: str,
    default_collection: str,
    dimensions: int,
    disabled: bool = False,
) -> str:
    """Select a compatible collection, defaulting to the route's index."""
    if not collections:
        raise ValueError("At least one compatible Qdrant collection is required.")

    key = f"{retrieval_source}_collection"
    if st.session_state.get(key) not in collections:
        st.session_state[key] = (
            default_collection if default_collection in collections else collections[0]
        )

    with st.sidebar:
        return st.selectbox(
            "Collection",
            options=collections,
            index=collections.index(st.session_state[key]),
            key=key,
            disabled=disabled,
            help=(
                f"Only collections with an unnamed {dimensions}-dimensional "
                "cosine vector are listed. The collection must also use the "
                "same embedding model and settings as this retrieval route."
            ),
        )


def _show_document_inventory(
    retrieval_source: str,
    bge_embedding_config: BGEEmbeddingConfig | None = None,
) -> None:
    """Display information about the selected retrieval index."""
    with st.sidebar:
        if retrieval_source == "bge":
            st.subheader("🌐 Crawled document index")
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


def _show_collection_summary(
    qdrant_credentials: QdrantCloudCredentials,
    collection_name: str,
) -> None:
    """Display compact vector and index statistics below the collection picker."""
    collection_summary = get_collection_summary(
        qdrant_credentials,
        collection_name,
    )
    with st.sidebar:
        st.caption(f"Qdrant collection: `{collection_name}`")
        if collection_summary is None:
            st.caption("Collection not created yet.")
            return

        point_count = (
            f"{collection_summary.point_count:,}"
            if collection_summary.point_count is not None
            else "n/a"
        )
        dimensions = (
            f"{collection_summary.vector_dimensions:,}D"
            if collection_summary.vector_dimensions is not None
            else "unknown dimensions"
        )
        distance = collection_summary.distance or "unknown distance"
        indexed_count = (
            f"{collection_summary.indexed_vectors_count:,}"
            if collection_summary.indexed_vectors_count is not None
            else "n/a"
        )
        st.caption(f"Points: {point_count} · Vector: {dimensions} {distance}")
        st.caption(
            f"Indexed vectors: {indexed_count} · Status: {collection_summary.status}"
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


def _show_initialization_button_slot() -> DeltaGenerator:
    """Reserve sidebar space for the retrieval initialization button."""
    with st.sidebar:
        return st.empty()


def _show_debug_toggle(*, disabled: bool = False) -> bool:
    """Show the opt-in debug toggle and explain its behavior."""
    with st.sidebar:
        st.divider()
        debug_mode = st.toggle(
            "Debug mode",
            value=False,
            key="debug_mode",
            disabled=disabled,
            help=(
                "Show embedding vectors, retrieved chunks, model prompts, "
                "responses, and timings. Debug mode is locked while retrieval "
                "resources or a response are being processed."
            ),
        )
        if debug_mode:
            st.warning(
                "Debug details include your question, retrieved document text, and model prompt. "
                "Do not enable this on a shared or public deployment."
            )
    return debug_mode
