import streamlit as st

from src.auth import (
    resolve_api_key,
    resolve_bge_embedding_config,
    resolve_qdrant_cloud_credentials,
)
from src.config import BGE_COLLECTION
from src.rag import (
    get_bge_collection_count,
    get_pdf_file_signature,
    get_rag_system,
    list_bge_collections,
)
from src.ui import (
    render_chat,
    show_api_key_message,
    show_bge_collection_selector,
    show_document_inventory,
    show_missing_index_message,
    show_model_selector,
    show_page_header,
    show_qdrant_cloud_config_message,
    show_retrieval_source_selector,
)
from src.ui_debug import show_debug_toggle


def main() -> None:
    api_key = resolve_api_key()
    show_page_header()
    model_disabled = (
        st.session_state.get("rag_processing", False)
        or st.session_state.get("retrieval_initialization_in_progress", False)
    )
    retrieval_source = show_retrieval_source_selector(disabled=model_disabled)
    if retrieval_source == "bge":
        try:
            bge_embedding_config = resolve_bge_embedding_config()
        except ValueError as exc:
            st.error(f"Invalid BGE-M3 embedding configuration: {exc}")
            st.stop()
    else:
        bge_embedding_config = None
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
        bge_collection = show_bge_collection_selector(
            bge_collections,
            disabled=model_disabled,
        )
        chat_model = show_model_selector(disabled=model_disabled)
        show_document_inventory(
            retrieval_source,
            bge_embedding_config,
            bge_collection,
        )
        selected_index = (retrieval_source, bge_collection)
        point_count = get_bge_collection_count(qdrant_credentials, bge_collection)
        if point_count == 0:
            show_missing_index_message(retrieval_source, bge_collection)
            st.stop()
        file_signature = ((bge_collection, point_count, 0),)
    else:
        bge_collection = BGE_COLLECTION
        chat_model = show_model_selector(disabled=model_disabled)
        show_document_inventory(retrieval_source)
        selected_index = (retrieval_source, "")
        file_signature = get_pdf_file_signature()

    debug_mode = show_debug_toggle(disabled=model_disabled)

    if retrieval_source == "bge":
        initialization_key = (
            retrieval_source,
            bge_collection,
            point_count,
            bge_embedding_config.backend,
            bge_embedding_config.endpoint_url,
        )
    else:
        initialization_key = (retrieval_source, file_signature)

    if st.session_state.get("active_retrieval_index") != selected_index:
        st.session_state.messages = []
        st.session_state.pop("pending_query", None)
        st.session_state.pop("rag_error", None)
        st.session_state.active_retrieval_index = selected_index
        st.session_state.pop("confirmed_bge_retrieval", None)

    if retrieval_source == "bge":
        confirmation_key = (
            retrieval_source,
            bge_collection,
            bge_embedding_config.backend,
            bge_embedding_config.endpoint_url,
        )
        if (
            st.session_state.get("confirmed_bge_retrieval") != confirmation_key
        ):
            if debug_mode:
                st.info(
                    f"Ready to search `{bge_collection}` ({point_count:,} chunks) "
                    f"using the {bge_embedding_config.backend} BGE-M3 backend. "
                    "Local mode may download several gigabytes and load the model "
                    "into memory. No query will be embedded until you confirm."
                )
            else:
                st.info(
                    "Confirm to initialize the embeddings retrieval. "
                    "No query is embedded until you submit a question."
                )
            if st.button(
                "Initialize retrieval",
                type="primary",
                disabled=model_disabled,
                key="initialize_bge_retrieval",
            ):
                st.session_state.confirmed_bge_retrieval = confirmation_key
            else:
                st.stop()

    initialization_complete = (
        st.session_state.get("retrieval_initialization_complete_key")
        == initialization_key
    )
    if (
        not initialization_complete
        and not st.session_state.get("retrieval_initialization_in_progress", False)
    ):
        st.session_state.retrieval_initialization_in_progress = True
        st.rerun()

    initialization_status = None
    try:
        if retrieval_source == "bge":
            if debug_mode:
                with st.status(
                    "Preparing BGE-M3 retrieval...", expanded=True
                ) as initialization_status:
                    def report_initialization_progress(message: str) -> None:
                        initialization_status.write(message)

                    rag_system, _ = get_rag_system(
                        api_key,
                        qdrant_credentials,
                        file_signature,
                        chat_model,
                        retrieval_source=retrieval_source,
                        bge_embedding_config=bge_embedding_config,
                        bge_collection=bge_collection,
                        _progress_callback=report_initialization_progress,
                    )
                    initialization_status.update(
                        label="BGE-M3 retrieval is ready.",
                        state="complete",
                        expanded=False,
                    )
            else:
                with st.spinner("Initializing retrieval..."):
                    rag_system, _ = get_rag_system(
                        api_key,
                        qdrant_credentials,
                        file_signature,
                        chat_model,
                        retrieval_source=retrieval_source,
                        bge_embedding_config=bge_embedding_config,
                        bge_collection=bge_collection,
                    )
        else:
            rag_system, _ = get_rag_system(
                api_key,
                qdrant_credentials,
                file_signature,
                chat_model,
                retrieval_source=retrieval_source,
                bge_embedding_config=bge_embedding_config,
                bge_collection=bge_collection,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        st.session_state.retrieval_initialization_in_progress = False
        if initialization_status is not None:
            initialization_status.update(
                label="BGE-M3 retrieval initialization failed.",
                state="error",
                expanded=True,
            )
        st.error(f"Unable to initialize the selected retrieval source: {exc}")
        st.stop()
    st.session_state.retrieval_initialization_complete_key = initialization_key
    if st.session_state.get("retrieval_initialization_in_progress", False):
        st.session_state.retrieval_initialization_in_progress = False
        st.rerun()
    if rag_system is None:
        show_missing_index_message(retrieval_source, bge_collection)
        st.stop()

    render_chat(rag_system, chat_model, debug_mode)


if __name__ == "__main__":
    main()
