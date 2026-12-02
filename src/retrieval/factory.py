from collections.abc import Callable

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.auth import BGEEmbeddingConfig, QdrantCloudCredentials
from src.config import (
    BGE_EMBEDDING_MODEL,
    CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
)
from src.rag import RAGSystem
from src.retrieval.bge import get_bge_resources
from src.retrieval.gemini_pdf import get_gemini_pdf_resources


@st.cache_resource
def _get_chat_model(
    api_key_token: str,
    chat_model: str,
) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=chat_model,
        google_api_key=api_key_token,
    )


def get_rag_system(
    api_key_token: str,
    qdrant_credentials: QdrantCloudCredentials,
    file_signature: tuple[tuple[str, int, int], ...],
    chat_model: str = DEFAULT_CHAT_MODEL,
    retrieval_source: str = "pdf",
    bge_embedding_config: BGEEmbeddingConfig | None = None,
    collection_name: str = QDRANT_COLLECTION,
    _progress_callback: Callable[[str], None] | None = None,
) -> tuple[RAGSystem | None, list[str]]:
    """Initialize the chosen embedding/index provider and shared chat model."""
    if chat_model not in CHAT_MODELS:
        raise ValueError(f"Unsupported Gemini chat model: {chat_model}")

    if retrieval_source == "pdf":
        embeddings, vectorstore, indexed_files = get_gemini_pdf_resources(
            api_key_token,
            qdrant_credentials,
            collection_name,
            file_signature,
        )
        embedding_model_name = EMBEDDING_MODEL
    elif retrieval_source == "bge":
        if bge_embedding_config is None:
            raise ValueError(
                "BGE embedding settings are required for crawled-record retrieval."
            )
        if _progress_callback:
            _progress_callback(
                f"Preparing BGE-M3 embeddings and connecting to Qdrant "
                f"collection `{collection_name}`..."
            )
        embeddings, vectorstore = get_bge_resources(
            qdrant_credentials,
            bge_embedding_config,
            collection_name,
        )
        indexed_files = [collection_name]
        embedding_model_name = BGE_EMBEDDING_MODEL
    else:
        raise ValueError(f"Unsupported retrieval source: {retrieval_source}")

    if not indexed_files:
        return None, []

    llm = _get_chat_model(api_key_token, chat_model)
    prompt = ChatPromptTemplate.from_template(
        """You are a reliable administrative and healthcare assistant for international students in Taiwan.
Answer the user's question using ONLY the provided official document context below.
If the answer cannot be found in the context, state clearly that the provided documents do not contain that information—do not guess or hallucinate.
Always cite the source title and URL for web content, or the filename and page number for PDF content.

Context:
{context}

Question: {question}

Answer:"""
    )
    return (
        RAGSystem(
            embeddings=embeddings,
            vectorstore=vectorstore,
            llm=llm,
            prompt=prompt,
            embedding_model_name=embedding_model_name,
        ),
        indexed_files,
    )
