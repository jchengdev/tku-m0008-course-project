from pathlib import Path
from typing import Any, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import CHAT_MODEL


class RetrievedChunk(TypedDict):
    source: str
    page: int
    score: float
    content: str


class RAGDebugTrace(TypedDict):
    question: str
    query_embedding: list[float]
    embedding_seconds: float
    retrieval_seconds: float
    model_seconds: float
    time_to_first_token_seconds: float | None
    retrieved_documents: list[RetrievedChunk]
    model: str
    temperature: float
    prompt_messages: list[dict[str, str]]
    response: str
    usage_metadata: dict[str, Any] | None
    response_metadata: dict[str, Any]


class ChromaVectorSample(TypedDict):
    id: str
    source: str
    page: int
    content: str
    embedding: list[float]


def build_rag_debug_trace(
    *,
    question: str,
    query_embedding: list[float],
    embedding_seconds: float,
    retrieval_seconds: float,
    model_seconds: float,
    time_to_first_token_seconds: float | None,
    retrieved: list[tuple[Document, float]],
    prompt_messages: list[dict[str, str]],
    response: str,
    model_response: Any,
) -> RAGDebugTrace:
    """Build the diagnostic record for a completed RAG request."""
    response_metadata = model_response.response_metadata or {}
    return {
        "question": question,
        "query_embedding": query_embedding,
        "embedding_seconds": embedding_seconds,
        "retrieval_seconds": retrieval_seconds,
        "model_seconds": model_seconds,
        "time_to_first_token_seconds": time_to_first_token_seconds,
        "retrieved_documents": [
            {
                "source": Path(document.metadata.get("source", "Unknown")).name,
                "page": document.metadata.get("page", 0) + 1,
                "score": score,
                "content": document.page_content,
            }
            for document, score in retrieved
        ],
        "model": CHAT_MODEL,
        "temperature": 0.1,
        "prompt_messages": prompt_messages,
        "response": response,
        "usage_metadata": model_response.usage_metadata,
        "response_metadata": {
            key: response_metadata[key]
            for key in ("model_name", "finish_reason")
            if key in response_metadata
        },
    }


def get_index_debug_samples(
    vectorstore: Chroma, limit: int = 2
) -> list[ChromaVectorSample]:
    """Read a small sample of stored chunks and their vectors from Chroma."""
    stored = vectorstore.get(
        limit=limit,
        include=["embeddings", "documents", "metadatas"],
    )
    embeddings = stored.get("embeddings")
    samples = []
    for index, chunk_id in enumerate(stored["ids"]):
        vector = embeddings[index] if embeddings is not None else []
        metadata = (stored.get("metadatas") or [])[index] or {}
        samples.append(
            {
                "id": chunk_id,
                "source": Path(metadata.get("source", "Unknown")).name,
                "page": metadata.get("page", 0) + 1,
                "content": (stored.get("documents") or [])[index],
                "embedding": [float(value) for value in vector],
            }
        )
    return samples
