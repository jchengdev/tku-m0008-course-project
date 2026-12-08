from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Sample, SampleQuery

DEBUG_VECTOR_SAMPLE_SIZE = 10


class RetrievedChunk(TypedDict):
    source: str
    page: int | None
    title: str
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
    prompt_messages: list[dict[str, str]]
    response: str
    usage_metadata: dict[str, Any] | None
    response_metadata: dict[str, Any]


class VectorStoreSample(TypedDict):
    id: str
    source: str
    page: int | None
    title: str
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
    model: str,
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
                "source": str(document.metadata.get("source") or "Unknown"),
                "page": (
                    int(document.metadata["page"]) + 1
                    if document.metadata.get("page") is not None
                    else None
                ),
                "title": str(document.metadata.get("title") or ""),
                "score": score,
                "content": document.page_content,
            }
            for document, score in retrieved
        ],
        "model": model,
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
    vectorstore: QdrantVectorStore, limit: int = DEBUG_VECTOR_SAMPLE_SIZE
) -> list[VectorStoreSample]:
    """Read a random sample of stored chunks and vectors from Qdrant."""
    points = vectorstore.client.query_points(
        collection_name=vectorstore.collection_name,
        query=SampleQuery(sample=Sample.RANDOM),
        limit=limit,
        with_payload=True,
        with_vectors=True,
    ).points
    samples = []
    for point in points:
        payload = point.payload or {}
        metadata = payload.get("metadata") or {}
        vector = point.vector or []
        samples.append(
            {
                "id": str(point.id),
                "source": str(metadata.get("source") or "Unknown"),
                "page": (
                    int(metadata["page"]) + 1
                    if metadata.get("page") is not None
                    else None
                ),
                "title": str(metadata.get("title") or ""),
                "content": payload.get("page_content", ""),
                "embedding": [float(value) for value in vector],
            }
        )
    return samples
