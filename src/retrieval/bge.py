import json
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance

from src.auth import BGEEmbeddingConfig, QdrantCloudCredentials
from src.config import (
    BGE_COLLECTION,
    BGE_EMBEDDING_DIMENSIONS,
    BGE_EMBEDDING_MODEL,
    QDRANT_URL,
)


class LocalBGEM3Embeddings(Embeddings):
    """Adapt FlagEmbedding's BGE-M3 encoder to LangChain's embedding interface."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self.model.encode(
            texts,
            batch_size=max(1, min(len(texts), 8)),
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]
        return [[float(value) for value in vector] for vector in encoded]


class RemoteBGEM3Embeddings(Embeddings):
    """Call a remote BGE-M3 endpoint using the documented JSON contract."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str,
        *,
        timeout_seconds: float = 300,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 8):
            vectors.extend(self._encode(texts[start : start + 8]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        request = Request(
            self.endpoint_url,
            data=json.dumps({"texts": texts}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read()
        except HTTPError as exc:
            raise RuntimeError(
                f"BGE-M3 endpoint returned HTTP {exc.code}."
            ) from exc
        except (URLError, HTTPException, OSError) as exc:
            raise RuntimeError(f"BGE-M3 endpoint request failed: {exc}") from exc

        try:
            payload = json.loads(body.decode("utf-8"))
            vectors = payload["embeddings"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "BGE-M3 endpoint returned invalid JSON; expected an "
                "'embeddings' array."
            ) from exc
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError(
                "BGE-M3 endpoint returned an unexpected number of embeddings."
            )

        try:
            converted = [[float(value) for value in vector] for vector in vectors]
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "BGE-M3 endpoint returned a non-numeric embedding."
            ) from exc
        if any(len(vector) != BGE_EMBEDDING_DIMENSIONS for vector in converted):
            raise RuntimeError(
                f"BGE-M3 endpoint vectors must have "
                f"{BGE_EMBEDDING_DIMENSIONS} dimensions."
            )
        return converted


@st.cache_resource(show_spinner=False)
def get_bge_resources(
    qdrant_credentials: QdrantCloudCredentials,
    embedding_config: BGEEmbeddingConfig,
    collection_name: str,
) -> tuple[Embeddings, QdrantVectorStore]:
    """Connect to a compatible Qdrant collection and configure BGE embeddings."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    if not client.collection_exists(collection_name):
        client.close()
        raise ValueError(
            f"Qdrant collection {collection_name!r} does not exist. "
            "Start the BGE-M3 ingestor and refresh after it creates the collection."
        )

    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    vector_config = vectors.get("") if isinstance(vectors, dict) else vectors
    if (
        vector_config is None
        or vector_config.size != BGE_EMBEDDING_DIMENSIONS
        or vector_config.distance != Distance.COSINE
    ):
        client.close()
        raise ValueError(
            f"Qdrant collection {collection_name!r} must use one unnamed "
            f"{BGE_EMBEDDING_DIMENSIONS}-dimensional cosine vector."
        )

    if embedding_config.backend == "local":
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ModuleNotFoundError as exc:
            client.close()
            if exc.name != "FlagEmbedding":
                raise
            raise RuntimeError(
                "Local BGE-M3 support is not installed. Run "
                "`uv sync --extra local-bge` and restart the app, or set "
                "`BGE_EMBEDDING_BACKEND=remote` with an HTTPS endpoint."
            ) from exc

        try:
            model = BGEM3FlagModel(BGE_EMBEDDING_MODEL, use_fp16=False)
        except Exception:
            client.close()
            raise
        embeddings: Embeddings = LocalBGEM3Embeddings(model)
    elif embedding_config.backend == "remote":
        embeddings = RemoteBGEM3Embeddings(
            embedding_config.endpoint_url,
            embedding_config.api_key,
        )
    else:
        client.close()
        raise ValueError(
            f"Unsupported BGE-M3 embedding backend: {embedding_config.backend!r}."
        )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    return embeddings, vectorstore


def list_bge_collections(qdrant_credentials: QdrantCloudCredentials) -> list[str]:
    """List collections compatible with the BGE-M3 dense vector shape."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    try:
        compatible_collections = []
        for collection in client.get_collections().collections:
            info = client.get_collection(collection.name)
            vectors = info.config.params.vectors
            vector_config = vectors.get("") if isinstance(vectors, dict) else vectors
            if (
                vector_config is not None
                and vector_config.size == BGE_EMBEDDING_DIMENSIONS
                and vector_config.distance == Distance.COSINE
            ):
                compatible_collections.append(collection.name)
        return sorted(
            compatible_collections,
            key=lambda name: (name != BGE_COLLECTION, name.casefold()),
        )
    finally:
        client.close()


def get_bge_collection_count(
    qdrant_credentials: QdrantCloudCredentials,
    collection_name: str,
) -> int:
    """Return the indexed chunk count for one selected collection."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    try:
        if not client.collection_exists(collection_name):
            return 0
        return client.count(collection_name=collection_name, exact=True).count
    finally:
        client.close()
