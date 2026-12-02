import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    VectorParams,
)

from src.auth import BGEEmbeddingConfig, QdrantCloudCredentials
from src.config import (
    BGE_COLLECTION,
    BGE_EMBEDDING_DIMENSIONS,
    BGE_EMBEDDING_MODEL,
    CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    PDF_DIRECTORY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from src.rag_debug import RAGDebugTrace, build_rag_debug_trace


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


@dataclass
class RAGSystem:
    """Resources and operations for answering questions from the indexed documents."""

    embeddings: Embeddings
    vectorstore: QdrantVectorStore
    llm: ChatGoogleGenerativeAI
    prompt: ChatPromptTemplate
    embedding_model_name: str

    def answer_question(
        self,
        question: str,
        *,
        debug: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        token_callback: Callable[[str], None] | None = None,
        request_callback: Callable[[list[dict[str, str]]], None] | None = None,
    ) -> tuple[str, RAGDebugTrace | None]:
        """Retrieve relevant context and answer, optionally returning a debug trace."""
        if progress_callback:
            progress_callback(
                f"Embedding the question with {self.embedding_model_name}..."
            )
        embedding_started = perf_counter()
        query_embedding = self.embeddings.embed_query(question)
        embedding_seconds = perf_counter() - embedding_started

        if progress_callback:
            progress_callback("Searching Qdrant for the 4 most relevant chunks...")
        retrieval_started = perf_counter()
        retrieved = self.vectorstore.similarity_search_with_score_by_vector(
            embedding=query_embedding,
            k=4,
        )
        retrieval_seconds = perf_counter() - retrieval_started
        documents = [document for document, _ in retrieved]
        context = _format_docs(documents)

        if progress_callback:
            sources = ", ".join(
                _document_reference(document) for document in documents
            )
            progress_callback(
                f"Retrieved {len(documents)} chunk(s)"
                + (f": {sources}" if sources else ".")
            )

        if progress_callback:
            progress_callback("Preparing the grounded prompt for Gemini...")
        prompt_value = self.prompt.invoke(
            {"context": context, "question": question}
        )
        prompt_messages: list[dict[str, str]] = []
        if debug:
            prompt_messages = [
                {"role": message.type, "content": message.content}
                for message in prompt_value.to_messages()
            ]
            if request_callback:
                request_callback(prompt_messages)

        if progress_callback:
            progress_callback(
                f"Sending the request to {self.llm.model}; waiting for the first token..."
            )
        model_started = perf_counter()
        first_token_seconds = None
        response_parts = []
        model_response = None
        output_parser = StrOutputParser()
        for chunk in self.llm.stream(prompt_value):
            if debug:
                if model_response is None:
                    model_response = chunk
                else:
                    model_response += chunk
            text = output_parser.invoke(chunk)
            if text:
                if first_token_seconds is None:
                    first_token_seconds = perf_counter() - model_started
                    if progress_callback:
                        progress_callback("Gemini is streaming its response...")
                response_parts.append(text)
                if token_callback:
                    token_callback(text)

        response = "".join(response_parts)
        model_seconds = perf_counter() - model_started

        if not response_parts:
            raise RuntimeError("Gemini returned no response chunks.")
        if not debug:
            return response, None
        if model_response is None:
            raise RuntimeError("Gemini returned no response chunks.")

        return response, build_rag_debug_trace(
            question=question,
            query_embedding=query_embedding,
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            model_seconds=model_seconds,
            time_to_first_token_seconds=first_token_seconds,
            retrieved=retrieved,
            prompt_messages=prompt_messages,
            response=response,
            model=self.llm.model,
            model_response=model_response,
        )


def _format_docs(docs) -> str:
    """Format PDF and crawled-web chunks with their available source details."""
    formatted = []
    for doc in docs:
        reference = _document_reference(doc)
        formatted.append(
            f"[Source: {reference}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


def _document_reference(document: Document) -> str:
    source = str(document.metadata.get("source") or "Unknown")
    page = document.metadata.get("page")
    if page is not None:
        return f"{Path(source).name} p.{int(page) + 1}"

    title = str(document.metadata.get("title") or "").strip()
    if title and title != source:
        return f"{title} — {source}"
    return source


def _load_pdf_documents(pdf_path: Path) -> list[Document]:
    """Extract PDF pages as LangChain documents with source and page metadata."""
    reader = PdfReader(pdf_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": pdf_path.name, "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]


def get_pdf_file_signature() -> tuple[tuple[str, int, int], ...]:
    """Return file metadata used to invalidate cached PDF index resources."""
    PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    return tuple(
        (pdf.name, pdf.stat().st_size, pdf.stat().st_mtime_ns)
        for pdf in sorted(PDF_DIRECTORY.glob("*.pdf"))
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _chunk_ids(source: str, file_hash: str, documents: list[Document]) -> list[str]:
    chunk_numbers: dict[int, int] = {}
    identifiers = []
    for document in documents:
        page = int(document.metadata["page"])
        chunk_number = chunk_numbers.get(page, 0)
        chunk_numbers[page] = chunk_number + 1
        stable_key = f"{source}\0{file_hash}\0{page}\0{chunk_number}"
        identifiers.append(str(uuid5(NAMESPACE_URL, stable_key)))
    return identifiers


def _scroll_source_points(
    vectorstore: QdrantVectorStore,
    *,
    source: str | None = None,
    with_vectors: bool = False,
) -> list:
    """Read point records from a source or collection using Qdrant pagination."""
    scroll_filter = (
        Filter(
            must=[
                FieldCondition(
                    key="metadata.source",
                    match=MatchValue(value=source),
                )
            ]
        )
        if source is not None
        else None
    )
    points = []
    offset = None
    while True:
        batch, offset = vectorstore.client.scroll(
            collection_name=vectorstore.collection_name,
            scroll_filter=scroll_filter,
            limit=256,
            with_payload=True,
            with_vectors=with_vectors,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            return points


def _sync_pdf_documents(
    vectorstore: QdrantVectorStore, pdf_files: list[Path]
) -> None:
    """Incrementally upsert PDF chunks and remove stale PDF records."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    active_sources = {pdf.name for pdf in pdf_files}

    for pdf_path in pdf_files:
        file_hash = _file_sha256(pdf_path)
        documents = _load_pdf_documents(pdf_path)
        for document in documents:
            document.metadata["file_hash"] = file_hash
        splits = text_splitter.split_documents(documents)
        ids = _chunk_ids(pdf_path.name, file_hash, splits)

        stored_ids = {
            str(point.id)
            for point in _scroll_source_points(vectorstore, source=pdf_path.name)
        }

        missing_indices = [
            index for index, chunk_id in enumerate(ids) if chunk_id not in stored_ids
        ]
        for start in range(0, len(missing_indices), 100):
            batch_indices = missing_indices[start : start + 100]
            vectorstore.add_documents(
                documents=[splits[index] for index in batch_indices],
                ids=[ids[index] for index in batch_indices],
            )

        obsolete_ids = stored_ids - set(ids)
        if obsolete_ids:
            vectorstore.delete(ids=sorted(obsolete_ids))

    if not pdf_files:
        return

    stored = _scroll_source_points(vectorstore)
    stale_ids = [
        str(point.id)
        for point in stored
        if (point.payload or {}).get("metadata", {}).get("source")
        not in active_sources
    ]
    if stale_ids:
        vectorstore.delete(ids=stale_ids)


@st.cache_resource(
    show_spinner=(
        "Initializing `models/gemini-embedding-001` embeddings and syncing "
        "PDF vectors to Qdrant..."
    )
)
def _get_indexed_resources(
    api_key_token: str,
    qdrant_credentials: QdrantCloudCredentials,
    file_signature: tuple[tuple[str, int, int], ...],
) -> tuple[GoogleGenerativeAIEmbeddings, QdrantVectorStore, list[str]]:
    """Sync PDF chunks to Qdrant Cloud and cache the connected resources."""
    PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key_token,
    )
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
        )
    client.create_payload_index(
        collection_name=QDRANT_COLLECTION,
        field_name="metadata.source",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
    )

    pdf_files = [PDF_DIRECTORY / entry[0] for entry in file_signature]
    _sync_pdf_documents(vectorstore, pdf_files)

    return embeddings, vectorstore, sorted(pdf.name for pdf in pdf_files)


@st.cache_resource(show_spinner=False)
def _get_bge_resources(
    qdrant_credentials: QdrantCloudCredentials,
    embedding_config: BGEEmbeddingConfig,
    collection_name: str,
) -> tuple[Embeddings, QdrantVectorStore]:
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


def get_rag_system(
    api_key_token: str,
    qdrant_credentials: QdrantCloudCredentials,
    file_signature: tuple[tuple[str, int, int], ...],
    chat_model: str = DEFAULT_CHAT_MODEL,
    retrieval_source: str = "pdf",
    bge_embedding_config: BGEEmbeddingConfig | None = None,
    bge_collection: str = BGE_COLLECTION,
    _progress_callback: Callable[[str], None] | None = None,
) -> tuple[RAGSystem | None, list[str]]:
    """Build a model-specific RAG system over cached indexed documents."""
    if chat_model not in CHAT_MODELS:
        raise ValueError(f"Unsupported Gemini chat model: {chat_model}")

    if retrieval_source == "pdf":
        embeddings, vectorstore, indexed_files = _get_indexed_resources(
            api_key_token,
            qdrant_credentials,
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
                f"collection `{bge_collection}`..."
            )
        embeddings, vectorstore = _get_bge_resources(
            qdrant_credentials,
            bge_embedding_config,
            bge_collection,
        )
        indexed_files = [bge_collection]
        embedding_model_name = BGE_EMBEDDING_MODEL
    else:
        raise ValueError(f"Unsupported retrieval source: {retrieval_source}")

    if not indexed_files:
        return None, []

    llm = ChatGoogleGenerativeAI(
        model=chat_model,
        google_api_key=api_key_token,
    )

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
