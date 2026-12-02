import hashlib
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import streamlit as st
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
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

from src.auth import QdrantCloudCredentials
from src.config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    PDF_DIRECTORY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from src.retrieval.collections import validate_collection_vectors


def load_pdf_documents(pdf_path: Path) -> list[Document]:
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
            with_vectors=False,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            return points


def _sync_pdf_documents(
    vectorstore: QdrantVectorStore,
    pdf_files: list[Path],
    *,
    cleanup_stale_documents: bool,
) -> None:
    """Incrementally upsert PDF chunks and remove stale PDF records."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    active_sources = {pdf.name for pdf in pdf_files}

    for pdf_path in pdf_files:
        file_hash = _file_sha256(pdf_path)
        documents = load_pdf_documents(pdf_path)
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

        if cleanup_stale_documents:
            obsolete_ids = stored_ids - set(ids)
            if obsolete_ids:
                vectorstore.delete(ids=sorted(obsolete_ids))

    if not pdf_files or not cleanup_stale_documents:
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
def get_gemini_pdf_resources(
    api_key_token: str,
    qdrant_credentials: QdrantCloudCredentials,
    collection_name: str,
    file_signature: tuple[tuple[str, int, int], ...],
) -> tuple[GoogleGenerativeAIEmbeddings, QdrantVectorStore, list[str]]:
    """Sync PDF chunks with Gemini embeddings and cache the Qdrant resources."""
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
    collection_exists = client.collection_exists(collection_name)
    if not collection_exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
        )
    else:
        try:
            validate_collection_vectors(
                client,
                collection_name,
                EMBEDDING_DIMENSIONS,
            )
        except ValueError:
            client.close()
            raise

    client.create_payload_index(
        collection_name=collection_name,
        field_name="metadata.source",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    pdf_files = [PDF_DIRECTORY / entry[0] for entry in file_signature]
    _sync_pdf_documents(
        vectorstore,
        pdf_files,
        cleanup_stale_documents=collection_name == QDRANT_COLLECTION,
    )

    return embeddings, vectorstore, sorted(pdf.name for pdf in pdf_files)
