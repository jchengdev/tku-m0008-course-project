import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

import streamlit as st
from langchain_core.documents import Document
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

from src.auth import QdrantCloudCredentials
from src.config import (
    CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    PDF_DIRECTORY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from src.rag_debug import RAGDebugTrace, build_rag_debug_trace


@dataclass
class RAGSystem:
    """Resources and operations for answering questions from the indexed documents."""

    embeddings: GoogleGenerativeAIEmbeddings
    vectorstore: QdrantVectorStore
    llm: ChatGoogleGenerativeAI
    prompt: ChatPromptTemplate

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
            progress_callback(f"Embedding the question with {EMBEDDING_MODEL}...")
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
        documents = [document for document, _score in retrieved]
        context = _format_docs(documents)

        if progress_callback:
            sources = ", ".join(
                f"{Path(document.metadata.get('source', 'Unknown')).name}"
                f" p.{document.metadata.get('page', 0) + 1}"
                for document in documents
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
    """Format retrieved chunks with filename and 1-based page numbers."""
    formatted = []
    for doc in docs:
        source_name = Path(doc.metadata.get("source", "Unknown")).name
        page_num = doc.metadata.get("page", 0) + 1
        formatted.append(
            f"[Source: {source_name}, Page {page_num}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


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


@st.cache_resource(show_spinner="Connecting to Qdrant Cloud and syncing PDFs...")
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


@st.cache_resource
def get_rag_system(
    api_key_token: str,
    qdrant_credentials: QdrantCloudCredentials,
    file_signature: tuple[tuple[str, int, int], ...],
    chat_model: str = DEFAULT_CHAT_MODEL,
) -> tuple[RAGSystem | None, list[str]]:
    """Build a model-specific RAG system over cached indexed documents."""
    if chat_model not in CHAT_MODELS:
        raise ValueError(f"Unsupported Gemini chat model: {chat_model}")

    embeddings, vectorstore, indexed_files = _get_indexed_resources(
        api_key_token,
        qdrant_credentials,
        file_signature,
    )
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
Always cite the source filename and page number for your statements.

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
        ),
        indexed_files,
    )
