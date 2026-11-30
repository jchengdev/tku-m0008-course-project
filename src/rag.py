from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import (
    CHAT_MODELS,
    CHROMA_DIRECTORY,
    DEFAULT_CHAT_MODEL,
    EMBEDDING_MODEL,
    PDF_DIRECTORY,
)
from src.rag_debug import RAGDebugTrace, build_rag_debug_trace


@dataclass
class RAGSystem:
    """Resources and operations for answering questions from the indexed documents."""

    embeddings: GoogleGenerativeAIEmbeddings
    vectorstore: Chroma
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
            progress_callback("Searching Chroma for the 4 most relevant chunks...")
        retrieval_started = perf_counter()
        retrieved = self.vectorstore.similarity_search_by_vector_with_relevance_scores(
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
            metadata={"source": str(pdf_path.resolve()), "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]


@st.cache_resource(show_spinner="Indexing official PDF documents...")
def _get_indexed_resources(
    api_key_token: str,
) -> tuple[
    GoogleGenerativeAIEmbeddings | None,
    Chroma | None,
    list[str],
]:
    """Load PDFs and cache their embeddings and Chroma vector store."""
    PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(PDF_DIRECTORY.glob("*.pdf"))

    if not pdf_files:
        return None, None, []

    documents = []
    for pdf_path in pdf_files:
        documents.extend(_load_pdf_documents(pdf_path))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    splits = text_splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key_token,
    )

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIRECTORY),
    )

    return embeddings, vectorstore, [p.name for p in pdf_files]


@st.cache_resource
def get_rag_system(
    api_key_token: str,
    chat_model: str = DEFAULT_CHAT_MODEL,
) -> tuple[RAGSystem | None, list[str]]:
    """Build a model-specific RAG system over cached indexed documents."""
    if chat_model not in CHAT_MODELS:
        raise ValueError(f"Unsupported Gemini chat model: {chat_model}")

    embeddings, vectorstore, indexed_files = _get_indexed_resources(api_key_token)
    if embeddings is None or vectorstore is None:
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
