from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHAT_MODEL, CHROMA_DIRECTORY, DATA_DIRECTORY, EMBEDDING_MODEL


@dataclass
class RAGSystem:
    """Resources and operations for answering questions from the indexed documents."""

    embeddings: GoogleGenerativeAIEmbeddings
    vectorstore: Chroma
    llm: ChatGoogleGenerativeAI
    prompt: ChatPromptTemplate

    def answer_question(
        self, question: str, *, debug: bool = False
    ) -> tuple[str, dict[str, Any] | None]:
        """Retrieve relevant context and answer, optionally returning a debug trace."""
        embedding_started = perf_counter()
        query_embedding = self.embeddings.embed_query(question)
        embedding_seconds = perf_counter() - embedding_started

        retrieval_started = perf_counter()
        retrieved = self.vectorstore.similarity_search_by_vector_with_relevance_scores(
            embedding=query_embedding,
            k=4,
        )
        retrieval_seconds = perf_counter() - retrieval_started
        documents = [document for document, _score in retrieved]
        context = _format_docs(documents)

        prompt_value = self.prompt.invoke(
            {"context": context, "question": question}
        )
        model_started = perf_counter()
        model_response = self.llm.invoke(prompt_value)
        response = StrOutputParser().invoke(model_response)
        model_seconds = perf_counter() - model_started

        if not debug:
            return response, None

        prompt_messages = [
            {"role": message.type, "content": message.content}
            for message in prompt_value.to_messages()
        ]
        response_metadata = model_response.response_metadata or {}
        return response, {
            "question": question,
            "query_embedding": query_embedding,
            "embedding_seconds": embedding_seconds,
            "retrieval_seconds": retrieval_seconds,
            "model_seconds": model_seconds,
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

    def get_index_debug_samples(self, limit: int = 2) -> list[dict[str, Any]]:
        """Return a small sample of vectors and source chunks stored in Chroma."""
        stored = self.vectorstore.get(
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


@st.cache_resource(show_spinner="Indexing official PDF documents...")
def get_rag_system(api_key_token: str) -> tuple[RAGSystem | None, list[str]]:
    """Build and cache the RAG system from PDFs inside DATA_DIRECTORY."""
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(DATA_DIRECTORY.glob("*.pdf"))

    if not pdf_files:
        return None, []

    documents = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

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

    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0.1,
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
        [p.name for p in pdf_files],
    )
