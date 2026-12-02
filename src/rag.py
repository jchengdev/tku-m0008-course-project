from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore

from src.rag_debug import RAGDebugTrace, build_rag_debug_trace


@dataclass
class RAGSystem:
    """Shared answer-generation logic over a selected embedding/index provider."""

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
