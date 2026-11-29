from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHAT_MODEL, CHROMA_DIRECTORY, DATA_DIRECTORY, EMBEDDING_MODEL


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
def get_rag_chain(api_key_token: str):
    """Build and cache the RAG chain from PDFs inside DATA_DIRECTORY."""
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
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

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

    rag_chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, [p.name for p in pdf_files]
