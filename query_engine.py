"""Retrieve relevant chunks from ChromaDB and generate a grounded Gemini answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, COLLECTION_NAME, TOP_K, get_gemini_api_key
from embeddings import get_embeddings, load_embedding_info
from gemini_client import (
    candidate_generation_models,
    get_cached_generation_model,
    make_client,
    remember_generation_model,
    send_chat_message,
)

SYSTEM_INSTRUCTIONS = """You are DocChat, a codebase Q&A assistant.
Answer the user's question using ONLY the numbered context snippets below.
Rules:
- If the snippets do not contain enough information, say so clearly. Do not guess.
- Cite the file path(s) you used (copy them exactly from the labels).
- Prefer concise, technical answers. Quote small code fragments when helpful.
"""


@dataclass
class SourceChunk:
    """One retrieved snippet shown in the UI Sources expander."""

    file_path: str
    start_line: int | None
    text: str
    score: float | None = None


@dataclass
class QueryResult:
    """Answer plus retrieval metadata and latency breakdown (milliseconds)."""

    answer: str
    sources: list[SourceChunk] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    embedding_model: str = ""
    generation_model: str = ""


def collection_exists() -> bool:
    """Return True if a persisted Chroma directory looks populated."""
    sqlite = CHROMA_DIR / "chroma.sqlite3"
    return sqlite.exists()


def load_vectorstore() -> tuple[Chroma, str]:
    """Open the persistent collection using the same embedding model as ingest."""
    if not collection_exists():
        raise FileNotFoundError(
            "No index found. Ingest a repository folder before asking questions."
        )

    embedder, model_name = get_embeddings()
    stored_model = load_embedding_info()
    if stored_model and stored_model != model_name:
        raise RuntimeError(
            f"Embedding model mismatch: index was built with '{stored_model}', "
            f"but the app is currently using '{model_name}'. "
            "Re-ingest the repo so queries use the same embedder."
        )

    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=str(CHROMA_DIR),
    )
    return store, model_name


def retrieve(query: str, top_k: int = TOP_K) -> tuple[list[Document], float, str]:
    """Embed the query and return the top_k similar chunks plus retrieval latency."""
    store, model_name = load_vectorstore()
    started = time.perf_counter()
    try:
        documents = store.similarity_search_with_relevance_scores(query, k=top_k)
    except Exception:
        # Some Chroma/LangChain versions do not support relevance scores.
        started = time.perf_counter()
        try:
            plain = store.similarity_search(query, k=top_k)
        except Exception as exc:
            raise RuntimeError(f"ChromaDB similarity search failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000
        return plain, elapsed_ms, model_name

    elapsed_ms = (time.perf_counter() - started) * 1000
    docs = [doc for doc, _score in documents]
    return docs, elapsed_ms, model_name


def _label(doc: Document, index: int) -> str:
    """Human-readable header for a retrieved chunk in the LLM prompt."""
    path = doc.metadata.get("file_path", "unknown")
    start = doc.metadata.get("start_line")
    line_bit = f", starting around line {start}" if start else ""
    return f"[{index}] {path}{line_bit}"


def build_prompt(question: str, documents: list[Document]) -> str:
    """Assemble a grounded prompt: instructions, labeled chunks, then the question."""
    if not documents:
        context = "(no snippets retrieved)"
    else:
        blocks = []
        for i, doc in enumerate(documents, start=1):
            blocks.append(f"{_label(doc, i)}\n{doc.page_content}")
        context = "\n\n".join(blocks)

    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context snippets:\n{context}\n\n"
        f"User question: {question}"
    )


def generate_answer(prompt: str) -> tuple[str, float, str]:
    """Call Gemini Chat.send_message and return (text, generation_ms, model_name)."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to a .env file in the project folder."
        )

    client = make_client(api_key)
    started = time.perf_counter()
    models = candidate_generation_models(client)
    cached = get_cached_generation_model()
    if cached:
        models = [cached, *[name for name in models if name != cached]]

    last_error: Exception | None = None
    for model_name in models:
        try:
            text = send_chat_message(client, model_name, prompt)
            remember_generation_model(model_name)
            elapsed_ms = (time.perf_counter() - started) * 1000
            return text, elapsed_ms, model_name
        except Exception as exc:
            last_error = exc
            continue

    elapsed_ms = (time.perf_counter() - started) * 1000
    raise RuntimeError(f"Gemini generation failed after {elapsed_ms:.0f} ms: {last_error}")


def documents_to_sources(documents: list[Document]) -> list[SourceChunk]:
    """Convert LangChain documents into UI-friendly source records."""
    sources: list[SourceChunk] = []
    for doc in documents:
        start = doc.metadata.get("start_line")
        sources.append(
            SourceChunk(
                file_path=str(doc.metadata.get("file_path", "unknown")),
                start_line=int(start) if start is not None else None,
                text=doc.page_content,
            )
        )
    return sources


def ask(question: str, top_k: int = TOP_K) -> QueryResult:
    """Run retrieval + generation and return a grounded answer with timings."""
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    total_started = time.perf_counter()
    documents, retrieval_ms, embedding_model = retrieve(question, top_k=top_k)
    prompt = build_prompt(question, documents)
    answer, generation_ms, generation_model = generate_answer(prompt)
    total_ms = (time.perf_counter() - total_started) * 1000

    return QueryResult(
        answer=answer,
        sources=documents_to_sources(documents),
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
        embedding_model=embedding_model,
        generation_model=generation_model,
    )
