"""Streamlit chat UI for DocChat: ingest a local repo, then ask grounded questions."""

from __future__ import annotations

import streamlit as st

from config import get_gemini_api_key
from ingest import ingest_repo
from query_engine import QueryResult, ask, collection_exists


def _init_session() -> None:
    """Create chat history once per browser session."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _render_sources(result: QueryResult) -> None:
    """Show retrieved file paths and snippets under an expander."""
    with st.expander("Sources", expanded=False):
        if not result.sources:
            st.caption("No chunks were retrieved for this question.")
            return
        for source in result.sources:
            line = f" (line {source.start_line})" if source.start_line else ""
            st.markdown(f"**`{source.file_path}`{line}**")
            st.code(source.text, language="text")


def _render_latency(result: QueryResult) -> None:
    """Small per-query timing line for iteration speed, not production SLOs."""
    st.caption(
        f"Latency — retrieval {result.retrieval_ms:.0f} ms · "
        f"generation {result.generation_ms:.0f} ms · "
        f"total {result.total_ms:.0f} ms"
        f"  ·  gen: {result.generation_model}"
    )


def _ingest_clicked(repo_path: str) -> None:
    """Run ingest with a spinner and surface a short success or error message."""
    if not repo_path.strip():
        st.error("Enter the path to a cloned GitHub repository folder.")
        return

    status = st.empty()
    try:
        with st.spinner("Indexing repository (chunk → embed → ChromaDB)..."):
            stats = ingest_repo(
                repo_path.strip(),
                on_progress=lambda msg: status.caption(msg),
            )
        status.empty()
        st.session_state.messages = []
        st.success(
            f"Indexed {stats.files_read} files into {stats.chunks_stored} chunks "
            f"using {stats.embedding_model}."
        )
    except Exception as exc:
        status.empty()
        st.error(str(exc))


def _ask_question(question: str) -> None:
    """Append the user question and model answer (with sources) to chat history."""
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        result = ask(question)
        st.session_state.messages.append(
            {"role": "assistant", "content": result.answer, "result": result}
        )
    except Exception as exc:
        st.session_state.messages.append(
            {"role": "assistant", "content": f"Error: {exc}", "result": None}
        )


def main() -> None:
    """Render the ingest controls and chat interface."""
    st.set_page_config(page_title="DocChat", page_icon="📄", layout="centered")
    _init_session()

    st.title("DocChat")
    st.write(
        "Ask natural-language questions about a **local clone** of a GitHub repo. "
        "Answers are grounded in retrieved file chunks with citations."
    )

    if not get_gemini_api_key():
        st.warning(
            "No `GEMINI_API_KEY` found. Copy `.env.example` to `.env` and add your key. "
            "Embeddings can fall back to sentence-transformers, but answers still need Gemini."
        )

    st.subheader("1. Index a repository")
    repo_path = st.text_input(
        "Local folder path",
        placeholder=r"C:\Users\you\repos\my-project",
        help="Path to a cloned repo on this machine. node_modules, .git, and venv are skipped.",
    )
    if st.button("Ingest repository", type="primary"):
        _ingest_clicked(repo_path)

    if collection_exists():
        st.caption("An index is ready. Ask a question below.")
    else:
        st.caption("No index yet — ingest a folder first.")

    st.subheader("2. Chat")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("result"):
                _render_sources(message["result"])
                _render_latency(message["result"])

    question = st.chat_input("Ask about the codebase…")
    if question:
        if not collection_exists():
            st.error("Ingest a repository before chatting.")
        else:
            _ask_question(question)
            st.rerun()


if __name__ == "__main__":
    main()
