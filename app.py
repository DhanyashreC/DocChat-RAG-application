"""Streamlit chat UI for DocChat."""

import shutil
import subprocess
import tempfile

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
def clone_github_repo(repo_url: str) -> str:
    """Clone a public GitHub repository into a temporary folder."""

    temp_dir = tempfile.mkdtemp(prefix="docchat_")

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                repo_url,
                temp_dir,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        return temp_dir

    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        error = exc.stderr.strip() or exc.stdout.strip()
        raise RuntimeError(f"Could not clone repository: {error}")


def _ingest_clicked(repo_input: str) -> None:
    """Ingest a local folder or public GitHub repository."""

    if not repo_input.strip():
        st.error("Enter a local folder path or GitHub repository URL.")
        return

    repo_input = repo_input.strip()
    status = st.empty()

    try:
        with st.spinner("Indexing repository..."):

            if repo_input.startswith(
                ("https://github.com/", "http://github.com/")
            ):
                status.caption("Cloning GitHub repository...")
                repo_path = clone_github_repo(repo_input)
            else:
                repo_path = repo_input

            status.caption("Indexing repository (chunk → embed → ChromaDB)...")

            stats = ingest_repo(
                repo_path,
                on_progress=lambda msg: status.caption(msg),
            )

        status.empty()
        st.session_state.messages = []

        st.success(
            f"Indexed {stats.files_read} files into "
            f"{stats.chunks_stored} chunks using {stats.embedding_model}."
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
    """Render the chat interface."""
    st.set_page_config(page_title="RepoChat", page_icon="📄", layout="centered")
    _init_session()

    st.title("RepoChat")

    st.write(
        "Ask natural-language questions about the indexed GitHub repository. "
        "Answers are grounded in retrieved file chunks with citations."
    )

    if not get_gemini_api_key():
        st.warning(
            "No `GEMINI_API_KEY` found. Add your key in Streamlit Secrets."
        )

    # Repository status
   # Repository indexing
    # Repository indexing
    st.subheader("1. Index a Repository")

    repo_input = st.text_input(
        "Local folder path or GitHub repository URL",
        placeholder=(
            r"C:\Users\you\repos\my-project "
            "or https://github.com/username/repository"
        ),
        help=(
            "Use a local folder when running on your computer, "
            "or a public GitHub repository URL when deployed."
        ),
    )

    if st.button("Ingest Repository", type="primary"):
        _ingest_clicked(repo_input)

    if collection_exists():
        st.success("Repository index is ready! Ask questions below.")
    else:
        st.info("Enter a repository path or GitHub URL to begin.")

    # Chat section
    st.subheader("2. Chat")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("result"):
                _render_sources(message["result"])
                _render_latency(message["result"])

    question = st.chat_input("Ask about the codebase...")

    if question:
        if not collection_exists():
            st.error("Please ingest a repository first.")
        else:
            _ask_question(question)
            st.rerun()


if __name__ == "__main__":
    main()
