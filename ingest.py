"""Walk a local repo, chunk source files, and store embeddings in ChromaDB."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_DIR,
    COLLECTION_NAME,
    SKIP_DIR_NAMES,
    SUPPORTED_SUFFIXES,
)
from embeddings import get_embeddings, save_embedding_info

ProgressFn = Callable[[str], None]


@dataclass
class IngestStats:
    """Summary of a completed ingest run."""

    files_read: int
    chunks_stored: int
    embedding_model: str


def _should_skip_dir(name: str) -> bool:
    """Return True for directories that should never be indexed."""
    return name in SKIP_DIR_NAMES


def iter_source_files(root: Path) -> Iterator[Path]:
    """Yield supported source files under root, skipping ignored folders."""
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(_should_skip_dir(part) for part in path.parts):
            continue
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def splitter_for_suffix(suffix: str) -> RecursiveCharacterTextSplitter:
    """Return a language-aware splitter for the given file suffix."""
    language_map = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".ts": getattr(Language, "TS", Language.JS),
        ".md": Language.MARKDOWN,
    }
    language = language_map.get(suffix.lower())
    if language is None:
        return RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    return RecursiveCharacterTextSplitter.from_language(
        language=language,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def find_start_line(source: str, chunk: str) -> int | None:
    """Best-effort 1-based line number where a chunk begins in the file."""
    idx = source.find(chunk)
    if idx < 0:
        idx = source.find(chunk.strip())
    if idx < 0:
        return None
    return source[:idx].count("\n") + 1


def read_text_file(path: Path) -> str:
    """Read a file as UTF-8, replacing undecodable bytes."""
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_file(path: Path, repo_root: Path) -> list[Document]:
    """Split one file into LangChain Documents with path and line metadata."""
    text = read_text_file(path)
    if not text.strip():
        return []

    splitter = splitter_for_suffix(path.suffix)
    pieces = splitter.split_text(text)
    rel_path = str(path.relative_to(repo_root)).replace("\\", "/")

    documents: list[Document] = []
    for piece in pieces:
        if not piece.strip():
            continue
        start_line = find_start_line(text, piece)
        metadata: dict[str, str | int] = {"file_path": rel_path}
        if start_line is not None:
            metadata["start_line"] = start_line
        documents.append(Document(page_content=piece, metadata=metadata))
    return documents


def reset_chroma_dir() -> None:
    """Remove a previous collection so re-ingest does not duplicate chunks."""
    import shutil

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def ingest_repo(repo_path: str, on_progress: ProgressFn | None = None) -> IngestStats:
    """Index a cloned repo folder into a persistent ChromaDB collection."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    def report(message: str) -> None:
        if on_progress:
            on_progress(message)

    report("Preparing vector store...")
    reset_chroma_dir()
    embedder, model_name = get_embeddings()
    report(f"Embedding model ready: {model_name}")

    files = list(iter_source_files(root))
    if not files:
        raise ValueError(
            f"No .py, .js, .ts, or .md files found under {root}. "
            "Check the path and that the repo is cloned locally."
        )

    documents: list[Document] = []
    for index, path in enumerate(files, start=1):
        report(f"Chunking {index}/{len(files)}: {path.name}")
        documents.extend(chunk_file(path, root))

    if not documents:
        raise ValueError("Files were found, but none produced non-empty chunks.")

    report(f"Embedding {len(documents)} chunks with {model_name}...")
    try:
        store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedder,
            persist_directory=str(CHROMA_DIR),
        )
        batch_size = 32
        for start in range(0, len(documents), batch_size):
            end = min(start + batch_size, len(documents))
            report(f"Embedding chunks {start + 1}–{end} of {len(documents)}...")
            store.add_documents(documents[start:end])
    except Exception as exc:
        raise RuntimeError(f"Failed to write ChromaDB collection: {exc}") from exc

    save_embedding_info(model_name)
    report("Ingest complete.")
    return IngestStats(
        files_read=len(files),
        chunks_stored=len(documents),
        embedding_model=model_name,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python ingest.py <path-to-cloned-repo>")
        raise SystemExit(1)
    stats = ingest_repo(sys.argv[1], on_progress=print)
    print(
        f"Indexed {stats.files_read} files into {stats.chunks_stored} chunks "
        f"({stats.embedding_model})."
    )
