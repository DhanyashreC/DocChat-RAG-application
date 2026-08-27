"""Embedding factory: Gemini first, then a local sentence-transformers model."""

from __future__ import annotations

import json
from typing import Any

from config import (
    EMBEDDING_INFO_FILE,
    GEMINI_EMBEDDING_MODELS,
    LOCAL_EMBEDDING_MODEL,
    get_gemini_api_key,
)
from gemini_client import GeminiEmbeddings, make_client


def _probe_embedder(embedder: Any) -> None:
    """Fail fast if the embedder cannot produce a vector."""
    vectors = embedder.embed_documents(["docchat embedding probe"])
    if not vectors or not vectors[0]:
        raise RuntimeError("Embedding probe returned an empty vector.")


def _try_gemini_embeddings() -> tuple[Any, str] | None:
    """Attempt to construct a working Gemini embedder. Return None on failure."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None

    last_error: Exception | None = None
    client = make_client(api_key)
    for model_name in GEMINI_EMBEDDING_MODELS:
        try:
            embedder = GeminiEmbeddings(client=client, model=model_name)
            _probe_embedder(embedder)
            return embedder, model_name
        except Exception as exc:  # noqa: BLE001 — try the next model name
            last_error = exc
            continue

    print(f"Gemini embeddings unavailable ({last_error}). Falling back to local model.")
    return None


def _local_embeddings() -> tuple[Any, str]:
    """Load the sentence-transformers fallback embedder."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "Local embeddings are not installed. Set GEMINI_API_KEY, or run: "
                "pip install -r requirements-local.txt"
            ) from exc

    embedder = HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL)
    _probe_embedder(embedder)
    return embedder, LOCAL_EMBEDDING_MODEL


def get_embeddings() -> tuple[Any, str]:
    """Return (embedder, model_name), preferring Gemini when the API works."""
    gemini = _try_gemini_embeddings()
    if gemini is not None:
        return gemini
    try:
        return _local_embeddings()
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize embeddings. Install sentence-transformers "
            "or set a valid GEMINI_API_KEY."
        ) from exc


def save_embedding_info(model_name: str) -> None:
    """Persist which embedding model wrote the current Chroma collection."""
    EMBEDDING_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDING_INFO_FILE.write_text(
        json.dumps({"model_name": model_name}, indent=2),
        encoding="utf-8",
    )


def load_embedding_info() -> str | None:
    """Return the embedding model name used at ingest time, if recorded."""
    if not EMBEDDING_INFO_FILE.exists():
        return None
    try:
        data = json.loads(EMBEDDING_INFO_FILE.read_text(encoding="utf-8"))
        return data.get("model_name")
    except (OSError, json.JSONDecodeError):
        return None
