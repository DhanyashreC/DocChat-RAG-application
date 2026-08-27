"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Always load the .env sitting next to this file, even if Streamlit's cwd differs.
load_dotenv(Path(__file__).resolve().parent / ".env")

# Persistent ChromaDB directory (local files only — no hosted DB).
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "docchat"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5

SUPPORTED_SUFFIXES = {".py", ".js", ".ts", ".md"}
SKIP_DIR_NAMES = {
    "node_modules",
    ".git",
    "venv",
    ".venv",
    "__pycache__",
    "chroma_db",
    ".chroma",
}

# Preferred generation IDs. 1.5-flash is retired on current Gemini APIs.
GENERATION_MODELS = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-latest",
    "gemini-2.5-pro",
)

# Embedding: try Gemini models first, then sentence-transformers.
GEMINI_EMBEDDING_MODELS = (
    "models/gemini-embedding-001",
    "gemini-embedding-001",
    "models/text-embedding-004",
)
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

EMBEDDING_INFO_FILE = CHROMA_DIR / "embedding_info.json"


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from the environment, or None if unset."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None


def get_generation_model_override() -> str | None:
    """Optional explicit model from .env, e.g. GEMINI_GENERATION_MODEL=gemini-2.5-flash."""
    name = os.getenv("GEMINI_GENERATION_MODEL", "").strip()
    return name or None
