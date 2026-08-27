"""Thin Gemini API helpers: embeddings via embed_content, answers via Chat.send_message."""

from __future__ import annotations

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings

from config import GENERATION_MODELS, get_generation_model_override

# Gemini embedding requests accept a limited number of strings per call.
_EMBED_BATCH_SIZE = 50
_cached_generation_model: str | None = None


def make_client(api_key: str) -> genai.Client:
    """Create a Gemini client from the API key."""
    return genai.Client(api_key=api_key)


def _embedding_values(response: object) -> list[list[float]]:
    """Pull float vectors out of an embed_content response."""
    embeddings = getattr(response, "embeddings", None) or []
    vectors: list[list[float]] = []
    for item in embeddings:
        values = getattr(item, "values", None)
        if not values:
            raise RuntimeError("Gemini returned an embedding with no values.")
        vectors.append(list(values))
    return vectors


def embed_texts(
    client: genai.Client,
    model: str,
    texts: list[str],
    task_type: str,
) -> list[list[float]]:
    """Embed a list of strings, in batches, using models.embed_content (not generate_content)."""
    if not texts:
        return []

    vectors: list[list[float]] = []
    config = types.EmbedContentConfig(task_type=task_type)
    for start in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[start : start + _EMBED_BATCH_SIZE]
        try:
            response = client.models.embed_content(
                model=model,
                contents=batch,
                config=config,
            )
        except Exception as exc:
            raise RuntimeError(f"Gemini embed_content failed ({model}): {exc}") from exc
        batch_vectors = _embedding_values(response)
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, got {len(batch_vectors)} from Gemini."
            )
        vectors.extend(batch_vectors)
    return vectors


class GeminiEmbeddings(Embeddings):
    """LangChain Embeddings wrapper around Gemini embed_content."""

    def __init__(self, client: genai.Client, model: str) -> None:
        self.client = client
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks for storage (retrieval-document task)."""
        return embed_texts(self.client, self.model, texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question (retrieval-query task)."""
        vectors = embed_texts(self.client, self.model, [text], "RETRIEVAL_QUERY")
        return vectors[0]


def _short_model_name(name: str) -> str:
    """Strip a 'models/' prefix if the API returns a full resource name."""
    return name.split("/")[-1] if name else name


def _list_generate_content_models(client: genai.Client) -> list[str]:
    """Ask Gemini which models this API key can use for generateContent."""
    names: list[str] = []
    try:
        for model in client.models.list():
            full_name = getattr(model, "name", "") or ""
            short = _short_model_name(full_name)
            if not short:
                continue
            lower = short.lower()
            if "embed" in lower or "image" in lower or "tts" in lower or "audio" in lower:
                continue
            actions = getattr(model, "supported_actions", None)
            if actions:
                action_text = " ".join(str(a) for a in actions)
                if "generateContent" not in action_text and "generate_content" not in action_text:
                    continue
            names.append(short)
    except Exception:
        return []
    return names


def candidate_generation_models(client: genai.Client) -> list[str]:
    """Ordered unique model names to try for chat (override → preferred → API list)."""
    override = get_generation_model_override()
    candidates: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        short = _short_model_name(name)
        if short and short not in seen:
            seen.add(short)
            candidates.append(short)

    if override:
        add(override)
    for name in GENERATION_MODELS:
        add(name)
    for name in _list_generate_content_models(client):
        add(name)
    return candidates


def get_cached_generation_model() -> str | None:
    """Return the chat model that already succeeded in this process, if any."""
    return _cached_generation_model


def remember_generation_model(model: str) -> None:
    """Skip 404 retries on later questions once a model works."""
    global _cached_generation_model
    _cached_generation_model = model


def send_chat_message(client: genai.Client, model: str, prompt: str) -> str:
    """Generate an answer with Chat.send_message (avoids the AFC generate_content warning)."""
    try:
        chat = client.chats.create(model=model)
        response = chat.send_message(prompt)
    except Exception as exc:
        raise RuntimeError(f"Gemini chat failed ({model}): {exc}") from exc

    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError(f"Gemini returned an empty reply ({model}).")
    return str(text).strip()