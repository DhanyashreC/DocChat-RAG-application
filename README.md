# DocChat

Local RAG app for asking natural-language questions about a cloned GitHub repository. Files are chunked with LangChain, stored in ChromaDB, and answered by Gemini with source citations.

## Prerequisites

- Python 3.10+
- A [Gemini API key](https://aistudio.google.com/apikey)
- A GitHub repo cloned to a folder on this machine

## Setup

```bash
cd DocChat
python -m venv .venv
```

Activate the virtualenv:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
copy .env.example .env
```

On macOS/Linux use `cp .env.example .env`. Edit `.env` and set `GEMINI_API_KEY`.

The default `requirements.txt` uses **Gemini for embeddings**, so it does not install PyTorch. That is the slow part. Only if Gemini embeddings fail, install the optional local model (large download):

```bash
pip install -r requirements-local.txt
```

## Run

```bash
streamlit run app.py
```

1. Paste the **local path** of the cloned repo.
2. Click **Ingest repository** (skips `node_modules`, `.git`, `venv`, `__pycache__`; indexes `.py`, `.js`, `.ts`, `.md`).
3. Ask questions in the chat. Each answer includes a **Sources** expander and retrieval/generation latency.

You can also ingest from the CLI:

```bash
python ingest.py "C:\path\to\cloned-repo"
```

## How it works

| Module | Role |
| --- | --- |
| `ingest.py` | Walk files → language-aware split (`chunk_size=1000`, overlap `150`) → embed → Chroma |
| `query_engine.py` | Top-5 similarity search → grounded prompt → Gemini (picks a live Flash/Pro model; 1.5-flash is retired) |
| `embeddings.py` | Gemini embedding models first; if they fail, `all-MiniLM-L6-v2` |
| `app.py` | Streamlit UI |

Answers are instructed to use **only** retrieved chunks. If the index does not contain the answer, the model should say so rather than invent APIs or files.

Re-ingest after switching embedding backends (Gemini vs local). Mixing models against the same collection will produce poor retrieval.

## Scope

Portfolio demo: local Chroma files only, no auth, no deploy config, no extra databases.
