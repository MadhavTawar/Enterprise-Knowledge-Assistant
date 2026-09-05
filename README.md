# Enterprise Knowledge Assistant (Simplified)

AI-powered knowledge assistant using **HuggingFace only** and **SQLite3**.

## Stack

| Component   | Technology                                      |
|-------------|-------------------------------------------------|
| Backend     | Flask                                           |
| Database    | SQLite3 (built-in `sqlite3` module)             |
| Embeddings  | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| LLM         | HuggingFace `google/flan-t5-base`               |
| Vector Store| ChromaDB (persistent, cosine similarity)        |
| Frontend    | Bootstrap 5                                     |

## Setup

```bash
cd enterprise_knowledge_assistant
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env
python app.py
```

Open the [application](http://localhost:5000)

## Default Login

| Role     | Email                | Password    |
|----------|----------------------|-------------|
| Admin    | admin@company.com    | admin123    |
| Employee | employee@company.com | employee123 |

## Usage

1. Login as admin
2. Upload files from `sample_documents/`
3. Go to Chat and ask questions

## Config (.env)

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=google/flan-t5-base
HF_TOKEN=                        # optional, for gated models

## Project Structure

```text
enterprise_knowledge_assistant/
├── app.py              # Flask routes
├── config.py           # Settings
├── database/db.py      # SQLite3 operations
├── utils/              # RAG, embeddings, auth
├── templates/          # HTML pages
├── static/             # CSS & JS
├── uploads/            # Uploaded files
└── vectorstore/        # ChromaDB persistent store
```

## RAG pipeline notes

- **Retrieval**: pulls a wider candidate pool (`FETCH_K_RESULTS`) from Chroma, then
  filters by `SIMILARITY_THRESHOLD`, drops near-duplicate chunks, and caps how many
  chunks any single source document can contribute (`MAX_CHUNKS_PER_SOURCE`) so one
  large file can't crowd out other relevant sources.
- **Metadata filtering**: scoping a question to specific documents (`document_ids`)
  is pushed down into Chroma's own `where` filter instead of over-fetching and
  filtering in Python.
- **Prompt**: sources are numbered and the model is asked to cite them (e.g. `(Source 1)`).
