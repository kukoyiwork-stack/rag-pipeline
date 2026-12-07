# rag-pipeline

A minimal, containerized **retrieval-augmented generation (RAG)** service built
with FastAPI. It retrieves relevant context from an in-memory index and grounds
an answer in that context — the same pattern I've shipped in production, where
the retriever is an embedding model + vector store and the generator is an LLM
(e.g. Azure OpenAI).

## How it works

1. `POST /query` receives a natural-language query.
2. The retriever ranks documents by cosine similarity over a hashed-ngram
   vectorization (dependency-free here; swap in an embedding model in prod).
3. The generator produces a grounded answer from the top chunks.

## Endpoints

- `GET /health` — liveness check.
- `POST /query` — `{ "query": "...", "top_k": 3 }` → `{ query, chunks, answer }`.

## Run it

With Docker:

```bash
docker compose up --build
```

Or locally:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "how is sales tax applied?"}'
```

## Test

```bash
pytest
```

## Layout

```
rag-pipeline/
├── app/
│   ├── main.py
│   ├── retriever.py
│   └── models.py
├── tests/
│   └── test_api.py
├── Dockerfile
└── requirements.txt
```
