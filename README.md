# Codebase Explainer

A full-stack GenAI portfolio project that analyzes public Python repositories, builds a function-call graph, and answers code questions with grounded citations.

This repository uses FastAPI for the backend and a React + TypeScript + Vite frontend. Embeddings and semantic search are stored using ChromaDB (Chroma). If you use a different vector store in production (Weaviate, Pinecone, Milvus, etc.), update configuration and docs accordingly.

Language composition (approx.)
- Python — 58% (backend, analysis)
- TypeScript — 25.5% (frontend)
- CSS — 15.8%
- Other — 0.7%

Project structure

- backend/: FastAPI service (API + analysis pipeline)
- frontend/: React + TypeScript + Vite app
- docs/: design docs and API contracts
- tests/: unit & integration tests

Features

- Repository ingestion and static analysis (AST parsing, symbol extraction)
- Function-call graph construction for Python repos
- Chunking + embeddings and ChromaDB for semantic retrieval
- Natural-language Q&A over source code with grounded citations
- Web UI for browsing, searching, and exploring explanations

Tech stack (observed / suggested)
- Backend: Python (FastAPI)
- Frontend: TypeScript (React + Vite)
- Vector store: ChromaDB (used in this repo)
- Storage & infra: Postgres (metadata), S3-compatible object storage (archives), Redis (cache/queue)
- Workers: Celery / RQ (optional)
- Embeddings & LLM: OpenAI (or local alternatives)

Quickstart (local)
Prereqs
- Python 3.10+
- Node 16+
- PostgreSQL (or Docker)
- Redis (or Docker)
- Optional: Docker

1. Clone

```bash
git clone https://github.com/alekhyalankavalasa/Codebase-Explainer.git
cd Codebase-Explainer
```

2. Backend (example)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Configuration
- Use `.env` for secrets and connection strings. Typical variables:
  - DATABASE_URL
  - REDIS_URL
  - CHROMA_SETTINGS (host/port or path) or VECTOR_DB_URL
  - LLM_API_KEY

Notes about ChromaDB
- This project stores embeddings and metadata in ChromaDB. Chroma can be run locally (in-process) or as a service depending on your setup. See backend code/config for how CHROMA is initialized.
- If you plan to switch providers, adapt the embedding/indexing layer and update the config and docs.

Contributing
- Open issues for bugs/features
- Create focused PRs with tests

License
- Add a LICENSE file (e.g., MIT) and update this section.

