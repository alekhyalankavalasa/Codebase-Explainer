# Codebase Explainer

A full-stack GenAI portfolio project that analyzes public Python repositories, builds a function-call graph, and answers code questions with grounded citations.

This repository uses FastAPI for the backend and a React + TypeScript + Vite frontend. It stores embeddings and metadata in ChromaDB persisted in the repository at backend/chroma_db.

Language composition (approx.)
- Python — 58% (backend, analysis)
- TypeScript — 25.5% (frontend)
- CSS — 15.8%
- Other — 0.7%

Project structure

- backend/: FastAPI service (API + analysis pipeline)
  - backend/app/embeddings.py — embedding + Chroma helpers
  - backend/app/rag.py — retrieval + generation pipeline (calls Groq)
  - backend/chroma_db/ — persisted Chroma database files (chroma.sqlite3 present)
- frontend/: React + TypeScript + Vite app
- docs/: design docs and API contracts
- tests/: unit & integration tests

Key implementation details (confirmed)
- Vector store: ChromaDB persisted to disk at backend/chroma_db (the repo contains chroma.sqlite3).
- Embeddings: sentence-transformers model all-MiniLM-L6-v2 is used in the embedding pipeline.
- LLM / generation: the code uses Groq (the code expects GROQ_API_KEY and uses a Groq client).

Environment variables (observed in code)
- GROQ_API_KEY — API key used by the Groq client for generation
- (Chroma persistence is set to backend/chroma_db by default in the code; no separate CHROMA env var is required for the default local setup)
- If you change providers or run Chroma as a remote server, update backend/app/embeddings.py accordingly.

Quickstart (local)
Prereqs
- Python 3.10+
- Node 16+

1. Clone
```bash
git clone https://github.com/alekhyalankavalasa/Codebase-Explainer.git
cd Codebase-Explainer
```

2. Backend (example)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload
```

3. Frontend
```bash
cd frontend
npm install
npm run dev
```

Notes
- The repo already contains a persisted Chroma DB at backend/chroma_db (chroma.sqlite3). If you want to reinitialize or run Chroma in a different mode, see backend/CHROMA_USAGE.md for examples.
- The RAG pipeline uses Groq for generation. Set GROQ_API_KEY in your environment before running the API.

Contributing
- Open issues for bugs/features
- Create focused PRs with tests

License
- Add a LICENSE file (e.g., MIT) and update this section.
