# System Design for Codebase Explainer

This document outlines the high-level architecture and the actual implementation choices present in this repository.

Goals
- Provide accurate explanations and Q&A over codebases.
- Scale to large repositories with fault-tolerant ingestion.
- Deliver a responsive web UI for exploration and analysis.

Concrete implementation choices (observed in repo)
- Frontend: React + TypeScript (Vite)
- Backend: Python (FastAPI under backend/)
- Vector store: ChromaDB persisted at backend/chroma_db (chroma.sqlite3 is present in the repo)
- Embeddings: sentence-transformers model all-MiniLM-L6-v2 (used in backend/app/embeddings.py)
- LLM / generation: Groq (backend/app/rag.py uses a Groq client; set GROQ_API_KEY to use it)

Core components
1. Frontend (TypeScript)
   - SPA (React/Vite)
   - Pages: onboarding, explorer, code viewer, search/Q&A
2. Backend API (Python)
   - FastAPI app (see backend/app/main.py)
   - Endpoints: ingestion, query, status, file fetch
3. Ingestion & Analysis
   - Static analysis and AST parsing for Python repos
   - Chunking -> embedding -> store embeddings in ChromaDB
4. Storage
   - ChromaDB (local persistence at backend/chroma_db)
   - Repository metadata and artifacts are handled inside backend; adapt to Postgres/S3 if you add them
5. ML / LLM
   - Embeddings: local sentence-transformers for embedding generation
   - Generation: Groq client used in the codebase

Data flow (high level)
- Ingest: clone repo -> static analysis -> chunk -> embed -> index into ChromaDB
- Query: embed query -> query ChromaDB top-K -> compose prompt -> call Groq -> return answer + provenance

Operational notes
- The repo contains backend/chroma_db/chroma.sqlite3. Back up or remove this file if you want to reinitialize the Chroma DB.
- To switch Chroma from in-process persistence to a remote server, update backend/app/embeddings.py (_get_chroma_client and settings).

Next steps (recommended)
- Add a small docs file showing the exact env vars and Chroma initialization (done: backend/CHROMA_USAGE.md).
- If you plan to run in production, consider migrating embeddings/chunks to a managed vector DB or deploying Chroma as a service and backing persistence with an S3-compatible store.

