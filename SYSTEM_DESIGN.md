# System Design for Codebase Explainer

This document outlines the high-level architecture, components, data flows, and deployment considerations for Codebase Explainer. It reflects the repository's current implementation choices, including the use of ChromaDB for vector storage.

Goals
- Provide accurate explanations and Q&A over codebases.
- Scale to large repositories with fault-tolerant ingestion.
- Deliver a responsive web UI for exploration and analysis.

Core components
1. Frontend (TypeScript)
   - SPA (React/Next/Vite)
   - Pages: onboarding, explorer, code viewer, search/Q&A, admin
   - Uses REST + WebSocket for updates and progress streaming

2. Backend API (Python)
   - FastAPI for endpoints: /ingest, /status, /query, /file, /auth
   - Authentication: OAuth / JWT for users and API clients
   - Input validation, rate-limiting, and observability hooks

3. Ingestion & Analysis Workers
   - Worker framework: Celery / RQ / Prefect
   - Pipeline steps:
     1. Clone repository (or accept uploaded archive)
     2. Language detection and size heuristics
     3. Static analysis: AST parsing, symbol extraction, docstrings
     4. Chunking code into context windows
     5. Create embeddings for chunks
     6. Index embeddings into ChromaDB (vector store)
     7. Persist metadata and artifacts to storage

4. Storage and Databases
   - Postgres: repository metadata, users, tasks, and ACLs
   - Object store (S3): repo archives, artifacts, and large outputs
   - Vector store: ChromaDB (used by this project for embedding storage and retrieval)
   - Redis: broker and cache

5. ML / LLM components
   - Embeddings provider: OpenAI or local sentence-transformers
   - LLM for answer composition: managed API (OpenAI) or self-hosted models
   - Retrieval-augmented generation:
     - Dense retrieval (Chroma top-k)
     - Optional reranker and context pruning

6. Orchestration & Monitoring
   - Kubernetes for running API + workers + services (optional)
   - CI/CD (GitHub Actions) for tests and container builds
   - Observability: Prometheus + Grafana, structured logs, and traces

Data flow (ingestion)
1. User submits a repo URL or upload.
2. API validates and enqueues ingestion task.
3. Worker clones repo and extracts code units.
4. Worker chunks and embeds content; stores embeddings and metadata in ChromaDB.
5. Worker writes metadata (files, symbols, timestamps) to Postgres and artifacts to S3.
6. UI polls or receives push updates for task progress.

Query flow (Q&A)
1. User submits a natural-language query.
2. API converts query to embedding and queries ChromaDB for top-K contexts.
3. API composes prompt with retrieved context and calls LLM.
4. API returns LLM response alongside provenance (file links, snippets).

Scaling & performance
- ChromaDB can be run in-process for small deployments or hosted as a separate service for larger scale.
- Batch embedding requests to reduce latency and cost.
- Horizontal worker autoscaling and caching for frequently requested repos.

Security & sandboxing
- Run ingestion in isolated containers with restricted network access.
- Sanitize inputs and treat repositories as untrusted content.
- Protect secrets using secret managers (Vault, cloud-managed secrets).

Cost considerations
- Embeddings and LLM calls are the primary recurring cost: provide self-hosted options or caching strategies to reduce calls.
- Storage for embeddings and repo archives should be lifecycle-managed (expire old artifacts).

Observability & metrics
- Track: ingestion duration, embedding counts, query latency, task failures, worker utilization.
- Use alerting for task queue growth, worker failures, and API errors.

Next steps / Appendix
- Add ERD for Postgres schema (repos, files, tasks, users)
- Provide OpenAPI spec for backend
- Add deployment manifests and Helm charts
- Document how Chroma is initialized in the code (config values, path/host/port)
