# Chroma usage and env vars (backend/CHROMA_USAGE.md)

This file documents how Chroma is used in this repository and the environment variables the code expects.

Where Chroma lives
- The repository persists Chroma data under: backend/chroma_db
- You can see an existing persisted DB file at backend/chroma_db/chroma.sqlite3

How the code initializes Chroma (implementation pointers)
- See backend/app/embeddings.py for the exact functions used by the pipeline. Key helper functions in that file include:
  - _get_chroma_client(): returns a chromadb.Client configured for local persistence
  - _get_embedding_function(): returns the embedding function wrapper (the code uses sentence-transformers)
  - helper utilities to build collections, add batched documents, and query

Example (conceptual) snippets adapted from the code

# In-process (persistent directory) initialization
```python
import chromadb
from chromadb.config import Settings

settings = Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="backend/chroma_db"
)
client = chromadb.Client(settings=settings)
collection = client.get_or_create_collection(name="functions", metadata={"source":"codebase-explainer"})
# collection.add(ids=[...], documents=[...], metadatas=[...], embeddings=[...])
# client.persist()
```

# Remote Chroma server (if you run chroma-server)
```python
import chromadb
from chromadb.config import Settings

settings = Settings(
    chroma_api_impl="rest",
    chroma_server_host="http://localhost:8000"  # replace with your server URL
)
client = chromadb.Client(settings=settings)
collection = client.get_or_create_collection(name="functions")
```

Embedding model (observed)
- The codebase uses sentence-transformers all-MiniLM-L6-v2 to generate embeddings before storing them in Chroma.

LLM / generation (observed)
- The retrieval/generation pipeline uses Groq for answer composition. The code expects a GROQ_API_KEY environment variable.

Environment variables you should set for local runs
- GROQ_API_KEY — API key used by the Groq client (required for generation if you use Groq)

Notes and safety
- backend/chroma_db contains the persisted DB file. Delete or move this directory if you want to rebuild embeddings from scratch.
- If you switch to a remote Chroma server or another vector store, update backend/app/embeddings.py and related helpers to match the new API.

If you want, I can create a small helper file backend/chroma_client.py that exports a ready-to-import get_chroma_client() and document how to change modes; tell me and I'll add it.