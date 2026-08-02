"""
embeddings.py — RAG embedding pipeline for the Codebase Explainer.

Architecture overview
─────────────────────
Two separate ChromaDB collections are created per repository:

  {repo_name}_functions  – one document per parsed function
  {repo_name}_commits    – one document per git commit message

Why two collections instead of one?
  • Different metadata schemas: functions carry file_path / calls, while
    commits carry commit_hash / date / author / files_touched.  Mixing
    them in one collection would pollute every metadata record with null
    fields.
  • Different query intent: a future RAG Q&A feature may want to search
    *only* code structure (functions) or *only* project history
    (commits), or fan-out to both and merge results.  Separate
    collections make each path clean and independent.

Embedding model: sentence-transformers all-MiniLM-L6-v2
  • Completely free and local — no API key required.
  • 384-dimensional dense vectors; fast on CPU for thousands of docs.
  • ChromaDB's SentenceTransformerEmbeddingFunction loads the model
    lazily on first use and caches it for the lifetime of the process.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from git import GitCommandError, InvalidGitRepositoryError, Repo

import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger("codebase_explainer")

# ── Constants ────────────────────────────────────────────────────────────────

CHROMA_DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"

# ChromaDB collection names are limited to ≤63 chars; keep a safe slug size.
_MAX_COLLECTION_NAME_LEN = 60

# README files are discovered in priority order, case-insensitively, at the
# repository root only.
_README_FILE_NAMES = ("readme.md", "readme.rst", "readme.txt")

# Keep README chunks compact enough for retrieval prompts while still preserving
# useful section-level context.
_MAX_README_CHUNK_CHARS = 2500

# Batch size for ChromaDB upserts: large enough to be efficient, small enough
# to avoid memory spikes on very large repos.
_BATCH_SIZE = 200

# Log a progress line after this many functions have been embedded.
_LOG_EVERY = 500


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_embedding_function() -> Any:
    """Return a SentenceTransformer embedding function backed by all-MiniLM-L6-v2.

    The model is downloaded once and cached by the sentence-transformers
    library in ~/.cache/huggingface on subsequent calls.
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )


def _get_chroma_client() -> chromadb.PersistentClient:
    """Return a ChromaDB persistent client rooted at backend/chroma_db/.

    The directory is created automatically if it does not yet exist.
    """
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DB_DIR))


def _safe_collection_name(repo_name: str, suffix: str) -> str:
    """Build a valid ChromaDB collection name from repo_name + suffix.

    ChromaDB requires names that:
      • are 3–63 characters long
      • contain only [a-zA-Z0-9_-]
      • start and end with an alphanumeric character

    We replace any problematic chars with underscores and truncate.
    """
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{repo_name}_{suffix}")
    slug = slug[:_MAX_COLLECTION_NAME_LEN]
    # Trim trailing underscores/dashes so the name ends alphanumerically.
    slug = slug.rstrip("_-")
    if len(slug) < 3:
        slug = slug.ljust(3, "x")
    return slug


def _find_readme_file(repo_path: Path) -> Path | None:
    """Return the preferred README file at the repo root, if one exists."""
    try:
        root_files = {
            child.name.lower(): child
            for child in repo_path.iterdir()
            if child.is_file()
        }
    except OSError as exc:
        logger.warning("Could not inspect repo root %s for README: %s", repo_path, exc)
        return None

    for file_name in _README_FILE_NAMES:
        candidate = root_files.get(file_name)
        if candidate is not None:
            return candidate

    return None


def _readme_section_title(header_line: str) -> str:
    """Extract a readable title from a markdown header line."""
    match = re.match(r"^#{1,6}\s+(?P<title>.+?)\s*#*\s*$", header_line.strip())
    if not match:
        return "README"
    return match.group("title").strip() or "README"


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Split oversized text at paragraph or line boundaries when possible."""
    remaining = text.strip()
    chunks: list[str] = []

    while len(remaining) > max_chars:
        split_at = remaining.rfind("\n\n", 0, max_chars)
        if split_at < max_chars // 2:
            split_at = remaining.rfind("\n", 0, max_chars)
        if split_at < max_chars // 2:
            split_at = max_chars

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


def _chunk_readme_text(readme_text: str) -> list[dict[str, str]]:
    """Split README text into retrievable sections using markdown headers.

    ATX markdown headers ("#", "##", etc.) are the primary boundaries. If a
    README has no markdown headers, or one section is very long, we fall back to
    paragraph/line splits so ChromaDB never receives one giant README document.
    """
    normalized = readme_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    header_matches = list(re.finditer(r"(?m)^#{1,6}\s+\S.*$", normalized))
    sections: list[tuple[str, str]] = []

    if not header_matches:
        sections.append(("README", normalized))
    else:
        preamble = normalized[: header_matches[0].start()].strip()
        if preamble:
            sections.append(("README", preamble))

        for idx, match in enumerate(header_matches):
            start = match.start()
            end = (
                header_matches[idx + 1].start()
                if idx + 1 < len(header_matches)
                else len(normalized)
            )
            section_text = normalized[start:end].strip()
            if section_text:
                sections.append((_readme_section_title(match.group(0)), section_text))

    chunks: list[dict[str, str]] = []
    for section_title, section_text in sections:
        parts = _split_long_text(section_text, _MAX_README_CHUNK_CHARS)
        for idx, part in enumerate(parts):
            title = section_title if len(parts) == 1 else f"{section_title} part {idx + 1}"
            chunks.append({"section": title, "text": part})

    return chunks


def _upsert_batches(
    collection: chromadb.Collection,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    label: str,
) -> int:
    """Upsert documents into *collection* in fixed-size batches.

    Logs progress every ``_LOG_EVERY`` items so it is clear the process
    has not stalled on large repositories.

    Args:
        collection: The target ChromaDB collection.
        ids:        Stable document identifiers.
        documents:  Plain-text documents that will be embedded.
        metadatas:  Per-document metadata dicts.
        label:      Short human-readable name used in log messages (e.g. "functions").

    Returns:
        Total number of documents upserted.
    """
    total = len(ids)
    upserted = 0

    for start in range(0, total, _BATCH_SIZE):
        end = min(start + _BATCH_SIZE, total)
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        upserted += end - start

        # Log every _LOG_EVERY items (aligned to batch boundaries).
        if upserted // _LOG_EVERY > (upserted - (end - start)) // _LOG_EVERY:
            logger.info(
                "Embedding %s: %d / %d upserted so far…", label, upserted, total
            )

    logger.info("Embedding %s: finished — %d documents upserted.", label, upserted)
    return upserted


# ── Core pipeline ─────────────────────────────────────────────────────────────


def embed_functions(
    repo_name: str,
    parsed_data: dict[str, list[dict[str, Any]]],
) -> int:
    """Embed all parsed functions into the ``{repo_name}_functions`` ChromaDB collection.

    Each document has the form::

        "Function <name> in <file_path>\\nCalls: <call1>, <call2>, …"

    which gives the embedding model enough context to understand both the
    function's identity and its call-graph neighbourhood.

    Args:
        repo_name:   Sanitised repo slug (e.g. ``"karpathy-micrograd"``).
        parsed_data: Dict mapping ``file_path → list[{function, calls}]``
                     as returned by ``code_parser.parse_python_repo``.

    Returns:
        Number of function documents upserted.
    """
    ef = _get_embedding_function()
    client = _get_chroma_client()
    collection_name = _safe_collection_name(repo_name, "functions")
    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=ef
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for file_path, functions in parsed_data.items():
        for idx, fn in enumerate(functions):
            function_name: str = fn["function"]
            calls: list[str] = fn.get("calls", [])
            code: str = fn.get("code", "")

            doc = (
                f"Function {function_name} in {file_path}\n"
                f"Calls: {', '.join(calls) if calls else 'none'}\n\n"
                f"Code:\n{code}"
            )
            # ID is deterministic so repeated embeds are idempotent (upsert).
            doc_id = f"{repo_name}:fn:{file_path}:{function_name}:{idx}"

            ids.append(doc_id)
            documents.append(doc)
            metadatas.append(
                {
                    "repo_name": repo_name,
                    "function_name": function_name,
                    "file_path": file_path,
                    # ChromaDB metadata values must be str/int/float/bool.
                    "calls": ", ".join(calls),
                    "code": code,
                }
            )

    return _upsert_batches(collection, ids, documents, metadatas, "functions")


def embed_commits(repo_name: str, repo_path: Path) -> int:
    """Embed git commit messages into the ``{repo_name}_commits`` ChromaDB collection.

    Each document is the commit summary (first line of the commit message).
    Metadata records the commit hash, ISO-8601 date, author name, and a
    comma-separated list of files touched.

    Because ``depth=1`` clones give only one commit, we cap iteration at
    500 commits to avoid blocking on very long histories while still
    capturing meaningful project-history context.

    Args:
        repo_name: Sanitised repo slug.
        repo_path: Absolute path to the cloned repository on disk.

    Returns:
        Number of commit documents upserted (0 if git history unavailable).
    """
    MAX_COMMITS = 500

    try:
        git_repo = Repo(repo_path)
    except (InvalidGitRepositoryError, Exception) as exc:
        logger.warning("Cannot open git repo at %s: %s", repo_path, exc)
        return 0

    ef = _get_embedding_function()
    client = _get_chroma_client()
    collection_name = _safe_collection_name(repo_name, "commits")
    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=ef
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    try:
        commits = list(git_repo.iter_commits(max_count=MAX_COMMITS))
    except GitCommandError as exc:
        logger.warning("iter_commits failed for %s: %s", repo_name, exc)
        return 0

    for commit in commits:
        summary = (commit.summary or "").strip()
        if not summary:
            continue

        # files_touched can be expensive on large trees; guard defensively.
        try:
            files_touched = ", ".join(commit.stats.files.keys())
        except Exception:  # pragma: no cover
            files_touched = ""

        doc_id = f"{repo_name}:commit:{commit.hexsha[:12]}"
        ids.append(doc_id)
        documents.append(summary)
        metadatas.append(
            {
                "repo_name": repo_name,
                "commit_hash": commit.hexsha,
                "date": commit.committed_datetime.isoformat(),
                "author": str(commit.author),
                "files_touched": files_touched,
            }
        )

    if not ids:
        logger.info("No commit messages found for %s.", repo_name)
        return 0

    return _upsert_batches(collection, ids, documents, metadatas, "commits")


def embed_readme(repo_name: str, repo_path: Path) -> int:
    """Embed README sections into the ``{repo_name}_readme`` ChromaDB collection.

    The README is treated as project-level context, separate from function code
    and commit history. Long READMEs are chunked by markdown headers first, then
    split by paragraph/line boundaries if a section is still too large.

    Args:
        repo_name: Sanitised repo slug.
        repo_path: Absolute path to the cloned repository on disk.

    Returns:
        Number of README chunks upserted (0 if no README is found).
    """
    readme_path = _find_readme_file(repo_path)
    if readme_path is None:
        logger.info("No README.md, README.rst, or README.txt found for %s.", repo_name)
        return 0

    try:
        readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("Could not read README for %s at %s: %s", repo_name, readme_path, exc)
        return 0

    chunks = _chunk_readme_text(readme_text)
    if not chunks:
        logger.info("README for %s was empty after parsing.", repo_name)
        return 0

    ef = _get_embedding_function()
    client = _get_chroma_client()
    collection_name = _safe_collection_name(repo_name, "readme")
    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=ef
    )

    try:
        collection.delete(where={"repo_name": repo_name})
    except Exception as exc:
        logger.debug("README cleanup skipped for %s: %s", repo_name, exc)

    relative_readme_path = readme_path.relative_to(repo_path).as_posix()
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        ids.append(f"{repo_name}:readme:{idx}")
        documents.append(chunk["text"])
        metadatas.append(
            {
                "repo_name": repo_name,
                "source_type": "readme",
                "section": chunk["section"],
                "readme_path": relative_readme_path,
                "chunk_index": idx,
            }
        )

    return _upsert_batches(collection, ids, documents, metadatas, "README sections")


def embed_repository(
    repo_name: str,
    parsed_data: dict[str, list[dict[str, Any]]],
    repo_path: Path,
) -> dict[str, Any]:
    """Run the full embedding pipeline for a repository.

    Embeds all parsed functions, README sections, and git commits. The function
    embedding is done first because it is the primary RAG source, followed by
    README project context and commit-history context.

    Args:
        repo_name:   Sanitised repo slug (e.g. ``"karpathy-micrograd"``).
        parsed_data: Output of ``code_parser.parse_python_repo``.
        repo_path:   Absolute path to the cloned repository on disk.

    Returns:
        Summary dict with keys:
          - ``functions_embedded`` (int)
          - ``readme_embedded``    (int)
          - ``commits_embedded``  (int)
          - ``time_seconds``      (float, rounded to 2 d.p.)
          - ``chroma_db_path``    (str, absolute path to the DB directory)
          - ``functions_collection`` (str)
          - ``readme_collection``    (str)
          - ``commits_collection``   (str)
    """
    t0 = time.perf_counter()

    logger.info("Starting embedding pipeline for repo '%s'.", repo_name)

    functions_embedded = embed_functions(repo_name, parsed_data)
    readme_embedded = embed_readme(repo_name, repo_path)
    commits_embedded = embed_commits(repo_name, repo_path)

    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        "Embedding pipeline complete for '%s': %d functions, %d README chunks, %d commits in %.2fs.",
        repo_name,
        functions_embedded,
        readme_embedded,
        commits_embedded,
        elapsed,
    )

    return {
        "functions_embedded": functions_embedded,
        "readme_embedded": readme_embedded,
        "commits_embedded": commits_embedded,
        "time_seconds": elapsed,
        "chroma_db_path": str(CHROMA_DB_DIR),
        "functions_collection": _safe_collection_name(repo_name, "functions"),
        "readme_collection": _safe_collection_name(repo_name, "readme"),
        "commits_collection": _safe_collection_name(repo_name, "commits"),
    }
