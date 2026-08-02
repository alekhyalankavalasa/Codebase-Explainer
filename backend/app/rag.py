"""
rag.py — Retrieval-Augmented Generation (RAG) Q&A for the Codebase Explainer.

Architecture
────────────
1. Embed the user's question with the SAME model used at storage time
   (sentence-transformers all-MiniLM-L6-v2) so the cosine similarities
   are meaningful.
2. Query both ChromaDB collections for the repo:
     • {repo_name}_functions  → top-k most relevant function snippets
     • {repo_name}_commits    → top-k most relevant commit messages
3. Build a grounded prompt that includes the retrieved context and
   instructs Gemini to answer ONLY from that context, never hallucinate.
4. Call the Gemini API (google-genai SDK) and return the answer plus a
   structured list of sources so the frontend can render them.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

# Load .env so GEMINI_API_KEY is available when this module is imported.
load_dotenv()

from app.embeddings import (
    CHROMA_DB_DIR,
    EMBED_MODEL,
    _get_chroma_client,
    _safe_collection_name,
)
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger("codebase_explainer")

# ── Constants ─────────────────────────────────────────────────────────────────

# How many results to retrieve from each collection.
_TOP_K_FUNCTIONS = 5
_TOP_K_README = 3
_TOP_K_COMMITS = 5

# Groq model to use for generation.
_GROQ_MODEL = "llama-3.3-70b-versatile"

# Query classification keywords (lowercased for case-insensitive matching)
_COUNT_KEYWORDS = [
    "how many",
    "count of",
    "number of",
]

_SUMMARY_KEYWORDS = [
    "what is this project",
    "what does this do",
    "overview",
    "about this codebase",
]


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class RagSource:
    """A single retrieved context item used to ground the answer."""

    source_type: str           # "function", "readme", or "commit"
    # --- function fields (None for commits) ---
    function_name: str | None = None
    file_path: str | None = None
    calls: str | None = None
    code: str | None = None
    # --- README fields (None for functions/commits) ---
    section: str | None = None
    text: str | None = None
    readme_path: str | None = None
    # --- commit fields (None for functions) ---
    commit_hash: str | None = None
    commit_message: str | None = None
    date: str | None = None
    author: str | None = None
    files_touched: str | None = None


@dataclass
class RagResult:
    """Final result returned by :func:`answer_question`."""

    answer: str
    sources: list[RagSource] = field(default_factory=list)
    question_type: str = "specific"


# ── Helpers ───────────────────────────────────────────────────────────────────


def classify_question(question: str) -> str:
    """Classify the user's question into 'count', 'summary', or 'specific'."""
    q_lower = question.lower()

    for kw in _COUNT_KEYWORDS:
        if kw in q_lower:
            return "count"

    for kw in _SUMMARY_KEYWORDS:
        if kw in q_lower:
            return "summary"

    return "specific"


def _get_embedding_fn() -> Any:
    """Return the same SentenceTransformer embedding function used at storage time."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )


def _collections_exist(repo_name: str) -> bool:
    """Return True if the required ChromaDB collections for *repo_name* exist.

    This is used by the /ask endpoint to return a 404 rather than a cryptic
    error when the user hasn't run the embedding pipeline yet. README context is
    optional because not every repository has a README.
    """
    client = _get_chroma_client()
    existing = {col.name for col in client.list_collections()}
    functions_col = _safe_collection_name(repo_name, "functions")
    commits_col = _safe_collection_name(repo_name, "commits")
    return functions_col in existing and commits_col in existing


def _query_collection(
    client: chromadb.PersistentClient,
    collection_name: str,
    query_texts: list[str],
    n_results: int,
    ef: Any,
) -> dict[str, Any] | None:
    """Query a named ChromaDB collection.  Returns None if the collection
    doesn't exist or is empty, rather than raising.
    """
    try:
        collection = client.get_collection(
            name=collection_name, embedding_function=ef
        )
    except Exception as exc:
        logger.warning("Collection '%s' not found or could not be opened: %s", collection_name, exc)
        return None

    count = collection.count()
    if count == 0:
        logger.info("Collection '%s' is empty; skipping query.", collection_name)
        return None

    actual_n = min(n_results, count)
    return collection.query(query_texts=query_texts, n_results=actual_n)


def _build_prompt(
    question: str,
    function_results: dict[str, Any] | None = None,
    readme_results: dict[str, Any] | None = None,
    commit_results: dict[str, Any] | None = None,
    count_data: dict[str, Any] | None = None,
) -> str:
    """Assemble the grounded RAG prompt sent to Groq.

    The prompt strictly instructs the model to use ONLY the supplied context
    and to speak naturally and conversationally.
    """
    if count_data:
        total = count_data.get("total", 0)
        unique = count_data.get("unique")
        files = count_data.get("files")
        
        count_info = f"The codebase contains exactly {total} total functions."
        if unique is not None and files is not None:
            count_info += f" There are {unique} unique function names defined across {files} different files."

        return (
            "You are a code-understanding assistant helping a beginner. "
            "Your answer MUST follow this exact two-part structure:\n\n"
            "### In general\n"
            "Provide a clear, jargon-free explanation of the concept being asked about "
            "(e.g., what are functions in programming, or what is the specific topic "
            "in the user's question) using your general knowledge.\n\n"
            "### In this project\n"
            "Answer the user's question using ONLY the counts provided in the context below. "
            "Speak naturally and conversationally, as if you are a knowledgeable peer. "
            "Keep the answer to one or two short, well-structured sentences.\n\n"
            f"--- CONTEXT START ---\n{count_info}\n--- CONTEXT END ---\n\n"
            f"User question: {question}\n\n"
            "Answer (following the 'In general' and 'In this project' structure):"
        )

    sections: list[str] = []

    if readme_results and readme_results.get("documents"):
        readme_docs: list[str] = readme_results["documents"][0]
        readme_metas: list[dict] = readme_results["metadatas"][0]
        readme_lines: list[str] = []
        for i, (doc, meta) in enumerate(zip(readme_docs, readme_metas), start=1):
            readme_lines.append(
                f"[README {i}]\n"
                f"  File: {meta.get('readme_path', 'README')}\n"
                f"  Section: {meta.get('section', 'README')}\n"
                f"  Text:\n{doc}"
            )
        sections.append("=== Relevant README Sections ===\n" + "\n\n".join(readme_lines))

    # ── Function context ─────────────────────────────────────────────────────
    if function_results and function_results.get("documents"):
        fn_docs: list[str] = function_results["documents"][0]
        fn_metas: list[dict] = function_results["metadatas"][0]
        fn_lines: list[str] = []
        for i, (doc, meta) in enumerate(zip(fn_docs, fn_metas), start=1):
            code_content = meta.get("code") or doc
            fn_lines.append(
                f"[Function {i}]\n"
                f"  Name: {meta.get('function_name', 'unknown')}\n"
                f"  File: {meta.get('file_path', 'unknown')}\n"
                f"  Calls: {meta.get('calls', 'none')}\n"
                f"  Code:\n{code_content}"
            )
        sections.append("=== Relevant Functions ===\n" + "\n\n".join(fn_lines))

    # ── Commit context ───────────────────────────────────────────────────────
    if commit_results and commit_results.get("documents"):
        cm_docs: list[str] = commit_results["documents"][0]
        cm_metas: list[dict] = commit_results["metadatas"][0]
        cm_lines: list[str] = []
        for i, (doc, meta) in enumerate(zip(cm_docs, cm_metas), start=1):
            cm_lines.append(
                f"[Commit {i}]\n"
                f"  Hash: {meta.get('commit_hash', 'unknown')[:12]}\n"
                f"  Date: {meta.get('date', 'unknown')}\n"
                f"  Author: {meta.get('author', 'unknown')}\n"
                f"  Message: {doc}\n"
                f"  Files touched: {meta.get('files_touched', 'unknown')}"
            )
        sections.append("=== Relevant Commits ===\n" + "\n\n".join(cm_lines))

    context_block = "\n\n".join(sections) if sections else "(No relevant context was retrieved.)"

    return (
        "You are a code-understanding assistant helping a beginner. You have been given "
        "retrieved context from a codebase (README sections, functions, and commits). "
        "Your goal is to provide a complete answer that explains both the underlying "
        "concept and its specific implementation in this project.\n\n"
        "Your answer MUST follow this exact two-part structure:\n\n"
        "### In general\n"
        "Provide a clear, jargon-free explanation of the concept itself using your "
        "general knowledge. This part is NOT limited to the provided context. Aim to "
        "explain what things like 'autograd', 'backpropagation', 'DAGs', or 'neural networks' "
        "are to someone with zero background.\n\n"
        "### In this project\n"
        "Explain how that concept is actually implemented in this specific codebase. "
        "This part MUST be grounded strictly in the provided context below. "
        "Do NOT infer, guess, or add any information not explicitly present in the context. "
        "If the context does not contain enough information to answer this part, "
        "respond with exactly: \"I don't know based on the available code.\"\n\n"
        "Readability Guidelines for BOTH parts:\n"
        "1. Write in clean, natural prose — like a knowledgeable person explaining "
        "conversationally, not a technical data dump.\n"
        "2. Do not repeat raw metadata (file paths, function signatures) inline mid-sentence "
        "unless it directly helps understanding.\n"
        "3. Keep each part to one or two well-structured paragraphs. Avoid long "
        "run-on sentences with many sub-clauses.\n\n"
        f"--- CONTEXT START ---\n{context_block}\n--- CONTEXT END ---\n\n"
        f"User question: {question}\n\n"
        "Answer (following the 'In general' and 'In this project' structure):"
    )


def _extract_sources(
    function_results: dict[str, Any] | None,
    readme_results: dict[str, Any] | None,
    commit_results: dict[str, Any] | None,
) -> list[RagSource]:
    """Convert raw ChromaDB query results into structured :class:`RagSource` objects."""
    sources: list[RagSource] = []

    if function_results and function_results.get("metadatas"):
        for meta in function_results["metadatas"][0]:
            sources.append(
                RagSource(
                    source_type="function",
                    function_name=meta.get("function_name"),
                    file_path=meta.get("file_path"),
                    calls=meta.get("calls"),
                    code=meta.get("code"),
                )
            )

    if readme_results and readme_results.get("metadatas"):
        for meta, doc in zip(
            readme_results["metadatas"][0],
            readme_results["documents"][0],
        ):
            sources.append(
                RagSource(
                    source_type="readme",
                    section=meta.get("section"),
                    text=doc,
                    readme_path=meta.get("readme_path"),
                )
            )

    if commit_results and commit_results.get("metadatas"):
        for meta, doc in zip(
            commit_results["metadatas"][0],
            commit_results["documents"][0],
        ):
            sources.append(
                RagSource(
                    source_type="commit",
                    commit_hash=meta.get("commit_hash"),
                    commit_message=doc,
                    date=meta.get("date"),
                    author=meta.get("author"),
                    files_touched=meta.get("files_touched"),
                )
            )

    return sources


# ── Public API ────────────────────────────────────────────────────────────────


def answer_question(repo_name: str, question: str) -> RagResult:
    """Answer a natural-language question about a repository using RAG.

    The function:
    1. Classifies the question (count, summary, or specific).
    2. Routes to the appropriate data source (metadata counts or semantic search).
    3. Builds a grounded prompt and calls the Groq API.
    4. Returns the answer text, structured sources, and the question type.
    """
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    # ── Validate collections ─────────────────────────────────────────────────
    if not _collections_exist(repo_name):
        raise LookupError(
            f"No embeddings found for repository '{repo_name}'. "
            "Please run POST /embed-repo/{repo_name} first."
        )

    # ── Classify question ────────────────────────────────────────────────────
    q_type = classify_question(question)
    logger.info("Classified question '%s' as type '%s'", question, q_type)

    # ── Set up ChromaDB client and embedding function ─────────────────────────
    client = _get_chroma_client()
    ef = _get_embedding_fn()

    # ── Route and Query ──────────────────────────────────────────────────────
    functions_col_name = _safe_collection_name(repo_name, "functions")
    readme_col_name = _safe_collection_name(repo_name, "readme")
    commits_col_name = _safe_collection_name(repo_name, "commits")

    function_results = None
    readme_results = None
    commit_results = None
    count_data = None

    if q_type == "count":
        # Skip embedding retrieval; get real counts from metadata
        try:
            f_col = client.get_collection(name=functions_col_name)
            total_count = f_col.count()
            
            # Optional: break down by unique names/files
            all_f = f_col.get(include=["metadatas"])
            if all_f and all_f.get("metadatas"):
                unique_names = {m.get("function_name") for m in all_f["metadatas"] if m}
                unique_files = {m.get("file_path") for m in all_f["metadatas"] if m}
                count_data = {
                    "total": total_count,
                    "unique": len(unique_names),
                    "files": len(unique_files),
                }
            else:
                count_data = {"total": total_count}
        except Exception as exc:
            logger.warning("Failed to retrieve count metadata for %s: %s", repo_name, exc)
            count_data = {"total": 0}

    elif q_type == "summary":
        # Retrieve ONLY (or heavily prioritize) README
        readme_results = _query_collection(
            client, readme_col_name, [question], 6, ef
        )

    else:  # specific
        function_results = _query_collection(
            client, functions_col_name, [question], _TOP_K_FUNCTIONS, ef
        )
        readme_results = _query_collection(
            client, readme_col_name, [question], _TOP_K_README, ef
        )
        commit_results = _query_collection(
            client, commits_col_name, [question], _TOP_K_COMMITS, ef
        )

    # ── Build prompt ──────────────────────────────────────────────────────────
    prompt = _build_prompt(
        question, 
        function_results=function_results, 
        readme_results=readme_results, 
        commit_results=commit_results,
        count_data=count_data
    )

    # ── Call Groq ─────────────────────────────────────────────────────────────
    # Reload .env dynamically so user updates to .env take effect immediately
    load_dotenv(override=True)
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to backend/.env before calling /ask."
        )

    try:
        from groq import Groq  # type: ignore[import]

        groq_client = Groq(api_key=api_key)
        response = groq_client.chat.completions.create(
            model=_GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        answer_text: str = (
            response.choices[0].message.content or "No response returned by the model."
        )
    except ImportError as exc:
        raise RuntimeError(
            "groq package is not installed. "
            "Run: pip install groq"
        ) from exc
    except Exception as exc:
        logger.exception("Groq API call failed for repo '%s'.", repo_name)
        raise RuntimeError(f"Groq API error: {exc}") from exc

    # ── Extract sources ───────────────────────────────────────────────────────
    sources = _extract_sources(function_results, readme_results, commit_results)

    return RagResult(answer=answer_text.strip(), sources=sources, question_type=q_type)
