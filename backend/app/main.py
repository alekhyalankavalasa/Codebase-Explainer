from __future__ import annotations

import logging
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from git import GitCommandError, Repo
from pydantic import BaseModel, Field

from app.code_parser import build_repo_graph, parse_python_repo
from app.embeddings import embed_repository
from app.rag import answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("codebase_explainer")

app = FastAPI(title="Codebase Explainer API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:5176",
        "http://127.0.0.1:5176",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRepoRequest(BaseModel):
    repo_url: str = Field(..., min_length=1, description="A public GitHub repository URL")


class AnalyzeRepoResponse(BaseModel):
    repo_name: str
    repo_url: str
    file_count: int
    clone_path: str


class ParsedFunctionResponse(BaseModel):
    function: str
    calls: list[str]


class ParseRepoResponse(BaseModel):
    repo_name: str
    files_with_functions: int
    total_functions_found: int
    parsed_data: dict[str, list[ParsedFunctionResponse]]


class GraphPositionResponse(BaseModel):
    x: int
    y: int


class GraphNodeDataResponse(BaseModel):
    label: str
    function: str
    file_path: str


class GraphNodeResponse(BaseModel):
    id: str
    data: GraphNodeDataResponse
    position: GraphPositionResponse


class GraphEdgeResponse(BaseModel):
    id: str
    source: str
    target: str
    label: str


class RepoGraphResponse(BaseModel):
    repo_name: str
    nodes: list[GraphNodeResponse]
    edges: list[GraphEdgeResponse]


class EmbedRepoResponse(BaseModel):
    """Summary returned by POST /embed-repo/{repo_name}."""

    repo_name: str
    functions_embedded: int
    readme_embedded: int
    commits_embedded: int
    time_seconds: float
    chroma_db_path: str
    functions_collection: str
    readme_collection: str
    commits_collection: str


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    repo_name: str = Field(..., min_length=1, description="Sanitised repository slug (e.g. 'karpathy-micrograd')")
    question: str = Field(..., min_length=1, description="Natural-language question about the repository")


class AskSourceResponse(BaseModel):
    """A single retrieved context item that grounded the answer."""

    source_type: str
    # Function fields
    function_name: str | None = None
    file_path: str | None = None
    calls: str | None = None
    code: str | None = None
    # README fields
    section: str | None = None
    text: str | None = None
    readme_path: str | None = None
    # Commit fields
    commit_hash: str | None = None
    commit_message: str | None = None
    date: str | None = None
    author: str | None = None
    files_touched: str | None = None


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    answer: str
    sources: list[AskSourceResponse]
    question_type: str


@app.get("/healthz")
def health_check() -> dict[str, str]:
    """Simple readiness endpoint used to verify that the API is alive."""
    return {"status": "ok"}


@app.post("/analyze-repo", response_model=AnalyzeRepoResponse)
def analyze_repo(payload: AnalyzeRepoRequest) -> AnalyzeRepoResponse:
    """Clone a public GitHub repository and report the number of Python files found."""
    repo_url = payload.repo_url.strip()

    if not repo_url:
        raise HTTPException(status_code=400, detail="Repository URL cannot be empty.")

    parsed_repo = parse_github_url(repo_url)
    if parsed_repo is None:
        raise HTTPException(status_code=400, detail="Please provide a valid GitHub repository URL.")

    owner, repo_name = parsed_repo
    repo_slug = sanitize_repo_name(owner, repo_name)
    clone_root = get_clone_root()
    clone_root.mkdir(parents=True, exist_ok=True)
    clone_path = clone_root / repo_slug

    if clone_path.exists():
        shutil.rmtree(clone_path, onerror=remove_readonly_and_retry)

    try:
        Repo.clone_from(repo_url, str(clone_path), depth=1)
    except GitCommandError as exc:
        status_code, detail = classify_clone_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except Exception as exc:  # pragma: no cover - defensive path
        logger.exception("Unexpected failure while cloning repository %s", repo_url)
        raise HTTPException(status_code=500, detail="Failed to clone repository due to an unexpected error.") from exc

    file_count = count_python_files(clone_path)
    logger.info("Cloned %s into %s with %d Python files", repo_url, clone_path, file_count)
    return AnalyzeRepoResponse(
        repo_name=repo_slug,
        repo_url=repo_url,
        file_count=file_count,
        clone_path=str(clone_path),
    )


@app.get("/parse-repo/{repo_name}", response_model=ParseRepoResponse)
def parse_repo(repo_name: str) -> ParseRepoResponse:
    """Parse an already cloned repository and return function-call data by file."""
    repo_path = get_analyzed_repo_path(repo_name)
    parsed_data = parse_python_repo(repo_path)
    total_functions_found = sum(len(functions) for functions in parsed_data.values())
    return ParseRepoResponse(
        repo_name=repo_name,
        files_with_functions=len(parsed_data),
        total_functions_found=total_functions_found,
        parsed_data=parsed_data,
    )


@app.get("/repo-graph/{repo_name}", response_model=RepoGraphResponse)
def get_repo_graph(repo_name: str) -> RepoGraphResponse:
    """Build React Flow nodes and edges from an already cloned repository.

    The endpoint parses the cloned repo on demand. The response contains
    function nodes with file-path metadata and edges for calls where the
    target function is also defined inside the repository.
    """
    repo_path = get_analyzed_repo_path(repo_name)
    parsed_data = parse_python_repo(repo_path)
    graph = build_repo_graph(parsed_data)
    return RepoGraphResponse(repo_name=repo_name, nodes=graph["nodes"], edges=graph["edges"])


@app.post("/embed-repo/{repo_name}", response_model=EmbedRepoResponse)
def embed_repo(repo_name: str) -> EmbedRepoResponse:
    """Embed all parsed functions and git commits for an already-cloned repository.

    Requires the repository to have been cloned via POST /analyze-repo first.
    Runs the full embedding pipeline (sentence-transformers all-MiniLM-L6-v2)
    and stores vectors in a local ChromaDB instance at backend/chroma_db/.

    Returns a summary with:
    - ``functions_embedded``: total function documents upserted
    - ``readme_embedded``: total README section documents upserted
    - ``commits_embedded``: total commit message documents upserted
    - ``time_seconds``: wall-clock time for the full pipeline
    - ``chroma_db_path``: absolute path to the on-disk ChromaDB directory
    - ``functions_collection``: name of the ChromaDB collection for functions
    - ``readme_collection``: name of the ChromaDB collection for README sections
    - ``commits_collection``: name of the ChromaDB collection for commits

    The endpoint is idempotent — re-running it upserts (overwrites) existing
    embeddings for the same repository, so it is safe to call multiple times.
    """
    repo_path = get_analyzed_repo_path(repo_name)

    logger.info("Starting embedding pipeline for '%s'.", repo_name)
    parsed_data = parse_python_repo(repo_path)
    total_functions = sum(len(fns) for fns in parsed_data.values())
    if total_functions == 0:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Repository '{repo_name}' has been cloned but contains no parseable "
                "Python functions. Run /parse-repo first to verify it has content."
            ),
        )

    result = embed_repository(
        repo_name=repo_name,
        parsed_data=parsed_data,
        repo_path=repo_path,
    )
    return EmbedRepoResponse(repo_name=repo_name, **result)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Answer a natural-language question about a repository using RAG.

    Retrieves the most relevant function snippets and commit messages from the
    repository's ChromaDB embeddings, then generates a grounded answer via
    the Groq API (Llama 3.3 70B).

    Requires the repository to have been embedded via POST /embed-repo/{repo_name}.

    Args:
        payload: JSON body with ``repo_name`` and ``question`` fields.

    Returns:
        ``{ "answer": str, "sources": [...] }`` where each source item
        contains either function metadata (function_name, file_path, calls)
        or commit metadata (commit_hash, commit_message, date, author,
        files_touched).

    Raises:
        400: If the question is empty or blank.
        404: If the repository has not been embedded yet.
        500: If the Groq API call fails or the API key is not configured.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        result = answer_question(repo_name=payload.repo_name, question=question)
    except LookupError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("RAG pipeline failed for repo '%s'.", payload.repo_name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover — unexpected path
        logger.exception("Unexpected error in /ask for repo '%s'.", payload.repo_name)
        raise HTTPException(
            status_code=500, detail="An unexpected error occurred. Check server logs."
        ) from exc

    return AskResponse(
        answer=result.answer,
        question_type=result.question_type,
        sources=[
            AskSourceResponse(
                source_type=src.source_type,
                function_name=src.function_name,
                file_path=src.file_path,
                calls=src.calls,
                code=src.code,
                section=src.section,
                text=src.text,
                readme_path=src.readme_path,
                commit_hash=src.commit_hash,
                commit_message=src.commit_message,
                date=src.date,
                author=src.author,
                files_touched=src.files_touched,
            )
            for src in result.sources
        ],
    )


def parse_github_url(repo_url: str) -> tuple[str, str] | None:
    cleaned_url = repo_url.strip()
    patterns = [
        r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$",
        r"^https?://www\.github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$",
        r"^git@github\.com:([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)\.git$",
    ]

    for pattern in patterns:
        match = re.match(pattern, cleaned_url)
        if match:
            return match.group(1), match.group(2)

    return None


def sanitize_repo_name(owner: str, repo_name: str) -> str:
    return f"{owner}-{repo_name}".lower()


def count_python_files(repo_path: Path) -> int:
    return len([path for path in repo_path.rglob("*.py") if path.is_file()])


def get_clone_root() -> Path:
    """Return the directory where analyzed repositories are stored."""
    return Path(__file__).resolve().parent.parent / "storage" / "repos"


def get_analyzed_repo_path(repo_name: str) -> Path:
    """Return a cloned repository path or raise 404 if it has not been analyzed."""
    repo_path = get_clone_root() / repo_name
    if not repo_path.exists() or not repo_path.is_dir():
        raise HTTPException(status_code=404, detail=f"Repository '{repo_name}' has not been analyzed yet. Run /analyze-repo first.")
    return repo_path


def remove_readonly_and_retry(function: Any, path: str, _exc_info: Any) -> None:
    """Clear Windows read-only flags left by Git pack files, then retry delete."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


def classify_clone_error(exc: GitCommandError) -> tuple[int, str]:
    message = (exc.stderr or "") + (exc.stdout or "")
    lowered = message.lower()

    if "not found" in lowered or "repository not found" in lowered or "could not read from remote repository" in lowered:
        return 404, "The GitHub repository could not be found or may be private."
    if "authentication" in lowered or "access denied" in lowered or "permission denied" in lowered:
        return 403, "The repository is private or requires authentication."
    if "invalid" in lowered or "malformed" in lowered:
        return 400, "The provided repository URL is invalid."
    return 500, "The repository could not be cloned due to a Git error."
