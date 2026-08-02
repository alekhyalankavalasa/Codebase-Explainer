from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from typing import Any

from git import Repo

try:
    import chromadb  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    chromadb = None

logger = logging.getLogger("codebase_explainer")


def parse_repo_functions(repo_path: Path) -> list[dict[str, Any]]:
    """Parse all Python files in a cloned repository and return function metadata."""
    parser = create_python_parser()
    function_records: list[dict[str, Any]] = []

    for file_path in sorted(repo_path.rglob("*.py")):
        if not file_path.is_file():
            continue

        source = file_path.read_text(encoding="utf-8")
        tree = parser.parse(bytes(source, "utf-8"))
        relative_path = file_path.relative_to(repo_path).as_posix()

        for function_node in iter_function_definitions(tree):
            function_name = extract_function_name(function_node)
            if not function_name:
                continue

            function_records.append(
                {
                    "function_name": function_name,
                    "file_path": relative_path,
                    "line_number": getattr(function_node, "lineno", 1),
                    "code_snippet": extract_node_text(function_node, source),
                    "calls": collect_function_calls(function_node),
                }
            )

    return function_records


def build_repo_graph(functions: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert parsed function records into a react-flow-friendly node/edge graph."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    function_keys = [build_function_key(function) for function in functions]
    function_lookup: dict[str, dict[str, Any]] = {key: function for key, function in zip(function_keys, functions, strict=False)}

    for index, function in enumerate(functions):
        key = function_keys[index]
        nodes.append(
            {
                "id": key,
                "type": "default",
                "position": {"x": (index % 4) * 220, "y": (index // 4) * 140},
                "data": {"label": f"{function['function_name']}\n{function['file_path']}"},
            }
        )

    for index, function in enumerate(functions):
        source_key = function_keys[index]
        for call_name in function.get("calls", []):
            target_key = find_matching_function_key(call_name, function_lookup, source_key)
            if not target_key:
                continue
            edges.append(
                {
                    "id": f"{source_key}-{target_key}",
                    "source": source_key,
                    "target": target_key,
                    "animated": True,
                    "label": call_name,
                }
            )

    return {"nodes": nodes, "edges": edges}


def embed_repo_context(repo_path: Path, repo_name: str, functions: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a local ChromaDB collection for repo functions and git commit messages."""
    if chromadb is None:
        return {"collection_name": sanitize_collection_name(repo_name), "documents_added": 0, "warning": "chromadb not available"}

    chroma_path = Path(os.getenv("CHROMA_DB_PATH", "./storage/chroma_db"))
    chroma_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection_name = sanitize_collection_name(repo_name)
    collection = client.get_or_create_collection(name=collection_name)

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    for function in functions:
        document = f"Function {function['function_name']} in {function['file_path']}\n{function['code_snippet']}"
        documents.append(document)
        metadatas.append(
            {
                "type": "function",
                "repo_name": repo_name,
                "function_name": function["function_name"],
                "file_path": function["file_path"],
            }
        )
        ids.append(f"{collection_name}:function:{function['function_name']}:{function['file_path']}")

    try:
        git_repo = Repo(repo_path)
        for commit in list(git_repo.iter_commits())[:50]:
            if not commit.summary:
                continue
            documents.append(commit.summary)
            metadatas.append(
                {
                    "type": "commit",
                    "repo_name": repo_name,
                    "message": commit.summary,
                    "files": ",".join([item['path'] for item in commit.stats.files]),
                }
            )
            ids.append(f"{collection_name}:commit:{commit.hexsha[:12]}")
    except Exception as exc:  # pragma: no cover - defensive path
        logger.warning("Unable to read git history for %s: %s", repo_path, exc)

    if documents:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)

    return {"collection_name": collection_name, "documents_added": len(documents)}


def query_repo_context(repo_name: str, question: str, top_k: int = 5) -> dict[str, Any]:
    """Retrieve the most relevant repository context from the local ChromaDB collection."""
    if chromadb is None:
        return {"documents": [], "metadatas": [], "ids": []}

    chroma_path = Path(os.getenv("CHROMA_DB_PATH", "./storage/chroma_db"))
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection_name = sanitize_collection_name(repo_name)
    collection = client.get_collection(name=collection_name)
    results = collection.query(query_texts=[question], n_results=top_k)

    return {
        "documents": results.get("documents", [[]])[0],
        "metadatas": results.get("metadatas", [[]])[0],
        "ids": results.get("ids", [[]])[0],
    }


class PythonParser:
    def parse(self, source: bytes) -> ast.Module:
        return ast.parse(source.decode("utf-8"))


def create_python_parser() -> PythonParser:
    return PythonParser()


def iter_function_definitions(node: Any) -> list[Any]:
    matches: list[Any] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        matches.append(node)
    for child in ast.iter_child_nodes(node):
        matches.extend(iter_function_definitions(child))
    return matches


def extract_function_name(function_node: Any) -> str | None:
    if isinstance(function_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return function_node.name
    return None


def extract_node_text(node: Any, source: str) -> str:
    return ast.get_source_segment(source, node) or ""


def collect_function_calls(function_node: Any) -> list[str]:
    calls: list[str] = []
    for call_node in ast.walk(function_node):
        if not isinstance(call_node, ast.Call):
            continue
        call_name = extract_call_name(call_node)
        if not call_name:
            continue
        if call_name in {"print", "len", "range", "open", "str", "int", "float", "list", "dict", "set", "tuple", "isinstance", "super", "enumerate", "zip"}:
            continue
        calls.append(call_name)
    return sorted(set(calls))


def extract_call_name(call_node: Any) -> str | None:
    if isinstance(call_node.func, ast.Name):
        return call_node.func.id
    if isinstance(call_node.func, ast.Attribute):
        return call_node.func.attr
    return None


def build_function_key(function: dict[str, Any]) -> str:
    return f"{function['file_path']}::{function['function_name']}"


def sanitize_collection_name(repo_name: str) -> str:
    return repo_name.replace("/", "-").replace(".", "-").lower()


def find_matching_function_key(call_name: str, function_lookup: dict[str, dict[str, Any]], source_key: str) -> str | None:
    for candidate_key, candidate_function in function_lookup.items():
        if candidate_key == source_key:
            continue
        if candidate_function.get("function_name") == call_name:
            return candidate_key
    return None
