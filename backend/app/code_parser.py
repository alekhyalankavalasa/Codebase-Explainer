from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, TypedDict

import tree_sitter_python
from tree_sitter import Language, Node, Parser

logger = logging.getLogger("codebase_explainer")

PYTHON_LANGUAGE = Language(tree_sitter_python.language())


class ParsedFunction(TypedDict):
    function: str
    calls: list[str]
    code: str


class GraphPosition(TypedDict):
    x: int
    y: int


class GraphNodeData(TypedDict):
    label: str
    function: str
    file_path: str


class GraphNode(TypedDict):
    id: str
    data: GraphNodeData
    position: GraphPosition


class GraphEdge(TypedDict):
    id: str
    source: str
    target: str
    label: str


class RepoGraph(TypedDict):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class CodeParseError(Exception):
    """Raised when tree-sitter cannot parse a Python file cleanly."""


def create_python_parser() -> Parser:
    """Create a tree-sitter parser configured for Python source code."""
    return Parser(PYTHON_LANGUAGE)


def parse_python_file(file_path: Path) -> list[ParsedFunction]:
    """Parse one Python file and return each function with the calls made in its body."""
    source_bytes = file_path.read_bytes()
    source_bytes.decode("utf-8")

    parser = create_python_parser()
    tree = parser.parse(source_bytes)
    if tree.root_node.has_error:
        raise CodeParseError(f"tree-sitter reported syntax errors in {file_path}")

    parsed_functions: list[ParsedFunction] = []
    for function_node in iter_function_definitions(tree.root_node):
        function_name_node = function_node.child_by_field_name("name")
        if function_name_node is None:
            continue

        parsed_functions.append(
            {
                "function": node_text(function_name_node, source_bytes),
                "calls": collect_function_calls(function_node, source_bytes),
                "code": node_text(function_node, source_bytes),
            }
        )

    return parsed_functions


def parse_python_repo(repo_path: Path) -> dict[str, list[ParsedFunction]]:
    """Parse every Python file in a repository and key function-call data by file path."""
    parsed_files: dict[str, list[ParsedFunction]] = {}

    for file_path in sorted(repo_path.rglob("*.py")):
        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(repo_path).as_posix()
        try:
            parsed_functions = parse_python_file(file_path)
        except (CodeParseError, OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping %s because it could not be parsed: %s", file_path, exc)
            continue

        if parsed_functions:
            parsed_files[relative_path] = parsed_functions

    return parsed_files


def build_repo_graph(parsed_data: dict[str, list[ParsedFunction]]) -> RepoGraph:
    """Convert parsed functions into React Flow nodes and internal-call edges.

    Each node represents one function and includes a unique id, display label,
    source file path metadata, and a simple grid position. Each edge represents
    one call from a source function to another function defined in the repo.
    Calls to names that are not defined in the repo are excluded as external calls.
    """
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    function_nodes: list[tuple[str, ParsedFunction]] = []
    function_name_lookup: dict[str, list[str]] = {}

    function_index = 0
    for file_path, functions in parsed_data.items():
        for local_index, parsed_function in enumerate(functions):
            function_name = parsed_function["function"]
            node_id = build_function_node_id(file_path, function_name, local_index)
            nodes.append(
                {
                    "id": node_id,
                    "data": {
                        "label": function_name,
                        "function": function_name,
                        "file_path": file_path,
                    },
                    "position": {
                        "x": (function_index % 6) * 240,
                        "y": (function_index // 6) * 140,
                    },
                }
            )
            function_nodes.append((node_id, parsed_function))
            function_name_lookup.setdefault(function_name, []).append(node_id)
            function_index += 1

    seen_edges: set[tuple[str, str, str]] = set()
    for source_id, parsed_function in function_nodes:
        for call_name in parsed_function["calls"]:
            for target_id in function_name_lookup.get(call_name, []):
                edge_key = (source_id, target_id, call_name)
                if edge_key in seen_edges:
                    continue

                seen_edges.add(edge_key)
                edges.append(
                    {
                        "id": f"{source_id}->{target_id}:{call_name}",
                        "source": source_id,
                        "target": target_id,
                        "label": call_name,
                    }
                )

    return {"nodes": nodes, "edges": edges}


def build_function_node_id(file_path: str, function_name: str, local_index: int) -> str:
    """Build a stable React Flow node id from file path, function name, and file-local index."""
    return f"{file_path}::{function_name}::{local_index}"


def iter_function_definitions(node: Node) -> Iterator[Node]:
    """Yield every function definition node below the provided syntax-tree node."""
    if node.type == "function_definition":
        yield node

    for child in node.named_children:
        yield from iter_function_definitions(child)


def collect_function_calls(function_node: Node, source_bytes: bytes) -> list[str]:
    """Return unique function call names found inside a function body in source order."""
    body_node = function_node.child_by_field_name("body")
    if body_node is None:
        return []

    calls: list[str] = []
    seen: set[str] = set()
    for call_node in iter_call_nodes(body_node):
        callable_node = call_node.child_by_field_name("function")
        if callable_node is None:
            continue

        call_name = extract_call_name(callable_node, source_bytes)
        if not call_name or call_name in seen:
            continue

        seen.add(call_name)
        calls.append(call_name)

    return calls


def iter_call_nodes(node: Node) -> Iterator[Node]:
    """Yield call nodes while skipping nested function bodies."""
    if node.type == "function_definition":
        return

    if node.type == "call":
        yield node

    for child in node.named_children:
        yield from iter_call_nodes(child)


def extract_call_name(node: Node, source_bytes: bytes) -> str | None:
    """Extract the user-facing function name from a call target node."""
    if node.type == "identifier":
        return node_text(node, source_bytes)

    if node.type == "attribute":
        attribute_node = node.child_by_field_name("attribute")
        if attribute_node is not None:
            return node_text(attribute_node, source_bytes)

    if node.type in {"call", "subscript"}:
        nested_function = node.child_by_field_name("function")
        if nested_function is None:
            nested_function = node.child_by_field_name("value")
        if nested_function is not None:
            return extract_call_name(nested_function, source_bytes)

    return None


def node_text(node: Node, source_bytes: bytes) -> str:
    """Decode the source text represented by a tree-sitter node."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8").replace("\r\n", "\n")
