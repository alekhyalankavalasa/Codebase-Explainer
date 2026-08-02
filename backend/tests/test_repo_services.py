from pathlib import Path

from app.repo_services import build_repo_graph, parse_repo_functions


def test_parse_repo_functions_extracts_functions_and_calls(tmp_path: Path) -> None:
    repo_path = tmp_path / "sample_repo"
    repo_path.mkdir()
    (repo_path / "module.py").write_text(
        "def alpha():\n    beta()\n\n\ndef beta():\n    return 1\n",
        encoding="utf-8",
    )

    functions = parse_repo_functions(repo_path)

    assert len(functions) == 2
    assert functions[0]["function_name"] == "alpha"
    assert functions[0]["calls"] == ["beta"]


def test_build_repo_graph_creates_nodes_and_edges(tmp_path: Path) -> None:
    repo_path = tmp_path / "sample_repo"
    repo_path.mkdir()
    (repo_path / "module.py").write_text(
        "def alpha():\n    beta()\n\n\ndef beta():\n    return 1\n",
        encoding="utf-8",
    )

    functions = parse_repo_functions(repo_path)
    graph = build_repo_graph(functions)

    assert graph["nodes"]
    assert any(edge["source"] != edge["target"] for edge in graph["edges"])
