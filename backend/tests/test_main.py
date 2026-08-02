from fastapi.testclient import TestClient
from pathlib import Path

from app import main as main_module
from app.main import app

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_repo_rejects_invalid_url() -> None:
    response = client.post(
        "/analyze-repo",
        json={"repo_url": "https://example.com/not-a-github-repo"},
    )

    assert response.status_code == 400
    assert "valid GitHub repository URL" in response.json()["detail"]


def test_parse_repo_returns_404_when_repo_has_not_been_analyzed() -> None:
    response = client.get("/parse-repo/missing-repo")

    assert response.status_code == 404
    assert "analyze-repo" in response.json()["detail"]


def test_parse_repo_returns_function_call_data(tmp_path: Path, monkeypatch) -> None:
    clone_root = tmp_path / "repos"
    repo_path = clone_root / "owner-sample"
    repo_path.mkdir(parents=True)
    (repo_path / "module.py").write_text("def alpha():\n    beta()\n", encoding="utf-8")
    monkeypatch.setattr(main_module, "get_clone_root", lambda: clone_root)

    response = client.get("/parse-repo/owner-sample")

    assert response.status_code == 200
    assert response.json() == {
        "repo_name": "owner-sample",
        "files_with_functions": 1,
        "total_functions_found": 1,
        "parsed_data": {"module.py": [{"function": "alpha", "calls": ["beta"]}]},
    }


def test_repo_graph_returns_react_flow_nodes_and_edges(tmp_path: Path, monkeypatch) -> None:
    clone_root = tmp_path / "repos"
    repo_path = clone_root / "owner-sample"
    repo_path.mkdir(parents=True)
    (repo_path / "module.py").write_text(
        "def alpha():\n    beta()\n    external_call()\n\n\ndef beta():\n    return 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main_module, "get_clone_root", lambda: clone_root)

    response = client.get("/repo-graph/owner-sample")

    assert response.status_code == 200
    assert response.json() == {
        "repo_name": "owner-sample",
        "nodes": [
            {
                "id": "module.py::alpha::0",
                "data": {"label": "alpha", "function": "alpha", "file_path": "module.py"},
                "position": {"x": 0, "y": 0},
            },
            {
                "id": "module.py::beta::1",
                "data": {"label": "beta", "function": "beta", "file_path": "module.py"},
                "position": {"x": 240, "y": 0},
            },
        ],
        "edges": [
            {
                "id": "module.py::alpha::0->module.py::beta::1:beta",
                "source": "module.py::alpha::0",
                "target": "module.py::beta::1",
                "label": "beta",
            }
        ],
    }


def test_repo_graph_returns_404_when_repo_has_not_been_analyzed() -> None:
    response = client.get("/repo-graph/missing-repo")

    assert response.status_code == 404
    assert "analyze-repo" in response.json()["detail"]
