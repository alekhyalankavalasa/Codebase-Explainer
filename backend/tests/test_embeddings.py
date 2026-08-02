"""Tests for backend/app/embeddings.py and POST /embed-repo/{repo_name}."""
from __future__ import annotations

import pytest
from pathlib import Path

from app import main as main_module
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


# ─── Unit tests: _safe_collection_name ───────────────────────────────────────


def test_safe_collection_name_basic() -> None:
    """Repo slugs with hyphens produce valid collection names."""
    from app.embeddings import _safe_collection_name

    name = _safe_collection_name("karpathy-micrograd", "functions")
    assert name == "karpathy-micrograd_functions"
    assert len(name) >= 3
    assert name[-1].isalnum() or name[-1] == "_"


def test_safe_collection_name_replaces_dots() -> None:
    """Dots in repo names are replaced with underscores."""
    from app.embeddings import _safe_collection_name

    name = _safe_collection_name("some.owner-some.repo", "commits")
    assert "." not in name


def test_safe_collection_name_truncates_long_names() -> None:
    """Very long repo names are truncated to ≤60 characters."""
    from app.embeddings import _safe_collection_name

    long_name = "a" * 100
    name = _safe_collection_name(long_name, "functions")
    assert len(name) <= 60


# ─── Unit tests: embed_functions (temp ChromaDB) ─────────────────────────────


def test_embed_functions_returns_correct_count(tmp_path: Path) -> None:
    """embed_functions upserts one document per parsed function."""
    import app.embeddings as emb_module

    original_dir = emb_module.CHROMA_DB_DIR
    emb_module.CHROMA_DB_DIR = tmp_path / "chroma_test"

    try:
        parsed_data = {
            "module.py": [
                {"function": "alpha", "calls": ["beta"]},
                {"function": "beta", "calls": []},
            ]
        }
        count = emb_module.embed_functions("test-repo", parsed_data)
        assert count == 2
    finally:
        emb_module.CHROMA_DB_DIR = original_dir


def test_embed_functions_is_idempotent(tmp_path: Path) -> None:
    """Calling embed_functions twice upserts without error; count stays the same."""
    import app.embeddings as emb_module

    original_dir = emb_module.CHROMA_DB_DIR
    emb_module.CHROMA_DB_DIR = tmp_path / "chroma_idempotent"

    try:
        parsed_data = {
            "mod.py": [{"function": "foo", "calls": ["bar"]}]
        }
        count1 = emb_module.embed_functions("test-repo2", parsed_data)
        count2 = emb_module.embed_functions("test-repo2", parsed_data)
        assert count1 == count2 == 1
    finally:
        emb_module.CHROMA_DB_DIR = original_dir


# ─── Unit tests: embed_commits (temp ChromaDB, no real git) ──────────────────


def test_find_readme_file_is_case_insensitive(tmp_path: Path) -> None:
    """README.md, README.rst, and README.txt are found case-insensitively."""
    import app.embeddings as emb_module

    readme_path = tmp_path / "ReadMe.MD"
    readme_path.write_text("# Sample\n", encoding="utf-8")

    assert emb_module._find_readme_file(tmp_path) == readme_path


def test_chunk_readme_text_uses_markdown_headers() -> None:
    """README chunks preserve section titles from markdown headers."""
    import app.embeddings as emb_module

    chunks = emb_module._chunk_readme_text(
        "# Project\nIntro text.\n\n## Install\npip install sample\n\n## Usage\nRun it."
    )

    assert [chunk["section"] for chunk in chunks] == ["Project", "Install", "Usage"]
    assert chunks[0]["text"].startswith("# Project")


def test_embed_commits_returns_zero_for_non_git_dir(tmp_path: Path) -> None:
    """embed_commits gracefully returns 0 when the path is not a git repo."""
    import app.embeddings as emb_module

    original_dir = emb_module.CHROMA_DB_DIR
    emb_module.CHROMA_DB_DIR = tmp_path / "chroma_commits"

    try:
        # tmp_path is not a git repository, so commits should be 0.
        count = emb_module.embed_commits("test-repo3", tmp_path)
        assert count == 0
    finally:
        emb_module.CHROMA_DB_DIR = original_dir


# ─── API tests: POST /embed-repo/{repo_name} ─────────────────────────────────


def test_embed_readme_returns_zero_when_absent(tmp_path: Path) -> None:
    """embed_readme gracefully returns 0 when the repo has no README."""
    import app.embeddings as emb_module

    original_dir = emb_module.CHROMA_DB_DIR
    emb_module.CHROMA_DB_DIR = tmp_path / "chroma_readme_absent"

    try:
        count = emb_module.embed_readme("test-repo4", tmp_path)
        assert count == 0
    finally:
        emb_module.CHROMA_DB_DIR = original_dir


def test_embed_repo_returns_404_when_repo_not_analyzed() -> None:
    """Endpoint returns 404 for a repo slug that has not been cloned."""
    response = client.post("/embed-repo/definitely-not-a-real-repo-xyz")
    assert response.status_code == 404
    assert "analyze-repo" in response.json()["detail"]


def test_embed_repo_runs_full_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Endpoint embeds functions and returns a valid summary dict."""
    import app.embeddings as emb_module

    # Redirect ChromaDB storage to tmp_path so this test is isolated.
    original_chroma_dir = emb_module.CHROMA_DB_DIR
    emb_module.CHROMA_DB_DIR = tmp_path / "chroma_api_test"

    clone_root = tmp_path / "repos"
    repo_path = clone_root / "owner-sample"
    repo_path.mkdir(parents=True)
    (repo_path / "module.py").write_text(
        "def alpha():\n    beta()\n\n\ndef beta():\n    return 1\n",
        encoding="utf-8",
    )
    (repo_path / "README.md").write_text(
        "# Sample\nProject overview.\n\n## Usage\nRun alpha and beta.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main_module, "get_clone_root", lambda: clone_root)

    try:
        response = client.post("/embed-repo/owner-sample")
        assert response.status_code == 200, response.text

        body = response.json()
        assert body["repo_name"] == "owner-sample"
        assert body["functions_embedded"] == 2
        assert body["readme_embedded"] == 2
        # No git history in tmp_path, so commits = 0.
        assert body["commits_embedded"] == 0
        assert body["time_seconds"] >= 0
        assert "functions_collection" in body
        assert "readme_collection" in body
        assert "commits_collection" in body
        assert "chroma_db_path" in body
    finally:
        emb_module.CHROMA_DB_DIR = original_chroma_dir
