from pathlib import Path

from app.code_parser import build_repo_graph, parse_python_file, parse_python_repo


def test_parse_python_file_extracts_functions_and_calls(tmp_path: Path) -> None:
    source_file = tmp_path / "auth.py"
    source_file.write_text(
        "def login():\n"
        "    validate_password()\n"
        "    db_query()\n\n"
        "def helper():\n"
        "    format_user()\n",
        encoding="utf-8",
    )

    parsed_functions = parse_python_file(source_file)

    assert parsed_functions == [
        {
            "function": "login",
            "calls": ["validate_password", "db_query"],
            "code": "def login():\n    validate_password()\n    db_query()",
        },
        {
            "function": "helper",
            "calls": ["format_user"],
            "code": "def helper():\n    format_user()",
        },
    ]


def test_parse_python_repo_skips_files_with_syntax_errors(tmp_path: Path) -> None:
    repo_path = tmp_path / "sample_repo"
    repo_path.mkdir()
    (repo_path / "good.py").write_text("def alpha():\n    beta()\n", encoding="utf-8")
    (repo_path / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

    parsed_repo = parse_python_repo(repo_path)

    assert parsed_repo == {
        "good.py": [
            {
                "function": "alpha",
                "calls": ["beta"],
                "code": "def alpha():\n    beta()",
            }
        ]
    }


def test_build_repo_graph_creates_internal_call_edges_only() -> None:
    parsed_data = {
        "module.py": [
            {"function": "alpha", "calls": ["beta", "external_call"]},
            {"function": "beta", "calls": []},
        ]
    }

    graph = build_repo_graph(parsed_data)

    assert len(graph["nodes"]) == 2
    assert graph["nodes"][0]["data"] == {
        "label": "alpha",
        "function": "alpha",
        "file_path": "module.py",
    }
    assert graph["nodes"][0]["position"] == {"x": 0, "y": 0}
    assert graph["edges"] == [
        {
            "id": "module.py::alpha::0->module.py::beta::1:beta",
            "source": "module.py::alpha::0",
            "target": "module.py::beta::1",
            "label": "beta",
        }
    ]
