from app.code_parser import parse_python_repo, build_repo_graph
from pathlib import Path

print("Parsing repo...")
parsed_data = parse_python_repo(Path('storage/repos/tiangolo-fastapi'))

total_funcs = sum(len(f) for f in parsed_data.values())
print(f"Total functions parsed: {total_funcs}")

print("Building graph...")
graph = build_repo_graph(parsed_data)
print(f"Nodes: {len(graph['nodes'])}, Edges: {len(graph['edges'])}")
