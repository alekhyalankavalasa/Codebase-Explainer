import time
from pathlib import Path
from app.code_parser import parse_python_repo, build_repo_graph
from app.main import app
from fastapi.testclient import TestClient

repo_path = Path('storage/repos/tiangolo-fastapi')

t0 = time.time()
parsed_data = parse_python_repo(repo_path)
t_parse = time.time() - t0
print(f"parse_python_repo took: {t_parse:.2f}s, files: {len(parsed_data)}, total funcs: {sum(len(f) for f in parsed_data.values())}")

t0 = time.time()
graph = build_repo_graph(parsed_data)
t_graph = time.time() - t0
print(f"build_repo_graph took: {t_graph:.2f}s, nodes: {len(graph['nodes'])}, edges: {len(graph['edges'])}")

client = TestClient(app)
t0 = time.time()
res_parse = client.get('/parse-repo/tiangolo-fastapi')
t_api_parse = time.time() - t0
print(f"GET /parse-repo status: {res_parse.status_code}, time: {t_api_parse:.2f}s, size: {len(res_parse.content) / 1024 / 1024:.2f} MB")

t0 = time.time()
res_graph = client.get('/repo-graph/tiangolo-fastapi')
t_api_graph = time.time() - t0
print(f"GET /repo-graph status: {res_graph.status_code}, time: {t_api_graph:.2f}s, size: {len(res_graph.content) / 1024 / 1024:.2f} MB")
