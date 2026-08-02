import httpx
import time

start = time.time()
try:
    print("Fetching /repo-graph/tiangolo-fastapi ...")
    r = httpx.get('http://localhost:8000/repo-graph/tiangolo-fastapi', timeout=60.0)
    print(f"Status Code: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        print(f"Nodes: {len(data['nodes'])}, Edges: {len(data['edges'])}")
    else:
        print(f"Error: {r.text}")
except Exception as e:
    print(f"Exception: {e}")
print(f"Took {time.time() - start:.2f} seconds")
