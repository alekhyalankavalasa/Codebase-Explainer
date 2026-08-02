"""Live test: call POST /embed-repo/karpathy-micrograd against the running uvicorn server."""
import httpx
import time
import json

BASE = "http://localhost:8000"
REPO = "karpathy-micrograd"

print(f"POST /embed-repo/{REPO} ...")
t0 = time.time()
try:
    r = httpx.post(f"{BASE}/embed-repo/{REPO}", timeout=300.0)
    elapsed = time.time() - t0
    print(f"Status: {r.status_code}  ({elapsed:.1f}s)")
    if r.status_code == 200:
        print(json.dumps(r.json(), indent=2))
    else:
        print("Error:", r.text)
except Exception as exc:
    print(f"Exception: {exc}")
