"""Two different prompts at once on -np 2 must give the same greedy tokens as each alone (per pass count).
usage: python concurrent.py LOOP_GGUF LLAMA_BIN_DIR"""
import json, os, sys, threading, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from looped_qwen4_mlx.gguf_runner import GGUFServer
gguf, bindir = sys.argv[1:3]
P = [[1, 2, 3, 120, 130], [7, 8, 9, 10, 11, 12, 13, 200, 300, 301, 302]]
def ask(srv, p, out, i):
    body = json.dumps({"prompt": p, "n_predict": 24, "temperature": 0, "top_k": 1, "return_tokens": True,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://{srv.host}:{srv.port}/completion", body, {"Content-Type": "application/json"})
    out[i] = json.load(urllib.request.urlopen(req, timeout=120))["tokens"]
ok = True
for T in (1, 2, 3):
    srv = GGUFServer(gguf, T, 0.0, ctx=1024, llama_dir=bindir, parallel=2).start()
    try:
        alone = [None, None]
        for i, p in enumerate(P): ask(srv, p, alone, i)
        both = [None, None]
        th = [threading.Thread(target=ask, args=(srv, p, both, i)) for i, p in enumerate(P)]
        [t.start() for t in th]; [t.join() for t in th]
    finally:
        srv.stop()
    same = alone == both
    ok &= same
    print(f"T={T} alone==together: {same}")
print("ALL OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
