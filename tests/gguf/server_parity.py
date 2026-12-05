"""Greedy tokens from patched llama-server (via the tool's GGUFServer) vs loopdump (llama.cpp API).
usage: python server_parity.py LOOP_GGUF LOOPDUMP LLAMA_BIN_DIR [np] [PLAIN_GGUF LOOP_ONLY_GGUF]
With the last two: the server runs PLAIN_GGUF + --shard LOOP_ONLY_GGUF and must match loopdump on LOOP_GGUF."""
import json, os, subprocess, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from looped_qwen4_mlx.gguf_runner import GGUFServer

gguf, loopdump, bindir = sys.argv[1:4]
np_ = int(sys.argv[4]) if len(sys.argv) > 4 else 1
plain, shard = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else (gguf, None)
prompt = [1, 2, 3, 120, 130]
steps = 8
ok = True
for T in (1, 2, 3):
    env = dict(os.environ, LD_LIBRARY_PATH=bindir)
    ref = subprocess.run([loopdump, gguf, str(T), "cached", str(steps), ",".join(map(str, prompt)), "/tmp/_ld.bin"],
                         capture_output=True, text=True, env=env, timeout=120).stdout.strip().split(",")
    ref = [int(x) for x in ref if x]
    srv = GGUFServer(plain, T, None, ctx=512, llama_dir=bindir, parallel=np_, shard=shard).start()
    try:
        outs = []
        for _ in range(2):  # twice: second run hits the prompt cache / slot reuse
            body = json.dumps({"prompt": prompt, "n_predict": len(ref), "temperature": 0, "top_k": 1,
                               "return_tokens": True, "cache_prompt": True}).encode()
            req = urllib.request.Request(f"http://{srv.host}:{srv.port}/completion", body, {"Content-Type": "application/json"})
            outs.append(json.load(urllib.request.urlopen(req, timeout=60))["tokens"])
    finally:
        srv.stop()
    same = all(o == ref for o in outs)
    ok &= same
    print(f"T={T} np={np_} shard={bool(shard)} loopdump={ref} server={outs[0]} repeat_same={outs[0]==outs[1]} -> {'OK' if same else 'DIFF'}")
print("ALL OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
