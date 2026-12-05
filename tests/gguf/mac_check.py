"""Mac check for the GGUF engine on the real Qwen4-35B-A3B (job lq4-03).

  python mac_check.py --plain ORIG.gguf (--shard LOOP_ONLY.gguf | --looped LOOPED.gguf) --patched BIN_DIR
                      [--stock BIN_DIR] --out results.json
With --shard the looped runs are ORIG.gguf + llama-server --shard LOOP_ONLY.gguf (the default way to use it).

Checks (all greedy, temperature 0):
  1. exact:  looped file at 1 pass == original file, same patched build (tokens and top-5 logprobs)
  2. stock:  patched build == stock llama.cpp on the original file (tokens; info only, builds differ)
  3. probes: easy questions answered correctly at 1 / 2 / 2 (LoopCD 0) / 3 passes (defaults: LoopCD 0.20 at 2, 0.15 at 3)
  4. speed:  prefill + decode tok/s and memory for the same four settings
  5. users:  -np 2, two prompts at once vs each alone, at 1 and 2 passes (info only: llama.cpp batching
             changes rounding even for the plain model; on the tiny CPU model plain and looped both drift)
  6. front:  `looped-qwen4 generate` on the looped file at 2 passes
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from looped_qwen4_mlx.gguf_runner import GGUFServer  # noqa: E402

PROMPTS = [  # raw-text prompts for the token checks (no chat template, no thinking)
    "The three primary colours are",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Athens is the capital of Greece. Its most famous ancient building is",
]
PROBES = [  # chat probes: (question, regex the final answer must match)
    ("What is 17 * 23? Answer with just the number.", r"\b391\b"),
    ("What is the capital of Australia? One word.", r"Canberra"),
    ("Write a Python function is_even(n) that returns True for even numbers. Code only.", r"%\s*2"),
    ("If a train leaves at 14:20 and the trip takes 2 h 55 min, when does it arrive? Answer HH:MM.", r"17:15"),
]
LONG = ("Summarise the following notes in three bullet points.\n\n"
        + " ".join(f"Note {i}: the team checked item {i}, found it in order, and moved on to the next one." for i in range(40)))


def post(srv, path, body, timeout=900):
    req = urllib.request.Request(f"http://{srv.host}:{srv.port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def complete(srv, prompt, n=48, probs=5):
    r = post(srv, "/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1,
                                  "n_probs": probs, "return_tokens": True, "cache_prompt": False})
    top = [[(p.get("id"), round(p.get("logprob", p.get("prob", 0)), 4)) for p in t.get("top_logprobs", t.get("probs", []))]
           for t in r.get("completion_probabilities", [])]
    return r["tokens"], top


class RSS(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.peak = 0; self.stop = False
    def run(self):
        while not self.stop:
            try:
                kb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True).stdout.strip() or 0)
                self.peak = max(self.peak, kb)
            except Exception:
                pass
            time.sleep(0.5)


def buffers(log_path):
    t = open(log_path, errors="replace").read()
    out = {}
    for name, rx in [("model_MiB", r"(?:Metal|MTL\d*)_Mapped model buffer size =\s*([\d.]+) MiB"),
                     ("kv_MiB", r"KV buffer size =\s*([\d.]+) MiB"),
                     ("recurrent_MiB", r"(?:RS|recurrent)[^=\n]*buffer size =\s*([\d.]+) MiB"),
                     ("compute_MiB", r"(?:Metal|MTL\d*) compute buffer size =\s*([\d.]+) MiB")]:
        v = [float(x) for x in re.findall(rx, t)]
        out[name] = round(sum(v), 1) if v else None
    m = re.search(r"qwen4exp loop: [^\n]*", t)
    out["loop_line"] = m.group(0) if m else None
    return out


def start(gguf, passes, omega, bindir, ctx=8192, np_=1, tag=""):
    shard = None
    if gguf == "LOOPED":
        gguf, shard = (A.plain, A.shard) if A.shard else (A.looped, None)
    s = GGUFServer(gguf, passes, omega, ctx=ctx, parallel=np_, llama_dir=bindir, shard=shard,
                   log_path=os.path.join(A.logs, f"server-{tag}.log"))
    s.start()
    return s


ap = argparse.ArgumentParser()
ap.add_argument("--plain", required=True); ap.add_argument("--looped", default=None)
ap.add_argument("--shard", default=None)
ap.add_argument("--patched", required=True); ap.add_argument("--stock", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--logs", default=".")
A = ap.parse_args()
assert A.looped or A.shard, "give --shard or --looped"
os.makedirs(A.logs, exist_ok=True)
res = {"plain": A.plain, "looped": A.looped, "shard": A.shard, "started": time.strftime("%F %T")}
fail = []

def save():
    res["fail"] = fail; res["ok"] = not fail
    json.dump(res, open(A.out, "w"), indent=1)

# 1 + 2: token checks
runs = {}
for tag, gguf, passes, bindir in [("plain-patched", A.plain, 1, A.patched), ("looped-t1", "LOOPED", 1, A.patched)] + \
        ([("plain-stock", A.plain, 1, A.stock)] if A.stock else []):
    s = start(gguf, passes, None, bindir, tag=tag)
    try:
        runs[tag] = [complete(s, p) for p in PROMPTS]
    finally:
        s.stop()
    print(f"[{tag}] done", flush=True)
same_tok = all(a[0] == b[0] for a, b in zip(runs["plain-patched"], runs["looped-t1"]))
same_top = all(a[1] == b[1] for a, b in zip(runs["plain-patched"], runs["looped-t1"]))
res["exact_t1"] = {"tokens_same": same_tok, "top5_same": same_top}
if not (same_tok and same_top): fail.append("looped file at 1 pass differs from the original file")
if A.stock:
    st = [a[0] == b[0] for a, b in zip(runs["plain-patched"], runs["plain-stock"])]
    res["stock_vs_patched_tokens_same"] = st
print("exact:", res["exact_t1"], "stock:", res.get("stock_vs_patched_tokens_same"), flush=True)
save()

# 3 + 4 + 6: per pass count
res["passes"] = {}
for passes, omega in [(1, None), (2, None), (2, 0.0), (3, None)]:  # None = loop file default (0.20 at 2, 0.15 at 3)
    tag = f"t{passes}" + ("" if omega is None else f"-cd{omega:g}")
    s = start("LOOPED", passes, omega, A.patched, tag=tag)
    rss = RSS(s.proc.pid); rss.start()
    row = {"omega": omega}
    try:
        probes = []
        for q, rx in PROBES:
            r = post(s, "/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 3072,
                                                 "temperature": 0})
            msg = r["choices"][0]["message"]; c = msg.get("content") or ""
            probes.append({"q": q, "ok": bool(re.search(rx, c)), "answer": c[-200:],
                           "think_chars": len(msg.get("reasoning_content") or ""),
                           "tokens": r["usage"]["completion_tokens"], "finish": r["choices"][0]["finish_reason"]})
        row["probes"] = probes
        row["probes_ok"] = sum(p["ok"] for p in probes)
        speeds = []
        for _ in range(2):
            r = post(s, "/completion", {"prompt": LONG, "n_predict": 256, "temperature": 0, "ignore_eos": True,
                                        "cache_prompt": False})
            t = r["timings"]
            speeds.append({"prompt_n": t["prompt_n"], "prefill_tps": round(t["prompt_per_second"], 1),
                           "decode_tps": round(t["predicted_per_second"], 1)})
        row["speed"] = speeds
    finally:
        rss.stop = True; time.sleep(0.6); s.stop()
    row["peak_rss_GB"] = round(rss.peak / 1048576, 2)
    row["buffers"] = buffers(s.log_path)
    res["passes"][tag] = row
    print(tag, "probes", row["probes_ok"], "/", len(PROBES), "speed", speeds[-1], "rss", row["peak_rss_GB"], flush=True)
    if row["probes_ok"] < len(PROBES) - 1: fail.append(f"{tag}: only {row['probes_ok']}/{len(PROBES)} probes right")
    save()

# 5: two users at once (-np 2), 1 pass as the reference for Metal batching, then 2 passes
res["two_users_same_as_alone"] = {}
for passes in (1, 2):
    s = start("LOOPED", passes, 0.0, A.patched, ctx=8192, np_=2, tag=f"t{passes}-np2")
    try:
        alone = [complete(s, p, n=48, probs=0)[0] for p in PROMPTS[:2]]
        both = [None, None]
        def go(i): both[i] = complete(s, PROMPTS[i], n=48, probs=0)[0]
        th = [threading.Thread(target=go, args=(i,)) for i in range(2)]
        [t.start() for t in th]; [t.join() for t in th]
    finally:
        s.stop()
    res["two_users_same_as_alone"][f"t{passes}"] = [
        None if a == b else next(k for k, (x, y) in enumerate(zip(a, b)) if x != y) for a, b in zip(alone, both)]
print("two users (None = same, else first differing token):", res["two_users_same_as_alone"], flush=True)
save()

# 6: the front end
env = dict(os.environ, LOOPED_QWEN4_LLAMA_DIR=A.patched)
front = [A.plain, "--loop-file", A.shard] if A.shard else [A.looped]
p = subprocess.run([sys.executable, "-m", "looped_qwen4_mlx.cli", "generate", "--model", *front, "--passes", "2",
                    "--prompt", "Name three Greek islands.", "--max-tokens", "400", "--ctx", "4096"],
                   capture_output=True, text=True, env=env, timeout=900,
                   cwd=os.path.join(os.path.dirname(__file__), "..", ".."))
res["front"] = {"rc": p.returncode, "out_tail": (p.stdout + p.stderr)[-600:]}
if p.returncode != 0: fail.append("looped-qwen4 generate failed")
res["finished"] = time.strftime("%F %T")
save()
print("RESULT", "ALL PASS" if not fail else "FAIL: " + "; ".join(fail), flush=True)
sys.exit(0 if not fail else 1)
