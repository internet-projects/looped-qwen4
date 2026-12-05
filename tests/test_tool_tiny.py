"""Tiny-model tests for the CLI/server engine (no download, CPU ok)."""
import json, sys, threading, tempfile, urllib.request, urllib.error
from pathlib import Path
import mlx.core as mx
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from tiny_model import tiny
import looped_qwen4_mlx.engine as E
from looped_qwen4_mlx.engine import LoopedQwen4, GenConfig
from looped_qwen4_mlx.server import make_server

HC, H, CS, CE, MIX = 4, 64, 4, 8, [5, 7]
OPEN, CLOSE, EOS = 10, 11, 7

def make_bundle(d, T, scale=0.3):
    d.mkdir(parents=True); mx.random.seed(1); r = 8; w = {}
    n = lambda *s: scale * mx.random.normal(s)
    w["workspace_entry.norm_s.weight"] = n(HC, H); w["workspace_entry.norm_a.weight"] = n(HC, H)
    w["workspace_entry.entry_a_t"] = n(2*HC*H, r).astype(mx.bfloat16); w["workspace_entry.entry_b_t"] = n(r, HC*H).astype(mx.bfloat16)
    for p in range(1, T):
        gm = n(HC, H)
        w[f"pass.{p}.workspace_entry.gs_tanh"] = mx.tanh(n(HC, H))
        w[f"pass.{p}.workspace_entry.gm"] = gm; w[f"pass.{p}.workspace_entry.gm_tanh"] = mx.tanh(gm)
    for lid in MIX:
        w[f"mixer.{lid}.norm.weight"] = n(HC, H); w[f"mixer.{lid}.mix_a_t"] = n(HC*H, r).astype(mx.bfloat16); w[f"mixer.{lid}.mix_b_t"] = n(r, HC*H).astype(mx.bfloat16)
        for p in range(1, T):
            g, dk = n(HC, H), n(HC, H)
            w[f"pass.{p}.mixer.{lid}.gamma"] = g; w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = 1 + dk
            w[f"pass.{p}.mixer.{lid}.gamma_tanh"] = mx.tanh(g); w[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"] = 1 + mx.tanh(dk)
    meta = dict(format="mlx_serve_looped_qwen4_exp_v1", num_passes=T, core_start=CS, core_end=CE, hc_count=HC, hidden_size=H,
                mixer_layers=MIX, mixer_source="core_exit", s_hat_mode="rms_match", delta_rms_match=True, sushi_compat=False,
                loop_cd_omega=0.0, loop_cd_ref="first", loop_cd_rms_mode="per_stream")
    mx.save_safetensors(str(d/"loop_adapter_mlx.safetensors"), w); (d/"loop_adapter_mlx.json").write_text(json.dumps(meta))

class Tok:
    eos_token_id = EOS; unk_token_id = 0
    def convert_tokens_to_ids(self, s): return {"<think>": OPEN, "</think>": CLOSE}.get(s, 0)
    def decode(self, ids, skip_special_tokens=True): return "".join(chr(97 + i % 26) for i in ids)
    def encode(self, s): return [100 + (ord(c) % 50) for c in s]
class Proc:
    tokenizer = Tok()
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True, tools=None):
        ids = [1, 2, 3]
        for m in msgs: ids += [100 + (ord(c) % 50) for c in m["content"]] + [4]
        return ids + ([OPEN] if enable_thinking else [])

LOOP = Path(tempfile.mkdtemp()) / "loop"
make_bundle(LOOP/"default_t2", 2); make_bundle(LOOP/"default_t3", 3)
def engine(chunk=2048):
    return LoopedQwen4(tiny(), Proc(), loop_dir=str(LOOP), allow_download=False, prefill_chunk=chunk, backend="tiny")

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name, extra); (None if ok else fails.append(name))

PROMPT = [1, 2, 3, 120, 130, 140, 150, 160, 4, 5, 6, 9, 12, 13]
G = GenConfig(max_tokens=10, temperature=0.0)

# 1. passes=1 through the engine equals plain cached greedy of the stock model
for T in (1, 2, 3):
    e = engine(); e.set_passes(T)
    list(e.generate(PROMPT, G)); got = e.last_tokens
    # reference: no cache, full recompute each step
    lm = e.lm; ids = list(PROMPT); ref = []
    E.set_loopcd_active(e.model, False)  # prompt has no <think>, so the engine ran without LoopCD
    for _ in range(len(got)):
        lm._position_ids = None; lm._rope_deltas = None
        t = int(mx.argmax(lm(mx.array([ids])).logits[:, -1], -1).item()); ref.append(t); ids.append(t)
        if t in e.stop_ids: break
    check(f"greedy T={T} cached == recompute", got == ref, f"{got} vs {ref}")

# 2. chunked prefill == one-shot prefill
for T in (1, 2):
    a = engine(4096); a.set_passes(T); list(a.generate(PROMPT, G))
    b = engine(3); b.set_passes(T); list(b.generate(PROMPT, G))
    check(f"chunked prefill T={T}", a.last_tokens == b.last_tokens, f"{a.last_tokens} vs {b.last_tokens}")

# 3. LoopCD only while thinking + reasoning/content split (scripted tokens)
script = [20, 21, CLOSE, 22, 23, EOS]
e = engine(); e.set_passes(3, 0.15)
sc = e.sidecar(3); calls = []
orig = sc.loop_cd
def spy(s_final, s_ref, omega): calls.append(omega); return orig(s_final, s_ref, omega)
sc.loop_cd = spy
it = iter(script); E_sample = E._sample
E._sample = lambda logits, cfg: mx.array([next(it)])
try:
    evs = list(e.generate(PROMPT + [OPEN], GenConfig(max_tokens=50)))
finally:
    E._sample = E_sample
reason = "".join(x.text for x in evs if x.kind == "reasoning"); content = "".join(x.text for x in evs if x.kind == "content")
check("reasoning/content split", reason == Tok().decode([20, 21]) and content == Tok().decode([22, 23]), f"{reason!r} {content!r}")
check("LoopCD calls only in thinking", len(calls) == 3 and all(abs(c - 0.15) < 1e-9 for c in calls), f"{calls} trace={e.trace}")
check("finish stop", evs[-1].info["finish_reason"] == "stop" and evs[-1].info["completion_tokens"] == 5, str(evs[-1].info))

# 4. server round trip (stream and non-stream, passes switch per request)
e = engine(); e.set_passes(2)
srv = make_server(e, "127.0.0.1", 0, default_passes=2); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=120)
body = {"model": "x", "messages": [{"role": "user", "content": "hi there"}], "max_tokens": 6, "temperature": 0}
try:
    r = json.loads(post(body).read())
except urllib.error.HTTPError as ex:
    print(ex.read()); raise
check("server non-stream", r["object"] == "chat.completion" and r["usage"]["completion_tokens"] > 0 and r["loop"]["passes"] == 2, json.dumps(r)[:300])
r3 = json.loads(post(dict(body, loop_passes=3)).read())
check("server loop_passes=3", r3["loop"]["passes"] == 3 and r3["loop"]["loopcd_omega"] == 0.15, str(r3["loop"]))
raw = post(dict(body, stream=True, stream_options={"include_usage": True})).read().decode()
lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
objs = [json.loads(l) for l in lines[:-1]]
txt = "".join((c["choices"][0]["delta"].get("reasoning_content", "") + c["choices"][0]["delta"].get("content", "")) for c in objs if c["choices"])
whole = r["choices"][0]["message"].get("reasoning_content", "") + r["choices"][0]["message"]["content"]
check("server stream == non-stream text", lines[-1] == "[DONE]" and txt == whole and "usage" in objs[-1], f"{txt!r} vs {whole!r}")
nt = json.loads(post(dict(body, chat_template_kwargs={"enable_thinking": False})).read())
check("thinking off -> no reasoning_content", "reasoning_content" not in nt["choices"][0]["message"])
m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models").read())
check("models endpoint", m["data"][0]["id"] == "looped-qwen4")
srv.shutdown()

# 5. CLI parses
from looped_qwen4_mlx import cli
try:
    cli.main(["generate", "--help"])
except SystemExit as ex:
    check("cli --help", ex.code == 0)
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
