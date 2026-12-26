"""looped-qwen4: run Qwen4-35B-A3B with 1, 2 or 3 passes through its core layers.

MLX builds (folder or HF repo) run in-process on mlx-vlm / oMLX.
GGUF files (path, or repo:file) run on the patched llama.cpp (llama-server). Any Qwen4-35B-A3B GGUF
works as it is: the tool loads the small loop file next to it (llama-server --shard), built once from
the pinned loop files and cached in ~/.cache/looped-qwen4.

  looped-qwen4 gguf-make-loop [looped-qwen4-loop.gguf]      # the loop file alone, for llama-server --shard
  looped-qwen4 gguf-add-loop in.gguf out.gguf               # or: one file with the loop inside
  looped-qwen4 generate --passes 3 --prompt "..."            # our build for this machine
  looped-qwen4 generate --model <4bit | Q3_K_XL | MLX folder | HF repo | file.gguf> --passes 3 --prompt "..."
  looped-qwen4 chat     --model ... --passes 3
  looped-qwen4 serve    --model ... --passes 3 --port 8090
"""
from __future__ import annotations

import argparse
import sys



def _common(p):
    p.add_argument("--model", default=None,
                   help="MLX folder / HF repo, a .gguf (path or repo:file), or a short name: 3bit, 4bit, 5bit "
                        "(our LayerFit MLX) or Q4_K_XL, Q3_K_XL, ... (our GGUF). Default: picked for this machine")
    p.add_argument("--gguf", action="store_true", help="with no --model: use our default GGUF even on a Mac")
    p.add_argument("--passes", type=int, default=3, choices=(1, 2, 3),
                   help="1 = plain model, 2 = lighter loop, 3 = default loop (v2.2 re-test setting)")
    p.add_argument("--loopcd-omega", type=float, default=None,
                   help="LoopCD strength (default 0 = off, as in the v2.2 re-test). MLX: while thinking only")
    p.add_argument("--loop-dir", default=None, help="use local loop files instead of the pinned download")
    p.add_argument("--offline", action="store_true", help="never download loop files")
    p.add_argument("--backend", default="auto", choices=("auto", "omlx", "mlx-vlm"))
    p.add_argument("--memory-limit-gb", type=float, default=None)
    p.add_argument("--prefill-chunk", type=int, default=2048)
    p.add_argument("--llama-dir", default=None, help="GGUF only: folder with the patched llama-server")
    p.add_argument("--ctx", type=int, default=32768, help="GGUF only: context size")
    p.add_argument("--loop-file", default=None, help="GGUF only: loop file (default: built once and cached)")


def _gen(p):
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-think", action="store_true", help="turn thinking off in the chat template")
    p.add_argument("--hide-thinking", action="store_true")


MLX_REPO = "netprojects/Qwen4-35B-A3B-LayerFit-MLX-{}"
GGUF_REPO = "netprojects/Qwen4-35B-A3B-GGUF"
GGUF_QUANTS = ("IQ2_M", "Q2_K_XL", "IQ3_XXS", "Q3_K_XL", "Q4_K_M", "Q4_K_XL", "Q5_K_XL", "Q6_K_XL", "Q8_0", "BF16")
DEFAULT_GGUF = "Q4_K_XL"
RENAMED_GGUF = {q: "LayerFit-" + q for q in ("Q2_K_XL", "Q3_K_XL")}   # short name -> newer build of the same size, under its own file name


def _ram_gb() -> float:
    try:
        import os
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        pass
    try:  # Windows
        import ctypes

        class _M(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("t", ctypes.c_ulonglong)] + \
                       [(f"x{i}", ctypes.c_ulonglong) for i in range(6)]
        m = _M(); m.l = ctypes.sizeof(_M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.t / 2**30
    except Exception:
        return 0.0


def _gguf_file(quant: str) -> str:
    return f"Qwen4-35B-A3B-{quant}.gguf"


def _on_disk(fname: str) -> str:
    """Path of this file of our GGUF repo in the Hugging Face cache (any revision), or "" if it is not there."""
    try:
        from pathlib import Path
        from huggingface_hub.constants import HF_HUB_CACHE
        repo = Path(HF_HUB_CACHE) / ("models--" + GGUF_REPO.replace("/", "--"))
        return next((str(p) for p in repo.glob(f"snapshots/*/{fname}") if p.is_file()), "")
    except Exception:
        return ""


def _our_gguf(quant: str) -> str:
    """Our file for a short name. A newer build replaces the old one only where the old one is not on disk yet."""
    new = RENAMED_GGUF.get(quant, quant)
    old = _on_disk(_gguf_file(quant)) if new != quant else ""
    if old and not _on_disk(_gguf_file(new)):
        print(f"[looped-qwen4] using the {quant} file you already have; the newer build is --model {new}", file=sys.stderr)
        return old   # a path: opened from disk, nothing is asked online
    return f"{GGUF_REPO}:{_gguf_file(new)}"


def default_model(want_gguf: bool = False) -> str:
    """Our builds when the user names none: LayerFit MLX on Apple Silicon (size by memory), else our GGUF."""
    import platform
    if not want_gguf and platform.system() == "Darwin" and platform.machine() == "arm64":
        ram = _ram_gb()
        return MLX_REPO.format("3bit" if ram < 40 else "4bit" if ram < 60 else "5bit")
    return _our_gguf(DEFAULT_GGUF)


def expand_model(model, want_gguf: bool = False) -> str:
    """None -> default for this machine; '4bit' -> our LayerFit MLX; 'Q3_K_XL' -> our GGUF file."""
    if not model:
        return default_model(want_gguf)
    m = model.strip()
    if m.lower() in ("3bit", "4bit", "5bit"):
        return MLX_REPO.format(m.lower())
    if m.upper() in GGUF_QUANTS:
        return _our_gguf(m.upper())
    for name in RENAMED_GGUF.values():
        if m.lower() == name.lower():
            return f"{GGUF_REPO}:{_gguf_file(name)}"
    return m


def is_gguf(model: str) -> bool:
    return model.lower().endswith(".gguf")


def _load(a):
    from .engine import LoopedQwen4
    eng = LoopedQwen4.load(a.model, backend=a.backend, loop_dir=a.loop_dir, allow_download=not a.offline,
                           prefill_chunk=a.prefill_chunk, memory_limit_gb=a.memory_limit_gb)
    eng.set_passes(a.passes, a.loopcd_omega)
    print(f"[looped-qwen4] backend={eng.backend} passes={eng.passes} loopcd_omega={eng.omega}", file=sys.stderr)
    return eng


def _cfg(a):
    from .engine import GenConfig
    return GenConfig(max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, seed=a.seed)


class _Ev:
    def __init__(self, kind, text="", info=None):
        self.kind, self.text, self.info = kind, text, info or {}


def _gguf_events(base, msgs, a):
    from .gguf_runner import stream_chat
    for kind, val in stream_chat(base, msgs, a.max_tokens, a.temperature, a.top_p, a.top_k,
                                 enable_thinking=not a.no_think, seed=a.seed):
        yield _Ev(kind, "" if kind == "done" else val, val if kind == "done" else None)


def _print_events(events, hide_thinking):
    out = {"reasoning": [], "content": []}
    mode = None
    info = {}
    for ev in events:
        if ev.kind == "done":
            info = ev.info
            continue
        out[ev.kind].append(ev.text)
        if ev.kind == "reasoning" and hide_thinking:
            continue
        if ev.kind != mode:
            if ev.kind == "reasoning":
                sys.stdout.write("\033[2m[thinking]\n")
            elif mode == "reasoning":
                sys.stdout.write("\033[0m\n[answer]\n")
            mode = ev.kind
        sys.stdout.write(ev.text)
        sys.stdout.flush()
    if mode == "reasoning":
        sys.stdout.write("\033[0m")
    sys.stdout.write("\n")
    print(f"[looped-qwen4] {info.get('completion_tokens')} tokens, {info.get('decode_tok_s')} tok/s, "
          f"prefill {info.get('prefill_tok_s')} tok/s, peak {info.get('peak_gb')} GB, "
          f"finish {info.get('finish_reason')}", file=sys.stderr)
    return "".join(out["content"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="looped-qwen4", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="answer one prompt")
    _common(g)
    _gen(g)
    g.add_argument("--prompt", required=True)
    g.add_argument("--raw", action="store_true", help="send the prompt as plain text, no chat template")
    c = sub.add_parser("chat", help="interactive chat (/passes N to switch, /reset, /quit)")
    _common(c)
    _gen(c)
    s = sub.add_parser("serve", help="OpenAI-compatible server")
    _common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8090)
    s.add_argument("--model-name", default="looped-qwen4")
    s.add_argument("--parallel", type=int, default=1, help="GGUF only: llama-server parallel slots")
    sub.add_parser("gguf-add-loop", help="write a copy of a Qwen4 GGUF with the loop inside (needs numpy + gguf)", add_help=False)
    sub.add_parser("gguf-make-loop", help="write the ~24 MB loop-only GGUF for llama-server --shard", add_help=False)
    if argv is None:
        argv = sys.argv[1:]
    from .selfupdate import maybe_update
    maybe_update(list(argv))  # once a day: newer tool on GitHub -> upgrade and re-run
    if argv and argv[0] == "gguf-add-loop":
        from .gguf_loop import main as add_main
        return add_main(argv[1:])
    if argv and argv[0] == "gguf-make-loop":
        from .gguf_loop import main_make
        return main_make(argv[1:])
    a = ap.parse_args(argv)
    named = a.model
    a.model = expand_model(a.model, a.gguf)
    if a.model != named:
        print(f"[looped-qwen4] model {a.model}" + ("" if named else " (default for this machine; pass --model to change)"),
              file=sys.stderr)
    if is_gguf(a.model):
        return _main_gguf(a)

    eng = _load(a)
    if a.cmd == "generate":
        ids = eng.encode_text(a.prompt) if a.raw else eng.encode_chat(
            [{"role": "user", "content": a.prompt}], enable_thinking=not a.no_think)
        _print_events(eng.generate(ids, _cfg(a)), a.hide_thinking)
    elif a.cmd == "chat":
        msgs = []
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q in ("/quit", "/exit"):
                break
            if q == "/reset":
                msgs = []
                continue
            if q.startswith("/passes"):
                try:
                    eng.set_passes(int(q.split()[1]), a.loopcd_omega)
                    print(f"passes={eng.passes} loopcd_omega={eng.omega}")
                except Exception as e:
                    print(f"error: {e}")
                continue
            msgs.append({"role": "user", "content": q})
            ids = eng.encode_chat(msgs, enable_thinking=not a.no_think)
            answer = _print_events(eng.generate(ids, _cfg(a)), a.hide_thinking)
            msgs.append({"role": "assistant", "content": answer})
    else:
        from .server import make_server
        srv = make_server(eng, a.host, a.port, a.model_name, default_passes=a.passes, default_omega=a.loopcd_omega)
        print(f"[looped-qwen4] serving http://{a.host}:{a.port}/v1 (one request at a time)", file=sys.stderr)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


def _main_gguf(a):
    from .gguf_runner import GGUFServer, resolve_gguf, has_loop, loop_file
    gguf = resolve_gguf(a.model)
    omega = a.loopcd_omega
    shard = None
    if a.loop_file or not has_loop(gguf):
        shard = loop_file(a.loop_file, a.loop_dir, allow_download=not a.offline)
    if a.cmd == "serve":
        srv = GGUFServer(gguf, a.passes, omega, host=a.host, port=a.port, ctx=a.ctx, parallel=a.parallel,
                         llama_dir=a.llama_dir, shard=shard).start()
        print(f"[looped-qwen4] llama.cpp backend, passes={a.passes}, serving {srv.base} (log {srv.log_path})",
              file=sys.stderr)
        try:
            srv.proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0
    srv = GGUFServer(gguf, a.passes, omega, ctx=a.ctx, llama_dir=a.llama_dir, shard=shard).start()
    print(f"[looped-qwen4] llama.cpp backend, passes={a.passes} (log {srv.log_path})", file=sys.stderr)
    try:
        if a.cmd == "generate":
            _print_events(_gguf_events(srv.base, [{"role": "user", "content": a.prompt}], a), a.hide_thinking)
        else:
            msgs = []
            while True:
                try:
                    q = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q:
                    continue
                if q in ("/quit", "/exit"):
                    break
                if q == "/reset":
                    msgs = []
                    continue
                if q.startswith("/passes"):
                    print("with a GGUF the passes are set at load time: restart with --passes N")
                    continue
                msgs.append({"role": "user", "content": q})
                answer = _print_events(_gguf_events(srv.base, msgs, a), a.hide_thinking)
                msgs.append({"role": "assistant", "content": answer})
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    main()
