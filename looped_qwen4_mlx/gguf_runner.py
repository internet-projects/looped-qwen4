"""GGUF path: run a looped Qwen4 GGUF through the patched llama.cpp (llama-server), same CLI as the MLX path.

The passes are fixed when the server loads the model (--override-kv qwen4exp.loop.count=int:N), so a
GGUF server cannot switch passes per request; start one server per pass count if you need both.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Iterator, Optional

LOOP_LOG_MARK = "qwen4exp loop:"
LOOP_FILE_NAME = "looped-qwen4-loop-v2.gguf"  # v2: per-pass LoopCD defaults in loop.info


def has_loop(gguf_path: str) -> bool:
    """True if the GGUF already holds loop tensors (made with gguf-add-loop)."""
    try:
        import gguf
        r = gguf.GGUFReader(gguf_path)
        return any(t.name.startswith("loop") and ".entry_a." in t.name for t in r.tensors)
    except ImportError:
        return False


def loop_file(path: Optional[str] = None, loop_dir: Optional[str] = None, allow_download: bool = True) -> str:
    """The ~24 MB loop-only GGUF: a given path, else a cached copy built once from the pinned loop files."""
    if path:
        return str(Path(path).expanduser().resolve())
    cache = Path(os.environ.get("LOOPED_QWEN4_CACHE", Path.home() / ".cache" / "looped-qwen4"))
    dst = cache / LOOP_FILE_NAME
    if allow_download and not loop_dir:
        try:  # the ready-made loop file from our mirror (netprojects/Looped-Qwen4), always its newest version
            from huggingface_hub import hf_hub_download
            from .sidecar import LOOP_REPO, LOOP_MODEL
            got = hf_hub_download(LOOP_REPO, f"{LOOP_MODEL}/looped-qwen4-loop.gguf")
            if Path(got).is_file():
                return got
        except Exception:
            pass  # not reachable: build it once from the upstream loop files
    if not dst.is_file():
        from .gguf_loop import make_loop_file
        from .sidecar import resolve_sidecar
        dirs = [resolve_sidecar(T, None, loop_dir, allow_download=allow_download) for T in (2, 3)]
        cache.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        make_loop_file(str(tmp), dirs, passes=3, omega=None, progress=lambda m: print(f"[looped-qwen4] {m}", file=sys.stderr))
        tmp.rename(dst)
    return str(dst)


# Prebuilt patched llama-server, made by .github/workflows/llama-build.yml in the tool's GitHub repo.
LLAMA_RELEASE_REPO = os.environ.get("LOOPED_QWEN4_LLAMA_REPO", "internet-projects/looped-qwen4")
# The tag shipped with this version of the tool. At start the runner looks for a newer patched build
# (newest llama-<sha>-loop<N> release that has this machine's zip) and uses it; offline, or with
# LOOPED_QWEN4_NO_UPDATE=1, it uses the newest build already cached, else this tag.
# LOOPED_QWEN4_LLAMA_TAG pins one release and turns the check off.
LLAMA_RELEASE_TAG_PINNED = "llama-4066b9d-loop5"
LLAMA_RELEASE_TAG = os.environ.get("LOOPED_QWEN4_LLAMA_TAG", LLAMA_RELEASE_TAG_PINNED)
_TAG_RE = r"^llama-[0-9a-f]+-loop[0-9]+$"
_UPDATE_CHECK_SECONDS = 24 * 3600
VARIANTS = ("macos-arm64-metal", "linux-x64-cpu", "linux-x64-vulkan", "linux-x64-cuda12",
            "win-x64-cpu", "win-x64-vulkan", "win-x64-cuda12")


def pick_variant() -> str:
    """macOS: Metal. Linux/Windows: CUDA if an NVIDIA driver is present, else Vulkan if a Vulkan loader is
    present, else CPU. Override with LOOPED_QWEN4_LLAMA_VARIANT."""
    import platform
    v = os.environ.get("LOOPED_QWEN4_LLAMA_VARIANT")
    if v:
        return v
    sysname, mach = platform.system(), platform.machine().lower()
    if sysname == "Darwin":
        if mach not in ("arm64", "aarch64"):
            raise RuntimeError("Intel Macs: build llama.cpp yourself and pass --llama-dir")
        return "macos-arm64-metal"
    os_ = "win" if sysname == "Windows" else "linux"
    if mach not in ("x86_64", "amd64"):
        raise RuntimeError(f"no prebuilt llama-server for {sysname} {mach}: build it and pass --llama-dir")
    if shutil.which("nvidia-smi"):
        return f"{os_}-x64-cuda12"
    if os_ == "win":
        vk = (Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "System32" / "vulkan-1.dll").exists()
    else:
        vk = any(any(Path(d).glob("libvulkan.so*")) for d in ("/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu"))
    return f"{os_}-x64-vulkan" if vk else f"{os_}-x64-cpu"


def _cache_dir() -> Path:
    return Path(os.environ.get("LOOPED_QWEN4_CACHE", Path.home() / ".cache" / "looped-qwen4"))


def _newest_release_tag(variant: str) -> Optional[str]:
    """Newest published llama-<sha>-loop<N> release with this variant's zip and SHA256SUMS.
    Asked at most once a day (answer kept in the cache); None if GitHub cannot be reached."""
    import re
    state = _cache_dir() / "llama" / "latest.json"
    try:
        st = json.loads(state.read_text())
        if time.time() - st["checked"] < _UPDATE_CHECK_SECONDS and st.get("variant") == variant:
            return st["tag"]
    except Exception:
        pass
    url = f"https://api.github.com/repos/{LLAMA_RELEASE_REPO}/releases?per_page=30"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "User-Agent": "looped-qwen4"})
        rels = json.load(urllib.request.urlopen(req, timeout=8))
    except Exception:
        return None
    zipname = f"looped-qwen4-llama-{variant}.zip"
    ok = [r for r in rels
          if not r.get("draft") and re.match(_TAG_RE, r.get("tag_name", ""))
          and {zipname, "SHA256SUMS"} <= {a.get("name") for a in r.get("assets", [])}]
    if not ok:
        return None
    tag = max(ok, key=lambda r: r.get("published_at") or "")["tag_name"]
    try:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"tag": tag, "variant": variant, "checked": time.time()}))
    except OSError:
        pass
    return tag


def _newest_cached_tag(variant: str, exe: str) -> Optional[str]:
    """Offline fallback: the most recently unpacked build of this variant in the cache."""
    import re
    root = _cache_dir() / "llama"
    best = None
    for d in root.glob(f"*-{variant}") if root.is_dir() else []:
        tag = d.name[: -len(variant) - 1]
        if re.match(_TAG_RE, tag) and (d / exe).is_file():
            if best is None or d.stat().st_mtime > best[1]:
                best = (tag, d.stat().st_mtime)
    return best[0] if best else None


def release_tag(variant: str, exe: str) -> str:
    if "LOOPED_QWEN4_LLAMA_TAG" in os.environ:
        return LLAMA_RELEASE_TAG
    if os.environ.get("LOOPED_QWEN4_NO_UPDATE") != "1":
        tag = _newest_release_tag(variant)
        if tag:
            return tag
    pinned_dir = _cache_dir() / "llama" / f"{LLAMA_RELEASE_TAG_PINNED}-{variant}"
    if (pinned_dir / exe).is_file():
        return LLAMA_RELEASE_TAG_PINNED
    return _newest_cached_tag(variant, exe) or LLAMA_RELEASE_TAG_PINNED


def download_llama_server(variant: Optional[str] = None) -> str:
    """Download (once) the prebuilt patched llama-server for this machine from the GitHub release,
    check its sha256 against the release's SHA256SUMS, unpack into ~/.cache/looped-qwen4/llama/."""
    import hashlib
    import zipfile
    variant = variant or pick_variant()
    exe = "llama-server.exe" if variant.startswith("win") else "llama-server"
    tag = LLAMA_RELEASE_TAG if os.environ.get("LOOPED_QWEN4_LLAMA_URL") else release_tag(variant, exe)
    dest = _cache_dir() / "llama" / f"{tag}-{variant}"
    if (dest / exe).is_file():
        return str(dest / exe)
    base = os.environ.get("LOOPED_QWEN4_LLAMA_URL") or \
        f"https://github.com/{LLAMA_RELEASE_REPO}/releases/download/{tag}"
    name = f"looped-qwen4-llama-{variant}.zip"
    print(f"[looped-qwen4] downloading the patched llama-server ({variant}) from {base}", file=sys.stderr)
    sums = urllib.request.urlopen(f"{base}/SHA256SUMS", timeout=60).read().decode()
    want = next((l.split()[0] for l in sums.splitlines() if l.strip().endswith(name)), None)
    if not want:
        raise RuntimeError(f"{name} is not in release {tag}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / (name + ".part")
    with urllib.request.urlopen(f"{base}/{name}", timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    got = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if got != want:
        tmp.unlink()
        raise RuntimeError(f"{name}: sha256 mismatch ({got} != {want})")
    with zipfile.ZipFile(tmp) as z:
        z.extractall(dest)
    tmp.unlink()
    for f in dest.iterdir():
        if f.is_file() and not f.suffix:
            f.chmod(0o755)
    return str(dest / exe)


def find_llama_server(llama_dir: Optional[str], allow_download: bool = True) -> str:
    """--llama-dir / LOOPED_QWEN4_LLAMA_DIR, else the cached or downloaded prebuilt patched build.
    (A llama-server on PATH is not used: it is almost always a stock build without the loop.)"""
    cands = []
    for d in (llama_dir, os.environ.get("LOOPED_QWEN4_LLAMA_DIR")):
        if d:
            for n in ("llama-server", "llama-server.exe"):
                cands += [Path(d) / n, Path(d) / "bin" / n, Path(d) / "build" / "bin" / n]
    for c in cands:
        if c.is_file():
            return str(c)
    if llama_dir:
        raise FileNotFoundError(f"no llama-server in {llama_dir}")
    if not allow_download:
        raise FileNotFoundError("no patched llama-server: pass --llama-dir, or allow the one-time download")
    return download_llama_server()


def resolve_gguf(model: str) -> str:
    p = Path(model).expanduser()
    if p.is_file():
        return str(p.resolve())
    # repo:file form, e.g. netprojects/Qwen4-35B-A3B-GGUF:Qwen4-35B-A3B-Q4_K_XL.gguf
    if ":" in model and not p.exists():
        repo, fname = model.split(":", 1)
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            return hf_hub_download(repo, fname)
        except EntryNotFoundError:   # an earlier file of our GGUF repos: they move to this branch when a better one replaces them
            return hf_hub_download(repo, fname, revision="older-files")
    raise FileNotFoundError(f"{model}: not a .gguf file (use a path or repo:file)")


def server_args(gguf: str, passes: int, omega: Optional[float], host: str, port: int, ctx: int,
                parallel: int, extra: list) -> list:
    args = ["-m", gguf, "--host", host, "--port", str(port), "-c", str(ctx), "-np", str(parallel),
            "-ngl", "99", "--jinja", "--reasoning-format", "deepseek",
            "--override-kv", f"qwen4exp.loop.count=int:{int(passes)}"]
    if omega is not None:
        args += ["--override-kv", f"qwen4exp.loop.cd_omega=float:{float(omega)}"]
    return args + list(extra)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class GGUFServer:
    """Starts llama-server, waits until it is healthy, checks the loop really is on."""

    def __init__(self, gguf: str, passes: int, omega: Optional[float] = None, host: str = "127.0.0.1",
                 port: Optional[int] = None, ctx: int = 32768, parallel: int = 1, llama_dir: Optional[str] = None,
                 extra: Optional[list] = None, log_path: Optional[str] = None, shard: Optional[str] = None):
        self.bin = find_llama_server(llama_dir)
        self.port = port or _free_port()
        self.host = host
        self.passes = passes
        self.log_path = log_path or tempfile.mktemp(prefix="looped-qwen4-llama-", suffix=".log")
        self.cmd = [self.bin] + server_args(gguf, passes, omega, host, self.port, ctx, parallel, extra or [])
        if shard:
            self.cmd += ["--shard", shard]
        self.proc = None

    def start(self, timeout: float = 900.0) -> "GGUFServer":
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                text = Path(self.log_path).read_text(errors="replace")
                why = [l for l in text.splitlines() if "qwen4exp loop:" in l or "error loading model" in l
                       or "unknown model architecture" in l or "wrong number of tensors" in l]
                if any("wrong number of tensors" in l for l in why) and "--shard" in self.cmd:
                    why.insert(0, "this llama-server is not the patched build (stock llama.cpp cannot load the loop "
                                  "file); use the tool's own build (leave out --llama-dir) or apply qwen4exp-loop.patch")
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}): "
                                   + ("\n".join(why) if why else self.tail()))
            try:
                with urllib.request.urlopen(f"http://{self.host}:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1.0)
        else:
            self.stop()
            raise TimeoutError("llama-server did not become healthy")
        text = Path(self.log_path).read_text(errors="replace")
        unused_bundle = f"unused tensor loop{int(self.passes)}.entry" in text
        if self.passes > 1 and (LOOP_LOG_MARK not in text or unused_bundle):
            self.stop()
            raise RuntimeError("the server loaded the model WITHOUT the loop: this llama-server is not the patched "
                               "build, or the GGUF has no loop files (run: looped-qwen4 gguf-add-loop)")
        return self

    def tail(self, n: int = 30) -> str:
        try:
            return "\n".join(Path(self.log_path).read_text(errors="replace").splitlines()[-n:])
        except Exception:
            return ""

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()


def stream_chat(base: str, messages: list, max_tokens: int, temperature: float, top_p: float, top_k: int,
                enable_thinking: bool = True, seed: Optional[int] = None) -> Iterator[tuple]:
    """Yields ("reasoning"|"content", text) pieces, then ("done", info)."""
    body = {"model": "looped-qwen4", "messages": messages, "stream": True, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "stream_options": {"include_usage": True}, "timings_per_token": False}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    info = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                info["completion_tokens"] = obj["usage"].get("completion_tokens")
                info["prompt_tokens"] = obj["usage"].get("prompt_tokens")
            if obj.get("timings"):
                t = obj["timings"]
                info["decode_tok_s"] = round(t.get("predicted_per_second", 0.0), 1)
                info["prefill_tok_s"] = round(t.get("prompt_per_second", 0.0), 1)
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    yield "reasoning", d["reasoning_content"]
                if d.get("content"):
                    yield "content", d["content"]
                if ch.get("finish_reason"):
                    info["finish_reason"] = ch["finish_reason"]
    yield "done", info


def serve_foreground(gguf: str, passes: int, omega, host: str, port: int, ctx: int, parallel: int,
                     llama_dir: Optional[str], extra: list) -> int:
    cmd = [find_llama_server(llama_dir)] + server_args(gguf, passes, omega, host, port, ctx, parallel, extra)
    print("[looped-qwen4] " + " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd)
