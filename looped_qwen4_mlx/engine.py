"""Load a Qwen4-35B-A3B MLX build, switch the loop on, and generate text.

Backends:
  omlx   - oMLX's Qwen4 code (needed for builds made with oMLX's deferred
           hyper-connection layout, e.g. our LayerFit builds). Run with oMLX's Python.
  mlx-vlm - stock mlx-vlm (>= 0.8.3, qwen4_exp model family).
  auto   - omlx if importable, else mlx-vlm.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import mlx.core as mx

from .loop import LoopSidecar, enable_loop, set_loopcd_active
from .sidecar import resolve_sidecar

QWEN4_STOP_IDS = (248044, 248046)  # <|im_end|>, <|endoftext|> in the Qwen4 vocab
DEFAULT_OMEGA = {1: 0.0, 2: 0.0, 3: 0.0}  # LoopCD off by default (publisher's v2.2 re-test); --loopcd-omega turns it on


@dataclass
class GenConfig:
    max_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    stop: tuple = ()
    seed: Optional[int] = None


@dataclass
class Event:
    kind: str  # "reasoning" | "content" | "done"
    text: str = ""
    info: dict = field(default_factory=dict)


def resolve_model(model: str) -> Path:
    p = Path(model).expanduser()
    if p.exists():
        return p.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model))


def _sample(logits, cfg: GenConfig):
    logits = logits.astype(mx.float32)
    if cfg.temperature <= 0:
        return mx.argmax(logits, axis=-1)
    logits = logits / cfg.temperature
    if cfg.top_k and cfg.top_k > 0 and cfg.top_k < logits.shape[-1]:
        kth = mx.sort(logits, axis=-1)[..., -cfg.top_k][..., None]
        logits = mx.where(logits < kth, -mx.inf, logits)
    if cfg.top_p and 0 < cfg.top_p < 1:
        order = mx.argsort(-logits, axis=-1)
        sl = mx.take_along_axis(logits, order, axis=-1)
        probs = mx.softmax(sl, axis=-1)
        cum = mx.cumsum(probs, axis=-1)
        sl = mx.where(cum - probs < cfg.top_p, sl, -mx.inf)
        pick = mx.random.categorical(sl)
        return mx.take_along_axis(order, pick[..., None], axis=-1)[..., 0]
    return mx.random.categorical(logits)


class LoopedQwen4:
    def __init__(self, model, processor, model_dir: Optional[Path] = None, loop_dir: Optional[str] = None,
                 allow_download: bool = True, prefill_chunk: int = 2048, backend: str = "?"):
        self.model = model
        self.processor = processor
        self.tok = getattr(processor, "tokenizer", processor)
        self.model_dir = model_dir
        self.loop_dir = loop_dir
        self.allow_download = allow_download
        self.prefill_chunk = int(prefill_chunk)
        self.backend = backend
        self.lm = getattr(model, "language_model", model)
        mx.eval(model.parameters())
        self._sidecars: dict[int, LoopSidecar] = {}
        self.passes = 1
        self.omega = 0.0
        self.stop_ids = set(QWEN4_STOP_IDS)
        eos = getattr(self.tok, "eos_token_id", None)
        if isinstance(eos, int):
            self.stop_ids.add(eos)
        self.think_open = self._tok_id("<think>")
        self.think_close = self._tok_id("</think>")
        enable_loop(self.model, None, passes=1)

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, model: str, backend: str = "auto", loop_dir: Optional[str] = None, allow_download: bool = True,
             prefill_chunk: int = 2048, cache_limit_gb: float = 2.0, memory_limit_gb: Optional[float] = None):
        if cache_limit_gb is not None:
            mx.set_cache_limit(int(cache_limit_gb * 2**30))
        if memory_limit_gb:
            mx.set_memory_limit(int(memory_limit_gb * 2**30))
        root = resolve_model(model)
        cfg = json.loads((root / "config.json").read_text())
        mt = str(cfg.get("model_type", ""))
        if not mt.startswith("qwen4"):
            raise ValueError(f"{root} is model_type {mt!r}; this tool needs a Qwen4-35B-A3B build")
        if backend == "auto":
            try:
                import omlx.patches.mlx_vlm_qwen4_exp_compat  # noqa: F401
                backend = "omlx"
            except Exception:
                backend = "mlx-vlm"
        from mlx_vlm.utils import load_model
        if backend == "omlx":
            from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
            configure_qwen4_exp_runtime(root, mode="mmap", mtp_enabled=False)
        elif backend != "mlx-vlm":
            raise ValueError(f"unknown backend {backend!r}")
        net = load_model(root)
        proc_dir = root / "processor" if (root / "processor").is_dir() else root
        from transformers import AutoProcessor
        try:
            proc = AutoProcessor.from_pretrained(proc_dir, trust_remote_code=True, local_files_only=True)
        except Exception:
            from transformers import AutoTokenizer
            proc = AutoTokenizer.from_pretrained(proc_dir, trust_remote_code=True, local_files_only=True)
        return cls(net, proc, model_dir=root, loop_dir=loop_dir, allow_download=allow_download,
                   prefill_chunk=prefill_chunk, backend=backend)

    def _tok_id(self, s: str) -> Optional[int]:
        try:
            i = self.tok.convert_tokens_to_ids(s)
        except Exception:
            return None
        unk = getattr(self.tok, "unk_token_id", None)
        return None if (i is None or i == unk or not isinstance(i, int)) else i

    def sidecar(self, passes: int) -> LoopSidecar:
        if passes not in self._sidecars:
            path = resolve_sidecar(passes, self.model_dir, self.loop_dir, self.allow_download)
            self._sidecars[passes] = LoopSidecar.load(path)
        return self._sidecars[passes]

    def set_passes(self, passes: int, omega: Optional[float] = None) -> None:
        passes = int(passes)
        if passes < 1 or passes > 3:
            raise ValueError("passes must be 1, 2 or 3")
        om = DEFAULT_OMEGA[passes] if omega is None else float(omega)
        if passes == 1:
            enable_loop(self.model, None, passes=1)
            om = 0.0
        else:
            enable_loop(self.model, self.sidecar(passes), passes=passes, omega=om)
        self.passes, self.omega = passes, om

    # ---------------------------------------------------------------- prompt
    def encode_chat(self, messages: list, enable_thinking: bool = True, tools: Optional[list] = None) -> list:
        src = self.processor if hasattr(self.processor, "apply_chat_template") else self.tok
        kw = dict(tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
        if tools:
            kw["tools"] = tools
        try:
            ids = src.apply_chat_template(messages, **kw)
        except ValueError as e:
            # Some MLX exports keep the template only in <model>/chat_template.jinja,
            # which the processor does not pick up: pass it explicitly.
            tpl = self._chat_template_file()
            if tpl is None or "chat template" not in str(e):
                raise
            try:
                ids = src.apply_chat_template(messages, chat_template=tpl, **kw)
            except ValueError:
                ids = self.tok.apply_chat_template(messages, chat_template=tpl, **kw)
        if hasattr(ids, "keys") and "input_ids" in ids:
            ids = ids["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        while ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return [int(v) for v in ids]

    def _chat_template_file(self) -> Optional[str]:
        if self.model_dir is None:
            return None
        for name in ("chat_template.jinja", "processor/chat_template.jinja"):
            f = Path(self.model_dir) / name
            if f.is_file():
                return f.read_text(encoding="utf-8")
        return None

    def encode_text(self, text: str) -> list:
        return [int(v) for v in self.tok.encode(text)]

    def _starts_in_think(self, ids: list) -> bool:
        if self.think_open is None:
            return False
        last_open = max((i for i, t in enumerate(ids) if t == self.think_open), default=-1)
        last_close = max((i for i, t in enumerate(ids) if t == self.think_close), default=-1)
        return last_open > last_close

    # ---------------------------------------------------------------- generation
    def _forward(self, ids, cache):
        return self.lm(mx.array([ids]), cache=cache).logits[:, -1]

    def generate(self, prompt_ids: list, cfg: GenConfig) -> Iterator[Event]:
        """Yields reasoning/content text pieces, then one 'done' event with stats."""
        if not prompt_ids:
            raise ValueError("empty prompt")
        if cfg.seed is not None:
            mx.random.seed(int(cfg.seed))
        lm = self.lm
        lm._position_ids = None
        lm._rope_deltas = None
        cache = lm.make_cache()
        in_think = self._starts_in_think(prompt_ids)
        self.trace = []  # (step, in_think, loopcd_on) for tests and debugging
        self.last_tokens = []
        t0 = time.perf_counter()
        # Prompt tokens run without LoopCD; the last prompt position predicts the first new token.
        set_loopcd_active(self.model, False)
        body, last = prompt_ids[:-1], prompt_ids[-1:]
        for i in range(0, len(body), self.prefill_chunk):
            mx.eval(self._forward(body[i:i + self.prefill_chunk], cache))
        set_loopcd_active(self.model, in_think)
        self.trace.append((0, in_think, in_think and self.omega != 0.0))
        logits = self._forward(last, cache)
        tok = _sample(logits, cfg)
        mx.eval(tok)
        t1 = time.perf_counter()

        seg_ids: list = []
        seg_sent = ""
        text_all = {"reasoning": "", "content": ""}
        n_gen = 0
        finish = "length"

        def kind():
            return "reasoning" if in_think else "content"

        while True:
            t = int(tok.item())
            self.last_tokens.append(t)
            if t in self.stop_ids:
                finish = "stop"
                break
            n_gen += 1
            if t == self.think_open or t == self.think_close:
                seg_ids, seg_sent = [], ""
                in_think = t == self.think_open
            else:
                seg_ids.append(t)
                full = self.tok.decode(seg_ids, skip_special_tokens=True)
                if not full.endswith("�"):
                    piece = full[len(seg_sent):]
                    seg_sent = full
                    if piece:
                        k = kind()
                        text_all[k] += piece
                        yield Event(k, piece)
                        if k == "content" and cfg.stop and any(s in text_all["content"] for s in cfg.stop):
                            finish = "stop"
                            break
            if n_gen >= cfg.max_tokens:
                break
            set_loopcd_active(self.model, in_think)
            self.trace.append((n_gen, in_think, in_think and self.omega != 0.0))
            logits = self._forward([t], cache)
            tok = _sample(logits, cfg)
            mx.async_eval(tok)
        t2 = time.perf_counter()
        set_loopcd_active(self.model, True)
        info = dict(prompt_tokens=len(prompt_ids), completion_tokens=n_gen, finish_reason=finish,
                    passes=self.passes, loopcd_omega=self.omega,
                    prefill_tok_s=round(len(prompt_ids) / max(t1 - t0, 1e-9), 1),
                    decode_tok_s=round(max(n_gen - 1, 0) / max(t2 - t1, 1e-9), 1),
                    peak_gb=round(mx.get_peak_memory() / 2**30, 2))
        yield Event("done", "", info)
