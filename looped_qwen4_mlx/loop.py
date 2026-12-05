"""Looped (recurrent-depth) inference for Qwen4-35B-A3B MLX builds in mlx-vlm.

Runs the core layers several times per token with the Open-Channel loop sidecar
published by Jason Titus (sliderforthewin/Looped-Qwen4-35B-A3B, MIT,
mlx/default_t2|t3: loop_adapter_mlx.safetensors + loop_adapter_mlx.json).
The base weights are untouched, so any quantized build of the same base works.

Forward with T passes (core = layers[core_start:core_end]):
  prelude  -> anchor
  pass 0   core layers, cache slot 0            -> s_0
  pass p   h = entry(p, anchor, s_prev); for each core layer:
             h = mixer(p, lid, h, s_prev) (mixer layers only); h = layer(h, slot p)
  LoopCD   optional extrapolation from s_ref to s_final
  coda     remaining layers -> final 4-stream mixer

Each extra pass keeps its own cache for the core layers (appended after the
base caches), so prefill and decode both work. Batch size 1 only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

EPS = 1e-6


class LoopSidecar:
    """Loop math for the pre-folded MLX sidecar (follows looped_qwen_next.mlx_sidecar, MIT)."""

    def __init__(self, weights: dict, meta: dict):
        self.w = weights
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start = int(meta["core_start"])
        self.core_end = int(meta["core_end"])
        self.hc = int(meta["hc_count"])
        self.hidden = int(meta["hidden_size"])
        self.mixer_layers = {int(x) for x in meta.get("mixer_layers", ())}
        self.mixer_source = str(meta.get("mixer_source", "core_exit"))
        self.s_hat_mode = str(meta.get("s_hat_mode", "mul_ref_rms"))
        self.delta_rms_match = bool(meta.get("delta_rms_match", False))
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "prev"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "global"))
        if self.mixer_source != "core_exit":
            raise ValueError(f"mixer_source {self.mixer_source!r} not supported")
        lora = [k for k in weights if k.endswith(".a_t") and ".layers." in k]
        if lora:
            raise ValueError(f"sidecar has {len(lora)} LoRA pairs; this runner supports zero-LoRA sidecars only")

    @classmethod
    def load(cls, path: str | Path) -> "LoopSidecar":
        d = Path(path)
        meta = json.loads((d / "loop_adapter_mlx.json").read_text())
        w = mx.load(str(d / "loop_adapter_mlx.safetensors"))
        mx.eval(w)  # evaluate now so server threads never see lazy arrays from the loading thread
        return cls(w, meta)

    def _f32(self, x):
        return x.astype(mx.float32)

    def _streams(self, x):
        return self._f32(x).reshape(*x.shape[:-1], self.hc, self.hidden)

    def _norm(self, x4, w):
        inv = mx.rsqrt(mx.mean(x4 * x4, axis=-1, keepdims=True) + EPS)
        return x4 * inv * (1.0 + self._f32(w))

    def _rms_match(self, src, ref):
        s = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + EPS)
        r = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + EPS)
        return src * (r / s)

    def _gate(self, key, folded_key, fn):
        # v4 non-compat bundles store raw values (+ *_tanh folded copies); compat bundles store folded values.
        if self.delta_rms_match and not self.sushi_compat:
            if folded_key in self.w:
                return self._f32(self.w[folded_key])
            return fn(self._f32(self.w[key]))
        return self._f32(self.w[key])

    def entry(self, p: int, anchor, s_prev):
        w = self.w
        pre = anchor.shape[:-1]
        af, sf = self._streams(anchor), self._streams(s_prev)
        ns = self._norm(sf, w["workspace_entry.norm_s.weight"])
        na = self._norm(af, w["workspace_entry.norm_a.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + EPS)
        else:
            s_hat = self._rms_match(ns, af)
        a_t, b_t = w["workspace_entry.entry_a_t"], w["workspace_entry.entry_b_t"]
        cat = mx.concatenate([ns.reshape(*pre, -1), na.reshape(*pre, -1)], axis=-1).astype(a_t.dtype)
        delta = self._f32((cat @ a_t) @ b_t).reshape(*pre, self.hc, self.hidden)
        gs = self._f32(w[f"pass.{p}.workspace_entry.gs_tanh"])
        gm = self._gate(f"pass.{p}.workspace_entry.gm", f"pass.{p}.workspace_entry.gm_tanh", mx.tanh)
        if self.delta_rms_match:
            delta = self._rms_match(delta, af)
        out = af + gs * (s_hat - af) + gm * delta
        return out.reshape(*pre, -1).astype(anchor.dtype)

    def mixer(self, p: int, lid: int, h, m_source):
        if lid not in self.mixer_layers:
            return h
        w = self.w
        pre = h.shape[:-1]
        u = self._norm(self._streams(m_source), w[f"mixer.{lid}.norm.weight"]).reshape(*pre, -1)
        a_t, b_t = w[f"mixer.{lid}.mix_a_t"], w[f"mixer.{lid}.mix_b_t"]
        delta = self._f32((u.astype(a_t.dtype) @ a_t) @ b_t).reshape(*pre, self.hc, self.hidden)
        x4 = self._streams(h)
        opd = self._gate(
            f"pass.{p}.mixer.{lid}.one_plus_dkappa",
            f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh",
            lambda v: 1.0 + mx.tanh(v - 1.0),
        )
        gamma = self._gate(f"pass.{p}.mixer.{lid}.gamma", f"pass.{p}.mixer.{lid}.gamma_tanh", mx.tanh)
        if self.delta_rms_match:
            delta = self._rms_match(delta, x4)
        out = opd * x4 + gamma * delta
        return out.reshape(*pre, -1).astype(h.dtype)

    def loop_cd(self, s_final, s_ref, omega: float):
        if omega == 0.0:
            return s_final
        if self.loop_cd_rms_mode == "global":
            mf, rf = self._f32(s_final), self._f32(s_ref)
            return self._rms_match(mf + omega * (mf - rf), mf).astype(s_final.dtype)
        mf, rf = self._streams(s_final), self._streams(s_ref)
        out = self._rms_match(mf + omega * (mf - rf), mf)
        return out.reshape(*s_final.shape).astype(s_final.dtype)


def _find_text_model(model):
    lm = getattr(model, "language_model", model)
    tm = lm.model
    if not hasattr(tm, "hyper_connection_mixer"):
        raise TypeError("not a Qwen4 (qwen4_exp family) text model")
    return lm, tm


def _model_helpers(st, self):
    """Resolve per-implementation helpers once (stock mlx-vlm or oMLX's vendored Qwen4 code)."""
    if "helpers" in st:
        return st["helpers"]
    import importlib
    import inspect
    mod = importlib.import_module(st["orig_cls"].__module__)
    fa = getattr(mod, "_create_qwen4_exp_attention_mask", None) or getattr(mod, "_create_qwen3_5_attention_mask")
    ssm = getattr(mod, "_create_qwen3_5_ssm_mask", None)
    if ssm is None:
        ssm = mod.q35_language._create_qwen3_5_ssm_mask
    params = inspect.signature(type(self.layers[0]).__call__).parameters
    deferred = "defer_write" in params and "write" in params
    h = dict(mod=mod, fa=fa, ssm=ssm, deferred=deferred,
             eager=bool(getattr(mod, "_EAGER_DISPATCH", False)),
             eager_rows=int(getattr(mod, "_EAGER_DISPATCH_MAX_ROWS", 0)),
             eager_every=int(getattr(mod, "_EAGER_DISPATCH_EVERY", 3)),
             eager_warm=int(getattr(mod, "_EAGER_DISPATCH_WARMUP", 6)))
    st["helpers"] = h
    return h


def _looped_forward(self, inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None,
                    capture_layer_ids=None, hidden_sink=None, **kwargs):
    st = self._loop_state
    T = st["passes"]
    if T <= 1 and not st.get("force_loop_path"):
        return st["orig_call"](self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache,
                               position_ids=position_ids, capture_layer_ids=capture_layer_ids,
                               hidden_sink=hidden_sink, **kwargs)
    if hidden_sink is not None or capture_layer_ids or kwargs.get("gdn_sink") is not None:
        raise NotImplementedError("looped forward does not support hidden capture or speculative verify (turn MTP off)")
    if cache is not None and any(getattr(c, "_speculation", None) is not None for c in cache):
        raise NotImplementedError("looped forward does not support speculative caches")
    sc: LoopSidecar = st["sidecar"]
    hp = _model_helpers(st, self)
    mod = hp["mod"]
    h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    if h.shape[0] != 1:
        raise NotImplementedError("looped forward supports batch size 1 only")
    n = len(self.layers)
    width = sc.core_end - sc.core_start
    if cache is None:
        cache = [None] * (n + max(T - 1, 0) * width)
    h = mx.tile(h, (1, 1, self.args.hc_count))
    fa_mask = hp["fa"](h, cache[self.fa_idx])
    ssm_mask = hp["ssm"](h, cache[self.ssm_idx])
    if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
        ssm_mask = mask
    deferred = hp["deferred"]
    defer = deferred and mod.hc_fused.write_enabled()
    eager = hp["eager"] and h.shape[0] * h.shape[1] <= hp["eager_rows"]
    step = [0]

    def run(lid, x, c, write):
        layer = self.layers[lid]
        m = ssm_mask if layer.is_linear else fa_mask
        if deferred:
            out = layer(x, inputs, mask=m, cache=c, position_ids=position_ids, write=write, defer_write=defer)
            x, write = (out[0], out[1:]) if defer else (out, None)
        else:
            x = layer(x, inputs, mask=m, cache=c, position_ids=position_ids)
        i = step[0]
        step[0] += 1
        if eager and (i < hp["eager_warm"] or i % hp["eager_every"] == 0):
            mx.async_eval(x, *(write or ()))
        return x, write

    def flush(x, write):
        return (mod._hc_write(x, *write) if write else x), None

    looping = T > 1
    w = None
    for lid in range(sc.core_start):
        h, w = run(lid, h, cache[lid], w)
    if looping:
        h, w = flush(h, w)
    anchor = h
    for lid in range(sc.core_start, sc.core_end):
        h, w = run(lid, h, cache[lid], w)
    if looping:
        h, w = flush(h, w)
        s0 = s_prev = s_pen = h
        for p in range(1, T):
            slot = min(p, sc.num_passes - 1)  # clamp to trained pass slots
            x = sc.entry(slot, anchor, s_prev)
            base = n + (p - 1) * width
            for j, lid in enumerate(range(sc.core_start, sc.core_end)):
                if lid in sc.mixer_layers:
                    x, w = flush(x, w)
                    x = sc.mixer(slot, lid, x, s_prev)
                x, w = run(lid, x, cache[base + j], w)
            x, w = flush(x, w)
            s_pen, s_prev = s_prev, x
        h = s_prev
        omega = st["omega"] if st.get("cd_active", True) else 0.0
        if omega:
            h = sc.loop_cd(h, s0 if sc.loop_cd_ref == "first" else s_pen, omega)
    for lid in range(sc.core_end, n):
        h, w = run(lid, h, cache[lid], w)
    if w is not None:
        mixed, _ = self.hyper_connection_mixer(h, write=w)
        return mixed
    return self.hyper_connection_mixer(h)


def set_loopcd_active(model, active: bool) -> None:
    """LoopCD-Hidden is meant for thinking tokens only; the generator switches it per step."""
    _, tm = _find_text_model(model)
    if hasattr(tm, "_loop_state"):
        tm._loop_state["cd_active"] = bool(active)


def loop_settings(model) -> dict:
    _, tm = _find_text_model(model)
    st = getattr(tm, "_loop_state", {})
    return {"passes": st.get("passes", 1), "omega": st.get("omega", 0.0)}


def enable_loop(model, sidecar: Optional[LoopSidecar], passes: int, omega: Optional[float] = None,
                force_loop_path: bool = False):
    """Patch an mlx-vlm Qwen4 model in place. passes=1 restores stock behaviour."""
    lm, tm = _find_text_model(model)
    if not hasattr(tm, "_loop_state"):
        orig_cls = type(tm)
        orig_call = orig_cls.__call__
        tm.__class__ = type("Looped" + orig_cls.__name__, (orig_cls,), {"__call__": _looped_forward})
        tm._loop_state = {"orig_cls": orig_cls, "orig_call": orig_call}
        orig_make_cache = type(lm).make_cache
        lm_cls = type(lm)

        def make_cache(self_lm):
            caches = orig_make_cache(self_lm)
            st = self_lm.model._loop_state
            T = st["passes"]
            if T > 1 or st.get("force_loop_path"):
                sc = st["sidecar"]
                for _ in range(1, T):
                    extra = orig_make_cache(self_lm)
                    caches.extend(extra[sc.core_start:sc.core_end])
            return caches

        lm.__class__ = type("Looped" + lm_cls.__name__, (lm_cls,), {"make_cache": make_cache})
        # The fused one-token decode path bypasses model.__call__; route decode through it.
        lm._orig_supports_bi = getattr(lm, "_supports_batch_invariant_decode", None)
    st = tm._loop_state
    if passes > 1 and sidecar is None:
        raise ValueError("passes > 1 needs a sidecar")
    if sidecar is not None:
        n = len(tm.layers)
        if sidecar.core_end > n or sidecar.hidden != tm.args.hidden_size or sidecar.hc != tm.args.hc_count:
            raise ValueError("sidecar does not match this model's geometry")
    st.update(passes=int(passes), sidecar=sidecar, force_loop_path=force_loop_path,
              omega=(sidecar.loop_cd_omega if (omega is None and sidecar is not None) else (omega or 0.0)))
    looping = passes > 1 or force_loop_path
    if looping:
        lm._supports_batch_invariant_decode = lambda: False
    elif lm._orig_supports_bi is not None:
        lm._supports_batch_invariant_decode = lm._orig_supports_bi
    return model
