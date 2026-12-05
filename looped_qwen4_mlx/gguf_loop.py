"""Add the loop files to a Qwen4-35B-A3B GGUF (for the patched llama.cpp, arch qwen4exp).

  looped-qwen4 gguf-add-loop in.gguf out.gguf [--passes 2] [--bundles 2,3]

Copies every key and tensor unchanged and adds, per bundle T (2 or 3 passes):
  loop{T}.entry_norm_s/norm_a.weight  [n_embd, hc]          1 + w
  loop{T}.entry_a.weight              [2*hc*n_embd, rank]
  loop{T}.entry_b.weight              [rank, hc*n_embd]
  loop{T}.entry_gs/gm.weight          [n_embd, hc, T-1]     gates, tanh folded
  blk.{L}.loop{T}_mix_norm/_a/_b/_gamma/_opd.weight         per cross-pass mixer
and the keys qwen4exp.loop.count (passes used by default), .start, .end, .cd_omega.
Pick the passes at load time with: --override-kv qwen4exp.loop.count=int:3 (1 = plain model).
Needs only numpy + gguf (pip install gguf); no MLX.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

ARCH = "qwen4exp"
DEFAULT_OMEGA = {2: 0.20, 3: 0.15}  # LoopCD per pass count, from the publisher's scorecard


def read_safetensors(path: Path) -> dict:
    """numpy reader with bf16 support (safetensors.numpy has no bf16)."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        buf = raw[base + a:base + b]
        dt = info["dtype"]
        if dt == "BF16":
            u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            arr = u.view(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype=np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        out[name] = arr.reshape(info["shape"]).astype(np.float32)
    return out


def bundle_tensors(bundle_dir: Path, hidden: int, hc: int) -> tuple[dict, dict]:
    meta = json.loads((bundle_dir / "loop_adapter_mlx.json").read_text())
    w = read_safetensors(bundle_dir / "loop_adapter_mlx.safetensors")
    T = int(meta["num_passes"])
    need = dict(mixer_source="core_exit", s_hat_mode="rms_match", loop_cd_rms_mode="per_stream", loop_cd_ref="first")
    for k, v in need.items():
        if str(meta.get(k, "")) != v:
            raise ValueError(f"{bundle_dir}: {k}={meta.get(k)!r}, the llama.cpp loop supports only {v!r}")
    if not meta.get("delta_rms_match", False):
        raise ValueError(f"{bundle_dir}: needs delta_rms_match (Open-Channel v4)")
    if any(k.endswith(".a_t") and ".layers." in k for k in w):
        raise ValueError(f"{bundle_dir}: has LoRA pairs; only zero-LoRA bundles are supported")
    if int(meta["hidden_size"]) != hidden or int(meta["hc_count"]) != hc:
        raise ValueError(f"{bundle_dir}: geometry {meta['hidden_size']}x{meta['hc_count']} != model {hidden}x{hc}")
    compat = bool(meta.get("sushi_compat", False))

    def gate(key, folded, fn):
        if not compat:
            return w[folded] if folded in w else fn(w[key])
        return w[key]

    def stack(fmt, folded_fmt, fn):
        return np.stack([gate(fmt.format(p=p), folded_fmt.format(p=p), fn) for p in range(1, T)]).astype(np.float32)

    t = {}
    t[f"loop{T}.entry_norm_s.weight"] = 1.0 + w["workspace_entry.norm_s.weight"]
    t[f"loop{T}.entry_norm_a.weight"] = 1.0 + w["workspace_entry.norm_a.weight"]
    t[f"loop{T}.entry_a.weight"] = np.ascontiguousarray(w["workspace_entry.entry_a_t"].T)
    t[f"loop{T}.entry_b.weight"] = np.ascontiguousarray(w["workspace_entry.entry_b_t"].T)
    t[f"loop{T}.entry_gs.weight"] = np.stack([w[f"pass.{p}.workspace_entry.gs_tanh"] for p in range(1, T)])
    t[f"loop{T}.entry_gm.weight"] = stack("pass.{p}.workspace_entry.gm", "pass.{p}.workspace_entry.gm_tanh", np.tanh)
    for lid in sorted(int(x) for x in meta["mixer_layers"]):
        t[f"blk.{lid}.loop{T}_mix_norm.weight"] = 1.0 + w[f"mixer.{lid}.norm.weight"]
        t[f"blk.{lid}.loop{T}_mix_a.weight"] = np.ascontiguousarray(w[f"mixer.{lid}.mix_a_t"].T)
        t[f"blk.{lid}.loop{T}_mix_b.weight"] = np.ascontiguousarray(w[f"mixer.{lid}.mix_b_t"].T)
        t[f"blk.{lid}.loop{T}_mix_gamma.weight"] = stack(f"pass.{{p}}.mixer.{lid}.gamma", f"pass.{{p}}.mixer.{lid}.gamma_tanh", np.tanh)
        t[f"blk.{lid}.loop{T}_mix_opd.weight"] = stack(f"pass.{{p}}.mixer.{lid}.one_plus_dkappa",
                                                       f"pass.{{p}}.mixer.{lid}.one_plus_dkappa_tanh",
                                                       lambda v: 1.0 + np.tanh(v - 1.0))
    t = {k: np.ascontiguousarray(v.astype(np.float32)) for k, v in t.items()}
    return t, meta


def collect(bundle_dirs: list, hidden, hc, passes: int, omega: float):
    """Loop tensors of every bundle + loop.info [start, end, default passes, omega].
    hidden/hc None = take the geometry from the first bundle (loop-only file)."""
    new, starts, ends, counts = {}, set(), set(), []
    for d in bundle_dirs:
        if hidden is None:
            m = json.loads((Path(d) / "loop_adapter_mlx.json").read_text())
            hidden, hc = int(m["hidden_size"]), int(m["hc_count"])
        t, meta = bundle_tensors(Path(d), hidden, hc)
        if set(t) & set(new):
            raise ValueError(f"duplicate bundle for {meta['num_passes']} passes")
        new.update(t)
        starts.add(int(meta["core_start"]))
        ends.add(int(meta["core_end"]))
        counts.append(int(meta["num_passes"]))
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("bundles disagree on the core layers")
    if passes not in counts and passes != 1:
        raise ValueError(f"no bundle for {passes} passes (have {counts})")
    start, end = starts.pop(), ends.pop()
    # [start, end, default passes, LoopCD omega at 2..8 passes]; publisher's defaults 0.20 (T=2), 0.15 (T=3)
    om = [DEFAULT_OMEGA.get(T, 0.0) if omega is None else float(omega) for T in range(2, 9)]
    new["loop.info.weight"] = np.array([start, end, passes] + om, dtype=np.float32)
    return new, start, end, counts


def make_loop_file(dst: str, bundle_dirs: list, passes: int = 2, omega=None, progress=print) -> None:
    """A small GGUF with only the loop tensors. Load it next to ANY Qwen4-35B-A3B GGUF with the patched
    llama.cpp:  llama-server -m model.gguf --shard looped-qwen4-loop.gguf"""
    import gguf
    new, start, end, counts = collect(bundle_dirs, None, None, passes, omega)
    writer = gguf.GGUFWriter(dst, arch=ARCH)
    writer.add_type("looped-qwen4-loop")
    writer.add_name("Looped Qwen4-35B-A3B loop files (Open-Channel v4, Jason Titus, MIT)")
    writer.add_uint32(f"{ARCH}.loop.count", passes)
    writer.add_uint32(f"{ARCH}.loop.start", start)
    writer.add_uint32(f"{ARCH}.loop.end", end)
    for name, arr in new.items():
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    progress(f"wrote {dst}: {len(new)} loop tensors ({sum(a.nbytes for a in new.values()) / 2**20:.1f} MB), "
             f"core [{start}, {end}), bundles {sorted(counts)}, default passes {passes}")


def add_loop(src: str, dst: str, bundle_dirs: list[Path], passes: int = 2, omega=None, progress=print) -> None:
    import gguf

    reader = gguf.GGUFReader(src)
    arch = reader.fields["general.architecture"].contents()
    if arch != ARCH:
        raise ValueError(f"{src} is {arch!r}, expected {ARCH!r} (Qwen4-35B-A3B)")
    if any(f.name.startswith(f"{ARCH}.loop.") for f in reader.fields.values()):
        raise ValueError(f"{src} already has loop keys")
    hidden = int(reader.fields[f"{ARCH}.embedding_length"].contents())
    hc = int(reader.fields[f"{ARCH}.hyper_connection.count"].contents()) if f"{ARCH}.hyper_connection.count" in reader.fields else None
    if hc is None:
        cand = [f.name for f in reader.fields.values() if "hyper" in f.name and "count" in f.name]
        hc = int(reader.fields[cand[0]].contents())
    new, start, end, counts = collect(bundle_dirs, hidden, hc, passes, omega)

    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=st)
    writer.add_uint32(f"{ARCH}.loop.count", passes)
    writer.add_uint32(f"{ARCH}.loop.start", start)
    writer.add_uint32(f"{ARCH}.loop.end", end)
    if omega is not None:  # else the per-pass defaults in loop.info apply
        writer.add_float32(f"{ARCH}.loop.cd_omega", float(omega))

    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, arr in new.items():
        writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    done, total = 0, sum(t.n_bytes for t in reader.tensors)
    for t in reader.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
        done += t.n_bytes
    for arr in new.values():
        writer.write_tensor_data(arr)
    writer.close()
    progress(f"wrote {dst}: {len(reader.tensors)} model tensors + {len(new)} loop tensors "
             f"({sum(a.nbytes for a in new.values()) / 2**20:.1f} MB), bundles {sorted(counts)}, default passes {passes}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="looped-qwen4 gguf-add-loop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--passes", type=int, default=2, help="passes used when no override is given (default 2)")
    ap.add_argument("--bundles", default="2,3", help="which loop bundles to embed (default 2,3)")
    ap.add_argument("--loop-dir", default=None, help="local folder with default_t2/ default_t3/ (else pinned download)")
    ap.add_argument("--loopcd-omega", type=float, default=None, help="LoopCD strength baked in (default 0.20 at 2 passes, 0.15 at 3)")
    a = ap.parse_args(argv)
    from .sidecar import resolve_sidecar
    dirs = [resolve_sidecar(int(T), None, a.loop_dir) for T in a.bundles.split(",")]
    add_loop(a.src, a.dst, dirs, passes=a.passes, omega=a.loopcd_omega)


def main_make(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="looped-qwen4 gguf-make-loop",
                                 description="Write the ~24 MB loop-only GGUF (load with llama-server --shard)")
    ap.add_argument("dst", nargs="?", default="looped-qwen4-loop.gguf")
    ap.add_argument("--passes", type=int, default=2, help="passes used when no override is given (default 2)")
    ap.add_argument("--bundles", default="2,3")
    ap.add_argument("--loop-dir", default=None, help="local folder with default_t2/ default_t3/ (else pinned download)")
    ap.add_argument("--loopcd-omega", type=float, default=None, help="default 0.20 at 2 passes, 0.15 at 3")
    a = ap.parse_args(argv)
    from .sidecar import resolve_sidecar
    dirs = [resolve_sidecar(int(T), None, a.loop_dir) for T in a.bundles.split(",")]
    make_loop_file(a.dst, dirs, passes=a.passes, omega=a.loopcd_omega)


if __name__ == "__main__":
    main(sys.argv[1:])
