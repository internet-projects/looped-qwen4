"""Emulates oMLX's vendored Qwen4 code (pending hyper-connection writes) on the tiny model and checks
the looped forward gives the same result as with immediate writes."""
import sys, tempfile, types
from pathlib import Path
import mlx.core as mx
HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(HERE), str(HERE.parent/'kit')]
src=open(HERE/'test_loop_tiny.py').read().split("fails=0")[0]
g={'__file__':str(HERE/'test_loop_tiny.py')}; exec(src,g)
L=g['L']; tiny=g['tiny']; gen=g['gen']; mad=g['mad']
import mlx_vlm.models.qwen4_exp.language as mod
def _hc_write(res, branch, weights):
    inj = branch[..., None, :] * weights[..., None]
    return res + inj.reshape(*res.shape)
mod._hc_write=_hc_write; mod.hc_fused=types.SimpleNamespace(write_enabled=lambda: True)
Base=mod.Qwen4ExpDecoderLayer; MixBase=mod.Qwen4ExpGatedResidual
class Deferred(Base):
    def __call__(self, x, input_ids, mask=None, cache=None, position_ids=None, write=None, defer_write=False, **k):
        if write is not None: x=_hc_write(x,*write)
        y=Base.__call__(self, x, input_ids, mask, cache, position_ids)
        if not defer_write: return y
        H=y.shape[-1]//4; branch=y[..., :H]*SPLIT; gate=mx.ones((*y.shape[:-1],4), y.dtype)
        return y-_hc_write(mx.zeros_like(y),branch,gate), branch, gate
class Mixer(MixBase):
    def __call__(self, x, write=None, target_verify=False):
        if write is None: return MixBase.__call__(self, x)
        x=_hc_write(x,*write); return MixBase.__call__(self, x), x
d=Path(tempfile.mkdtemp()); g['make_sidecar'](d); sc=L.LoopSidecar.load(d)
ref=tiny(); dm=tiny()
for layer in dm.model.layers: layer.__class__=Deferred
dm.model.hyper_connection_mixer.__class__=Mixer
fails=0
import os; SPLIT=float(os.environ.get("SPLIT","0.25"))
prompt=[3,17,42,99,5,250,11,64,8]
for T in (1,2,3):
    L.enable_loop(ref, sc, passes=T, omega=0.15, force_loop_path=True)
    L.enable_loop(dm, sc, passes=T, omega=0.15, force_loop_path=True)
    a,ia=gen(ref,prompt); b,ib=gen(dm,prompt)
    m=max(mad(x,y) for x,y in zip(a,b)); ok=m<1e-3 and ia==ib; fails+=not ok
    print("PASS" if ok else "FAIL", f"deferred writes T={T} equals immediate writes", f"max {m:.1e}", ia==ib, [f"{mad(x,y):.0e}" for x,y in zip(a,b)])
print("FAILS",fails); sys.exit(1 if fails else 0)
