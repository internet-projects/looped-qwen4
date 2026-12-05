import sys, json, tempfile, importlib.util
from pathlib import Path
import mlx.core as mx
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'kit')); sys.path.insert(0, str(HERE.parent))
from tiny_model import tiny
import looped_qwen4_mlx as L
spec=importlib.util.spec_from_file_location("his", HERE/'ref'/'his_mlx_sidecar.py'); his=importlib.util.module_from_spec(spec); spec.loader.exec_module(his)

HC,H,CS,CE,MIX,T=4,64,4,8,[5,7],3
def make_sidecar(d, scale=0.3, compat=False):
    mx.random.seed(1); r=8; w={}
    n=lambda *s: (scale*mx.random.normal(s))
    w["workspace_entry.norm_s.weight"]=n(HC,H); w["workspace_entry.norm_a.weight"]=n(HC,H)
    w["workspace_entry.entry_a_t"]=n(2*HC*H,r).astype(mx.bfloat16); w["workspace_entry.entry_b_t"]=n(r,HC*H).astype(mx.bfloat16)
    for p in range(1,T):
        gs=n(HC,H); gm=n(HC,H)
        w[f"pass.{p}.workspace_entry.gs_tanh"]=mx.tanh(gs)
        if compat: w[f"pass.{p}.workspace_entry.gm"]=mx.tanh(gm)
        else: w[f"pass.{p}.workspace_entry.gm"]=gm; w[f"pass.{p}.workspace_entry.gm_tanh"]=mx.tanh(gm)
    for lid in MIX:
        w[f"mixer.{lid}.norm.weight"]=n(HC,H); w[f"mixer.{lid}.mix_a_t"]=n(HC*H,r).astype(mx.bfloat16); w[f"mixer.{lid}.mix_b_t"]=n(r,HC*H).astype(mx.bfloat16)
        for p in range(1,T):
            g=n(HC,H); dk=n(HC,H)
            if compat: w[f"pass.{p}.mixer.{lid}.gamma"]=mx.tanh(g); w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"]=1+mx.tanh(dk)
            else:
                w[f"pass.{p}.mixer.{lid}.gamma"]=g; w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"]=1+dk
                w[f"pass.{p}.mixer.{lid}.gamma_tanh"]=mx.tanh(g); w[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"]=1+mx.tanh(dk)
    meta=dict(format="mlx_serve_looped_qwen4_exp_v1",num_passes=T,core_start=CS,core_end=CE,hc_count=HC,hidden_size=H,mixer_layers=MIX,
              mixer_source="core_exit",s_hat_mode="rms_match",delta_rms_match=True,sushi_compat=compat,loop_cd_omega=0.15,loop_cd_ref="first",loop_cd_rms_mode="per_stream")
    mx.save_safetensors(str(d/"loop_adapter_mlx.safetensors"),w); (d/"loop_adapter_mlx.json").write_text(json.dumps(meta))

def mad(a,b): return float(mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))))

def gen(lm, ids, steps=6, cache=True):
    """greedy decode; returns per-step logits (last position)."""
    outs=[]
    if cache:
        c=lm.make_cache(); lm._position_ids=None; lm._rope_deltas=None
        lg=lm(mx.array([ids]),cache=c).logits[:,-1]; outs.append(lg)
        for _ in range(steps):
            t=int(mx.argmax(lg,-1).item()); ids=ids+[t]
            lg=lm(mx.array([[t]]),cache=c).logits[:,-1]; outs.append(lg)
    else:
        for s in range(steps+1):
            lm._position_ids=None; lm._rope_deltas=None
            lg=lm(mx.array([ids]),cache=lm.make_cache()).logits[:,-1]; outs.append(lg)
            ids=ids+[int(mx.argmax(lg,-1).item())]
    mx.eval(outs); return outs, ids

fails=0
def check(name, ok, info=""):
    global fails; fails+= not ok; print(("PASS" if ok else "FAIL"), name, info)

tmp=Path(tempfile.mkdtemp())
for compat in (False, True):
    d=tmp/f"sc{int(compat)}"; d.mkdir(); make_sidecar(d, compat=compat)
    sc=L.LoopSidecar.load(d); ref=his.MlxLoopedQwen4Adapter.from_pretrained(d, backend="mlx")
    a=mx.random.normal((1,5,HC*H)); s=mx.random.normal((1,5,HC*H))*2; hcur=mx.random.normal((1,5,HC*H))
    if not compat:  # his loader targets the mlx/ (non-compat) bundles only
        check("entry matches his reference", mad(sc.entry(1,a,s), ref.apply_workspace_entry(1,a,s))<1e-5)
        check("mixer matches his reference", mad(sc.mixer(2,5,hcur,s), ref.apply_mixer(2,5,hcur,s))<1e-5)
        check("loopcd matches his reference", mad(sc.loop_cd(hcur,s,0.15), ref.apply_loop_cd(hcur,s,omega=0.15))<1e-5)
        sc_v4=sc
    else:  # sushi-compat bundle (pre-folded tanh) must give the same math as the v4 bundle
        check("compat bundle entry equals v4 bundle", mad(sc.entry(1,a,s), sc_v4.entry(1,a,s))<1e-5)
        check("compat bundle mixer equals v4 bundle", mad(sc.mixer(2,5,hcur,s), sc_v4.mixer(2,5,hcur,s))<1e-5)

sc=L.LoopSidecar.load(tmp/"sc0")
prompt=[3,17,42,99,5,250,11,64,8]
stock=tiny()
base,_=gen(stock, prompt)
bfull,_=gen(stock, prompt, cache=False)
print("stock cached vs full max", max(mad(x,y) for x,y in zip(base,bfull)))
lm=tiny()
L.enable_loop(lm, sc, passes=1, force_loop_path=True)
t1,_=gen(lm, prompt)
check("T=1 loop path equals stock (prefill + 6 decode)", all(mad(x,y)==0.0 for x,y in zip(base,t1)), f"max {max(mad(x,y) for x,y in zip(base,t1))}")
L.enable_loop(lm, sc, passes=1)
t1b,_=gen(lm, prompt)
check("passes=1 restores stock exactly", all(mad(x,y)==0.0 for x,y in zip(base,t1b)))
for TT in (2,3):
    L.enable_loop(lm, sc, passes=TT, omega=0.0)
    cached,ids_c=gen(lm, prompt); full,ids_f=gen(lm, prompt, cache=False)
    m=max(mad(x,y) for x,y in zip(cached,full))
    check(f"T={TT} cached decode equals full recompute", m<1e-3 and ids_c==ids_f[:len(ids_c)], f"max {m:.2e}")
    check(f"T={TT} changes logits vs stock", mad(cached[0],base[0])>1e-3, f"{mad(cached[0],base[0]):.3f}")
    nc=len(lm.make_cache()); check(f"T={TT} cache count", nc==12+(TT-1)*4, str(nc))
L.enable_loop(lm, sc, passes=3)  # meta omega 0.15
cd,_=gen(lm, prompt); nocd,_=None,None
L.enable_loop(lm, sc, passes=3, omega=0.0); nocd,_=gen(lm, prompt)
check("LoopCD omega changes output", mad(cd[0],nocd[0])>1e-4)
L.enable_loop(lm, sc, passes=3); cdf,_=gen(lm, prompt, cache=False)
check("T=3 + LoopCD cached equals full recompute", max(mad(x,y) for x,y in zip(cd,cdf))<1e-3)
print("FAILS", fails); sys.exit(1 if fails else 0)
