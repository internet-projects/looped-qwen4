"""Short model names -> files, with a stand-in Hugging Face cache (no download, no MLX)."""
import contextlib, io, os, sys, tempfile
from pathlib import Path
HUB = Path(tempfile.mkdtemp()); os.environ["HF_HUB_CACHE"] = str(HUB)   # before huggingface_hub is imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from looped_qwen4_mlx.cli import GGUF_QUANTS, default_model, expand_model

R = "netprojects/Qwen4-35B-A3B-GGUF:Qwen4-35B-A3B-"; OLD, NEW = R + "Q3_K_XL.gguf", R + "LayerFit-Q3_K_XL.gguf"
SNAP = HUB / "models--netprojects--Qwen4-35B-A3B-GGUF" / "snapshots"
fails = []
def check(name, model, want, note=False):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        got = expand_model(model)
    ok = got == want and ("already have" in err.getvalue()) == note
    print(("PASS " if ok else "FAIL ") + name, "" if ok else (got, err.getvalue())); (None if ok else fails.append(name))
def disk(rev, f): return str(SNAP / rev / f.split(":")[1])
def put(rev, f):
    (SNAP / rev).mkdir(parents=True, exist_ok=True); (SNAP / rev / f.split(":")[1]).write_bytes(b"x")

check("empty cache: Q3_K_XL is the new file", "Q3_K_XL", NEW)
check("lower case", "q3_k_xl", NEW)
check("empty cache: Q2_K_XL is the new file", "Q2_K_XL", R + "LayerFit-Q2_K_XL.gguf")
for q in GGUF_QUANTS:
    if q not in ("Q2_K_XL", "Q3_K_XL"): check(f"{q} unchanged", q, f"{R}{q}.gguf")
check("full name of the new file", "layerfit-q3_k_xl", NEW)
check("repo:file is left alone", OLD, OLD)
check("a path is left alone", "x/Q3_K_XL.gguf", "x/Q3_K_XL.gguf")
put("a", R + "Q4_K_XL.gguf"); check("another file on disk changes nothing", "Q3_K_XL", NEW)
put("a", OLD); check("only the old file on disk: open it from there", "Q3_K_XL", disk("a", OLD), note=True)
check("old on disk, new one asked for", "LayerFit-Q3_K_XL", NEW)
put("b", R + "Q8_0.gguf"); check("old file in an older revision", "Q3_K_XL", disk("a", OLD), note=True)
put("b", NEW); check("both on disk: the new one", "Q3_K_XL", NEW)
(SNAP / "b" / NEW.split(":")[1]).unlink(); (SNAP / "b" / NEW.split(":")[1]).symlink_to("missing"); check("dead link to the new file: keep the old", "Q3_K_XL", disk("a", OLD), note=True)
put("a", R + "Q2_K_XL.gguf"); check("only the old Q2_K_XL on disk: open it from there", "Q2_K_XL", disk("a", R + "Q2_K_XL.gguf"), note=True)
assert default_model(True) == R + "Q4_K_XL.gguf"

# a file that has left main is taken from the older-files branch
import huggingface_hub
from huggingface_hub.utils import EntryNotFoundError
from looped_qwen4_mlx.gguf_runner import resolve_gguf
calls = []
def fake(repo, f, revision=None):
    calls.append(revision)
    if revision is None and "LayerFit" not in f: raise EntryNotFoundError("404")
    return f"{revision or 'main'}/{f}"
real, huggingface_hub.hf_hub_download = huggingface_hub.hf_hub_download, fake
for m, want, n in ((OLD, "older-files/Qwen4-35B-A3B-Q3_K_XL.gguf", 2), (NEW, "main/Qwen4-35B-A3B-LayerFit-Q3_K_XL.gguf", 1),
                   (disk("a", OLD), str(Path(disk("a", OLD)).resolve()), 0)):
    calls.clear(); ok = resolve_gguf(m) == want and len(calls) == n
    print(("PASS " if ok else "FAIL ") + "resolve " + want); (None if ok else fails.append(want))
huggingface_hub.hf_hub_download = real
print("ALL PASS" if not fails else f"FAILED: {fails}"); sys.exit(bool(fails))
