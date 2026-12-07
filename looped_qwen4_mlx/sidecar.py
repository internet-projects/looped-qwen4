"""Find the loop files (Open-Channel v4 sidecar) for a given number of passes.

Search order:
  1. --loop-dir given by the user (a bundle folder, or a folder holding default_t2/ and default_t3/)
  2. <model>/loop/  (a build that ships the loop files next to its weights)
  3. our mirror on Hugging Face: netprojects/Looped-Qwen4, folder Qwen4-35B-A3B/mlx/default_t2|t3
     (same files as 4, one folder per model of the series)
  4. the pinned upstream release on Hugging Face (MIT):
     sliderforthewin/Looped-Qwen4-35B-A3B @ SIDECAR_REVISION, folder mlx/default_t2 or mlx/default_t3
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

SIDECAR_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
SIDECAR_REVISION = "bdabe89eb9e7092e92821529d646ede5bf5c368d"   # v2.2, 7 Dec 2026
LOOP_REPO = "netprojects/Looped-Qwen4"   # one folder per model of the series
LOOP_MODEL = "Qwen4-35B-A3B"
BUNDLE_FILES = ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors")


def _is_bundle(d: Path) -> bool:
    return all((d / f).is_file() for f in BUNDLE_FILES)


def bundle_name(passes: int) -> str:
    # Trained recipes exist for 2 and 3 passes; 3 is the most the release supports.
    if passes not in (2, 3):
        raise ValueError("loop files exist for 2 or 3 passes only (use --passes 1 for the plain model)")
    return f"default_t{passes}"


def _pick(root: Path, passes: int) -> Optional[Path]:
    name = bundle_name(passes)
    for cand in (root / name, root / "mlx" / name):
        if _is_bundle(cand):
            return cand
    if _is_bundle(root):
        return root
    return None


def resolve_sidecar(passes: int, model_dir: Optional[Path] = None, loop_dir: Optional[str] = None,
                    allow_download: bool = True) -> Path:
    if loop_dir:
        got = _pick(Path(loop_dir).expanduser(), passes)
        if got is None:
            raise FileNotFoundError(f"no {bundle_name(passes)} loop files under {loop_dir}")
        return got
    if model_dir is not None:
        got = _pick(Path(model_dir) / "loop", passes)
        if got is not None:
            return got
    if not allow_download:
        raise FileNotFoundError("no local loop files and downloads are off")
    from huggingface_hub import snapshot_download
    name = bundle_name(passes)
    try:
        root = snapshot_download(LOOP_REPO, allow_patterns=[f"{LOOP_MODEL}/mlx/{name}/*"])
        got = _pick(Path(root) / LOOP_MODEL / "mlx", passes)
        if got is not None:
            return got
    except Exception:
        pass  # mirror not reachable: use the upstream release
    root = snapshot_download(SIDECAR_REPO, revision=SIDECAR_REVISION,
                             allow_patterns=[f"mlx/{name}/*"])
    got = _pick(Path(root) / "mlx", passes)
    if got is None:
        raise FileNotFoundError(f"{SIDECAR_REPO}@{SIDECAR_REVISION[:8]} has no mlx/{name}")
    return got
