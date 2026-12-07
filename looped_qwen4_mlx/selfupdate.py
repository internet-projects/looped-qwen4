"""Keep the tool current: once a day, compare this version with the one on GitHub main and, if GitHub has a
newer one, upgrade with pip and run the command again on the new version.

Skipped when: LOOPED_QWEN4_NO_UPDATE=1, --offline, an editable/source checkout, GitHub not reachable, or pip
missing (then it only prints the upgrade command). A failed upgrade never stops the command.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__

REPO = "internet-projects/looped-qwen4"
PKG = "looped-qwen4-mlx"
CHECK_SECONDS = 24 * 3600


def _vt(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _install_spec() -> str:
    import importlib.util
    extras = [e for e, mod in (("mlx", "mlx"), ("gguf", "gguf")) if importlib.util.find_spec(mod)]
    ex = f"[{','.join(extras)}]" if extras else ""
    url = os.environ.get("LOOPED_QWEN4_TOOL_URL", f"git+https://github.com/{REPO}")
    return f"{PKG}{ex} @ {url}"


def _installed_from_git() -> bool:
    """True only for a normal pip install from the git URL (not editable, not a source checkout)."""
    try:
        from importlib.metadata import distribution
        du = distribution(PKG).read_text("direct_url.json")
    except Exception:
        return False
    if not du:
        return False
    d = json.loads(du)
    return "vcs_info" in d and not d.get("dir_info", {}).get("editable")


def _latest_version() -> str | None:
    cache = Path(os.environ.get("LOOPED_QWEN4_CACHE", Path.home() / ".cache" / "looped-qwen4"))
    state = cache / "tool-latest.json"
    try:
        st = json.loads(state.read_text())
        if time.time() - st["checked"] < CHECK_SECONDS:
            return st["version"]
    except Exception:
        pass
    try:
        url = f"https://raw.githubusercontent.com/{REPO}/main/pyproject.toml"
        txt = urllib.request.urlopen(url, timeout=5).read().decode()
        v = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M).group(1)
    except Exception:
        return None
    try:
        cache.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"version": v, "checked": time.time()}))
    except OSError:
        pass
    return v


def maybe_update(argv: list) -> None:
    """Upgrade and re-run the command if GitHub main has a newer version. Returns only if nothing was done."""
    if os.environ.get("LOOPED_QWEN4_NO_UPDATE") == "1" or "--offline" in argv or not _installed_from_git():
        return
    latest = _latest_version()
    if not latest or _vt(latest) <= _vt(__version__):
        return
    spec = _install_spec()
    print(f"[looped-qwen4] updating the tool {__version__} -> {latest} "
          f"(turn off with LOOPED_QWEN4_NO_UPDATE=1)", file=sys.stderr)
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", spec], timeout=900)
        ok = r.returncode == 0
    except Exception:
        ok = False
    if not ok:
        try:  # do not retry on every run: ask again tomorrow
            st = Path(os.environ.get("LOOPED_QWEN4_CACHE", Path.home() / ".cache" / "looped-qwen4")) / "tool-latest.json"
            st.write_text(json.dumps({"version": __version__, "checked": time.time()}))
        except OSError:
            pass
        print(f"[looped-qwen4] could not update automatically; run:  pip install -U \"{spec}\"", file=sys.stderr)
        return
    env = dict(os.environ, LOOPED_QWEN4_NO_UPDATE="1")
    code = "import sys; from looped_qwen4_mlx.cli import main; sys.exit(main(sys.argv[1:]))"
    try:
        rc = subprocess.call([sys.executable, "-c", code, *argv], env=env)
    except KeyboardInterrupt:
        rc = 130
    sys.exit(rc)
