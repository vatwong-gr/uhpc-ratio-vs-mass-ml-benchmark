"""Provenance checks shared by the revision scripts.

The git state is read before anything is written, and generated output under
runs/ is ignored -- the same rule run.py uses -- so a run's own output folder
cannot mark the tree dirty. If code or other tracked files are uncommitted,
the run stops: commit first, then run.
"""

import platform
import subprocess
from pathlib import Path


def git_state():
    """Commit and cleanliness of the working tree, ignoring runs/."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, check=True).stdout.splitlines()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "dirty": None}
    changes = [line for line in status
               if not line[3:].strip().strip('"').replace("\\", "/").startswith("runs/")]
    return {"commit": commit, "branch": branch, "dirty": bool(changes),
            "uncommitted": changes}


def require_clean(allow_dirty=False):
    """Record the git state; stop if anything outside runs/ is uncommitted."""
    state = git_state()
    if state.get("dirty") and not allow_dirty:
        listing = "\n  ".join(state["uncommitted"])
        raise RuntimeError("Uncommitted changes outside runs/ -- commit (or move) them "
                           f"before running:\n  {listing}")
    return state


def record_environment(out_dir):
    """Write environment.txt: Python, platform, CPU threads, key package
    versions and the full pip freeze."""
    import os
    import sys
    lines = [f"python: {platform.python_version()}", f"platform: {platform.platform()}",
             f"cpu_threads: {os.cpu_count()}"]
    for mod in ("sklearn", "numpy", "pandas", "xgboost", "lightgbm", "catboost",
                "mapie", "shap"):
        try:
            lines.append(f"{mod}: {__import__(mod).__version__}")
        except Exception:
            lines.append(f"{mod}: not installed")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                            capture_output=True, text=True).stdout
    lines += ["", "--- pip freeze ---", freeze.strip()]
    (Path(out_dir) / "environment.txt").write_text("\n".join(lines) + "\n")


def check_environment(official_dir, out_dir):
    """Record the environment and stop if scikit-learn differs from the
    reference run (runs/2026-07-31_142807_fc-ff): GroupKFold assigns groups to folds differently across
    versions, which would change the folds and make the comparison invalid."""
    import sklearn
    record_environment(out_dir)

    env = Path(official_dir) / "environment.txt"
    if env.exists():
        official = next((l.split("==")[1].strip() for l in env.read_text().splitlines()
                         if l.lower().startswith("scikit-learn==")), None)
        if official and official != sklearn.__version__:
            raise RuntimeError(f"scikit-learn {sklearn.__version__} is installed but the "
                               f"official run used {official}; fold assignments would "
                               f"differ. Activate the rpc_ml_2026 environment.")
