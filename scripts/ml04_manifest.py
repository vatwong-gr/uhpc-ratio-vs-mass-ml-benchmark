"""Package an ML04 run: snapshot the code, then hash and inventory every file.

Run last, so the manifest covers the complete output set. Order of a main run:
run_ml04, ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest; after run_ml04 --as-published,
ml04_manifest only.

    python -m scripts.ml04_manifest runs/<run folder>
"""

import hashlib
import shutil
import sys
from pathlib import Path

try:
    from scripts.r2_final_grids import PART4_DIR
    from scripts import ml04_features as feat
except ImportError:
    from r2_final_grids import PART4_DIR
    import ml04_features as feat

# Every script an ML04 run imports or calls: the ML04 commands (benchmark,
# finalize, calibration seeds, SHAP, ratio-keyed run, repeated benchmark,
# figures, provenance, manifest, input-matrix exporter), the ML04 modules
# behind them and the ML01 modules they import.
SCRIPTS = [
    "ml04_ratios.py", "ml04_features.py",
    "ml04_predict.py", "ml04_finalize.py", "ml04_seeds.py", "ml04_figures.py", "ml04_shap.py",
    "ml04_ratiokey.py", "ml04_repeats.py",
    "ml04_manifest.py", "run_ml04.py",
    "ml04_provenance.py", "export_input_matrices_ml04.py",
    "data_prep.py", "models.py", "evaluate.py", "conformal.py", "visualize.py",
    "verify_data.py", "revision_provenance.py", "r2_final_grids.py",
    "r2_conformal.py", "__init__.py",
]
# Files outside scripts/, by their path from the repository root: config.yaml;
# DATA_SOURCES.md, which holds the SHA-256 values the data files are checked
# against; Part 4's run_config.json, which the grids are read from.
ROOT_FILES = ["config.yaml", "DATA_SOURCES.md", (PART4_DIR / "run_config.json").as_posix()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_environment(run_dir: Path):
    """Record the interpreter and installed packages.

    The fold-assignment discrepancy in the first pass came down to a
    scikit-learn version difference between machines, which wasn't visible
    because nothing recorded the environment. This closes that gap.
    """
    import platform
    import subprocess

    lines = [
        f"python: {platform.python_version()}",
        f"platform: {platform.platform()}",
        "",
    ]
    for mod in ("sklearn", "numpy", "pandas", "scipy", "shap", "mapie",
                "xgboost", "lightgbm", "catboost", "matplotlib"):
        try:
            m = __import__(mod)
            lines.append(f"{mod}: {getattr(m, '__version__', 'unknown')}")
        except Exception:
            lines.append(f"{mod}: not installed")
    lines.append("\n--- pip freeze ---")
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                capture_output=True, text=True, timeout=120)
        lines.append(freeze.stdout.strip())
    except Exception as e:
        lines.append(f"pip freeze unavailable: {e}")

    (run_dir / "environment.txt").write_text("\n".join(lines) + "\n")


def build_manifest(run_dir, spec_checksum=None):
    run_dir = Path(run_dir)
    scripts_dir = Path(__file__).resolve().parent
    repo_root = scripts_dir.parent

    _write_environment(run_dir)

    snapshot = run_dir / "code_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SCRIPTS:
        src = scripts_dir / name
        if src.exists():
            shutil.copy2(src, snapshot / name)
            copied.append(name)
    for name in ROOT_FILES:
        src = repo_root / name
        if src.exists():
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, snapshot / name)
            copied.append(name)
    missing = [name for name in SCRIPTS + ROOT_FILES if name not in copied]
    if missing:
        print(f"Manifest: not found, so not in the snapshot: {missing}")

    skip = {"RUN_INVENTORY.md", "SHA256SUMS.txt"}
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name not in skip)

    with open(run_dir / "SHA256SUMS.txt", "w") as fh:
        for p in files:
            fh.write(f"{_sha256(p)}  {p.relative_to(run_dir).as_posix()}\n")

    with open(run_dir / "RUN_INVENTORY.md", "w") as fh:
        fh.write("# ML04 Tier A2 -- Run Inventory\n\n")
        if spec_checksum:
            fh.write(f"RUN_SPEC version followed: checksum `{spec_checksum}`\n")
            fh.write("Spec superseded by `0d2b2b69` after this run; "
                     "changes are recorded numbers only, no change to the protocol.\n\n")
        fh.write(f"Total files: {len(files)}\n")
        fh.write(f"Code snapshot: {len(copied)} files in `code_snapshot/`\n\n## Files\n\n")
        for p in files:
            fh.write(f"- `{p.relative_to(run_dir).as_posix()}`\n")

    print(f"Manifest: {len(files)} files hashed; {len(copied)} code files snapshotted.")
    print(f"Wrote RUN_INVENTORY.md + SHA256SUMS.txt in {run_dir}/")


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else feat.DEFAULT_RUN_DIR
    checksum = sys.argv[2] if len(sys.argv) > 2 else None
    feat.require_run_folder(run)   # the run folder lies under runs/
    feat.require_run_ml04_record(run, "ml04_manifest")   # and holds a run_ml04 record
    build_manifest(run, checksum)
