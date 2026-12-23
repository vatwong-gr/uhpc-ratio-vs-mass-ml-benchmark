"""
verify_data.py
--------------
SHA-256 integrity verification for all raw data files, checked against
DATA_SOURCES.md before anything is loaded.

WHY THIS EXISTS
Every file is verified by SHA-256 against
DATA_SOURCES.md before use. Raw files are IMMUTABLE -- if a file's hash
does not match the reference, either the download is corrupted or someone
(accidentally) modified it, e.g. by re-saving it in Excel. Either way,
training on it would make results non-reproducible and non-auditable, so
the pipeline refuses to proceed.

DESIGN
- DATA_SOURCES.md is the single source of truth (hashes are NOT duplicated
  in code). This module parses its markdown tables: any row whose second
  column is a 64-char hex string is treated as (filename, expected_hash).
- verify_file() checks one file; verify_required() checks a list and raises
  with a clear message on the first failure.

USAGE
    from scripts.verify_data import verify_required
    verify_required(["Mahjoubi2021_V1_labeled.xlsx"], data_dir="data/raw")
"""

import hashlib
from pathlib import Path

# DATA_SOURCES.md sits in the repo root, one level above scripts/
DATA_SOURCES_PATH = Path(__file__).resolve().parents[1] / "DATA_SOURCES.md"


def compute_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file in 1 MB chunks (works for files of any size)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def _is_sha256(s: str) -> bool:
    s = s.strip().lower()
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def load_expected_hashes(md_path: str | Path = DATA_SOURCES_PATH) -> dict[str, str]:
    """
    Parse DATA_SOURCES.md. Any markdown table row where column 2 is a
    64-character hex string is treated as: filename -> expected hash.
    """
    md_path = Path(md_path)
    if not md_path.exists():
        raise FileNotFoundError(
            f"{md_path} not found -- cannot verify data integrity without it."
        )
    expected: dict[str, str] = {}
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and _is_sha256(cells[1]):
            expected[cells[0]] = cells[1].lower()
    if not expected:
        raise ValueError(f"No (filename, sha256) rows found in {md_path}.")
    return expected


def verify_file(path: str | Path, expected_hash: str) -> str:
    """
    Verify one file. Returns the computed hash on success.
    Raises RuntimeError with a clear, actionable message on mismatch.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file missing: {path}")
    actual = compute_sha256(path)
    if actual != expected_hash.strip().lower():
        raise RuntimeError(
            f"SHA-256 MISMATCH for {path.name}!\n"
            f"  expected: {expected_hash}\n"
            f"  actual:   {actual}\n"
            f"The file differs from the reference in DATA_SOURCES.md.\n"
            f"Most common cause: the file was re-saved (e.g. opened in Excel\n"
            f"and saved). Raw files are IMMUTABLE -- re-download a clean copy.\n"
            f"DO NOT TRAIN on this file until resolved."
        )
    return actual


def verify_required(filenames: list[str], data_dir: str | Path = "data/raw") -> dict[str, str]:
    """
    Verify a list of required files inside data_dir against DATA_SOURCES.md.
    Returns {filename: verified_hash} -- run.py stores this in the config
    snapshot so every run records exactly which file bytes it used.
    """
    expected = load_expected_hashes()
    data_dir = Path(data_dir)
    verified: dict[str, str] = {}
    for name in filenames:
        if name not in expected:
            raise KeyError(
                f"{name} has no entry in DATA_SOURCES.md -- add its hash "
                f"before using it in the pipeline."
            )
        verified[name] = verify_file(data_dir / name, expected[name])
        print(f"  [verify_data] OK  {name}  sha256={verified[name][:12]}...")
    return verified


if __name__ == "__main__":
    # Standalone check of three of the four input workbooks (the Tier B-FS file is checked by data_prep.load_tier_bfs):
    files = [
        "Mahjoubi2021_V1_labeled.xlsx",
        "MSU_RPC_2026_v1schema.xlsx",
        "Marani810_testready_v1schema.xlsx",
    ]
    verify_required(files)
    print("All files verified.")
