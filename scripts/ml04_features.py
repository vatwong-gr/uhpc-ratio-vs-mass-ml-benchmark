"""Feature matrices for the two ML04 arms.

Arm A is the absolute-mass representation -- identical to ML01's FULL feature
set, so we just reuse data_prep.build_X_y. Arm B is the ratio representation:
the 16 ratio columns plus curing age (17 inputs). Age isn't a ratio, but it's
kept in both arms so the comparison isolates representation rather than
information content.

Everything here is additive -- no ML01 function is modified, and the ratio math
lives entirely in ml04_ratios so there's a single source of truth.
"""

import functools
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts.ml04_ratios import (v1_to_ratio16, screen_v3, compute_binder, RATIO16,
                                     NONFIBRE14, SCREEN_TOLERANCE)
    from scripts import data_prep as dp, models as M
    from scripts.r2_final_grids import load_final_grids, PART4_DIR
    from scripts.revision_provenance import require_clean
    from scripts.verify_data import verify_required
except ImportError:  # allow running as a plain script from scripts/
    from ml04_ratios import (v1_to_ratio16, screen_v3, compute_binder, RATIO16, NONFIBRE14,
                             SCREEN_TOLERANCE)
    import data_prep as dp, models as M
    from r2_final_grids import load_final_grids, PART4_DIR
    from revision_provenance import require_clean
    from verify_data import verify_required

ARM_B_FEATURES = RATIO16 + ["curing_days"]
ARM_B_CATEGORICAL = ["cement_strength_mpa"]  # only categorical in the ratio set
ARM_B_NUMERIC = [c for c in ARM_B_FEATURES if c not in ARM_B_CATEGORICAL]
AGGREGATE_RULE = "sand_to_cm_ratio = (sand_kg_m3 + coarse_agg_kg_m3) / cm"

V3_FILE = "Mahjoubi2022_V3_labeled.xlsx"
# V3 screen on the corrected data (C1 and C5 on): rows per rule, in the order applied.
V3_EXPECTED = {"R-dup": 118, "R-C2twin": 1, "R-fibre": 25, "R-MK": 26, "R-family": 7,
               "headline": 202}
V3_FIBRE_MIN = 0.5  # smallest non-zero steel_fiber_vol_pct of the Arm B training rows

# The sensitivity run on V1 as published (C1 and C5 off) follows R2 Part 5.5:
# cross-validation only, the group split, these algorithms.
AS_PUBLISHED_ALGORITHMS = ("CatBoost", "XGBoost", "ExtraTrees", "Stack")
AS_PUBLISHED_SPLITS = ("group",)
AS_PUBLISHED_ROWS = {"fc": 618, "ff": 316}

# The model behind the conformal intervals, the V3 and MSU predictions and SHAP:
# the base of ML01 R2 Part 4 (run_r2_part4 --base), the same for both arms and
# both targets. ml04_seeds repeats the conformal step with two more bases.
BASE_MODEL = "CatBoost"

# A run folder lies under runs/ of the repository: the clean-tree check of every
# step leaves runs/ out, so a folder anywhere else would stop the next step.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = "runs/ml04_run"
SPLIT_MODES = ("group", "random")
TARGETS = ("fc", "ff")

# The FA/cm bands of the conformal intervals (ml04_finalize, ml04_seeds) and of
# the census run_ml04 prints. FA/cm = fly ash / cm is rounded to FA_DECIMALS
# decimals before the band is assigned, so that a value such as 0.30001 counts
# as 0.30 and lies in FA_low (the V1 training rows hold values between 0.30001
# and 0.30019). One rule for every command of a run: fa_cm_band.
FA_EDGES_RATIO = (0.0, 0.30)   # edges of the FA/cm bands
FA_DECIMALS = 3                # FA/cm is rounded to this many decimals first
BANDS = ("FA_zero", "FA_low", "FA_high")

# SHA-256 of Part 4's run_config.json, the record the grids are read from, in
# the two forms the committed file has in a checkout: LF line ends (the file as
# git stores it) and CRLF line ends (a Windows checkout). The same content.
PART4_RECORD_SHA256 = {
    "8d860a6fecffc41ebfead881337315e097c936d46077232a9a1b7f75b87833eb": "LF",
    "03e0c1040db3d0d76a881662c7d75468055ea967abc5869b53b32a7f01c00e7b": "CRLF",
}
# The check of Arm A against Part 4's fits (part4_check): the file, the model
# of ml04_finalize -> Part 4's model, the table written, the tolerance on q.
PART4_FITS = PART4_DIR / "conformal_fits.csv"
PART4_MODELS = {"CV_indomain": "CV_FULL", "external": "external_FULL"}
PART4_CHECK_FILE = "armA_part4_check.csv"
Q_TOLERANCE = 1e-9


def build_arm_A(target: str):
    """Absolute-mass features (ML01 FULL config, unchanged)."""
    df = dp.load_training(target, verify=False)
    X, y, numeric, categorical = dp.build_X_y(df, target, config="FULL")
    return df, X, y, numeric, categorical


def build_arm_B(target: str):
    """Ratio features (+ curing age) on the same rows as Arm A.

    Returns the aligned frame, X, y, the numeric/categorical column split, and
    the conversion report. Two guards enforce correctness: the row count must
    match Arm A exactly, and no ratio may come out undefined -- if either fails
    we stop rather than silently produce a mismatched or NaN-filled matrix.
    """
    df = dp.load_training(target, verify=False)
    ratio_df, report = v1_to_ratio16(df)

    ratio_df = ratio_df.reset_index(drop=True)
    df = df.reset_index(drop=True)
    ratio_df["curing_days"] = df["curing_days"].values

    if len(ratio_df) != len(df):
        raise AssertionError(
            f"Arm B has {len(ratio_df)} rows but Arm A has {len(df)}; "
            "a row was dropped in ratio conversion (likely zero binder)."
        )

    X = ratio_df[ARM_B_FEATURES].copy()
    y = df[dp.TARGETS[target]["target_col"]].copy()

    if X[ARM_B_NUMERIC].isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"Undefined ratio(s) in Arm B columns {bad}; stopping rather than "
            "guessing a fill value."
        )
    return df, X, y, ARM_B_NUMERIC, ARM_B_CATEGORICAL, report


def build_v3_screen():
    """The V3 screen (compressive), built in one place for run_ml04 and ml04_finalize.

    Returns (v3, screening, record): the V3 rows with data_flag ok, one screening
    row for each in file order (rules in ml04_ratios.screen_v3), and the counts
    for run_config.json. The screen belongs to the corrected data; there the rule
    counts are checked against V3_EXPECTED.
    """
    if not dp.R2_CORRECTIONS or dp.V1_AS_PUBLISHED:
        raise RuntimeError("the V3 screen is defined for the corrected data only "
                           "(R2_CORRECTIONS on, V1_AS_PUBLISHED off)")
    v1 = dp.load_training("fc", verify=False)
    v1_ratio, _ = v1_to_ratio16(v1)

    # The V1 rows C5 took out (C2), converted the same way. C1 does not reach them.
    raw = pd.read_excel(dp.DATA_DIR / dp.V1_FILE, sheet_name=dp.TARGETS["fc"]["sheet"])
    c5_rows = raw[raw["row_id"].isin(dp.R2_DROPPED["V1_fc"])]
    assert not (c5_rows["steel_fiber_pct"] == dp.C1_FROM).any(), "C1 applies to a C5-removed row"
    c5_ratio, _ = v1_to_ratio16(dp._add_merged_aggregate(c5_rows))

    v3 = pd.read_excel(dp.DATA_DIR / V3_FILE, sheet_name="Compressive strength")
    if "data_flag" in v3.columns:
        v3 = v3[v3["data_flag"] == "ok"].copy()

    screening, fibre_min = screen_v3(v1_ratio, c5_ratio, v3)
    counts = screening["rule"].replace("", "headline").value_counts().to_dict()
    assert fibre_min == V3_FIBRE_MIN, f"smallest non-zero training fibre is {fibre_min}, not {V3_FIBRE_MIN}"
    assert counts == V3_EXPECTED, f"V3 screen counts {counts}, expected {V3_EXPECTED}"
    record = {
        "rows_per_rule": {rule: int(counts[rule]) for rule in V3_EXPECTED},
        "family_rule_columns": list(NONFIBRE14),
        "smallest_nonzero_training_fibre": fibre_min,
        "missing_ratio_cells": {name: int(frame[RATIO16].isna().sum().sum()) for name, frame in
                                (("v1_training", v1_ratio), ("v1_removed_by_c5", c5_ratio), ("v3", v3))},
    }
    return v3, screening, record


def verify_inputs():
    """Check the SHA-256 of the data files of the case before anything is loaded.

    V1 always; for the corrected data also V3, the MSU sheet and the MSU target
    file (none of them is read for V1 as published). V1, V3 and MSU are checked
    against DATA_SOURCES.md by verify_data.verify_required, the MSU target file
    against data_prep.C6_SHA256. A mismatch, a missing file or a file without a
    registered hash stops the run. Returns {file name: SHA-256} for
    run_config.json.
    """
    if dp.V1_AS_PUBLISHED:
        return verify_required([dp.V1_FILE], data_dir=dp.DATA_DIR)
    hashes = verify_required([dp.V1_FILE, V3_FILE, dp.MSU_FILE], data_dir=dp.DATA_DIR)
    c6 = dp.DATA_DIR / dp.C6_FILE
    if not c6.exists():
        raise FileNotFoundError(f"Data file missing: {c6}")
    sha = hashlib.sha256(c6.read_bytes()).hexdigest()
    if sha != dp.C6_SHA256:
        raise RuntimeError(f"SHA-256 MISMATCH for {dp.C6_FILE}!\n"
                           f"  expected: {dp.C6_SHA256}\n  actual:   {sha}")
    print(f"  [ml04_features] OK  {dp.C6_FILE}  sha256={sha[:12]}...")
    hashes[dp.C6_FILE] = sha
    return hashes


def fa_cm_band(fa_over_cm, rounded=True):
    """The FA/cm band of each value, by the one band rule of a run.

    The value is rounded to FA_DECIMALS decimals; then 0 is FA_zero, above 0 up
    to FA_EDGES_RATIO[1] is FA_low, above it is FA_high. Applied alike to the
    calibration rows and the held-out rows of V1, to the MSU mixes and to the
    V3 rows, for every calibration seed, and to the census of run_ml04
    (ml04_predict.band_census). rounded=False leaves the rounding out: the
    band the value itself would have, which only the calibration-residual
    files report (column band_unrounded); no interval is set from it.
    """
    v = np.asarray(fa_over_cm, dtype=float)
    if rounded:
        v = np.round(v, FA_DECIMALS)
    out = np.empty(len(v), dtype=object)
    out[v == 0.0] = "FA_zero"
    out[(v > 0.0) & (v <= FA_EDGES_RATIO[1])] = "FA_low"
    out[v > FA_EDGES_RATIO[1]] = "FA_high"
    return pd.Series(out)


def fa_over_cm(mass_df):
    """FA/cm = fly ash / cm of rows in the mass schema (V1, MSU)."""
    return (mass_df["fly_ash_kg_m3"] / compute_binder(mass_df)).to_numpy()


def require_run_folder(run_dir):
    """Stop unless run_dir lies under runs/ of the repository: the first check
    of every command that writes into a run folder, before anything is loaded.
    The clean-tree check leaves runs/ out (revision_provenance.git_state); a
    run folder anywhere else would stop every later step."""
    runs = (REPO_ROOT / "runs").resolve()
    if runs not in Path(run_dir).resolve().parents:
        raise RuntimeError(
            f"the run folder must lie under {runs} (for example runs/<run name>), and "
            f"{run_dir} does not; a folder outside runs/ counts as an uncommitted change "
            "and would stop every later step at its clean-tree check")


def recorded_run(run_dir):
    """The run folder's run_config.json ({} for a folder without one)."""
    path = Path(run_dir) / "run_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def require_run_ml04_record(run_dir, step):   # no run_ml04 record in the folder: stop, write nothing
    if not isinstance(recorded_run(run_dir).get("run_ml04"), dict):
        raise RuntimeError(f"{step}: {run_dir} holds no run_ml04 record; nothing was written")


def _refuse(run_dir, step, reason):
    """Record the refusal under the step's own key and stop."""
    record_step(run_dir, step, {"refused": {
        "command": f"python -m scripts.{step} " + " ".join(sys.argv[1:]),
        "reason": reason, "when": datetime.now().isoformat(timespec="seconds")}})
    raise RuntimeError(f"{step} refused for the run folder {run_dir}: {reason}")


def refuse_as_published(run_dir, step):
    """Stop a final step (ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey,
    ml04_repeats) on a run folder made with run_ml04 --as-published.

    That run is cross-validation only, on V1 without C1 and C5; the final steps
    load the corrected data, so what they write would not belong to the
    benchmark in the folder. The folder's run_config.json says which run it
    holds (v1_as_published). Called before anything is loaded: the refusal
    (the command, the reason, when) is written to that file under the step's
    own key, every other entry is left as it is, and the step stops with an
    error that names the folder.
    """
    if recorded_run(run_dir).get("v1_as_published"):
        _refuse(run_dir, step,
                "the folder holds a run made with run_ml04 --as-published (V1 without C1 and "
                "C5, cross-validation only: v1_as_published is true in its run_config.json); "
                f"{step} runs on the corrected data and belongs to the main run")


def refuse_untuned(run_dir, step):
    """Stop a final step on a run folder whose run_ml04 record says the
    benchmark was not tuned (run_ml04 --no-tune: "tune" is false): the final
    steps tune their models and belong to a tuned benchmark. Called after
    refuse_as_published, before anything is loaded; recorded in the same way."""
    if (recorded_run(run_dir).get("run_ml04") or {}).get("tune") is False:
        _refuse(run_dir, step,
                "the benchmark in the folder was not tuned (run_ml04 --no-tune: tune is false "
                f"in the run_ml04 record of its run_config.json); {step} belongs to the tuned "
                "main run")


def require_full_benchmark(run_dir, step, files):
    """Stop ml04_ratiokey or ml04_repeats unless the run folder holds the full
    tuned benchmark of run_ml04 (both targets, both split modes, all ten
    algorithms) and the files named. These steps compare with that benchmark
    (its random folds, its random-split summary), so a run made with --target
    fc or ff, --algorithms, --splits, --no-tune or --as-published cannot be
    their reference. Returns the run_ml04 record."""
    record = recorded_run(run_dir).get("run_ml04")
    if not isinstance(record, dict):
        raise RuntimeError(f"{step} runs on the folder of the main run, and {run_dir} holds no "
                           "run_ml04 record in run_config.json; run python -m scripts.run_ml04 "
                           f"--target both --outdir {run_dir} first")
    algorithms = list(M.get_algorithms([], [], random_state=42)) + ["Stack"]
    wanted = {"targets": list(TARGETS), "split_modes": list(SPLIT_MODES),
              "algorithms": algorithms, "tune": True}
    restricted = {key: record.get(key) for key, value in wanted.items() if record.get(key) != value}
    if restricted:
        raise RuntimeError(f"{step} needs the full tuned benchmark of run_ml04 in {run_dir} (both "
                           "targets, both split modes, all ten algorithms, tuned); its run_ml04 "
                           f"record says {restricted}")
    missing = [name for name in files if not (Path(run_dir) / name).exists()]
    if missing:
        raise FileNotFoundError(f"{step} reads files run_ml04 wrote, and {run_dir} does not "
                                f"hold {missing}")
    return record


def check_before_run(allow_dirty=False):
    """The two checks run_ml04, the final steps (ml04_finalize, ml04_seeds,
    ml04_shap, ml04_ratiokey, ml04_repeats) and the input-matrix exporter make
    before anything is loaded or written.

    (1) Files outside runs/ must be committed (revision_provenance.require_clean,
    as the R2 runners do); allow_dirty runs all the same. (2) The data files of
    the case must have their registered SHA-256 (verify_inputs); allow_dirty
    does not cover this check. Returns the entries for run_config.json:
    input_sha256, allow_dirty and git (commit, branch, dirty, uncommitted).
    """
    git = require_clean(allow_dirty)
    if git.get("dirty"):
        print(f"[ml04] --allow-dirty: running with uncommitted changes {git['uncommitted']}")
    return {"input_sha256": verify_inputs(), "allow_dirty": bool(allow_dirty), "git": git}


@functools.lru_cache(maxsize=None)
def final_grids():
    """The search grids of ML04: Part 4's final grids, read once per process.

    (grids, source) from r2_final_grids.load_final_grids, the reader of R2 Parts
    5.1 and 5.4: the grids Part 4 ended with, from runs/r2_part4/run_config.json.
    They go to models.get_algorithms(grids=...) unchanged: the grid-edge rule is
    not applied again and no grid is extended here (the wider MLP alpha grid of
    R3 B2 is not used). The reader stops if that record is from a mock run or
    from a dirty tree, and nothing runs without the record. The record must
    also be the committed file: if its SHA-256 is not one of
    PART4_RECORD_SHA256 the run stops here, and --allow-dirty does not cover
    that. source holds the file, its SHA-256, which of the two registered forms
    it is (sha256_form) and Part 4's commit, for run_config.json.
    """
    grids, source = load_final_grids()
    form = PART4_RECORD_SHA256.get(source["sha256"])
    if form is None:
        registered = ", ".join(f"{sha} ({ends})" for sha, ends in PART4_RECORD_SHA256.items())
        raise RuntimeError(f"SHA-256 MISMATCH for {source['file']}!\n"
                           f"  registered: {registered}\n  actual:     {source['sha256']}")
    return grids, {**source, "sha256_form": form}


def base_model(numeric_cols, categorical_cols, random_state, base=BASE_MODEL):
    """(pipeline, search space) of the base model for the given input columns.

    Built as ML01 R2 Part 4 builds the base of its conformal step and of SHAP (run_r2_part4.conformal
    and shap_tuned): models.get_algorithms with Part 4's final grids, so the search space is the final
    grid of the base. base is BASE_MODEL everywhere but in ml04_seeds, which also passes the two other
    bases of ML01 R2 Part 5.2b. ExtraTrees is then set to one thread (n_jobs=1), the setting of ML01
    R3 B3 (run_r3_b3_normalised.py), so that a fitted model repeats its predictions.
    """
    pipe, space = M.get_algorithms(numeric_cols, categorical_cols, random_state=random_state,
                                   grids=final_grids()[0])[base]
    if base == "ExtraTrees": pipe.set_params(model__n_jobs=1)
    return pipe, space


def part4_check(fits, out_dir):
    """Arm A of ml04_finalize against the record of ML01 R2 Part 4, model by model.

    With BASE_MODEL and seed 42 the Arm A models are the computation of Part
    4's CV tier and external FULL model (the same rows, groups, splits, grid
    and random_state), so in Part 4's environment the selected parameters,
    n_proper and n_calib are equal and the pooled q agrees within Q_TOLERANCE.
    A check on receipt: a difference points to another environment, data or code.
    fits is the list ml04_finalize records; the table goes to PART4_CHECK_FILE, one
    line is printed and nothing stops. Returns the record for run_config.json.
    """
    record = {"file": PART4_CHECK_FILE, "reference_file": PART4_FITS.as_posix(),
              "reference_models": dict(PART4_MODELS), "q_tolerance": Q_TOLERANCE,
              "reference_found": PART4_FITS.exists()}
    if not record["reference_found"]:
        print(f"\n[part4 check] {PART4_FITS.as_posix()} not found: Arm A was not compared")
        return record
    key, compared = ["target", "model", "outer_fold"], ["best_params", "n_proper", "n_calib", "q"]
    reference = pd.read_csv(PART4_FITS, float_precision="round_trip")
    reference = reference[reference["model"].isin(list(PART4_MODELS.values()))].copy()
    reference["model"] = reference["model"].map({p4: own for own, p4 in PART4_MODELS.items()})
    mine = pd.DataFrame(fits)
    mine = mine[mine["arm"] == "A_mass"]
    table = mine[key + compared].merge(reference[key + compared], on=key, how="left",
                                       suffixes=("", "_part4"))
    table["q_abs_difference"] = (table["q"] - table["q_part4"]).abs()
    table["equal"] = ((table["best_params"] == table["best_params_part4"])
                      & (table["n_proper"] == table["n_proper_part4"])
                      & (table["n_calib"] == table["n_calib_part4"])
                      & (table["q_abs_difference"] <= Q_TOLERANCE))
    table.to_csv(Path(out_dir) / PART4_CHECK_FILE, index=False)
    matched = int(table["q_part4"].notna().sum())
    worst = table["q_abs_difference"].max()
    print(f"\n[part4 check] Arm A against {PART4_FITS.as_posix()}: {int(table['equal'].sum())} of "
          f"{len(table)} models equal; largest |q difference| {worst} ({PART4_CHECK_FILE})")
    return {**record,
            "file_sha256": hashlib.sha256((Path(out_dir) / PART4_CHECK_FILE).read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(PART4_FITS.read_bytes()).hexdigest(),
            "rows_compared": len(table), "rows_equal": int(table["equal"].sum()),
            "reference_rows_without_counterpart": len(reference) - matched,
            "all_equal": bool(table["equal"].all() and matched == len(reference) == len(table)),
            "q_max_abs_difference": None if pd.isna(worst) else float(worst)}


def record_step(run_dir, step, entries, add=False):
    """Write entries to the run's run_config.json under the key step.

    A step records what it runs on before it fits anything (add=False: its
    record is written anew) and what it selected when it is done (add=True:
    the entries are added to its record). What other steps recorded is left as
    it is.
    """
    path = Path(run_dir) / "run_config.json"
    cfg = json.loads(path.read_text()) if path.exists() else {}
    kept = (cfg.get(step) or {}) if add else {}
    cfg[step] = {**kept, **entries}
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def data_record(v3_record=None):
    """The data rules behind a run's inputs, for run_config.json.

    v3_record is the third value of build_v3_screen; None where the screen is
    not part of the run (V1 as published).
    """
    c6 = dp.DATA_DIR / dp.C6_FILE
    return {
        "r2_corrections": bool(dp.R2_CORRECTIONS),
        "v1_as_published": bool(dp.V1_AS_PUBLISHED),
        "as_published_algorithms": list(AS_PUBLISHED_ALGORITHMS) if dp.V1_AS_PUBLISHED else None,
        "as_published_splits": list(AS_PUBLISHED_SPLITS) if dp.V1_AS_PUBLISHED else None,
        "arm_B_aggregate_rule": AGGREGATE_RULE,
        "v3_screen_tolerance": SCREEN_TOLERANCE,
        "v3_screen": v3_record,
        "c6_targets_file": dp.C6_FILE,
        "c6_targets_sha256": hashlib.sha256(c6.read_bytes()).hexdigest() if c6.exists() else "not present",
    }


def build_v3_inputs(v3_rows):
    """Arm B inputs for V3 rows: the ratio columns as stored, curing age set to 28."""
    X = pd.DataFrame(index=v3_rows.index)
    for col in ARM_B_FEATURES:
        X[col] = 28.0 if col == "curing_days" else v3_rows[col].values
    return X


def load_msu(target):
    """The 11 MSU mixes through data_prep, so the C6 targets and the merged
    aggregate arrive.

    data_prep.load_msu identifies the mixes by mix_id (M001...) and drops the
    sheet's row_id; mix_id is put back under row_id, which the ratio conversion
    and the prediction outputs read.
    """
    msu = dp.load_msu(target, verify=False)
    msu["row_id"] = msu["mix_id"]
    return msu


def build_msu_inputs(msu, arm_name, grade):
    """MSU inputs for one arm at an assumed cement grade.

    msu is the frame from load_msu; the grade relabels cement_strength_mpa
    only. Returns (the relabelled frame, X).
    """
    m = msu.copy()
    m["cement_strength_mpa"] = grade
    if arm_name == "A_mass":
        return m, m[list(dp.FEATURE_CONFIGS["FULL"])].copy()
    rr, _ = v1_to_ratio16(m)
    rr["curing_days"] = m["curing_days"].values
    return m, rr[ARM_B_FEATURES].copy()


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    for target in ("fc", "ff"):
        print(f"\n{target.upper()}")
        _, XA, yA, numA, catA = build_arm_A(target)
        print(f"  Arm A: {XA.shape[1]} features, {len(XA)} rows "
              f"({len(numA)} numeric + {len(catA)} categorical)")

        _, XB, yB, numB, catB, report = build_arm_B(target)
        print(f"  Arm B: {XB.shape[1]} features, {len(XB)} rows "
              f"({len(numB)} numeric + {len(catB)} categorical)")

        assert (yA.values == yB.values).all(), "arms are not row-aligned"
        print(f"  edge-case counts: width!=length={report['n_width_ne_length']}, "
              f"coarse_agg={report['n_rows_with_coarse_agg']}, "
              f"zero-binder dropped={report['n_excluded_cm0']}, "
              f"fibre zeroed={report['n_fiber_zeroed_by_dia_len_rule']}")
