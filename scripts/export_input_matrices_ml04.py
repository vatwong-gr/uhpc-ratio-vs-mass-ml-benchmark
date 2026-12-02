"""Export the ML04 input matrices for KUCSC's cell-by-cell check.

No model is fitted. The matrices are built by the functions the ML04 runs call
(ml04_features: build_arm_A, build_arm_B, build_v3_screen, build_v3_inputs,
load_msu, build_msu_inputs), so what is written is what the models would receive. Each
matrix is checked against the contract (row count, columns, unique row_ids)
before anything is written.

    python -m scripts.export_input_matrices_ml04 --out runs/ml04_input_matrices
    python -m scripts.export_input_matrices_ml04 --as-published --out runs/ml04_input_matrices_published

Without --as-published: the 15 files of the corrected data (C1, C5 and C6 on)
and V1_ratiokey_folds.csv, the fold table of the ratio-keyed sensitivity run
(ml04_ratiokey.fold_table, the function that run uses; both targets; text and
integers only, written with LF line ends on every system so that the file can
be compared byte for byte). With it: the 4 training files of V1 as published
(C1 and C5 off); V3, MSU and the fold table are not part of that case.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts import ml04_features as feat
from scripts import ml04_ratiokey as ratiokey
from scripts.revision_provenance import record_environment

# Column sets copied from KUCSC's contract for the reference matrices, kept
# separate from the pipeline so the check does not compare the code with itself.
FULL24 = ["cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3", "nano_silica_kg_m3",
          "limestone_kg_m3", "sand_kg_m3", "coarse_agg_kg_m3", "max_agg_size_mm", "quartz_powder_kg_m3",
          "water_kg_m3", "superplasticizer_kg_m3", "ps_fiber_pct", "ps_fiber_dia_um", "ps_fiber_len_mm",
          "steel_fiber_pct", "steel_fiber_dia_mm", "steel_fiber_len_mm", "curing_days", "spec_width_mm",
          "spec_length_mm", "cement_strength_mpa", "cement_type_code", "cement_class_code"]
RATIO16 = ["cement_to_cm_ratio", "cement_strength_mpa", "fly_ash_to_cm_ratio", "slag_to_cm_ratio",
           "silica_fume_to_cm_ratio", "metakaolin_to_cm_ratio", "nano_silica_to_cm_ratio",
           "limestone_to_cm_ratio", "quartz_powder_to_cm_ratio", "sand_to_cm_ratio", "max_agg_size_mm",
           "water_to_cm_ratio", "superplasticizer_to_cm_ratio", "steel_fiber_vol_pct",
           "fiber_aspect_ratio", "spec_size_mm"]
ARMB17 = RATIO16 + ["curing_days"]
INPUTS = {"ArmA": FULL24, "ArmB": ARMB17}
ARM_NAME = {"ArmA": "A_mass", "ArmB": "B_ratio"}
TARGET_COL = {"fc": "fc_mpa", "ff": "flexural_strength_mpa"}
V3_TARGET = "fc_28d_mpa"
V3_SUBSETS = {"headline": 202, "metakaolin": 26}     # the predicted V3 subsets and their rows
V3_RULES = {"R-dup": "removed", "R-C2twin": "excluded", "R-fibre": "excluded",
            "R-MK": "metakaolin", "R-family": "family", "": "headline"}    # rule -> status
GRADES = (42.5, 52.5)
V1_ROWS = {False: {"fc": 613, "ff": 316}, True: {"fc": 618, "ff": 316}}   # keyed by as_published


def contract(as_published):
    """File name (no .csv) -> (rows, columns), in the order of the contract."""
    suffix = "_published" if as_published else ""
    files = {f"{arm}_V1_{t}{suffix}": (V1_ROWS[as_published][t], ["row_id"] + cols + [TARGET_COL[t]])
             for arm, cols in INPUTS.items() for t in ("fc", "ff")}
    if as_published:
        return files
    files["V3_screen_all379"] = (379, ["row_id", "status", "matched_v1_row_id", "rule"])
    for status, rows in V3_SUBSETS.items():
        files[f"V3_{status}"] = (rows, ["row_id"] + ARMB17 + [V3_TARGET])
    files.update({f"{arm}_MSU_{t}_grade{g}": (11, ["row_id"] + cols + [TARGET_COL[t]])
                  for arm, cols in INPUTS.items() for t in ("fc", "ff") for g in GRADES})
    return files


def _matrix(row_id, X, y, target_col):
    """row_id + inputs + target, in the column order of the contract."""
    out = X.reset_index(drop=True).copy()
    out.insert(0, "row_id", pd.Series(row_id).astype(str).to_numpy())
    out[target_col] = pd.Series(y).to_numpy()
    return out


def training_matrices(suffix):
    """Arm A and Arm B training matrices, and the mixture-group count per target."""
    mats, groups = {}, {}
    for arm, build in (("ArmA", feat.build_arm_A), ("ArmB", feat.build_arm_B)):
        for target in ("fc", "ff"):
            df, X, y = build(target)[:3]
            mats[f"{arm}_V1_{target}{suffix}"] = _matrix(df["row_id"], X, y, TARGET_COL[target])
            if target not in groups:    # get_groups asserts the expected count
                groups[target] = int(dp.get_groups(df, target).nunique())
    return mats, groups


def v3_matrices():
    """The screening table of all V3 rows, the two predicted subsets, the
    record of the screen and its excluded and family rows for run_config.json."""
    v3, screening, record = feat.build_v3_screen()        # asserts the rule counts
    assert (screening["rule"].map(V3_RULES) == screening["status"]).all(), "rule / status pairs differ"
    mats = {"V3_screen_all379": screening.rename(columns={"v3_row_id": "row_id"})}
    for status in V3_SUBSETS:
        rows = v3[(screening["status"] == status).to_numpy()]
        X = feat.build_v3_inputs(rows)
        assert (X["curing_days"] == 28).all(), "V3 curing age is not 28 on every row"
        mats[f"V3_{status}"] = _matrix(rows["row_id"], X, rows[V3_TARGET], V3_TARGET)

    twin = screening[screening["rule"] == "R-C2twin"]
    fibre = v3[(screening["rule"] == "R-fibre").to_numpy()]
    family = screening[screening["rule"] == "R-family"]
    rows = {
        "v3_screen_excluded_rows": {
            "R-C2twin": twin[["v3_row_id", "matched_v1_row_id"]].values.tolist(),
            "R-fibre": fibre[["row_id", "steel_fiber_vol_pct", "fiber_aspect_ratio"]].values.tolist(),
        },
        "v3_screen_family_rows": family[["v3_row_id", "matched_v1_row_id"]].values.tolist(),
    }
    return mats, record, rows


def msu_matrices():
    """MSU inputs for both arms, both targets and both assumed cement grades."""
    mats = {}
    for arm in INPUTS:
        for target in ("fc", "ff"):
            msu = feat.load_msu(target)
            # ml04_finalize keeps the rows flagged ok / rpc_ca; all 11 are ok,
            # so its frame and this one are the same rows.
            assert (msu["data_flag"] == "ok").all(), "an MSU row is not flagged ok"
            y = msu[dp.TARGETS[target]["target_col"]]
            for grade in GRADES:
                m, X = feat.build_msu_inputs(msu, ARM_NAME[arm], grade)
                assert (X["cement_strength_mpa"] == grade).all()
                assert (m["row_id"] == m["mix_id"]).all()   # the identifier the predictions carry
                name = f"{arm}_MSU_{target}_grade{grade}"
                mats[name] = _matrix(m["row_id"], X, y, TARGET_COL[target])
    return mats


def check_against_contract(mats, files):
    assert list(mats) == list(files), f"file set differs: {sorted(set(mats) ^ set(files))}"
    for name, (rows, cols) in files.items():
        m = mats[name]
        assert len(m) == rows, f"{name}: {len(m)} rows, contract says {rows}"
        assert list(m.columns) == cols, f"{name}: columns differ from the contract"
        assert m["row_id"].is_unique, f"{name}: row_id not unique"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ml04_input_matrices")
    ap.add_argument("--as-published", action="store_true",
                    help="V1 without C1 and C5: the 4 training files only")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run although files outside runs/ are uncommitted (recorded in run_config.json)")
    args = ap.parse_args()

    dp.V1_AS_PUBLISHED = args.as_published      # before anything is loaded
    # The two checks of run_ml04: stops if files outside runs/ are uncommitted or
    # if a data file does not have its registered SHA-256.
    checks = feat.check_before_run(args.allow_dirty)
    assert dp.R2_CORRECTIONS, "both cases of the contract are defined with R2_CORRECTIONS on"

    if args.as_published:
        mats, groups = training_matrices("_published")
        v3_record, v3_rows = None, {"v3_screen_excluded_rows": None, "v3_screen_family_rows": None}
        folds = None
    else:
        mats, groups = training_matrices("")
        v3_mats, v3_record, v3_rows = v3_matrices()
        mats.update(v3_mats)
        mats.update(msu_matrices())
        # The fold table of the ratio-keyed run, by the function that run uses;
        # stops if it breaks a rule (ratio-group counts, a group in two folds).
        folds = ratiokey.fold_tables()
    check_against_contract(mats, contract(args.as_published))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)

    sums, nan_cells = [], {}
    for name, m in mats.items():
        path = out / f"{name}.csv"
        m.to_csv(path, index=False)
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
        nan_cells[name] = int(m.isna().sum().sum())
    folds_record = None
    if folds is not None:
        path = out / ratiokey.EXPORT_FILE
        ratiokey.write_table(folds, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{sha}  {path.name}")
        group_rows = folds[folds["split_mode"] == "group"]
        folds_record = {
            "file": path.name, "sha256": sha, "rows": len(folds),
            "columns": list(folds.columns), "line_ends": "LF",
            "key": f"the {len(ratiokey.RATIO16)} ratio columns of Arm B rounded to "
                   f"{ratiokey.KEY_DECIMALS} decimals, curing age not in the key",
            "ratio_groups": {t: int(g["ratio_group_id"].nunique())
                             for t, g in group_rows.groupby("target", sort=False)},
        }
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "ML04 input matrices for KUCSC's cell-by-cell check, no model fitted",
        "corrections": ("V1 as published: C1 and C5 off" if args.as_published else
                        "C1 and C5 (V1) and C6 (MSU targets) at load time"),
        **feat.data_record(v3_record),      # aggregate rule, V3 screen, C6 file, as-published switch
        **v3_rows,                          # the excluded rows and the family rows of the screen
        "rows_removed": {k: list(v) for k, v in dp.R2_DROPPED.items()},
        "mixture_groups": groups,
        "rows_per_file": {k: len(v) for k, v in mats.items()},
        "nan_cells_per_file": nan_cells,
        "ratiokey_folds": folds_record,     # the fold table of the ratio-keyed run (corrected data)
        **checks,                           # input_sha256, allow_dirty, git
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print(f"\n{len(mats)} matrices match the contract; written to {out}/")
    for name, m in mats.items():
        print(f"  {name + '.csv':32s} {len(m):4d} rows  {m.shape[1]:2d} cols  NaN cells {nan_cells[name]}")
    if folds_record:
        print(f"  {folds_record['file']:32s} {folds_record['rows']:4d} rows  ratio groups "
              f"{folds_record['ratio_groups']}  sha256 {folds_record['sha256']}")
    print(f"  mixture groups: {groups}")
    if v3_record:
        print(f"  V3 screen (tolerance {feat.SCREEN_TOLERANCE:g}): {v3_record['rows_per_rule']}; "
              f"smallest non-zero training fibre {v3_record['smallest_nonzero_training_fibre']}; "
              f"missing ratio cells {v3_record['missing_ratio_cells']}")


if __name__ == "__main__":
    main()
