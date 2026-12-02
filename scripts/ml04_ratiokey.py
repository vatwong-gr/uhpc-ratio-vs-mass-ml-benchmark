"""Arm B on folds keyed on the ratio vector: the fold table and the sensitivity run.

Both arms of the main run share ML01's mixture groups (exact match on the 21
composition columns, in mass). Several mass groups can hold the same ratio
vector; where their rows lie in different outer folds, the ratio arm is
trained on a row whose inputs equal those of a held-out row. This module
builds the folds that close this channel and runs Arm B on them, so that its
effect on the ratio arm can be bounded against the main run.

The fold rule (fold_table, one function for the exporter and for the run):

  rows            the training rows of data_prep.load_training(target), in
                  file order (the corrected data)
  key             the 16 ratio columns of Arm B (ml04_ratios.RATIO16, as
                  ml04_features.build_arm_B returns them), each rounded to 4
                  decimals; curing age is not in the key
  ratio_group_id  groupby(key, sort=False).ngroup(): numbered in file order
  group folds     GroupKFold(5) on ratio_group_id, no shuffle
  random folds    KFold(5, shuffle=True, random_state=42); they do not depend
                  on the key and must equal the random folds of run_ml04
  group_id        data_prep.get_groups, ML01's mixture group (mass key)

Table: target, split_mode, row_id, group_id, outer_fold, ratio_group_id; for
each target the group rows, then the random rows. export_input_matrices_ml04
writes the table of both targets as V1_ratiokey_folds.csv.

The run, on the folder of the main run, after run_ml04 (order of a main run:
run_ml04, ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest):

    python -m scripts.ml04_ratiokey runs/<run folder> [--allow-dirty]

Arm B only, both targets, the group split only, all ten algorithms, tuned over
Part 4's final grids, seed 42: one call of ML01's evaluate.run_benchmark per
target, the call run_ml04 makes for the group split of Arm B, with groups =
ratio_group_id. The outer folds (GroupKFold(5)) and the inner tuning folds
(GroupKFold(3) on the outer training rows) are therefore both keyed on the
ratio vector. No Arm A, no random split, no conformal step.

Before anything is loaded the step stops on a run folder that is not under
runs/, on one made with run_ml04 --as-published or --no-tune (recorded as a
refusal), on one that does not hold the full benchmark of run_ml04 (both
targets, both split modes, all ten algorithms), and makes the checks of the
other final steps (ml04_features.check_before_run, final_grids). Before any
fit it stops unless, for each target: the number of ratio groups is the
registered one (EXPECTED_RATIO_GROUPS); no ratio group lies in two outer
folds, nor in two inner folds of any outer training set; no mass group lies
in two outer folds; and the random folds of the table equal those run_ml04
wrote into the run folder (fold_assignments_<target>.csv), which shows that
row order and fold generator are those of the main run. After each target it
stops if the fold table evaluate.run_benchmark returned is not the table.

Files, in the run folder (prefix ratiokey_):

  ratiokey_fold_assignments.csv  the fold table, as consumed
  ratiokey_fold_integrity.json   the counts behind the checks, computed
  ratiokey_cv_metrics.csv        per target, algorithm and outer fold: the
                                 columns of armB_cv_metrics_<target>.csv
  ratiokey_cv_predictions.csv    per held-out row: arm, target, algorithm,
                                 row_id, group_id, ratio_group_id, outer_fold,
                                 y_true, y_pred
  ratiokey_timings.csv           seconds per target

No summary over folds and no comparison with the main run is computed here:
both follow from ratiokey_cv_metrics.csv and armB_cv_metrics_<target>.csv.
What the step runs on is added to the run's run_config.json under
ml04_ratiokey before any fit.
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from scripts import data_prep as dp
from scripts import evaluate as ev
from scripts import models as M
from scripts import ml04_features as feat
from scripts.ml04_ratios import RATIO16

STEP = "ml04_ratiokey"
ARM = "B_ratio"
TARGETS = feat.TARGETS
SEED = 42                       # random folds, model random_state, Stack
OUTER_FOLDS, INNER_FOLDS = 5, 3
KEY_DECIMALS = 4                # the ratio columns are rounded to this before grouping
# Ratio groups of the corrected training rows. Another count stops the exporter
# and the run: the data, the conversion or the rounding is then not the one
# these numbers were registered on.
EXPECTED_RATIO_GROUPS = {"fc": 169, "ff": 131}
TABLE_COLUMNS = ["target", "split_mode", "row_id", "group_id", "outer_fold", "ratio_group_id"]
EXPORT_FILE = "V1_ratiokey_folds.csv"
PREFIX = "ratiokey_"
FILES = {"fold_assignments": f"{PREFIX}fold_assignments.csv",
         "fold_integrity": f"{PREFIX}fold_integrity.json",
         "cv_metrics": f"{PREFIX}cv_metrics.csv",
         "cv_predictions": f"{PREFIX}cv_predictions.csv",
         "timings": f"{PREFIX}timings.csv"}
PREDICTION_COLUMNS = ["arm", "target", "algorithm", "row_id", "group_id", "ratio_group_id",
                      "outer_fold", "y_true", "y_pred"]


def arm_b_inputs(target):
    """Arm B of one target as run_ml04 hands it to the benchmark, with the
    mixture group and the ratio group of every row.

    Returns (X, y, numeric columns, categorical columns, row ids, mixture
    groups, ratio groups); X carries row_id as its index.
    """
    df, X, y, numeric, categorical, _ = feat.build_arm_B(target)
    row_ids = df["row_id"].to_numpy()
    X.index = row_ids
    groups = dp.get_groups(df, target).to_numpy()
    # cast to float before rounding: cement_strength_mpa arrives as a category, and the
    # key must not depend on how a pandas version rounds or groups a categorical column
    key = X[RATIO16].astype(float).round(KEY_DECIMALS)
    if key.isna().any().any():
        raise ValueError(f"{target}: a ratio column of the fold key holds a missing value")
    ratio_groups = key.groupby(RATIO16, sort=False).ngroup().to_numpy()
    return X, y, numeric, categorical, row_ids, groups, ratio_groups


def table_problems(target, table):
    """The rules a fold table of one target breaks, as text (empty if none):
    the registered number of ratio groups; no ratio group and no mass group
    in two outer folds of the group split."""
    rows = table[table["split_mode"] == "group"]
    found = int(rows["ratio_group_id"].nunique())
    problems = []
    if found != EXPECTED_RATIO_GROUPS[target]:
        problems.append(f"{target}: {found} ratio groups, registered are "
                        f"{EXPECTED_RATIO_GROUPS[target]}")
    for column, name in (("ratio_group_id", "ratio"), ("group_id", "mass")):
        split = int((rows.groupby(column)["outer_fold"].nunique() > 1).sum())
        if split:
            problems.append(f"{target}: {split} {name} group(s) in more than one outer fold")
    return problems


def fold_table(target, check=True):
    """The fold table of one target by the rule in the module text.

    Returns (table, the values of arm_b_inputs). With check (the exporter) the
    function stops if the table breaks a rule of table_problems; the run
    passes check=False and stops after it has written its integrity counts.
    """
    inputs = arm_b_inputs(target)
    row_ids, groups, ratio_groups = inputs[4], inputs[5], inputs[6]
    n = len(row_ids)
    folds = {"group": np.empty(n, dtype=int), "random": np.empty(n, dtype=int)}
    by_group = GroupKFold(n_splits=OUTER_FOLDS).split(np.zeros(n), groups=ratio_groups)
    by_row = KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(n))
    for mode, splits in (("group", by_group), ("random", by_row)):
        for fold, (_, test) in enumerate(splits):
            folds[mode][test] = fold
    table = pd.concat([pd.DataFrame({
        "target": target, "split_mode": mode, "row_id": row_ids, "group_id": groups,
        "outer_fold": folds[mode], "ratio_group_id": ratio_groups}) for mode in ("group", "random")],
        ignore_index=True)[TABLE_COLUMNS]
    problems = table_problems(target, table) if check else []
    if problems:
        raise RuntimeError("the ratio-keyed fold table breaks its rules: " + "; ".join(problems))
    return table, inputs


def fold_tables():
    """The checked fold table of both targets, for the exporter."""
    return pd.concat([fold_table(target)[0] for target in TARGETS], ignore_index=True)


def write_table(table, path):
    """Write a fold table with LF line ends on every system: it holds text and
    integers only, so the file is the same bytes wherever it is built."""
    table.to_csv(path, index=False, lineterminator="\n")


def main_run_folds(run_dir, target, row_ids):
    """{split mode: the outer fold run_ml04 gave each row}, in the row order of
    row_ids, from fold_assignments_<target>.csv of the run folder (that file is
    in fold order, so the rows are looked up by row_id)."""
    main = pd.read_csv(Path(run_dir) / f"fold_assignments_{target}.csv")
    folds = {}
    for mode in feat.SPLIT_MODES:
        rows = main[main["split_mode"] == mode].set_index("row_id")["outer_fold"]
        if not rows.index.is_unique or set(rows.index) != set(row_ids):
            raise RuntimeError(f"fold_assignments_{target}.csv of {run_dir} does not hold the "
                               f"{mode} fold of every training row exactly once")
        folds[mode] = rows.loc[row_ids].to_numpy()
    return folds


def fold_integrity(target, table, inputs, run_dir):
    """The counts behind the checks of one target, computed from the table,
    the inputs and the folds of the main run. Returns (counts, the rules
    broken as text)."""
    row_ids, groups, ratio_groups = inputs[4], inputs[5], inputs[6]
    fold = table.loc[table["split_mode"] == "group", "outer_fold"].to_numpy()
    random_fold = table.loc[table["split_mode"] == "random", "outer_fold"].to_numpy()
    main = main_run_folds(run_dir, target, row_ids)
    rows = pd.DataFrame({"ratio": ratio_groups, "mass": groups, "fold": fold, "main": main["group"]})

    # The inner folds of each outer training set, as evaluate.run_benchmark builds them.
    inner_split = 0
    for k in range(OUTER_FOLDS):
        train = np.flatnonzero(fold != k)
        inner = np.empty(len(train), dtype=int)
        inner_folds = GroupKFold(n_splits=INNER_FOLDS).split(train, groups=ratio_groups[train])
        for j, (_, test) in enumerate(inner_folds):
            inner[test] = j
        inner_split += int((pd.Series(inner).groupby(ratio_groups[train]).nunique() > 1).sum())

    def sizes(values):
        return [int((values == k).sum()) for k in range(OUTER_FOLDS)]

    def split_groups(key, over):   # groups of column key that lie in more than one value of over
        return int((rows.groupby(key)[over].nunique() > 1).sum())

    mass_per_ratio = rows.groupby("ratio")["mass"].nunique()
    collapsed = mass_per_ratio[mass_per_ratio > 1]
    in_collapsed = rows[rows["ratio"].isin(collapsed.index)]
    main_folds_per_set = in_collapsed.groupby("ratio")["main"].nunique()
    straddling = main_folds_per_set[main_folds_per_set > 1].index
    counts = {
        "rows": len(rows), "mass_groups": int(rows["mass"].nunique()),
        "ratio_groups": int(rows["ratio"].nunique()),
        "ratio_groups_registered": EXPECTED_RATIO_GROUPS[target],
        "rows_per_outer_fold_ratio_keyed": sizes(fold),
        "rows_per_outer_fold_main": sizes(main["group"]),
        "rows_per_outer_fold_random": sizes(random_fold),
        "ratio_groups_in_more_than_one_outer_fold": split_groups("ratio", "fold"),
        "ratio_groups_in_more_than_one_inner_fold_of_an_outer_training_set": inner_split,
        "mass_groups_in_more_than_one_outer_fold": split_groups("mass", "fold"),
        "mass_groups_holding_more_than_one_ratio_vector": split_groups("mass", "ratio"),
        "random_folds_equal_those_of_run_ml04": bool((random_fold == main["random"]).all()),
        "rows_whose_fold_differs_from_the_main_group_folds": int((fold != main["group"]).sum()),
        "collapsed_sets": len(collapsed),
        "mass_groups_in_collapsed_sets": int(collapsed.sum()),
        "mass_groups_merged_away": int((collapsed - 1).sum()),
        "straddling_sets_under_the_main_group_folds": len(straddling),
        "rows_in_straddling_sets": int(in_collapsed["ratio"].isin(straddling).sum()),
    }
    problems = table_problems(target, table)
    if inner_split:
        problems.append(f"{target}: {inner_split} ratio group(s) in more than one inner fold of "
                        "an outer training set")
    if not counts["random_folds_equal_those_of_run_ml04"]:
        problems.append(f"{target}: the random folds are not those of run_ml04 in {run_dir}, so "
                        "row order or fold generator differ from the main run")
    return counts, problems


def run_target(target, inputs, grids):
    """Arm B of one target on the ratio-keyed folds: the call run_ml04 makes
    for the group split of Arm B, with groups = ratio_group_id. Returns
    (per-fold scores, held-out predictions, the fold table run_benchmark
    built)."""
    X, y, numeric, categorical, _, _, ratio_groups = inputs
    algos = M.get_algorithms(numeric, categorical, random_state=SEED, grids=grids)
    predictions = []
    per_fold, returned = ev.run_benchmark(
        X, y, ratio_groups, algos, target=target, split_mode="group",
        size_config="FULL", n_splits=OUTER_FOLDS, tune=True,
        inner_splits=INNER_FOLDS, seed=SEED,
        numeric_cols=numeric, categorical_cols=categorical,
        include_stacking=True, predictions_out=predictions)
    return per_fold.assign(arm=ARM), pd.DataFrame(predictions), returned


def require_table_folds(target, returned, table):
    """Stop unless the folds evaluate.run_benchmark built from the ratio groups
    are the folds of the table, compared by row_id (the returned table is in
    fold order; its group_id column holds the groups it was given, here the
    ratio groups)."""
    rows = table[table["split_mode"] == "group"].set_index("row_id")
    got = returned.set_index("row_id")
    same = (len(got) == len(rows) and got.index.is_unique and set(got.index) == set(rows.index)
            and (got.loc[rows.index, "outer_fold"].to_numpy() == rows["outer_fold"].to_numpy()).all()
            and (got.loc[rows.index, "group_id"].to_numpy() == rows["ratio_group_id"].to_numpy()).all())
    if not same:
        raise RuntimeError(f"{target}: the fold table evaluate.run_benchmark returned is not "
                           f"{FILES['fold_assignments']}; the run on the ratio-keyed folds stops")


def step_record(checks, grids, grids_source):
    """What this step runs on, for run_config.json. The integrity counts, the
    targets done and the minutes are added when they exist."""
    algorithms = list(M.get_algorithms([], [], random_state=SEED)) + ["Stack"]
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": f"python -m scripts.{STEP} " + " ".join(sys.argv[1:]),
        "purpose": "sensitivity run of the ratio arm on folds keyed on the ratio vector",
        "arm": ARM, "targets": list(TARGETS), "split_mode": "group",
        "fold_key": f"the {len(RATIO16)} ratio columns of Arm B, each rounded to "
                    f"{KEY_DECIMALS} decimals; curing age is not in the key",
        "key_columns": list(RATIO16), "key_decimals": KEY_DECIMALS,
        "groups": "ratio_group_id = groupby(key, sort=False).ngroup(), handed to "
                  "evaluate.run_benchmark as groups",
        "outer": f"GroupKFold({OUTER_FOLDS}) on ratio_group_id, no shuffle",
        "inner": f"GroupKFold({INNER_FOLDS}) on ratio_group_id of the outer training rows",
        "random_folds": f"KFold({OUTER_FOLDS}, shuffle=True, random_state={SEED}), in the fold "
                        "table only and compared with those of run_ml04; no random split is run",
        "seed": SEED, "model_random_state": SEED, "tune": True,
        "algorithms": algorithms,
        "grids": {name: {param: list(values) for param, values in space.items()}
                  for name, space in grids.items()},
        # where they were read from: file, its SHA-256 and form, Part 4's commit
        "grids_source": grids_source,
        "grid_edge_rule": "not applied again",
        "ratio_groups_registered": dict(EXPECTED_RATIO_GROUPS),
        "not_computed": "no summary over folds and no comparison with the main run; both "
                        f"follow from {FILES['cv_metrics']} and armB_cv_metrics_<target>.csv",
        "files": dict(FILES),
        "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
        **checks,
    }


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default=feat.DEFAULT_RUN_DIR,
                        help="the folder of the main run (run_ml04), under runs/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    run = Path(args.run_dir)
    # Before anything is loaded: the run folder lies under runs/; a folder of
    # run_ml04 --as-published or --no-tune is refused; the folder holds the full
    # benchmark of run_ml04 with its fold files; then the checks of the other
    # final steps and Part 4's final grids.
    feat.require_run_folder(run)
    feat.refuse_as_published(run, STEP)
    feat.refuse_untuned(run, STEP)
    feat.require_full_benchmark(run, STEP, [f"fold_assignments_{t}.csv" for t in TARGETS])
    checks = feat.check_before_run(args.allow_dirty)
    grids, grids_source = feat.final_grids()
    feat.record_step(run, STEP, step_record(checks, grids, grids_source))
    started = time.time()

    # The fold table and its checks, before any fit.
    tables, inputs, integrity, problems = {}, {}, {}, []
    for target in TARGETS:
        tables[target], inputs[target] = fold_table(target, check=False)
        integrity[target], broken = fold_integrity(target, tables[target], inputs[target], run)
        problems += broken
    write_table(pd.concat(list(tables.values()), ignore_index=True), run / FILES["fold_assignments"])
    (run / FILES["fold_integrity"]).write_text(json.dumps(integrity, indent=2) + "\n")
    feat.record_step(run, STEP, {"fold_integrity": integrity}, add=True)
    if problems:
        raise RuntimeError(f"{STEP} stops before any fit ({FILES['fold_integrity']}): "
                           + "; ".join(problems))
    print(f"[ratiokey] fold checks passed: ratio groups "
          f"{ {t: integrity[t]['ratio_groups'] for t in TARGETS} }")

    metrics, predictions, times = [], [], []
    for target in TARGETS:
        start = time.time()
        per_fold, predicted, returned = run_target(target, inputs[target], grids)
        require_table_folds(target, returned, tables[target])
        ids = tables[target].loc[tables[target]["split_mode"] == "group",
                                 ["row_id", "group_id", "ratio_group_id"]]
        metrics.append(per_fold)
        predictions.append(predicted.merge(ids, on="row_id", how="left")
                           .assign(arm=ARM)[PREDICTION_COLUMNS])
        times.append({"target": target, "seconds": round(time.time() - start, 1)})
        # the files so far, after every target
        pd.concat(metrics, ignore_index=True).to_csv(run / FILES["cv_metrics"], index=False)
        pd.concat(predictions, ignore_index=True).to_csv(run / FILES["cv_predictions"], index=False)
        pd.DataFrame(times).to_csv(run / FILES["timings"], index=False)
        feat.record_step(run, STEP, {
            "targets_done": [t["target"] for t in times],
            "fold_table_returned_by_run_benchmark": "equal to the fold table, row for row"},
            add=True)
        print(f"[ratiokey] {target}: {times[-1]['seconds']} s")

    minutes = round((time.time() - started) / 60, 1)
    feat.record_step(run, STEP, {"minutes_total": minutes}, add=True)
    print(f"\n[ratiokey] done in {minutes} min -> {run}/")


if __name__ == "__main__":
    main()
