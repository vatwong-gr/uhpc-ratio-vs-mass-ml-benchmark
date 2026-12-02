"""Repeated two-arm benchmark: both ML04 arms across ten fold seeds.

As ML01 R2 Part 5.4 (run_r2_part5_4), for Arm A and Arm B. Ten repeats, seeds
42 to 51. In each repeat both split modes use the repeat's seed
(evaluate.run_benchmark with group_shuffle=True): the group split is
GroupKFold(5, shuffle=True, random_state=seed), the random split KFold(5,
shuffle=True, random_state=seed). All ten algorithms, both targets, nested
tuning as in the benchmark with Part 4's final grids; the inner folds are
those evaluate.run_benchmark builds: GroupKFold(3) on the mixture groups of
the outer training rows in the group split, KFold(3, shuffle=True,
random_state=seed) in the random split. The nine named algorithms keep
random_state 42. Stack is built inside run_benchmark by
models.make_stacking(random_state=seed): its members take the seed of the
repeat, and it is never searched. This is ML01's behaviour and is kept.

Each algorithm is one call of ML01's own evaluate.run_benchmark per seed,
target, arm and split mode, with the arguments run_r2_part5_4.run_repeat
passes. For Arm A these are that runner's calls; for Arm B only X and the
column lists differ.

Paired by seed and fold. Both arms hold the same rows in the same order and
the same mixture groups, and the outer splitters depend only on the number of
rows, the groups and the seed; so fold k of Arm A and fold k of Arm B hold the
same rows, and an arm difference can be formed per fold and seed. The step
checks this in the run: every fold table run_benchmark returns must equal the
first one of its seed, target and split mode, row for row, or the run stops.

Seed 42 runs first. Its random split is the random split of run_ml04 (the same
folds, inner folds, grids and Stack seed), so after the first repeat the mean
R2 per arm, target and algorithm of the random split is compared with
armA_cv_summary_<target>.csv and armB_cv_summary_<target>.csv of the run
folder. The run stops if a row is missing on either side or the largest
difference exceeds 1e-3 (REPRO_TOL, as in run_r2_part5_4).

    python -m scripts.ml04_repeats runs/<run folder> [--seeds 42 43 ...] [--allow-dirty]

On the folder of the main run, after run_ml04 (order of a main run: run_ml04,
ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest). Before anything is loaded the
step stops on a run folder that is not under runs/, on one made with run_ml04
--as-published or --no-tune (recorded as a refusal), on one that does not hold
the full benchmark of run_ml04 (both targets, both split modes, all ten
algorithms) with its summary files, and makes the checks of the other final
steps (ml04_features.check_before_run, final_grids).

Files, in the run folder (prefix repeats_), written anew after every repeat:

  repeats_cv_metrics.csv        the per-fold scores: one row per seed, arm,
                                target, split mode, algorithm and outer fold
                                (the columns of evaluate.run_benchmark, arm
                                and seed)
  repeats_cv_predictions.csv    the held-out prediction of every row
  repeats_fold_assignments.csv  per seed, target, split mode and row: group_id
                                and outer_fold (one table for both arms)
  repeats_timings.csv           seconds per seed, arm, target, split mode and
                                algorithm
  repeats_seed42_check.csv      the seed-42 check

Per-fold scores only: no summary over folds, no optimism gap, no arm
difference, no interval and no test is computed or written here. The mean R2
of the seed-42 check is the one aggregate formed, for its stop. run_ml04 stays
the single pass of the main run: its random split is the seed-42 member of the
repeats; its group split (GroupKFold(5), no shuffle) is not a member, as in
ML01.
"""

import argparse
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts import evaluate as ev
from scripts import models as M
from scripts import ml04_features as feat

STEP = "ml04_repeats"
SEEDS = tuple(range(42, 52))    # as run_r2_part5_4.SEEDS
TARGETS = feat.TARGETS
SPLIT_MODES = feat.SPLIT_MODES
ARMS = {"A_mass": "armA", "B_ratio": "armB"}   # arm -> prefix of run_ml04's summary files
SEED = 42                       # random_state of the nine named algorithms
OUTER, INNER = 5, 3
N_ALGORITHMS = 10               # 9 from models.get_algorithms + Stack
REPRO_TOL = 1e-3                # as run_r2_part5_4.REPRO_TOL
PREFIX = "repeats_"
FILES = {name: f"{PREFIX}{name}.csv" for name in (
    "cv_metrics", "cv_predictions", "fold_assignments", "timings", "seed42_check")}
SUMMARY_FILES = [f"{prefix}_cv_summary_{target}.csv" for prefix in ARMS.values() for target in TARGETS]


def arm_inputs(target):
    """Both arms of one target as run_ml04 hands them to the benchmark:
    (mixture groups, {arm: (X, y, numeric columns, categorical columns)}).
    The same rows in the same order in both arms; X carries row_id as its
    index."""
    row_ids = dp.load_training(target, verify=False)["row_id"].values
    _, XA, yA, numA, catA = feat.build_arm_A(target)
    XA.index = row_ids
    _, XB, yB, numB, catB, _ = feat.build_arm_B(target)
    XB.index = row_ids
    groups = dp.get_groups(dp.load_training(target, verify=False), target).to_numpy()
    return groups, {"A_mass": (XA, yA, numA, catA), "B_ratio": (XB, yB, numB, catB)}


def run_repeat(data, seed, grids, preds):
    """Both arms and both split modes with one seed, every algorithm, both
    targets: the calls of run_r2_part5_4.run_repeat, made for each arm. data is
    {target: arm_inputs(target)}; the held-out predictions are appended to
    preds. Returns (per-fold scores, the fold table of each target and split
    mode, timings, the number of fold tables compared)."""
    metrics, assigns, times, compared = [], [], [], 0
    for target in TARGETS:
        groups, arms = data[target]
        folds = {}
        for arm, (X, y, num, cat) in arms.items():
            algos = M.get_algorithms(num, cat, random_state=SEED, grids=grids)
            jobs = [(name, {name: algos[name]}, False) for name in algos] + [("Stack", {}, True)]
            if len(jobs) != N_ALGORITHMS:
                raise RuntimeError(f"{len(jobs)} algorithms available, the repeats need {N_ALGORITHMS}")
            for mode in SPLIT_MODES:
                for name, algo, stack in jobs:
                    start, before = time.time(), len(preds)
                    per_fold, fa = ev.run_benchmark(
                        X, y, groups, algo, target=target, split_mode=mode, size_config="FULL",
                        n_splits=OUTER, tune=True, inner_splits=INNER, seed=seed,
                        numeric_cols=num, categorical_cols=cat, include_stacking=stack,
                        predictions_out=preds, group_shuffle=True)
                    for p in preds[before:]:
                        p["arm"], p["seed"] = arm, seed
                    times.append({"seed": seed, "arm": arm, "target": target, "split_mode": mode,
                                  "algorithm": name, "seconds": round(time.time() - start, 1)})
                    metrics.append(per_fold.assign(arm=arm, seed=seed))
                    # the pairing: one fold table per seed, target and split mode
                    compared += 1
                    if not fa.equals(folds.setdefault(mode, fa)):
                        raise RuntimeError(
                            f"seed {seed}, {target}, {mode} split: the outer folds of {arm} / {name} "
                            "are not those of the first call of this seed, target and split mode; "
                            "the arms would not pair up fold by fold")
        assigns += [folds[mode].assign(seed=seed) for mode in SPLIT_MODES]
    return (pd.concat(metrics, ignore_index=True), pd.concat(assigns, ignore_index=True),
            pd.DataFrame(times), compared)


def reference_summary(run_dir):
    """The random split of run_ml04 in the run folder, mean R2 per arm, target
    and algorithm, from its summary files. Stops unless every arm and target
    holds all ten algorithms there."""
    frames = []
    for arm, prefix in ARMS.items():
        for target in TARGETS:
            name = f"{prefix}_cv_summary_{target}.csv"
            s = pd.read_csv(Path(run_dir) / name, float_precision="round_trip")
            s = s[(s["split_mode"] == "random") & (s["size_config"] == "full")]
            if len(s) != N_ALGORITHMS or s["algorithm"].nunique() != N_ALGORITHMS:
                raise RuntimeError(f"{name} of {run_dir} holds {len(s)} rows of the random split, "
                                   f"the seed-42 check needs one for each of {N_ALGORITHMS} algorithms")
            frames.append(s[["target", "algorithm", "R2_mean"]].assign(arm=arm))
    return pd.concat(frames, ignore_index=True)


def seed42_check(metrics_42, reference):
    """The random split at seed 42 against the random split of run_ml04, mean
    R2 per arm, target and algorithm (evaluate.summarise, ML01's function).
    An outer join: a row missing on either side leaves a gap in R2_diff."""
    key = ["arm", "target", "algorithm"]
    random = metrics_42[metrics_42["split_mode"] == "random"]
    mine = pd.concat([ev.summarise(random[random["arm"] == arm]).assign(arm=arm) for arm in ARMS],
                     ignore_index=True)
    check = mine[key + ["R2_mean"]].merge(reference[key + ["R2_mean"]], on=key, how="outer",
                                          suffixes=("", "_run_ml04"))
    check["R2_diff"] = check["R2_mean"] - check["R2_mean_run_ml04"]
    return check


def step_record(checks, grids, grids_source, seeds):
    """What this step runs on, for run_config.json: the seeds, the splitters in
    the words of run_r2_part5_4's record, the algorithms, the grids and their
    source, the pairing, the seed-42 reference and the checks made before the
    run. The seed-42 check, the seeds done and the minutes are added when they
    exist."""
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": f"python -m scripts.{STEP} " + " ".join(sys.argv[1:]),
        "purpose": "repeated CV of both arms, grouped and random split paired by seed, as "
                   "ML01 R2 Part 5.4 (run_r2_part5_4)",
        "seeds": list(seeds), "arms": list(ARMS), "targets": list(TARGETS),
        "split_modes": list(SPLIT_MODES),
        "outer": {"group": f"GroupKFold({OUTER}, shuffle=True, random_state=seed)",
                  "random": f"KFold({OUTER}, shuffle=True, random_state=seed)"},
        "inner": {"group": f"GroupKFold({INNER})",
                  "random": f"KFold({INNER}, shuffle=True, random_state=seed)"},
        "model_random_state": SEED,
        "stack": "built inside evaluate.run_benchmark by models.make_stacking(random_state=seed): "
                 "its members take the seed of the repeat, while the nine named algorithms keep "
                 f"random_state {SEED}; Stack is never searched (as in ML01 R2 Part 5.4)",
        "algorithms": list(M.get_algorithms([], [], random_state=SEED)) + ["Stack"],
        "grids": {name: {param: list(values) for param, values in space.items()}
                  for name, space in grids.items()},
        # where they were read from: file, its SHA-256 and form, Part 4's commit
        "grids_source": grids_source,
        "grid_edge_rule": "not applied again",
        "pairing": "both arms hold the same rows and mixture groups, so for a seed, target and "
                   "split mode the outer fold of every row is the same in both arms; every "
                   "fold table evaluate.run_benchmark returns is compared with the first of "
                   "its seed, target and split mode, and the run stops on a difference",
        "seed42_reference": {"files": list(SUMMARY_FILES), "what": "random split of run_ml04, "
                             "mean R2 per arm, target and algorithm", "tolerance_R2": REPRO_TOL},
        "written": "per-fold scores only; no summary over folds, no optimism gap, no arm "
                   "difference, no interval and no test",
        "files": dict(FILES),
        "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
        **checks,
    }


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default=feat.DEFAULT_RUN_DIR,
                        help="the folder of the main run (run_ml04), under runs/")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                        help="seeds of the repeats; the first must be 42 (default: 42 to 51)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    if args.seeds[0] != SEED:
        parser.error(f"seed {SEED} runs first: its random split is checked against run_ml04")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("a seed is given twice")
    run = Path(args.run_dir)
    # Before anything is loaded: the run folder lies under runs/; a folder of
    # run_ml04 --as-published or --no-tune is refused; the folder holds the full
    # benchmark of run_ml04 with its summary files; then the checks of the other
    # final steps, Part 4's final grids and the reference of the seed-42 check.
    feat.require_run_folder(run)
    feat.refuse_as_published(run, STEP)
    feat.refuse_untuned(run, STEP)
    feat.require_full_benchmark(run, STEP, SUMMARY_FILES)
    checks = feat.check_before_run(args.allow_dirty)
    grids, grids_source = feat.final_grids()
    reference = reference_summary(run)
    feat.record_step(run, STEP, step_record(checks, grids, grids_source, args.seeds))
    started = time.time()

    data = {target: arm_inputs(target) for target in TARGETS}
    metrics, assigns, times, preds, done, compared = [], [], [], [], [], 0
    for seed in args.seeds:
        t0 = time.time()
        m, a, t, n = run_repeat(data, seed, grids, preds)
        metrics.append(m)
        assigns.append(a)
        times.append(t)
        compared += n
        if seed == SEED:
            check = seed42_check(m, reference)
            check.to_csv(run / FILES["seed42_check"], index=False)
            worst = check["R2_diff"].abs().max()
            complete = bool(check["R2_diff"].notna().all())
            reproduces = bool(complete and worst <= REPRO_TOL)
            feat.record_step(run, STEP, {"seed42_check": {
                "rows": len(check), "rows_on_both_sides": complete,
                "largest_abs_diff": None if pd.isna(worst) else float(worst),
                "tolerance_R2": REPRO_TOL, "reproduces_run_ml04": reproduces}}, add=True)
            print(f"[repeats] seed {seed} random split vs run_ml04: largest |R2 diff| {worst:.2e}")
            if not reproduces:
                raise RuntimeError(
                    f"seed {seed} does not reproduce the random split of run_ml04 in {run}: a row "
                    f"is missing on one side or the largest |R2 difference| exceeds {REPRO_TOL:g} "
                    f"({FILES['seed42_check']}); stopping")

        # written after every repeat, so a stop loses at most one repeat
        pd.concat(metrics, ignore_index=True).to_csv(run / FILES["cv_metrics"], index=False)
        pd.DataFrame(preds).to_csv(run / FILES["cv_predictions"], index=False)
        pd.concat(assigns, ignore_index=True).to_csv(run / FILES["fold_assignments"], index=False)
        pd.concat(times, ignore_index=True).to_csv(run / FILES["timings"], index=False)
        done.append(seed)
        feat.record_step(run, STEP, {"seeds_done": done, "pairing_check": {
            "fold_tables_compared": compared, "all_equal": True}}, add=True)
        print(f"[repeats] seed {seed} done in {(time.time() - t0) / 60:.1f} min")

    minutes = round((time.time() - started) / 60, 1)
    feat.record_step(run, STEP, {"minutes_total": minutes}, add=True)
    print(f"\n[repeats] done in {minutes} min -> {run}/")


if __name__ == "__main__":
    main()
