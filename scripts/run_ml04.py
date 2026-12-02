"""ML04 two-arm representation ablation.

Runs the ML01 leakage-safe protocol twice on the same rows -- Arm A on absolute
masses, Arm B on the ratio features -- so the only thing that varies is the
representation. Writes per-arm leaderboards and per-fold metrics, the A-vs-B
comparison, fold assignments, the conformal model choice, the V3 screening,
and run_config.json (what was run, on which data rules, with which grids, from
which commit and which data files).

    python -m scripts.run_ml04 --target both --outdir runs/<run folder>
    python -m scripts.run_ml04 --target both --as-published --outdir runs/<run folder>

The output folder lies under runs/ of the repository (default runs/ml04_run)
and must not exist yet: the run stops if it does, as the R2 runners do.

--as-published is the sensitivity run on V1 without C1 and C5, set up as R2
Part 5.5: cross-validation only, the group split, CatBoost / XGBoost /
ExtraTrees / Stack. --algorithms and --splits restrict any run by hand.

Every algorithm but Stack is tuned in the inner loop. The grids searched are
Part 4's final grids in every run, read through r2_final_grids as R2 Parts 5.1
and 5.4 read them; the grid-edge rule is not applied again. --no-tune switches
the tuning off (recorded; the final steps refuse such a run folder). --tune is
still accepted and changes nothing: tuning is the default.

Before anything is loaded or written the run stops if the output folder is not
under runs/, if files outside runs/ are uncommitted (--allow-dirty runs all
the same and is recorded), if a data file does not have its registered
SHA-256, or if Part 4's record is missing, does not have its registered
SHA-256, or is from a mock run or from a dirty tree. Any error of the V3
screen stops the run before the benchmark starts.

The conformal step and SHAP that follow (ml04_finalize, ml04_shap) use one base
model for both arms (ml04_features.BASE_MODEL), tuned there as in ML01 R2
Part 4; conformal_model_choice_<target>.txt names it. Order of a main run:
run_ml04, ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest. After run_ml04 --as-published:
ml04_manifest only.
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

try:
    from scripts import data_prep as dp
    from scripts import evaluate as ev
    from scripts import models as M
    from scripts import ml04_features as feat
except ImportError:
    import data_prep as dp, evaluate as ev, models as M, ml04_features as feat

SEED = 42
OUTER_FOLDS, INNER_FOLDS = 5, 3
SPLIT_MODES = feat.SPLIT_MODES   # ("group", "random")


def run_arm(arm_name, X, y, groups, numeric_cols, categorical_cols, *, target, tune,
            algorithms=None, split_modes=SPLIT_MODES, grids=None):
    """Run one arm through the ML01 benchmark, by default every algorithm for
    both the group and random splits.

    algorithms restricts the run to the names given ("Stack" stands for the
    stacking ensemble); split_modes to the splits given. Each algorithm is
    fitted on its own over the same fixed folds, so a restricted run gives the
    numbers the full run gives for those algorithms. grids, {name: search
    space}, is handed to models.get_algorithms unchanged: main passes Part 4's
    final grids of the algorithms that run, the grids it writes to
    run_config.json, so the grids on record are the grids searched.
    """
    algos = M.get_algorithms(numeric_cols, categorical_cols, random_state=SEED, grids=grids)
    if algorithms is not None:
        algos = {name: algos[name] for name in algos if name in algorithms}
    frames = []
    fold_frames = []
    pred_rows = []
    for split_mode in split_modes:
        per_fold, fold_assign = ev.run_benchmark(
            X, y, groups, algos, target=target, split_mode=split_mode,
            size_config="FULL", n_splits=OUTER_FOLDS, tune=tune,
            inner_splits=INNER_FOLDS, seed=SEED,
            numeric_cols=numeric_cols, categorical_cols=categorical_cols,
            include_stacking=algorithms is None or "Stack" in algorithms,
            predictions_out=pred_rows,
        )
        per_fold["arm"] = arm_name
        frames.append(per_fold)
        # Keep the fold table from BOTH splits -- the group split is the paper's
        # backbone, so both must reach disk, tagged by split_mode.
        fold_assign = fold_assign.copy()
        fold_assign["split_mode"] = split_mode
        fold_frames.append(fold_assign)
    all_folds = pd.concat(frames, ignore_index=True)
    summary = ev.summarise(all_folds)
    summary["arm"] = arm_name
    fold_both = pd.concat(fold_frames, ignore_index=True)
    preds = pd.DataFrame(pred_rows)
    preds["arm"] = arm_name
    return all_folds, summary, fold_both, preds


def tuning_record(split_modes):
    """How evaluate.run_benchmark tunes (the default; not with --no-tune), and
    where the parameters it selects are written, for run_config.json."""
    inner = {"group": f"GroupKFold({INNER_FOLDS}) by mixture group, no shuffle",
             "random": f"KFold({INNER_FOLDS}, shuffle=True, random_state={SEED}), rows not grouped"}
    return {
        "search": "GridSearchCV over the grid of the algorithm (grids), scoring "
                  "neg_root_mean_squared_error, refit on the rows tuned on",
        "tuned_on": "the training rows of each outer fold",
        "inner_split": {mode: inner[mode] for mode in split_modes},
        "not_tuned": "Stack (evaluate.run_benchmark never searches it)",
        "selected_parameters": "column best_params of armA_cv_metrics_<target>.csv and "
                               "armB_cv_metrics_<target>.csv, one row per algorithm, "
                               "split and outer fold",
    }


def compare_arms(sumA, sumB):
    """A-vs-B on the honest split, sorted by mass R2."""
    def slice_(s):
        return (s[(s.split_mode == "group") & (s.size_config == "full")]
                [["algorithm", "R2_mean", "R2_sd", "RMSE_mean", "MAE_mean"]])
    a = slice_(sumA).set_index("algorithm")
    b = slice_(sumB).set_index("algorithm")
    cmp = a.join(b, lsuffix="_massA", rsuffix="_ratioB")
    cmp["R2_delta_BminusA"] = cmp["R2_mean_ratioB"] - cmp["R2_mean_massA"]
    return cmp.reset_index().sort_values("R2_mean_massA", ascending=False)


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="both", choices=["fc", "ff", "both"])
    parser.add_argument("--tune", action="store_true",
                        help="accepted for commands already written; tuning is the default")
    parser.add_argument("--no-tune", action="store_true",
                        help="fit every algorithm with the settings of models.py, no search "
                             "(recorded; the final steps refuse such a run folder)")
    parser.add_argument("--outdir", default=feat.DEFAULT_RUN_DIR,
                        help="the run folder, under runs/; it must not exist yet")
    parser.add_argument("--as-published", action="store_true",
                        help="V1 without C1 and C5, cross-validation only. Unless --algorithms / "
                             "--splits say otherwise: the group split and CatBoost, XGBoost, "
                             "ExtraTrees, Stack (as R2 Part 5.5). The V3 screening is skipped.")
    parser.add_argument("--algorithms", nargs="+", metavar="NAME",
                        help="run these algorithms only (the names in models.py, and Stack)")
    parser.add_argument("--splits", nargs="+", choices=SPLIT_MODES,
                        help="run these split modes only")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    if args.tune and args.no_tune:
        parser.error("--tune and --no-tune are given together")
    tune = not args.no_tune
    out = Path(args.outdir)
    started = time.time()
    dp.V1_AS_PUBLISHED = args.as_published   # before anything is loaded
    # Before anything is loaded or written: stops if the output folder is not
    # under runs/, if files outside runs/ are uncommitted or if a data file
    # does not have its registered SHA-256.
    feat.require_run_folder(out)
    checks = feat.check_before_run(args.allow_dirty)
    # Part 4's final grids; stops if that record is missing, does not have its
    # registered SHA-256, or is from a mock run or from a dirty tree.
    final_grids, grids_source = feat.final_grids()

    known = list(M.get_algorithms([], [], random_state=SEED)) + ["Stack"]
    wanted = args.algorithms or (feat.AS_PUBLISHED_ALGORITHMS if args.as_published else known)
    unknown = [name for name in wanted if name not in known]
    if unknown:
        parser.error(f"unknown algorithm(s) {unknown}; choose from {known}")
    algorithms = [name for name in known if name in wanted]
    split_modes = tuple(args.splits or (feat.AS_PUBLISHED_SPLITS if args.as_published
                                        else SPLIT_MODES))
    # The grids of this run: the final grid of each algorithm that runs, the
    # same for both arms (a tuned algorithm without one stops the run here).
    # Stack has none (evaluate.run_benchmark never tunes it).
    grids = {name: final_grids[name] for name in algorithms if name != "Stack"}
    if args.as_published:
        print(f"[run] V1 as published (C1 and C5 off): cross-validation only, "
              f"splits {list(split_modes)}, algorithms {algorithms}; no V3 screening")

    targets = ["fc", "ff"] if args.target == "both" else [args.target]
    # A new folder for every run, as the R2 runners: an existing one stops the
    # run here, so that no record or file of an earlier run is mixed in.
    out.mkdir(parents=True, exist_ok=False)

    # V3 screening (compressive only; not part of the as-published case). Built
    # before the benchmark so that a count that is off, or any other error of
    # the screen, stops the run at once.
    v3_record = None
    if "fc" in targets and not args.as_published:
        _, screening, v3_record = feat.build_v3_screen()
        screening.to_csv(out / "v3_screening.csv", index=False)
        print(f"[fc] V3 screen: {v3_record['rows_per_rule']}")

    run_config = {
        "run_ml04": {
            "created": datetime.now().isoformat(timespec="seconds"),
            "command": "python -m scripts.run_ml04 " + " ".join(sys.argv[1:]),
            "targets": targets, "tune": tune,
            "algorithms": algorithms, "split_modes": list(split_modes),
            "seed": SEED, "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
            # the grids searched in the inner loop; none is searched with --no-tune
            "grids": ({name: {param: list(values) for param, values in space.items()}
                       for name, space in grids.items()} if tune else {}),
            # where they were read from: file, its SHA-256 and form, Part 4's commit
            "grids_source": grids_source,
            "grid_edge_rule": "not applied again",
            # how the benchmark tunes, and where the selected parameters are written
            "tuning": tuning_record(split_modes) if tune else "none (--no-tune given)",
            "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
            "rows": {}, "mixture_groups": {},
            **checks,   # input_sha256, allow_dirty, git
        },
        **feat.data_record(v3_record),
    }

    def save_run_config():
        (out / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    save_run_config()

    for target in targets:
        print(f"\n{'#' * 10} {target.upper()} {'#' * 10}")
        row_ids = dp.load_training(target, verify=False)["row_id"].values
        if args.as_published:   # the row counts R2 Part 5.5 checks
            assert len(row_ids) == feat.AS_PUBLISHED_ROWS[target], (
                f"{target}: {len(row_ids)} rows, as published is {feat.AS_PUBLISHED_ROWS[target]}")

        _, XA, yA, numA, catA = feat.build_arm_A(target)
        XA.index = row_ids
        _, XB, yB, numB, catB, _ = feat.build_arm_B(target)
        XB.index = row_ids
        groups = dp.get_groups(dp.load_training(target, verify=False), target).to_numpy()
        run_config["run_ml04"]["rows"][target] = len(row_ids)
        run_config["run_ml04"]["mixture_groups"][target] = len(set(groups))
        save_run_config()

        print(f"[{target}] Arm A: {XA.shape}, Arm B: {XB.shape}, groups: {len(set(groups))}")
        print(f"[{target}] running Arm A (mass)...")
        pfA, sumA, faA, cvpA = run_arm("A_mass", XA, yA, groups, numA, catA, target=target, tune=tune,
                                       algorithms=algorithms, split_modes=split_modes, grids=grids)
        print(f"[{target}] running Arm B (ratio+age)...")
        pfB, sumB, _, cvpB = run_arm("B_ratio", XB, yB, groups, numB, catB, target=target, tune=tune,
                                     algorithms=algorithms, split_modes=split_modes, grids=grids)

        sumA.to_csv(out / f"armA_cv_summary_{target}.csv", index=False)
        sumB.to_csv(out / f"armB_cv_summary_{target}.csv", index=False)
        pfA.to_csv(out / f"armA_cv_metrics_{target}.csv", index=False)
        pfB.to_csv(out / f"armB_cv_metrics_{target}.csv", index=False)
        cmp = compare_arms(sumA, sumB)
        cmp.to_csv(out / f"representation_compare_{target}.csv", index=False)
        faA.to_csv(out / f"fold_assignments_{target}.csv", index=False)
        pd.concat([cvpA, cvpB], ignore_index=True).to_csv(
            out / f"cv_predictions_{target}.csv", index=False)

        print(f"\n[{target}] Representation comparison (group arm, top rows):")
        print(cmp.head(6).to_string(index=False))

        if args.as_published:
            continue   # cross-validation only: no conformal step follows

        # Record which model each arm's conformal step (and SHAP) will use: the
        # base, tuned in those steps; it does not depend on the benchmark.
        print(f"[{target}] conformal and SHAP base model, both arms: {feat.BASE_MODEL}")
        with open(out / f"conformal_model_choice_{target}.txt", "w") as fh:
            fh.write(f"A_mass: {feat.BASE_MODEL}\nB_ratio: {feat.BASE_MODEL}\n")
        # Training rows per FA/cm band, the bands of the conformal step.
        try:
            from scripts import ml04_predict as P
            print(f"[{target}] FA/cm band census: {P.band_census(target)}")
        except Exception as e:
            print(f"[{target}] FA/cm band census skipped: {type(e).__name__}: {e}")

    run_config["run_ml04"]["minutes_total"] = round((time.time() - started) / 60, 1)
    save_run_config()
    # The full inventory + hashes are written by ml04_manifest, which runs last
    # (after every other step) so it can cover every output file.
    if args.as_published:
        print("\n[run] benchmark on V1 as published done. Next: ml04_manifest (inventory + hashes).")
    else:
        print("\n[run] benchmark done. Next: ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, "
              "ml04_repeats, ml04_figures, ml04_provenance, ml04_manifest.")
    print(f"Outputs in {out}/")


if __name__ == "__main__":
    main()
