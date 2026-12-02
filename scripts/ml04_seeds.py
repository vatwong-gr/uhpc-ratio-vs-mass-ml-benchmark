"""Conformal intervals of both ML04 arms across the seeds of the calibration
split, for three base models.

As ML01 R2 Part 5.2b (run_r2_part5_2b): the conformal step of ml04_finalize is
repeated for the bases CatBoost, XGBoost and ExtraTrees (BASES, the bases
outside, the seeds inside) and the seeds 42 to 51 of the group-wise 75/25
proper-training / calibration split. Between the seeds of a base only that
seed varies; between the bases only the estimator and its grid (Part 4's final
grid of the base). The outer folds, the inner tuning folds, the model
random_state (42), the data, the V3 screen and the FA/cm band rule stay as in
ml04_finalize. CatBoost with seed 42 is the headline (ml04_finalize); the
other bases and seeds are sensitivity runs. The benchmark (run_ml04) and SHAP
(ml04_shap) are not repeated.

For each base and seed, by the functions of ml04_finalize: the CV tier of both
arms and both targets (five models each) and the one external model per arm
and target, which predicts the MSU mixes at both assumed cement grades and,
for Arm B fc, the headline and metakaolin rows of V3. Each model is tuned on
that seed's 75 % and its band quantiles come from that seed's calibration
residuals, so which bands have a quantile of their own can change with the
seed and with the base. 24 grid searches per base and seed.

CatBoost seed 42 runs first and must reproduce the headline ml04_finalize
wrote into the same run folder: for every reported set n and the covered
count have to be equal, and the fits have to be those of conformal_fits.csv
(the same models in the same order; the selected parameters, n_proper,
n_calib, the calibration rows per band and whether a band took the pooled
quantile equal; q and the band quantiles within 1e-9). The run stops, after
writing its check table and its record, if any of these differs, and before
any search if those files are missing. XGBoost and ExtraTrees have no
reference inside ML04, so the step checks their seed 42 against nothing; the
record says so.

The estimators are those models.get_algorithms builds, as in Part 5.2b, with
one setting changed for the seed step: ExtraTrees is set to one thread
(n_jobs=1 in ml04_features.base_model; the setting of ML01 R3 B3,
run_r3_b3_normalised.py, made there on a pipeline refitted from saved
settings). XGBoost runs on models.XGB_N_JOBS threads. Two things are then
expected of every base and not enforced: that a fitted model predicts the same
rows the same way at every call, and that a second run of the seed step
repeats the first. The band step, which predicts the calibration rows a second
time, keeps its tolerance as a guard: it compares its pooled quantile with the
q of r2_conformal.calibrated_model within ml04_finalize.BAND_Q_TOL and stops
on a larger difference; that q stays the pooled quantile in force and on
record, and the largest difference found is recorded per base (0 is expected).
Between runs only CatBoost seed 42 is compared, with the headline. The
benchmark (run_ml04, ml04_ratiokey, ml04_repeats) keeps the estimators of
models.get_algorithms as they are.

    python -m scripts.ml04_seeds runs/<run folder> [--bases CatBoost ...]
        [--seeds 42 43 ...] [--allow-dirty]

Run after ml04_finalize (order of a main run: run_ml04, ml04_finalize,
ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats, ml04_figures,
ml04_provenance, ml04_manifest). Before anything is loaded or written the step
makes the checks ml04_finalize makes (ml04_features.require_run_folder,
require_run_ml04_record, refuse_as_published, refuse_untuned,
check_before_run, final_grids). Its files carry the prefix seeds_ and are
written anew after every base and seed; those with rows per run carry the
columns base and seed:

  seeds_predictions_intervals.csv  the interval of every row of every tier
  seeds_conformal_fits.csv         the fit of every model (the columns of
                                   conformal_fits.csv, base and seed)
  seeds_coverage_by_seed.csv       per base, seed and reported set: n, covered,
                                   coverage, mean_width, used_pooled_quantile
  seeds_coverage_over_runs.csv     per reported set over all runs: runs, n,
                                   median / min / max of coverage, covered and
                                   mean width; runs that took the pooled quantile
  seeds_coverage_over_runs_by_base.csv   the same per base
  seeds_seed42_check.csv           CatBoost seed 42 against the headline, per
                                   reported set
  seeds_timings.csv                seconds per base and seed
  seeds_calibration_residuals_<base>.csv   the calibration rows of every model
                                   of the base (the columns of
                                   calibration_residuals.csv)

The reported sets: per target, arm and tier (CV_indomain, TierC_MSU at each
assumed grade, and for Arm B fc V3_crossdataset and V3_metakaolin) all rows
(band OVERALL) and the rows of each FA/cm band present; for MSU also the
subsets in_domain and ood_ca. What the step runs on is added to the run's
run_config.json under ml04_seeds before any model is fitted, the seed-42 check
and the runs done as they exist.
"""

import argparse
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import ml04_features as feat
from scripts import ml04_finalize as fin
from scripts import models as M
from scripts import r2_conformal as RC

BASES = ("CatBoost", "XGBoost", "ExtraTrees")   # as run_r2_part5_2b.BASES
SEEDS = tuple(range(42, 52))   # as run_r2_part5_2b.SEEDS
TARGETS = ("fc", "ff")
MSU_TIER = "TierC_MSU"         # the tier ml04_finalize.predict_msu writes
PREFIX = "seeds_"
FILES = {name: f"{PREFIX}{name}.csv" for name in (
    "predictions_intervals", "conformal_fits", "coverage_by_seed", "coverage_over_runs",
    "coverage_over_runs_by_base", "seed42_check", "timings")}
RESIDUAL_FILES = {base: f"{PREFIX}calibration_residuals_{base}.csv" for base in BASES}
# What ml04_finalize wrote into the run folder with seed 42: the interval files
# seed 42 must reproduce, in the order one_seed builds its rows, and the fits.
HEADLINE_FILES = tuple(f"{name}_{target}.csv" for target in TARGETS
                       for name in ("predictions_intervals", "msu_predictions")
                       ) + ("v3_crossdataset_predictions.csv",)
HEADLINE_FITS = "conformal_fits.csv"
KEY = ["target", "arm", "tier", "subset", "band"]
MODEL = ["target", "arm", "model", "outer_fold"]
# The entries of a fit the seed-42 check enforces: equal, and within Q_TOLERANCE.
FIT_EQUAL = (["best_params", "n_proper", "n_calib"] + [f"n_calib_{band}" for band in feat.BANDS]
             + [f"q_is_pooled_{band}" for band in feat.BANDS])
FIT_WITHIN = ["q"] + [f"q_{band}" for band in feat.BANDS]
Q_TOLERANCE = feat.Q_TOLERANCE


def one_seed(seed, base=feat.BASE_MODEL):
    """Every tier of both arms and both targets for one base and one seed of
    the calibration split, by the functions ml04_finalize runs with BASE_MODEL
    and seed 42. Returns (the interval of every row, the fit of every model,
    the calibration rows of every model)."""
    rows, fits, residuals, external = [], [], [], {}
    for target in TARGETS:
        cv, _, msu, target_fits, external[target], calibration = fin.conformal_tiers(target, seed, base)
        rows += [cv, msu]
        fits += target_fits
        residuals.append(calibration)
    v3, _ = fin.v3_intervals(*external["fc"]["B_ratio"], base)
    return (pd.concat(rows + [v3], ignore_index=True), pd.DataFrame(fits),
            pd.concat(residuals, ignore_index=True))


def _reported_sets(rows):
    """The sets reported, per target, arm and tier: all rows and the rows of
    each FA/cm band present; for MSU also the subsets in_domain and ood_ca, as
    r2_tiers reports Tier C. The MSU tier is reported per assumed cement grade
    and carries the grade in its name, as in r2_tiers."""
    grade = rows["cement_grade_assumed"]
    tier = rows["tier"].where(grade.isna(), rows["tier"] + "_grade" + grade.map("{:g}".format))
    for (target, arm, name), g in rows.assign(tier=tier).groupby(["target", "arm", "tier"], sort=False):
        yield target, arm, name, "all", "OVERALL", g
        for band in feat.BANDS:
            if (g["fa_band"] == band).any():
                yield target, arm, name, "all", band, g[g["fa_band"] == band]
        if name.startswith(MSU_TIER):
            for tag in ("in_domain", "ood_ca"):
                if (g["subset_tag"] == tag).any():
                    yield target, arm, name, tag, "OVERALL", g[g["subset_tag"] == tag]


def summarise(rows):
    """n, covered count, coverage, mean width and whether a row took the pooled
    quantile, per reported set."""
    out = []
    for target, arm, tier, subset, band, g in _reported_sets(rows):
        covered = int(((g["y_true"] >= g["lo"]) & (g["y_true"] <= g["hi"])).sum())
        out.append({"target": target, "arm": arm, "tier": tier, "subset": subset, "band": band,
                    "n": len(g), "covered": covered, "coverage": covered / len(g),
                    "mean_width": float((g["hi"] - g["lo"]).mean()),
                    "used_pooled_quantile": bool(g["band_used_pooled_quantile"].any())})
    return pd.DataFrame(out)


def require_headline(run_dir):
    """Stop unless the files of ml04_finalize that seed 42 is checked against
    are in the run folder."""
    missing = [name for name in HEADLINE_FILES + (HEADLINE_FITS,) if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"ml04_seeds checks seed 42 against the headline of ml04_finalize, and {run_dir} "
            f"does not hold {missing}; run python -m scripts.ml04_finalize {run_dir} first")


def check_seed42(coverage, fits, run_dir):
    """Seed 42 of BASE_MODEL against the headline ml04_finalize wrote into the
    same run folder.

    Returns (table, record). table: per reported set n and the covered count of
    this run and of the headline files, and whether they are equal. record, for
    run_config.json: reproduces_headline is true when every reported set of
    either side has its counterpart and equal n and covered count. fits says,
    entry by entry, for how many models the fit of seed 42 equals
    conformal_fits.csv; its reproduces_fits is true when the models are the
    same in the same order, the entries FIT_EQUAL are equal and the entries
    FIT_WITHIN agree within Q_TOLERANCE for every model. main stops the run
    unless both are true.
    """
    headline = pd.concat([pd.read_csv(run_dir / name, float_precision="round_trip")
                          for name in HEADLINE_FILES], ignore_index=True)
    reference = summarise(headline)
    table = coverage[KEY + ["n", "covered"]].merge(
        reference[KEY + ["n", "covered"]], on=KEY, how="left", suffixes=("", "_headline"))
    table["equal"] = ((table["n"] == table["n_headline"])
                      & (table["covered"] == table["covered_headline"]))
    unmatched = len(reference) - int(table["covered_headline"].notna().sum())

    head = pd.read_csv(run_dir / HEADLINE_FITS, float_precision="round_trip")
    same_models = (list(head.columns) == list(fits.columns) and len(head) == len(fits)
                   and head[MODEL].fillna(-1).values.tolist() == fits[MODEL].fillna(-1).values.tolist())
    fit_record = {"file": HEADLINE_FITS, "models": len(fits), "same_models": bool(same_models),
                  "enforced_equal": list(FIT_EQUAL), "enforced_within_tolerance": list(FIT_WITHIN),
                  "q_tolerance": Q_TOLERANCE, "reproduces_fits": False}
    if same_models:
        equal = {col: int((fits[col].to_numpy() == head[col].to_numpy()).sum())
                 for col in fits.columns if col not in MODEL}
        gaps = {col: (fits[col] - head[col]).abs() for col in FIT_WITHIN}
        within = {col: int((gap <= Q_TOLERANCE).sum()) for col, gap in gaps.items()}
        fit_record.update({
            "models_equal_per_entry": equal,
            "all_equal": all(n == len(fits) for n in equal.values()),
            "models_within_tolerance_per_entry": within,
            "q_max_abs_difference": float(gaps["q"].max()),
            "band_q_max_abs_difference": float(max(gaps[col].max() for col in FIT_WITHIN[1:])),
            "reproduces_fits": bool(all(equal[col] == len(fits) for col in FIT_EQUAL)
                                    and all(n == len(fits) for n in within.values()))})
    record = {
        "base": feat.BASE_MODEL,
        "reference": list(HEADLINE_FILES), "reported_sets": len(table),
        "sets_equal": int(table["equal"].sum()), "headline_sets_without_counterpart": unmatched,
        "reproduces_headline": bool(table["equal"].all() and unmatched == 0),
        "fits": fit_record,
    }
    return table, record


def over_runs(by_seed, keys):
    """Median, min and max of coverage, covered count and mean width over the
    runs, as run_r2_part5_2b.over_runs (keys [] for all runs, ["base"] per
    base), and the number of runs in which a row of the set took the pooled
    quantile."""
    stats = by_seed.groupby(keys + KEY, sort=False).agg(
        runs=("seed", "size"), n=("n", "first"),
        coverage_median=("coverage", "median"), coverage_min=("coverage", "min"), coverage_max=("coverage", "max"),
        covered_median=("covered", "median"), covered_min=("covered", "min"), covered_max=("covered", "max"),
        width_median=("mean_width", "median"), width_min=("mean_width", "min"), width_max=("mean_width", "max"),
        runs_pooled_quantile=("used_pooled_quantile", "sum"))
    return stats.reset_index()


def step_record(checks, grids, grids_source, seeds, bases):
    """What this step runs on, for run_config.json: the bases with their
    grids, the seeds, what varies and what is fixed (the words of
    run_r2_part5_2b's record), the settings it shares with ml04_finalize
    (ml04_finalize.conformal_record: tuning, bands), which bases have a
    seed-42 reference and the checks made before the run (input_sha256,
    allow_dirty, git). The seed-42 check, the runs done and the minutes are
    added when they exist."""
    conformal = fin.conformal_record(grids)
    for entry in ("base", "grid", "seed", "residuals_file"):   # under bases, grids, seeds, files
        del conformal[entry]
    conformal["fits_file"] = FILES["conformal_fits"]
    no_reference = ("none inside ML04, which has no earlier run of this base: the step checks "
                    "its seed 42 against nothing")
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": "python -m scripts.ml04_seeds " + " ".join(sys.argv[1:]),
        "purpose": "the conformal step of ml04_finalize across 75/25 calibration-split "
                   "seeds, for three base models, as ML01 R2 Part 5.2b (run_r2_part5_2b)",
        "bases": list(bases), "seeds": list(seeds),
        "headline": f"{feat.BASE_MODEL}, seed {RC.SEED} (ml04_finalize); the other bases and "
                    "seeds are sensitivity runs",
        "varied": "seed of the group-wise 75/25 proper-training / calibration split only",
        "fixed": {"outer_folds": f"GroupKFold({fin.OUTER_FOLDS}), no shuffle",
                  "inner_tuning": f"GroupKFold({RC.INNER_FOLDS}) on the "
                                  f"{100 * (1 - RC.CALIB_SIZE):g} % part",
                  "model_random_state": fin.SEED},
        "not_repeated": "the benchmark (run_ml04) and SHAP (ml04_shap)",
        # the grid searched for every model of a base: Part 4's final grid of that base
        "grids": {base: {param: list(values) for param, values in grids[base].items()}
                  for base in bases},
        # where the grids were read from: file, its SHA-256 and form, Part 4's commit
        "grids_source": grids_source,
        "conformal": conformal,
        "seed42_reference": {base: ({"intervals": list(HEADLINE_FILES), "fits": HEADLINE_FITS}
                                    if base == feat.BASE_MODEL else no_reference)
                             for base in bases},
        "files": {**FILES, "calibration_residuals": {base: RESIDUAL_FILES[base] for base in bases}},
        "estimators": "as models.get_algorithms builds them, with one setting changed in the seed "
                      "step: ExtraTrees runs on one thread (n_jobs=1, the setting of ML01 R3 B3); "
                      "XGBoost runs on xgboost_n_jobs threads",
        "repeatability": "expected of every base in the seed step, not enforced: a fitted model "
                         "predicts the same rows the same way at every call (so "
                         "band_q_largest_difference is expected to be 0), and a second run of the "
                         "seed step repeats the first. Enforced: the band step stops if its pooled "
                         "quantile is off calibrated_model's q by more than "
                         "conformal.band_q_tolerance, and the largest difference per base is "
                         "recorded; between runs only CatBoost seed 42 is compared, with the "
                         "headline (seed42_check)",
        "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
        **checks,
    }


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default=feat.DEFAULT_RUN_DIR,
                        help="the folder run_ml04 and ml04_finalize wrote, under runs/")
    parser.add_argument("--bases", nargs="+", choices=BASES, default=list(BASES),
                        help=f"base models; the first must be {feat.BASE_MODEL} "
                             "(default: all three)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                        help="seeds of the calibration split; the first must be 42 "
                             "(default: 42 to 51)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    if args.bases[0] != feat.BASE_MODEL:
        parser.error(f"{feat.BASE_MODEL} runs first: its seed {RC.SEED} is the check against "
                     "ml04_finalize")
    if len(set(args.bases)) != len(args.bases):
        parser.error("a base is given twice")
    if args.seeds[0] != RC.SEED:
        parser.error(f"seed {RC.SEED} runs first, to check that it reproduces ml04_finalize")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("a seed is given twice")
    run = Path(args.run_dir)
    # The run folder lies under runs/ and holds a run_ml04 record. A folder of
    # run_ml04 --as-published or --no-tune is refused. Then the checks of
    # run_ml04 and ml04_finalize, before anything is loaded or written; Part
    # 4's final grids; and the headline files seed 42 is checked against.
    feat.require_run_folder(run)
    feat.require_run_ml04_record(run, "ml04_seeds")
    feat.refuse_as_published(run, "ml04_seeds")
    feat.refuse_untuned(run, "ml04_seeds")
    checks = feat.check_before_run(args.allow_dirty)
    grids, grids_source = feat.final_grids()
    require_headline(run)
    feat.record_step(run, "ml04_seeds",
                     step_record(checks, grids, grids_source, args.seeds, args.bases))
    started = time.time()

    rows, coverage, fits, times, residuals, done, band_gaps = [], [], [], [], {}, {}, {}
    for base in args.bases:
        first_gap = len(fin.BAND_Q_GAPS)   # the band-step differences of this base start here
        for seed in args.seeds:
            start = time.time()
            r, f, calibration = one_seed(seed, base)
            c = summarise(r)
            if base == feat.BASE_MODEL and seed == RC.SEED:
                table, record = check_seed42(c, f, run)
                table.to_csv(run / FILES["seed42_check"], index=False)
                feat.record_step(run, "ml04_seeds", {"seed42_check": record}, add=True)
                if not record["reproduces_headline"]:
                    raise RuntimeError(
                        f"{base} seed {seed} does not reproduce the headline of ml04_finalize in "
                        f"{run}: {record['reported_sets'] - record['sets_equal']} of "
                        f"{record['reported_sets']} reported sets differ in n or in the covered "
                        f"count, {record['headline_sets_without_counterpart']} set(s) of the "
                        f"headline have no counterpart ({FILES['seed42_check']}):\n"
                        f"{table[~table['equal']].to_string(index=False)}")
                if not record["fits"]["reproduces_fits"]:
                    raise RuntimeError(
                        f"{base} seed {seed} does not reproduce the fits of ml04_finalize in "
                        f"{run} ({HEADLINE_FITS}): the models, the selected parameters, n_proper, "
                        "n_calib, the band counts and pooled flags have to be equal and q and "
                        f"the band quantiles within {Q_TOLERANCE:g}; the record seed42_check of "
                        f"ml04_seeds in run_config.json says which differ: {record['fits']}")
                print(f"[seeds] {base} seed {seed} reproduces ml04_finalize: the covered counts "
                      f"of {record['reported_sets']} reported sets and the fits of "
                      f"{record['fits']['models']} models ({HEADLINE_FITS}; all entries exactly "
                      f"equal: {record['fits']['all_equal']})")
            tag = {"base": base, "seed": seed}
            rows.append(r.assign(**tag))
            coverage.append(c.assign(**tag))
            fits.append(f.assign(**tag))
            residuals.setdefault(base, []).append(calibration)
            times.append({**tag, "seconds": round(time.time() - start, 1)})
            done.setdefault(base, []).append(seed)
            # the files so far, after every base and seed
            by_seed = pd.concat(coverage, ignore_index=True)
            pd.concat(rows, ignore_index=True).to_csv(run / FILES["predictions_intervals"], index=False)
            pd.concat(fits, ignore_index=True).to_csv(run / FILES["conformal_fits"], index=False)
            by_seed.to_csv(run / FILES["coverage_by_seed"], index=False)
            pd.concat(residuals[base], ignore_index=True).to_csv(run / RESIDUAL_FILES[base], index=False)
            overall = over_runs(by_seed, [])
            overall.to_csv(run / FILES["coverage_over_runs"], index=False)
            over_runs(by_seed, ["base"]).to_csv(run / FILES["coverage_over_runs_by_base"], index=False)
            pd.DataFrame(times).to_csv(run / FILES["timings"], index=False)
            band_gaps[base] = max(fin.BAND_Q_GAPS[first_gap:])
            feat.record_step(run, "ml04_seeds", {
                "seeds_done": done, "band_q_largest_difference": band_gaps}, add=True)
            print(f"[seeds] {base} seed {seed}: {times[-1]['seconds']} s")

    print(overall[KEY + ["runs", "n", "covered_median", "covered_min", "covered_max",
                         "coverage_median", "width_median", "runs_pooled_quantile"]]
          .round(3).to_string(index=False))
    minutes = round((time.time() - started) / 60, 1)
    feat.record_step(run, "ml04_seeds", {"minutes_total": minutes}, add=True)
    print(f"\n[seeds] done in {minutes} min -> {run}/")


if __name__ == "__main__":
    main()
