"""Conformal intervals, V3 cross-dataset, and MSU anchors for both ML04 arms.

Runs after the benchmark. The step joins two things:

  the model      as ML01 R2 Part 4 (run_r2_part4.conformal, r2_tiers), through
                 ML01's own function r2_conformal.calibrated_model: the
                 training rows are split 75/25 by mixture group, the base
                 (ml04_features.BASE_MODEL, the same for both arms and both
                 targets) is searched over Part 4's final grid with inner
                 GroupKFold(3) on the 75 % proper-training part only and
                 refitted on it. No calibration row takes part in choosing or
                 fitting a model.
  the intervals  Mondrian split conformal on three FA/cm bands (FA/cm = fly
                 ash / cm, rounded to 3 decimals: 0, above 0 up to 0.30, above
                 0.30; the one rule ml04_features.fa_cm_band), the same bands
                 for both arms: one quantile per band, from the absolute
                 residuals of the tuned model on the 25 % calibration part. A
                 band has its own quantile when it holds at least MIN_CALIB
                 calibration rows and the pooled quantile otherwise; a row of
                 a band without a calibration row takes the pooled quantile.
                 The outputs flag every row and band that took the pooled one.

  CV tier         in each outer GroupKFold fold the base is tuned and
                  calibrated on the fold's training rows and predicts the
                  held-out fold (one interval per training row).
  external tiers  one model per target and arm: all training rows are split
                  75/25 by mixture group, the base is tuned and fitted on the
                  75 % and calibrated on the 25 % (its band quantiles). That
                  model predicts the 11 MSU mixes at both assumed cement
                  grades; the Arm B fc model also predicts the screened V3
                  rows.

    python -m scripts.ml04_finalize runs/<run folder> [--allow-dirty]

This step is the headline: base ml04_features.BASE_MODEL, seed 42 of the
calibration split (r2_conformal.SEED). The model functions take the seed and
the base as arguments; ml04_seeds, the next step, repeats them for the seeds
42 to 51 and the three bases of ML01 R2 Part 5.2b.

Before anything is loaded or written the step stops on a run folder that is
not under runs/, holds no run_ml04 record or was made with run_ml04
--as-published or --no-tune (ml04_features.require_run_folder,
require_run_ml04_record, refuse_as_published, refuse_untuned) and
makes the two checks run_ml04 makes (ml04_features.check_before_run): it stops
if files outside runs/ are uncommitted (--allow-dirty runs all the same) or if
a data file does not have its registered SHA-256. It also stops if Part 4's
record does not have its registered SHA-256 (ml04_features.final_grids). What
it runs on, how it tunes and how the bands are set are added to the run's
run_config.json under ml04_finalize before any model is fitted; for every
model the parameters selected, n_proper, n_calib, the pooled q and, per band,
the number of calibration rows, the quantile applied and whether it is the
pooled one are added after each target and written to conformal_fits.csv;
calibration_residuals.csv holds the calibration rows of every model. Last,
Arm A is compared with the record of ML01 R2 Part 4 (ml04_features.part4_check,
armA_part4_check.csv); a difference is recorded and does not stop the step.
"""

import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

try:
    from scripts import data_prep as dp, conformal as C, r2_conformal as RC
    from scripts import ml04_features as feat
except ImportError:
    import data_prep as dp, conformal as C, r2_conformal as RC
    import ml04_features as feat

SEED = 42          # random_state of the base model
OUTER_FOLDS = 5    # outer GroupKFold folds of the CV tier
# The FA/cm bands, their edges and the rounding of FA/cm are ml04_features'
# (BANDS, FA_EDGES_RATIO, FA_DECIMALS, fa_cm_band): one rule for every command.
# Calibration rows a band needs for a quantile of its own; a band with fewer
# takes the pooled quantile. This is the value conformal.conformal_mondrian
# uses (MIN_CALIB inside that function, a name that cannot be imported).
MIN_CALIB = 20
METHOD = f"{C.METHOD_NAME}_mondrian"   # the label conformal.conformal_mondrian writes
# V3 screen status -> prediction tier; removed, excluded and family rows are not predicted.
V3_TIERS = {"headline": "V3_crossdataset", "metakaolin": "V3_metakaolin"}
RESIDUALS_FILE = "calibration_residuals.csv"   # ml04_seeds writes one such file per base
RESIDUAL_COLUMNS = ["target", "arm", "base", "seed", "tier", "outer_fold", "row_id",
                    "fa_over_cm", "fa_over_cm_rounded", "band_unrounded", "band",
                    "y_true", "y_pred", "residual", "quantile_used", "quantile_is_pooled"]
# The band step predicts the calibration rows a second time. A fitted model of
# every base is expected to predict them as before (ExtraTrees: n_jobs=1, set in
# ml04_features.base_model); as a guard the pooled quantile found again must be
# within this tolerance of calibrated_model's q (ML01's r3_intervals.REFIT_TOL).
BAND_Q_TOL = 1e-9
BAND_Q_GAPS = []   # |pooled quantile found again - q| of every model so far, for the step record


def band_quantiles(model, q, info, X, y, groups, fa_over_cm, row_ids, seed=RC.SEED):
    """The Mondrian quantiles of one tuned model, from its calibration rows.

    model, q and info are the three values r2_conformal.calibrated_model
    returned for (X, y, groups) and the calibration seed; fa_over_cm and
    row_ids hold FA/cm and the row id of the same rows. The calibration rows
    are found by the call calibrated_model made (the split depends on nothing
    else) and predicted again here, once. The step stops unless their number
    is info["n_calib"] and the pooled quantile of these residuals is within
    BAND_Q_TOL of q: the rows are then those the model was calibrated on.
    The band rule is that of conformal.conformal_mondrian: a band with at
    least MIN_CALIB calibration rows has the quantile of its own residuals,
    any other band the pooled quantile, which is q itself (the value on
    record). Returns {"pooled": q, and per band that holds a calibration row
    "quantile", "is_pooled", "n_calib"; "calibration": one row per
    calibration row, for the residual file}.
    """
    _, calib = C.group_safe_calibration_split(X, y, groups, RC.CALIB_SIZE, seed)
    y_true = y.iloc[calib].to_numpy(dtype=float)
    y_pred = np.asarray(model.predict(X.iloc[calib]), dtype=float)   # 64-bit, also from a 32-bit base
    residuals = np.abs(y_true - y_pred)
    pooled_again = C._conformal_quantile(residuals, RC.ALPHA)
    if len(calib) != info["n_calib"] or not abs(pooled_again - q) <= BAND_Q_TOL:
        raise RuntimeError(
            "the calibration rows found for the bands are not those of the model: "
            f"{len(calib)} rows and pooled quantile {pooled_again!r}, "
            f"r2_conformal.calibrated_model gave {info['n_calib']} rows and {q!r}")
    BAND_Q_GAPS.append(abs(pooled_again - q))

    fa = np.asarray(fa_over_cm)[calib]
    bands = feat.fa_cm_band(fa).to_numpy()
    quantiles = {"pooled": q, "quantile": {}, "is_pooled": {}, "n_calib": {}}
    for band in np.unique(bands):
        r = residuals[bands == band]
        own = len(r) >= MIN_CALIB
        quantiles["quantile"][band] = C._conformal_quantile(r, RC.ALPHA) if own else q
        quantiles["is_pooled"][band] = not own
        quantiles["n_calib"][band] = len(r)
    quantiles["calibration"] = pd.DataFrame({
        "row_id": np.asarray(row_ids)[calib],
        "fa_over_cm": fa, "fa_over_cm_rounded": np.round(fa.astype(float), feat.FA_DECIMALS),
        "band_unrounded": feat.fa_cm_band(fa, rounded=False).to_numpy(), "band": bands,
        "y_true": y_true, "y_pred": y_pred, "residual": y_true - y_pred,
        "quantile_used": [quantiles["quantile"][b] for b in bands],
        "quantile_is_pooled": [quantiles["is_pooled"][b] for b in bands],
    })
    return quantiles


def band_record(quantiles):
    """The band entries of one model for the fits record: per band the number
    of calibration rows, the quantile applied and whether it is the pooled one.
    A band without a calibration row has 0 rows and the pooled quantile."""
    record = {}
    for band in feat.BANDS:
        record[f"n_calib_{band}"] = int(quantiles["n_calib"].get(band, 0))
        record[f"q_{band}"] = float(quantiles["quantile"].get(band, quantiles["pooled"]))
        record[f"q_is_pooled_{band}"] = bool(quantiles["is_pooled"].get(band, True))
    return record


def banded_intervals(model, quantiles, X, y, row_ids, fa_over_cm, *, target, tier):
    """Per-row prediction and Mondrian interval for one evaluation set.

    Each row takes the quantile of its FA/cm band; a row of a band without a
    calibration row takes the pooled quantile and the pooled flag. The columns
    and their order are those conformal.conformal_mondrian writes.
    """
    y_pred = np.asarray(model.predict(X), dtype=float)   # 64-bit, also from a 32-bit base
    fa_band = feat.fa_cm_band(fa_over_cm).to_numpy()
    widths = np.array([quantiles["quantile"].get(b, quantiles["pooled"]) for b in fa_band])
    pooled_flag = np.array([quantiles["is_pooled"].get(b, True) for b in fa_band])
    return pd.DataFrame({
        "target": target, "tier": tier, "row_id": np.asarray(row_ids),
        "y_true": np.asarray(y), "y_pred": y_pred,
        "lo": y_pred - widths, "hi": y_pred + widths,
        "fa_band": fa_band, "band_used_pooled_quantile": pooled_flag,
        "method": METHOD, "alpha": RC.ALPHA,
    })


def finalize_arm(target, arm_name, X, y, groups, fa_over_cm, row_ids,
                 numeric_cols, categorical_cols, seed=RC.SEED, base=feat.BASE_MODEL):
    """In-domain (CV-tier) intervals for one arm.

    The outer folds are GroupKFold(OUTER_FOLDS), the splitter of
    r2_conformal.cv_tier and of conformal.conformal_cv_tier. In each fold
    r2_conformal.calibrated_model tunes and calibrates the base on the fold's
    training rows; the held-out rows take the quantile of their FA/cm band.
    seed sets only the 75/25 calibration split; the outer folds have no seed.
    Returns (predictions, coverage rows: overall and per band, the fit of each
    outer fold, the calibration rows of each outer fold's model).
    """
    groups, row_ids, fa_over_cm = np.asarray(groups), np.asarray(row_ids), np.asarray(fa_over_cm)
    pipe, space = feat.base_model(numeric_cols, categorical_cols, SEED, base)
    frames, fits, residuals = [], [], []
    for fold, (fit_idx, held_idx) in enumerate(GroupKFold(n_splits=OUTER_FOLDS).split(X, y, groups)):
        X_fit, y_fit, groups_fit = X.iloc[fit_idx], y.iloc[fit_idx], groups[fit_idx]
        model, q, info = RC.calibrated_model(pipe, space, X_fit, y_fit, groups_fit, seed=seed)
        quantiles = band_quantiles(model, q, info, X_fit, y_fit, groups_fit, fa_over_cm[fit_idx],
                                   row_ids[fit_idx], seed)
        part = banded_intervals(model, quantiles, X.iloc[held_idx], y.iloc[held_idx],
                                row_ids[held_idx], fa_over_cm[held_idx],
                                target=target, tier="CV_indomain")
        part["outer_fold"] = fold
        frames.append(part)
        fits.append({"target": target, "arm": arm_name, "model": "CV_indomain",
                     "outer_fold": fold, **info, **band_record(quantiles)})
        residuals.append(quantiles["calibration"].assign(tier="CV_indomain", outer_fold=fold))
    pred = pd.concat(frames, ignore_index=True)
    pred["arm"] = arm_name
    pred["algorithm"] = base

    def coverage(g):
        return float(((g["y_true"] >= g["lo"]) & (g["y_true"] <= g["hi"])).mean())

    width = pred["hi"] - pred["lo"]
    rows = [{
        "target": target, "arm": arm_name, "algorithm": base,
        "tier": "CV_indomain", "band": "OVERALL", "n": len(pred),
        "coverage": coverage(pred), "mean_width": float(width.mean()),
        "median_width": float(width.median()), "used_pooled_fallback": "",
    }]
    for band, g in pred.groupby("fa_band"):
        gw = g["hi"] - g["lo"]
        rows.append({
            "target": target, "arm": arm_name, "algorithm": base,
            "tier": "CV_indomain", "band": band, "n": len(g),
            "coverage": coverage(g), "mean_width": float(gw.mean()),
            "median_width": float(gw.median()),
            "used_pooled_fallback": bool(g["band_used_pooled_quantile"].any()),
        })
    return pred, rows, fits, residuals


def external_model(X, y, groups, fa_over_cm, row_ids, numeric_cols, categorical_cols,
                   seed=RC.SEED, base=feat.BASE_MODEL):
    """The one model of an arm and target for its external tiers (MSU, V3).

    r2_conformal.calibrated_model on all training rows: split 75/25 by mixture
    group (seed), base tuned and fitted on the 75 %, pooled q from the 25 %;
    then the band quantiles of that model, computed once. Returns (model,
    quantiles, record); record holds the selected parameters, n_proper,
    n_calib, the pooled q and the band entries.
    """
    groups = np.asarray(groups)
    pipe, space = feat.base_model(numeric_cols, categorical_cols, SEED, base)
    model, q, info = RC.calibrated_model(pipe, space, X, y, groups, seed=seed)
    quantiles = band_quantiles(model, q, info, X, y, groups, fa_over_cm, row_ids, seed)
    return model, quantiles, {**info, **band_record(quantiles)}


def predict_msu(target, arm_name, model, quantiles, base=feat.BASE_MODEL):
    """Predict the 11 MSU anchors with intervals, across both assumed cement
    grades, with the arm's external model and its band quantiles. The band of
    a mix comes from its FA/cm.

    Arm B ratios are computed from the mass-schema MSU file with the same
    conversion used for training. The team verified this matches their v3-schema
    file cell-for-cell (compressive and splitting) at 4 dp; the only divergence
    is a spec_size_mm inconsistency in their v3 flexural sheet, which they're
    fixing on their side -- so we keep the validated conversion here.
    (That check predates the aggregate ratio becoming (sand + coarse)/cm.)

    The MSU rows come through data_prep.load_msu (feat.load_msu), so the targets
    are the C6 values and row_id holds the mix_id (M001...).
    """
    msu = feat.load_msu(target)
    msu = msu[msu["data_flag"].astype(str).str.startswith(("ok", "rpc_ca"))].copy()
    tcol = dp.TARGETS[target]["target_col"]   # the column C6 sets
    y_true = msu[tcol].to_numpy() if tcol in msu.columns else np.full(len(msu), np.nan)

    frames = []
    for grade in (42.5, 52.5):
        m, Xtest = feat.build_msu_inputs(msu, arm_name, grade)
        p = banded_intervals(model, quantiles, Xtest, y_true, m["row_id"].values,
                             feat.fa_over_cm(m), target=target, tier="TierC_MSU")
        p["arm"] = arm_name
        p["algorithm"] = base
        p["cement_grade_assumed"] = grade
        # The sheets carry a real subset_tag (in_domain / ood_ca); fall back to
        # data_flag only if an older file doesn't have it.
        p["subset_tag"] = (msu["subset_tag"].values if "subset_tag" in msu.columns
                           else msu["data_flag"].values)
        frames.append(p)
    return pd.concat(frames, ignore_index=True)


def v3_intervals(model, quantiles, base=feat.BASE_MODEL):
    """Intervals of the screened V3 rows (curing age set to 28) from the Arm B
    fc external model, the model that predicts the Arm B fc MSU tier, and its
    band quantiles. The band of a V3 row comes from its fly_ash_to_cm_ratio.

    One fitted model, two tiers: the headline rows are V3_crossdataset, the
    metakaolin rows V3_metakaolin (outside V1's support, so reported apart).
    Removed, excluded and family rows are not predicted. Returns (predictions,
    the screen status of every V3 row).
    """
    v3, screening, _ = feat.build_v3_screen()
    status = screening["status"].to_numpy()

    frames = []
    for kept, tier in V3_TIERS.items():
        rows = v3[status == kept]
        frames.append(banded_intervals(model, quantiles, feat.build_v3_inputs(rows),
                                       rows["fc_28d_mpa"].to_numpy(), rows["row_id"].values,
                                       rows["fly_ash_to_cm_ratio"].to_numpy(),
                                       target="fc", tier=tier))
    pred = pd.concat(frames, ignore_index=True)
    pred["arm"] = "B_ratio"
    pred["algorithm"] = base
    return pred, status


def predict_v3_crossdataset(out_dir, model, quantiles):
    """Write the V3 intervals of v3_intervals and their summary per tier.
    Returns {tier: summary}."""
    out_dir = Path(out_dir)
    pred, status = v3_intervals(model, quantiles)
    n_removed = int((status == "removed").sum())
    pred.to_csv(out_dir / "v3_crossdataset_predictions.csv", index=False)

    # n_removed / n_kept keep their meaning (the duplicate screen); n_excluded,
    # n_family and the per-tier n are new.
    summaries = {}
    for tier, p in pred.groupby("tier", sort=False):
        y = p["y_true"].to_numpy()
        err = p["y_pred"].to_numpy() - y
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        summaries[tier] = {
            "tier": tier, "n": len(p),
            "n_removed": n_removed, "n_kept": len(status) - n_removed,
            "n_excluded": int((status == "excluded").sum()),
            "n_family": int((status == "family").sum()), "algorithm": feat.BASE_MODEL,
            "R2": round(1 - ss_res / ss_tot if ss_tot > 0 else float("nan"), 4),
            "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "MAE": round(float(np.mean(np.abs(err))), 3),
            "coverage": round(float(((y >= p["lo"]) & (y <= p["hi"])).mean()), 4),
            "mean_width": round(float((p["hi"] - p["lo"]).mean()), 3),
            "kept_band_counts": str(p["fa_band"].value_counts().to_dict()),
        }
    pd.DataFrame(list(summaries.values())).to_csv(out_dir / "v3_crossdataset_summary.csv", index=False)
    return summaries


def conformal_tiers(target, seed=RC.SEED, base=feat.BASE_MODEL):
    """CV tier and MSU tier of both arms for one target, one seed of the
    calibration split and one base (seed 42 and BASE_MODEL in this step;
    ml04_seeds passes the others). Returns (CV-tier intervals, coverage rows,
    MSU intervals, the fit of every model, {arm: (model, quantiles)}: the
    external model of each arm with its band quantiles, so that the Arm B fc
    model can predict V3; the calibration rows of every model, in
    RESIDUAL_COLUMNS)."""
    _, XA, yA, numA, catA = feat.build_arm_A(target)
    _, XB, yB, numB, catB, _ = feat.build_arm_B(target)
    df = dp.load_training(target, verify=False)
    row_ids = df["row_id"].values
    XA.index = row_ids
    XB.index = row_ids
    groups = dp.get_groups(df, target).to_numpy()
    fa_cm = feat.fa_over_cm(df)   # the bands are those of the mix, the same for both arms

    preds, covs, msus, fits, residuals, external = [], [], [], [], [], {}
    for arm, (X, y, num, cat) in {
        "A_mass": (XA, yA, numA, catA),
        "B_ratio": (XB, yB, numB, catB),
    }.items():
        pred, cov_rows, cv_fits, cv_residuals = finalize_arm(target, arm, X, y, groups, fa_cm,
                                                             row_ids, num, cat, seed, base)
        preds.append(pred)
        covs.extend(cov_rows)
        model, quantiles, record = external_model(X, y, groups, fa_cm, row_ids, num, cat, seed, base)
        fits += cv_fits + [{"target": target, "arm": arm, "model": "external", **record}]
        residuals += [frame.assign(arm=arm) for frame in
                      cv_residuals + [quantiles["calibration"].assign(tier="external")]]
        msus.append(predict_msu(target, arm, model, quantiles, base))
        external[arm] = (model, quantiles)
    residuals = pd.concat(residuals, ignore_index=True).assign(target=target, base=base, seed=seed)
    return (pd.concat(preds, ignore_index=True), pd.DataFrame(covs),
            pd.concat(msus, ignore_index=True), fits, external,
            residuals.reindex(columns=RESIDUAL_COLUMNS))


def run_finalize(target, out_dir):
    """Write the CV tier and the MSU tier of both arms for one target (seed 42).
    Returns (coverage rows, fits, {arm: (model, quantiles)}, calibration rows)."""
    out_dir = Path(out_dir)
    pred, cov, msu, fits, external, residuals = conformal_tiers(target)
    pred.to_csv(out_dir / f"predictions_intervals_{target}.csv", index=False)
    cov.to_csv(out_dir / f"coverage_summary_{target}.csv", index=False)
    msu.to_csv(out_dir / f"msu_predictions_{target}.csv", index=False)
    return cov, fits, external, residuals


def conformal_record(grids):
    """The settings of the conformal models and of the bands, for run_config.json
    (ml04_finalize and ml04_seeds). grids is the first value of
    ml04_features.final_grids. The tuning and split settings are r2_conformal's
    own constants, the band settings ml04_features' and MIN_CALIB of this file.
    """
    edge = feat.FA_EDGES_RATIO[1]
    return {
        "base": feat.BASE_MODEL, "random_state": SEED,
        "method": METHOD, "mondrian": True,
        "band_variable": "FA/cm = fly ash / cm (fly_ash_kg_m3 over "
                         "ml04_ratios.compute_binder for V1 and MSU rows, "
                         "fly_ash_to_cm_ratio for V3 rows)",
        "band_decimals": feat.FA_DECIMALS,
        "band_rounding": f"FA/cm is rounded to {feat.FA_DECIMALS} decimals before the band "
                         "is assigned (ml04_features.fa_cm_band, the one rule of a run); "
                         "the bands are those of the rounded value",
        "band_edges": list(feat.FA_EDGES_RATIO),
        "bands": {"FA_zero": "FA/cm = 0", "FA_low": f"0 < FA/cm <= {edge}",
                  "FA_high": f"FA/cm > {edge}"},
        "min_calib_per_band": MIN_CALIB,
        "band_rule": f"a band with at least {MIN_CALIB} calibration rows has the quantile "
                     "of its own residuals, any other band the pooled quantile; a row of "
                     "a band without a calibration row takes the pooled quantile",
        "band_step_check": "the calibration rows are predicted again for the bands; the pooled "
                           "quantile of these residuals must be within band_q_tolerance of "
                           "calibrated_model's q, which stays the pooled quantile in force",
        "band_q_tolerance": BAND_Q_TOL,
        "alpha": RC.ALPHA, "calib_size": RC.CALIB_SIZE, "seed": RC.SEED,
        "outer_folds": OUTER_FOLDS, "inner_folds": RC.INNER_FOLDS,
        "tuning": f"inner GroupKFold({RC.INNER_FOLDS}) on the "
                  f"{100 * (1 - RC.CALIB_SIZE):g} % proper-training part only",
        "base_tuned": "on the proper-training part, as in ML01 R2 Part 4 "
                      "(r2_conformal.calibrated_model); the band quantiles come from "
                      "the residuals of that tuned model on the calibration part",
        # the grid searched for every model of this step
        "grid": {param: list(values) for param, values in grids[feat.BASE_MODEL].items()},
        "models": "CV_indomain: one per arm, target and outer fold, from the fold's training "
                  "rows; external: one per arm and target, from all training rows, for the "
                  "MSU tier at both grades and (Arm B, fc) the V3 tiers. The rows are split "
                  "75/25 by mixture group: tuned and fitted on the 75 %, calibrated on the 25 %",
        "fits_file": "conformal_fits.csv",
        "residuals_file": RESIDUALS_FILE,
    }


def step_record(checks, grids, grids_source):
    """What this step runs on, how it tunes and how the bands are set, for
    run_config.json. checks is the result of ml04_features.check_before_run
    (input_sha256, allow_dirty, git); grids and grids_source are the two
    values of ml04_features.final_grids. The fit of each model is added under
    fits when it exists, the check against Part 4 under part4_check."""
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": "python -m scripts.ml04_finalize " + " ".join(sys.argv[1:]),
        # where the grid was read from: file, its SHA-256 and form, Part 4's commit
        "grids_source": grids_source,
        "conformal": conformal_record(grids),
        **checks,
    }


if __name__ == "__main__":
    import argparse

    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default=feat.DEFAULT_RUN_DIR,
                        help="the folder run_ml04 wrote, under runs/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    out = Path(args.run_dir)
    # The run folder lies under runs/ and holds a run_ml04 record; a folder of
    # run_ml04 --as-published or --no-tune is refused; then the checks of
    # run_ml04, before anything is loaded or written, and Part 4's final grids
    # (stops if its record is missing, altered, or from a mock run or from a dirty tree).
    feat.require_run_folder(out)
    feat.require_run_ml04_record(out, "ml04_finalize")
    feat.refuse_as_published(out, "ml04_finalize")
    feat.refuse_untuned(out, "ml04_finalize")
    checks = feat.check_before_run(args.allow_dirty)
    grids, grids_source = feat.final_grids()
    feat.record_step(out, "ml04_finalize", step_record(checks, grids, grids_source))

    fits, residuals, external = [], [], {}
    for target in ("fc", "ff"):
        cov, target_fits, external[target], target_residuals = run_finalize(target, out)
        fits += target_fits
        residuals.append(target_residuals)
        # the fit of every model so far, their calibration rows, and the largest
        # difference the band step found between its pooled quantile and q
        pd.DataFrame(fits).to_csv(out / "conformal_fits.csv", index=False)
        pd.concat(residuals, ignore_index=True).to_csv(out / RESIDUALS_FILE, index=False)
        feat.record_step(out, "ml04_finalize", {
            "fits": fits, "band_q_largest_difference": max(BAND_Q_GAPS)}, add=True)
        print(f"\n[{target}] conformal coverage (CV tier, FA/cm Mondrian, {feat.BASE_MODEL} "
              f"tuned on the proper-training part):")
        print(cov.to_string(index=False))

    print("\n[fc] V3 cross-dataset (the Arm B fc external model on the screened V3 rows):")
    for key, value in predict_v3_crossdataset(out, *external["fc"]["B_ratio"]).items():
        print(f"  {key}: {value}")

    # Arm A against Part 4's record: written, recorded and printed; nothing stops.
    feat.record_step(out, "ml04_finalize", {"part4_check": feat.part4_check(fits, out)}, add=True)
    print(f"\nDone. Interval + MSU + V3 files written to {out}/")
