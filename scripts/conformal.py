"""
conformal.py  (M3 -- conformal prediction intervals)
----------------------------------------------------
Wraps a trained regressor in SPLIT conformal prediction intervals.

WHY SPLIT (and not CV+/Jackknife+):
  Split conformal gives the clean 1 - alpha coverage guarantee (90% at
  alpha=0.10). MAPIE's CrossConformalRegressor / JackknifeAfterBootstrap
  guarantee only 1 - 2*alpha in the worst case (= 80% here). Using the
  wrong one would silently invalidate every "90%" claim in the paper.
  We therefore use mapie.regression.SplitConformalRegressor explicitly,
  and every output records method="split_conformal" + guarantee level so
  the claim is auditable. (Requirement, professor 2026-07-22.)

GROUP SAFETY:
  The calibration set is carved out of the training data GROUP-WISE: a
  mixture (group_id) is either entirely in proper-train or entirely in
  calibration, never split. If it straddled, the model would half-know
  the calibration mixtures, the measured errors would be too small, and
  the intervals would come out falsely narrow. GroupShuffleSplit enforces
  this.

MONDRIAN (group-conditional) CALIBRATION:
  Plain conformal gives 90% coverage ON AVERAGE, which can hide e.g. 97%
  at low fly-ash and 80% at high fly-ash. Mondrian calibration computes a
  SEPARATE interval width within each fly-ash band, so ~90% holds ACROSS
  the FA range -- important because high-FA is the low-carbon regime that
  matters most. Implemented as one split-conformal calibration per band.

This module returns tidy per-row records shaped for the M4 output
contract (predictions_intervals.csv): target, tier, row_id, y_true,
y_pred, lo, hi, method, alpha, plus fa_band for the Mondrian variant.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
from mapie.regression import SplitConformalRegressor

METHOD_NAME = "split_conformal"          # recorded in every output row
GUARANTEE = "1-alpha (split conformal)"  # the honest guarantee label


@dataclass
class ConformalResult:
    """Everything a caller needs from one conformalized prediction set."""
    predictions: pd.DataFrame   # row-level: y_pred, lo, hi, (+ fa_band)
    coverage: float             # empirical coverage on the evaluated set
    mean_width: float           # mean interval width (MPa)
    n: int
    method: str = METHOD_NAME
    guarantee: str = GUARANTEE


def _empirical_coverage(y_true, lo, hi):
    y_true = np.asarray(y_true)
    return float(((y_true >= lo) & (y_true <= hi)).mean())


def _conformal_quantile(residuals, alpha):
    """
    Finite-sample split-conformal quantile of absolute residuals.

    Uses the level ceil((n+1)(1-alpha)) / n rather than a plain (1-alpha)
    quantile. This is the standard finite-sample correction that guarantees
    marginal coverage >= 1-alpha for split conformal; on small calibration
    sets a plain quantile slightly under-covers. If the corrected level
    exceeds 1 (very small n), the interval is unbounded in theory -> we
    return the max residual as the tightest finite width available and the
    caller can flag it. (professor 2026-07-26)
    """
    residuals = np.asarray(residuals, dtype=float)
    n = len(residuals)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level >= 1.0:
        return float(residuals.max())
    return float(np.quantile(residuals, level, method="higher"))


def group_safe_calibration_split(X, y, groups, calib_size, seed):
    """
    Split (X, y) into proper-train and calibration GROUP-WISE.
    Returns (proper_idx, calib_idx) as positional integer arrays.
    A group appears in exactly one side -- verified before returning.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=calib_size, random_state=seed)
    proper_idx, calib_idx = next(gss.split(X, y, groups))
    g = np.asarray(groups)
    assert set(g[proper_idx]).isdisjoint(set(g[calib_idx])), \
        "calibration split leaked a group across proper-train / calibration"
    return proper_idx, calib_idx


def fit_split_conformal(estimator, X_proper, y_proper, X_calib, y_calib,
                        confidence_level):
    """
    One split-conformal fit: train the estimator on the proper-train set,
    then calibrate on the held-out calibration set. Returns a fitted
    SplitConformalRegressor. estimator is cloned so the caller's object is
    untouched.
    prefit=False lets MAPIE fit the estimator on X_proper itself, keeping
    the proper/calibration separation explicit and inside our control.
    """
    scr = SplitConformalRegressor(
        estimator=clone(estimator),
        confidence_level=confidence_level,
        conformity_score="absolute",   # |y - y_pred|; standard split-conformal score
        prefit=False,
    )
    scr.fit(X_proper, y_proper)
    scr.conformalize(X_calib, y_calib)
    return scr


def conformal_plain(estimator, X_train, y_train, groups_train,
                    X_eval, y_eval, eval_row_ids, *, target, tier,
                    alpha=0.10, calib_size=0.25, seed=42):
    """
    Plain (non-Mondrian) group-safe split conformal.

    Fit + calibrate on the training data (group-safe split), then produce
    intervals for the evaluation set (X_eval). y_eval may be provided to
    measure empirical coverage; pass None if unknown (pure prediction).
    """
    confidence_level = 1 - alpha
    proper_idx, calib_idx = group_safe_calibration_split(
        X_train, y_train, groups_train, calib_size, seed)

    scr = fit_split_conformal(
        estimator,
        X_train.iloc[proper_idx], y_train.iloc[proper_idx],
        X_train.iloc[calib_idx], y_train.iloc[calib_idx],
        confidence_level)

    point, interval = scr.predict_interval(X_eval)
    lo = interval[:, 0, 0]
    hi = interval[:, 1, 0]

    out = pd.DataFrame({
        "target": target, "tier": tier, "row_id": np.asarray(eval_row_ids),
        "y_true": (np.asarray(y_eval) if y_eval is not None else np.nan),
        "y_pred": point, "lo": lo, "hi": hi,
        "method": METHOD_NAME, "alpha": alpha,
    })
    cov = _empirical_coverage(y_eval, lo, hi) if y_eval is not None else np.nan
    width = float(np.mean(hi - lo))
    return ConformalResult(out, cov, width, len(out))


def _fa_band(fa_values, edges=(15.0, 30.0)):
    """
    Map fly-ash replacement % to a band label. Default edges split into
    low / mid / high; tweak via config as the protocol firms up. Returns a
    pandas Series of string labels aligned to the input index.
    """
    fa = pd.Series(np.asarray(fa_values, dtype=float))
    labels = pd.cut(fa, bins=[-np.inf, edges[0], edges[1], np.inf],
                    labels=["FA_low", "FA_mid", "FA_high"])
    return labels.astype(str)


def conformal_mondrian(estimator, X_train, y_train, groups_train, fa_train,
                       X_eval, y_eval, eval_row_ids, fa_eval, *, target, tier,
                       alpha=0.10, calib_size=0.25, seed=42, fa_edges=(15.0, 30.0)):
    """
    Mondrian (group-conditional) split conformal: calibrate a SEPARATE
    interval within each fly-ash band, so 90% holds across the FA range.

    Implementation: split groups once (group-safe), fit the estimator on
    proper-train, then within EACH fa band calibrate its own conformal
    quantile on that band's calibration rows and apply it to that band's
    eval rows. Bands with too few calibration rows fall back to the pooled
    calibration (flagged), so we never emit a nonsense interval.
    """
    confidence_level = 1 - alpha
    proper_idx, calib_idx = group_safe_calibration_split(
        X_train, y_train, groups_train, calib_size, seed)

    # Fit the point estimator once on proper-train.
    est = clone(estimator)
    est.fit(X_train.iloc[proper_idx], y_train.iloc[proper_idx])

    # Calibration residuals, per band.
    Xc, yc = X_train.iloc[calib_idx], y_train.iloc[calib_idx]
    fa_c = _fa_band(np.asarray(fa_train)[calib_idx], fa_edges).to_numpy()
    resid_c = np.abs(np.asarray(yc) - est.predict(Xc))

    MIN_CALIB = 20  # below this, a band's own quantile is unreliable -> pooled
    # Finite-sample split-conformal quantile (professor 2026-07-26): use the
    # ceil((n+1)(1-alpha))/n level, not a plain (1-alpha) quantile. On small
    # calibration sets a plain quantile slightly UNDER-covers; this correction
    # restores the exact 1-alpha guarantee. Guard the level at <=1.0.
    pooled_q = _conformal_quantile(resid_c, alpha)

    band_q = {}
    band_is_pooled = {}
    for band in np.unique(fa_c):
        r = resid_c[fa_c == band]
        if len(r) >= MIN_CALIB:
            band_q[band] = _conformal_quantile(r, alpha)
            band_is_pooled[band] = False
        else:
            band_q[band] = pooled_q
            band_is_pooled[band] = True

    # Apply per-band widths to the eval rows.
    point = est.predict(X_eval)
    fa_e = _fa_band(fa_eval, fa_edges).to_numpy()
    widths = np.array([band_q.get(b, pooled_q) for b in fa_e])
    pooled_flag = np.array([band_is_pooled.get(b, True) for b in fa_e])
    lo, hi = point - widths, point + widths

    out = pd.DataFrame({
        "target": target, "tier": tier, "row_id": np.asarray(eval_row_ids),
        "y_true": (np.asarray(y_eval) if y_eval is not None else np.nan),
        "y_pred": point, "lo": lo, "hi": hi,
        "fa_band": fa_e, "band_used_pooled_quantile": pooled_flag,
        "method": f"{METHOD_NAME}_mondrian", "alpha": alpha,
    })
    cov = _empirical_coverage(y_eval, lo, hi) if y_eval is not None else np.nan
    width = float(np.mean(hi - lo))
    return ConformalResult(out, cov, width, len(out))


def conformal_cv_tier(prebuilt_pipeline, X, y, groups, fa, row_ids, *, target,
                      n_splits=5, alpha=0.10, seed=42, fa_edges=(15.0, 30.0)):
    """
    CV-tier conformal: the IN-DOMAIN coverage baseline (professor 2026-07-29).

    Splits the training data into GroupKFold outer folds. For each fold, the
    other folds form the train+calibration pool (group-safe split within
    them, handled by conformal_mondrian), and the held-out fold receives
    Mondrian split-conformal intervals. Concatenated across folds, this
    gives one out-of-fold interval per training row -- the honest in-domain
    coverage that Tier C should corroborate and Tier B should degrade from.

    prebuilt_pipeline: an UNFITTED pipeline already matched to X's columns
    (conformal_mondrian clones it per fold, so one instance is safe to pass).
    Returns a tidy DataFrame with tier="CV_indomain".
    """
    from sklearn.model_selection import GroupKFold
    groups = np.asarray(groups)
    gkf = GroupKFold(n_splits=n_splits)
    frames = []
    for fold, (fit_idx, held_idx) in enumerate(gkf.split(X, y, groups)):
        res = conformal_mondrian(
            prebuilt_pipeline,
            X.iloc[fit_idx], y.iloc[fit_idx], groups[fit_idx], np.asarray(fa)[fit_idx],
            X.iloc[held_idx], y.iloc[held_idx], np.asarray(row_ids)[held_idx],
            np.asarray(fa)[held_idx],
            target=target, tier="CV_indomain", alpha=alpha,
            calib_size=0.25, seed=seed, fa_edges=fa_edges)
        r = res.predictions
        r["outer_fold"] = fold
        frames.append(r)
    return pd.concat(frames, ignore_index=True)
