"""Pooled split conformal with a nested-tuned base model.

No Mondrian partition: one quantile of the absolute calibration residuals,
interval y_pred +/- q. The calibration split is that of the first version (GroupShuffleSplit, 25 %,
seed 42), and the base model is tuned on the 75 % proper-training part only,
so no calibration row takes part in choosing the model.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold

from scripts.conformal import _conformal_quantile, group_safe_calibration_split

ALPHA = 0.10
CALIB_SIZE = 0.25
SEED = 42
INNER_FOLDS = 3
METHOD = "split_conformal_pooled_nested"


def tune_and_fit(pipeline, space, X, y, groups):
    """Grid search with inner GroupKFold(3), as in the benchmark; returns the refitted best model."""
    inner_cv = list(GroupKFold(n_splits=INNER_FOLDS).split(X, y, groups))
    gs = GridSearchCV(clone(pipeline), space, cv=inner_cv,
                      scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def calibrated_model(pipeline, space, X, y, groups, alpha=ALPHA, seed=SEED):
    """Split 75/25 by group, tune and fit on the 75 %, calibrate on the 25 %."""
    groups = np.asarray(groups)
    proper, calib = group_safe_calibration_split(X, y, groups, CALIB_SIZE, seed)
    model, params = tune_and_fit(pipeline, space, X.iloc[proper], y.iloc[proper], groups[proper])
    residuals = np.abs(y.iloc[calib].to_numpy(dtype=float) - model.predict(X.iloc[calib]))
    q = _conformal_quantile(residuals, alpha)
    info = {"best_params": str(params), "n_proper": len(proper), "n_calib": len(calib), "q": q}
    return model, q, info


def intervals(model, q, X, y, row_ids, *, target, tier):
    """Per-record prediction, residual and interval for one evaluation set."""
    y_pred = model.predict(X)
    y_true = np.asarray(y, dtype=float)
    return pd.DataFrame({
        "target": target, "tier": tier, "row_id": np.asarray(row_ids),
        "y_true": y_true, "y_pred": y_pred, "residual": y_true - y_pred,
        "lo": y_pred - q, "hi": y_pred + q, "method": METHOD, "alpha": ALPHA,
    })


def cv_tier(pipeline, space, X, y, groups, row_ids, *, target, n_splits=5, seed=SEED):
    """In-domain tier: in each outer GroupKFold fold, calibrate on the fold's
    training rows and predict the held-out fold (one interval per row).
    seed sets only the 75/25 calibration split; the outer folds have no seed."""
    groups, row_ids = np.asarray(groups), np.asarray(row_ids)
    frames, fits = [], []
    for fold, (fit_idx, held_idx) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        model, q, info = calibrated_model(pipeline, space, X.iloc[fit_idx], y.iloc[fit_idx],
                                          groups[fit_idx], seed=seed)
        part = intervals(model, q, X.iloc[held_idx], y.iloc[held_idx], row_ids[held_idx],
                         target=target, tier="CV_indomain")
        part["outer_fold"] = fold
        frames.append(part)
        fits.append({"outer_fold": fold, **info})
    return pd.concat(frames, ignore_index=True), fits
