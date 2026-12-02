"""
evaluate.py  (M1+ version)
--------------------------
Benchmark engine implementing the ratified protocol:

- GroupKFold outer loop (5 folds, config.yaml) with the constructed
  group_id; optional parallel 'random' arm (plain KFold) for the
  optimism gap (M2).
- Optional nested tuning (inner GroupKFold, 3 folds) -- OFF for M1
  ("existing baseline"), ON for M2.
- Metrics per ADDENDUM item 3 (canonical): R2/RMSE/MAE computed PER
  OUTER FOLD on that fold's test set; summaries report mean +/- SAMPLE
  standard deviation (ddof=1). Predictions are never pooled across
  folds before computing a metric.
- Failures are LOUD (ADDENDUM item 2): if an algorithm fails on a fold,
  an explicit FAILED row (status + error message) is written into the
  results -- never a silent hole.

Outputs are shaped for the M4 contract:
  per-fold rows -> results/cv_metrics.csv
  row-level fold membership -> results/fold_assignments.csv
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _outer_splitter(split_mode: str, n_splits: int, seed: int, group_shuffle: bool = False):
    if split_mode == "group":
        if group_shuffle:   # R2 5.4: repeated grouped CV, one shuffle per seed
            return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return GroupKFold(n_splits=n_splits)
    if split_mode == "random":
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raise ValueError(f"split_mode must be 'group' or 'random', got {split_mode!r}")


def _collect_predictions(out, X, y_te, pred, test_idx, target, split_mode,
                         size_config, algorithm, fold):
    """Append per-row out-of-fold predictions so results trace back to rows."""
    y_true = np.asarray(y_te)
    pred = np.asarray(pred)
    for j, idx in enumerate(test_idx):
        out.append({
            "target": target, "split_mode": split_mode,
            "size_config": size_config, "algorithm": algorithm,
            "outer_fold": fold, "row_id": X.index[idx],
            "y_true": float(y_true[j]), "y_pred": float(pred[j]),
        })


def run_benchmark(X, y, groups, algorithms, *, target, split_mode="group",
                  size_config="FULL", n_splits=5, tune=False, inner_splits=3,
                  seed=42, numeric_cols=None, categorical_cols=None,
                  include_stacking=False, predictions_out=None, group_shuffle=False):
    """
    Run every algorithm through the outer CV under one split mode.

    If include_stacking=True (and numeric_cols/categorical_cols are given),
    the Stacking ensemble is built PER OUTER FOLD so its meta-learner sees
    only out-of-fold base predictions computed with that fold's group-aware
    inner CV -- the anti-leakage rule (decision 23). numeric_cols /
    categorical_cols are needed because the stack's preprocessing must match
    the current size_config.

    algorithms: {name: (pipeline, search_space)} from models.get_algorithms.
    Returns (per_fold_df, fold_assignments_df).

    predictions_out: optional list. If given, per-row out-of-fold predictions
    are appended to it as dicts (row_id, outer_fold, algorithm, split_mode,
    y_true, y_pred) so a leaderboard cell can be traced back to the rows that
    produced it. Left as None the function behaves exactly as before.

    group_shuffle: if True, the group arm shuffles groups with `seed`
    (GroupKFold(shuffle=True), R2 5.4). False, the default, keeps the fixed folds.

    per_fold_df columns: target, algorithm, split_mode, size_config,
      outer_fold, status, n_test, R2, RMSE, MAE, best_params, error
    """
    groups = np.asarray(groups)
    # M4 output contract (fix c9): size_config values are the lowercase
    # strings "full"/"nosize", not the internal config keys FULL/NO_SIZE.
    contract_size = {"FULL": "full", "NO_SIZE": "nosize"}.get(size_config, size_config.lower())
    size_config = contract_size
    splitter = _outer_splitter(split_mode, n_splits, seed, group_shuffle)
    split_args = (X, y, groups) if split_mode == "group" else (X, y)
    folds = list(splitter.split(*split_args))

    # fold_assignments: which outer fold each row is TESTED in. X.index must
    # carry the dataset's row_id (run.py sets this) so the audit tool can
    # merge assignments back against the source file.
    assign_rows = []
    for k, (_, te) in enumerate(folds):
        for idx in te:
            assign_rows.append({
                "target": target, "split_mode": split_mode,
                "row_id": X.index[idx], "group_id": int(groups[idx]),
                "outer_fold": k,
            })
    fold_assignments = pd.DataFrame(assign_rows)

    records = []
    for name, (pipeline, space) in algorithms.items():
        print(f"[evaluate] {target} | {split_mode} | {size_config} | {name} ...",
              flush=True)
        for k, (tr, te) in enumerate(folds):
            X_tr, X_te = X.iloc[tr], X.iloc[te]
            y_tr, y_te = y.iloc[tr], y.iloc[te]
            row = {"target": target, "algorithm": name, "split_mode": split_mode,
                   "size_config": size_config, "outer_fold": k,
                   "n_test": len(te), "best_params": "", "error": ""}
            try:
                est = clone(pipeline)
                if tune and space:
                    if split_mode == "group":
                        inner = GroupKFold(n_splits=inner_splits)
                        inner_cv = list(inner.split(X_tr, y_tr, groups[tr]))
                    else:
                        inner_cv = KFold(n_splits=inner_splits, shuffle=True,
                                         random_state=seed)
                    gs = GridSearchCV(est, space, cv=inner_cv,
                                      scoring="neg_root_mean_squared_error",
                                      n_jobs=-1, refit=True)
                    gs.fit(X_tr, y_tr)
                    est = gs.best_estimator_
                    row["best_params"] = str(gs.best_params_)
                else:
                    est.fit(X_tr, y_tr)

                pred = est.predict(X_te)
                row.update({
                    "status": "OK",
                    "R2": r2_score(y_te, pred),
                    "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
                    "MAE": mean_absolute_error(y_te, pred),
                })
                if predictions_out is not None:
                    _collect_predictions(predictions_out, X, y_te, pred, te,
                                         target, split_mode, size_config, name, k)
            except Exception as e:  # LOUD failure -- explicit row, big banner
                msg = f"{type(e).__name__}: {e}"
                print("!" * 70)
                print(f"[evaluate] FAILED: {name} fold {k} ({target}/{split_mode})")
                print(f"[evaluate]   {msg}")
                print("!" * 70, flush=True)
                row.update({"status": "FAILED", "R2": np.nan, "RMSE": np.nan,
                            "MAE": np.nan, "error": msg})
            records.append(row)

    # ---- Stacking ensemble (built per outer fold) --------------------------
    if include_stacking and numeric_cols is not None and categorical_cols is not None:
        from scripts.models import make_stacking
        print(f"[evaluate] {target} | {split_mode} | {size_config} | Stack ...",
              flush=True)
        for k, (tr, te) in enumerate(folds):
            X_tr, X_te = X.iloc[tr], X.iloc[te]
            y_tr, y_te = y.iloc[tr], y.iloc[te]
            row = {"target": target, "algorithm": "Stack", "split_mode": split_mode,
                   "size_config": size_config, "outer_fold": k,
                   "n_test": len(te), "best_params": "", "error": ""}
            try:
                # inner CV indices for THIS training fold -> the out-of-fold
                # base predictions the meta-learner is allowed to see.
                if split_mode == "group":
                    inner = GroupKFold(n_splits=inner_splits)
                    inner_cv = list(inner.split(X_tr, y_tr, groups[tr]))
                else:
                    inner_cv = list(KFold(n_splits=inner_splits, shuffle=True,
                                          random_state=seed).split(X_tr, y_tr))
                built = make_stacking(numeric_cols, categorical_cols, inner_cv,
                                      random_state=seed)
                if built is None:  # a base library missing -> honest DNF
                    row.update({"status": "DNF", "R2": np.nan, "RMSE": np.nan,
                                "MAE": np.nan,
                                "error": "DNF: a stacking base library is not installed"})
                    records.append(row)
                    continue
                stack_pipe, stack_space = built
                est = clone(stack_pipe)
                # NOTE: Stack is never wrapped in GridSearchCV. Doing so nests
                # the grouped inner CV twice (GridSearchCV outside +
                # StackingRegressor's own cross_val_predict inside), and the
                # doubly-nested grouped split is not guaranteed to be a clean
                # partition -> "cross_val_predict only works for partitions".
                # The base models are tuned individually elsewhere; the
                # elastic-net meta-learner uses fixed, regularised defaults,
                # which is standard practice for a stacking combiner.
                est.fit(X_tr, y_tr)
                row["best_params"] = "meta=ElasticNet(default); bases fixed"
                pred = est.predict(X_te)
                row.update({"status": "OK",
                            "R2": r2_score(y_te, pred),
                            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
                            "MAE": mean_absolute_error(y_te, pred)})
                if predictions_out is not None:
                    _collect_predictions(predictions_out, X, y_te, pred, te,
                                         target, split_mode, size_config, "Stack", k)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                print("!" * 70)
                print(f"[evaluate] FAILED: Stack fold {k} ({target}/{split_mode})")
                print(f"[evaluate]   {msg}")
                print("!" * 70, flush=True)
                row.update({"status": "FAILED", "R2": np.nan, "RMSE": np.nan,
                            "MAE": np.nan, "error": msg})
            records.append(row)

    per_fold = pd.DataFrame(records)
    return per_fold, fold_assignments


def stacking_dnf_rows(target, split_mode, size_config, n_splits):
    """
    Until the stacking ensemble is wired into the evaluation loop (M2), it is
    recorded as an explicit DNF row per fold -- never silently omitted.
    The status column exists exactly for this (ADDENDUM item 2 / review
    2026-07-21). One row per outer fold, mirroring the OK/FAILED schema.
    """
    return [{
        "target": target, "algorithm": "Stack", "split_mode": split_mode,
        "size_config": size_config, "outer_fold": k, "n_test": -1,
        "best_params": "", "status": "DNF",
        "error": "DNF: stacking ensemble scheduled for M2 (nested tuning chain)",
        "R2": np.nan, "RMSE": np.nan, "MAE": np.nan,
    } for k in range(n_splits)]


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """
    Mean +/- sample SD (ddof=1) across outer folds, per
    (target, algorithm, split_mode, size_config). FAILED folds are
    excluded from the statistics but surfaced via n_failed so no failure
    is ever invisible in the summary.
    """
    def agg(g):
        ok = g[g["status"] == "OK"]
        out = {"n_folds": len(g),
               "n_failed": int((g["status"] == "FAILED").sum()),
               "n_dnf": int((g["status"] == "DNF").sum())}
        for m in ("R2", "RMSE", "MAE"):
            out[f"{m}_mean"] = ok[m].mean() if len(ok) else np.nan
            out[f"{m}_sd"] = ok[m].std(ddof=1) if len(ok) > 1 else np.nan
        return pd.Series(out)

    keys = ["target", "algorithm", "split_mode", "size_config"]
    summary = (per_fold.groupby(keys, sort=False).apply(agg, include_groups=False)
               .reset_index().sort_values(["target", "split_mode", "RMSE_mean"]))
    # Fix c10: counts are integers, not floats (strict equality in the audit).
    for col in ("n_folds", "n_failed", "n_dnf"):
        summary[col] = summary[col].astype(int)
    return summary
