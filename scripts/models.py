"""
models.py  (10-algorithm version)
---------------------------------
The benchmark set from manuscript section 3.3: Ridge, Elastic Net, SVR,
RandomForest, Extra Trees, MLP (scikit-learn), XGBoost, LightGBM,
CatBoost, and a Stacking ensemble (XGB+LGBM+CatBoost+RF bases under an
elastic-net meta-learner fitted on out-of-fold predictions only).

Each entry = (pipeline, search_space).
- pipeline: ColumnTransformer preprocessing + estimator. Preprocessing
  (scaling, one-hot encoding) lives INSIDE the pipeline so that when
  nested CV fits it, every statistic is computed on training folds only
  (manuscript section 3.3 requirement).
- search_space: modest, defensible hyperparameter ranges for the inner
  GroupKFold tuning loop. You (Dhruv) own the justification of these
  ranges (professor's assignment); each dict below has a one-line
  rationale comment you can expand into prose.

Boosting libraries are imported lazily so the module still loads where
they're absent (algorithms silently skipped with a printed notice).
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              StackingRegressor)
from sklearn.neural_network import MLPRegressor

RANDOM_STATE = 42

# R2 protocol (b): XGBoost with subsample < 1 grows different trees for
# different thread counts, so its threads are pinned for reproducibility.
XGB_N_JOBS = 4


def make_preprocessor(numeric_cols, categorical_cols, scale_numeric):
    """
    scale_numeric=True for scale-sensitive models (linear, SVR, MLP);
    False for tree models (splits are scale-invariant; scaling is
    harmless but pointless).
    Categorical columns (RULE_3: cement grade/type/class) are one-hot
    encoded; handle_unknown='ignore' so an unseen category in a test
    fold cannot crash a fit already made on the training fold.
    """
    num_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_step, list(numeric_cols)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical_cols)),
        ],
        remainder="drop",
    )


def _standardised_target(regressor):
    """Fit on the standardised target; predictions come back in MPa."""
    return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())


def get_algorithms(numeric_cols, categorical_cols, random_state=RANDOM_STATE, grids=None):
    """
    Returns {name: (pipeline, search_space)} for all available algorithms
    except the stacking ensemble (built separately -- see make_stacking()
    -- because its internal CV needs the fold indices of each training
    subset, which only the evaluation loop knows).
    Search-space keys are addressed as 'model__<param>' (sklearn pipeline
    convention: step name + double underscore + parameter).
    grids: optional {name: search_space} replacing the default spaces, e.g. the
    grids extended by the R2 grid-edge rule.
    """
    scaled = lambda: make_preprocessor(numeric_cols, categorical_cols, True)
    raw = lambda: make_preprocessor(numeric_cols, categorical_cols, False)

    algos = {}

    # Linear baselines -- alpha spans weak to strong regularisation (log grid)
    algos["Ridge"] = (
        Pipeline([("prep", scaled()), ("model", Ridge())]),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    )
    algos["ElasticNet"] = (
        Pipeline([("prep", scaled()), ("model", ElasticNet(max_iter=20000))]),
        {"model__alpha": [0.01, 0.1, 1.0, 10.0],
         "model__l1_ratio": [0.2, 0.5, 0.8]},  # l1_ratio spans lasso-ish to ridge-ish
    )

    # Kernel method -- C spans tolerance to fitting hard; epsilon ~ MPa noise scale
    # SVR and MLP (R2 protocol c1): the target is standardised inside the
    # pipeline, so C and epsilon act in units of the target SD.
    algos["SVR"] = (
        Pipeline([("prep", scaled()), ("model", _standardised_target(SVR(kernel="rbf")))]),
        {"model__regressor__C": [0.1, 1, 10, 100, 1000],
         "model__regressor__epsilon": [0.01, 0.05, 0.1, 0.2, 0.5],
         "model__regressor__gamma": ["scale", 0.01, 0.1]},
    )

    # Tree ensembles -- depth/leaf limits guard against memorising small data
    algos["RandomForest"] = (
        Pipeline([("prep", raw()), ("model", RandomForestRegressor(
            n_estimators=400, random_state=random_state, n_jobs=-1))]),
        {"model__max_depth": [None, 10, 20],
         "model__min_samples_leaf": [1, 2, 5]},
    )
    algos["ExtraTrees"] = (
        Pipeline([("prep", raw()), ("model", ExtraTreesRegressor(
            n_estimators=400, random_state=random_state, n_jobs=-1))]),
        {"model__max_depth": [None, 10, 20],
         "model__min_samples_leaf": [1, 2, 5]},
    )

    # Neural baseline -- small nets only; ~600 rows cannot feed a big MLP
    algos["MLP"] = (
        Pipeline([("prep", scaled()), ("model", _standardised_target(MLPRegressor(
            max_iter=4000, early_stopping=True, random_state=random_state)))]),
        {"model__regressor__hidden_layer_sizes": [(64,), (128,), (64, 64), (128, 64)],
         "model__regressor__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
         "model__regressor__learning_rate_init": [1e-3, 1e-2]},
    )

    # Gradient boosting trio -- shallow trees + low learning rate suit small
    # tabular data; n_estimators fixed, depth/lr/regularisation tuned
    try:
        from xgboost import XGBRegressor
        algos["XGBoost"] = (
            Pipeline([("prep", raw()), ("model", XGBRegressor(
                n_estimators=500, random_state=random_state, n_jobs=XGB_N_JOBS,
                verbosity=0))]),
            {"model__max_depth": [3, 5, 7],
             "model__learning_rate": [0.03, 0.1],
             "model__subsample": [0.8, 1.0],
             "model__reg_lambda": [1.0, 5.0]},
        )
    except ImportError:
        print("  [models] xgboost not installed -- skipping XGBoost")

    try:
        from lightgbm import LGBMRegressor
        algos["LightGBM"] = (
            Pipeline([("prep", raw()), ("model", LGBMRegressor(
                n_estimators=500, random_state=random_state, n_jobs=-1,
                verbosity=-1))]),
            {"model__max_depth": [3, 5, -1],
             "model__learning_rate": [0.03, 0.1],
             "model__num_leaves": [15, 31],
             "model__reg_lambda": [0.0, 5.0]},
        )
    except ImportError:
        print("  [models] lightgbm not installed -- skipping LightGBM")

    try:
        from catboost import CatBoostRegressor
        algos["CatBoost"] = (
            Pipeline([("prep", raw()), ("model", CatBoostRegressor(
                iterations=500, random_state=random_state, verbose=False,
                allow_writing_files=False))]),
            {"model__depth": [4, 6, 8],
             "model__learning_rate": [0.03, 0.1],
             "model__l2_leaf_reg": [1, 5]},
        )
    except ImportError:
        print("  [models] catboost not installed -- skipping CatBoost")

    for name, space in (grids or {}).items():
        algos[name] = (algos[name][0], space)
    return algos


def make_stacking(numeric_cols, categorical_cols, cv_indices,
                  random_state=RANDOM_STATE):
    """
    Stacking ensemble (manuscript section 3.3):
      bases = XGBoost + LightGBM + CatBoost + RandomForest
      meta  = ElasticNet (regularised so correlated base predictions
              don't overfit the combination step)

    cv_indices: a LIST of (train_idx, test_idx) pairs computed with
    GroupKFold on the CURRENT TRAINING SUBSET. StackingRegressor accepts
    an explicit iterable of splits as its cv argument -- this is how the
    "meta-learner sees only out-of-fold base predictions, grouped
    correctly" guarantee is enforced. The evaluation loop must rebuild
    this per outer fold (groups differ per subset), which is why stacking
    is constructed there rather than in get_algorithms().

    Returns (pipeline, search_space) or None if any base library is missing.
    """
    try:
        from xgboost import XGBRegressor
        from lightgbm import LGBMRegressor
        from catboost import CatBoostRegressor
    except ImportError as e:
        print(f"  [models] stacking unavailable ({e.name} missing) -- skipping Stack")
        return None

    bases = [
        ("xgb", XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                             random_state=random_state, n_jobs=XGB_N_JOBS, verbosity=0)),
        ("lgbm", LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                               random_state=random_state, n_jobs=-1, verbosity=-1)),
        ("cat", CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05,
                                  random_state=random_state, verbose=False,
                                  allow_writing_files=False)),
        ("rf", RandomForestRegressor(n_estimators=300, random_state=random_state,
                                     n_jobs=-1)),
    ]
    stack = StackingRegressor(
        estimators=bases,
        final_estimator=ElasticNet(max_iter=20000),
        cv=list(cv_indices),   # explicit group-aware splits -- the OOF guarantee
        n_jobs=-1,
    )
    pipeline = Pipeline([
        ("prep", make_preprocessor(numeric_cols, categorical_cols, False)),
        ("model", stack),
    ])
    search_space = {
        "model__final_estimator__alpha": [0.01, 0.1, 1.0],
        "model__final_estimator__l1_ratio": [0.2, 0.5, 0.8],
    }
    return pipeline, search_space


def make_model_factory(algo_name, random_state=RANDOM_STATE):
    """
    Return a factory f(numeric_cols, categorical_cols) -> unfitted pipeline
    for ONE named algorithm. Used by the conformal tier-prediction step,
    which must rebuild the chosen best model with preprocessing matched to
    each tier's feature configuration (COMMON12 vs FULL). Stacking is not
    offered here (its per-fold CV construction is handled in evaluate.py);
    if the best model is 'Stack', the caller falls back to the top
    non-stacking algorithm for the conformal export and records that choice.
    """
    def factory(numeric_cols, categorical_cols):
        algos = get_algorithms(numeric_cols, categorical_cols, random_state)
        if algo_name not in algos:
            raise KeyError(f"{algo_name} not available as a single-model factory "
                           f"(have: {list(algos)})")
        pipeline, _search_space = algos[algo_name]
        return pipeline
    return factory
