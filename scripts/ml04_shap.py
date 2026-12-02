"""SHAP feature importance for the ML04 conformal base model.

Explains, for each arm and target, the base model of the conformal step
(ml04_features.BASE_MODEL), so the attribution section can compare what the
mass and ratio representations rely on. As in ML01 R2 Part 4
(run_r2_part4.shap_tuned) the base is tuned on the full training set:
r2_conformal.tune_and_fit searches Part 4's final grid with inner
GroupKFold(3) over all training rows and refits the selected model on all
rows. Output format matches the first paper: mean |SHAP| per feature, ranked,
plus a bar and beeswarm plot per arm/target.

    python -m scripts.ml04_shap runs/<run folder> [--allow-dirty]

Before anything is loaded or written the step makes the checks ml04_finalize
makes: ml04_features.require_run_folder (the run folder lies under runs/),
require_run_ml04_record (the folder holds a run_ml04 record),
refuse_as_published and refuse_untuned (a run folder made with run_ml04
--as-published or --no-tune is refused), ml04_features.check_before_run (files
outside runs/ committed, unless --allow-dirty; data files with their
registered SHA-256) and ml04_features.final_grids (Part 4's record with its
registered SHA-256). What it runs on and how it tunes are added to the run's
run_config.json under ml04_shap before any model is fitted, the parameters
selected for each arm and target when it is done. Order of a main run:
run_ml04, ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

try:
    from scripts import data_prep as dp, r2_conformal as RC
    from scripts import ml04_features as feat
    from scripts import visualize as V
except ImportError:
    import data_prep as dp, r2_conformal as RC, ml04_features as feat, visualize as V

SEED = 42          # random_state of the base model
TREE_MODELS = {"RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"}


def _feature_names(pipeline):
    try:
        return list(pipeline.named_steps["prep"].get_feature_names_out())
    except Exception:
        return None


def run_shap_arm(run_dir, target, arm, X, y, groups, numeric_cols,
                 categorical_cols, *, max_background=200):
    """Tune the base model on all rows of the arm, refit it on all rows and
    explain it. Returns (importance table, the parameters selected)."""
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    pipe, space = feat.base_model(numeric_cols, categorical_cols, SEED)
    pipeline, best_params = RC.tune_and_fit(pipe, space, X, y, groups)
    # The name best_algo is kept so that the explanation block below is unchanged.
    best_algo = feat.BASE_MODEL

    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    Xt = prep.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = _feature_names(pipeline) or [f"f{i}" for i in range(Xt.shape[1])]

    if best_algo in TREE_MODELS:
        sv = shap.TreeExplainer(model).shap_values(Xt)
        explainer_kind = "TreeExplainer(exact)"
    else:
        bg = shap.utils.sample(Xt, min(max_background, Xt.shape[0]), random_state=SEED)
        sv = shap.KernelExplainer(model.predict, bg).shap_values(Xt, nsamples=100)
        explainer_kind = "KernelExplainer(approx)"
    sv = np.asarray(sv)

    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp["target"] = target
    imp["arm"] = arm
    imp["model"] = best_algo
    imp["explainer"] = explainer_kind
    imp.to_csv(run_dir / f"feature_importance_{target}_{arm}.csv", index=False)

    top = imp.head(15).iloc[::-1]
    colour = V.OKABE_ITO["blue"] if arm == "A_mass" else V.OKABE_ITO["vermillion"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.feature, top.mean_abs_shap, color=colour, alpha=0.85)
    ax.set_xlabel("mean |SHAP value|  (impact on predicted strength)")
    ax.set_title(f"{target} / {arm} — feature importance ({best_algo})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    fig.savefig(fig_dir / f"shap_bar_{target}_{arm}.pdf", bbox_inches="tight")
    plt.close(fig)

    try:
        plt.figure()
        shap.summary_plot(sv, features=Xt, feature_names=names, show=False,
                          max_display=15, plot_size=(7, 5))
        plt.title(f"{target} / {arm} — SHAP summary ({best_algo})", fontsize=10)
        plt.tight_layout()
        plt.savefig(fig_dir / f"shap_beeswarm_{target}_{arm}.pdf", bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[shap] beeswarm skipped for {target}/{arm}: {e}")

    return imp, best_params


def run_all(run_dir):
    """SHAP for both arms and both targets.

    Returns (all importance tables, {target: {arm: the parameters selected}}).
    """
    run_dir = Path(run_dir)
    results, params = [], {}
    for target in ("fc", "ff"):
        df, XA, yA, numA, catA = feat.build_arm_A(target)
        _, XB, yB, numB, catB, _ = feat.build_arm_B(target)
        groups = dp.get_groups(df, target).to_numpy()   # the same rows in both arms
        arms = {
            "A_mass": (XA, yA, numA, catA),
            "B_ratio": (XB, yB, numB, catB),
        }
        params[target] = {}
        for arm, (X, y, num, cat) in arms.items():
            print(f"[shap] {target} / {arm}: explaining {feat.BASE_MODEL} tuned on all rows")
            imp, best_params = run_shap_arm(run_dir, target, arm, X, y, groups, num, cat)
            params[target][arm] = str(best_params)
            print(imp.head(5)[["feature", "mean_abs_shap"]].to_string(index=False))
            print()
            results.append(imp)
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(run_dir / "feature_importance_all.csv", index=False)
    return combined, params


def step_record(checks, grids, grids_source):
    """What this step runs on and how it tunes, for run_config.json.

    checks is the result of ml04_features.check_before_run (input_sha256,
    allow_dirty, git); grids and grids_source are the two values of
    ml04_features.final_grids. The parameters selected for each arm and target
    are added under best_params when they exist.
    """
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": "python -m scripts.ml04_shap " + " ".join(sys.argv[1:]),
        # where the grid was read from: file, its SHA-256 and form, Part 4's commit
        "grids_source": grids_source,
        "shap": {
            "base": feat.BASE_MODEL, "random_state": SEED,
            "tuned_on": "full training set",
            "inner_folds": RC.INNER_FOLDS,
            "tuning": f"inner GroupKFold({RC.INNER_FOLDS}) over all training rows, "
                      "refitted on all training rows",
            # the grid searched for every model of this step
            "grid": {param: list(values) for param, values in grids[feat.BASE_MODEL].items()},
        },
        **checks,
    }


if __name__ == "__main__":
    import argparse
    import warnings

    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default=feat.DEFAULT_RUN_DIR,
                        help="the folder run_ml04 wrote, under runs/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although files outside runs/ are uncommitted "
                             "(recorded in run_config.json)")
    args = parser.parse_args()
    run = Path(args.run_dir)
    # The run folder lies under runs/ and holds a run_ml04 record. A folder of
    # run_ml04 --as-published or --no-tune is refused. Then the checks of
    # run_ml04 and ml04_finalize, before anything is loaded or written; then
    # Part 4's final grids (stops if Part 4's record is missing, does not have
    # its registered SHA-256, or is from a mock run or a dirty tree).
    feat.require_run_folder(run)
    feat.require_run_ml04_record(run, "ml04_shap")
    feat.refuse_as_published(run, "ml04_shap")
    feat.refuse_untuned(run, "ml04_shap")
    checks = feat.check_before_run(args.allow_dirty)
    grids, grids_source = feat.final_grids()
    feat.record_step(run, "ml04_shap", step_record(checks, grids, grids_source))
    _, params = run_all(run)
    feat.record_step(run, "ml04_shap", {"best_params": params}, add=True)
    print(f"Wrote SHAP importance CSVs + plots to {run}/")
