"""Provenance and self-check outputs for an ML04 run.

Three things the run specification asks for and the pipeline did not previously
write:

  run_config.json   under the key ml04_provenance, written through
                    ml04_features.record_step: every constant the run is
                    built on, the raw and encoded input widths, the SHA-256
                    of the data files, and the result of deriving the data
                    rules again (aggregate ratio, V3 screen, C6 targets,
                    as-published switch). What run_ml04 and the other steps
                    recorded is left as it is
  RECOMPUTE.md      re-derives cv_summary from cv_metrics and states whether
                    the two agree
  FOLD_INTEGRITY.md computed (not asserted) fold census for both arms

    python -m scripts.ml04_provenance runs/<run folder>

No model is fitted. The step stops on a run folder that is not under runs/,
on a folder without the run_ml04 record, if a data file the run reads does not
have its registered SHA-256 (ml04_features.verify_inputs), and if a data rule
derived again differs from what run_ml04 recorded. Order of a main run:
run_ml04, ml04_finalize, ml04_seeds, ml04_shap, ml04_ratiokey, ml04_repeats,
ml04_figures, ml04_provenance, ml04_manifest.
"""

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts import data_prep as dp, r2_conformal as RC
    from scripts import ml04_features as feat, ml04_finalize as fin
except ImportError:
    import data_prep as dp, r2_conformal as RC, ml04_features as feat, ml04_finalize as fin

SEED = 42

# Constants the run is built on. Kept here so run_config.json records the value
# actually used rather than a value re-typed from the specification.
# The conformal settings are those of the modules that make the intervals:
# alpha and the calibration share are r2_conformal's own, which ml04_finalize
# calls for the tuned model; the FA/cm band edges and the decimals FA/cm is
# rounded to are ml04_features' (the one band rule of a run); the smallest
# number of calibration rows for a band quantile and the method label are
# ml04_finalize's.
CONSTANTS = {
    "seed": SEED,
    "outer_folds": 5,
    "inner_folds": 3,
    "alpha": RC.ALPHA,
    "calibration_fraction": RC.CALIB_SIZE,
    "fa_cm_band_edges": list(feat.FA_EDGES_RATIO),
    "fa_cm_band_decimals": feat.FA_DECIMALS,
    "min_calib_per_band": fin.MIN_CALIB,
    "v3_curing_days_assumed": 28,
    "spec_size_rule": "min(spec_width_mm, spec_length_mm)",
    "fiber_aspect_ratio_rule": "len/dia when dia > 0; 0.0 when dia = len = 0 or fibre = 0",
    "binder_definition": "cement + fly_ash + slag + silica_fume + nano_silica "
                         "(metakaolin absent from V1); limestone, quartz powder "
                         "and sand are not part of the denominator",
    "arm_A_inputs_raw": 24,
    "arm_B_inputs_raw": 17,
    "conformal_method": f"{fin.METHOD}: split conformal, Mondrian on FA/cm bands (FA/cm "
                        f"rounded to {feat.FA_DECIMALS} decimals; a band with at least "
                        f"{fin.MIN_CALIB} calibration rows has its own quantile, any other "
                        "band the pooled one), base model tuned on the proper-training part "
                        "as in ML01 R2 Part 4",
    "base_model": feat.BASE_MODEL,
    "base_model_rule": "one base for both arms and both targets, in the conformal step "
                       "and in SHAP, as ML01 R2 Part 4",
}

# Files in data/raw that no ML04 command reads. Their SHA-256 is recorded apart
# from input_sha256 (the files the run reads, checked against the registered
# values) and is not checked against anything.
FILES_NOT_READ = ["MSU_RPC_2026_v3schema.xlsx"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_rules_check(recorded: dict) -> dict:
    """The data rules of the run, derived again and compared with the entries
    run_ml04 wrote at the top level of run_config.json.

    ml04_features.data_record on the data as loaded now; the V3 screen is
    built again where the run recorded one. The step stops if an entry
    differs or is missing: the record of the run is never replaced by a
    silent recomputation. Returns the result for the ml04_provenance record.
    """
    corrected = dp.R2_CORRECTIONS and not dp.V1_AS_PUBLISHED
    screened = corrected and recorded.get("v3_screen") is not None
    derived = feat.data_record(feat.build_v3_screen()[2] if screened else None)
    derived = json.loads(json.dumps(derived))   # as the entries read back from the file
    differing = {key: {"recorded": recorded.get(key, "(no entry)"), "derived": value}
                 for key, value in derived.items()
                 if key not in recorded or recorded[key] != value}
    if differing:
        raise RuntimeError("the data rules derived again differ from the record of run_ml04 "
                           f"in run_config.json: {differing}")
    return {"entries": list(derived), "v3_screen_built_again": bool(screened),
            "equal_to_the_record_of_run_ml04": True}


def input_counts() -> dict:
    """Raw and encoded input widths of both arms and targets, so the
    manuscript's counts can be checked directly. Nothing is fitted: a numeric
    column is one encoded input and a categorical column one for each value it
    holds in the training rows (models.make_preprocessor one-hot encodes the
    categorical columns and passes or scales the numeric ones)."""
    counts = {}
    for target in ("fc", "ff"):
        for arm, builder in (("A_mass", feat.build_arm_A), ("B_ratio", feat.build_arm_B)):
            built = builder(target)
            X, num, cat = built[1], built[3], built[4]
            encoded = len(num) + sum(X[col].nunique(dropna=False) for col in cat)
            counts[f"{target}_{arm}"] = {"raw": int(X.shape[1]), "encoded": int(encoded)}
    return counts


def write_run_config(run_dir: Path):
    """Add the ml04_provenance record to the run's run_config.json; every
    other entry of that file is left as it is."""
    recorded = feat.recorded_run(run_dir)
    not_read = {name: (_sha256(dp.DATA_DIR / name) if (dp.DATA_DIR / name).exists()
                       else "not present") for name in FILES_NOT_READ}
    entries = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": "python -m scripts.ml04_provenance " + " ".join(sys.argv[1:]),
        # the data files of the run, each checked against its registered SHA-256
        "input_sha256": feat.verify_inputs(),
        "files_not_read_by_the_run": {
            "note": "in data/raw but read by no ML04 command; SHA-256 as found, not checked "
                    "against a registered value",
            "sha256": not_read},
        "constants": dict(CONSTANTS),
        "data_rules": data_rules_check(recorded),
        "input_counts": input_counts(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    feat.record_step(run_dir, "ml04_provenance", entries)
    return entries


def write_recompute_check(run_dir: Path):
    """Re-derive every cv_summary cell from cv_metrics and report agreement."""
    lines = ["# Recompute check\n",
             "Each summary cell is re-derived from the per-fold rows "
             "(mean, sample SD with ddof = 1) and compared to the committed "
             "summary.\n"]
    all_match = True

    for arm in ("armA", "armB"):
        for target in ("fc", "ff"):
            m_path = run_dir / f"{arm}_cv_metrics_{target}.csv"
            s_path = run_dir / f"{arm}_cv_summary_{target}.csv"
            if not (m_path.exists() and s_path.exists()):
                continue
            metrics = pd.read_csv(m_path)
            summary = pd.read_csv(s_path)
            ok = metrics[metrics.status == "OK"]
            keys = ["algorithm", "split_mode", "size_config"]
            derived = (ok.groupby(keys)
                       .agg(R2_mean=("R2", "mean"), R2_sd=("R2", lambda s: s.std(ddof=1)),
                            RMSE_mean=("RMSE", "mean"), MAE_mean=("MAE", "mean"))
                       .reset_index())
            merged = summary.merge(derived, on=keys, suffixes=("_committed", "_derived"))
            diffs = []
            for col in ("R2_mean", "R2_sd", "RMSE_mean", "MAE_mean"):
                a = merged[f"{col}_committed"].to_numpy(float)
                b = merged[f"{col}_derived"].to_numpy(float)
                if not np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True):
                    diffs.append(col)
            status = "match" if not diffs else f"MISMATCH in {diffs}"
            all_match &= not diffs
            lines.append(f"- `{arm}` / `{target}`: {len(merged)} summary rows -- {status}")

    lines.append(f"\n**Result: {'match' if all_match else 'MISMATCH'}**\n")
    (run_dir / "RECOMPUTE.md").write_text("\n".join(lines))
    print("recompute check:", "match" if all_match else "MISMATCH")
    return all_match


def write_fold_integrity(run_dir: Path):
    """Computed fold census for both arms (the arms share one fold table)."""
    lines = ["# Fold integrity\n",
             "Counts are computed from the committed fold files, not asserted. "
             "Both arms use the same folds by design.\n"]
    for target in ("fc", "ff"):
        path = run_dir / f"fold_assignments_{target}.csv"
        if not path.exists():
            continue
        fa = pd.read_csv(path)
        lines.append(f"\n## {target}\n")
        for split in sorted(fa.split_mode.unique()):
            sub = fa[fa.split_mode == split]
            crossing = (sub.groupby("group_id")["outer_fold"].nunique() > 1).sum()
            sizes = sub["outer_fold"].value_counts().sort_index().to_dict()
            expectation = "must be 0" if split == "group" else "> 0 expected"
            lines.append(f"- **{split} arm**: {len(sub)} rows, "
                         f"{sub.group_id.nunique()} groups, fold sizes {sizes}, "
                         f"groups crossing outer folds = {int(crossing)} ({expectation})")

        # row counts of the data rules, recomputed from the source data
        df = dp.load_training(target, verify=False)
        width_ne_len = int((df["spec_width_mm"] != df["spec_length_mm"]).sum())
        fibre_zeroed = int(((df["steel_fiber_dia_mm"] == 0)
                            & (df["steel_fiber_len_mm"] == 0)
                            & (df["steel_fiber_pct"] > 0)).sum())
        coarse = int((df["coarse_agg_kg_m3"] > 0).sum())
        lines.append(f"- row counts: width != length = {width_ne_len}; "
                     f"fibre rows zeroed by the dia = len = 0 rule = {fibre_zeroed}; "
                     f"rows carrying coarse aggregate = {coarse}")

    (run_dir / "FOLD_INTEGRITY.md").write_text("\n".join(lines) + "\n")


def main(run_dir):
    run_dir = Path(run_dir)
    # Before anything is loaded: the run folder lies under runs/ and holds the
    # record of run_ml04.
    feat.require_run_folder(run_dir)
    recorded = feat.recorded_run(run_dir)
    if not isinstance(recorded.get("run_ml04"), dict):
        raise RuntimeError(f"{run_dir} holds no run_ml04 record in run_config.json; "
                           "ml04_provenance runs on a folder run_ml04 wrote")
    # Recompute on the data the run used: the as-published switch comes from the
    # run's own record.
    dp.V1_AS_PUBLISHED = bool(recorded.get("v1_as_published", False))
    write_run_config(run_dir)
    write_recompute_check(run_dir)
    write_fold_integrity(run_dir)
    print(f"Wrote the ml04_provenance record of run_config.json, RECOMPUTE.md and "
          f"FOLD_INTEGRITY.md to {run_dir}/")


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    main(sys.argv[1] if len(sys.argv) > 1 else feat.DEFAULT_RUN_DIR)
