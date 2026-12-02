"""FA/cm band helpers and best-model selection shared by the ML04 predict steps."""

import warnings

import numpy as np
import pandas as pd

try:
    from scripts import data_prep as dp, models as M, conformal as C
    from scripts import ml04_features as feat
    from scripts.ml04_ratios import v1_to_ratio16, compute_binder, RATIO16
except ImportError:
    import data_prep as dp, models as M, conformal as C, ml04_features as feat
    from ml04_ratios import v1_to_ratio16, compute_binder, RATIO16

SEED = 42


def fa_cm_band(fa_over_cm):
    """The band rule of the conformal step (ml04_features.fa_cm_band: FA/cm
    rounded to 3 decimals first); no second rule is kept here."""
    return feat.fa_cm_band(fa_over_cm)


def fa_over_cm(df):
    return feat.fa_over_cm(df)


def best_nonstack_model(summary_arm):
    """Best single model (excluding the stack) by honest-arm RMSE."""
    s = summary_arm[(summary_arm.split_mode == "group")
                    & (summary_arm.size_config == "full")
                    & (summary_arm.algorithm != "Stack")]
    return s.sort_values("RMSE_mean").iloc[0]["algorithm"]


def band_census(target):
    """Training rows per FA/cm band, by the bands ml04_finalize assigns."""
    df = dp.load_training(target, verify=False)
    return fa_cm_band(fa_over_cm(df)).value_counts().to_dict()


def load_msu(target):
    msu = feat.load_msu(target)   # through data_prep (C6 targets); row_id holds the mix_id
    flag = msu["data_flag"].astype(str)
    return msu[flag.str.startswith("ok") | flag.str.contains("rpc_ca")].copy()


def predict_msu_both_arms(target, factories):
    """Point predictions for the 11 MSU mixes from each arm's frozen model."""
    msu = load_msu(target)
    target_col = dp.TARGETS[target]["target_col"]
    y_true = msu[target_col].to_numpy() if target_col in msu.columns else None

    XA = msu[[c for c in feat.dp.FEATURE_CONFIGS["FULL"]]].copy()
    ratio_df, _ = v1_to_ratio16(msu)
    ratio_df["curing_days"] = msu["curing_days"].values
    XB = ratio_df[feat.ARM_B_FEATURES].copy()

    rows = []
    for arm, X in (("A_mass", XA), ("B_ratio", XB)):
        yhat = factories[arm].predict(X)
        for i in range(len(msu)):
            rows.append(dict(arm=arm, target=target, row_id=msu.iloc[i]["row_id"],
                             y_pred=float(yhat[i]),
                             y_true=float(y_true[i]) if y_true is not None else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    for t in ("fc", "ff"):
        print(f"{t} FA/cm band census:", band_census(t))
