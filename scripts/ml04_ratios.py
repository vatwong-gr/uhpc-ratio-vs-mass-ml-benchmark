"""Ratio-space feature conversion and V3 overlap screening for ML04."""

from pathlib import Path

import numpy as np
import pandas as pd

# 16 mix-design columns the overlap screen matches on (curing age excluded).
RATIO16 = [
    "cement_to_cm_ratio", "cement_strength_mpa", "fly_ash_to_cm_ratio",
    "slag_to_cm_ratio", "silica_fume_to_cm_ratio", "metakaolin_to_cm_ratio",
    "nano_silica_to_cm_ratio", "limestone_to_cm_ratio", "quartz_powder_to_cm_ratio",
    "sand_to_cm_ratio", "max_agg_size_mm", "water_to_cm_ratio",
    "superplasticizer_to_cm_ratio", "steel_fiber_vol_pct", "fiber_aspect_ratio",
    "spec_size_mm",
]
# The two fibre columns, and the 14 other columns the family rule matches on.
FIBRE_COLUMNS = ("steel_fiber_vol_pct", "fiber_aspect_ratio")
NONFIBRE14 = [c for c in RATIO16 if c not in FIBRE_COLUMNS]
assert len(NONFIBRE14) == len(RATIO16) - len(FIBRE_COLUMNS)


def compute_binder(v1: pd.DataFrame) -> pd.Series:
    """Cementitious content (cm) -- the ratio denominator. Fillers and sand excluded."""
    return (v1["cement_kg_m3"] + v1["fly_ash_kg_m3"] + v1["slag_kg_m3"]
            + v1["silica_fume_kg_m3"] + v1["nano_silica_kg_m3"])


def _aspect_ratio(row) -> float:
    dia = row["steel_fiber_dia_mm"]
    length = row["steel_fiber_len_mm"]
    if (dia == 0 and length == 0) or row["steel_fiber_pct"] == 0:
        return 0.0
    return length / dia if dia > 0 else 0.0


def v1_to_ratio16(v1: pd.DataFrame):
    """Convert absolute-mass V1 rows to the 16 ratio features.

    Returns (ratio_df, report); the report holds the edge-case counts we state
    in the run inventory. The aggregate ratio uses sand_merged_kg_m3, the
    sand + coarse column data_prep adds at load time.
    """
    v1 = v1.copy()
    cm = compute_binder(v1)

    zero_binder = (cm == 0) | cm.isna()
    excluded = v1[zero_binder]
    v1 = v1[~zero_binder].copy()
    cm = cm[~zero_binder]

    out = pd.DataFrame(index=v1.index)
    out["row_id"] = v1["row_id"].values
    out["cement_to_cm_ratio"] = v1["cement_kg_m3"] / cm
    out["cement_strength_mpa"] = v1["cement_strength_mpa"]
    out["fly_ash_to_cm_ratio"] = v1["fly_ash_kg_m3"] / cm
    out["slag_to_cm_ratio"] = v1["slag_kg_m3"] / cm
    out["silica_fume_to_cm_ratio"] = v1["silica_fume_kg_m3"] / cm
    out["metakaolin_to_cm_ratio"] = 0.0  # not present in V1
    out["nano_silica_to_cm_ratio"] = v1["nano_silica_kg_m3"] / cm
    out["limestone_to_cm_ratio"] = v1["limestone_kg_m3"] / cm
    out["quartz_powder_to_cm_ratio"] = v1["quartz_powder_kg_m3"] / cm
    out["sand_to_cm_ratio"] = v1["sand_merged_kg_m3"] / cm  # sand + coarse aggregate
    out["max_agg_size_mm"] = v1["max_agg_size_mm"]
    out["water_to_cm_ratio"] = v1["water_kg_m3"] / cm
    out["superplasticizer_to_cm_ratio"] = v1["superplasticizer_kg_m3"] / cm
    out["steel_fiber_vol_pct"] = v1["steel_fiber_pct"]
    out["fiber_aspect_ratio"] = v1.apply(_aspect_ratio, axis=1)
    out["spec_size_mm"] = v1[["spec_width_mm", "spec_length_mm"]].min(axis=1)

    report = {
        "n_input_rows": int((~zero_binder).sum()),
        "n_excluded_cm0": int(len(excluded)),
        "excluded_cm0_row_ids": list(excluded["row_id"]) if len(excluded) else [],
        "n_width_ne_length": int((v1["spec_width_mm"] != v1["spec_length_mm"]).sum()),
        "n_fiber_zeroed_by_dia_len_rule": int(
            ((v1["steel_fiber_dia_mm"] == 0) & (v1["steel_fiber_len_mm"] == 0)
             & (v1["steel_fiber_pct"] > 0)).sum()),
        "n_rows_with_coarse_agg": int((v1["coarse_agg_kg_m3"] > 0).sum()),
    }
    return out, report


# A V3 row duplicates a V1 row when none of the 16 ratio columns differs by more
# than this: largest absolute difference, on the values as they are (no rounding).
# The family rule applies the same tolerance to the 14 non-fibre columns.
SCREEN_TOLERANCE = 1e-4


def match_v1_rows(v1_ratio: pd.DataFrame, v3: pd.DataFrame, tol: float = SCREEN_TOLERANCE,
                  columns=RATIO16):
    """For each V3 row, the first V1 row (file order) within tol on the columns
    given (the 16 ratios unless said otherwise).

    Two rows match when the largest absolute difference over the columns is not
    larger than tol. Two missing values in the same column count as equal; a
    missing value against a number never matches. Only these columns are read:
    no strength value enters a match. Returns an array of V1 row_ids, "" where
    no V1 row matches.
    """
    columns = list(columns)
    if len(v1_ratio) == 0:
        return np.full(len(v3), "", dtype=object)
    a = v3[columns].astype(float).to_numpy()[:, None, :]
    b = v1_ratio[columns].astype(float).to_numpy()[None, :, :]
    diff = np.abs(a - b)
    diff[np.isnan(a) & np.isnan(b)] = 0.0
    diff[np.isnan(diff)] = np.inf
    hit = diff.max(axis=2) <= tol
    ids = v1_ratio["row_id"].to_numpy(dtype=object)
    return np.where(hit.any(axis=1), ids[hit.argmax(axis=1)], "")


# V3 screen: rule -> status, in the order the rules are applied ("" = no rule met).
V3_RULE_STATUS = {"R-dup": "removed", "R-C2twin": "excluded", "R-fibre": "excluded",
                  "R-MK": "metakaolin", "R-family": "family", "": "headline"}


def screen_v3(v1_ratio: pd.DataFrame, v1_c5_ratio: pd.DataFrame, v3: pd.DataFrame,
              tol: float = SCREEN_TOLERANCE):
    """Full V3 screen: one status per V3 row; a row takes the first rule it meets.

      R-dup     within tol of a training V1 row on the 16 ratios        -> removed
      R-C2twin  within tol of a V1 row that C5 took out of training     -> excluded
      R-fibre   0 < fibre < smallest non-zero training fibre            -> excluded
      R-MK      metakaolin > 0 (V1 has none: outside training support)  -> metakaolin
      R-family  within tol of a training V1 row on the 14 non-fibre
                ratios (a training mix with another fibre)              -> family
      none                                                              -> headline

    v1_ratio is the Arm B training frame, v1_c5_ratio the C5-removed V1 rows
    after the same conversion. matched_v1_row_id is the first matching V1 row in
    file order, for R-dup, R-C2twin and R-family. No rule reads a strength
    column. Returns (screening, smallest non-zero training fibre).
    """
    dup = match_v1_rows(v1_ratio, v3, tol)
    twin = match_v1_rows(v1_c5_ratio, v3, tol)
    family = match_v1_rows(v1_ratio, v3, tol, NONFIBRE14)

    train_fibre = v1_ratio["steel_fiber_vol_pct"]
    fibre_min = float(train_fibre[train_fibre > 0].min())
    fibre = v3["steel_fiber_vol_pct"].to_numpy()

    rule = np.select(
        [dup != "", twin != "", (fibre > 0) & (fibre < fibre_min),
         v3["metakaolin_to_cm_ratio"].to_numpy() > 0, family != ""],
        ["R-dup", "R-C2twin", "R-fibre", "R-MK", "R-family"], default="")
    match = np.select([rule == "R-dup", rule == "R-C2twin", rule == "R-family"],
                      [dup, twin, family], default="")
    screening = pd.DataFrame({
        "v3_row_id": v3["row_id"].to_numpy(),
        "status": [V3_RULE_STATUS[r] for r in rule],
        "matched_v1_row_id": match,
        "rule": rule,
    })
    return screening, fibre_min


def _load_ok_rows(path, sheet="Compressive strength"):
    df = pd.read_excel(path, sheet_name=sheet)
    if "data_flag" in df.columns:
        df = df[df["data_flag"] == "ok"].copy()
    return df


if __name__ == "__main__":
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    v1 = _load_ok_rows(sys.argv[1])
    # the merged aggregate data_prep adds at load time (sand + coarse)
    v1["sand_merged_kg_m3"] = v1["sand_kg_m3"].fillna(0) + v1["coarse_agg_kg_m3"].fillna(0)
    v3 = _load_ok_rows(sys.argv[2])

    v1_ratio, report = v1_to_ratio16(v1)
    print("V1 -> ratio conversion report")
    for key, value in report.items():
        if not key.endswith("row_ids"):
            print(f"  {key}: {value}")

    # Duplicate rule only, on the V1 sheet as it is in the file given (none of
    # data_prep's corrections). The screen of a run -- all rules, corrected V1 --
    # is built by ml04_features.build_v3_screen and written by run_ml04; this
    # check writes no file.
    print("\nV3 rows within tolerance of a V1 row (duplicate rule only, V1 as in the file)")
    for tol in (1e-5, SCREEN_TOLERANCE, 1e-3):
        n_matched = int((match_v1_rows(v1_ratio, v3, tol) != "").sum())
        marker = "  (screen tolerance)" if tol == SCREEN_TOLERANCE else ""
        print(f"  {tol:g}: matched {n_matched}, not matched {len(v3) - n_matched}{marker}")
