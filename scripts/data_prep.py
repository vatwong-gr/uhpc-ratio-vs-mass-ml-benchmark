"""
data_prep.py  (real-data version, dual-target)
----------------------------------------------
Loads and prepares the three verified data files per the manuscript
(Main.pdf) and the Master Parameter Set.

Targets:  fc (Compressive strength sheet)  |  ff (Flexural strength sheet)
Rules implemented here:
  - data_flag exclusions: only rows with data_flag == "ok" are used
    (8 flagged rows in fc, 1 in ff -- manuscript section 2.2 / 2.5)
  - RULE_3 (V1 _provenance): cement_strength_mpa, cement_type_code,
    cement_class_code are CATEGORICAL, never continuous
  - Feature configurations (Master Parameter Set):
      FULL        = all 24 inputs           -> Tier A + Tier C
      COMMON12    = 12 shared with Marani   -> Tier B (fc only)
      NO_SIZE     = FULL minus specimen dims -> size-ablation check
  - COMMON12 harmonisation: V1's sand + coarse are summed AT RUNTIME to
    match Marani's merged-aggregate definition (manuscript section 3.6).
    The data files are never modified.
  - GROUPS: group = SOURCE STUDY (professor's directive). The V1 file has
    no per-row source column, so groups come from an external lookup file
    the team will provide -- see get_groups() below. NO similarity-based
    or AI-computed grouping is permitted.
"""

import hashlib
from pathlib import Path
import pandas as pd

from scripts.verify_data import verify_required

DATA_DIR = Path("data/raw")
V1_FILE = "Mahjoubi2021_V1_labeled.xlsx"
MARANI_FILE = "Marani810_testready_v1schema.xlsx"
MSU_FILE = "MSU_RPC_2026_v1schema.xlsx"
TIERBFS_FILE = "TierBFS_external_test_cmd60.xlsx"

# ---- R2 data corrections (KUCSC pre-run, CMD-300) ---------------------------
# Register: 06_Collaboration/DATA_CORRECTIONS_R2.md (KUCSC repo). Applied at load
# time only; the data files are never modified. R2_CORRECTIONS = False gives the
# data as published (R1 behaviour) for the sensitivity runs.
R2_CORRECTIONS = True
# 5.5 (answer of 20 Oct): V1 as published, i.e. C1 and C5 off for the training
# data only. Set by the 5.5 runner's --as-published option; off by default.
V1_AS_PUBLISHED = False
STEEL_KG_PER_VOLPCT = 78.5                 # C0: 7850 kg/m3 / 100 -> kg/m3 per 1 vol% steel
C1_FROM, C1_TO = 8.0, 8 * 2400 / 7800      # C1: mass % of concrete (2400) -> vol % of steel (7800)
C1_EXPECTED = {"fc": 41, "ff": 29}         # C1: rows with steel_fiber_pct == 8.0 (data_flag ok)
C2_ROWS = ["V1_CS_0173", "V1_CS_0174", "V1_CS_0175", "V1_CS_0176", "V1_CS_0177"]  # C2 = C5 cut of V1 fc
C4_PAPER, C4_EXPECTED = "Ref-98", 8        # C4 (CMD-298): every Ref-98 row of Tier B-FS
C5_THRESHOLD = 3000.0                      # C5 (CMD-298): mass without fibre > 3000 kg/m3 -> excluded
C5_EXPECTED = {"V1_fc": 5, "V1_ff": 0, "TierB_Marani": 0, "TierBFS_Malik": 3,
               "TierC_MSU_fc": 0, "TierC_MSU_ff": 0}
# C5 mass columns: every kg/m3 input of the file, fibre excluded (V1/Marani/MSU
# sand + coarse; Malik 'sand' is already the merged aggregate).
C5_MASS_COLS = ["cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3",
                "nano_silica_kg_m3", "limestone_kg_m3", "sand_kg_m3", "coarse_agg_kg_m3",
                "quartz_powder_kg_m3", "water_kg_m3", "superplasticizer_kg_m3"]
R2_DROPPED = {}                            # row_ids removed by C4 / C5 in the last load, per set
# C6 (Tier C targets only): mean of all specimens tested at 28 days, half-up to
# 2 decimals, no specimen excluded (KUCSC, from Dr Krit's specimen-level data).
C6_FILE = "tierC_targets_C6.csv"
C6_SHA256 = "1febce3b6fdc32d80d32bbc1dcc4545a40550c2b45aadc5b0d9e31e9f8228b9f"
C6_RULE = ("Tier C target = mean of all specimens tested at 28 days, rounded half-up "
           "to 2 decimals, no specimen excluded (column mean_mpa_C6)")


def _c5_mass_rule(df, name):
    """C5 (DATA_CORRECTIONS_R2, [PI-NUMBER-CMD298-4]): drop rows whose mass
    without fibre exceeds C5_THRESHOLD kg/m3. C2 is one case of this rule."""
    cols = [c for c in C5_MASS_COLS if c in df.columns]
    mass = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    keep = mass <= C5_THRESHOLD
    R2_DROPPED[name] = df.loc[~keep, "row_id"].astype(str).tolist()
    if C5_THRESHOLD == 3000.0:
        assert len(R2_DROPPED[name]) == C5_EXPECTED[name], (name, R2_DROPPED[name])
    print(f"[data_prep] R2 C5 {name}: {int((~keep).sum())} row(s) with mass w/o fibre "
          f"> {C5_THRESHOLD:g} kg/m3 excluded")
    return df[keep].copy()

# Malik (Tier B-FS) column name -> V1 schema name. Malik is a reduced-schema
# external ff test (same COMMON12-style mix vars as Marani).
MALIK_TO_V1 = {
    "cement": "cement_kg_m3", "sf": "silica_fume_kg_m3", "fa": "fly_ash_kg_m3",
    "ggbfs": "slag_kg_m3", "qp": "quartz_powder_kg_m3", "lp": "limestone_kg_m3",
    "nsi": "nano_silica_kg_m3", "sand": "sand_kg_m3", "water": "water_kg_m3",
    "sp": "superplasticizer_kg_m3", "fiber_kg": "steel_fiber_pct",
}

# Path where the professor-supplied row_id -> source lookup will live.
# Expected format: CSV with columns  row_id,source_id  covering every V1 row.
SOURCE_MAP_PATH = Path("data/group_map/v1_source_map.csv")

TARGETS = {
    "fc": {"sheet": "Compressive strength", "target_col": "fc_mpa"},
    "ff": {"sheet": "Flexural strength", "target_col": "flexural_strength_mpa"},
}

# RULE_3 -- categorical inputs (from the V1 _provenance sheet)
CATEGORICAL_FEATURES = ["cement_strength_mpa", "cement_type_code", "cement_class_code"]

NUMERIC_FEATURES = [
    "cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3",
    "nano_silica_kg_m3", "limestone_kg_m3", "sand_kg_m3", "coarse_agg_kg_m3",
    "max_agg_size_mm", "quartz_powder_kg_m3", "water_kg_m3",
    "superplasticizer_kg_m3", "ps_fiber_pct", "ps_fiber_dia_um",
    "ps_fiber_len_mm", "steel_fiber_pct", "steel_fiber_dia_mm",
    "steel_fiber_len_mm", "curing_days", "spec_width_mm", "spec_length_mm",
]

FULL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # 21 + 3 = 24

# Manuscript section 3.6 -- the 12 descriptors genuinely present in BOTH
# V1 and Marani. sand here means the runtime-merged (sand + coarse) column.
COMMON12_FEATURES = [
    "cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3",
    "nano_silica_kg_m3", "limestone_kg_m3", "quartz_powder_kg_m3",
    "sand_merged_kg_m3",  # = sand_kg_m3 + coarse_agg_kg_m3, built at runtime
    "water_kg_m3", "superplasticizer_kg_m3", "steel_fiber_pct", "curing_days",
]

NO_SIZE_FEATURES = [c for c in FULL_FEATURES
                    if c not in ("spec_width_mm", "spec_length_mm")]  # 22

FEATURE_CONFIGS = {
    "FULL": FULL_FEATURES,
    "COMMON12": COMMON12_FEATURES,
    "NO_SIZE": NO_SIZE_FEATURES,
}


def _add_merged_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Runtime harmonisation for COMMON12 (section 3.6). Never saved to disk."""
    df = df.copy()
    df["sand_merged_kg_m3"] = df["sand_kg_m3"].fillna(0) + df["coarse_agg_kg_m3"].fillna(0)
    return df


def load_training(target: str, verify: bool = True) -> pd.DataFrame:
    """
    Load the V1 training sheet for one target and apply the flag rule.
    Returns the cleaned dataframe (still contains row_id + target column).
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, got {target!r}")
    if verify:
        verify_required([V1_FILE], data_dir=DATA_DIR)

    spec = TARGETS[target]
    df = pd.read_excel(DATA_DIR / V1_FILE, sheet_name=spec["sheet"])

    n_before = len(df)
    flags = df["data_flag"].value_counts()
    df = df[df["data_flag"] == "ok"].copy()
    n_excluded = n_before - len(df)
    print(f"[data_prep] {target}: {n_before} rows loaded, "
          f"{n_excluded} flagged row(s) excluded -> {len(df)} training rows")
    if n_excluded:
        print(f"[data_prep]   flag breakdown: "
              f"{ {k: int(v) for k, v in flags.items() if k != 'ok'} }")

    if R2_CORRECTIONS and not V1_AS_PUBLISHED:
        # C1 (DATA_CORRECTIONS_R2, [PI-NUMBER-CMD297-1]): fibre 8.0 recorded as
        # mass % of concrete -> 8 x 2400 / 7800 vol % of steel (fc 41, ff 29 rows)
        hit = df["steel_fiber_pct"] == C1_FROM
        assert int(hit.sum()) == C1_EXPECTED[target], (target, int(hit.sum()))
        df.loc[hit, "steel_fiber_pct"] = C1_TO
        print(f"[data_prep] R2 C1 {target}: {int(hit.sum())} row(s) steel_fiber_pct "
              f"{C1_FROM:g} -> {C1_TO:.6f}")
        # C5 (includes C2, [PI-NUMBER-CMD297-2] / [PI-NUMBER-CMD298-4])
        df = _c5_mass_rule(df, f"V1_{target}")
        if target == "fc" and C5_THRESHOLD == 3000.0:
            assert R2_DROPPED["V1_fc"] == C2_ROWS, R2_DROPPED["V1_fc"]

    df = _add_merged_aggregate(df)
    for col in CATEGORICAL_FEATURES:  # RULE_3
        df[col] = df[col].astype("category")
    return df


# GROUPING_SPEC_FOR_DHRUV (ratified, CMD-63): one group = one unique mixture,
# by EXACT matching on the 21 composition columns. NO curing_days, NO specimen
# dims, NO target in the key -- same mix at another age/size is the same mix.
# Deterministic exact matching on file values; never similarity, never edits
# to the V1 file (group_id lives only in the pipeline dataframe).
COMP_COLS = [
    "cement_kg_m3", "cement_strength_mpa", "cement_type_code",
    "cement_class_code", "fly_ash_kg_m3", "slag_kg_m3",
    "silica_fume_kg_m3", "nano_silica_kg_m3", "limestone_kg_m3",
    "sand_kg_m3", "coarse_agg_kg_m3", "max_agg_size_mm",
    "quartz_powder_kg_m3", "water_kg_m3", "superplasticizer_kg_m3",
    "ps_fiber_pct", "ps_fiber_dia_um", "ps_fiber_len_mm",
    "steel_fiber_pct", "steel_fiber_dia_mm", "steel_fiber_len_mm",
]

# Acceptance numbers from GROUPING_SPEC section e (post flag-drop):
# R2 (DATA_CORRECTIONS_R2): fc 199 -> 198 after C2/C5 (5 rows = 1 mixture); ff unchanged
EXPECTED_GROUPS = {"fc": 198, "ff": 137}
EXPECTED_GROUPS_PUBLISHED = {"fc": 199, "ff": 137}   # data as published (R2_CORRECTIONS = False)
EXPECTED_MAX_FAMILY = 12


def get_groups(df: pd.DataFrame, target: str) -> pd.Series:
    """
    Build group_id per the ratified GROUPING_SPEC: exact match on the 21
    composition columns, computed AFTER flag-dropping (load_training already
    drops), file never modified. Verifies the spec's acceptance counts.
    """
    nan_rows = df[df[COMP_COLS].isna().any(axis=1)]["row_id"].tolist()
    if nan_rows:
        raise ValueError(
            "NaN found in composition columns -- per GROUPING_SPEC d.2 do not "
            f"guess/impute; send this row list to the team: {nan_rows}"
        )
    group_id = df.groupby(COMP_COLS, sort=False).ngroup()

    n_groups = group_id.nunique()
    max_family = group_id.value_counts().max()
    corrected = R2_CORRECTIONS and not V1_AS_PUBLISHED
    expected = EXPECTED_GROUPS if corrected else EXPECTED_GROUPS_PUBLISHED
    if target in expected and n_groups != expected[target]:
        raise AssertionError(
            f"{target}: {n_groups} groups found, spec expects "
            f"{expected[target]} -- investigate before proceeding."
        )
    if max_family != EXPECTED_MAX_FAMILY:
        raise AssertionError(
            f"{target}: largest mixture family = {max_family}, spec expects "
            f"{EXPECTED_MAX_FAMILY} -- investigate before proceeding."
        )
    print(f"[data_prep] {target}: {n_groups} mixture groups "
          f"(max family {max_family}) -- matches GROUPING_SPEC")
    return group_id


def build_X_y(df: pd.DataFrame, target: str, config: str = "FULL"):
    """Split a loaded dataframe into features X and target y for a config."""
    features = FEATURE_CONFIGS[config]
    X = df[features].copy()
    y = df[TARGETS[target]["target_col"]].copy()
    # categorical/numeric split for this config (used by the model pipelines)
    cats = [c for c in features if c in CATEGORICAL_FEATURES]
    nums = [c for c in features if c not in CATEGORICAL_FEATURES]
    return X, y, nums, cats


def load_marani(verify: bool = True) -> pd.DataFrame:
    """Tier B external test set (fc only), 651 rows, already de-overlapped."""
    if verify:
        verify_required([MARANI_FILE], data_dir=DATA_DIR)
    df = pd.read_excel(DATA_DIR / MARANI_FILE, sheet_name="Marani651_testready")
    assert len(df) == 651, f"Expected 651 Marani rows, found {len(df)}"
    if R2_CORRECTIONS:
        df = _c5_mass_rule(df, "TierB_Marani")   # C5: 0 rows at 3000 (DATA_CORRECTIONS_R2)
    df = _add_merged_aggregate(df)
    return df


def _c6_tier_c_targets(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """C6: replace the Tier C target by the specimen mean in the C6 file."""
    path = DATA_DIR / C6_FILE
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == C6_SHA256, f"{C6_FILE}: SHA-256 {sha[:12]}... is not the registered file"
    c6 = pd.read_csv(path)
    means = c6[c6["property"] == target].set_index("row_id")["mean_mpa_C6"]
    assert set(means.index) == set(df["mix_id"]), f"{C6_FILE} does not cover the 11 MSU mixes"
    df = df.copy()
    df[TARGETS[target]["target_col"]] = df["mix_id"].map(means).astype(float)
    print(f"[data_prep] R2 C6 TierC_MSU_{target}: 11 targets set to the 28-day specimen means")
    return df


def load_msu(target: str, verify: bool = True) -> pd.DataFrame:
    """
    Tier C experimental set (11 mixes) for either target.
    Returns df including mix_id and subset_tag (in_domain / ood_ca);
    the two subsets must always be REPORTED SEPARATELY.
    NOTE: cement grade 42.5 in this file is an ASSUMED value; run.py must
    run the mandatory 42.5 vs 52.5 sensitivity pair for Tier C.
    """
    if verify:
        verify_required([MSU_FILE], data_dir=DATA_DIR)
    sheet = TARGETS[target]["sheet"]
    df = pd.read_excel(DATA_DIR / MSU_FILE, sheet_name=sheet)
    assert len(df) == 11, f"Expected 11 MSU rows, found {len(df)}"
    if R2_CORRECTIONS:
        df = df.copy()
        df["row_id"] = df["mix_id"]                  # for the C5 drop record only
        df = _c5_mass_rule(df, f"TierC_MSU_{target}")  # C5: 0 rows at 3000
        df = df.drop(columns="row_id")
        df = _c6_tier_c_targets(df, target)            # C6: targets only
    df = _add_merged_aggregate(df)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")
    return df

def load_tier_bfs(verify: bool = True) -> pd.DataFrame:
    """
    Tier B-FS external FLEXURAL test set (Malik 2025), 301 rows.
    EXTERNAL TEST ONLY -- never training (READ_ME rule).

    Reads the pre-computed governance flags verbatim (never recomputes):
      final_role: in_domain_headline (235) | OOD_diagnostic (66)
        -> OOD rows carry NO coverage guarantee and must never be pooled
           into the headline (ratified มติ 31).
    Columns are renamed to the V1 schema (MALIK_TO_V1); 'sand' is already a
    merged fine+coarse aggregate quantity (as in Marani), exposed under the
    COMMON12 merged name. ff target is exposed as 'strength'.
    """
    if verify:
        verify_required([TIERBFS_FILE], data_dir=DATA_DIR)
    df = pd.read_excel(DATA_DIR / TIERBFS_FILE, sheet_name="TierBFS_external_test")
    assert len(df) == 301, f"Expected 301 Tier B-FS rows, found {len(df)}"

    # FIX (professor 2026-07-29): drop byte-identical duplicate rows, then
    # give every row a GUARANTEED-UNIQUE row_id. Malik's 'mixid' has ~59
    # blank values and short labels reused across papers, so it is not a
    # safe unique key. We drop exact full-row duplicates first, then build
    # row_id as "<mixid-or-noid>__<sequential index>" so downstream merges
    # and the audit's row_id-uniqueness expectation always hold.
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"[data_prep] TierB-FS: dropped {n_dropped} byte-identical "
              f"duplicate row(s) -> {len(df)} rows")

    out = df.rename(columns=MALIK_TO_V1).copy()
    if R2_CORRECTIONS:
        # C0 (DATA_CORRECTIONS_R2, [PI-NUMBER-CMD296-1]): Malik fiber_kg is kg/m3,
        # not vol % -> steel_fiber_pct = fiber_kg / 78.5; blank fibre -> 0.
        # (C3, [PI-NUMBER-CMD297-4]: superplasticizer kept as in the file.)
        out["steel_fiber_pct"] = (pd.to_numeric(df["fiber_kg"], errors="coerce")
                                  .fillna(0) / STEEL_KG_PER_VOLPCT)
    out["coarse_agg_kg_m3"] = 0.0
    out["sand_merged_kg_m3"] = out["sand_kg_m3"].fillna(0)
    # DOCUMENTED ASSUMPTION (Malik READ_ME): the Malik flexural block has NO
    # age column, so ff is taken at the standard 28-day test age. This is a
    # ratified caveat, declared in the manuscript -- not a silent fill.
    out["curing_days"] = 28.0
    out["curing_age_assumed"] = True
    out["strength"] = df["ff_mpa"]
    # unique, stable row_id (mixid may be blank / non-unique)
    base = df["mixid"].fillna("noid").astype(str).str.strip().replace("", "noid")
    out["row_id"] = [f"{b}__{i:04d}" for i, b in enumerate(base)]
    out["orig_mixid"] = df["mixid"]               # keep original for traceability
    out["fa_mass"] = out["fly_ash_kg_m3"]          # for FA-band conformal
    for c in ("final_role", "in_domain_ff", "curing_flag", "ff_source"):
        out[c] = df[c]
    assert out["row_id"].is_unique, "TierB-FS row_id not unique after fix"
    if R2_CORRECTIONS:
        # C4 (CMD-298, [PI-NUMBER-CMD298-2]): exclude every Ref-98 row (8 in-domain
        # rows; their twins in the Malik original record PE fibre). row_id is
        # built BEFORE the cut so the ids stay those of the full 301-row file.
        c4 = df["paper_ffill"].astype(str).str.startswith(C4_PAPER).to_numpy()
        assert int(c4.sum()) == C4_EXPECTED, int(c4.sum())
        R2_DROPPED["TierBFS_Malik_C4"] = out.loc[c4, "row_id"].tolist()
        out = out[~c4].copy()
        print(f"[data_prep] R2 C4 TierB-FS: {int(c4.sum())} Ref-98 row(s) excluded")
        # C5 (CMD-298, [PI-NUMBER-CMD298-4]): 3 in-domain rows at 3000 kg/m3
        # (coarse_agg_kg_m3 is the 0.0 set above, so the mass = Malik's 10 kg/m3 inputs)
        out = _c5_mass_rule(out, "TierBFS_Malik").reset_index(drop=True)
    return out
