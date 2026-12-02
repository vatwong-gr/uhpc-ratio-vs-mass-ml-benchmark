"""
visualize.py  (M4 -- figures generated from the run output CSVs)
---------------------------------------------------------------
Every figure is generated FROM the committed output CSVs (cv_summary.csv,
predictions_intervals.csv) -- never from in-memory numbers -- so each figure
is reproducible from the run folder alone and matches the audited data
exactly (professor's rule: figures = png + the script that made them, no
screenshots).

Figures produced (per run folder, into figures/):
  1. leaderboard_<target>.png       ranked R2 with error bars (group/full)
  2. optimism_gap_<target>.png      dumbbell: group vs random R2 (FLAGSHIP)
  3. size_ablation_<target>.png     full vs nosize R2 (feature-level check)
  4. parity_<target>.png            predicted vs actual per external tier
  5. coverage_<target>.png          empirical coverage per tier vs 90% target
  6. interval_width_<target>.png    interval width distribution per tier

Design choices are deliberately plain and legible (no chartjunk): one idea
per figure, direct labels, a reference line where a target exists.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # headless: never needs a display
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

# ---------------------------------------------------------------------------
# PALETTE -- Okabe & Ito (2008) colour-blind-safe qualitative palette, the
# international de-facto standard for accessible scientific figures. Every
# colour in every figure is drawn from this single dict, so if the team later
# supplies a FIGURE_STYLE file we swap ONE block and all figures update.
# Reference: Okabe & Ito, "Color Universal Design" (2008).
# ---------------------------------------------------------------------------
OKABE_ITO = {
    "black":       "#000000",
    "orange":      "#E69F00",
    "sky_blue":    "#56B4E9",
    "bluish_green":"#009E73",
    "yellow":      "#F0E442",
    "blue":        "#0072B2",
    "vermillion":  "#D55E00",
    "reddish_purple":"#CC79A7",
    "grey":        "#999999",
}

# Semantic role -> palette colour (used consistently across all figures).
C_GROUP   = OKABE_ITO["blue"]          # honest / GroupKFold
C_RANDOM  = OKABE_ITO["vermillion"]    # leaky / random split
C_ACCENT  = OKABE_ITO["bluish_green"]  # targets / good / in-band
C_WARN    = OKABE_ITO["orange"]        # external / caution
C_OOD     = OKABE_ITO["reddish_purple"]# out-of-distribution
C_NEUTRAL = OKABE_ITO["grey"]          # references, gridlines, secondary
C_INDOMAIN = OKABE_ITO["blue"]         # in-domain markers
C_TIER = {                              # per-tier colour for multi-tier plots
    "CV_indomain":  OKABE_ITO["blue"],
    "TierB_Marani": OKABE_ITO["orange"],
    "TierBFS_Malik":OKABE_ITO["orange"],
    "TierC_MSU":    OKABE_ITO["bluish_green"],
}

TARGET_LABEL = {"fc": "Compressive strength (fc)", "ff": "Flexural strength (ff)"}
UNIT = "MPa"

# Output format(s). The journal needs VECTOR figures, so PDF is the default.
# PNG can be added for quick preview; the manuscript uses the PDF.
SAVE_FORMATS = ("pdf",)

ALGO_ORDER = ["Ridge", "ElasticNet", "SVR", "MLP", "RandomForest", "ExtraTrees",
              "XGBoost", "LightGBM", "CatBoost", "Stack"]

# Consistent, publication-friendly rcParams (vector-clean, embedded fonts).
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,      # embed TrueType (editable text in the vector PDF)
    "ps.fonttype": 42,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})

# ---------------------------------------------------------------------------
# Journal-style axis labels. Single source of truth: raw column / quantity
# name -> the label the manuscript uses. Applied via axis_label() so wording
# and maths formatting stay consistent everywhere (professor 2026-08, 2a).
# ---------------------------------------------------------------------------
LABELS = {
    "fc":            r"$f_c$ (MPa)",
    "ff":            r"$f_f$ (MPa)",
    "pred_fc":       r"Predicted $f_c$ (MPa)",
    "meas_fc":       r"Measured $f_c$ (MPa)",
    "pred_ff":       r"Predicted $f_f$ (MPa)",
    "meas_ff":       r"Measured $f_f$ (MPa)",
    "cement_kg_m3":         r"Cement (kg/m$^3$)",
    "water_kg_m3":          r"Water (kg/m$^3$)",
    "silica_fume_kg_m3":    r"Silica fume (kg/m$^3$)",
    "fly_ash_kg_m3":        r"Fly ash (kg/m$^3$)",
    "sand_kg_m3":           r"Sand (kg/m$^3$)",
    "steel_fiber_pct":      r"Steel fibre (vol%)",
    "curing_days":          r"Curing age (days)",
    "max_agg_size_mm":      r"Max aggregate size (mm)",
    "r2":            r"$R^2$",
    "rmse":          r"RMSE (MPa)",
    "mae":           r"MAE (MPa)",
    "coverage":      "Empirical coverage",
    "width":         "Interval width (MPa)",
    "shap":          "mean |SHAP| (MPa)",
}


def axis_label(key, default=None):
    """Journal-style label for a raw key, else a sensible default."""
    return LABELS.get(key, default if default is not None else key)


def panel_letter(ax, letter):
    """Bold (a)/(b)/(c) panel tag, top-left of an axis (professor 2026-08, 2b)."""
    ax.text(0.02, 0.98, f"({letter})", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", alpha=0.15, linewidth=0.6)
    ax.tick_params(labelsize=9)


def _save(fig, path):
    """
    Save a figure as VECTOR PDF (and any other format in SAVE_FORMATS).
    The caller passes a path with any extension; we write <stem>.<fmt> for
    each configured format. Returns the primary (first-format) path.
    """
    fig.tight_layout()
    path = Path(path)
    written = []
    for fmt in SAVE_FORMATS:
        p = path.with_suffix(f".{fmt}")
        fig.savefig(p, format=fmt, bbox_inches="tight")
        written.append(p)
    plt.close(fig)
    return written[0]


# ---------------------------------------------------------------- 1. leaderboard
def fig_leaderboard(summary, target, out_dir):
    d = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full") & (summary.algorithm != "Stack")].copy()
    d = pd.concat([d, summary[(summary.target == target) &
                              (summary.split_mode == "group") &
                              (summary.size_config == "full") &
                              (summary.algorithm == "Stack")]], ignore_index=True)
    d = d.sort_values("R2_mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(d))
    ax.barh(y, d.R2_mean, xerr=d.R2_sd, color=C_GROUP, alpha=0.85,
            error_kw=dict(ecolor=C_NEUTRAL, capsize=3, lw=1))
    ax.set_yticks(y); ax.set_yticklabels(d.algorithm)
    ax.set_xlabel("R²  (GroupKFold, mean ± SD across folds)")
    ax.set_title(f"{TARGET_LABEL[target]} — algorithm leaderboard (leakage-safe)")
    ax.set_xlim(min(0, d.R2_mean.min() - 0.05), 1.0)
    for yi, v in zip(y, d.R2_mean):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color="#333")
    _style(ax)
    return _save(fig, out_dir / f"leaderboard_{target}.png")


# ---------------------------------------------------------------- 2. optimism gap
def fig_optimism_gap(summary, target, out_dir):
    g = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    r = summary[(summary.target == target) & (summary.split_mode == "random") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    algos = [a for a in ALGO_ORDER if a in g.index and a in r.index and
             pd.notna(g[a]) and pd.notna(r[a])]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = np.arange(len(algos))
    for i, a in enumerate(algos):
        ax.plot([g[a], r[a]], [i, i], color=C_NEUTRAL, lw=1.4, zorder=1)
    ax.scatter([g[a] for a in algos], y, color=C_GROUP, s=55, zorder=2,
               label="GroupKFold")
    ax.scatter([r[a] for a in algos], y, color=C_RANDOM, s=55, zorder=2,
               label="Random split")
    for i, a in enumerate(algos):
        gap = r[a] - g[a]
        # sign-correct label: "+0.048" / "-0.001" (never "+-0.001")
        ax.text(max(g[a], r[a]) + 0.008, i, f"{gap:+.3f}", va="center",
                fontsize=8, color=C_RANDOM)
    ax.set_yticks(y); ax.set_yticklabels(algos)
    ax.set_xlabel("R²  (full features)")
    ax.set_title(f"{TARGET_LABEL[target]} — optimism gap: random-split minus GroupKFold R²")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    return _save(fig, out_dir / f"optimism_gap_{target}.png")


# ---------------------------------------------------------------- 3. size ablation
def fig_size_ablation(summary, target, out_dir):
    f = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    n = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "nosize")].set_index("algorithm")["R2_mean"]
    algos = [a for a in ALGO_ORDER if a in f.index and a in n.index and
             pd.notna(f[a]) and pd.notna(n[a])]
    x = np.arange(len(algos)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.bar(x - w/2, [f[a] for a in algos], w, label="FULL (with size features)",
           color=C_GROUP, alpha=0.85)
    ax.bar(x + w/2, [n[a] for a in algos], w, label="NO_SIZE (dropped)",
           color=C_ACCENT, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(algos, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("R²  (GroupKFold)")
    ax.set_title(f"{TARGET_LABEL[target]} — size-feature ablation "
                 f"(near-equal bars ⇒ size is not a leakage shortcut)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _save(fig, out_dir / f"size_ablation_{target}.png")


# ---------------------------------------------------------------- 4. parity (3-panel)
def _metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return rmse, mae, r2


def _parity_panel(ax, s, title, envelope=0.10):
    """One parity panel: x=y line, +/-envelope band, filled(in)/hollow(out)
    markers, and an in-panel stats box (RMSE/MAE/R2)."""
    y_true = s.y_true.to_numpy(float); y_pred = s.y_pred.to_numpy(float)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    lo -= pad; hi += pad
    xs = np.array([lo, hi])
    # +/-10% error envelope around the x=y line
    ax.fill_between(xs, xs * (1 - envelope), xs * (1 + envelope),
                    color=C_NEUTRAL, alpha=0.12, lw=0,
                    label=f"±{int(envelope*100)}% envelope")
    ax.plot(xs, xs, "--", color=C_NEUTRAL, lw=1, label="1:1")
    # filled = inside envelope, hollow = outside (a quick visual of accuracy)
    within = np.abs(y_pred - y_true) <= envelope * np.abs(y_true)
    ax.scatter(y_true[within], y_pred[within], s=22, alpha=0.75,
               color=C_GROUP, edgecolors="none", label="within ±10%")
    ax.scatter(y_true[~within], y_pred[~within], s=26, alpha=0.85,
               facecolors="none", edgecolors=C_WARN, linewidths=1.1,
               label="outside ±10%")
    rmse, mae, r2 = _metrics(y_true, y_pred)
    ax.text(0.96, 0.96,
            f"n = {len(s)}\nRMSE = {rmse:.2f}\nMAE = {mae:.2f}\nR² = {r2:.3f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=C_NEUTRAL, alpha=0.9))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=10)
    _style(ax)


# tier -> panel title; the 3 panels the spec asks for (CV / Tier B / Tier C).
def _parity_tier_map(target):
    if target == "fc":
        return [("CV_indomain", "CV (in-domain)"),
                ("TierB_Marani", "Tier B (Marani-651)"),
                ("TierC_MSU_grade42.5", "Tier C (MSU, n=11)")]
    # ff has no Marani tier; Tier B-FS (Malik headline) takes the middle panel
    return [("CV_indomain", "CV (in-domain)"),
            ("TierBFS_Malik", "Tier B-FS (Malik, headline subset)"),
            ("TierC_MSU_grade42.5", "Tier C (MSU, n=11)")]


def fig_parity(intervals, target, out_dir):
    d = intervals[intervals.target == target].dropna(subset=["y_true"]).copy()
    if "final_role" in d.columns:  # headline only, OOD excluded from parity
        d = d[d.final_role.fillna("h") != "OOD_diagnostic"]
    panels = _parity_tier_map(target)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for i, (ax, (tier, title)) in enumerate(zip(axes, panels)):
        s = d[d.tier == tier]
        if len(s) == 0:
            ax.set_visible(False); continue
        _parity_panel(ax, s, title)
        ax.set_xlabel(axis_label(f"meas_{target}"))
        panel_letter(ax, "abc"[i])
    axes[0].set_ylabel(axis_label(f"pred_{target}"))
    axes[-1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle(f"{TARGET_LABEL[target]} — parity across tiers", y=1.02, fontsize=12)
    name = "parity" if target == "fc" else "parity_fs"
    return _save(fig, out_dir / f"{name}_{target}.png")


# ---------------------------------------------------------------- 5. coverage
def fig_coverage(intervals, target, out_dir, alpha=0.10):
    d = intervals[(intervals.target == target)].dropna(subset=["y_true"]).copy()
    is_ood = (d.final_role == "OOD_diagnostic") if "final_role" in d.columns else pd.Series(False, index=d.index)
    rows = []
    for tier in d.tier.unique():
        for ood_flag in (False, True):
            sub = d[(d.tier == tier) & (is_ood == ood_flag)]
            if len(sub) == 0:
                continue
            cov = ((sub.y_true >= sub.lo) & (sub.y_true <= sub.hi)).mean()
            rows.append((f"{tier}{' [diagnostic]' if ood_flag else ''}", cov, len(sub), ood_flag))
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]; covs = [r[1] for r in rows]
    cols = [C_NEUTRAL if r[3] else (C_ACCENT if 0.85 <= r[1] <= 0.95 else C_RANDOM) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1.5))
    y = np.arange(len(rows))
    ax.barh(y, covs, color=cols, alpha=0.85)
    ax.axvline(1 - alpha, color=C_GROUP, ls="--", lw=1.2, label=f"target {1-alpha:.0%}")
    ax.axvspan(0.85, 0.95, color=C_ACCENT, alpha=0.08)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.02); ax.set_xlabel(axis_label("coverage"))
    for yi, (lab, cov, n, _) in zip(y, rows):
        ax.text(cov + 0.01, yi, f"{cov:.0%} (n={n})", va="center", fontsize=7.5)
    ax.set_title(f"{TARGET_LABEL[target]} — conformal coverage vs {1-alpha:.0%} target\n"
                 f"(grey = diagnostic subset, no guarantee; green band = acceptance)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    panel_letter(ax, "a" if target == "fc" else "b")
    _style(ax)
    return _save(fig, out_dir / f"coverage_{target}.png")


# ---------------------------------------------------------------- 6. interval width
def fig_interval_width(intervals, target, out_dir):
    d = intervals[(intervals.target == target)].copy()
    d["width"] = d.hi - d.lo
    if "final_role" in d.columns:
        d = d[d.final_role.fillna("h") != "OOD_diagnostic"]
    tiers = list(d.tier.unique())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = [d[d.tier == t]["width"].values for t in tiers]
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6,
                    medianprops=dict(color="black"))
    for patch in bp["boxes"]:
        patch.set(facecolor=C_GROUP, alpha=0.5)
    ax.set_xticks(range(1, len(tiers) + 1))
    ax.set_xticklabels(tiers, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(axis_label("width"))
    ax.set_title(f"{TARGET_LABEL[target]} — prediction-interval width by tier\n"
                 f"(wider = model is less certain there)")
    panel_letter(ax, "a" if target == "fc" else "b")
    _style(ax)
    return _save(fig, out_dir / f"interval_width_{target}.png")


# ---------------------------------------------------------------- driver
# ---------------------------------------------------------------- F-INTERVALS
def fig_intervals(intervals, target, out_dir, tier="TierB_Marani", alpha=0.10):
    """
    F-INTERVALS: sorted predictions with their conformal band on an external
    tier. x = record rank (sorted by predicted), y = strength; shaded band =
    [lo, hi]; dots = measured; coverage + mean width in the subtitle.
    """
    d = intervals[(intervals.target == target) & (intervals.tier == tier)].copy()
    d = d.dropna(subset=["y_true"])
    if "final_role" in d.columns:
        d = d[d.final_role.fillna("h") != "OOD_diagnostic"]
    if len(d) == 0:
        return None
    d = d.sort_values("y_pred").reset_index(drop=True)
    x = np.arange(len(d))
    cov = float(((d.y_true >= d.lo) & (d.y_true <= d.hi)).mean())
    width = float((d.hi - d.lo).mean())
    inside = (d.y_true >= d.lo) & (d.y_true <= d.hi)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(x, d.lo, d.hi, color=C_GROUP, alpha=0.18,
                    label=f"{int((1-alpha)*100)}% conformal band")
    ax.plot(x, d.y_pred, color=C_GROUP, lw=1.1, label="prediction")
    # Differentiate inside vs outside by SHAPE as well as colour, so the plot
    # is readable in grayscale / for colour-blind readers: filled circle =
    # inside band, open triangle = outside band.
    ax.scatter(x[inside], d.y_true[inside], s=16, marker="o", color=C_ACCENT,
               label="measured (inside)", zorder=3)
    ax.scatter(x[~inside], d.y_true[~inside], s=24, marker="^",
               facecolors="none", edgecolors=C_RANDOM, linewidths=1.0,
               label="measured (outside)", zorder=3)
    ax.set_xlabel("record (sorted by predicted strength)")
    ax.set_ylabel(f"{target} ({UNIT})")
    ax.set_title(f"{TARGET_LABEL[target]} — conformal intervals on {tier}\n"
                 f"empirical coverage {cov:.1%}  ·  mean width {width:.1f} {UNIT}  ·  n={len(d)}",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    _style(ax)
    return _save(fig, out_dir / f"intervals_{target}.png")


# ---------------------------------------------------------------- F-MSU
def fig_msu(intervals, target, out_dir):
    """
    F-MSU: the 11 MSU Tier-C mixes with their conformal intervals as whiskers,
    ±10% envelope, and in-domain (M001-M006) vs RPC-CA (M007-M011) marked by
    filled vs hollow markers. Small-N by design.
    """
    d = intervals[(intervals.target == target) &
                  (intervals.tier == "TierC_MSU_grade42.5")].dropna(subset=["y_true"]).copy()
    if len(d) == 0:
        return None
    d = d.reset_index(drop=True)
    # in-domain vs RPC-CA via subset_tag if present, else by row order (first 6)
    if "subset_tag" in d.columns and d["subset_tag"].notna().any():
        in_dom = d["subset_tag"].astype(str).str.contains("in_domain")
    else:
        in_dom = pd.Series([i < 6 for i in range(len(d))])

    y_true = d.y_true.to_numpy(float); y_pred = d.y_pred.to_numpy(float)
    lo = float(min(y_true.min(), (d.lo).min())); hi = float(max(y_true.max(), (d.hi).max()))
    pad = 0.06 * (hi - lo if hi > lo else 1); lo -= pad; hi += pad
    xs = np.array([lo, hi])

    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    ax.fill_between(xs, xs*0.9, xs*1.1, color=C_NEUTRAL, alpha=0.12, lw=0, label="±10% envelope")
    ax.plot(xs, xs, "--", color=C_NEUTRAL, lw=1, label="1:1")
    # interval whiskers (vertical: predicted ± band around measured x)
    for i in range(len(d)):
        ax.plot([y_true[i], y_true[i]], [d.lo[i], d.hi[i]], color=C_NEUTRAL, lw=0.9, zorder=1)
    ax.scatter(y_true[in_dom.values], y_pred[in_dom.values], s=55, color=C_GROUP,
               edgecolors="black", linewidths=0.5, label="fine-aggregate (M001–M006)", zorder=3)
    ax.scatter(y_true[~in_dom.values], y_pred[~in_dom.values], s=55, facecolors="none",
               edgecolors=C_WARN, linewidths=1.4, label="RPC-CA (M007–M011)", zorder=3)
    k = int(((d.y_true >= d.lo) & (d.y_true <= d.hi)).sum())
    ax.text(0.04, 0.96, f"{k} of {len(d)} inside intervals",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=C_NEUTRAL, alpha=0.9))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Measured {target} ({UNIT})"); ax.set_ylabel(f"Predicted {target} ({UNIT})")
    ax.set_title(f"{TARGET_LABEL[target]} — MSU experimental anchors (Tier C)", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    _style(ax)
    return _save(fig, out_dir / f"msu_{target}.png")


# ---------------------------------------------------------------- F-OOD
def fig_ood(intervals, target, out_dir, boundary=41.5):
    """
    F-OOD (ff only): interval width vs true ff, in-domain headline vs
    OOD-diagnostic by colour+shape, with a dashed line at the V1-FS boundary.
    Shows that intervals widen / behave differently out of distribution.
    """
    d = intervals[(intervals.target == target) &
                  (intervals.tier == "TierBFS_Malik")].dropna(subset=["y_true"]).copy()
    if len(d) == 0 or "final_role" not in d.columns:
        return None
    d["width"] = d.hi - d.lo
    head = d[d.final_role == "in_domain_headline"]
    ood = d[d.final_role == "OOD_diagnostic"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(head.y_true, head.width, s=20, color=C_INDOMAIN, alpha=0.7,
               label=f"headline subset (n={len(head)})")
    ax.scatter(ood.y_true, ood.width, s=30, marker="^", color=C_OOD, alpha=0.8,
               label=f"diagnostic subset (n={len(ood)})")
    ax.axvline(boundary, ls="--", color=C_NEUTRAL, lw=1.1,
               label=f"V1-FS boundary ({boundary} {UNIT})")
    ax.set_xlabel(f"Measured flexural strength ({UNIT})")
    ax.set_ylabel(f"Interval width ({UNIT})")
    # The interval width is essentially constant (~12.75 MPa for every point),
    # so the data range is ~1e-11 and matplotlib's autoscaler degenerates
    # (offset / 15-digit ticks). Pin the axis to a meaningful MPa window with
    # clean 1.0 steps -- the points then sit as one flat line at ~12.8, which
    # IS the figure's message: width does not adapt in vs out of distribution
    # (professor 2026-08, Fig 12).
    ax.set_ylim(10, 15)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_title(f"{TARGET_LABEL[target]} — interval width headline vs diagnostic subset", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    _style(ax)
    return _save(fig, out_dir / f"ood_{target}.png")


# ---------------------------------------------------------------- F-SHAP (2-panel)
def fig_shap_2panel(run_dir, out_dir, top_n=12):
    """
    F-SHAP: single 2-panel figure, (a) fc and (b) ff, each a horizontal bar of
    mean|SHAP| from feature_importance_<target>.csv. Numbers quoted directly
    from the CSV (professor's item 6). Returns None if a CSV is missing.
    """
    run_dir = Path(run_dir)
    csvs = {t: run_dir / f"feature_importance_{t}.csv" for t in ("fc", "ff")}
    if not all(p.exists() for p in csvs.values()):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, (ax, (t, p)) in enumerate(zip(axes, csvs.items())):
        imp = pd.read_csv(p).sort_values("mean_abs_shap", ascending=False).head(top_n)
        imp = imp.iloc[::-1]
        feats = [f.replace("num__", "").replace("cat__", "") for f in imp.feature]
        ax.barh(feats, imp.mean_abs_shap, color=C_GROUP, alpha=0.85)
        ax.set_xlabel(axis_label("shap"))
        ax.set_title(TARGET_LABEL[t], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
        panel_letter(ax, "ab"[i])
    fig.suptitle("Feature importance (CatBoost, mean |SHAP|)", y=1.02, fontsize=12)
    return _save(fig, out_dir / "shap_2panel.png")


# ---------------------------------------------------------------- F-SENS-MOR
def fig_sens_mor(run_dir, out_dir):
    """
    F-SENS-MOR (Suppl. S5): grouped bars comparing the ff model on the strict
    MOR-55 subset vs the full Tier B-FS set, across RMSE / R² / coverage.
    Reads sensitivity_mor55.csv (built by sensitivity_mor.py). Returns None if
    that file is absent.
    """
    run_dir = Path(run_dir)
    p = run_dir / "sensitivity_mor55.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p).set_index("group")
    order = [g for g in ("all", "MOR_only", "peak_only") if g in d.index]
    d = d.loc[order]
    metrics = [("rmse", f"RMSE ({UNIT})"), ("r2", "R²"), ("coverage", "coverage")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    colors = [C_GROUP, C_WARN, C_ACCENT][:len(order)]
    for ax, (m, lab) in zip(axes, metrics):
        ax.bar(order, d[m].to_numpy(), color=colors, alpha=0.85)
        ax.set_title(lab, fontsize=10)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        for i, v in enumerate(d[m].to_numpy()):
            ax.text(i, v, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
        if m == "coverage":
            ax.axhline(0.90, ls="--", color=C_NEUTRAL, lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    # n annotation
    ns = ", ".join(f"{g}: n={int(d.loc[g,'n'])}" for g in order)
    fig.suptitle(f"Flexural model — MOR sensitivity  ({ns})", y=1.03, fontsize=11)
    return _save(fig, out_dir / "sens_mor_ff.png")


def generate_all(run_dir, targets=("fc", "ff")):
    """Read the run folder's CSVs and emit every figure into run_dir/figures/."""
    run_dir = Path(run_dir)
    out_dir = run_dir / "figures"
    out_dir.mkdir(exist_ok=True)
    summary = pd.read_csv(run_dir / "cv_summary.csv")
    made = []
    has_intervals = (run_dir / "predictions_intervals.csv").exists()
    intervals = pd.read_csv(run_dir / "predictions_intervals.csv") if has_intervals else None

    for target in targets:
        if (summary.target == target).any():
            made.append(fig_leaderboard(summary, target, out_dir))
            if (summary.split_mode == "random").any():
                made.append(fig_optimism_gap(summary, target, out_dir))
            if (summary.size_config == "nosize").any():
                made.append(fig_size_ablation(summary, target, out_dir))
        if has_intervals and (intervals.target == target).any():
            made.append(fig_parity(intervals, target, out_dir))
            made.append(fig_coverage(intervals, target, out_dir))
            made.append(fig_interval_width(intervals, target, out_dir))
            made.append(fig_msu(intervals, target, out_dir))
            # F-INTERVALS: fc on Tier B (Marani); ff on Tier B-FS (Malik)
            itier = "TierB_Marani" if target == "fc" else "TierBFS_Malik"
            made.append(fig_intervals(intervals, target, out_dir, tier=itier))
            if target == "ff":                       # F-OOD is ff-only
                made.append(fig_ood(intervals, target, out_dir))
    # F-SHAP 2-panel (both targets in one figure)
    made.append(fig_shap_2panel(run_dir, out_dir))
    # F-SENS-MOR (supplementary; needs sensitivity_mor55.csv)
    made.append(fig_sens_mor(run_dir, out_dir))
    return [m for m in made if m is not None]


if __name__ == "__main__":
    import sys
    run = sys.argv[1] if len(sys.argv) > 1 else "."
    paths = generate_all(run)
    print(f"Generated {len(paths)} figures:")
    for p in paths:
        print("  ", p)
