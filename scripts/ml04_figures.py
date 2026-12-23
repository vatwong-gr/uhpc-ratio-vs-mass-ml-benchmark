"""ML04 manuscript figures.

The paired difference is drawn per algorithm (fig04_paired_difference), coverage and
width are merged into one view (fig08_09_coverage_vs_width), box plots follow the house
style, and every axis label comes from LABELS below so the notation is identical
across figures. Each figure is written as PNG and PDF at 300 dpi alongside the
CSV it was drawn from. No plotted value differs from the source outputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scripts import visualize as V
except ImportError:
    import visualize as V

DPI = 300
ARM_LABEL = {"A_mass": "Arm A (mass)", "B_ratio": "Arm B (ratio)"}
C_A = V.OKABE_ITO["blue"]
C_B = V.OKABE_ITO["vermillion"]

# ---------------------------------------------------------------------------
# Manuscript notation. One dictionary, reused by every figure, so a feature is
# named identically wherever it appears. Keys are the raw column names as they
# leave the preprocessing step (prefixes are stripped before lookup).
# ---------------------------------------------------------------------------
LABELS = {
    # mass arm -- full names with units
    "cement_kg_m3": "Cement (kg/m³)",
    "fly_ash_kg_m3": "Fly ash (kg/m³)",
    "slag_kg_m3": "Slag (kg/m³)",
    "silica_fume_kg_m3": "Silica fume (kg/m³)",
    "water_kg_m3": "Water (kg/m³)",
    "sand_kg_m3": "Sand (kg/m³)",
    "coarse_agg_kg_m3": "Coarse aggregate (kg/m³)",
    "superplasticizer_kg_m3": "Superplasticiser (kg/m³)",
    "limestone_kg_m3": "Limestone (kg/m³)",
    "nano_silica_kg_m3": "Nano-silica (kg/m³)",
    "quartz_powder_kg_m3": "Quartz powder (kg/m³)",
    "steel_fiber_pct": "Steel fibre (vol.%)",
    "steel_fiber_len_mm": "Fibre length (mm)",
    "steel_fiber_dia_mm": "Fibre diameter (mm)",
    "max_agg_size_mm": r"$d_{\max}$ (mm)",
    "spec_length_mm": "Specimen length (mm)",
    "spec_width_mm": "Specimen width (mm)",
    "curing_days": "Curing age (d)",
    "ps_fiber_pct": "PP fibre (vol.%)",
    "ps_fiber_len_mm": "PP fibre length (mm)",
    "ps_fiber_dia_um": "PP fibre diameter (µm)",
    # ratio arm -- ratios to total cementitious content b
    "cement_to_cm_ratio": "c/b",
    "fly_ash_to_cm_ratio": "FA/b",
    "slag_to_cm_ratio": "SL/b",
    "silica_fume_to_cm_ratio": "SF/b",
    "metakaolin_to_cm_ratio": "MK/b",
    "nano_silica_to_cm_ratio": "nS/b",
    "limestone_to_cm_ratio": "LS/b",
    "quartz_powder_to_cm_ratio": "QP/b",
    "water_to_cm_ratio": "w/b",
    "sand_to_cm_ratio": "s/b",
    "superplasticizer_to_cm_ratio": "SP/b",
    "steel_fiber_vol_pct": r"$V_f$ (vol.%)",
    "fiber_aspect_ratio": r"$l_f/d_f$",
    "spec_size_mm": "Specimen size (mm)",
    # shared / indicators
    "cement_strength_mpa": "Cement class (indicator)",
    "cement_strength_mpa_42.5": "Cement class 42.5 (indicator)",
    "cement_strength_mpa_43.5": "Cement class 43.5 (indicator)",
    "cement_strength_mpa_52.5": "Cement class 52.5 (indicator)",
    "cement_type_code": "Cement type (indicator)",
    "cement_class_code": "Cement class code (indicator)",
}

AX_SHAP = "Mean |SHAP| (MPa)"
AX_COVERAGE = "Empirical coverage"
AX_WIDTH = "Mean interval width (MPa)"


def pretty(name: str) -> str:
    """Manuscript label for a raw or preprocessed feature name."""
    key = name.split("__", 1)[-1] if "__" in name else name
    if key in LABELS:
        return LABELS[key]
    for prefix, label in LABELS.items():          # one-hot columns
        if key.startswith(prefix + "_"):
            suffix = key[len(prefix) + 1:]
            combined = f"{prefix}_{suffix}"
            if combined in LABELS:
                return LABELS[combined]
    return key


def _save(fig, out_dir: Path, stem: str, source_df=None):
    """Write PNG and PDF at 300 dpi, plus the CSV the figure was drawn from."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=DPI, bbox_inches="tight")
    if source_df is not None:
        source_df.to_csv(out_dir / f"{stem}_source.csv", index=False)
    plt.close(fig)
    return out_dir / f"{stem}.pdf"


def style_box(bp, colour):
    """House style for box plots: heavy black median, white diamond mean."""
    for box in bp["boxes"]:
        box.set_facecolor(colour)
        box.set_alpha(0.50)
        box.set_edgecolor("black")
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(2.0)
    for mean in bp.get("means", []):
        mean.set_marker("D")
        mean.set_markerfacecolor("white")
        mean.set_markeredgecolor("black")
        mean.set_markersize(6)


# ---------------------------------------------------------------- Figure 4
def fig_paired_difference(run_dir, out_dir):
    """Per-algorithm ΔR² (ratio − mass) with ±1 fold SD, ordered by mass R².

    Drawn from the fold-level R² values, so the error bar is the spread across
    outer folds rather than a re-estimate.
    """
    run_dir = Path(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True)
    frames = []

    for ax, target, letter in zip(axes, ("fc", "ff"), "ab"):
        a = pd.read_csv(run_dir / f"armA_cv_metrics_{target}.csv")
        b = pd.read_csv(run_dir / f"armB_cv_metrics_{target}.csv")
        keep = lambda d: d[(d.split_mode == "group") & (d.status == "OK")]
        a, b = keep(a), keep(b)

        rows = []
        for algo in sorted(set(a.algorithm) & set(b.algorithm)):
            fa = a[a.algorithm == algo].sort_values("outer_fold")["R2"].to_numpy()
            fb = b[b.algorithm == algo].sort_values("outer_fold")["R2"].to_numpy()
            if len(fa) != len(fb) or len(fa) == 0:
                continue
            diff = fb - fa
            rows.append({
                "target": target, "algorithm": algo,
                "R2_mass": fa.mean(), "R2_ratio": fb.mean(),
                "delta_R2": diff.mean(), "delta_sd": diff.std(ddof=1),
                "n_folds": len(fa),
            })
        d = pd.DataFrame(rows).sort_values("R2_mass").reset_index(drop=True)
        frames.append(d)

        y = np.arange(len(d))
        ax.axvline(0.0, ls="--", color=V.C_NEUTRAL, lw=1.2, zorder=1)
        ax.errorbar(d.delta_R2, y, xerr=d.delta_sd, fmt="o", color=C_B,
                    ecolor=V.C_NEUTRAL, elinewidth=1.1, capsize=3,
                    markersize=6, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(d.algorithm)
        ax.set_xlabel(r"$\Delta R^2$ (ratio $-$ mass)")
        ax.set_title(f"({letter}) {V.TARGET_LABEL[target]}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)

    fig.suptitle("Paired difference in $R^2$ by algorithm "
                 "(error bars ±1 SD across outer folds)", y=1.01, fontsize=11)
    return _save(fig, Path(out_dir), "fig04_paired_difference",
                 pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- Figure 6
def fig_shap_relabelled(run_dir, out_dir, top_n=15):
    """SHAP bars with manuscript notation. Values are unchanged."""
    run_dir = Path(run_dir)
    made = []
    for target in ("fc", "ff"):
        arms = ("A_mass", "B_ratio")
        paths = {a: run_dir / f"feature_importance_{target}_{a}.csv" for a in arms}
        if not all(p.exists() for p in paths.values()):
            continue
        frames = []          # per target -- each CSV holds only its own rows
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax, arm, letter in zip(axes, arms, "ab"):
            imp = pd.read_csv(paths[arm]).head(top_n).iloc[::-1]
            imp["label"] = [pretty(f) for f in imp.feature]
            frames.append(imp.assign(target=target, arm=arm))
            ax.barh(imp.label, imp.mean_abs_shap,
                    color=C_A if arm == "A_mass" else C_B, alpha=0.85)
            model = imp["model"].iloc[0] if "model" in imp.columns else ""
            ax.set_title(f"({letter}) {ARM_LABEL[arm]}: {model}", fontsize=10)
            ax.set_xlabel(AX_SHAP)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="x", alpha=0.15)
        fig.suptitle(f"{V.TARGET_LABEL[target]} — feature attribution",
                     y=1.01, fontsize=11)
        made.append(_save(fig, Path(out_dir), f"fig06_shap_{target}",
                          pd.concat(frames, ignore_index=True)))
    return made


# ---------------------------------------------------------------- Figures 8+9
# Band names as they appear in the tables of the article.
BAND_LABEL = {"FA_zero": "0", "FA_low": "(0, 0.30]", "FA_high": "> 0.30"}
BAND_MARKER = {"FA_zero": "o", "FA_low": "s", "FA_high": "^"}


def _wilson_ci(k, n, z=1.96):
    """Wilson 95% interval on a coverage proportion.

    Preferred over the Wald interval here because several bands sit at or near
    coverage 1.0, where Wald collapses to zero width.
    """
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return max(centre - half, 0.0), min(centre + half, 1.0)


def fig_coverage_vs_width(run_dir, out_dir):
    """Coverage against mean interval width, one point per arm × fly-ash band.

    Colour distinguishes the arms, marker shape the fly-ash band, and open
    markers the bands that fell back to the pooled quantile. Error bars are
    Wilson 95% intervals.
    """
    run_dir = Path(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    frames = []

    for ax, target, letter in zip(axes, ("fc", "ff"), "ab"):
        cov = pd.read_csv(run_dir / f"coverage_summary_{target}.csv")
        bands = cov[cov.band != "OVERALL"].copy()
        bands["band_label"] = bands["band"].map(BAND_LABEL).fillna(bands["band"])
        frames.append(bands)

        for _, r in bands.iterrows():
            colour = C_A if r["arm"] == "A_mass" else C_B
            pooled = bool(r.get("used_pooled_fallback", False))
            lo, hi = _wilson_ci(round(r["coverage"] * r["n"]), int(r["n"]))
            ax.errorbar(r["mean_width"], r["coverage"],
                        yerr=[[max(r["coverage"] - lo, 0)], [max(hi - r["coverage"], 0)]],
                        fmt=BAND_MARKER.get(r["band"], "o"), markersize=8,
                        markerfacecolor="none" if pooled else colour,
                        markeredgecolor=colour, markeredgewidth=1.6,
                        ecolor=V.C_NEUTRAL, elinewidth=1.0, capsize=3, zorder=3)

        ax.axhline(0.90, ls="--", color=V.C_NEUTRAL, lw=1.2)
        ax.set_xlabel(AX_WIDTH)
        ax.set_title(f"({letter}) {V.TARGET_LABEL[target]}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(AX_COVERAGE)

    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=C_A,
                   markeredgecolor=C_A, label=ARM_LABEL["A_mass"]),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=C_B,
                   markeredgecolor=C_B, label=ARM_LABEL["B_ratio"]),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="none",
                   markeredgecolor="black", label="pooled-quantile fallback"),
        plt.Line2D([], [], ls="--", color=V.C_NEUTRAL, label="0.90 target"),
    ]
    band_handles = [
        plt.Line2D([], [], marker=BAND_MARKER[b], ls="", markerfacecolor="none",
                   markeredgecolor="black", label=f"FA/b {BAND_LABEL[b]}")
        for b in ("FA_zero", "FA_low", "FA_high")
    ]
    leg = axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    axes[1].add_artist(leg)
    axes[0].legend(handles=band_handles, frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Coverage against interval width, by arm and fly-ash band "
                 "(error bars: Wilson 95% interval)", y=1.01, fontsize=11)
    return _save(fig, Path(out_dir), "fig08_09_coverage_vs_width",
                 pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- box plots
def fig_width_box(run_dir, out_dir):
    """Interval-width distribution per arm. One box per arm, drawn per row."""
    run_dir = Path(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=False)
    frames = []
    for ax, target, letter in zip(axes, ("fc", "ff"), "ab"):
        path = run_dir / f"predictions_intervals_{target}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d["width"] = d["hi"] - d["lo"]
        frames.append(d[["target", "arm", "width"]])
        arms = ["A_mass", "B_ratio"]
        data = [d[d.arm == a]["width"].dropna().values for a in arms]
        try:
            bp = ax.boxplot(data, tick_labels=[ARM_LABEL[a] for a in arms],
                            patch_artist=True, showmeans=True)
        except TypeError:
            bp = ax.boxplot(data, labels=[ARM_LABEL[a] for a in arms],
                            patch_artist=True, showmeans=True)
        for box, a in zip(bp["boxes"], arms):
            box.set_facecolor(C_A if a == "A_mass" else C_B)
        style_box(bp, C_A)
        for box, a in zip(bp["boxes"], arms):
            box.set_facecolor(C_A if a == "A_mass" else C_B)
            box.set_alpha(0.50)
        ax.set_ylabel(AX_WIDTH.replace("Mean i", "I"))
        ax.set_title(f"({letter}) {V.TARGET_LABEL[target]}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Interval width by representation "
                 "(one observation per predicted row; diamond = mean)",
                 y=1.02, fontsize=11)
    return _save(fig, Path(out_dir), "fig_interval_width_box",
                 pd.concat(frames, ignore_index=True) if frames else None)


# ---------------------------------------------------------------- optimism gap
def fig_optimism(run_dir, out_dir):
    """Optimism gap (random − group R²) per algorithm, both arms.

    Unchanged from the original figure set apart from the export format; kept
    here so all ML04 figures come from one module.
    """
    run_dir = Path(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    frames = []
    for ax, target, letter in zip(axes, ("fc", "ff"), "ab"):
        a = pd.read_csv(run_dir / f"armA_cv_summary_{target}.csv")
        b = pd.read_csv(run_dir / f"armB_cv_summary_{target}.csv")

        def gap(s):
            sel = (s.split_mode == "group") & (s.size_config == "full")
            g = s[sel].set_index("algorithm")["R2_mean"]
            sel_r = (s.split_mode == "random") & (s.size_config == "full")
            r = s[sel_r].set_index("algorithm")["R2_mean"]
            return (r - g).dropna()

        ga, gb = gap(a), gap(b)
        algos = [x for x in V.ALGO_ORDER if x in ga.index and x in gb.index]
        y = np.arange(len(algos))
        frames.append(pd.DataFrame({
            "target": target, "algorithm": algos,
            "gap_mass": ga[algos].to_numpy(), "gap_ratio": gb[algos].to_numpy(),
        }))
        ax.scatter(ga[algos], y - 0.15, s=42, color=C_A,
                   label=ARM_LABEL["A_mass"], zorder=3)
        ax.scatter(gb[algos], y + 0.15, s=42, color=C_B,
                   label=ARM_LABEL["B_ratio"], zorder=3)
        ax.axvline(0, color=V.C_NEUTRAL, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(algos)
        ax.set_xlabel(r"Optimism gap (random $-$ group $R^2$)")
        ax.set_title(f"({letter}) {V.TARGET_LABEL[target]}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Optimism gap by representation", y=1.01, fontsize=11)
    return _save(fig, Path(out_dir), "fig_optimism_gap",
                 pd.concat(frames, ignore_index=True))


def generate_all(run_dir, out_dir=None):
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "figures"
    made = [fig_paired_difference(run_dir, out_dir)]
    made += fig_shap_relabelled(run_dir, out_dir)
    made.append(fig_coverage_vs_width(run_dir, out_dir))
    made.append(fig_width_box(run_dir, out_dir))
    made.append(fig_optimism(run_dir, out_dir))
    return [m for m in made if m is not None]


if __name__ == "__main__":
    import sys
    import warnings

    try:
        from scripts import ml04_features as feat
    except ImportError:
        import ml04_features as feat

    warnings.filterwarnings("ignore")
    run = sys.argv[1] if len(sys.argv) > 1 else feat.DEFAULT_RUN_DIR
    feat.require_run_folder(run)   # the run folder lies under runs/
    feat.require_run_ml04_record(run, "ml04_figures")   # and holds a run_ml04 record
    figs = generate_all(run)
    print(f"Wrote {len(figs)} revised figures (PNG + PDF @ {DPI} dpi + source CSVs)")
    for f in figs:
        print("  ", f)
