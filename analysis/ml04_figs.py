"""ml04_figs.py - the leaderboard, parity and cross-dataset figures, drawn from the files of a run folder.

    python -I -X utf8 -B analysis/ml04_figs.py --run <run folder> --out <output folder> [--log <FIG_LOG.csv>]

  fig02_leaderboard   group-aware R2 (mean and fold SD) per algorithm and arm, both targets
  fig05_parity        out-of-fold predictions of the leading algorithm of each arm, compressive target
  fig07_crossdataset  the headline records of the ratio-space release, ordered by prediction, with the
                      conformal band of the frozen Arm B model

The script reads CSV files of the run folder and nothing else. It loads no model, fits nothing and recomputes
no prediction and no band: every plotted value is a cell of a run file, kept as the text of the file in
<figure>_source.csv. Each figure is written as PDF and PNG (300 dpi) with that source CSV; FIG_LOG.csv lists
every input file of every figure with its SHA-256. The PDF carries no date, so a second run gives the same
bytes. The script stops at the first check that fails.
"""
import argparse
import csv
import hashlib
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- style constants, copied from the code of record (visualize.py, ml04_figures.py) -------------
DPI = 300
OKABE_ITO = {"black": "#000000", "bluish_green": "#009E73", "blue": "#0072B2",
             "vermillion": "#D55E00", "grey": "#999999"}
C_A = OKABE_ITO["blue"]             # Arm A (mass)
C_B = OKABE_ITO["vermillion"]       # Arm B (ratio)
C_NEUTRAL = OKABE_ITO["grey"]       # reference lines, error bars, band
C_INSIDE = OKABE_ITO["bluish_green"]
C_OUTSIDE = OKABE_ITO["black"]
ARM_LABEL = {"A_mass": "Arm A (mass)", "B_ratio": "Arm B (ratio)"}
ARM_STEM = {"A_mass": "armA", "B_ratio": "armB"}
ARM_COLOUR = {"A_mass": C_A, "B_ratio": C_B}
ARM_MARKER = {"A_mass": "o", "B_ratio": "s"}
TARGET_LABEL = {"fc": "Compressive strength (fc)", "ff": "Flexural strength (ff)"}
RC = {"font.family": "DejaVu Sans", "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
      "ps.fonttype": 42, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
      "legend.fontsize": 8}
OFFSET = 0.15                       # vertical offset of the two arms of one algorithm
PDF_META = {"CreationDate": None, "ModDate": None}

FIG2, FIG5, FIG7 = "fig02_leaderboard.pdf", "fig05_parity.pdf", "fig07_crossdataset.pdf"

EXPECT_R2 = {
    ("fc", "A_mass"): "XGBoost 0.9141 0.0319; CatBoost 0.9139 0.0323; ExtraTrees 0.9081 0.0361; "
                      "Stack 0.9000 0.0443; LightGBM 0.8952 0.0588; RandomForest 0.8867 0.0481; "
                      "MLP 0.8061 0.0304; SVR 0.7061 0.0848; Ridge 0.4729 0.0730; ElasticNet 0.4724 0.0747",
    ("fc", "B_ratio"): "ExtraTrees 0.9133 0.0277; XGBoost 0.9047 0.0291; LightGBM 0.9042 0.0402; "
                       "Stack 0.9037 0.0309; CatBoost 0.9034 0.0284; RandomForest 0.8991 0.0341; "
                       "MLP 0.7349 0.0957; SVR 0.5543 0.1487; Ridge 0.4448 0.0609; ElasticNet 0.4443 0.0582",
    ("ff", "A_mass"): "CatBoost 0.8201 0.0473; Stack 0.8080 0.0366; XGBoost 0.7928 0.0662; "
                      "ExtraTrees 0.7862 0.0541; RandomForest 0.7770 0.0514; LightGBM 0.7654 0.0635; "
                      "SVR 0.6390 0.0803; MLP 0.5415 0.1838; Ridge 0.4815 0.1095; ElasticNet 0.4770 0.1119",
    ("ff", "B_ratio"): "ExtraTrees 0.8270 0.0220; CatBoost 0.7938 0.0457; Stack 0.7918 0.0281; "
                       "XGBoost 0.7738 0.0624; RandomForest 0.7704 0.0468; LightGBM 0.7549 0.0474; "
                       "SVR 0.6569 0.0852; MLP 0.5827 0.2077; ElasticNet 0.5298 0.0741; Ridge 0.5290 0.0714",
}
EXPECT_LEADER_FC = {"A_mass": "XGBoost", "B_ratio": "ExtraTrees"}
EXPECT_N_FC = 613
EXPECT_V3 = {"n": 202, "inside": 54, "percent": "26.7"}
V3_KEY = dict(target="fc", arm="B_ratio", tier="V3_crossdataset", subset="all", band="OVERALL",
              base="CatBoost", seed="42")

USED = {}                           # figure file -> {input file: rows used}
CHECKS = []


def check(ok, text):
    """Record a check; stop the script when it fails."""
    CHECKS.append((bool(ok), text))
    print(("  PASS  " if ok else "  FAIL  ") + text)
    if not ok:
        sys.exit("STOPPED: " + text)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(run, fig, name):
    """Read one CSV of the run folder as text cells and register it as an input of the figure."""
    df = pd.read_csv(Path(run) / name, dtype=str, keep_default_na=False)
    USED.setdefault(fig, {}).setdefault(name, 0)
    return df


def half_up(text, places):
    """Half-up rounding of a number given as the text of the file (no binary float)."""
    return str(Decimal(text).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def group_full(summary, target, arm):
    g = summary[(summary.target == target) & (summary.arm == arm)
                & (summary.split_mode == "group") & (summary.size_config == "full")]
    return g.set_index("algorithm")


def sheet_display(sheet, items, source_file, row_key, column):
    hit = [r["value_display"] for r in sheet
           if r["item_id"] in items and r["source_file"] == source_file
           and r["row_key"] == row_key and r["column"] == column]
    check(len(hit) == 1, f"reference table: one row for {source_file} | {row_key} | {column} (found {len(hit)})")
    return hit[0]


def save(fig, out, pdf_name, source):
    """PDF without a date, PNG at 300 dpi and the CSV of the plotted values."""
    stem = pdf_name[:-4]
    fig.tight_layout()
    fig.savefig(out / pdf_name, dpi=DPI, bbox_inches="tight", metadata=PDF_META)
    fig.savefig(out / f"{stem}.png", dpi=DPI, bbox_inches="tight")
    source.to_csv(out / f"{stem}_source.csv", index=False, lineterminator="\n")
    plt.close(fig)


def clean(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.15)


# ---------------------------------------------------------------- Figure 2
def fig02_leaderboard(run, out, sheet):
    """Group-aware R2 per algorithm: Arm A circle and Arm B square joined by a line, bars = fold SD.

    Algorithms are ordered by the Arm A (mass) mean with the highest at the top, as in the paired-
    difference figure of the run. The bars are the R2_sd cells of the summary files (sample SD over
    the outer folds); nothing is re-estimated.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True)
    frames, cells = [], 0
    for ax, target, letter in zip(axes, ("fc", "ff"), "ab"):
        arms = {}
        for arm in ("A_mass", "B_ratio"):
            name = f"{ARM_STEM[arm]}_cv_summary_{target}.csv"
            g = group_full(read(run, FIG2, name), target, arm)
            USED[FIG2][name] = len(g)
            check(len(g) == 10 and g.index.is_unique, f"fig02 {target} {arm}: 10 algorithms, group split, full size")
            want = [x.split() for x in EXPECT_R2[(target, arm)].split("; ")]
            table_order = sorted(g.index, key=lambda k: -Decimal(g.R2_mean[k]))
            got = [[k, half_up(g.R2_mean[k], 4), half_up(g.R2_sd[k], 4)] for k in table_order]
            check(got == want, f"fig02 {target} {arm}: 10 means, 10 fold SDs and the row order equal "
                               f"the manuscript table at four decimals")
            cells += 2 * len(got)
            if sheet is not None:
                for k, mean, sd in got:
                    key = f"target={target}; algorithm={k}; split_mode=group; size_config=full; arm={arm}"
                    ok = (sheet_display(sheet, ("R2", "R3"), name, key, "R2_mean") == mean
                          and sheet_display(sheet, ("R2", "R3"), name, key, "R2_sd") == sd)
                    check(ok, f"fig02 {target} {arm} {k}: mean {mean} and SD {sd} equal the reference table")
            arms[arm] = g
        a, b = arms["A_mass"], arms["B_ratio"]
        check(set(a.index) == set(b.index), f"fig02 {target}: the two arms hold the same algorithms")
        order = sorted(a.index, key=lambda k: Decimal(a.R2_mean[k]))      # highest at the top
        y = np.arange(len(order))
        xa, xb = a.R2_mean[order].astype(float).to_numpy(), b.R2_mean[order].astype(float).to_numpy()
        ea, eb = a.R2_sd[order].astype(float).to_numpy(), b.R2_sd[order].astype(float).to_numpy()
        for i in range(len(order)):
            ax.plot([xa[i], xb[i]], [y[i] - OFFSET, y[i] + OFFSET], color="black", lw=0.9, zorder=2)
        for x, e, dy, arm in ((xa, ea, -OFFSET, "A_mass"), (xb, eb, OFFSET, "B_ratio")):
            ax.errorbar(x, y + dy, xerr=e, fmt=ARM_MARKER[arm], color=ARM_COLOUR[arm],
                        ecolor=C_NEUTRAL, elinewidth=1.1, capsize=3, markersize=6, zorder=3,
                        label=ARM_LABEL[arm])
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_xlabel(r"$R^2$ (group-aware split)")
        ax.set_title(f"({letter}) {TARGET_LABEL[target]}", fontsize=10)
        clean(ax)
        frames.append(pd.DataFrame({
            "target": target, "algorithm": order, "y_position": y,
            "R2_mean_A_mass": a.R2_mean[order].to_numpy(), "R2_sd_A_mass": a.R2_sd[order].to_numpy(),
            "R2_mean_B_ratio": b.R2_mean[order].to_numpy(), "R2_sd_B_ratio": b.R2_sd[order].to_numpy()}))
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(r"Group-aware $R^2$ by algorithm and representation "
                 "(error bars ±1 SD across outer folds)", y=1.01, fontsize=11)
    save(fig, out, FIG2, pd.concat(frames, ignore_index=True))
    return f"{cells} leaderboard cells compared"


# ---------------------------------------------------------------- Figure 5
def fig05_parity(run, out, sheet):
    """Out-of-fold predictions of the leading algorithm of each arm against measurements (fc)."""
    target = "fc"
    preds = read(run, FIG5, "cv_predictions_fc.csv")
    panels = []
    for arm in ("A_mass", "B_ratio"):
        name = f"{ARM_STEM[arm]}_cv_summary_{target}.csv"
        g = group_full(read(run, FIG5, name), target, arm)
        USED[FIG5][name] = len(g)
        means = {k: Decimal(g.R2_mean[k]) for k in g.index}
        leader = max(means, key=means.get)
        check(len(g) == 10 and list(means.values()).count(means[leader]) == 1,
              f"fig05 {arm}: one leading algorithm among 10 (highest R2_mean, group split, full size)")
        check(leader == EXPECT_LEADER_FC[arm], f"fig05 {arm}: leader {leader} is the one the manuscript names")
        if sheet is not None:
            key = f"split_mode=group; size_config=full; arm={arm}"
            check(sheet_display(sheet, ("R8",), name, key, "R2_mean (argmax)") == leader,
                  f"fig05 {arm}: leader {leader} equals the reference table")
        p = preds[(preds.target == target) & (preds.arm == arm) & (preds.split_mode == "group")
                  & (preds.size_config == "full") & (preds.algorithm == leader)].copy()
        check(len(p) == EXPECT_N_FC and p.row_id.is_unique,
              f"fig05 {arm}: {len(p)} out-of-fold records of {leader}, one per row (expected {EXPECT_N_FC})")
        p["yt"], p["yp"] = p.y_true.astype(float), p.y_pred.astype(float)
        fold_r2 = [1 - ((f.yt - f.yp) ** 2).sum() / ((f.yt - f.yt.mean()) ** 2).sum()
                   for _, f in p.groupby("outer_fold")]
        check(len(fold_r2) == 5 and abs(float(np.mean(fold_r2)) - float(g.R2_mean[leader])) < 1e-9,
              f"fig05 {arm}: the plotted records give back the R2_mean of {leader} in the summary "
              f"(mean of 5 fold values, within 1e-9)")
        panels.append((arm, leader, p))
    USED[FIG5]["cv_predictions_fc.csv"] = sum(len(p) for _, _, p in panels)
    pa, pb = (p.set_index("row_id") for _, _, p in panels)
    check(set(pa.index) == set(pb.index) and (pa.y_true == pb.y_true[pa.index]).all(),
          "fig05: both arms hold the same rows and the same measurements")
    if sheet is not None:
        check(sheet_display(sheet, ("R2",), "run_config.json", "run_ml04.rows.fc", "value") == str(EXPECT_N_FC),
              f"fig05: {EXPECT_N_FC} compressive rows equal the reference table")

    both = pd.concat([p for _, _, p in panels])
    lo, hi = min(both.yt.min(), both.yp.min()), max(both.yt.max(), both.yp.max())
    pad = 0.04 * (hi - lo)
    lim = (lo - pad, hi + pad)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharex=True, sharey=True)
    for ax, (arm, leader, p), letter in zip(axes, panels, "ab"):
        ax.plot(lim, lim, ls="--", color=C_NEUTRAL, lw=1.2, zorder=1, label="1:1")
        ax.scatter(p.yt, p.yp, s=16, alpha=0.6, color=ARM_COLOUR[arm], edgecolors="none", zorder=3)
        ax.text(0.03, 0.96, f"n = {len(p)}", transform=ax.transAxes, va="top", ha="left", fontsize=9)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Measured $f_c$ (MPa)")
        ax.set_title(f"({letter}) {ARM_LABEL[arm]}: {leader}", fontsize=10)
        clean(ax, "both")
    axes[0].set_ylabel(r"Predicted $f_c$ (MPa)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{TARGET_LABEL[target]} — out-of-fold predictions under the group-aware split",
                 y=1.01, fontsize=11)
    source = pd.concat([p.assign(panel=letter)[["panel", "arm", "algorithm", "outer_fold", "row_id",
                                                 "y_true", "y_pred"]]
                        for (_, _, p), letter in zip(panels, "ab")], ignore_index=True)
    save(fig, out, FIG5, source)
    return "; ".join(f"{arm}: {leader}, {len(p)} records" for arm, leader, p in panels)


# ---------------------------------------------------------------- Figure 7
def fig07_crossdataset(run, out, sheet):
    """Headline records of the ratio-space release ordered by prediction, with the conformal band."""
    allp = read(run, FIG7, "v3_crossdataset_predictions.csv")
    d = allp[allp.tier == "V3_crossdataset"].copy()
    USED[FIG7]["v3_crossdataset_predictions.csv"] = len(d)
    screen = read(run, FIG7, "v3_screening.csv")
    head = screen[screen.status == "headline"]
    USED[FIG7]["v3_screening.csv"] = len(head)
    check(len(d) == EXPECT_V3["n"] and d.row_id.is_unique and set(d.row_id) == set(head.v3_row_id),
          f"fig07: {len(d)} records drawn, exactly the headline records of the screen (expected {EXPECT_V3['n']})")
    rest = allp[allp.tier != "V3_crossdataset"]
    check(set(rest.tier) == {"V3_metakaolin"} and len(rest) == 26
          and set(rest.row_id) == set(screen[screen.status == "metakaolin"].v3_row_id)
          and not set(rest.row_id) & set(d.row_id),
          "fig07: the 26 records of the metakaolin subset are a separate tier and are not drawn")
    one = {c: sorted(set(d[c])) for c in ("target", "arm", "algorithm", "alpha", "method")}
    check(all(len(v) == 1 for v in one.values()) and one["target"] == ["fc"] and one["arm"] == ["B_ratio"],
          f"fig07: one model and one level in the plotted rows {one}")
    algorithm, level = one["algorithm"][0], (1 - Decimal(one["alpha"][0])) * 100
    for c in ("y_true", "y_pred", "lo", "hi"):
        d[c + "_f"] = d[c].astype(float)
    d = d.sort_values(["y_pred_f", "row_id"], kind="stable").reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    d["inside_band"] = (d.y_true_f >= d.lo_f) & (d.y_true_f <= d.hi_f)   # as the run counts coverage
    n, k = len(d), int(d.inside_band.sum())

    summ = read(run, FIG7, "v3_crossdataset_summary.csv")
    s = summ[summ.tier == "V3_crossdataset"]
    USED[FIG7]["v3_crossdataset_summary.csv"] = len(s)
    check(len(s) == 1 and s.n.iloc[0] == str(n) and s.algorithm.iloc[0] == algorithm
          and Decimal(s.coverage.iloc[0]) == Decimal(half_up(str(Decimal(k) / Decimal(n)), 4)),
          f"fig07: {k} of {n} inside the band = coverage {s.coverage.iloc[0]} of the run summary ({algorithm})")
    seeds = read(run, FIG7, "seeds_coverage_by_seed.csv")
    r = seeds[np.logical_and.reduce([seeds[c] == v for c, v in V3_KEY.items()])]
    USED[FIG7]["seeds_coverage_by_seed.csv"] = len(r)
    check(len(r) == 1 and r.n.iloc[0] == str(n) and r.covered.iloc[0] == str(k),
          f"fig07: {k} of {n} equal the covered count of the run for the CatBoost base at calibration seed 42")
    percent = half_up(str(Decimal(100 * k) / Decimal(n)), 1)
    check(k == EXPECT_V3["inside"] and percent == EXPECT_V3["percent"],
          f"fig07: {k} inside = {percent} % of {n}, the coverage the manuscript prints "
          f"({EXPECT_V3['percent']} %)")
    if sheet is not None:
        key = "; ".join(f"{c}={v}" for c, v in V3_KEY.items())
        got = [sheet_display(sheet, ("R13",), "seeds_coverage_by_seed.csv", key, c)
               for c in ("n", "covered", "coverage")]
        check(got == [str(n), str(k), percent + "%"], f"fig07: n, covered and coverage equal the reference table {got}")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(d["rank"], d.lo_f, d.hi_f, color=C_NEUTRAL, alpha=0.30, lw=0, zorder=1,
                    label=f"{level:.0f}% conformal band")
    ax.plot(d["rank"], d.y_pred_f, color=C_B, lw=1.5, zorder=2, label=f"prediction (Arm B, {algorithm})")
    ins, outs = d[d.inside_band], d[~d.inside_band]
    ax.scatter(ins["rank"], ins.y_true_f, s=22, marker="o", color=C_INSIDE, edgecolors="none",
               zorder=4, label="measured, inside the band")
    ax.scatter(outs["rank"], outs.y_true_f, s=24, marker="x", color=C_OUTSIDE, linewidths=0.9,
               zorder=3, label="measured, outside the band")
    ax.set_xlim(-2, n + 3)
    ax.set_xlabel(f"Headline records of the ratio-space release, ordered by prediction (n = {n})")
    ax.set_ylabel(r"$f_c$ (MPa)")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    clean(ax, "both")
    fig.suptitle("Frozen Arm B model on the headline set of the ratio-space release",
                 y=1.01, fontsize=11)
    save(fig, out, FIG7, d[["rank", "row_id", "fa_band", "y_true", "y_pred", "lo", "hi", "inside_band"]])
    return f"{n} records, {k} inside the band, {n - k} outside"


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run folder (read only)")
    ap.add_argument("--out", required=True, help="output folder for the figures and source CSVs")
    ap.add_argument("--log", help="path of FIG_LOG.csv (default: in the output folder)")
    ap.add_argument("--sheet", help="optional reference table of the printed values: adds the comparison with its rows")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    assert (run / "run_config.json").is_file(), f"not a run folder: {run}"
    assert out.resolve() != run.resolve() and run.resolve() not in out.resolve().parents, \
        "the output folder must lie outside the run folder"
    out.mkdir(parents=True, exist_ok=True)
    sheet = None
    if args.sheet:
        with open(args.sheet, encoding="utf-8-sig", newline="") as fh:
            sheet = list(csv.DictReader(fh))
    matplotlib.rcdefaults()
    plt.rcParams.update(RC)
    print(f"python {sys.version.split()[0]}, matplotlib {matplotlib.__version__}, "
          f"pandas {pd.__version__}, numpy {np.__version__}")
    done = [(FIG2, fig02_leaderboard(run, out, sheet)), (FIG5, fig05_parity(run, out, sheet)),
            (FIG7, fig07_crossdataset(run, out, sheet))]

    listed = dict(reversed(line.split(maxsplit=1)) for line in
                  (run / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    names = sorted({n for used in USED.values() for n in used})
    hashes = {n: sha256(run / n) for n in names}
    check(all(listed.get(n) == hashes[n] for n in names),
          f"{len(names)} input files equal the SHA-256 list of the run folder (SHA256SUMS.txt)")
    log = Path(args.log) if args.log else out / "FIG_LOG.csv"
    with open(log, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["figure_file", "figure_sha256", "input_file", "input_sha256", "rows_used"])
        for pdf_name, _ in done:
            for name, rows in USED[pdf_name].items():
                w.writerow([pdf_name, sha256(out / pdf_name), name, hashes[name], rows])
    for pdf_name, text in done:
        print(f"{pdf_name}  sha256 {sha256(out / pdf_name)}  {text}")
    print(f"{len(CHECKS)} checks, all passed; log: {log}")


if __name__ == "__main__":
    main()
