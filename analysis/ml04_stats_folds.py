"""ml04_stats_folds.py - means and standard deviations over folds and repeats, per arm and target.

    python -I -X utf8 -B analysis/ml04_stats_folds.py --run <run folder> --out <new output folder> [options]

Tables: folds_main_summary.csv, folds_main_arms.csv, folds_repeats_by_seed.csv,
folds_repeats_over_repeats.csv, folds_match.csv, folds_record.json.

The script reads CSV and JSON files of the run folder and nothing else; no model is fitted. --run is only read;
--out receives every table, must be a new folder for the script and must not lie inside a run folder.
Formulas, columns and exit statuses: README, section "Statistics computed from the run files".
"""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # the shared module lies beside this file
import ml04_stats_common as C                         # noqa: E402

NEED = ["target", "algorithm", "split_mode", "outer_fold", "status", "R2", "RMSE", "MAE"]
IDENT = ["arm", "target", "algorithm", "split_mode", "size_config"]
STATS = [f"{m}_{s}" for m in C.METRICS for s in ("mean", "sd_folds")]
THEIR_STATS = [(f"{m}_{s}", f"{m}_{t}") for m in C.METRICS for s, t in (("mean", "mean"), ("sd_folds", "sd"))]
COMPARE = ["R2_mean_massA", "R2_sd_massA", "RMSE_mean_massA", "MAE_mean_massA", "R2_mean_ratioB",
           "R2_sd_ratioB", "RMSE_mean_ratioB", "MAE_mean_ratioB", "R2_delta_BminusA"]
TABLES = ["folds_main_summary.csv", "folds_main_arms.csv", "folds_repeats_by_seed.csv",
          "folds_repeats_over_repeats.csv"]                 # every table this script may write


def with_keys(rows, algorithms):
    """Rows with the key columns filled (an absent arm or size_config is an empty text)."""
    out = []
    for r in rows:
        if algorithms and r["algorithm"] not in algorithms:
            continue
        r.setdefault("arm", "")
        r.setdefault("size_config", "")
        out.append(r)
    return out


def fold_stats(sub):
    """Mean and sample SD (ddof 1) over the folds given, for each metric (evaluate.py:243-245)."""
    out = {"n_folds": len(sub)}
    for m in C.METRICS:
        values = [Decimal(r[m]) for r in sub]
        out[f"{m}_mean"] = C.mean(values)                    # evaluate.py:244
        out[f"{m}_sd_folds"] = C.sample_sd(values)           # evaluate.py:245 (none for one fold)
    return out


def places(r2, err, suffixes):
    return [(f"{m}_{s}", r2 if m == "R2" else err) for m in C.METRICS for s in suffixes]


def main_run(rows, k):
    """Main run: per arm, target, algorithm, split mode and size_config over the k folds.
    Returns (rows, problems, the keys skipped as incomplete or absent in one arm)."""
    wanted = set(range(k))
    combos, order = C.grouped(rows, lambda r: tuple(r[c] for c in IDENT))
    out, problems, skipped = [], [], set()
    for key in order:
        why = C.incomplete(combos[key], wanted, lambda r: C.to_int(r["outer_fold"]))
        if why:
            problems.append(f"main run {'/'.join(key)}: {why}")
            skipped.add(key)
            continue
        out.append({**dict(zip(IDENT, key)), **fold_stats(combos[key])})
    problems += C.one_arm_only({tuple(r[c] for c in IDENT) for r in out}, "main run", skipped)
    return out, problems, skipped


def arms_side_by_side(summary):
    cell = {(r["arm"], r["target"], r["algorithm"]): r for r in summary if r["split_mode"] == "group"}
    out = []
    for (arm, target, algorithm), a in cell.items():
        b = cell.get(("B_ratio", target, algorithm))
        if arm != "A_mass" or b is None:
            continue
        out.append({"target": target, "algorithm": algorithm,
                    "R2_mean_massA": a["R2_mean"], "R2_sd_massA": a["R2_sd_folds"],
                    "RMSE_mean_massA": a["RMSE_mean"], "MAE_mean_massA": a["MAE_mean"],
                    "R2_mean_ratioB": b["R2_mean"], "R2_sd_ratioB": b["R2_sd_folds"],
                    "RMSE_mean_ratioB": b["RMSE_mean"], "MAE_mean_ratioB": b["MAE_mean"],
                    "R2_delta_BminusA": b["R2_mean"] - a["R2_mean"]})           # run_ml04.compare_arms
    return out


def repeats(rows, k, seeds):
    """Repeated benchmark: per seed, and over the repeats. Returns (rows per seed, rows over the
    repeats, problems, the keys skipped as incomplete or absent in one arm)."""
    wanted = {(s, f) for s in seeds for f in range(k)}
    combos, order = C.grouped(rows, lambda r: tuple(r[c] for c in IDENT))
    by_seed, over, problems, skipped = [], [], [], set()
    for key in order:
        sub = combos[key]
        why = C.incomplete(sub, wanted, lambda r: (C.to_int(r["seed"]), C.to_int(r["outer_fold"])))
        if why:
            problems.append(f"repeats {'/'.join(key)}: {why}")
            skipped.add(key)
            continue
        ident = dict(zip(IDENT, key))
        per_seed = {s: [r for r in sub if C.to_int(r["seed"]) == s] for s in seeds}
        for s in seeds:                                                          # run_r2_part5_4.py:116-117
            by_seed.append({**ident, "seed": s, **fold_stats(per_seed[s])})
        row = {**ident, "n_scores": len(sub), "n_repeats": len(seeds)}
        for m in C.METRICS:
            row[f"{m}_mean"] = C.mean([Decimal(r[m]) for r in sub])
            rep_means = [C.mean([Decimal(r[m]) for r in per_seed[s]]) for s in seeds]
            row[f"{m}_sd_rep"] = C.sample_sd(rep_means)
        over.append(row)
    problems += C.one_arm_only({tuple(r[c] for c in IDENT) for r in over}, "repeats", skipped)
    return by_seed, over, problems, skipped


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", default=["42-51"])
    ap.add_argument("--algorithms", default="")
    ap.add_argument("--repeats-file", default="repeats_cv_metrics.csv")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-repeats", action="store_true")
    ap.add_argument("--r2-places", type=int, default=3)
    ap.add_argument("--err-places", type=int, default=1)
    a = ap.parse_args()
    job = C.Job(__file__, a, "folds", TABLES)
    seeds = C.parse_seeds(a.seeds)
    algorithms = set(x for x in a.algorithms.split(",") if x) or None
    keep = lambda rows: [r for r in rows if not algorithms or r["algorithm"] in algorithms]
    problems = []

    if not a.skip_main:
        rows = []
        for target in a.targets:
            for letter in "AB":
                rows += with_keys(job.rows(f"arm{letter}_cv_metrics_{target}.csv", NEED + ["arm"]),
                                  algorithms)
        summary, problems, skipped = main_run(rows, a.k)
        spec = places(a.r2_places, a.err_places, ("mean", "sd_folds"))
        for row in summary:
            row.update(C.rounded(row, spec))
        job.write("folds_main_summary.csv",
                  IDENT + ["n_folds"] + STATS + ["disp_" + n for n, _ in spec] + ["ties"], summary)
        side = arms_side_by_side(summary)
        job.write("folds_main_arms.csv", ["target", "algorithm"] + COMPARE, side)
        mine = {tuple(r[c] for c in IDENT): r for r in summary}
        for target in a.targets:
            for letter in "AB":
                name = f"arm{letter}_cv_summary_{target}.csv"
                theirs = job.rows(name, IDENT + ["n_folds"] + [t for _, t in THEIR_STATS], required=False)
                if theirs is None:
                    continue
                arm = C.ARMS["AB".index(letter)]
                C.compare_tables(job, f"main run, {arm}, {target}", name,
                                 {key: r for key, r in mine.items() if key[0] == arm and key[1] == target},
                                 C.keyed(keep(theirs), lambda t: tuple(t[c] for c in IDENT)),
                                 [("n_folds", "n_folds")] + THEIR_STATS, incomplete=lambda key: key in skipped)
            name = f"representation_compare_{target}.csv"
            theirs = job.rows(name, ["algorithm"] + COMPARE, required=False)
            if theirs is not None:
                C.compare_tables(job, f"arms side by side, group split, {target}", name,
                                 {r["algorithm"]: r for r in side if r["target"] == target},
                                 C.keyed(keep(theirs), lambda t: t["algorithm"]), [(c, c) for c in COMPARE],
                                 incomplete=lambda alg, target=target: any(
                                     s[0] in C.ARMS and s[1:4] == (target, alg, "group") for s in skipped))

    if not a.skip_repeats:
        rows = with_keys(job.rows(a.repeats_file, NEED + ["seed"]), algorithms)
        by_seed, over, more, skipped = repeats(rows, a.k, seeds)
        problems += more
        spec = places(a.r2_places, a.err_places, ("mean", "sd_rep"))
        for row in over:
            row.update(C.rounded(row, spec))
        job.write("folds_repeats_by_seed.csv", IDENT + ["seed", "n_folds"] + STATS, by_seed)
        job.write("folds_repeats_over_repeats.csv",
                  IDENT + ["n_scores", "n_repeats"] + [n for n, _ in spec]
                  + ["disp_" + n for n, _ in spec] + ["ties"], over)
        name = "repeats_seed42_check.csv"
        theirs = job.rows(name, ["arm", "target", "algorithm", "R2_mean"], required=False)
        if theirs is not None and 42 in seeds:
            mine = {(r["arm"], r["target"], r["algorithm"]): r for r in by_seed
                    if r["seed"] == 42 and r["split_mode"] == "random"}
            C.compare_tables(job, "repeats, seed 42, random split", name, mine,
                             C.keyed(keep(theirs), lambda t: (t["arm"], t["target"], t["algorithm"])),
                             [("R2_mean", "R2_mean")],
                             incomplete=lambda key: any(s[:4] == key + ("random",) for s in skipped))
    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
