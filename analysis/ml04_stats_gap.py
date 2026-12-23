"""ml04_stats_gap.py - the optimism gap (random split minus group split) by seed and over repeats, with its interval.

    python -I -X utf8 -B analysis/ml04_stats_gap.py --run <run folder> --out <new output folder> [options]

Tables: gap_by_seed.csv, gap_over_repeats.csv, gap_main_run.csv, gap_match.csv, gap_record.json.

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
CI_COLS = ["n_folds_group", "n_folds_random", "group_R2_mean", "group_R2_sd_rep", "random_R2_mean",
           "random_R2_sd_rep", "group_RMSE_mean", "group_RMSE_sd_rep", "group_MAE_mean",
           "group_MAE_sd_rep", "gap", "gap_sd_rep", "var_corr_group", "var_corr_random", "t_0975",
           "df", "ci_low", "ci_high", "ci_includes_zero"]
TABLE_COLS = ["gap_mean", "gap_std", "gap_min", "gap_max", "gap_count"]        # run_r2_part5_4.py:78
MAIN_PART = "main run, seed 42, group folds not shuffled: not the seed-42 member of the repeats"
TABLES = ["gap_by_seed.csv", "gap_over_repeats.csv", "gap_main_run.csv"]     # every table this script may write


def display_spec(r2, err):
    return [("group_R2_mean", r2), ("group_R2_sd_rep", r2), ("random_R2_mean", r2),
            ("random_R2_sd_rep", r2), ("group_RMSE_mean", err), ("group_RMSE_sd_rep", err),
            ("group_MAE_mean", err), ("group_MAE_sd_rep", err), ("gap", r2), ("gap_sd_rep", r2),
            ("ci_low", r2), ("ci_high", r2)]


def with_keys(rows, algorithms):
    out = []
    for r in rows:
        if algorithms and r["algorithm"] not in algorithms:
            continue
        r.setdefault("arm", "")
        r.setdefault("size_config", "")
        out.append(r)
    return out


def repeats(rows, k, seeds, n2n1):
    """Gap by seed and over the repeats. Returns (by-seed rows, over-repeats rows, problems)."""
    r_count = len(seeds)
    kr, df = k * r_count, k * r_count - 1
    tq = C.t_quantile(df)
    factor = C.corrected_factor(k, r_count, n2n1)
    wanted = {(s, f) for s in seeds for f in range(k)}
    combos, order = C.grouped(rows, lambda r: (r["arm"], r["target"], r["algorithm"], r["size_config"]))
    by_seed, over, problems = [], [], []
    for key in order:
        scores, rep, complete = {}, {}, True
        for split in C.SPLITS:
            sub = [r for r in combos[key] if r["split_mode"] == split]
            why = C.incomplete(sub, wanted, lambda r: (C.to_int(r["seed"]), C.to_int(r["outer_fold"])))
            if why:
                problems.append(f"repeats {'/'.join(key)}/{split}: {why}")
                complete = False
                continue
            scores[split] = {m: [Decimal(r[m]) for r in sub] for m in C.METRICS}
            rep[split] = {m: [C.mean([Decimal(r[m]) for r in sub if C.to_int(r["seed"]) == s])
                              for s in seeds] for m in C.METRICS}
        if not complete:
            continue
        ident = dict(zip(("arm", "target", "algorithm", "size_config"), key))
        g_mean = C.mean(scores["group"]["R2"])
        r_mean = C.mean(scores["random"]["R2"])
        gap = r_mean - g_mean
        per_rep = [a - b for a, b in zip(rep["random"]["R2"], rep["group"]["R2"])]
        kr_g, kr_r = C.sample_var(scores["group"]["R2"]), C.sample_var(scores["random"]["R2"])
        var_g = factor * kr_g
        var_r = factor * kr_r
        half = tq * (var_g + var_r).sqrt()
        lo, hi = gap - half, gap + half
        for i, s in enumerate(seeds):                                            # run_r2_part5_4.py:76-77
            by_seed.append({**ident, "seed": s, "group_R2_mean": rep["group"]["R2"][i],
                            "random_R2_mean": rep["random"]["R2"][i], "gap": per_rep[i]})
        over.append({
            **ident,
            # gap_table, run_r2_part5_4.py:78: mean, std (ddof 1), min, max, count of the per-seed gaps
            "gap_mean": C.mean(per_rep), "gap_std": C.sample_sd(per_rep), "gap_min": min(per_rep),
            "gap_max": max(per_rep), "gap_count": len(per_rep),
            "n_folds_group": len(scores["group"]["R2"]), "n_folds_random": len(scores["random"]["R2"]),
            "group_R2_mean": g_mean, "group_R2_sd_rep": C.sample_sd(rep["group"]["R2"]),
            "random_R2_mean": r_mean, "random_R2_sd_rep": C.sample_sd(rep["random"]["R2"]),
            "group_RMSE_mean": C.mean(scores["group"]["RMSE"]),
            "group_RMSE_sd_rep": C.sample_sd(rep["group"]["RMSE"]),
            "group_MAE_mean": C.mean(scores["group"]["MAE"]),
            "group_MAE_sd_rep": C.sample_sd(rep["group"]["MAE"]),
            "gap": gap, "gap_sd_rep": C.sample_sd(per_rep),
            "var_corr_group": var_g, "var_corr_random": var_r, "t_0975": tq, "df": df,
            "ci_low": lo, "ci_high": hi, "ci_includes_zero": "yes" if lo <= 0 <= hi else "no",
            "var_kr_group": kr_g, "var_kr_random": kr_r})
    problems += C.one_arm_only({(r["arm"], r["target"], r["algorithm"], r["size_config"]) for r in over},
                               "repeats")
    return by_seed, over, problems


def main_run(rows, k):
    """Gap of the single main run per arm, target, algorithm and size_config. Returns (rows,
    problems, the keys skipped because a split mode is incomplete or the arm is absent)."""
    wanted = set(range(k))
    combos, order = C.grouped(rows, lambda r: (r["arm"], r["target"], r["algorithm"], r["size_config"]))
    out, problems, skipped = [], [], set()
    for key in order:
        means = {}
        for split in C.SPLITS:
            sub = [r for r in combos[key] if r["split_mode"] == split]
            why = C.incomplete(sub, wanted, lambda r: C.to_int(r["outer_fold"]))
            if why:
                problems.append(f"main run {'/'.join(key)}/{split}: {why}")
                skipped.add(key)
            else:
                means[split] = C.mean([Decimal(r["R2"]) for r in sub])           # evaluate.py:244
        if len(means) == 2:
            out.append({"part": MAIN_PART, **dict(zip(("arm", "target", "algorithm", "size_config"), key)),
                        "group_R2_mean": means["group"], "random_R2_mean": means["random"],
                        "gap": means["random"] - means["group"]})                # run_r2_part5_4.py:77
    problems += C.one_arm_only({(r["arm"], r["target"], r["algorithm"], r["size_config"]) for r in out},
                               "main run", skipped)
    return out, problems, skipped


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", default=["42-51"])
    ap.add_argument("--n2n1", default="0.25")
    ap.add_argument("--algorithms", default="")
    ap.add_argument("--repeats-file", default="repeats_cv_metrics.csv")
    ap.add_argument("--skip-main", action="store_true", help="leave out the gap of the main run")
    ap.add_argument("--r2-places", type=int, default=3)
    ap.add_argument("--err-places", type=int, default=1)
    a = ap.parse_args()
    job = C.Job(__file__, a, "gap", TABLES)
    seeds = C.parse_seeds(a.seeds)
    if a.k * len(seeds) < 2:
        C.stop("k times the number of seeds must be at least 2")
    algorithms = set(x for x in a.algorithms.split(",") if x) or None

    rows = with_keys(job.rows(a.repeats_file, NEED + ["seed"]), algorithms)
    by_seed, over, problems = repeats(rows, a.k, seeds, a.n2n1)
    spec = display_spec(a.r2_places, a.err_places)
    for row in over:
        row.update(C.rounded(row, spec))
        extra = C.rounded(row, [("gap_min", a.r2_places), ("gap_max", a.r2_places)])
        row.update({"disp_gap_min": extra["disp_gap_min"], "disp_gap_max": extra["disp_gap_max"],
                    "ties_min_max": extra["ties"]})
    ident = ["arm", "target", "algorithm", "size_config"]
    job.write("gap_by_seed.csv", ident + ["seed", "group_R2_mean", "random_R2_mean", "gap"], by_seed)
    job.write("gap_over_repeats.csv",
              ident + TABLE_COLS + CI_COLS + ["var_kr_group", "var_kr_random"]
              + ["disp_" + name for name, _ in spec] + ["ties"]
              + ["disp_gap_min", "disp_gap_max", "ties_min_max"], over)

    if not a.skip_main:
        main_rows = []
        for target in a.targets:
            for letter in "AB":
                main_rows += with_keys(job.rows(f"arm{letter}_cv_metrics_{target}.csv", NEED + ["arm"]),
                                       algorithms)
        gaps, main_problems, skipped = main_run(main_rows, a.k)
        problems += main_problems
        job.write("gap_main_run.csv", ["part"] + ident + ["group_R2_mean", "random_R2_mean", "gap"], gaps)
        name = "figures/fig_optimism_gap_source.csv"
        theirs = job.rows(name, ["target", "algorithm", "gap_mass", "gap_ratio"], required=False)
        if theirs is not None:
            mine = {}
            for g in gaps:
                col = {"A_mass": "gap_mass", "B_ratio": "gap_ratio"}.get(g["arm"])
                if col:
                    mine.setdefault((g["target"], g["algorithm"]), {})[col] = g["gap"]
            theirs = C.keyed([t for t in theirs if t["target"] in a.targets
                              and (not algorithms or t["algorithm"] in algorithms)],
                             lambda t: (t["target"], t["algorithm"]))
            for arm, col in (("A_mass", "gap_mass"), ("B_ratio", "gap_ratio")):
                # one line per arm: the keys recomputed are the targets and algorithms with a gap of this arm
                C.compare_tables(job, "gap of the main run", name,
                                 {key: g for key, g in mine.items() if col in g}, theirs, [(col, col)],
                                 incomplete=lambda key, arm=arm: any(s[:3] == (arm,) + key for s in skipped))
    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
