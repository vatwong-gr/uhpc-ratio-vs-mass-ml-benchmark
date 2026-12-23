"""ml04_stats_paired.py - the paired difference between Arm A and Arm B per fold and seed.

    python -I -X utf8 -B analysis/ml04_stats_paired.py --run <run folder> --out <new output folder> [options]

Sign: Arm B minus Arm A by default (--difference A-B turns it); every column that holds a difference
carries the sign in its name. No test statistic and no p-value is computed.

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

A, B = C.ARMS
MAIN = "main"                # stands for the seed in the single main run, whose files have no seed
NEED = ["target", "algorithm", "split_mode", "size_config", "outer_fold", "n_test", "status", "R2",
        "RMSE", "MAE", "arm"]
FOLD_NEED = ["target", "split_mode", "row_id", "outer_fold"]
PRED_NEED = ["target", "split_mode", "algorithm", "outer_fold", "row_id", "arm"]
IDENT = ["target", "algorithm", "split_mode", "size_config"]
NOTHING = "no paired difference is computed"
# what the interval of paired_over_repeats.csv is: written into that table (column interval) and the record
INTERVAL = "Eq. S10.1 applied to the paired fold differences (Bouckaert and Frank, Section 3.3)"
NO_INTERVAL = "none (the interval is given for R2 only)"
TABLES = ["paired_fold_check.csv", "paired_run_record.csv", "paired_by_fold.csv", "paired_by_seed.csv",
          "paired_over_repeats.csv", "paired_gap_by_seed.csv", "paired_gap_over_repeats.csv",
          "paired_main_by_fold.csv", "paired_main_summary.csv"]     # every table this script may write


def seed_of(r):
    s = (r.get("seed") or "").strip()
    return C.to_int(s) if s else MAIN


def cell_of(r):
    return (seed_of(r), r["target"], r["split_mode"])


def fold_tables(rows, name):
    """P1. ({(seed, target, split mode): {row_id: fold}}, {the same key: {fold: set of rows}})."""
    tables, sets = {}, {}
    for r in rows:
        key, fold = cell_of(r), C.to_int(r["outer_fold"])
        table = tables.setdefault(key, {})
        if r["row_id"] in table:
            C.stop(f"P1: {name}: row {r['row_id']} has two fold entries for seed {key[0]}, {key[1]}, "
                   f"{key[2]} split: the file holds more than one fold table there, so the arms "
                   f"may not share their folds; {NOTHING}")
        table[r["row_id"]] = fold
        sets.setdefault(key, {}).setdefault(fold, set()).add(r["row_id"])
    return tables, sets


def check_n_test(metrics, sets, name):
    """P2. n_test of every fold of the metrics against the number of rows of the fold table."""
    checked = {}
    for r in metrics:
        key, fold = cell_of(r), C.to_int(r["outer_fold"])
        if key not in sets:
            C.stop(f"P2: the metrics hold seed {key[0]}, {key[1]}, {key[2]} split, and {name} does "
                   f"not; {NOTHING}")
        if C.to_int(r["n_test"]) != len(sets[key].get(fold, ())):
            C.stop(f"P2: fold {fold} of seed {key[0]}, {key[1]}, {key[2]} split holds "
                   f"{len(sets[key].get(fold, ()))} rows in {name} and n_test {r['n_test']} in the "
                   f"metrics ({r['arm']}, {r['algorithm']}); {NOTHING}")
        checked[key] = checked.get(key, 0) + 1
    return checked


def check_predictions(stream, tables, sets, metrics, wanted, name):
    """P3. The predicted rows of every arm, algorithm and fold against the fold table."""
    seen = {}
    for r in stream:
        if not wanted(r):
            continue
        key, fold = cell_of(r), C.to_int(r["outer_fold"])
        rows = seen.setdefault((r["arm"], r["algorithm"]) + key + (fold,), set())
        in_table = tables.get(key, {}).get(r["row_id"])
        if r["row_id"] in rows or in_table != fold:
            why = "is predicted twice" if r["row_id"] in rows else f"is in fold {in_table} of the fold table"
            C.stop(f"P3: {name}: row {r['row_id']}, predicted in fold {fold} by {r['arm']}, "
                   f"{r['algorithm']}, seed {key[0]}, {key[1]}, {key[2]} split, {why}: the folds of "
                   f"the two arms are not shown to hold the same rows; {NOTHING}")
        rows.add(r["row_id"])
    checked = {}
    for r in metrics:
        if r["status"] != "OK":
            continue
        key, fold = cell_of(r), C.to_int(r["outer_fold"])
        got = seen.get((r["arm"], r["algorithm"]) + key + (fold,), set())
        if got != sets[key][fold]:
            C.stop(f"P3: {name}: {r['arm']}, {r['algorithm']}, seed {key[0]}, {key[1]}, {key[2]} "
                   f"split, fold {fold}: {len(sets[key][fold] - got)} of the {len(sets[key][fold])} "
                   f"rows of the fold are not among its predictions: the row sets of the two arms "
                   f"are not shown to be equal; {NOTHING}")
        checked[key, r["arm"]] = checked.get((key, r["arm"]), 0) + 1
    return checked


def pairing(job, part, metrics, folds_name, preds_name, wanted):
    """P1 to P3 for one part (the repeats, or one target of the main run); rows of the check table."""
    seed = ["seed"] if part == "repeats" else []
    tables, sets = fold_tables(job.rows(folds_name, FOLD_NEED + seed), folds_name)
    n_test = check_n_test(metrics, sets, folds_name)
    preds = check_predictions(job.stream(preds_name, PRED_NEED + seed), tables, sets, metrics, wanted, preds_name)
    out = []
    for key in sorted(n_test):
        cells = {arm: preds.get((key, arm), 0) for arm in C.ARMS}   # folds with status OK, per arm
        out.append({"part": part, "seed": key[0], "target": key[1], "split_mode": key[2],
                    "rows": len(tables[key]), "folds": len(sets[key]), "n_test_cells_equal": n_test[key],
                    f"prediction_cells_equal_{A}": cells[A], f"prediction_cells_equal_{B}": cells[B],
                    "verdict": ("the folds hold the same rows in both arms" if cells[A] and cells[B]
                                else "one arm has no fold with status OK here: nothing to pair")})
    return out


def both_arms(rows, wanted, cell, what, problems, skipped=None):
    combos, order = C.grouped(rows, lambda r: tuple(r[c] for c in IDENT))
    out = {}
    for key in order:
        cells = {}
        for arm in C.ARMS:
            sub = [r for r in combos[key] if r["arm"] == arm]
            why = C.incomplete(sub, wanted, cell)
            if why:
                problems.append(f"{what} {'/'.join(key)}/{arm}: {why}")
                if skipped is not None:
                    skipped.add(key)
            else:
                cells[arm] = {cell(r): r for r in sub}
        if len(cells) == 2:
            out[key] = cells
    return out


def repeats(rows, k, seeds, n2n1, first, second, tag):
    """Differences per fold and per seed, over the repeats, and the gap difference."""
    r_count = len(seeds)
    df = k * r_count - 1
    tq = C.t_quantile(df)                              # t(0.975, k r - 1)
    factor = C.corrected_factor(k, r_count, n2n1)
    order = [(s, f) for s in seeds for f in range(k)]
    problems, by_fold, by_seed, over, rep_r2 = [], [], [], [], {}
    done = both_arms(rows, set(order), lambda r: (C.to_int(r["seed"]), C.to_int(r["outer_fold"])),
                     "repeats", problems)
    for key, cells in done.items():
        ident = dict(zip(IDENT, key))
        d = {m: {c: Decimal(cells[first][c][m]) - Decimal(cells[second][c][m]) for c in order} for m in C.METRICS}
        for s, f in order:
            row = {**ident, "seed": s, "outer_fold": f, "n_test": cells[A][(s, f)]["n_test"]}
            for m in C.METRICS:
                row.update({f"{m}_{A}": Decimal(cells[A][(s, f)][m]), f"{m}_{B}": Decimal(cells[B][(s, f)][m]),
                            f"d_{m}_{tag}": d[m][(s, f)]})
            by_fold.append(row)
        rep = {m: [C.mean([d[m][(s, f)] for f in range(k)]) for s in seeds] for m in C.METRICS}
        for i, s in enumerate(seeds):
            by_seed.append({**ident, "seed": s, **{f"mean_d_{m}_{tag}": rep[m][i] for m in C.METRICS}})
        # mean R2 of each arm per seed, for the gap difference (run_r2_part5_4.py:76)
        rep_r2[key] = {arm: [C.mean([Decimal(cells[arm][(s, f)]["R2"]) for f in range(k)]) for s in seeds]
                       for arm in C.ARMS}
        for m in C.METRICS:
            values = [d[m][c] for c in order]
            rec = {**ident, "metric": m, "n_differences": len(values), "n_repeats": r_count,
                   f"mean_d_{tag}": C.mean(values),
                   f"sd_rep_d_{tag}": C.sample_sd(rep[m]),          # SD of the r per-repeat means
                   f"var_kr_d_{tag}": C.sample_var(values),         # variance of the k*r differences
                   "identity": C.mean([Decimal(cells[first][c][m]) for c in order])
                   - C.mean([Decimal(cells[second][c][m]) for c in order]),
                   "interval": INTERVAL if m == "R2" else NO_INTERVAL}
            if m == "R2":
                var_c = factor * rec[f"var_kr_d_{tag}"]
                half = tq * var_c.sqrt()
                lo, hi = rec[f"mean_d_{tag}"] - half, rec[f"mean_d_{tag}"] + half
                rec.update({f"var_corr_d_{tag}": var_c, "t_0975": tq, "df": df, f"ci_low_{tag}": lo,
                            f"ci_high_{tag}": hi, "ci_includes_zero": "yes" if lo <= 0 <= hi else "no"})
            over.append(rec)
    gaps, gap_over = [], []
    for (target, algorithm, split, size), group in rep_r2.items():
        random = rep_r2.get((target, algorithm, "random", size))
        if split != "group" or random is None:
            continue
        ident = {"target": target, "algorithm": algorithm, "size_config": size}
        gap = {arm: [random[arm][i] - group[arm][i] for i in range(r_count)] for arm in C.ARMS}   # run_r2_part5_4.py:77
        diff = [gap[first][i] - gap[second][i] for i in range(r_count)]
        for i, s in enumerate(seeds):
            gaps.append({**ident, "seed": s, f"gap_{A}": gap[A][i], f"gap_{B}": gap[B][i],
                         f"gap_diff_{tag}": diff[i]})
        gap_over.append({**ident, f"gap_diff_mean_{tag}": C.mean(diff),                   # run_r2_part5_4.py:78
                         f"gap_diff_sd_rep_{tag}": C.sample_sd(diff), f"gap_diff_min_{tag}": min(diff),
                         f"gap_diff_max_{tag}": max(diff), "gap_diff_count": len(diff)})
    return by_fold, by_seed, over, gaps, gap_over, problems


def main_run(rows, k, first, second, tag):
    """The single main run: the k paired fold differences, their mean and their sample SD.
    Returns (rows per fold, summary rows, problems, the keys skipped as incomplete in an arm)."""
    problems, by_fold, summary, skipped = [], [], [], set()
    done = both_arms(rows, set(range(k)), lambda r: C.to_int(r["outer_fold"]), "main run", problems, skipped)
    for key, cells in done.items():
        ident = dict(zip(IDENT, key))
        d = {m: [Decimal(cells[first][f][m]) - Decimal(cells[second][f][m]) for f in range(k)] for m in C.METRICS}
        for f in range(k):
            row = {**ident, "outer_fold": f, "n_test": cells[A][f]["n_test"]}
            for m in C.METRICS:
                row.update({f"{m}_{A}": Decimal(cells[A][f][m]), f"{m}_{B}": Decimal(cells[B][f][m]),
                            f"d_{m}_{tag}": d[m][f]})
            by_fold.append(row)
        for m in C.METRICS:                            # mean and sample SD over the folds: evaluate.py:243-245
            summary.append({**ident, "metric": m, "n_folds": k, f"mean_d_{tag}": C.mean(d[m]),
                            f"sd_folds_d_{tag}": C.sample_sd(d[m])})
    return by_fold, summary, problems, skipped


def run_record(job, metrics_all):
    """The run's own record of its fold comparison (ml04_repeats.pairing_check), passed through."""
    if not job.has("run_config.json"):
        return [{"entry": "ml04_repeats.pairing_check", "value": "run_config.json is not in the run folder"}]
    record = job.json("run_config.json").get("ml04_repeats", {}).get("pairing_check")
    if not isinstance(record, dict):
        return [{"entry": "ml04_repeats.pairing_check", "value": "not found in run_config.json"}]
    if record.get("all_equal") is not True:
        C.stop(f"run_config.json: ml04_repeats.pairing_check does not say all_equal true: {record}; {NOTHING}")
    if "fold_tables_compared" in record:
        # one fold table per call of the benchmark: seed x arm x target x split mode x algorithm
        calls = len({(r["seed"], r["arm"], r["target"], r["split_mode"], r["algorithm"]) for r in metrics_all})
        job.compare("fold tables the run compared = benchmark calls in the metrics file", "run_config.json",
                    "ml04_repeats.pairing_check.fold_tables_compared",
                    [(str(calls), str(record["fold_tables_compared"]))], exact=True)
    return [{"entry": f"ml04_repeats.pairing_check.{k}", "value": v} for k, v in record.items()]


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--difference", choices=["B-A", "A-B"], default="B-A",
                    help="sign of every difference between the arms (default B-A: Arm B minus Arm A)")
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", default=["42-51"])
    ap.add_argument("--n2n1", default="0.25")
    ap.add_argument("--algorithms", default="")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-repeats", action="store_true")
    ap.add_argument("--r2-places", type=int, default=3)
    ap.add_argument("--err-places", type=int, default=1)
    a = ap.parse_args()
    job = C.Job(__file__, a, "paired", TABLES)
    seeds = C.parse_seeds(a.seeds)
    if a.k * len(seeds) < 2:
        C.stop("k times the number of seeds must be at least 2")
    algorithms = set(x for x in a.algorithms.split(",") if x) or None
    first, second = (A, B) if a.difference == "A-B" else (B, A)
    tag = "A_minus_B" if a.difference == "A-B" else "B_minus_A"
    keep = lambda r: r["target"] in a.targets and (not algorithms or r["algorithm"] in algorithms)
    places = lambda m: a.r2_places if m == "R2" else a.err_places
    per_arm = [c for m in C.METRICS for c in (f"{m}_{A}", f"{m}_{B}", f"d_{m}_{tag}")]
    check, problems, main_rows = [], [], {}

    # ---- the pairing check of every part, before any statistic is computed or written
    if not a.skip_repeats:
        everything = job.rows("repeats_cv_metrics.csv", NEED + ["seed"])
        kept = [r for r in everything if keep(r)]
        rows = [r for r in kept if C.to_int(r["seed"]) in seeds]
        if {r["arm"] for r in kept} - set(C.ARMS):
            C.stop(f"repeats_cv_metrics.csv holds arms other than {C.ARMS}")
        check += pairing(job, "repeats", rows, "repeats_fold_assignments.csv", "repeats_cv_predictions.csv",
                         lambda r: keep(r) and C.to_int(r["seed"]) in seeds)
        record = run_record(job, everything)
    if not a.skip_main:
        for target in a.targets:
            main_rows[target] = []
            for letter in "AB":
                main_rows[target] += [r for r in job.rows(f"arm{letter}_cv_metrics_{target}.csv", NEED) if keep(r)]
            check += pairing(job, "main run", main_rows[target], f"fold_assignments_{target}.csv",
                             f"cv_predictions_{target}.csv", keep)
    job.write("paired_fold_check.csv", ["part", "seed", "target", "split_mode", "rows", "folds",
                                        "n_test_cells_equal", f"prediction_cells_equal_{A}",
                                        f"prediction_cells_equal_{B}", "verdict"], check)

    # ---- the statistics
    if not a.skip_repeats:
        job.write("paired_run_record.csv", ["entry", "value"], record)
        job.notes["interval of paired_over_repeats.csv"] = (
            f"{INTERVAL}; R2 only; not a formula of the companion study's code or Supplementary; no test statistic "
            "and no p-value is computed")
        by_fold, by_seed, over, gaps, gap_over, problems = repeats(kept, a.k, seeds, a.n2n1, first, second, tag)
        shown = [f"mean_d_{tag}", f"sd_rep_d_{tag}", f"ci_low_{tag}", f"ci_high_{tag}"]
        for rec in over:
            rec.update(C.rounded(rec, [(name, places(rec["metric"])) for name in shown]))
        gap_shown = [f"gap_diff_{s}_{tag}" for s in ("mean", "sd_rep", "min", "max")]
        for rec in gap_over:
            rec.update(C.rounded(rec, [(name, a.r2_places) for name in gap_shown]))
        job.write("paired_by_fold.csv", IDENT + ["seed", "outer_fold", "n_test"] + per_arm, by_fold)
        job.write("paired_by_seed.csv", IDENT + ["seed"] + [f"mean_d_{m}_{tag}" for m in C.METRICS], by_seed)
        job.write("paired_over_repeats.csv",
                  IDENT + ["metric", "n_differences", "n_repeats", f"mean_d_{tag}", f"sd_rep_d_{tag}",
                           f"var_kr_d_{tag}", f"var_corr_d_{tag}", "t_0975", "df", f"ci_low_{tag}",
                           f"ci_high_{tag}", "ci_includes_zero", "interval"]
                  + ["disp_" + n for n in shown] + ["ties"], over)
        gap_ident = ["target", "algorithm", "size_config"]
        job.write("paired_gap_by_seed.csv", gap_ident + ["seed", f"gap_{A}", f"gap_{B}", f"gap_diff_{tag}"], gaps)
        job.write("paired_gap_over_repeats.csv", gap_ident + gap_shown + ["gap_diff_count"]
                  + ["disp_" + n for n in gap_shown] + ["ties"], gap_over)
        if over:
            job.compare(f"identity: mean difference = mean of {first} - mean of {second}", "(own identity)",
                        f"mean_d_{tag}", [(rec[f"mean_d_{tag}"], rec["identity"]) for rec in over])

    if not a.skip_main:
        by_fold, summary, skipped = [], [], set()     # skipped: (target, algorithm, split mode, size_config)
        turn = -1 if tag == "A_minus_B" else 1
        turned = "sign turned to " if turn < 0 else ""
        for target in a.targets:
            folds, part, more, gone = main_run(main_rows[target], a.k, first, second, tag)
            by_fold, summary, problems, skipped = by_fold + folds, summary + part, problems + more, skipped | gone
            name = f"representation_compare_{target}.csv"
            theirs = job.rows(name, ["algorithm", "R2_delta_BminusA"], required=False)
            if theirs is not None:
                mine = {r["algorithm"]: {"as_B_minus_A": turn * r[f"mean_d_{tag}"]} for r in part
                        if r["metric"] == "R2" and r["split_mode"] == "group"}
                C.compare_tables(job, f"main run, group split, {target}: mean paired R2 difference "
                                 f"({turned}B minus A)", name, mine,
                                 C.keyed([t for t in theirs if not algorithms or t["algorithm"] in algorithms],
                                         lambda t: t["algorithm"]), [("as_B_minus_A", "R2_delta_BminusA")],
                                 incomplete=lambda alg, target=target: any(
                                     s[:3] == (target, alg, "group") for s in skipped))
        name = "figures/fig04_paired_difference_source.csv"
        theirs = job.rows(name, ["target", "algorithm", "delta_R2", "delta_sd"], required=False)
        if theirs is not None:
            mine = {(r["target"], r["algorithm"]): {"as_B_minus_A": turn * r[f"mean_d_{tag}"],
                                                     "sd_folds": r[f"sd_folds_d_{tag}"]}
                    for r in summary if r["metric"] == "R2" and r["split_mode"] == "group"}
            C.compare_tables(job, f"main run, group split: mean ({turned}B minus A) and fold SD of the "
                             "paired R2 difference", name, mine,
                             C.keyed([t for t in theirs if keep(t)], lambda t: (t["target"], t["algorithm"])),
                             [("as_B_minus_A", "delta_R2"), ("sd_folds", "delta_sd")],
                             incomplete=lambda key: any(s[:3] == key + ("group",) for s in skipped))
        shown = [f"mean_d_{tag}", f"sd_folds_d_{tag}"]
        for rec in summary:
            rec.update(C.rounded(rec, [(name, places(rec["metric"])) for name in shown]))
        job.write("paired_main_by_fold.csv", IDENT + ["outer_fold", "n_test"] + per_arm, by_fold)
        job.write("paired_main_summary.csv", IDENT + ["metric", "n_folds"] + shown
                  + ["disp_" + n for n in shown] + ["ties"], summary)

    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
