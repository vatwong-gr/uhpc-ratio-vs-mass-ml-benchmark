"""ml04_stats_ratiokey.py - summary of the ratio-keyed sensitivity run (Arm B, group split).

    python -I -X utf8 -B analysis/ml04_stats_ratiokey.py --run <run folder> --out <new output folder> [options]

Tables: ratiokey_summary.csv, ratiokey_fold_integrity_counts.csv, ratiokey_match.csv,
ratiokey_record.json.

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

NEED = ["target", "algorithm", "split_mode", "size_config", "outer_fold", "status", "R2", "RMSE",
        "MAE", "arm"]
KEY = ["target", "algorithm", "size_config"]
ARM_B = C.ARMS[1]
TABLES = ["ratiokey_summary.csv", "ratiokey_fold_integrity_counts.csv"]     # every table this script may write


def fold_stats(rows, k, what, problems, skipped):
    """{(target, algorithm, size_config): {metric: (mean, SD)}} over the k folds of each key; an
    incomplete key is listed in problems and added to skipped."""
    wanted = set(range(k))
    groups, order = C.grouped(rows, lambda r: tuple(r[c] for c in KEY))
    out = {}
    for key in order:
        why = C.incomplete(groups[key], wanted, lambda r: C.to_int(r["outer_fold"]))
        if why:
            problems.append(f"{what} {'/'.join(key)}: {why}")
            skipped.add(key)
            continue
        out[key] = {}
        for m in C.METRICS:
            values = [Decimal(r[m]) for r in groups[key]]
            out[key][m] = (C.mean(values), C.sample_sd(values))                  # evaluate.py:244-245
    return out


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--algorithms", default="")
    ap.add_argument("--r2-places", type=int, default=3)
    ap.add_argument("--err-places", type=int, default=1)
    a = ap.parse_args()
    job = C.Job(__file__, a, "ratiokey", TABLES)
    algorithms = set(x for x in a.algorithms.split(",") if x) or None
    wanted_row = lambda r: r["target"] in a.targets and (not algorithms or r["algorithm"] in algorithms)

    name = "ratiokey_cv_metrics.csv"
    keyed_rows = [r for r in job.rows(name, NEED) if wanted_row(r)]
    odd = sorted({(r["arm"], r["split_mode"]) for r in keyed_rows} - {(ARM_B, "group")})
    if odd:
        C.stop(f"{name} holds rows that are not Arm B on the group split: {odd}")
    main_rows = []
    for target in a.targets:
        main_rows += [r for r in job.rows(f"armB_cv_metrics_{target}.csv", NEED)
                      if wanted_row(r) and r["split_mode"] == "group"]
    if any(r["arm"] != ARM_B for r in main_rows):
        C.stop("an armB_cv_metrics file holds rows of another arm")

    problems, skipped = [], set()                 # skipped: the keys listed as incomplete here
    ratio = fold_stats(keyed_rows, a.k, "ratio-keyed run", problems, skipped)
    main = fold_stats(main_rows, a.k, "main run, Arm B, group split", problems, skipped)
    for key in sorted(set(ratio) ^ set(main)):
        problems.append(f"{'/'.join(key)}: complete in the "
                        f"{'ratio-keyed run' if key in ratio else 'main run'} only")
        skipped.add(key)
    spec = [(f"{part}_{m}_{s}", a.r2_places if m == "R2" else a.err_places)
            for m in C.METRICS for part, s in (("ratiokey", "mean"), ("ratiokey", "sd_folds"), ("main", "mean"),
                                               ("main", "sd_folds"))]
    spec += [(f"diff_{m}_mean_ratiokey_minus_main", a.r2_places if m == "R2" else a.err_places) for m in C.METRICS]
    rows = []
    for key in ratio:
        if key not in main:
            continue
        row = {**dict(zip(KEY, key)), "n_folds": a.k}
        for m in C.METRICS:
            row[f"ratiokey_{m}_mean"], row[f"ratiokey_{m}_sd_folds"] = ratio[key][m]
            row[f"main_{m}_mean"], row[f"main_{m}_sd_folds"] = main[key][m]
            row[f"diff_{m}_mean_ratiokey_minus_main"] = ratio[key][m][0] - main[key][m][0]
        row.update(C.rounded(row, spec))
        rows.append(row)
    job.write("ratiokey_summary.csv", KEY + ["n_folds"] + [n for n, _ in spec]
              + ["disp_" + n for n, _ in spec] + ["ties"], rows)

    counts = []
    for target, entries in job.json("ratiokey_fold_integrity.json").items():
        for entry, value in entries.items():
            if isinstance(value, list):
                value = ";".join(str(v) for v in value)
            elif isinstance(value, dict):
                value = ";".join(f"{k}={v}" for k, v in value.items())
            counts.append({"target": target, "entry": entry, "value": value})
    job.write("ratiokey_fold_integrity_counts.csv", ["target", "entry", "value"], counts)

    for target in a.targets:
        name = f"armB_cv_summary_{target}.csv"
        stats = [f"{m}_{s}" for m in C.METRICS for s in ("mean", "sd")]
        theirs = job.rows(name, ["target", "algorithm", "split_mode", "size_config"] + stats, required=False)
        if theirs is None:
            continue
        theirs = [t for t in theirs if t["split_mode"] == "group" and wanted_row(t)]
        mine = {tuple(r[c] for c in KEY): r for r in rows if r["target"] == target}
        C.compare_tables(job, f"main run, Arm B, group split, {target}", name, mine,
                         C.keyed(theirs, lambda t: tuple(t[c] for c in KEY)),
                         [(f"main_{m}_{s}", f"{m}_{t}") for m in C.METRICS for s, t in (("mean", "mean"), ("sd_folds", "sd"))],
                         incomplete=lambda key: key in skipped)
    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
