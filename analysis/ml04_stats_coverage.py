"""ml04_stats_coverage.py - coverage and interval width per tier, band and seed.

    python -I -X utf8 -B analysis/ml04_stats_coverage.py --run <run folder> --out <new output folder> [options]

Tables: coverage_headline.csv, coverage_by_seed.csv, coverage_over_runs_by_base.csv,
coverage_over_runs.csv, coverage_match.csv, coverage_record.json.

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

RUN_COLS = ["n", "covered", "coverage", "mean_width", "n_on_interval_end", "rows_own", "rows_pooled"]
OVER_COLS = ["runs", "n"] + [f"{q}_{s}" for q in ("coverage", "covered", "width")
                             for s in ("median", "min", "max")]               # run_r2_part5_2b.py:67-70
COUNTS = [("n", "n"), ("covered", "covered")]
ROUNDED = "within half a unit of the last decimal their file writes"
TABLES = ["coverage_headline.csv", "coverage_by_seed.csv", "coverage_over_runs_by_base.csv",
          "coverage_over_runs.csv"]                         # every table this script may write


def per_set(records, base, seed):
    out = []
    for key, recs in C.reported_sets(records):
        out.append({**dict(zip(C.SET_KEY, key)), "base": base, "seed": seed, **C.set_stats(recs)})
    return out


def show(row, names, cov_places, width_places):
    values, spec = {}, []
    for name in names:
        if name.startswith("coverage"):
            values[name + "_pct"] = Decimal(100) * row[name]
            spec.append((name + "_pct", cov_places))
        else:
            values[name] = row[name]
            spec.append((name, width_places))
    row.update(C.rounded(values, spec))
    return ["disp_" + n for n, _ in spec] + ["ties"]


def by_set(rows):
    return {tuple(r[c] for c in C.SET_KEY): r for r in rows}


def headline(job, a):
    records = []
    for target in a.targets:
        for name in (f"predictions_intervals_{target}.csv", f"msu_predictions_{target}.csv"):
            records += C.interval_records(job.rows(name, C.INTERVAL_NEED + ["algorithm"]),
                                          base="algorithm", seed=a.headline_seed)
    name = "v3_crossdataset_predictions.csv"
    records += [r for r in C.interval_records(job.rows(name, C.INTERVAL_NEED + ["algorithm"]),
                                              base="algorithm", seed=a.headline_seed) if r["target"] in a.targets]
    bases = sorted({r["base"] for r in records})
    if len(bases) != 1:
        C.stop(f"the headline files name more than one base: {bases}")
    rows = per_set(records, bases[0], a.headline_seed)
    mine = by_set(rows)
    for target in a.targets:
        name = f"coverage_summary_{target}.csv"
        theirs = job.rows(name, ["target", "arm", "tier", "band", "n", "coverage", "mean_width"], required=False)
        if theirs is None:
            continue
        their = C.keyed(theirs, lambda t: (t["target"], t["arm"], t["tier"], "all", t["band"]))
        part = {k: r for k, r in mine.items() if k[0] == target and k[2] in {t[2] for t in their} and k[3] == "all"}
        C.compare_tables(job, f"headline, {target}", name, part, their,
                         [("n", "n"), ("coverage", "coverage"), ("mean_width", "mean_width")])
        only_mine = sum(1 for k in part if k not in their)
        job.compare(f"headline, {target}", name, "covered against coverage x n",
                    [(Decimal(part[k]["covered"]), Decimal(t["coverage"]) * Decimal(t["n"]))
                     for k, t in their.items() if k in part],
                    only_mine, sum(1 for k in their if k not in part))
        if "used_pooled_fallback" in theirs[0]:
            flagged = [k for k, t in their.items() if C.truth(t["used_pooled_fallback"]) is not None]
            pairs = [(str(part[k]["rows_pooled"] > 0), str(C.truth(their[k]["used_pooled_fallback"])))
                     for k in flagged if k in part]
            job.compare(f"headline, {target}", name, "used_pooled_fallback", pairs, only_mine,
                        sum(1 for k in flagged if k not in part), exact=True)
    name = "v3_crossdataset_summary.csv"
    theirs = job.rows(name, ["tier", "n", "coverage", "mean_width"], required=False)
    if theirs is not None and "fc" in a.targets:
        their = C.keyed(theirs, lambda t: ("fc", C.ARMS[1], t["tier"], "all", "OVERALL"))
        part = {k: r for k, r in mine.items() if k in their}
        C.compare_tables(job, "headline, V3 tiers", name, part, their, [("n", "n")])
        for col, half in (("coverage", "0.00005"), ("mean_width", "0.0005")):
            C.compare_tables(job, "headline, V3 tiers", name, part, their, [(col, col)],
                             tol=Decimal(half) + job.tol, rule=ROUNDED)
    return rows


def seeds_part(job, a, bases, seeds, head_rows):
    """Per run and over the runs, from seeds_predictions_intervals.csv."""
    name = "seeds_predictions_intervals.csv"
    runs, problems = C.seed_runs(job, name, bases, seeds)
    by_seed, lacking = [], set()          # lacking: (base, seed, target, tier, arm) of an arm a run does not hold
    for (base, seed), records in runs.items():
        records = [r for r in records if r["target"] in a.targets]
        by_seed += per_set(records, base, seed)
        for target, tier in sorted({(r["target"], r["tier"]) for r in records if not r["tier"].startswith("V3")}):
            arms = {r["arm"] for r in records if r["target"] == target and r["tier"] == tier}
            if arms != set(C.ARMS):
                problems.append(f"{name}: {base} seed {seed} {target} {tier}: arms {sorted(arms)}")
                lacking |= {(base, seed, target, tier, arm) for arm in set(C.ARMS) - arms}
    disp = [show(r, ["coverage", "mean_width"], a.cov_places, a.width_places) for r in by_seed][-1:]
    job.write("coverage_by_seed.csv", C.SET_KEY + ["base", "seed"] + RUN_COLS + (disp[0] if disp else []), by_seed)
    wanted = {(b, s) for b in bases for s in seeds}
    keep = lambda rows: [t for t in rows if (t.get("base"), C.to_int(t["seed"])) in wanted and t["target"] in a.targets]
    key = lambda t: tuple(t[c] for c in C.SET_KEY) + (t["base"], C.to_int(t["seed"]))
    mine = {tuple(r[c] for c in C.SET_KEY) + (r["base"], r["seed"]): r for r in by_seed}
    their_name = "seeds_coverage_by_seed.csv"
    theirs = job.rows(their_name, C.SET_KEY + ["n", "covered", "coverage", "mean_width", "base", "seed"], required=False)
    if theirs is not None:
        # keep() leaves the wanted runs: a key of a run that the interval file does not hold, or of an
        # arm that the run does not hold for the key's target and tier (listed), is incomplete here
        C.compare_tables(job, "per set and run", their_name, mine, C.keyed(keep(theirs), key),
                         COUNTS + [("coverage", "coverage"), ("mean_width", "mean_width")],
                         incomplete=lambda k: (k[5], k[6]) not in runs
                         or (k[5], k[6], k[0], k[2], k[1]) in lacking)
    if head_rows:
        base, head = head_rows[0]["base"], by_set(head_rows)
        twin = {k[:5]: r for k, r in mine.items() if k[5] == base and k[6] == a.headline_seed}
        if twin:
            C.compare_tables(job, f"headline files against {base} seed {a.headline_seed} of the seeds file",
                             name, head, {k: {c: C.fmt(v) for c, v in r.items()} for k, r in twin.items()},
                             COUNTS + [("coverage", "coverage"), ("mean_width", "mean_width")])
            their_name = "seeds_seed42_check.csv"
            theirs = job.rows(their_name, C.SET_KEY + ["n", "covered", "n_headline", "covered_headline"], required=False)
            if theirs is not None and a.headline_seed == 42:
                their = C.keyed([t for t in theirs if t["target"] in a.targets], lambda t: tuple(t[c] for c in C.SET_KEY))
                C.compare_tables(job, f"{base} seed 42 of the seeds file", their_name, twin, their, COUNTS,
                                 incomplete=lambda k: (base, a.headline_seed, k[0], k[2], k[1]) in lacking)
                C.compare_tables(job, "headline files", their_name, head, their,
                                 [("n", "n_headline"), ("covered", "covered_headline")])
    if problems:
        return problems
    for keys, out_name, their_name in (
            (["base"] + C.SET_KEY, "coverage_over_runs_by_base.csv", "seeds_coverage_over_runs_by_base.csv"),
            (C.SET_KEY, "coverage_over_runs.csv", "seeds_coverage_over_runs.csv")):
        want_runs = len(seeds) if "base" in keys else len(seeds) * len(bases)
        rows, skipped = [], set()
        for r in C.over_runs(by_seed, keys):
            if r["runs"] != want_runs or r["n_differs"]:
                problems.append(f"{out_name} {'/'.join(str(r[k]) for k in keys)}: runs {r['runs']} "
                                f"(want {want_runs}), runs with another n {r['n_differs']}")
                skipped.add(tuple(r[k] for k in keys))
            else:
                rows.append(r)
        names = [f"{q}_{s}" for q in ("coverage", "width") for s in ("median", "min", "max")]
        disp = [show(r, names, a.cov_places, a.width_places) for r in rows][-1:]
        job.write(out_name, keys + OVER_COLS + (disp[0] if disp else []), rows)
        theirs = job.rows(their_name, keys + OVER_COLS, required=False)
        if theirs is not None:
            theirs = [t for t in theirs if t["target"] in a.targets and t.get("base", bases[0]) in bases]
            C.compare_tables(job, "over the runs" + (", per base" if "base" in keys else ""), their_name,
                             {tuple(r[k] for k in keys): r for r in rows},
                             C.keyed(theirs, lambda t: tuple(t[k] for k in keys)), [(c, c) for c in OVER_COLS],
                             incomplete=lambda key, skipped=skipped: key in skipped)
    return problems


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--bases", nargs="+", default=["CatBoost", "XGBoost", "ExtraTrees"])   # run_r2_part5_2b.py:32
    ap.add_argument("--seeds", nargs="+", default=["42-51"])                                # run_r2_part5_2b.py:33
    ap.add_argument("--headline-seed", type=int, default=42)
    ap.add_argument("--skip-headline", action="store_true")
    ap.add_argument("--skip-seeds", action="store_true")
    ap.add_argument("--cov-places", type=int, default=1)
    ap.add_argument("--width-places", type=int, default=2)
    a = ap.parse_args()
    job = C.Job(__file__, a, "coverage", TABLES)
    seeds = C.parse_seeds(a.seeds)
    head_rows, problems = [], []
    if not a.skip_headline:
        head_rows = headline(job, a)
        disp = [show(r, ["coverage", "mean_width"], a.cov_places, a.width_places) for r in head_rows][-1:]
        job.write("coverage_headline.csv", C.SET_KEY + ["base"] + RUN_COLS + (disp[0] if disp else []), head_rows)
    if not a.skip_seeds:
        problems = seeds_part(job, a, a.bases, seeds, head_rows)
    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
