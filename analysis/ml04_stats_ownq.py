"""ml04_stats_ownq.py - in how many calibration seeds a reported set takes its band's own quantile.

    python -I -X utf8 -B analysis/ml04_stats_ownq.py --run <run folder> --out <new output folder> [options]

Tables: ownq_by_seed.csv, ownq_over_seeds_by_base.csv, ownq_over_runs.csv, ownq_fits_census.csv,
ownq_match.csv, ownq_record.json.

The script reads CSV and JSON files of the run folder and nothing else; no model is fitted. --run is only read;
--out receives every table, must be a new folder for the script and must not lie inside a run folder.
Formulas, columns and exit statuses: README, section "Statistics computed from the run files".
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # the shared module lies beside this file
import ml04_stats_common as C                         # noqa: E402

KINDS = ("own", "pooled", "mixed")
FIT_NEED = (["target", "arm", "model", "outer_fold", "base", "seed"]
            + [f"{c}_{b}" for b in C.BANDS for c in ("n_calib", "q_is_pooled")])
TABLES = ["ownq_by_seed.csv", "ownq_fits_census.csv", "ownq_over_seeds_by_base.csv",
          "ownq_over_runs.csv"]                             # every table this script may write


def run_kind(stats):
    if stats["rows_pooled"] == 0:
        return "own"
    return "pooled" if stats["rows_own"] == 0 else "mixed"


def count_kinds(by_seed, keys, label):
    """Runs of each kind per key; label names the columns (seeds_ or runs_)."""
    groups, order = C.grouped(by_seed, lambda r: tuple(r[k] for k in keys))
    out = []
    for key in order:
        g = groups[key]
        rec = {**dict(zip(keys, key)), "runs": len(g)}
        for kind in KINDS:
            rec[f"{label}_{kind}"] = sum(1 for r in g if r["run_kind"] == kind)
            rec[f"which_{kind}"] = ";".join(str(r["seed"]) for r in g if r["run_kind"] == kind)
        out.append(rec)
    return out


def fits_tables(fits, runs, targets):
    """({(target, arm, base, seed, model, fold): {band: pooled?}}, census rows)."""
    flags, cells = {}, {}
    for f in fits:
        seed = C.to_int(f["seed"])
        if (f["base"], seed) not in runs or f["target"] not in targets:
            continue
        fold = (f["outer_fold"] or "").strip()
        key = (f["target"], f["arm"], f["base"], seed, f["model"], C.to_int(fold) if fold else None)
        if key in flags:
            C.stop(f"seeds_conformal_fits.csv: the model {key} occurs twice")
        flags[key] = {b: C.truth(f[f"q_is_pooled_{b}"]) for b in C.BANDS}
        for b in C.BANDS:
            cells.setdefault((f["target"], f["arm"], f["base"], f["model"], b), []).append(
                (flags[key][b], C.to_int(f[f"n_calib_{b}"])))
    census = []
    for (target, arm, base, model, band), items in cells.items():
        census.append({"target": target, "arm": arm, "base": base, "model": model, "band": band,
                       "models": len(items), "models_own": sum(1 for p, _ in items if not p),
                       "models_pooled": sum(1 for p, _ in items if p),
                       "models_pooled_without_calibration_rows": sum(1 for p, n in items if p and n == 0),
                       "n_calib_min": min(n for _, n in items), "n_calib_max": max(n for _, n in items)})
    return flags, census


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--targets", nargs="+", default=["fc", "ff"])
    ap.add_argument("--bases", nargs="+", default=["CatBoost", "XGBoost", "ExtraTrees"])   # run_r2_part5_2b.py:32
    ap.add_argument("--seeds", nargs="+", default=["42-51"])                                # run_r2_part5_2b.py:33
    a = ap.parse_args()
    job = C.Job(__file__, a, "ownq", TABLES)
    seeds = C.parse_seeds(a.seeds)
    name = "seeds_predictions_intervals.csv"
    runs, problems = C.seed_runs(job, name, a.bases, seeds)

    by_seed, records = [], []
    for (base, seed), recs in runs.items():
        recs = [r for r in recs if r["target"] in a.targets]
        records += recs
        for key, part in C.reported_sets(recs):
            s = C.set_stats(part)
            by_seed.append({**dict(zip(C.SET_KEY, key)), "base": base, "seed": seed, "n": s["n"],
                            "rows_own": s["rows_own"], "rows_pooled": s["rows_pooled"],
                            "run_kind": run_kind(s)})
    job.write("ownq_by_seed.csv", C.SET_KEY + ["base", "seed", "n", "rows_own", "rows_pooled", "run_kind"], by_seed)

    # ---- every record's flag against the fit of the model that predicted it
    fit_name = "seeds_conformal_fits.csv"
    flags, census = fits_tables(job.rows(fit_name, FIT_NEED), set(runs), a.targets)
    pairs, no_model = [], 0
    for r in records:
        cv = r["tier"] == "CV_indomain"
        model = flags.get((r["target"], r["arm"], r["base"], r["seed"], "CV_indomain" if cv else "external",
                           r["outer_fold"] if cv else None))
        if model is None:
            no_model += 1
        else:
            pairs.append((str(r["pooled"]), str(model[r["band"]])))
    job.compare("flag of every record against the fit of its model", fit_name, "q_is_pooled_<band>",
                pairs, only_mine=no_model, exact=True)
    job.write("ownq_fits_census.csv", ["target", "arm", "base", "model", "band", "models", "models_own",
                                       "models_pooled", "models_pooled_without_calibration_rows",
                                       "n_calib_min", "n_calib_max"], census)

    their_name = "seeds_coverage_by_seed.csv"
    theirs = job.rows(their_name, C.SET_KEY + ["used_pooled_quantile", "base", "seed"], required=False)
    if theirs is not None:
        theirs = [t for t in theirs if (t["base"], C.to_int(t["seed"])) in runs and t["target"] in a.targets]
        key = lambda t: tuple(t[c] for c in C.SET_KEY) + (t["base"], C.to_int(t["seed"]))
        their = C.keyed(theirs, key)
        mine = {tuple(r[c] for c in C.SET_KEY) + (r["base"], r["seed"]): r for r in by_seed}
        both = [k for k in mine if k in their]
        job.compare("per set and run", their_name, "used_pooled_quantile",
                    [(str(mine[k]["rows_pooled"] > 0), str(C.truth(their[k]["used_pooled_quantile"]))) for k in both],
                    only_mine=len(mine) - len(both), only_theirs=len(their) - len(both), exact=True)

    if not problems:
        for keys, label, out_name, their_name in (
                (["base"] + C.SET_KEY, "seeds", "ownq_over_seeds_by_base.csv", "seeds_coverage_over_runs_by_base.csv"),
                (C.SET_KEY, "runs", "ownq_over_runs.csv", "seeds_coverage_over_runs.csv")):
            want = len(seeds) if "base" in keys else len(seeds) * len(a.bases)
            rows, skipped = [], set()
            for r in count_kinds(by_seed, keys, label):
                if r["runs"] != want:
                    problems.append(f"{out_name} {'/'.join(str(r[k]) for k in keys)}: runs {r['runs']} (want {want})")
                    skipped.add(tuple(r[k] for k in keys))
                else:
                    rows.append(r)
            cols = ["runs"] + [f"{label}_{kind}" for kind in KINDS]
            job.write(out_name, keys + cols + ([f"which_{kind}" for kind in KINDS] if "base" in keys else []), rows)
            theirs = job.rows(their_name, keys + ["runs", "runs_pooled_quantile"], required=False)
            if theirs is not None:
                theirs = [t for t in theirs if t["target"] in a.targets and t.get("base", a.bases[0]) in a.bases]
                mine = {tuple(r[k] for k in keys): {"runs": r["runs"],
                                                     "pooled_or_mixed": r[f"{label}_pooled"] + r[f"{label}_mixed"]}
                        for r in rows}
                C.compare_tables(job, "runs with a pooled row" + (", per base" if "base" in keys else ""),
                                 their_name, mine, C.keyed(theirs, lambda t: tuple(t[k] for k in keys)),
                                 [("runs", "runs"), ("pooled_or_mixed", "runs_pooled_quantile")],
                                 incomplete=lambda key, skipped=skipped: key in skipped)
    for p in problems:
        job.problem(p)
    job.finish()


if __name__ == "__main__":
    main()
