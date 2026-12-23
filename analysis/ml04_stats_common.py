"""ml04_stats_common.py - shared functions of the statistics scripts.

Imported by ml04_stats_folds.py, ml04_stats_gap.py, ml04_stats_paired.py, ml04_stats_coverage.py,
ml04_stats_ownq.py and ml04_stats_ratiokey.py: reading of the run files, exact decimal arithmetic on the
strings of the files (only Student's t is a binary float), half-up rounding of display values, the rules
of the run folder and of the output folder, the comparison tables and the record of each script.
Exit status of every script: 0 = every combination complete and every comparison a MATCH; 1 = stopped;
2 = a combination incomplete (skipped and listed); 4 = at least one NO MATCH; 6 = both.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal, getcontext
from pathlib import Path

from scipy.stats import t as student_t

getcontext().prec = 50

ARMS = ("A_mass", "B_ratio")                # column 'arm' of the run's files: Arm A, Arm B
SPLITS = ("group", "random")
METRICS = ("R2", "RMSE", "MAE")             # evaluate.py:243
BANDS = ("FA_zero", "FA_low", "FA_high")
MSU_TIER = "TierC_MSU"
EXIT_STOP, EXIT_INCOMPLETE, EXIT_NOMATCH = 1, 2, 4
NOT_COMPARED = "not compared: combination incomplete"    # verdict of a comparison with nothing recomputed
LABEL_RULE = "--label must be a plain name, without a path"
NEW_FOLDER = "use a new output folder"
RUN_OUT = ("the output folder must not be the run folder or lie inside it: the run folder "
           "is evidence and is only read")
MARKER = "run_config.json"
RUN_MARK = ("--run is not a run folder: it holds no run_config.json with a run_ml04 record (a "
            "sub-folder of a run folder is not one); nothing was created")
ANY_RUN = ("the output folder must not be a run folder (a folder holding run_config.json with a "
           "run_ml04 record) or lie under one, whether or not it is the folder given as --run")
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}
INCOMPLETE_KEYS = "keys of their file whose combination is incomplete here"   # quantity of the extra line


def stop(message):
    """Write the reason and end with exit status 1."""
    sys.stderr.write("STOP: " + message + "\n")
    sys.exit(EXIT_STOP)


def parse_seeds(tokens):
    out = []
    for token in tokens if isinstance(tokens, (list, tuple)) else [tokens]:
        for part in str(token).split(","):
            if "-" in part:
                lo, hi = part.split("-")
                out += list(range(int(lo), int(hi) + 1))
            elif part:
                out.append(int(part))
    if not out or len(set(out)) != len(out):
        stop("--seeds is empty or names a seed twice")
    return out


def to_int(s):
    return int(Decimal(s))


def mean(xs):
    return sum(xs, Decimal(0)) / Decimal(len(xs))


def sample_var(xs):
    if len(xs) < 2:
        return None
    m = mean(xs)
    return sum(((x - m) ** 2 for x in xs), Decimal(0)) / Decimal(len(xs) - 1)


def sample_sd(xs):
    v = sample_var(xs)
    return None if v is None else v.sqrt()


def median(xs):
    """Median as pandas takes it in over_runs (run_r2_part5_2b.py:64-71): the middle value, or the
    mean of the two middle values for an even count (written as lower + half the distance, so that
    two equal middle values give that value itself)."""
    s = sorted(xs)
    half = len(s) // 2
    return s[half] if len(s) % 2 else s[half - 1] + (s[half] - s[half - 1]) / Decimal(2)


def rnd(x, places):
    q = Decimal(1).scaleb(-places)
    r = x.quantize(q, rounding=ROUND_HALF_UP)
    scaled = abs(x) * (Decimal(10) ** places)
    frac = scaled - scaled.to_integral_value(rounding="ROUND_FLOOR")
    tie = abs(frac - Decimal("0.5")) < Decimal("1e-9")
    if r == 0:
        r = abs(r)
    return format(r, "f"), tie


def rounded(values, spec, prefix="disp_"):
    out, ties = {}, []
    for name, places in spec:
        if values.get(name) is None:
            out[prefix + name] = ""
            continue
        text, tie = rnd(values[name], places)
        out[prefix + name] = text
        if tie:
            ties.append(name)
    out["ties"] = ";".join(ties)
    return out


def t_quantile(df):
    return Decimal(repr(float(student_t.ppf(0.975, df))))


def corrected_factor(k, r, n2n1):
    return Decimal(1) / Decimal(k * r) + Decimal(str(n2n1))


def fmt(v):
    """A cell: full-precision decimal text, empty for a missing value."""
    if v is None:
        return ""
    return format(v, "f") if isinstance(v, Decimal) else str(v)


def number(s):
    """Decimal of a CSV cell; None for an empty cell or a not-a-number."""
    s = (s or "").strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    return Decimal(s)


def truth(s):
    """True / False of a CSV cell; None for an empty cell."""
    s = (s or "").strip().lower()
    if s in ("true", "1", "1.0"):
        return True
    if s in ("false", "0", "0.0"):
        return False
    if s == "":
        return None
    stop(f"a cell that should hold True or False holds {s!r}")


def grouped(rows, key):
    """Rows by key in order of first appearance: ({key: [rows]}, [keys])."""
    groups, order = {}, []
    for row in rows:
        k = key(row)
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(row)
    return groups, order


def incomplete(sub, wanted, cell):
    bad = [r for r in sub if r["status"] != "OK"]
    cells = {cell(r) for r in sub}
    if bad or len(sub) != len(wanted) or cells != wanted:
        return (f"rows {len(sub)} (want {len(wanted)}), status not OK {len(bad)}, "
                f"cells missing {len(wanted - cells)} extra {len(cells - wanted)}")
    return ""


# ---------------------------------------------------------------- one run of a script
def base_parser(doc):
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--run", required=True, help="the run folder (read only)")
    ap.add_argument("--out", required=True, help="folder for the results; not a run folder and not under one")
    ap.add_argument("--label", default=None, help="prefix of every output file and first column")
    ap.add_argument("--tol", default="1e-9",
                    help="largest absolute difference that counts as a MATCH (default 1e-9)")
    return ap


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def plain_label(label):
    """The label rule of the module text: True for a label that may stand in a file name."""
    return not (label.strip() == "" or ".." in label or label[-1] in ". "
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in label)
                or label.split(".")[0].rstrip().upper() in RESERVED)


def folder_id(path):
    """The identity of an existing folder in the file system: (device, file number)."""
    s = os.stat(path)
    return s.st_dev, s.st_ino


def has_root(path):
    """True for an absolute path whose root is a drive letter or a UNC share, also in the \\\\?\\
    form of one; False for a relative path and for a \\\\?\\Volume{...}, \\\\?\\GLOBALROOT or \\\\.\\ form."""
    drive = path.drive
    if drive.upper().startswith("\\\\?\\UNC\\"):
        drive = "\\\\" + drive[8:]
    elif drive.startswith("\\\\?\\"):
        drive = drive[4:]
    return path.is_absolute() and (os.name != "nt" or bool(
        re.fullmatch(r"[A-Za-z]:|\\\\[^\\?.][^\\]*\\[^\\]+", drive)))


def rooted(given, option):
    """The resolved path of --run or --out; the script stops, with the path as given, when it has
    no drive or UNC root (Path.resolve gives a relative path for a new folder below a dangling
    link whose target is written as a \\\\?\\Volume{...} or \\\\?\\GLOBALROOT path)."""
    path = Path(given).resolve()
    if not has_root(path):
        stop(f"{option} does not resolve to an absolute path with a drive or UNC root: {given!r} "
             f"(resolved: {str(path)!r}); nothing was created")
    return path


def run_record(folder):
    path = Path(folder) / MARKER
    try:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        stop(f"{path} cannot be read as JSON: it cannot be said whether its folder is a run folder")
    return isinstance(data, dict) and isinstance(data.get("run_ml04"), dict)


class Job:
    """Folders, inputs read, tables written, incomplete combinations and comparisons of one run."""

    def __init__(self, script, args, short, tables):
        """short: the script's short name (folds, gap, ...); tables: the names of every table the
        script may write, without label. The root rule, the run-folder rule (--run holds the marker;
        --out is no run folder and lies under none), the run/out rule, the label rule and the
        new-folder rule are applied before --out is created or anything is written; then --out is
        created, --out as given must name the folder created, the run/out rule and the run-folder
        rule are applied again, and the run claims --out with its claim file."""
        self.script, self.given = Path(script).resolve(), args.out
        self.run, self.out = rooted(args.run, "--run"), rooted(args.out, "--out")
        if not self.run.is_dir():
            stop(f"the run folder does not exist: {self.run}")
        if not run_record(self.run):
            stop(f"{RUN_MARK}: {self.run}")
        if self._in_run():
            stop(RUN_OUT)
        if self._run_above():
            stop(f"{ANY_RUN}: {self._run_above()}; nothing was created")
        if args.label is None:
            args.label = ""
        elif not plain_label(args.label):
            stop(LABEL_RULE)
        self.label, self.tol = args.label, Decimal(str(args.tol))
        self.short = short
        self.claim = self._labelled(f"{short}_claim.txt")
        self.names = [self._labelled(n) for n in list(tables) + [f"{short}_match.csv", f"{short}_record.json"]]
        self.names.append(self.claim)
        self._new_folder()
        self.out.mkdir(parents=True, exist_ok=True)
        if not self.out.is_dir():
            stop(f"--out is not a folder: {self.out}")
        self.out_id = folder_id(self.out)
        if not self._names_out():
            stop(f"--out as given does not name the folder that was created: {args.out!r} "
                 f"(created: {self.out}); no file was written")
        if self._in_run() or self._run_above():
            stop((RUN_OUT if self._in_run() else ANY_RUN)
                 + f" (found after {self.out} was created; no file was written)")
        with self._create(f"{short}_claim.txt")[1] as fh:      # the claim: exclusive create
            fh.write(f"output folder claimed by {self.script.name}, label {self.label!r}\n")
        self._new_folder(claimed=True)
        self.options = {k: v for k, v in vars(args).items()}
        self.read, self.written, self.problems, self.checks, self.notes = [], [], [], [], {}

    def _labelled(self, name):
        return f"{self.label}_{name}" if self.label else name

    def _in_run(self):
        """The run/out rule: True when --out, or an existing folder above it, IS the run folder -
        the same folder of the file system (os.path.samefile: device and file number), in whatever
        form its path is written; the path text is compared as well."""
        real = Path(os.path.realpath(self.out))
        for p in {self.out, *self.out.parents, real, *real.parents}:
            try:
                if os.path.samefile(p, self.run):
                    return True
            except OSError:                     # the folder does not exist (yet), or cannot be read
                pass
        return self.out == self.run or self.run in self.out.parents

    def _run_above(self):
        """The run-folder rule for --out: the first of --out and the folders above it, on the
        resolved path and on its os.path.realpath, that is a run folder (run_record) - the folder
        given as --run or any other; None when there is none."""
        real = Path(os.path.realpath(self.out))
        for p in dict.fromkeys((self.out, *self.out.parents, real, *real.parents)):
            if run_record(p):
                return p
        return None

    def _names_out(self):
        """True when --out as given names the folder that was created: resolved again it still has
        a drive or UNC root, and both the path as given and its resolved form are that folder by
        identity (os.path.samefile; the folder's identity is the one taken when it was created)."""
        try:
            again = Path(self.given).resolve()
            return (has_root(again) and os.path.samefile(self.given, self.out)
                    and os.path.samefile(again, self.out) and folder_id(self.out) == self.out_id)
        except OSError:
            return False

    def _new_folder(self, claimed=False):
        """The new-folder rule: stop when --out holds a file of a name this script would write, or
        a claim file or record of this script with any label. claimed: the run's own claim file
        exists (just made) and is not counted."""
        if not self.out.is_dir():
            return
        own = self.claim.casefold() if claimed else None
        mine = {n.casefold() for n in self.names}
        mark = re.compile(rf"(.+_)?{re.escape(self.short)}_(record\.json|claim\.txt)", re.IGNORECASE)
        try:
            held = sorted(p.name for p in self.out.iterdir() if p.name.casefold() != own
                          and (p.name.casefold() in mine or mark.fullmatch(p.name)))
        except OSError as e:
            stop(f"--out cannot be read: {self.out} ({type(e).__name__})")
        if held:
            stop(f"{NEW_FOLDER}: {self.out} already holds {len(held)} file(s) of this script "
                 f"({', '.join(held[:3])}{', ...' if len(held) > 3 else ''}); "
                 + (f"only the claim file {self.claim} was written, and it stays; " if claimed
                    else "nothing was written ") + "and nothing is deleted")

    def _target(self, name):
        """The path of the output file `name` (given without label). It must be one of the names
        the script declared, and the folder it lies in must be --out itself - the folder that was
        created and claimed and that --out as given names, by its identity in the file system, not
        by the text of the path - and not a run folder or a folder under one; otherwise the script
        stops."""
        name = self._labelled(name)
        path = self.out / name
        try:
            ok = (name in self.names and self._names_out() and folder_id(path.parent) == self.out_id
                  and folder_id(Path(os.path.realpath(path)).parent) == self.out_id
                  and not self._in_run() and not self._run_above())
        except OSError:
            ok = False
        if not ok:
            stop(f"the output file {name!r} is not a declared file of this script directly in --out; "
                 "it was not written")
        return name, path

    def _create(self, name):
        """Open the output file `name` for writing with exclusive create: an existing file is never
        overwritten."""
        name, path = self._target(name)
        try:
            return name, open(path, "x", newline="", encoding="utf-8")
        except FileExistsError:
            stop(f"{NEW_FOLDER}: {name} exists already in {self.out}; it was not overwritten and "
                 "nothing is deleted")
        except OSError as e:
            stop(f"the output file {name!r} could not be created in {self.out} ({type(e).__name__}); "
                 "it was not written")

    def has(self, name):
        return (self.run / name).is_file()

    def _note(self, name, rows):
        self.read.append({"file": name, "rows": rows, "sha256": sha256(self.run / name)})

    def stream(self, name, need):
        """The rows of a CSV of the run folder, one dict of strings at a time."""
        path = self.run / name
        if not path.is_file():
            stop(f"input file not found in the run folder: {name}")
        n = 0
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = set(need) - set(reader.fieldnames or [])
            if missing:
                stop(f"{name}: missing columns {sorted(missing)}")
            for row in reader:
                n += 1
                yield row
        self._note(name, n)

    def rows(self, name, need, required=True):
        """All rows of a CSV of the run folder; None when the file is absent and not required."""
        if not required and not self.has(name):
            return None
        return list(self.stream(name, need))

    def json(self, name):
        path = self.run / name
        if not path.is_file():
            stop(f"input file not found in the run folder: {name}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self._note(name, len(data))
        return data

    def write(self, name, cols, rows):
        """A table into --out: LF line ends, the label in front when one is given."""
        name, fh = self._create(name)
        head = (["label"] if self.label else []) + list(cols)
        with fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(head)
            for row in rows:
                w.writerow(([self.label] if self.label else []) + [fmt(row.get(c)) for c in cols])
        self.written.append({"file": name, "rows": len(rows)})

    def problem(self, text):
        self.problems.append(text)

    def compare(self, check, their_file, quantity, pairs, only_mine=0, only_theirs=0, exact=False,
                tol=None, rule="", incomplete_here=0):
        tol = Decimal(0) if exact else (self.tol if tol is None else Decimal(str(tol)))
        ok, largest = 0, Decimal(0)
        for mine, theirs in pairs:
            if mine is None or theirs is None:
                ok += mine is None and theirs is None
            elif isinstance(mine, Decimal) and isinstance(theirs, Decimal):
                diff = abs(mine - theirs)
                largest = max(largest, diff)
                ok += diff <= tol
            else:
                ok += str(mine) == str(theirs)
        match = ok == len(pairs) and not only_mine and only_theirs == incomplete_here
        verdict = NOT_COMPARED if match and not pairs else ("MATCH" if match else "NO MATCH")
        self.checks.append({
            "check": check, "their_file": their_file, "quantity": quantity, "cells": len(pairs),
            "cells_matching": ok, "largest_abs_difference": largest, "tolerance": tol,
            "rule": rule or ("equal" if exact else "absolute difference <= tolerance"),
            "keys_only_recomputed": only_mine, "keys_only_in_their_file": only_theirs,
            "keys_incomplete_here": incomplete_here, "verdict": verdict})

    def finish(self):
        """Write the MATCH table and the record of the run, print both in short, and exit."""
        short = self.short
        self.write(f"{short}_match.csv", ["check", "their_file", "quantity", "cells", "cells_matching",
                                          "largest_abs_difference", "tolerance", "rule",
                                          "keys_only_recomputed", "keys_only_in_their_file",
                                          "keys_incomplete_here", "verdict"],
                   self.checks)
        no_match = [c for c in self.checks if c["verdict"] == "NO MATCH"]
        skipped = [c for c in self.checks if c["verdict"] == NOT_COMPARED]
        status = (EXIT_INCOMPLETE if self.problems or skipped else 0) | (EXIT_NOMATCH if no_match else 0)
        common = Path(__file__).resolve()
        record = {
            "script": self.script.name, "script_sha256": sha256(self.script),
            "shared_module": common.name, "shared_module_sha256": sha256(common),
            "label": self.label, "options": {k: str(v) for k, v in self.options.items()},
            "read": self.read, "written": self.written, "claim_file": self.claim,
            **({"notes": self.notes} if self.notes else {}),
            "incomplete_combinations": self.problems, "comparisons": len(self.checks),
            "comparisons_no_match": len(no_match), "comparisons_not_compared": len(skipped),
            "exit_status": status}
        name, fh = self._create(f"{short}_record.json")
        with fh:
            fh.write(json.dumps(record, indent=2) + "\n")
        tag = f"[{self.label}] " if self.label else ""
        print(f"{tag}{self.script.name}: read {len(self.read)} files "
              f"({sum(r['rows'] for r in self.read)} rows), wrote {len(self.written) + 1} files "
              f"({sum(w['rows'] for w in self.written)} rows) into {self.out}")
        for c in self.checks:
            print(f"  {c['verdict']:8s} {c['check']} | {c['quantity']} | cells {c['cells_matching']}"
                  f"/{c['cells']} | largest abs difference {float(c['largest_abs_difference']):.3g}")
        for p in self.problems:
            print(f"  INCOMPLETE (skipped): {p}")
        print(f"  exit status {status}")
        sys.exit(status)


def keyed(rows, key):
    """{key: row}; stops on a key that occurs twice."""
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            stop(f"a key occurs twice in a summary file: {k}")
        out[k] = row
    return out


def compare_tables(job, check, their_file, mine, theirs, columns, tol=None, rule="", incomplete=None):
    both = [k for k in mine if k in theirs]
    only_mine, only_theirs = len(mine) - len(both), len(theirs) - len(both)
    here = sum(1 for k in theirs if k not in mine and incomplete(k)) if incomplete else 0
    for my_col, their_col in columns:
        pairs = []
        for k in both:
            a, b = mine[k].get(my_col), theirs[k].get(their_col)
            pairs.append((a if a is None or isinstance(a, Decimal) else Decimal(str(a)), number(b)))
        job.compare(check, their_file, their_col, pairs, only_mine, only_theirs, tol=tol, rule=rule,
                    incomplete_here=here)
    if here and both:
        job.compare(check, their_file, INCOMPLETE_KEYS, [], 0, here, incomplete_here=here,
                    rule="keys of their file whose combination is listed as incomplete here are not compared")


def one_arm_only(done, what, skipped=None):
    out = []
    for key in sorted(done):
        other = (ARMS[1 - ARMS.index(key[0])],) + tuple(key[1:]) if key[0] in ARMS else None
        if other and other not in done:
            out.append(f"{what} {'/'.join(key[1:])}: complete in {key[0]} only")
            if skipped is not None:
                skipped.add(other)
    return out


# ---------------------------------------------------------------- per-record interval files (family 4)
INTERVAL_NEED = ["target", "arm", "tier", "row_id", "y_true", "lo", "hi", "fa_band",
                 "band_used_pooled_quantile"]
SET_KEY = ["target", "arm", "tier", "subset", "band"]


def seed_runs(job, name, bases, seeds):
    records = interval_records(job.stream(name, INTERVAL_NEED + ["base", "seed"]))
    seen = set()
    for r in records:
        key = (r["target"], r["arm"], r["tier"], r["row_id"], r["base"], r["seed"])
        if key in seen:
            stop(f"{name}: the record {key} occurs twice")
        seen.add(key)
    runs, order = grouped(records, lambda r: (r["base"], r["seed"]))
    wanted = [(b, s) for b in bases for s in seeds]
    problems = []
    missing, extra = [w for w in wanted if w not in runs], [k for k in order if k not in wanted]
    if missing:
        problems.append(f"{name}: runs wanted and not in the file: {missing}")
    if extra:
        problems.append(f"{name}: runs of the file that are not wanted (left out): {extra}")
    return {w: runs[w] for w in wanted if w in runs}, problems


def interval_records(rows, base=None, seed=None):
    out = []
    for r in rows:
        grade = (r.get("cement_grade_assumed") or "").strip()
        fold = (r.get("outer_fold") or "").strip()
        band = r["fa_band"]
        if band not in BANDS:
            stop(f"unknown fly-ash band {band!r} in an interval file")
        out.append({
            "target": r["target"], "arm": r["arm"],
            "tier": r["tier"] + ("_grade" + format(float(grade), "g") if grade else ""),
            "row_id": r["row_id"], "subset_tag": (r.get("subset_tag") or "").strip(), "band": band,
            "pooled": truth(r["band_used_pooled_quantile"]),
            "y": Decimal(r["y_true"]), "lo": Decimal(r["lo"]), "hi": Decimal(r["hi"]),
            "outer_fold": to_int(fold) if fold else None,
            "base": r["base"] if base is None else (r.get(base) or ""),
            "seed": to_int(r["seed"]) if seed is None else seed})
    return out


def reported_sets(records):
    groups, order = grouped(records, lambda r: (r["target"], r["arm"], r["tier"]))
    for key in order:
        g = groups[key]
        yield key + ("all", "OVERALL"), g
        for band in BANDS:
            sub = [r for r in g if r["band"] == band]
            if sub:
                yield key + ("all", band), sub
        if key[2].startswith(MSU_TIER):
            for tag in ("in_domain", "ood_ca"):
                sub = [r for r in g if r["subset_tag"] == tag]
                if sub:
                    yield key + (tag, "OVERALL"), sub


def set_stats(recs):
    n = len(recs)
    covered = sum(1 for r in recs if r["lo"] <= r["y"] <= r["hi"])
    pooled = sum(1 for r in recs if r["pooled"])
    return {"n": n, "covered": covered, "coverage": Decimal(covered) / Decimal(n),
            "mean_width": mean([r["hi"] - r["lo"] for r in recs]),
            "n_on_interval_end": sum(1 for r in recs if r["y"] == r["lo"] or r["y"] == r["hi"]),
            "rows_pooled": pooled, "rows_own": n - pooled}


def over_runs(by_run, keys):
    groups, order = grouped(by_run, lambda r: tuple(r[k] for k in keys))
    out = []
    for key in order:
        g = groups[key]
        rec = dict(zip(keys, key))
        rec.update({"runs": len(g), "n": g[0]["n"], "n_differs": sum(1 for r in g if r["n"] != g[0]["n"])})
        for name, col in (("coverage", "coverage"), ("covered", "covered"), ("width", "mean_width")):
            vals = [Decimal(r[col]) for r in g]
            rec[f"{name}_median"], rec[f"{name}_min"], rec[f"{name}_max"] = median(vals), min(vals), max(vals)
        out.append(rec)
    return out
