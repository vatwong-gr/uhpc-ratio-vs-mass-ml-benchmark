# Mixture representation in machine-learning prediction of ultra-high-performance concrete strength: a leakage-aware ratio-versus-mass benchmark with conformal uncertainty

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578407.svg)](https://doi.org/10.5281/zenodo.25578407)

This repository holds the analysis code, the fold assignments, the shareable inputs and the archived run outputs of the article

> D. Melwani, K. Chaimoon, K. Lathong, V. Greepala, "Mixture representation in machine-learning prediction of ultra-high-performance concrete strength: a leakage-aware ratio-versus-mass benchmark with conformal uncertainty", *Results in Engineering*, submitted.

Repository: https://github.com/vatwong-gr/uhpc-ratio-vs-mass-ml-benchmark (branch `main`, release `v1.0.0`).

Contact: Vatwong Greepala (corresponding author), Department of Civil and Environmental Engineering, Kasetsart University Chalermphrakiat Sakon Nakhon Province Campus (KUCSC), vatwong.gr@ku.th.

The article asks whether a machine-learning model of the compressive and flexural strength of ultra-high-performance concrete predicts differently when the same mixtures are described by absolute masses per cubic metre (Arm A) or by ratios to the binder (Arm B). Both arms run on the same rows, the same folds, the same ten algorithms and the same tuning budget; split-conformal 90% intervals are computed for both; the ratio arm is also tested on a second public release of the data in ratio form and both arms on eleven laboratory mixtures. All results are in the article; this page does not repeat them.

The study builds on a companion article and reuses its pipeline:

> D. Melwani, K. Chaimoon, K. Lathong, V. Greepala, "Group-Aware Machine Learning Benchmark for Mechanical Properties of Ultra-High-Performance Concrete with Conformal Uncertainty Quantification", *Results in Engineering* 33 (2027) 114646, https://doi.org/10.1016/j.rineng.2026.114646. Code and run outputs: https://github.com/vatwong-gr/uhpc-group-aware-ml-benchmark (branch `ml01-r2`), https://doi.org/10.5281/zenodo.24992756.

## What the repository contains

| Path | Content |
|---|---|
| `scripts/` | the code of the runs: the commands of this study (`run_ml04.py`, `ml04_finalize.py`, `ml04_seeds.py`, `ml04_shap.py`, `ml04_ratiokey.py`, `ml04_repeats.py`, `ml04_figures.py`, `ml04_provenance.py`, `ml04_manifest.py`, `export_input_matrices_ml04.py`), their modules (`ml04_features.py`, `ml04_ratios.py`, `ml04_predict.py`) and the modules of the companion study that they import (`data_prep.py`, `models.py`, `evaluate.py`, `conformal.py`, `r2_conformal.py`, `r2_final_grids.py`, `revision_provenance.py`, `verify_data.py`, `visualize.py`) |
| `config.yaml`, `requirements.txt` | protocol constants and package versions of the pipeline |
| `DATA_SOURCES.md` | names and SHA-256 values of the input files; the code checks every workbook against it |
| `runs/ml04_2026-12-13_TierA2_R1/` | the run of record: the benchmark of both arms, the conformal step, its repetition over calibration seeds and base models, SHAP, the ratio-keyed sensitivity run, the repeated benchmark, the figures of the run, with `run_config.json`, `environment.txt` and `SHA256SUMS.txt` |
| `runs/ml04_2026-12-13_TierA2_R1_as_published/` | the sensitivity run on the training data as published, without the corrections inherited from the companion study |
| `runs/ml04_input_matrices/`, `runs/ml04_input_matrices_published/` | the inputs as the pipeline loaded them: both arms and both targets of the training compilation, the screened ratio-space release, the laboratory mixtures, and the ratio-keyed fold table |
| `runs/r2_part4/run_config.json`, `runs/r2_part4/conformal_fits.csv` | two files of the main run of the companion study that the code reads: the tuning grids, and the reference of a check of Arm A |
| `data/raw/tierC_targets_C6.csv` | the 28-day strengths of the eleven laboratory mixtures in the published form (see "The laboratory mixtures") |
| `analysis/` | scripts that compute the statistics of the article from the run files and draw three of its figures; no model is fitted |
| `analysis/output/main/`, `analysis/output/figures/` | their output on the run of record |
| `docs/commit_map.tsv` | map of commit identifiers (see "Commit identifiers") |
| `LICENSE` | licence of the code (MIT) |

Fold assignments: `fold_assignments_fc.csv` and `fold_assignments_ff.csv` (the benchmark, group-aware and random split), `ratiokey_fold_assignments.csv` (the ratio-keyed run) and `repeats_fold_assignments.csv` (the repeated benchmark, fold seeds 42 to 51) in the run of record; `fold_assignments_*.csv` in the as-published run; `V1_ratiokey_folds.csv` in `runs/ml04_input_matrices/`.

## The runs

Both runs were executed from one commit of the code, on a clean tree (`run_config.json`: `git.commit`, `git.dirty`). The times below are those the run records hold; they are local times of the machine that ran the commands, and the records carry no time zone.

| Step | Command recorded | Recorded at |
|---|---|---|
| benchmark of both arms (the main run: one unshuffled partition into five outer folds per split mode) | `python -m scripts.run_ml04 --target both --outdir runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T15:09:46 |
| conformal step, external and laboratory predictions | `python -m scripts.ml04_finalize runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T15:43:39 |
| conformal step over calibration seeds 42 to 51 and three base models | `python -m scripts.ml04_seeds runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T17:13:16 |
| SHAP | `python -m scripts.ml04_shap runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T18:19:15 |
| sensitivity run of the ratio arm on ratio-keyed folds | `python -m scripts.ml04_ratiokey runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T18:20:32 |
| repeated benchmark, fold seeds 42 to 51 | `python -m scripts.ml04_repeats runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T18:28:00 |
| checks of the run folder | `python -m scripts.ml04_provenance runs/ml04_2026-12-13_TierA2_R1` | 2026-12-13T23:23:46 |
| run on the training data as published | `python -m scripts.run_ml04 --target both --as-published --outdir runs/ml04_2026-12-13_TierA2_R1_as_published` | 2026-12-14T17:51:37 |
| input matrices | `python -m scripts.export_input_matrices_ml04 --out runs/ml04_input_matrices` (and `--as-published --out runs/ml04_input_matrices_published`) | 2026-12-11T12:55:54, 2026-12-11T12:56:02 |

The ratio-keyed sensitivity run is a step of its own: it was executed after the benchmark, from the same commit, and wrote into the same run folder; its folds are built from the corrected training rows and are not those of the main run.

Every run folder is archived as it was received, byte for byte, with one exception: its sub-folder `code_snapshot/` (the copy of the code that the last step of a run makes) is not repeated here, because the same files are in `scripts/`, `config.yaml`, `DATA_SOURCES.md` and `runs/r2_part4/run_config.json` at the commit of the code of record (see "Commit identifiers"; they were compared file by file, and are equal apart from the line ends of a Windows checkout). `SHA256SUMS.txt` and `RUN_INVENTORY.md` of the two run folders still list the files of `code_snapshot/`.

## Tables and figures of the article

Table and figure numbers are those of the manuscript as submitted. `MAIN` stands for `runs/ml04_2026-12-13_TierA2_R1/`, `PUB` for `runs/ml04_2026-12-13_TierA2_R1_as_published/`, `STATS` for `analysis/output/main/`. Medians and ranges over seeds are order statistics of the per-seed rows of the files named.

| Table or figure | Files |
|---|---|
| Table 2, screening of the ratio-space release rule by rule | `MAIN/run_config.json` (`v3_screen`), `MAIN/v3_screening.csv` |
| Table 3, data rules and the rows they affect | `MAIN/run_config.json`, `PUB/run_config.json`, `MAIN/FOLD_INTEGRITY.md`; the counts of the public file before the quality flag come from the input file itself |
| Figure 1, evaluation design | schematic; its counts are those of `MAIN/run_config.json` |
| Table 4, group structure of the ratio-space release | counted on the release file; `runs/ml04_input_matrices/V3_screen_all379.csv` lists its 379 records with the screening result |
| Tables 5 and 6, ten-algorithm benchmark, compressive and flexural target | `MAIN/armA_cv_summary_<target>.csv`, `MAIN/armB_cv_summary_<target>.csv` (per fold: `MAIN/armA_cv_metrics_<target>.csv`, `MAIN/armB_cv_metrics_<target>.csv`); over the fold seeds: `MAIN/repeats_cv_metrics.csv` |
| Figure 2, leaderboard | `analysis/output/figures/fig02_leaderboard.pdf` with `fig02_leaderboard_source.csv`, drawn by `analysis/ml04_figs.py` from the summary files of Tables 5 and 6 |
| Figure 3, optimism gap | `MAIN/figures/fig_optimism_gap.pdf` with `fig_optimism_gap_source.csv`; over the fold seeds: `STATS/gap_by_seed.csv`, `STATS/gap_over_repeats.csv` |
| Table 7, head-to-head comparison of the two representations | `MAIN/representation_compare_<target>.csv`, `MAIN/repeats_cv_metrics.csv`, `STATS/paired_over_repeats.csv`, `STATS/gap_over_repeats.csv`, `MAIN/coverage_summary_<target>.csv`, `MAIN/seeds_coverage_by_seed.csv`, `MAIN/seeds_coverage_over_runs_by_base.csv` |
| Figure 4, paired difference per algorithm | `MAIN/figures/fig04_paired_difference.pdf` with `fig04_paired_difference_source.csv` |
| Figure 5, out-of-fold predictions of the leading algorithm of each arm | `analysis/output/figures/fig05_parity.pdf` with `fig05_parity_source.csv`, drawn from `MAIN/cv_predictions_fc.csv` |
| Figure 6, SHAP | `MAIN/figures/fig06_shap_fc.pdf` with `fig06_shap_fc_source.csv`; `MAIN/feature_importance_<target>_<arm>.csv` |
| Figure 7, records of the ratio-space release with the conformal band | `analysis/output/figures/fig07_crossdataset.pdf` with `fig07_crossdataset_source.csv`, drawn from `MAIN/v3_crossdataset_predictions.csv`; `MAIN/v3_crossdataset_summary.csv` |
| Table 8, the eleven laboratory mixtures under both representations | `MAIN/msu_predictions_fc.csv`, `MAIN/msu_predictions_ff.csv`; over the calibration seeds: `MAIN/seeds_predictions_intervals.csv`, `MAIN/seeds_coverage_by_seed.csv`, `MAIN/seeds_coverage_over_runs.csv`, `MAIN/seeds_coverage_over_runs_by_base.csv` |
| Table 9, conformal coverage and interval width by fly-ash band and arm | `MAIN/coverage_summary_fc.csv`, `MAIN/coverage_summary_ff.csv`, `MAIN/conformal_fits.csv`; over the calibration seeds: `MAIN/seeds_coverage_by_seed.csv`, `MAIN/seeds_coverage_over_runs.csv`, `MAIN/seeds_coverage_over_runs_by_base.csv`, `MAIN/seeds_conformal_fits.csv` |
| Figure 8, coverage against interval width | `MAIN/figures/fig08_09_coverage_vs_width.pdf` with `fig08_09_coverage_vs_width_source.csv` |
| Table 10, audit of the shared grouping key | `MAIN/run_config.json` (entries `ml04_ratiokey` and `run_ml04`), `MAIN/ratiokey_fold_integrity.json` |
| Tables A.1 and A.2, repeated benchmark over the fold seeds, compressive and flexural target | `MAIN/repeats_cv_metrics.csv`, `STATS/folds_repeats_over_repeats.csv`, `STATS/paired_over_repeats.csv`, `STATS/gap_over_repeats.csv` |
| Table A.3, conformal intervals over ten calibration seeds and three base models | `MAIN/seeds_coverage_over_runs_by_base.csv`, `MAIN/seeds_coverage_over_runs.csv`, `STATS/ownq_over_seeds_by_base.csv` |
| Table A.4, sensitivity of the ratio arm to fold assignment | `MAIN/ratiokey_cv_metrics.csv`, `STATS/ratiokey_summary.csv`, `MAIN/armB_cv_summary_<target>.csv` |
| Table A.5, run on the training data as published | `PUB/armA_cv_summary_<target>.csv`, `PUB/armB_cv_summary_<target>.csv`, `PUB/representation_compare_<target>.csv`, `PUB/run_config.json` |

## Statistics computed from the run files

The scripts of `analysis/` read CSV and JSON files of a run folder and write tables into a separate folder; they fit no model and import no module of `scripts/`.

```bash
python -I -X utf8 -B analysis/ml04_stats_folds.py    --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_stats_gap.py      --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_stats_paired.py   --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_stats_coverage.py --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_stats_ownq.py     --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_stats_ratiokey.py --run runs/ml04_2026-12-13_TierA2_R1 --out <new folder>
python -I -X utf8 -B analysis/ml04_figs.py           --run runs/ml04_2026-12-13_TierA2_R1 --out <folder>
```

| Script | What it computes |
|---|---|
| `ml04_stats_folds.py` | mean and sample standard deviation of R2, RMSE and MAE over the five folds of the main run and over the folds and repeats of the repeated benchmark, per arm, target, algorithm and split mode |
| `ml04_stats_gap.py` | the optimism gap (mean R2 of the random split minus mean R2 of the group-aware split) of each arm, per fold seed and over the repeats, with the interval that the companion article gives for it (variance of repeated cross-validation, corrected for the overlap of the training sets) |
| `ml04_stats_paired.py` | the paired difference between the arms (Arm B minus Arm A by default) per fold and seed, with the same interval applied to the paired fold differences; no test statistic and no p-value |
| `ml04_stats_coverage.py` | empirical coverage and mean interval width per tier, fly-ash band, base model and calibration seed, and their median and range over the runs |
| `ml04_stats_ownq.py` | in how many calibration seeds a reported set takes the quantile of its own band and in how many the pooled quantile |
| `ml04_stats_ratiokey.py` | mean and standard deviation over folds of the ratio-keyed run, beside the main run |
| `ml04_figs.py` | Figures 2, 5 and 7 from cells of the run files |

The arithmetic of the statistics scripts is exact decimal arithmetic on the strings of the files; only Student's t is a binary float. Display values are rounded half-up. Each script compares what it recomputes with the summary files of the run and writes the comparison into `<name>_match.csv`; its exit status is 0 when every combination is complete and every comparison a match, 1 when it stopped, 2 when a combination was incomplete, 4 when a comparison did not match, 6 for both. `--out` must be a new folder for a script and must not lie inside a run folder. References of the form `file.py:lines` in the comments are to the companion's repository at the parent of the code of record (see "Commit identifiers").

The tables in `analysis/output/main/` were written with Python 3.12.13 and SciPy 1.18.0; the figures in `analysis/output/figures/` with Python 3.13.7 and Matplotlib 3.10.9.

Not computed by a script of this repository: the counts of records of the two public files before and after each data rule and the group counts of the ratio-space release, which were counted on the input files; and the medians, ranges and leader comparisons that the article derives from the per-seed rows of the files named in the table above.

## How to run the pipeline

**Environment.** Python 3.12. `pip install -r requirements.txt`. Each run folder records the exact versions it ran with in `environment.txt`.

**Input files.** The pipeline reads four files from `data/raw/` and stops if one does not match its recorded SHA-256 (`DATA_SOURCES.md`, `scripts/verify_data.py`, `scripts/data_prep.py`): `Mahjoubi2021_V1_labeled.xlsx`, `Mahjoubi2022_V3_labeled.xlsx`, `MSU_RPC_2026_v1schema.xlsx` and `tierC_targets_C6.csv`. Only the last is distributed here, in its published form. The two Mahjoubi workbooks were prepared from the public datasets listed below; the third holds the laboratory mixtures. The input matrices as the pipeline loaded them are archived in `runs/ml04_input_matrices/` and `runs/ml04_input_matrices_published/`, so the models can be refitted from them without the workbooks. A complete rerun of the commands needs the workbooks.

**Commands.** In this order, with a new folder under `runs/`: `run_ml04`, `ml04_finalize`, `ml04_seeds`, `ml04_shap`, `ml04_ratiokey`, `ml04_repeats`, `ml04_figures`, `ml04_provenance`, `ml04_manifest`; for the run on the data as published, `run_ml04 --as-published` and then `ml04_manifest`. Each command gives its options in its module docstring. Every step refuses to run when files outside `runs/` are uncommitted, unless `--allow-dirty` is given, and records the commit in `run_config.json`.

## Data sources and licences

| Role in the article | Source |
|---|---|
| Training compilation (compressive and flexural strength), absolute masses | S. Mahjoubi, Y. Bao, "The key material properties of ultra-high-performance concrete (UHPC)", Mendeley Data, version 2 (2022), https://doi.org/10.17632/dd62d5hyzr.2 (data file identical to version 1) |
| Ratio-space release (external test set of the ratio arm) | the same repository, version 3 (2022), https://doi.org/10.17632/dd62d5hyzr.3 |
| Eleven laboratory mixtures | the experimental programme of the companion article: mixture proportions and mean 28-day strengths in its Table 3 |

The two public datasets are available on Mendeley Data under CC BY 4.0. The files of this repository that hold their records — the input matrices and the per-record prediction files of the run folders — keep the licence of their source.

## The laboratory mixtures

`data/raw/tierC_targets_C6.csv` is the target file of the companion's repository, unchanged: the 28-day strengths of the eleven laboratory mixtures. The specimen-level results of two mixtures, M010 and M011, and their standard deviations and coefficients of variation, are not included; their means are. Every laboratory target in this repository — in the input matrices `ArmA_MSU_*.csv` and `ArmB_MSU_*.csv` and in the column `y_true` of the prediction files — is the published mean of the companion article. The other columns of the laboratory matrices are the mixture proportions and specimen sizes of the companion's public input matrices (Arm A) and the ratios computed from them (Arm B).

The run records carry the SHA-256 of two input files that are not distributed: the laboratory workbook and the full target file used at run time. The published target file differs from the full one in the specimen-level, standard-deviation and coefficient-of-variation cells of M010 and M011, which are empty, and in three columns the pipeline does not read; the recorded hash therefore does not match the published file, while every target is the same. `scripts/data_prep.py` checks the target file against the constant `C6_SHA256`: in the code of record it is the hash of the full file; a later commit, which changes this one value, sets it to the hash of the published file, as in the companion's repository.

## What is not included

- The Excel workbooks the pipeline reads (above). The two public datasets are on Mendeley Data (see "Data sources and licences").
- Files of the companion study that this study does not read: its runners, its run folders and its checks are in the companion's repository.
- The run folders of an earlier version of this study, made before the data corrections of the companion study; the article reports none of their results.
- `scripts/ml04_conformal.py`, an earlier form of the band step that no command imports.

## Working labels

File names, code and run records use the working labels of the two studies: `ML04` is this study and `ML01` the companion study. "Part 4", "R2 Part 4", "Part 5.x", "R3 B2" and "R3 B3" name runs of the companion study (folders `runs/r2_part4`, `runs/r2_part5_*`, `runs/r3_b2_mlp` and `runs/r3_b3_normalised`, scripts `run_r2_part*.py` and `run_r3_b*.py` of its repository); `V1` and `V3` are versions 1 and 3 of the public dataset; `MSU` and "Tier C" mark the eleven laboratory mixtures; `C0` to `C6` are the data corrections described in the companion article; `KUCSC` is the campus of the corresponding author (Kasetsart University, Chalermphrakiat Sakon Nakhon Province Campus). `RUN_SPEC` in `ml04_manifest.py` is the authors' written specification of the runs; it is not part of this repository, and the run folders here do not record it. In the comments of the modules shared with the companion study, "the companion article" is the article of the companion study.

The first commit holds the code of the runs exactly as it was run, comments included; the comments and docstrings were reworded for publication in a later commit, without any change of code, and one commit pins the hash of the published target file (see "Commit identifiers"), so the wording of the first commit differs from that of the latest one.

## Commit identifiers

This repository was prepared for publication from the authors' working repository. Its first commit, `ac889c6` (`ac889c6fde7ccd2ed4c163ebe657cecb78fbd84b`), holds the code of the runs: every file of it is, byte for byte, the file of the working commit from which both runs were executed, `5651e12` (`5651e123283db720e18dbbdfa0d057d4c7247d80`), the identifier that the `run_config.json` files record. Files of the working commit that this study does not use are not carried, so the identifier is new. The later commits add the archived run outputs, set the hash of the published target file (one value in `scripts/data_prep.py`), add the analysis scripts with their outputs, reword comments, docstrings and the text of `DATA_SOURCES.md` and add one rule to `.gitignore`, without any change of code, and add this page and the licence.

The modules shared with the companion study are those of the parent of that working commit, `f5f8c4b`, which is commit `ad2e199` of the companion's repository; their earlier history is there. The grids are read from the companion's main run, recorded in the run records as `part4_commit` `a0e6faf`, which is `7c178a9` of the companion's repository. `docs/commit_map.tsv` gives the three identifiers in full.

## Cite

Please cite the article and the software archive.

The article:

> D. Melwani, K. Chaimoon, K. Lathong, V. Greepala, "Mixture representation in machine-learning prediction of ultra-high-performance concrete strength: a leakage-aware ratio-versus-mass benchmark with conformal uncertainty", *Results in Engineering*, submitted.

The software archive:

> Melwani D., Chaimoon K., Lathong K., Greepala V. Code and run records for "Mixture representation in machine-learning prediction of ultra-high-performance concrete strength: a leakage-aware ratio-versus-mass benchmark with conformal uncertainty" (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25578408

All versions: https://doi.org/10.5281/zenodo.25578407

## Licence

The code is released under the MIT License (see `LICENSE`). The data files keep the licences of their sources (see "Data sources and licences").
