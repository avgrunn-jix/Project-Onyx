# Reproducibility of the Project-Onyx v9 results

This document specifies everything required to reproduce the v9 numbers exactly, and how
the integrity of the artefacts is verified.

## 1. Release point

| Parameter | Value |
|---|---|
| Commit at which the E3/E4 system was frozen | `04eaf3a534b691a65faae7e9b1a73883db9a5b2d` (short: `04eaf3a`) |
| Commit that produced the extraction (`run_commit.txt`) | `4159fab07c58d89fe1624abf7bc7ada2f786a090` |
| Pipeline version | `9|quick=0|flatten_days=3|max_signals=4` |
| `PIPELINE_VERSION` in `onyx_features.py` | `9` |
| Seed | `42` |
| Single evaluation on test | `e34_test_run.json`: `head = decision_commit = 04eaf3a`, `rerun = false` |

> Feature extraction was performed at `4159fab`, while E3/E4 was frozen at `04eaf3a`
> (the next commit, which adds `e34_frozen.json`, the model hashes, and `E34_decision.md`).
> `verify_reproducibility.py` checks exactly these two commits.

## 2. Extraction configuration

```
--marked-stars 1000 --unmarked-stars 1000 --seed 42 --showcase-star 4852528
--workers 16 --max-download-workers 4 --target-precision 0.9 --threshold-criterion point
--min-depth-ppm 30.0 --star-timeout 1800.0 --flatten-days 3.0 --max-signals 4
--min-free-gb 5.0 --checkpoint-every 250 --inverted-control
```

- Detrending: a window of **3.0 days** (physical days, not points), so the setting works
  equally well for Kepler (29.4 min) and TESS (2 min).
- Search: the full BLS grid (`frequency_factor = 500`), up to **4 signals** per star,
  thresholds SDE ≥ 7.0 and depth SNR ≥ 7.1, at least 3 observed transits.
- The pipeline version is written into every feature row and checked on resume: a file
  with a different `pipeline_version` halts the run (`--allow-legacy` turns this into a
  warning).

Result of the run: 2000 stars planned, 1976 processed, 24 failures ("Not enough valid
points"), 3220 signals (MATCHED 677, HARMONIC 92, UNMATCHED 2451).

## 3. Ephemeris grouping (essential for an honest split)

Rule E1 (`experiments/e1_split.py`, function `ephemeris_clusters`, thresholds
`EC_PERIOD_TOL` and `EC_PHASE_TOL`):

> Stars with labelled signals that agree in `bls_period_d` within **0.1 %** and in the
> `bls_epoch` phase within **5 % of the period**, if at least one signal of the pair has
> `koi_fpflag_ec = 1`, are merged into connected components; each cluster falls entirely
> into one part of the split.

In v9 this produced **13 clusters covering 50 stars**. Examples: `2571075 / 2708445 / 3336476`
(train, median period 1.891 d), `9592575 / 9592579` (test, 2.638 d),
`5201115 / 5288570 / 5288577` (calib, 1.729 d). The full list is in
`benchmark/benchmark_ephemeris_clusters.csv` and in the `ephemeris_clusters` field of
`e1_provenance.json`.

Without this grouping, signals from one physical object (an eclipsing binary visible on
several adjacent pixels) could fall into different parts and inflate the metrics.

Split: fractions **50 / 15 / 15 / 20 %** over stars with labelled signals, stratified by
stellar composition (CONFIRMED only / FALSE POSITIVE only / both classes), seed 42;
unlabelled stars and "CANDIDATE only" stars are distributed by a hash of `target_id`.

| Part | Signals | KIC stars |
|---|---|---|
| train | 274 | 242 |
| val | 82 | 72 |
| calib | 80 | 72 |
| test | 119 | 96 |
| **total** | **555** | **482** |

There are no KIC overlaps between parts (checked in E1, in `verify_reproducibility.py`,
and in `release_v9/build_release_v9.py`).

## 4. SHA-256 verification

All hashes are computed by `sha256_file_norm`: for `.csv`, `.json`, `.md`, `.txt`, `.py`
the **CRLF line endings are normalised to LF**; all other files are hashed byte for byte.
This makes the hashes independent of `core.autocrlf` on Windows.

What is verified:

1. `extraction_manifest.json` — SHA-256 of all extraction artefacts plus
   `pipeline_version`, `git_commit`, `git_dirty`, counters, and package versions.
2. `e34_frozen.json` — hashes of the **13 frozen models** (`frozen/*.joblib`), of the
   feature file (`3cd3250b…`), `e1_split_stars.csv` (`81917de0…`), `split_calib_ids.csv`
   (`ed6ccc79…`), `e2_best_params.json` (`5d1b8b6d…`), `e2_summary.json` (`858fec96…`),
   the calibration predictions (`c584d836…`), as well as the SHA-256 of five code modules
   (`e2_compare.py`, `e34_common.py`, `e34_freeze.py`, `e34_test.py`, `exp_common.py`).
3. `e34_test_run.json` — `split_test_ids.csv` (`604ecffe…`), `decision_commit`, and the
   `rerun` flag.
4. `e1_provenance.json` — `outputs_sha256` of all E1 outputs, including
   `split_test_ids.csv`, which must match the values in `e34_test_run.json`.

Running the check:

```bash
python experiments/verify_reproducibility.py \
    --extract-dir outputs/run_v9/demo_v9 \
    --e12-dir outputs/experiments_v9/e1_e2 \
    --e34-dir outputs/experiments_v9/e3_e4
```

The script is read-only: it writes nothing and retrains nothing. Any discrepancy yields
`FAIL` and return code 1. Lines marked `[WARN]` (for example, a missing `e34_test_run.json`
while the test split has not yet been unlocked) are not errors.

The release package additionally contains `SHA256SUMS.txt` — checksums of the archive and
of the key files — and, inside the archive, `SHA256SUMS.txt` for 38 key artefacts and
`MANIFEST.json` with the SHA-256 of every file in the tree.

## 5. Reproduction order

```bash
# 0. Environment
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# 1. E0: v9 feature extraction (the only step requiring network access and much time)
python main.py --mode demo --marked-stars 1000 --unmarked-stars 1000 --inverted-control \
    --workers 16 --max-download-workers 4 --flatten-days 3.0 --max-signals 4 \
    --output-dir outputs/run_v9/demo_v9

# 2. E1: star-grouped split and fixation of the 38 features
python experiments/e1_split.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2

# 3. E2: comparison of the 7 families on train (nested CV)
python experiments/e2_compare.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2
python experiments/e2_validate.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2

# 4. E3/E4: freeze of A0, baselines, ablations, and thresholds (test split still locked)
python experiments/e34_freeze.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 5. Commit E34_decision.md and e34_frozen.json — a prerequisite for step 6
git add outputs/experiments_v9/e3_e4 && git commit -m "E3/E4: frozen system"

# 6. E3/E4: the single evaluation on the test split
python experiments/e34_test.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 7. Verdicts on KOI-CANDIDATE signals (Table 26)
python experiments/e34_candidates.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 8. End-to-end verification
python experiments/verify_reproducibility.py --extract-dir outputs/run_v9/demo_v9 \
    --e12-dir outputs/experiments_v9/e1_e2 --e34-dir outputs/experiments_v9/e3_e4
```

Step 5 is mandatory: `e34_test.py` refuses to run if `E34_decision.md` is not committed,
if the working tree is not clean with respect to it and to `e34_frozen.json`, or if the
model hashes do not match the frozen ones. Re-running after the test split has been
inspected requires an explicit `--rerun-after-test-viewed` and is recorded by the `rerun`
flag in `e34_test_run.json`.

## 6. Hardware requirements and runtime

Measured on the v9 run (`summary.md`, `e2_summary.json`):

| Stage | Resources | Time |
|---|---|---|
| E0 extraction (2000 stars) | 16 processes, `--max-download-workers 4`, about 0.3–0.6 GB of disk per star for FITS | wall-clock **35 945.7 s ≈ 10.0 h**; total CPU time 562 999.8 s ≈ 156 CPU-h; orchestrator 106.1 s |
| E1 split | 1 core, ~3220 rows | seconds |
| E2 family comparison | `x86_64`, 16 logical cores, `threads_used = 1` | minutes (median training time of one model: lr 0.014 s, lgbm 0.013 s, xgb 0.116 s, rf 0.158 s, svm 0.077 s, mlp 0.352 s, xgb_ens 0.703 s) |
| E3/E4 freeze (8 variants × 20 models + 5 baselines) | 1–4 cores | tens of minutes |
| E3/E4 test (single pass) | 1 core | minutes |
| `e34_candidates.py` | 1 core | seconds |
| `verify_reproducibility.py` | 1 core | seconds |

Practical requirements:

- **Disk:** about 20 GB free (the FITS cache is deleted after extraction; the full v9 run
  produces ~100 MB of artefacts, of which 64 MB are the 13 `.joblib` models).
- **Memory:** 8 GB is sufficient; BLS is computed for one star per process.
- **Network:** access to MAST is required only for step 1. Steps 2–8 are fully offline and
  are reproduced from the bundled artefacts.
- **Verified package versions** — `release_v9/zenodo/Project-Onyx_v9/versions.txt`:
  Python 3.12.3, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.10.0,
  xgboost 3.4.1, lightgbm 4.7.0, lightkurve 2.6.0, astropy 8.0.3, shap 0.54.1.
  Other XGBoost versions may yield slightly different probabilities: check the hashes.

## 7. Expected values (reference points)

| Artefact | Reference value |
|---|---|
| Labelled signals | 555 (CONFIRMED 278, FALSE POSITIVE 277), 482 stars |
| Test split | 119 signals, 96 stars |
| ROC-AUC (A0, test) | 0.989 (0.976; 0.998) |
| Coverage at objective (a) | 98/119 = 0.824 (0.748; 0.894) |
| Precision on accepted signals | 0.990 (0.968; 1.000); 1 error out of 98 |
| Thresholds (a) | t₊ = 0.85, t₋ = 0.30, s₀ = 0.20 |
| Verdicts on 118 KOI-CANDIDATE signals | CANDIDATE 36, FALSE 10, REVIEW 72 |
| `features_demo.csv` sha256 | `3cd3250b856a3454f719e62fc9c60382eb8a668eb1fe6c5bb553631075786e64` |

## 8. Reproducibility limitations

- **Network and MAST.** A repeated extraction depends on archive availability and on the
  `lightkurve` version; if a star is unavailable it lands in `features_demo_failed.csv`
  and the counters change.
- **Floating point.** XGBoost with `tree_method = 'hist'` and `n_jobs = 1` is
  deterministic within the same environment; changing the version or the number of
  threads may alter the probabilities in the third or fourth significant digit.
- **The single-pass test is a protocol rule, not a technical constraint.** The script can
  be run again, but then `rerun = true`, and such a result must not be presented as a
  single-pass evaluation.
- **A small test set.** 119 signals on 96 stars: confidence intervals are wide, and
  differences between ablations are poorly resolved. Paired intervals of the differences
  are the appropriate quantity to inspect.
