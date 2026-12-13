# Project-Onyx architecture (v9)

This document describes how the code is organised and how the six stages of the v9
pipeline are connected (commit `04eaf3a`, `PIPELINE_VERSION = '9'`). All numbers are
taken from the artefacts of the v9 run.

## 1. Modules

| Module | Purpose |
|---|---|
| `1_data_extractor.py` | Download of light curves via `lightkurve`, detrending, iterative BLS search up to `--max-signals` signals per star, extraction of 38 features, control on an inverted light curve (`--inverted-control`), KOI matching, resumable runs. |
| `2_ml_pipeline.py` | Standalone ML pipeline: `train`, `predict`, `score-file`, `retrain`, `inject`, `transfer`, `extract` modes. Auxiliary; not used for the metrics reported in the manuscript. |
| `3_demo_pipeline.py` | Demo pipeline on a balanced sample of marked/unmarked stars: split in halves, ensemble training, `summary.md` report, and a "signal or noise" stage on inverted signals. |
| `main.py` | CLI orchestrator: `--mode {train,predict,score-file,retrain,inject,transfer,extract,demo}`, forwarding of flags to the scripts. |
| `onyx_features.py` | `PIPELINE_VERSION`, `EXCLUDE_COLS`/`COVERAGE_COLS`, `compute_feature_columns`, `is_koi_column`, `build_pipeline_version`, extraction manifest, and hashes (`sha256_file_norm`). |
| `onyx_report.py` | Metrics (ROC-AUC, AP, Brier, risk–coverage, AURC/AUGRC), abstention thresholds `select_abstention_thresholds`, feature groups (`STAR_FEATURE_COLS`, `GEOMETRY_COLS`, `CENTROID_COLS`, `SECONDARY_COLS`), SHAP tables, and KOI recovery tables. |
| `onyx_showcase.py` | Multi-panel showcase figure of Kepler-80 (KIC 4852528). |
| `onyx_console.py` | Progress bars, logging, and a single configuration of warnings. |
| `make_showcase.py` | Redrawing of the showcase figure from an existing run. |
| `experiments/` | The locked protocol of the manuscript (see below). |
| `tests/` | `pytest` automated tests, without network access. |
| `bench/` | Small bench for comparing search settings (7 Kepler stars). |

## 2. The six stages of the pipeline

```
E0 extraction → E1 split → E2 family selection → E3/E4 freeze → E3/E4 test → verification
```

### E0. Feature extraction (v9)

`main.py --mode demo` (or `3_demo_pipeline.py`) invokes `1_data_extractor.py` on
1000 marked + 1000 unmarked stars (seed 42, showcase star KIC 4852528).
Every star passes through: download → alignment and smoothing (window of 3 days) →
clipping of 5σ outliers → iterative BLS (SDE ≥ 7.0, SNR ≥ 7.1, ≥ 3 observed
transits) → period refinement → alias resolution → feature measurement.

Artefacts: `features_demo.csv` (3220 signals × 56 columns), `features_demo_inverted.csv`,
`diagnostics_stars.csv`, `koi_catalog_snapshot.csv`, `targets_manifest.csv`,
`folded_curves.npz`, `extraction_manifest.json` (SHA-256 of all artefacts, pipeline
version, commit, counters, package versions).

In the v9 run: 1976 of 2000 stars were processed (24 failures — "not enough valid
points"), 3220 signals, of which MATCHED 677 (CONFIRMED 282, FALSE POSITIVE 277,
CANDIDATE 118), HARMONIC 92, UNMATCHED 2451.

### E1. Star-grouped split (`experiments/e1_split.py`)

- The unit of splitting is the **KIC star**: all signals of a star fall into one part.
- Fractions 50 / 15 / 15 / 20 % (`train` / `val` / `calib` / `test`) are computed over
  stars with labelled signals, with stratification by the composition of the star
  (CONFIRMED only, FALSE POSITIVE only, both classes).
- **Ephemeris clusters**: stars with labelled signals that agree in
  `bls_period_d` within 0.1 % and in `bls_epoch` phase within 5 % of the period, if at
  least one signal of the pair has `koi_fpflag_ec = 1`, are merged into connected
  components and assigned entirely to one part. In v9: 13 clusters, 50 stars.
- Labels strictly: `MATCHED` + `CONFIRMED = 1`, `MATCHED` + `FALSE POSITIVE = 0`.
  `CANDIDATE` (118), `HARMONIC`, `UNMATCHED`, and Kepler-80 (4 signals) are excluded.
  Result: **555 signals** (278 / 277) on 482 stars.

Artefacts: `e1_signal_registry.csv` (3220 rows, status of each signal),
`e1_split_stars.csv` (2000 stars), `split_calib_ids.csv` (307 stars),
`split_test_ids.csv` (371 stars), `e1_feature_columns.json` (38 features),
`e1_balance.csv/.md` (KS test for imbalance), `e1_flow_table.md`, `e1_provenance.json`
(clustering rule, output hashes, seed, package versions).

### E2. Model-family selection (`experiments/e2_compare.py`)

- On `train` only: 274 signals, 242 stars, 5 repeats × `StratifiedGroupKFold(5)` with
  grouping by KIC, preprocessing performed inside each fold.
- Seven families: `lr`, `rf`, `xgb`, `lgbm`, `svm`, `mlp`, `xgb_ens`; 12 tuning trials
  per family.
- The rule is declared in the code **before** inspecting validation: a Pareto front over
  four axes (risk@0.70, AURC, spread of ROC-AUC across folds, training time), the leader
  by risk@0.70, statistical indistinguishability by paired bootstrap over stars, and
  then the simplest family in the order
  `lr < rf < xgb < lgbm < svm < mlp < xgb_ens`.

v9 result: `xgb`, `lgbm`, and `svm` are non-dominated; the leader by risk@0.70 is `svm`;
all three are statistically indistinguishable, so the simplest one was chosen —
**XGBoost**.
Artefacts: `e2_results.csv`, `e2_summary.json` (`chosen = xgb`), `e2_oof_predictions.csv`
(sha256 `b3330df1…`), `e2_best_params.json`, `E2_decision.md`, `e2_validation.json`,
`table1.md`, `table2.md`, `table2b.md`, `e2_bins.md`.

### E3/E4. Freeze (`experiments/e34_freeze.py`)

Before the test split is unlocked, the following are fixed:

- **A0** — star-bagged XGBoost: 20 models, each on a bootstrap sample of stars (all
  signals of a star kept together), hyperparameters from `e2_best_params.json`
  (`params.xgb`), median imputation, without logarithm or standardisation. Fitted on
  `train + val` (356 signals, 314 stars), `p̂` is the mean of the probabilities, `s` is
  their standard deviation (ddof = 0).
- **Five baselines**: majority, single_feature, lr4, xgb_ens, single_selected.
- **Ablations A0–A7** (removal of feature groups, see `docs/FEATURES.md`).
- **Abstention thresholds** `(t₊, t₋, s₀)` for the primary objective (a) on the
  calibration part (80 signals, 72 stars): t₊ = 0.85, t₋ = 0.30, s₀ = 0.20.
- **Conformal quantiles** (common/mondrian, α = 0.10 and 0.05).

Artefacts: `E34_decision.md`, `e34_frozen.json` (13 model hashes, hashes of the data and
of the code, threshold grids, ablation definitions), `frozen/*.joblib` (13 models),
`e34_calib_predictions.csv`, `shap_a0_fit.csv`, `preproc_check.*`.

### E3/E4. Test (`experiments/e34_test.py`)

A protective `guard` check: `E34_decision.md` is committed, the working tree is clean,
and all 13 SHA-256 values of the models, the feature files and the split, of the E2
parameters, and of the code match. Only after that is `split_test_ids.csv` read once
(`rerun = false` in `e34_test_run.json`).

v9 result (119 signals, 96 stars): ROC-AUC 0.989 (0.976; 0.998), AP 0.991,
Brier 0.043; coverage 98/119 = 0.824; precision on accepted signals 0.990 (1 error).
Artefacts: `E34_test_report.md`, `table_e4.md`, `e34_test_results.json`,
`e34_test_predictions.csv`, `test_errors.csv`, `reliability_test.png`,
`risk_coverage_test.png`.

### Candidates (`experiments/e34_candidates.py`)

The script applies the frozen A0 and the thresholds of objective (a) to 118 KOI-CANDIDATE
signals (111 stars) without using any labels. Verdict distribution: **CANDIDATE 36**,
FALSE 10, REVIEW 72. This is Table 26 — prioritised candidates for further
verification, not confirmed planets. Artefacts: `candidate_verdicts.csv`,
`candidate_verdicts.md`, `candidate_scores.csv` (E1/E2), `candidate_summary.md`.

### Verification (`experiments/verify_reproducibility.py`)

A read-only check of the whole chain: the extraction manifest and artefact hashes,
disjointness of the star-based split, agreement of the hashes of the frozen models and
data with `e34_frozen.json`, the metadata of the single test evaluation, and agreement of
the `split_test_ids.csv` hashes between `e1_provenance.json` and `e34_test_run.json`.
Return code 1 on any `FAIL`.

## 3. Data flow

```
MAST/FITS ──► 1_data_extractor ──► features_demo.csv ──┐
                                   extraction_manifest  │
data/labels/kepler_labels.csv ─────────────────────────┤
                                                       ▼
                                        e1_split.py ──► split_*_ids.csv
                                                        e1_signal_registry.csv
                                                        e1_feature_columns.json
                                                       ▼
                                        e2_compare.py ──► e2_summary.json (chosen=xgb)
                                                          e2_best_params.json
                                                       ▼
                                        e34_freeze.py ──► e34_frozen.json + frozen/*.joblib
                                                          E34_decision.md
                                                       ▼
                                        e34_test.py  ──► e34_test_results.json
                                                          E34_test_report.md
                                                       ▼
                                        e34_candidates.py ──► candidate_verdicts.csv
                                                       ▼
                                        verify_reproducibility.py ──► PASS/FAIL
```

## 4. Principles embedded in the architecture

1. **Star-level grouping everywhere.** The split, cross-validation, bootstrap intervals,
   and bagging are all performed at the level of KIC; signals of the same star are not
   independent.
2. **The test split is evaluated once.** The test part is read only in `e34_test.py`,
   after the commit and hash checks; a repeated run requires an explicit
   `--rerun-after-test-viewed`.
3. **No leakage of catalogue rules.** All `koi_*` columns are discarded from the
   features (`onyx_features.is_koi_column`), so the `koi_fpflag_*` flags never reach the
   model; centroid and secondary features are analysed separately through the ablations.
4. **Abstention from a decision.** A `REVIEW` verdict is issued instead of guessing when
   `p̂` lies in the middle of the range or when the spread `s` across models is large.
5. **Verifiability.** Every stage writes the SHA-256 of its inputs and outputs
   (`sha256_file_norm`: CRLF→LF line endings for text files).
