# Table 26. Prioritised KOI-CANDIDATE signals (v9)

Source: `experiments_v9/e3_e4/candidate_verdicts.csv` of the v9 run (commit `04eaf3a`,
pipeline `9|quick=0|flatten_days=3|max_signals=4`). System: frozen `A0` — star-bagged XGBoost (20 models, 38 features,
median imputation), objective (a) thresholds `t+ = 0.85, t- = 0.30, s0 = 0.20`.

> **Caveat.** These are prioritised KOI-CANDIDATE signals for further follow-up rather
> than confirmed planets. The signals carry no ground-truth labels (KOI disposition —
> CANDIDATE), so `p_hat` is the model probability of the CONFIRMED class, not a measured
> accuracy. These signals took no part in training, calibration, threshold selection, or
> metric computation.

## Columns

| Column | Type | Description |
|---|---|---|
| `rank` | int | Position in the priority list (1 — highest priority). |
| `signal_id` | str | Signal identifier in the Onyx pipeline: `<KIC>_<signal index of the star>`. |
| `kic` | int | Kepler star number (KIC). The 36 signals belong to 34 distinct stars. |
| `period_d` | float | BLS period of the signal, days. |
| `p_hat` | float | Mean over the 20 bagged models of p(CONFIRMED). |
| `s` | float | Standard deviation of `p_hat` across the 20 models (ddof = 0), a measure of instability. |
| `verdict` | str | A0 verdict for objective (a); in this file always `CANDIDATE` (p̂ ≥ t+ and s ≤ s0). |
| `pipeline_version` | str | Pipeline version: `v9`. |
| `commit` | str | Commit at which the system was frozen: `04eaf3a`. |

## Row order

Sorting: `p_hat` descending, ties broken by `s` ascending, then `kic` and `signal_id`.
The set of rows equals the subset of `candidate_verdicts.csv` whose source verdict column
(`verdict`) equals `CANDIDATE` (36 signals; cross-checked against the distribution in
`candidate_verdicts.md`: CANDIDATE 36 / FALSE 10 / REVIEW 72 out of 118 signals).

## Distribution across parts of the stellar split

| Part | CANDIDATE |
|---|---|
| val | 6 |
| calib | 3 |
| train | 21 |
| test | 6 |

## Files

- `table26_prioritized_candidates.csv` — machine-readable table (36 rows).
- `table26_prioritized_candidates.json` — the same rows plus metadata (thresholds, commit, ordering).
