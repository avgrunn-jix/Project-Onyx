# Onyx Kepler benchmark v9

A ready-to-use benchmark set for binary classification of Kepler transit signals from
pipeline version **v9** (`PIPELINE_VERSION = 9|quick=0|flatten_days=3|max_signals=4`, commit `04eaf3a`).

- **555 labelled signals** (CONFIRMED 278 / FALSE POSITIVE 277) on 482 KIC stars.
- **38 input features** of model `A0` (`onyx_features.compute_feature_columns(df, exclude_coverage=True)`).
- Star-grouped split `train / val / calib / test` = 274 / 82 / 80 / 119 signals,
  with **no** KIC overlap between parts (a star falls entirely into one part).
- 13 shared-ephemeris clusters (50 stars) lie entirely within a single part.
- The 4 `catalog_koi_fpflag_*` columns are catalogue metadata and **are not model features**.

## What is excluded from the set

Of the 3220 extracted signals, only `MATCHED` signals with a CONFIRMED or FALSE POSITIVE
disposition entered the set (555). Excluded: `UNMATCHED` (2451), `HARMONIC` (92),
`KOI-CANDIDATE` (118), and the 4 signals of the showcase system Kepler-80 (KIC 4852528);
they take no part in training, calibration, or metrics.

## Files

| File | Contents |
|---|---|
| `onyx_kepler_benchmark_v9.csv` | 555 signals × (6 + 38 + 4) columns. |
| `benchmark_splits.csv` | One row per KIC star: part, number of signals, ephemeris cluster number. |
| `benchmark_ephemeris_clusters.csv` | The 13 E1 shared-ephemeris clusters: member stars, part, median period. |
| `data_dictionary.csv` | All columns: type, units, group, whether the column is one of the 38 features, and in which A1–A7 ablations it is removed. |

## Loading in pandas

```python
import pandas as pd

df = pd.read_csv('onyx_kepler_benchmark_v9.csv')
features = [c for c in df.columns
            if c not in ('signal_id', 'kic', 'ephemeris_cluster_id', 'split', 'label', 'y')
            and not c.startswith('catalog_')]
assert len(features) == 38

X, y = df[features], df['y']

# 1) no star appears in more than one part
parts = {name: set(g['kic']) for name, g in df.groupby('split')}
names = sorted(parts)
assert all(parts[a].isdisjoint(parts[b])
           for i, a in enumerate(names) for b in names[i + 1:])

# 2) catalogue metadata never reaches the feature matrix
assert not any(c.startswith('catalog_') for c in features)
```

## Usage rules

- The split is **fixed**: `test` is unlocked once; tuning hyperparameters or thresholds on
  `test` is not permitted. For your own experiments use `train` / `val` and calibrate
  thresholds on `calib`.
- Cross-validation must be grouped **by `kic`** (StratifiedGroupKFold), otherwise the
  metrics are inflated.
- `ephemeris_cluster_id` is useful as a second grouping variable: stars of the same cluster
  are not independent.

## Provenance

The set was assembled by `release_v9/build_release_v9.py` from the artefacts of the v9 run:
`features_demo.csv` (extraction, sha256 `3cd3250b856a3454f719e62fc9c60382eb8a668eb1fe6c5bb553631075786e64`), `e1_signal_registry.csv`,
`e1_split_stars.csv`, `split_calib_ids.csv`, `split_test_ids.csv`, `e1_provenance.json`.
The full reproduction pipeline is described in `docs/REPRODUCIBILITY.md`.

## Licence

The data are distributed under the **CC-BY-4.0** licence (Creative Commons Attribution 4.0
International) and the project code under the **MIT** licence. See `LICENSE`.

When using this material, please cite `CITATION.cff` (E. R. Galyautdinov, M. Yu. Zarubin,
Project-Onyx v9, https://github.com/avgrunn-jix/Project-Onyx).
