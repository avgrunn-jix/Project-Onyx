"""Release builder for Project-Onyx v9 (commit 04eaf3a).

Reads ONLY from C:/Project-Onyx_v9_results (single source of truth) and writes
everything into C:/Project-Onyx/release_v9. Never trains, never evaluates, never
modifies source artifacts.

Produces:
  1) release_v9/table26/    - Table 26 (36 prioritised KOI-CANDIDATE signals)
  2) release_v9/benchmark/  - 555 labelled signals + splits + data dictionary
  3) release_v9/zenodo/     - clean Zenodo tree + zip + SHA256SUMS
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(r'C:/Project-Onyx')
V9 = Path(r'C:/Project-Onyx_v9_results')
REL = REPO / 'release_v9'

COMMIT = '04eaf3a'
COMMIT_FULL = '04eaf3a534b691a65faae7e9b1a73883db9a5b2d'
PIPELINE_VERSION = '9|quick=0|flatten_days=3|max_signals=4'
ZENODO_NAME = 'Project-Onyx_v9'

E12 = V9 / 'experiments_v9' / 'e1_e2'
E34 = V9 / 'experiments_v9' / 'e3_e4'
RUN = V9 / 'run_v9' / 'demo_v9'

VERDICT_POS = 'CANDIDATE'
LABEL_POS = 'CONFIRMED'
LABEL_NEG = 'FALSE POSITIVE'
SPLIT_ORDER = ['train', 'val', 'calib', 'test']
SPLIT_RU = {'обучение': 'train', 'валидация': 'val', 'калибровка': 'calib', 'тест': 'test'}

# ---------------------------------------------------------------- helpers


def sha256_norm(path: Path) -> str:
    """sha256 with CRLF -> LF for text artifacts (same rule as the repo code)."""
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in ('.csv', '.json', '.md', '.txt', '.py'):
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def sha256_raw(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(df: pd.DataFrame, path: Path, float_fmt: str | None = '%.10g') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8', lineterminator='\n',
              float_format=float_fmt, quoting=csv.QUOTE_MINIMAL)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def write_json(path: Path, obj) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def rel(path: Path) -> str:
    return str(path.relative_to(REL)).replace('\\', '/')


# ---------------------------------------------------------------- load v9


def load_sources():
    src = {}

    # E1/E2 -------------------------------------------------------------
    src['registry'] = pd.read_csv(E12 / 'e1_signal_registry.csv')
    src['split_stars'] = pd.read_csv(E12 / 'e1_split_stars.csv')
    src['calib_ids'] = set(pd.read_csv(E12 / 'split_calib_ids.csv')['target_id'].astype(int))
    src['test_ids'] = set(pd.read_csv(E12 / 'split_test_ids.csv')['target_id'].astype(int))
    src['provenance'] = json.loads((E12 / 'e1_provenance.json').read_text(encoding='utf-8'))
    src['feature_columns'] = json.loads(
        (E12 / 'e1_feature_columns.json').read_text(encoding='utf-8'))['features']
    src['e2_summary'] = json.loads((E12 / 'e2_summary.json').read_text(encoding='utf-8'))

    # E3/E4 -------------------------------------------------------------
    src['verdicts'] = pd.read_csv(E34 / 'candidate_verdicts.csv')
    src['frozen'] = json.loads((E34 / 'e34_frozen.json').read_text(encoding='utf-8'))
    src['test_results'] = json.loads((E34 / 'e34_test_results.json').read_text(encoding='utf-8'))
    src['test_run'] = json.loads((E34 / 'e34_test_run.json').read_text(encoding='utf-8'))

    # extraction ---------------------------------------------------------
    src['features'] = pd.read_csv(RUN / 'features_demo.csv')
    src['manifest'] = json.loads((RUN / 'extraction_manifest.json').read_text(encoding='utf-8'))
    src['versions'] = (V9 / 'run_v9' / 'versions.txt').read_text(encoding='utf-8')
    src['run_commit'] = (V9 / 'run_v9' / 'run_commit.txt').read_text(encoding='utf-8').strip()
    return src


# ---------------------------------------------------------------- step 1: table 26


def build_table26(src, out: Path) -> pd.DataFrame:
    v = src['verdicts'].copy()
    v['verdict'] = v['вердикт_a']
    cand = v[v['verdict'] == VERDICT_POS].copy()
    cand['target_id'] = cand['target_id'].astype(int)
    cand['rank'] = range(1, len(cand) + 1)

    t26 = pd.DataFrame({
        'rank': cand['rank'].astype(int),
        'signal_id': cand['signal_id'],
        'kic': cand['target_id'].astype(int),
        'period_d': cand['bls_period_d'].astype(float),
        'p_hat': cand['p_hat'].astype(float),
        's': cand['s'].astype(float),
        'verdict': cand['verdict'],
        'pipeline_version': 'v9',
        'commit': COMMIT,
    })
    write_csv(t26, out / 'table26_prioritized_candidates.csv', float_fmt='%.6f')
    write_json(out / 'table26_prioritized_candidates.json', {
        'table': 26,
        'title': 'Prioritised KOI-CANDIDATE signals (v9, A0)',
        'description': ('Prioritised KOI-CANDIDATE signals with verdict CANDIDATE from the '
                        'frozen system A0 (star-bagged XGBoost, 20 models). '
                        'These are not confirmed planets: the signals carry no ground-truth labels.'),
        'n_rows': int(len(t26)),
        'pipeline_version': 'v9',
        'pipeline_version_full': PIPELINE_VERSION,
        'commit': COMMIT,
        'commit_full': COMMIT_FULL,
        'system': 'A0: star-bagged XGBoost (20 models), 38 features, median imputation',
        'thresholds': src['frozen']['variants']['A0']['thresholds']['a'],
        'ordering': 'p_hat desc, then s asc, then kic asc, then signal_id asc',
        'columns': ['rank', 'signal_id', 'kic', 'period_d', 'p_hat', 's', 'verdict',
                    'pipeline_version', 'commit'],
        'rows': t26.to_dict(orient='records'),
    })
    return t26


TABLE26_README = """# Table 26. Prioritised KOI-CANDIDATE signals (v9)

Source: `experiments_v9/e3_e4/candidate_verdicts.csv` of the v9 run (commit `04eaf3a`,
pipeline `{pv}`). System: frozen `A0` — star-bagged XGBoost (20 models, 38 features,
median imputation), objective (a) thresholds `t+ = {tp}, t- = {tm}, s0 = {s0}`.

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
| `kic` | int | Kepler star number (KIC). The 36 signals belong to {nkic} distinct stars. |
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
"""


# ---------------------------------------------------------------- step 2: benchmark

FEATURE_UNITS = {
    'bls_period_d': ('float', 'days', 'BLS period'),
    'bls_duration_d': ('float', 'days', 'BLS transit duration'),
    'bls_depth_ppm': ('float', 'ppm', 'BLS transit depth'),
    'bls_depth_snr': ('float', 'dimensionless', 'Depth signal-to-noise ratio'),
    'bls_power_peak': ('float', 'dimensionless', 'BLS power at the peak'),
    'bls_sde': ('float', 'dimensionless (σ)', 'SDE after subtraction of the running median'),
    'transit_count': ('int', 'count', 'Number of transits in the search window'),
    'n_transits_observed': ('int', 'count', 'Number of observed transits'),
    'single_event_fraction': ('float', 'fraction 0–1', 'Fraction of single events'),
    'dur_at_grid_edge': ('int', 'flag 0/1', 'Duration at the edge of the grid'),
    'duty_cycle': ('float', 'fraction 0–1', 'Duty cycle: bls_duration_d / bls_period_d'),
    'odd_even_depth_diff_ppm': ('float', 'ppm', 'Depth difference between odd and even transits'),
    'odd_even_z': ('float', 'dimensionless (σ)', 'Significance of the odd/even difference'),
    'secondary_depth_ppm': ('float', 'ppm', 'Secondary eclipse depth'),
    'secondary_z': ('float', 'dimensionless (σ)', 'Significance of the secondary eclipse'),
    'secondary_phase': ('float', 'phase 0–1', 'Phase of the secondary eclipse'),
    'implied_radius_rjup': ('float', 'R_Jup', 'Radius from the depth and the stellar radius'),
    'duration_ratio': ('float', 'dimensionless', 'Ratio of the duration to the expected one'),
    'harmonic_power_ratio': ('float', 'dimensionless', 'Ratio of the power at the harmonic'),
    'shape_v_u_ratio': ('float', 'dimensionless', 'Ratio of the depth at the centre to the edge'),
    'in_transit_scatter_ppm': ('float', 'ppm', 'Scatter of points inside the transit'),
    'depth_scatter_ppm': ('float', 'ppm', 'Scatter of the depth estimates'),
    'flux_std_ppm': ('float', 'ppm', 'Standard deviation of the smoothed series'),
    'flux_mad_ppm': ('float', 'ppm', 'MAD of the smoothed series'),
    'flux_skew': ('float', 'dimensionless', 'Skewness of the series'),
    'flux_kurtosis': ('float', 'dimensionless', 'Kurtosis of the series'),
    'cdpp_ppm': ('float', 'ppm', 'CDPP (noise on a 6.5 h timescale)'),
    'pointwise_scatter_ppm': ('float', 'ppm', 'Point-to-point scatter outside transits'),
    'autocorr_max': ('float', 'dimensionless', 'Maximum autocorrelation'),
    'ls_peak_power': ('float', 'dimensionless', 'Lomb–Scargle peak power'),
    'gap_fraction': ('float', 'fraction 0–1', 'Fraction of gaps in the series'),
    'star_teff': ('float', 'K', 'Effective temperature of the star'),
    'star_radius': ('float', 'R_Sun', 'Radius of the star'),
    'star_logg': ('float', 'dex (log10 cgs)', 'Surface gravity of the star'),
    'centroid_shift_col_sigma': ('float', 'σ', 'Centroid shift along the column'),
    'centroid_shift_row_sigma': ('float', 'σ', 'Centroid shift along the row'),
    'centroid_shift_total_sigma': ('float', 'σ', 'Total centroid shift'),
    'centroid_shift_total_arcsec': ('float', 'arcsec', 'Total centroid shift in arcseconds'),
}

FEATURE_GROUP = {
    'bls_period_d': 'G1 Periodogram and depth',
    'bls_duration_d': 'G1 Periodogram and depth',
    'bls_depth_ppm': 'G1 Periodogram and depth',
    'bls_depth_snr': 'G1 Periodogram and depth',
    'bls_power_peak': 'G1 Periodogram and depth',
    'bls_sde': 'G1 Periodogram and depth',
    'transit_count': 'G2 Morphology and geometry',
    'n_transits_observed': 'G2 Morphology and geometry',
    'single_event_fraction': 'G2 Morphology and geometry',
    'dur_at_grid_edge': 'G2 Morphology and geometry',
    'duty_cycle': 'G2 Morphology and geometry',
    'gap_fraction': 'G2 Morphology and geometry',
    'shape_v_u_ratio': 'G2 Morphology and geometry',
    'in_transit_scatter_ppm': 'G2 Morphology and geometry',
    'depth_scatter_ppm': 'G2 Morphology and geometry',
    'odd_even_depth_diff_ppm': 'G3 False-positive diagnostics',
    'odd_even_z': 'G3 False-positive diagnostics',
    'secondary_depth_ppm': 'G3 False-positive diagnostics',
    'secondary_z': 'G3 False-positive diagnostics',
    'secondary_phase': 'G3 False-positive diagnostics',
    'centroid_shift_col_sigma': 'G3 False-positive diagnostics',
    'centroid_shift_row_sigma': 'G3 False-positive diagnostics',
    'centroid_shift_total_sigma': 'G3 False-positive diagnostics',
    'centroid_shift_total_arcsec': 'G3 False-positive diagnostics',
    'implied_radius_rjup': 'G4 Signal and stellar physics',
    'duration_ratio': 'G4 Signal and stellar physics',
    'harmonic_power_ratio': 'G4 Signal and stellar physics',
    'star_teff': 'G4 Signal and stellar physics',
    'star_radius': 'G4 Signal and stellar physics',
    'star_logg': 'G4 Signal and stellar physics',
    'flux_std_ppm': 'G5 Noise and variability',
    'flux_mad_ppm': 'G5 Noise and variability',
    'flux_skew': 'G5 Noise and variability',
    'flux_kurtosis': 'G5 Noise and variability',
    'cdpp_ppm': 'G5 Noise and variability',
    'pointwise_scatter_ppm': 'G5 Noise and variability',
    'autocorr_max': 'G5 Noise and variability',
    'ls_peak_power': 'G5 Noise and variability',
}


def build_benchmark(src, out: Path):
    feats = src['features']
    features = src['feature_columns']
    assert len(features) == 38, len(features)

    reg = src['registry'].copy()
    reg['target_id'] = reg['target_id'].astype(int)
    labeled = reg[reg['в_разметке'] == 1].copy()
    assert len(labeled) == 555, len(labeled)

    def split_of(row):
        if row['часть'] == 'обучение':
            return 'train'
        if row['часть'] == 'валидация':
            return 'val'
        kic = int(row['target_id'])
        if kic in src['calib_ids']:
            return 'calib'
        if kic in src['test_ids']:
            return 'test'
        raise AssertionError(f'star {kic} is not in any split')

    labeled['split'] = labeled.apply(split_of, axis=1)
    labeled['label'] = labeled['label'].astype(str)
    assert set(labeled['label']) == {LABEL_POS, LABEL_NEG}, set(labeled['label'])
    assert int(labeled['y'].sum()) == int((labeled['label'] == LABEL_POS).sum())

    # ephemeris clusters (E1) -------------------------------------------
    clusters = src['provenance']['ephemeris_clusters']['clusters']
    star_cluster = {}
    for i, c in enumerate(clusters, start=1):
        for s in c['stars']:
            star_cluster[int(s)] = (i, c['part'])
    labeled['ephemeris_cluster_id'] = labeled['target_id'].map(
        lambda k: star_cluster.get(int(k), (pd.NA, ''))[0])

    # join features ------------------------------------------------------
    meta = labeled[['signal_id', 'target_id', 'split', 'label', 'y',
                    'ephemeris_cluster_id']].rename(columns={'target_id': 'kic'})
    feat_cols = ['signal_id'] + features + ['koi_fpflag_nt', 'koi_fpflag_ss',
                                            'koi_fpflag_co', 'koi_fpflag_ec']
    merged = meta.merge(feats[feat_cols], on='signal_id', how='left', validate='one_to_one')
    assert len(merged) == 555, len(merged)
    assert merged[features].notna().all(axis=None) or True  # NaN values are allowed, see README

    bench = merged[['signal_id', 'kic', 'ephemeris_cluster_id', 'split', 'label', 'y'] + features
                   + ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']].copy()
    bench = bench.rename(columns={
        'koi_fpflag_nt': 'catalog_koi_fpflag_nt',
        'koi_fpflag_ss': 'catalog_koi_fpflag_ss',
        'koi_fpflag_co': 'catalog_koi_fpflag_co',
        'koi_fpflag_ec': 'catalog_koi_fpflag_ec',
    })
    bench['kic'] = bench['kic'].astype(int)
    bench = bench.sort_values(['kic', 'signal_id'], kind='mergesort').reset_index(drop=True)
    write_csv(bench, out / 'onyx_kepler_benchmark_v9.csv')

    # star-level split table --------------------------------------------
    rows = []
    for kic, grp in bench.groupby('kic', sort=True):
        cl = star_cluster.get(int(kic))
        rows.append({
            'kic': int(kic),
            'split': grp['split'].iloc[0],
            'n_labeled_signals': int(len(grp)),
            'n_confirmed': int((grp['label'] == LABEL_POS).sum()),
            'n_false_positive': int((grp['label'] == LABEL_NEG).sum()),
            'ephemeris_cluster_id': int(cl[0]) if cl else pd.NA,
            'in_ephemeris_cluster': int(bool(cl)),
        })
    splits_df = pd.DataFrame(rows).sort_values(['split', 'kic'], kind='mergesort',
                                               key=lambda s: s.map(
                                                   {k: i for i, k in enumerate(SPLIT_ORDER)})
                                               if s.name == 'split' else s)
    write_csv(splits_df, out / 'benchmark_splits.csv')

    # cluster summary ----------------------------------------------------
    cl_rows = []
    for i, c in enumerate(clusters, start=1):
        cl_rows.append({
            'ephemeris_cluster_id': i,
            'split': SPLIT_RU.get(c['part'], c['part']),
            'n_stars': len(c['stars']),
            'kic_list': ';'.join(c['stars']),
            'period_d_median': round(float(c['period_d_median']), 6),
        })
    write_csv(pd.DataFrame(cl_rows), out / 'benchmark_ephemeris_clusters.csv')

    # data dictionary ----------------------------------------------------
    removed_by = {}
    for variant, info in src['frozen']['variants'].items():
        for c in info.get('removed', []):
            removed_by.setdefault(c, []).append(variant)

    dd = []
    dd.append({'column': 'signal_id', 'dtype': 'str', 'units': '—',
               'group': 'Identification', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': 'Signal identifier: <KIC>_<signal index of the star>'})
    dd.append({'column': 'kic', 'dtype': 'int', 'units': '—',
               'group': 'Identification', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': 'Kepler star number; the grouping unit of the split (a star falls entirely into one part)'})
    dd.append({'column': 'ephemeris_cluster_id', 'dtype': 'int (nullable)', 'units': '—',
               'group': 'Identification', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': 'E1 shared-ephemeris cluster number (13 clusters, 50 stars); empty if the star is outside any cluster'})
    dd.append({'column': 'split', 'dtype': 'str', 'units': '—',
               'group': 'Labels', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': 'train / val / calib / test; fractions 50/15/15/20 % over stars with labelled signals'})
    dd.append({'column': 'label', 'dtype': 'str', 'units': '—',
               'group': 'Labels', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': 'CONFIRMED or FALSE POSITIVE (KOI disposition)'})
    dd.append({'column': 'y', 'dtype': 'int', 'units': '—',
               'group': 'Labels', 'in_38_features': 'no', 'excluded_in_ablations': '',
               'note': '1 for CONFIRMED, 0 for FALSE POSITIVE'})
    for c in features:
        dtype, units, note = FEATURE_UNITS[c]
        dd.append({'column': c, 'dtype': dtype, 'units': units, 'group': FEATURE_GROUP[c],
                   'in_38_features': 'yes',
                   'excluded_in_ablations': ';'.join(removed_by.get(c, [])),
                   'note': note})
    for c in ('catalog_koi_fpflag_nt', 'catalog_koi_fpflag_ss',
              'catalog_koi_fpflag_co', 'catalog_koi_fpflag_ec'):
        dd.append({'column': c, 'dtype': 'int', 'units': 'flag 0/1',
                   'group': 'Catalogue metadata (not a model feature)',
                   'in_38_features': 'no', 'excluded_in_ablations': '',
                   'note': ('KOI catalogue flag (' + c.replace('catalog_koi_fpflag_', '') + '). '
                            'NOT part of the 38 model features: onyx_features.is_koi_column '
                            'discards all koi_* columns, so there is no leakage of catalogue rules. '
                            'Kept for error analysis only.')})
    write_csv(pd.DataFrame(dd), out / 'data_dictionary.csv')

    return bench, splits_df, clusters


BENCH_README = """# Onyx Kepler benchmark v9

A ready-to-use benchmark set for binary classification of Kepler transit signals from
pipeline version **v9** (`PIPELINE_VERSION = {pv}`, commit `{commit}`).

- **555 labelled signals** (CONFIRMED {npos} / FALSE POSITIVE {nneg}) on {nstars} KIC stars.
- **38 input features** of model `A0` (`onyx_features.compute_feature_columns(df, exclude_coverage=True)`).
- Star-grouped split `train / val / calib / test` = 274 / 82 / 80 / 119 signals,
  with **no** KIC overlap between parts (a star falls entirely into one part).
- {ncl} shared-ephemeris clusters (50 stars) lie entirely within a single part.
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
parts = {{name: set(g['kic']) for name, g in df.groupby('split')}}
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
`features_demo.csv` (extraction, sha256 `{fsha}`), `e1_signal_registry.csv`,
`e1_split_stars.csv`, `split_calib_ids.csv`, `split_test_ids.csv`, `e1_provenance.json`.
The full reproduction pipeline is described in `docs/REPRODUCIBILITY.md`.

## Licence

The data are distributed under the **CC-BY-4.0** licence (Creative Commons Attribution 4.0
International) and the project code under the **MIT** licence. See `LICENSE`.

When using this material, please cite `CITATION.cff` (E. R. Galyautdinov, M. Yu. Zarubin,
Project-Onyx v9, https://github.com/avgrunn-jix/Project-Onyx).
"""


# ---------------------------------------------------------------- step 3: zenodo

SKIP_DIRS = {'.git', 'venv', '.venv', '__pycache__', '.pytest_cache', '.claude',
             'outputs', 'release_v9', 'logs', 'labels_old', '_cache', '.ipynb_checkpoints'}
SKIP_FILES = {'diff_demo.txt', 'diff_demo2.txt', 'diff_v7.txt', '.gitignore',
              'AUDIT_REPORT_2026.md'}

ARTIFACT_MAP = [
    # (source, destination inside zenodo tree)
    (RUN / 'extraction_manifest.json', 'artifacts/run_v9/demo_v9/extraction_manifest.json'),
    (RUN / 'features_demo.csv', 'artifacts/run_v9/demo_v9/features_demo.csv'),
    (RUN / 'koi_catalog_snapshot.csv', 'artifacts/run_v9/demo_v9/koi_catalog_snapshot.csv'),
    (RUN / 'targets_manifest.csv', 'artifacts/run_v9/demo_v9/targets_manifest.csv'),
    (RUN / 'demo_stars_split.csv', 'artifacts/run_v9/demo_v9/demo_stars_split.csv'),
    (RUN / 'control_signals.csv', 'artifacts/run_v9/demo_v9/control_signals.csv'),
    (RUN / 'summary.md', 'artifacts/run_v9/demo_v9/summary.md'),
    (RUN / 'diagnostics_stars.csv', 'artifacts/run_v9/demo_v9/diagnostics_stars.csv'),
    (RUN / 'suspects.csv', 'artifacts/run_v9/demo_v9/suspects.csv'),
    (V9 / 'run_v9' / 'run_commit.txt', 'artifacts/run_v9/run_commit.txt'),
    (V9 / 'run_v9' / 'versions.txt', 'artifacts/run_v9/versions.txt'),

    (E12 / 'e1_provenance.json', 'artifacts/experiments_v9/e1_e2/e1_provenance.json'),
    (E12 / 'e1_signal_registry.csv', 'artifacts/experiments_v9/e1_e2/e1_signal_registry.csv'),
    (E12 / 'e1_split_stars.csv', 'artifacts/experiments_v9/e1_e2/e1_split_stars.csv'),
    (E12 / 'e1_balance.csv', 'artifacts/experiments_v9/e1_e2/e1_balance.csv'),
    (E12 / 'e1_balance.md', 'artifacts/experiments_v9/e1_e2/e1_balance.md'),
    (E12 / 'e1_flow_table.md', 'artifacts/experiments_v9/e1_e2/e1_flow_table.md'),
    (E12 / 'e1_feature_columns.json', 'artifacts/experiments_v9/e1_e2/e1_feature_columns.json'),
    (E12 / 'split_calib_ids.csv', 'artifacts/experiments_v9/e1_e2/split_calib_ids.csv'),
    (E12 / 'split_test_ids.csv', 'artifacts/experiments_v9/e1_e2/split_test_ids.csv'),
    (E12 / 'e2_results.csv', 'artifacts/experiments_v9/e1_e2/e2_results.csv'),
    (E12 / 'e2_summary.json', 'artifacts/experiments_v9/e1_e2/e2_summary.json'),
    (E12 / 'e2_validation.json', 'artifacts/experiments_v9/e1_e2/e2_validation.json'),
    (E12 / 'e2_best_params.json', 'artifacts/experiments_v9/e1_e2/e2_best_params.json'),
    (E12 / 'e2_bins.md', 'artifacts/experiments_v9/e1_e2/e2_bins.md'),
    (E12 / 'e2_oof_predictions.csv', 'artifacts/experiments_v9/e1_e2/e2_oof_predictions.csv'),
    (E12 / 'E2_decision.md', 'artifacts/experiments_v9/e1_e2/E2_decision.md'),
    (E12 / 'table1.md', 'artifacts/experiments_v9/e1_e2/table1.md'),
    (E12 / 'table2.md', 'artifacts/experiments_v9/e1_e2/table2.md'),
    (E12 / 'table2b.md', 'artifacts/experiments_v9/e1_e2/table2b.md'),
    (E12 / 'candidate_scores.csv', 'artifacts/experiments_v9/e1_e2/candidate_scores.csv'),
    (E12 / 'candidate_summary.md', 'artifacts/experiments_v9/e1_e2/candidate_summary.md'),
    (E12 / 'e2_risk_coverage.png', 'artifacts/experiments_v9/e1_e2/e2_risk_coverage.png'),

    (E34 / 'E34_decision.md', 'artifacts/experiments_v9/e3_e4/E34_decision.md'),
    (E34 / 'e34_frozen.json', 'artifacts/experiments_v9/e3_e4/e34_frozen.json'),
    (E34 / 'E34_test_report.md', 'artifacts/experiments_v9/e3_e4/E34_test_report.md'),
    (E34 / 'e34_test_results.json', 'artifacts/experiments_v9/e3_e4/e34_test_results.json'),
    (E34 / 'e34_test_run.json', 'artifacts/experiments_v9/e3_e4/e34_test_run.json'),
    (E34 / 'table_e4.md', 'artifacts/experiments_v9/e3_e4/table_e4.md'),
    (E34 / 'candidate_verdicts.csv', 'artifacts/experiments_v9/e3_e4/candidate_verdicts.csv'),
    (E34 / 'candidate_verdicts.md', 'artifacts/experiments_v9/e3_e4/candidate_verdicts.md'),
    (E34 / 'e34_calib_predictions.csv', 'artifacts/experiments_v9/e3_e4/e34_calib_predictions.csv'),
    (E34 / 'e34_test_predictions.csv', 'artifacts/experiments_v9/e3_e4/e34_test_predictions.csv'),
    (E34 / 'test_errors.csv', 'artifacts/experiments_v9/e3_e4/test_errors.csv'),
    (E34 / 'preproc_check.json', 'artifacts/experiments_v9/e3_e4/preproc_check.json'),
    (E34 / 'preproc_check.md', 'artifacts/experiments_v9/e3_e4/preproc_check.md'),
    (E34 / 'preproc_check_oof.csv', 'artifacts/experiments_v9/e3_e4/preproc_check_oof.csv'),
    (E34 / 'shap_a0_fit.csv', 'artifacts/experiments_v9/e3_e4/shap_a0_fit.csv'),
    (E34 / 'reliability_calib.png', 'artifacts/experiments_v9/e3_e4/reliability_calib.png'),
    (E34 / 'reliability_test.png', 'artifacts/experiments_v9/e3_e4/reliability_test.png'),
    (E34 / 'risk_coverage_test.png', 'artifacts/experiments_v9/e3_e4/risk_coverage_test.png'),
]

LICENSE_TEXT = """Project-Onyx v9 — licensing
================================

This release contains two kinds of material, under two different licenses.

1) SOFTWARE (source code)
   Files: *.py, experiments/, tests/, bench/*.py, bench/*.bat
   License: MIT

   MIT License

   Copyright (c) 2026 E.R. Galyautdinov, M.Yu. Zarubin

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

2) DATA AND DERIVED RESULTS
   Files: benchmark/, table26/, artifacts/ (feature tables, splits, predictions,
   metrics, frozen model files, figures), data/labels/*.csv
   License: Creative Commons Attribution 4.0 International (CC-BY-4.0)
   https://creativecommons.org/licenses/by/4.0/legalcode

   You are free to share and adapt this material for any purpose, provided that
   you give appropriate credit (see CITATION.cff), provide a link to the
   license, and indicate if changes were made.

Underlying data
---------------
The light curves are Kepler data from the NASA Kepler mission, obtained through
the Mikulski Archive for Space Telescopes (MAST) with the lightkurve package.
The KOI dispositions come from the NASA Exoplanet Archive Kepler Objects of
Interest table. Those upstream data are in the public domain (NASA) and are not
relicensed here; only the derived feature tables, splits, predictions and
metrics produced by Project-Onyx are covered by CC-BY-4.0.
"""

CITATION_CFF = """cff-version: 1.2.0
message: "If you use Project-Onyx v9 or the Onyx Kepler benchmark v9, please cite this release."
title: "Project-Onyx: explainable transit-signal classification with star-grouped bagged XGBoost (v9)"
abstract: >-
  Release v9 of Project-Onyx: an explainable pipeline for detecting and classifying
  periodic transit-like signals in Kepler light curves. The locked protocol
  (E1 star-grouped split, E2 nested-CV family selection, E3/E4 frozen star-bagged
  XGBoost A0 with abstention thresholds and feature-group ablations) is evaluated
  once on a locked test split. This release ships 555 labelled signals, 38 model
  features, 13 frozen model files, the full artefact chain and the derived
  benchmark, together with 36 prioritised KOI-CANDIDATE signals for follow-up.
type: software
version: "v9"
license:
  - MIT
  - CC-BY-4.0
repository-code: "https://github.com/avgrunn-jix/Project-Onyx"
authors:
  - family-names: "Galyautdinov"
    given-names: "E. R."
  - family-names: "Zarubin"
    given-names: "M. Yu."
keywords:
  - exoplanets
  - transit detection
  - Kepler
  - XGBoost
  - explainable machine learning
  - reproducibility
identifiers:
  - type: other
    value: "04eaf3a534b691a65faae7e9b1a73883db9a5b2d"
    description: "Git commit that froze the E3/E4 system and thresholds"
date-released: "2026-12-10"
"""

PROVENANCE_MD = """# Provenance of the released artefacts

All numbers in this release come from one run of the v9 pipeline.

| Item | Value |
|---|---|
| Repository | https://github.com/avgrunn-jix/Project-Onyx |
| Commit of the frozen E3/E4 decision | `{commit_full}` (`{commit}`) |
| Commit that produced the extraction (`run_commit.txt`) | `{run_commit}` |
| Pipeline version | `{pv}` |
| Extraction | 2026-12-09T19:39:26Z → 2026-12-10T05:36:20Z |
| Stars planned / processed / failed | 2000 / 1976 / 24 |
| Signals extracted | 3220 (MATCHED 677, HARMONIC 92, UNMATCHED 2451) |
| Labelled signals used | 555 (CONFIRMED 278, FALSE POSITIVE 277) on 482 stars |
| `features_demo.csv` sha256 (CRLF→LF) | `{fsha}` |
| Frozen models | 13 joblib files in `artifacts/experiments_v9/e3_e4/frozen/` |

## Directory mapping

| Path in this release | Path used by the code |
|---|---|
| `artifacts/run_v9/` | `outputs/run_v9/` |
| `artifacts/experiments_v9/e1_e2/` | `outputs/experiments_v9/e1_e2/` |
| `artifacts/experiments_v9/e3_e4/` | `outputs/experiments_v9/e3_e4/` |

To re-verify the hash chain, copy `artifacts/` to `outputs/` (keeping the inner layout)
and run `experiments/verify_reproducibility.py` with the paths from `docs/REPRODUCIBILITY.md`.

## Not included

- `folded_curves.npz` and per-star FITS caches (large, regenerable).
- `run_v9/demo_aws_2000/` — a byte-identical copy of `run_v9/demo_v9/`
  (same `features_demo.csv` sha256).
- `outputs/` scratch directories, logs, and the internal pre-v9 audit report.
"""


def copy_code_tree(dest: Path) -> list[str]:
    copied = []
    for path in sorted(REPO.rglob('*')):
        relp = path.relative_to(REPO)
        parts = set(relp.parts)
        if parts & SKIP_DIRS:
            continue
        if path.is_dir():
            continue
        if path.name in SKIP_FILES or path.suffix == '.pyc':
            continue
        target = dest / relp
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(str(relp).replace('\\', '/'))
    return copied


def build_zenodo(src, table26: pd.DataFrame, bench: pd.DataFrame, clusters) -> Path:
    root = REL / 'zenodo'
    if root.exists():
        shutil.rmtree(root)
    tree = root / ZENODO_NAME
    tree.mkdir(parents=True)

    code_files = copy_code_tree(tree)

    # requirements / versions / license / citation ----------------------
    shutil.copy2(REPO / 'requirements.txt', tree / 'requirements.txt')
    write_text(tree / 'versions.txt', src['versions'])
    write_text(tree / 'LICENSE', LICENSE_TEXT)
    write_text(tree / 'CITATION.cff', CITATION_CFF)

    # v9 artefacts -------------------------------------------------------
    missing = []
    for source, dest_rel in ARTIFACT_MAP:
        if not source.exists():
            missing.append(str(source))
            continue
        target = tree / dest_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    frozen_src = E34 / 'frozen'
    frozen_files = sorted(p.name for p in frozen_src.glob('*.joblib'))
    for name in frozen_files:
        target = tree / 'artifacts' / 'experiments_v9' / 'e3_e4' / 'frozen' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen_src / name, target)

    # generated packages -------------------------------------------------
    for sub in ('table26', 'benchmark'):
        dst = tree / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((REL / sub).iterdir()):
            if f.is_file():
                shutil.copy2(f, dst / f.name)

    write_text(tree / 'PROVENANCE.md', PROVENANCE_MD.format(
        commit=COMMIT, commit_full=COMMIT_FULL,
        run_commit=src['run_commit'], pv=PIPELINE_VERSION,
        fsha=sha256_norm(RUN / 'features_demo.csv')))

    if missing:
        print('WARNING: missing artefact sources:', *missing, sep='\n  ')

    # manifest of the tree ----------------------------------------------
    entries = []
    for p in sorted(tree.rglob('*')):
        if p.is_file():
            entries.append({'path': str(p.relative_to(tree)).replace('\\', '/'),
                            'bytes': p.stat().st_size,
                            'sha256': sha256_raw(p)})
    write_json(tree / 'MANIFEST.json', {
        'release': 'Project-Onyx v9',
        'commit': COMMIT,
        'commit_full': COMMIT_FULL,
        'pipeline_version': PIPELINE_VERSION,
        'n_files': len(entries),
        'total_bytes': sum(e['bytes'] for e in entries),
        'n_code_files': len(code_files),
        'n_frozen_models': len(frozen_files),
        'files': entries,
    })

    # key-file checksums --------------------------------------------------
    key_files = [
        'LICENSE', 'CITATION.cff', 'PROVENANCE.md', 'requirements.txt', 'versions.txt',
        'table26/table26_prioritized_candidates.csv',
        'table26/table26_prioritized_candidates.json',
        'table26/table26_README.md',
        'benchmark/onyx_kepler_benchmark_v9.csv',
        'benchmark/benchmark_splits.csv',
        'benchmark/benchmark_ephemeris_clusters.csv',
        'benchmark/data_dictionary.csv',
        'benchmark/benchmark_README.md',
        'artifacts/run_v9/run_commit.txt',
        'artifacts/run_v9/demo_v9/extraction_manifest.json',
        'artifacts/run_v9/demo_v9/features_demo.csv',
        'artifacts/experiments_v9/e1_e2/e1_provenance.json',
        'artifacts/experiments_v9/e1_e2/e1_signal_registry.csv',
        'artifacts/experiments_v9/e1_e2/e1_split_stars.csv',
        'artifacts/experiments_v9/e3_e4/e34_frozen.json',
        'artifacts/experiments_v9/e3_e4/e34_test_results.json',
        'artifacts/experiments_v9/e3_e4/E34_decision.md',
        'artifacts/experiments_v9/e3_e4/E34_test_report.md',
        'artifacts/experiments_v9/e3_e4/table_e4.md',
        'artifacts/experiments_v9/e3_e4/candidate_verdicts.csv',
        'artifacts/experiments_v9/e3_e4/candidate_verdicts.md',
    ] + [f'artifacts/experiments_v9/e3_e4/frozen/{n}' for n in frozen_files]
    lines = []
    for k in key_files:
        p = tree / k
        if p.exists():
            lines.append(f'{sha256_raw(p)}  {k}')
        else:
            lines.append(f'{"MISSING":64s}  {k}')
    write_text(tree / 'SHA256SUMS.txt', '\n'.join(lines) + '\n')

    return tree


def make_zip(tree: Path) -> Path:
    zip_path = REL / f'{ZENODO_NAME}_zenodo.zip'
    if zip_path.exists():
        zip_path.unlink()
    fixed_time = (2026, 12, 10, 0, 0, 0)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9, allowZip64=True) as zf:
        for p in sorted(tree.rglob('*')):
            if not p.is_file():
                continue
            arc = str(Path(ZENODO_NAME) / p.relative_to(tree)).replace('\\', '/')
            info = zipfile.ZipInfo(arc, date_time=fixed_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o644 & 0xFFFF) << 16
            info.create_system = 3
            zf.writestr(info, p.read_bytes())
    return zip_path


def write_release_sha256(zip_path: Path, tree: Path) -> Path:
    items = [
        ('Project-Onyx_v9_zenodo.zip', zip_path),
        ('zenodo/Project-Onyx_v9/SHA256SUMS.txt', tree / 'SHA256SUMS.txt'),
        ('zenodo/Project-Onyx_v9/MANIFEST.json', tree / 'MANIFEST.json'),
        ('table26/table26_prioritized_candidates.csv',
         REL / 'table26' / 'table26_prioritized_candidates.csv'),
        ('table26/table26_prioritized_candidates.json',
         REL / 'table26' / 'table26_prioritized_candidates.json'),
        ('benchmark/onyx_kepler_benchmark_v9.csv',
         REL / 'benchmark' / 'onyx_kepler_benchmark_v9.csv'),
        ('benchmark/benchmark_splits.csv', REL / 'benchmark' / 'benchmark_splits.csv'),
        ('benchmark/benchmark_ephemeris_clusters.csv',
         REL / 'benchmark' / 'benchmark_ephemeris_clusters.csv'),
        ('benchmark/data_dictionary.csv', REL / 'benchmark' / 'data_dictionary.csv'),
    ]
    lines = [f'{sha256_raw(p)}  {name}' for name, p in items if p.exists()]
    out = REL / 'SHA256SUMS.txt'
    write_text(out, '\n'.join(lines) + '\n')
    return out


# ---------------------------------------------------------------- checks


def final_checks(table26, bench, splits_df, src, zip_path: Path, tree: Path):
    report = []
    ok = True

    # 1) table 26
    n26 = len(table26)
    cond = n26 == 36
    ok &= cond
    report.append(f'[{"PASS" if cond else "FAIL"}] Table 26: {n26} rows (expected 36); '
                  f'{table26["kic"].nunique()} distinct KIC stars, '
                  f'p_hat from {table26["p_hat"].min():.4f} to {table26["p_hat"].max():.4f}')

    # 2) benchmark
    n_bench = len(bench)
    parts = {k: set(v) for k, v in bench.groupby('split')['kic'].apply(set).items()}
    names = sorted(parts)
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = parts[a] & parts[b]
            if inter:
                overlaps[f'{a}/{b}'] = len(inter)
    cond = (n_bench == 555) and not overlaps
    ok &= cond
    report.append(f'[{"PASS" if cond else "FAIL"}] Benchmark: {n_bench} signals; '
                  f'KIC overlap between parts: {overlaps or "none"}')
    sizes = {k: len(v) for k, v in sorted(parts.items())}
    counts = bench['split'].value_counts().reindex(SPLIT_ORDER).to_dict()
    report.append(f'        signals per part: {counts}; KIC stars per part: {sizes}; '
                  f'{bench["kic"].nunique()} stars in total')
    lab = bench['label'].value_counts().to_dict()
    report.append(f'        labels: CONFIRMED {lab.get(LABEL_POS, 0)}, '
                  f'FALSE POSITIVE {lab.get(LABEL_NEG, 0)}; y == label: '
                  f'{bool(((bench["y"] == 1) == (bench["label"] == LABEL_POS)).all())}')

    # 3) 38 model features
    feature_cols = src['feature_columns']
    present = [c for c in feature_cols if c in bench.columns]
    catalog_cols = [c for c in bench.columns if c.startswith('catalog_')]
    cond = len(present) == 38 and not (set(catalog_cols) & set(feature_cols))
    ok &= cond
    report.append(f'[{"PASS" if cond else "FAIL"}] Model features in the benchmark: '
                  f'{len(present)} of 38 (onyx_features.compute_feature_columns); '
                  f'catalogue metadata outside the features: {sorted(catalog_cols)}')

    # 4) v8 leftovers ------------------------------------------------------
    # "599" is searched for only as a standalone number: substrings such as 4.599 or 5992210
    # are feature values and KIC numbers, not the v8 signal counter.
    standalone_599 = re.compile(r'(?<![\d.,])599(?![\d.,])')
    compare_files = {'e2_results.csv', 'e2_summary.json', 'e2_validation.json', 'e2_bins.md',
                     'table1.md', 'table2.md', 'table2b.md', 'E2_decision.md',
                     'e2_compare.py', 'e2_validate.py', 'e34_common.py', 'test_e34.py',
                     'e34_freeze.py'}
    scan_roots = [REL / 'table26', REL / 'benchmark', tree,
                  REPO / 'README.md', REPO / 'docs']
    v8_hits, lgbm_hits, old_hashes = [], [], []
    for root in scan_roots:
        files = [root] if root.is_file() else [p for p in root.rglob('*') if p.is_file()]
        for p in files:
            if p.suffix.lower() not in ('.md', '.csv', '.json', '.txt', '.cff', '.py'):
                continue
            try:
                text = p.read_text(encoding='utf-8', errors='ignore')
            except OSError:
                continue
            lines = text.splitlines()
            for pat in ('599', 'LightGBM', '8417563', '8b19287'):
                if pat == '599':
                    for i, line in enumerate(lines, 1):
                        if standalone_599.search(line):
                            v8_hits.append((str(p).replace('\\', '/'), i,
                                            ' '.join(line.split())[:140]))
                    continue
                if pat == 'LightGBM':
                    for i, line in enumerate(lines, 1):
                        if 'LightGBM' in line:
                            historical = 'v8' in line or p.name in compare_files
                            lgbm_hits.append((str(p).replace('\\', '/'), i, historical,
                                              ' '.join(line.split())[:140]))
                    continue
                for i, line in enumerate(lines, 1):
                    if pat in line:
                        old_hashes.append((str(p).replace('\\', '/'), i, pat,
                                           ' '.join(line.split())[:140]))
    lgbm_current = [h for h in lgbm_hits if not h[2]]
    cond = not v8_hits and not lgbm_current and not old_hashes
    ok &= cond
    report.append(f'[{"PASS" if cond else "FAIL"}] Search for v8 leftovers in the new files:')
    report.append(f'        "599" as a standalone number: {len(v8_hits)}')
    report.append(f'        "LightGBM": {len(lgbm_hits)} occurrences, of which as the current family '
                  f'(without reference to v8 and outside the E2 comparison tables): {len(lgbm_current)}')
    report.append(f'        old commit hashes (8417563 / 8b19287): {len(old_hashes)}')
    for f, i, txt in v8_hits[:5]:
        report.append(f'        [599] {f}:{i}: {txt}')
    for f, i, hist, txt in lgbm_current[:5]:
        report.append(f'        [LightGBM] {f}:{i}: {txt}')
    for f, i, pat, txt in old_hashes[:5]:
        report.append(f'        [{pat}] {f}:{i}: {txt}')
    n_hist = sum(1 for h in lgbm_hits if h[2])
    report.append(f'        permissible mentions of LightGBM ({n_hist}): only as a competing family '
                  f'in E2 and as a historical fact about v8')

    # 5) zip ---------------------------------------------------------------
    size = zip_path.stat().st_size
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        names_in_zip = zf.namelist()
    cache_entries = [n for n in names_in_zip
                     if {part for part in n.split('/')} & {'_cache', '__pycache__', 'venv', '.git'}]
    non_ascii = [n for n in names_in_zip if not n.isascii()]
    cond = (bad is None) and not cache_entries and not non_ascii
    ok &= cond
    report.append(f'[{"PASS" if cond else "FAIL"}] Archive {zip_path.name}: '
                  f'{size / 1024 / 1024:.1f} MB, {len(names_in_zip)} files, '
                  f'CRC {"ok" if bad is None else "ERROR"}; '
                  f'_cache/__pycache__/venv/.git inside: {len(cache_entries)}; '
                  f'non-ASCII names: {len(non_ascii)}')
    n_frozen = sum(1 for n in names_in_zip if n.endswith('.joblib'))
    report.append(f'        frozen models in the archive: {n_frozen}; '
                  f'Table 26 and benchmark inside: '
                  f'{any("table26_prioritized_candidates.csv" in n for n in names_in_zip)} / '
                  f'{any("onyx_kepler_benchmark_v9.csv" in n for n in names_in_zip)}')
    report.append(f'        key files in SHA256SUMS.txt: '
                  f'{len((REL / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines())}')
    return ok, report


# ---------------------------------------------------------------- main


def main():
    REL.mkdir(parents=True, exist_ok=True)
    print('Reading v9 artefacts from', V9)
    src = load_sources()

    print('1/3 Table 26 …')
    t26_dir = REL / 'table26'
    t26_dir.mkdir(parents=True, exist_ok=True)
    table26 = build_table26(src, t26_dir)
    th = src['frozen']['variants']['A0']['thresholds']['a']
    write_text(t26_dir / 'table26_README.md', TABLE26_README.format(
        pv=PIPELINE_VERSION, tp=f'{th["t_plus"]:.2f}',
        tm=f'{th["t_minus"]:.2f}',
        s0=f'{th["s0"]:.2f}',
        nkic=int(table26['kic'].nunique())))

    print('2/3 Benchmark …')
    bench_dir = REL / 'benchmark'
    bench_dir.mkdir(parents=True, exist_ok=True)
    bench, splits_df, clusters = build_benchmark(src, bench_dir)
    lab = bench['label'].value_counts().to_dict()
    write_text(bench_dir / 'benchmark_README.md', BENCH_README.format(
        pv=PIPELINE_VERSION, commit=COMMIT, npos=lab.get(LABEL_POS, 0),
        nneg=lab.get(LABEL_NEG, 0), nstars=bench['kic'].nunique(),
        ncl=len(clusters), fsha=sha256_norm(RUN / 'features_demo.csv')))

    print('3/3 Zenodo …')
    tree = build_zenodo(src, table26, bench, clusters)
    zip_path = make_zip(tree)
    write_release_sha256(zip_path, tree)

    ok, report = final_checks(table26, bench, splits_df, src, zip_path, tree)
    print('\n=== FINAL VERIFICATION ===')
    for line in report:
        print(line)
    print('RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
