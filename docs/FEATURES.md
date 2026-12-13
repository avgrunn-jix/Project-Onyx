# Project-Onyx v9 features (38 features, 5 groups)

The composition is fixed in E1 (`experiments/e1_feature_columns.json`) as
`onyx_features.compute_feature_columns(df, exclude_coverage=True)` and matches the field
`variants.A0.features` in `e34_frozen.json`. The order below is the order in the feature
file.

## 1. What is not a feature

| Excluded | Reason |
|---|---|
| `signal_id`, `target_id`, `signal_index`, `mission`, `pipeline_version` | Service identifiers. |
| `label`, `match_status`, `target_bin` | The label and its provenance. |
| `koi_fpflag_nt/ss/co/ec`, any `koi_*`, `kepoi_name` | Rules of the KOI catalogue. `onyx_features.is_koi_column` discards all `koi_*` columns, so the false-positive flags never enter the model. |
| `p_candidate` | An external estimate of the candidate probability. |
| `n_signals_star` | Multiplicity of signals per star. |
| `bls_epoch`, `bls_sde_raw`, `odd_even_sigma`, `secondary_snr`, `eb_period_match` | Raw or duplicated quantities: the epoch is not shift-invariant, and the others duplicate features that are already included. |
| `baseline_d`, `n_files`, `n_quarters`, `quarters`, `st_quarters`, `dataspan`, `cadence_days`, `mean_cadence_min` | Data-coverage features (`COVERAGE_COLS`): they describe the duration of the observations rather than the physics of the signal. |

## 2. Five groups (38 features)

### G1. Periodogram and depth (6)

| Feature | Units | Description |
|---|---|---|
| `bls_period_d` | days | BLS period after refinement. |
| `bls_duration_d` | days | BLS transit duration. |
| `bls_depth_ppm` | ppm | Transit depth. |
| `bls_depth_snr` | dimensionless | Signal-to-noise ratio of the depth at the power peak (not the maximum over the spectrum). |
| `bls_power_peak` | dimensionless | BLS power at the peak. |
| `bls_sde` | σ | SDE after subtraction of the running median (501 points), suppression of red noise. |

### G2. Transit morphology and geometry (9)

| Feature | Units | Description |
|---|---|---|
| `transit_count` | count | Number of transits in the search window. |
| `n_transits_observed` | count | Number of transits actually covered by observations. |
| `single_event_fraction` | fraction | Fraction of transits represented by a single event. |
| `dur_at_grid_edge` | 0/1 flag | The duration fell on the edge of the grid (a sign of an unreliable estimate). |
| `duty_cycle` | fraction | `bls_duration_d / bls_period_d`. |
| `gap_fraction` | fraction | Fraction of gaps in the series. |
| `shape_v_u_ratio` | dimensionless | Ratio of the depth at the centre of the transit to the depth at the edge (V- or U-shape). |
| `in_transit_scatter_ppm` | ppm | Scatter of the points inside the transit. |
| `depth_scatter_ppm` | ppm | Scatter of the depth estimates across individual transits. |

### G3. False-positive diagnostics (9)

| Feature | Units | Description |
|---|---|---|
| `odd_even_depth_diff_ppm` | ppm | Difference between the depths of odd and even transits (eclipsing binary). |
| `odd_even_z` | σ | Significance of that difference. |
| `secondary_depth_ppm` | ppm | Depth of the secondary eclipse. |
| `secondary_z` | σ | Significance of the secondary eclipse. |
| `secondary_phase` | phase | Phase of the secondary eclipse. |
| `centroid_shift_col_sigma` | σ | Centroid shift along the column. |
| `centroid_shift_row_sigma` | σ | Centroid shift along the row. |
| `centroid_shift_total_sigma` | σ | Total centroid shift. |
| `centroid_shift_total_arcsec` | arcsec | Total centroid shift in arcseconds. |

### G4. Signal and stellar physics (6)

| Feature | Units | Description |
|---|---|---|
| `implied_radius_rjup` | R_Jup | Planet radius reconstructed from the depth and the stellar radius. |
| `duration_ratio` | dimensionless | Ratio of the measured duration to the one expected for a central transit. |
| `harmonic_power_ratio` | dimensionless | Ratio of the BLS power at the period harmonic to the power at the peak. |
| `star_teff` | K | Effective temperature of the star. |
| `star_radius` | R_Sun | Radius of the star. |
| `star_logg` | dex | Surface gravity of the star. |

### G5. Noise and variability (8)

| Feature | Units | Description |
|---|---|---|
| `flux_std_ppm` | ppm | Standard deviation of the smoothed series. |
| `flux_mad_ppm` | ppm | MAD of the smoothed series. |
| `flux_skew` | dimensionless | Skewness of the flux distribution. |
| `flux_kurtosis` | dimensionless | Kurtosis of the flux distribution. |
| `cdpp_ppm` | ppm | CDPP (noise on a 6.5 h timescale). |
| `pointwise_scatter_ppm` | ppm | Point-to-point scatter outside transits. |
| `autocorr_max` | dimensionless | Maximum autocorrelation of the series. |
| `ls_peak_power` | dimensionless | Peak of the Lomb–Scargle periodogram. |

Total: 6 + 9 + 9 + 6 + 8 = **38**.

## 3. Ablation matrix A1–A7 (v9)

The definitions come from `experiments/e34_common.py` (`variant_definitions`) and the
composition from `variants` in `e34_frozen.json`. Each variant is retrained from scratch on
`train + val` with the same XGBoost hyperparameters, bagging of 20 models over stars, and
thresholds selected on `calib`.

| Variant | What is removed | Features | × |
|---|---|---|---|
| **A0** | — (full model) | **38** | — |
| **A1** | `transit_count`, `gap_fraction`, `n_transits_observed` | **35** | −3 |
| **A2** | `bls_period_d`, `duty_cycle` | **36** | −2 |
| **A3** | the 4 centroid features (`CENTROID_COLS`) | **34** | −4 |
| **A4** | the 5 secondary-eclipse and odd/even features (`SECONDARY_COLS` without `secondary_snr` and `odd_even_sigma`, which are not part of the 38) | **33** | −5 |
| **A5** | A3 + A4 (centroid + secondary/odd-even) | **29** | −9 |
| **A6** | the 11 stellar/noise features (`STAR_FEATURE_COLS`) + `implied_radius_rjup`, `duration_ratio` | **25** | −13 |
| **A7** | A3 + A4 + A1 + A2 (minimal independent set) | **24** | −14 |

The "feature × variant" matrix (✓ — the feature is retained, · — removed):

| Feature | A0 | A1 | A2 | A3 | A4 | A5 | A6 | A7 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `bls_period_d` | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ | · |
| `bls_duration_d` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `bls_depth_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `bls_depth_snr` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `bls_power_peak` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `bls_sde` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `transit_count` | ✓ | · | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| `n_transits_observed` | ✓ | · | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| `single_event_fraction` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `dur_at_grid_edge` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `duty_cycle` | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ | · |
| `odd_even_depth_diff_ppm` | ✓ | ✓ | ✓ | ✓ | · | · | ✓ | · |
| `odd_even_z` | ✓ | ✓ | ✓ | ✓ | · | · | ✓ | · |
| `secondary_depth_ppm` | ✓ | ✓ | ✓ | ✓ | · | · | ✓ | · |
| `secondary_z` | ✓ | ✓ | ✓ | ✓ | · | · | ✓ | · |
| `secondary_phase` | ✓ | ✓ | ✓ | ✓ | · | · | ✓ | · |
| `implied_radius_rjup` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `duration_ratio` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `harmonic_power_ratio` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `shape_v_u_ratio` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `in_transit_scatter_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `depth_scatter_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `flux_std_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `flux_mad_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `flux_skew` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `flux_kurtosis` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `cdpp_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `pointwise_scatter_ppm` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `autocorr_max` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `ls_peak_power` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `gap_fraction` | ✓ | · | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| `star_teff` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `star_radius` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `star_logg` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `centroid_shift_col_sigma` | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | · |
| `centroid_shift_row_sigma` | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | · |
| `centroid_shift_total_sigma` | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | · |
| `centroid_shift_total_arcsec` | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | · |
| **Total** | 38 | 35 | 36 | 34 | 33 | 29 | 25 | 24 |

## 4. Ablation results on the test split (v9)

Source: `experiments_v9/e3_e4/table_e4.md`. Test: 119 signals, 96 stars.
Risk and AURC are computed over the ranking of `max(p̂, 1 − p̂)`; in parentheses, the
95 % bootstrap over stars.

| Variant | Features | ROC-AUC | Risk@70 % | AURC | Coverage at (a) | Precision on accepted |
|---|---|---|---|---|---|---|
| A0 | 38 | 0.989 (0.976; 0.998) | 0.000 | 0.006 | 98/119 = 0.824 | 0.990 |
| A1 | 35 | 0.990 (0.978; 0.998) | 0.000 | 0.006 | 99/119 = 0.832 | 0.990 |
| A2 | 36 | 0.987 (0.971; 0.997) | 0.000 | 0.008 | 103/119 = 0.866 | 0.961 |
| A3 | 34 | 0.964 (0.924; 0.991) | 0.036 | 0.023 | objective unattainable on calibration | — |
| A4 | 33 | 0.987 (0.971; 0.998) | 0.000 | 0.007 | 108/119 = 0.908 | 0.963 |
| A5 | 29 | 0.964 (0.927; 0.989) | 0.036 | 0.022 | objective unattainable on calibration | — |
| A6 | 25 | 0.990 (0.976; 0.998) | 0.000 | 0.006 | 108/119 = 0.908 | 0.972 |
| A7 | 24 | 0.957 (0.917; 0.985) | 0.036 | 0.027 | objective unattainable on calibration | — |

What matters is the **paired intervals of the differences from A0** rather than the point
values themselves: with 96 independent stars the differences are poorly resolved. A
detectable degradation is present for A3 (ΔROC-AUC −0.025), A5 (−0.026), and A7 (−0.033),
that is, for the variants without the centroid features; the absence of a detectable
difference for A1, A2, A4, and A6 does not mean that the group is useless.

## 5. Caveats

1. **Centroid and secondary features are proxies of the catalogue.** A centroid offset, a
   significant secondary eclipse, and an odd/even transit difference are exactly the
   diagnostics on which the KOI catalogue assigns `FALSE POSITIVE`. Therefore, the quality
   obtained on them may partly reflect a circular dependence on the catalogue rules rather
   than independent recognition. Ablations A3/A5/A7 show how much quality remains without
   these groups.
2. **`bls_period_d` and `duty_cycle` in A2.** Without `duty_cycle`, the period is no
   longer recovered exactly as `bls_duration_d / duty_cycle`, but it remains indirectly
   present in `bls_duration_d` and `duration_ratio`.
3. **Missing values.** Imputation uses the median only, learned on the fitting data; in
   the benchmark file the missing values are kept as `NaN` (for example, `secondary_z` —
   1, `implied_radius_rjup` — 7, `star_teff` — 7 rows out of 555).
