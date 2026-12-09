import argparse
import datetime
import logging
import os
import shutil
import sys
import tempfile
import time
import warnings

import onyx_console
from onyx_features import (
    PipelineVersionError,
    build_pipeline_version,
    check_pipeline_version,
    compute_extraction_counts,
    save_koi_catalog_snapshot,
    save_targets_manifest,
    utc_now_iso,
    write_checkpoint_progress,
    write_extraction_manifest,
)
onyx_console.setup_warnings()

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import scipy.stats as st
import astropy.units as u
import lightkurve as lk
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
import concurrent.futures
import re
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from scipy.special import gammaln, ndtri_exp

warnings.filterwarnings('ignore')
logging.getLogger('lightkurve').setLevel(logging.ERROR)
logging.getLogger('astroquery').setLevel(logging.ERROR)

CLIP_UPWARD_ONLY = False
CLIP_ISOLATED = False
RESTORE_TRANSIT_POINTS = True
RESTORE_WINDOW_FACTOR = 1.25
RESTORE_MIN_FRACTION = 0.05
RESTORE_MIN_CHANCE_RATIO = 3.0
REESTIMATE_MIN_RESTORED_FRACTION = 0.2
CLIP_SIGMA = 5.0
CLIP_NEIGHBOR_SIGMA = 2.5
CLIP_NEIGHBOR_GAP_CADENCES = 2.0
MAD_TO_SIGMA = 1.4826
RESOLVE_ALIASES = True
ALIAS_TOL = 0.01
ALIAS_DEPTH_SHORT = 0.8
ALIAS_DEPTH_LONG = 1.25
ALIAS_CLASS_DEPTH = 0.5
ALIAS_POWER_FRACTION = 0.5

_dl_sem = None

def low_neighbor_mask(t, f, level, sigma):
    n = len(f)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    order = np.argsort(t, kind='stable')
    ts = t[order]
    fs = f[order]
    near = fs < level - CLIP_NEIGHBOR_SIGMA * sigma
    dt = np.diff(ts)
    cad = float(np.median(dt)) if len(dt) > 0 else 0.0
    max_gap = CLIP_NEIGHBOR_GAP_CADENCES * cad if cad > 0 else 0.0
    close = dt <= max_gap + 1e-9
    prev_low = np.zeros(n, dtype=bool)
    next_low = np.zeros(n, dtype=bool)
    prev_low[1:] = near[:-1] & close
    next_low[:-1] = near[1:] & close
    mask[order] = prev_low | next_low
    return mask

def isolated_low_mask(t, f, level, sigma):
    low = f < level - CLIP_SIGMA * sigma
    return low & ~low_neighbor_mask(t, f, level, sigma)

def robust_level_sigma(f):
    level = float(np.nanmedian(f))
    sigma = float(MAD_TO_SIGMA * np.nanmedian(np.abs(f - level)))
    return level, sigma

def isolated_clip_mask(lc):
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    if len(f) < 3:
        return np.zeros(len(f), dtype=bool)
    level, sigma = robust_level_sigma(f)
    if not (np.isfinite(sigma) and sigma > 0):
        return np.zeros(len(f), dtype=bool)
    return (f > level + CLIP_SIGMA * sigma) | isolated_low_mask(t, f, level, sigma)

def clip_outliers_with_removed(lc, upward_only=None, isolated=None):
    if upward_only is None:
        upward_only = CLIP_UPWARD_ONLY
    if isolated is None:
        isolated = CLIP_ISOLATED
    if upward_only:
        kept, drop = lc.remove_outliers(sigma_upper=5, sigma_lower=float('inf'), return_mask=True)
    elif isolated:
        drop = isolated_clip_mask(lc)
        kept = lc[~drop]
    else:
        kept, drop = lc.remove_outliers(sigma=5, return_mask=True)
    drop = np.asarray(drop, dtype=bool)
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    if not np.any(np.isfinite(f)):
        return kept, lc[np.zeros(len(f), dtype=bool)]
    level, sigma = robust_level_sigma(f)
    removed_low = lc[drop & (f < level) & low_neighbor_mask(t, f, level, sigma)]
    return kept, removed_low

def clip_outliers(lc, upward_only=None, isolated=None):
    return clip_outliers_with_removed(lc, upward_only=upward_only, isolated=isolated)[0]

def build_restore_curve(lc_removed, t_kept, trend_kept):
    out = lc_removed.copy()
    t_k = np.asarray(t_kept, dtype=float)
    tr_k = np.asarray(trend_kept, dtype=float)
    ok = np.isfinite(t_k) & np.isfinite(tr_k)
    if len(out) == 0 or np.sum(ok) < 2:
        return out[np.zeros(len(out), dtype=bool)]
    order = np.argsort(t_k[ok], kind='stable')
    trend = np.interp(np.asarray(out.time.value, dtype=float), t_k[ok][order], tr_k[ok][order])
    trend_q = u.Quantity(trend, out.flux.unit)
    out.flux = out.flux / trend_q
    if 'flux_err' in out.columns:
        out.flux_err = out.flux_err / trend_q
    good = np.isfinite(np.asarray(out.flux.value, dtype=float))
    return out[good]

def flatten_with_restore(lc, lc_removed, window_length):
    if lc_removed is None:
        return lc.flatten(window_length=window_length, polyorder=2, break_tolerance=5), None
    lc_flat, lc_trend = lc.flatten(window_length=window_length, polyorder=2, break_tolerance=5, return_trend=True)
    return lc_flat, build_restore_curve(lc_removed, lc.time.value, lc_trend.flux.value)

def restore_transit_points(lc_search, lc_restore, period, epoch, duration):
    if lc_restore is None or len(lc_restore) == 0 or not (period > 0 and duration > 0):
        return lc_search, 0
    t_r = np.asarray(lc_restore.time.value, dtype=float)
    phase = ((t_r - epoch + 0.5 * period) % period) - 0.5 * period
    sel = np.abs(phase) < duration * RESTORE_WINDOW_FACTOR / 2.0
    n_sel = int(np.sum(sel))
    if n_sel == 0:
        return lc_search, 0
    lc_cand = lc_search.append(lc_restore[sel])
    order = np.argsort(np.asarray(lc_cand.time.value, dtype=float), kind='stable')
    return lc_cand[order], n_sel

def restored_fraction(lc_search, n_restored, period, epoch, duration):
    if n_restored <= 0 or not (period > 0 and duration > 0):
        return 0.0
    t_s = np.asarray(lc_search.time.value, dtype=float)
    phase = ((t_s - epoch + 0.5 * period) % period) - 0.5 * period
    n_search = int(np.sum(np.abs(phase) < duration * RESTORE_WINDOW_FACTOR / 2.0))
    return float(n_restored) / float(n_restored + n_search)

def restore_allowed(lc_search, lc_restore, n_in_pool, period, epoch, duration):
    if lc_restore is None or n_in_pool <= 0 or not (period > 0 and duration > 0):
        return False
    if restored_fraction(lc_search, n_in_pool, period, epoch, duration) < RESTORE_MIN_FRACTION:
        return False
    n_chance = float(len(lc_restore)) * min(1.0, duration * RESTORE_WINDOW_FACTOR / period)
    return bool(n_in_pool >= RESTORE_MIN_CHANCE_RATIO * n_chance)

def reestimate_transit(lc_cand, period, dur_grid):
    if not period > 0:
        return None
    durs = allowed_durations(dur_grid, period)
    t, f, dy = lc_arrays(lc_cand)
    if len(durs) == 0 or len(t) < 3:
        return None
    try:
        r = BoxLeastSquares(t, f, dy).power(np.array([float(period)]), durs)
    except ValueError:
        return None
    duration = float(np.asarray(r.duration, dtype=float)[0])
    epoch = float(np.asarray(r.transit_time, dtype=float)[0])
    depth = float(np.asarray(r.depth, dtype=float)[0])
    if not (np.isfinite(duration) and np.isfinite(epoch) and np.isfinite(depth) and duration > 0 and depth > 0):
        return None
    return {'duration': duration, 'epoch': epoch, 'depth': depth}

def drop_transit_points(lc, period, epoch, duration):
    if lc is None or len(lc) == 0:
        return lc
    mask = lc.create_transit_mask(period=period, transit_time=epoch, duration=duration)
    return lc[~mask]

def drop_transit_union(lc, period, search_epoch, search_duration, final_epoch, final_duration):
    if lc is None or len(lc) == 0:
        return lc
    m_old = np.asarray(lc.create_transit_mask(period=period, transit_time=search_epoch, duration=search_duration), dtype=bool)
    m_new = np.asarray(lc.create_transit_mask(period=period, transit_time=final_epoch, duration=final_duration), dtype=bool)
    return lc[~(m_old | m_new)]

def compute_depth_snr(lc, period, epoch, duration):
    if not (np.isfinite(period) and period > 0 and np.isfinite(duration) and duration > 0 and duration < period and np.isfinite(epoch)):
        return np.nan
    t, f, dy = lc_arrays(lc)
    if len(t) < 3:
        return np.nan
    try:
        stats = BoxLeastSquares(t, f, dy).compute_stats(float(period), float(duration), float(epoch))
    except (ValueError, ZeroDivisionError):
        return np.nan
    depth_val, depth_err = stats['depth']
    depth_val = float(depth_val)
    depth_err = float(depth_err)
    if not (np.isfinite(depth_val) and np.isfinite(depth_err) and depth_err > 0):
        return np.nan
    return float(depth_val / depth_err)

def compute_harmonic_power_ratio(periods, powers, period, tol=ALIAS_TOL):
    p_arr = np.asarray(periods, dtype=float)
    pw_arr = np.asarray(powers, dtype=float)
    if len(p_arr) == 0 or len(p_arr) != len(pw_arr) or not (np.isfinite(period) and period > 0):
        return np.nan
    valid_p = p_arr[np.isfinite(p_arr)]
    if len(valid_p) == 0:
        return np.nan
    p_min = float(np.min(valid_p))
    p_max = float(np.max(valid_p))
    power_p = _power_near(p_arr, pw_arr, period, tol)
    if not (np.isfinite(power_p) and power_p > 0):
        return np.nan
    avail = []
    for h_p in (period / 2.0, period * 2.0):
        if p_min <= h_p <= p_max:
            pw_h = _power_near(p_arr, pw_arr, h_p, tol)
            if np.isfinite(pw_h):
                avail.append(pw_h)
    if not avail:
        return np.nan
    return float(np.mean(avail) / power_p)

def box_depth_ppm(lc, period, epoch, duration):
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    e = np.asarray(lc.flux_err.value, dtype=float) if 'flux_err' in lc.columns else np.full(len(t), np.nan)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f, e = t[ok], f[ok], e[ok]
    if len(e) > 0 and np.all(np.isfinite(e)) and np.all(e > 0):
        w = 1.0 / e ** 2
    else:
        w = np.ones(len(t))
    d = _box_depth(t, f, w, period, epoch, duration)[0]
    return float(d * 1e6) if np.isfinite(d) else np.nan

def _box_depth(t, f, w, period, epoch, duration):
    if period <= 0 or len(t) == 0:
        return np.nan, np.zeros(0, dtype=bool), np.zeros(0, dtype=int)
    phase = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    in_m = np.abs(phase) < (duration / 2.0)
    if np.sum(in_m) < 3 or np.sum(~in_m) < 3:
        return np.nan, in_m, np.zeros(len(t), dtype=int)
    d = float(np.sum(w[~in_m] * f[~in_m]) / np.sum(w[~in_m]) - np.sum(w[in_m] * f[in_m]) / np.sum(w[in_m]))
    ep_idx = np.round((t - epoch) / period).astype(int)
    return d, in_m, ep_idx

def _power_near(periods, powers, p, tol):
    if periods is None or powers is None or len(periods) == 0 or len(periods) != len(powers):
        return np.nan
    sel = np.abs(periods / p - 1.0) <= tol
    if not np.any(sel):
        return np.nan
    vals = powers[sel]
    vals = vals[np.isfinite(vals)]
    return float(np.max(vals)) if len(vals) > 0 else np.nan

def _class_depths_ok(t, f, w, in_m, period_c, epoch, k, d_c):
    cls = np.round((t - epoch) / period_c * k).astype(int) % k
    for c in range(k):
        sel = cls == c
        m_in = sel & in_m
        if np.sum(m_in) < 3:
            return False
        out_m = ~in_m
        d_cls = float(np.sum(w[out_m] * f[out_m]) / np.sum(w[out_m]) - np.sum(w[m_in] * f[m_in]) / np.sum(w[m_in]))
        if not (d_cls >= ALIAS_CLASS_DEPTH * d_c):
            return False
    return True

def resolve_alias_period(time_arr, flux_arr, err_arr, period, epoch, duration, periods, powers):
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    if err_arr is None:
        e = np.ones(len(t))
    else:
        e = np.asarray(err_arr, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f, e = t[ok], f[ok], e[ok]
    good_e = np.isfinite(e) & (e > 0)
    w = np.where(good_e, 1.0 / np.where(good_e, e, 1.0) ** 2, 0.0)
    if not np.any(w > 0):
        w = np.ones(len(t))
    w = np.where(w > 0, w, np.median(w[w > 0]))
    p_arr = None if periods is None else np.asarray(getattr(periods, 'value', periods), dtype=float).ravel()
    pw_arr = None if powers is None else np.asarray(getattr(powers, 'value', powers), dtype=float).ravel()
    result = {'period': float(period), 'epoch': float(epoch), 'depth': np.nan, 'factor': 1.0}
    d_c, _, _ = _box_depth(t, f, w, period, epoch, duration)
    result['depth'] = d_c
    if not np.isfinite(d_c) or d_c <= 0:
        return result
    pow_c = _power_near(p_arr, pw_arr, period, ALIAS_TOL)
    for k in (3, 2):
        p_try = period / k
        if p_try <= duration:
            continue
        pow_try = _power_near(p_arr, pw_arr, p_try, ALIAS_TOL)
        if not (np.isfinite(pow_try) and np.isfinite(pow_c) and pow_try >= ALIAS_POWER_FRACTION * pow_c):
            continue
        d_try, in_try, _ = _box_depth(t, f, w, p_try, epoch, duration)
        if not (np.isfinite(d_try) and d_try >= ALIAS_DEPTH_SHORT * d_c):
            continue
        if not _class_depths_ok(t, f, w, in_try, period, epoch, k, d_c):
            continue
        result.update({'period': float(p_try), 'epoch': float(epoch), 'depth': d_try, 'factor': 1.0 / k})
        return result
    p_try = period * 2.0
    pow_try = _power_near(p_arr, pw_arr, p_try, ALIAS_TOL)
    if np.isfinite(pow_try) and np.isfinite(pow_c) and pow_try >= ALIAS_POWER_FRACTION * pow_c:
        best_d, best_e = np.nan, epoch
        for e_try in (epoch, epoch + period):
            d_try, _, _ = _box_depth(t, f, w, p_try, e_try, duration)
            if np.isfinite(d_try) and (not np.isfinite(best_d) or d_try > best_d):
                best_d, best_e = d_try, e_try
        if np.isfinite(best_d) and best_d >= ALIAS_DEPTH_LONG * d_c:
            result.update({'period': float(p_try), 'epoch': float(best_e), 'depth': best_d, 'factor': 2.0})
    return result

def is_alias_duplicate(period, found_periods, tol=ALIAS_TOL):
    for p0 in found_periods:
        if p0 <= 0:
            continue
        ratio = float(period) / float(p0)
        for m in (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0):
            if abs(ratio / m - 1.0) < tol:
                return True
    return False

SEARCH_MIN_PERIOD_D = 0.5
SEARCH_MAX_PERIOD_D = 100.0
DUR_GRID_MIN_D = 0.04
DUR_GRID_MAX_D = 0.5
DUR_GRID_N_QUICK = 6
DUR_GRID_N_FULL = 12
MAX_DUTY_CYCLE = 0.3
FREQ_FACTOR_QUICK = 5000
FREQ_FACTOR_FULL = 500
SDE_MEDIAN_WINDOW = 501
MIN_SDE = 7.0
MIN_SNR = 7.1
MIN_TRANSITS_OBSERVED = 3
TRANSIT_COVERAGE_MIN = 0.5
REFINE_HALF_WIDTH_STEPS = 1.5
REFINE_STEP_FRACTION = 0.25
REFINE_MAX_POINTS = 4000
BLS_OVERSAMPLE = 10
DUR_BIN_D = DUR_GRID_MIN_D / BLS_OVERSAMPLE
HARMONIC_RATIOS = (0.5, 2.0, 1.0 / 3.0, 3.0)
INVERTED_MASK_MAIN_SIGNALS = True

def duration_grid(quick_mode):
    n = DUR_GRID_N_QUICK if quick_mode else DUR_GRID_N_FULL
    return np.geomspace(DUR_GRID_MIN_D, DUR_GRID_MAX_D, n)

def lc_arrays(lc):
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    if 'flux_err' in lc.columns:
        e = np.asarray(lc.flux_err.value, dtype=float)
    else:
        e = np.full(len(t), np.nan)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f, e = t[ok], f[ok], e[ok]
    dy = e if (len(e) > 0 and np.all(np.isfinite(e)) and np.all(e > 0)) else None
    return t, f, dy

def bls_spectrum(t, f, dy, dur_grid, min_period, max_period, freq_factor, max_duty=MAX_DUTY_CYCLE):
    dur_grid = np.sort(np.asarray(dur_grid, dtype=float))
    bls = BoxLeastSquares(t, f, dy)
    periods = np.asarray(bls.autoperiod(dur_grid, minimum_period=min_period, maximum_period=max_period, frequency_factor=freq_factor), dtype=float)
    n = len(periods)
    spec = {
        'bls': bls,
        'dur_grid': dur_grid,
        'max_duty': float(max_duty),
        'period': periods,
        'power': np.full(n, np.nan),
        'duration': np.full(n, np.nan),
        'transit_time': np.full(n, np.nan),
        'depth': np.full(n, np.nan),
        'depth_snr': np.full(n, np.nan),
    }
    n_allowed = np.searchsorted(dur_grid, max_duty * periods, side='right')
    for k in np.unique(n_allowed):
        if k <= 0:
            continue
        m = n_allowed == k
        r = bls.power(periods[m], dur_grid[:k])
        spec['power'][m] = np.asarray(r.power, dtype=float)
        spec['duration'][m] = np.asarray(r.duration, dtype=float)
        spec['transit_time'][m] = np.asarray(r.transit_time, dtype=float)
        spec['depth'][m] = np.asarray(r.depth, dtype=float)
        spec['depth_snr'][m] = np.asarray(r.depth_snr, dtype=float)
    return spec

def allowed_durations(dur_grid, period, max_duty=MAX_DUTY_CYCLE):
    dur_grid = np.sort(np.asarray(dur_grid, dtype=float))
    return dur_grid[dur_grid <= max_duty * period]

def peak_index(power):
    p = np.asarray(power, dtype=float)
    if len(p) == 0 or not np.any(np.isfinite(p)):
        return None
    return int(np.nanargmax(p))

def raw_sde(power, idx):
    p = np.asarray(power, dtype=float)
    sd = np.nanstd(p)
    return float((p[idx] - np.nanmean(p)) / sd) if sd > 0 else 0.0

def median_window(n, window=SDE_MEDIAN_WINDOW):
    w = int(min(window, max(11, n // 10)))
    return w if w % 2 == 1 else w + 1

def detrended_power(power, window=SDE_MEDIAN_WINDOW):
    p = np.asarray(power, dtype=float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    if not np.any(ok):
        return out
    vals = p[ok]
    trend = median_filter(vals, size=median_window(len(vals), window), mode='nearest')
    out[ok] = vals - trend
    return out

def detrended_sde(power, idx, window=SDE_MEDIAN_WINDOW):
    resid = detrended_power(power, window)
    sd = np.nanstd(resid)
    if not np.isfinite(resid[idx]) or not sd > 0:
        return 0.0
    return float((resid[idx] - np.nanmean(resid)) / sd)

def coarse_step_at(periods, idx):
    p = np.asarray(periods, dtype=float)
    if len(p) < 2:
        return 0.0
    if 0 < idx < len(p) - 1:
        return float(abs(p[idx + 1] - p[idx - 1]) / 2.0)
    j = idx + 1 if idx == 0 else idx - 1
    return float(abs(p[idx] - p[j]))

def peak_values(spec, idx):
    return {
        'period': float(spec['period'][idx]),
        'epoch': float(spec['transit_time'][idx]),
        'duration': float(spec['duration'][idx]),
        'depth': float(spec['depth'][idx]),
        'depth_snr': float(spec['depth_snr'][idx]),
        'power': float(spec['power'][idx]),
        'refined': False,
    }

def refine_peak(spec, idx, baseline_d):
    coarse = peak_values(spec, idx)
    p0 = coarse['period']
    d0 = coarse['duration']
    step_c = coarse_step_at(spec['period'], idx)
    if not (baseline_d > 0 and p0 > 0 and d0 > 0 and step_c > 0):
        return coarse
    half = REFINE_HALF_WIDTH_STEPS * step_c
    fine = REFINE_STEP_FRACTION * d0 * p0 / baseline_d
    n = int(np.ceil(2.0 * half / fine)) + 1
    n = int(min(max(n, 3), REFINE_MAX_POINTS))
    lo = max(p0 - half, float(np.min(spec['period'])) * 0.999)
    grid = np.linspace(lo, p0 + half, n)
    durs = allowed_durations(spec['dur_grid'], float(np.min(grid)), spec['max_duty'])
    if len(durs) == 0:
        return coarse
    r = spec['bls'].power(grid, durs)
    pw = np.asarray(r.power, dtype=float)
    j = peak_index(pw)
    if j is None or not pw[j] > coarse['power']:
        return coarse
    return {
        'period': float(np.asarray(r.period)[j]),
        'epoch': float(np.asarray(r.transit_time)[j]),
        'duration': float(np.asarray(r.duration)[j]),
        'depth': float(np.asarray(r.depth)[j]),
        'depth_snr': float(np.asarray(r.depth_snr)[j]),
        'power': float(pw[j]),
        'refined': True,
    }

def duration_at_grid_edge(duration, dur_grid, period, max_duty=MAX_DUTY_CYCLE):
    allowed = allowed_durations(dur_grid, period, max_duty)
    if len(allowed) == 0:
        return 1
    edges = (float(allowed[0]), float(allowed[-1]))
    tol = DUR_BIN_D + 1e-9
    return int(any(abs(float(duration) - e) <= tol for e in edges))

def transit_windows(t, period, epoch, duration):
    t = np.asarray(t, dtype=float)
    if len(t) == 0 or not period > 0:
        return []
    k_lo = int(np.floor((np.min(t) - epoch) / period)) - 1
    k_hi = int(np.ceil((np.max(t) - epoch) / period)) + 1
    out = []
    for k in range(k_lo, k_hi + 1):
        mid = epoch + k * period
        if mid + duration / 2.0 < np.min(t) or mid - duration / 2.0 > np.max(t):
            continue
        out.append((k, np.abs(t - mid) < duration / 2.0))
    return out

def count_observed_transits(t, period, epoch, duration, cadence_d, coverage=TRANSIT_COVERAGE_MIN):
    if not (cadence_d > 0 and duration > 0):
        return 0
    expected = duration / cadence_d
    need = coverage * expected
    return int(sum(1 for _, m in transit_windows(t, period, epoch, duration) if np.sum(m) >= need and np.sum(m) > 0))

def single_event_fraction(t, f, period, epoch, duration, cadence_d, coverage=TRANSIT_COVERAGE_MIN):
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    wins = transit_windows(t, period, epoch, duration)
    if not wins:
        return np.nan
    in_any = np.zeros(len(t), dtype=bool)
    for _, m in wins:
        in_any |= m
    base = float(np.nanmedian(f[~in_any])) if np.any(~in_any) else float(np.nanmedian(f))
    need = coverage * duration / cadence_d if cadence_d > 0 else 1.0
    signals = []
    for _, m in wins:
        if np.sum(m) >= need and np.sum(m) > 0:
            signals.append(max(0.0, float(np.nansum(base - f[m]))))
    total = float(np.sum(signals))
    if not signals or not total > 0:
        return np.nan
    return float(max(signals) / total)

def match_period_ratio(ratio, tol=ALIAS_TOL):
    if abs(ratio - 1.0) < tol:
        return 'MATCHED'
    if abs(ratio - 0.5) < tol or abs(ratio - 2.0) < tol or abs(ratio * 3.0 - 1.0) < tol or abs(ratio / 3.0 - 1.0) < tol:
        return 'HARMONIC'
    return None

R_SUN_CM = 6.957e10
R_SUN_OVER_R_JUP = 9.731
SECONDARY_PHASE_MIN = 0.2
SECONDARY_PHASE_MAX = 0.8
SECONDARY_PHASE_STEP_DUR = 0.25
EB_MATCH_TOL = 0.01
EB_MATCH_RATIOS = (0.5, 1.0, 2.0)
EB_CATALOG_PATH = os.path.join('data', 'labels', 'kepler_eb_catalog.csv')

def robust_sigma(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))

def _wrapped_phase(t, period, epoch, center=0.0):
    ph = (np.asarray(t, dtype=float) - epoch) / period - center
    return ph - np.round(ph)

def odd_even_z(t, f, period, epoch, duration):
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    if len(t) == 0 or not (period > 0 and duration > 0):
        return np.nan
    k = np.round((t - epoch) / period).astype(np.int64)
    in_win = np.abs(t - (epoch + k * period)) < duration / 2.0
    vals = {}
    for parity in (1, 0):
        m = in_win & ((k % 2) == parity) & np.isfinite(f)
        n = int(np.sum(m))
        if n < 3:
            return np.nan
        vals[parity] = (float(np.mean(f[m])), float(np.std(f[m], ddof=1) / np.sqrt(n)))
    out_m = (~(np.abs(_wrapped_phase(t, period, epoch)) * period < duration)) & np.isfinite(f)
    base = float(np.median(f[out_m])) if np.any(out_m) else 1.0
    d_odd = base - vals[1][0]
    d_even = base - vals[0][0]
    se = np.sqrt(vals[1][1] ** 2 + vals[0][1] ** 2)
    if not se > 0:
        return np.nan
    return float((d_odd - d_even) / se)

def secondary_search(t, f, period, epoch, duration, phase_min=SECONDARY_PHASE_MIN, phase_max=SECONDARY_PHASE_MAX):
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    if len(t) == 0 or not (period > 0 and duration > 0):
        return np.nan, np.nan
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    half_w = duration / (2.0 * period)
    lo = max(float(phase_min), 3.0 * half_w)
    hi = min(float(phase_max), 1.0 - 3.0 * half_w)
    if lo > hi:
        return np.nan, np.nan
    phase = (t - epoch) / period
    phase = phase - np.floor(phase)
    primary = np.abs(_wrapped_phase(t, period, epoch)) < 2.0 * half_w
    out_m = ~primary
    if np.sum(out_m) < 10:
        return np.nan, np.nan
    base = float(np.median(f[out_m]))
    step = max(SECONDARY_PHASE_STEP_DUR * duration / period, 1e-4)
    best_z, best_phase = -np.inf, np.nan
    for ph0 in np.arange(lo, hi + 1e-12, step):
        win = out_m & (np.abs(phase - ph0) < half_w)
        n = int(np.sum(win))
        if n < 3:
            continue
        rest = out_m & ~(np.abs(phase - ph0) < 2.0 * half_w)
        sig = robust_sigma(f[rest])
        if not sig > 0:
            continue
        z = (base - float(np.mean(f[win]))) / (sig / np.sqrt(n))
        if z > best_z:
            best_z, best_phase = float(z), float(ph0)
    if not np.isfinite(best_z):
        return np.nan, np.nan
    return best_z, best_phase

def implied_radius_rjup(star_radius_rsun, depth_ppm):
    if star_radius_rsun is None or depth_ppm is None:
        return np.nan
    r = float(star_radius_rsun)
    d = float(depth_ppm) * 1e-6
    if not (np.isfinite(r) and r > 0 and np.isfinite(d) and d > 0):
        return np.nan
    return float(r * np.sqrt(d) * R_SUN_OVER_R_JUP)

def expected_duration_days(period_d, star_radius_rsun, star_logg):
    vals = [period_d, star_radius_rsun, star_logg]
    if any(v is None for v in vals):
        return np.nan
    p, r, lg = (float(v) for v in vals)
    if not (np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0 and np.isfinite(lg)):
        return np.nan
    g = 10.0 ** lg
    r_cm = r * R_SUN_CM
    p_s = p * 86400.0
    a_cm = (g * r_cm ** 2 * p_s ** 2 / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)
    return float(p / np.pi * np.arcsin(min(1.0, r_cm / a_cm)))

def duration_ratio(duration_d, period_d, star_radius_rsun, star_logg):
    exp_d = expected_duration_days(period_d, star_radius_rsun, star_logg)
    if not (np.isfinite(exp_d) and exp_d > 0 and duration_d is not None and np.isfinite(float(duration_d))):
        return np.nan
    return float(float(duration_d) / exp_d)

def load_eb_periods(path=None):
    path = EB_CATALOG_PATH if path is None else path
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    df = pd.read_csv(path)
    if 'kepid' not in df.columns or 'period_d' not in df.columns:
        return None
    out = {}
    for kid, per in zip(df['kepid'], df['period_d']):
        try:
            key = str(int(kid))
            per = float(per)
        except (TypeError, ValueError):
            continue
        if np.isfinite(per) and per > 0:
            out.setdefault(key, []).append(per)
    return out

def eb_periods_for(tid, eb_catalog):
    if eb_catalog is None:
        return None
    digits = re.findall(r'\d+', str(tid))
    if not digits:
        return []
    return list(eb_catalog.get(str(int(digits[-1])), []))

def eb_period_match(period, eb_periods, tol=EB_MATCH_TOL):
    if eb_periods is None:
        return np.nan
    for p_eb in eb_periods:
        ratio = float(period) / float(p_eb)
        if any(abs(ratio / m - 1.0) < tol for m in EB_MATCH_RATIOS):
            return 1
    return 0

def invert_light_curve(lc):
    inv = lc.copy()
    unit = getattr(lc.flux, 'unit', None)
    vals = 2.0 - np.asarray(lc.flux.value, dtype=float)
    inv.flux = vals * unit if unit is not None else vals
    return inv

def inverted_output_path(output):
    base, ext = os.path.splitext(output)
    return f"{base}_inverted{ext if ext else '.csv'}"

def diag_inverted_fields(inverted_flag, n_inverted):
    return {'inverted_control': int(bool(inverted_flag)), 'inverted_count': int(n_inverted) if inverted_flag else 0}

def diag_restore_fields(timings):
    if not timings:
        return {'restore_pool_points': 0, 'restored_points': '', 'restore_candidates': ''}
    return {
        'restore_pool_points': int(timings.get('restore_pool_points', 0)),
        'restored_points': ';'.join(str(int(n)) for n in timings.get('restored_points', [])),
        'restore_candidates': ';'.join(str(int(n)) for n in timings.get('restore_candidates', [])),
    }

def search_signals(lc_flat, tid, mission, row_dicts, baseline_d, cadence_d, star_feats, quick_mode, max_signals, deadline, use_resolve_aliases, pipeline_ver, inverted=False, eb_periods=None, lc_restore=None, centroid_segments=None):
    lc_search = lc_flat.copy()
    restored_points = []
    restore_candidates = []
    reestimated_flags = []
    features_list = []
    curves_dict = {}
    freq_factor = FREQ_FACTOR_QUICK if quick_mode else FREQ_FACTOR_FULL
    dur_grid = duration_grid(quick_mode)
    max_p = min(SEARCH_MAX_PERIOD_D, baseline_d / 2.0)
    timing_bls = []
    timing_bls_details = []
    timing_feats = []
    alias_corrections = 0
    alias_factors_list = []
    found_periods = []
    n_refined = 0
    n_few_transits = 0

    for sig_idx in range(max_signals):
        if time.time() > deadline:
            break
        if max_p <= SEARCH_MIN_PERIOD_D or len(lc_search) < 100:
            break
        t_bls_start = time.time()
        t_s, f_s, dy_s = lc_arrays(lc_search)
        spec = bls_spectrum(t_s, f_s, dy_s, dur_grid, SEARCH_MIN_PERIOD_D, max_p, freq_factor)
        power_values = spec['power']
        idx = peak_index(power_values)
        if idx is None:
            bls_iter_time = time.time() - t_bls_start
            timing_bls.append(bls_iter_time)
            timing_bls_details.append({'iter': sig_idx + 1, 'time': bls_iter_time, 'n_freqs': len(power_values), 'period': 0.0, 'sde': 0.0, 'snr': 0.0})
            break
        bls_power_peak = float(power_values[idx])
        bls_sde_raw = raw_sde(power_values, idx)
        bls_sde = detrended_sde(power_values, idx)
        peak = refine_peak(spec, idx, baseline_d)
        if peak['refined']:
            n_refined += 1
        bls_period_d = peak['period']
        bls_epoch = peak['epoch']
        bls_duration_d = peak['duration']
        bls_depth_ppm = float(peak['depth'] * 1e6)
        bls_depth_snr = float(peak['depth_snr'])
        bls_iter_time = time.time() - t_bls_start
        timing_bls.append(bls_iter_time)
        timing_bls_details.append({
            'iter': sig_idx + 1,
            'time': bls_iter_time,
            'n_freqs': len(power_values),
            'period': bls_period_d,
            'sde': bls_sde,
            'snr': bls_depth_snr
        })
        if bls_sde < MIN_SDE or bls_depth_snr < MIN_SNR:
            break
        if use_resolve_aliases:
            s_err = np.asarray(lc_search.flux_err.value, dtype=float) if 'flux_err' in lc_search.columns else None
            alias_res = resolve_alias_period(np.asarray(lc_search.time.value, dtype=float), np.asarray(lc_search.flux.value, dtype=float), s_err, bls_period_d, bls_epoch, bls_duration_d, spec['period'], power_values)
            if alias_res['factor'] != 1.0:
                bls_period_d = alias_res['period']
                bls_epoch = alias_res['epoch']
                bls_depth_ppm = float(alias_res['depth'] * 1e6)
                alias_corrections += 1
                alias_factors_list.append(str(round(float(alias_res['factor']), 4)))
            if is_alias_duplicate(bls_period_d, found_periods):
                dup_mask = lc_search.create_transit_mask(period=bls_period_d, transit_time=bls_epoch, duration=bls_duration_d * 1.5)
                lc_search = lc_search[~dup_mask]
                lc_restore = drop_transit_points(lc_restore, bls_period_d, bls_epoch, bls_duration_d * 1.5)
                continue
        search_epoch = bls_epoch
        search_duration_d = bls_duration_d
        lc_cand, n_in_pool = restore_transit_points(lc_search, lc_restore, bls_period_d, search_epoch, search_duration_d)
        n_restored = n_in_pool
        if not restore_allowed(lc_search, lc_restore, n_in_pool, bls_period_d, search_epoch, search_duration_d):
            lc_cand = lc_search
            n_restored = 0
        reestimated = False
        if restored_fraction(lc_search, n_restored, bls_period_d, search_epoch, search_duration_d) >= REESTIMATE_MIN_RESTORED_FRACTION:
            local = reestimate_transit(lc_cand, bls_period_d, dur_grid)
            if local is not None:
                bls_epoch = float(search_epoch + ((local['epoch'] - search_epoch + 0.5 * bls_period_d) % bls_period_d) - 0.5 * bls_period_d)
                bls_duration_d = local['duration']
                bls_depth_ppm = float(local['depth'] * 1e6)
                reestimated = True
        times_cand = np.asarray(lc_cand.time.value, dtype=float)
        flux_cand = np.asarray(lc_cand.flux.value, dtype=float)
        n_transits_observed = count_observed_transits(times_cand, bls_period_d, bls_epoch, bls_duration_d, cadence_d)
        if n_transits_observed < MIN_TRANSITS_OBSERVED:
            n_few_transits += 1
            lc_search = drop_transit_union(lc_search, bls_period_d, search_epoch, search_duration_d * 1.5, bls_epoch, bls_duration_d * 1.5)
            lc_restore = drop_transit_union(lc_restore, bls_period_d, search_epoch, search_duration_d * 1.5, bls_epoch, bls_duration_d * 1.5)
            continue
        if use_resolve_aliases:
            found_periods.append(bls_period_d)
        if n_restored > 0 and not reestimated:
            depth_cand_ppm = box_depth_ppm(lc_cand, bls_period_d, bls_epoch, bls_duration_d)
            if np.isfinite(depth_cand_ppm):
                bls_depth_ppm = depth_cand_ppm
        cand_snr = compute_depth_snr(lc_cand, bls_period_d, bls_epoch, bls_duration_d)
        if np.isfinite(cand_snr):
            bls_depth_snr = cand_snr
        restored_points.append(n_restored)
        restore_candidates.append(n_in_pool)
        reestimated_flags.append(int(reestimated))
        sef = single_event_fraction(times_cand, flux_cand, bls_period_d, bls_epoch, bls_duration_d, cadence_d)
        dur_edge = duration_at_grid_edge(bls_duration_d, dur_grid, bls_period_d)
        transit_count = int(baseline_d / bls_period_d)
        duty_cycle = float(bls_duration_d / bls_period_d)
        rec_idx = len(features_list)

        t_feat_start = time.time()
        folded = lc_cand.fold(period=bls_period_d, epoch_time=bls_epoch, normalize_phase=False)
        phase_times = np.asarray(folded.time.value, dtype=float)
        fold_flux = np.asarray(folded.flux.value, dtype=float)
        norm_phase = phase_times / bls_period_d
        norm_phase = (norm_phase + 0.5) % 1.0 - 0.5
        binned_phase = bin_folded_curve(norm_phase, fold_flux)
        sig_id = f'{tid}_inv{rec_idx}' if inverted else f'{tid}_{rec_idx}'
        zoom_mask = np.abs(phase_times) <= (bls_duration_d * 2.0)
        if np.any(zoom_mask):
            zoom_phase = phase_times[zoom_mask] / (bls_duration_d * 2.0)
            zoom_phase = (zoom_phase + 0.5) % 1.0 - 0.5
            binned_zoom = bin_folded_curve(zoom_phase, fold_flux[zoom_mask])
        else:
            binned_zoom = np.ones(201)
        curves_dict[sig_id] = np.stack([binned_phase, binned_zoom])
        match_flags = {'koi_fpflag_nt': 0, 'koi_fpflag_ss': 0, 'koi_fpflag_co': 0, 'koi_fpflag_ec': 0}
        if inverted:
            match_status = 'INVERTED'
            match_label = 'INVERTED'
        else:
            match_status = 'UNMATCHED'
            match_label = 'UNMATCHED'
            for r in row_dicts:
                cat_p = r.get('catalog_period', np.nan)
                if pd.isna(cat_p):
                    continue
                cat_p_val = float(cat_p)
                if not (np.isfinite(cat_p_val) and cat_p_val > 0):
                    continue
                kind = match_period_ratio(bls_period_d / cat_p_val)
                if kind == 'MATCHED':
                    cat_t0 = r.get('koi_time0bk', np.nan)
                    if cat_t0 is not None and not pd.isna(cat_t0):
                        cat_t0_val = float(cat_t0)
                        if np.isfinite(cat_t0_val):
                            tol_phase = max(0.5 * bls_duration_d / cat_p_val, 0.05)
                            if abs(float(_wrapped_phase(bls_epoch, cat_p_val, cat_t0_val))) > tol_phase:
                                continue
                    match_status = 'MATCHED'
                    match_label = r.get('label', 'UNMATCHED')
                    if mission == 'Kepler':
                        match_flags = {
                            'koi_fpflag_nt': r.get('koi_fpflag_nt', 0),
                            'koi_fpflag_ss': r.get('koi_fpflag_ss', 0),
                            'koi_fpflag_co': r.get('koi_fpflag_co', 0),
                            'koi_fpflag_ec': r.get('koi_fpflag_ec', 0)
                        }
                    break
                elif kind == 'HARMONIC':
                    match_status = 'HARMONIC'
                    match_label = 'HARMONIC'
        folded_double = lc_cand.fold(period=bls_period_d * 2, epoch_time=bls_epoch, normalize_phase=False)
        folded_double_t = np.asarray(folded_double.time.value, dtype=float)
        folded_double_f = np.asarray(folded_double.flux.value, dtype=float)
        odd_mask = np.abs(folded_double_t) < (bls_duration_d / 2.0)
        even_mask = (bls_period_d - np.abs(folded_double_t)) < (bls_duration_d / 2.0)
        flux_odd = folded_double_f[odd_mask]
        flux_even = folded_double_f[even_mask]
        med_odd = float(np.nanmedian(flux_odd)) if np.any(np.isfinite(flux_odd)) else 1.0
        med_even = float(np.nanmedian(flux_even)) if np.any(np.isfinite(flux_even)) else 1.0
        odd_even_depth_diff_ppm = abs(med_odd - med_even) * 1e6
        combined_std = float(np.nanstd(folded_double_f))
        odd_even_sigma = float(abs(med_odd - med_even) / combined_std) if combined_std > 0 else 0.0
        in_trans_mask = np.abs(phase_times) < (bls_duration_d / 2.0)
        sec_mask = (bls_period_d / 2.0 - np.abs(phase_times)) < (bls_duration_d / 2.0)
        oot_mask = (~in_trans_mask) & (~sec_mask) & np.isfinite(fold_flux)
        oot_base = float(np.nanmedian(fold_flux[oot_mask])) if np.any(oot_mask) else 1.0
        flux_sec = fold_flux[sec_mask]
        flux_sec_valid = flux_sec[np.isfinite(flux_sec)]
        sec_depth = float(oot_base - np.nanmedian(flux_sec_valid)) if len(flux_sec_valid) > 0 else 0.0
        secondary_depth_ppm = float(sec_depth * 1e6)
        secondary_snr = float(sec_depth / combined_std) if combined_std > 0 else 0.0
        harmonic_power_ratio = compute_harmonic_power_ratio(spec['period'], power_values, bls_period_d)
        flux_in_trans = fold_flux[in_trans_mask]
        flux_in_valid = flux_in_trans[np.isfinite(flux_in_trans)]
        cent_mask = np.abs(phase_times) < (bls_duration_d / 4.0)
        flux_cent = fold_flux[cent_mask]
        flux_cent_valid = flux_cent[np.isfinite(flux_cent)]
        if len(flux_in_valid) > 0 and len(flux_cent_valid) > 0:
            depth_full = float(oot_base - np.mean(flux_in_valid))
            depth_cent = float(oot_base - np.mean(flux_cent_valid))
            shape_v_u_ratio = float(depth_cent / depth_full) if abs(depth_full) > 1e-9 else np.nan
        else:
            shape_v_u_ratio = np.nan
        in_transit_scatter_ppm = float(np.std(flux_in_valid) * 1e6) if len(flux_in_valid) > 0 else 0.0
        transit_depths = []
        valid_cand = np.isfinite(times_cand) & np.isfinite(flux_cand)
        t_val = times_cand[valid_cand]
        f_val = flux_cand[valid_cand]
        if len(t_val) > 0 and bls_period_d > 0:
            k_lo = int(np.ceil((float(np.min(t_val)) - bls_epoch) / bls_period_d))
            k_hi = int(np.floor((float(np.max(t_val)) - bls_epoch) / bls_period_d))
            for k in range(k_lo, k_hi + 1):
                mid = bls_epoch + k * bls_period_d
                mask = np.abs(t_val - mid) < (bls_duration_d / 2.0)
                if int(np.sum(mask)) >= 2:
                    transit_depths.append(float(oot_base - np.mean(f_val[mask])))
        depth_scatter_ppm = float(np.std(transit_depths, ddof=1) * 1e6) if len(transit_depths) >= 2 else np.nan

        oe_z = odd_even_z(times_cand, flux_cand, bls_period_d, bls_epoch, bls_duration_d)
        sec_z, sec_phase = secondary_search(times_cand, flux_cand, bls_period_d, bls_epoch, bls_duration_d)
        imp_rad = implied_radius_rjup(star_feats.get('star_radius', np.nan), bls_depth_ppm)
        dur_ratio = duration_ratio(bls_duration_d, bls_period_d, star_feats.get('star_radius', np.nan), star_feats.get('star_logg', np.nan))
        eb_match = eb_period_match(bls_period_d, eb_periods)

        if centroid_segments is not None:
            c_segs = centroid_segments
        else:
            col_det = np.asarray(lc_cand['centroid_col_detrended'].value, dtype=float) if 'centroid_col_detrended' in lc_cand.columns else np.full(len(lc_cand), np.nan)
            row_det = np.asarray(lc_cand['centroid_row_detrended'].value, dtype=float) if 'centroid_row_detrended' in lc_cand.columns else np.full(len(lc_cand), np.nan)
            c_segs = [(times_cand, col_det, row_det, None)]
        c_shift_col_sig, c_shift_row_sig, c_shift_tot_sig, c_shift_tot_arcsec = compute_centroid_shift(c_segs, bls_period_d, bls_epoch, bls_duration_d, mission)

        feat = {
            'signal_id': sig_id, 'target_id': tid, 'signal_index': rec_idx, 'pipeline_version': pipeline_ver,
            'mission': mission, 'label': match_label, 'match_status': match_status,
            'bls_period_d': bls_period_d, 'bls_epoch': bls_epoch, 'bls_duration_d': bls_duration_d,
            'bls_depth_ppm': bls_depth_ppm, 'bls_depth_snr': bls_depth_snr,
            'bls_power_peak': bls_power_peak, 'bls_sde': bls_sde, 'bls_sde_raw': bls_sde_raw,
            'transit_count': transit_count, 'n_transits_observed': n_transits_observed,
            'single_event_fraction': sef, 'dur_at_grid_edge': dur_edge,
            'duty_cycle': duty_cycle, 'odd_even_depth_diff_ppm': odd_even_depth_diff_ppm,
            'odd_even_sigma': odd_even_sigma, 'odd_even_z': oe_z, 'secondary_depth_ppm': secondary_depth_ppm,
            'secondary_snr': secondary_snr, 'secondary_z': sec_z, 'secondary_phase': sec_phase,
            'implied_radius_rjup': imp_rad, 'duration_ratio': dur_ratio, 'eb_period_match': eb_match,
            'harmonic_power_ratio': harmonic_power_ratio,
            'shape_v_u_ratio': shape_v_u_ratio, 'in_transit_scatter_ppm': in_transit_scatter_ppm,
            'depth_scatter_ppm': depth_scatter_ppm,
        }
        feat.update(star_feats)
        feat.update({
            'centroid_shift_col_sigma': c_shift_col_sig,
            'centroid_shift_row_sigma': c_shift_row_sig,
            'centroid_shift_total_sigma': c_shift_tot_sig,
            'centroid_shift_total_arcsec': c_shift_tot_arcsec
        })
        if mission == 'Kepler':
            feat.update(match_flags)
        features_list.append(feat)
        timing_feats.append(time.time() - t_feat_start)

        lc_search = drop_transit_union(lc_search, bls_period_d, search_epoch, search_duration_d * 1.5, bls_epoch, bls_duration_d * 1.5)
        lc_restore = drop_transit_union(lc_restore, bls_period_d, search_epoch, search_duration_d * 1.5, bls_epoch, bls_duration_d * 1.5)

    for f_item in features_list:
        f_item['n_signals_star'] = len(features_list)
    return {
        'features': features_list,
        'curves': curves_dict,
        'timing_bls': timing_bls,
        'bls_details': timing_bls_details,
        'timing_feats': timing_feats,
        'alias_corrections': alias_corrections,
        'alias_factors': alias_factors_list,
        'n_refined': n_refined,
        'n_few_transits': n_few_transits,
        'restored_points': restored_points,
        'restore_candidates': restore_candidates,
        'reestimated': reestimated_flags,
        'lc_residual': lc_search,
    }

def init_worker(sem, clip_upward=None, resolve_aliases=None, clip_isolated=None, restore_transits=None):
    global _dl_sem, CLIP_UPWARD_ONLY, RESOLVE_ALIASES, CLIP_ISOLATED, RESTORE_TRANSIT_POINTS
    _dl_sem = sem
    if clip_upward is not None:
        CLIP_UPWARD_ONLY = bool(clip_upward)
    if resolve_aliases is not None:
        RESOLVE_ALIASES = bool(resolve_aliases)
    if clip_isolated is not None:
        CLIP_ISOLATED = bool(clip_isolated)
    if restore_transits is not None:
        RESTORE_TRANSIT_POINTS = bool(restore_transits)

MAX_FAILED_ATTEMPTS = 3
DEFAULT_CHECKPOINT_EVERY = 250
DISK_WAIT_MAX_S = 600.0
DISK_WAIT_INTERVAL_S = 30.0
EMERGENCY_TIMEOUT_FACTOR = 3.0
FAILED_TABLE_COLS = ['target_id', 'star_type', 'split', 'stage', 'error', 'attempts']

def wait_for_disk(min_free_gb, max_wait_s=None, interval_s=None, free_fn=None, sleep_fn=None, clock_fn=None):
    max_wait_s = DISK_WAIT_MAX_S if max_wait_s is None else max_wait_s
    interval_s = DISK_WAIT_INTERVAL_S if interval_s is None else interval_s
    free_fn = free_fn or (lambda: shutil.disk_usage(os.path.abspath('.')).free)
    sleep_fn = sleep_fn or time.sleep
    clock_fn = clock_fn or time.time
    need = min_free_gb * 1024**3
    t0 = clock_fn()
    while True:
        if free_fn() >= need:
            return True
        waited = clock_fn() - t0
        if waited >= max_wait_s:
            return False
        sleep_fn(min(interval_s, max(0.0, max_wait_s - waited)))

def target_name_matches(tid, target_name):
    want = re.findall(r'\d+', str(tid))
    got = re.findall(r'\d+', str(target_name))
    if not want or not got:
        return False
    return int(want[-1]) in {int(g) for g in got}

def not_enough_points_message(n_files, n_raw, n_finite, n_clipped, min_points):
    return f'Not enough valid points: files={n_files}, raw={n_raw}, finite={n_finite}, clipped={n_clipped}, min={min_points}'

def classify_failure_stage(err):
    low = str(err).lower()
    if 'download' in low or 'search' in low:
        return 'download'
    if 'timeout' in low:
        return 'timeout'
    if 'stitch' in low or 'flatten' in low:
        return 'stitch'
    return 'features'

def process_star_task(starts, *task):
    t0 = time.time()
    try:
        starts[str(task[0])] = t0
    except Exception:
        pass
    return t0, process_single_star(*task)

def find_emergency_expired(active, starts, now, star_timeout, factor=None):
    factor = EMERGENCY_TIMEOUT_FACTOR if factor is None else factor
    limit = factor * star_timeout
    expired = []
    for f, (tid_str, submit_t) in list(active.items()):
        started = starts.get(str(tid_str))
        if started is not None and now - started > limit:
            expired.append((f, tid_str, started))
    return expired

def failed_diag_row(tid_str, err, elapsed, pipeline_ver, inverted_flag=False):
    row = {
        'target_id': tid_str,
        'pipeline_version': pipeline_ver,
        'n_files': 0,
        'n_quarters': 0,
        'baseline_d': 0.0,
        'signals_found': 0,
        'matched_count': 0,
        'harmonic_count': 0,
        'unmatched_count': 0,
        'status': f'FAILED: {err}',
        'max_sde': 0.0,
        'max_snr': 0.0,
        'time_dl_s': 0.0,
        'time_stitch_s': 0.0,
        'time_bls_s': 0.0,
        'time_feats_s': 0.0,
        'time_total_s': round(elapsed, 2),
        'alias_corrections': 0,
        'alias_factors': ''
    }
    row.update(diag_restore_fields(None))
    row.update(diag_inverted_fields(inverted_flag, 0))
    return row

def update_failed_table(path, recovered, updates):
    rows = {}
    if os.path.exists(path) and os.path.getsize(path) > 0:
        df_old = pd.read_csv(path, dtype={'target_id': str, 'star_type': str, 'split': str, 'stage': str, 'error': str})
        for rec in df_old.to_dict('records'):
            rows[str(rec['target_id'])] = rec
    for tid in recovered:
        rows.pop(str(tid), None)
    for tid, (err, stage, att) in updates.items():
        base = rows.get(str(tid), {'target_id': str(tid), 'star_type': 'UNKNOWN', 'split': 'UNKNOWN'})
        base['stage'] = str(stage)
        base['error'] = str(err)
        base['attempts'] = int(att)
        rows[str(tid)] = base
    if not rows:
        if os.path.exists(path):
            os.remove(path)
        return
    out = pd.DataFrame(list(rows.values()))
    for c in FAILED_TABLE_COLS:
        if c not in out.columns:
            out[c] = 'UNKNOWN' if c in ('star_type', 'split') else ''
    out[FAILED_TABLE_COLS].to_csv(path, index=False, encoding='utf-8')

EXTRACTOR_LOG_PATH = os.path.join('logs', 'extractor_errors.log')

def setup_logger(verbose=False):
    os.makedirs('logs', exist_ok=True)
    return onyx_console.build_logger('extractor', EXTRACTOR_LOG_PATH, verbose=verbose)

def header_lines(args, mode, total, done, to_process, perm_failed):
    logical = os.cpu_count() or 1
    lines = [f"Project Onyx extractor | Mission: {args.mission} | Mode: {mode}" + (' (quick)' if args.quick else '')]
    lines.append(f"Workers: {args.workers} ({logical} logical cores)")
    stars = f"Stars: {total} total | {done} already done | {to_process} to process"
    if perm_failed:
        stars += f" | {perm_failed} permanently failed (skipped)"
    lines.append(stars)
    return lines

def get_dir_size(path):
    total = 0
    if not os.path.exists(path): return total
    try:
        with os.scandir(path) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat().st_size
                elif entry.is_dir(follow_symlinks=False):
                    total += get_dir_size(entry.path)
    except Exception:
        pass
    return total

def fetch_labels(mission):
    os.makedirs(os.path.join('data', 'labels'), exist_ok=True)
    csv_path = os.path.join('data', 'labels', 'kepler_labels.csv' if mission == 'Kepler' else 'tess_labels.csv')
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df = pd.read_csv(csv_path, dtype={'target_id': str})
            if len(df) > 0 and (mission != 'Kepler' or ('koi_time0bk' in df.columns and 'koi_duration' in df.columns)):
                return df
        except Exception:
            pass
    if mission == 'Kepler':
        try:
            labels_table = NasaExoplanetArchive.query_criteria(table='cumulative', select='kepid,koi_disposition,koi_period,koi_depth,koi_time0bk,koi_duration,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec')
            df = labels_table.to_pandas()
            df.rename(columns={'kepid': 'target_id', 'koi_disposition': 'label', 'koi_period': 'catalog_period'}, inplace=True)
            df['target_id'] = df['target_id'].astype(str)
            df.to_csv(csv_path, index=False, encoding='utf-8')
            return df
        except Exception:
            if os.path.exists(csv_path):
                return pd.read_csv(csv_path, dtype={'target_id': str})
            raise
    else:
        try:
            labels_table = NasaExoplanetArchive.query_criteria(table='toi', select='tic_id,tfopwg_disp,pl_orbper')
            df = labels_table.to_pandas()
            df.rename(columns={'tic_id': 'target_id', 'tfopwg_disp': 'label', 'pl_orbper': 'catalog_period'}, inplace=True)
            df['target_id'] = df['target_id'].astype(str)
            df.to_csv(csv_path, index=False, encoding='utf-8')
            return df
        except Exception:
            if os.path.exists(csv_path):
                return pd.read_csv(csv_path, dtype={'target_id': str})
            raise

def read_targets_file(filepath):
    if not filepath or not os.path.exists(filepath):
        return []
    with open(filepath, 'rb') as f:
        raw = f.read()
    if not raw:
        return []
    encodings = ['utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be', 'utf-8', 'latin-1']
    for enc in encodings:
        try:
            text = raw.decode(enc)
            lines = [l.strip().replace('\x00', '') for l in text.splitlines()]
            cleaned = [l for l in lines if l]
            if cleaned:
                return cleaned
        except Exception:
            continue
    return []

def bin_folded_curve(time_array, flux_array, bins=201, range_min=-0.5, range_max=0.5):
    bins_edges = np.linspace(range_min, range_max, bins + 1)
    binned_flux = np.zeros(bins)
    for i in range(bins):
        mask = (time_array >= bins_edges[i]) & (time_array < bins_edges[i+1])
        if np.any(mask):
            binned_flux[i] = np.nanmedian(flux_array[mask])
        else:
            binned_flux[i] = np.nan
    nan_mask = np.isnan(binned_flux)
    if np.any(nan_mask) and not np.all(nan_mask):
        valid_idx = np.where(~nan_mask)[0]
        binned_flux[nan_mask] = np.interp(np.where(nan_mask)[0], valid_idx, binned_flux[valid_idx])
    elif np.all(nan_mask):
        binned_flux[:] = 1.0
    return binned_flux

def inject_transit(time, flux, period, epoch, rp_rs, duration):
    phase = ((time - epoch) % period) / period
    phase[phase > 0.5] -= 1.0
    time_from_mid = phase * period
    half_dur = duration / 2.0
    ingress = max(duration * 0.1, 0.001)
    depth = (rp_rs)**2
    model = np.ones_like(flux)
    full_mask = np.abs(time_from_mid) <= (half_dur - ingress)
    model[full_mask] = 1.0 - depth
    ing_mask = (np.abs(time_from_mid) > (half_dur - ingress)) & (np.abs(time_from_mid) <= half_dur)
    if np.any(ing_mask):
        dist = half_dur - np.abs(time_from_mid[ing_mask])
        model[ing_mask] = 1.0 - depth * (dist / ingress)
    return flux * model

def detrend_centroids(lc_col, flatten_days):
    segments = []
    for seg in lc_col:
        seg_times = np.asarray(seg.time.value, dtype=float)
        dt_seg = np.nanmedian(np.diff(seg_times)) if len(seg_times) > 1 else 0.0
        wl_seg = int(flatten_days / dt_seg) if dt_seg > 0 else 101
        if wl_seg % 2 == 0:
            wl_seg -= 1
        if wl_seg < 3:
            wl_seg = 3
        if wl_seg > len(seg):
            wl_seg = len(seg) if len(seg) % 2 != 0 else len(seg) - 1

        col_det_q = np.full(len(seg), np.nan, dtype=float)
        if 'centroid_col' in seg.columns:
            raw_col = np.asarray(np.ma.filled(seg.centroid_col.value, np.nan), dtype=float)
            if not np.all(np.isnan(raw_col)) and wl_seg >= 3:
                try:
                    c_dummy = lk.LightCurve(time=seg.time, flux=raw_col)
                    _, c_trend = c_dummy.flatten(window_length=wl_seg, polyorder=2, break_tolerance=5, return_trend=True)
                    col_det_q = raw_col - np.asarray(np.ma.filled(c_trend.flux.value, np.nan), dtype=float)
                except Exception:
                    col_det_q = np.full(len(seg), np.nan, dtype=float)
        seg['centroid_col_detrended'] = u.Quantity(col_det_q, u.pixel)

        row_det_q = np.full(len(seg), np.nan, dtype=float)
        if 'centroid_row' in seg.columns:
            raw_row = np.asarray(np.ma.filled(seg.centroid_row.value, np.nan), dtype=float)
            if not np.all(np.isnan(raw_row)) and wl_seg >= 3:
                try:
                    r_dummy = lk.LightCurve(time=seg.time, flux=raw_row)
                    _, r_trend = r_dummy.flatten(window_length=wl_seg, polyorder=2, break_tolerance=5, return_trend=True)
                    row_det_q = raw_row - np.asarray(np.ma.filled(r_trend.flux.value, np.nan), dtype=float)
                except Exception:
                    row_det_q = np.full(len(seg), np.nan, dtype=float)
        seg['centroid_row_detrended'] = u.Quantity(row_det_q, u.pixel)

        q_val = getattr(seg, 'quarter', None)
        if q_val is None and hasattr(seg, 'meta') and isinstance(seg.meta, dict):
            q_val = seg.meta.get('QUARTER')
        if q_val is not None:
            try:
                q_val = int(q_val)
            except (TypeError, ValueError):
                q_val = None
        segments.append((seg_times, col_det_q, row_det_q, q_val))
    return segments

def _chi2_to_sigma(val, df):
    if df <= 0 or not np.isfinite(val) or val <= 0.0:
        return 0.0
    logsf = float(st.chi2.logsf(val, df))
    if not np.isfinite(logsf):
        half_k = 0.5 * df
        half_x = 0.5 * val
        logsf = -half_x + (half_k - 1.0) * np.log(half_x) - float(gammaln(half_k))
    log_half = logsf - np.log(2.0)
    if log_half >= -np.log(2.0):
        return 0.0
    sig = float(-ndtri_exp(log_half))
    if not np.isfinite(sig):
        t_val = max(-2.0 * log_half, 1.0)
        sig = float(np.sqrt(max(t_val - np.log(2.0 * np.pi * t_val), 0.0)))
    return max(0.0, sig)

def _quarter_axis_shift(t_in, in_vals, out_vals, period, epoch):
    n_in = len(in_vals)
    n_out = len(out_vals)
    d_q = float(np.nanmean(in_vals) - np.nanmean(out_vals))
    var_out = float(np.nanvar(out_vals, ddof=1))
    var_in = float(np.nanvar(in_vals, ddof=1)) if n_in >= 2 else 0.0
    if n_in < 2 or not np.isfinite(var_in) or var_in <= 0.0:
        s_out = float(np.sqrt(var_out)) if (np.isfinite(var_out) and var_out > 0.0) else 0.0
        se_two = float(s_out * np.sqrt(1.0 / n_in + 1.0 / n_out))
    else:
        v_out = var_out if (np.isfinite(var_out) and var_out > 0.0) else 0.0
        se_two = float(np.sqrt(var_in / n_in + v_out / n_out))
    k_in = np.round((t_in - epoch) / period).astype(np.int64)
    transit_means = []
    for k_val in np.unique(k_in):
        m_k = k_in == k_val
        if int(np.sum(m_k)) >= 2:
            transit_means.append(float(np.nanmean(in_vals[m_k])))
    if len(transit_means) >= 2:
        se_tr = float(np.std(transit_means, ddof=1) / np.sqrt(len(transit_means)))
        se_q = max(se_two, se_tr)
    else:
        se_q = se_two
    return d_q, se_q

def compute_centroid_shift(segments, period, epoch, duration, mission):
    if not segments or not (np.isfinite(period) and period > 0 and np.isfinite(duration) and duration > 0 and np.isfinite(epoch)):
        return 0.0, 0.0, 0.0, 0.0
    groups = {}
    for seg_idx, seg in enumerate(segments):
        times_q = np.asarray(seg[0], dtype=float)
        col_det_q = np.asarray(seg[1], dtype=float)
        row_det_q = np.asarray(seg[2], dtype=float)
        quarter_q = seg[3] if len(seg) >= 4 else None
        if len(times_q) == 0 or len(col_det_q) != len(times_q) or len(row_det_q) != len(times_q):
            continue
        phase_q = ((times_q - epoch + period / 2.0) % period) - period / 2.0
        valid_q = np.isfinite(times_q) & np.isfinite(col_det_q) & np.isfinite(row_det_q)
        in_mask = (np.abs(phase_q) <= (duration / 2.0)) & valid_q
        out_mask = (np.abs(phase_q) > (duration / 2.0)) & (np.abs(phase_q) <= (3.0 * duration)) & valid_q
        n_in = int(np.sum(in_mask))
        n_out = int(np.sum(out_mask))
        if n_in < 3 or n_out < 10:
            continue
        t_in = times_q[in_mask]
        d_col_q, se_col_q = _quarter_axis_shift(t_in, col_det_q[in_mask], col_det_q[out_mask], period, epoch)
        d_row_q, se_row_q = _quarter_axis_shift(t_in, row_det_q[in_mask], row_det_q[out_mask], period, epoch)
        if not (np.isfinite(d_col_q) and np.isfinite(d_row_q) and np.isfinite(se_col_q) and se_col_q > 0.0 and np.isfinite(se_row_q) and se_row_q > 0.0):
            continue
        g_key = ('seg', seg_idx)
        if mission == 'Kepler' and quarter_q is not None:
            try:
                g_key = ('season', int(quarter_q) % 4)
            except (TypeError, ValueError):
                g_key = ('seg', seg_idx)
        groups.setdefault(g_key, []).append((d_col_q, se_col_q, d_row_q, se_row_q))

    if not groups:
        return 0.0, 0.0, 0.0, 0.0

    px_scale = 3.98 if mission == 'Kepler' else 21.0
    z_col_list = []
    z_row_list = []
    r_list = []
    w_r_list = []
    for items in groups.values():
        d_col_arr = np.array([x[0] for x in items], dtype=float)
        se_col_arr = np.array([x[1] for x in items], dtype=float)
        d_row_arr = np.array([x[2] for x in items], dtype=float)
        se_row_arr = np.array([x[3] for x in items], dtype=float)
        w_col = 1.0 / (se_col_arr ** 2)
        w_row = 1.0 / (se_row_arr ** 2)
        w_col_sum = float(np.sum(w_col))
        w_row_sum = float(np.sum(w_row))
        d_col_s = float(np.sum(w_col * d_col_arr) / w_col_sum)
        se_col_s = float(1.0 / np.sqrt(w_col_sum))
        d_row_s = float(np.sum(w_row * d_row_arr) / w_row_sum)
        se_row_s = float(1.0 / np.sqrt(w_row_sum))
        z_col_s = d_col_s / se_col_s
        z_row_s = d_row_s / se_row_s
        z_col_list.append(z_col_s)
        z_row_list.append(z_row_s)
        r_s = float(np.sqrt(d_col_s ** 2 + d_row_s ** 2) * px_scale)
        w_r_s = 1.0 / (se_col_s ** 2 + se_row_s ** 2)
        r_list.append(r_s)
        w_r_list.append(w_r_s)

    k_groups = len(z_col_list)
    if k_groups == 0:
        return 0.0, 0.0, 0.0, 0.0
    chi2_col = float(np.sum(np.square(z_col_list)))
    chi2_row = float(np.sum(np.square(z_row_list)))
    chi2_tot = chi2_col + chi2_row
    c_shift_col_sig = _chi2_to_sigma(chi2_col, k_groups)
    c_shift_row_sig = _chi2_to_sigma(chi2_row, k_groups)
    c_shift_tot_sig = _chi2_to_sigma(chi2_tot, 2 * k_groups)
    w_r_arr = np.asarray(w_r_list, dtype=float)
    r_arr = np.asarray(r_list, dtype=float)
    c_shift_tot_arcsec = float(np.sum(w_r_arr * r_arr) / np.sum(w_r_arr))
    return c_shift_col_sig, c_shift_row_sig, c_shift_tot_sig, c_shift_tot_arcsec

def run_injection(tid, mission, injections_per_star, min_free_gb, flatten_days, quick_mode=False, cache_dir=None, star_timeout=1800.0, max_sectors=0, clip_upward=None, resolve_aliases=None, clip_isolated=None, restore_transits=None):
    use_clip_upward = CLIP_UPWARD_ONLY if clip_upward is None else bool(clip_upward)
    use_clip_isolated = CLIP_ISOLATED if clip_isolated is None else bool(clip_isolated)
    use_restore = RESTORE_TRANSIT_POINTS if restore_transits is None else bool(restore_transits)
    free_bytes = shutil.disk_usage(os.path.abspath('.')).free
    if free_bytes < min_free_gb * 1024**3: return None, tid, 'Disk space below threshold'
    start_t = time.time()
    deadline = start_t + star_timeout
    base_cache = cache_dir if cache_dir else tempfile.gettempdir()
    tmp_dir = os.path.join(base_cache, f'onyx_inj_{tid}_{os.getpid()}_{int(time.time()*1000)}')
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        author = 'Kepler' if mission == 'Kepler' else 'SPOC'
        search_target = f"KIC {tid}" if mission == 'Kepler' and not str(tid).startswith('KIC') else (f"TIC {tid}" if mission == 'TESS' and not str(tid).startswith('TIC') else str(tid))
        for attempt in range(3):
            if time.time() > deadline:
                return None, tid, f'TimeoutError: Exceeded {star_timeout}s'
            try:
                search_result = lk.search_lightcurve(search_target, author=author, cadence='long')
                if search_result is not None and len(search_result) > 0:
                    break
            except Exception:
                time.sleep(2 ** (attempt + 1))
        else: return None, tid, 'Download failed'
        if len(search_result) == 0: return None, tid, 'No lightcurves found'
        if mission == 'Kepler' and 'target_name' in search_result.table.colnames:
            target_mask = [target_name_matches(tid, t_name) for t_name in search_result.table['target_name']]
            if any(target_mask):
                search_result = search_result[target_mask]
        if max_sectors > 0 and len(search_result) > max_sectors:
            search_result = search_result[:max_sectors]
        if time.time() > deadline:
            return None, tid, f'TimeoutError: Exceeded {star_timeout}s'
        lc_col = None
        for dl_attempt in range(3):
            if time.time() > deadline:
                return None, tid, f'TimeoutError: Exceeded {star_timeout}s'
            try:
                lc_col = search_result.download_all(download_dir=tmp_dir)
                if lc_col is not None and len(lc_col) > 0:
                    break
            except Exception as dl_err:
                if dl_attempt == 2:
                    return None, tid, f'DownloadError: {dl_err}'
                time.sleep(2 ** (dl_attempt + 1))
        if lc_col is None or len(lc_col) == 0: return None, tid, 'No lightcurves found'
        centroid_segments = detrend_centroids(lc_col, flatten_days)
        lc = lc_col.stitch(corrector_func=lambda x: x.normalize())
        lc = clip_outliers(lc.remove_nans(), upward_only=use_clip_upward, isolated=use_clip_isolated)
        if len(lc) < 500: return None, tid, 'Not enough points'
        times = np.asarray(lc.time.value, dtype=float)
        flux_val = np.asarray(lc.flux.value, dtype=float)
        baseline = float(np.nanmax(times) - np.nanmin(times))
        star_radius = float(lc.meta.get('RADIUS', 1.0)) if lc.meta.get('RADIUS') is not None and not np.isnan(lc.meta.get('RADIUS')) else 1.0
        results = []
        features = []
        freq_factor = 5000 if quick_mode else 500
        dur_grid = np.linspace(0.05, 0.40, 4) if quick_mode else np.linspace(0.04, 0.45, 10)
        for inj_idx in range(injections_per_star):
            if time.time() > deadline:
                break
            inj_period = float(np.random.uniform(1.0, 30.0))
            inj_rad_earth = float(np.random.uniform(0.8, 15.0))
            rp_rs = (inj_rad_earth * 0.009168) / star_radius
            duration = float(np.random.uniform(0.05, 0.3))
            epoch = float(np.random.uniform(times[0], times[0] + inj_period))
            b = float(np.random.uniform(0.0, 0.8))
            inj_flux = inject_transit(times, flux_val, inj_period, epoch, rp_rs, duration)
            inj_lc = lk.LightCurve(time=lc.time, flux=inj_flux)
            med_diff = np.nanmedian(np.diff(times))
            wl = int(flatten_days / med_diff) if med_diff > 0 else 101
            if wl % 2 == 0: wl -= 1
            if wl < 3: wl = 3
            if wl > len(inj_lc): wl = len(inj_lc) if len(inj_lc) % 2 != 0 else len(inj_lc) - 1
            inj_flat = inj_lc.flatten(window_length=wl, polyorder=2, break_tolerance=5)
            bls = inj_flat.to_periodogram(method='bls', minimum_period=0.5, maximum_period=min(100.0, baseline/2.0), frequency_factor=freq_factor, duration=dur_grid)
            if len(bls.power) == 0: continue
            rec_period = float(bls.period_at_max_power.value)
            rec_epoch = float(bls.transit_time_at_max_power.value)
            p_vals = np.array(bls.power.value)
            sde = float((np.nanmax(p_vals) - np.nanmean(p_vals)) / np.nanstd(p_vals))
            snr = float(np.nanmax(bls.snr))
            recovered = 0
            alias_type = 'none'
            ratio = rec_period / inj_period
            def epoch_match(e1, e2, p, dur):
                diff = abs((e1 - e2) % p)
                diff = min(diff, p - diff)
                return diff < (dur / 2.0)
            if abs(ratio - 1.0) < 0.01 and epoch_match(rec_epoch, epoch, inj_period, duration):
                recovered = 1
            elif (abs(ratio - 0.5) < 0.01 or abs(ratio - 2.0) < 0.01 or abs(ratio - 3.0) < 0.01) and epoch_match(rec_epoch, epoch, inj_period, duration):
                alias_type = 'alias'
            c_col_sig, c_row_sig, c_tot_sig, c_tot_arcsec = compute_centroid_shift(centroid_segments, inj_period, epoch, duration, mission)
            res = {
                'target_id': tid, 'period_d': inj_period, 'radius_earth': inj_rad_earth,
                'depth_ppm': (rp_rs**2)*1e6, 'duration_d': duration, 'impact_b': b,
                'recovered': recovered, 'alias_type': alias_type,
                'bls_sde': sde, 'bls_depth_snr': snr, 'star_radius': star_radius,
                'centroid_shift_col_sigma': c_col_sig,
                'centroid_shift_row_sigma': c_row_sig,
                'centroid_shift_total_sigma': c_tot_sig,
                'centroid_shift_total_arcsec': c_tot_arcsec
            }
            results.append(res)
            if recovered:
                rem_timeout = max(10.0, deadline - time.time())
                feat, _, _, _, _, _ = process_single_star(tid, mission, [{'catalog_period': inj_period, 'label': 'INJECTED'}], True, 0, flatten_days, 1, quick_mode=quick_mode, cache_dir=cache_dir, star_timeout=rem_timeout, max_sectors=max_sectors, clip_upward=clip_upward, resolve_aliases=resolve_aliases, clip_isolated=use_clip_isolated, restore_transits=use_restore)
                if feat and len(feat) > 0:
                    feat[0]['centroid_shift_col_sigma'] = c_col_sig
                    feat[0]['centroid_shift_row_sigma'] = c_row_sig
                    feat[0]['centroid_shift_total_sigma'] = c_tot_sig
                    feat[0]['centroid_shift_total_arcsec'] = c_tot_arcsec
                    features.append(feat[0])
        return results, features, tid, None
    except Exception as e:
        return None, None, tid, str(type(e).__name__) + ' - ' + str(e)
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

def process_single_star(tid, mission, row_dicts, keep_raw, min_free_gb, flatten_days, max_signals, quick_mode=False, cache_dir=None, star_timeout=1800.0, max_sectors=0, clip_upward=None, resolve_aliases=None, inverted_control=False, eb_periods=None, clip_isolated=None, restore_transits=None):
    use_clip_upward = CLIP_UPWARD_ONLY if clip_upward is None else bool(clip_upward)
    use_clip_isolated = CLIP_ISOLATED if clip_isolated is None else bool(clip_isolated)
    use_restore = RESTORE_TRANSIT_POINTS if restore_transits is None else bool(restore_transits)
    use_resolve_aliases = RESOLVE_ALIASES if resolve_aliases is None else bool(resolve_aliases)
    pipeline_ver = build_pipeline_version(quick_mode, flatten_days, max_signals)
    if not wait_for_disk(min_free_gb):
        return None, None, tid, f'Disk space below threshold (waited {DISK_WAIT_MAX_S:.0f}s)', 0, None
    start_t = time.time()
    deadline = start_t + star_timeout
    base_cache = cache_dir if cache_dir else tempfile.gettempdir()
    tmp_dir = os.path.join(base_cache, f'onyx_raw_{tid}_{os.getpid()}_{int(time.time()*1000)}')
    os.makedirs(tmp_dir, exist_ok=True)
    dl_size = 0
    try:
        t_dl_start = time.time()
        author = 'Kepler' if mission == 'Kepler' else 'SPOC'
        search_target = f"KIC {tid}" if mission == 'Kepler' and not str(tid).startswith('KIC') else (f"TIC {tid}" if mission == 'TESS' and not str(tid).startswith('TIC') else str(tid))
        global _dl_sem
        if _dl_sem is not None:
            _dl_sem.acquire()
        try:
            for attempt in range(3):
                if time.time() > deadline:
                    return None, None, tid, f'TimeoutError: Exceeded {star_timeout}s', dl_size, None
                try:
                    search_result = lk.search_lightcurve(search_target, author=author, cadence='long')
                    if search_result is not None and len(search_result) > 0:
                        break
                except Exception as s_err:
                    if attempt == 2:
                        return None, None, tid, f'DownloadError: Search failed: {s_err}', dl_size, None
                    time.sleep(2 ** (attempt + 1))
            else:
                return None, None, tid, 'DownloadError: No search results after retries', dl_size, None
            if len(search_result) == 0:
                return None, None, tid, 'DownloadError: No lightcurves found', dl_size, None
            if mission == 'Kepler' and 'target_name' in search_result.table.colnames:
                target_mask = [target_name_matches(tid, t_name) for t_name in search_result.table['target_name']]
                if any(target_mask):
                    search_result = search_result[target_mask]
            if max_sectors > 0 and len(search_result) > max_sectors:
                search_result = search_result[:max_sectors]
            if time.time() > deadline:
                return None, None, tid, f'TimeoutError: Exceeded {star_timeout}s', dl_size, None
            lc_col = None
            for dl_attempt in range(3):
                if time.time() > deadline:
                    return None, None, tid, f'TimeoutError: Exceeded {star_timeout}s', dl_size, None
                try:
                    lc_col = search_result.download_all(download_dir=tmp_dir)
                    if lc_col is not None and len(lc_col) > 0:
                        break
                except Exception as dl_err:
                    if dl_attempt == 2:
                        return None, None, tid, f'DownloadError: Download failed: {dl_err}', dl_size, None
                    time.sleep(2 ** (dl_attempt + 1))
        finally:
            if _dl_sem is not None:
                _dl_sem.release()
        dl_size = get_dir_size(tmp_dir)
        t_dl_end = time.time()
        timing_dl = t_dl_end - t_dl_start

        if lc_col is None or len(lc_col) == 0:
            return None, None, tid, 'DownloadError: No lightcurves found', dl_size, None

        filtered_lcs = []
        for c_lc in lc_col:
            exp_val = getattr(c_lc, 'exptime', None)
            if exp_val is None and hasattr(c_lc, 'meta') and isinstance(c_lc.meta, dict):
                exp_val = c_lc.meta.get('EXPTIME')
            if exp_val is None or exp_val >= 1700.0:
                filtered_lcs.append(c_lc)
        if len(filtered_lcs) > 0:
            lc_col = lk.LightCurveCollection(filtered_lcs)

        n_files = len(lc_col) if 'lc_col' in locals() and lc_col is not None else 0
        unique_quarters = set()
        if 'lc_col' in locals() and lc_col is not None:
            for c_lc in lc_col:
                q_val = getattr(c_lc, 'quarter', None)
                if q_val is None and hasattr(c_lc, 'meta') and isinstance(c_lc.meta, dict):
                    q_val = c_lc.meta.get('QUARTER')
                if q_val is not None:
                    unique_quarters.add(q_val)
        n_quarters = len(unique_quarters) if len(unique_quarters) > 0 else n_files

        t_stitch_start = time.time()
        centroid_segments = detrend_centroids(lc_col, flatten_days)
        lc = lc_col.stitch(corrector_func=lambda x: x.normalize())
        n_raw_points = len(lc)
        n_finite_points = int(np.sum(np.isfinite(np.asarray(lc.flux.value, dtype=float))))
        lc, lc_removed = clip_outliers_with_removed(lc.remove_nans(), upward_only=use_clip_upward, isolated=use_clip_isolated)
        if len(lc) < 500:
            return None, None, tid, not_enough_points_message(n_files, n_raw_points, n_finite_points, len(lc), 500), dl_size, None
        times = np.asarray(lc.time.value, dtype=float)
        baseline_d = float(np.nanmax(times) - np.nanmin(times))
        if baseline_d <= 0:
            return None, None, tid, 'Invalid baseline', dl_size, None
        med_diff = np.nanmedian(np.diff(times))
        if med_diff > 0:
            wl = int(flatten_days / med_diff)
            if wl % 2 == 0: wl -= 1
            if wl < 3: wl = 3
        else:
            wl = 101
        if wl > len(lc): wl = len(lc) if len(lc) % 2 != 0 else len(lc) - 1
        if wl < 3: return None, None, tid, 'Time series too short for flatten', dl_size, None
        if time.time() > deadline:
            return None, None, tid, f'TimeoutError: Exceeded {star_timeout}s', dl_size, None
        lc_flat, lc_restore = flatten_with_restore(lc, lc_removed if use_restore else None, wl)
        t_stitch_end = time.time()
        timing_stitch = t_stitch_end - t_stitch_start

        flux_flat = np.asarray(lc_flat.flux.value, dtype=float)
        flux_std_ppm = float(np.nanstd(flux_flat) * 1e6)
        flux_mad_ppm = float(np.nanmedian(np.abs(flux_flat - np.nanmedian(flux_flat))) * 1e6)
        flux_skew = float(st.skew(flux_flat, nan_policy='omit'))
        flux_kurtosis = float(st.kurtosis(flux_flat, nan_policy='omit'))
        cdpp_ppm = float(lc_flat.estimate_cdpp().value)
        pointwise_scatter_ppm = float(np.nanstd(np.diff(flux_flat)) * 1e6 / np.sqrt(2))
        acorr = np.correlate(flux_flat - np.nanmean(flux_flat), flux_flat - np.nanmean(flux_flat), mode='full')
        acorr = acorr[len(acorr)//2:]
        acorr_norm = acorr / acorr[0] if acorr[0] > 0 else acorr
        autocorr_max = float(np.nanmax(acorr_norm[1:min(100, len(acorr_norm))])) if len(acorr_norm) > 1 else 0.0
        max_p = min(100.0, baseline_d / 2.0)
        ls = lc_flat.to_periodogram(method='lombscargle', minimum_period=0.5, maximum_period=max_p, oversample_factor=10)
        ls_peak_power = float(np.nanmax(ls.power.value))
        gap_fraction = float(1.0 - (len(lc) / (baseline_d / med_diff))) if med_diff > 0 else 0.0
        star_teff = float(lc.meta.get('TEFF', np.nan)) if lc.meta.get('TEFF') is not None else np.nan
        star_radius = float(lc.meta.get('RADIUS', np.nan)) if lc.meta.get('RADIUS') is not None else np.nan
        star_logg = float(lc.meta.get('LOGG', np.nan)) if lc.meta.get('LOGG') is not None else np.nan
        star_feats = {
            'flux_std_ppm': flux_std_ppm, 'flux_mad_ppm': flux_mad_ppm, 'flux_skew': flux_skew,
            'flux_kurtosis': flux_kurtosis, 'cdpp_ppm': cdpp_ppm, 'pointwise_scatter_ppm': pointwise_scatter_ppm,
            'autocorr_max': autocorr_max, 'ls_peak_power': ls_peak_power, 'gap_fraction': gap_fraction,
            'baseline_d': baseline_d, 'star_teff': star_teff, 'star_radius': star_radius, 'star_logg': star_logg,
        }
        main_res = search_signals(lc_flat, tid, mission, row_dicts, baseline_d, med_diff, star_feats, quick_mode, max_signals, deadline, use_resolve_aliases, pipeline_ver, eb_periods=eb_periods, lc_restore=lc_restore, centroid_segments=centroid_segments)
        inv_res = None
        if inverted_control:
            t_inv_start = time.time()
            inv_source = main_res['lc_residual'] if INVERTED_MASK_MAIN_SIGNALS else lc_flat
            inv_res = search_signals(invert_light_curve(inv_source), tid, mission, [], baseline_d, med_diff, star_feats, quick_mode, max_signals, deadline, use_resolve_aliases, pipeline_ver, inverted=True, eb_periods=eb_periods, lc_restore=None, centroid_segments=centroid_segments)
            inv_res['time'] = time.time() - t_inv_start
        features_list = main_res['features']
        curves_dict = main_res['curves']
        timing_bls = main_res['timing_bls']
        timing_bls_details = main_res['bls_details']
        timing_feats = main_res['timing_feats']
        alias_corrections = main_res['alias_corrections']
        alias_factors_list = main_res['alias_factors']
        timing_total = time.time() - start_t
        timings = {
            'dl': timing_dl,
            'stitch': timing_stitch,
            'bls': sum(timing_bls),
            'bls_list': timing_bls,
            'bls_details': timing_bls_details,
            'feats': sum(timing_feats),
            'total': timing_total,
            'n_files': n_files if 'n_files' in locals() else (len(lc_col) if 'lc_col' in locals() and lc_col is not None else 0),
            'n_quarters': n_quarters if 'n_quarters' in locals() else (len(lc_col) if 'lc_col' in locals() and lc_col is not None else 0),
            'baseline_d': baseline_d if 'baseline_d' in locals() else 0.0,
            'alias_corrections': alias_corrections,
            'alias_factors': ';'.join(alias_factors_list),
            'n_refined': main_res['n_refined'],
            'n_few_transits': main_res['n_few_transits'],
            'restore_pool_points': int(len(lc_restore)) if lc_restore is not None else 0,
            'restored_points': list(main_res['restored_points']),
            'restore_candidates': list(main_res['restore_candidates']),
            'n_reestimated': int(sum(main_res['reestimated'])),
            'reestimated': list(main_res['reestimated']),
            'inverted_control': int(bool(inverted_control)),
            'inverted_features': inv_res['features'] if inv_res is not None else [],
            'inverted_time': inv_res['time'] if inv_res is not None else 0.0
        }
        return features_list, curves_dict, tid, None, dl_size, timings
    except Exception as e:
        return None, None, tid, str(type(e).__name__) + ' - ' + str(e), dl_size, None
    finally:
        if not keep_raw and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

def append_to_csv_flush(filepath, df_rows):
    if df_rows is None or len(df_rows) == 0:
        return
    hdr = not os.path.exists(filepath) or os.path.getsize(filepath) == 0
    if not hdr:
        try:
            with open(filepath, 'r', encoding='utf-8') as fh:
                existing_cols = fh.readline().strip().split(',')
            if list(df_rows.columns) != existing_cols and all(c in df_rows.columns for c in existing_cols):
                df_rows = df_rows[existing_cols]
        except Exception:
            pass
    with open(filepath, 'a', encoding='utf-8', newline='') as f:
        df_rows.to_csv(f, header=hdr, index=False)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass

def log_failure(failed_path, tid_str, err_msg, attempts_dict, stage='unknown', star_type='UNKNOWN', split='UNKNOWN'):
    att = attempts_dict.get(tid_str, 0) + 1
    attempts_dict[tid_str] = att
    df_err = pd.DataFrame([{
        'target_id': str(tid_str),
        'star_type': str(star_type),
        'split': str(split),
        'stage': str(stage),
        'error': str(err_msg),
        'attempts': att
    }])
    append_to_csv_flush(failed_path, df_err)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mission', default='Kepler', choices=['Kepler', 'TESS'])
    parser.add_argument('--limit', type=int, default=500)
    parser.add_argument('--raw-dir', default='data/raw')
    parser.add_argument('--output', default='extracted_features.csv')
    parser.add_argument('--targets-file', default='')
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    parser.add_argument('--max-download-workers', type=int, default=4)
    parser.add_argument('--keep-raw', action='store_true')
    parser.add_argument('--min-free-gb', type=float, default=5.0)
    parser.add_argument('--purge-lk-cache', action='store_true')
    parser.add_argument('--flatten-days', type=float, default=3.0)
    parser.add_argument('--max-signals', type=int, default=4)
    parser.add_argument('--inject', action='store_true')
    parser.add_argument('--injection-stars', type=int, default=100)
    parser.add_argument('--injections-per-star', type=int, default=12)
    parser.add_argument('--injection-output', default='outputs/injection_results.csv')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--inverted-control', action='store_true', help='After the main search, run the same search on 2 - flux of the processed light curve (no second download) and write the signals to <output>_inverted.csv with match_status INVERTED.')
    parser.add_argument('--allow-legacy', action='store_true', help='Resume into a features file whose pipeline_version differs or is missing, with a warning instead of stopping.')
    parser.add_argument('--star-timeout', type=float, default=1800.0)
    parser.add_argument('--cache-dir', default=tempfile.gettempdir())
    parser.add_argument('--max-sectors', type=int, default=0, help='[DEBUG ONLY] Limit the number of sectors/quarters downloaded. Warning: alters baseline, features, and detection results; not for production training.')
    parser.add_argument('--smoke-test', action='store_true', help='[TEST ONLY] Run extractor in isolated smoke test mode, writing outputs to outputs/_smoke_test/')
    parser.add_argument('--clip-upward-only', action='store_true', help='[EXPERIMENTAL] Clip only upward outliers (5 sigma) instead of symmetric 5-sigma clipping. Can remove known planets in multi-planet systems.')
    parser.add_argument('--clip-isolated', action='store_true', help='[EXPERIMENTAL] Robust clipping (median and MAD) that removes upward outliers and isolated downward outliers but keeps dips of two or more consecutive points. Default is symmetric 5-sigma clipping. Can produce false periods from multi-point downward artifacts.')
    parser.add_argument('--no-restore-transit-points', action='store_true', help='Do not return downward points removed by clipping into the transit windows of each found signal and do not re-estimate duration, epoch and depth on the restored curve. Without restoration the transit count, depth and signal features are measured on the clipped light curve.')
    parser.add_argument('--no-resolve-aliases', action='store_true')
    parser.add_argument('--checkpoint-every', type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument('--verbose', action='store_true', help='Print detailed per-star output to the console instead of the progress bar.')
    args = parser.parse_args()
    utc_started_at = utc_now_iso()
    cli_args = list(sys.argv[1:])
    if args.clip_upward_only and args.clip_isolated:
        parser.error('--clip-upward-only and --clip-isolated cannot be used together')
    onyx_console.set_verbose_env(args.verbose)
    verbose = onyx_console.is_verbose(args.verbose)
    console = onyx_console.Console(total=0, workers=args.workers, verbose=verbose)
    global CLIP_UPWARD_ONLY, RESOLVE_ALIASES, CLIP_ISOLATED, RESTORE_TRANSIT_POINTS
    CLIP_UPWARD_ONLY = args.clip_upward_only
    CLIP_ISOLATED = args.clip_isolated
    RESTORE_TRANSIT_POINTS = not args.no_restore_transit_points
    RESOLVE_ALIASES = not args.no_resolve_aliases
    if args.smoke_test and args.min_free_gb == 5.0:
        args.min_free_gb = 1.0
    free_now_gb = shutil.disk_usage(os.path.abspath('.')).free / (1024**3)
    console.show(f"Свободное место на диске: {free_now_gb:.2f} ГБ (требуемый минимум: {args.min_free_gb:.2f} ГБ)")
    if free_now_gb < args.min_free_gb:
        console.show(f"Ошибка: Недостаточно свободного места на диске ({free_now_gb:.2f} ГБ < {args.min_free_gb:.2f} ГБ). Освободите место или используйте параметр --min-free-gb.")
        sys.exit(1)
    logger = setup_logger(verbose)
    console.logger = logger
    flags_msg = f"Search flags: CLIP_UPWARD_ONLY={CLIP_UPWARD_ONLY}, CLIP_ISOLATED={CLIP_ISOLATED}, RESTORE_TRANSIT_POINTS={RESTORE_TRANSIT_POINTS}, RESOLVE_ALIASES={RESOLVE_ALIASES}"
    if verbose:
        print(flags_msg, flush=True)
    logger.info(flags_msg)

    logical_cores = os.cpu_count() or 1
    cpu_msg = f"Detected CPU cores: {logical_cores} logical. Default workers: {args.workers}. Note: on systems with Hyper-Threading (SMT), the optimal number of worker processes for CPU-bound BLS computation is typically equal to the number of physical cores."
    if verbose:
        print(cpu_msg, flush=True)
    logger.info(cpu_msg)

    base_outputs = os.path.join('outputs', '_smoke_test') if args.smoke_test else 'outputs'
    if args.smoke_test:
        if args.output == 'extracted_features.csv':
            args.output = os.path.join(base_outputs, 'extracted_features.csv')
        elif not '_smoke_test' in args.output:
            args.output = os.path.join(base_outputs, os.path.basename(args.output))
        if args.injection_output == 'outputs/injection_results.csv':
            args.injection_output = os.path.join(base_outputs, 'injection_results.csv')
        elif not '_smoke_test' in args.injection_output:
            args.injection_output = os.path.join(base_outputs, os.path.basename(args.injection_output))

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    os.makedirs(base_outputs, exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'models'), exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'explanations'), exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    if args.quick:
        console.say('WARNING: Quick mode enabled. Using coarse BLS grid (frequency_factor=5000, 4 duration steps). Outputs will have _quick suffix.', 'warning')
        if not '_quick' in args.output:
            b_o, e_o = os.path.splitext(args.output)
            args.output = f"{b_o}_quick{e_o if e_o else '.csv'}"

    if args.max_sectors > 0:
        sec_warn = f"WARNING: [DEBUG MODE] --max-sectors={args.max_sectors} is active. This alters the observation baseline, features, and detection results. Output files MUST NOT be used for primary model training!"
        console.say(sec_warn, 'warning')
        if not f'_sec{args.max_sectors}' in args.output and not '_sec' in args.output:
            b_o, e_o = os.path.splitext(args.output)
            args.output = f"{b_o}_sec{args.max_sectors}{e_o if e_o else '.csv'}"

    base_out, ext_out = os.path.splitext(args.output)
    failed_csv = f"{base_out}_failed{ext_out if ext_out else '.csv'}"
    diag_csv = f"{base_out}_diagnostics{ext_out if ext_out else '.csv'}"
    inverted_csv = inverted_output_path(args.output)
    resume = not args.no_resume

    if resume and os.path.exists(args.output) and os.path.getsize(args.output) > 0:
        try:
            with open(args.output, 'r', encoding='utf-8') as f_chk:
                hdr_line = f_chk.readline().strip()
            exist_cols = [c.strip() for c in hdr_line.split(',') if c.strip()]
            required_cols = ['centroid_shift_col_sigma', 'centroid_shift_row_sigma', 'centroid_shift_total_sigma', 'centroid_shift_total_arcsec']
            missing_in_hdr = [c for c in required_cols if c not in exist_cols]
            if missing_in_hdr:
                err_msg = f"Schema mismatch in existing {args.output}! Existing file is missing current schema columns: {', '.join(missing_in_hdr)}. Use --no-resume to recompute with the new schema, or specify a different --output file."
                logger.error(err_msg)
                console.show(f"ERROR: {err_msg}")
                sys.exit(1)
        except SystemExit:
            raise
        except Exception:
            pass

    pipeline_ver = build_pipeline_version(args.quick, args.flatten_days, args.max_signals)
    if resume and os.path.exists(args.output) and os.path.getsize(args.output) > 0 and not args.inject:
        try:
            ver_warn = check_pipeline_version(args.output, pipeline_ver, allow_legacy=args.allow_legacy)
        except PipelineVersionError as ver_err:
            logger.error(str(ver_err))
            console.show(f"ERROR: {ver_err}")
            sys.exit(1)
        if ver_warn:
            logger.warning(ver_warn)
            console.show(f"WARNING: {ver_warn}")

    if not resume:
        if os.path.exists(args.output):
            os.remove(args.output)
        if os.path.exists(failed_csv):
            os.remove(failed_csv)
        if os.path.exists(diag_csv):
            os.remove(diag_csv)
        if os.path.exists(inverted_csv):
            os.remove(inverted_csv)
        npz_del = os.path.join(os.path.dirname(args.output) or base_outputs, 'folded_curves.npz')
        if os.path.exists(npz_del):
            os.remove(npz_del)
        ckpt_del = os.path.join(os.path.dirname(args.output) or '.', 'checkpoints', 'checkpoint_progress.json')
        if os.path.exists(ckpt_del):
            os.remove(ckpt_del)

    def purge_cache():
        cache_dir = os.path.expanduser('~/.lightkurve/cache')
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
    if args.purge_lk_cache:
        purge_cache()

    free_start = shutil.disk_usage(os.path.abspath('.')).free
    with open(os.path.join('logs', 'disk_usage.log'), 'a', encoding='utf-8') as f:
        f.write(f'Start: {free_start / 1024**3:.2f} GB free\n')

    labels_df_raw = fetch_labels(args.mission)
    labels_df = labels_df_raw

    if args.inject:
        all_tids = labels_df['target_id'].unique().tolist()
        unmarked_stars = []
        if args.targets_file and os.path.exists(args.targets_file):
            tids_from_file = read_targets_file(args.targets_file)
            unmarked_stars = [tid for tid in tids_from_file if tid not in all_tids]
        else:
            logger.error("Please provide --targets-file with a list of target IDs for injection (which will be filtered to exclude KOIs).")
            return
        np.random.shuffle(unmarked_stars)
        unmarked_stars = unmarked_stars[:args.injection_stars]

        inj_out = args.injection_output
        if args.quick and not '_quick' in inj_out:
            b_i, e_i = os.path.splitext(inj_out)
            inj_out = f"{b_i}_quick{e_i if e_i else '.csv'}"

        if args.max_sectors > 0:
            sec_warn = f"WARNING: [DEBUG MODE] --max-sectors={args.max_sectors} is active in injection mode. This alters observation baselines. Outputs are for testing only!"
            console.say(sec_warn, 'warning')
            if not f'_sec{args.max_sectors}' in inj_out and not '_sec' in inj_out:
                b_i, e_i = os.path.splitext(inj_out)
                inj_out = f"{b_i}_sec{args.max_sectors}{e_i if e_i else '.csv'}"

        os.makedirs(os.path.dirname(inj_out) or '.', exist_ok=True)
        inj_feat_name = 'injection_features_quick.csv' if args.quick else 'injection_features.csv'
        inj_feat_out = os.path.join(base_outputs, inj_feat_name)

        if not resume:
            if os.path.exists(inj_out):
                os.remove(inj_out)
            if os.path.exists(inj_feat_out):
                os.remove(inj_feat_out)

        completed_inj_stars = set()
        if resume and os.path.exists(inj_out) and os.path.getsize(inj_out) > 0:
            try:
                df_prev_inj = pd.read_csv(inj_out, usecols=['target_id'], dtype=str)
                counts = df_prev_inj['target_id'].value_counts()
                for c_tid, count_val in counts.items():
                    if count_val >= args.injections_per_star:
                        completed_inj_stars.add(str(c_tid))
            except Exception:
                pass

        tasks = []
        for tid in unmarked_stars:
            tid_str = str(tid)
            if tid_str in completed_inj_stars:
                continue
            tasks.append((tid_str, args.mission, args.injections_per_star, args.min_free_gb, args.flatten_days, args.quick, args.cache_dir, args.star_timeout, args.max_sectors, CLIP_UPWARD_ONLY, RESOLVE_ALIASES, CLIP_ISOLATED, RESTORE_TRANSIT_POINTS))

        total_inj = len(tasks)
        done_inj = 0
        durations_inj = []
        logger.info(f"Injection tasks: {total_inj} stars to process (already completed: {len(completed_inj_stars)})")
        if verbose:
            print(f"Injection tasks: {total_inj} stars to process (already completed: {len(completed_inj_stars)})", flush=True)
        console.reset(total_inj)
        for hdr_line in header_lines(args, 'injection', total_inj + len(completed_inj_stars), len(completed_inj_stars), total_inj, 0):
            console.show(hdr_line)
        console.set_status('injecting')
        if total_inj > 0:
            console.start()

        import multiprocessing
        mgr_inj = multiprocessing.Manager()
        dl_sem_inj = mgr_inj.Semaphore(args.max_download_workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(dl_sem_inj, CLIP_UPWARD_ONLY, RESOLVE_ALIASES, CLIP_ISOLATED, RESTORE_TRANSIT_POINTS)) as executor:
            task_iter = iter(tasks)
            active_futures = {}
            for _ in range(min(args.workers * 2, total_inj)):
                try:
                    t = next(task_iter)
                    f = executor.submit(run_injection, *t)
                    active_futures[f] = (t[0], time.time())
                except StopIteration:
                    break

            while active_futures:
                done, _ = concurrent.futures.wait(active_futures.keys(), timeout=0.5, return_when=concurrent.futures.FIRST_COMPLETED)
                now = time.time()
                for f in done:
                    tid_str, start_t = active_futures.pop(f)
                    elapsed = now - start_t
                    durations_inj.append(elapsed)
                    done_inj += 1
                    try:
                        res, feat, r_tid, err = f.result()
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {str(exc)}"
                        res, feat = None, None

                    if err:
                        logger.error(f"Injection error on {tid_str}: {err}")
                        console.show(f"  failed {tid_str}: {onyx_console.short_error(err)}")
                    else:
                        if res:
                            append_to_csv_flush(inj_out, pd.DataFrame(res))
                        if feat:
                            append_to_csv_flush(inj_feat_out, pd.DataFrame(feat))

                    avg_t = sum(durations_inj) / len(durations_inj)
                    rem_stars = total_inj - done_inj
                    eta_sec = int((rem_stars * avg_t) / max(1, args.workers))
                    eta_str = str(datetime.timedelta(seconds=eta_sec))
                    p_msg = f"[{done_inj}/{total_inj}] Injection on {tid_str} ({elapsed:.1f}s) | Avg: {avg_t:.1f}s/star | ETA: {eta_str}"
                    if verbose:
                        print(p_msg, flush=True)
                    logger.info(p_msg)
                    console.advance(ok=not err, duration=elapsed)

                    try:
                        next_t = next(task_iter)
                        next_f = executor.submit(run_injection, *next_t)
                        active_futures[next_f] = (next_t[0], time.time())
                    except StopIteration:
                        pass

                for f, (tid_str, start_t) in list(active_futures.items()):
                    if now - start_t > args.star_timeout:
                        active_futures.pop(f)
                        f.cancel()
                        done_inj += 1
                        durations_inj.append(args.star_timeout)
                        logger.error(f"Injection TIMEOUT on {tid_str}")
                        console.show(f"  failed {tid_str}: TIMEOUT")
                        console.advance(ok=False, duration=args.star_timeout)
                        try:
                            next_t = next(task_iter)
                            next_f = executor.submit(run_injection, *next_t)
                            active_futures[next_f] = (next_t[0], time.time())
                        except StopIteration:
                            pass

        console.finish([f"Injection finished: ok {console.ok}, failed {console.failed}, elapsed {onyx_console.fmt_time(console.elapsed())}", f"Log: {EXTRACTOR_LOG_PATH}"])

        if os.path.exists(inj_out) and os.path.getsize(inj_out) > 0:
            df_res = pd.read_csv(inj_out)
            import matplotlib.pyplot as plt
            import seaborn as sns
            plt.figure(figsize=(10, 8))
            df_res['log_p'] = np.log10(df_res['period_d'])
            df_res['log_r'] = np.log10(df_res['radius_earth'])
            p_bins = np.linspace(np.log10(0.8), np.log10(100), 10)
            r_bins = np.linspace(np.log10(0.5), np.log10(15), 10)
            rec_grid = np.zeros((9, 9))
            tot_grid = np.zeros((9, 9))
            for i in range(9):
                for j in range(9):
                    mask = (df_res['log_p'] >= p_bins[i]) & (df_res['log_p'] < p_bins[i+1]) & (df_res['log_r'] >= r_bins[j]) & (df_res['log_r'] < r_bins[j+1])
                    tot = np.sum(mask)
                    rec = np.sum(df_res[mask]['recovered'])
                    tot_grid[j, i] = tot
                    rec_grid[j, i] = rec / tot if tot >= 5 else np.nan
            sns.heatmap(rec_grid, cmap='viridis', xticklabels=np.round(10**p_bins[:-1], 1), yticklabels=np.round(10**r_bins[:-1], 1))
            plt.xlabel('Period (days)')
            plt.ylabel('Radius (Earth)')
            title_str = 'Completeness Heatmap (Quick Mode)' if args.quick else 'Completeness Heatmap'
            plt.title(title_str)
            heatmap_name = 'injection_heatmap_quick.png' if args.quick else 'injection_heatmap.png'
            heatmap_out = os.path.join(base_outputs, 'figures', heatmap_name)
            plt.savefig(heatmap_out)
            plt.close()
        return

    target_ids = []
    if args.targets_file and os.path.exists(args.targets_file):
        target_ids = read_targets_file(args.targets_file)
        if any(arg.startswith('--limit') for arg in sys.argv):
            target_ids = target_ids[:args.limit]
    else:
        labels_df = labels_df.dropna(subset=['label'])
        target_ids = sorted(labels_df['target_id'].dropna().astype(str).unique().tolist())
        np.random.seed(42)
        np.random.shuffle(target_ids)
        target_ids = target_ids[:args.limit]

    run_out_dir = os.path.dirname(args.output) or '.'
    koi_snapshot_csv = os.path.join(run_out_dir, 'koi_catalog_snapshot.csv')
    targets_manifest_csv = os.path.join(run_out_dir, 'targets_manifest.csv')
    if not resume or not os.path.exists(koi_snapshot_csv) or os.path.getsize(koi_snapshot_csv) == 0:
        save_koi_catalog_snapshot(labels_df_raw, run_out_dir)
    known_koi_ids = set(labels_df['target_id'].dropna().astype(str).unique())
    if not os.path.exists(targets_manifest_csv) or os.path.getsize(targets_manifest_csv) == 0 or not resume:
        manifest_rows = [
            {
                'target_id': str(tid),
                'star_type': 'MARKED' if str(tid) in known_koi_ids else 'UNMARKED',
                'split': '',
            }
            for tid in target_ids
        ]
        save_targets_manifest(manifest_rows, run_out_dir)
        n_planned_manifest = len(target_ids)
    else:
        try:
            df_tm = pd.read_csv(targets_manifest_csv, usecols=['target_id'], dtype=str)
            n_planned_manifest = max(len(df_tm), len(target_ids))
        except Exception:
            n_planned_manifest = len(target_ids)

    processed_ids = set()
    if resume:
        if os.path.exists(diag_csv) and os.path.getsize(diag_csv) > 0:
            try:
                df_diag = pd.read_csv(diag_csv, usecols=['target_id', 'status'], dtype=str)
                processed_ids.update(df_diag[df_diag['status'] == 'OK']['target_id'].dropna().astype(str))
            except Exception:
                pass
        elif os.path.exists(args.output) and os.path.getsize(args.output) > 0:
            try:
                df_exist = pd.read_csv(args.output, usecols=['target_id'], dtype=str)
                processed_ids.update(df_exist['target_id'].dropna().astype(str))
            except Exception:
                pass

    failed_attempts = {}
    if resume and os.path.exists(failed_csv) and os.path.getsize(failed_csv) > 0:
        try:
            df_failed = pd.read_csv(failed_csv, dtype={'target_id': str, 'attempts': int})
            for _, r in df_failed.iterrows():
                tid_str = str(r['target_id'])
                failed_attempts[tid_str] = max(failed_attempts.get(tid_str, 0), int(r.get('attempts', 1)))
        except Exception:
            pass

    eb_catalog = load_eb_periods()
    if eb_catalog is None:
        logger.warning(f"EB catalog with periods not found at {EB_CATALOG_PATH}; eb_period_match will be NaN")
    tasks = []
    for tid in target_ids:
        tid_str = str(tid)
        if tid_str in processed_ids:
            continue
        if tid_str in failed_attempts and failed_attempts[tid_str] >= MAX_FAILED_ATTEMPTS:
            continue
        rows = labels_df[labels_df['target_id'] == tid_str].to_dict('records')
        tasks.append((tid_str, args.mission, rows, args.keep_raw, args.min_free_gb, args.flatten_days, args.max_signals, args.quick, args.cache_dir, args.star_timeout, args.max_sectors, CLIP_UPWARD_ONLY, RESOLVE_ALIASES, args.inverted_control, eb_periods_for(tid_str, eb_catalog), CLIP_ISOLATED, RESTORE_TRANSIT_POINTS))

    total_tasks = len(tasks)
    completed_stars = 0
    success_count = 0
    skip_count = 0
    durations = []
    stage_timings = []
    match_stats = {'MATCHED': 0, 'HARMONIC': 0, 'UNMATCHED': 0}
    npz_path = os.path.join(os.path.dirname(args.output) or base_outputs, 'folded_curves.npz')

    logger.info(f"Targets: {len(target_ids)} total | Already processed: {len(processed_ids)} | Failed (permanent): {sum(1 for v in failed_attempts.values() if v >= MAX_FAILED_ATTEMPTS)} | To process: {total_tasks}")
    if verbose:
        print(f"Targets: {len(target_ids)} total | Already processed: {len(processed_ids)} | Failed (permanent): {sum(1 for v in failed_attempts.values() if v >= MAX_FAILED_ATTEMPTS)} | To process: {total_tasks}", flush=True)
    console.reset(total_tasks)
    for hdr_line in header_lines(args, 'extract', len(target_ids), len(processed_ids), total_tasks, sum(1 for v in failed_attempts.values() if v >= MAX_FAILED_ATTEMPTS)):
        console.show(hdr_line)
    console.set_status('extracting')
    if total_tasks > 0:
        console.start()

    import multiprocessing
    mgr = multiprocessing.Manager()
    dl_sem = mgr.Semaphore(args.max_download_workers)
    star_starts = mgr.dict()
    failure_info = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(dl_sem, CLIP_UPWARD_ONLY, RESOLVE_ALIASES, CLIP_ISOLATED, RESTORE_TRANSIT_POINTS)) as executor:
        task_iter = iter(tasks)
        active_futures = {}
        for _ in range(min(args.workers * 2, total_tasks)):
            try:
                t = next(task_iter)
                f = executor.submit(process_star_task, star_starts, *t)
                active_futures[f] = (t[0], time.time())
            except StopIteration:
                break

        while active_futures:
            done, _ = concurrent.futures.wait(active_futures.keys(), timeout=0.5, return_when=concurrent.futures.FIRST_COMPLETED)
            now = time.time()
            for f in done:
                tid_str, submit_t = active_futures.pop(f)
                worker_start = star_starts.pop(str(tid_str), None)
                try:
                    worker_start, star_res = f.result()
                    feats, curves, r_tid, err, dl_size, timings = star_res
                except Exception as exc:
                    err = f"{type(exc).__name__}: {str(exc)}"
                    feats, curves, dl_size, timings = None, None, 0, None
                elapsed = now - (worker_start if worker_start is not None else submit_t)
                durations.append(elapsed)
                completed_stars += 1

                if err:
                    logger.error(f"Error on {tid_str}: {err}")
                    console.show(f"  failed {tid_str}: {onyx_console.short_error(err)}")
                    stage = classify_failure_stage(err)
                    log_failure(failed_csv, tid_str, err, failed_attempts, stage=stage)
                    failure_info[tid_str] = (err, stage)
                    skip_count += 1
                    append_to_csv_flush(diag_csv, pd.DataFrame([failed_diag_row(tid_str, err, elapsed, pipeline_ver, args.inverted_control)]))
                else:
                    success_count += 1
                    n_f = timings.get('n_files', 0) if timings else 0
                    n_q = timings.get('n_quarters', 0) if timings else 0
                    b_d = timings.get('baseline_d', 0.0) if timings else 0.0
                    n_sig = len(feats) if feats else 0
                    m_cnt = sum(1 for item in feats if item.get('match_status') == 'MATCHED') if feats else 0
                    h_cnt = sum(1 for item in feats if item.get('match_status') == 'HARMONIC') if feats else 0
                    u_cnt = sum(1 for item in feats if item.get('match_status') == 'UNMATCHED') if feats else 0
                    b_details = timings.get('bls_details', []) if timings else []
                    m_sde = max([d.get('sde', 0.0) for d in b_details]) if b_details else 0.0
                    m_snr = max([d.get('snr', 0.0) for d in b_details]) if b_details else 0.0
                    diag_row = {
                        'target_id': tid_str,
                        'pipeline_version': pipeline_ver,
                        'n_files': n_f,
                        'n_quarters': n_q,
                        'baseline_d': round(b_d, 2),
                        'signals_found': n_sig,
                        'matched_count': m_cnt,
                        'harmonic_count': h_cnt,
                        'unmatched_count': u_cnt,
                        'status': 'OK',
                        'max_sde': round(m_sde, 2),
                        'max_snr': round(m_snr, 2),
                        'time_dl_s': round(timings['dl'], 2) if timings else 0.0,
                        'time_stitch_s': round(timings['stitch'], 2) if timings else 0.0,
                        'time_bls_s': round(timings['bls'], 2) if timings else 0.0,
                        'time_feats_s': round(timings['feats'], 2) if timings else 0.0,
                        'time_total_s': round(timings['total'], 2) if timings else round(elapsed, 2),
                        'alias_corrections': int(timings.get('alias_corrections', 0)) if timings else 0,
                        'alias_factors': str(timings.get('alias_factors', '')) if timings else ''
                    }
                    diag_row.update(diag_restore_fields(timings))
                    diag_row.update(diag_inverted_fields(args.inverted_control, len(timings.get('inverted_features', [])) if timings else 0))
                    append_to_csv_flush(diag_csv, pd.DataFrame([diag_row]))
                    if timings:
                        stage_timings.append(timings)
                        logger.info(f"Star {tid_str} breakdown: total={timings['total']:.1f}s | dl={timings['dl']:.1f}s | stitch={timings['stitch']:.1f}s | bls={timings['bls']:.1f}s | feats={timings['feats']:.1f}s")
                        if verbose:
                            print(f"Star {tid_str} breakdown: total={timings['total']:.1f}s | dl={timings['dl']:.1f}s | stitch={timings['stitch']:.1f}s | bls={timings['bls']:.1f}s | feats={timings['feats']:.1f}s", flush=True)
                        if 'bls_details' in timings and timings['bls_details']:
                            for b_d in timings['bls_details']:
                                detail_msg = f"  BLS iter {b_d['iter']}: {b_d['time']:.2f}s (grid: {b_d['n_freqs']} freqs) -> P={b_d.get('period', 0):.4f}d, SDE={b_d.get('sde', 0):.1f}, SNR={b_d.get('snr', 0):.1f}"
                                logger.info(detail_msg)
                                if verbose:
                                    print(detail_msg, flush=True)
                    if feats:
                        append_to_csv_flush(args.output, pd.DataFrame(feats))
                        for item in feats:
                            m_st = item.get('match_status', 'UNMATCHED')
                            match_stats[m_st] = match_stats.get(m_st, 0) + 1
                    if timings and timings.get('inverted_features'):
                        append_to_csv_flush(inverted_csv, pd.DataFrame(timings['inverted_features']))
                    if curves:
                        if os.path.exists(npz_path):
                            with np.load(npz_path) as data:
                                existing = dict(data)
                            existing.update(curves)
                            np.savez_compressed(npz_path, **existing)
                        else:
                            np.savez_compressed(npz_path, **curves)

                avg_time = sum(durations) / len(durations)
                remaining_stars = total_tasks - completed_stars
                est_rem_sec = int((remaining_stars * avg_time) / max(1, args.workers))
                eta_str = str(datetime.timedelta(seconds=est_rem_sec))
                progress_msg = f"[{completed_stars}/{total_tasks}] Star {tid_str} ({elapsed:.1f}s) | Avg: {avg_time:.1f}s/star | ETA: {eta_str}"
                if verbose:
                    print(progress_msg, flush=True)
                logger.info(progress_msg)
                console.advance(ok=not err, duration=elapsed)
                if args.checkpoint_every > 0 and completed_stars % args.checkpoint_every == 0:
                    write_checkpoint_progress(
                        run_out_dir,
                        completed_stars,
                        len(processed_ids) + success_count,
                        skip_count,
                        args.output,
                        diag_csv=diag_csv,
                        failed_csv=failed_csv,
                    )

                try:
                    next_t = next(task_iter)
                    next_f = executor.submit(process_star_task, star_starts, *next_t)
                    active_futures[next_f] = (next_t[0], time.time())
                except StopIteration:
                    pass

            for f, tid_str, worker_start in find_emergency_expired(active_futures, star_starts, now, args.star_timeout):
                active_futures.pop(f, None)
                star_starts.pop(str(tid_str), None)
                err = f"TimeoutError: Emergency limit of {EMERGENCY_TIMEOUT_FACTOR * args.star_timeout:.0f}s exceeded since worker start; worker did not stop at its own {args.star_timeout:.0f}s deadline, task abandoned"
                logger.error(f"Error on {tid_str}: {err}")
                console.show(f"  failed {tid_str}: {onyx_console.short_error(err)}")
                log_failure(failed_csv, tid_str, err, failed_attempts, stage='timeout')
                failure_info[tid_str] = (err, 'timeout')
                skip_count += 1
                emerg_elapsed = now - worker_start
                append_to_csv_flush(diag_csv, pd.DataFrame([failed_diag_row(tid_str, err, emerg_elapsed, pipeline_ver, args.inverted_control)]))
                completed_stars += 1
                durations.append(emerg_elapsed)
                avg_time = sum(durations) / len(durations)
                remaining_stars = total_tasks - completed_stars
                est_rem_sec = int((remaining_stars * avg_time) / max(1, args.workers))
                eta_str = str(datetime.timedelta(seconds=est_rem_sec))
                progress_msg = f"[{completed_stars}/{total_tasks}] Star {tid_str} TIMEOUT-EMERGENCY ({emerg_elapsed:.1f}s) | Avg: {avg_time:.1f}s/star | ETA: {eta_str}"
                if verbose:
                    print(progress_msg, flush=True)
                logger.info(progress_msg)
                console.advance(ok=False, duration=emerg_elapsed)
                if args.checkpoint_every > 0 and completed_stars % args.checkpoint_every == 0:
                    write_checkpoint_progress(
                        run_out_dir,
                        completed_stars,
                        len(processed_ids) + success_count,
                        skip_count,
                        args.output,
                        diag_csv=diag_csv,
                        failed_csv=failed_csv,
                    )
                try:
                    next_t = next(task_iter)
                    next_f = executor.submit(process_star_task, star_starts, *next_t)
                    active_futures[next_f] = (next_t[0], time.time())
                except StopIteration:
                    pass

        if failed_attempts:
            retry_targets = [t for t in tasks if t[0] in failure_info]
            if retry_targets:
                logger.info(f"Повторный проход (retry pass) по {len(retry_targets)} упавшим звёздам...")
                console.show(f"Повторный проход по {len(retry_targets)} упавшим звёздам...")
                console.set_status('retrying failed stars')
                recovered_stars = set()
                for rt in retry_targets:
                    r_tid_str = rt[0]
                    feats, curves, tid, err, dl_size, timings = process_single_star(*rt)
                    if not err:
                        console.say(f"Звезда {r_tid_str} успешно обработана при повторном проходе!")
                        console.reclassify()
                        success_count += 1
                        skip_count = max(0, skip_count - 1)
                        recovered_stars.add(r_tid_str)
                        if feats:
                            append_to_csv_flush(args.output, pd.DataFrame(feats))
                            for item in feats:
                                m_st = item.get('match_status', 'UNMATCHED')
                                match_stats[m_st] = match_stats.get(m_st, 0) + 1
                        if timings and timings.get('inverted_features'):
                            append_to_csv_flush(inverted_csv, pd.DataFrame(timings['inverted_features']))
                        if curves:
                            if os.path.exists(npz_path):
                                with np.load(npz_path) as data:
                                    existing = dict(data)
                                existing.update(curves)
                                np.savez_compressed(npz_path, **existing)
                            else:
                                np.savez_compressed(npz_path, **curves)
                        if diag_csv:
                            n_f = timings.get('n_files', 0) if timings else 0
                            n_q = timings.get('n_quarters', 0) if timings else 0
                            b_d = timings.get('baseline_d', 0.0) if timings else 0.0
                            n_sig = len(feats) if feats else 0
                            m_cnt = sum(1 for item in feats if item.get('match_status') == 'MATCHED') if feats else 0
                            h_cnt = sum(1 for item in feats if item.get('match_status') == 'HARMONIC') if feats else 0
                            u_cnt = sum(1 for item in feats if item.get('match_status') == 'UNMATCHED') if feats else 0
                            b_details = timings.get('bls_details', []) if timings else []
                            m_sde = max([d.get('sde', 0.0) for d in b_details]) if b_details else 0.0
                            m_snr = max([d.get('snr', 0.0) for d in b_details]) if b_details else 0.0
                            diag_row = {
                                'target_id': r_tid_str,
                                'pipeline_version': pipeline_ver,
                                'n_files': n_f,
                                'n_quarters': n_q,
                                'baseline_d': round(b_d, 2),
                                'signals_found': n_sig,
                                'matched_count': m_cnt,
                                'harmonic_count': h_cnt,
                                'unmatched_count': u_cnt,
                                'status': 'OK',
                                'max_sde': round(m_sde, 2),
                                'max_snr': round(m_snr, 2),
                                'time_dl_s': round(timings['dl'], 2) if timings else 0.0,
                                'time_stitch_s': round(timings['stitch'], 2) if timings else 0.0,
                                'time_bls_s': round(timings['bls'], 2) if timings else 0.0,
                                'time_feats_s': round(timings['feats'], 2) if timings else 0.0,
                                'time_total_s': round(timings['total'], 2) if timings else 0.0,
                                'alias_corrections': int(timings.get('alias_corrections', 0)) if timings else 0,
                                'alias_factors': str(timings.get('alias_factors', '')) if timings else ''
                            }
                            diag_row.update(diag_restore_fields(timings))
                            diag_row.update(diag_inverted_fields(args.inverted_control, len(timings.get('inverted_features', [])) if timings else 0))
                            append_to_csv_flush(diag_csv, pd.DataFrame([diag_row]))
                    else:
                        failure_info[r_tid_str] = (err, classify_failure_stage(err))
                        logger.error(f"Звезда {r_tid_str} окончательно завершилась ошибкой: {err}")
                        console.show(f"Звезда {r_tid_str} окончательно завершилась ошибкой: {onyx_console.short_error(err)}")
                retry_updates = {}
                for rec_s in recovered_stars:
                    failed_attempts.pop(rec_s, None)
                    failure_info.pop(rec_s, None)
                retried_ids = {rt[0] for rt in retry_targets}
                for r_tid_str, (r_err, r_stage) in failure_info.items():
                    if r_tid_str in retried_ids:
                        failed_attempts[r_tid_str] = failed_attempts.get(r_tid_str, 0) + 1
                        retry_updates[r_tid_str] = (r_err, r_stage, failed_attempts[r_tid_str])
                update_failed_table(failed_csv, recovered_stars, retry_updates)

    logger.info(f'Total processed: {success_count}')
    logger.info(f'Total skipped: {skip_count}')
    logger.info(f'Match stats: {match_stats}')
    if stage_timings:
        avg_dl = float(np.mean([t['dl'] for t in stage_timings]))
        avg_stitch = float(np.mean([t['stitch'] for t in stage_timings]))
        avg_bls = float(np.mean([t['bls'] for t in stage_timings]))
        avg_feats = float(np.mean([t['feats'] for t in stage_timings]))
        avg_tot = float(np.mean([t['total'] for t in stage_timings]))
        avg_report = f"Stage averages per star:\n  Download: {avg_dl:.1f}s\n  Stitch & detrend: {avg_stitch:.1f}s\n  BLS periodogram: {avg_bls:.1f}s\n  Feature computation: {avg_feats:.1f}s\n  Total per star: {avg_tot:.1f}s"
        if verbose:
            print(avg_report, flush=True)
        logger.info(avg_report)
        summary_avg = f"Stage averages per star: download {avg_dl:.1f}s | stitch & detrend {avg_stitch:.1f}s | BLS {avg_bls:.1f}s | features {avg_feats:.1f}s | total {avg_tot:.1f}s"
    else:
        summary_avg = ''

    utc_finished_at = utc_now_iso()
    candidate_artifacts = [
        koi_snapshot_csv,
        targets_manifest_csv,
        args.output,
        diag_csv,
        os.path.join(run_out_dir, 'diagnostics_stars.csv'),
        failed_csv,
        inverted_csv,
    ]
    manifest_counts = compute_extraction_counts(n_planned_manifest, args.output, diag_csv, failed_csv)
    write_extraction_manifest(
        run_out_dir,
        pipeline_ver,
        utc_started_at,
        utc_finished_at,
        cli_args,
        manifest_counts,
        candidate_artifacts,
    )

    summary = ['', '=' * 40, f"Done in {onyx_console.fmt_time(console.elapsed())}", f"Processed: {success_count} | Already done (skipped): {len(processed_ids)} | Failed: {skip_count}"]
    if skip_count > 0:
        summary.append(f"Failed list: {failed_csv}")
    summary.append(f"Signals: MATCHED {match_stats.get('MATCHED', 0)} | HARMONIC {match_stats.get('HARMONIC', 0)} | UNMATCHED {match_stats.get('UNMATCHED', 0)}")
    if summary_avg and not verbose:
        summary.append(summary_avg)
    summary.append(f"Log: {EXTRACTOR_LOG_PATH}")
    console.set_status('done')
    console.finish(summary)

    if args.purge_lk_cache:
        purge_cache()

if __name__ == '__main__':
    main()
