import json
import sys
import time
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / 'experiments'
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import e1_split
import e34_common as cm
import exp_common as ec
import onyx_features
import verify_reproducibility as vr
from onyx_report import STAR_FEATURE_COLS

STUB_SNR = 55.5
STUB_SDE = 30.0
CAD = 0.01
FEATURES_38 = ['bls_period_d', 'bls_duration_d', 'bls_depth_ppm', 'bls_depth_snr', 'bls_power_peak', 'bls_sde', 'transit_count', 'n_transits_observed', 'single_event_fraction',
               'dur_at_grid_edge', 'duty_cycle', 'odd_even_depth_diff_ppm', 'odd_even_z', 'secondary_depth_ppm', 'secondary_z', 'secondary_phase', 'implied_radius_rjup',
               'duration_ratio', 'harmonic_power_ratio', 'shape_v_u_ratio', 'in_transit_scatter_ppm', 'depth_scatter_ppm', 'flux_std_ppm', 'flux_mad_ppm', 'flux_skew',
               'flux_kurtosis', 'cdpp_ppm', 'pointwise_scatter_ppm', 'autocorr_max', 'ls_peak_power', 'gap_fraction', 'star_teff', 'star_radius', 'star_logg',
               'centroid_shift_col_sigma', 'centroid_shift_row_sigma', 'centroid_shift_total_sigma', 'centroid_shift_total_arcsec']


def stub_search(extractor, monkeypatch, period, epoch, duration):
    def fake_spectrum(t, f, dy, dur_grid, min_period, max_period, freq_factor, max_duty=0.3):
        periods = np.linspace(min_period, max_period, 2000)
        n = len(periods)
        power = 1.0 + 100.0 * np.exp(-0.5 * ((np.arange(n) - n // 2) / 20.0) ** 2)
        return {'bls': None, 'dur_grid': np.sort(np.asarray(dur_grid, dtype=float)), 'max_duty': float(max_duty), 'period': periods, 'power': power,
                'duration': np.full(n, duration), 'transit_time': np.full(n, epoch), 'depth': np.full(n, 1e-3), 'depth_snr': np.full(n, STUB_SNR)}

    def fake_refine(spec, idx, baseline_d):
        return {'period': float(period), 'epoch': float(epoch), 'duration': float(duration), 'depth': 1e-3, 'depth_snr': STUB_SNR, 'power': float(spec['power'][idx]), 'refined': True}

    monkeypatch.setattr(extractor, 'bls_spectrum', fake_spectrum)
    monkeypatch.setattr(extractor, 'refine_peak', fake_refine)
    monkeypatch.setattr(extractor, 'detrended_sde', lambda power, idx, window=501: STUB_SDE)


def make_lc(t, f, err=1e-4):
    return lk.LightCurve(time=np.asarray(t, dtype=float), flux=np.asarray(f, dtype=float), flux_err=np.full(len(t), err))


def run_search(extractor, lc, rows=(), lc_restore=None):
    t = np.asarray(lc.time.value, dtype=float)
    baseline = float(np.max(t) - np.min(t))
    return extractor.search_signals(lc, '13579', 'Kepler', list(rows), baseline, CAD, {'star_radius': 1.0, 'star_logg': 4.4}, False, 1, time.time() + 600.0, False, 'test', lc_restore=lc_restore)


def times_of(lc):
    return np.asarray(lc.time.value, dtype=float)


def asymmetric_eb(base=1.002, period=3.0, epoch=1.0, duration=0.2):
    t = np.arange(6000) * CAD + 0.5 * CAD
    f = np.full(len(t), base)
    rel = t - epoch
    dt = rel - np.round(rel / period) * period
    in_p = np.abs(dt) < duration / 2.0
    f[in_p & (dt < 0)] -= 2e-3
    f[in_p & (dt >= 0)] -= 1e-3
    rs = rel - 0.5 * period
    ds = rs - np.round(rs / period) * period
    in_s = np.abs(ds) < duration / 2.0
    f[in_s & (ds < 0)] -= 0.8e-3
    f[in_s & (ds >= 0)] -= 0.4e-3
    return t, f, in_p, in_s


def centroid_segments(shift_px, seed, rotate=True, period=3.0, epoch=0.5, duration=0.15, sigma=1e-3):
    rng = np.random.default_rng(seed)
    segs = []
    for q in range(4):
        t = q * 93.0 + np.arange(0.0, 90.0, 0.0204)
        ph = ((t - epoch + period / 2.0) % period) - period / 2.0
        in_tr = np.abs(ph) <= duration / 2.0
        a = np.deg2rad(90.0 * q) if rotate else 0.0
        col = rng.normal(0.0, sigma, len(t))
        row = rng.normal(0.0, sigma, len(t))
        col[in_tr] += shift_px * np.cos(a)
        row[in_tr] += shift_px * np.sin(a)
        segs.append((t, col, row, q + 1))
    return segs, period, epoch, duration


def test_crit01_rotated_quarters_keep_centroid_shift(extractor):
    shift = 0.01
    segs, p, e, d = centroid_segments(shift, seed=1)
    col_sig, row_sig, tot_sig, arcsec = extractor.compute_centroid_shift(segs, p, e, d, 'Kepler')
    assert tot_sig > 10.0
    assert col_sig > 5.0 and row_sig > 5.0
    assert arcsec == pytest.approx(shift * 3.98, rel=0.1)
    pooled = [(np.concatenate([s[0] for s in segs]), np.concatenate([s[1] for s in segs]), np.concatenate([s[2] for s in segs]), None)]
    pooled_arcsec = extractor.compute_centroid_shift(pooled, p, e, d, 'Kepler')[3]
    assert pooled_arcsec < 0.3 * shift * 3.98


def test_crit01_opposite_quarters_180_degrees(extractor):
    shift = 0.01
    segs, p, e, d = centroid_segments(shift, seed=2)
    pair = [segs[0], segs[2]]
    tot_sig, arcsec = extractor.compute_centroid_shift(pair, p, e, d, 'Kepler')[2:]
    assert tot_sig > 10.0
    assert arcsec == pytest.approx(shift * 3.98, rel=0.1)


def test_crit01_pure_noise_does_not_inflate_sigma(extractor):
    sigmas = []
    for seed in range(8):
        segs, p, e, d = centroid_segments(0.0, seed=100 + seed)
        sigmas.append(extractor.compute_centroid_shift(segs, p, e, d, 'Kepler')[2])
    assert max(sigmas) < 3.5
    assert float(np.median(sigmas)) < 2.0


def test_crit02_secondary_search_no_false_peak_at_duty_025(extractor):
    rng = np.random.default_rng(7)
    period, epoch, dur = 1.0, 0.3, 0.25
    t = np.arange(0.0, 60.0, 0.005)
    f = 1.0 + rng.normal(0.0, 1e-4, len(t))
    ph = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    f[np.abs(ph) < dur / 2.0] -= 5e-3
    sz, sph = extractor.secondary_search(t, f, period, epoch, dur)
    assert np.isnan(sph) or (0.375 - 1e-9 <= sph <= 0.625 + 1e-9)
    assert np.isnan(sph) or abs(sph - 0.20) > 0.1
    assert np.isnan(sz) or sz < 5.0


def test_crit03_even_and_secondary_masks_take_all_points(extractor, monkeypatch):
    t, f, in_p, in_s = asymmetric_eb()
    stub_search(extractor, monkeypatch, 3.0, 1.0, 0.2)
    res = run_search(extractor, make_lc(t, f))
    assert len(res['features']) == 1
    feat = res['features'][0]
    assert int(np.sum(in_p)) == 20 * 20
    assert feat['odd_even_depth_diff_ppm'] < 1.0
    assert feat['odd_even_sigma'] < 1e-3
    assert feat['secondary_depth_ppm'] == pytest.approx(600.0, abs=1.0)
    assert feat['secondary_snr'] > 0


def test_med04_harmonic_ratio_does_not_stick_to_grid_edges(extractor):
    periods = np.geomspace(0.5, 100.0, 40000)

    def spiky(spikes):
        pw = np.ones(len(periods))
        for p0, v in spikes:
            pw[np.abs(periods / p0 - 1.0) <= 0.002] = v
        return pw

    pw = spiky([(0.6, 10.0), (1.2, 5.0), (0.5, 1000.0)])
    assert extractor.compute_harmonic_power_ratio(periods, pw, 0.6) == pytest.approx(0.5)
    pw = spiky([(80.0, 8.0), (40.0, 4.0), (100.0, 1000.0)])
    assert extractor.compute_harmonic_power_ratio(periods, pw, 80.0) == pytest.approx(0.5)
    narrow = np.linspace(0.5, 1.0, 5000)
    assert np.isnan(extractor.compute_harmonic_power_ratio(narrow, np.ones(len(narrow)), 0.7))


def test_med05_wider_reestimate_masks_union_and_recomputes_snr(extractor, monkeypatch):
    rng = np.random.default_rng(11)
    period, t0, dur = 5.0, 2.0, 0.3
    t = np.arange(0.0, 100.0, 0.0204)
    f = 1.0 + rng.normal(0.0, 2e-4, len(t))
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    f[np.abs(ph) < dur / 2.0] -= 3e-3
    lc = make_lc(t, f, 2e-4)
    dur_s, new_dur, new_ep = 0.12, 0.3, t0 + 0.05
    stub_search(extractor, monkeypatch, period, t0, dur_s)
    monkeypatch.setattr(extractor, 'restored_fraction', lambda *a, **k: 1.0)
    monkeypatch.setattr(extractor, 'reestimate_transit', lambda lc_cand, p, dur_grid: {'duration': new_dur, 'epoch': new_ep, 'depth': 3e-3})
    res = run_search(extractor, lc)
    feat = res['features'][0]
    assert res['reestimated'] == [1]
    assert feat['bls_duration_d'] == new_dur > dur_s
    assert feat['bls_epoch'] == pytest.approx(new_ep)
    m_old = np.asarray(lc.create_transit_mask(period=period, transit_time=t0, duration=dur_s * 1.5), dtype=bool)
    m_new = np.asarray(lc.create_transit_mask(period=period, transit_time=feat['bls_epoch'], duration=new_dur * 1.5), dtype=bool)
    assert int(np.sum(m_new & ~m_old)) > 0
    assert np.array_equal(times_of(res['lc_residual']), t[~(m_old | m_new)])
    assert feat['bls_depth_snr'] != STUB_SNR
    assert feat['bls_depth_snr'] == pytest.approx(extractor.compute_depth_snr(lc, period, feat['bls_epoch'], new_dur))


def test_med02_koi_epoch_is_checked(extractor, monkeypatch):
    t, f, _, _ = asymmetric_eb()
    stub_search(extractor, monkeypatch, 3.0, 1.0, 0.2)
    lc = make_lc(t, f)
    shifted = [{'catalog_period': 3.0, 'koi_time0bk': 1.0 + 1.5, 'label': 'CONFIRMED', 'koi_fpflag_ec': 1}]
    feat = run_search(extractor, lc, shifted)['features'][0]
    assert feat['match_status'] != 'MATCHED'
    assert feat['label'] != 'CONFIRMED'
    same = [{'catalog_period': 3.0, 'koi_time0bk': 1.0 + 3.0 * 10 + 0.01, 'label': 'CONFIRMED', 'koi_fpflag_ec': 1}]
    feat = run_search(extractor, lc, same)['features'][0]
    assert feat['match_status'] == 'MATCHED'
    assert feat['label'] == 'CONFIRMED'
    assert feat['koi_fpflag_ec'] == 1


def test_low01_shape_ratio_is_nan_when_depth_is_zero(extractor, monkeypatch):
    t = np.arange(6000) * CAD
    stub_search(extractor, monkeypatch, 3.0, 1.0, 0.2)
    feat = run_search(extractor, make_lc(t, np.full(len(t), 1.002)))['features'][0]
    assert np.isnan(feat['shape_v_u_ratio'])


def test_low01_depth_scatter_is_nan_with_fewer_than_two_transits(extractor, monkeypatch):
    rng = np.random.default_rng(3)
    stub_search(extractor, monkeypatch, 3.0, 0.6, 0.2)
    monkeypatch.setattr(extractor, 'count_observed_transits', lambda *a, **k: 5)

    def curve(t):
        f = 1.0 + rng.normal(0.0, 1e-5, len(t))
        ph = ((t - 0.6 + 1.5) % 3.0) - 1.5
        f[np.abs(ph) < 0.1] -= 1e-3
        return make_lc(t, f)

    one = np.concatenate([np.arange(0.0, 1.2, CAD), np.arange(10.0, 11.0, CAD)])
    feat = run_search(extractor, curve(one))['features'][0]
    assert np.isnan(feat['depth_scatter_ppm'])
    two = np.arange(0.0, 4.2, CAD)
    feat = run_search(extractor, curve(two))['features'][0]
    assert np.isfinite(feat['depth_scatter_ppm']) and feat['depth_scatter_ppm'] >= 0.0


def ec_features():
    rows = []

    def add(tid, per, t0, label, flag, k=0):
        rows.append({'signal_id': f"{tid}_{k}", 'target_id': tid, 'signal_index': k, 'match_status': 'MATCHED', 'label': label,
                     'bls_period_d': per, 'bls_epoch': t0, 'koi_fpflag_ec': flag})

    p = 1.33255
    add('100', p, 10.0, 'FALSE POSITIVE', 1)
    add('200', p * (1 + 0.0004), 10.0 + 5 * p + 0.02 * p, 'FALSE POSITIVE', 1)
    add('300', p * (1 - 0.0003), 10.0 - 7 * p - 0.03 * p, 'CONFIRMED', 0)
    add('400', p, 10.0 + 0.3 * p, 'FALSE POSITIVE', 1)
    add('500', 2.5, 3.0, 'FALSE POSITIVE', 0)
    add('600', 2.5, 3.0, 'CONFIRMED', 0)
    add('700', p * 1.01, 10.0, 'FALSE POSITIVE', 1)
    add(ec.SHOWCASE_ID, p, 10.0, 'CONFIRMED', 1)
    rng = np.random.RandomState(0)
    for i in range(60):
        add(str(1000 + i), float(rng.uniform(3.0, 90.0)), float(rng.uniform(0, 10)), 'CONFIRMED' if i % 2 else 'FALSE POSITIVE', 0)
    return pd.DataFrame(rows)


def old_stratified_split(star_strata, seed, fractions):
    rng = np.random.RandomState(seed)
    assign = {}
    for stratum in e1_split.STRATA:
        stars = e1_split.sort_ids([s for s, st in star_strata.items() if st == stratum])
        if not stars:
            continue
        perm = [stars[i] for i in rng.permutation(len(stars))]
        counts = e1_split.allocate_counts(len(stars), fractions)
        pos = 0
        for part, k in zip(ec.PARTS, counts):
            for s in perm[pos:pos + k]:
                assign[s] = part
            pos += k
    return assign


def test_med01_ephemeris_clusters_and_whole_cluster_split():
    df = ec_features()
    clusters = e1_split.ephemeris_clusters(df)
    assert [c['stars'] for c in clusters] == [['100', '200', '300']]
    assert clusters[0]['signals'] == ['100_0', '200_0', '300_0']
    lab = df[ec.labeled_mask(df)]
    strata = {}
    for tid, g in lab.groupby('target_id'):
        pos, neg = int((g['label'] == ec.LABEL_POS).sum()), int((g['label'] == ec.LABEL_NEG).sum())
        strata[tid] = e1_split.STRATA[2] if pos and neg else (e1_split.STRATA[0] if pos else e1_split.STRATA[1])
    for seed in range(25):
        assign = e1_split.stratified_split(strata, seed, e1_split.FRACTIONS, clusters)
        assert len({assign['100'], assign['200'], assign['300']}) == 1
        assert set(assign) == set(strata)
        assert e1_split.stratified_split(strata, seed, e1_split.FRACTIONS) == old_stratified_split(strata, seed, e1_split.FRACTIONS)


def test_med01_provenance_records_clusters(tmp_path):
    from test_e1_split import build_run
    run_dir = build_run(tmp_path / 'run')
    fpath = run_dir / ec.FEATURES_SUBDIR / 'features_demo.csv'
    f = pd.read_csv(fpath, dtype={'target_id': str, 'signal_id': str})
    for tid in ['1001', '1003', '1005']:
        m = (f['target_id'] == tid) & (f['signal_index'] == 0)
        assert m.sum() == 1 and f.loc[m, 'label'].iloc[0] == ec.LABEL_NEG
        f.loc[m, 'bls_period_d'] = 1.33255
        f.loc[m, 'bls_epoch'] = 10.0
        f.loc[m, 'koi_fpflag_ec'] = 1.0
    f.to_csv(fpath, index=False)
    out = tmp_path / 'out'
    stars, _, _ = e1_split.run(run_dir, out, seed=42, identity_check=False)
    prov = json.loads((out / 'e1_provenance.json').read_text(encoding='utf-8'))
    rec = prov['ephemeris_clusters']
    assert rec['n_clusters'] == 1
    assert rec['clusters'][0]['stars'] == ['1001', '1003', '1005']
    assert len(rec['clusters'][0]['parts']) == 1
    part = dict(zip(stars['target_id'], stars['часть_полная']))
    assert part['1001'] == part['1003'] == part['1005'] == rec['clusters'][0]['part']
    assert prov['outputs_sha256']['e1_split_stars.csv'] == onyx_features.sha256_file_norm(out / 'e1_split_stars.csv')


def test_med08_constant_baseline_tie_breaking_is_analytic():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1, 1, 0])
    p = np.full(len(y), 0.3)
    tb_a = np.arange(len(y))
    tb_b = tb_a[::-1].copy()
    for tb in (tb_a, tb_b):
        for c in ec.COVERAGES:
            assert ec.selective_risk(y, p, c, tb) == pytest.approx(y.mean())
        assert ec.aurc(y, p, tb) == pytest.approx(y.mean())
        m = cm.rc_metrics(y, p, cm.ranking_score(p, None, 'conf'), tb)
        assert m['risk@0.50'] == pytest.approx(y.mean())
        assert m['risk@0.70'] == pytest.approx(y.mean())
        assert m['aurc'] == pytest.approx(y.mean())
        assert ec.all_metrics(y, p, tb)['aurc'] == pytest.approx(y.mean())


def test_med08_unique_scores_unchanged():
    rng = np.random.RandomState(4)
    y = rng.randint(0, 2, 80)
    p = rng.rand(80)
    order = ec.confidence_order(p)
    naive = np.cumsum(((p[order] >= 0.5).astype(int) != y[order]).astype(float))
    assert np.allclose(ec.cumulative_errors(y, p), naive)
    assert ec.aurc(y, p) == pytest.approx(float(np.mean(naive / np.arange(1, 81))))
    score = cm.ranking_score(p, None, 'conf')
    assert np.allclose(cm.cumulative_errors(y, p, score), naive)


def test_med06_clean_ablation_sets():
    v = cm.variant_definitions(FEATURES_38)
    rem = {k: set(d['removed']) for k, d in v.items()}
    assert rem['A1'] == {'transit_count', 'gap_fraction', 'n_transits_observed'}
    assert rem['A2'] == {'bls_period_d', 'duty_cycle'}
    assert rem['A6'] == {c for c in STAR_FEATURE_COLS if c in FEATURES_38} | {'implied_radius_rjup', 'duration_ratio'}
    assert rem['A5'] == rem['A3'] | rem['A4']
    assert rem['A7'] == rem['A3'] | rem['A4'] | rem['A1'] | rem['A2']
    assert not ({'bls_period_d', 'duty_cycle'} & set(v['A2']['features']))
    assert 'bls_duration_d' in v['A2']['features']
    for k, d in v.items():
        assert set(d['features']) == set(FEATURES_38) - rem[k]
    counts = {k: len(d['features']) for k, d in v.items()}
    assert counts == {'A0': 38, 'A1': 35, 'A2': 36, 'A3': 34, 'A4': 33, 'A5': 29, 'A6': 25, 'A7': 24}


def test_star_level_stats_and_conformal_star_coverage():
    y = np.array([1, 0, 1, 1, 0, 0])
    v = np.array([cm.VERDICT_POS, cm.VERDICT_POS, cm.VERDICT_POS, cm.VERDICT_REVIEW, cm.VERDICT_NEG, cm.VERDICT_NEG])
    g = np.array(['a', 'a', 'b', 'c', 'd', 'd'])
    st = cm.star_accepted_stats(y, v, g)
    assert st['n_stars'] == 4
    assert st['n_stars_accepted'] == 3
    assert st['n_stars_with_error'] == 1
    assert st['wilson_z'] == 1.96
    assert st['star_error_wilson_upper'] == pytest.approx(cm.wilson_interval(1, 3, z=1.96)[1])
    cp = {'q0': 0.5, 'q1': 0.5}
    p = np.array([0.9, 0.9, 0.9, 0.2, 0.1, 0.1])
    cov = cm.conformal_star_coverage(y, p, cp, g)
    assert cov['n_stars'] == 4
    assert cov['star_mean'] == pytest.approx((0.5 + 1 + 0 + 1) / 4)
    assert cov['star_all'] == pytest.approx(2 / 4)


def test_sha256_file_norm_lf_equals_crlf(tmp_path):
    for ext in ('.csv', '.md', '.json', '.py'):
        a, b = tmp_path / ('lf' + ext), tmp_path / ('crlf' + ext)
        a.write_bytes(b'x,y\n1,2\n3,4\n')
        b.write_bytes(b'x,y\r\n1,2\r\n3,4\r\n')
        assert onyx_features.sha256_file_norm(a) == onyx_features.sha256_file_norm(b)
        assert ec.hash_matches(b, onyx_features.sha256_file_norm(a))
    a, b = tmp_path / 'a.joblib', tmp_path / 'b.joblib'
    a.write_bytes(b'\x00\r\n\x01')
    b.write_bytes(b'\x00\n\x01')
    assert onyx_features.sha256_file_norm(a) != onyx_features.sha256_file_norm(b)
    assert ec.hash_matches(a, ec.sha256_file(a))


def flip_byte(path, needle):
    b = bytearray(path.read_bytes())
    i = b.index(needle)
    b[i] = ord('Z')
    path.write_bytes(bytes(b))


def test_verify_reproducibility_extract_manifest(tmp_path):
    d = tmp_path / 'ex'
    d.mkdir()
    feat = d / 'features.csv'
    feat.write_bytes(b'target_id,match_status\n1,MATCHED\n2,UNMATCHED\n2,HARMONIC\n')
    diag = d / 'diagnostics.csv'
    diag.write_bytes(b'target_id,status\n1,OK\n2,OK\n')
    counts = onyx_features.compute_extraction_counts(2, str(feat), str(diag), None)
    onyx_features.write_extraction_manifest(str(d), '9', 'a', 'b', ['x'], counts, [str(feat), str(diag)])
    assert vr.main(['--extract-dir', str(d)]) == 0
    feat.write_bytes(feat.read_bytes().replace(b'\n', b'\r\n'))
    assert vr.main(['--extract-dir', str(d)]) == 0
    flip_byte(feat, b'M')
    assert vr.main(['--extract-dir', str(d)]) == 1


def test_verify_reproducibility_e1_e4_chain(tmp_path):
    e12, e34 = tmp_path / 'e12', tmp_path / 'e34'
    (e34 / 'frozen').mkdir(parents=True)
    e12.mkdir()
    (e12 / 'e1_split_stars.csv').write_bytes(b'target_id,part\n1,a\n2,b\n')
    (e12 / 'split_calib_ids.csv').write_bytes(b'target_id\n3\n')
    (e12 / 'split_test_ids.csv').write_bytes(b'target_id\n4\n5\n')
    (e12 / 'e2_best_params.json').write_bytes(b'{"params": {}}\n')
    norm = onyx_features.sha256_file_norm
    names = ['e1_split_stars.csv', 'split_calib_ids.csv', 'split_test_ids.csv']
    ec.write_json(e12 / 'e1_provenance.json', {'outputs_sha256': {n: norm(e12 / n) for n in names}, 'input_files': {},
                                              'ephemeris_clusters': {'clusters': [{'stars': ['1', '2'], 'parts': ['a'], 'part': 'a'}]}})
    model = e34 / 'frozen' / 'm.joblib'
    model.write_bytes(b'\x00model\x01')
    (e34 / 'calib.csv').write_bytes(b'signal_id,p\n1_0,0.5\n')
    ec.write_json(e34 / 'e34_frozen.json', {
        'variants': {'A0': {'model_file': 'frozen/m.joblib', 'model_sha256': norm(model)}}, 'baselines': {},
        'calib_predictions_file': 'calib.csv', 'calib_predictions_sha256': norm(e34 / 'calib.csv'),
        'code_sha256': {'exp_common.py': norm(EXP / 'exp_common.py')},
        'data': {'e1_split_stars_sha256': norm(e12 / names[0]), 'split_calib_ids_sha256': norm(e12 / names[1]), 'e2_best_params_sha256': norm(e12 / 'e2_best_params.json')}})
    ec.write_json(e34 / 'e34_test_run.json', {'decision_commit': 'abc', 'split_test_ids_sha256': norm(e12 / names[2]), 'rerun': False})
    args = ['--e12-dir', str(e12), '--e34-dir', str(e34)]
    assert vr.main(args) == 0
    original = (e12 / names[2]).read_bytes()
    flip_byte(e12 / names[2], b'5')
    assert vr.main(args) == 1
    (e12 / names[2]).write_bytes(original)
    assert vr.main(args) == 0
    flip_byte(model, b'm')
    assert vr.main(args) == 1
