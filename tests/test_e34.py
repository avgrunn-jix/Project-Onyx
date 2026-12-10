import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))

import e34_common as cm
import exp_common as ec
from onyx_report import wilson_interval

FEATURES_38 = ['bls_period_d', 'bls_duration_d', 'bls_depth_ppm', 'bls_depth_snr', 'bls_power_peak', 'bls_sde', 'transit_count', 'n_transits_observed', 'single_event_fraction',
               'dur_at_grid_edge', 'duty_cycle', 'odd_even_depth_diff_ppm', 'odd_even_z', 'secondary_depth_ppm', 'secondary_z', 'secondary_phase', 'implied_radius_rjup',
               'duration_ratio', 'harmonic_power_ratio', 'shape_v_u_ratio', 'in_transit_scatter_ppm', 'depth_scatter_ppm', 'flux_std_ppm', 'flux_mad_ppm', 'flux_skew',
               'flux_kurtosis', 'cdpp_ppm', 'pointwise_scatter_ppm', 'autocorr_max', 'ls_peak_power', 'gap_fraction', 'star_teff', 'star_radius', 'star_logg',
               'centroid_shift_col_sigma', 'centroid_shift_row_sigma', 'centroid_shift_total_sigma', 'centroid_shift_total_arcsec']
FLAGS = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']


def test_conformal_quantile_known_values():
    scores = np.arange(1, 20) / 20.0
    assert cm.conformal_quantile(scores, 0.10) == pytest.approx(0.90)
    assert cm.conformal_quantile(scores, 0.05) == pytest.approx(0.95)
    assert math.isinf(cm.conformal_quantile(np.arange(1, 10) / 10.0, 0.05))
    assert cm.conformal_quantile(np.arange(1, 10) / 10.0, 0.20) == pytest.approx(0.8)
    shuffled = np.random.RandomState(0).permutation(scores)
    assert cm.conformal_quantile(shuffled, 0.10) == pytest.approx(0.90)


def test_conformal_mondrian_and_sets():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.45])
    cp = cm.fit_conformal(y, p, 0.20, 'mondrian')
    assert cp['q1'] == pytest.approx(0.4)
    assert cp['q0'] == pytest.approx(0.45)
    has0, has1 = cm.conformal_sets(np.array([0.95, 0.5]), cp)
    assert list(has0) == [False, False]
    assert list(has1) == [True, False]
    assert math.isinf(cm.fit_conformal(y, p, 0.10, 'mondrian')['q0'])
    common = cm.fit_conformal(y, p, 0.20, 'common')
    assert common['q0'] == common['q1'] == pytest.approx(np.sort(cm.nonconformity(y, p))[7])
    v = cm.conformal_verdicts(np.array([0.99, 0.01, 0.5]), {'q0': 0.2, 'q1': 0.2})
    assert list(v) == [cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW]
    v = cm.conformal_verdicts(np.array([0.5]), {'q0': 0.1, 'q1': 0.1})
    assert list(v) == [cm.VERDICT_REVIEW]


def test_conformal_marginal_coverage_on_synthetic():
    rng = np.random.RandomState(1)
    cover = []
    for _ in range(300):
        y = rng.randint(0, 2, 80)
        p = np.clip(0.5 + (y - 0.5) * rng.uniform(0, 1, 80), 0, 1)
        cp = cm.fit_conformal(y[:40], p[:40], 0.10, 'common')
        cover.append(cm.conformal_stats(y[40:], p[40:], cp)['set_coverage'])
    assert np.mean(cover) >= 0.88


def test_accepted_stats_coverage_and_precision():
    y = np.array([1, 0, 1, 0, 1])
    v = np.array([cm.VERDICT_POS, cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_NEG, cm.VERDICT_REVIEW], dtype=object)
    st = cm.accepted_stats(y, v)
    assert st['n_accepted'] == 4 and st['n_errors'] == 2
    assert st['coverage'] == pytest.approx(0.8)
    assert st['precision'] == pytest.approx(0.5)
    assert st['review_share'] == pytest.approx(0.2)
    v2 = cm.verdicts(np.array([0.9, 0.5, 0.1, 0.9]), np.array([0.01, 0.01, 0.01, 0.4]), 0.5, 0.5, 0.30)
    assert list(v2) == [cm.VERDICT_POS, cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW]


def test_wilson_criterion_boundary():
    target = cm.TARGETS['a']
    assert wilson_interval(0, 35)[1] <= 0.10
    assert cm.passes(0, 35, target)
    assert not cm.passes(0, 34, target)
    assert cm.passes(1, 10, cm.TARGETS['c'])
    assert not cm.passes(2, 10, cm.TARGETS['c'])
    assert not cm.passes(0, 1, cm.TARGETS['c'])


def test_select_thresholds_tie_breaks():
    y = np.array([1] * 50 + [0] * 50)
    p = np.array([0.9] * 50 + [0.1] * 50)
    s = np.full(100, 0.01)
    best, n_ok = cm.select_thresholds(y, p, s, cm.TARGETS['a'])
    assert n_ok > 0
    assert best['coverage'] == 1.0 and best['precision'] == 1.0
    assert (best['t_plus'], best['t_minus'], best['s0']) == (0.90, 0.10, 0.05)


def test_select_thresholds_prefers_coverage_then_precision():
    rng = np.random.RandomState(3)
    y = np.array([1] * 60 + [0] * 60)
    p = np.concatenate([rng.uniform(0.55, 1.0, 60), rng.uniform(0.0, 0.45, 60)])
    p[:3] = 0.52
    y[:3] = 0
    s = np.full(120, 0.02)
    best, _ = cm.select_thresholds(y, p, s, cm.TARGETS['a'])
    rows = cm.grid_search(y, p, s)
    ok = [r for r in rows if cm.passes(r['n_errors'], r['n_accepted'], cm.TARGETS['a'])]
    assert best['coverage'] == max(r['coverage'] for r in ok)
    assert best['precision'] == max(r['precision'] for r in ok if r['coverage'] == best['coverage'])


def test_select_thresholds_unreachable():
    y = np.array([1, 0] * 20)
    p = np.full(40, 0.9)
    s = np.full(40, 0.01)
    best, n_ok = cm.select_thresholds(y, p, s, cm.TARGETS['a'])
    assert best is None and n_ok == 0
    small_y = np.ones(20, dtype=int)
    best, _ = cm.select_thresholds(small_y, np.full(20, 0.99), np.full(20, 0.01), cm.TARGETS['a'])
    assert best is None


def test_star_bootstrap_takes_whole_star():
    groups = np.array(['a', 'a', 'a', 'b', 'c', 'c', 'd'])
    sizes = {'a': 3, 'b': 1, 'c': 2, 'd': 1}
    for idx in ec.star_bootstrap_indices(groups, 200, 7):
        picked = pd.Series(groups[idx]).value_counts()
        for star, cnt in picked.items():
            assert cnt % sizes[star] == 0
        for star in picked.index:
            members = set(np.where(groups == star)[0])
            assert members <= set(idx)


XGB_SMALL = {'n_estimators': 10, 'max_depth': 2, 'learning_rate': 0.3}
LGBM_SMALL = {'n_estimators': 10, 'num_leaves': 4, 'min_child_samples': 5}


def bag_data(seed=0, n_stars=40):
    rng = np.random.RandomState(seed)
    groups = np.repeat([f"s{i}" for i in range(n_stars)], 2)
    X = rng.normal(size=(2 * n_stars, 3))
    X[::7, 1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + 0.3 * rng.normal(size=2 * n_stars) > 0).astype(int)
    return X, y, groups


def test_selected_family_constants():
    assert cm.SELECTED_FAMILY == 'xgb'
    assert cm.SELECTED_FAMILY_NAME == 'XGBoost'
    assert cm.SELECTED_FAMILY in cm.BAGGED_FAMILIES
    with pytest.raises(ValueError):
        cm.BaggedModel('svm', {}, seed=42, n_models=2)


def test_bagging_uses_whole_stars_of_fit_set_only():
    X, y, groups = bag_data()
    model = cm.BaggedModel(cm.SELECTED_FAMILY, XGB_SMALL, seed=42, n_models=5).fit(X, y, groups)
    for idx, stars, _ in model.bags(y, groups):
        assert set(groups[idx]) == set(stars)
        assert set(groups[idx]) <= set(groups)
        counts = pd.Series(groups[idx]).value_counts()
        assert all(c % 2 == 0 for c in counts)
    p, s = model.predict_all(X)
    assert p.shape == s.shape == (80,)
    again = cm.BaggedModel(cm.SELECTED_FAMILY, XGB_SMALL, seed=42, n_models=5).fit(X, y, groups)
    assert np.array_equal(again.predict_all(X)[0], p)


def test_bagged_model_reproducible_with_same_seed():
    X, y, groups = bag_data(1)
    a = cm.BaggedModel('xgb', XGB_SMALL, seed=42, n_models=6).fit(X, y, groups)
    b = cm.BaggedModel('xgb', XGB_SMALL, seed=42, n_models=6).fit(X, y, groups)
    pa, sa = a.predict_all(X)
    pb, sb = b.predict_all(X)
    assert np.array_equal(pa, pb) and np.array_equal(sa, sb)
    assert a.bag_stars == b.bag_stars
    assert [m.random_state for m in a.models] == [m.random_state for m in b.models]
    assert np.array_equal(a.predict_members(X), b.predict_members(X))
    c = cm.BaggedModel('xgb', XGB_SMALL, seed=43, n_models=6).fit(X, y, groups)
    assert c.bag_stars != a.bag_stars


def test_bagged_model_bootstraps_same_stars_for_any_family():
    X, y, groups = bag_data(2)
    xgb = cm.BaggedModel('xgb', XGB_SMALL, seed=42, n_models=5).fit(X, y, groups)
    lgbm = cm.BaggedModel('lgbm', LGBM_SMALL, seed=42, n_models=5).fit(X, y, groups)
    assert xgb.bag_stars == lgbm.bag_stars
    assert [m.random_state for m in xgb.models] == [m.random_state for m in lgbm.models]
    bags = xgb.bags(y, groups)
    assert [sorted(set(str(s) for s in st)) for _, st, _ in bags] == xgb.bag_stars
    for idx, stars, _ in bags:
        assert len(np.unique(y[idx])) == 2
        picked = pd.Series(groups[idx]).value_counts()
        mult = pd.Series(stars).value_counts()
        for star, cnt in picked.items():
            assert cnt == 2 * mult[star]


def test_bagged_model_has_no_stars_outside_fit_part():
    X, y, groups = bag_data(3, n_stars=60)
    fit = np.isin(groups, [f"s{i}" for i in range(40)])
    model = cm.BaggedModel('xgb', XGB_SMALL, seed=42, n_models=8).fit(X[fit], y[fit], groups[fit])
    used = set(s for b in model.bag_stars for s in b)
    assert used <= set(groups[fit])
    assert not used & set(groups[~fit])
    assert len(model.models) == 8


def test_bagged_model_builds_members_like_e2():
    import e2_compare as e2
    X, y, groups = bag_data(4)
    model = cm.BaggedModel('xgb', XGB_SMALL, seed=42, n_models=3).fit(X, y, groups)
    for m in model.models:
        ref = e2.build_estimator('xgb', XGB_SMALL, m.random_state).named_steps['m']
        assert type(m) is type(ref)
        assert m.get_params() == ref.get_params()
        assert m.get_params()['n_jobs'] == 1
    assert model.imputer.strategy == 'median'


def test_tree_shap_shape_for_bagged_families():
    import e34_freeze
    X, y, groups = bag_data(5)
    for fam, params in [('xgb', XGB_SMALL), ('lgbm', LGBM_SMALL)]:
        model = cm.BaggedModel(fam, params, seed=42, n_models=3).fit(X, y, groups)
        sv = e34_freeze.tree_shap(model, X)
        assert sv.ndim == 2
        assert sv.shape == (3 * len(X), X.shape[1])
        assert np.all(np.isfinite(sv))


def test_bagged_lgbm_wrapper_and_old_pickles():
    import pickle
    X, y, groups = bag_data(6)
    old = cm.BaggedLGBM(LGBM_SMALL, seed=42, n_models=3).fit(X, y, groups)
    new = cm.BaggedModel('lgbm', LGBM_SMALL, seed=42, n_models=3).fit(X, y, groups)
    assert isinstance(old, cm.BaggedModel) and old.family == 'lgbm'
    assert np.array_equal(old.predict_all(X)[0], new.predict_all(X)[0])
    del old.__dict__['family']
    old.__dict__['n_jobs'] = 1
    back = pickle.loads(pickle.dumps(old))
    assert back.family == 'lgbm'
    assert np.array_equal(back.predict_all(X)[0], new.predict_all(X)[0])


def test_e2_family_guard_stops_on_mismatch(tmp_path):
    import e34_freeze
    (tmp_path / cm.E2_SUMMARY_FILE).write_text(json.dumps({'chosen': 'lgbm', 'leader': 'mlp'}), encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        e34_freeze.e2_selected_family(tmp_path)
    assert "'lgbm'" in str(exc.value) and "'xgb'" in str(exc.value) and 'SELECTED_FAMILY' in str(exc.value)
    out = tmp_path / 'out'
    for extra in ([], ['--declare-only']):
        with pytest.raises(SystemExit) as exc:
            e34_freeze.main(['--run-dir', str(tmp_path / 'none'), '--split-dir', str(tmp_path), '--out-dir', str(out)] + extra)
        assert 'SELECTED_FAMILY' in str(exc.value)
    assert not out.exists()
    (tmp_path / cm.E2_SUMMARY_FILE).write_text(json.dumps({'chosen': cm.SELECTED_FAMILY}), encoding='utf-8')
    assert e34_freeze.e2_selected_family(tmp_path) == cm.SELECTED_FAMILY


def test_e2_family_guard_missing_summary(tmp_path):
    import e34_freeze
    with pytest.raises(SystemExit) as exc:
        e34_freeze.e2_selected_family(tmp_path)
    assert cm.E2_SUMMARY_FILE in str(exc.value)


def test_e2_compare_writes_chosen_field():
    src = (ROOT / 'experiments' / 'e2_compare.py').read_text(encoding='utf-8')
    assert f"'{cm.E2_CHOICE_KEY}': chosen" in src
    assert f"'{cm.E2_SUMMARY_FILE}'" in src


def test_baseline_key_renamed():
    import e34_freeze
    import e34_test
    assert e34_freeze.BASELINES == e34_test.BASELINE_ORDER
    assert 'single_selected' in e34_freeze.BASELINES and 'lgbm_single' not in e34_freeze.BASELINES
    assert set(e34_freeze.BASELINE_NAMES) == set(e34_freeze.BASELINES)
    assert cm.SELECTED_FAMILY_NAME in e34_freeze.BASELINE_NAMES['single_selected']
    assert 'xgb_ens' in e34_freeze.BASELINES


def test_real_split_test_stars_not_in_fit_or_calib():
    split = ec.OUT_DIR
    if not (split / 'split_test_ids.csv').exists() or not (split / ec.SPLIT_STARS_FILE).exists():
        pytest.skip('E1 split files are not present')
    test_ids = set(pd.read_csv(split / 'split_test_ids.csv', dtype={'target_id': str})['target_id'])
    fit = cm.load_split_ids(split, ec.PART_TRAIN) | cm.load_split_ids(split, ec.PART_VAL)
    calib = cm.load_split_ids(split, ec.PART_CALIB)
    assert not (test_ids & fit)
    assert not (test_ids & calib)
    assert not (fit & calib)


def test_variant_definitions_on_38_features():
    v = cm.variant_definitions(FEATURES_38)
    counts = {k: d['n_features'] if 'n_features' in d else len(d['features']) for k, d in v.items()}
    assert counts == {'A0': 38, 'A1': 35, 'A2': 36, 'A3': 34, 'A4': 33, 'A5': 29, 'A6': 25, 'A7': 24}
    assert set(v['A7']['removed']) == set(v['A5']['removed']) | set(v['A1']['removed']) | set(v['A2']['removed'])
    assert cm.lr_baseline_features() == ['bls_depth_snr', 'bls_depth_ppm', 'bls_period_d', 'centroid_shift_total_sigma']


def test_freeze_never_reads_test_ids_statically():
    for name in ['e34_freeze.py', 'e34_common.py']:
        src = (ROOT / 'experiments' / name).read_text(encoding='utf-8')
        assert 'split_test_ids' not in src
        assert 'PART_TEST' not in src
    with pytest.raises(ValueError):
        cm.load_split_ids(ec.OUT_DIR, ec.PART_TEST)


def synth_features(rng):
    rows = []
    stars = [str(1000 + i) for i in range(230)]
    for i, t in enumerate(stars):
        n_sig = 1 + int(rng.uniform() < 0.3)
        for k in range(n_sig):
            cls = int(rng.uniform() < 0.45)
            label = 'CONFIRMED' if cls else 'FALSE POSITIVE'
            status = 'MATCHED'
            if i % 23 == 0:
                label, status = 'CANDIDATE', 'MATCHED'
            if i % 31 == 0 and k == 0:
                label, status = 'UNMATCHED', 'UNMATCHED'
            r = {'signal_id': f"{t}_{k}", 'target_id': t, 'signal_index': k, 'pipeline_version': '8', 'mission': 'Kepler', 'label': label, 'match_status': status}
            for c in FEATURES_38:
                r[c] = float(rng.normal())
            sig = 1.0 if cls else -1.0
            r['centroid_shift_total_sigma'] = float(abs(rng.normal()) + (0.2 if cls else 3.5))
            r['secondary_depth_ppm'] = float(rng.normal(-2.0 * sig, 1.0))
            r['bls_depth_snr'] = float(abs(rng.normal(12 + 4 * sig, 3)) + 1)
            r['bls_period_d'] = float(rng.uniform(0.6, 90))
            r['bls_depth_ppm'] = float(abs(rng.normal(800, 400)) + 10)
            r['n_transits_observed'] = float(rng.randint(3, 200))
            for f in FLAGS:
                r[f] = 0.0
            if label == 'FALSE POSITIVE':
                pick = rng.randint(0, 6)
                if pick < 4:
                    r[FLAGS[pick]] = 1.0
                elif pick == 4:
                    r[FLAGS[1]] = r[FLAGS[2]] = 1.0
            r['n_signals_star'] = n_sig
            rows.append(r)
    return pd.DataFrame(rows), stars


def build_ws(root):
    rng = np.random.RandomState(5)
    df, stars = synth_features(rng)
    run_dir = root / 'run'
    feat_dir = run_dir / 'demo_aws_2000'
    feat_dir.mkdir(parents=True)
    df.to_csv(feat_dir / 'features_demo.csv', index=False)
    split = root / 'split'
    split.mkdir()
    parts = {}
    for i, t in enumerate(stars):
        parts[t] = [ec.PART_TRAIN, ec.PART_TRAIN, ec.PART_VAL, 'калибровка', 'калибровка', 'тест'][i % 6]
    lab = df[ec.labeled_mask(df)]
    labeled_stars = set(lab['target_id'])
    rows = []
    for t in stars:
        role = 'размеченная' if t in labeled_stars else 'неразмеченная'
        rows.append({'target_id': t, 'роль': role, 'часть': parts[t] if parts[t] in (ec.PART_TRAIN, ec.PART_VAL) else ec.PART_HIDDEN})
    pd.DataFrame(rows).to_csv(split / ec.SPLIT_STARS_FILE, index=False)
    calib = pd.DataFrame([{'target_id': t, 'роль': 'размеченная' if t in labeled_stars else 'неразмеченная'} for t in stars if parts[t] == 'калибровка'])
    calib.to_csv(split / cm.CALIB_IDS_FILE, index=False)
    test = pd.DataFrame([{'target_id': t, 'роль': 'размеченная' if t in labeled_stars else 'неразмеченная'} for t in stars if parts[t] == 'тест'])
    cols = ec.model_feature_columns(df)
    (split / ec.FEATURE_LIST_FILE).write_text(json.dumps({'features': cols}), encoding='utf-8')
    params = {'xgb': {'colsample_bytree': 0.75, 'learning_rate': 0.1, 'max_depth': 2, 'min_child_weight': 1, 'n_estimators': 50, 'reg_lambda': 1.0, 'subsample': 0.85},
              'lgbm': {'colsample_bytree': 0.75, 'learning_rate': 0.1, 'min_child_samples': 5, 'n_estimators': 50, 'num_leaves': 4, 'reg_lambda': 1.0, 'subsample': 0.85}}
    (split / 'e2_best_params.json').write_text(json.dumps({'params': params}), encoding='utf-8')
    (split / cm.E2_SUMMARY_FILE).write_text(json.dumps({'leader': 'svm', 'tied_with_leader': ['xgb', 'lgbm', 'svm'], 'chosen': 'xgb'}), encoding='utf-8')
    tr_fp = lab[(lab['label'] == 'FALSE POSITIVE') & lab['target_id'].map(lambda t: parts[t] == ec.PART_TRAIN)]
    oof = []
    for sid in tr_fp['signal_id']:
        for m, pv in [('xgb', 0.2), ('lgbm', 0.7), ('xgb_ens', 0.4)]:
            oof.append({'signal_id': sid, 'model': m, 'p_avg': pv})
    pd.DataFrame(oof).to_csv(split / 'e2_oof_predictions.csv', index=False)
    return {'run': run_dir, 'split': split, 'test_ids': test, 'cols': cols}


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid'] + list(args), capture_output=True, text=True, check=True)


@pytest.fixture(scope='module')
def e34_flow(tmp_path_factory):
    import e34_candidates
    import e34_freeze
    import e34_test
    root = tmp_path_factory.mktemp('e34')
    ws = build_ws(root)
    out = root / 'out'
    git(root, 'init', '-q')
    common = ['--run-dir', str(ws['run']), '--split-dir', str(ws['split']), '--out-dir', str(out)]
    e34_freeze.main(common + ['--n-boot', '20'])
    res = {'root': root, 'out': out, 'ws': ws}
    ws['test_ids'].to_csv(ws['split'] / 'split_test_ids.csv', index=False)
    with pytest.raises(SystemExit) as exc:
        e34_test.main(common + ['--repo-root', str(root), '--n-boot', '20'])
    res['refusal_uncommitted'] = str(exc.value)
    git(root, 'add', '-f', str(out / cm.DECISION_FILE), str(out / cm.FROZEN_FILE))
    git(root, 'commit', '-q', '-m', 'freeze')
    e34_test.main(common + ['--repo-root', str(root), '--n-boot', '20'])
    with pytest.raises(SystemExit) as exc:
        e34_test.main(common + ['--repo-root', str(root), '--n-boot', '20'])
    res['refusal_rerun'] = str(exc.value)
    e34_candidates.main(common + ['--repo-root', str(root)])
    frozen = json.loads((out / cm.FROZEN_FILE).read_text(encoding='utf-8'))
    model = out / frozen['variants']['A1']['model_file']
    original = model.read_bytes()
    model.write_bytes(original + b'x')
    with pytest.raises(e34_test.GuardError) as exc:
        e34_test.guard(out, root)
    res['refusal_hash'] = str(exc.value)
    model.write_bytes(original)
    dec = out / cm.DECISION_FILE
    text = dec.read_bytes()
    dec.write_bytes(text + b'\nchanged\n')
    with pytest.raises(e34_test.GuardError) as exc:
        e34_test.guard(out, root)
    res['refusal_dirty'] = str(exc.value)
    dec.write_bytes(text)
    res['guard_ok'] = e34_test.guard(out, root)[1]
    res['frozen'] = frozen
    return res


def test_flow_freeze_without_test_file_and_outputs(e34_flow):
    out = e34_flow['out']
    fr = e34_flow['frozen']
    assert set(fr['variants']) == {f"A{i}" for i in range(8)}
    assert fr['variants']['A0']['params'] == json.loads((e34_flow['ws']['split'] / 'e2_best_params.json').read_text())['params']['xgb']
    for name in ['E34_test_report.md', 'table_e4.md', 'test_errors.csv', 'risk_coverage_test.png', 'reliability_test.png', 'e34_test_results.json', 'candidate_verdicts.md', 'candidate_verdicts.csv']:
        assert (out / name).exists(), name
    assert 'Цели (объявлены до расчёта)' in (out / cm.DECISION_FILE).read_text(encoding='utf-8')


def test_flow_bagging_excludes_test_and_calib_stars(e34_flow):
    import joblib
    out = e34_flow['out']
    ws = e34_flow['ws']
    test_ids = set(ws['test_ids']['target_id'].astype(str))
    calib = cm.load_split_ids(ws['split'], ec.PART_CALIB)
    fit = cm.load_split_ids(ws['split'], ec.PART_TRAIN) | cm.load_split_ids(ws['split'], ec.PART_VAL)
    ec.load_demo_module()
    for k, v in e34_flow['frozen']['variants'].items():
        m = joblib.load(out / v['model_file'])['model']
        used = set(s for b in m.bag_stars for s in b)
        assert used <= fit
        assert not used & test_ids
        assert not used & calib


def test_flow_guard_refusals(e34_flow):
    assert 'не закоммичен' in e34_flow['refusal_uncommitted']
    assert 'уже раскрыт' in e34_flow['refusal_rerun']
    assert 'sha256' in e34_flow['refusal_hash']
    assert 'не чистое' in e34_flow['refusal_dirty']
    assert len(e34_flow['guard_ok']) == 40


def test_flow_freeze_is_reproducible(e34_flow, tmp_path):
    import e34_freeze
    ws = e34_flow['ws']
    out2 = tmp_path / 'again'
    e34_freeze.main(['--run-dir', str(ws['run']), '--split-dir', str(ws['split']), '--out-dir', str(out2), '--n-boot', '20'])
    a = json.loads((e34_flow['out'] / cm.FROZEN_FILE).read_text(encoding='utf-8'))
    b = json.loads((out2 / cm.FROZEN_FILE).read_text(encoding='utf-8'))
    assert a == b
    assert ec.sha256_file(e34_flow['out'] / cm.CALIB_PRED_FILE) == ec.sha256_file(out2 / cm.CALIB_PRED_FILE)

def test_s0_binding_counts_signals_cut_by_s0():
    import e34_freeze
    p = np.array([0.95, 0.90, 0.85, 0.50, 0.10, 0.05, 0.02, 0.60])
    s = np.array([0.05, 0.30, 0.05, 0.05, 0.30, 0.05, 0.05, 0.05])
    th = {'reachable': True, 't_plus': 0.80, 't_minus': 0.10, 's0': 0.10}
    rec = e34_freeze.s0_binding_record(p, s, th)
    assert rec['n_pass_p_thresholds'] == 6
    assert rec['n_cut_by_s0'] == 2
    assert rec['reachable'] is True


def test_s0_binding_infinite_s0_cuts_nothing():
    import e34_freeze
    p = np.array([0.95, 0.90, 0.10, 0.50])
    s = np.array([0.90, 0.80, 0.70, 0.60])
    rec = e34_freeze.s0_binding_record(p, s, {'reachable': True, 't_plus': 0.80, 't_minus': 0.10, 's0': float('inf')})
    assert rec['n_pass_p_thresholds'] == 3
    assert rec['n_cut_by_s0'] == 0


def test_s0_binding_unreachable_target_and_decision_line():
    import e34_freeze
    rec = e34_freeze.s0_binding_record(np.array([0.9]), np.array([0.1]), {'reachable': False, 'n_triples_passing': 0})
    assert rec == {'reachable': False, 'n_pass_p_thresholds': None, 'n_cut_by_s0': None}
    ok = {'reachable': True, 'n_pass_p_thresholds': 10, 'n_cut_by_s0': 3, 's0': 0.2}
    line = e34_freeze.s0_binding_line({'a': ok, 'b': rec, 'c': dict(ok, n_cut_by_s0=0, s0=float('inf'))})
    assert 'проходит 10, отсекается условием s ≤ s₀' in line and 'пороги не выбраны' in line


def test_flow_frozen_has_s0_binding(e34_flow):
    sb = e34_flow['frozen']['s0_binding']
    assert set(sb) == set(cm.TARGETS)
    for k, r in sb.items():
        if r['reachable']:
            assert 0 <= r['n_cut_by_s0'] <= r['n_pass_p_thresholds']
            if r['s0'] is None or r['s0'] == 'inf' or r['s0'] == float('inf'):
                assert r['n_cut_by_s0'] == 0
    assert 'Влияние s₀' in (e34_flow['out'] / cm.DECISION_FILE).read_text(encoding='utf-8')


def test_flow_system_is_bagged_selected_family(e34_flow):
    import joblib
    fr = e34_flow['frozen']
    out = e34_flow['out']
    assert fr['system']['family'] == cm.SELECTED_FAMILY == fr['system']['e2_chosen']
    assert fr['system']['name'] == 'бэггинг XGBoost по звёздам'
    assert fr['variants']['A0']['params_source'] == 'e2_best_params.json: params.xgb'
    assert fr['data']['e2_summary_sha256']
    ec.load_demo_module()
    for k, v in fr['variants'].items():
        assert v['model_file'] == f"{cm.FROZEN_SUBDIR}/bag_xgb_{k}.joblib"
        m = joblib.load(out / v['model_file'])['model']
        assert isinstance(m, cm.BaggedModel) and m.family == 'xgb'
        assert type(m.models[0]).__name__ == 'XGBClassifier'
        assert len(m.models) == cm.N_BAG
    dec = (out / cm.DECISION_FILE).read_text(encoding='utf-8')
    assert 'Бэггинг XGBoost по звёздам' in dec
    assert 'на v9 это XGBoost, на v8 был LightGBM' in dec
    assert 'params.xgb' in dec and 'SPACES[xgb]' in dec
    assert 'LightGBM' not in dec.replace('на v8 был LightGBM', '')
    assert len(pd.read_csv(out / 'shap_a0_fit.csv')) == len(fr['data']['feature_columns'])


def test_flow_single_selected_baseline(e34_flow):
    import joblib
    fr = e34_flow['frozen']
    out = e34_flow['out']
    assert set(fr['baselines']) == {'majority', 'single_feature', 'lr4', 'xgb_ens', 'single_selected'}
    b = fr['baselines']['single_selected']
    assert b['family'] == 'xgb'
    assert b['params'] == fr['variants']['A0']['params']
    assert b['model_file'] == f"{cm.FROZEN_SUBDIR}/baseline_single_selected.joblib"
    ec.load_demo_module()
    obj = joblib.load(out / b['model_file'])['obj']
    assert type(obj.named_steps['m']).__name__ == 'XGBClassifier'
    res = json.loads((out / 'e34_test_results.json').read_text(encoding='utf-8'))
    assert 'single_selected' in res['risk_coverage'] and 'lgbm_single' not in res['risk_coverage']
    pred = pd.read_csv(out / 'e34_test_predictions.csv')
    assert 'p_base_single_selected' in pred.columns


def test_flow_load_models_reproduces_calib_predictions(e34_flow):
    import e34_test
    out = e34_flow['out']
    fr = e34_flow['frozen']
    ws = e34_flow['ws']
    variants, baselines = e34_test.load_models(out, fr)
    assert set(variants) == set(fr['variants']) and set(baselines) == set(fr['baselines'])
    features = ec.read_features(ec.features_dir(ws['run']) / 'features_demo.csv')
    ca = cm.labeled_signals(features, cm.load_split_ids(ws['split'], ec.PART_CALIB))
    calib = pd.read_csv(out / cm.CALIB_PRED_FILE, dtype={'signal_id': str})
    assert list(calib['signal_id']) == list(ca['signal_id'].astype(str))
    for k in ['A0', 'A5']:
        m = variants[k]
        p, s = m['model'].predict_all(ca[m['features']].values.astype(float))
        assert np.allclose(p, calib[f"p_{k}"].values, rtol=0, atol=1e-9)
        assert np.allclose(s, calib[f"s_{k}"].values, rtol=0, atol=1e-9)


def test_flow_e2_reference_column_uses_selected_family(e34_flow):
    import e34_test
    res = json.loads((e34_flow['out'] / 'e34_test_results.json').read_text(encoding='utf-8'))
    rows = res['flags']['unflagged']
    col = 'p̂ E2 XGBoost, одиночная модель (внекорзинная, среднее по 5 повторам)'
    train_rows = [r for r in rows if r['Часть'] == ec.PART_TRAIN]
    assert train_rows
    for r in train_rows:
        assert r[col] == e34_test.pct(0.2)
        assert r['p̂ E2 ансамбль XGBoost'] == e34_test.pct(0.4)
    report = (e34_flow['out'] / 'table_e4.md').read_text(encoding='utf-8')
    assert 'подбор гиперпараметров XGBoost' in report and 'LightGBM' not in report


def test_flow_freeze_stops_without_selected_params(e34_flow, tmp_path):
    import shutil
    import e34_freeze
    ws = e34_flow['ws']
    split = tmp_path / 'split'
    shutil.copytree(ws['split'], split)
    (split / 'e2_best_params.json').write_text(json.dumps({'params': {'lgbm': {'n_estimators': 10}}}), encoding='utf-8')
    out = tmp_path / 'out'
    with pytest.raises(SystemExit) as exc:
        e34_freeze.main(['--run-dir', str(ws['run']), '--split-dir', str(split), '--out-dir', str(out), '--n-boot', '20'])
    assert 'params.xgb' in str(exc.value)
    assert not (out / cm.FROZEN_FILE).exists()
    assert not (out / cm.FROZEN_SUBDIR).exists()
