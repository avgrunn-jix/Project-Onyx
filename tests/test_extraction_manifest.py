import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import onyx_features


def test_sha256_file_norm_text_and_binary(tmp_path):
    lf_csv = tmp_path / 'lf.csv'
    crlf_csv = tmp_path / 'crlf.csv'
    text_lf = 'target_id,val\n1001,1.5\n1002,2.5\n'
    text_crlf = text_lf.replace('\n', '\r\n')
    lf_csv.write_bytes(text_lf.encode('utf-8'))
    crlf_csv.write_bytes(text_crlf.encode('utf-8'))
    expected_text_sha = hashlib.sha256(text_lf.encode('utf-8')).hexdigest()
    assert onyx_features.sha256_file_norm(lf_csv) == expected_text_sha
    assert onyx_features.sha256_file_norm(crlf_csv) == expected_text_sha

    boundary_csv = tmp_path / 'boundary.txt'
    payload_lf = ('a' * 65535) + '\nb\n'
    payload_crlf = ('a' * 65535) + '\r\nb\r\n'
    boundary_csv.write_bytes(payload_crlf.encode('utf-8'))
    assert onyx_features.sha256_file_norm(boundary_csv) == hashlib.sha256(payload_lf.encode('utf-8')).hexdigest()

    bin_a = tmp_path / 'a.fits'
    bin_b = tmp_path / 'b.png'
    raw_crlf = b'\x89PNG\r\n\x1a\n\x00\x01\r\n\xff'
    raw_lf = raw_crlf.replace(b'\r\n', b'\n')
    bin_a.write_bytes(raw_crlf)
    bin_b.write_bytes(raw_lf)
    assert onyx_features.sha256_file_norm(bin_a) == hashlib.sha256(raw_crlf).hexdigest()
    assert onyx_features.sha256_file_norm(bin_a) != onyx_features.sha256_file_norm(bin_b)


def test_snapshots_manifest_and_checkpoint_helpers(tmp_path):
    out_dir = tmp_path / 'run_out'
    labels_df = pd.DataFrame([
        {'target_id': '111', 'label': 'CONFIRMED', 'catalog_period': 5.0},
        {'target_id': '222', 'label': 'FALSE POSITIVE', 'catalog_period': 2.5},
    ])
    koi_path = onyx_features.save_koi_catalog_snapshot(labels_df, str(out_dir))
    tm_path = onyx_features.save_targets_manifest([
        {'target_id': '111', 'star_type': 'MARKED', 'split': 'train'},
        {'target_id': '333', 'star_type': 'UNMARKED', 'split': 'control'},
        {'target_id': '444', 'star_type': 'UNMARKED', 'split': 'train'},
    ], str(out_dir))
    assert os.path.isfile(koi_path)
    assert os.path.isfile(tm_path)

    feat_csv = str(out_dir / 'features_demo.csv')
    diag_csv = str(out_dir / 'diagnostics_stars.csv')
    fail_csv = str(out_dir / 'features_demo_failed.csv')
    pd.DataFrame([
        {'target_id': '111', 'match_status': 'MATCHED'},
        {'target_id': '111', 'match_status': 'HARMONIC'},
        {'target_id': '333', 'match_status': 'UNMATCHED'},
    ]).to_csv(feat_csv, index=False, encoding='utf-8')
    pd.DataFrame([
        {'target_id': '111', 'status': 'OK'},
        {'target_id': '333', 'status': 'OK'},
        {'target_id': '444', 'status': 'FAILED: DownloadError'},
    ]).to_csv(diag_csv, index=False, encoding='utf-8')
    pd.DataFrame([
        {'target_id': '444', 'star_type': 'UNMARKED', 'split': 'TRAIN', 'stage': 'download', 'error': 'DownloadError', 'attempts': 3},
    ]).to_csv(fail_csv, index=False, encoding='utf-8')

    ckpt_path, ckpt = onyx_features.write_checkpoint_progress(
        str(out_dir),
        step_stars=3,
        n_processed=2,
        n_failed=1,
        features_csv=feat_csv,
        diag_csv=diag_csv,
        failed_csv=fail_csv,
    )
    assert os.path.isfile(ckpt_path)
    assert ckpt['n_processed'] == 2
    assert ckpt['n_failed'] == 1
    assert ckpt['features_sha256'] == onyx_features.sha256_file_norm(feat_csv)

    counts = onyx_features.compute_extraction_counts(3, feat_csv, diag_csv, fail_csv)
    assert counts == {
        'n_planned': 3,
        'n_processed': 2,
        'n_failed': 1,
        'n_signals': 3,
        'n_matched': 1,
        'n_harmonic': 1,
        'n_unmatched': 1,
    }

    m_path, manifest = onyx_features.write_extraction_manifest(
        str(out_dir),
        pipeline_version='9|quick=0|flatten_days=3|max_signals=4',
        utc_started_at='2026-12-09T15:00:00Z',
        utc_finished_at='2026-12-09T15:05:00Z',
        cli_args=['--output', feat_csv],
        counts=counts,
        candidate_paths=[
            koi_path,
            tm_path,
            feat_csv,
            diag_csv,
            fail_csv,
            str(out_dir / 'features_demo_inverted.csv'),
        ],
    )
    assert os.path.isfile(m_path)
    loaded = json.loads(open(m_path, 'r', encoding='utf-8').read())
    assert loaded == manifest
    required_keys = {
        'pipeline_version',
        'git_commit',
        'git_dirty',
        'utc_started_at',
        'utc_finished_at',
        'cli_args',
        'python_version',
        'package_versions',
        'counts',
        'artifacts_sha256',
    }
    assert set(loaded.keys()) == required_keys
    assert set(loaded['package_versions'].keys()) == {
        'numpy', 'pandas', 'scipy', 'lightkurve', 'astropy', 'scikit-learn', 'lightgbm', 'xgboost'
    }
    assert set(loaded['artifacts_sha256'].keys()) == {
        'koi_catalog_snapshot.csv',
        'targets_manifest.csv',
        'features_demo.csv',
        'diagnostics_stars.csv',
        'features_demo_failed.csv',
    }
    assert loaded['artifacts_sha256']['features_demo.csv'] == onyx_features.sha256_file_norm(feat_csv)


def test_extractor_main_writes_snapshots_checkpoints_and_manifest(extractor, tmp_path, monkeypatch):
    out_dir = tmp_path / 'ext_out'
    out_dir.mkdir(parents=True)
    targets_txt = tmp_path / 'targets.txt'
    targets_txt.write_text('101\n102\n103\n', encoding='utf-8')
    out_csv = out_dir / 'features_demo.csv'

    labels_df = pd.DataFrame([
        {'target_id': '101', 'label': 'CONFIRMED', 'catalog_period': 4.0, 'koi_time0bk': 135.0, 'koi_duration': 3.0},
        {'target_id': '999', 'label': 'CANDIDATE', 'catalog_period': 8.0, 'koi_time0bk': 140.0, 'koi_duration': 2.5},
    ])

    def fake_fetch_labels(mission):
        return labels_df.copy()

    def fake_star_task(starts, *task):
        tid = str(task[0])
        pver = extractor.build_pipeline_version(False, 3.0, 4)
        if tid == '103':
            return 1.0, (None, None, tid, 'DownloadError: No lightcurves found', 0, None)
        st = 'MATCHED' if tid == '101' else 'UNMATCHED'
        lbl = 'CONFIRMED' if tid == '101' else 'UNMATCHED'
        feats = [{
            'signal_id': f'{tid}_0',
            'target_id': tid,
            'signal_index': 0,
            'pipeline_version': pver,
            'mission': 'Kepler',
            'label': lbl,
            'match_status': st,
            'bls_period_d': 4.0,
            'centroid_shift_col_sigma': 0.1,
            'centroid_shift_row_sigma': 0.1,
            'centroid_shift_total_sigma': 0.14,
            'centroid_shift_total_arcsec': 0.5,
        }]
        timings = {
            'dl': 0.1, 'stitch': 0.1, 'bls': 0.2, 'feats': 0.1, 'total': 0.5,
            'n_files': 4, 'n_quarters': 4, 'baseline_d': 350.0,
            'bls_details': [{'iter': 1, 'time': 0.2, 'n_freqs': 100, 'period': 4.0, 'sde': 10.0, 'snr': 12.0}],
            'alias_corrections': 0, 'alias_factors': '',
            'restore_pool_points': 0, 'restored_points': [], 'restore_candidates': [],
            'inverted_features': [],
        }
        return 1.0, (feats, {}, tid, None, 1024, timings)

    class InlineFuture:
        def __init__(self, fn, args):
            self._res = fn(*args)
        def result(self):
            return self._res
        def cancel(self):
            return False

    class InlinePool:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def submit(self, fn, *args):
            return InlineFuture(fn, args)

    monkeypatch.setattr(extractor, 'fetch_labels', fake_fetch_labels)
    monkeypatch.setattr(extractor, 'process_star_task', fake_star_task)
    monkeypatch.setattr(extractor, 'process_single_star', lambda *t: fake_star_task({}, *t)[1])
    monkeypatch.setattr(extractor.concurrent.futures, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(extractor.concurrent.futures, 'wait', lambda fs, **kw: (set(fs), set()))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            '1_data_extractor.py',
            '--targets-file', str(targets_txt),
            '--output', str(out_csv),
            '--workers', '1',
            '--checkpoint-every', '2',
            '--min-free-gb', '0.01',
            '--no-resume',
        ],
    )
    extractor.main()

    koi_snap = out_dir / 'koi_catalog_snapshot.csv'
    tm_csv = out_dir / 'targets_manifest.csv'
    manifest_json = out_dir / 'extraction_manifest.json'
    ckpt_json = out_dir / 'checkpoints' / 'checkpoint_progress.json'

    assert koi_snap.is_file()
    assert tm_csv.is_file()
    assert manifest_json.is_file()
    assert ckpt_json.is_file()

    tm_df = pd.read_csv(tm_csv, dtype=str).fillna('')
    assert list(tm_df['target_id']) == ['101', '102', '103']
    assert list(tm_df['star_type']) == ['MARKED', 'UNMARKED', 'UNMARKED']

    ckpt_data = json.loads(ckpt_json.read_text(encoding='utf-8'))
    assert ckpt_data['checkpoint_stars'] == 2
    assert ckpt_data['n_processed'] == 2
    assert ckpt_data['features_sha256'] is not None

    m_data = json.loads(manifest_json.read_text(encoding='utf-8'))
    assert m_data['counts'] == {
        'n_planned': 3,
        'n_processed': 2,
        'n_failed': 1,
        'n_signals': 2,
        'n_matched': 1,
        'n_harmonic': 0,
        'n_unmatched': 1,
    }
    for fname in ('koi_catalog_snapshot.csv', 'targets_manifest.csv', 'features_demo.csv', 'features_demo_diagnostics.csv', 'features_demo_failed.csv'):
        assert fname in m_data['artifacts_sha256']
        assert m_data['artifacts_sha256'][fname] == onyx_features.sha256_file_norm(out_dir / fname)


def test_demo_pipeline_writes_snapshots_and_manifest(demo, tmp_path, monkeypatch):
    from synth_demo import SHOWCASE, build_workspace
    pver = onyx_features.build_pipeline_version(False, 3.0, 4)
    ws = build_workspace(tmp_path, n_per_group=8, seed=7, with_version=True, version=pver, suffix='')
    out_dir = tmp_path / 'outputs' / 'demo_ws'

    marked_all = ws['groups']['tr_m'] + ws['groups']['ctrl_m']
    unmarked_all = ws['groups']['tr_u'] + ws['groups']['ctrl_u']
    pd.DataFrame([
        {'target_id': sid, 'kepmag': 13.5, 'quarters': 17}
        for sid in marked_all + unmarked_all
    ]).to_csv(tmp_path / 'data' / 'labels' / 'kepler_stellar_cache.csv', index=False)
    unmarked_txt = tmp_path / 'unmarked.txt'
    unmarked_txt.write_text('\n'.join(unmarked_all) + '\n', encoding='utf-8')

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(demo, 'generate_showcase_figure', lambda *a, **kw: (17, 17, 1400.0, 130.0, 1530.0))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            '3_demo_pipeline.py',
            '--marked-stars', str(len(marked_all)),
            '--unmarked-stars', str(len(unmarked_all)),
            '--unmarked-file', str(unmarked_txt),
            '--output-dir', str(out_dir),
            '--showcase-star', SHOWCASE,
            '--min-free-gb', '0.01',
        ],
    )
    demo.main()

    koi_snap = out_dir / 'koi_catalog_snapshot.csv'
    tm_csv = out_dir / 'targets_manifest.csv'
    manifest_json = out_dir / 'extraction_manifest.json'

    assert koi_snap.is_file()
    assert tm_csv.is_file()
    assert manifest_json.is_file()

    tm_df = pd.read_csv(tm_csv, dtype=str)
    assert set(tm_df.columns) >= {'target_id', 'star_type', 'split'}
    assert set(tm_df['star_type']) == {'MARKED', 'UNMARKED'}
    assert set(tm_df['split']) == {'train', 'control'}

    m_data = json.loads(manifest_json.read_text(encoding='utf-8'))
    assert m_data['pipeline_version'] == pver
    assert m_data['counts']['n_planned'] == len(marked_all) + len(unmarked_all)
    assert m_data['counts']['n_processed'] == len(marked_all) + len(unmarked_all)
    assert m_data['counts']['n_failed'] == 0
    for fname in ('koi_catalog_snapshot.csv', 'targets_manifest.csv', 'features_demo.csv', 'diagnostics_stars.csv'):
        assert fname in m_data['artifacts_sha256']
        assert m_data['artifacts_sha256'][fname] == onyx_features.sha256_file_norm(out_dir / fname)


