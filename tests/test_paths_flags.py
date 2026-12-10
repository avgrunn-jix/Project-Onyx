import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(ROOT / 'tests'))

import e1_split
import e2_compare
import e2_memory
import e2_validate
import e34_candidates
import e34_freeze
import e34_preproc_check
import e34_test
import exp_common as ec
from test_e1_split import build_run

SCRIPTS = {
    'e1_split': e1_split, 'e2_compare': e2_compare, 'e2_validate': e2_validate, 'e2_memory': e2_memory,
    'e34_preproc_check': e34_preproc_check, 'e34_freeze': e34_freeze, 'e34_candidates': e34_candidates, 'e34_test': e34_test,
}


@pytest.fixture(scope='module')
def run_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp('flags')
    run = build_run(root / 'run')
    moved = root / 'features_elsewhere'
    shutil.copytree(run / ec.FEATURES_SUBDIR, moved)
    return {'root': root, 'run': run, 'moved': moved}


def test_features_dir_default_is_unchanged():
    assert ec.FEATURES_SUBDIR == 'demo_aws_2000'
    assert ec.features_dir('/some/run') == Path('/some/run') / 'demo_aws_2000'
    assert ec.features_dir('/some/run', None) == Path('/some/run') / 'demo_aws_2000'
    assert ec.features_dir('/some/run', '') == Path('/some/run') / 'demo_aws_2000'


def test_features_dir_override_wins():
    assert ec.features_dir('/some/run', '/other/place') == Path('/other/place')


def test_default_paths_are_unchanged():
    assert ec.RUN_DIR == ec.ROOT / 'outputs' / 'demo_aws_2000_cloud'
    assert ec.OUT_DIR == ec.ROOT / 'outputs' / 'experiments' / 'e1_e2'
    assert e2_memory.E3_OUT_DIR == ec.ROOT / 'outputs' / 'experiments' / 'e3_e4'


@pytest.mark.parametrize('name', sorted(SCRIPTS))
def test_help_lists_features_dir(name, capsys):
    with pytest.raises(SystemExit) as exc:
        SCRIPTS[name].main(['--help'])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert '--features-dir' in text
    assert '--out-dir' in text
    assert '--run-dir' in text
    if name not in ('e1_split', 'e2_compare', 'e2_validate'):
        assert '--split-dir' in text


def test_e1_split_runs_on_a_custom_features_dir(run_pair):
    default_out = run_pair['root'] / 'out_default'
    moved_out = run_pair['root'] / 'out_moved'
    e1_split.run(run_pair['run'], default_out, seed=42, identity_check=False)
    e1_split.run(run_pair['run'], moved_out, seed=42, identity_check=False, features_dir=run_pair['moved'])
    for name in [ec.SPLIT_STARS_FILE, 'e1_signal_registry.csv', 'e1_flow_table.md']:
        assert (default_out / name).read_bytes() == (moved_out / name).read_bytes()


def test_e1_split_custom_features_dir_ignores_missing_subdir(run_pair):
    run = run_pair['root'] / 'run_nosub'
    run.mkdir()
    shutil.copy(run_pair['run'] / 'run_commit.txt', run / 'run_commit.txt')
    shutil.copy(run_pair['run'] / 'versions.txt', run / 'versions.txt')
    out = run_pair['root'] / 'out_nosub'
    e1_split.main(['--run-dir', str(run), '--out-dir', str(out), '--features-dir', str(run_pair['moved']), '--no-identity-check'])
    assert (out / ec.SPLIT_STARS_FILE).exists()
    prov = json.loads((out / 'e1_provenance.json').read_text(encoding='utf-8'))
    assert prov['run_commit'] == 'abc'


def test_e1_split_default_still_needs_the_subdir(run_pair):
    run = run_pair['root'] / 'run_nosub2'
    run.mkdir()
    with pytest.raises(FileNotFoundError):
        e1_split.run(run, run_pair['root'] / 'out_nosub2', identity_check=False)


def write_manifest(folder, features_dir, **override):
    f = ec.read_features(features_dir / 'features_demo.csv')
    ms = f['match_status'].value_counts().to_dict()
    diag = pd.read_csv(features_dir / 'diagnostics_stars.csv')
    failed = pd.read_csv(features_dir / 'features_demo_failed.csv')
    manifest = {
        'pipeline_version': 'x', 'git_commit': 'abc',
        'counts': {'n_planned': len(diag), 'n_failed': len(failed), 'n_signals': len(f), 'n_matched': ms.get('MATCHED', 0), 'n_harmonic': ms.get('HARMONIC', 0), 'n_unmatched': ms.get('UNMATCHED', 0)},
        'artifacts_sha256': {n: ec.sha256_file_norm(features_dir / n) for n in ['features_demo.csv', 'diagnostics_stars.csv']},
    }
    manifest.update(override)
    (folder / 'extraction_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


def clone_run(run_pair, name):
    run = run_pair['root'] / name
    shutil.copytree(run_pair['run'], run)
    return run


def test_identity_check_reads_expectations_from_the_run_manifest(run_pair):
    run = clone_run(run_pair, 'run_ident_ok')
    write_manifest(run / ec.FEATURES_SUBDIR, run / ec.FEATURES_SUBDIR)
    e1_split.check_identity(run)
    e1_split.check_identity(run, expected_commit='abc')


def test_identity_check_manifest_next_to_a_custom_features_dir(run_pair):
    run = clone_run(run_pair, 'run_ident_custom')
    moved = run_pair['root'] / 'moved_ident'
    shutil.copytree(run / ec.FEATURES_SUBDIR, moved)
    shutil.rmtree(run / ec.FEATURES_SUBDIR)
    write_manifest(moved, moved)
    e1_split.check_identity(run, features_dir=moved)


def test_identity_check_detects_changed_artifact(run_pair):
    run = clone_run(run_pair, 'run_ident_bad_hash')
    fd = run / ec.FEATURES_SUBDIR
    write_manifest(fd, fd)
    with open(fd / 'diagnostics_stars.csv', 'a', encoding='utf-8') as fh:
        fh.write('9999,x\n')
    with pytest.raises(SystemExit) as exc:
        e1_split.check_identity(run)
    assert 'diagnostics_stars.csv' in str(exc.value)


def test_identity_check_detects_wrong_counts_and_commit(run_pair):
    run = clone_run(run_pair, 'run_ident_bad_counts')
    fd = run / ec.FEATURES_SUBDIR
    write_manifest(fd, fd, git_commit='other')
    with pytest.raises(SystemExit) as exc:
        e1_split.check_identity(run)
    assert 'run commit' in str(exc.value)
    write_manifest(fd, fd)
    manifest = json.loads((fd / 'extraction_manifest.json').read_text(encoding='utf-8'))
    manifest['counts']['n_signals'] += 1
    (fd / 'extraction_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        e1_split.check_identity(run)
    assert 'rows' in str(exc.value)


def test_identity_check_expected_commit_flag_overrides(run_pair):
    run = clone_run(run_pair, 'run_ident_flag')
    write_manifest(run / ec.FEATURES_SUBDIR, run / ec.FEATURES_SUBDIR)
    with pytest.raises(SystemExit) as exc:
        e1_split.check_identity(run, expected_commit='zzz')
    assert 'run commit' in str(exc.value)


def test_identity_check_without_manifest_keeps_the_legacy_constants(run_pair):
    with pytest.raises(SystemExit) as exc:
        e1_split.check_identity(run_pair['run'])
    assert 'Run identity check failed' in str(exc.value)
    assert e1_split.EXPECTED_RUN_COMMIT == 'b1f1130fceb9dc252a55c760a286e71cc52606cc'
    assert e1_split.EXPECTED['pipeline_version'] == '8|quick=0|flatten_days=3|max_signals=4'


def test_no_identity_check_flag_still_exists(run_pair):
    out = run_pair['root'] / 'out_flag'
    e1_split.main(['--run-dir', str(run_pair['run']), '--out-dir', str(out), '--no-identity-check'])
    assert (out / ec.SPLIT_STARS_FILE).exists()


def test_e2_memory_defaults_are_unchanged(monkeypatch):
    seen = {}
    monkeypatch.setattr(e2_memory, 'worker', lambda family, params, run_dir, split_dir, features_dir=None: seen.update(family=family, params=params, run_dir=run_dir, split_dir=split_dir, features_dir=features_dir))
    e2_memory.main(['--worker', 'xgb'])
    assert seen == {'family': 'xgb', 'params': str(ec.OUT_DIR / 'e2_best_params.json'), 'run_dir': str(ec.RUN_DIR), 'split_dir': str(ec.OUT_DIR), 'features_dir': None}


def test_e2_memory_worker_receives_custom_dirs(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(e2_memory, 'worker', lambda family, params, run_dir, split_dir, features_dir=None: seen.update(params=params, run_dir=run_dir, split_dir=split_dir, features_dir=features_dir))
    e2_memory.main(['--worker', 'xgb', '--run-dir', str(tmp_path / 'r'), '--split-dir', str(tmp_path / 's'), '--features-dir', str(tmp_path / 'f')])
    assert seen == {'params': str(tmp_path / 's' / 'e2_best_params.json'), 'run_dir': str(tmp_path / 'r'), 'split_dir': str(tmp_path / 's'), 'features_dir': str(tmp_path / 'f')}


def test_e2_memory_explicit_params_beat_the_split_dir(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(e2_memory, 'worker', lambda family, params, run_dir, split_dir, features_dir=None: seen.update(params=params))
    e2_memory.main(['--worker', 'xgb', '--split-dir', str(tmp_path / 's'), '--params', str(tmp_path / 'p.json')])
    assert seen['params'] == str(tmp_path / 'p.json')


def test_e2_memory_worker_command_carries_the_dirs(monkeypatch, tmp_path):
    captured = {}

    class Done:
        stdout = 'RESULT {"family": "xgb"}\n'
        stderr = ''

    def fake_run(cmd, **kw):
        captured['cmd'] = cmd
        return Done()

    monkeypatch.setattr(e2_memory.subprocess, 'run', fake_run)
    e2_memory.run_worker('xgb', tmp_path / 'p.json', tmp_path / 'r', tmp_path / 's', tmp_path / 'f')
    cmd = captured['cmd']
    for flag, value in [('--run-dir', tmp_path / 'r'), ('--split-dir', tmp_path / 's'), ('--features-dir', tmp_path / 'f'), ('--params', tmp_path / 'p.json')]:
        assert cmd[cmd.index(flag) + 1] == str(value)
    captured.clear()
    e2_memory.run_worker('xgb', tmp_path / 'p.json', tmp_path / 'r', tmp_path / 's')
    assert '--features-dir' not in captured['cmd']


def tree_snapshot(folder):
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_mtime_ns) for p in folder.rglob('*') if p.is_file())


def test_e2_memory_writes_only_to_out_dir(monkeypatch, tmp_path):
    import e2_compare as e2
    params = tmp_path / 'split' / 'e2_best_params.json'
    params.parent.mkdir()
    params.write_text('{}', encoding='utf-8')
    calls = []

    def fake_worker(family, params_path, run_dir, split_dir, features_dir=None):
        calls.append((family, params_path, run_dir, split_dir, features_dir))
        return {'family': family, 'peak_mb': 100.0, 'increment_mb': 10.0, 'rss_before_mb': 90.0, 'method': 'опрос rss', 'n_signals': 5, 'n_features': 3}

    monkeypatch.setattr(e2_memory, 'run_worker', fake_worker)
    before = [tree_snapshot(ec.OUT_DIR), tree_snapshot(e2_memory.E3_OUT_DIR)]
    out = tmp_path / 'out'
    e2_memory.main(['--run-dir', str(tmp_path / 'r'), '--split-dir', str(tmp_path / 'split'), '--features-dir', str(tmp_path / 'f'), '--out-dir', str(out), '--repeats', '1'])
    assert sorted(p.name for p in out.iterdir()) == ['table2_memory.csv', 'table2_memory.md']
    assert [tree_snapshot(ec.OUT_DIR), tree_snapshot(e2_memory.E3_OUT_DIR)] == before
    assert len(calls) == len(e2.FAMILIES)
    assert all(c[1] == str(params) and c[2] == str(tmp_path / 'r') and c[3] == str(tmp_path / 'split') and c[4] == str(tmp_path / 'f') for c in calls)


def test_scripts_use_default_dirs_only_as_argparse_defaults():
    pattern = re.compile(r'\b(ec\.OUT_DIR|ec\.RUN_DIR|E3_OUT_DIR)\b')
    for name in SCRIPTS:
        text = (ROOT / 'experiments' / (name + '.py')).read_text(encoding='utf-8')
        for line in text.splitlines():
            if pattern.search(line):
                assert 'add_argument(' in line or re.match(r'\s*E3_OUT_DIR\s*=', line), f"{name}: {line.strip()}"


def test_load_labeled_part_uses_custom_features_dir(run_pair):
    out = run_pair['root'] / 'out_load'
    e1_split.run(run_pair['run'], out, seed=42, identity_check=False)
    a, cols_a = e2_compare.load_labeled_part(out, run_pair['run'], ec.PART_TRAIN)
    b, cols_b = e2_compare.load_labeled_part(out, run_pair['root'] / 'nonexistent_run', ec.PART_TRAIN, run_pair['moved'])
    assert cols_a == cols_b
    assert a['signal_id'].tolist() == b['signal_id'].tolist()
