import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp_common as ec

EXTRACT_MANIFEST = 'extraction_manifest.json'
E1_PROVENANCE = 'e1_provenance.json'
E34_FROZEN = 'e34_frozen.json'
E34_TEST_RUN = 'e34_test_run.json'
TEST_IDS_FILE = 'split_test_ids.csv'
CALIB_IDS_FILE = 'split_calib_ids.csv'
MANIFEST_KEYS = ('pipeline_version', 'git_commit', 'counts', 'artifacts_sha256')


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, msg):
        self.rows.append((status, msg))

    def ok(self, msg):
        self.add('PASS', msg)

    def fail(self, msg):
        self.add('FAIL', msg)

    def warn(self, msg):
        self.add('WARN', msg)

    def failed(self):
        return any(s == 'FAIL' for s, _ in self.rows)

    def n(self, status):
        return sum(1 for s, _ in self.rows if s == status)


def load_json(rep, path):
    path = Path(path)
    if not path.is_file():
        rep.fail(f"missing {path}")
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        rep.fail(f"cannot read {path}: {exc}")
        return None


def check_file(rep, path, recorded, what, missing_is_fail=True):
    path = Path(path)
    if not recorded:
        rep.fail(f"{what}: no recorded sha256")
    elif not path.is_file():
        if missing_is_fail:
            rep.fail(f"{what}: file not found ({path})")
        else:
            rep.warn(f"{what}: file not found, not checked ({path})")
    elif ec.hash_matches(path, recorded):
        rep.ok(f"{what}: sha256 matches")
    else:
        rep.fail(f"{what}: sha256 differs from recorded {str(recorded)[:12]}")


def verify_extract(rep, extract_dir):
    d = Path(extract_dir)
    m = load_json(rep, d / EXTRACT_MANIFEST)
    if m is None:
        return
    missing = [k for k in MANIFEST_KEYS if k not in m]
    if missing:
        rep.fail(f"{EXTRACT_MANIFEST}: missing keys {', '.join(missing)}")
    else:
        rep.ok(f"{EXTRACT_MANIFEST}: pipeline_version={m['pipeline_version']} git_commit={str(m['git_commit'])[:12]}")
    if m.get('git_dirty'):
        rep.warn(f"{EXTRACT_MANIFEST}: extraction ran on a dirty working tree")
    arts = m.get('artifacts_sha256') or {}
    if not arts:
        rep.fail(f"{EXTRACT_MANIFEST}: artifacts_sha256 is empty")
    for rel, sha in sorted(arts.items()):
        check_file(rep, d / rel, sha, f"artifact {rel}")
    c = m.get('counts') or {}
    need = ('n_signals', 'n_matched', 'n_harmonic', 'n_unmatched')
    if all(k in c for k in need):
        if int(c['n_signals']) == int(c['n_matched']) + int(c['n_harmonic']) + int(c['n_unmatched']):
            rep.ok(f"counts: n_signals={c['n_signals']} = MATCHED {c['n_matched']} + HARMONIC {c['n_harmonic']} + UNMATCHED {c['n_unmatched']}")
        else:
            rep.fail('counts: n_signals is not the sum of match statuses')
    else:
        rep.fail('counts: signal counts missing')
    if 'n_planned' in c and 'n_processed' in c and 'n_failed' in c:
        if int(c['n_processed']) + int(c['n_failed']) <= int(c['n_planned']):
            rep.ok(f"counts: planned {c['n_planned']}, processed {c['n_processed']}, failed {c['n_failed']}")
        else:
            rep.fail('counts: processed + failed exceeds planned')


def verify_e12(rep, e12_dir):
    d = Path(e12_dir)
    prov = load_json(rep, d / E1_PROVENANCE)
    if prov is None:
        return None
    outs = prov.get('outputs_sha256') or {}
    if not outs:
        rep.fail(f"{E1_PROVENANCE}: outputs_sha256 is empty")
    for name, sha in sorted(outs.items()):
        check_file(rep, d / name, sha, f"E1 output {name}")
    for rel, info in sorted((prov.get('input_files') or {}).items()):
        check_file(rep, ec.ROOT / rel, info.get('sha256'), f"E1 input {rel}", missing_is_fail=False)
    clusters = (prov.get('ephemeris_clusters') or {}).get('clusters')
    if clusters is None:
        rep.warn(f"{E1_PROVENANCE}: no ephemeris_clusters record (split made before MED-01)")
    else:
        split = [c for c in clusters if len(c.get('parts', [])) != 1]
        if split:
            rep.fail(f"ephemeris clusters split across parts: {len(split)}")
        else:
            rep.ok(f"ephemeris clusters: {len(clusters)}, each inside one part")
    return prov


def verify_e34(rep, e34_dir, e12_dir=None, prov=None):
    d = Path(e34_dir)
    fr = load_json(rep, d / E34_FROZEN)
    if fr is None:
        return
    entries = list((fr.get('variants') or {}).items()) + list((fr.get('baselines') or {}).items())
    if not entries:
        rep.fail(f"{E34_FROZEN}: no models")
    for k, v in entries:
        check_file(rep, d / v.get('model_file', ''), v.get('model_sha256'), f"model {k}")
    if fr.get('calib_predictions_file'):
        check_file(rep, d / fr['calib_predictions_file'], fr.get('calib_predictions_sha256'), fr['calib_predictions_file'])
    here = Path(__file__).resolve().parent
    for name, sha in sorted((fr.get('code_sha256') or {}).items()):
        check_file(rep, here / name, sha, f"code {name}")
    data = fr.get('data') or {}
    if data.get('features_file'):
        check_file(rep, ec.ROOT / data['features_file'], data.get('features_sha256'), 'features_demo.csv', missing_is_fail=False)
    if e12_dir is not None:
        s = Path(e12_dir)
        check_file(rep, s / ec.SPLIT_STARS_FILE, data.get('e1_split_stars_sha256'), f"{ec.SPLIT_STARS_FILE} (frozen)")
        check_file(rep, s / CALIB_IDS_FILE, data.get('split_calib_ids_sha256'), f"{CALIB_IDS_FILE} (frozen)")
        check_file(rep, s / 'e2_best_params.json', data.get('e2_best_params_sha256'), 'e2_best_params.json (frozen)')
    run_path = d / E34_TEST_RUN
    if not run_path.is_file():
        rep.warn(f"{E34_TEST_RUN} not found: test part not revealed yet")
        return
    run = load_json(rep, run_path)
    if run is None:
        return
    if run.get('decision_commit'):
        rep.ok(f"{E34_TEST_RUN}: decision commit {str(run['decision_commit'])[:12]}, rerun={bool(run.get('rerun'))}")
    else:
        rep.fail(f"{E34_TEST_RUN}: no decision_commit")
    if e12_dir is not None:
        check_file(rep, Path(e12_dir) / TEST_IDS_FILE, run.get('split_test_ids_sha256'), f"{TEST_IDS_FILE} (test run)")
    rec = ((prov or {}).get('outputs_sha256') or {}).get(TEST_IDS_FILE)
    if rec and run.get('split_test_ids_sha256'):
        if rec == run['split_test_ids_sha256'] or e12_dir is not None and ec.hash_matches(Path(e12_dir) / TEST_IDS_FILE, rec):
            rep.ok(f"{TEST_IDS_FILE}: E1 provenance and test run agree")
        else:
            rep.fail(f"{TEST_IDS_FILE}: E1 provenance and test run disagree")


def run(extract_dir=None, e12_dir=None, e34_dir=None):
    rep = Report()
    if extract_dir:
        verify_extract(rep, extract_dir)
    prov = verify_e12(rep, e12_dir) if e12_dir else None
    if e34_dir:
        verify_e34(rep, e34_dir, e12_dir, prov)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description='Read-only check of the extraction manifest and the E1-E4 hash chain')
    ap.add_argument('--extract-dir', default=None)
    ap.add_argument('--e12-dir', default=None)
    ap.add_argument('--e34-dir', default=None)
    args = ap.parse_args(argv)
    if not (args.extract_dir or args.e12_dir or args.e34_dir):
        ap.error('give at least one of --extract-dir, --e12-dir, --e34-dir')
    rep = run(args.extract_dir, args.e12_dir, args.e34_dir)
    for status, msg in rep.rows:
        print(f"[{status}] {msg}")
    verdict = 'FAIL' if rep.failed() or not rep.rows else 'PASS'
    print(f"RESULT: {verdict} (pass {rep.n('PASS')}, fail {rep.n('FAIL')}, warn {rep.n('WARN')})")
    return 1 if verdict == 'FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())
