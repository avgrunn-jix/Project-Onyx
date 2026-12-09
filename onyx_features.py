import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

import pandas as pd

PIPELINE_VERSION = '9'

TEXT_EXTENSIONS = {'.csv', '.json', '.md', '.txt', '.py'}
MANIFEST_PACKAGES = ('numpy', 'pandas', 'scipy', 'lightkurve', 'astropy', 'scikit-learn', 'lightgbm', 'xgboost')

EXCLUDE_COLS = [
    'signal_id',
    'target_id',
    'signal_index',
    'mission',
    'label',
    'match_status',
    'target_bin',
    'koi_fpflag_nt',
    'koi_fpflag_ss',
    'koi_fpflag_co',
    'koi_fpflag_ec',
    'p_candidate',
    'n_signals_star',
    'pipeline_version',
    'bls_epoch',
    'bls_sde_raw',
    'odd_even_sigma',
    'secondary_snr',
    'eb_period_match',
]

COVERAGE_COLS = [
    'baseline_d',
    'n_files',
    'n_quarters',
    'quarters',
    'st_quarters',
    'dataspan',
    'cadence_days',
    'mean_cadence_min',
]


def is_koi_column(col_name):
    s = str(col_name).strip().lower()
    return s.startswith('koi_') or s == 'kepoi_name'


def _to_col_list(df_or_cols):
    if hasattr(df_or_cols, 'columns'):
        return list(df_or_cols.columns)
    return list(df_or_cols)


def compute_feature_columns(df_or_cols, exclude_coverage=False, other_cols=None, extra_exclude=None):
    cols = _to_col_list(df_or_cols)
    excl = set(EXCLUDE_COLS)
    if exclude_coverage:
        excl.update(COVERAGE_COLS)
    if extra_exclude is not None:
        excl.update(extra_exclude)
    other_set = set(_to_col_list(other_cols)) if other_cols is not None else None
    result = []
    for c in cols:
        if c in excl or is_koi_column(c):
            continue
        if other_set is not None and c not in other_set:
            continue
        result.append(c)
    return result


class PipelineVersionError(RuntimeError):
    pass


def build_pipeline_version(quick, flatten_days, max_signals):
    return f"{PIPELINE_VERSION}|quick={int(bool(quick))}|flatten_days={float(flatten_days):g}|max_signals={int(max_signals)}"


def read_pipeline_versions(path):
    header = pd.read_csv(path, nrows=0)
    if 'pipeline_version' not in header.columns:
        return None
    col = pd.read_csv(path, usecols=['pipeline_version'], dtype=str)['pipeline_version']
    return sorted(set(col.dropna().astype(str)))


def check_pipeline_version(path, expected, allow_legacy=False, report_only=False):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    found = read_pipeline_versions(path)
    if found is not None and found == [expected]:
        return None
    if found is None:
        what = 'has no pipeline_version column'
    elif len(found) == 0:
        what = 'has an empty pipeline_version column'
    else:
        what = 'has pipeline_version ' + ', '.join(found)
    msg = f"Features file {path} {what}; current version is {expected}."
    if report_only:
        return msg + ' Report-only mode continues with these files as they are.'
    if allow_legacy:
        return msg + ' Continuing because --allow-legacy is set.'
    raise PipelineVersionError(msg + ' Resuming would mix incompatible rows. Use --no-resume, a different --output, or --allow-legacy.')


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file_norm(path):
    ext = os.path.splitext(str(path))[1].lower()
    h = hashlib.sha256()
    if ext in TEXT_EXTENSIONS:
        with open(path, 'rb') as fp:
            carry = b''
            while True:
                chunk = fp.read(65536)
                if not chunk:
                    if carry:
                        h.update(carry)
                    break
                buf = carry + chunk
                if buf.endswith(b'\r'):
                    carry = b'\r'
                    buf = buf[:-1]
                else:
                    carry = b''
                h.update(buf.replace(b'\r\n', b'\n'))
    else:
        with open(path, 'rb') as fp:
            while True:
                chunk = fp.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def get_git_info(cwd=None):
    repo_dir = cwd if cwd else os.path.dirname(os.path.abspath(__file__))
    commit = 'unknown'
    dirty = False
    try:
        res_c = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo_dir, capture_output=True, text=True, timeout=5)
        if res_c.returncode == 0:
            commit = res_c.stdout.strip()
    except Exception:
        pass
    try:
        res_s = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=repo_dir, capture_output=True, text=True, timeout=5)
        if res_s.returncode == 0:
            dirty = bool(res_s.stdout.strip())
    except Exception:
        pass
    return commit, dirty


def get_package_versions(packages=MANIFEST_PACKAGES):
    versions = {}
    import_map = {'scikit-learn': 'sklearn'}
    for pkg in packages:
        ver = None
        try:
            ver = importlib.metadata.version(pkg)
        except Exception:
            mod_name = import_map.get(pkg, pkg)
            try:
                mod = __import__(mod_name)
                ver = getattr(mod, '__version__', None)
            except Exception:
                ver = None
        versions[pkg] = str(ver) if ver is not None else None
    return versions


def save_koi_catalog_snapshot(labels_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    snap_path = os.path.join(out_dir, 'koi_catalog_snapshot.csv')
    labels_df.to_csv(snap_path, index=False, encoding='utf-8')
    return snap_path


def save_targets_manifest(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, 'targets_manifest.csv')
    df = pd.DataFrame(rows)
    cols = ['target_id', 'star_type', 'split']
    extra = [c for c in df.columns if c not in cols]
    for c in cols:
        if c not in df.columns:
            df[c] = ''
    df[cols + extra].to_csv(manifest_path, index=False, encoding='utf-8')
    return manifest_path


def collect_artifacts_sha256(out_dir, candidate_paths):
    artifacts = {}
    for p in candidate_paths:
        if not p:
            continue
        full_p = p if os.path.isabs(p) or os.path.exists(p) else os.path.join(out_dir, p)
        if os.path.isfile(full_p):
            rel = os.path.relpath(full_p, out_dir).replace('\\', '/')
            artifacts[rel] = sha256_file_norm(full_p)
    return dict(sorted(artifacts.items()))


def compute_extraction_counts(n_planned, features_csv, diag_csv, failed_csv):
    processed = set()
    failed = set()
    if diag_csv and os.path.isfile(diag_csv) and os.path.getsize(diag_csv) > 0:
        try:
            df_d = pd.read_csv(diag_csv, dtype={'target_id': str})
            if 'status' in df_d.columns:
                ok_mask = df_d['status'].astype(str) == 'OK'
                processed.update(df_d.loc[ok_mask, 'target_id'].dropna().astype(str).unique())
                failed.update(df_d.loc[~ok_mask, 'target_id'].dropna().astype(str).unique())
        except Exception:
            pass
    n_signals = 0
    n_matched = 0
    n_harmonic = 0
    n_unmatched = 0
    if features_csv and os.path.isfile(features_csv) and os.path.getsize(features_csv) > 0:
        try:
            df_f = pd.read_csv(features_csv, usecols=lambda c: c in ('target_id', 'match_status'), dtype=str)
            if 'target_id' in df_f.columns:
                processed.update(df_f['target_id'].dropna().astype(str).unique())
            n_signals = int(len(df_f))
            if 'match_status' in df_f.columns:
                vc = df_f['match_status'].fillna('UNMATCHED').astype(str).value_counts()
                n_matched = int(vc.get('MATCHED', 0))
                n_harmonic = int(vc.get('HARMONIC', 0))
                n_unmatched = int(vc.get('UNMATCHED', 0))
            else:
                n_unmatched = n_signals
        except Exception:
            pass
    if failed_csv and os.path.isfile(failed_csv) and os.path.getsize(failed_csv) > 0:
        try:
            df_fl = pd.read_csv(failed_csv, usecols=['target_id'], dtype=str)
            failed = set(df_fl['target_id'].dropna().astype(str).unique())
        except Exception:
            pass
    failed = failed - processed
    return {
        'n_planned': int(n_planned),
        'n_processed': int(len(processed)),
        'n_failed': int(len(failed)),
        'n_signals': int(n_signals),
        'n_matched': int(n_matched),
        'n_harmonic': int(n_harmonic),
        'n_unmatched': int(n_unmatched),
    }


def write_extraction_manifest(out_dir, pipeline_version, utc_started_at, utc_finished_at, cli_args, counts, candidate_paths, git_cwd=None):
    os.makedirs(out_dir, exist_ok=True)
    commit, dirty = get_git_info(cwd=git_cwd)
    manifest = {
        'pipeline_version': str(pipeline_version),
        'git_commit': commit,
        'git_dirty': bool(dirty),
        'utc_started_at': str(utc_started_at),
        'utc_finished_at': str(utc_finished_at),
        'cli_args': list(cli_args),
        'python_version': sys.version.split()[0],
        'package_versions': get_package_versions(),
        'counts': counts,
        'artifacts_sha256': collect_artifacts_sha256(out_dir, candidate_paths),
    }
    manifest_path = os.path.join(out_dir, 'extraction_manifest.json')
    with open(manifest_path, 'w', encoding='utf-8', newline='\n') as fp:
        json.dump(manifest, fp, indent=2, ensure_ascii=False)
        fp.write('\n')
    return manifest_path, manifest


def write_checkpoint_progress(out_dir, step_stars, n_processed, n_failed, features_csv, diag_csv=None, failed_csv=None):
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    feat_sha = sha256_file_norm(features_csv) if (features_csv and os.path.isfile(features_csv)) else None
    diag_sha = sha256_file_norm(diag_csv) if (diag_csv and os.path.isfile(diag_csv)) else None
    fail_sha = sha256_file_norm(failed_csv) if (failed_csv and os.path.isfile(failed_csv)) else None
    payload = {
        'utc_timestamp': utc_now_iso(),
        'checkpoint_stars': int(step_stars),
        'n_processed': int(n_processed),
        'n_failed': int(n_failed),
        'features_csv': os.path.relpath(features_csv, out_dir).replace('\\', '/') if features_csv else None,
        'features_sha256': feat_sha,
        'diagnostics_sha256': diag_sha,
        'failed_sha256': fail_sha,
    }
    ckpt_path = os.path.join(ckpt_dir, 'checkpoint_progress.json')
    with open(ckpt_path, 'w', encoding='utf-8', newline='\n') as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)
        fp.write('\n')
    return ckpt_path, payload
