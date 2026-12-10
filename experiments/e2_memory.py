import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

for _v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp_common as ec

E3_OUT_DIR = ec.ROOT / 'outputs' / 'experiments' / 'e3_e4'
REPEATS = 3
MB = 2 ** 20


class RssSampler:
    def __init__(self, proc, interval=0.001):
        self.proc = proc
        self.interval = interval
        self.max_rss = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.max_rss = max(self.max_rss, self.proc.memory_info().rss)
            self.samples += 1
            time.sleep(self.interval)

    def __enter__(self):
        self.max_rss = self.proc.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.max_rss = max(self.max_rss, self.proc.memory_info().rss)
        return False


def peak_value(mem):
    return getattr(mem, 'peak_wset', None)


def measure_peak(fit, proc):
    gc.collect()
    before = proc.memory_info()
    peak_before = peak_value(before)
    with RssSampler(proc) as sampler:
        fit()
    after = proc.memory_info()
    peak_after = peak_value(after)
    if peak_after is not None and peak_after > peak_before:
        peak, method = peak_after, 'peak_wset'
    else:
        peak, method = sampler.max_rss, 'опрос rss'
    return {'rss_before_mb': before.rss / MB, 'peak_mb': peak / MB, 'increment_mb': (peak - before.rss) / MB, 'method': method, 'samples': sampler.samples}


def worker(family, params_path, run_dir, split_dir, features_dir=None):
    import psutil
    from threadpoolctl import threadpool_limits
    import lightgbm
    import xgboost
    import e2_compare as e2
    ec.load_demo_module()
    params = json.loads(Path(params_path).read_text(encoding='utf-8'))['params'][family]
    df, cols = e2.load_labeled_part(split_dir, run_dir, ec.PART_TRAIN, features_dir)
    X = df[cols].values.astype(float)
    y = df['y'].values.astype(int)
    groups = df['target_id'].astype(str).values
    proc = psutil.Process()
    holder = {}

    def fit():
        holder['m'] = e2.fit_model(family, params, X, y, groups, ec.SEED)

    with threadpool_limits(limits=1):
        rec = measure_peak(fit, proc)
    rec.update({'family': family, 'n_signals': int(len(y)), 'n_features': int(len(cols))})
    print('RESULT ' + json.dumps(rec), flush=True)


def run_worker(family, params_path, run_dir, split_dir, features_dir=None):
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    out = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', family, '--params', str(params_path), '--run-dir', str(run_dir), '--split-dir', str(split_dir)] + (['--features-dir', str(features_dir)] if features_dir else []), capture_output=True, text=True, encoding='utf-8', env=env, timeout=1800)
    for line in out.stdout.splitlines():
        if line.startswith('RESULT '):
            return json.loads(line[len('RESULT '):])
    raise RuntimeError(f"worker {family} failed: {out.stderr[-2000:]}")


def summarize(records):
    import e2_compare as e2
    rows = []
    for f in e2.FAMILIES:
        rs = [r for r in records if r['family'] == f]
        peak = np.array([r['peak_mb'] for r in rs])
        inc = np.array([r['increment_mb'] for r in rs])
        base = np.array([r['rss_before_mb'] for r in rs])
        rows.append({'Алгоритм': e2.NAMES[f], 'Пиковая RSS, МБ (мин–макс)': f"{ec.fmt_num(float(np.median(peak)), 1)} ({ec.fmt_num(float(peak.min()), 1)}–{ec.fmt_num(float(peak.max()), 1)})",
                     'Прирост к RSS до обучения, МБ (мин–макс)': f"{ec.fmt_num(float(np.median(inc)), 1)} ({ec.fmt_num(float(inc.min()), 1)}–{ec.fmt_num(float(inc.max()), 1)})",
                     'RSS до обучения, МБ': ec.fmt_num(float(np.median(base)), 1), 'Способ': ', '.join(sorted(set(r['method'] for r in rs)))})
    return pd.DataFrame(rows)


def table_md(records, params_path, params_sha):
    import e2_compare as e2
    n = records[0]['n_signals']
    lines = [ec.heading(1, 'Таблица 2 (дополнение). Пиковая память при обучении')]
    lines.append(f"Каждое из семи семейств E2 обучено на всей обучающей части ({n} сигналов, {records[0]['n_features']} признаков) с итоговыми гиперпараметрами из {Path(params_path).name} (sha256 `{params_sha}`) и предобработкой, как в E2 (функция e2_compare.fit_model, seed 42). Один поток: OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS = 1, threadpool_limits(1), n_jobs = 1. Каждое измерение — отдельный процесс Python (чтобы пик одного обучения не маскировал другое), до замера в процесс загружены все библиотеки и данные; {REPEATS} повтора, в таблице медиана, в скобках минимум и максимум.\n\n")
    lines.append(ec.md_table(summarize(records)))
    lines.append("\nПиковая RSS — наибольший объём рабочего набора процесса за время обучения (на Windows — счётчик peak_wset из psutil, если обучение подняло пик процесса; иначе максимум опроса rss раз в 1 мс в отдельном потоке). Прирост — пиковая RSS минус RSS непосредственно перед обучением; он показывает, сколько памяти добавляет само обучение. Абсолютная величина включает интерпретатор, библиотеки (numpy, pandas, scikit-learn, xgboost, lightgbm и модуль 3_demo_pipeline.py с его зависимостями) и данные, одинаковые для всех строк. Для SVM в обучение входит калибровка CalibratedClassifierCV по 3 фолдам по звёздам, как в E2; для ансамбля XGBoost — 20 моделей fit_bootstrap_ensemble.\n")
    lines.append(f"\nРешение E2 и файлы E2 (table2.md, e2_summary.json и др.) не менялись; эта таблица дополняет столбец «Память, МБ» таблицы 2, где из-за отсутствия psutil стояло «н/д».\n")
    lines.append(f"\nВерсии: {json.dumps(ec.package_versions(), ensure_ascii=False)}.\n")
    return ''.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Peak memory of fitting each E2 model family on the training part')
    ap.add_argument('--worker', default=None)
    ap.add_argument('--run-dir', default=str(ec.RUN_DIR))
    ap.add_argument('--split-dir', default=str(ec.OUT_DIR))
    ec.add_features_dir_arg(ap)
    ap.add_argument('--params', default=None, help='default is <split-dir>/e2_best_params.json')
    ap.add_argument('--out-dir', default=str(E3_OUT_DIR))
    ap.add_argument('--repeats', type=int, default=REPEATS)
    args = ap.parse_args(argv)
    if args.params is None:
        args.params = str(Path(args.split_dir) / 'e2_best_params.json')
    if args.worker:
        worker(args.worker, args.params, args.run_dir, args.split_dir, args.features_dir)
        return
    import e2_compare as e2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for rep in range(args.repeats):
        for f in e2.FAMILIES:
            rec = run_worker(f, args.params, args.run_dir, args.split_dir, args.features_dir)
            rec['repeat'] = rep
            records.append(rec)
            print(f"{f} repeat {rep}: peak {rec['peak_mb']:.1f} MB, increment {rec['increment_mb']:.1f} MB ({rec['method']})", flush=True)
    pd.DataFrame(records).to_csv(out / 'table2_memory.csv', index=False, encoding='utf-8', lineterminator='\n', float_format='%.6g')
    ec.write_text(out / 'table2_memory.md', table_md(records, args.params, ec.sha256_file(args.params)))


if __name__ == '__main__':
    main()
