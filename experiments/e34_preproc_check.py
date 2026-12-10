import argparse
import json
import os
import sys
import warnings
from pathlib import Path

for _v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_compare as e2
import e34_common as cm
import exp_common as ec

E3_OUT_DIR = ec.ROOT / 'outputs' / 'experiments' / 'e3_e4'
VARIANTS = ['a', 'b', 'c', 'd']
NAMES = {
    'a': '(а) текущая: медиана, log1p(max(x, 0)), RobustScaler',
    'b': '(б) медиана, sign(x)·log1p(abs(x)), StandardScaler',
    'c': '(в) медиана, StandardScaler (без логарифма)',
    'd': '(г) без преобразований (пропуски передаются XGBoost как есть)',
}
REF_SELECTED = f"{cm.SELECTED_FAMILY}_e2"
REF_NAME = f"Справочно: одиночная модель {cm.SELECTED_FAMILY_NAME} из E2, выбранное семейство (e2_oof_predictions.csv)"
METRICS = ['roc_auc', 'ap', 'brier', 'risk@0.50', 'risk@0.70', 'risk@0.90', 'aurc']
METRIC_LABELS = {'roc_auc': 'ROC-AUC', 'ap': 'AP', 'brier': 'Brier', 'risk@0.50': 'Risk@50%', 'risk@0.70': 'Risk@70%', 'risk@0.90': 'Risk@90%', 'aurc': 'AURC'}


def current_log1p(X):
    return np.log1p(np.maximum(X, 0))


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def identity(X):
    return X


def preprocessor(variant):
    if variant == 'a':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('log1p', FunctionTransformer(current_log1p)), ('scaler', RobustScaler())])
    if variant == 'b':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('slog1p', FunctionTransformer(signed_log1p)), ('scaler', StandardScaler())])
    if variant == 'c':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    if variant == 'd':
        return FunctionTransformer(identity)
    raise ValueError(variant)


class VariantEnsemble:
    def __init__(self, variant, seed):
        self.variant = variant
        self.seed = seed

    def fit(self, X, y, groups):
        demo = ec.load_demo_module()
        self.pipe = preprocessor(self.variant)
        Xs = self.pipe.fit_transform(X)
        self.n_models = min(20, max(5, len(y) * 2))
        self.models = demo.fit_bootstrap_ensemble(Xs, np.asarray(y).astype(int), np.asarray(groups).astype(str), self.seed, self.n_models)
        return self

    def predict_all(self, X):
        Xs = self.pipe.transform(X)
        preds = np.array([m.predict_proba(Xs)[:, 1] for m in self.models])
        return preds.mean(axis=0), preds.std(axis=0)


def outer_task(variant, seed, fold, tr, te, X, y, groups):
    warnings.filterwarnings('ignore')
    model = VariantEnsemble(variant, seed).fit(X[tr], y[tr], groups[tr])
    p, s = model.predict_all(X[te])
    return {'variant': variant, 'seed': seed, 'fold': fold, 'test_idx': [int(i) for i in te], 'p': [float(v) for v in p], 's': [float(v) for v in s], 'n_models': model.n_models}


def run_outer(X, y, groups, workers):
    from joblib import Parallel, delayed
    jobs = []
    for seed in e2.REPEAT_SEEDS:
        for fold, (tr, te) in enumerate(e2.group_splits(y, groups, e2.OUTER_SPLITS, seed)):
            for v in VARIANTS:
                jobs.append((v, seed, fold, tr, te))
    return Parallel(n_jobs=workers, backend='loky', verbose=5)(delayed(outer_task)(v, s, k, tr, te, X, y, groups) for v, s, k, tr, te in jobs)


def collect(results, n):
    p = {v: {s: np.full(n, np.nan) for s in e2.REPEAT_SEEDS} for v in VARIANTS}
    for r in results:
        p[r['variant']][r['seed']][np.asarray(r['test_idx'])] = r['p']
    return p


def copy_matches_pipeline(X):
    demo = ec.load_demo_module()
    a = preprocessor('a').fit(X).transform(X)
    b = demo.get_ml_pipeline().fit(X).transform(X)
    return bool(np.allclose(a, b, rtol=0, atol=0, equal_nan=True))


def e2_reference(out_dir, df):
    oof = pd.read_csv(Path(out_dir) / 'e2_oof_predictions.csv', dtype={'signal_id': str, 'target_id': str})
    res = {}
    for fam in ['xgb_ens', cm.SELECTED_FAMILY]:
        sub = oof[oof['model'] == fam].set_index('signal_id').loc[df['signal_id'].values]
        res[fam] = {s: sub[f"p_seed{s}"].values.astype(float) for s in e2.REPEAT_SEEDS}
    return res


def negative_share_table(df, cols):
    rows = []
    for c in cols:
        v = df[c].values.astype(float)
        fin = np.isfinite(v)
        n = int(fin.sum())
        neg = int(np.sum(v[fin] < 0))
        zero = int(np.sum(v[fin] == 0))
        rows.append({'Признак': c, 'Сигналов с значением': n, 'Отрицательных': neg, 'Доля отрицательных': ec.fmt_num(neg / n, 3) if n else 'н/д',
                     'Нулей': zero, 'Пропусков': int(len(v) - n), 'Минимум': ec.fmt_num(float(np.nanmin(v)), 3) if n else 'н/д'})
    t = pd.DataFrame(rows)
    order = np.argsort(-np.array([r['Отрицательных'] / max(1, r['Сигналов с значением']) for r in rows]), kind='stable')
    return t.iloc[order].reset_index(drop=True)


def conclusion(point, draws):
    parts = []
    for k in ['b', 'c', 'd']:
        lo, hi = ec.percentile_ci(draws[k]['roc_auc'] - draws['a']['roc_auc'])
        parts.append(f"{NAMES[k].split(' ')[0]}: ΔROC-AUC {ec.fmt_num(point[k]['roc_auc'] - point['a']['roc_auc'])} ({ec.fmt_num(lo)}; {ec.fmt_num(hi)}), интервал {'включает' if lo <= 0 <= hi else 'не включает'} 0")
    lo, hi = ec.percentile_ci(draws[REF_SELECTED]['roc_auc'] - draws['a']['roc_auc'])
    best = max(['b', 'c', 'd'], key=lambda k: point[k]['roc_auc'])
    lo2, hi2 = ec.percentile_ci(draws[REF_SELECTED]['roc_auc'] - draws[best]['roc_auc'])
    return ('Разности с текущей предобработкой: ' + '; '.join(parts) + '. '
            f"Разность одиночной модели {cm.SELECTED_FAMILY_NAME} из E2 с вариантом (а): ΔROC-AUC {ec.fmt_num(point[REF_SELECTED]['roc_auc'] - point['a']['roc_auc'])} ({ec.fmt_num(lo)}; {ec.fmt_num(hi)}); "
            f"с лучшим из вариантов (б)–(г), {NAMES[best].split(' ')[0]}: {ec.fmt_num(point[REF_SELECTED]['roc_auc'] - point[best]['roc_auc'])} ({ec.fmt_num(lo2)}; {ec.fmt_num(hi2)}). "
            + (f"Смена предобработки ансамбля сдвигает ROC-AUC меньше чем на 0,005, а разрыв с одиночной моделью {cm.SELECTED_FAMILY_NAME} сохраняется и с лучшим вариантом: обнуление отрицательных значений этот разрыв не объясняет.\n"
               if max(abs(point[k]['roc_auc'] - point['a']['roc_auc']) for k in ['b', 'c', 'd']) < 0.005 and lo2 > 0 else 'Вывод о причине разрыва по этим данным не делается.\n'))


def build_report(df, cols, avg, draws, point, copy_ok, e2_match, n_models, workers):
    y = df['y'].values
    lines = [ec.heading(1, 'Проверка предобработки текущего ансамбля XGBoost')]
    lines.append(f"Данные: только обучающая часть — {len(df)} размеченных сигналов на {df['target_id'].nunique()} звёздах (CONFIRMED {int(y.sum())}, FALSE POSITIVE {int(len(y) - y.sum())}), {len(cols)} признаков compute_feature_columns(df, exclude_coverage=True). Валидационная, калибровочная и тестовая части не открывались. Протокол — как в E2: внешняя StratifiedGroupKFold(5) по звёздам, 5 повторов (seed 42–46), одни и те же разбиения для всех вариантов. Модели и их число одинаковы во всех вариантах: fit_bootstrap_ensemble из 3_demo_pipeline.py ({n_models} моделей XGBoost, n_estimators=60, max_depth=4, learning_rate=0.08, scale_pos_weight = отношение классов, бутстреп по звёздам, seed повтора); меняется только предобработка. Подбора гиперпараметров у ансамбля нет, поэтому внутренний цикл вложенной проверки пуст.\n\n")
    lines.append(f"Точечная оценка — метрика по предсказаниям, усреднённым по 5 повторам; в скобках 95% бутстреп-интервал по звёздам (1000 повторов). Разности с вариантом (а) — парный бутстреп: одни и те же выборки звёзд для обоих вариантов. Охват C: принимаются ceil(C·n) сигналов с наибольшей max(p, 1−p), класс по порогу 0,5.\n\n")
    lines.append(f"Предобработка (а) переписана в experiments/e34_preproc_check.py точной копией get_ml_pipeline из 3_demo_pipeline.py (SimpleImputer(median) → FunctionTransformer(log1p(max(x, 0))) → RobustScaler); совпадение преобразованных матриц на обучающей части с get_ml_pipeline побитово: {'да' if copy_ok else 'НЕТ'}. Внекорзинные предсказания варианта (а) совпадают с предсказаниями ансамбля в e2_oof_predictions.csv (все 5 повторов, максимум |разности| {ec.fmt_num(e2_match, 2) if e2_match >= 1e-6 else '< 10⁻⁶'}).\n\n")
    keys = VARIANTS + [REF_SELECTED]
    names = dict(NAMES, **{REF_SELECTED: REF_NAME})
    rows = []
    for k in keys:
        row = {'Вариант': names[k]}
        for m in METRICS:
            row[METRIC_LABELS[m]] = ec.fmt_ci(point[k][m], ec.percentile_ci(draws[k][m]))
        rows.append(row)
    lines.append(ec.heading(2, 'Метрики'))
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\n' + ec.heading(2, 'Разности с вариантом (а)'))
    rows = []
    for k in keys[1:]:
        row = {'Вариант': names[k]}
        for m in METRICS:
            d = draws[k][m] - draws['a'][m]
            row['Δ' + METRIC_LABELS[m]] = ec.fmt_ci(point[k][m] - point['a'][m], ec.percentile_ci(d))
        rows.append(row)
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append("\nДля ROC-AUC и AP положительная разность — улучшение относительно (а); для Brier, Risk и AURC улучшение — отрицательная разность.\n")
    lines.append('\n' + ec.heading(2, 'Расхождение вариантов (б)–(г) между собой'))
    rows = []
    for x, z in [('b', 'c'), ('c', 'd'), ('b', 'd')]:
        rows.append({'Пара': f"{NAMES[x].split(' ')[0]} и {NAMES[z].split(' ')[0]}", 'Наибольшая абсолютная разность p':ec.fmt_num(float(np.max(np.abs(avg[x] - avg[z]))), 4),
                     'Сигналов с разным классом при 0,5': int(np.sum((avg[x] >= 0.5) != (avg[z] >= 0.5)))})
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append("\nДеревья решений инвариантны к строго монотонным преобразованиям отдельных признаков, поэтому варианты (б) и (в) должны давать почти те же разбиения; различия возможны из-за квантильной гистограммы XGBoost (tree_method='hist') и обработки пропусков: в (г) пропуски не заменяются медианой, а идут по направлению по умолчанию XGBoost. Вариант (а) отличается по существу: log1p(max(x, 0)) переводит все отрицательные значения в 0, и деревья перестают различать отрицательные значения между собой.\n")
    lines.append('\n' + ec.heading(2, 'Вывод по данным'))
    lines.append(conclusion(point, draws))
    lines.append('\n' + ec.heading(2, 'Доля отрицательных значений признаков среди размеченных сигналов обучающей части'))
    lines.append(ec.md_table(negative_share_table(df, cols)))
    lines.append(f"\nСтроки упорядочены по доле отрицательных. Пропуски не учитываются в доле. Признаки с долей больше 0 — те, на которых предобработка (а) теряет информацию.\n")
    lines.append(f"\nЗапуск: joblib, {workers} процесса, по одному потоку BLAS/OpenMP. Версии: {json.dumps(ec.package_versions(), ensure_ascii=False)}.\n")
    return ''.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Preprocessing check of the current XGBoost ensemble on the training part')
    ap.add_argument('--run-dir', default=str(ec.RUN_DIR))
    ap.add_argument('--split-dir', default=str(ec.OUT_DIR))
    ec.add_features_dir_arg(ap)
    ap.add_argument('--out-dir', default=str(E3_OUT_DIR))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--n-boot', type=int, default=e2.N_BOOT)
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, cols = e2.load_labeled_part(args.split_dir, args.run_dir, ec.PART_TRAIN, args.features_dir)
    X = df[cols].values.astype(float)
    y = df['y'].values.astype(int)
    groups = df['target_id'].astype(str).values
    copy_ok = copy_matches_pipeline(X)
    results = run_outer(X, y, groups, args.workers)
    p = collect(results, len(y))
    for v in VARIANTS:
        for s in e2.REPEAT_SEEDS:
            if np.isnan(p[v][s]).any():
                raise SystemExit(f"missing predictions for {v} seed {s}")
    ref = e2_reference(args.split_dir, df)
    e2_match = max(float(np.max(np.abs(p['a'][s] - ref['xgb_ens'][s]))) for s in e2.REPEAT_SEEDS)
    avg = {v: np.mean([p[v][s] for s in e2.REPEAT_SEEDS], axis=0) for v in VARIANTS}
    avg[REF_SELECTED] = np.mean([ref[cm.SELECTED_FAMILY][s] for s in e2.REPEAT_SEEDS], axis=0)
    tb = np.arange(len(y))
    point = {k: ec.all_metrics(y, avg[k], tb) for k in avg}
    draws = ec.bootstrap_metrics(y, {k: [avg[k]] for k in avg}, groups, n_boot=args.n_boot, seed=ec.SEED)
    rows = []
    for i in range(len(y)):
        row = {'signal_id': df['signal_id'].iat[i], 'target_id': groups[i], 'y': int(y[i])}
        for v in VARIANTS:
            for s in e2.REPEAT_SEEDS:
                row[f"p_{v}_seed{s}"] = p[v][s][i]
            row[f"p_{v}_avg"] = avg[v][i]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / 'preproc_check_oof.csv', index=False, encoding='utf-8', lineterminator='\n', float_format='%.10g')
    summary = {'n_signals': int(len(y)), 'n_stars': int(len(set(groups))), 'copy_matches_get_ml_pipeline': copy_ok, 'max_abs_diff_variant_a_vs_e2_oof': e2_match,
               'point': point, 'paired_diff_ci_vs_a': {k: {m: ec.percentile_ci(draws[k][m] - draws['a'][m]) for m in METRICS} for k in avg if k != 'a'},
               'ci': {k: {m: ec.percentile_ci(draws[k][m]) for m in METRICS} for k in avg}}
    ec.write_json(out / 'preproc_check.json', summary)
    n_models = results[0]['n_models']
    ec.write_text(out / 'preproc_check.md', build_report(df, cols, avg, draws, point, copy_ok, e2_match, n_models, args.workers))
    print('copy_ok', copy_ok, 'e2 match', e2_match, flush=True)
    for k in avg:
        print(k, {m: round(point[k][m], 4) for m in METRICS}, flush=True)


if __name__ == '__main__':
    main()
