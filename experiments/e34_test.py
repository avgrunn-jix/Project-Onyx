import argparse
import json
import math
import os
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

for _v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e34_common as cm
import e34_freeze
import exp_common as ec
from onyx_report import PERIOD_BINS, reliability_table, wilson_interval

TEST_IDS_FILE = 'split_test_ids.csv'
RUN_MARKER = 'e34_test_run.json'
RERUN_LABEL = 'повторно, после просмотра теста'
FLAG_COLS = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
FLAG_GROUPS = ['только ss', 'только co', 'только ec', 'только nt', 'несколько флагов', 'без флагов']
FLAG_VARIANTS = ['A0', 'A5', 'A7']
TRANSIT_BINS = [(3, 9), (10, 29), (30, None)]
MIN_GROUP = 20
MIN_SHARE_GROUP = 5
BASELINE_ORDER = ['majority', 'single_feature', 'lr4', 'xgb_ens', 'single_selected']
GUARD_CODE_FILES = ['e34_common.py', 'e34_test.py']


class GuardError(RuntimeError):
    pass


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo)] + list(args), capture_output=True, text=True, encoding='utf-8')


def rel(path, repo):
    return str(Path(path).resolve().relative_to(Path(repo).resolve())).replace('\\', '/')


def guard(out_dir, repo_root, split_dir=None, run_dir=None, features_dir=None):
    out_dir = Path(out_dir)
    dec = out_dir / cm.DECISION_FILE
    fr = out_dir / cm.FROZEN_FILE
    problems = []
    for f in (dec, fr):
        if not f.exists():
            problems.append(f"нет файла {f}")
    if problems:
        raise GuardError('; '.join(problems))
    top = git(repo_root, 'rev-parse', '--show-toplevel')
    if top.returncode != 0:
        raise GuardError(f"{repo_root} не является рабочей копией git")
    rd, rf = rel(dec, repo_root), rel(fr, repo_root)
    log = git(repo_root, 'log', '--format=%H', '--', rd)
    commits = [ln for ln in log.stdout.split() if ln.strip()]
    if log.returncode != 0 or not commits:
        problems.append(f"{rd} не закоммичен (git log по файлу пуст)")
    for r in (rd, rf):
        if git(repo_root, 'ls-files', '--error-unmatch', '--', r).returncode != 0:
            problems.append(f"{r} не отслеживается git")
    st = git(repo_root, 'status', '--porcelain', '--', rd, rf)
    if st.returncode != 0 or st.stdout.strip():
        problems.append(f"рабочее дерево по {rd} и {rf} не чистое: {st.stdout.strip()}")
    if problems:
        raise GuardError('; '.join(problems))
    frozen = json.loads(fr.read_text(encoding='utf-8'))
    entries = [(k, v) for k, v in frozen.get('variants', {}).items()] + [(k, v) for k, v in frozen.get('baselines', {}).items()]
    if not entries:
        problems.append('в e34_frozen.json нет моделей')
    for k, v in entries:
        path = out_dir / v['model_file']
        if not path.exists():
            problems.append(f"нет файла модели {v['model_file']}")
        elif not ec.hash_matches(path, v['model_sha256']):
            problems.append(f"sha256 модели {v['model_file']} не совпадает с записанным")
    problems += frozen_input_problems(frozen, out_dir, split_dir, run_dir, features_dir)
    if problems:
        raise GuardError('; '.join(problems))
    return frozen, commits[0]


def check_hash(problems, path, recorded, what):
    path = Path(path)
    if not recorded:
        problems.append(f"в e34_frozen.json нет sha256 для {what}")
    elif not path.exists():
        problems.append(f"нет файла {what}: {path}")
    elif not ec.hash_matches(path, recorded):
        problems.append(f"sha256 {what} не совпадает с записанным")


def frozen_input_problems(frozen, out_dir, split_dir=None, run_dir=None, features_dir=None):
    problems = []
    data = frozen.get('data', {})
    if run_dir is not None:
        check_hash(problems, ec.features_dir(run_dir, features_dir) / 'features_demo.csv', data.get('features_sha256'), 'features_demo.csv')
    if split_dir is not None:
        split_dir = Path(split_dir)
        check_hash(problems, split_dir / ec.SPLIT_STARS_FILE, data.get('e1_split_stars_sha256'), ec.SPLIT_STARS_FILE)
        check_hash(problems, split_dir / cm.CALIB_IDS_FILE, data.get('split_calib_ids_sha256'), cm.CALIB_IDS_FILE)
        check_hash(problems, split_dir / 'e2_best_params.json', data.get('e2_best_params_sha256'), 'e2_best_params.json')
        prov_path = split_dir / 'e1_provenance.json'
        if prov_path.exists():
            prov = json.loads(prov_path.read_text(encoding='utf-8'))
            outs = prov.get('outputs_sha256', {})
            for name in (TEST_IDS_FILE, cm.CALIB_IDS_FILE, ec.SPLIT_STARS_FILE):
                if name in outs:
                    check_hash(problems, split_dir / name, outs[name], name + ' (e1_provenance.json)')
    calib_file = frozen.get('calib_predictions_file')
    if calib_file:
        check_hash(problems, Path(out_dir) / calib_file, frozen.get('calib_predictions_sha256'), calib_file)
    code = frozen.get('code_sha256', {})
    for name in GUARD_CODE_FILES:
        if name not in code:
            problems.append(f"в e34_frozen.json нет sha256 кода {name}")
    here = Path(__file__).resolve().parent
    for name, sha in sorted(code.items()):
        check_hash(problems, here / name, sha, 'кода ' + name)
    return problems


def load_models(out_dir, frozen):
    import joblib
    ec.load_demo_module()
    variants = {k: joblib.load(Path(out_dir) / v['model_file']) for k, v in frozen['variants'].items()}
    baselines = {k: joblib.load(Path(out_dir) / v['model_file']) for k, v in frozen['baselines'].items()}
    return variants, baselines


def load_test(split_dir, features):
    ids = pd.read_csv(Path(split_dir) / TEST_IDS_FILE, dtype={'target_id': str})
    lab = set(ids.loc[ids['роль'] == 'размеченная', 'target_id'])
    return cm.labeled_signals(features, lab), set(ids['target_id'])


def star_parts(split_dir):
    split_dir = Path(split_dir)
    stars = pd.read_csv(split_dir / ec.SPLIT_STARS_FILE, dtype={'target_id': str})
    part = dict(zip(stars['target_id'], stars['часть'].fillna('')))
    for name, fname in [(ec.PART_CALIB, cm.CALIB_IDS_FILE), (ec.PART_TEST, TEST_IDS_FILE)]:
        for t in pd.read_csv(split_dir / fname, dtype={'target_id': str})['target_id']:
            part[t] = name
    return part


def predict_variants(models, df):
    out = {}
    for k, m in models.items():
        X = df[m['features']].values.astype(float)
        out[k] = m['model'].predict_all(X)
    return out


def predict_baselines(baselines, frozen, df, cols):
    X = df[cols].values.astype(float)
    out = {}
    for k, b in baselines.items():
        obj = b['obj']
        if k == 'majority':
            out[k] = obj.predict_all(len(df))[0]
        elif k == 'single_feature':
            out[k] = obj.predict_all(df[obj.feature].values)[0]
        elif k == 'lr4':
            out[k] = obj.predict_proba(df[frozen['baselines']['lr4']['features']].values)[:, 1]
        elif k == 'xgb_ens':
            out[k] = obj.predict_all(X)[0]
        else:
            out[k] = obj.predict_proba(X)[:, 1]
    return out


def boot_draws(groups, n_boot):
    return list(ec.star_bootstrap_indices(groups, n_boot, ec.SEED))


def ci_over(draws, fn):
    vals = []
    for idx in draws:
        try:
            vals.append(fn(idx))
        except (ValueError, ZeroDivisionError):
            vals.append(float('nan'))
    return np.asarray(vals, dtype=float)


def pct(x, nd=3):
    return ec.fmt_num(x, nd)


def share_text(k, n):
    if n == 0:
        return '—'
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} = {pct(k / n)} (Уилсон {pct(lo)}; {pct(hi)})"


def basic_metrics(y, p, draws):
    res = {}
    for name, fn in [('roc_auc', ec.roc_auc), ('ap', ec.average_precision), ('brier', ec.brier)]:
        point = fn(y, p)
        res[name] = (point, ec.percentile_ci(ci_over(draws, lambda idx: fn(y[idx], p[idx]))))
    return res


def threshold_eval(y, p, s, th, draws, groups=None):
    if not th['reachable']:
        return None
    v = cm.verdicts(p, s, th['t_plus'], th['t_minus'], th['s0'])
    st = cm.accepted_stats(y, v)
    cov = ec.percentile_ci(ci_over(draws, lambda idx: cm.accepted_stats(y[idx], v[idx])['coverage']))
    prec = ec.percentile_ci(ci_over(draws, lambda idx: cm.accepted_stats(y[idx], v[idx])['precision']))
    rev = ec.percentile_ci(ci_over(draws, lambda idx: cm.accepted_stats(y[idx], v[idx])['review_share']))
    matrix = {verd: {'CONFIRMED': int(np.sum((v == verd) & (y == 1))), 'FALSE POSITIVE': int(np.sum((v == verd) & (y == 0)))} for verd in (cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW)}
    n_cand = int(np.sum(v == cm.VERDICT_POS))
    n_false = int(np.sum(v == cm.VERDICT_NEG))
    fp_in_cand = matrix[cm.VERDICT_POS]['FALSE POSITIVE']
    miss_in_false = matrix[cm.VERDICT_NEG]['CONFIRMED']
    return {'verdicts': v, 'stats': st, 'coverage_ci': cov, 'precision_ci': prec, 'precision_wilson': wilson_interval(st['n_accepted'] - st['n_errors'], st['n_accepted']) if st['n_accepted'] else (float('nan'), float('nan')),
            'review_ci': rev, 'matrix': matrix, 'fp_in_candidate': (fp_in_cand, n_cand, wilson_interval(fp_in_cand, n_cand) if n_cand else (float('nan'), float('nan'))),
            'missed_in_false': (miss_in_false, n_false, wilson_interval(miss_in_false, n_false) if n_false else (float('nan'), float('nan'))),
            'star_level': cm.star_accepted_stats(y, v, groups) if groups is not None else None}


def conformal_eval(y, p, cp, draws, groups=None):
    st = cm.conformal_stats(y, p, cp)
    out = {'stats': st}
    if groups is not None:
        out['star_coverage'] = cm.conformal_star_coverage(y, p, cp, groups)
    for key in ['set_coverage', 'single_share', 'single_error_rate']:
        out[key + '_ci'] = ec.percentile_ci(ci_over(draws, lambda idx: cm.conformal_stats(y[idx], p[idx], cp)[key]))
    return out


def rc_eval(y, p, score, draws, tb):
    point = cm.rc_metrics(y, p, score, tb)
    vals = {k: [] for k in point}
    for idx in draws:
        m = cm.rc_metrics(y[idx], p[idx], score[idx], tb[idx])
        for k in point:
            vals[k].append(m[k])
    return {k: (point[k], ec.percentile_ci(vals[k])) for k in point}, vals


def rc_band(y, p, score, draws, tb, grid):
    curves = np.array([cm.rc_curve(y[idx], p[idx], score[idx], tb[idx], grid)[1] for idx in draws])
    return np.percentile(curves, 2.5, axis=0), np.percentile(curves, 97.5, axis=0)


def risk_coverage_figure(path, grid, curves, bands, base_curves, names, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = [(0.165, 0.471, 0.839), (0.922, 0.408, 0.204), (0.106, 0.686, 0.478), (0.929, 0.631, 0.000), (0.910, 0.482, 0.643), (0.000, 0.514, 0.000), (0.384, 0.314, 0.839)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200, sharey=True)
    ax = axes[0]
    for i, (k, curve) in enumerate(curves.items()):
        lo, hi = bands[k]
        ax.fill_between(grid, lo, hi, color=colors[i], alpha=0.15, lw=0)
        ax.plot(grid, curve, color=colors[i], lw=1.8, label='A0, ранжирование ' + cm.RANKINGS[k])
    ax.set_title('Система A0: три способа ранжирования\n(полосы — 95% бутстреп по звёздам)', fontsize=9)
    ax = axes[1]
    ax.plot(grid, curves['conf'], color=colors[0], lw=2.2, label='A0, max(p̂, 1−p̂)')
    styles = ['--', '-.', ':', '--', '-.']
    for i, (k, curve) in enumerate(base_curves.items()):
        ax.plot(grid, curve, color=colors[(i + 1) % len(colors)], ls=styles[i % len(styles)], lw=1.5, label=names[k])
    ax.set_title('A0 и эталоны, ранжирование max(p, 1−p)', fontsize=9)
    for ax in axes:
        for c in ec.COVERAGES:
            ax.axvline(c, color=(0.710, 0.706, 0.678), lw=0.8, zorder=1)
        ax.set_xlabel('Охват (доля принятых сигналов)')
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.grid(True, color=(0.902, 0.898, 0.878), lw=0.6)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    axes[0].set_ylabel('Риск (доля ошибок среди принятых)')
    fig.suptitle('Кривые «риск–охват» на тестовой части' + (f" ({label})" if label else ''), fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def flag_pattern(row):
    on = [c.replace('koi_fpflag_', '') for c in FLAG_COLS if pd.notna(row[c]) and float(row[c]) >= 1]
    if not on:
        return 'без флагов'
    if len(on) > 1:
        return 'несколько флагов'
    return 'только ' + on[0]


def group_cells(v, n):
    k_false = int(np.sum(v == cm.VERDICT_NEG))
    k_rev = int(np.sum(v == cm.VERDICT_REVIEW))
    k_cand = int(np.sum(v == cm.VERDICT_POS))
    if n < MIN_SHARE_GROUP:
        return [str(k_false), str(k_rev), str(k_cand)]
    return [share_text(k_false, n), share_text(k_rev, n), share_text(k_cand, n)]


def bins_for(values, edges):
    out = np.full(len(values), -1)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (values > lo) & (values <= hi) if i > 0 else (values >= lo) & (values <= hi)
        out[m & (out < 0)] = i
    return out


def subgroup_row(name, y, p, v, g, draws_seed_n):
    n = len(y)
    stars = len(set(g))
    base = {'Группа': name, 'Сигналов': n, 'Звёзд': stars, 'Доля класса 1': pct(float(np.mean(y))) if n else '—'}
    if n < MIN_GROUP or len(np.unique(y)) < 2:
        base.update({'ROC-AUC': 'не оценивается', 'Охват при (а)': 'не оценивается', 'Точность на принятых при (а)': 'не оценивается'})
        return base
    draws = list(ec.star_bootstrap_indices(g, draws_seed_n, ec.SEED))
    auc = ec.roc_auc(y, p)
    auc_ci = ec.percentile_ci(ci_over(draws, lambda idx: ec.roc_auc(y[idx], p[idx])))
    base['ROC-AUC'] = ec.fmt_ci(auc, auc_ci)
    if v is None:
        base['Охват при (а)'] = base['Точность на принятых при (а)'] = 'цель недостижима'
        return base
    st = cm.accepted_stats(y, v)
    base['Охват при (а)'] = f"{st['n_accepted']}/{n} = {pct(st['coverage'])}"
    base['Точность на принятых при (а)'] = share_text(st['n_accepted'] - st['n_errors'], st['n_accepted']) if st['n_accepted'] else '—'
    return base


def fmt_th(th):
    return f"t₊ = {ec.fmt_num(th['t_plus'], 2)}, t₋ = {ec.fmt_num(th['t_minus'], 2)}, s₀ = {cm.s0_text(cm.from_json_float(th['s0']))}"


def th_from_json(th):
    if not th['reachable']:
        return th
    return dict(th, s0=cm.from_json_float(th['s0']))


def main(argv=None):
    ap = argparse.ArgumentParser(description='E3/E4: the single evaluation on the test part, after the frozen decision is committed')
    ap.add_argument('--run-dir', default=str(ec.RUN_DIR))
    ap.add_argument('--split-dir', default=str(ec.OUT_DIR))
    ec.add_features_dir_arg(ap)
    ap.add_argument('--out-dir', default=str(cm.E3_OUT_DIR))
    ap.add_argument('--repo-root', default=str(ec.ROOT))
    ap.add_argument('--n-boot', type=int, default=cm.N_BOOT)
    ap.add_argument('--rerun-after-test-viewed', action='store_true')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    out = Path(args.out_dir)
    try:
        frozen, decision_commit = guard(out, args.repo_root, args.split_dir, args.run_dir, args.features_dir)
    except GuardError as exc:
        raise SystemExit('e34_test.py отказывается работать: ' + str(exc))
    marker = out / RUN_MARKER
    if marker.exists() and not args.rerun_after_test_viewed:
        raise SystemExit(f"e34_test.py отказывается работать: тест уже раскрыт ({marker}); повторный запуск только с --rerun-after-test-viewed, результаты будут помечены «{RERUN_LABEL}»")
    label = RERUN_LABEL if args.rerun_after_test_viewed else ''
    tag = f" ({label})" if label else ''
    split = Path(args.split_dir)
    feat_path = ec.features_dir(args.run_dir, args.features_dir) / 'features_demo.csv'
    if not ec.hash_matches(feat_path, frozen['data']['features_sha256']):
        raise SystemExit('e34_test.py отказывается работать: файл признаков отличается от замороженного')
    features = ec.read_features(feat_path)
    cols = frozen['data']['feature_columns']
    df_te, test_star_ids = load_test(split, features)
    fit_ids = cm.load_split_ids(split, ec.PART_TRAIN) | cm.load_split_ids(split, ec.PART_VAL)
    calib_ids = cm.load_split_ids(split, ec.PART_CALIB)
    if test_star_ids & (fit_ids | calib_ids):
        raise SystemExit('тестовые звёзды пересекаются с подгонкой или калибровкой')
    variants, baselines = load_models(out, frozen)
    for k, m in variants.items():
        if set(str(s) for b in m['model'].bag_stars for s in b) & test_star_ids:
            raise SystemExit(f"в бэггинге {k} есть тестовые звёзды")
    started = datetime.now(timezone.utc).isoformat(timespec='seconds')
    head = git(args.repo_root, 'rev-parse', 'HEAD').stdout.strip()
    ec.write_json(marker, {'started_utc': started, 'head': head, 'decision_commit': decision_commit, 'split_test_ids_sha256': ec.sha256_file_norm(split / TEST_IDS_FILE), 'rerun': bool(label)})
    y = df_te['y'].values.astype(int)
    g = df_te['target_id'].astype(str).values
    tb = np.arange(len(y))
    draws = boot_draws(g, args.n_boot)
    vp = predict_variants(variants, df_te)
    bp = predict_baselines(baselines, frozen, df_te, cols)
    pA, sA = vp['A0']
    th = {k: th_from_json(v) for k, v in frozen['variants']['A0']['thresholds'].items()}
    res = {'label': label, 'n_signals': int(len(y)), 'n_stars': int(len(set(g))), 'n_pos': int(y.sum())}
    lines = [ec.heading(1, 'E3–E4. Единственный расчёт на тестовой части' + tag)]
    lines.append(f"Скрипт experiments/e34_test.py; защитная проверка пройдена: {cm.DECISION_FILE} закоммичен (последний коммит по файлу {decision_commit[:7]}), рабочее дерево по нему и по {cm.FROZEN_FILE} чистое, sha256 всех {len(frozen['variants']) + len(frozen['baselines'])} моделей, файла признаков, файлов разбиения, параметров E2, калибровочных предсказаний и кода ({', '.join(sorted(frozen.get('code_sha256', {})))}) совпали (окончания строк текстовых файлов приведены к LF). HEAD при запуске: {head[:7]}. Начало: {started}.\n\n")
    lines.append(f"Тестовая часть: {len(y)} размеченных сигналов на {len(set(g))} звёздах (CONFIRMED {int(y.sum())}, FALSE POSITIVE {int(len(y) - y.sum())}; доля класса 1 = {pct(float(y.mean()))}). Все интервалы, если не сказано иное, — 95% бутстреп по звёздам ({args.n_boot} повторов, seed 42, звезда берётся целиком со всеми сигналами); одни и те же выборки звёзд для всех систем, поэтому разности парные. Интервалы Уилсона — с {cm.WILSON_Z_NOTE}.\n\n")
    bm = basic_metrics(y, pA, draws)
    res['A0_basic'] = {k: {'value': v[0], 'ci': v[1]} for k, v in bm.items()}
    lines.append(ec.heading(2, '5а. Основная система A0'))
    lines.append(f"- ROC-AUC {ec.fmt_ci(*bm['roc_auc'])}; AP {ec.fmt_ci(*bm['ap'])} при доле положительного класса {pct(float(y.mean()))}; Brier {ec.fmt_ci(*bm['brier'])}.\n\n")
    res['A0_targets'] = {}
    test_v = {}
    for k in ['a', 'b', 'c']:
        title = cm.TARGETS[k]['title']
        lines.append(ec.heading(3, title + (' — основная' if k == cm.PRIMARY else ' — дополнительная строка')))
        ev = threshold_eval(y, pA, sA, th[k], draws, g)
        if ev is None:
            lines.append('Цель на калибровочной части недостижима: пороги не заморожены, вердиктов нет; на тесте показывается только кривая «риск–охват» (п. 5б).\n\n')
            res['A0_targets'][k] = {'reachable': False}
            continue
        test_v[k] = ev['verdicts']
        st = ev['stats']
        lines.append(f"Пороги (заморожены на калибровке): {fmt_th(th[k])}.\n\n")
        lines.append(f"- Охват: {st['n_accepted']}/{st['n']} = {ec.fmt_ci(st['coverage'], ev['coverage_ci'])}.\n")
        lines.append(f"- Точность на принятых: {ec.fmt_ci(st['precision'], ev['precision_ci'])}; Уилсон ({pct(ev['precision_wilson'][0])}; {pct(ev['precision_wilson'][1])}); ошибок {st['n_errors']} из {st['n_accepted']}.\n")
        lines.append(f"- Доля REVIEW: {st['n'] - st['n_accepted']}/{st['n']} = {ec.fmt_ci(st['review_share'], ev['review_ci'])}.\n")
        fp, nc, ci1 = ev['fp_in_candidate']
        mi, nf, ci2 = ev['missed_in_false']
        lines.append(f"- Ложноположительные среди вердиктов CANDIDATE (FALSE POSITIVE): {share_text(fp, nc)}.\n")
        lines.append(f"- Пропущенные среди вердиктов FALSE (CONFIRMED): {share_text(mi, nf)}.\n")
        sl = ev['star_level']
        lines.append(f"- На уровне звёзд: принятые сигналы у {sl['n_stars_accepted']} звёзд из {sl['n_stars']}, звёзд хотя бы с одной ошибкой {sl['n_stars_with_error']}, доля {pct(sl['star_error_rate'])}, верхняя граница Уилсона по звёздам {pct(sl['star_error_wilson_upper'])} (z = 1,96; справочно, критерий цели — по сигналам).\n\n")
        mt = pd.DataFrame([{'Вердикт': verd, 'CONFIRMED': ev['matrix'][verd]['CONFIRMED'], 'FALSE POSITIVE': ev['matrix'][verd]['FALSE POSITIVE'], 'Всего': ev['matrix'][verd]['CONFIRMED'] + ev['matrix'][verd]['FALSE POSITIVE']} for verd in (cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW)])
        lines.append(ec.md_table(mt) + '\n')
        res['A0_targets'][k] = {'reachable': True, 'thresholds': {'t_plus': th[k]['t_plus'], 't_minus': th[k]['t_minus'], 's0': cm.json_float(th[k]['s0'])}, 'stats': st, 'coverage_ci': ev['coverage_ci'], 'precision_ci': ev['precision_ci'],
                                'precision_wilson': ev['precision_wilson'], 'review_ci': ev['review_ci'], 'matrix': ev['matrix'], 'fp_in_candidate': [fp, nc, list(ci1)], 'missed_in_false': [mi, nf, list(ci2)],
                                'star_level': ev['star_level'], 'wilson_z': cm.WILSON_Z}
    lines.append(ec.heading(3, 'Конформный вариант (квантили заморожены на калибровке)'))
    rows = []
    res['conformal'] = {}
    for key, cp in frozen['conformal'].items():
        cpf = dict(cp, q0=cm.from_json_float(cp['q0']), q1=cm.from_json_float(cp['q1']))
        ce = conformal_eval(y, pA, cpf, draws, g)
        st = ce['stats']
        rows.append({'Вариант': 'общий' if cp['kind'] == 'common' else 'по классам (Mondrian)', 'α': ec.fmt_num(cp['alpha'], 2), 'Цель охвата 1 − α': ec.fmt_num(1 - cp['alpha'], 2),
                     'Фактический охват множеств': ec.fmt_ci(st['set_coverage'], ce['set_coverage_ci']), 'Доля одноэлементных': f"{st['n_single']}/{st['n']} = " + ec.fmt_ci(st['single_share'], ce['single_share_ci']),
                     'Ошибка среди одноэлементных': f"{st['single_errors']}/{st['n_single']} = " + ec.fmt_ci(st['single_error_rate'], ce['single_error_rate_ci']) if st['n_single'] else '—',
                     'Пустых / двухэлементных': f"{st['n_empty']} / {st['n_both']}",
                     'Охват по звёздам star_mean / star_all': f"{pct(ce['star_coverage']['star_mean'])} / {pct(ce['star_coverage']['star_all'])}"})
        res['conformal'][key] = {'stats': st, **{k2: v2 for k2, v2 in ce.items() if k2 != 'stats'}}
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\nГарантия split-conformal (охват ≥ 1 − α) — средняя по выборкам калибровки и теста при взаимозаменяемости сигналов; на одной тестовой части фактический охват может быть ниже. Разбиение выполнено по звёздам, поэтому взаимозаменяемы звёзды, а не сигналы: star_mean — среднее по звёздам долей покрытых сигналов, star_all — доля звёзд, у которых покрыты все сигналы.\n\n')
    lines.append(ec.heading(2, '5б. Кривая «риск–охват» на тесте'))
    grid = np.round(np.linspace(0.05, 1.0, 96), 4)
    rc_rows = []
    res['risk_coverage'] = {}
    curves, bands = {}, {}
    rc_draws = {}
    for r in cm.RANKINGS:
        score = cm.ranking_score(pA, sA, r)
        m, vals = rc_eval(y, pA, score, draws, tb)
        rc_draws['A0_' + r] = vals
        curves[r] = cm.rc_curve(y, pA, score, tb, grid)[1]
        bands[r] = rc_band(y, pA, score, draws, tb, grid)
        rc_rows.append(dict({'Система': 'A0', 'Ранжирование': cm.RANKINGS[r]}, **{lab: ec.fmt_ci(*m[key]) for key, lab in [('risk@0.50', 'Risk@50%'), ('risk@0.70', 'Risk@70%'), ('risk@0.90', 'Risk@90%'), ('aurc', 'AURC'), ('augrc', 'AUGRC')]}))
        res['risk_coverage']['A0_' + r] = {k2: {'value': v2[0], 'ci': v2[1]} for k2, v2 in m.items()}
    base_curves = {}
    base_basic = {}
    for k in BASELINE_ORDER:
        p = bp[k]
        score = cm.ranking_score(p, None, 'conf')
        m, vals = rc_eval(y, p, score, draws, tb)
        rc_draws[k] = vals
        base_curves[k] = cm.rc_curve(y, p, score, tb, grid)[1]
        base_basic[k] = basic_metrics(y, p, draws)
        rc_rows.append(dict({'Система': frozen['baselines'][k]['name'], 'Ранжирование': 'max(p, 1−p)'}, **{lab: ec.fmt_ci(*m[key]) for key, lab in [('risk@0.50', 'Risk@50%'), ('risk@0.70', 'Risk@70%'), ('risk@0.90', 'Risk@90%'), ('aurc', 'AURC'), ('augrc', 'AUGRC')]}))
        res['risk_coverage'][k] = {k2: {'value': v2[0], 'ci': v2[1]} for k2, v2 in m.items()}
        res['risk_coverage'][k].update({'basic': {k2: {'value': v2[0], 'ci': v2[1]} for k2, v2 in base_basic[k].items()}})
    lines.append(ec.md_table(pd.DataFrame(rc_rows)))
    lines.append('\nОхват C: принимаются ceil(C·n) сигналов с наибольшей оценкой уверенности, класс по порогу 0,5; при равной оценке ожидаемое число ошибок внутри группы совпадающих оценок распределяется поровну (математическое ожидание по случайному порядку). У эталона (1) все оценки равны, поэтому его Risk@C и AURC равны доле его ошибок, то есть доле класса меньшинства на тесте.\n\n')
    rows = []
    for k in BASELINE_ORDER:
        bb = base_basic[k]
        d_aurc = np.asarray(rc_draws[k]['aurc']) - np.asarray(rc_draws['A0_conf']['aurc'])
        d_auc = ci_over(draws, lambda idx: ec.roc_auc(y[idx], bp[k][idx]) - ec.roc_auc(y[idx], pA[idx]))
        rows.append({'Эталон': frozen['baselines'][k]['name'], 'ROC-AUC': ec.fmt_ci(*bb['roc_auc']), 'AP': ec.fmt_ci(*bb['ap']), 'Brier': ec.fmt_ci(*bb['brier']),
                     'ΔROC-AUC (эталон − A0)': ec.fmt_ci(bb['roc_auc'][0] - bm['roc_auc'][0], ec.percentile_ci(d_auc)),
                     'ΔAURC (эталон − A0)': ec.fmt_ci(res['risk_coverage'][k]['aurc']['value'] - res['risk_coverage']['A0_conf']['aurc']['value'], ec.percentile_ci(d_aurc))})
    lines.append(ec.md_table(pd.DataFrame(rows)))
    sf = frozen['baselines']['single_feature']
    lines.append(f"\nЭталон (2): {sf['feature']}, порог p = 0,5 при {sf['feature']} {sf['direction']} {e34_freeze.q_text(sf['threshold'], 6)} (выбран на «обучение + валидация»). У эталона (1) все оценки равны, поэтому его ROC-AUC равен 0,5 по построению.\n\n")
    risk_coverage_figure(out / 'risk_coverage_test.png', grid, curves, bands, base_curves, {k: frozen['baselines'][k]['name'] for k in BASELINE_ORDER}, label)
    lines.append('Рисунок: risk_coverage_test.png.\n\n')
    e4_lines, res['e4'] = e4_table(frozen, vp, y, g, tb, draws, label)
    ec.write_text(out / 'table_e4.md', e4_lines)
    lines.append(ec.heading(2, '5в. Таблица E4'))
    lines.append('Вынесена в table_e4.md.\n\n')
    flag_md, res['flags'] = flags_section(frozen, vp, df_te, split, features, y)
    lines.append(flag_md)
    err = errors_table(df_te, pA, sA, test_v.get('a'))
    err.to_csv(out / 'test_errors.csv', index=False, encoding='utf-8', lineterminator='\n', float_format='%.6g')
    lines.append(ec.heading(2, '5г. Ошибки и отказы A0 на тесте'))
    if 'a' in test_v:
        lines.append(f"Файл test_errors.csv: {len(err)} сигналов (CANDIDATE при FALSE POSITIVE: {int(np.sum(err['тип'] == 'CANDIDATE при FALSE POSITIVE'))}; FALSE при CONFIRMED: {int(np.sum(err['тип'] == 'FALSE при CONFIRMED'))}; REVIEW: {int(np.sum(err['тип'] == 'REVIEW'))}).\n\n")
    else:
        lines.append('Цель (а) недостижима, вердиктов нет; test_errors.csv содержит только заголовок.\n\n')
    lines.append(robustness_section(features, split, df_te, pA, test_v.get('a'), args.n_boot))
    rel_t = reliability_table(y, pA, n_bins=5)
    lines.append(ec.heading(2, '5е. Важность признаков A0'))
    lines.append('Средний модуль SHAP на сигналах «обучение + валидация» посчитан при заморозке (shap_a0_fit.csv, раздел E34_decision.md); на тесте SHAP не считался. Топ-10:\n\n')
    lines.append(ec.md_table(pd.DataFrame([{'Место': i + 1, 'Признак': r['feature'], 'Средний модуль SHAP': ec.fmt_num(r['mean_abs_shap'], 4), 'Доля от суммы': str(r['share']).replace('.', ',')} for i, r in enumerate(frozen['shap_a0_top10'])])) + '\n')
    lines.append(ec.heading(2, '5ж. Калибровочная диаграмма A0 на тесте (5 корзин)'))
    lines.append(ec.md_table(rel_t))
    lines.append(f"\nОценка Брайера на тесте: {ec.fmt_ci(*bm['brier'])}; на калибровке {pct(frozen['calib_brier_A0'])}. Рисунок: reliability_test.png.\n\n")
    e34_freeze.reliability_figure(y.astype(float), pA, out / 'reliability_test.png', 'Надёжность p̂ системы A0, тестовая часть' + tag)
    n_review = int(np.sum(test_v['a'] == cm.VERDICT_REVIEW)) if 'a' in test_v else None
    lines.append(ec.heading(2, 'Итог по размеру выборки'))
    lines.append(f"Тест: {len(y)} сигналов, {len(set(g))} звёзд; REVIEW при цели (а): {n_review if n_review is not None else 'нет вердиктов'}.\n")
    pred = pd.DataFrame({'signal_id': df_te['signal_id'].values, 'target_id': g, 'y': y})
    for k, (p, s) in vp.items():
        pred[f"p_{k}"] = p
        pred[f"s_{k}"] = s
    for k, p in bp.items():
        pred[f"p_base_{k}"] = p
    for k, v in test_v.items():
        pred[f"verdict_A0_{k}"] = v
    pred.to_csv(out / 'e34_test_predictions.csv', index=False, encoding='utf-8', lineterminator='\n', float_format='%.10g')
    ec.write_text(out / 'E34_test_report.md', ''.join(lines))
    res['n_review_a'] = n_review
    res['finished_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    ec.write_json(out / 'e34_test_results.json', json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))))
    print('test done', len(y), 'signals', len(set(g)), 'stars', flush=True)


def e4_table(frozen, vp, y, g, tb, draws, label):
    tag = f" ({label})" if label else ''
    lines = [ec.heading(1, 'Таблица E4. Абляции на тестовой части' + tag)]
    lines.append(f"Каждый вариант заморожен до теста: подбор гиперпараметров {cm.SELECTED_FAMILY_NAME} (семейство, выбранное в E2) на обучающей части, бэггинг {cm.N_BAG} моделей по звёздам на «обучение + валидация», пороги по основной цели (а) на калибровочной части. Тест: {len(y)} сигналов, {len(set(g))} звёзд. Risk и AURC — ранжирование max(p̂, 1−p̂). В скобках 95% бутстреп по звёздам; разности «вариант минус A0» — парный бутстреп (одни и те же {len(draws)} выборок звёзд для всех вариантов).\n\n")
    pA = vp['A0'][0]
    rows, drows = [], []
    out = {}
    base_auc = ci_over(draws, lambda idx: ec.roc_auc(y[idx], pA[idx]))
    base_rc = [cm.rc_metrics(y[idx], pA[idx], cm.ranking_score(pA[idx], None, 'conf'), tb[idx]) for idx in draws]
    for k, v in frozen['variants'].items():
        p, s = vp[k]
        score = cm.ranking_score(p, s, 'conf')
        auc = ec.roc_auc(y, p)
        auc_d = ci_over(draws, lambda idx: ec.roc_auc(y[idx], p[idx]))
        rc = cm.rc_metrics(y, p, score, tb)
        rc_d = [cm.rc_metrics(y[idx], p[idx], score[idx], tb[idx]) for idx in draws]
        th = th_from_json(v['thresholds']['a'])
        ev = threshold_eval(y, p, s, th, draws)
        row = {'Вариант': v['title'], 'Признаков': v['n_features'], 'ROC-AUC': ec.fmt_ci(auc, ec.percentile_ci(auc_d))}
        for key, lab in [('risk@0.50', 'Risk@50%'), ('risk@0.70', 'Risk@70%'), ('risk@0.90', 'Risk@90%'), ('aurc', 'AURC')]:
            row[lab] = ec.fmt_ci(rc[key], ec.percentile_ci([d[key] for d in rc_d]))
        if ev is None:
            row['Охват при (а)'] = row['Точность на принятых при (а)'] = 'цель недостижима на калибровке'
        else:
            st = ev['stats']
            row['Охват при (а)'] = f"{st['n_accepted']}/{st['n']} = " + ec.fmt_ci(st['coverage'], ev['coverage_ci'])
            row['Точность на принятых при (а)'] = ec.fmt_ci(st['precision'], ev['precision_ci']) if st['n_accepted'] else '—'
        rows.append(row)
        out[k] = {'roc_auc': auc, 'roc_auc_ci': ec.percentile_ci(auc_d), 'rc': rc, 'threshold_stats': ev['stats'] if ev else None,
                  'coverage_ci': ev['coverage_ci'] if ev else None, 'precision_ci': ev['precision_ci'] if ev else None}
        if k != 'A0':
            da = ec.percentile_ci(np.asarray(auc_d) - base_auc)
            dr = ec.percentile_ci([d['risk@0.70'] - b['risk@0.70'] for d, b in zip(rc_d, base_rc)])
            du = ec.percentile_ci([d['aurc'] - b['aurc'] for d, b in zip(rc_d, base_rc)])
            a0rc = cm.rc_metrics(y, pA, cm.ranking_score(pA, None, 'conf'), tb)
            drows.append({'Вариант': v['title'], 'Удалены': ', '.join(v['removed']), 'ΔROC-AUC': ec.fmt_ci(auc - ec.roc_auc(y, pA), da),
                          'ΔRisk@70%': ec.fmt_ci(rc['risk@0.70'] - a0rc['risk@0.70'], dr), 'ΔAURC': ec.fmt_ci(rc['aurc'] - a0rc['aurc'], du)})
            out[k]['delta'] = {'roc_auc': [auc - ec.roc_auc(y, pA), da], 'risk@0.70': [rc['risk@0.70'] - a0rc['risk@0.70'], dr], 'aurc': [rc['aurc'] - a0rc['aurc'], du]}
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\n' + ec.heading(2, 'Разности с A0 (вариант минус A0)'))
    lines.append(ec.md_table(pd.DataFrame(drows)))
    lines.append(f"\n**Оговорка.** При {len(set(g))} независимых звёздах и {len(y)} сигналах различия вариантов разрешаются плохо: смотреть нужно на парные интервалы разностей, а не на сами точечные разности, и отсутствие различимой разности не означает, что группа признаков бесполезна. A2 удаляет bls_period_d и duty_cycle (без duty_cycle период больше не восстанавливается точно как bls_duration_d / duty_cycle), но косвенно он остаётся в bls_duration_d и duration_ratio; A1 удаляет и n_transits_observed; A6 удаляет и производные от параметров звезды implied_radius_rjup и duration_ratio. Пороги каждого варианта выбраны на {frozen['data']['n_calib']} сигналах калибровки, их охват на тесте зависит и от модели, и от этого выбора.\n\n")
    lines.append(ec.heading(2, 'Состав признаков'))
    for k, v in frozen['variants'].items():
        lines.append(f"- {v['title']}: {v['n_features']} признаков — {', '.join(v['features'])}.\n")
    return ''.join(lines), out


def flags_section(frozen, vp, df_te, split, features, y):
    lines = [ec.heading(2, '5в2. Зависимость от каталожных флагов')]
    lines.append('Флаги koi_fpflag_nt/ss/co/ec в признаки модели не входят (onyx_features.EXCLUDE_COLS); здесь они — только описательные метки FALSE POSITIVE сигналов теста. Вердикты — при порогах цели (а) каждого варианта. Группы меньше чем из пяти сигналов показаны числами без долей и интервалов; в остальных — доля и интервал Уилсона.\n\n')
    fp = df_te[df_te['y'] == 0].copy()
    fp['группа'] = fp.apply(flag_pattern, axis=1)
    pos = {sid: i for i, sid in enumerate(df_te['signal_id'])}
    idx_fp = np.array([pos[s] for s in fp['signal_id']], dtype=int)
    rows = []
    out = {}
    for k in FLAG_VARIANTS:
        th = th_from_json(frozen['variants'][k]['thresholds']['a'])
        p, s = vp[k]
        v = cm.verdicts(p, s, th['t_plus'], th['t_minus'], th['s0']) if th['reachable'] else None
        out[k] = {}
        for grp in FLAG_GROUPS:
            m = (fp['группа'] == grp).values
            n = int(m.sum())
            if n == 0:
                continue
            if v is None:
                rows.append({'Вариант': k, 'Группа флагов': grp, 'Сигналов': n, 'FALSE': 'цель недостижима', 'REVIEW': '—', 'CANDIDATE (ошибка)': '—'})
                continue
            vv = v[idx_fp[m]]
            cells = group_cells(vv, n)
            rows.append({'Вариант': k, 'Группа флагов': grp, 'Сигналов': n, 'FALSE': cells[0], 'REVIEW': cells[1], 'CANDIDATE (ошибка)': cells[2]})
            out[k][grp] = {'n': n, 'false': int(np.sum(vv == cm.VERDICT_NEG)), 'review': int(np.sum(vv == cm.VERDICT_REVIEW)), 'candidate': int(np.sum(vv == cm.VERDICT_POS))}
    lines.append(ec.md_table(pd.DataFrame(rows)) if rows else 'FALSE POSITIVE сигналов в тесте нет.\n')
    lab = features[ec.labeled_mask(features) & (features['label'] == ec.LABEL_NEG)].copy()
    lab['группа'] = lab.apply(flag_pattern, axis=1)
    nof = lab[lab['группа'] == 'без флагов']
    part = star_parts(split)
    oof_path = Path(split) / 'e2_oof_predictions.csv'
    oof = pd.read_csv(oof_path, dtype={'signal_id': str, 'target_id': str}) if oof_path.exists() else pd.DataFrame(columns=['signal_id', 'model', 'p_avg'])
    lines.append(f"\nFALSE POSITIVE без единого флага во всех частях: {len(nof)}.\n\n")
    nrows = []
    out['unflagged'] = []
    for _, r in nof.iterrows():
        sid = r['signal_id']
        prt = part.get(r['target_id'], '')
        e2_l = oof[(oof['signal_id'] == sid) & (oof['model'] == cm.SELECTED_FAMILY)]['p_avg']
        e2_x = oof[(oof['signal_id'] == sid) & (oof['model'] == 'xgb_ens')]['p_avg']
        test_txt = '—'
        if sid in pos:
            i = pos[sid]
            th = th_from_json(frozen['variants']['A0']['thresholds']['a'])
            verd = cm.verdicts(vp['A0'][0][i:i + 1], vp['A0'][1][i:i + 1], th['t_plus'], th['t_minus'], th['s0'])[0] if th['reachable'] else 'нет порогов'
            test_txt = f"p̂ = {pct(vp['A0'][0][i])}, s = {pct(vp['A0'][1][i])}, вердикт {verd}"
        nrows.append({'signal_id': sid, 'target_id': r['target_id'], 'Часть': prt, f"p̂ E2 {cm.SELECTED_FAMILY_NAME}, одиночная модель (внекорзинная, среднее по 5 повторам)": pct(float(e2_l.iloc[0])) if len(e2_l) else 'нет (звезда не в обучающей части)',
                      'p̂ E2 ансамбль XGBoost': pct(float(e2_x.iloc[0])) if len(e2_x) else 'нет', 'A0 на тесте': test_txt})
        out['unflagged'].append(nrows[-1])
    if nrows:
        lines.append(ec.md_table(pd.DataFrame(nrows)))
    lines.append('\n')
    return ''.join(lines), out


def errors_table(df_te, p, s, v):
    cols = ['signal_id', 'target_id', 'bls_period_d', 'bls_depth_ppm', 'bls_depth_snr', 'p_hat', 's', 'метка', 'вердикт', 'тип'] + FLAG_COLS
    if v is None:
        return pd.DataFrame(columns=cols)
    y = df_te['y'].values
    rows = []
    for i in range(len(df_te)):
        if v[i] == cm.VERDICT_REVIEW:
            kind = 'REVIEW'
        elif v[i] == cm.VERDICT_POS and y[i] == 0:
            kind = 'CANDIDATE при FALSE POSITIVE'
        elif v[i] == cm.VERDICT_NEG and y[i] == 1:
            kind = 'FALSE при CONFIRMED'
        else:
            continue
        r = df_te.iloc[i]
        rows.append({'signal_id': r['signal_id'], 'target_id': r['target_id'], 'bls_period_d': r['bls_period_d'], 'bls_depth_ppm': r['bls_depth_ppm'], 'bls_depth_snr': r['bls_depth_snr'],
                     'p_hat': p[i], 's': s[i], 'метка': r['label'], 'вердикт': v[i], 'тип': kind, **{c: r[c] for c in FLAG_COLS}})
    return pd.DataFrame(rows, columns=cols)


def robustness_section(features, split, df_te, p, v, n_boot):
    tr = cm.labeled_signals(features, cm.load_split_ids(split, ec.PART_TRAIN))
    y = df_te['y'].values.astype(int)
    g = df_te['target_id'].astype(str).values
    lines = [ec.heading(2, '5д. Устойчивость A0 по группам сигналов')]
    lines.append(f"ROC-AUC — с 95% бутстреп-интервалом по звёздам внутри группы ({n_boot} повторов); охват и точность на принятых — при порогах цели (а), точность с интервалом Уилсона. Группа с меньше чем {MIN_GROUP} сигналами или с одним классом помечена «не оценивается».\n\n")
    tables = []
    per = df_te[cm.PERIOD_COL].values.astype(float)
    rows = []
    for lo, hi in PERIOD_BINS:
        m = (per >= lo) & ((per < hi) if hi < PERIOD_BINS[-1][1] else (per <= hi))
        rows.append(subgroup_row(f"{lo:g}–{hi:g} д".replace('.', ','), y[m], p[m], None if v is None else v[m], g[m], n_boot))
    outside = int(np.sum((per < PERIOD_BINS[0][0]) | (per > PERIOD_BINS[-1][1])))
    tables.append(('По периоду BLS', rows, f"Вне корзин периода: {outside} сигналов." if outside else ''))
    for col, title in [('bls_depth_ppm', 'По глубине BLS, ppm'), ('bls_depth_snr', 'По bls_depth_snr')]:
        edges = np.quantile(tr[col].values.astype(float), [0, 0.25, 0.5, 0.75, 1.0])
        ext = edges.copy()
        ext[0], ext[-1] = -np.inf, np.inf
        b = bins_for(df_te[col].values.astype(float), ext)
        rows = []
        for i in range(4):
            m = b == i
            lo_txt = '−∞' if i == 0 else ec.fmt_num(edges[i], 1)
            hi_txt = '+∞' if i == 3 else ec.fmt_num(edges[i + 1], 1)
            rows.append(subgroup_row(f"Q{i + 1}: {lo_txt}…{hi_txt}", y[m], p[m], None if v is None else v[m], g[m], n_boot))
        tables.append((title, rows, f"Границы квартилей по {len(tr)} размеченным сигналам обучающей части: {', '.join(ec.fmt_num(e, 3) for e in edges)} (минимум, Q1, медиана, Q3, максимум); крайние корзины на тесте открыты (−∞ и +∞), чтобы в них попали значения за пределами обучающих."))
    nt = df_te['n_transits_observed'].values.astype(float)
    rows = []
    for lo, hi in TRANSIT_BINS:
        m = (nt >= lo) & ((nt <= hi) if hi is not None else True)
        rows.append(subgroup_row(f"{lo}–{hi}" if hi is not None else f"{lo} и больше", y[m], p[m], None if v is None else v[m], g[m], n_boot))
    below = int(np.sum(nt < TRANSIT_BINS[0][0]))
    tables.append(('По числу наблюдаемых транзитов (n_transits_observed)', rows, f"Меньше {TRANSIT_BINS[0][0]}: {below} сигналов." if below else ''))
    for title, rows, note in tables:
        lines.append(ec.heading(3, title))
        lines.append(ec.md_table(pd.DataFrame(rows)))
        lines.append(('\n' + note + '\n' if note else '') + '\n')
    return ''.join(lines)


if __name__ == '__main__':
    main()
