import argparse
import hashlib
import json
import math
import os
import sys
import warnings
from pathlib import Path

for _v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_compare as e2
import e34_common as cm
import exp_common as ec
from onyx_report import mean_abs_shap_table, reliability_table, wilson_interval

BASELINES = ['majority', 'single_feature', 'lr4', 'xgb_ens', 'single_selected']
CODE_FILES = ['e34_freeze.py', 'e34_common.py', 'e34_test.py', 'e2_compare.py', 'exp_common.py']
BASELINE_NAMES = {
    'majority': '(1) всегда класс большинства',
    'single_feature': '(2) один признак',
    'lr4': '(3) логистическая регрессия (4 признака)',
    'xgb_ens': '(4) текущая система: ансамбль XGBoost',
    'single_selected': f"(5) одиночная модель {cm.SELECTED_FAMILY_NAME} из E2 (справочно)",
}
FAMILY_FIXED_ARGS = {
    'xgb': "n_jobs = 1, eval_metric = 'logloss', tree_method = 'hist'",
    'lgbm': 'n_jobs = 1, subsample_freq = 1, verbose = −1',
    'rf': 'n_jobs = 1',
}


class FamilyMismatch(SystemExit):
    pass


def e2_selected_family(split_dir):
    path = Path(split_dir) / cm.E2_SUMMARY_FILE
    if not path.exists():
        raise FamilyMismatch(f"e34_freeze.py остановлен: нет {path}, выбор семейства E2 неизвестен; сначала запустите experiments/e2_compare.py")
    chosen = json.loads(path.read_text(encoding='utf-8')).get(cm.E2_CHOICE_KEY)
    if chosen != cm.SELECTED_FAMILY:
        raise FamilyMismatch(f"e34_freeze.py остановлен: правило E2 выбрало семейство {chosen!r} ({path.name}, поле {cm.E2_CHOICE_KEY}), а система A0 построена для e34_common.SELECTED_FAMILY = {cm.SELECTED_FAMILY!r}; согласуйте SELECTED_FAMILY с выбором E2 и объявите решение заново")
    return chosen


def declaration_md():
    t = cm.TARGETS
    fam = cm.SELECTED_FAMILY
    name = cm.SELECTED_FAMILY_NAME
    lines = [ec.heading(1, 'E3–E4. Замороженное решение до раскрытия тестовой части')]
    lines.append('Файл формирует experiments/e34_freeze.py. Разделы «Определение системы», «Цели», «Правило решения и выбор порогов», «Конформный вариант», «Ранжирование», «Эталоны» и «Абляции» объявлены до расчёта (первая версия файла закоммичена до запуска подгонки, см. git log по этому файлу); раздел «Результаты на калибровочной части» дописан расчётом. Файл номеров тестовых звёзд скриптом e34_freeze.py не читается (имя этого файла в коде e34_freeze.py не встречается).\n\n')
    lines.append(ec.heading(2, 'Определение системы'))
    lines.append(f"- Бэггинг {name} по звёздам: {cm.N_BAG} моделей; каждая обучается на бутстреп-выборке звёзд (звёзды с возвращением, все сигналы выбранной звезды берутся вместе; если в выборке один класс, она вытягивается заново).\n")
    lines.append(f"- Семейство системы A0 — то, что выбрало объявленное заранее правило E2 (поле {cm.E2_CHOICE_KEY} в {cm.E2_SUMMARY_FILE}): на v9 это {name}, на v8 был LightGBM. e34_freeze.py до обучения сверяет выбор E2 с SELECTED_FAMILY = '{fam}' в e34_common.py и при расхождении останавливается.\n")
    lines.append(f"- Гиперпараметры {name} — итоговые из E2 (outputs/experiments/e1_e2/e2_best_params.json, ключ params.{fam}), без нового подбора; random_state каждой модели и выборки звёзд выводятся из seed 42 (numpy RandomState(42)); модель строится как в E2 (e2_compare.build_estimator): {FAMILY_FIXED_ARGS[fam]}.\n")
    lines.append('- Признаки: 38 столбцов compute_feature_columns(df, exclude_coverage=True). Предобработка: только импутация медианой, обученная на данных подгонки; без логарифма и стандартизации.\n')
    lines.append('- p̂ — среднее вероятностей класса CONFIRMED по 20 моделям, s — стандартное отклонение между моделями (numpy std, ddof = 0).\n')
    lines.append(f"- Подгонка — на объединении «{ec.PART_TRAIN} + {ec.PART_VAL}» (валидация использовалась только для подтверждения выбора в E2, не для подбора); калибровочная и тестовая части в подгонке не участвуют.\n")
    lines.append('- Разметка прежняя: MATCHED и CONFIRMED = 1, FALSE POSITIVE = 0; CANDIDATE, HARMONIC, UNMATCHED и Kepler-80 вне обучения, калибровки, порогов и метрик.\n\n')
    lines.append(ec.heading(2, 'Цели (объявлены до расчёта)'))
    for k in ['a', 'b', 'c']:
        lines.append(f"- {t[k]['title']}{' — основная' if t[k]['primary'] else ' — вторичная, дополнительная строка'}.\n")
    lines.append('\nЦель (а) эквивалентна прежнему критерию wilson при целевой точности 0,90: верхняя граница интервала Уилсона доли ошибок ≤ 0,10 ⇔ нижняя граница интервала Уилсона точности ≥ 0,90.\n\n')
    lines.append(f"Интервал Уилсона везде считается с {cm.WILSON_Z_NOTE}. Критерий цели применяется к сигналам; параллельно приводится справочная оценка на уровне звёзд (число звёзд с принятыми сигналами, звёзд хотя бы с одной ошибкой и верхняя граница Уилсона по звёздам), потому что сигналы одной звезды не независимы. Для конформного варианта, кроме охвата по сигналам, приводится охват по звёздам: среднее по звёздам долей покрытых сигналов (star_mean) и доля звёзд, у которых покрыты все сигналы (star_all).\n\n")
    lines.append(ec.heading(2, 'Правило решения и выбор порогов'))
    lines.append('- CANDIDATE при p̂ ≥ t₊ и s ≤ s₀; FALSE при p̂ ≤ t₋ и s ≤ s₀; иначе REVIEW (функция abstention_masks из onyx_report.py; при t₊ = t₋ = 0,50 сигнал с p̂ = 0,50 получает CANDIDATE, как там).\n')
    lines.append(f"- Сетка: t₊ ∈ {{{', '.join(ec.fmt_num(v, 2) for v in cm.T_PLUS_GRID)}}}; t₋ ∈ {{{', '.join(ec.fmt_num(v, 2) for v in cm.T_MINUS_GRID)}}}; s₀ ∈ {{{', '.join(cm.s0_text(v) for v in cm.S0_GRID)}}}.\n")
    lines.append('- Условие на пару порогов. Оговорка задания «t₋ ≤ 1 − t₊» противоречит прежнему коду: select_abstention_thresholds (onyx_report.py) перебирает t₊ и t₋ независимо по сеткам t₊ ≥ 0,50 и t₋ ≤ 0,50 и допускает, например, t₊ = 0,60 при t₋ = 0,50. Поэтому взято условие прежнего кода: допустимы все пары сетки (t₋ ≤ 0,50 ≤ t₊), а также его требование не менее двух принятых сигналов.\n')
    lines.append('- Выбор: среди троек, удовлетворяющих критерию цели на калибровочной части, — максимальный охват; при равенстве — большая точность на принятых; затем меньший s₀ («без ограничения» считается наибольшим); затем более простая пара порогов: сначала ближе к симметричной (наименьшее |t₊ + t₋ − 1|), затем с бо́льшим зазором t₊ − t₋, затем с бо́льшим t₊.\n')
    lines.append('- Если ни одна тройка не удовлетворяет критерию, запасные пороги не подставляются: цель записывается как недостижимая на калибровочной части, а на тесте показывается только кривая «риск–охват».\n\n')
    lines.append(ec.heading(2, 'Конформный вариант (отдельная проверяемая альтернатива)'))
    lines.append('Split-conformal по калибровочной части. Оценка несоответствия — 1 − p̂(истинный класс), где p̂(1) = p̂, p̂(0) = 1 − p̂. Для α ∈ {0,10; 0,05} квантиль q̂ — k-я порядковая статистика оценок калибровки, k = ceil((n + 1)(1 − α)) (то есть эмпирический квантиль уровня ceil((n + 1)(1 − α))/n); при k > n q̂ = +∞. Варианты: общий (одна q̂ по всем сигналам калибровки) и по классам (Mondrian: q̂₀ и q̂₁ по сигналам своего класса). Множество предсказаний — классы c с 1 − p̂(c) ≤ q̂_c. Одноэлементное множество — автоматический вердикт (CANDIDATE для {1}, FALSE для {0}); двухэлементное или пустое — REVIEW. Квантили запоминаются в e34_frozen.json.\n\n')
    lines.append(ec.heading(2, 'Ранжирование по уверенности (для кривой «риск–охват» на тесте)'))
    for k, v in cm.RANKINGS.items():
        lines.append(f"- {v}\n")
    lines.append('\nКласс принятого сигнала — по порогу 0,5; число принятых при охвате C — ceil(C·n); при равной оценке — порядок сигналов (target_id, signal_index). Эталоны ранжируются по max(p, 1 − p). Калибровочная диаграмма — 5 равных корзин p̂ (reliability_table из onyx_report.py) на калибровочной и тестовой частях; перекалибровка вероятностей не выполняется.\n\n')
    lines.append(ec.heading(2, 'Эталоны (подгонка на «обучение + валидация», заморожены до теста)'))
    lines.append('1. Всегда класс большинства «обучения + валидации»; p = доля класса 1 в подгонке (одинакова для всех сигналов).\n')
    lines.append('2. Один признак — признак с наибольшим ROC-AUC на «обучение + валидация» среди 38 (ориентированный: max(AUC, 1 − AUC), пропуски заменены медианой). Оценка p — одномерная логистическая регрессия на sign(x)·log1p(|x|) после стандартизации (монотонна по x); порог — значение признака, при котором p = 0,5.\n')
    lines.append('3. Логистическая регрессия на четырёх признаках блока «Логистическая регрессия (4 признака)» из 3_demo_pipeline.py (список lr_features читается из исходника), с предобработкой get_ml_pipeline, LogisticRegression(random_state=42).\n')
    lines.append('4. Текущая система — ансамбль XGBoost из основного конвейера: get_ml_pipeline (медиана, log1p(max(x, 0)), RobustScaler) и fit_bootstrap_ensemble, 20 моделей, seed 42 (класс EnsembleModel из e2_compare.py).\n')
    lines.append(f"5. Одиночная модель выбранного в E2 семейства ({name}) без бэггинга, с гиперпараметрами E2 и с той же сборкой, что в E2 (e2_compare.build_estimator: импутация медианой и модель); справочная строка.\n\n")
    lines.append(ec.heading(2, 'Абляции E4'))
    lines.append(f"Для каждого варианта процедура повторяется целиком: подбор гиперпараметров {name} строго на обучающей части (12 испытаний, внутренняя StratifiedGroupKFold(3) по звёздам, критерий logloss, seed 42, пространство поиска SPACES[{fam}] из e2_compare.py — функция e2_compare.tune, как в E2), бэггинг 20 моделей на «обучение + валидация», пороги на калибровочной части по основной цели (а). Для A0 подбор повторяется для проверки, а замороженной моделью A0 служит основная система с гиперпараметрами из файла E2. Группы признаков — константы onyx_report.py: GEOMETRY_COLS, CENTROID_COLS, SECONDARY_COLS, STAR_FEATURE_COLS, DIAGNOSTIC_GROUPS.\n\n")
    lines.append('- A0 полная; A1 без transit_count, gap_fraction и n_transits_observed (n_transits_observed почти совпадает с transit_count); A2 без bls_period_d и duty_cycle (иначе период восстанавливается точно как bls_duration_d / duty_cycle; косвенно период остаётся в duration_ratio и bls_duration_d); A3 без CENTROID_COLS; A4 без SECONDARY_COLS (в модель из них входят только столбцы, не исключённые onyx_features.py); A5 = A3 + A4; A6 без STAR_FEATURE_COLS и без производных от параметров звезды implied_radius_rjup и duration_ratio; A7 = A3 + A4 + A1 + A2 одновременно.\n\n')
    lines.append(ec.heading(2, 'Порядок раскрытия теста'))
    lines.append('experiments/e34_test.py читает файл номеров тестовых звёзд только после проверки: этот файл закоммичен, рабочее дерево по нему и по e34_frozen.json чистое, sha256 сохранённых моделей совпадают с записанными в e34_frozen.json. Тест раскрывается один раз; повторный запуск помечается как «повторно, после просмотра теста».\n')
    return ''.join(lines)


def py(v):
    if isinstance(v, dict):
        return {str(k): py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [py(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return cm.json_float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def ids_sha(ids):
    return hashlib.sha256('|'.join(ids).encode('utf-8')).hexdigest()


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ec.ROOT)).replace('\\', '/')
    except ValueError:
        return path.name


def dump_model(obj, path):
    import joblib
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=0, protocol=4)
    return ec.sha256_file_norm(path)


def coverage_boot(y, v, groups, n_boot, seed):
    cov, prec = [], []
    for idx in ec.star_bootstrap_indices(groups, n_boot, seed):
        st = cm.accepted_stats(y[idx], v[idx])
        cov.append(st['coverage'])
        prec.append(st['precision'])
    return ec.percentile_ci(cov), ec.percentile_ci(prec)


def threshold_record(y, p, s, groups, target, n_boot, rows):
    best, n_ok = cm.select_thresholds(y, p, s, target, rows)
    if best is None:
        return {'reachable': False, 'n_triples_passing': 0}
    v = cm.verdicts(p, s, best['t_plus'], best['t_minus'], best['s0'])
    cov_ci, prec_ci = coverage_boot(y, v, groups, n_boot, ec.SEED)
    n_err, n_acc = best['n_errors'], best['n_accepted']
    return {'reachable': True, 'n_triples_passing': int(n_ok), 't_plus': best['t_plus'], 't_minus': best['t_minus'], 's0': best['s0'],
            'n': best['n'], 'n_accepted': n_acc, 'n_errors': n_err, 'n_candidate': int(np.sum(v == cm.VERDICT_POS)), 'n_false': int(np.sum(v == cm.VERDICT_NEG)),
            'coverage': best['coverage'], 'coverage_ci_star_boot': cov_ci, 'precision': best['precision'], 'precision_ci_wilson': wilson_interval(n_acc - n_err, n_acc),
            'precision_ci_star_boot': prec_ci, 'error_wilson_upper': wilson_interval(n_err, n_acc, z=cm.WILSON_Z)[1], 'wilson_z': cm.WILSON_Z,
            'star_level': cm.star_accepted_stats(y, v, groups)}


def s0_binding_record(p, s, th):
    if not th.get('reachable'):
        return {'reachable': False, 'n_pass_p_thresholds': None, 'n_cut_by_s0': None}
    p = np.asarray(p, dtype=float)
    n_pass = int(np.sum((p >= th['t_plus']) | (p <= th['t_minus'])))
    n_acc = int(np.sum(cm.verdicts(p, s, th['t_plus'], th['t_minus'], th['s0']) != cm.VERDICT_REVIEW))
    return {'reachable': True, 'n_pass_p_thresholds': n_pass, 'n_cut_by_s0': n_pass - n_acc, 's0': th['s0']}


def s0_binding_line(binding):
    parts = []
    for k in ['a', 'b', 'c']:
        r = binding[k]
        if r['reachable']:
            parts.append(f"{cm.TARGETS[k]['title']}: по p-порогам проходит {r['n_pass_p_thresholds']}, отсекается условием s ≤ s₀ ({cm.s0_text(r['s0'])}) {r['n_cut_by_s0']}")
        else:
            parts.append(f"{cm.TARGETS[k]['title']}: пороги не выбраны")
    return 'Влияние s₀ на калибровочной части (A0; только вывод, правило не менялось). ' + '; '.join(parts) + '.'


def tree_shap(model, X):
    import shap
    Xi = model.imputer.transform(X)
    parts = []
    for m in model.models:
        sv = shap.TreeExplainer(m).shap_values(Xi)
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 3:
            sv = sv[..., -1]
        parts.append(sv)
    return np.vstack(parts)


def reliability_figure(y, p, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    edges = np.linspace(0, 1, 6)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, 4)
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    ax.plot([0, 1], [0, 1], color=(0.710, 0.706, 0.678), lw=1, zorder=1)
    xs, ys, ns = [], [], []
    for b in range(5):
        m = idx == b
        if m.sum():
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    ax.plot(xs, ys, marker='o', color=(0.165, 0.471, 0.839), lw=1.6, zorder=3)
    for x, yy, n in zip(xs, ys, ns):
        ax.annotate(str(n), (x, yy), textcoords='offset points', xytext=(5, -10), fontsize=7, color=(0.333, 0.329, 0.306))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Средняя p̂ в корзине')
    ax.set_ylabel('Доля CONFIRMED в корзине')
    ax.grid(True, color=(0.902, 0.898, 0.878), lw=0.6)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def q_text(q, nd=4):
    v = cm.from_json_float(q)
    if math.isinf(v):
        return '+∞'
    if not math.isfinite(v):
        return 'н/д'
    if nd == 6:
        return f"{v:.6g}".replace('.', ',').replace('-', '−')
    return ec.fmt_num(v, nd)


def threshold_line(rec, name):
    if not rec['reachable']:
        return f"- {name}: **цель на калибровочной части недостижима** — ни одна тройка сетки не удовлетворяет критерию; запасные пороги не подставляются, на тесте будет только кривая «риск–охват».\n"
    sl = rec.get('star_level') or {}
    star_txt = (f" На уровне звёзд: принятые сигналы у {sl['n_stars_accepted']} звёзд из {sl['n_stars']}, звёзд хотя бы с одной ошибкой {sl['n_stars_with_error']}, верхняя граница Уилсона по звёздам {ec.fmt_num(sl['star_error_wilson_upper'])} (z = 1,96)." if sl else '')
    return (f"- {name}: t₊ = {ec.fmt_num(rec['t_plus'], 2)}, t₋ = {ec.fmt_num(rec['t_minus'], 2)}, s₀ = {cm.s0_text(rec['s0'])}; принято {rec['n_accepted']} из {rec['n']} "
            f"(CANDIDATE {rec['n_candidate']}, FALSE {rec['n_false']}), ошибок {rec['n_errors']}; охват {ec.fmt_ci(rec['coverage'], rec['coverage_ci_star_boot'])} (бутстреп по звёздам); "
            f"точность на принятых {ec.fmt_num(rec['precision'])} (Уилсон {ec.fmt_num(rec['precision_ci_wilson'][0])}; {ec.fmt_num(rec['precision_ci_wilson'][1])}; бутстреп по звёздам {ec.fmt_num(rec['precision_ci_star_boot'][0])}; {ec.fmt_num(rec['precision_ci_star_boot'][1])}); "
            f"верхняя граница Уилсона доли ошибок {ec.fmt_num(rec['error_wilson_upper'])} (z = 1,96); троек, удовлетворяющих критерию: {rec['n_triples_passing']}.{star_txt}\n")


def results_md(fr, calib_df, rel_calib, shap_tab):
    d = fr['data']
    lines = ['\n' + ec.heading(2, 'Результаты на калибровочной части (дописаны расчётом)')]
    lines.append(f"Система A0: {fr['system']['name']}; выбор E2 ({cm.E2_SUMMARY_FILE}, поле {cm.E2_CHOICE_KEY}) = '{fr['system']['e2_chosen']}', совпадает с SELECTED_FAMILY.\n\n")
    lines.append(f"Подгонка: {d['n_fit']} сигналов на {d['n_fit_stars']} звёздах (CONFIRMED {d['n_fit_pos']}, FALSE POSITIVE {d['n_fit'] - d['n_fit_pos']}). Калибровочная часть: {d['n_calib']} сигналов на {d['n_calib_stars']} звёздах (CONFIRMED {d['n_calib_pos']}, FALSE POSITIVE {d['n_calib'] - d['n_calib_pos']}). Звёзды подгонки и калибровки не пересекаются.\n\n")
    a0 = fr['variants']['A0']
    lines.append(f"Гиперпараметры A0 (из E2): `{json.dumps(a0['params'], ensure_ascii=False)}`. Повторный подбор на обучающей части дал {'те же значения' if a0['tuned_equals_e2'] else 'другие значения: ' + json.dumps(a0['tuned_params'], ensure_ascii=False)}.\n\n")
    lines.append(f"Межмодельный разброс s на калибровке: медиана {ec.fmt_num(float(np.median(calib_df['s_A0'])))}, 90-й перцентиль {ec.fmt_num(float(np.percentile(calib_df['s_A0'], 90)))}, максимум {ec.fmt_num(float(calib_df['s_A0'].max()))}.\n\n")
    lines.append(ec.heading(3, 'Пороги основной системы A0'))
    for k in ['a', 'b', 'c']:
        lines.append(threshold_line(a0['thresholds'][k], cm.TARGETS[k]['title']))
    lines.append('\n' + s0_binding_line(fr['s0_binding']))
    lines.append(f"\n**Оговорка.** Пороги выбраны перебором {len(cm.T_PLUS_GRID) * len(cm.T_MINUS_GRID) * len(cm.S0_GRID)} троек на {d['n_calib']} сигналах ({d['n_calib_stars']} звёздах) и проверены на тех же сигналах, поэтому охват и точность на калибровке оптимистичны (выбор по максимуму на малой выборке); несмещённая оценка — только тестовая часть. Интервал Уилсона считает сигналы независимыми, хотя часть звёзд даёт несколько сигналов; поэтому рядом приведена оценка по звёздам. Интервал Уилсона — с {cm.WILSON_Z_NOTE}.\n\n")
    lines.append(ec.heading(3, 'Конформный вариант A0'))
    rows = []
    for key, c in fr['conformal'].items():
        st = c['calib_stats']
        rows.append({'Вариант': ('общий' if c['kind'] == 'common' else 'по классам (Mondrian)'), 'α': ec.fmt_num(c['alpha'], 2),
                     'q̂ (класс 0 / класс 1)': f"{q_text(c['q0'])} / {q_text(c['q1'])}",
                     'Охват множеств на калибровке': ec.fmt_num(st['set_coverage']), 'Одноэлементных': f"{st['n_single']} из {st['n']}", 'Ошибок среди одноэлементных': st['single_errors'],
                     'Пустых / двухэлементных': f"{st['n_empty']} / {st['n_both']}",
                     'Охват по звёздам star_mean / star_all': (f"{ec.fmt_num(c['calib_star_coverage']['star_mean'])} / {ec.fmt_num(c['calib_star_coverage']['star_all'])}" if c.get('calib_star_coverage') else 'н/д')})
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\nНа калибровочной части охват множеств не ниже 1 − α по построению; проверка — на тесте. Обменность при разбиении по звёздам выполняется для звёзд, а не для сигналов, поэтому охват по звёздам приведён справочно.\n\n')
    lines.append(ec.heading(3, 'Калибровочная диаграмма A0 на калибровочной части (5 корзин)'))
    lines.append(ec.md_table(rel_calib))
    lines.append(f"\nОценка Брайера на калибровке: {ec.fmt_num(fr['calib_brier_A0'])}. Перекалибровка не выполнялась. Рисунок: reliability_calib.png.\n\n")
    lines.append(ec.heading(3, 'Абляции: пороги по цели (а) на калибровочной части'))
    rows = []
    for k, v in fr['variants'].items():
        th = v['thresholds']['a']
        rows.append({'Вариант': v['title'], 'Признаков': v['n_features'], 'Удалены': ', '.join(v['removed']) or '—',
                     'Пороги (t₊ / t₋ / s₀)': f"{ec.fmt_num(th['t_plus'], 2)} / {ec.fmt_num(th['t_minus'], 2)} / {cm.s0_text(th['s0'])}" if th['reachable'] else 'цель недостижима',
                     'Охват на калибровке': f"{ec.fmt_num(th['coverage'])} ({th['n_accepted']}/{th['n']})" if th['reachable'] else '—',
                     'Точность на принятых': ec.fmt_num(th['precision']) if th['reachable'] else '—', 'Гиперпараметры': '`' + json.dumps(v['params'], ensure_ascii=False) + '`'})
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\nПолные списки оставшихся признаков каждого варианта — в e34_frozen.json (variants.*.features).\n\n')
    lines.append(ec.heading(3, 'Эталоны'))
    b = fr['baselines']
    lines.append(f"- {BASELINE_NAMES['majority']}: класс {'CONFIRMED' if b['majority']['majority_class'] == 1 else 'FALSE POSITIVE'}, p = {ec.fmt_num(b['majority']['p'])}.\n")
    sf = b['single_feature']
    lines.append(f"- {BASELINE_NAMES['single_feature']}: {sf['feature']} (ориентированный ROC-AUC на подгонке {ec.fmt_num(sf['fit_auc'])}, направление «{sf['direction']}»), порог p = 0,5 при {sf['feature']} {sf['direction']} {q_text(sf['threshold'], 6)}.\n")
    lines.append(f"- {BASELINE_NAMES['lr4']}: признаки {', '.join(b['lr4']['features'])}.\n")
    lines.append(f"- {BASELINE_NAMES['xgb_ens']}: {b['xgb_ens']['n_models']} моделей.\n")
    lines.append(f"- {BASELINE_NAMES['single_selected']}: гиперпараметры E2 (params.{b['single_selected']['family']}).\n\n")
    lines.append(ec.heading(3, 'Важность признаков A0 (средний |SHAP|, сигналы «обучение + валидация»)'))
    lines.append(ec.md_table(pd.DataFrame({'Место': shap_tab['Место'].head(10), 'Признак': shap_tab['Признак'].head(10), 'Средний модуль SHAP': [ec.fmt_num(v, 4) for v in shap_tab['mean_abs_shap'].head(10)], 'Доля от суммы': [str(v).replace('.', ',') for v in shap_tab['Доля от суммы по всем признакам'].head(10)]})))
    lines.append(f"\nTreeExplainer на каждой из {cm.N_BAG} моделей бэггинга (лог-шансы), среднее |SHAP| по сигналам подгонки и по моделям. На тестовой части SHAP не считался.\n\n")
    lines.append(ec.heading(3, 'Хеши'))
    lines.append(f"Модели в {cm.FROZEN_SUBDIR}/ (joblib, в git не входят), sha256 записаны в e34_frozen.json. Предсказания p̂ и s на калибровке: {cm.CALIB_PRED_FILE}, sha256 `{fr['calib_predictions_sha256']}`.\n")
    return ''.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='E3/E4: fit and freeze the final system, thresholds, conformal quantiles, baselines and ablations before the test part')
    ap.add_argument('--run-dir', default=str(ec.RUN_DIR))
    ap.add_argument('--split-dir', default=str(ec.OUT_DIR))
    ec.add_features_dir_arg(ap)
    ap.add_argument('--out-dir', default=str(cm.E3_OUT_DIR))
    ap.add_argument('--n-boot', type=int, default=cm.N_BOOT)
    ap.add_argument('--declare-only', action='store_true')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    split = Path(args.split_dir)
    fam = cm.SELECTED_FAMILY
    e2_chosen = e2_selected_family(split)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.declare_only:
        ec.write_text(out / cm.DECISION_FILE, declaration_md())
        return
    frozen_dir = out / cm.FROZEN_SUBDIR
    feat_path = ec.features_dir(args.run_dir, args.features_dir) / 'features_demo.csv'
    features = ec.read_features(feat_path)
    cols = ec.model_feature_columns(features)
    listed = json.loads((split / ec.FEATURE_LIST_FILE).read_text(encoding='utf-8'))['features']
    if cols != listed:
        raise SystemExit('feature columns differ from e1_feature_columns.json')
    ids = {part: cm.load_split_ids(split, part) for part in (ec.PART_TRAIN, ec.PART_VAL, ec.PART_CALIB)}
    if (ids[ec.PART_TRAIN] & ids[ec.PART_CALIB]) or (ids[ec.PART_VAL] & ids[ec.PART_CALIB]) or (ids[ec.PART_TRAIN] & ids[ec.PART_VAL]):
        raise SystemExit('split parts overlap')
    df_tr = cm.labeled_signals(features, ids[ec.PART_TRAIN])
    df_fit = cm.labeled_signals(features, ids[ec.PART_TRAIN] | ids[ec.PART_VAL])
    df_ca = cm.labeled_signals(features, ids[ec.PART_CALIB])
    Xtr, ytr, gtr = df_tr[cols].values.astype(float), df_tr['y'].values.astype(int), df_tr['target_id'].astype(str).values
    Xf, yf, gf = df_fit[cols].values.astype(float), df_fit['y'].values.astype(int), df_fit['target_id'].astype(str).values
    Xc, yc, gc = df_ca[cols].values.astype(float), df_ca['y'].values.astype(int), df_ca['target_id'].astype(str).values
    params_path = split / 'e2_best_params.json'
    e2_all_params = json.loads(params_path.read_text(encoding='utf-8'))['params']
    if fam not in e2_all_params:
        raise FamilyMismatch(f"e34_freeze.py остановлен: в {params_path.name} нет гиперпараметров params.{fam} выбранного семейства")
    e2_params = e2_all_params[fam]
    variants = cm.variant_definitions(cols)
    calib = pd.DataFrame({'signal_id': df_ca['signal_id'].values, 'target_id': gc, 'y': yc})
    vrec = {}
    models = {}
    for key, var in variants.items():
        idx = [cols.index(c) for c in var['features']]
        tuned, trials, _ = e2.tune(fam, Xtr[:, idx], ytr, gtr, ec.SEED)
        tuned = {k: e2.py(v) for k, v in tuned.items()}
        params = dict(e2_params) if key == 'A0' else tuned
        model = cm.BaggedModel(fam, params, seed=ec.SEED, n_models=cm.N_BAG).fit(Xf[:, idx], yf, gf)
        models[key] = model
        p, s = model.predict_all(Xc[:, idx])
        calib[f"p_{key}"] = p
        calib[f"s_{key}"] = s
        rows = cm.grid_search(yc, p, s)
        th = {k: threshold_record(yc, p, s, gc, cm.TARGETS[k], args.n_boot, rows) for k in cm.TARGETS}
        for k in cm.TARGETS:
            if th[k]['reachable']:
                calib[f"verdict_{key}_{k}"] = cm.verdicts(p, s, th[k]['t_plus'], th[k]['t_minus'], th[k]['s0'])
        fname = f"bag_{fam}_{key}.joblib"
        sha = dump_model({'variant': key, 'features': var['features'], 'model': model}, frozen_dir / fname)
        bag_stars = sorted(set(s for b in model.bag_stars for s in b))
        vrec[key] = {'title': var['title'], 'removed': var['removed'], 'n_features': len(var['features']), 'features': var['features'], 'params': params,
                     'params_source': f"e2_best_params.json: params.{fam}" if key == 'A0' else 'e2_compare.tune на обучающей части', 'tuned_params': tuned,
                     'tuned_equals_e2': tuned == e2_params, 'tuning_trials': [{'trial': t['trial'], 'logloss': t['logloss'], 'params': t['params']} for t in trials],
                     'bag_random_states': [int(m.random_state) for m in model.models], 'bag_star_union_sha256': ids_sha(bag_stars), 'n_bag_stars_union': len(bag_stars),
                     'model_file': f"{cm.FROZEN_SUBDIR}/{fname}", 'model_sha256': sha, 'thresholds': th}
        if set(bag_stars) - set(gf):
            raise SystemExit('bagging used stars outside the fit part')
        print(key, len(var['features']), 'thresholds a:', {k: th['a'].get(k) for k in ['t_plus', 't_minus', 's0', 'coverage', 'precision']}, flush=True)
    pA, sA = calib['p_A0'].values, calib['s_A0'].values
    s0_binding = {k: s0_binding_record(pA, sA, vrec['A0']['thresholds'][k]) for k in cm.TARGETS}
    conformal = {}
    for kind in cm.CONFORMAL_KINDS:
        for alpha in cm.CONFORMAL_ALPHAS:
            cp = cm.fit_conformal(yc, pA, alpha, kind)
            cp['calib_stats'] = cm.conformal_stats(yc, pA, cp)
            cp['calib_star_coverage'] = cm.conformal_star_coverage(yc, pA, cp, gc)
            conformal[f"{kind}_{alpha:.2f}"] = cp
            calib[f"conformal_{kind}_{alpha:.2f}"] = cm.conformal_verdicts(pA, cp)
    base = {}
    demo = ec.load_demo_module()
    from sklearn.linear_model import LogisticRegression
    maj = cm.ConstantBaseline().fit(yf)
    base['majority'] = {'p': maj.p, 'majority_class': maj.majority, 'obj': maj}
    (feat, auc, direction), all_auc = cm.best_single_feature(df_fit, cols)
    sf = cm.SingleFeatureBaseline(feat, seed=ec.SEED).fit(df_fit[feat].values, yf)
    base['single_feature'] = {'feature': feat, 'fit_auc': auc, 'direction': sf.direction, 'auc_direction': direction, 'threshold': sf.threshold,
                              'all_features_auc': {c: a for c, a, _ in all_auc}, 'obj': sf}
    lr_cols = cm.lr_baseline_features()
    lr = demo.get_ml_pipeline(LogisticRegression(random_state=ec.SEED)).fit(df_fit[lr_cols].values, yf)
    base['lr4'] = {'features': lr_cols, 'obj': lr}
    ens = e2.EnsembleModel(ec.SEED).fit(Xf, yf, gf)
    base['xgb_ens'] = {'n_models': ens.n_models, 'obj': ens}
    single = e2.build_estimator(fam, e2_params, ec.SEED).fit(Xf, yf)
    base['single_selected'] = {'family': fam, 'params': e2_params, 'obj': single}
    brec = {}
    for k in BASELINES:
        obj = base[k].pop('obj')
        fname = f"baseline_{k}.joblib"
        sha = dump_model({'baseline': k, 'features': cols, 'obj': obj}, frozen_dir / fname)
        brec[k] = dict(base[k], name=BASELINE_NAMES[k], model_file=f"{cm.FROZEN_SUBDIR}/{fname}", model_sha256=sha)
    calib_path = out / cm.CALIB_PRED_FILE
    calib.to_csv(calib_path, index=False, encoding='utf-8', lineterminator='\n', float_format='%.10g')
    rel_calib = reliability_table(yc, pA, n_bins=5)
    reliability_figure(yc.astype(float), pA, out / 'reliability_calib.png', 'Надёжность p̂ системы A0, калибровочная часть')
    sv = tree_shap(models['A0'], Xf)
    shap_tab, n_shap = mean_abs_shap_table(sv, cols, top=len(cols))
    shap_tab.to_csv(out / 'shap_a0_fit.csv', index=False, encoding='utf-8', lineterminator='\n')
    fr = {
        'seed': ec.SEED,
        'system': {'name': f"бэггинг {cm.SELECTED_FAMILY_NAME} по звёздам", 'family': fam, 'e2_chosen': e2_chosen, 'family_source': f"{cm.E2_SUMMARY_FILE}: {cm.E2_CHOICE_KEY}", 'n_models': cm.N_BAG, 'imputation': 'median', 'transform': 'нет', 'fit_parts': [ec.PART_TRAIN, ec.PART_VAL],
                   'p_hat': 'среднее вероятностей моделей', 's': 'стандартное отклонение вероятностей между моделями (ddof=0)'},
        'data': {'features_file': display_path(feat_path), 'features_sha256': ec.sha256_file_norm(feat_path),
                 'e1_split_stars_sha256': ec.sha256_file_norm(split / ec.SPLIT_STARS_FILE), 'split_calib_ids_sha256': ec.sha256_file_norm(split / cm.CALIB_IDS_FILE),
                 'e2_best_params_sha256': ec.sha256_file_norm(params_path), 'e2_summary_sha256': ec.sha256_file_norm(split / cm.E2_SUMMARY_FILE), 'hash_method': 'sha256_file_norm', 'feature_columns': cols,
                 'n_train': int(len(df_tr)), 'n_fit': int(len(df_fit)), 'n_fit_stars': int(len(set(gf))), 'n_fit_pos': int(yf.sum()),
                 'n_calib': int(len(df_ca)), 'n_calib_stars': int(len(set(gc))), 'n_calib_pos': int(yc.sum()),
                 'fit_signal_ids_sha256': ids_sha(list(df_fit['signal_id'])), 'calib_signal_ids_sha256': ids_sha(list(df_ca['signal_id']))},
        'grid': {'t_plus': list(cm.T_PLUS_GRID), 't_minus': list(cm.T_MINUS_GRID), 's0': list(cm.S0_GRID), 'pair_condition': 'все пары сетки (условие select_abstention_thresholds)', 'min_accepted': cm.MIN_ACCEPTED},
        'targets': cm.TARGETS, 'primary_target': cm.PRIMARY,
        'rankings': cm.RANKINGS,
        'variants': vrec,
        's0_binding': s0_binding,
        'conformal': conformal,
        'baselines': brec,
        'shap_a0_top10': [{'feature': r['Признак'], 'mean_abs_shap': r['mean_abs_shap'], 'share': r['Доля от суммы по всем признакам']} for _, r in shap_tab.head(10).iterrows()],
        'calib_brier_A0': ec.brier(yc, pA),
        'calib_predictions_file': cm.CALIB_PRED_FILE, 'calib_predictions_sha256': ec.sha256_file_norm(calib_path),
        'wilson_z': cm.WILSON_Z,
        'code_sha256': {n: ec.sha256_file_norm(Path(__file__).resolve().parent / n) for n in CODE_FILES},
        'packages': ec.package_versions(),
    }
    fr = py(fr)
    ec.write_json(out / cm.FROZEN_FILE, fr)
    ec.write_text(out / cm.DECISION_FILE, declaration_md() + results_md(fr, calib, rel_calib, shap_tab))
    print('frozen.json sha256', ec.sha256_file_norm(out / cm.FROZEN_FILE), 'calib sha256', fr['calib_predictions_sha256'], flush=True)


if __name__ == '__main__':
    main()
