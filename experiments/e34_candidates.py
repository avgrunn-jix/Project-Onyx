import argparse
import os
import sys
import warnings
from pathlib import Path

for _v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e34_common as cm
import e34_test as et
import exp_common as ec


def quartiles(v):
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return f"Q1 = {ec.fmt_num(q[0])}, медиана = {ec.fmt_num(q[1])}, Q3 = {ec.fmt_num(q[2])} (минимум {ec.fmt_num(float(np.min(v)))}, максимум {ec.fmt_num(float(np.max(v)))})"


def main(argv=None):
    ap = argparse.ArgumentParser(description='Verdicts of the frozen A0 system on CANDIDATE signals (no true labels)')
    ap.add_argument('--run-dir', default=str(ec.RUN_DIR))
    ap.add_argument('--split-dir', default=str(ec.OUT_DIR))
    ec.add_features_dir_arg(ap)
    ap.add_argument('--out-dir', default=str(cm.E3_OUT_DIR))
    ap.add_argument('--repo-root', default=str(ec.ROOT))
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    out = Path(args.out_dir)
    try:
        frozen, decision_commit = et.guard(out, args.repo_root, args.split_dir, args.run_dir, args.features_dir)
    except et.GuardError as exc:
        raise SystemExit('e34_candidates.py отказывается работать: ' + str(exc))
    feat_path = ec.features_dir(args.run_dir, args.features_dir) / 'features_demo.csv'
    if not ec.hash_matches(feat_path, frozen['data']['features_sha256']):
        raise SystemExit('файл признаков отличается от замороженного')
    features = ec.read_features(feat_path)
    cand = cm.sort_signals(features[ec.candidate_mask(features)].copy())
    variants, _ = et.load_models(out, frozen)
    m = variants['A0']
    p, s = m['model'].predict_all(cand[m['features']].values.astype(float))
    th = et.th_from_json(frozen['variants']['A0']['thresholds'][cm.PRIMARY])
    part = et.star_parts(args.split_dir)
    res = pd.DataFrame({'signal_id': cand['signal_id'].values, 'target_id': cand['target_id'].values, 'bls_period_d': cand['bls_period_d'].values,
                        'bls_depth_ppm': cand['bls_depth_ppm'].values, 'bls_depth_snr': cand['bls_depth_snr'].values, 'p_hat': p, 's': s,
                        'часть_звезды': [part.get(t, '') for t in cand['target_id']]})
    res['вердикт_a'] = cm.verdicts(p, s, th['t_plus'], th['t_minus'], th['s0']) if th['reachable'] else 'нет порогов'
    for key, cp in frozen['conformal'].items():
        cpf = dict(cp, q0=cm.from_json_float(cp['q0']), q1=cm.from_json_float(cp['q1']))
        res[f"конформный_{key}"] = cm.conformal_verdicts(p, cpf)
    res.to_csv(out / 'candidate_verdicts.csv', index=False, encoding='utf-8', lineterminator='\n', float_format='%.10g')
    lines = [ec.heading(1, 'Вердикты замороженной системы A0 на сигналах CANDIDATE')]
    lines.append('**У этих сигналов нет истинных меток** (диспозиция KOI — CANDIDATE), поэтому числа ниже — распределение вердиктов, а не точность. В обучении, калибровке, выборе порогов и метриках они не участвовали.\n\n')
    lines.append(f"Сигналов: {len(res)} на {res['target_id'].nunique()} звёздах. Система A0 и пороги цели (а) взяты из e34_frozen.json (защитная проверка пройдена, коммит {cm.DECISION_FILE}: {decision_commit[:7]}).\n\n")
    if th['reachable']:
        lines.append(f"Пороги (а): {et.fmt_th(th)}.\n\n")
        vc = res['вердикт_a'].value_counts()
        lines.append(ec.md_table(pd.DataFrame([{'Вердикт': v, 'Сигналов': int(vc.get(v, 0)), 'Доля': ec.fmt_num(float(vc.get(v, 0)) / len(res))} for v in (cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW)])))
    else:
        lines.append('Цель (а) на калибровке недостижима, вердиктов по порогам нет.\n')
    lines.append(f"\n- Квартили p̂: {quartiles(p)}.\n- Квартили s: {quartiles(s)}.\n\n")
    lines.append(ec.heading(2, 'По частям разбиения звезды'))
    rows = []
    for prt, sub in res.groupby('часть_звезды'):
        row = {'Часть': prt or 'не назначена', 'Сигналов': len(sub), 'Звёзд': sub['target_id'].nunique()}
        if th['reachable']:
            for v in (cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW):
                row[v] = int(np.sum(sub['вердикт_a'] == v))
        row['медиана p̂'] = ec.fmt_num(float(sub['p_hat'].median()))
        rows.append(row)
    lines.append(ec.md_table(pd.DataFrame(rows)))
    lines.append('\nЧасть звезды взята из e1_split_stars.csv, для калибровочной и тестовой частей — из split_calib_ids.csv и split_test_ids.csv (только номера звёзд; меток этот скрипт не использует). Звёзды «только CANDIDATE» распределены по частям в E1 хешем target_id.\n\n')
    lines.append(ec.heading(2, 'Конформный вариант'))
    rows = []
    for key, cp in frozen['conformal'].items():
        vc = res[f"конформный_{key}"].value_counts()
        rows.append({'Вариант': 'общий' if cp['kind'] == 'common' else 'по классам (Mondrian)', 'α': ec.fmt_num(cp['alpha'], 2), **{v: int(vc.get(v, 0)) for v in (cm.VERDICT_POS, cm.VERDICT_NEG, cm.VERDICT_REVIEW)}})
    lines.append(ec.md_table(pd.DataFrame(rows)))
    ec.write_text(out / 'candidate_verdicts.md', ''.join(lines))
    print('candidates', len(res), res['вердикт_a'].value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    main()
