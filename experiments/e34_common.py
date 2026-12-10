import ast
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp_common as ec
from onyx_report import BOTH_DIAGNOSTIC_NAME, CENTROID_COLS, DIAGNOSTIC_GROUPS, GEOMETRY_COLS, SECONDARY_COLS, STAR_FEATURE_COLS, abstention_masks, wilson_interval

E3_OUT_DIR = ec.ROOT / 'outputs' / 'experiments' / 'e3_e4'
FROZEN_SUBDIR = 'frozen'
DECISION_FILE = 'E34_decision.md'
FROZEN_FILE = 'e34_frozen.json'
CALIB_PRED_FILE = 'e34_calib_predictions.csv'
CALIB_IDS_FILE = 'split_calib_ids.csv'
PART_FIT = 'обучение + валидация'

SEED = ec.SEED
N_BAG = 20
N_BOOT = 1000

SELECTED_FAMILY = 'xgb'
FAMILY_TITLES = {'xgb': 'XGBoost', 'lgbm': 'LightGBM', 'rf': 'Random Forest'}
SELECTED_FAMILY_NAME = FAMILY_TITLES[SELECTED_FAMILY]
BAGGED_FAMILIES = tuple(FAMILY_TITLES)
E2_SUMMARY_FILE = 'e2_summary.json'
E2_CHOICE_KEY = 'chosen'

T_PLUS_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
T_MINUS_GRID = tuple(round(0.50 - 0.05 * i, 2) for i in range(10))
S0_GRID = (0.05, 0.10, 0.15, 0.20, 0.30, math.inf)
MIN_ACCEPTED = 2

TARGETS = {
    'a': {'max_error': 0.10, 'criterion': 'wilson', 'title': '(а) доля ошибок среди принятых ≤ 0,10 по верхней границе 95% интервала Уилсона', 'primary': True},
    'b': {'max_error': 0.05, 'criterion': 'wilson', 'title': '(б) доля ошибок среди принятых ≤ 0,05 по верхней границе 95% интервала Уилсона', 'primary': False},
    'c': {'max_error': 0.10, 'criterion': 'point', 'title': '(в) доля ошибок среди принятых ≤ 0,10 по точечной оценке', 'primary': False},
}
PRIMARY = 'a'
CONFORMAL_ALPHAS = (0.10, 0.05)
CONFORMAL_KINDS = ('common', 'mondrian')
RANKINGS = {
    'conf': 'max(p̂, 1−p̂)',
    'neg_s': '−s',
    'conf_minus_s': 'max(p̂, 1−p̂) − s',
}

VERDICT_POS = 'CANDIDATE'
VERDICT_NEG = 'FALSE'
VERDICT_REVIEW = 'REVIEW'

PERIOD_COL = 'bls_period_d'
WILSON_Z = 1.96
WILSON_Z_NOTE = 'z = 1,96: верхняя граница двустороннего 95% интервала Уилсона, то есть односторонний уровень 97,5%'
ABLATION_GEOMETRY_COLS = list(GEOMETRY_COLS) + ['n_transits_observed']
ABLATION_PERIOD_COLS = [PERIOD_COL, 'duty_cycle']
ABLATION_STAR_DERIVED_COLS = ['implied_radius_rjup', 'duration_ratio']


def unique_cols(cols):
    out = []
    for c in cols:
        if c not in out:
            out.append(c)
    return out


def variant_definitions(feature_cols):
    centroid = [c for c in CENTROID_COLS if c in feature_cols]
    secondary = [c for c in SECONDARY_COLS if c in feature_cols]
    both = unique_cols(centroid + secondary)
    geometry = [c for c in ABLATION_GEOMETRY_COLS if c in feature_cols]
    period = [c for c in ABLATION_PERIOD_COLS if c in feature_cols]
    star = [c for c in list(STAR_FEATURE_COLS) + ABLATION_STAR_DERIVED_COLS if c in feature_cols]
    removed = {
        'A0': [],
        'A1': geometry,
        'A2': period,
        'A3': centroid,
        'A4': secondary,
        'A5': both,
        'A6': star,
        'A7': unique_cols(centroid + secondary + geometry + period),
    }
    titles = {
        'A0': 'A0 полная',
        'A1': 'A1 без transit_count, gap_fraction и n_transits_observed',
        'A2': 'A2 без bls_period_d и duty_cycle',
        'A3': 'A3 без центроидных (CENTROID_COLS)',
        'A4': 'A4 без вторичного затмения и чёт-нечёт (SECONDARY_COLS)',
        'A5': 'A5 ' + BOTH_DIAGNOSTIC_NAME[0].lower() + BOTH_DIAGNOSTIC_NAME[1:],
        'A6': 'A6 без звёздных признаков (STAR_FEATURE_COLS) и производных implied_radius_rjup, duration_ratio',
        'A7': 'A7 минимальный независимый набор (A3 + A4 + A1 + A2)',
    }
    out = {}
    for k, rem in removed.items():
        kept = [c for c in feature_cols if c not in set(rem)]
        out[k] = {'title': titles[k], 'removed': list(rem), 'features': kept}
    return out


def lr_baseline_features():
    src = (ec.ROOT / '3_demo_pipeline.py').read_text(encoding='utf-8')
    m = re.search(r"lr_features = \[c for c in (\[[^\]]*\]) if c in", src)
    if not m:
        raise RuntimeError('lr_features list not found in 3_demo_pipeline.py')
    return list(ast.literal_eval(m.group(1)))


def load_split_ids(split_dir, part):
    split_dir = Path(split_dir)
    if part in (ec.PART_TRAIN, ec.PART_VAL):
        stars = pd.read_csv(split_dir / ec.SPLIT_STARS_FILE, dtype={'target_id': str})
        return set(stars.loc[(stars['часть'] == part) & (stars['роль'] == 'размеченная'), 'target_id'])
    if part == ec.PART_CALIB:
        ids = pd.read_csv(split_dir / CALIB_IDS_FILE, dtype={'target_id': str})
        return set(ids.loc[ids['роль'] == 'размеченная', 'target_id'])
    raise ValueError('only the training, validation and calibration parts can be loaded here')


def sort_signals(df):
    return df.sort_values(['target_id', 'signal_index'], key=lambda s: s.astype(int) if s.name == 'target_id' else s).reset_index(drop=True)


def labeled_signals(features, ids):
    df = features[ec.labeled_mask(features) & features['target_id'].isin(ids)].copy()
    df['y'] = (df['label'] == ec.LABEL_POS).astype(int)
    return sort_signals(df)


def class_majority(y):
    y = np.asarray(y).astype(int)
    return 1 if y.mean() > 0.5 else 0


def family_estimator(family, params, seed):
    import e2_compare as e2
    if family not in BAGGED_FAMILIES:
        raise ValueError(f"star bagging supports only tree families {BAGGED_FAMILIES}, got {family!r}")
    return e2.build_estimator(family, params, seed).named_steps['m']


class BaggedModel:
    def __init__(self, family, params, seed=SEED, n_models=N_BAG):
        if family not in BAGGED_FAMILIES:
            raise ValueError(f"star bagging supports only tree families {BAGGED_FAMILIES}, got {family!r}")
        self.family = family
        self.params = dict(params)
        self.seed = int(seed)
        self.n_models = int(n_models)

    def bags(self, y, groups):
        y = np.asarray(y).astype(int)
        groups = np.asarray(groups).astype(str)
        uniq, members = ec.star_index_map(groups)
        rng = np.random.RandomState(self.seed)
        out = []
        for _ in range(self.n_models):
            for _attempt in range(1000):
                pick = rng.randint(0, len(uniq), size=len(uniq))
                idx = np.concatenate([members[i] for i in pick])
                if len(np.unique(y[idx])) == 2:
                    break
            out.append((idx, uniq[pick], int(rng.randint(0, 2 ** 31 - 1))))
        return out

    def fit(self, X, y, groups):
        y = np.asarray(y).astype(int)
        self.imputer = SimpleImputer(strategy='median').fit(X)
        Xi = self.imputer.transform(X)
        self.models = []
        self.bag_stars = []
        for idx, stars, rs in self.bags(y, groups):
            m = family_estimator(self.family, self.params, rs)
            m.fit(Xi[idx], y[idx])
            self.models.append(m)
            self.bag_stars.append(sorted(set(str(s) for s in stars)))
        return self

    def predict_members(self, X):
        Xi = self.imputer.transform(X)
        return np.array([m.predict_proba(Xi)[:, 1] for m in self.models])

    def predict_all(self, X):
        preds = self.predict_members(X)
        return preds.mean(axis=0), preds.std(axis=0)


class BaggedLGBM(BaggedModel):
    family = 'lgbm'

    def __init__(self, params, seed=SEED, n_models=N_BAG):
        super().__init__('lgbm', params, seed, n_models)


class SingleFeatureBaseline:
    def __init__(self, feature, seed=SEED):
        self.feature = feature
        self.seed = seed

    @staticmethod
    def slog(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, x, y):
        from sklearn.linear_model import LogisticRegression
        x = np.asarray(x, dtype=float)
        self.median = float(np.nanmedian(x))
        z = self.slog(np.where(np.isfinite(x), x, self.median))
        self.mu = float(z.mean())
        self.sd = float(z.std()) or 1.0
        self.lr = LogisticRegression(random_state=self.seed, max_iter=5000).fit(((z - self.mu) / self.sd).reshape(-1, 1), np.asarray(y).astype(int))
        w = float(self.lr.coef_[0, 0])
        b = float(self.lr.intercept_[0])
        zt = (-b / w) * self.sd + self.mu if w != 0 else float('nan')
        self.threshold = float(np.sign(zt) * np.expm1(abs(zt))) if np.isfinite(zt) else float('nan')
        self.direction = '>=' if w > 0 else '<'
        return self

    def predict_all(self, x):
        x = np.asarray(x, dtype=float)
        z = self.slog(np.where(np.isfinite(x), x, self.median))
        return self.lr.predict_proba(((z - self.mu) / self.sd).reshape(-1, 1))[:, 1], None


class ConstantBaseline:
    def fit(self, y):
        self.p = float(np.mean(np.asarray(y).astype(int)))
        self.majority = class_majority(y)
        return self

    def predict_all(self, n):
        return np.full(int(n), self.p), None


def oriented_auc_value(y, x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    xi = np.where(np.isfinite(x), x, med)
    a = ec.roc_auc(y, xi)
    return (a, '>=') if a >= 0.5 else (1.0 - a, '<')


def best_single_feature(df, cols):
    y = df['y'].values.astype(int)
    rows = [(c,) + oriented_auc_value(y, df[c].values) for c in cols]
    best = max(range(len(rows)), key=lambda i: (rows[i][1], -i))
    return rows[best], rows


def verdicts(p, s, t_plus, t_minus, s0):
    cand, accepted = abstention_masks(p, s, t_plus, t_minus, s0)
    out = np.full(len(np.asarray(p)), VERDICT_REVIEW, dtype=object)
    out[accepted & ~cand] = VERDICT_NEG
    out[cand] = VERDICT_POS
    return out


def accepted_stats(y, v):
    y = np.asarray(y).astype(int)
    v = np.asarray(v)
    acc = v != VERDICT_REVIEW
    n_acc = int(acc.sum())
    pred = (v == VERDICT_POS).astype(int)
    n_err = int(np.sum(pred[acc] != y[acc]))
    n = int(len(y))
    return {'n': n, 'n_accepted': n_acc, 'n_errors': n_err, 'coverage': n_acc / n if n else float('nan'),
            'precision': (n_acc - n_err) / n_acc if n_acc else float('nan'), 'error_rate': n_err / n_acc if n_acc else float('nan'),
            'review_share': (n - n_acc) / n if n else float('nan')}


def star_accepted_stats(y, v, groups):
    y = np.asarray(y).astype(int)
    v = np.asarray(v)
    g = np.asarray(groups).astype(str)
    acc = v != VERDICT_REVIEW
    wrong = acc & ((v == VERDICT_POS).astype(int) != y)
    stars_all = set(g)
    stars_acc = set(g[acc])
    stars_err = set(g[wrong])
    n_acc = len(stars_acc)
    n_err = len(stars_err)
    lo, hi = wilson_interval(n_err, n_acc, z=WILSON_Z) if n_acc else (float('nan'), float('nan'))
    return {'n_stars': len(stars_all), 'n_stars_accepted': n_acc, 'n_stars_with_error': n_err,
            'star_error_rate': n_err / n_acc if n_acc else float('nan'), 'star_error_wilson_upper': hi, 'wilson_z': WILSON_Z}


def passes(n_err, n_acc, target):
    if n_acc < MIN_ACCEPTED:
        return False
    if target['criterion'] == 'wilson':
        return wilson_interval(n_err, n_acc, z=WILSON_Z)[1] <= target['max_error'] + 1e-12
    return n_err / n_acc <= target['max_error'] + 1e-12


def pair_simplicity(t_plus, t_minus):
    return (round(abs(t_plus + t_minus - 1.0), 6), -round(t_plus - t_minus, 6), -t_plus)


def selection_key(stats, t_plus, t_minus, s0):
    return (-round(stats['coverage'], 12), -round(stats['precision'], 12), s0) + pair_simplicity(t_plus, t_minus)


def grid_search(y, p, s):
    y = np.asarray(y).astype(int)
    rows = []
    for s0 in S0_GRID:
        for tp in T_PLUS_GRID:
            for tm in T_MINUS_GRID:
                st = accepted_stats(y, verdicts(p, s, tp, tm, s0))
                rows.append(dict(st, t_plus=tp, t_minus=tm, s0=s0))
    return rows


def select_thresholds(y, p, s, target, rows=None):
    rows = grid_search(y, p, s) if rows is None else rows
    ok = [r for r in rows if passes(r['n_errors'], r['n_accepted'], target)]
    if not ok:
        return None, len(ok)
    best = min(ok, key=lambda r: selection_key(r, r['t_plus'], r['t_minus'], r['s0']))
    return best, len(ok)


def conformal_quantile(scores, alpha):
    sc = np.sort(np.asarray(scores, dtype=float))
    n = len(sc)
    if n == 0:
        return math.inf
    k = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if k > n:
        return math.inf
    return float(sc[max(k, 1) - 1])


def nonconformity(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    return np.where(y == 1, 1.0 - p, p)


def fit_conformal(y, p, alpha, kind):
    y = np.asarray(y).astype(int)
    sc = nonconformity(y, p)
    if kind == 'common':
        q = conformal_quantile(sc, alpha)
        return {'kind': kind, 'alpha': alpha, 'q0': q, 'q1': q, 'n': int(len(y))}
    if kind == 'mondrian':
        return {'kind': kind, 'alpha': alpha, 'q0': conformal_quantile(sc[y == 0], alpha), 'q1': conformal_quantile(sc[y == 1], alpha), 'n0': int(np.sum(y == 0)), 'n1': int(np.sum(y == 1))}
    raise ValueError(kind)


def conformal_sets(p, cp):
    p = np.asarray(p, dtype=float)
    has1 = (1.0 - p) <= cp['q1'] + 1e-12
    has0 = p <= cp['q0'] + 1e-12
    return has0, has1


def conformal_verdicts(p, cp):
    has0, has1 = conformal_sets(p, cp)
    out = np.full(len(p), VERDICT_REVIEW, dtype=object)
    out[has1 & ~has0] = VERDICT_POS
    out[has0 & ~has1] = VERDICT_NEG
    return out


def conformal_stats(y, p, cp):
    y = np.asarray(y).astype(int)
    has0, has1 = conformal_sets(p, cp)
    covered = np.where(y == 1, has1, has0)
    single = has0 ^ has1
    pred = has1.astype(int)
    n_single = int(single.sum())
    n_err = int(np.sum(pred[single] != y[single]))
    n = len(y)
    return {'n': int(n), 'set_coverage': float(covered.mean()) if n else float('nan'), 'n_single': n_single, 'single_share': n_single / n if n else float('nan'),
            'n_empty': int(np.sum(~has0 & ~has1)), 'n_both': int(np.sum(has0 & has1)), 'single_errors': n_err, 'single_error_rate': n_err / n_single if n_single else float('nan')}


def conformal_star_coverage(y, p, cp, groups):
    y = np.asarray(y).astype(int)
    g = np.asarray(groups).astype(str)
    has0, has1 = conformal_sets(p, cp)
    covered = np.where(y == 1, has1, has0).astype(float)
    uniq = sorted(set(g))
    if not uniq:
        return {'n_stars': 0, 'star_mean': float('nan'), 'star_all': float('nan')}
    per = [covered[g == s] for s in uniq]
    return {'n_stars': len(uniq), 'star_mean': float(np.mean([c.mean() for c in per])), 'star_all': float(np.mean([float(c.min()) for c in per]))}


def ranking_score(p, s, method):
    p = np.asarray(p, dtype=float)
    conf = np.maximum(p, 1.0 - p)
    if method == 'conf':
        return conf
    if method == 'neg_s':
        return -np.asarray(s, dtype=float)
    if method == 'conf_minus_s':
        return conf - np.asarray(s, dtype=float)
    raise ValueError(method)


def cumulative_errors(y, p, score, tiebreak=None):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    score = np.asarray(score, dtype=float)
    tb = np.arange(len(y)) if tiebreak is None else np.asarray(tiebreak)
    order = np.lexsort((tb, -score))
    wrong = ((p[order] >= 0.5).astype(int) != y[order]).astype(float)
    return np.cumsum(ec.tie_averaged(wrong, score[order]))


def rc_metrics(y, p, score, tiebreak=None, coverages=ec.COVERAGES):
    n = len(y)
    out = {}
    if n == 0:
        for c in coverages:
            out[f"risk@{c:.2f}"] = float('nan')
        out['aurc'] = out['augrc'] = float('nan')
        return out
    err = cumulative_errors(y, p, score, tiebreak)
    for c in coverages:
        k = ec.accepted_count(n, c)
        out[f"risk@{c:.2f}"] = float(err[k - 1] / k)
    out['aurc'] = float(np.mean(err / np.arange(1, n + 1)))
    out['augrc'] = float(np.mean(err / n))
    return out


def rc_curve(y, p, score, tiebreak=None, grid=None):
    n = len(y)
    err = cumulative_errors(y, p, score, tiebreak)
    grid = np.linspace(0.05, 1.0, 96) if grid is None else grid
    ks = np.array([ec.accepted_count(n, c) for c in grid])
    return grid, err[ks - 1] / ks


def json_float(x):
    if x is None:
        return None
    x = float(x)
    if math.isinf(x):
        return 'inf'
    if math.isnan(x):
        return None
    return x


def from_json_float(x):
    if x == 'inf':
        return math.inf
    if x is None:
        return float('nan')
    return float(x)


def s0_text(s0):
    return 'без ограничения' if math.isinf(float(s0)) else ec.fmt_num(float(s0), 2)
