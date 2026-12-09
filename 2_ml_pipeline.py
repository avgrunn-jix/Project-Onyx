import argparse
import json
import logging
import os
import sys
import time
import warnings
import onyx_console
onyx_console.setup_warnings()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib
import shap
from onyx_features import compute_feature_columns

warnings.filterwarnings('ignore')

ML_LOG_PATH = os.path.join('logs', 'ml_pipeline.log')
SHOWCASE_TARGET_ID = '4852528'
POS_LABELS = {'CONFIRMED', 'CP', 'KP'}
NEG_LABELS = {'FALSE POSITIVE', 'FP', 'FA'}
DEFAULT_SEED = 42
_console = None

def normalize_target_id(val):
    return str(val).upper().replace('KIC', '').strip().lstrip('0')

def normalize_label(val):
    return str(val).strip().upper().replace('_', ' ')

def filter_labeled_matched(df, exclude_showcase=True):
    norm_lbl = df['label'].map(normalize_label)
    mask = (df['match_status'] == 'MATCHED') & norm_lbl.isin(POS_LABELS | NEG_LABELS)
    if exclude_showcase and 'target_id' in df.columns:
        mask = mask & (df['target_id'].map(normalize_target_id) != SHOWCASE_TARGET_ID)
    out = df[mask].copy()
    out['target_bin'] = norm_lbl.loc[out.index].isin(POS_LABELS).astype(int)
    return out

def fit_grouped_bootstrap_ensemble(X_scaled, y_arr, group_arr, base_params, n_models, seed):
    rng = np.random.default_rng(seed)
    u_groups = np.unique(group_arr)
    models = []
    for _ in range(n_models):
        if len(u_groups) > 1:
            boot_groups = rng.choice(u_groups, size=len(u_groups), replace=True)
            boot_idx = np.concatenate([np.where(group_arr == g)[0] for g in boot_groups])
        else:
            boot_idx = rng.choice(len(y_arr), size=len(y_arr), replace=True)
        if len(np.unique(y_arr[boot_idx])) < 2:
            boot_idx = np.arange(len(y_arr))
        params = dict(base_params)
        params['random_state'] = int(rng.integers(0, 1_000_000))
        params['scale_pos_weight'] = float(np.sum(y_arr[boot_idx] == 0)) / max(1, int(np.sum(y_arr[boot_idx] == 1)))
        m = XGBClassifier(**params)
        m.fit(X_scaled[boot_idx], y_arr[boot_idx])
        models.append(m)
    return models

def _phase(text):
    if _console is not None:
        _console.phase(text)

def _done(logger, msg):
    logger.info(msg)
    if _console is not None and not _console.verbose:
        _console.show(msg)

def setup_logger(verbose=False, console=None):
    logger = onyx_console.build_logger('ml_pipeline', ML_LOG_PATH, verbose=verbose, stream=sys.stderr)
    if not verbose and console is not None:
        logger.addHandler(onyx_console.ConsoleHandler(console))
    return logger

def apply_log1p(X):
    return np.log1p(np.maximum(X, 0))

def get_pipeline(model=None):
    steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('log1p', FunctionTransformer(apply_log1p)),
        ('scaler', RobustScaler())
    ]
    if model is not None:
        steps.append(('model', model))
    return Pipeline(steps)

def get_explanations(df, X_scaled, explainer, feature_cols, top_n=3):
    shap_vals = explainer.shap_values(X_scaled)
    factors = []
    for i in range(len(df)):
        sv = shap_vals[i]
        top_idx = np.argsort(np.abs(sv))[-top_n:][::-1]
        reason_strs = []
        for idx in top_idx:
            val = df.iloc[i][feature_cols[idx]]
            impact = 'positive' if sv[idx] > 0 else 'negative'
            reason_strs.append(f"{feature_cols[idx]}={val:.4g}({impact})")
        factors.append(' | '.join(reason_strs))
    return factors

def run_ml(args, logger, is_retrain=False):
    seed = int(getattr(args, 'seed', DEFAULT_SEED))
    base_outputs = getattr(args, 'base_outputs', os.path.join('outputs', '_smoke_test') if getattr(args, 'smoke_test', False) else 'outputs')
    if not os.path.exists(args.input):
        logger.error(f'Input file {args.input} not found')
        return
    _phase('loading features')
    df = pd.read_csv(args.input, dtype={'target_id': str})
    df_matched = filter_labeled_matched(df, exclude_showcase=True)
    if len(df_matched) == 0:
        logger.error('No matched CONFIRMED or FALSE POSITIVE signals found for training')
        return
    feature_cols = compute_feature_columns(df, exclude_coverage=True)
    X_raw = df_matched[feature_cols].values
    y = df_matched['target_bin'].values
    groups = df_matched['target_id'].astype(str).values
    unique_groups = np.unique(groups)
    unique_classes = np.unique(y)
    class_counts = {int(k): int(v) for k, v in pd.Series(y).value_counts().items()}
    if len(df_matched) < 10 or len(unique_groups) < 5 or len(unique_classes) < 2 or min(class_counts.values()) < 2:
        msg = f"Insufficient data for training: found {len(df_matched)} matched signals across {len(unique_groups)} stars with class distribution {class_counts}. StratifiedGroupKFold requires at least 5 stars and 2 examples per class. Run extraction on more targets or check your labels."
        logger.error(msg)
        if _console is None or _console.verbose:
            print(f"ERROR: {msg}", flush=True)
        return
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    chosen_split = None
    fallback_split = None
    for tr_cand, te_cand in outer_cv.split(X_raw, y, groups):
        if fallback_split is None:
            fallback_split = (tr_cand, te_cand)
        if len(np.unique(y[tr_cand])) == 2 and len(np.unique(y[te_cand])) == 2:
            pos_tr_g = len(np.unique(groups[tr_cand][y[tr_cand] == 1]))
            neg_tr_g = len(np.unique(groups[tr_cand][y[tr_cand] == 0]))
            if min(pos_tr_g, neg_tr_g) >= 2:
                chosen_split = (tr_cand, te_cand)
                break
    train_idx, test_idx = chosen_split if chosen_split is not None else fallback_split
    X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_groups = groups[train_idx]
    n_pos_tr_g = len(np.unique(train_groups[y_train == 1]))
    n_neg_tr_g = len(np.unique(train_groups[y_train == 0]))
    n_inner = min(5, len(np.unique(train_groups)), n_pos_tr_g, n_neg_tr_g)
    if n_inner < 2 or len(np.unique(y_test)) < 2:
        msg = f"Insufficient grouped class diversity in train/test split for internal cross-validation (pos_train_stars={n_pos_tr_g}, neg_train_stars={n_neg_tr_g})."
        logger.error(msg)
        if _console is None or _console.verbose:
            print(f"ERROR: {msg}", flush=True)
        return
    inner_cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_splits = list(inner_cv.split(X_train_raw, y_train, train_groups))
    ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1) if np.sum(y_train == 1) > 0 else 1.0
    xgb = XGBClassifier(random_state=seed, eval_metric='logloss', scale_pos_weight=ratio)
    param_grid = {
        'model__n_estimators': [50, 100],
        'model__max_depth': [3, 5],
        'model__learning_rate': [0.1]
    }
    pipe_xgb = get_pipeline(xgb)
    search = RandomizedSearchCV(pipe_xgb, param_grid, n_iter=2, scoring='roc_auc', cv=inner_splits, random_state=seed, n_jobs=1)
    _phase('training: hyperparameter search')
    search.fit(X_train_raw, y_train)
    best_xgb_pipe = search.best_estimator_
    cal_method = 'isotonic' if min(int(np.sum(y_train == 0)), int(np.sum(y_train == 1))) >= 10 else 'sigmoid'
    calibrated = CalibratedClassifierCV(estimator=clone(best_xgb_pipe), method=cal_method, cv=inner_splits)
    calibrated.fit(X_train_raw, y_train)
    scale_pipe = get_pipeline()
    X_train_scaled = scale_pipe.fit_transform(X_train_raw)
    X_test_scaled = scale_pipe.transform(X_test_raw)
    best_model_params = best_xgb_pipe.named_steps['model'].get_params()
    xgb_shap = XGBClassifier(**best_model_params)
    _phase('computing explanations (SHAP)')
    xgb_shap.fit(X_train_scaled, y_train)
    explainer = shap.TreeExplainer(xgb_shap)
    shap_values = explainer.shap_values(X_test_scaled)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_cols, show=False)
    plt.savefig(os.path.join(base_outputs, 'figures', 'shap_summary.png'), bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_cols, plot_type='bar', show=False)
    plt.savefig(os.path.join(base_outputs, 'figures', 'shap_bar.png'), bbox_inches='tight')
    plt.close()
    _phase('training: bootstrap ensemble')
    n_models = 20
    n_oof_splits = min(5, len(np.unique(train_groups)))
    gkf = GroupKFold(n_splits=n_oof_splits)
    oof_mean = np.zeros(len(y_train), dtype=float)
    oof_std = np.zeros(len(y_train), dtype=float)
    for fold_i, (tr_f, va_f) in enumerate(gkf.split(X_train_raw, y_train, groups=train_groups)):
        if len(np.unique(y_train[tr_f])) < 2:
            oof_mean[va_f] = float(np.mean(y_train[tr_f]))
            oof_std[va_f] = 0.20
            continue
        fold_scaler = get_pipeline()
        X_f_tr = fold_scaler.fit_transform(X_train_raw[tr_f])
        X_f_va = fold_scaler.transform(X_train_raw[va_f])
        fold_models = fit_grouped_bootstrap_ensemble(
            X_f_tr, y_train[tr_f], train_groups[tr_f], best_model_params, n_models, seed + fold_i + 1
        )
        fold_preds = np.array([fm.predict_proba(X_f_va)[:, 1] for fm in fold_models])
        oof_mean[va_f] = np.mean(fold_preds, axis=0)
        oof_std[va_f] = np.std(fold_preds, axis=0)
    t_high, t_low, s_max = 0.8, 0.2, 0.1
    found_high = False
    for t_h in np.linspace(0.5, 0.95, 10):
        for s_m in np.linspace(0.05, 0.3, 6):
            accepted = (oof_mean >= t_h) & (oof_std <= s_m)
            if np.sum(accepted) > 0:
                prec = precision_score(y_train[accepted], np.ones(np.sum(accepted)), zero_division=0)
                if prec >= 0.95:
                    t_high, s_max = float(t_h), float(s_m)
                    found_high = True
                    break
        if found_high:
            break
    for t_l in np.linspace(0.5, 0.05, 10):
        accepted = (oof_mean <= t_l) & (oof_std <= s_max)
        if np.sum(accepted) > 0:
            prec = precision_score(1 - y_train[accepted], np.ones(np.sum(accepted)), zero_division=0)
            if prec >= 0.95:
                t_low = float(t_l)
                break
    ensemble_models = fit_grouped_bootstrap_ensemble(
        X_train_scaled, y_train, train_groups, best_model_params, n_models, seed
    )
    test_preds = np.array([m.predict_proba(X_test_scaled)[:, 1] for m in ensemble_models])
    test_mean = np.mean(test_preds, axis=0)
    test_std = np.std(test_preds, axis=0)
    decision = np.array(['REVIEW'] * len(y_test), dtype=object)
    decision[(test_mean >= t_high) & (test_std <= s_max)] = 'CANDIDATE'
    decision[(test_mean <= t_low) & (test_std <= s_max)] = 'FALSE_POSITIVE'
    accepted_mask = decision != 'REVIEW'
    cov = np.sum(accepted_mask) / len(y_test)
    if np.sum(accepted_mask) > 0:
        pred_acc = (decision[accepted_mask] == 'CANDIDATE').astype(int)
        acc_prec = accuracy_score(y_test[accepted_mask], pred_acc)
    else:
        acc_prec = 0.0
    plt.figure()
    covs, precs = [], []
    for t in np.linspace(0.5, 0.99, 20):
        acc = (oof_mean >= t) & (oof_std <= s_max)
        if np.sum(acc) > 0:
            covs.append(np.sum(acc) / len(y_train))
            precs.append(precision_score(y_train[acc], np.ones(np.sum(acc)), zero_division=0))
    plt.plot(covs, precs, marker='o')
    plt.xlabel('Coverage')
    plt.ylabel('Precision on Accepted')
    plt.savefig(os.path.join(base_outputs, 'figures', 'coverage_vs_precision.png'))
    plt.close()
    df_train_matched = df_matched.iloc[train_idx].copy()
    df_fp = df_train_matched[df_train_matched['target_bin'] == 0].copy()
    fp_flags = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
    fp_models = {}
    fp_metrics = {}
    if len(df_fp) > 0:
        X_fp_raw = df_fp[feature_cols].values
        X_fp_scaled = scale_pipe.transform(X_fp_raw)
        groups_fp = df_fp['target_id'].astype(str).values
        u_fp_groups = np.unique(groups_fp)
        for flag in fp_flags:
            if flag in df_fp.columns:
                y_flag = df_fp[flag].fillna(0).astype(int).values
                n_pos_fp_g = len(np.unique(groups_fp[y_flag == 1]))
                n_neg_fp_g = len(np.unique(groups_fp[y_flag == 0]))
                if np.sum(y_flag) >= 30 and np.sum(y_flag == 0) >= 30 and len(u_fp_groups) >= 2 and min(n_pos_fp_g, n_neg_fp_g) >= 2:
                    n_fp_splits = min(5, len(u_fp_groups))
                    fp_gkf = GroupKFold(n_splits=n_fp_splits)
                    oof_fp = np.zeros(len(y_flag), dtype=float)
                    for fp_tr, fp_va in fp_gkf.split(X_fp_raw, y_flag, groups=groups_fp):
                        if len(np.unique(y_flag[fp_tr])) < 2:
                            oof_fp[fp_va] = float(np.mean(y_flag[fp_tr]))
                            continue
                        fp_fold_scaler = get_pipeline()
                        X_fp_tr_s = fp_fold_scaler.fit_transform(X_fp_raw[fp_tr])
                        X_fp_va_s = fp_fold_scaler.transform(X_fp_raw[fp_va])
                        m_fold = XGBClassifier(random_state=seed, eval_metric='logloss')
                        m_fold.fit(X_fp_tr_s, y_flag[fp_tr])
                        oof_fp[fp_va] = m_fold.predict_proba(X_fp_va_s)[:, 1]
                    m = XGBClassifier(random_state=seed, eval_metric='logloss')
                    m.fit(X_fp_scaled, y_flag)
                    fp_models[flag] = m
                    fp_metrics[flag] = {
                        'count': int(np.sum(y_flag)),
                        'roc_auc': float(roc_auc_score(y_flag, oof_fp))
                    }
                else:
                    logger.info(f'Skipping {flag}: not enough positive/negative examples ({np.sum(y_flag)})')
    with open(os.path.join(base_outputs, 'metrics_fp_reasons.json'), 'w', encoding='utf-8') as f:
        json.dump(fp_metrics, f, indent=4)
    joblib.dump({
        'scale_pipe': scale_pipe,
        'best_xgb_pipe': best_xgb_pipe,
        'calibrated': calibrated,
        'ensemble': ensemble_models,
        'fp_models': fp_models,
        'feature_cols': feature_cols,
        'thresholds': {'t_high': t_high, 't_low': t_low, 's_max': s_max},
        'explainer': explainer
    }, os.path.join(base_outputs, 'models', 'pipeline_model.joblib'))
    df_test = df_matched.iloc[test_idx].copy()
    df_test['p_mean'] = test_mean
    df_test['p_std'] = test_std
    df_test['decision'] = decision
    for flag, m in fp_models.items():
        df_test[f'p_reason_{flag[-2:]}'] = m.predict_proba(X_test_scaled)[:, 1]
    reason_cols = [c for c in df_test.columns if c.startswith('p_reason_')]
    if reason_cols:
        def get_likely(row):
            max_c = max(reason_cols, key=lambda c: row[c])
            if row[max_c] > 0.5: return max_c[-2:].upper()
            return 'UNKNOWN'
        df_test['likely_reason'] = df_test.apply(get_likely, axis=1)
    df_test['top_factors'] = get_explanations(df_test, X_test_scaled, explainer, feature_cols)
    df_test.to_csv(os.path.join(base_outputs, 'predictions.csv'), index=False, encoding='utf-8')
    metrics = {
        'ROC-AUC': float(roc_auc_score(y_test, test_mean)),
        'Coverage': float(cov),
        'Precision_on_Accepted': float(acc_prec)
    }
    with open(os.path.join(base_outputs, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    _phase('anomaly detection')
    logger.info('Running anomaly detection on all signals (Step J)...')
    try:
        X_all = df[feature_cols].values
        X_all_scaled = scale_pipe.transform(X_all)
        preds_all = np.array([m.predict_proba(X_all_scaled)[:, 1] for m in ensemble_models])
        p_mean_all = np.mean(preds_all, axis=0)
        p_std_all = np.std(preds_all, axis=0)
        decision_all = np.array(['REVIEW'] * len(df), dtype=object)
        decision_all[(p_mean_all >= t_high) & (p_std_all <= s_max)] = 'CANDIDATE'
        decision_all[(p_mean_all <= t_low) & (p_std_all <= s_max)] = 'FALSE_POSITIVE'
        iso = IsolationForest(n_estimators=500, random_state=42)
        lof = LocalOutlierFactor(n_neighbors=20)
        iso.fit(X_all_scaled)
        iso_scores = iso.decision_function(X_all_scaled)
        lof.fit(X_all_scaled)
        lof_scores = lof.negative_outlier_factor_
        df_anom = df.copy()
        df_anom['iso_score'] = iso_scores
        df_anom['lof_score'] = lof_scores
        df_anom['decision'] = decision_all
        iso_top = np.argsort(iso_scores)[:50]
        lof_top = np.argsort(lof_scores)[:50]
        intersection = np.intersect1d(iso_top, lof_top)
        anomaly_idx = [i for i in intersection if decision_all[i] not in ['CANDIDATE', 'FALSE_POSITIVE']]
        df_anomalies = df_anom.iloc[anomaly_idx].copy()
        df_anomalies.to_csv(os.path.join(base_outputs, 'anomalies.csv'), index=False, encoding='utf-8')
        npz_path = os.path.join(base_outputs, 'folded_curves.npz')
        if not os.path.exists(npz_path) and getattr(args, 'smoke_test', False):
            npz_path = os.path.join('outputs', 'folded_curves.npz')
        if os.path.exists(npz_path) and len(df_anomalies) > 0:
            npz = np.load(npz_path)
            fig, axes = plt.subplots(4, 5, figsize=(20, 16))
            axes = axes.flatten()
            plot_idx = 0
            for i, row in df_anomalies.iterrows():
                if plot_idx >= 20: break
                sid = str(row['signal_id'])
                if sid in npz:
                    curve = npz[sid]
                    phase_curve = curve[0]
                    axes[plot_idx].plot(np.linspace(-0.5, 0.5, 201), phase_curve)
                    axes[plot_idx].set_title(sid)
                    plot_idx += 1
            plt.tight_layout()
            plt.savefig(os.path.join(base_outputs, 'figures', 'anomalies_grid.png'))
            plt.close()
    except Exception as e:
        logger.error(f'Anomaly detection failed: {e}')
    _done(logger, 'Training completed.')

def transfer_mode(args, logger):
    seed = int(getattr(args, 'seed', DEFAULT_SEED))
    base_outputs = getattr(args, 'base_outputs', os.path.join('outputs', '_smoke_test') if getattr(args, 'smoke_test', False) else 'outputs')
    if not args.train_csv or not args.test_csv:
        logger.error('--train-csv and --test-csv required for transfer mode')
        return
    _phase('transfer experiments')
    df_train = filter_labeled_matched(pd.read_csv(args.train_csv, dtype={'target_id': str}), exclude_showcase=True)
    df_test = filter_labeled_matched(pd.read_csv(args.test_csv, dtype={'target_id': str}), exclude_showcase=True)
    if len(df_train) == 0 or len(df_test) == 0:
        logger.error('Insufficient matched CONFIRMED or FALSE POSITIVE signals for transfer mode')
        return
    feature_cols = compute_feature_columns(df_train, exclude_coverage=True, other_cols=df_test.columns)
    X_train = df_train[feature_cols].values
    y_train = df_train['target_bin'].values
    X_test = df_test[feature_cols].values
    y_test = df_test['target_bin'].values
    from scipy.stats import ks_2samp
    shifts = []
    for i, c in enumerate(feature_cols):
        stat, pval = ks_2samp(X_train[:, i], X_test[:, i])
        shifts.append((c, stat))
    shifts.sort(key=lambda x: x[1], reverse=True)
    plt.figure(figsize=(10, 15))
    names = [x[0] for x in shifts]
    vals = [x[1] for x in shifts]
    plt.barh(names, vals)
    plt.gca().invert_yaxis()
    plt.title('KS Shift by Feature (Kepler vs TESS)')
    plt.savefig(os.path.join(base_outputs, 'figures', 'ks_shift_by_feature.png'))
    plt.close()
    robust_exclude = ['baseline_d', 'transit_count', 'gap_fraction', 'bls_epoch', 'depth_scatter_ppm']
    robust_cols = [c for c in feature_cols if c not in robust_exclude]
    robust_idx = [feature_cols.index(c) for c in robust_cols]
    scale_pipe = get_pipeline()
    X_train_scaled = scale_pipe.fit_transform(X_train)
    X_test_scaled = scale_pipe.transform(X_test)
    xgb1 = XGBClassifier(random_state=seed, eval_metric='logloss')
    xgb1.fit(X_train_scaled, y_train)
    preds1 = xgb1.predict_proba(X_test_scaled)[:, 1]
    auc1 = roc_auc_score(y_test, preds1)
    scale_pipe2 = get_pipeline()
    X_train_rob = scale_pipe2.fit_transform(X_train[:, robust_idx])
    X_test_rob = scale_pipe2.transform(X_test[:, robust_idx])
    xgb2 = XGBClassifier(random_state=seed, eval_metric='logloss')
    xgb2.fit(X_train_rob, y_train)
    preds2 = xgb2.predict_proba(X_test_rob)[:, 1]
    auc2 = roc_auc_score(y_test, preds2)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    xgb3 = XGBClassifier(random_state=seed, eval_metric='logloss')
    groups_test = df_test['target_id'].astype(str).values
    cv_preds = np.zeros(len(y_test))
    for tr, ts in cv.split(X_test, y_test, groups_test):
        s = get_pipeline()
        xtr = s.fit_transform(X_test[tr])
        xts = s.transform(X_test[ts])
        xgb3.fit(xtr, y_test[tr])
        cv_preds[ts] = xgb3.predict_proba(xts)[:, 1]
    auc3 = roc_auc_score(y_test, cv_preds)
    res = {
        'T1_Kepler_TESS_All': float(auc1),
        'T2_Kepler_TESS_Robust': float(auc2),
        'T3_TESS_CV': float(auc3)
    }
    with open(os.path.join(base_outputs, 'metrics_transfer.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=4)
    from sklearn.metrics import roc_curve
    fpr1, tpr1, _ = roc_curve(y_test, preds1)
    fpr2, tpr2, _ = roc_curve(y_test, preds2)
    fpr3, tpr3, _ = roc_curve(y_test, cv_preds)
    plt.figure()
    plt.plot(fpr1, tpr1, label=f'T1 (All): {auc1:.3f}')
    plt.plot(fpr2, tpr2, label=f'T2 (Robust): {auc2:.3f}')
    plt.plot(fpr3, tpr3, label=f'T3 (CV): {auc3:.3f}')
    plt.legend()
    plt.savefig(os.path.join(base_outputs, 'figures', 'transfer_roc.png'))
    plt.close()
    _done(logger, 'Transfer experiments completed.')

def predict_mode(args, logger):
    base_outputs = getattr(args, 'base_outputs', os.path.join('outputs', '_smoke_test') if getattr(args, 'smoke_test', False) else 'outputs')
    model_path = os.path.join(base_outputs, 'models', 'pipeline_model.joblib')
    if not os.path.exists(model_path) and getattr(args, 'smoke_test', False):
        model_path = os.path.join('outputs', 'models', 'pipeline_model.joblib')
    if not os.path.exists(model_path):
        logger.error(f'No trained model found at {model_path}! Run --mode train first.')
        return
    if not os.path.exists(args.input):
        logger.error(f'Input file {args.input} not found')
        return
    _phase('loading model')
    model_dict = joblib.load(model_path)
    scale_pipe = model_dict['scale_pipe']
    ensemble_models = model_dict['ensemble']
    fp_models = model_dict['fp_models']
    feature_cols = model_dict['feature_cols']
    thresholds = model_dict['thresholds']
    explainer = model_dict.get('explainer', None)
    _phase('scoring signals')
    df = pd.read_csv(args.input)
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        msg = f"Input file {args.input} is missing {len(missing_cols)} feature columns required by trained model: {', '.join(missing_cols)}. Please re-extract features with the matching pipeline schema."
        logger.error(msg)
        if _console is None or _console.verbose:
            print(f"ERROR: {msg}", flush=True)
        return
    X = df[feature_cols].values
    X_scaled = scale_pipe.transform(X)
    preds = np.array([m.predict_proba(X_scaled)[:, 1] for m in ensemble_models])
    p_mean = np.mean(preds, axis=0)
    p_std = np.std(preds, axis=0)
    decision = np.array(['REVIEW'] * len(df), dtype=object)
    decision[(p_mean >= thresholds['t_high']) & (p_std <= thresholds['s_max'])] = 'CANDIDATE'
    decision[(p_mean <= thresholds['t_low']) & (p_std <= thresholds['s_max'])] = 'FALSE_POSITIVE'
    df['p_mean'] = p_mean
    df['p_std'] = p_std
    df['decision'] = decision
    for flag, m in fp_models.items():
        df[f'p_reason_{flag[-2:]}'] = m.predict_proba(X_scaled)[:, 1]
    reason_cols = [c for c in df.columns if c.startswith('p_reason_')]
    if reason_cols:
        def get_likely(row):
            max_c = max(reason_cols, key=lambda c: row[c])
            if row[max_c] > 0.5: return max_c[-2:].upper()
            return 'UNKNOWN'
        df['likely_reason'] = df.apply(get_likely, axis=1)
    if explainer is not None:
        df['top_factors'] = get_explanations(df, X_scaled, explainer, feature_cols)
    df.sort_values(by='p_mean', ascending=False, inplace=True)
    out_file = args.output
    if not out_file:
        if args.mode == 'score-file':
            out_file = os.path.join(base_outputs, 'scored_file.csv')
        else:
            out_file = os.path.join(base_outputs, 'new_candidates.csv')
    elif getattr(args, 'smoke_test', False) and not '_smoke_test' in out_file:
        out_file = os.path.join(base_outputs, os.path.basename(out_file))
    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    df.to_csv(out_file, index=False, encoding='utf-8')
    _done(logger, f'Prediction completed. Saved to {out_file}')

def score_file_mode(args, logger):
    predict_mode(args, logger)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='extracted_features.csv')
    parser.add_argument('--output', default='')
    parser.add_argument('--train-csv', default='')
    parser.add_argument('--test-csv', default='')
    parser.add_argument('--mode', default='train', choices=['train', 'predict', 'score-file', 'retrain', 'transfer'])
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--smoke-test', action='store_true', help='[TEST ONLY] Run pipeline in isolated smoke test mode, writing outputs to outputs/_smoke_test/')
    parser.add_argument('--verbose', action='store_true', help='Print detailed output to the console instead of the status bar.')
    args = parser.parse_args()
    onyx_console.set_verbose_env(args.verbose)
    verbose = onyx_console.is_verbose(args.verbose)
    global _console
    phases_total = {'train': 5, 'retrain': 5, 'predict': 2, 'score-file': 2, 'transfer': 1}[args.mode]
    _console = onyx_console.Console(total=phases_total, unit='steps', verbose=verbose, show_ok=False, show_eta=False)
    logger = setup_logger(verbose, _console)
    _console.logger = logger
    base_outputs = os.path.join('outputs', '_smoke_test') if args.smoke_test else 'outputs'
    os.makedirs(base_outputs, exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'models'), exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(base_outputs, 'explanations'), exist_ok=True)
    args.base_outputs = base_outputs
    _console.show(f"Project Onyx ML pipeline | Mode: {args.mode} | Input: {args.input if args.mode != 'transfer' else args.train_csv}")
    _console.start()
    try:
        if args.mode in ['train', 'retrain']:
            run_ml(args, logger, is_retrain=(args.mode == 'retrain'))
        elif args.mode in ['predict', 'score-file']:
            predict_mode(args, logger)
        elif args.mode == 'transfer':
            transfer_mode(args, logger)
    finally:
        _console.end_phases()
        _console.set_status('done')
        _console.finish([f"ML pipeline finished in {onyx_console.fmt_time(_console.elapsed())} | Outputs: {base_outputs} | Log: {ML_LOG_PATH}"])

if __name__ == '__main__':
    main()
