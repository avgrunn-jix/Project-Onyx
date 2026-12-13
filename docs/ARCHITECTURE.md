# Архитектура Project-Onyx (v9)

Документ описывает, как устроен код и как связаны шесть этапов конвейера версии v9
(коммит `04eaf3a`, `PIPELINE_VERSION = '9'`). Все числа взяты из артефактов прогона v9.

## 1. Модули

| Модуль | Назначение |
|---|---|
| `1_data_extractor.py` | Скачивание кривых блеска через `lightkurve`, детрендинг, итеративный BLS-поиск до `--max-signals` сигналов на звезду, извлечение 38 признаков, контроль на инвертированной кривой (`--inverted-control`), KOI-сопоставление, возобновляемые прогоны. |
| `2_ml_pipeline.py` | Автономный ML-конвейер: режимы `train`, `predict`, `score-file`, `retrain`, `inject`, `transfer`, `extract`. Вспомогательный, для метрик статьи не используется. |
| `3_demo_pipeline.py` | Демо-конвейер на сбалансированной выборке отмеченных/неотмеченных звёзд: разбиение пополам, обучение ансамбля, отчёт `summary.md`, этап «сигнал или шум» на инвертированных сигналах. |
| `main.py` | CLI-оркестратор: `--mode {train,predict,score-file,retrain,inject,transfer,extract,demo}`, проброс флагов в скрипты. |
| `onyx_features.py` | `PIPELINE_VERSION`, `EXCLUDE_COLS`/`COVERAGE_COLS`, `compute_feature_columns`, `is_koi_column`, `build_pipeline_version`, манифест извлечения и хеши (`sha256_file_norm`). |
| `onyx_report.py` | Метрики (ROC-AUC, AP, Brier, risk–coverage, AURC/AUGRC), пороги воздержания `select_abstention_thresholds`, группы признаков (`STAR_FEATURE_COLS`, `GEOMETRY_COLS`, `CENTROID_COLS`, `SECONDARY_COLS`), таблицы SHAP и восстановления KOI. |
| `onyx_showcase.py` | Витринный многопанельный рисунок Kepler-80 (KIC 4852528). |
| `onyx_console.py` | Прогресс-бары, логирование, единая настройка предупреждений. |
| `make_showcase.py` | Перерисовка витринного рисунка по готовому прогону. |
| `experiments/` | Зафиксированный протокол статьи (см. ниже). |
| `tests/` | Автотесты `pytest`, без сетевого доступа. |
| `bench/` | Малый стенд сравнения настроек поиска (7 звёзд Kepler). |

## 2. Шесть этапов конвейера

```
E0 извлечение → E1 разбиение → E2 выбор семейства → E3/E4 заморозка → E3/E4 тест → проверка
```

### E0. Извлечение признаков (v9)

`main.py --mode demo` (или `3_demo_pipeline.py`) вызывает `1_data_extractor.py` на
1000 отмеченных + 1000 неотмеченных звёздах (seed 42, витринная звезда KIC 4852528).
Каждая звезда проходит: скачивание → выравнивание и сглаживание (окно 3 суток) →
клиппинг выбросов 5σ → итеративный BLS (SDE ≥ 7,0, SNR ≥ 7,1, ≥ 3 наблюдённых
транзитов) → уточнение периода → разрешение алиасов → измерение признаков.

Артефакты: `features_demo.csv` (3220 сигналов × 56 колонок), `features_demo_inverted.csv`,
`diagnostics_stars.csv`, `koi_catalog_snapshot.csv`, `targets_manifest.csv`,
`folded_curves.npz`, `extraction_manifest.json` (SHA-256 всех артефактов, версия
конвейера, коммит, счётчики, версии пакетов).

В прогоне v9: обработано 1976 из 2000 звёзд (24 сбоя — «недостаточно валидных точек»),
3220 сигналов, из них MATCHED 677 (CONFIRMED 282, FALSE POSITIVE 277, CANDIDATE 118),
HARMONIC 92, UNMATCHED 2451.

### E1. Разбиение по звёздам (`experiments/e1_split.py`)

- Единица разбиения — **звезда KIC**: все сигналы звезды попадают в одну часть.
- Доли 50 / 15 / 15 / 20 % (`train` / `val` / `calib` / `test`) считаются по звёздам с
  размеченными сигналами, стратификация — по составу звезды (только CONFIRMED, только
  FALSE POSITIVE, оба класса).
- **Эфемеридные кластеры**: звёзды с размеченными сигналами, совпадающими по
  `bls_period_d` в пределах 0,1 % и по фазе `bls_epoch` в пределах 5 % периода, если
  хотя бы у одного сигнала пары `koi_fpflag_ec = 1`, объединяются в связные компоненты
  и целиком попадают в одну часть. В v9: 13 кластеров, 50 звёзд.
- Метки строго: `MATCHED` + `CONFIRMED = 1`, `MATCHED` + `FALSE POSITIVE = 0`.
  Исключены `CANDIDATE` (118), `HARMONIC`, `UNMATCHED` и Kepler-80 (4 сигнала).
  Итог: **555 сигналов** (278 / 277) на 482 звёздах.

Артефакты: `e1_signal_registry.csv` (3220 строк, статус каждого сигнала),
`e1_split_stars.csv` (2000 звёзд), `split_calib_ids.csv` (307 звёзд),
`split_test_ids.csv` (371 звезда), `e1_feature_columns.json` (38 признаков),
`e1_balance.csv/.md` (КС-проверка перекоса), `e1_flow_table.md`, `e1_provenance.json`
(правило кластеризации, хеши выходов, seed, версии пакетов).

### E2. Выбор семейства модели (`experiments/e2_compare.py`)

- Только на `train`: 274 сигнала, 242 звезды, 5 повторов × `StratifiedGroupKFold(5)`
  с группировкой по KIC, предобработка внутри фолда.
- Семь семейств: `lr`, `rf`, `xgb`, `lgbm`, `svm`, `mlp`, `xgb_ens`; по 12 испытаний
  подбора на семейство.
- Правило объявлено в коде **до** просмотра валидации: Парето-фронт по четырём осям
  (risk@0,70, AURC, разброс ROC-AUC по фолдам, время обучения), лидер по risk@0,70,
  неотличимые по парному бутстрепу по звёздам, затем — самое простое семейство по
  порядку `lr < rf < xgb < lgbm < svm < mlp < xgb_ens`.

Результат v9: недоминируемы `xgb`, `lgbm`, `svm`; лидер по risk@0,70 — `svm`; все три
статистически неотличимы, поэтому выбрано самое простое — **XGBoost**.
Артефакты: `e2_results.csv`, `e2_summary.json` (`chosen = xgb`), `e2_oof_predictions.csv`
(sha256 `b3330df1…`), `e2_best_params.json`, `E2_decision.md`, `e2_validation.json`,
`table1.md`, `table2.md`, `table2b.md`, `e2_bins.md`.

### E3/E4. Заморозка (`experiments/e34_freeze.py`)

До раскрытия теста фиксируются:

- **A0** — бэггинг XGBoost по звёздам: 20 моделей, каждая на бутстреп-выборке звёзд
  (все сигналы звезды вместе), гиперпараметры из `e2_best_params.json` (`params.xgb`),
  импутация медианой, без логарифма и стандартизации. Подгонка — на `train + val`
  (356 сигналов, 314 звёзд), `p̂` — среднее вероятностей, `s` — их стандартное
  отклонение (ddof = 0).
- **Пять эталонов**: majority, single_feature, lr4, xgb_ens, single_selected.
- **Абляции A0–A7** (удаление групп признаков, см. `docs/FEATURES.md`).
- **Пороги воздержания** `(t₊, t₋, s₀)` по основной цели (а) на калибровочной части
  (80 сигналов, 72 звезды): t₊ = 0,85, t₋ = 0,30, s₀ = 0,20.
- **Конформные квантили** (common/mondrian, α = 0,10 и 0,05).

Артефакты: `E34_decision.md`, `e34_frozen.json` (13 хешей моделей, хеши данных и кода,
сетки порогов, определения абляций), `frozen/*.joblib` (13 моделей),
`e34_calib_predictions.csv`, `shap_a0_fit.csv`, `preproc_check.*`.

### E3/E4. Тест (`experiments/e34_test.py`)

Защитная проверка `guard`: `E34_decision.md` закоммичен, рабочее дерево чистое, все
13 SHA-256 моделей, файлов признаков и разбиения, параметров E2 и кода совпадают.
Только после этого однократно читается `split_test_ids.csv` (`rerun = false` в
`e34_test_run.json`).

Результат v9 (119 сигналов, 96 звёзд): ROC-AUC 0,989 (0,976; 0,998), AP 0,991,
Brier 0,043; охват 98/119 = 0,824; точность на принятых 0,990 (1 ошибка).
Артефакты: `E34_test_report.md`, `table_e4.md`, `e34_test_results.json`,
`e34_test_predictions.csv`, `test_errors.csv`, `reliability_test.png`,
`risk_coverage_test.png`.

### Кандидаты (`experiments/e34_candidates.py`)

Скрипт применяет замороженную A0 и пороги (а) к 118 сигналам KOI-CANDIDATE
(111 звёзд), не используя метки. Распределение вердиктов: **CANDIDATE 36**,
FALSE 10, REVIEW 72. Это Таблица 26 — приоритизированные кандидаты для дальнейшей
проверки, а не подтверждённые планеты. Артефакты: `candidate_verdicts.csv`,
`candidate_verdicts.md`, `candidate_scores.csv` (E1/E2), `candidate_summary.md`.

### Проверка (`experiments/verify_reproducibility.py`)

Read-only проверка всей цепочки: манифест извлечения и хеши артефактов, дизъюнктность
разбиения по звёздам, совпадение хешей замороженных моделей и данных с `e34_frozen.json`,
метаданные однократного теста, согласие хешей `split_test_ids.csv` между
`e1_provenance.json` и `e34_test_run.json`. Код возврата 1 при любом `FAIL`.

## 3. Поток данных

```
MAST/FITS ──► 1_data_extractor ──► features_demo.csv ──┐
                                   extraction_manifest  │
data/labels/kepler_labels.csv ─────────────────────────┤
                                                       ▼
                                        e1_split.py ──► split_*_ids.csv
                                                        e1_signal_registry.csv
                                                        e1_feature_columns.json
                                                       ▼
                                        e2_compare.py ──► e2_summary.json (chosen=xgb)
                                                          e2_best_params.json
                                                       ▼
                                        e34_freeze.py ──► e34_frozen.json + frozen/*.joblib
                                                          E34_decision.md
                                                       ▼
                                        e34_test.py  ──► e34_test_results.json
                                                          E34_test_report.md
                                                       ▼
                                        e34_candidates.py ──► candidate_verdicts.csv
                                                       ▼
                                        verify_reproducibility.py ──► PASS/FAIL
```

## 4. Принципы, встроенные в архитектуру

1. **Группировка по звёздам везде.** Разбиение, кросс-валидация, бутстреп-интервалы и
   бэггинг — на уровне KIC; сигналы одной звезды не независимы.
2. **Однократность теста.** Тестовая часть читается только в `e34_test.py` после
   проверки коммита и хешей; повторный запуск требует явного
   `--rerun-after-test-viewed`.
3. **Отсутствие утечки правил каталога.** Все колонки `koi_*` отбрасываются из
   признаков (`onyx_features.is_koi_column`), поэтому флаги `koi_fpflag_*` не попадают
   в модель; центроидные и вторичные признаки анализируются отдельно через абляции.
4. **Отказ от решения (abstention).** Вердикт `REVIEW` вместо угадывания, когда
   `p̂` в середине или разброс `s` между моделями велик.
5. **Проверяемость.** Каждый этап пишет SHA-256 своих входов и выходов
   (`sha256_file_norm`: окончания строк CRLF→LF для текстовых файлов).
