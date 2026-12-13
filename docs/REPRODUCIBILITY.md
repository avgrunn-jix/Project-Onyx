# Воспроизводимость результатов Project-Onyx v9

Документ фиксирует всё, что нужно для точного воспроизведения цифр v9, и то, как
проверяется целостность артефактов.

## 1. Релизная точка

| Параметр | Значение |
|---|---|
| Коммит, на котором заморожена система E3/E4 | `04eaf3a534b691a65faae7e9b1a73883db9a5b2d` (короткий: `04eaf3a`) |
| Коммит, которым произведено извлечение (`run_commit.txt`) | `4159fab07c58d89fe1624abf7bc7ada2f786a090` |
| Версия конвейера | `9|quick=0|flatten_days=3|max_signals=4` |
| `PIPELINE_VERSION` в `onyx_features.py` | `9` |
| Seed | `42` |
| Единственный расчёт на тесте | `e34_test_run.json`: `head = decision_commit = 04eaf3a`, `rerun = false` |

> Извлечение признаков выполнено на `4159fab`, а заморозка E3/E4 — на `04eaf3a`
> (следующий коммит, где добавлены `e34_frozen.json`, хеши моделей и `E34_decision.md`).
> Проверка `verify_reproducibility.py` сверяет именно эти два коммита.

## 2. Конфигурация извлечения

```
--marked-stars 1000 --unmarked-stars 1000 --seed 42 --showcase-star 4852528
--workers 16 --max-download-workers 4 --target-precision 0.9 --threshold-criterion point
--min-depth-ppm 30.0 --star-timeout 1800.0 --flatten-days 3.0 --max-signals 4
--min-free-gb 5.0 --checkpoint-every 250 --inverted-control
```

- Детрендинг: окно **3,0 суток** (физические сутки, не точки), поэтому настройка
  одинаково работает для Kepler (29,4 мин) и TESS (2 мин).
- Поиск: полная сетка BLS (`frequency_factor = 500`), до **4 сигналов** на звезду,
  пороги SDE ≥ 7,0 и SNR глубины ≥ 7,1, не менее 3 наблюдённых транзитов.
- Версия конвейера записывается в каждую строку признаков и проверяется при
  возобновлении: файл с другой `pipeline_version` вызывает остановку
  (`--allow-legacy` превращает её в предупреждение).

Итог прогона: 2000 звёзд в плане, 1976 обработано, 24 сбоя («Not enough valid points»),
3220 сигналов (MATCHED 677, HARMONIC 92, UNMATCHED 2451).

## 3. Эфемеридная группировка (важно для честного разбиения)

Правило E1 (`experiments/e1_split.py`, функция `ephemeris_clusters`, пороги
`EC_PERIOD_TOL` и `EC_PHASE_TOL`):

> Звёзды с размеченными сигналами, совпадающими по `bls_period_d` в пределах **0,1 %**
> и по фазе `bls_epoch` в пределах **5 % периода**, если хотя бы у одного сигнала пары
> `koi_fpflag_ec = 1`, объединяются в связные компоненты; каждый кластер целиком
> попадает в одну часть разбиения.

В v9 получилось **13 кластеров на 50 звёзд**. Примеры: `2571075 / 2708445 / 3336476`
(обучение, медианный период 1,891 сут), `9592575 / 9592579` (тест, 2,638 сут),
`5201115 / 5288570 / 5288577` (калибровка, 1,729 сут). Полный список — в
`benchmark/benchmark_ephemeris_clusters.csv` и в поле `ephemeris_clusters` файла
`e1_provenance.json`.

Без этой группировки сигналы одного физического объекта (затменная двойная, видимая
на нескольких соседних пикселях) могли бы попасть в разные части и завысить метрики.

Разбиение: доли **50 / 15 / 15 / 20 %** по звёздам с размеченными сигналами,
стратификация по составу звезды (только CONFIRMED / только FALSE POSITIVE / оба класса),
seed 42, звёзды без разметки и «только CANDIDATE» распределяются хешем `target_id`.

| Часть | Сигналов | Звёзд KIC |
|---|---|---|
| train | 274 | 242 |
| val | 82 | 72 |
| calib | 80 | 72 |
| test | 119 | 96 |
| **всего** | **555** | **482** |

Пересечений KIC между частями нет (проверяется и в E1, и в `verify_reproducibility.py`,
и в `release_v9/build_release_v9.py`).

## 4. Проверка SHA-256

Все хеши считаются функцией `sha256_file_norm`: для `.csv`, `.json`, `.md`, `.txt`, `.py`
окончания строк **CRLF приводятся к LF**, остальные файлы хешируются побайтно. Это
делает хеши независимыми от `core.autocrlf` на Windows.

Что именно сверяется:

1. `extraction_manifest.json` — SHA-256 всех артефактов извлечения плюс
   `pipeline_version`, `git_commit`, `git_dirty`, счётчики и версии пакетов.
2. `e34_frozen.json` — хеши **13 замороженных моделей** (`frozen/*.joblib`), файла
   признаков (`3cd3250b…`), `e1_split_stars.csv` (`81917de0…`), `split_calib_ids.csv`
   (`ed6ccc79…`), `e2_best_params.json` (`5d1b8b6d…`), `e2_summary.json` (`858fec96…`),
   калибровочных предсказаний (`c584d836…`), а также SHA-256 пяти модулей кода
   (`e2_compare.py`, `e34_common.py`, `e34_freeze.py`, `e34_test.py`, `exp_common.py`).
3. `e34_test_run.json` — `split_test_ids.csv` (`604ecffe…`), `decision_commit`,
   флаг `rerun`.
4. `e1_provenance.json` — `outputs_sha256` всех выходов E1, включая `split_test_ids.csv`,
   которые должны совпадать со значениями из `e34_test_run.json`.

Запуск проверки:

```bash
python experiments/verify_reproducibility.py \
    --extract-dir outputs/run_v9/demo_v9 \
    --e12-dir outputs/experiments_v9/e1_e2 \
    --e34-dir outputs/experiments_v9/e3_e4
```

Скрипт read-only: он ничего не пишет и не переобучает. Любое расхождение даёт `FAIL` и
код возврата 1. Строки `[WARN]` (например, отсутствующий `e34_test_run.json`, пока тест
не раскрыт) не являются ошибкой.

В релизном пакете дополнительно лежит `SHA256SUMS.txt` — контрольные суммы архива и
ключевых файлов, а внутри архива — `SHA256SUMS.txt` для 38 ключевых артефактов и
`MANIFEST.json` со SHA-256 каждого файла дерева.

## 5. Порядок воспроизведения

```bash
# 0. Окружение
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# 1. E0: извлечение признаков v9 (единственный шаг, требующий сети и много времени)
python main.py --mode demo --marked-stars 1000 --unmarked-stars 1000 --inverted-control \
    --workers 16 --max-download-workers 4 --flatten-days 3.0 --max-signals 4 \
    --output-dir outputs/run_v9/demo_v9

# 2. E1: разбиение по звёздам и фиксация 38 признаков
python experiments/e1_split.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2

# 3. E2: сравнение 7 семейств на train (вложенная CV)
python experiments/e2_compare.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2
python experiments/e2_validate.py --run-dir outputs/run_v9 --out-dir outputs/experiments_v9/e1_e2

# 4. E3/E4: заморозка A0, эталонов, абляций и порогов (тест ещё не раскрыт)
python experiments/e34_freeze.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 5. Коммит E34_decision.md и e34_frozen.json — обязательное условие для шага 6
git add outputs/experiments_v9/e3_e4 && git commit -m "E3/E4: frozen system"

# 6. E3/E4: единственный расчёт на тестовой части
python experiments/e34_test.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 7. Вердикты на KOI-CANDIDATE (Таблица 26)
python experiments/e34_candidates.py --run-dir outputs/run_v9 \
    --split-dir outputs/experiments_v9/e1_e2 --out-dir outputs/experiments_v9/e3_e4

# 8. Сквозная проверка
python experiments/verify_reproducibility.py --extract-dir outputs/run_v9/demo_v9 \
    --e12-dir outputs/experiments_v9/e1_e2 --e34-dir outputs/experiments_v9/e3_e4
```

Шаг 5 обязателен: `e34_test.py` отказывается работать, если `E34_decision.md` не
закоммичен, рабочее дерево по нему и по `e34_frozen.json` не чистое или хеши моделей не
совпадают с замороженными. Повторный запуск после просмотра теста требует явного
`--rerun-after-test-viewed` и фиксируется флагом `rerun` в `e34_test_run.json`.

## 6. Аппаратные требования и время расчёта

Измерено на прогоне v9 (`summary.md`, `e2_summary.json`):

| Этап | Ресурсы | Время |
|---|---|---|
| E0 извлечение (2000 звёзд) | 16 процессов, `--max-download-workers 4`, 1 звезда ≈ 0,3–0,6 ГБ диска на FITS | wall-clock **35 945,7 с ≈ 10,0 ч**; суммарное процессорное время 562 999,8 с ≈ 156 CPU-ч; оркестратор 106,1 с |
| E1 разбиение | 1 ядро, ~3 220 строк | секунды |
| E2 сравнение семейств | `x86_64`, 16 логических ядер, `threads_used = 1` | минуты (медиана обучения одной модели: lr 0,014 с, lgbm 0,013 с, xgb 0,116 с, rf 0,158 с, svm 0,077 с, mlp 0,352 с, xgb_ens 0,703 с) |
| E3/E4 заморозка (8 вариантов × 20 моделей + 5 эталонов) | 1–4 ядра | десятки минут |
| E3/E4 тест (однократно) | 1 ядро | минуты |
| `e34_candidates.py` | 1 ядро | секунды |
| `verify_reproducibility.py` | 1 ядро | секунды |

Практические требования:

- **Диск:** около 20 ГБ свободных (FITS-кэш удаляется после извлечения; полный прогон
  v9 занимает ~100 МБ артефактов, из них 64 МБ — 13 моделей `.joblib`).
- **Память:** 8 ГБ достаточно; BLS считается по одной звезде в процессе.
- **Сеть:** доступ к MAST обязателен только для шага 1. Шаги 2–8 полностью офлайновые
  и воспроизводятся по приложенным артефактам.
- **Проверенные версии пакетов** — `release_v9/zenodo/Project-Onyx_v9/versions.txt`:
  Python 3.12.3, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.10.0,
  xgboost 3.4.1, lightgbm 4.7.0, lightkurve 2.6.0, astropy 8.0.3, shap 0.54.1.
  Другие версии XGBoost могут дать немного другие вероятности: сверяйтесь с хешами.

## 7. Ожидаемые значения (контрольные точки)

| Артефакт | Контрольное значение |
|---|---|
| Размеченных сигналов | 555 (CONFIRMED 278, FALSE POSITIVE 277), 482 звезды |
| Тест | 119 сигналов, 96 звёзд |
| ROC-AUC (A0, тест) | 0,989 (0,976; 0,998) |
| Охват при цели (а) | 98/119 = 0,824 (0,748; 0,894) |
| Точность на принятых | 0,990 (0,968; 1,000); ошибок 1 из 98 |
| Пороги (а) | t₊ = 0,85, t₋ = 0,30, s₀ = 0,20 |
| Вердикты на 118 KOI-CANDIDATE | CANDIDATE 36, FALSE 10, REVIEW 72 |
| `features_demo.csv` sha256 | `3cd3250b856a3454f719e62fc9c60382eb8a668eb1fe6c5bb553631075786e64` |

## 8. Ограничения воспроизводимости

- **Сеть и MAST.** Повторное извлечение зависит от доступности архива и версии
  `lightkurve`; при недоступности звезды попадают в `features_demo_failed.csv`, и
  счётчики меняются.
- **Плавающая точка.** XGBoost с `tree_method = 'hist'` и `n_jobs = 1` детерминирован
  при одном и том же окружении; смена версии или числа потоков может изменить
  вероятности в 3–4-м знаке.
- **Однократность теста — это правило протокола, а не техническое ограничение.**
  Скрипт можно запустить снова, но тогда `rerun = true`, и такой результат нельзя
  выдавать за однократный.
- **Малый тест.** 119 сигналов на 96 звёздах: доверительные интервалы широкие, различия
  абляций разрешаются плохо. Смотреть нужно на парные интервалы разностей.
