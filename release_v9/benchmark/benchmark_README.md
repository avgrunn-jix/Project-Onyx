# Onyx Kepler benchmark v9

Готовый benchmark-набор для бинарной классификации транзитных сигналов Kepler по версии
конвейера **v9** (`PIPELINE_VERSION = 9|quick=0|flatten_days=3|max_signals=4`, коммит `04eaf3a`).

- **555 размеченных сигналов** (CONFIRMED 278 / FALSE POSITIVE 277) на 482 звёздах KIC.
- **38 входных признаков** модели `A0` (`onyx_features.compute_feature_columns(df, exclude_coverage=True)`).
- Разбиение по звёздам `train / val / calib / test` = 274 / 82 / 80 / 119 сигналов,
  пересечение KIC между частями **отсутствует** (звезда целиком в одной части).
- 13 кластеров общих эфемерид (50 звёзд) целиком лежат в одной части.
- 4 столбца `catalog_koi_fpflag_*` — метаданные каталога, **в признаки модели не входят**.

## Что исключено из набора

Из 3220 извлечённых сигналов в набор попали только `MATCHED` сигналы с диспозицией
CONFIRMED или FALSE POSITIVE (555). Исключены: `UNMATCHED` (2451), `HARMONIC` (92),
`KOI-CANDIDATE` (118) и 4 сигнала витринной системы Kepler-80 (KIC 4852528) — они не
участвуют в обучении, калибровке и метриках.

## Файлы

| Файл | Содержимое |
|---|---|
| `onyx_kepler_benchmark_v9.csv` | 555 сигналов × (6 + 38 + 4) колонок. |
| `benchmark_splits.csv` | По одной строке на звезду KIC: часть, число сигналов, номер кластера эфемерид. |
| `benchmark_ephemeris_clusters.csv` | 13 кластеров общих эфемерид E1: состав звёзд, часть, медианный период. |
| `data_dictionary.csv` | Все колонки: тип, единицы, группа, входит ли в 38 признаков, в каких абляциях A1–A7 исключается. |

## Загрузка в pandas

```python
import pandas as pd

df = pd.read_csv('onyx_kepler_benchmark_v9.csv')
features = [c for c in df.columns
            if c not in ('signal_id', 'kic', 'ephemeris_cluster_id', 'split', 'label', 'y')
            and not c.startswith('catalog_')]
assert len(features) == 38

X, y = df[features], df['y']

# 1) ни одна звезда не встречается более чем в одной части
parts = {name: set(g['kic']) for name, g in df.groupby('split')}
names = sorted(parts)
assert all(parts[a].isdisjoint(parts[b])
           for i, a in enumerate(names) for b in names[i + 1:])

# 2) метаданные каталога не попадают в матрицу признаков
assert not any(c.startswith('catalog_') for c in features)
```

## Правила использования

- Разбиение **фиксировано**: `test` открывается один раз; подбор гиперпараметров и порогов
  на `test` недопустим. Для собственных экспериментов используйте `train` / `val`, пороги
  калибруйте на `calib`.
- Группировка при кросс-валидации — **по `kic`** (StratifiedGroupKFold), иначе метрики завышаются.
- `ephemeris_cluster_id` полезен как вторая группа: звёзды одного кластера не независимы.

## Происхождение

Набор собран скриптом `release_v9/build_release_v9.py` из артефактов прогона v9:
`features_demo.csv` (извлечение, sha256 `3cd3250b856a3454f719e62fc9c60382eb8a668eb1fe6c5bb553631075786e64`), `e1_signal_registry.csv`,
`e1_split_stars.csv`, `split_calib_ids.csv`, `split_test_ids.csv`, `e1_provenance.json`.
Полный конвейер воспроизведения — в `docs/REPRODUCIBILITY.md`.

## Лицензия

Данные распространяются по лицензии **CC-BY-4.0** (Creative Commons Attribution 4.0
International), код проекта — по лицензии **MIT**. См. `LICENSE`.

При использовании ссылайтесь на `CITATION.cff` (Э.Р. Галяутдинов, М.Ю. Зарубин,
Project-Onyx v9, https://github.com/avgrunn-jix/Project-Onyx).
