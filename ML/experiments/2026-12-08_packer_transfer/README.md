# Добавление упаковщиков к обучению комплектовщиков

[Задача Buildin](https://buildin.ai/1f836c84-f673-4642-b899-2f5b8640e300) · [Run All](../../packer_transfer.ipynb) · [Паспорт](experiment.json)

## Вывод

На одинаковых 37 тестовых комплектовщиках из 23 групп источников MAE изменилась с 447.82 до 440.57 ₽/смену. Разница: -7.25 ₽; 95% интервал при парном пересэмплировании групп [-52.83; 47.47] ₽.

Интервал и малый размер среза нужно учитывать вместе с точечной оценкой. Этот исторический эксперимент не является проверкой на новом периоде и не даёт оснований автоматически менять рабочую модель.

## Как сравнивали

Использованы готовые непересекающиеся срезы: 37 комплектовщиков и 64 упаковщика с точной суммой или закрытой вилкой за смену на руки. Три внешних фолда удерживают целые группы источников; validation выделяется только внутри остальных групп. Упаковщики добавляются только из групп, представленных в train комплектовщиков. Новые параметры по тесту не подбирались. Оба варианта используют fit/predict из salary_gold.py, CHEWBY, CatBoost 250 итераций и глубину 6, без текста. Изменяется только состав обучения. Каждая тестовая вакансия оценивается один раз в каждой модели.

```text
 fold  train_picking  validation_picking  test_picking  added_packing  added_groups  test_groups
    0             18                   6            13             17             3            8
    1             22                   3            12             14             2            7
    2             20                   5            12              4             2            8
```

```text
         arm  test_n  test_groups        mae  mape_pct    pinball  interval_coverage
    baseline      37           23 447.817774  8.894990 210.015282            0.27027
with_packing      37           23 440.572429  8.561112 208.795696            0.27027
```

## Допущения для обсуждения

- Prepared keyword roles and source groups are operational proxies, not independent human labels or legal employer IDs.
- Card-declared shift and explicit net tax are accepted unless the existing annotation found a contradiction.
- Closed ranges use midpoints; lower bounds are excluded from this point-target experiment.
- Placement city and declared conditions are proxies; actual workload is not fully controlled.
- Small held-out groups and historical snapshot limit generalization. No fresh-period test exists here.

## Артефакты и воспроизведение

`python -m pip install -r ML/requirements-packer-transfer.txt`; затем Run All в ноутбуке. Точная копия готовой разметки из Git-коммита 0ffa297b8765a05f9afb137ea7a98f9d4f7cb0cd включена в пакет; разметка и датасет проверяются по SHA-256.

[Метрики](paired_metrics.csv) · [Фолды и число добавленных строк](folds.csv) · [Разбиение по ID](split_ids.csv) · [Парные прогнозы](predictions.csv) · [Неопределённость MAE](paired_mae_uncertainty.json) · [Вход](input.csv)
