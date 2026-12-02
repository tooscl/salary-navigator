# Журнал ML-экспериментов

Одна строка соответствует одному запуску ноутбука. ID ведёт к паспорту прогона. Pinball для сравнения рассчитан на общих размеченных ID с прогнозом обеих моделей. Число прогнозов в таблице относится к размеченному общему тесту. Охват по всем тестовым ID есть в паспорте. Время обучения суммировано по фолдам в порядке база / вариант.

[Пайплайн экспериментов](../salary_experiment_pipeline.ipynb) · [Инструкция для участников и ИИ-агентов](GUIDE.md) · [Хранение пакетов](../models/README.md)

Пересобрать таблицу из JSON можно из корня проекта командой `python ML/update_experiment_index.py`.

Поле «Изменение» описывает, что поменялось. В «Комментарии автора» можно объяснить, зачем это сделали, или записать наблюдение по результатам. Оба текста берутся из паспорта.

## Сопоставимые прогоны

| ID и паспорт | Изменение | Комментарий автора | Pinball, общий тест ↓ | Pinball, gold ↓ | Прогнозы на размеченном общем тесте | Время по часам, с | Время CPU, с | Пакеты прогона | Архивный бейзлайн |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| <a name="run-2026-12-03_salary_exact_only"></a>[`2026-12-03_salary_exact_only`](2026-12-03_salary_exact_only/experiment.json) | Обучение только на точных суммах | Проверка влияния середин закрытых вилок на качество и охват на общем тесте и Gold. | 0.8334 → 1.0154 | 0.3099 → 0.3458 | 3160/3170 → 2947/3170 | 8.0 / 3.0 | 31.2 / 11.1 | — | [Архивная база](../models/2026-11-18_salary_routing/global.joblib) |
| <a name="run-2026-11-25_salary_routing_weekly"></a>[`2026-11-25_salary_routing_weekly`](2026-11-25_salary_routing_weekly/experiment.json) | Повторили сравнение с замером времени на CPU | Повторили запуск на тех же трёх фолдах. По часам база обучалась 37,0 с, вариант с текстом — 65,5 с. Оба варианта дали 3 160 прогнозов из 3 170 на размеченном общем тесте. | 0.8098 → 0.8207 | 0.3161 → 0.3035 | 3160/3170 → 3160/3170 | 37.0 / 65.5 | 99.0 / 137.7 | [Пакеты](../models/2026-11-25_salary_routing_weekly) | [Архивная база](../models/2026-11-18_salary_routing/global.joblib) |
| <a name="run-2026-11-25_salary_routing_text_features"></a>[`2026-11-25_salary_routing_text_features`](2026-11-25_salary_routing_text_features/experiment.json) | Добавили TF-IDF + SVD из текста вакансий | Проверили, помогает ли текст сверх структурированных полей. На Gold pinball снизился с 0,316 до 0,304. На общем тесте он вырос с 0,810 до 0,821. | 0.8098 → 0.8207 | 0.3161 → 0.3035 | 3160/3170 → 3160/3170 | — | — | [Пакеты](../models/2026-11-25_salary_routing_text_features) | [Архивная база](../models/2026-11-18_salary_routing/global.joblib) |

## Расширенные задачи опубликованной суммы

| Эксперимент | Что проверили | Таблицы |
| --- | --- | --- |
| [`2026-12-02_salary_specialists_automl`](2026-12-02_salary_specialists_automl/experiment.json) | Модели по режиму и профессии, LightGBM, XGBoost и AutoGluon | [Таблица экспериментов](2026-12-02_salary_specialists_automl/experiment_table.csv) · [Модели](2026-12-02_salary_specialists_automl/model_trials.csv) |
| [`2026-12-02_salary_leakage_automl`](2026-12-02_salary_leakage_automl/experiment.json) | Аудит утечки, AutoGluon без зарплатных полей, групповой бэггинг и калибровка | [Таблица экспериментов](2026-12-02_salary_leakage_automl/experiment_table.csv) · [Модели](2026-12-02_salary_leakage_automl/model_trials.csv) |
| [`2026-12-02_salary_hourly_reliability`](2026-12-02_salary_hourly_reliability/experiment.json) | Почасовые квантили на удержанных группах работодателей, взвешивание по качеству часов и проверка инвариантности. Pinball 49.23 ₽/ч | [Таблица экспериментов](2026-12-02_salary_hourly_reliability/experiment_table.csv) · [Модели](2026-12-02_salary_hourly_reliability/model_trials.csv) |
| [`2026-12-02_salary_hourly_benchmark`](2026-12-02_salary_hourly_benchmark/experiment.json) | Почасовые сценарии, CatBoost с текстом, AutoGluon и парное сравнение с пересчётом | [Таблица экспериментов](2026-12-02_salary_hourly_benchmark/experiment_table.csv) · [Модели](2026-12-02_salary_hourly_benchmark/model_trials.csv) |
| [`2026-12-02_salary_catboost_text`](2026-12-02_salary_catboost_text/experiment.json) | Подбор CatBoost и сравнение TF-IDF, RuBERT и E5 | [Метрики](2026-12-02_salary_catboost_text/metrics.csv) · [Варианты](2026-12-02_salary_catboost_text/validation_ablation.csv) · [Конфигурации](2026-12-02_salary_catboost_text/trials.jsonl) |

## Архивные исследования

- [2026-11-18_salary_routing](2026-11-18_salary_routing/experiment.json)
- [2026-11-18_salary_hourly](2026-11-18_salary_hourly/experiment.json)
- [2026-11-18_priority_salary_gold](2026-11-18_priority_salary_gold/experiment.json)
- [2026-11-05_083314_tfidf_catboost_quantile](2026-11-05_083314_tfidf_catboost_quantile/experiment.json)
