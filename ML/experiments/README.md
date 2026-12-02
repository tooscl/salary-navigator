# Журнал ML-экспериментов

У каждого запуска есть паспорт. В таблице сопоставимых прогонов pinball рассчитан на общих размеченных ID. Для новых строк дробь показывает число общих прогнозов и число размеченных вакансий в срезе. Денежная единица указана рядом с pinball. Для запусков маршрутизации приведён нормированный pinball. Время обучения суммировано по фолдам в порядке база / вариант.

[Пайплайн экспериментов](../salary_experiment_pipeline.ipynb) · [Инструкция для участников и ИИ-агентов](GUIDE.md) · [Хранение пакетов](../models/README.md)

Пересобрать журнал и полный реестр из сохранённых результатов можно из корня проекта командой `python ML/update_experiment_index.py`.

У прогонов из пайплайна изменение и комментарий берутся из паспорта. В строках классификации Macro-F1 приведён в комментарии.

## Сопоставимые прогоны

Gold использует приоритетные вакансии из зафиксированного списка и нормированный pinball. В новых строках показано пересечение с парным тестом. Сумма и единица сверены с Gold, при пересчёте на час сверены часы и масштаб. Размер среза указан рядом с оценкой. [Список Gold](2026-11-18_priority_salary_gold/gold.csv)

Времена идут в порядке ориентир / вариант. «Замеры» ведут к протоколам конфигураций с описанием этапа. CPU заполнен по прямым замерам процессорного времени. В колонке архивного бейзлайна доступны веса либо сохранённые прогнозы и оценки ориентира.

| ID и паспорт | Изменение или срез | Комментарий автора | Pinball, парный тест ↓ | Pinball, gold ↓ | Прогнозы на размеченном общем тесте | Время по часам, с | Время CPU, с | Пакеты прогона | Архивный бейзлайн |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| <a name="run-2026-12-02_salary_hourly_baseline"></a>[2026-12-02_salary_hourly_baseline](../models/2026-12-02_salary_hourly_baseline/manifest.json) | Точечная оценка, удержанные работодатели | Воспроизведение теста. Сильнейший простой ориентир → ансамбль до калибровки. [Данные](../models/2026-12-02_salary_hourly_baseline/manifest.json) | 53,20 → 48,91 ₽/ч | 0,0832 → 0,0767 · 370 ID | 793/793 | 5,4 / 19,2 · [Повторный замер](../models/2026-12-02_salary_hourly_baseline/refit_timing.json) | 7,8 / 24,0 | [Пакет](../models/2026-12-02_salary_hourly_baseline) | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| <a name="run-2026-12-02_salary_hourly_reliability"></a>[2026-12-02_salary_hourly_reliability](2026-12-02_salary_hourly_reliability/experiment.json) | Точечная оценка, удержанные работодатели | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,20 → 49,23 ₽/ч | 0,0832 → 0,0776 · 370 ID | 793/793 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | baseline → selected\_raw. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,20 → 48,91 ₽/ч | 0,0832 → 0,0767 · 370 ID | 793/793 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | [Пакет](../models/2026-12-02_salary_hourly_baseline) | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | main\_selected → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 49,23 → 49,23 ₽/ч | 0,0776 → 0,0776 · 370 ID | 793/793 | — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | cat\_selected → combinations\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,79 → 53,15 ₽/ч | 0,0866 → 0,0866 · 370 ID | 793/793 | 7,8 / 12,9 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | selected\_raw → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 48,91 → 49,23 ₽/ч | 0,0767 → 0,0776 · 370 ID | 793/793 | — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | [Пакет](../models/2026-12-02_salary_hourly_baseline) | [Данные ориентира](../models/2026-12-02_salary_hourly_baseline) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | baseline → cat\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,20 → 53,79 ₽/ч | 0,0832 → 0,0866 · 370 ID | 793/793 | 9,0 / 7,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | cat\_selected → auto\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,79 → 53,54 ₽/ч | 0,0866 → 0,0872 · 370 ID | 793/793 | 7,8 / 10,7 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | cat\_selected → segment\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,79 → 53,13 ₽/ч | 0,0866 → 0,0845 · 370 ID | 793/793 | 7,8 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | cat\_selected → reliability\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,79 → 55,21 ₽/ч | 0,0866 → 0,0873 · 370 ID | 793/793 | 7,8 / 8,3 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | fixed\_direct\_conditions → train\_native\_only. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 52,98 → 103,73 ₽/ч | 0,0853 → 0,1888 · 370 ID | 793/793 | 9,1 / 8,3 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | random\_size\_match\_261202 → exclude\_detected\_salary. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 59,14 → 68,91 ₽/ч | 0,0962 → 0,1217 · 370 ID | 793/793 | 9,0 / 10,1 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | random\_size\_match\_261203 → exclude\_detected\_salary. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 62,56 → 68,91 ₽/ч | 0,1010 → 0,1217 · 370 ID | 793/793 | 8,6 / 10,1 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели | random\_size\_match\_261204 → exclude\_detected\_salary. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 59,00 → 68,91 ₽/ч | 0,0940 → 0,1217 · 370 ID | 793/793 | 8,6 / 10,1 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Нижняя граница, удержанные работодатели | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 45,12 → 46,47 ₽/ч | — | 779/779 | 6,0 / 4,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Нижняя граница, удержанные работодатели | baseline → selected\_raw. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 45,12 → 43,84 ₽/ч | — | 779/779 | 6,0 / 4,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Нижняя граница, удержанные работодатели | selected\_raw → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,84 → 46,47 ₽/ч | — | 779/779 | 4,8 / 4,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Нижняя граница, удержанные работодатели | baseline → cat\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 45,12 → 43,84 ₽/ч | — | 779/779 | 6,0 / 4,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Нижняя граница, удержанные работодатели | cat\_selected → auto\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,84 → 45,34 ₽/ч | — | 779/779 | 4,8 / 8,4 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Верхняя граница, удержанные работодатели | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 93,99 → 75,25 ₽/ч | — | 75/75 | 2,4 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Верхняя граница, удержанные работодатели | baseline → selected\_raw. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 93,99 → 81,23 ₽/ч | — | 75/75 | 2,4 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Верхняя граница, удержанные работодатели | selected\_raw → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 81,23 → 75,25 ₽/ч | — | 75/75 | — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Верхняя граница, удержанные работодатели | baseline → cat\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 93,99 → 79,24 ₽/ч | — | 75/75 | 2,4 / 0,4 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Верхняя граница, удержанные работодатели | cat\_selected → auto\_selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 79,24 → 77,78 ₽/ч | — | 75/75 | 0,4 / 7,3 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, исходно почасовая ставка | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 113,08 → 118,13 ₽/ч | 0,0908 → 0,0861 · 13 ID | 68/68 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, сумма в тексте не обнаружена | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 65,12 → 59,56 ₽/ч | 0,1048 → 0,0823 · 43 ID | 173/173 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, кассиры | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 33,17 → 23,96 ₽/ч | 0,0689 → 0,0510 · 58 ID | 64/64 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, кассиры санкт-петербурга | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 32,24 → 24,51 ₽/ч | 0,0735 → 0,0551 · 19 ID | 20/20 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, однозначная длительность | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 79,70 → 74,90 ₽/ч | 0,1449 → 0,1308 · 23 ID | 79/79 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, точные часы из карточки | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 80,67 → 75,90 ₽/ч | 0,1449 → 0,1308 · 23 ID | 71/71 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, середина диапазона часов | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,67 → 38,83 ₽/ч | 0,0787 → 0,0736 · 334 ID | 645/645 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, точная сумма | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 42,92 → 39,00 ₽/ч | 0,0656 → 0,0586 · 119 ID | 248/248 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, середина диапазона суммы | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 57,88 → 53,88 ₽/ч | 0,0916 → 0,0867 · 251 ID | 545/545 | 9,0 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,09 → 43,81 ₽/ч | 0,0771 → 0,0796 · 357 ID | 716/716 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | baseline → selected\_raw. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,09 → 43,53 ₽/ч | 0,0771 → 0,0791 · 357 ID | 716/716 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | fixed\_direct\_conditions → fixed\_shift\_conditions. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 45,79 → 43,10 ₽/ч | 0,0794 → 0,0771 · 357 ID | 716/716 | 9,2 / 9,0 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | fixed\_direct\_conditions → fixed\_shift\_weighted\_conditions. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 45,79 → 43,24 ₽/ч | 0,0794 → 0,0773 · 357 ID | 716/716 | 9,2 / 9,3 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | cat\_direct\_conditions → cat\_shift\_conditions. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 47,81 → 43,54 ₽/ч | 0,0880 → 0,0799 · 357 ID | 716/716 | 12,4 / 9,0 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | cat\_direct\_conditions → cat\_shift\_weighted\_conditions. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 47,81 → 42,75 ₽/ч | 0,0880 → 0,0762 · 357 ID | 716/716 | 12,4 / 10,5 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | cat\_shift\_conditions → cat\_shift\_weighted\_conditions. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 43,54 → 42,75 ₽/ч | 0,0799 → 0,0762 · 357 ID | 716/716 | 9,0 / 10,5 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | auto\_direct\_raw\_WeightedEnsemble → auto\_shift\_raw\_WeightedEnsemble. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 47,69 → 44,90 ₽/ч | 0,0882 → 0,0828 · 357 ID | 716/716 | 23,0 / 9,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, удержанные работодатели, сменные с независимыми часами | auto\_direct\_log\_WeightedEnsemble → auto\_shift\_log\_WeightedEnsemble. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 47,59 → 44,44 ₽/ч | 0,0886 → 0,0833 · 357 ID | 716/716 | 10,0 / 9,8 · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, сумма в тексте не обнаружена, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 53,82 → 53,68 ₽/ч | 0,0832 → 0,0803 · 42 ID | 155/155 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, кассиры, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 25,16 → 24,14 ₽/ч | 0,0538 → 0,0501 · 55 ID | 60/60 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, кассиры санкт-петербурга, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 23,77 → 23,70 ₽/ч | 0,0532 → 0,0534 · 19 ID | 19/19 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, однозначная длительность, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 74,82 → 76,45 ₽/ч | 0,1215 → 0,1214 · 23 ID | 71/71 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, точные часы из карточки, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 74,82 → 76,45 ₽/ч | 0,1215 → 0,1214 · 23 ID | 71/71 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, середина диапазона часов, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 39,60 → 40,22 ₽/ч | 0,0740 → 0,0767 · 334 ID | 645/645 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, точная сумма, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 33,55 → 33,67 ₽/ч | 0,0602 → 0,0585 · 114 ID | 225/225 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| [Почасовые ставки на удержанных работодателях](#run-2026-12-02_salary_hourly_reliability) | Точечная оценка, середина диапазона суммы, сменные с независимыми часами | baseline → selected. [Данные](2026-12-02_salary_hourly_reliability/paired_comparison.csv) | 47,46 → 48,46 ₽/ч | 0,0850 → 0,0895 · 243 ID | 491/491 | 9,2 / — · [Замеры](2026-12-02_salary_hourly_reliability/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_reliability/predictions_oof.csv.gz) |
| <a name="run-2026-12-02_salary_hourly_benchmark"></a>[2026-12-02_salary_hourly_benchmark](2026-12-02_salary_hourly_benchmark/experiment.json) | Точечная оценка, все почасовые | Эмпирические квартили → выбор на validation. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 134,69 → 124,58 ₽/ч | 0,1886 → 0,1691 · 388 ID | 849/849 | — · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Нижняя граница, все почасовые | Эмпирические квартили → выбор на validation. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 71,18 → 62,17 ₽/ч | — | 807/807 | — · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Верхняя граница, все почасовые | Эмпирические квартили → выбор на validation. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 83,76 → 86,00 ₽/ч | — | 53/78 | — · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Точечная оценка, сменные | CatBoost за час → за смену с пересчётом. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 114,76 → 103,08 ₽/ч | 0,2052 → 0,1694 · 375 ID | 770/770 | 156,2 / 178,6 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Нижняя граница, сменные | CatBoost за час → за смену с пересчётом. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 55,26 → 58,80 ₽/ч | — | 751/751 | 159,3 / 162,1 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Верхняя граница, сменные | CatBoost за час → за смену с пересчётом. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 61,56 → 81,24 ₽/ч | — | 50/72 | 26,0 / 32,9 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Точечная оценка, сменные | CatBoost за час → за смену с весом 1/часы. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 114,76 → 104,24 ₽/ч | 0,2052 → 0,1718 · 375 ID | 770/770 | 156,2 / 187,9 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Нижняя граница, сменные | CatBoost за час → за смену с весом 1/часы. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 55,26 → 58,38 ₽/ч | — | 751/751 | 159,3 / 132,0 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Верхняя граница, сменные | CatBoost за час → за смену с весом 1/часы. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 61,56 → 65,99 ₽/ч | — | 50/72 | 26,0 / 30,4 · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Точечная оценка, сменные | AutoGluon за час → за смену с пересчётом. [Данные](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) | 108,63 → 106,26 ₽/ч | 0,1814 → 0,1767 · 375 ID | 770/770 | — · [Замеры](2026-12-02_salary_hourly_benchmark/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/predictions_oof.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Точечная оценка, сменные | Узкое → расширенное обучение сменного CatBoost. [Данные](2026-12-02_salary_hourly_benchmark/wide_shift_predictions.csv) | 107,61 → 109,07 ₽/ч | 0,1733 → 0,1841 · 375 ID | 770/770 | — | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/wide_shift_predictions.csv) |
| [Почасовые сценарии](#run-2026-12-02_salary_hourly_benchmark) | Исходно почасовые, один фолд | AutoGluon только на исходно почасовых → на смешанных метках. [Данные](2026-12-02_salary_hourly_benchmark/native_hour_matched.csv) | 118,04 → 97,16 ₽/ч | 0,1335 → 0,0592 · 5 ID | 23/23 | — | — | — | [Данные ориентира](2026-12-02_salary_hourly_benchmark/native_hour_matched.csv) |
| <a name="run-2026-12-02_salary_leakage_automl"></a>[2026-12-02_salary_leakage_automl](2026-12-02_salary_leakage_automl/experiment.json) | Нижняя граница, ₽/ч | Предыдущий выбранный вариант → AutoGluon card\_only. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 79,28 → 133,69 ₽/ч | — | 5/5 | — / 2,2 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Нижняя граница, ₽/ед. | Предыдущий выбранный вариант → AutoGluon card\_only. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 51 939,68 → 46 347,20 ₽/ед. | — | 6/6 | — / 2,6 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Нижняя граница, ₽/смену | Предыдущий выбранный вариант → AutoGluon card\_only. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 2 085,20 → 2 019,73 ₽/смену | — | 310/310 | — / 3,2 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Нижняя граница, ₽, период неизвестен | Предыдущий выбранный вариант → AutoGluon strict\_conditions. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 24 002,35 → 24 017,90 ₽, период неизвестен | — | 479/479 | — / 4,3 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Точечная оценка, ₽/ч | Предыдущий выбранный вариант → AutoGluon card\_only. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 107,93 → 107,82 ₽/ч | 0,3853 → 0,2878 · 2 ID | 8/8 | — / 2,3 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Точечная оценка, ₽/ед. | Предыдущий выбранный вариант → AutoGluon exclude\_amounts. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 22 338,99 → 26 146,09 ₽/ед. | — | 20/20 | — / 2,5 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Точечная оценка, ₽/смену | Предыдущий выбранный вариант → AutoGluon strict\_conditions. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 10 488,16 → 10 390,89 ₽/смену | 0,6324 → 0,4837 · 89 ID | 340/340 | — / 3,8 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Точечная оценка, ₽, период неизвестен | Предыдущий выбранный вариант → AutoGluon strict\_log\_target. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 20 041,49 → 19 469,71 ₽, период неизвестен | — | 962/962 | — / 4,7 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Верхняя граница, ₽/смену | Предыдущий выбранный вариант → AutoGluon strict\_conditions. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 4 308,08 → 4 494,63 ₽/смену | — | 219/219 | — / 3,6 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| [Аудит утечки и AutoGluon](#run-2026-12-02_salary_leakage_automl) | Верхняя граница, ₽, период неизвестен | Предыдущий выбранный вариант → AutoGluon strict\_conditions. [Данные](2026-12-02_salary_leakage_automl/test_predictions.csv) | 14 734,70 → 15 676,24 ₽, период неизвестен | — | 230/230 | — / 4,2 · [Замеры](2026-12-02_salary_leakage_automl/experiment_table.csv) | — | — | [Данные ориентира](2026-12-02_salary_specialists_automl/test_predictions.csv) |
| <a name="run-2026-12-02_salary_specialists_automl"></a>[2026-12-02_salary_specialists_automl](2026-12-02_salary_specialists_automl/experiment.json) | Нижняя граница, ₽/ч | Предыдущий CatBoost → global\_selected. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 79,28 → 79,28 ₽/ч | — | 5/5 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Нижняя граница, ₽/ед. | Предыдущий CatBoost → global\_selected. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 51 939,68 → 51 939,68 ₽/ед. | — | 6/6 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Нижняя граница, ₽/смену | Предыдущий CatBoost → combined\_routes. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 2 255,23 → 2 085,20 ₽/смену | — | 310/310 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Нижняя граница, ₽, период неизвестен | Предыдущий CatBoost → profession\_blend. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 24 463,41 → 24 002,35 ₽, период неизвестен | — | 479/479 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Точечная оценка, ₽/ч | Предыдущий CatBoost → mode\_blend. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 107,93 → 107,93 ₽/ч | 0,3853 → 0,3853 · 2 ID | 8/8 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Точечная оценка, ₽/ед. | Предыдущий CatBoost → global\_selected. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 24 628,04 → 22 338,99 ₽/ед. | — | 20/20 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Точечная оценка, ₽/смену | Предыдущий CatBoost → combined\_routes. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 10 880,67 → 10 488,16 ₽/смену | 0,5799 → 0,6324 · 89 ID | 340/340 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Точечная оценка, ₽, период неизвестен | Предыдущий CatBoost → combined\_routes. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 20 179,94 → 20 041,49 ₽, период неизвестен | — | 962/962 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Верхняя граница, ₽/смену | Предыдущий CatBoost → mode\_blend. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 4 274,12 → 4 308,08 ₽/смену | — | 219/219 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| [Сегментные модели и AutoML](#run-2026-12-02_salary_specialists_automl) | Верхняя граница, ₽, период неизвестен | Предыдущий CatBoost → profession\_blend. [Данные](2026-12-02_salary_specialists_automl/test_predictions.csv) | 14 563,29 → 14 734,70 ₽, период неизвестен | — | 230/230 | — · [Замеры](2026-12-02_salary_specialists_automl/model_trials.csv) | — | — | [Данные ориентира](2026-12-02_salary_catboost_text/test_predictions.csv) |
| <a name="run-2026-12-02_salary_catboost_text"></a>[2026-12-02_salary_catboost_text](2026-12-02_salary_catboost_text/experiment.json) | Нижняя граница, ₽/ч | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 114,33 → 79,28 ₽/ч | — | 5/5 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Нижняя граница, ₽/ед. | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 43 624,92 → 51 939,68 ₽/ед. | — | 6/6 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Нижняя граница, ₽/смену | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 2 121,27 → 2 255,23 ₽/смену | — | 310/310 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Нижняя граница, ₽, период неизвестен | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 26 869,04 → 24 463,41 ₽, период неизвестен | — | 479/479 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Точечная оценка, ₽/ч | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 106,25 → 107,93 ₽/ч | 0,3225 → 0,3853 · 2 ID | 8/8 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Точечная оценка, ₽/ед. | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 25 479,17 → 24 628,04 ₽/ед. | — | 20/20 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Точечная оценка, ₽/смену | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 11 080,22 → 10 880,67 ₽/смену | 0,6790 → 0,5799 · 89 ID | 340/340 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Точечная оценка, ₽, период неизвестен | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 21 382,37 → 20 179,94 ₽, период неизвестен | — | 962/962 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Верхняя граница, ₽/смену | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 4 417,40 → 4 274,12 ₽/смену | — | 219/219 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [CatBoost с TF-IDF, RuBERT и E5](#run-2026-12-02_salary_catboost_text) | Верхняя граница, ₽, период неизвестен | Рекомендованная v2 → CatBoost с подбором текстовых признаков. [Данные](2026-12-02_salary_catboost_text/test_predictions.csv) | 19 666,08 → 14 563,29 ₽, период неизвестен | — | 230/230 | — · [Замеры](2026-12-02_salary_catboost_text/trials.jsonl) | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| <a name="run-salary_expanded_v2"></a>[salary_expanded_v2](salary_expanded_v2/summary.json) | Нижняя граница, ₽/ч | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 121,50 → 114,33 ₽/ч | — | 5/5 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Нижняя граница, ₽/ед. | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 43 196,18 → 43 624,92 ₽/ед. | — | 6/6 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Нижняя граница, ₽/смену | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 2 121,27 → 2 121,27 ₽/смену | — | 310/310 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Нижняя граница, ₽, период неизвестен | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 28 788,57 → 26 869,04 ₽, период неизвестен | — | 479/479 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Точечная оценка, ₽/ч | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 107,08 → 106,25 ₽/ч | 0,3223 → 0,3225 · 2 ID | 8/8 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Точечная оценка, ₽/ед. | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 25 479,17 → 25 479,17 ₽/ед. | — | 20/20 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Точечная оценка, ₽/смену | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 11 458,58 → 11 080,22 ₽/смену | 0,7457 → 0,6790 · 89 ID | 340/340 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Точечная оценка, ₽, период неизвестен | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 26 689,64 → 21 382,37 ₽, период неизвестен | — | 962/962 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Верхняя граница, ₽/смену | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 4 810,70 → 4 417,40 ₽/смену | — | 219/219 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Верхняя граница, ₽, период неизвестен | Эмпирический ориентир → вариант, выбранный на валидации. [Данные](salary_expanded_v2/predictions.csv) | 22 553,80 → 19 666,08 ₽, период неизвестен | — | 230/230 | — | — | — | [Данные ориентира](salary_expanded_v2/predictions.csv) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽/ед. | majority → random\_forest. Macro-F1 0,262 → 0,690. [Данные](salary_expanded_v2/summary.json) | — | — | 17/17 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽/ед. | majority → predicted\_quantile\_rule. Macro-F1 0,262 → 0,917. [Данные](salary_expanded_v2/summary.json) | — | — | 17/17 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽/смену | majority → random\_forest. Macro-F1 0,189 → 0,604. [Данные](salary_expanded_v2/summary.json) | — | — | 340/340 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽/смену | majority → predicted\_quantile\_rule. Macro-F1 0,189 → 0,771. [Данные](salary_expanded_v2/summary.json) | — | — | 340/340 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽, период неизвестен | majority → random\_forest. Macro-F1 0,223 → 0,591. [Данные](salary_expanded_v2/summary.json) | — | — | 962/962 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| [Расширенная выборка v2](#run-salary_expanded_v2) | Трёхклассовая оценка, ₽, период неизвестен | majority → predicted\_quantile\_rule. Macro-F1 0,223 → 0,699. [Данные](salary_expanded_v2/summary.json) | — | — | 962/962 | — | — | — | [Данные ориентира](salary_expanded_v2/summary.json) |
| <a name="run-salary_start_v1"></a>[salary_start_v1](salary_start_v1/metrics.json) | Точечная оценка, ₽/смену | Эмпирические квартили → квантильная модель. [Данные](salary_start_v1/predictions.csv) | 750,21 → 688,43 ₽/смену | 0,1771 → 0,1841 · 49 ID | 106/106 | — | — | — | [Данные ориентира](salary_start_v1/predictions.csv) |
| [Стартовая регрессия и классификация](#run-salary_start_v1) | Трёхклассовая оценка | train\_majority → learned\_model. Macro-F1 0,189 → 0,629. [Данные](salary_start_v1/metrics.json) | — | — | 106/106 | — | — | — | [Данные ориентира](salary_start_v1/metrics.json) |
| [Стартовая регрессия и классификация](#run-salary_start_v1) | Трёхклассовая оценка | train\_majority → predicted\_quantile\_rule. Macro-F1 0,189 → 0,788. [Данные](salary_start_v1/metrics.json) | — | — | 106/106 | — | — | — | [Данные ориентира](salary_start_v1/metrics.json) |
| <a name="run-2026-11-25_salary_routing_weekly"></a>[`2026-11-25_salary_routing_weekly`](2026-11-25_salary_routing_weekly/experiment.json) | Повторили сравнение с замером времени на CPU | Повторили запуск на тех же трёх фолдах. По часам база обучалась 37,0 с, вариант с текстом — 65,5 с. Оба варианта дали 3 160 прогнозов из 3 170 на размеченном общем тесте. | 0.8098 → 0.8207 | 0.3161 → 0.3035 | 3160/3170 → 3160/3170 | 37.0 / 65.5 | 99.0 / 137.7 | [Пакеты](../models/2026-11-25_salary_routing_weekly) | [Архивная база](../models/2026-11-18_salary_routing/global.joblib) |
| <a name="run-2026-11-25_salary_routing_text_features"></a>[`2026-11-25_salary_routing_text_features`](2026-11-25_salary_routing_text_features/experiment.json) | Добавили TF-IDF + SVD из текста вакансий | Проверили, помогает ли текст сверх структурированных полей. На Gold pinball снизился с 0,316 до 0,304. На общем тесте он вырос с 0,810 до 0,821. | 0.8098 → 0.8207 | 0.3161 → 0.3035 | 3160/3170 → 3160/3170 | — | — | [Пакеты](../models/2026-11-25_salary_routing_text_features) | [Архивная база](../models/2026-11-18_salary_routing/global.joblib) |

## Полный реестр результатов

[Скачать сводную таблицу](results.csv) · 18 864 записей

В реестре собраны метрики, срезы, парные сравнения, охват, аудит и обучающие прогоны, включая пропущенные и исключённые. Колонки source_file и source_row задают исходный файл и номер записи в реестре этого источника. Аудит разметки первого почасового запуска сгруппирован по статусу, периоду, налогам и форме суммы. Индивидуальные прогнозы и состав выборок доступны в паспортах.

| Серия и паспорт | Записи | Тестовые метрики |
| --- | ---: | --- |
| [Стартовая регрессия и классификация](salary_start_v1/metrics.json) | 38 | [Таблица](#results-salary_start_v1) |
| [Расширенная выборка v2](salary_expanded_v2/summary.json) | 311 | [Таблица](#results-salary_expanded_v2) |
| [CatBoost с TF-IDF, RuBERT и E5](2026-12-02_salary_catboost_text/experiment.json) | 951 | [Таблица](#results-2026-12-02_salary_catboost_text) |
| [Сегментные модели и AutoML](2026-12-02_salary_specialists_automl/experiment.json) | 2372 | [Таблица](#results-2026-12-02_salary_specialists_automl) |
| [Аудит утечки и AutoGluon](2026-12-02_salary_leakage_automl/experiment.json) | 583 | [Таблица](#results-2026-12-02_salary_leakage_automl) |
| [Почасовые сценарии](2026-12-02_salary_hourly_benchmark/experiment.json) | 2615 | [Таблица](#results-2026-12-02_salary_hourly_benchmark) |
| [Почасовые ставки на удержанных работодателях](2026-12-02_salary_hourly_reliability/experiment.json) | 7513 | [Таблица](#results-2026-12-02_salary_hourly_reliability) |
| [Воспроизведение нового почасового бейзлайна](../models/2026-12-02_salary_hourly_baseline/manifest.json) | 1 | [Таблица](#results-2026-12-02_salary_hourly_baseline) |
| Сопоставимые запуски и архивные исследования | 4480 | [Реестр](results.csv) |

## Метрики по экспериментам

Раскройте серию, чтобы посмотреть все варианты на её основных тестовых срезах. Pinball усреднён по P25/P50/P75. Единица рядом с метрикой соответствует целевой сумме. Дополнительные срезы, интервалы и метрики настройки доступны в полном реестре.

<a name="results-salary_start_v1"></a>
<details>
<summary>Стартовая регрессия и классификация</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| point\_\_shift | all | quantile\_model | ₽/смену | 106 | — | 688,43 | — | 1 494,03 | 41,5% | оценён |
| point\_\_shift | all | train\_segment\_quantiles | ₽/смену | 106 | — | 750,21 | — | 1 599,08 | 39,6% | оценён |

| Задача | Вариант | Вакансии | Macro-F1 ↑ | Accuracy ↑ |
| --- | --- | --- | --- | --- |
| three\_class | learned\_model | 106 | 0,629 | 64,2% |
| three\_class | train\_majority | 106 | 0,189 | 39,6% |
| three\_class | reference\_rule\_sanity\_only | 106 | 1,000 | 100,0% |
| three\_class | predicted\_quantile\_rule | 106 | 0,788 | 79,2% |
| below\_p25\_binary | binary\_classifier | 106 | 0,745 | 74,5% |

P10–P90 покрывает 78,3%. Pinball P10 — 218,24, P90 — 765,01 ₽/смену. reference_rule_sanity_only проверяет согласованность правил разметки.

[metrics.json](salary_start_v1/metrics.json)

</details>

<a name="results-salary_expanded_v2"></a>
<details>
<summary>Расширенная выборка v2</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lower\_endpoint\_\_hour | all | all\_raw · model | ₽/ч | 5 | — | 114,33 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | all | all\_raw · baseline | ₽/ч | 5 | — | 121,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | all | all\_log · model | ₽/ч | 5 | — | 114,33 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | all | all\_log · baseline | ₽/ч | 5 | — | 121,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_piece | all | all\_raw · model | ₽/ед. | 6 | — | 43 624,91 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | all | all\_raw · baseline | ₽/ед. | 6 | — | 43 196,18 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | all | all\_log · model | ₽/ед. | 6 | — | 43 624,92 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | all | all\_log · baseline | ₽/ед. | 6 | — | 43 196,18 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_shift | all | all\_raw · model | ₽/смену | 310 | — | 2 099,19 | — | 4 280,32 | 52,6% | оценён |
| lower\_endpoint\_\_shift | all | all\_raw · baseline | ₽/смену | 310 | — | 2 121,27 | — | 4 383,16 | 47,1% | оценён |
| lower\_endpoint\_\_shift | all | all\_log · model | ₽/смену | 310 | — | 2 060,29 | — | 4 260,57 | 51,0% | оценён |
| lower\_endpoint\_\_shift | all | all\_log · baseline | ₽/смену | 310 | — | 2 121,27 | — | 4 383,16 | 47,1% | оценён |
| lower\_endpoint\_\_unknown | all | all\_raw · model | ₽, период неизвестен | 479 | — | 26 869,04 | — | 58 896,34 | 41,3% | оценён |
| lower\_endpoint\_\_unknown | all | all\_raw · baseline | ₽, период неизвестен | 479 | — | 28 788,57 | — | 60 990,51 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | all | all\_log · model | ₽, период неизвестен | 479 | — | 26 875,93 | — | 59 279,04 | 40,3% | оценён |
| lower\_endpoint\_\_unknown | all | all\_log · baseline | ₽, период неизвестен | 479 | — | 28 788,57 | — | 60 990,51 | 48,4% | оценён |
| point\_\_hour | all | bounded\_raw · model | ₽/ч | 8 | — | 106,25 | — | 252,50 | 37,5% | оценён |
| point\_\_hour | all | bounded\_raw · baseline | ₽/ч | 8 | — | 107,08 | — | 252,50 | 37,5% | оценён |
| point\_\_hour | all | all\_raw · model | ₽/ч | 8 | — | 114,17 | — | 252,50 | 62,5% | оценён |
| point\_\_hour | all | all\_raw · baseline | ₽/ч | 8 | — | 123,52 | — | 249,38 | 62,5% | оценён |
| point\_\_hour | all | all\_log · model | ₽/ч | 8 | — | 114,17 | — | 252,50 | 62,5% | оценён |
| point\_\_hour | all | all\_log · baseline | ₽/ч | 8 | — | 123,52 | — | 249,38 | 62,5% | оценён |
| point\_\_piece | all | bounded\_raw · model | ₽/ед. | 20 | — | 29 464,41 | — | 71 022,01 | 45,0% | оценён |
| point\_\_piece | all | bounded\_raw · baseline | ₽/ед. | 20 | — | 28 605,05 | — | 69 872,50 | 65,0% | оценён |
| point\_\_piece | all | all\_raw · model | ₽/ед. | 20 | — | 26 502,64 | — | 61 791,07 | 55,0% | оценён |
| point\_\_piece | all | all\_raw · baseline | ₽/ед. | 20 | — | 25 479,17 | — | 67 070,00 | 55,0% | оценён |
| point\_\_piece | all | all\_log · model | ₽/ед. | 20 | — | 26 171,08 | — | 57 793,37 | 55,0% | оценён |
| point\_\_piece | all | all\_log · baseline | ₽/ед. | 20 | — | 25 479,17 | — | 67 070,00 | 55,0% | оценён |
| point\_\_shift | all | narrow\_raw · model | ₽/смену | 340 | — | 11 480,62 | — | 23 138,36 | 33,2% | оценён |
| point\_\_shift | all | narrow\_raw · baseline | ₽/смену | 340 | — | 11 369,23 | — | 23 052,85 | 47,1% | оценён |
| point\_\_shift | all | bounded\_raw · model | ₽/смену | 340 | — | 11 262,48 | — | 22 852,67 | 40,6% | оценён |
| point\_\_shift | all | bounded\_raw · baseline | ₽/смену | 340 | — | 11 601,72 | — | 23 299,38 | 41,2% | оценён |
| point\_\_shift | all | all\_raw · model | ₽/смену | 340 | — | 11 069,34 | — | 22 856,27 | 45,0% | оценён |
| point\_\_shift | all | all\_raw · baseline | ₽/смену | 340 | — | 11 458,58 | — | 23 153,46 | 40,0% | оценён |
| point\_\_shift | all | all\_log · model | ₽/смену | 340 | — | 11 080,22 | — | 23 048,41 | 43,8% | оценён |
| point\_\_shift | all | all\_log · baseline | ₽/смену | 340 | — | 11 458,58 | — | 23 153,46 | 40,0% | оценён |
| point\_\_unknown | all | narrow\_raw · model | ₽, период неизвестен | 962 | — | 24 079,17 | — | 52 894,04 | 39,9% | оценён |
| point\_\_unknown | all | narrow\_raw · baseline | ₽, период неизвестен | 962 | — | 28 493,61 | — | 63 575,21 | 46,5% | оценён |
| point\_\_unknown | all | bounded\_raw · model | ₽, период неизвестен | 962 | — | 21 927,91 | — | 48 366,38 | 48,4% | оценён |
| point\_\_unknown | all | bounded\_raw · baseline | ₽, период неизвестен | 962 | — | 26 635,26 | — | 58 576,02 | 48,8% | оценён |
| point\_\_unknown | all | all\_raw · model | ₽, период неизвестен | 962 | — | 21 382,37 | — | 46 715,70 | 53,0% | оценён |
| point\_\_unknown | all | all\_raw · baseline | ₽, период неизвестен | 962 | — | 26 689,64 | — | 58 582,21 | 49,3% | оценён |
| point\_\_unknown | all | all\_log · model | ₽, период неизвестен | 962 | — | 21 435,24 | — | 46 610,28 | 52,5% | оценён |
| point\_\_unknown | all | all\_log · baseline | ₽, период неизвестен | 962 | — | 26 689,64 | — | 58 582,21 | 49,3% | оценён |
| upper\_endpoint\_\_shift | all | all\_raw · model | ₽/смену | 219 | — | 4 432,10 | — | 9 030,28 | 37,4% | оценён |
| upper\_endpoint\_\_shift | all | all\_raw · baseline | ₽/смену | 219 | — | 4 810,70 | — | 10 346,32 | 43,4% | оценён |
| upper\_endpoint\_\_shift | all | all\_log · model | ₽/смену | 219 | — | 4 417,40 | — | 8 865,31 | 36,1% | оценён |
| upper\_endpoint\_\_shift | all | all\_log · baseline | ₽/смену | 219 | — | 4 810,70 | — | 10 346,32 | 43,4% | оценён |
| upper\_endpoint\_\_unknown | all | all\_raw · model | ₽, период неизвестен | 230 | — | 19 069,86 | — | 44 163,62 | 47,8% | оценён |
| upper\_endpoint\_\_unknown | all | all\_raw · baseline | ₽, период неизвестен | 230 | — | 22 553,80 | — | 54 185,06 | 39,1% | оценён |
| upper\_endpoint\_\_unknown | all | all\_log · model | ₽, период неизвестен | 230 | — | 19 666,08 | — | 47 236,04 | 69,1% | оценён |
| upper\_endpoint\_\_unknown | all | all\_log · baseline | ₽, период неизвестен | 230 | — | 22 553,80 | — | 54 185,06 | 39,1% | оценён |

| Задача | Вариант | Вакансии | Macro-F1 ↑ | Accuracy ↑ |
| --- | --- | --- | --- | --- |
| point\_\_piece | random\_forest | 17 | 0,690 | 70,6% |
| point\_\_piece | majority | 17 | 0,262 | 64,7% |
| point\_\_piece | predicted\_quantile\_rule | 17 | 0,917 | 94,1% |
| point\_\_shift | random\_forest | 340 | 0,604 | 60,0% |
| point\_\_shift | majority | 340 | 0,189 | 39,7% |
| point\_\_shift | predicted\_quantile\_rule | 340 | 0,771 | 76,2% |
| point\_\_unknown | random\_forest | 962 | 0,591 | 59,6% |
| point\_\_unknown | majority | 962 | 0,223 | 50,1% |
| point\_\_unknown | predicted\_quantile\_rule | 962 | 0,699 | 70,8% |

[summary.json](salary_expanded_v2/summary.json) · [metrics.csv](salary_expanded_v2/metrics.csv) · [robustness.csv](salary_expanded_v2/robustness.csv) · [task_status.csv](salary_expanded_v2/task_status.csv)

</details>

<a name="results-2026-12-02_salary_catboost_text"></a>
<details>
<summary>CatBoost с TF-IDF, RuBERT и E5</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| point\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_hour | общий | — | ₽/ч | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_piece | общий | — | ₽/ед. | — | — | — | — | — | — | skipped |
| lower\_endpoint\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| point\_\_unknown | all | selected | ₽, период неизвестен | 962 | — | 20 179,94 | — | 44 608,33 | 41,6% | оценён |
| point\_\_unknown | all | v2\_pred | ₽, период неизвестен | 962 | — | 21 382,37 | — | 46 715,70 | 53,0% | оценён |
| point\_\_unknown | all | v2\_baseline | ₽, период неизвестен | 962 | — | 26 689,64 | — | 58 582,21 | 49,3% | оценён |
| point\_\_unknown | all | v2\_recommended | ₽, период неизвестен | 962 | — | 21 382,37 | — | 46 715,70 | 53,0% | оценён |
| lower\_endpoint\_\_unknown | all | selected | ₽, период неизвестен | 479 | — | 24 463,41 | — | 52 315,68 | 44,7% | оценён |
| lower\_endpoint\_\_unknown | all | v2\_pred | ₽, период неизвестен | 479 | — | 26 869,04 | — | 58 896,34 | 41,3% | оценён |
| lower\_endpoint\_\_unknown | all | v2\_baseline | ₽, период неизвестен | 479 | — | 28 788,57 | — | 60 990,51 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | all | v2\_recommended | ₽, период неизвестен | 479 | — | 26 869,04 | — | 58 896,34 | 41,3% | оценён |
| point\_\_shift | all | selected | ₽/смену | 340 | — | 10 880,67 | — | 22 564,59 | 35,6% | оценён |
| point\_\_shift | all | v2\_pred | ₽/смену | 340 | — | 11 080,22 | — | 23 048,41 | 43,8% | оценён |
| point\_\_shift | all | v2\_baseline | ₽/смену | 340 | — | 11 458,58 | — | 23 153,46 | 40,0% | оценён |
| point\_\_shift | all | v2\_recommended | ₽/смену | 340 | — | 11 080,22 | — | 23 048,41 | 43,8% | оценён |
| lower\_endpoint\_\_shift | all | selected | ₽/смену | 310 | — | 2 255,23 | — | 4 606,32 | 48,7% | оценён |
| lower\_endpoint\_\_shift | all | v2\_pred | ₽/смену | 310 | — | 2 060,29 | — | 4 260,57 | 51,0% | оценён |
| lower\_endpoint\_\_shift | all | v2\_baseline | ₽/смену | 310 | — | 2 121,27 | — | 4 383,16 | 47,1% | оценён |
| lower\_endpoint\_\_shift | all | v2\_recommended | ₽/смену | 310 | — | 2 121,27 | — | 4 383,16 | 47,1% | оценён |
| upper\_endpoint\_\_unknown | all | selected | ₽, период неизвестен | 230 | — | 14 563,29 | — | 33 752,63 | 38,3% | оценён |
| upper\_endpoint\_\_unknown | all | v2\_pred | ₽, период неизвестен | 230 | — | 19 666,08 | — | 47 236,04 | 69,1% | оценён |
| upper\_endpoint\_\_unknown | all | v2\_baseline | ₽, период неизвестен | 230 | — | 22 553,80 | — | 54 185,06 | 39,1% | оценён |
| upper\_endpoint\_\_unknown | all | v2\_recommended | ₽, период неизвестен | 230 | — | 19 666,08 | — | 47 236,04 | 69,1% | оценён |
| upper\_endpoint\_\_shift | all | selected | ₽/смену | 219 | — | 4 274,12 | — | 8 624,13 | 32,4% | оценён |
| upper\_endpoint\_\_shift | all | v2\_pred | ₽/смену | 219 | — | 4 417,40 | — | 8 865,31 | 36,1% | оценён |
| upper\_endpoint\_\_shift | all | v2\_baseline | ₽/смену | 219 | — | 4 810,70 | — | 10 346,32 | 43,4% | оценён |
| upper\_endpoint\_\_shift | all | v2\_recommended | ₽/смену | 219 | — | 4 417,40 | — | 8 865,31 | 36,1% | оценён |
| point\_\_piece | all | selected | ₽/ед. | 20 | — | 24 628,04 | — | 53 677,56 | 20,0% | оценён |
| point\_\_piece | all | v2\_pred | ₽/ед. | 20 | — | 26 502,64 | — | 61 791,07 | 55,0% | оценён |
| point\_\_piece | all | v2\_baseline | ₽/ед. | 20 | — | 25 479,17 | — | 67 070,00 | 55,0% | оценён |
| point\_\_piece | all | v2\_recommended | ₽/ед. | 20 | — | 25 479,17 | — | 67 070,00 | 55,0% | оценён |
| point\_\_hour | all | selected | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | all | v2\_pred | ₽/ч | 8 | — | 106,25 | — | 252,50 | 37,5% | оценён |
| point\_\_hour | all | v2\_baseline | ₽/ч | 8 | — | 107,08 | — | 252,50 | 37,5% | оценён |
| point\_\_hour | all | v2\_recommended | ₽/ч | 8 | — | 106,25 | — | 252,50 | 37,5% | оценён |
| lower\_endpoint\_\_piece | all | selected | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | all | v2\_pred | ₽/ед. | 6 | — | 43 624,92 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | all | v2\_baseline | ₽/ед. | 6 | — | 43 196,18 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | all | v2\_recommended | ₽/ед. | 6 | — | 43 624,92 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_hour | all | selected | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | all | v2\_pred | ₽/ч | 5 | — | 114,33 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | all | v2\_baseline | ₽/ч | 5 | — | 121,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | all | v2\_recommended | ₽/ч | 5 | — | 114,33 | — | 290,00 | 20,0% | оценён |

[experiment.json](2026-12-02_salary_catboost_text/experiment.json) · [metrics.csv](2026-12-02_salary_catboost_text/metrics.csv) · [trials.jsonl](2026-12-02_salary_catboost_text/trials.jsonl) · [validation_ablation.csv](2026-12-02_salary_catboost_text/validation_ablation.csv)

</details>

<a name="results-2026-12-02_salary_specialists_automl"></a>
<details>
<summary>Сегментные модели и AutoML</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| point\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_hour | общий | — | ₽/ч | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_piece | общий | — | ₽/ед. | — | — | — | — | — | — | skipped |
| lower\_endpoint\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| upper\_endpoint\_\_week | общий | — | ₽/неделю | — | — | — | — | — | — | skipped |
| point\_\_unknown | общий | previous\_tuned\_catboost | ₽, период неизвестен | 962 | — | 20 179,94 | — | 44 608,33 | 41,6% | оценён |
| point\_\_unknown | общий | train\_quantiles | ₽, период неизвестен | 962 | — | 26 689,64 | — | 58 582,21 | 49,3% | оценён |
| point\_\_unknown | общий | lightgbm\_shallow | ₽, период неизвестен | 962 | — | 20 532,17 | — | 45 427,65 | 42,4% | оценён |
| point\_\_unknown | общий | lightgbm\_deep | ₽, период неизвестен | 962 | — | 20 122,89 | — | 44 119,78 | 37,9% | оценён |
| point\_\_unknown | общий | lightgbm\_log | ₽, период неизвестен | 962 | — | 20 380,99 | — | 45 057,46 | 39,4% | оценён |
| point\_\_unknown | общий | xgboost\_quantile | ₽, период неизвестен | 962 | — | 20 081,42 | — | 44 345,13 | 40,6% | оценён |
| point\_\_unknown | общий | autogluon\_LightGBM | ₽, период неизвестен | 962 | — | 20 511,17 | — | 45 624,19 | 42,6% | оценён |
| point\_\_unknown | общий | autogluon\_LightGBM\_2 | ₽, период неизвестен | 962 | — | 20 167,54 | — | 44 634,62 | 47,9% | оценён |
| point\_\_unknown | общий | autogluon\_RandomForest | ₽, период неизвестен | 962 | — | 19 620,05 | — | 43 347,11 | 54,5% | оценён |
| point\_\_unknown | общий | autogluon\_CatBoost | ₽, период неизвестен | 962 | — | 20 115,23 | — | 44 459,56 | 43,2% | оценён |
| point\_\_unknown | общий | autogluon\_ExtraTrees | ₽, период неизвестен | 962 | — | 19 798,30 | — | 43 778,95 | 56,4% | оценён |
| point\_\_unknown | общий | autogluon\_WeightedEnsemble\_L2 | ₽, период неизвестен | 962 | — | 19 589,69 | — | 43 493,87 | 54,4% | оценён |
| point\_\_unknown | общий | autogluon\_selected | ₽, период неизвестен | 962 | — | 19 589,69 | — | 43 493,87 | 54,4% | оценён |
| point\_\_unknown | общий | blend\_previous\_and\_new | ₽, период неизвестен | 962 | — | 19 588,40 | — | 43 495,92 | 50,7% | оценён |
| point\_\_unknown | общий | global\_selected | ₽, период неизвестен | 962 | — | 20 179,94 | — | 44 608,33 | 41,6% | оценён |
| point\_\_unknown | общий | mode\_hard | ₽, период неизвестен | 962 | — | 20 439,66 | — | 44 854,50 | 42,3% | оценён |
| point\_\_unknown | общий | mode\_blend | ₽, период неизвестен | 962 | — | 20 377,32 | — | 45 164,00 | 40,4% | оценён |
| point\_\_unknown | общий | mode\_empirical | ₽, период неизвестен | 962 | — | 24 960,32 | — | 54 883,57 | 49,9% | оценён |
| point\_\_unknown | общий | profession\_hard | ₽, период неизвестен | 962 | — | 20 096,21 | — | 44 293,65 | 42,3% | оценён |
| point\_\_unknown | общий | profession\_blend | ₽, период неизвестен | 962 | — | 19 965,82 | — | 44 290,22 | 41,3% | оценён |
| point\_\_unknown | общий | profession\_empirical | ₽, период неизвестен | 962 | — | 26 447,39 | — | 58 154,66 | 52,2% | оценён |
| point\_\_unknown | общий | combined\_routes | ₽, период неизвестен | 962 | — | 20 041,49 | — | 44 539,72 | 40,4% | оценён |
| lower\_endpoint\_\_unknown | общий | previous\_tuned\_catboost | ₽, период неизвестен | 479 | — | 24 463,41 | — | 52 315,68 | 44,7% | оценён |
| lower\_endpoint\_\_unknown | общий | train\_quantiles | ₽, период неизвестен | 479 | — | 28 788,57 | — | 60 990,51 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | lightgbm\_shallow | ₽, период неизвестен | 479 | — | 24 658,84 | — | 52 716,21 | 47,8% | оценён |
| lower\_endpoint\_\_unknown | общий | lightgbm\_deep | ₽, период неизвестен | 479 | — | 24 290,44 | — | 51 451,55 | 44,7% | оценён |
| lower\_endpoint\_\_unknown | общий | lightgbm\_log | ₽, период неизвестен | 479 | — | 24 688,78 | — | 53 404,17 | 41,8% | оценён |
| lower\_endpoint\_\_unknown | общий | xgboost\_quantile | ₽, период неизвестен | 479 | — | 24 542,60 | — | 53 718,18 | 45,9% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_LightGBM | ₽, период неизвестен | 479 | — | 24 489,44 | — | 52 373,90 | 45,1% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_LightGBM\_2 | ₽, период неизвестен | 479 | — | 24 340,49 | — | 51 737,64 | 45,5% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_RandomForest | ₽, период неизвестен | 479 | — | 23 922,90 | — | 53 423,99 | 50,5% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_CatBoost | ₽, период неизвестен | 479 | — | 25 747,30 | — | 55 703,02 | 46,1% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_ExtraTrees | ₽, период неизвестен | 479 | — | 24 379,63 | — | 52 465,55 | 56,2% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_WeightedEnsemble\_L2 | ₽, период неизвестен | 479 | — | 23 950,03 | — | 51 236,36 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | autogluon\_selected | ₽, период неизвестен | 479 | — | 23 950,03 | — | 51 236,36 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | blend\_previous\_and\_new | ₽, период неизвестен | 479 | — | 24 001,57 | — | 51 393,18 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | global\_selected | ₽, период неизвестен | 479 | — | 23 950,03 | — | 51 236,36 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | mode\_hard | ₽, период неизвестен | 479 | — | 24 610,13 | — | 53 017,87 | 45,5% | оценён |
| lower\_endpoint\_\_unknown | общий | mode\_blend | ₽, период неизвестен | 479 | — | 23 950,03 | — | 51 236,36 | 48,4% | оценён |
| lower\_endpoint\_\_unknown | общий | mode\_empirical | ₽, период неизвестен | 479 | — | 26 706,10 | — | 57 410,19 | 50,9% | оценён |
| lower\_endpoint\_\_unknown | общий | profession\_hard | ₽, период неизвестен | 479 | — | 24 735,17 | — | 52 852,61 | 45,5% | оценён |
| lower\_endpoint\_\_unknown | общий | profession\_blend | ₽, период неизвестен | 479 | — | 24 002,35 | — | 51 201,29 | 49,3% | оценён |
| lower\_endpoint\_\_unknown | общий | profession\_empirical | ₽, период неизвестен | 479 | — | 28 716,29 | — | 61 383,03 | 49,7% | оценён |
| lower\_endpoint\_\_unknown | общий | combined\_routes | ₽, период неизвестен | 479 | — | 24 002,35 | — | 51 201,29 | 49,3% | оценён |
| point\_\_shift | общий | previous\_tuned\_catboost | ₽/смену | 340 | — | 10 880,67 | — | 22 564,59 | 35,6% | оценён |
| point\_\_shift | общий | train\_quantiles | ₽/смену | 340 | — | 11 458,58 | — | 23 153,46 | 40,0% | оценён |
| point\_\_shift | общий | lightgbm\_shallow | ₽/смену | 340 | — | 10 884,70 | — | 22 598,45 | 36,5% | оценён |
| point\_\_shift | общий | lightgbm\_deep | ₽/смену | 340 | — | 10 631,16 | — | 22 463,35 | 37,4% | оценён |
| point\_\_shift | общий | lightgbm\_log | ₽/смену | 340 | — | 10 911,31 | — | 22 345,84 | 34,7% | оценён |
| point\_\_shift | общий | xgboost\_quantile | ₽/смену | 340 | — | 10 259,86 | — | 22 519,40 | 42,1% | оценён |
| point\_\_shift | общий | autogluon\_LightGBM | ₽/смену | 340 | — | 10 997,17 | — | 22 542,76 | 36,2% | оценён |
| point\_\_shift | общий | autogluon\_LightGBM\_2 | ₽/смену | 340 | — | 10 757,90 | — | 22 484,08 | 36,8% | оценён |
| point\_\_shift | общий | autogluon\_RandomForest | ₽/смену | 340 | — | 10 379,25 | — | 22 311,89 | 45,6% | оценён |
| point\_\_shift | общий | autogluon\_CatBoost | ₽/смену | 340 | — | 10 952,91 | — | 22 753,63 | 36,5% | оценён |
| point\_\_shift | общий | autogluon\_ExtraTrees | ₽/смену | 340 | — | 10 584,87 | — | 22 858,34 | 44,4% | оценён |
| point\_\_shift | общий | autogluon\_WeightedEnsemble\_L2 | ₽/смену | 340 | — | 10 379,25 | — | 22 311,89 | 45,6% | оценён |
| point\_\_shift | общий | autogluon\_selected | ₽/смену | 340 | — | 10 379,25 | — | 22 311,89 | 45,6% | оценён |
| point\_\_shift | общий | blend\_previous\_and\_new | ₽/смену | 340 | — | 10 561,92 | — | 22 335,19 | 40,9% | оценён |
| point\_\_shift | общий | global\_selected | ₽/смену | 340 | — | 10 379,25 | — | 22 311,89 | 45,6% | оценён |
| point\_\_shift | общий | mode\_hard | ₽/смену | 340 | — | 10 906,59 | — | 22 285,74 | 27,9% | оценён |
| point\_\_shift | общий | mode\_blend | ₽/смену | 340 | — | 10 485,56 | — | 22 216,15 | 40,9% | оценён |
| point\_\_shift | общий | mode\_empirical | ₽/смену | 340 | — | 10 751,35 | — | 21 642,57 | 39,7% | оценён |
| point\_\_shift | общий | profession\_hard | ₽/смену | 340 | — | 10 384,87 | — | 21 166,74 | 35,9% | оценён |
| point\_\_shift | общий | profession\_blend | ₽/смену | 340 | — | 10 439,10 | — | 22 332,18 | 47,4% | оценён |
| point\_\_shift | общий | profession\_empirical | ₽/смену | 340 | — | 11 456,06 | — | 23 135,02 | 40,9% | оценён |
| point\_\_shift | общий | combined\_routes | ₽/смену | 340 | — | 10 488,16 | — | 22 209,18 | 42,9% | оценён |
| lower\_endpoint\_\_shift | общий | previous\_tuned\_catboost | ₽/смену | 310 | — | 2 255,23 | — | 4 606,32 | 48,7% | оценён |
| lower\_endpoint\_\_shift | общий | train\_quantiles | ₽/смену | 310 | — | 2 121,27 | — | 4 383,16 | 47,1% | оценён |
| lower\_endpoint\_\_shift | общий | lightgbm\_shallow | ₽/смену | 310 | — | 2 003,29 | — | 4 157,55 | 46,1% | оценён |
| lower\_endpoint\_\_shift | общий | lightgbm\_deep | ₽/смену | 310 | — | 1 966,75 | — | 4 136,82 | 44,5% | оценён |
| lower\_endpoint\_\_shift | общий | lightgbm\_log | ₽/смену | 310 | — | 1 983,92 | — | 4 108,85 | 45,2% | оценён |
| lower\_endpoint\_\_shift | общий | xgboost\_quantile | ₽/смену | 310 | — | 1 724,68 | — | 4 050,57 | 42,6% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_LightGBM | ₽/смену | 310 | — | 2 004,43 | — | 4 101,36 | 44,5% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_LightGBM\_2 | ₽/смену | 310 | — | 2 021,91 | — | 4 091,35 | 43,2% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_RandomForest | ₽/смену | 310 | — | 1 667,60 | — | 4 061,93 | 58,1% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_CatBoost | ₽/смену | 310 | — | 1 984,90 | — | 4 030,66 | 32,3% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_ExtraTrees | ₽/смену | 310 | — | 1 661,23 | — | 4 067,14 | 62,3% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_WeightedEnsemble\_L2 | ₽/смену | 310 | — | 1 673,65 | — | 4 049,34 | 57,4% | оценён |
| lower\_endpoint\_\_shift | общий | autogluon\_selected | ₽/смену | 310 | — | 1 673,65 | — | 4 049,34 | 57,4% | оценён |
| lower\_endpoint\_\_shift | общий | blend\_previous\_and\_new | ₽/смену | 310 | — | 1 898,91 | — | 4 304,64 | 51,3% | оценён |
| lower\_endpoint\_\_shift | общий | global\_selected | ₽/смену | 310 | — | 2 255,23 | — | 4 606,32 | 48,7% | оценён |
| lower\_endpoint\_\_shift | общий | mode\_hard | ₽/смену | 310 | — | 2 097,58 | — | 4 356,91 | 45,5% | оценён |
| lower\_endpoint\_\_shift | общий | mode\_blend | ₽/смену | 310 | — | 2 091,26 | — | 4 284,13 | 48,7% | оценён |
| lower\_endpoint\_\_shift | общий | mode\_empirical | ₽/смену | 310 | — | 1 937,75 | — | 4 441,06 | 49,0% | оценён |
| lower\_endpoint\_\_shift | общий | profession\_hard | ₽/смену | 310 | — | 2 272,69 | — | 4 617,53 | 43,5% | оценён |
| lower\_endpoint\_\_shift | общий | profession\_blend | ₽/смену | 310 | — | 2 252,63 | — | 4 594,01 | 47,7% | оценён |
| lower\_endpoint\_\_shift | общий | profession\_empirical | ₽/смену | 310 | — | 2 313,23 | — | 4 740,97 | 46,8% | оценён |
| lower\_endpoint\_\_shift | общий | combined\_routes | ₽/смену | 310 | — | 2 085,20 | — | 4 264,64 | 48,7% | оценён |
| upper\_endpoint\_\_unknown | общий | previous\_tuned\_catboost | ₽, период неизвестен | 230 | — | 14 563,29 | — | 33 752,63 | 38,3% | оценён |
| upper\_endpoint\_\_unknown | общий | train\_quantiles | ₽, период неизвестен | 230 | — | 22 553,80 | — | 54 185,06 | 39,1% | оценён |
| upper\_endpoint\_\_unknown | общий | lightgbm\_shallow | ₽, период неизвестен | 230 | — | 15 059,38 | — | 36 495,63 | 43,5% | оценён |
| upper\_endpoint\_\_unknown | общий | lightgbm\_deep | ₽, период неизвестен | 230 | — | 12 922,30 | — | 29 044,90 | 57,0% | оценён |
| upper\_endpoint\_\_unknown | общий | lightgbm\_log | ₽, период неизвестен | 230 | — | 14 089,26 | — | 35 307,42 | 43,0% | оценён |
| upper\_endpoint\_\_unknown | общий | xgboost\_quantile | ₽, период неизвестен | 230 | — | 14 919,79 | — | 34 337,57 | 43,9% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_LightGBM | ₽, период неизвестен | 230 | — | 14 002,43 | — | 33 946,39 | 47,8% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_LightGBM\_2 | ₽, период неизвестен | 230 | — | 13 334,28 | — | 29 431,63 | 38,3% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_RandomForest | ₽, период неизвестен | 230 | — | 13 367,19 | — | 27 760,29 | 73,9% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_CatBoost | ₽, период неизвестен | 230 | — | 15 068,10 | — | 35 622,05 | 30,9% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_ExtraTrees | ₽, период неизвестен | 230 | — | 13 125,82 | — | 28 935,37 | 74,3% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_WeightedEnsemble\_L2 | ₽, период неизвестен | 230 | — | 13 461,24 | — | 31 892,82 | 41,7% | оценён |
| upper\_endpoint\_\_unknown | общий | autogluon\_selected | ₽, период неизвестен | 230 | — | 13 461,24 | — | 31 892,82 | 41,7% | оценён |
| upper\_endpoint\_\_unknown | общий | blend\_previous\_and\_new | ₽, период неизвестен | 230 | — | 13 821,23 | — | 32 610,26 | 41,7% | оценён |
| upper\_endpoint\_\_unknown | общий | global\_selected | ₽, период неизвестен | 230 | — | 14 563,29 | — | 33 752,63 | 38,3% | оценён |
| upper\_endpoint\_\_unknown | общий | mode\_hard | ₽, период неизвестен | 230 | — | 16 472,36 | — | 34 530,39 | 70,9% | оценён |
| upper\_endpoint\_\_unknown | общий | mode\_blend | ₽, период неизвестен | 230 | — | 14 563,29 | — | 33 752,63 | 38,3% | оценён |
| upper\_endpoint\_\_unknown | общий | mode\_empirical | ₽, период неизвестен | 230 | — | 23 559,06 | — | 59 320,57 | 35,7% | оценён |
| upper\_endpoint\_\_unknown | общий | profession\_hard | ₽, период неизвестен | 230 | — | 16 870,37 | — | 39 888,83 | 45,2% | оценён |
| upper\_endpoint\_\_unknown | общий | profession\_blend | ₽, период неизвестен | 230 | — | 14 734,70 | — | 34 545,75 | 40,0% | оценён |
| upper\_endpoint\_\_unknown | общий | profession\_empirical | ₽, период неизвестен | 230 | — | 19 502,95 | — | 45 552,05 | 42,6% | оценён |
| upper\_endpoint\_\_unknown | общий | combined\_routes | ₽, период неизвестен | 230 | — | 14 734,70 | — | 34 545,75 | 40,0% | оценён |
| upper\_endpoint\_\_shift | общий | previous\_tuned\_catboost | ₽/смену | 219 | — | 4 274,12 | — | 8 624,13 | 32,4% | оценён |
| upper\_endpoint\_\_shift | общий | train\_quantiles | ₽/смену | 219 | — | 4 810,70 | — | 10 346,32 | 43,4% | оценён |
| upper\_endpoint\_\_shift | общий | lightgbm\_shallow | ₽/смену | 219 | — | 4 369,59 | — | 8 992,05 | 40,2% | оценён |
| upper\_endpoint\_\_shift | общий | lightgbm\_deep | ₽/смену | 219 | — | 4 319,15 | — | 9 149,73 | 34,2% | оценён |
| upper\_endpoint\_\_shift | общий | lightgbm\_log | ₽/смену | 219 | — | 4 216,76 | — | 8 734,01 | 33,3% | оценён |
| upper\_endpoint\_\_shift | общий | xgboost\_quantile | ₽/смену | 219 | — | 4 232,38 | — | 8 192,71 | 47,0% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_LightGBM | ₽/смену | 219 | — | 4 355,78 | — | 9 105,88 | 35,6% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_LightGBM\_2 | ₽/смену | 219 | — | 4 410,96 | — | 9 149,94 | 42,0% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_RandomForest | ₽/смену | 219 | — | 4 050,11 | — | 8 134,96 | 59,4% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_CatBoost | ₽/смену | 219 | — | 4 279,77 | — | 8 796,84 | 42,0% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_ExtraTrees | ₽/смену | 219 | — | 4 207,50 | — | 8 555,06 | 58,0% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_WeightedEnsemble\_L2 | ₽/смену | 219 | — | 4 256,39 | — | 8 810,09 | 47,9% | оценён |
| upper\_endpoint\_\_shift | общий | autogluon\_selected | ₽/смену | 219 | — | 4 256,39 | — | 8 810,09 | 47,9% | оценён |
| upper\_endpoint\_\_shift | общий | blend\_previous\_and\_new | ₽/смену | 219 | — | 4 254,07 | — | 8 698,19 | 41,1% | оценён |
| upper\_endpoint\_\_shift | общий | global\_selected | ₽/смену | 219 | — | 4 274,12 | — | 8 624,13 | 32,4% | оценён |
| upper\_endpoint\_\_shift | общий | mode\_hard | ₽/смену | 219 | — | 4 450,76 | — | 9 011,14 | 39,3% | оценён |
| upper\_endpoint\_\_shift | общий | mode\_blend | ₽/смену | 219 | — | 4 308,08 | — | 8 703,79 | 33,8% | оценён |
| upper\_endpoint\_\_shift | общий | mode\_empirical | ₽/смену | 219 | — | 4 796,04 | — | 10 286,90 | 42,9% | оценён |
| upper\_endpoint\_\_shift | общий | profession\_hard | ₽/смену | 219 | — | 4 262,86 | — | 8 601,26 | 30,6% | оценён |
| upper\_endpoint\_\_shift | общий | profession\_blend | ₽/смену | 219 | — | 4 264,64 | — | 8 603,11 | 33,3% | оценён |
| upper\_endpoint\_\_shift | общий | profession\_empirical | ₽/смену | 219 | — | 4 423,88 | — | 8 981,39 | 34,7% | оценён |
| upper\_endpoint\_\_shift | общий | combined\_routes | ₽/смену | 219 | — | 4 306,70 | — | 8 700,13 | 33,8% | оценён |
| point\_\_piece | общий | previous\_tuned\_catboost | ₽/ед. | 20 | — | 24 628,04 | — | 53 677,56 | 20,0% | оценён |
| point\_\_piece | общий | train\_quantiles | ₽/ед. | 20 | — | 25 479,17 | — | 67 070,00 | 55,0% | оценён |
| point\_\_piece | общий | lightgbm\_shallow | ₽/ед. | 20 | — | 28 324,21 | — | 62 535,52 | 35,0% | оценён |
| point\_\_piece | общий | lightgbm\_deep | ₽/ед. | 20 | — | 25 493,80 | — | 50 711,40 | 40,0% | оценён |
| point\_\_piece | общий | lightgbm\_log | ₽/ед. | 20 | — | 23 610,48 | — | 50 694,44 | 40,0% | оценён |
| point\_\_piece | общий | xgboost\_quantile | ₽/ед. | 20 | — | 18 420,42 | — | 41 704,40 | 25,0% | оценён |
| point\_\_piece | общий | autogluon\_LightGBM | ₽/ед. | 20 | — | 25 595,07 | — | 53 910,31 | 55,0% | оценён |
| point\_\_piece | общий | autogluon\_LightGBM\_2 | ₽/ед. | 20 | — | 26 727,93 | — | 59 287,97 | 60,0% | оценён |
| point\_\_piece | общий | autogluon\_RandomForest | ₽/ед. | 20 | — | 22 740,32 | — | 48 585,06 | 60,0% | оценён |
| point\_\_piece | общий | autogluon\_CatBoost | ₽/ед. | 20 | — | 23 811,57 | — | 53 618,40 | 20,0% | оценён |
| point\_\_piece | общий | autogluon\_ExtraTrees | ₽/ед. | 20 | — | 22 451,98 | — | 46 492,59 | 55,0% | оценён |
| point\_\_piece | общий | autogluon\_WeightedEnsemble\_L2 | ₽/ед. | 20 | — | 25 595,07 | — | 53 910,31 | 55,0% | оценён |
| point\_\_piece | общий | autogluon\_selected | ₽/ед. | 20 | — | 25 595,07 | — | 53 910,31 | 55,0% | оценён |
| point\_\_piece | общий | blend\_previous\_and\_new | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | global\_selected | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | mode\_hard | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | mode\_blend | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | mode\_empirical | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | profession\_hard | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | profession\_blend | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | profession\_empirical | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_piece | общий | combined\_routes | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | оценён |
| point\_\_hour | общий | previous\_tuned\_catboost | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | train\_quantiles | ₽/ч | 8 | — | 123,52 | — | 249,38 | 62,5% | оценён |
| point\_\_hour | общий | lightgbm\_shallow | ₽/ч | 8 | — | 112,60 | — | 252,50 | 62,5% | оценён |
| point\_\_hour | общий | lightgbm\_deep | ₽/ч | 8 | — | 113,16 | — | 246,53 | 50,0% | оценён |
| point\_\_hour | общий | lightgbm\_log | ₽/ч | 8 | — | 123,13 | — | 303,68 | 37,5% | оценён |
| point\_\_hour | общий | xgboost\_quantile | ₽/ч | 8 | — | 307,49 | — | 401,10 | 50,0% | оценён |
| point\_\_hour | общий | autogluon\_LightGBM | ₽/ч | 8 | — | 107,82 | — | 252,66 | 62,5% | оценён |
| point\_\_hour | общий | autogluon\_LightGBM\_2 | ₽/ч | 8 | — | 112,60 | — | 252,50 | 62,5% | оценён |
| point\_\_hour | общий | autogluon\_RandomForest | ₽/ч | 8 | — | 128,42 | — | 245,97 | 50,0% | оценён |
| point\_\_hour | общий | autogluon\_CatBoost | ₽/ч | 8 | — | 114,30 | — | 261,26 | 37,5% | оценён |
| point\_\_hour | общий | autogluon\_ExtraTrees | ₽/ч | 8 | — | 125,73 | — | 253,10 | 50,0% | оценён |
| point\_\_hour | общий | autogluon\_WeightedEnsemble\_L2 | ₽/ч | 8 | — | 114,30 | — | 261,26 | 37,5% | оценён |
| point\_\_hour | общий | autogluon\_selected | ₽/ч | 8 | — | 114,30 | — | 261,26 | 37,5% | оценён |
| point\_\_hour | общий | blend\_previous\_and\_new | ₽/ч | 8 | — | 110,75 | — | 259,21 | 37,5% | оценён |
| point\_\_hour | общий | global\_selected | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | mode\_hard | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | mode\_blend | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | mode\_empirical | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | profession\_hard | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | profession\_blend | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | profession\_empirical | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| point\_\_hour | общий | combined\_routes | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | оценён |
| lower\_endpoint\_\_piece | общий | previous\_tuned\_catboost | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | train\_quantiles | ₽/ед. | 6 | — | 43 196,18 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | lightgbm\_shallow | ₽/ед. | 6 | — | 43 197,92 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | lightgbm\_deep | ₽/ед. | 6 | — | 48 683,70 | — | 106 754,24 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | lightgbm\_log | ₽/ед. | 6 | — | 50 274,01 | — | 110 671,99 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | xgboost\_quantile | ₽/ед. | 6 | — | 56 153,18 | — | 120 269,64 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_LightGBM | ₽/ед. | 6 | — | 44 904,59 | — | 99 908,33 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_LightGBM\_2 | ₽/ед. | 6 | — | 43 197,92 | — | 99 666,67 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_RandomForest | ₽/ед. | 6 | — | 47 875,42 | — | 108 777,83 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_CatBoost | ₽/ед. | 6 | — | 43 919,88 | — | 99 118,07 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_ExtraTrees | ₽/ед. | 6 | — | 46 451,87 | — | 108 153,59 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_WeightedEnsemble\_L2 | ₽/ед. | 6 | — | 46 493,60 | — | 103 212,47 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | autogluon\_selected | ₽/ед. | 6 | — | 46 493,60 | — | 103 212,47 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | blend\_previous\_and\_new | ₽/ед. | 6 | — | 47 972,18 | — | 99 880,13 | 33,3% | оценён |
| lower\_endpoint\_\_piece | общий | global\_selected | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | mode\_hard | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | mode\_blend | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | mode\_empirical | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | profession\_hard | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | profession\_blend | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | profession\_empirical | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_piece | общий | combined\_routes | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | оценён |
| lower\_endpoint\_\_hour | общий | previous\_tuned\_catboost | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | train\_quantiles | ₽/ч | 5 | — | 121,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | lightgbm\_shallow | ₽/ч | 5 | — | 116,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | lightgbm\_deep | ₽/ч | 5 | — | 116,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | lightgbm\_log | ₽/ч | 5 | — | 120,76 | — | 275,37 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | xgboost\_quantile | ₽/ч | 5 | — | 110,66 | — | 143,30 | 60,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_LightGBM | ₽/ч | 5 | — | 116,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_LightGBM\_2 | ₽/ч | 5 | — | 116,50 | — | 290,00 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_RandomForest | ₽/ч | 5 | — | 117,20 | — | 286,52 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_CatBoost | ₽/ч | 5 | — | 119,15 | — | 272,53 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_ExtraTrees | ₽/ч | 5 | — | 116,94 | — | 273,70 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_WeightedEnsemble\_L2 | ₽/ч | 5 | — | 118,68 | — | 275,89 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | autogluon\_selected | ₽/ч | 5 | — | 118,68 | — | 275,89 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | blend\_previous\_and\_new | ₽/ч | 5 | — | 95,08 | — | 205,52 | 20,0% | оценён |
| lower\_endpoint\_\_hour | общий | global\_selected | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | mode\_hard | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | mode\_blend | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | mode\_empirical | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | profession\_hard | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | profession\_blend | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | profession\_empirical | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |
| lower\_endpoint\_\_hour | общий | combined\_routes | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | оценён |

[experiment.json](2026-12-02_salary_specialists_automl/experiment.json) · [experiment_table.csv](2026-12-02_salary_specialists_automl/experiment_table.csv) · [metrics_by_segment.csv](2026-12-02_salary_specialists_automl/metrics_by_segment.csv) · [model_trials.csv](2026-12-02_salary_specialists_automl/model_trials.csv) · [lightgbm_pilot.csv](2026-12-02_salary_specialists_automl/lightgbm_pilot.csv) · [routing_decisions.csv](2026-12-02_salary_specialists_automl/routing_decisions.csv)

</details>

<a name="results-2026-12-02_salary_leakage_automl"></a>
<details>
<summary>Аудит утечки и AutoGluon</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| point\_\_unknown | общий | card\_only | ₽, период неизвестен | 962 | — | 20 581,94 | — | 45 830,22 | 48,8% | evaluated |
| point\_\_unknown | общий | strict\_conditions | ₽, период неизвестен | 962 | — | 19 701,96 | — | 43 764,99 | 53,0% | evaluated |
| point\_\_unknown | общий | exclude\_amounts | ₽, период неизвестен | 962 | — | 21 733,72 | — | 48 700,75 | 40,4% | evaluated |
| point\_\_unknown | общий | matched\_train\_size | ₽, период неизвестен | 962 | — | 20 697,84 | — | 46 061,42 | 53,2% | evaluated |
| point\_\_unknown | общий | weight\_no\_amounts | ₽, период неизвестен | 962 | — | 19 701,96 | — | 43 764,99 | 53,0% | evaluated |
| point\_\_unknown | общий | replicate\_no\_amounts | ₽, период неизвестен | 962 | — | 20 213,10 | — | 44 759,91 | 49,6% | evaluated |
| point\_\_unknown | общий | block\_templates | ₽, период неизвестен | 962 | — | 19 726,91 | — | 43 827,86 | 53,7% | evaluated |
| point\_\_unknown | общий | strict\_log\_target | ₽, период неизвестен | 962 | — | 19 469,71 | — | 43 878,73 | 54,8% | evaluated |
| point\_\_unknown | общий | employer\_group\_bagging | ₽, период неизвестен | 962 | — | 20 301,84 | — | 45 019,10 | 47,3% | evaluated |
| point\_\_unknown | общий | selected\_for\_no\_amounts | ₽, период неизвестен | 962 | — | 20 213,10 | — | 44 759,91 | 49,6% | evaluated |
| point\_\_unknown | общий | calibrated\_residual\_quantiles | ₽, период неизвестен | 962 | — | 19 618,50 | — | 44 031,41 | 55,5% | evaluated |
| point\_\_unknown | общий | calibrated\_symmetric\_interval | ₽, период неизвестен | 962 | — | 19 533,17 | — | 43 878,73 | 59,4% | evaluated |
| point\_\_unknown | общий | previous\_selected | ₽, период неизвестен | 962 | — | 20 041,49 | — | 44 539,72 | 40,4% | historical\_test |
| lower\_endpoint\_\_unknown | общий | card\_only | ₽, период неизвестен | 479 | — | 24 202,83 | — | 54 374,41 | 50,5% | evaluated |
| lower\_endpoint\_\_unknown | общий | strict\_conditions | ₽, период неизвестен | 479 | — | 24 017,90 | — | 52 784,96 | 50,7% | evaluated |
| lower\_endpoint\_\_unknown | общий | exclude\_amounts | ₽, период неизвестен | 479 | — | 26 924,82 | — | 57 568,16 | 46,1% | evaluated |
| lower\_endpoint\_\_unknown | общий | calibrated\_residual\_quantiles | ₽, период неизвестен | 479 | — | 24 028,02 | — | 52 835,47 | 45,3% | evaluated |
| lower\_endpoint\_\_unknown | общий | calibrated\_symmetric\_interval | ₽, период неизвестен | 479 | — | 24 017,90 | — | 52 784,96 | 50,7% | evaluated |
| lower\_endpoint\_\_unknown | общий | previous\_selected | ₽, период неизвестен | 479 | — | 24 002,35 | — | 51 201,29 | 49,3% | historical\_test |
| point\_\_shift | общий | card\_only | ₽/смену | 340 | — | 10 538,63 | — | 21 303,91 | 44,1% | evaluated |
| point\_\_shift | общий | strict\_conditions | ₽/смену | 340 | — | 10 390,89 | — | 21 801,56 | 45,3% | evaluated |
| point\_\_shift | общий | exclude\_amounts | ₽/смену | 340 | — | 11 037,71 | — | 22 777,37 | 49,4% | evaluated |
| point\_\_shift | общий | matched\_train\_size | ₽/смену | 340 | — | 10 754,42 | — | 22 682,34 | 42,4% | evaluated |
| point\_\_shift | общий | weight\_no\_amounts | ₽/смену | 340 | — | 10 390,89 | — | 21 801,56 | 45,3% | evaluated |
| point\_\_shift | общий | replicate\_no\_amounts | ₽/смену | 340 | — | 10 541,50 | — | 21 894,90 | 45,3% | evaluated |
| point\_\_shift | общий | block\_templates | ₽/смену | 340 | — | 10 397,25 | — | 21 805,01 | 43,2% | evaluated |
| point\_\_shift | общий | strict\_log\_target | ₽/смену | 340 | — | 10 530,59 | — | 21 746,78 | 43,5% | evaluated |
| point\_\_shift | общий | employer\_group\_bagging | ₽/смену | 340 | — | 10 905,95 | — | 22 415,33 | 40,6% | evaluated |
| point\_\_shift | общий | selected\_for\_no\_amounts | ₽/смену | 340 | — | 10 390,89 | — | 21 801,56 | 45,3% | evaluated |
| point\_\_shift | общий | calibrated\_residual\_quantiles | ₽/смену | 340 | — | 10 406,78 | — | 21 817,21 | 30,6% | evaluated |
| point\_\_shift | общий | calibrated\_symmetric\_interval | ₽/смену | 340 | — | 10 390,89 | — | 21 801,56 | 45,3% | evaluated |
| point\_\_shift | общий | previous\_selected | ₽/смену | 340 | — | 10 488,16 | — | 22 209,18 | 42,9% | historical\_test |
| lower\_endpoint\_\_shift | общий | card\_only | ₽/смену | 310 | — | 2 019,73 | — | 4 319,37 | 54,8% | evaluated |
| lower\_endpoint\_\_shift | общий | strict\_conditions | ₽/смену | 310 | — | 1 976,68 | — | 4 230,42 | 47,1% | evaluated |
| lower\_endpoint\_\_shift | общий | exclude\_amounts | ₽/смену | 310 | — | 2 154,62 | — | 4 495,00 | 73,9% | evaluated |
| lower\_endpoint\_\_shift | общий | calibrated\_residual\_quantiles | ₽/смену | 310 | — | 2 025,22 | — | 4 335,52 | 40,6% | evaluated |
| lower\_endpoint\_\_shift | общий | calibrated\_symmetric\_interval | ₽/смену | 310 | — | 2 019,73 | — | 4 319,37 | 54,8% | evaluated |
| lower\_endpoint\_\_shift | общий | previous\_selected | ₽/смену | 310 | — | 2 085,20 | — | 4 264,64 | 48,7% | historical\_test |
| upper\_endpoint\_\_unknown | общий | card\_only | ₽, период неизвестен | 230 | — | 16 965,30 | — | 39 500,85 | 69,1% | evaluated |
| upper\_endpoint\_\_unknown | общий | strict\_conditions | ₽, период неизвестен | 230 | — | 15 676,24 | — | 37 352,68 | 46,5% | evaluated |
| upper\_endpoint\_\_unknown | общий | exclude\_amounts | ₽, период неизвестен | 230 | — | 21 983,53 | — | 47 560,13 | 75,7% | evaluated |
| upper\_endpoint\_\_unknown | общий | calibrated\_residual\_quantiles | ₽, период неизвестен | 230 | — | 17 082,16 | — | 39 116,82 | 41,7% | evaluated |
| upper\_endpoint\_\_unknown | общий | calibrated\_symmetric\_interval | ₽, период неизвестен | 230 | — | 15 672,89 | — | 37 352,68 | 50,9% | evaluated |
| upper\_endpoint\_\_unknown | общий | previous\_selected | ₽, период неизвестен | 230 | — | 14 734,70 | — | 34 545,75 | 40,0% | historical\_test |
| upper\_endpoint\_\_shift | общий | card\_only | ₽/смену | 219 | — | 4 330,68 | — | 8 984,91 | 42,0% | evaluated |
| upper\_endpoint\_\_shift | общий | strict\_conditions | ₽/смену | 219 | — | 4 494,63 | — | 9 620,14 | 38,4% | evaluated |
| upper\_endpoint\_\_shift | общий | exclude\_amounts | ₽/смену | 219 | — | 4 585,62 | — | 9 275,55 | 47,0% | evaluated |
| upper\_endpoint\_\_shift | общий | calibrated\_residual\_quantiles | ₽/смену | 219 | — | 4 596,51 | — | 9 595,54 | 55,3% | evaluated |
| upper\_endpoint\_\_shift | общий | calibrated\_symmetric\_interval | ₽/смену | 219 | — | 4 511,45 | — | 9 620,14 | 69,9% | evaluated |
| upper\_endpoint\_\_shift | общий | previous\_selected | ₽/смену | 219 | — | 4 308,08 | — | 8 703,79 | 33,8% | historical\_test |
| point\_\_piece | общий | card\_only | ₽/ед. | 20 | — | 25 350,66 | — | 55 694,02 | 55,0% | evaluated |
| point\_\_piece | общий | strict\_conditions | ₽/ед. | 20 | — | 25 084,93 | — | 54 055,09 | 50,0% | evaluated |
| point\_\_piece | общий | exclude\_amounts | ₽/ед. | 20 | — | 26 146,09 | — | 59 432,33 | 55,0% | evaluated |
| point\_\_piece | общий | previous\_selected | ₽/ед. | 20 | — | 22 338,99 | — | 49 417,67 | 20,0% | historical\_test |
| point\_\_hour | общий | card\_only | ₽/ч | 8 | — | 107,82 | — | 252,66 | 50,0% | evaluated |
| point\_\_hour | общий | strict\_conditions | ₽/ч | 8 | — | 107,82 | — | 252,66 | 50,0% | evaluated |
| point\_\_hour | общий | exclude\_amounts | ₽/ч | — | — | — | — | — | — | insufficient\_train\_support |
| point\_\_hour | общий | previous\_selected | ₽/ч | 8 | — | 107,93 | — | 257,17 | 50,0% | historical\_test |
| lower\_endpoint\_\_piece | общий | card\_only | ₽/ед. | 6 | — | 46 347,20 | — | 102 978,10 | 33,3% | evaluated |
| lower\_endpoint\_\_piece | общий | strict\_conditions | ₽/ед. | 6 | — | 46 370,40 | — | 103 000,49 | 33,3% | evaluated |
| lower\_endpoint\_\_piece | общий | exclude\_amounts | ₽/ед. | — | — | — | — | — | — | insufficient\_train\_support |
| lower\_endpoint\_\_piece | общий | previous\_selected | ₽/ед. | 6 | — | 51 939,68 | — | 104 717,42 | 0,0% | historical\_test |
| lower\_endpoint\_\_hour | общий | card\_only | ₽/ч | 5 | — | 133,69 | — | 313,09 | 0,0% | evaluated |
| lower\_endpoint\_\_hour | общий | strict\_conditions | ₽/ч | 5 | — | 120,10 | — | 279,06 | 40,0% | evaluated |
| lower\_endpoint\_\_hour | общий | exclude\_amounts | ₽/ч | — | — | — | — | — | — | insufficient\_train\_support |
| lower\_endpoint\_\_hour | общий | previous\_selected | ₽/ч | 5 | — | 79,28 | — | 177,78 | 40,0% | historical\_test |
| point\_\_unknown | общий | previous\_autogluon | ₽, период неизвестен | 962 | — | 19 589,69 | — | 43 493,87 | 54,4% | historical\_test |
| lower\_endpoint\_\_unknown | общий | previous\_autogluon | ₽, период неизвестен | 479 | — | 23 950,03 | — | 51 236,36 | 48,4% | historical\_test |
| point\_\_shift | общий | previous\_autogluon | ₽/смену | 340 | — | 10 379,25 | — | 22 311,89 | 45,6% | historical\_test |
| lower\_endpoint\_\_shift | общий | previous\_autogluon | ₽/смену | 310 | — | 1 673,65 | — | 4 049,34 | 57,4% | historical\_test |
| upper\_endpoint\_\_unknown | общий | previous\_autogluon | ₽, период неизвестен | 230 | — | 13 461,24 | — | 31 892,82 | 41,7% | historical\_test |
| upper\_endpoint\_\_shift | общий | previous\_autogluon | ₽/смену | 219 | — | 4 256,39 | — | 8 810,09 | 47,9% | historical\_test |
| point\_\_piece | общий | previous\_autogluon | ₽/ед. | 20 | — | 25 595,07 | — | 53 910,31 | 55,0% | historical\_test |
| point\_\_hour | общий | previous\_autogluon | ₽/ч | 8 | — | 114,30 | — | 261,26 | 37,5% | historical\_test |
| lower\_endpoint\_\_piece | общий | previous\_autogluon | ₽/ед. | 6 | — | 46 493,60 | — | 103 212,47 | 33,3% | historical\_test |
| lower\_endpoint\_\_hour | общий | previous\_autogluon | ₽/ч | 5 | — | 118,68 | — | 275,89 | 20,0% | historical\_test |

[experiment.json](2026-12-02_salary_leakage_automl/experiment.json) · [experiment_table.csv](2026-12-02_salary_leakage_automl/experiment_table.csv) · [holdout_slices.csv](2026-12-02_salary_leakage_automl/holdout_slices.csv) · [model_trials.csv](2026-12-02_salary_leakage_automl/model_trials.csv) · [leakage_audit.csv](2026-12-02_salary_leakage_automl/leakage_audit.csv)

</details>

<a name="results-2026-12-02_salary_hourly_benchmark"></a>
<details>
<summary>Почасовые сценарии</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lower | full · all | autogluon\_conditions | ₽/ч | 807 | — | 63,01 | — | 135,66 | 50,9% | оценён |
| lower | full · all | autogluon\_conditions\_ExtraTrees | ₽/ч | 807 | — | 64,12 | — | 138,78 | 55,5% | оценён |
| lower | full · all | autogluon\_conditions\_LightGBM | ₽/ч | 807 | — | 63,54 | — | 137,11 | 47,1% | оценён |
| lower | full · all | autogluon\_conditions\_RandomForest | ₽/ч | 807 | — | 64,25 | — | 138,12 | 51,7% | оценён |
| lower | full · all | autogluon\_conditions\_WeightedEnsemble\_L2 | ₽/ч | 807 | — | 63,01 | — | 135,66 | 50,9% | оценён |
| lower | full · all | calibration\_residual | ₽/ч | 807 | — | 62,81 | — | 136,48 | 54,0% | оценён |
| lower | full · all | calibration\_symmetric | ₽/ч | 807 | — | 62,36 | — | 133,64 | 56,1% | оценён |
| lower | full · all | cat\_automl\_blend | ₽/ч | 807 | — | 61,53 | — | 132,63 | 44,7% | оценён |
| lower | full · all | cat\_conditions | ₽/ч | 807 | — | 62,60 | — | 132,57 | 34,0% | оценён |
| lower | full · all | cat\_e5 | ₽/ч | 807 | — | 62,47 | — | 133,34 | 34,4% | оценён |
| lower | full · all | cat\_hybrid | ₽/ч | 807 | — | 63,74 | — | 134,22 | 29,1% | оценён |
| lower | full · all | cat\_rubert | ₽/ч | 807 | — | 65,07 | — | 138,57 | 40,5% | оценён |
| lower | full · all | cat\_structured | ₽/ч | 807 | — | 64,42 | — | 137,49 | 34,9% | оценён |
| lower | full · all | cat\_tfidf | ₽/ч | 807 | — | 62,89 | — | 133,91 | 39,8% | оценён |
| lower | full · all | empirical\_global | ₽/ч | 807 | — | 73,65 | — | 156,36 | 56,1% | оценён |
| lower | full · all | empirical\_segments | ₽/ч | 807 | — | 71,18 | — | 154,68 | 43,1% | оценён |
| lower | paired\_shift · all | paired\_cat\_hour | ₽/ч | 751 | — | 55,26 | — | 116,74 | 37,7% | оценён |
| lower | paired\_shift · all | paired\_cat\_shift\_divide | ₽/ч | 751 | — | 58,80 | — | 125,46 | 34,5% | оценён |
| lower | paired\_shift · all | paired\_cat\_shift\_inverse\_hours | ₽/ч | 751 | — | 58,38 | — | 124,22 | 36,6% | оценён |
| lower | full · all | routing\_blend\_joint | ₽/ч | 807 | — | 61,30 | — | 131,63 | 46,1% | оценён |
| lower | full · all | routing\_blend\_mode | ₽/ч | 807 | — | 62,17 | — | 133,64 | 47,2% | оценён |
| lower | full · all | routing\_blend\_role | ₽/ч | 807 | — | 60,96 | — | 130,52 | 45,7% | оценён |
| lower | full · all | routing\_hard\_mode | ₽/ч | 807 | — | 63,83 | — | 133,72 | 28,9% | оценён |
| lower | full · all | routing\_hard\_role | ₽/ч | 807 | — | 69,53 | — | 143,73 | 37,1% | оценён |
| lower | full · all | selected\_by\_validation | ₽/ч | 807 | — | 62,17 | — | 133,64 | 47,2% | оценён |
| lower | full · all | sklearn\_gradient\_boosting | ₽/ч | 807 | — | 67,43 | — | 149,38 | 46,7% | оценён |
| lower | full · all | xgboost\_quantile | ₽/ч | 807 | — | 73,12 | — | 146,80 | 37,8% | оценён |
| point | full · all | autogluon\_card | ₽/ч | 849 | — | 129,47 | — | 277,86 | 50,1% | оценён |
| point | full · all | autogluon\_card\_ExtraTrees | ₽/ч | 849 | — | 129,31 | — | 273,16 | 50,5% | оценён |
| point | full · all | autogluon\_card\_LightGBM | ₽/ч | 849 | — | 130,17 | — | 280,49 | 51,4% | оценён |
| point | full · all | autogluon\_card\_RandomForest | ₽/ч | 849 | — | 128,93 | — | 272,14 | 49,0% | оценён |
| point | full · all | autogluon\_card\_WeightedEnsemble\_L2 | ₽/ч | 849 | — | 129,47 | — | 277,86 | 50,1% | оценён |
| point | full · all | autogluon\_conditions | ₽/ч | 849 | — | 128,09 | — | 270,40 | 44,2% | оценён |
| point | full · all | autogluon\_conditions\_ExtraTrees | ₽/ч | 849 | — | 127,95 | — | 269,51 | 51,8% | оценён |
| point | full · all | autogluon\_conditions\_LightGBM | ₽/ч | 849 | — | 128,29 | — | 270,81 | 44,2% | оценён |
| point | full · all | autogluon\_conditions\_RandomForest | ₽/ч | 849 | — | 127,28 | — | 268,47 | 49,8% | оценён |
| point | full · all | autogluon\_conditions\_WeightedEnsemble\_L2 | ₽/ч | 849 | — | 127,81 | — | 269,81 | 44,1% | оценён |
| point | full · all | autogluon\_log | ₽/ч | 849 | — | 126,20 | — | 266,59 | 44,1% | оценён |
| point | full · all | autogluon\_log\_ExtraTrees | ₽/ч | 849 | — | 127,12 | — | 268,05 | 50,8% | оценён |
| point | full · all | autogluon\_log\_LightGBM | ₽/ч | 849 | — | 128,06 | — | 269,23 | 42,2% | оценён |
| point | full · all | autogluon\_log\_RandomForest | ₽/ч | 849 | — | 126,38 | — | 266,34 | 50,8% | оценён |
| point | full · all | autogluon\_log\_WeightedEnsemble\_L2 | ₽/ч | 849 | — | 126,02 | — | 266,22 | 44,8% | оценён |
| point | native · all | autogluon\_native\_only | ₽/ч | 23 | — | 118,04 | — | 252,35 | 47,8% | оценён |
| point | native · all | autogluon\_native\_only\_ExtraTrees | ₽/ч | 23 | — | 101,86 | — | 219,40 | 52,2% | оценён |
| point | native · all | autogluon\_native\_only\_LightGBM | ₽/ч | 23 | — | 118,04 | — | 252,35 | 47,8% | оценён |
| point | native · all | autogluon\_native\_only\_RandomForest | ₽/ч | 23 | — | 104,13 | — | 219,66 | 47,8% | оценён |
| point | native · all | autogluon\_native\_only\_WeightedEnsemble\_L2 | ₽/ч | 23 | — | 118,04 | — | 252,35 | 47,8% | оценён |
| point | full · all | autogluon\_text | ₽/ч | 849 | — | 127,97 | — | 268,99 | 40,8% | оценён |
| point | full · all | autogluon\_text\_ExtraTrees | ₽/ч | 849 | — | 127,44 | — | 269,23 | 53,4% | оценён |
| point | full · all | autogluon\_text\_LightGBM | ₽/ч | 849 | — | 128,47 | — | 269,65 | 38,4% | оценён |
| point | full · all | autogluon\_text\_RandomForest | ₽/ч | 849 | — | 127,48 | — | 269,38 | 48,8% | оценён |
| point | full · all | autogluon\_text\_WeightedEnsemble\_L2 | ₽/ч | 849 | — | 127,97 | — | 268,99 | 40,8% | оценён |
| point | full · all | calibration\_residual | ₽/ч | 849 | — | 125,61 | — | 265,36 | 51,0% | оценён |
| point | full · all | calibration\_symmetric | ₽/ч | 849 | — | 124,28 | — | 261,18 | 56,4% | оценён |
| point | full · all | cat\_automl\_blend | ₽/ч | 849 | — | 124,55 | — | 261,38 | 40,0% | оценён |
| point | full · all | cat\_conditions | ₽/ч | 849 | — | 125,36 | — | 263,05 | 38,4% | оценён |
| point | full · all | cat\_e5 | ₽/ч | 849 | — | 125,92 | — | 263,97 | 26,7% | оценён |
| point | full · all | cat\_hybrid | ₽/ч | 849 | — | 126,77 | — | 267,24 | 31,8% | оценён |
| point | full · all | cat\_rubert | ₽/ч | 849 | — | 127,67 | — | 267,99 | 27,1% | оценён |
| point | full · all | cat\_structured | ₽/ч | 849 | — | 128,90 | — | 270,97 | 37,8% | оценён |
| point | full · all | cat\_tfidf | ₽/ч | 849 | — | 126,90 | — | 268,30 | 36,0% | оценён |
| point | full · all | empirical\_global | ₽/ч | 849 | — | 137,64 | — | 288,76 | 48,1% | оценён |
| point | full · all | empirical\_segments | ₽/ч | 849 | — | 134,69 | — | 283,57 | 46,7% | оценён |
| point | full · all | exclude\_salary\_mentions | ₽/ч | 849 | — | 137,03 | — | 275,92 | 37,7% | оценён |
| point | full · all | matched\_train\_count | ₽/ч | 849 | — | 132,76 | — | 274,71 | 28,3% | оценён |
| point | paired\_shift · all | paired\_auto\_hour | ₽/ч | 770 | — | 108,63 | — | 229,80 | 42,6% | оценён |
| point | paired\_shift · all | paired\_auto\_hour\_ExtraTrees | ₽/ч | 770 | — | 109,19 | — | 231,41 | 50,3% | оценён |
| point | paired\_shift · all | paired\_auto\_hour\_LightGBM | ₽/ч | 770 | — | 109,29 | — | 229,56 | 43,3% | оценён |
| point | paired\_shift · all | paired\_auto\_hour\_RandomForest | ₽/ч | 770 | — | 108,83 | — | 229,93 | 49,4% | оценён |
| point | paired\_shift · all | paired\_auto\_hour\_WeightedEnsemble\_L2 | ₽/ч | 770 | — | 108,52 | — | 229,59 | 42,7% | оценён |
| point | paired\_shift · all | paired\_auto\_shift\_divide | ₽/ч | 770 | — | 106,26 | — | 223,64 | 46,3% | оценён |
| point | paired\_shift · all | paired\_auto\_shift\_divide\_ExtraTrees | ₽/ч | 770 | — | 108,10 | — | 228,43 | 51,6% | оценён |
| point | paired\_shift · all | paired\_auto\_shift\_divide\_LightGBM | ₽/ч | 770 | — | 106,23 | — | 224,04 | 43,2% | оценён |
| point | paired\_shift · all | paired\_auto\_shift\_divide\_RandomForest | ₽/ч | 770 | — | 107,86 | — | 227,60 | 50,3% | оценён |
| point | paired\_shift · all | paired\_auto\_shift\_divide\_WeightedEnsemble\_L2 | ₽/ч | 770 | — | 106,20 | — | 223,60 | 46,9% | оценён |
| point | paired\_shift · all | paired\_cat\_hour | ₽/ч | 770 | — | 114,76 | — | 236,70 | 38,1% | оценён |
| point | paired\_shift · all | paired\_cat\_shift\_divide | ₽/ч | 770 | — | 103,08 | — | 216,58 | 38,2% | оценён |
| point | paired\_shift · all | paired\_cat\_shift\_inverse\_hours | ₽/ч | 770 | — | 104,24 | — | 217,31 | 34,0% | оценён |
| point | full · all | routing\_blend\_joint | ₽/ч | 849 | — | 124,59 | — | 261,33 | 36,9% | оценён |
| point | full · all | routing\_blend\_mode | ₽/ч | 849 | — | 124,67 | — | 261,56 | 36,7% | оценён |
| point | full · all | routing\_blend\_role | ₽/ч | 849 | — | 124,58 | — | 261,18 | 37,1% | оценён |
| point | full · all | routing\_hard\_mode | ₽/ч | 849 | — | 127,01 | — | 264,99 | 37,1% | оценён |
| point | full · all | routing\_hard\_role | ₽/ч | 849 | — | 128,26 | — | 265,37 | 32,7% | оценён |
| point | full · all | selected\_by\_validation | ₽/ч | 849 | — | 124,58 | — | 261,18 | 37,1% | оценён |
| point | full · all | sklearn\_gradient\_boosting | ₽/ч | 849 | — | 128,60 | — | 272,28 | 44,1% | оценён |
| point | full · all | strict\_geometry\_train | ₽/ч | 849 | — | 151,26 | — | 313,01 | 23,6% | оценён |
| point | full · all | xgboost\_quantile | ₽/ч | 849 | — | 162,54 | — | 285,23 | 39,6% | оценён |
| upper | full · all | autogluon\_conditions | ₽/ч | 53 | — | 80,60 | — | 188,14 | 43,4% | оценён |
| upper | full · all | autogluon\_conditions\_ExtraTrees | ₽/ч | 53 | — | 78,56 | — | 184,41 | 47,2% | оценён |
| upper | full · all | autogluon\_conditions\_LightGBM | ₽/ч | 53 | — | 83,16 | — | 169,04 | 64,2% | оценён |
| upper | full · all | autogluon\_conditions\_RandomForest | ₽/ч | 53 | — | 80,60 | — | 188,14 | 43,4% | оценён |
| upper | full · all | autogluon\_conditions\_WeightedEnsemble\_L2 | ₽/ч | 53 | — | 80,60 | — | 188,14 | 43,4% | оценён |
| upper | full · all | cat\_automl\_blend | ₽/ч | 53 | — | 79,75 | — | 180,35 | 20,8% | оценён |
| upper | full · all | cat\_conditions | ₽/ч | 53 | — | 85,03 | — | 193,53 | 24,5% | оценён |
| upper | full · all | cat\_e5 | ₽/ч | 53 | — | 67,72 | — | 142,36 | 7,5% | оценён |
| upper | full · all | cat\_hybrid | ₽/ч | 53 | — | 67,02 | — | 135,17 | 9,4% | оценён |
| upper | full · all | cat\_rubert | ₽/ч | 53 | — | 79,49 | — | 165,45 | 1,9% | оценён |
| upper | full · all | cat\_structured | ₽/ч | 53 | — | 80,59 | — | 171,82 | 7,5% | оценён |
| upper | full · all | cat\_tfidf | ₽/ч | 53 | — | 71,89 | — | 148,86 | 11,3% | оценён |
| upper | full · all | empirical\_global | ₽/ч | 53 | — | 74,41 | — | 161,18 | 71,7% | оценён |
| upper | full · all | empirical\_segments | ₽/ч | 53 | — | 83,76 | — | 166,92 | 64,2% | оценён |
| upper | paired\_shift · all | paired\_cat\_hour | ₽/ч | 50 | — | 61,56 | — | 135,99 | 14,0% | оценён |
| upper | paired\_shift · all | paired\_cat\_shift\_divide | ₽/ч | 50 | — | 81,24 | — | 171,11 | 10,0% | оценён |
| upper | paired\_shift · all | paired\_cat\_shift\_inverse\_hours | ₽/ч | 50 | — | 65,99 | — | 140,01 | 12,0% | оценён |
| upper | full · all | routing\_blend\_joint | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | routing\_blend\_mode | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | routing\_blend\_role | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | routing\_hard\_mode | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | routing\_hard\_role | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | selected\_by\_validation | ₽/ч | 53 | — | 86,00 | — | 178,22 | 7,5% | оценён |
| upper | full · all | sklearn\_gradient\_boosting | ₽/ч | 53 | — | 78,71 | — | 155,71 | 67,9% | оценён |
| upper | full · all | xgboost\_quantile | ₽/ч | 53 | — | 95,37 | — | 236,94 | 15,1% | оценён |
| point | native\_hour\_matched | autogluon\_native\_only | ₽/ч | 23 | — | 118,04 | — | 252,35 | 47,8% | оценён |
| point | native\_hour\_matched | autogluon\_conditions | ₽/ч | 23 | — | 97,16 | — | 208,49 | 52,2% | оценён |
| point | native\_hour\_matched | selected\_by\_validation | ₽/ч | 23 | — | 88,62 | — | 197,54 | 56,5% | оценён |
| point | native\_hour\_matched | empirical\_segments | ₽/ч | 23 | — | 108,82 | — | 235,74 | 52,2% | оценён |
| point | wide\_shift\_comparison | expanded\_shift\_card\_fixed | ₽/ч | 770 | — | 109,07 | — | 231,31 | 44,8% | оценён |
| point | wide\_shift\_comparison | matched\_shift\_card\_fixed | ₽/ч | 770 | — | 107,61 | — | 225,51 | 43,8% | оценён |

[experiment_table.csv](2026-12-02_salary_hourly_benchmark/experiment_table.csv) · [native_hour_matched.csv](2026-12-02_salary_hourly_benchmark/native_hour_matched.csv) · [wide_shift_comparison.csv](2026-12-02_salary_hourly_benchmark/wide_shift_comparison.csv) · [paired_comparison.csv](2026-12-02_salary_hourly_benchmark/paired_comparison.csv) · [model_trials.csv](2026-12-02_salary_hourly_benchmark/model_trials.csv) · [catboost_search.csv](2026-12-02_salary_hourly_benchmark/catboost_search.csv) · [routing_decisions.csv](2026-12-02_salary_hourly_benchmark/routing_decisions.csv) · [wide_shift_training.csv](2026-12-02_salary_hourly_benchmark/wide_shift_training.csv) · [normalization_audit.csv](2026-12-02_salary_hourly_benchmark/normalization_audit.csv)

</details>

<a name="results-2026-12-02_salary_hourly_reliability"></a>
<details>
<summary>Почасовые ставки на удержанных работодателях</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lower | hourly · identified | empirical\_global | ₽/ч | 779 | 364 | 53,38 | 779 / 53,38 / 45,12 | 116,91 | 50,4% | оценён |
| lower | hourly · identified | empirical\_segments | ₽/ч | 779 | 364 | 48,31 | 779 / 48,31 / 45,12 | 108,67 | 46,7% | оценён |
| lower | hourly · identified | fixed\_direct\_structured | ₽/ч | 779 | 364 | 42,92 | 779 / 42,92 / 45,12 | 95,31 | 33,4% | оценён |
| lower | hourly · identified | fixed\_direct\_conditions | ₽/ч | 779 | 364 | 40,22 | 779 / 40,22 / 45,12 | 89,27 | 32,1% | оценён |
| lower | hourly · identified | cat\_direct\_conditions | ₽/ч | 779 | 364 | 42,96 | 779 / 42,96 / 45,12 | 93,41 | 30,3% | оценён |
| lower | hourly · identified | cat\_direct\_structured | ₽/ч | 779 | 364 | 42,97 | 779 / 42,97 / 45,12 | 94,35 | 33,0% | оценён |
| lower | hourly · identified | cat\_direct\_e5 | ₽/ч | 779 | 364 | 42,16 | 779 / 42,16 / 45,12 | 92,48 | 28,4% | оценён |
| lower | hourly · identified | cat\_direct\_hybrid | ₽/ч | 779 | 364 | 44,53 | 779 / 44,53 / 45,12 | 96,58 | 26,3% | оценён |
| lower | hourly · identified | cat\_direct\_rubert | ₽/ч | 779 | 364 | 45,04 | 779 / 45,04 / 45,12 | 97,71 | 30,8% | оценён |
| lower | hourly · identified | cat\_direct\_tfidf | ₽/ч | 779 | 364 | 43,50 | 779 / 43,50 / 45,12 | 95,16 | 28,0% | оценён |
| lower | hourly · identified | auto\_direct\_raw\_LightGBM | ₽/ч | 779 | 364 | 44,11 | 779 / 44,11 / 45,12 | 98,06 | 40,1% | оценён |
| lower | hourly · identified | auto\_direct\_raw\_RandomForest | ₽/ч | 779 | 364 | 43,22 | 779 / 43,22 / 45,12 | 96,30 | 52,0% | оценён |
| lower | hourly · identified | auto\_direct\_raw\_ExtraTrees | ₽/ч | 779 | 364 | 43,42 | 779 / 43,42 / 45,12 | 98,48 | 51,7% | оценён |
| lower | hourly · identified | auto\_direct\_raw\_WeightedEnsemble | ₽/ч | 779 | 364 | 45,34 | 779 / 45,34 / 45,12 | 102,57 | 41,3% | оценён |
| lower | hourly · identified | xgboost\_quantile | ₽/ч | 779 | 364 | 48,62 | 779 / 48,62 / 45,12 | 109,45 | 44,3% | оценён |
| lower | hourly · identified | blend\_0\_0.25 | ₽/ч | 779 | 364 | 43,56 | 779 / 43,56 / 45,12 | 98,53 | 38,6% | оценён |
| lower | hourly · identified | blend\_0\_0.5 | ₽/ч | 779 | 364 | 42,66 | 779 / 42,66 / 45,12 | 95,86 | 38,8% | оценён |
| lower | hourly · identified | blend\_0\_0.75 | ₽/ч | 779 | 364 | 42,79 | 779 / 42,79 / 45,12 | 95,04 | 37,0% | оценён |
| lower | hourly · identified | blend\_1\_0.25 | ₽/ч | 779 | 364 | 45,91 | 779 / 45,91 / 45,12 | 103,48 | 44,0% | оценён |
| lower | hourly · identified | blend\_1\_0.5 | ₽/ч | 779 | 364 | 43,92 | 779 / 43,92 / 45,12 | 98,60 | 42,0% | оценён |
| lower | hourly · identified | blend\_1\_0.75 | ₽/ч | 779 | 364 | 43,08 | 779 / 43,08 / 45,12 | 96,07 | 38,5% | оценён |
| lower | hourly · identified | blend\_2\_0.25 | ₽/ч | 779 | 364 | 45,92 | 779 / 45,92 / 45,12 | 102,44 | 43,3% | оценён |
| lower | hourly · identified | blend\_2\_0.5 | ₽/ч | 779 | 364 | 44,15 | 779 / 44,15 / 45,12 | 97,57 | 43,5% | оценён |
| lower | hourly · identified | blend\_2\_0.75 | ₽/ч | 779 | 364 | 43,40 | 779 / 43,40 / 45,12 | 95,24 | 40,1% | оценён |
| lower | hourly · identified | blend\_3\_0.25 | ₽/ч | 779 | 364 | 46,85 | 779 / 46,85 / 45,12 | 106,26 | 47,4% | оценён |
| lower | hourly · identified | blend\_3\_0.5 | ₽/ч | 779 | 364 | 45,60 | 779 / 45,60 / 45,12 | 103,69 | 47,1% | оценён |
| lower | hourly · identified | blend\_3\_0.75 | ₽/ч | 779 | 364 | 45,01 | 779 / 45,01 / 45,12 | 102,57 | 43,9% | оценён |
| lower | hourly · identified | blend\_4\_0.25 | ₽/ч | 779 | 364 | 46,62 | 779 / 46,62 / 45,12 | 104,92 | 44,3% | оценён |
| lower | hourly · identified | blend\_4\_0.5 | ₽/ч | 779 | 364 | 45,33 | 779 / 45,33 / 45,12 | 102,45 | 44,2% | оценён |
| lower | hourly · identified | blend\_4\_0.75 | ₽/ч | 779 | 364 | 44,79 | 779 / 44,79 / 45,12 | 101,93 | 42,5% | оценён |
| lower | hourly · identified | blend\_5\_0.25 | ₽/ч | 779 | 364 | 47,11 | 779 / 47,11 / 45,12 | 106,33 | 45,8% | оценён |
| lower | hourly · identified | blend\_5\_0.5 | ₽/ч | 779 | 364 | 46,68 | 779 / 46,68 / 45,12 | 105,82 | 46,6% | оценён |
| lower | hourly · identified | blend\_5\_0.75 | ₽/ч | 779 | 364 | 47,14 | 779 / 47,14 / 45,12 | 106,96 | 47,8% | оценён |
| lower | hourly · identified | baseline | ₽/ч | 779 | 364 | 45,12 | 779 / 45,12 / 45,12 | 100,95 | 34,0% | оценён |
| lower | hourly · identified | selected\_raw | ₽/ч | 779 | 364 | 43,84 | 779 / 43,84 / 45,12 | 96,51 | 31,6% | оценён |
| lower | hourly · identified | selected | ₽/ч | 779 | 364 | 46,47 | 779 / 46,47 / 45,12 | 101,69 | 30,9% | оценён |
| lower | hourly · identified | cat\_selected | ₽/ч | 779 | 364 | 43,84 | 779 / 43,84 / 45,12 | 96,51 | 31,6% | оценён |
| lower | hourly · identified | auto\_selected | ₽/ч | 779 | 364 | 45,34 | 779 / 45,34 / 45,12 | 102,57 | 41,3% | оценён |
| point | hourly · identified | empirical\_global | ₽/ч | 793 | 498 | 63,33 | 793 / 63,33 / 53,20 | 138,87 | 53,8% | оценён |
| point | hourly · identified | empirical\_segments | ₽/ч | 793 | 498 | 61,14 | 793 / 61,14 / 53,20 | 134,23 | 46,1% | оценён |
| point | hourly · identified | fixed\_direct\_structured | ₽/ч | 793 | 498 | 53,00 | 793 / 53,00 / 53,20 | 119,20 | 41,7% | оценён |
| point | hourly · identified | fixed\_direct\_conditions | ₽/ч | 793 | 498 | 52,98 | 793 / 52,98 / 53,20 | 118,78 | 40,1% | оценён |
| point | hourly · identified | cat\_direct\_conditions | ₽/ч | 793 | 498 | 52,56 | 793 / 52,56 / 53,20 | 118,23 | 43,6% | оценён |
| point | hourly · identified | cat\_direct\_hybrid | ₽/ч | 793 | 498 | 55,43 | 793 / 55,43 / 53,20 | 122,90 | 31,1% | оценён |
| point | hourly · identified | cat\_direct\_tfidf | ₽/ч | 793 | 498 | 55,22 | 793 / 55,22 / 53,20 | 121,55 | 32,3% | оценён |
| point | hourly · identified | cat\_direct\_e5 | ₽/ч | 793 | 498 | 54,65 | 793 / 54,65 / 53,20 | 121,10 | 29,6% | оценён |
| point | hourly · identified | cat\_direct\_rubert | ₽/ч | 793 | 498 | 55,11 | 793 / 55,11 / 53,20 | 121,71 | 37,1% | оценён |
| point | hourly · identified | cat\_direct\_structured | ₽/ч | 793 | 498 | 53,85 | 793 / 53,85 / 53,20 | 121,97 | 44,0% | оценён |
| point | hourly · identified | auto\_direct\_raw\_LightGBM | ₽/ч | 793 | 498 | 54,93 | 793 / 54,93 / 53,20 | 124,91 | 44,1% | оценён |
| point | hourly · identified | auto\_direct\_raw\_RandomForest | ₽/ч | 793 | 498 | 54,45 | 793 / 54,45 / 53,20 | 123,05 | 51,8% | оценён |
| point | hourly · identified | auto\_direct\_raw\_ExtraTrees | ₽/ч | 793 | 498 | 55,40 | 793 / 55,40 / 53,20 | 125,14 | 52,6% | оценён |
| point | hourly · identified | auto\_direct\_raw\_WeightedEnsemble | ₽/ч | 793 | 498 | 54,24 | 793 / 54,24 / 53,20 | 123,15 | 50,9% | оценён |
| point | hourly · identified | auto\_direct\_log\_LightGBM | ₽/ч | 793 | 498 | 55,26 | 793 / 55,26 / 53,20 | 125,94 | 44,7% | оценён |
| point | hourly · identified | auto\_direct\_log\_RandomForest | ₽/ч | 793 | 498 | 53,65 | 793 / 53,65 / 53,20 | 121,72 | 53,2% | оценён |
| point | hourly · identified | auto\_direct\_log\_ExtraTrees | ₽/ч | 793 | 498 | 54,78 | 793 / 54,78 / 53,20 | 124,20 | 52,3% | оценён |
| point | hourly · identified | auto\_direct\_log\_WeightedEnsemble | ₽/ч | 793 | 498 | 53,27 | 793 / 53,27 / 53,20 | 121,23 | 50,3% | оценён |
| point | hourly · identified | xgboost\_quantile | ₽/ч | 793 | 498 | 57,22 | 793 / 57,22 / 53,20 | 129,15 | 45,5% | оценён |
| point | hourly · identified | reliability\_exact\_1\_range\_0.65 | ₽/ч | 793 | 498 | 53,55 | 793 / 53,55 / 53,20 | 120,66 | 35,3% | оценён |
| point | hourly · identified | reliability\_exact\_0.85\_range\_0.55 | ₽/ч | 793 | 498 | 53,77 | 793 / 53,77 / 53,20 | 119,28 | 35,6% | оценён |
| point | hourly · identified | reliability\_exact\_0.7\_range\_0.35 | ₽/ч | 793 | 498 | 55,00 | 793 / 55,00 / 53,20 | 122,35 | 36,9% | оценён |
| point | hourly · identified | reliability\_exact\_1\_range\_0.25 | ₽/ч | 793 | 498 | 55,93 | 793 / 55,93 / 53,20 | 123,84 | 31,9% | оценён |
| point | hourly · identified | reliability\_exact\_0.55\_range\_0.15 | ₽/ч | 793 | 498 | 58,14 | 793 / 58,14 / 53,20 | 129,88 | 34,1% | оценён |
| point | hourly · identified | reliability\_exact\_1\_range\_0.05 | ₽/ч | 793 | 498 | 61,11 | 793 / 61,11 / 53,20 | 134,75 | 25,7% | оценён |
| point | hourly · identified | route\_work\_mode\_0.25 | ₽/ч | 793 | 498 | 53,49 | 793 / 53,49 / 53,20 | 119,58 | 35,4% | оценён |
| point | hourly · identified | route\_work\_mode\_0.5 | ₽/ч | 793 | 498 | 53,60 | 793 / 53,60 / 53,20 | 119,31 | 33,7% | оценён |
| point | hourly · identified | route\_work\_mode\_0.75 | ₽/ч | 793 | 498 | 54,20 | 793 / 54,20 / 53,20 | 120,10 | 31,9% | оценён |
| point | hourly · identified | route\_work\_mode\_1 | ₽/ч | 793 | 498 | 55,17 | 793 / 55,17 / 53,20 | 121,72 | 30,0% | оценён |
| point | hourly · identified | route\_profession\_resolved\_0.25 | ₽/ч | 793 | 498 | 53,13 | 793 / 53,13 / 53,20 | 118,40 | 34,4% | оценён |
| point | hourly · identified | route\_profession\_resolved\_0.5 | ₽/ч | 793 | 498 | 53,37 | 793 / 53,37 / 53,20 | 118,20 | 31,7% | оценён |
| point | hourly · identified | route\_profession\_resolved\_0.75 | ₽/ч | 793 | 498 | 54,46 | 793 / 54,46 / 53,20 | 119,24 | 27,7% | оценён |
| point | hourly · identified | route\_profession\_resolved\_1 | ₽/ч | 793 | 498 | 56,50 | 793 / 56,50 / 53,20 | 122,25 | 24,2% | оценён |
| point | hourly · identified | independent\_hours\_route\_0.25 | ₽/ч | 793 | 498 | 50,80 | 793 / 50,80 / 53,20 | 113,86 | 37,8% | оценён |
| point | hourly · identified | independent\_hours\_route\_0.5 | ₽/ч | 793 | 498 | 49,33 | 793 / 49,33 / 53,20 | 110,03 | 38,5% | оценён |
| point | hourly · identified | independent\_hours\_route\_0.75 | ₽/ч | 793 | 498 | 49,35 | 793 / 49,35 / 53,20 | 109,25 | 38,2% | оценён |
| point | hourly · identified | independent\_hours\_route\_1 | ₽/ч | 793 | 498 | 50,95 | 793 / 50,95 / 53,20 | 112,01 | 36,3% | оценён |
| point | hourly · identified | blend\_0\_0.25 | ₽/ч | 793 | 498 | 52,59 | 793 / 52,59 / 53,20 | 117,54 | 36,3% | оценён |
| point | hourly · identified | blend\_0\_0.5 | ₽/ч | 793 | 498 | 50,62 | 793 / 50,62 / 53,20 | 113,09 | 37,3% | оценён |
| point | hourly · identified | blend\_0\_0.75 | ₽/ч | 793 | 498 | 49,44 | 793 / 49,44 / 53,20 | 110,07 | 40,2% | оценён |
| point | hourly · identified | blend\_1\_0.25 | ₽/ч | 793 | 498 | 51,18 | 793 / 51,18 / 53,20 | 114,23 | 35,4% | оценён |
| point | hourly · identified | blend\_1\_0.5 | ₽/ч | 793 | 498 | 49,85 | 793 / 49,85 / 53,20 | 111,20 | 37,0% | оценён |
| point | hourly · identified | blend\_1\_0.75 | ₽/ч | 793 | 498 | 49,21 | 793 / 49,21 / 53,20 | 109,40 | 39,4% | оценён |
| point | hourly · identified | blend\_2\_0.25 | ₽/ч | 793 | 498 | 50,94 | 793 / 50,94 / 53,20 | 115,15 | 48,8% | оценён |
| point | hourly · identified | blend\_2\_0.5 | ₽/ч | 793 | 498 | 49,31 | 793 / 49,31 / 53,20 | 111,10 | 47,0% | оценён |
| point | hourly · identified | blend\_2\_0.75 | ₽/ч | 793 | 498 | 48,75 | 793 / 48,75 / 53,20 | 109,05 | 43,5% | оценён |
| point | hourly · identified | blend\_3\_0.25 | ₽/ч | 793 | 498 | 53,34 | 793 / 53,34 / 53,20 | 118,87 | 35,7% | оценён |
| point | hourly · identified | blend\_3\_0.5 | ₽/ч | 793 | 498 | 53,81 | 793 / 53,81 / 53,20 | 120,10 | 35,6% | оценён |
| point | hourly · identified | blend\_3\_0.75 | ₽/ч | 793 | 498 | 54,46 | 793 / 54,46 / 53,20 | 121,76 | 35,8% | оценён |
| point | hourly · identified | blend\_4\_0.25 | ₽/ч | 793 | 498 | 52,88 | 793 / 52,88 / 53,20 | 119,63 | 48,5% | оценён |
| point | hourly · identified | blend\_4\_0.5 | ₽/ч | 793 | 498 | 52,92 | 793 / 52,92 / 53,20 | 119,83 | 45,6% | оценён |
| point | hourly · identified | blend\_4\_0.75 | ₽/ч | 793 | 498 | 53,71 | 793 / 53,71 / 53,20 | 121,18 | 41,1% | оценён |
| point | hourly · identified | blend\_5\_0.25 | ₽/ч | 793 | 498 | 52,47 | 793 / 52,47 / 53,20 | 118,63 | 48,4% | оценён |
| point | hourly · identified | blend\_5\_0.5 | ₽/ч | 793 | 498 | 52,01 | 793 / 52,01 / 53,20 | 117,44 | 45,3% | оценён |
| point | hourly · identified | blend\_5\_0.75 | ₽/ч | 793 | 498 | 52,17 | 793 / 52,17 / 53,20 | 117,37 | 40,2% | оценён |
| point | hourly · identified | exclude\_detected\_salary | ₽/ч | 793 | 498 | 68,91 | 793 / 68,91 / 53,20 | 146,47 | 19,8% | оценён |
| point | hourly · identified | random\_size\_match\_261202 | ₽/ч | 793 | 498 | 59,14 | 793 / 59,14 / 53,20 | 128,11 | 23,1% | оценён |
| point | hourly · identified | random\_size\_match\_261203 | ₽/ч | 793 | 498 | 62,56 | 793 / 62,56 / 53,20 | 133,99 | 20,9% | оценён |
| point | hourly · identified | random\_size\_match\_261204 | ₽/ч | 793 | 498 | 59,00 | 793 / 59,00 / 53,20 | 126,10 | 26,0% | оценён |
| point | hourly · identified | train\_native\_only | ₽/ч | 793 | 498 | 103,73 | 793 / 103,73 / 53,20 | 206,16 | 18,4% | оценён |
| point | hourly · identified | baseline | ₽/ч | 793 | 498 | 53,20 | 793 / 53,20 / 53,20 | 118,82 | 40,5% | оценён |
| point | hourly · identified | cat\_selected | ₽/ч | 793 | 498 | 53,79 | 793 / 53,79 / 53,20 | 120,68 | 36,8% | оценён |
| point | hourly · identified | auto\_selected | ₽/ч | 793 | 498 | 53,54 | 793 / 53,54 / 53,20 | 121,19 | 50,6% | оценён |
| point | hourly · identified | reliability\_selected | ₽/ч | 793 | 498 | 55,21 | 793 / 55,21 / 53,20 | 122,19 | 35,8% | оценён |
| point | hourly · identified | segment\_selected | ₽/ч | 793 | 498 | 53,13 | 793 / 53,13 / 53,20 | 118,40 | 34,4% | оценён |
| point | hourly · identified | shift\_selected | ₽/ч | 793 | 498 | 49,21 | 793 / 49,21 / 53,20 | 108,86 | 40,2% | оценён |
| point | hourly · identified | auto\_direct\_raw\_LightGBM\_hybrid | ₽/ч | 264 | 163 | 65,27 | 264 / 65,27 / 60,45 | 141,06 | 29,2% | оценён |
| point | hourly · identified | auto\_direct\_raw\_RandomForest\_hybrid | ₽/ч | 264 | 163 | 63,14 | 264 / 63,14 / 60,45 | 141,38 | 47,9% | оценён |
| point | hourly · identified | auto\_direct\_raw\_ExtraTrees\_hybrid | ₽/ч | 264 | 163 | 62,16 | 264 / 62,16 / 60,45 | 140,68 | 51,9% | оценён |
| point | hourly · identified | auto\_direct\_raw\_WeightedEnsemble\_hybrid | ₽/ч | 264 | 163 | 63,13 | 264 / 63,13 / 60,45 | 141,11 | 44,9% | оценён |
| point | hourly · identified | cat\_direct\_tfidf\_rubert | ₽/ч | 793 | 498 | 55,20 | 793 / 55,20 / 53,20 | 121,39 | 29,1% | оценён |
| point | hourly · identified | cat\_direct\_tfidf\_e5 | ₽/ч | 793 | 498 | 53,98 | 793 / 53,98 / 53,20 | 118,73 | 30,1% | оценён |
| point | hourly · identified | cat\_direct\_rubert\_e5 | ₽/ч | 793 | 498 | 54,62 | 793 / 54,62 / 53,20 | 120,66 | 35,8% | оценён |
| point | hourly · identified | main\_selected\_raw | ₽/ч | 793 | 498 | 48,91 | 793 / 48,91 / 53,20 | 108,65 | 41,5% | оценён |
| point | hourly · identified | main\_selected | ₽/ч | 793 | 498 | 49,23 | 793 / 49,23 / 53,20 | 109,19 | 39,2% | оценён |
| point | hourly · identified | combinations\_selected\_raw | ₽/ч | 793 | 498 | 53,26 | 793 / 53,26 / 53,20 | 117,85 | 36,8% | оценён |
| point | hourly · identified | combinations\_selected | ₽/ч | 793 | 498 | 53,15 | 793 / 53,15 / 53,20 | 117,60 | 35,3% | оценён |
| point | hourly · identified | selected\_raw | ₽/ч | 793 | 498 | 48,91 | 793 / 48,91 / 53,20 | 108,65 | 41,5% | оценён |
| point | hourly · identified | selected | ₽/ч | 793 | 498 | 49,23 | 793 / 49,23 / 53,20 | 109,19 | 39,2% | оценён |
| upper | hourly · identified | empirical\_global | ₽/ч | 75 | 48 | 84,74 | 75 / 84,74 / 93,99 | 180,46 | 49,3% | оценён |
| upper | hourly · identified | empirical\_segments | ₽/ч | 75 | 48 | 85,65 | 75 / 85,65 / 93,99 | 180,46 | 44,0% | оценён |
| upper | hourly · identified | fixed\_direct\_structured | ₽/ч | 75 | 48 | 86,58 | 75 / 86,58 / 93,99 | 179,69 | 14,7% | оценён |
| upper | hourly · identified | fixed\_direct\_conditions | ₽/ч | 75 | 48 | 91,61 | 75 / 91,61 / 93,99 | 197,22 | 8,0% | оценён |
| upper | hourly · identified | cat\_direct\_conditions | ₽/ч | 75 | 48 | 80,44 | 75 / 80,44 / 93,99 | 169,75 | 6,7% | оценён |
| upper | hourly · identified | cat\_direct\_structured | ₽/ч | 75 | 48 | 95,17 | 75 / 95,17 / 93,99 | 201,28 | 10,7% | оценён |
| upper | hourly · identified | cat\_direct\_hybrid | ₽/ч | 75 | 48 | 95,89 | 75 / 95,89 / 93,99 | 203,88 | 10,7% | оценён |
| upper | hourly · identified | cat\_direct\_rubert | ₽/ч | 75 | 48 | 101,86 | 75 / 101,86 / 93,99 | 206,95 | 5,3% | оценён |
| upper | hourly · identified | cat\_direct\_e5 | ₽/ч | 75 | 48 | 89,61 | 75 / 89,61 / 93,99 | 192,64 | 10,7% | оценён |
| upper | hourly · identified | cat\_direct\_tfidf | ₽/ч | 75 | 48 | 76,51 | 75 / 76,51 / 93,99 | 154,91 | 37,3% | оценён |
| upper | hourly · identified | auto\_direct\_raw\_LightGBM | ₽/ч | 75 | 48 | 83,47 | 75 / 83,47 / 93,99 | 174,85 | 53,3% | оценён |
| upper | hourly · identified | auto\_direct\_raw\_RandomForest | ₽/ч | 75 | 48 | 80,48 | 75 / 80,48 / 93,99 | 177,23 | 52,0% | оценён |
| upper | hourly · identified | auto\_direct\_raw\_ExtraTrees | ₽/ч | 75 | 48 | 82,85 | 75 / 82,85 / 93,99 | 183,85 | 52,0% | оценён |
| upper | hourly · identified | auto\_direct\_raw\_WeightedEnsemble | ₽/ч | 75 | 48 | 77,78 | 75 / 77,78 / 93,99 | 168,81 | 56,0% | оценён |
| upper | hourly · identified | xgboost\_quantile | ₽/ч | 75 | 48 | 89,02 | 75 / 89,02 / 93,99 | 207,85 | 18,7% | оценён |
| upper | hourly · identified | blend\_0\_0.25 | ₽/ч | 75 | 48 | 85,77 | 75 / 85,77 / 93,99 | 198,60 | 29,3% | оценён |
| upper | hourly · identified | blend\_0\_0.5 | ₽/ч | 75 | 48 | 82,23 | 75 / 82,23 / 93,99 | 187,87 | 26,7% | оценён |
| upper | hourly · identified | blend\_0\_0.75 | ₽/ч | 75 | 48 | 80,36 | 75 / 80,36 / 93,99 | 178,43 | 17,3% | оценён |
| upper | hourly · identified | blend\_1\_0.25 | ₽/ч | 75 | 48 | 73,48 | 75 / 73,48 / 93,99 | 166,99 | 49,3% | оценён |
| upper | hourly · identified | blend\_1\_0.5 | ₽/ч | 75 | 48 | 71,69 | 75 / 71,69 / 93,99 | 165,21 | 49,3% | оценён |
| upper | hourly · identified | blend\_1\_0.75 | ₽/ч | 75 | 48 | 73,74 | 75 / 73,74 / 93,99 | 166,50 | 20,0% | оценён |
| upper | hourly · identified | blend\_2\_0.25 | ₽/ч | 75 | 48 | 80,68 | 75 / 80,68 / 93,99 | 171,94 | 44,0% | оценён |
| upper | hourly · identified | blend\_2\_0.5 | ₽/ч | 75 | 48 | 77,48 | 75 / 77,48 / 93,99 | 168,48 | 38,7% | оценён |
| upper | hourly · identified | blend\_2\_0.75 | ₽/ч | 75 | 48 | 77,11 | 75 / 77,11 / 93,99 | 167,96 | 16,0% | оценён |
| upper | hourly · identified | blend\_3\_0.25 | ₽/ч | 75 | 48 | 76,09 | 75 / 76,09 / 93,99 | 175,72 | 48,0% | оценён |
| upper | hourly · identified | blend\_3\_0.5 | ₽/ч | 75 | 48 | 77,94 | 75 / 77,94 / 93,99 | 183,02 | 30,7% | оценён |
| upper | hourly · identified | blend\_3\_0.75 | ₽/ч | 75 | 48 | 82,76 | 75 / 82,76 / 93,99 | 194,84 | 30,7% | оценён |
| upper | hourly · identified | blend\_4\_0.25 | ₽/ч | 75 | 48 | 83,34 | 75 / 83,34 / 93,99 | 182,62 | 49,3% | оценён |
| upper | hourly · identified | blend\_4\_0.5 | ₽/ч | 75 | 48 | 83,71 | 75 / 83,71 / 93,99 | 189,38 | 26,7% | оценён |
| upper | hourly · identified | blend\_4\_0.75 | ₽/ч | 75 | 48 | 86,34 | 75 / 86,34 / 93,99 | 198,32 | 29,3% | оценён |
| upper | hourly · identified | blend\_5\_0.25 | ₽/ч | 75 | 48 | 80,02 | 75 / 80,02 / 93,99 | 172,42 | 45,3% | оценён |
| upper | hourly · identified | blend\_5\_0.5 | ₽/ч | 75 | 48 | 77,26 | 75 / 77,26 / 93,99 | 169,48 | 45,3% | оценён |
| upper | hourly · identified | blend\_5\_0.75 | ₽/ч | 75 | 48 | 76,45 | 75 / 76,45 / 93,99 | 168,26 | 48,0% | оценён |
| upper | hourly · identified | baseline | ₽/ч | 75 | 48 | 93,99 | 75 / 93,99 / 93,99 | 196,61 | 8,0% | оценён |
| upper | hourly · identified | selected\_raw | ₽/ч | 75 | 48 | 81,23 | 75 / 81,23 / 93,99 | 177,32 | 17,3% | оценён |
| upper | hourly · identified | selected | ₽/ч | 75 | 48 | 75,25 | 75 / 75,25 / 93,99 | 170,20 | 28,0% | оценён |
| upper | hourly · identified | cat\_selected | ₽/ч | 75 | 48 | 79,24 | 75 / 79,24 / 93,99 | 169,95 | 17,3% | оценён |
| upper | hourly · identified | auto\_selected | ₽/ч | 75 | 48 | 77,78 | 75 / 77,78 / 93,99 | 168,81 | 56,0% | оценён |
| point | paired\_shift · identified | empirical\_global | ₽/ч | 716 | 447 | 55,80 | 716 / 55,80 / 43,09 | 122,87 | 55,0% | оценён |
| point | paired\_shift · identified | empirical\_segments | ₽/ч | 716 | 447 | 54,19 | 716 / 54,19 / 43,09 | 119,24 | 45,4% | оценён |
| point | paired\_shift · identified | fixed\_direct\_structured | ₽/ч | 716 | 447 | 47,77 | 716 / 47,77 / 43,09 | 108,30 | 39,9% | оценён |
| point | paired\_shift · identified | fixed\_direct\_conditions | ₽/ч | 716 | 447 | 45,79 | 716 / 45,79 / 43,09 | 102,57 | 38,3% | оценён |
| point | paired\_shift · identified | fixed\_shift\_conditions | ₽/ч | 716 | 447 | 43,10 | 716 / 43,10 / 43,09 | 95,37 | 40,4% | оценён |
| point | paired\_shift · identified | fixed\_shift\_weighted\_conditions | ₽/ч | 716 | 447 | 43,24 | 716 / 43,24 / 43,09 | 95,05 | 41,6% | оценён |
| point | paired\_shift · identified | cat\_shift\_conditions | ₽/ч | 716 | 447 | 43,54 | 716 / 43,54 / 43,09 | 96,96 | 37,6% | оценён |
| point | paired\_shift · identified | cat\_shift\_weighted\_conditions | ₽/ч | 716 | 447 | 42,75 | 716 / 42,75 / 43,09 | 94,89 | 42,7% | оценён |
| point | paired\_shift · identified | cat\_direct\_conditions | ₽/ч | 716 | 447 | 47,81 | 716 / 47,81 / 43,09 | 107,13 | 32,8% | оценён |
| point | paired\_shift · identified | cat\_shift\_tfidf | ₽/ч | 716 | 447 | 44,09 | 716 / 44,09 / 43,09 | 96,88 | 30,2% | оценён |
| point | paired\_shift · identified | cat\_shift\_weighted\_tfidf | ₽/ч | 716 | 447 | 43,06 | 716 / 43,06 / 43,09 | 94,57 | 31,7% | оценён |
| point | paired\_shift · identified | cat\_direct\_tfidf | ₽/ч | 716 | 447 | 47,78 | 716 / 47,78 / 43,09 | 106,79 | 39,0% | оценён |
| point | paired\_shift · identified | auto\_direct\_raw\_LightGBM | ₽/ч | 716 | 447 | 49,37 | 716 / 49,37 / 43,09 | 112,49 | 44,8% | оценён |
| point | paired\_shift · identified | auto\_direct\_raw\_RandomForest | ₽/ч | 716 | 447 | 48,07 | 716 / 48,07 / 43,09 | 109,13 | 55,0% | оценён |
| point | paired\_shift · identified | auto\_direct\_raw\_ExtraTrees | ₽/ч | 716 | 447 | 49,25 | 716 / 49,25 / 43,09 | 112,40 | 53,8% | оценён |
| point | paired\_shift · identified | auto\_direct\_raw\_WeightedEnsemble | ₽/ч | 716 | 447 | 47,69 | 716 / 47,69 / 43,09 | 109,03 | 51,8% | оценён |
| point | paired\_shift · identified | auto\_direct\_log\_LightGBM | ₽/ч | 716 | 447 | 49,18 | 716 / 49,18 / 43,09 | 112,44 | 46,4% | оценён |
| point | paired\_shift · identified | auto\_direct\_log\_RandomForest | ₽/ч | 716 | 447 | 47,38 | 716 / 47,38 / 43,09 | 107,73 | 54,3% | оценён |
| point | paired\_shift · identified | auto\_direct\_log\_ExtraTrees | ₽/ч | 716 | 447 | 49,15 | 716 / 49,15 / 43,09 | 112,26 | 53,6% | оценён |
| point | paired\_shift · identified | auto\_direct\_log\_WeightedEnsemble | ₽/ч | 716 | 447 | 47,59 | 716 / 47,59 / 43,09 | 109,28 | 50,1% | оценён |
| point | paired\_shift · identified | auto\_shift\_raw\_LightGBM | ₽/ч | 716 | 447 | 46,29 | 716 / 46,29 / 43,09 | 104,36 | 48,7% | оценён |
| point | paired\_shift · identified | auto\_shift\_raw\_RandomForest | ₽/ч | 716 | 447 | 45,45 | 716 / 45,45 / 43,09 | 101,31 | 54,3% | оценён |
| point | paired\_shift · identified | auto\_shift\_raw\_ExtraTrees | ₽/ч | 716 | 447 | 47,50 | 716 / 47,50 / 43,09 | 106,35 | 53,4% | оценён |
| point | paired\_shift · identified | auto\_shift\_raw\_WeightedEnsemble | ₽/ч | 716 | 447 | 44,90 | 716 / 44,90 / 43,09 | 101,37 | 53,1% | оценён |
| point | paired\_shift · identified | auto\_shift\_log\_LightGBM | ₽/ч | 716 | 447 | 45,89 | 716 / 45,89 / 43,09 | 103,98 | 45,3% | оценён |
| point | paired\_shift · identified | auto\_shift\_log\_RandomForest | ₽/ч | 716 | 447 | 44,70 | 716 / 44,70 / 43,09 | 99,47 | 55,7% | оценён |
| point | paired\_shift · identified | auto\_shift\_log\_ExtraTrees | ₽/ч | 716 | 447 | 47,19 | 716 / 47,19 / 43,09 | 105,60 | 54,9% | оценён |
| point | paired\_shift · identified | auto\_shift\_log\_WeightedEnsemble | ₽/ч | 716 | 447 | 44,44 | 716 / 44,44 / 43,09 | 100,44 | 53,1% | оценён |
| point | paired\_shift · identified | blend\_0\_0.25 | ₽/ч | 716 | 447 | 43,85 | 716 / 43,85 / 43,09 | 98,05 | 51,1% | оценён |
| point | paired\_shift · identified | blend\_0\_0.5 | ₽/ч | 716 | 447 | 43,08 | 716 / 43,08 / 43,09 | 95,86 | 47,5% | оценён |
| point | paired\_shift · identified | blend\_0\_0.75 | ₽/ч | 716 | 447 | 43,17 | 716 / 43,17 / 43,09 | 95,55 | 42,7% | оценён |
| point | paired\_shift · identified | blend\_1\_0.25 | ₽/ч | 716 | 447 | 49,00 | 716 / 49,00 / 43,09 | 107,46 | 47,8% | оценён |
| point | paired\_shift · identified | blend\_1\_0.5 | ₽/ч | 716 | 447 | 44,78 | 716 / 44,78 / 43,09 | 98,28 | 46,5% | оценён |
| point | paired\_shift · identified | blend\_1\_0.75 | ₽/ч | 716 | 447 | 43,07 | 716 / 43,07 / 43,09 | 94,83 | 43,2% | оценён |
| point | paired\_shift · identified | blend\_2\_0.25 | ₽/ч | 716 | 447 | 50,26 | 716 / 50,26 / 43,09 | 111,31 | 50,6% | оценён |
| point | paired\_shift · identified | blend\_2\_0.5 | ₽/ч | 716 | 447 | 46,89 | 716 / 46,89 / 43,09 | 104,34 | 53,5% | оценён |
| point | paired\_shift · identified | blend\_2\_0.75 | ₽/ч | 716 | 447 | 45,07 | 716 / 45,07 / 43,09 | 100,88 | 54,2% | оценён |
| point | paired\_shift · identified | baseline | ₽/ч | 716 | 447 | 43,09 | 716 / 43,09 / 43,09 | 95,78 | 42,6% | оценён |
| point | paired\_shift · identified | selected\_raw | ₽/ч | 716 | 447 | 43,53 | 716 / 43,53 / 43,09 | 95,84 | 40,9% | оценён |
| point | paired\_shift · identified | selected | ₽/ч | 716 | 447 | 43,81 | 716 / 43,81 / 43,09 | 96,42 | 36,6% | оценён |
| point | paired\_shift · identified | cat\_selected | ₽/ч | 716 | 447 | 44,19 | 716 / 44,19 / 43,09 | 97,29 | 37,2% | оценён |
| point | paired\_shift · identified | auto\_selected | ₽/ч | 716 | 447 | 45,26 | 716 / 45,26 / 43,09 | 101,80 | 53,4% | оценён |
| point | paired\_shift · identified | shift\_selected | ₽/ч | 716 | 447 | 44,19 | 716 / 44,19 / 43,09 | 97,29 | 37,2% | оценён |

[group_audit.json](2026-12-02_salary_hourly_reliability/group_audit.json) · [experiment_table.csv](2026-12-02_salary_hourly_reliability/experiment_table.csv) · [held_fold_metrics.csv](2026-12-02_salary_hourly_reliability/held_fold_metrics.csv) · [range_hours_sensitivity.csv](2026-12-02_salary_hourly_reliability/range_hours_sensitivity.csv) · [paired_comparison.csv](2026-12-02_salary_hourly_reliability/paired_comparison.csv) · [model_trials.csv](2026-12-02_salary_hourly_reliability/model_trials.csv) · [selection.csv](2026-12-02_salary_hourly_reliability/selection.csv) · [availability.csv](2026-12-02_salary_hourly_reliability/availability.csv) · [normalization_audit.csv](2026-12-02_salary_hourly_reliability/normalization_audit.csv) · [label_recheck.csv](2026-12-02_salary_hourly_reliability/label_recheck.csv) · [invariance.csv](2026-12-02_salary_hourly_reliability/invariance.csv) · [combinations_invariance.csv](2026-12-02_salary_hourly_reliability/combinations_invariance.csv)

</details>

<a name="results-2026-12-02_salary_hourly_baseline"></a>
<details>
<summary>Воспроизведение нового почасового бейзлайна</summary>

| Задача | Срез | Вариант | Единица | Вакансии | Работодатели | Pinball ↓ | Общие ID / Pinball модели / ориентир | MAE ↓ | Покрытие P25–P75 | Статус |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| point\_\_hour | identified | selected\_raw | ₽/ч | 793 | 498 | 48,91 | 793 / 48,91 / 53,20 | — | — | оценён |

[manifest.json](../models/2026-12-02_salary_hourly_baseline/manifest.json)

</details>

## Архивные исследования

- [2026-11-18_salary_routing](2026-11-18_salary_routing/experiment.json)
- [2026-11-18_salary_hourly](2026-11-18_salary_hourly/experiment.json)
- [2026-11-18_priority_salary_gold](2026-11-18_priority_salary_gold/experiment.json)
- [2026-11-05_083314_tfidf_catboost_quantile](2026-11-05_083314_tfidf_catboost_quantile/experiment.json)
