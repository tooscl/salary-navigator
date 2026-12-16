# Аналитика зарплат

[Итоги и карта исследований](../RESEARCH_MAP.md) · [Инструкция по запуску](GUIDE.md) · [Классификатор зарплат](../finally/README.md)

Для знакомства с результатами достаточно открыть отчёты в таблице. Начните с периода оплаты, затем проверьте, какие вакансии можно сравнивать. Для каждой группы важно сохранить единицу оплаты, налоговую базу и дату среза.

## Где искать выводы

| Задача | Результаты | Как получены |
|---|---|---|
| Понять состав выгрузки | [Описание данных](../Data/dataset/README.md) | [Загрузка первой выгрузки](00_load_data.ipynb) · [Проверка полей](segment_data_quality.ipynb) |
| Выбрать сопоставимые вакансии | [Рейтинг и условия отбора](salary_segment_results/README.md) · [15 приоритетных ячеек](salary_segment_results/priority_segment_passports.md) | [Отбор сегментов](salary_segment_suitability_final.ipynb) · [Построение паспортов](build_priority_segment_passports.py) |
| Проверить распределения и подгруппы | [Проверка связей χ²](salary_segment_results/priority_salary_chi_square.md) · [План добора](salary_segment_results/priority_salary_formats_and_collection.md) | [Распределения зарплат](salary_segment_normality.ipynb) · [Инфополя](info_fields_normality.ipynb) |
| Восстановить период оплаты | [Связь суммы с текстом](salary_period_recovery_20261203/README.md) · [Проверка месячного допущения](salary_month_assumption_20261203/README.md) | [Извлечение периода](recover_salary_periods.py) · [Аудит](audit_assumed_salary_month.py) |
| Привести суммы к общей шкале | [Правила V1](salary_normalization_v1.ipynb) · [Контракт для ML](salary_segment_results/ml_salary_contract.json) | [Общие функции](../utils/salary_normalization.py) |
| Оценить вахту | [Пилот на 76 объявлениях](vahta_audit_20261117/README.md) → [Обзор 7 189 объявлений](vahta_readiness_20261117/README.md) → [Проверка ставок](vahta_extraction_20261123/TEAM_SUMMARY.md) | [Методика и входы](vahta_extraction_20261123/README.md) · [Проверка таблиц](vahta_extraction_20261123/validate_artifacts.py) |
| Разобрать удалёнку | [Роли и география](remote/remote_roles.ipynb) · [Разметка операторов](remote/operators_markup.xlsx) · [Влияние крупнейшего работодателя](remote/employer_sensitivity.csv) | В таблице сравнения 458 вакансий. У 38 категория меняется после исключения крупнейшего работодателя. |
| Извлечь признаки вахты и удалёнки | [Примеры и проверка правил](vahta_remote_feature_extraction.ipynb) | [Модуль извлечения](vahta_remote_features.py) |

## Что передаём в ML

[Журнал экспериментов](../ML/experiments/README.md) содержит сравнения моделей. [Пакет для определения статуса](../finally/README.md) принимает уже подготовленную месячную сумму на руки. В раннем исследовании V1 используется эквивалент до налога. Перед запуском проверьте шкалу.

## Ранние исследования

[Обзор сегментации](exploration/segment_overview.ipynb) и [выбор сегмента для обучения](exploration/training_segments.ipynb) сохраняют исходную логику поиска. При повторном запуске на текущей выгрузке числа могут отличаться от сохранённых выводов.
