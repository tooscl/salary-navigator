"""Verify the completed study and write its experiment passport and report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.benchmark_month_hour_hybrid import dump, sha
from utils.month_hour_features import OUTPUT, ROOT


def load(folder, file, **options):
    return pd.read_csv(folder / file, dtype={"id": str, "source": str}, low_memory=False, **options)


def number(value, digits=2):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def n(value):
    return number(value, 0)


def percent(value):
    return f"{number(100 * value)}%" if pd.notna(value) else "—"


def unique_row(frame, **selectors):
    mask = pd.Series(True, index=frame.index)
    for column, value in selectors.items():
        mask &= frame[column].eq(value)
    rows = frame.loc[mask]
    if len(rows) > 1:
        raise ValueError(f"Ambiguous report row: {selectors}")
    return rows.iloc[0] if len(rows) else None


def comparison(table, track, model, base="baseline", scope="all"):
    return unique_row(table, track=track, candidate=model, comparator=base, scope=scope, status="complete")


def pair_line(title, row):
    if row is None:
        return f"| {title} | — | — | — | — | — | — |"
    change = f"{number(row.comparator_pinball)} → {number(row.pinball)}"
    span = f"[{number(row.ci_low)}, {number(row.ci_high)}]" if pd.notna(row.ci_low) else "—"
    return (f"| {title} | {n(row.n_vacancies)} / {n(row.n_employers)} | {change} | {number(row.delta)} | "
            f"{percent(row.relative_gain)} | {span} | {percent(row.comparator_coverage)} → {percent(row.coverage)} |")


def exact_primary(folder, pairs):
    keys, quantiles = ["source", "id", "scenario"], ["p25", "p50", "p75"]
    name = ["baseline", "direct_monthly", "selected_raw", "selected_calibrated"]
    prediction = load(folder, "predictions_oof.csv.gz", usecols=[*keys, *quantiles, "track", "model", "target_value",
                                                               "weight", "confirmed", "employer", "group"])
    monthly = prediction.loc[prediction.track.eq("monthly") & prediction.model.isin(name) & prediction.target_value.gt(0)]
    baseline = monthly.loc[monthly.model.eq("baseline")].set_index(keys)
    alpha = np.array([.25, .50, .75])
    all_scores = {}
    for model in name:
        rows = monthly.loc[monthly.model.eq(model)].set_index(keys)
        if len(rows) != 7456 or not rows.index.is_unique or not baseline.index.equals(rows.index) or not rows.weight.eq(1).all():
            raise ValueError(f"Wrong primary OOF support for {model}")
        residual = rows.target_value.to_numpy()[:, None] - rows[quantiles].to_numpy()
        pinball = np.maximum(alpha * residual, (alpha - 1) * residual).mean(axis=0)
        abs_error = np.abs(residual[:, 1])
        metrics = dict(zip(["pinball_p25", "pinball_p50", "pinball_p75"], pinball))
        metrics.update(pinball=pinball.mean(), mae=abs_error.mean(), mape=(abs_error / rows.target_value).mean(),
                       coverage=((residual[:, 0] >= 0) & (residual[:, 2] <= 0)).mean(), width=(rows.p75 - rows.p25).mean())
        score = comparison(pairs, "monthly", "selected_raw" if model == "baseline" else model)
        prefix = "comparator_" if model == "baseline" else ""
        if score is None or any(not np.isclose(value, score[prefix + metric], rtol=0, atol=1e-5)
                                for metric, value in metrics.items()):
            raise ValueError(f"Published metrics differ from independent OOF calculation for {model}")
        all_scores[model] = score
    return all_scores, monthly


def write_mape_sensitivity(folder, monthly):
    results = []
    for model, rows in monthly.groupby("model"):
        low_amount = rows.target_value.lt(1000)
        confirmed = rows.confirmed.astype(str).str.lower().eq("true")
        cohorts = {"all": rows, "below_1000": rows.loc[low_amount], "at_least_1000": rows.loc[~low_amount],
                   "confirmed": rows.loc[confirmed], "assumed": rows.loc[~confirmed]}
        total_ape = ((rows.target_value - rows.p50).abs() / rows.target_value).sum()
        for scope, part in cohorts.items():
            ape = (part.target_value - part.p50).abs() / part.target_value
            results.append({"model": model, "diagnostic_slice": scope, "n_vacancies": len(part),
                            "n_employers": part.employer.nunique(), "n_groups": part.group.nunique(),
                            "mape": ape.mean(), "median_ape": ape.median(), "share_of_total_ape": ape.sum() / total_ape})
    summary = pd.DataFrame(results)
    summary.to_csv(folder / "monthly_mape_sensitivity.csv", index=False, lineterminator="\n", float_format="%.10g")
    return summary


def technical_results(folder, manifest):
    work = ROOT / "work/salary_month_hour_study"
    original = work / "structural_smoke/fold_2"
    verified = work / "structural_verified/fold_2"
    if not ((original / "trials.csv").is_file() and (verified / "fold_complete.json").is_file()):
        return
    before = load(original, "trials.csv")
    after = load(verified, "trials.csv").iloc[len(before):]
    attempts = pd.concat([before.assign(technical_run="strict_smoke"), after.assign(technical_run="verified_smoke")])
    attempts.to_csv(folder / "technical_trials.csv.gz", compression={"method": "gzip", "mtime": 0},
                    index=False, lineterminator="\n")
    stamp = json.loads((verified / "fold_complete.json").read_text(encoding="utf-8"))
    test = load(verified, "invariance.csv")
    log = (work / "smoke.stderr.log").read_text(encoding="utf-8", errors="replace")
    error = next((line for line in log.splitlines() if line.startswith("ValueError: Salary substitution")), "")
    stages = [{"run": "strict_smoke", "fold": 2, "status": "stopped", "reason": error,
               "forecast_evaluation": "excluded", "journal_rows": len(before)},
              {"run": "verified_smoke", "fold": 2, "status": "complete", "reason": "Projection roundoff audit",
               "forecast_evaluation": "excluded", "invariance_checks": len(test), "journal_rows": len(after),
               "wall_seconds": stamp["wall_seconds"], "cpu_seconds": stamp["cpu_seconds"]}]
    if manifest["configuration"].get("reused_search"):
        log = (work / "training.stderr.log").read_text(encoding="utf-8", errors="replace")
        terminal_error = next((line for line in reversed(log.splitlines()) if "Error:" in line), "")
        stages.append({"run": "initial_training", "status": "stopped", "reason": terminal_error,
                       "forecast_evaluation": "searched configurations refit in verified run"})
    log = (work / "recovery.stderr.log").read_text(encoding="utf-8", errors="replace") if (work / "recovery.stderr.log").is_file() else ""
    replay_error = next((line for line in log.splitlines() if line.startswith("ValueError: Replay differs")), "")
    if replay_error:
        stages.append({"run": "replay_two_threads", "status": "stopped", "reason": replay_error,
                       "forecast_evaluation": "stable after restoring training thread count"})
    pd.DataFrame(stages).to_csv(folder / "technical_runs.csv", index=False, lineterminator="\n")


def report(folder, pairs, trials, scores, sensitivity):
    primary = scores["selected_raw"]
    calibrated = scores["selected_calibrated"]
    headings = ["| Сравнение | Вакансии / работодатели | Pinball ↓ | Δ | Отн. снижение | 95% ДИ Δ | Покрытие |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    categories = [
        ("Рабочая месячная задача, ₽/месяц", "monthly", "selected_raw", "baseline", "all"),
        ("Рабочий месяц с калибровкой, ₽/месяц", "monthly", "selected_calibrated", "baseline", "all"),
        ("Прямой месячный ансамбль, ₽/месяц", "monthly", "direct_monthly", "baseline", "all"),
        ("Гибрид против прямого ансамбля с одинаковой калибровкой, ₽/месяц", "monthly", "selected_calibrated", "direct_monthly_calibrated", "all"),
        ("Подтверждённый месяц, ₽/месяц", "monthly", "selected_raw", "baseline", "confirmed"),
        ("Подтверждённый месяц с калибровкой, ₽/месяц", "monthly", "selected_calibrated", "baseline", "confirmed"),
        ("Прямой прогноз подтверждённого месяца, ₽/месяц", "monthly", "direct_monthly", "baseline", "confirmed"),
        ("Одинаковая калибровка на подтверждённых месяцах, ₽/месяц", "monthly", "selected_calibrated", "direct_monthly_calibrated", "confirmed"),
        ("Месяц по допущению, ₽/месяц", "monthly", "selected_raw", "baseline", "assumed"),
        ("Рабочий месяц против переобученного логарифмического M5", "monthly", "selected_raw", "refit_monthly_log_m5", "all"),
        ("Рабочий месяц с калибровкой против M5", "monthly", "selected_calibrated", "refit_monthly_log_m5", "all"),
        ("Резерв с пересчётом против прямого месяца, ₽/месяц", "monthly", "hybrid_with_month_fallback", "direct_monthly", "all"),
        ("Резерв с полным часовым пересчётом, ₽/месяц", "monthly", "hour_to_month_fallback", "direct_monthly", "all"),
        ("Парный час, прямой час против месяца, ₽/ч", "paired_hour", "direct_hour_same_train", "direct_month_same_train", "all"),
        ("Парный месяц, прямой час против месяца, ₽/месяц", "paired_month", "direct_hour_same_train", "direct_month_same_train", "all"),
        ("Парный час, смесь против месячного с полной выборки, ₽/ч", "paired_hour", "hybrid_selected", "direct_month_full_train", "all"),
        ("Парный месяц, смесь против месячного с полной выборки, ₽/месяц", "paired_month", "hybrid_selected", "direct_month_full_train", "all"),
        ("Парный час, смесь 50/50 против месячного с полной выборки, ₽/ч", "paired_hour", "hybrid_equal", "direct_month_full_train", "all"),
        ("Парный месяц, смесь 50/50 против месячного с полной выборки, ₽/месяц", "paired_month", "hybrid_equal", "direct_month_full_train", "all"),
        ("Парный час, фиксированный CatBoost", "paired_hour", "fixed_conditions_month_to_hour", "fixed_conditions", "all"),
        ("Парный месяц, фиксированный CatBoost", "paired_month", "fixed_conditions_hour_to_month", "fixed_conditions", "all"),
        ("Исторические почасовые метки, ₽/ч", "hourly", "selected_raw", "baseline", "all"),
        ("Исторические почасовые, архивный повтор, ₽/ч", "hourly", "selected_raw", "archived_hourly_refit", "all"),
    ]
    ablations = [
        ("Поиск CatBoost на карточке", "monthly", "optuna_structured", "fixed_structured"),
        ("Поиск CatBoost на условиях", "monthly", "optuna_conditions", "fixed_conditions"),
        ("Лучший текстовый блок", "monthly", "catboost_text_selected", "catboost_card_conditions"),
        ("AutoGluon", "monthly", "autogluon_selected", "catboost_selected"),
        ("LightGBM", "monthly", "lightgbm_quantile", "catboost_selected"),
        ("Вероятностный PyTorch", "monthly", "torch_lognormal", "catboost_selected"),
        ("Обучение только на подтверждениях", "monthly", "month_confirmed_only", "catboost_selected"),
        ("Снижение веса условных месячных меток", "monthly", "best_assumed_weight", "catboost_selected"),
        ("Использование границ как мягких ограничений", "monthly", "best_interval_constraint", "catboost_selected"),
        ("Отдельные модели по режиму работы", "monthly", "best_mode_experts", "catboost_selected"),
        ("Отдельные модели по профессии", "monthly", "best_profession_experts", "catboost_selected"),
        ("Смесь моделей одной цели", "monthly", "best_same_target_blend", "catboost_selected"),
        ("Усреднение нескольких семян", "monthly", "month_seed_average", "catboost_selected"),
        ("Дополнительные почасовые примеры", "paired_hour", "hour_expansion_only_selected", "catboost_selected"),
        ("Без суммы в тексте против случайной выборки того же размера", "monthly", "train_text_without_amount", "train_size_matched_random"),
        ("За смену с делением, ₽/ч", "hourly", "hour_shift_control_amount", "hour_shift_control_direct"),
        ("За смену с весом 1/часы, ₽/ч", "hourly", "hour_shift_control_inverse_hours", "hour_shift_control_amount"),
    ]
    task = load(folder, "task_coverage.csv")
    policy = load(folder, "policy_coverage.csv")
    replayed = load(folder, "fixed_replay.csv")
    invariance = load(folder, "invariance.csv")
    if not invariance.equal.all():
        raise ValueError("An invariance check failed")
    feature_difference = invariance.loc[invariance.check.eq("features"), "max_delta"].max()
    prediction_difference = invariance.loc[invariance.check.eq("prediction"), "max_delta"].max()
    lock = json.loads((folder / "selection_lock.json").read_text(encoding="utf-8"))
    n_search = int(trials.stage.isin(["optuna_screen", "optuna_deepen"]).sum())
    small_amount = unique_row(sensitivity, model="selected_calibrated", diagnostic_slice="below_1000")
    practical = unique_row(sensitivity, model="selected_raw", diagnostic_slice="at_least_1000")
    practical_cal = unique_row(sensitivity, model="selected_calibrated", diagnostic_slice="at_least_1000")
    practical_base = unique_row(sensitivity, model="baseline", diagnostic_slice="at_least_1000")
    hourly_equal = comparison(pairs, "paired_hour", "hybrid_equal", "direct_month_full_train")
    monthly_equal = comparison(pairs, "paired_month", "hybrid_equal", "direct_month_full_train")
    direct = scores["direct_monthly"]
    matched_calibration = comparison(pairs, "monthly", "selected_calibrated", "direct_monthly_calibrated")
    updated_comparison = []
    if matched_calibration is not None:
        updated_comparison = [
            f"При одинаковой процедуре калибровки pinball прямого ансамбля составляет {number(matched_calibration.comparator_pinball)} ₽/месяц. Гибрид выигрывает {number(-matched_calibration.delta)} ₽/месяц ({percent(matched_calibration.relative_gain)}). 95%-й интервал разницы лежит от {number(matched_calibration.ci_low)} до {number(matched_calibration.ci_high)} ₽/месяц. Это дополнительное сравнение на том же отложенном наборе. Калибровочные поправки для обеих моделей рассчитаны на отдельных группах. [Поправки прямого ансамбля](direct_monthly_calibration_fits.csv)", "",
        ]
    lines = ["# Зарплата за месяц, за час и прогноз с пересчётом", "", "## Вывод", "",
             f"Месячный исследовательский бейзлайн — калиброванный гибрид с прямым месячным прогнозом для карточек без подходящего графика. Его pinball на общей выборке минимален среди проверенных вариантов и составляет {number(calibrated.pinball)} ₽/месяц, снижение на {percent(calibrated.relative_gain)} к фиксированному CatBoost. Прямой ансамбль служит контролем вклада пересчёта по часам. До калибровки его pinball {number(direct.pinball)} ₽/месяц, разница с гибридом {percent(1 - primary.pinball / direct.pinball)}. Доверительный интервал этой разницы охватывает ноль.", "",
             *updated_comparison,
             f"На 1 309 карточках с сопоставимым графиком смесь 50/50 дала {number(hourly_equal.pinball)} ₽/ч и {number(monthly_equal.pinball)} ₽/месяц. Это на {percent(hourly_equal.relative_gain)} и {percent(monthly_equal.relative_gain)} ниже пересчёта прямого месячного ансамбля с расширенной выборки. Сравнение относится к ставке, рассчитанной по графику. Для исходных и надёжно пересчитанных почасовых меток минимальная ошибка на 807 ID у переобучённого архивного ансамбля.", "",
             "## Что сравнивали", "",
             "Рабочий месячный набор содержит 21 244 вакансии. У 1 832 период подтверждён, у 19 412 действует месячное допущение. Главный критерий — средний pinball P25/P50/P75 в ₽/месяц на 7 456 точечных суммах на руки. Среди них 574 точные суммы и 6 882 середины закрытых вилок. У 338 месячный период подтверждён, у 7 118 действует месячное допущение. Три карантинные строки входят в карту охвата, а их зарплатная метка исключена из оценки.", "",
             "Парный срез охватывает 1 309 вакансий. Независимые поля графика задают месячный эквивалент по повторяющейся неделе или циклу. Для 71 вакансии подтверждён месячный период. Истинная почасовая ставка в этих карточках отдельно не заявлена. Поэтому обе шкалы на парном срезе измеряют прогноз на одном опубликованном факте с пересчётом по графику.", "",
             "## Как проверяли", "",
             "Единое разбиение работает для всех месячных, часовых и сменных задач. Работодатели, перепубликации и близкие шаблоны удерживаются общей группой. У каждого фолда отдельно обучающие группы, группы подбора и калибровки. Отложенные прогнозы сформированы после фиксации конфигураций. Проверка нового календарного периода остаётся открытой. Последний снимок относится к 17 ноября 2026 года.", "",
             f"В {n(len(invariance))} проверках подмены очищенный текст, входы карточки и исходные векторы проверены на равенство. Максимальная разница после обучаемой проекции {feature_difference:.2g}, максимальная разница прогнозов {prediction_difference:.2g} в исходных единицах. Правила пересчёта используют независимо заполненный график. В AutoGluon сценарии свёрнуты до одной взвешенной суммы на вакансию из-за поддержки весов у квантильных лесов. Метрики всех моделей посчитаны на полных исходных сценариях с суммарным весом 1 на вакансию.", "",
             f"В основном поиске зарегистрировано {n(n_search)} попыток Optuna. PyTorch обучает параметры условного нормального распределения логарифма суммы. Квантили возвращаются в рубли после экспоненты. [Реализация Normal в PyTorch](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributions/normal.py)", "",
             "## Что получилось", "", *headings,
             *[pair_line(title, comparison(pairs, track, model, base, scope))
               for title, track, model, base, scope in categories], "",
             "Δ — pinball модели минус pinball ориентира. Парный интервал получен на 3 000 бутстрэп-выборках групп. Интервал покрытия P25–P75 сравнивается с номинальными 50%.", "",
             "Логарифмический M5 переобучен на той же рабочей цели на руки с очищенными признаками. Деревья использовали исходный рецепт и выбор числа итераций на групповой валидации. Прежняя задача M5 предсказывала нормализованную сумму до налогов, её опубликованная ошибка измерялась на логарифмах.", "",
             "Варианты прямого месячного ансамбля выбирались по внутренней групповой валидации. В первом фолде сработала смесь CatBoost с символьным TF-IDF и моделями по режиму с ансамблем AutoGluon. Во втором выбрана смесь CatBoost с TF-IDF и RuBERT со специалистами по профессиям и вероятностной моделью PyTorch. В третьем выбран CatBoost с компактным E5 и моделями по профессиям. Почасовая доля в широкой смеси составила 60%, 70% и 75% соответственно. Каждый из трёх квантилей смешивался в одной шкале оплаты.", "",
             "| Фолд | Месячная политика | Простой месячный ориентир | Выбор для парного ₽/месяц | Выбор для парного ₽/ч |",
             "| ---: | --- | --- | --- | --- |",
             *[f"| {fold['fold']} | `{fold['tracks']['monthly']['winner']}` | `{fold['tracks']['monthly']['baseline']}` | "
               f"`{fold['tracks']['paired_month']['winner']}` | `{fold['tracks']['paired_hour']['winner']}` |" for fold in lock], "",
             "| Основная месячная метрика | Ориентир | До калибровки | После калибровки |",
             "| --- | ---: | ---: | ---: |"]
    for label, key, formatter in (("Средний pinball, ₽/месяц", "pinball", number),
                                  ("Pinball P25, ₽/месяц", "pinball_p25", number),
                                  ("Pinball P50, ₽/месяц", "pinball_p50", number),
                                  ("Pinball P75, ₽/месяц", "pinball_p75", number),
                                  ("MAE P50, ₽/месяц", "mae", number), ("MAPE P50", "mape", percent),
                                  ("Медианная абсолютная ошибка P50, ₽/месяц", "medae", number),
                                  ("Покрытие P25–P75", "coverage", percent),
                                  ("Расстояние покрытия до 50%", "coverage_deviation", percent),
                                  ("Ширина P25–P75, ₽/месяц", "width", number)):
        lines.append(f"| {label} | {formatter(primary[f'comparator_{key}'])} | {formatter(primary[key])} | {formatter(calibrated[key])} |")
    lines.extend(["", f"{n(small_amount.n_vacancies)} положительных меток ниже 1 000 ₽/месяц дают {percent(small_amount.share_of_total_ape)} суммы относительных ошибок калиброванного гибрида. На диагностическом срезе из {n(practical.n_vacancies)} фактов от 1 000 ₽ MAPE простого ориентира, гибрида до и после калибровки составляет {percent(practical_base.mape)}, {percent(practical.mape)} и {percent(practical_cal.mape)}. Основной pinball и выбор модели рассчитаны на закреплённых 7 456 ID. [Разбор MAPE](monthly_mape_sensitivity.csv)", "",
                  "В карточке продавца 7348725499 поле зарплаты содержит 60–80 ₽, а описание указывает 60 000–80 000 ₽. Обе границы согласуются по масштабу, период суммы остаётся месячным допущением. У водителя 8512563425 в поле зарплаты стоит 1 ₽ без подтверждения периода. У дизайнера 8589585841 отдельно записана текстовая вилка 75 000–100 000 ₽ в месяц при 75–100 ₽ в карточке. Из-за расхождения его метку отправили на сверку и исключили из обучения и оценки. [Разбор карточки дизайнера](../../../Analytics/salary_period_recovery_20261203/README.md)", "",
                  "### Вклад отдельных изменений", "", *headings,
                  *[pair_line(title, comparison(pairs, track, model, base)) for title, track, model, base in ablations], "",
                  "Разложение сравнивает модели на одних и тех же ID. Для веса 1/часы сохранена проверка с одними признаками и исходной шкалой. Все сценарии вакансии в сумме имеют вес 1.", "",
                  "### Срезы месячного решения", "", *headings])
    for title, scope in (("Известный работодатель", "identified"), ("Кассиры", "cashier"), ("Вахта", "rotation"),
                         ("Удалённая работа", "remote"), ("Частичная занятость", "part_time"),
                         ("В тексте не обнаружена сумма", "no_salary_text"), ("В описании другая ставка", "different_pay_quote")):
        lines.append(pair_line(title, comparison(pairs, "monthly", "selected_raw", scope=scope)))
    lines.extend(["", "### Смесь на общем срезе графиков, ₽/ч", "", *headings])
    for title, scope in (("Подтверждённый месяц", "confirmed"), ("Месяц по допущению", "assumed"),
                         ("Фиксированные часы", "hours_exact"), ("Диапазон часов", "hours_range"),
                         ("Кассиры", "cashier"), ("Сумма в тексте не обнаружена", "no_salary_text")):
        lines.append(pair_line(title, comparison(pairs, "paired_hour", "hybrid_selected", "direct_month_full_train", scope)))
    lines.extend(["", "## Каков охват всех задач", "",
                  "| Задача | Вакансии с разметкой / все | Прогнозов / все |",
                  "| --- | ---: | ---: |"])
    for row in task.itertuples():
        lines.append(f"| {row.track} | {n(row.n_eligible_vacancies)} / {n(row.n_vacancies)} | "
                     f"{n(row.n_forecast_vacancies)} / {n(row.n_vacancies)} |")
    lines.extend(["", "| Политика | Точечные через пересчёт или смесь | Точечный прямой | Точечный резерв | Прочие задачи прямым прогнозом | Всего |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in policy.itertuples():
        lines.append(f"| {row.policy} | {n(row.net_point_converted_or_hybrid)} | {n(row.net_point_direct)} | {n(row.net_point_fallback)} | "
                     f"{n(row.other_monthly_tasks_direct)} | {n(row.n_forecast_vacancies)} / {n(row.n_monthly_working_vacancies)} |")
    lines.extend(["", "Рабочая месячная точка, час, опубликованные границы и налоговые базы имеют собственные знаменатели. "
                  "Оценки этих задач приведены в их единицах. Группа одного работодателя и шаблона содержит 324 из 349 точечных сумм до налогов и 58 из 63 верхних границ. Оценки этих срезов чувствительны к одному компоненту.", "",
                  "## Как воспроизвести результат", "",
                  f"Повторено {n(len(replayed))} сочетаний фолда, цели и модели по сохранённым пакетам. Максимальное расхождение {replayed.max_absolute_delta.max():.2g} в исходной единице. Условия и опорные конфигурации записаны в паспорте. Контрольные замеры подгонки лежат в таблице refit.", "",
                  "[Паспорт](experiment.json) · [Все метрики](metrics.csv) · [Парные сравнения](paired_comparisons.csv) · [Gold](metrics_gold.csv) · [Карта пригодности каждой вакансии](vacancy_eligibility.csv.gz) · [Сценарии часов](range_endpoint_metrics.csv) · [Все попытки](trials.csv) · [Прогнозы OOF](predictions_oof.csv.gz) · [Выполненный ноутбук](../../07_salary_month_hour_hybrid.ipynb)", ""])
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def finalize(folder):
    pairs = load(folder, "paired_comparisons.csv")
    trials = load(folder, "trials.csv")
    scores, monthly = exact_primary(folder, pairs)
    primary = scores["selected_raw"]
    sensitivity = write_mape_sensitivity(folder, monthly)
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "training_manifest.json").read_text(encoding="utf-8"))
    technical_results(folder, manifest)
    report(folder, pairs, trials, scores, sensitivity)
    assets = {path.name: sha(path) for path in sorted(folder.iterdir()) if path.is_file() and path.name != "experiment.json"}
    filename = ROOT / "ML/07_salary_month_hour_hybrid.ipynb"
    evidence = {"experiment_id": folder.name, "experiment_kind": "month_hour_hybrid", "protocol": "protocol.json",
                "primary": {"n_vacancies": int(primary.n_vacancies), "n_employers": int(primary.n_employers),
                            "n_groups": int(primary.n_groups), "baseline": float(primary.comparator_pinball),
                            "pinball": float(primary.pinball), "delta": float(primary.delta),
                            "ci95": [float(primary.ci_low), float(primary.ci_high)]},
                "satellite_populations": protocol["monthly_tasks"], "pair_support": protocol["pair_support"],
                "fresh_snapshot": protocol["fresh_snapshot"], "training_manifest": "training_manifest.json",
                "monthly_research_baseline": "selected_calibrated",
                "evaluation_code_sha256": {name: sha(ROOT / name) for name in (
                    "utils/benchmark_month_hour_hybrid.py", "utils/summarize_month_hour_hybrid.py",
                    "utils/validate_month_hour_hybrid.py", "utils/finalize_month_hour_hybrid.py")},
                "trial_status": trials.status.value_counts().to_dict(), "artifacts_sha256": assets,
                "commands": ["python -m utils.prepare_month_hour_hybrid", "python -m utils.month_hour_features",
                             "python -m utils.benchmark_month_hour_hybrid pilot",
                             "python -m utils.benchmark_month_hour_hybrid run --workers 3 --threads 3",
                             "python -m utils.validate_month_hour_hybrid archive",
                             "python -m utils.validate_month_hour_hybrid shift_controls",
                             "python -m utils.validate_month_hour_hybrid monthly_controls --threads 1",
                             "python -m utils.validate_month_hour_hybrid components",
                             "python -m utils.validate_month_hour_hybrid hours",
                             "python -m utils.benchmark_month_hour_hybrid replay",
                             "python -m utils.summarize_month_hour_hybrid",
                             "python -m utils.finalize_month_hour_hybrid", "python ML/update_experiment_index.py"]}
    if prior := manifest["configuration"].get("reused_search"):
        evidence["commands"].insert(4, "python -m utils.benchmark_month_hour_hybrid run --workers 3 --threads 3 "
                                   f"--reuse-search {prior['directory']} --work "
                                   f"{Path(manifest['local_packages']).as_posix()}")
    if (folder / "direct_monthly_calibration_fits.csv").is_file():
        index = evidence["commands"].index("python -m utils.validate_month_hour_hybrid components")
        evidence["commands"].insert(index, "python -m utils.validate_month_hour_hybrid direct_monthly_calibration")
    if filename.exists():
        evidence["notebook"] = {"path": filename.relative_to(ROOT).as_posix(), "sha256": sha(filename)}
    dump(folder / "experiment.json", evidence)
    print(json.dumps({"primary": evidence["primary"], "trial_status": evidence["trial_status"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    finalize(parser.parse_args().output)
