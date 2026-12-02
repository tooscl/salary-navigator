"""Reproduce the held-out comparisons shown in the main experiment table."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import math

if __package__:
    from .experiment_results import BASELINE, EXPANDED, HOURLY, LEAKAGE, PERIOD_LABELS, RELIABILITY
    from .experiment_results import SERIES, SPECIALISTS, START, TEXT, number, read_json, read_rows
else:
    from experiment_results import BASELINE, EXPANDED, HOURLY, LEAKAGE, PERIOD_LABELS, RELIABILITY
    from experiment_results import SERIES, SPECIALISTS, START, TEXT, number, read_json, read_rows


QUANTILES = ((25, .25), (50, .50), (75, .75))
POINT = "Точечная оценка"
KINDS = {"point": POINT, "lower": "Нижняя граница", "upper": "Верхняя граница",
         "lower_endpoint": "Нижняя граница", "upper_endpoint": "Верхняя граница"}
HOURLY_SCOPES = {
    "identified": "Удержанные работодатели",
    "native_hour": "Исходно почасовая ставка",
    "no_detected_amount": "Сумма в тексте не обнаружена",
    "cashier": "Кассиры",
    "cashier_spb": "Кассиры Санкт-Петербурга",
    "unambiguous_schedule": "Однозначная длительность",
    "independent_exact_shift": "Точные часы из карточки",
    "card_range_midpoint": "Середина диапазона часов",
    "published_exact": "Точная сумма",
    "published_closed_range": "Середина диапазона суммы",
}


@dataclass(frozen=True)
class Comparison:
    experiment: str
    artifact: str
    task: str
    description: str
    before: float
    after: float
    vacancies: int
    available: int
    unit: str
    metric: str = "pinball"


def task_name(task):
    kind, period = task.split("__", 1)
    return KINDS[kind], PERIOD_LABELS[period]


def vacancy(row):
    return row["source"], row["id"]


def forecasts(row, pattern):
    cols = [row[pattern.format(percent)] for percent, _ in QUANTILES]
    return tuple(map(float, cols)) if all(value != "" for value in cols) else ()


def pinball(actual, values):
    losses = []
    for prediction, (_, quantile) in zip(values, QUANTILES):
        error = actual - prediction
        losses.append(max(quantile * error, (quantile - 1) * error))
    return sum(losses) / len(losses)


def score_pairs(pairs, label, reference, candidate):
    old_error = new_error = weight_sum = 0.
    matched = set()
    for old, new in pairs:
        old_q = forecasts(old, reference)
        new_q = forecasts(new, candidate)
        if not old_q or not new_q:
            continue
        actual = float(old[label])
        weight = float(old.get("weight", 1.))
        if actual != float(new[label]) or weight != float(new.get("weight", 1.)):
            raise ValueError(f"Different labels or scenario weights for {vacancy(old)}")
        if not all(map(math.isfinite, (actual, weight, *old_q, *new_q))) or weight <= 0:
            raise ValueError(f"Invalid paired forecast for {vacancy(old)}")
        old_error += weight * pinball(actual, old_q)
        new_error += weight * pinball(actual, new_q)
        weight_sum += weight
        matched.add(vacancy(old))
    if not matched:
        raise ValueError("No matching held-out forecasts")
    return old_error / weight_sum, new_error / weight_sum, len(matched)


def indexed(rows):
    index = {}
    for row in rows:
        key = (*vacancy(row), row.get("scenario"), row.get("fold"))
        if key in index:
            raise ValueError(f"Duplicate forecast key {key}")
        index[key] = row
    return index


def compare_wide(directory):
    recipes = [
        (START, "predictions.csv", "salary_target", "baseline_p{}", "pred_p{}",
         "Эмпирические квартили → квантильная модель"),
        (EXPANDED, "predictions.csv", "target_value", "baseline_p{}", "recommended_p{}",
         "Эмпирический ориентир → вариант, выбранный на валидации"),
        (TEXT, "test_predictions.csv", "target_value", "v2_p{}", "selected_p{}",
         "Рекомендованная v2 → CatBoost с подбором текстовых признаков"),
        (SPECIALISTS, "test_predictions.csv", "target_value", "previous_tuned_catboost_P{}", "",
         "Предыдущий CatBoost → "),
    ]
    for name, file, label, reference, candidate, description in recipes:
        path = directory / name / file
        if not path.is_file():
            continue
        chosen = read_json(path.parent / "experiment.json")["tasks"] if name == SPECIALISTS else {}
        tasks = defaultdict(list)
        for row in read_rows(path):
            if row["split"] == "test":
                tasks[row.get("task", "point__shift")].append(row)
        for task, rows in sorted(tasks.items()):
            index = indexed(rows)
            kind, unit = task_name(task)
            model = chosen[task]["selected"] if chosen else ""
            pattern = f"{model}_P{{}}" if chosen else candidate
            before, after, count = score_pairs(((row, row) for row in index.values()), label, reference, pattern)
            yield Comparison(name, f"{name}/{file}", f"{kind}, {unit}", description + model,
                             before, after, count, len(index), unit)


def compare_candidates(reference, candidate):
    first, second = indexed(reference), indexed(candidate)
    keys = sorted(first.keys() & second.keys())
    return score_pairs(((first[key], second[key]) for key in keys), "target_value", "p{}", "p{}")


def compare_leakage(directory):
    folder = directory / LEAKAGE
    file = folder / "test_predictions.csv"
    if not file.is_file():
        return
    chosen = read_json(folder / "experiment.json")["tasks"]
    lookup = defaultdict(list)
    for row in read_rows(file):
        if row["split"] == "test":
            lookup[row["task"], row["candidate"]].append(row)
    for task, settings in sorted(chosen.items()):
        model = settings["selected_autogluon"]
        first = lookup[task, "previous_selected"]
        second = lookup[task, model]
        before, after, count = compare_candidates(first, second)
        kind, unit = task_name(task)
        yield Comparison(LEAKAGE, f"{LEAKAGE}/{file.name}", f"{kind}, {unit}",
                         f"Предыдущий выбранный вариант → AutoGluon {model}",
                         before, after, count, len(first), unit)


def compare_classification(sources):
    for source in sources:
        if source.file == f"{START}/metrics.json":
            reference = "train_majority"
            candidates = ("learned_model", "predicted_quantile_rule")
        elif source.experiment == EXPANDED and source.category == "classification":
            reference = "majority"
            candidates = ("random_forest", "predicted_quantile_rule")
        else:
            continue
        tests = defaultdict(dict)
        for row in source.rows:
            if row["split"] == "test" and "macro_f1" in row:
                tests[row["task"]][row["model"]] = row
        for task, results in sorted(tests.items()):
            if reference not in results:
                continue
            base = results[reference]
            for name in candidates:
                other = results.get(name)
                if other is None or other["n"] != base["n"]:
                    continue
                label = "Трёхклассовая оценка"
                if task != "three_class":
                    label += f", {task_name(task)[1]}"
                yield Comparison(source.experiment, source.file, label, f"{reference} → {name}",
                                 base["macro_f1"], other["macro_f1"], base["n"], base["n"], "", "Macro-F1")


def compare_hourly(directory):
    folder = directory / HOURLY
    file = folder / "predictions_oof.csv"
    if not file.is_file():
        return
    choices = [
        ("full", "empirical_segments", "selected_by_validation", "Эмпирические квартили → выбор на validation"),
        ("paired_shift", "paired_cat_hour", "paired_cat_shift_divide", "CatBoost за час → за смену с пересчётом"),
        ("paired_shift", "paired_cat_hour", "paired_cat_shift_inverse_hours", "CatBoost за час → за смену с весом 1/часы"),
        ("paired_shift", "paired_auto_hour", "paired_auto_shift_divide", "AutoGluon за час → за смену с пересчётом"),
    ]
    models = {model for _, base, candidate, _ in choices for model in (base, candidate)}
    cohorts = defaultdict(set)
    for row in read_rows(folder / "hourly_scenarios.csv"):
        cohorts["full", row["kind"]].add(vacancy(row))
        if row["is_shift"] == "True":
            cohorts["paired_shift", row["kind"]].add(vacancy(row))
    lookup = defaultdict(list)
    for row in read_rows(file):
        if row["candidate"] in models:
            lookup[row["sample"], row["kind"], row["candidate"]].append(row)
    for sample, base, candidate, description in choices:
        for kind in ("point", "lower", "upper"):
            first, second = lookup[sample, kind, base], lookup[sample, kind, candidate]
            if not first or not second:
                continue
            before, after, count = compare_candidates(first, second)
            scope = "Сменные" if sample == "paired_shift" else "Все почасовые"
            yield Comparison(HOURLY, f"{HOURLY}/{file.name}", f"{KINDS[kind]}, {scope.lower()}",
                             description, before, after, count, len(cohorts[sample, kind]), "₽/ч")
    wide = folder / "wide_shift_predictions.csv"
    if wide.is_file():
        rows = read_rows(wide)
        first = [row for row in rows if row["candidate"] == "matched_shift_card_fixed"]
        second = [row for row in rows if row["candidate"] == "expanded_shift_card_fixed"]
        before, after, count = compare_candidates(first, second)
        yield Comparison(HOURLY, f"{HOURLY}/{wide.name}", "Точечная оценка, сменные",
                         "Узкое → расширенное обучение сменного CatBoost",
                         before, after, count, len({vacancy(row) for row in first}), "₽/ч")
    native = folder / "native_hour_matched.csv"
    if native.is_file():
        rows = {row["candidate"]: row for row in read_rows(native)}
        first, second = rows["autogluon_native_only"], rows["autogluon_conditions"]
        count = int(first["n_vacancies"])
        if count != int(second["n_vacancies"]):
            raise ValueError("Different native test sizes in the paired report")
        yield Comparison(HOURLY, f"{HOURLY}/{native.name}", "Исходно почасовые, один фолд",
                         "AutoGluon только на исходно почасовых → на смешанных метках",
                         float(first["pinball"]), float(second["pinball"]), count, count, "₽/ч")


def compare_reliability(sources):
    file = f"{RELIABILITY}/paired_comparison.csv"
    reports = next((source.rows for source in sources if source.file == file), [])
    metrics = next((source.rows for source in sources if source.file == f"{RELIABILITY}/experiment_table.csv"), [])
    available = {(row["track"], row["kind"], row["scope"]): int(row["n_eligible_vacancies"]) for row in metrics}
    kinds = {"point": 0, "lower": 1, "upper": 2}
    for row in sorted(reports, key=lambda row: (row["track"] != "hourly", row["scope"] != "identified",
                                               kinds[row["kind"]])):
        scope, kind, track = row["scope"], row["kind"], row["track"]
        if scope != "identified" and (row["candidate"], row["comparator"]) != ("selected", "baseline"):
            continue
        label = f"{KINDS[kind]}, {HOURLY_SCOPES[scope].lower()}"
        if track == "paired_shift":
            label += ", сменные с независимыми часами"
        yield Comparison(RELIABILITY, file, label, f"{row['comparator']} → {row['candidate']}",
                         float(row["comparator_pinball"]), float(row["pinball"]), int(row["n_vacancies"]),
                         available[track, kind, scope], "₽/ч")
    baseline = next((source for source in sources if source.experiment == BASELINE), None)
    if baseline:
        row = baseline.rows[0]
        yield Comparison(BASELINE, baseline.file, "Точечная оценка, удержанные работодатели",
                         "Воспроизведение теста. Сильнейший простой ориентир → ансамбль до калибровки",
                         row["baseline_pinball"], row["pinball"], row["n_vacancies"], row["n_vacancies"], "₽/ч")


def render_comparisons(directory, sources, text_cell):
    pairs = [*compare_wide(directory), *compare_leakage(directory), *compare_hourly(directory),
             *compare_reliability(sources), *compare_classification(sources)]
    rank = {name: index for index, name in enumerate(reversed(SERIES))}
    for name, group in groupby(sorted(pairs, key=lambda pair: rank[pair.experiment]), key=lambda pair: pair.experiment):
        title, path = SERIES[name]
        manifest = path if path.startswith("../") else f"{name}/{path}"
        identifier = f'<a name="run-{name}"></a>[{name}]({manifest})'
        for pair in group:
            counts = f"{number(pair.vacancies, 0)}/{number(pair.available, 0)}"
            package = f"[Пакет](../models/{BASELINE})" if name == BASELINE else "—"
            description = pair.description
            pair_pinball = "—"
            if pair.metric == "pinball":
                pair_pinball = f"{number(pair.before)} → {number(pair.after)} {pair.unit}"
            else:
                description += f". {pair.metric} {number(pair.before, 3)} → {number(pair.after, 3)}"
            yield "| " + " | ".join([
                identifier, text_cell(pair.task), f"{text_cell(description)}. [Данные]({pair.artifact})",
                pair_pinball, "—", counts, "—", "—", package, "—",
            ]) + " |"
            identifier = f"[{title}](#run-{name})"
