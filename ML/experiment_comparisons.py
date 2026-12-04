"""Reproduce the held-out comparisons shown in the main experiment table."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
from itertools import groupby
import json
import math

if __package__:
    from .experiment_gold import Gold, scenario, vacancy
    from .experiment_results import BASELINE, EXPANDED, HOURLY, LEAKAGE, MONTH_M4, PERIOD_LABELS, RELIABILITY
    from .experiment_results import SERIES, SPECIALISTS, START, TEXT, number, read_json, read_rows
else:
    from experiment_gold import Gold, scenario, vacancy
    from experiment_results import BASELINE, EXPANDED, HOURLY, LEAKAGE, MONTH_M4, PERIOD_LABELS, RELIABILITY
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
    gold: tuple[float, float, int] | None = None
    package: str = ""
    reference: str = ""
    timing_source: str = ""
    wall_seconds: tuple[float | None, float | None] = (None, None)
    cpu_seconds: tuple[float | None, float | None] = (None, None)


def task_name(task):
    kind, period = task.split("__", 1)
    return KINDS[kind], PERIOD_LABELS[period]


def forecasts(row, pattern):
    cols = [row[pattern.format(percent)] for percent, _ in QUANTILES]
    return tuple(map(float, cols)) if all(value != "" for value in cols) else ()


def pinball(actual, values):
    losses = []
    for prediction, (_, quantile) in zip(values, QUANTILES):
        error = actual - prediction
        losses.append(max(quantile * error, (quantile - 1) * error))
    return sum(losses) / len(losses)


def score_pairs(pairs, label, reference, candidate, scales=None):
    old_error = new_error = weight_sum = 0.
    matched = set()
    for old, new in pairs:
        scale = 1. if scales is None else scales.get(scenario(old))
        if scale is None:
            continue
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
        old_error += weight * pinball(actual, old_q) / scale
        new_error += weight * pinball(actual, new_q) / scale
        weight_sum += weight
        matched.add(vacancy(old))
    if not matched:
        if scales is not None:
            return None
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


def compare_wide(directory, gold):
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
            scales = gold.published(rows, task, label)
            subset = score_pairs(((row, row) for row in rows), label, reference, pattern, scales)
            timing = f"{TEXT}/trials.jsonl" if name == TEXT else f"{SPECIALISTS}/model_trials.csv" if name == SPECIALISTS else ""
            artifact = f"{name}/{file}"
            archived = {TEXT: f"{EXPANDED}/predictions.csv", SPECIALISTS: f"{TEXT}/test_predictions.csv"}
            yield Comparison(name, artifact, f"{kind}, {unit}", description + model,
                             before, after, count, len(index), unit, gold=subset, reference=archived.get(name, artifact),
                             timing_source=timing)


def compare_candidates(reference, candidate, scales=None):
    first, second = indexed(reference), indexed(candidate)
    keys = sorted(first.keys() & second.keys())
    return score_pairs(((first[key], second[key]) for key in keys), "target_value", "p{}", "p{}", scales)


def compare_leakage(directory, gold):
    folder = directory / LEAKAGE
    file = folder / "test_predictions.csv"
    if not file.is_file():
        return
    chosen = read_json(folder / "experiment.json")["tasks"]
    lookup = defaultdict(list)
    for row in read_rows(file):
        if row["split"] == "test":
            lookup[row["task"], row["candidate"]].append(row)
    timing = f"{LEAKAGE}/experiment_table.csv"
    times = {(row["task"], row["candidate"]): float(row["fit_seconds"]) for row in read_rows(directory / timing)
             if row["fit_seconds"] and float(row["fit_seconds"]) > 0 and row["status"] == "evaluated"}
    for task, settings in sorted(chosen.items()):
        model = settings["selected_autogluon"]
        first = lookup[task, "previous_selected"]
        second = lookup[task, model]
        before, after, count = compare_candidates(first, second)
        subset = compare_candidates(first, second, gold.published(first, task, "target_value"))
        kind, unit = task_name(task)
        yield Comparison(LEAKAGE, f"{LEAKAGE}/{file.name}", f"{kind}, {unit}",
                         f"Предыдущий выбранный вариант → AutoGluon {model}",
                         before, after, count, len(first), unit, gold=subset,
                         reference=f"{SPECIALISTS}/test_predictions.csv", timing_source=timing,
                         wall_seconds=(times.get((task, "previous_selected")), times.get((task, model))))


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
                                 base["macro_f1"], other["macro_f1"], base["n"], base["n"], "", "Macro-F1",
                                 reference=source.file)


def compare_hourly(directory, gold):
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
    models.update(("autogluon_native_only", "autogluon_conditions"))
    cohorts = defaultdict(set)
    scenarios = read_rows(folder / "hourly_scenarios.csv")
    scales = gold.hourly(scenarios)
    for row in scenarios:
        cohorts["full", row["kind"]].add(vacancy(row))
        if row["is_shift"] == "True":
            cohorts["paired_shift", row["kind"]].add(vacancy(row))
    lookup = defaultdict(list)
    for row in read_rows(file):
        if row["candidate"] in models:
            lookup[row["sample"], row["kind"], row["candidate"]].append(row)
    timing = f"{HOURLY}/model_trials.csv"
    times = defaultdict(dict)
    for row in read_rows(directory / timing):
        if row["fit_seconds"] and float(row["fit_seconds"]) > 0 and row["status"] == "evaluated":
            key = row["sample"], row["kind"], row["candidate"]
            times[key][row["fold"]] = float(row["fit_seconds"])
    for sample, base, candidate, description in choices:
        for kind in ("point", "lower", "upper"):
            first, second = lookup[sample, kind, base], lookup[sample, kind, candidate]
            if not first or not second:
                continue
            before, after, count = compare_candidates(first, second)
            subset = compare_candidates(first, second, scales)
            folds = {row["fold"] for row in first} & {row["fold"] for row in second}
            pair_times = tuple(sum(times[sample, kind, model][fold] for fold in sorted(folds))
                               if folds and folds <= times[sample, kind, model].keys() else None
                               for model in (base, candidate))
            scope = "Сменные" if sample == "paired_shift" else "Все почасовые"
            yield Comparison(HOURLY, f"{HOURLY}/{file.name}", f"{KINDS[kind]}, {scope.lower()}",
                             description, before, after, count, len(cohorts[sample, kind]), "₽/ч", gold=subset,
                             reference=f"{HOURLY}/{file.name}", timing_source=timing, wall_seconds=pair_times)
    wide = folder / "wide_shift_predictions.csv"
    if wide.is_file():
        rows = read_rows(wide)
        first = [row for row in rows if row["candidate"] == "matched_shift_card_fixed"]
        second = [row for row in rows if row["candidate"] == "expanded_shift_card_fixed"]
        before, after, count = compare_candidates(first, second)
        subset = compare_candidates(first, second, scales)
        yield Comparison(HOURLY, f"{HOURLY}/{wide.name}", "Точечная оценка, сменные",
                         "Узкое → расширенное обучение сменного CatBoost",
                         before, after, count, len({vacancy(row) for row in first}), "₽/ч", gold=subset,
                         reference=f"{HOURLY}/{wide.name}")
    native = folder / "native_hour_matched.csv"
    if native.is_file():
        rows = {row["candidate"]: row for row in read_rows(native)}
        first, second = rows["autogluon_native_only"], rows["autogluon_conditions"]
        count = int(first["n_vacancies"])
        if count != int(second["n_vacancies"]):
            raise ValueError("Different native test sizes in the paired report")
        base_rows = lookup["native", "point", "autogluon_native_only"]
        second_rows = lookup["full", "point", "autogluon_conditions"]
        subset = None
        if base_rows and second_rows:
            reproduced = compare_candidates(base_rows, second_rows)
            expected = (float(first["pinball"]), float(second["pinball"]), count)
            if all(math.isclose(left, right, rel_tol=1e-8) for left, right in zip(reproduced, expected)):
                subset = compare_candidates(base_rows, second_rows, scales)
        yield Comparison(HOURLY, f"{HOURLY}/{native.name}", "Исходно почасовые, один фолд",
                         "AutoGluon только на исходно почасовых → на смешанных метках",
                         float(first["pinball"]), float(second["pinball"]), count, count, "₽/ч", gold=subset,
                         reference=f"{HOURLY}/{native.name}")


def strict_measurements(directory):
    log = directory / RELIABILITY / "model_trials.csv"
    selection = directory / RELIABILITY / "selection.csv"
    trials = defaultdict(list)
    chosen = {}
    if log.is_file() and selection.is_file():
        for row in read_rows(log):
            if row["cohort_version"] == "strict" and row["status"] == "complete":
                trials[row["track"], row["kind"], row["fold"], row["candidate"]].append(row)
        for row in read_rows(selection):
            key = row["track"], row["kind"], row["fold"], row["candidate"]
            chosen[key] = row["selected_model"], json.loads(row["parameters"])
    return trials, chosen


def strict_wall(pair, candidate, trials, choices):
    stages = {"baseline", "portfolio", "optuna_screen", "optuna_deepen", "train_ablation",
              "reliability_weights", "alternative"}
    measurements = []
    for fold in ("0", "1", "2"):
        key = pair["track"], pair["kind"], fold
        model, params = choices.get((*key, candidate), (candidate, None))
        logs = trials[(*key, model)]
        if params is None:
            params = next((json.loads(row["parameters"]) for row in logs if row["stage"] == "optuna_best"), None)
        times = [float(row["fit_seconds"]) for row in logs
                 if row["stage"] in stages and row["fit_seconds"] and float(row["fit_seconds"]) > 0
                 and (params is None or params == json.loads(row["parameters"]))]
        if len(times) == 1:
            measurements.extend(times)
    return sum(measurements) if len(measurements) == 3 else None


def strict_gold(directory, gold):
    folder = directory / RELIABILITY
    labels = folder / "hourly_scenarios.csv"
    predictions = folder / "predictions_oof.csv.gz"
    lookup = defaultdict(list)
    if not labels.is_file() or not predictions.is_file():
        return lookup, {}
    rows = read_rows(labels)
    scales = gold.hourly(rows)
    if scales:
        with gzip.open(predictions, "rt", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["kind"] == "point" and row["employer"] and scenario(row) in scales:
                    lookup[row["track"], row["candidate"]].append(row)
    return lookup, {scope: gold.scope(rows, scales, scope) for scope in HOURLY_SCOPES}


def compare_reliability(directory, sources, gold):
    file = f"{RELIABILITY}/paired_comparison.csv"
    reports = next((source.rows for source in sources if source.file == file), [])
    metrics = next((source.rows for source in sources if source.file == f"{RELIABILITY}/experiment_table.csv"), [])
    available = {(row["track"], row["kind"], row["scope"]): int(row["n_eligible_vacancies"]) for row in metrics}
    forecasts, scales = strict_gold(directory, gold)
    trials, choices = strict_measurements(directory)
    replay_gold = None
    package = f"../models/{BASELINE}"
    timing = f"{RELIABILITY}/model_trials.csv"
    kinds = {"point": 0, "lower": 1, "upper": 2}
    for row in sorted(reports, key=lambda row: (row["track"] != "hourly", row["scope"] != "identified",
                                               kinds[row["kind"]])):
        scope, kind, track = row["scope"], row["kind"], row["track"]
        if scope != "identified" and (row["candidate"], row["comparator"]) != ("selected", "baseline"):
            continue
        label = f"{KINDS[kind]}, {HOURLY_SCOPES[scope].lower()}"
        if track == "paired_shift":
            label += ", сменные с независимыми часами"
        base, candidate = row["comparator"], row["candidate"]
        subset = None
        if kind == "point" and scales.get(scope):
            subset = compare_candidates(forecasts[track, base], forecasts[track, candidate], scales[scope])
        packaged = track == "hourly" and kind == "point" and "selected_raw" in (base, candidate)
        if packaged and scope == "identified" and (base, candidate) == ("baseline", "selected_raw"):
            replay_gold = subset
        yield Comparison(RELIABILITY, file, label, f"{row['comparator']} → {row['candidate']}",
                         float(row["comparator_pinball"]), float(row["pinball"]), int(row["n_vacancies"]),
                         available[track, kind, scope], "₽/ч", gold=subset, package=package if packaged else "",
                         reference=package if packaged and base == "selected_raw" else f"{RELIABILITY}/predictions_oof.csv.gz",
                         timing_source=timing,
                         wall_seconds=tuple(strict_wall(row, model, trials, choices) for model in (base, candidate)))
    baseline = next((source for source in sources if source.experiment == BASELINE), None)
    if baseline:
        row = baseline.rows[0]
        timing = f"{package}/refit_timing.json"
        report = directory / timing
        totals = read_json(report)["totals"] if report.is_file() else {}
        wall = tuple(totals.get(side, {}).get("wall_seconds") for side in ("reference", "candidate"))
        cpu = tuple(totals.get(side, {}).get("process_cpu_seconds") for side in ("reference", "candidate"))
        yield Comparison(BASELINE, baseline.file, "Точечная оценка, удержанные работодатели",
                         "Воспроизведение теста. Сильнейший простой ориентир → ансамбль до калибровки",
                         row["baseline_pinball"], row["pinball"], row["n_vacancies"], row["n_vacancies"], "₽/ч",
                         gold=replay_gold, package=package, reference=f"{RELIABILITY}/predictions_oof.csv.gz",
                         timing_source=timing if totals else "", wall_seconds=wall, cpu_seconds=cpu)


def render_time(values, source="", label="Замеры"):
    value = " / ".join(number(seconds, 1) for seconds in values) if any(x is not None for x in values) else "—"
    return f"{value} · [{label}]({source})" if source else value


def compare_monthly_m4(directory):
    path = directory / MONTH_M4 / "metrics.csv"
    if not path.is_file():
        return []
    scores = {row["model"]: row for row in read_rows(path) if row["scope"] == "all_7300"}
    baseline, candidate = scores["global_mape_scale"], scores["m4_net_mape_scaled"]
    n = int(candidate["n_vacancies"])
    if n != 7300 or n != int(baseline["n_vacancies"]):
        raise ValueError("Expected the paired 7,300-vacancy monthly test")
    description = f"MAPE {number(baseline['mape_pct'])}% → {number(candidate['mape_pct'])}%"
    return [Comparison(MONTH_M4, f"{MONTH_M4}/README.md", "Месяц на руки · гибрид → M4 с поправкой под MAPE",
                       description, float(baseline["pinball_rub"]), float(candidate["pinball_rub"]),
                       n, n, "₽/месяц", reference="2026-12-04_salary_workload_mape/hybrid_calibration/predictions.csv.gz")]


def render_comparisons(directory, sources, text_cell):
    gold = Gold(directory)
    pairs = [*compare_wide(directory, gold), *compare_leakage(directory, gold), *compare_hourly(directory, gold),
             *compare_reliability(directory, sources, gold), *compare_classification(sources),
             *compare_monthly_m4(directory)]
    rank = {name: index for index, name in enumerate(reversed(SERIES))}
    for name, group in groupby(sorted(pairs, key=lambda pair: rank[pair.experiment]), key=lambda pair: pair.experiment):
        title, path = SERIES[name]
        manifest = path if path.startswith("../") else f"{name}/{path}"
        identifier = f'<a name="run-{name}"></a>[{name}]({manifest})'
        for pair in group:
            counts = f"{number(pair.vacancies, 0)}/{number(pair.available, 0)}"
            package = f"[Пакет]({pair.package})" if pair.package else "—"
            reference = f"[Данные ориентира]({pair.reference})" if pair.reference else "—"
            description = pair.description
            pair_pinball = "—"
            gold_cell = "—"
            if pair.gold is not None:
                before, after, count = pair.gold
                gold_cell = f"{number(before, 4)} → {number(after, 4)} · {number(count, 0)} ID"
            if pair.metric == "pinball":
                pair_pinball = f"{number(pair.before)} → {number(pair.after)} {pair.unit}"
            else:
                description += f". {pair.metric} {number(pair.before, 3)} → {number(pair.after, 3)}"
            wall = render_time(pair.wall_seconds, pair.timing_source,
                               label="Повторный замер" if name == BASELINE else "Замеры")
            cpu = render_time(pair.cpu_seconds)
            yield "| " + " | ".join([
                identifier, text_cell(pair.task), f"{text_cell(description)}. [Данные]({pair.artifact})",
                pair_pinball, gold_cell, counts, wall, cpu, package, reference,
            ]) + " |"
            identifier = f"[{title}](#run-{name})"
