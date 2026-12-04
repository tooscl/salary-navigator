"""Collect published evaluation and training results for the ML journal."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import io
import json
from pathlib import Path


START = "salary_start_v1"
EXPANDED = "salary_expanded_v2"
TEXT = "2026-12-02_salary_catboost_text"
SPECIALISTS = "2026-12-02_salary_specialists_automl"
LEAKAGE = "2026-12-02_salary_leakage_automl"
HOURLY = "2026-12-02_salary_hourly_benchmark"
RELIABILITY = "2026-12-02_salary_hourly_reliability"
BASELINE = "2026-12-02_salary_hourly_baseline"
MONTH_HOUR = "2026-12-03_salary_month_hour_hybrid"
MONTH_LABEL_REVIEW = "2026-12-04_salary_month_label_review"
MONTH_DESCRIPTION_REVIEW = "2026-12-04_salary_description_review"
MONTH_TRAINING_SNAPSHOT = "2026-12-04_salary_month_training_snapshot"
MONTH_WORKLOAD = "2026-12-04_salary_workload_mape"
MONTH_M4 = "2026-12-04_salary_m4_monthly_net"
SERIES = {
    START: ("Стартовая регрессия и классификация", "metrics.json"),
    EXPANDED: ("Расширенная выборка v2", "summary.json"),
    TEXT: ("CatBoost с TF-IDF, RuBERT и E5", "experiment.json"),
    SPECIALISTS: ("Сегментные модели и AutoML", "experiment.json"),
    LEAKAGE: ("Аудит утечки и AutoGluon", "experiment.json"),
    HOURLY: ("Почасовые сценарии", "experiment.json"),
    RELIABILITY: ("Почасовые ставки на удержанных работодателях", "experiment.json"),
    BASELINE: ("Воспроизведение нового почасового бейзлайна", f"../models/{BASELINE}/manifest.json"),
    MONTH_HOUR: ("Помесячный, почасовой и гибридный прогноз", "experiment.json"),
    MONTH_LABEL_REVIEW: ("Ручная сверка малых месячных меток", "experiment.json"),
    MONTH_DESCRIPTION_REVIEW: ("Сверка 151 месячной метки по описаниям", "experiment.json"),
    MONTH_TRAINING_SNAPSHOT: ("Повторная оценка месячного обучающего снимка", "experiment.json"),
    MONTH_WORKLOAD: ("Нагрузка из описаний и сравнение по MAPE", "experiment.json"),
    MONTH_M4: ("M4 на месячных метках на руки", "experiment.json"),
}
RESULT_FILES = {
    "metrics": (
        "experiment_table.csv", "metrics.csv", "metrics_folds.csv", "metrics_gold.csv", "v1_metrics.csv",
        "intervals.csv", "quality.csv", "quality_by_unit.csv", "summary.csv", "cell_comparison.csv", "subgroups.csv",
        "salary_form_errors.csv", "metrics_by_segment.csv", "holdout_slices.csv", "held_fold_metrics.csv",
        "range_hours_sensitivity.csv", "native_hour_matched.csv", "wide_shift_comparison.csv", "robustness.csv",
    ),
    "comparison": (
        "paired_comparison.csv", "paired_comparisons.csv", "paired_vs_global.csv", "pay_type_paired.csv", "v1_paired.csv",
        "paired.csv",
    ),
    "training": (
        "model_trials.csv", "catboost_search.csv", "trials.jsonl", "validation_ablation.csv", "lightgbm_pilot.csv",
        "fits.csv", "selection.csv", "task_status.csv", "routing_decisions.csv", "wide_shift_training.csv",
    ),
    "coverage": (
        "availability.csv", "coverage.csv", "coverage_reasons.csv", "hours_support.csv", "normalization_support.csv",
        "median_update_support.csv", "specialist_support.csv", "data_support.csv", "support.csv", "gold_formats.csv",
    ),
    "audit": (
        "leakage_audit.csv", "normalization_audit.csv", "label_recheck.csv", "invariance.csv",
        "combinations_invariance.csv", "feature_importance.csv", "feature_permutation.csv",
    ),
}
PERIOD_LABELS = {
    "shift": "₽/смену", "hour": "₽/ч", "hourly": "₽/ч", "piece": "₽/ед.", "week": "₽/неделю",
    "month": "₽/месяц", "day": "₽/день", "watch": "₽/вахту", "rotation": "₽/вахту",
    "unknown": "₽, период неизвестен", "unspecified": "₽, период неизвестен", "net_month_equiv": "₽/месяц",
}


@dataclass(frozen=True)
class ResultSource:
    experiment: str
    file: str
    category: str
    rows: list[dict]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    stream = gzip.open(path, "rt", encoding="utf-8-sig", newline="") if path.suffix == ".gz" else path.open(
        encoding="utf-8-sig", newline="")
    with stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream if line.strip()]
        return list(csv.DictReader(stream))


def starter_results(record):
    rows = []
    for split, result in record["mandatory"].items():
        for model in ("quantile_model", "train_segment_quantiles"):
            metrics = result[model]
            row = {"task": "point__shift", "split": split, "model": model, "scope": "all", **metrics}
            row.update({f"pinball_p{int(float(q) * 100)}": value for q, value in metrics["pinball"].items()})
            row["mean_pinball"] = sum(metrics["pinball"].values()) / len(metrics["pinball"])
            rows.append(row)
        rows.extend({"task": "point__shift", "split": split, "model": "quantile_model", "scope": "segment", **row}
                    for row in result["by_segment"])
        rows.extend({"task": "three_class", "split": split, "model": model, **metrics}
                    for model, metrics in result["three_class"].items() if isinstance(metrics, dict))
    for split, result in record["optional"].items():
        rows.append({"task": "point__shift", "split": split, "model": "extended_quantiles", "scope": "P10–P90",
                     "pinball_p10": result["extended_quantiles"]["0.1"], "pinball_p90": result["extended_quantiles"]["0.9"],
                     "coverage_p10_p90": result["p10_p90_coverage"], "crossing_rate": result["p10_p90_crossing_rate"]})
        rows.append({"task": "below_p25_binary", "split": split, "model": "binary_classifier",
                     **result["below_p25_binary"]})
    return rows


def routing_results(record):
    for model, run in record["runs"].items():
        for scope, evaluation in run["metrics"].items():
            yield {"model": model, "scope": scope, "split": "test", **evaluation["coverage"], **evaluation["quality"]}
            yield from ({"model": model, "scope": scope, "split": "test", **row}
                        for row in evaluation.get("by_unit_and_tax", []))
    for scope, comparison in (record["comparison"] or {}).items():
        yield {"scope": scope, "split": "test", **comparison}


def passport_sources(folder):
    name = folder.name
    if name == START and (path := folder / "metrics.json").is_file():
        yield ResultSource(name, f"{name}/metrics.json", "metrics", starter_results(read_json(path)))
    if name == EXPANDED and (path := folder / "summary.json").is_file():
        summary = read_json(path)
        yield ResultSource(name, f"{name}/summary.json", "classification", summary["classifier_results"])
        fields = ("input_rows", "numeric_offers", "numeric_coverage", "dispositions", "target_kinds", "point_units")
        yield ResultSource(name, f"{name}/summary.json", "coverage", [{key: summary[key] for key in fields}])
    path = folder / "experiment.json"
    if not path.is_file():
        return
    record = read_json(path)
    if record.get("version") in {2, 3} and "runs" in record:
        yield ResultSource(name, f"{name}/experiment.json", "metrics", list(routing_results(record)))
    if name == TEXT:
        rows = [{"task": task, "status": "skipped"} for task in record.get("unsupported_tasks", [])]
        yield ResultSource(name, f"{name}/experiment.json", "training", rows)
    if name in (SPECIALISTS, LEAKAGE):
        rows = [{"task": task, **result} for task, result in record["tasks"].items()]
        if name == SPECIALISTS:
            rows.extend(dict(result, status="skipped") for result in record.get("skipped", []))
        yield ResultSource(name, f"{name}/experiment.json", "selection", rows)
    if name == RELIABILITY:
        audit = read_json(folder / "group_audit.json")
        yield ResultSource(name, f"{name}/group_audit.json", "audit", [audit])


def collect_sources(directory):
    sources = []
    for folder in sorted(path for path in directory.iterdir() if path.is_dir()):
        name = folder.name
        sources.extend(passport_sources(folder))
        for category, files in RESULT_FILES.items():
            for file in files:
                if name == MONTH_HOUR and file == "paired.csv":
                    continue  # This is the frozen input cohort rather than a table of scores.
                path = folder / file
                if not path.is_file():
                    continue
                rows = read_rows(path)
                result_type = category
                if name == HOURLY and file == "normalization_audit.csv":
                    columns = ("unit", "tax", "shape", "status")
                    counts = Counter(tuple(row[key] for key in columns) for row in rows)
                    rows = [dict(zip(columns, key), n_vacancies=count) for key, count in sorted(counts.items())]
                    result_type = "audit_summary"
                sources.append(ResultSource(name, f"{name}/{file}", result_type, rows))
        if name == MONTH_HOUR:
            study_files = {
                "training": ("trials.csv", "pilot_trials.csv", "refit.csv", "archived_hourly_refit_time.csv",
                             "shift_control_fits.csv", "monthly_control_fits.csv", "direct_monthly_calibration_fits.csv",
                             "technical_trials.csv.gz"),
                "metrics": ("range_endpoint_metrics.csv", "monthly_mape_sensitivity.csv"),
                "coverage": ("task_coverage.csv", "route_coverage.csv", "policy_coverage.csv"),
                "audit": ("fixed_replay.csv", "technical_runs.csv"),
            }
            for category, files in study_files.items():
                for file in files:
                    if (path := folder / file).is_file():
                        sources.append(ResultSource(name, f"{name}/{file}", category, read_rows(path)))
        if name == MONTH_LABEL_REVIEW and (path := folder / "label_review.csv").is_file():
            sources.append(ResultSource(name, f"{name}/label_review.csv", "audit", read_rows(path)))
        if name == MONTH_DESCRIPTION_REVIEW and (path := folder / "audit.csv").is_file():
            sources.append(ResultSource(name, f"{name}/audit.csv", "audit", read_rows(path)))
        if name == MONTH_WORKLOAD:
            path = folder / "trials.csv"
            if path.is_file():
                sources.append(ResultSource(name, f"{name}/trials.csv", "training", read_rows(path)))
            for subdir in ("hybrid_calibration", "point_objective"):
                for file, category in (("metrics.csv", "metrics"), ("paired.csv", "comparison")):
                    path = folder / subdir / file
                    if path.is_file():
                        sources.append(ResultSource(name, f"{name}/{subdir}/{file}", category, read_rows(path)))
            path = folder / "point_objective/validation.csv"
            if path.is_file():
                sources.append(ResultSource(name, f"{name}/point_objective/validation.csv", "training", read_rows(path)))
    manifest = directory.parent / "models" / BASELINE / "manifest.json"
    if manifest.is_file():
        replay = read_json(manifest)["held_fold_replay"]
        rows = [{"task": "point__hour", "model": "selected_raw", "scope": "identified", "split": "held_oof",
                 "n_vacancies": replay["vacancies"], "n_employers": replay["employers"], **replay}]
        sources.append(ResultSource(BASELINE, f"../models/{BASELINE}/manifest.json", "metrics", rows))
    return sources


def salary_unit(source, row):
    if "macro_f1" in row:
        return ""
    if source.experiment in (HOURLY, RELIABILITY, BASELINE, "2026-11-18_salary_hourly"):
        return "₽/ч"
    if source.experiment == MONTH_HOUR and (track := row.get("track")):
        if track in {"monthly", "paired_month", "net_lower", "net_upper"}:
            return "₽/месяц"
        if track.startswith("hourly") or track == "paired_hour":
            return "₽/ч"
        if track.startswith(("gross_", "unknown_")):
            return "₽ за опубликованную сумму"
    task = row.get("task", "")
    if "__" in task:
        return PERIOD_LABELS.get(task.rsplit("__", 1)[1], "₽")
    if period := row.get("metric_unit") or row.get("unit"):
        return PERIOD_LABELS.get(period, "")
    return "₽" if "pinball_rub" in row else ""


def render_csv(sources):
    lead = ("experiment", "result_type", "source_file", "source_row", "salary_unit")
    preferred = ("task", "kind", "phase", "split", "track", "sample", "scope", "model", "candidate", "variant",
                 "estimator", "comparator", "status", "reason", "n", "n_vacancies", "n_employers", "groups",
                 "mean_pinball", "pinball", "test_mean_pinball", "validation_mean_pinball", "validation_pinball",
                 "scaled_pinball", "mae", "test_mae", "coverage", "test_coverage", "macro_f1")
    keys = set().union(*(row.keys() for source in sources for row in source.rows))
    fields = [*lead, *(key for key in preferred if key in keys), *sorted(keys - set(lead) - set(preferred))]
    result = io.StringIO(newline="")
    writer = csv.DictWriter(result, fields, lineterminator="\n")
    writer.writeheader()
    for source in sources:
        for offset, row in enumerate(source.rows, 1):
            values = {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                      for key, value in row.items()}
            writer.writerow(dict(values, experiment=source.experiment, result_type=source.category,
                                 source_file=source.file, source_row=offset, salary_unit=salary_unit(source, row)))
    return result.getvalue()


def number(value, digits=2):
    if value in ("", None):
        return "—"
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(value):
    return "—" if value in ("", None) else f"{number(100 * float(value), 1)}%"


def pick(row, *fields):
    return next((row[field] for field in fields if row.get(field) not in ("", None)), "")


def table(headers, rows, text_cell):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(text_cell(str(item)) for item in row) + " |" for row in rows)]


def test_rows(source):
    name = source.experiment
    file = Path(source.file).name
    if name == START or (name == EXPANDED and source.category == "classification"):
        return [r for r in source.rows if r["split"] == "test" and r.get("scope") != "segment"]
    if name in (EXPANDED, TEXT) and file == "metrics.csv":
        return [r for r in source.rows if r["split"] == "test" and r["scope"] == "all"]
    if name in (SPECIALISTS, LEAKAGE) and file == "experiment_table.csv":
        return source.rows
    if name in (TEXT, SPECIALISTS) and file == "experiment.json":
        return [r for r in source.rows if r.get("status") == "skipped"]
    if name == HOURLY and file == "experiment_table.csv":
        return [r for r in source.rows if r["scope"] == "all"]
    if name == HOURLY and file in ("native_hour_matched.csv", "wide_shift_comparison.csv"):
        return [dict(r, sample=file.removesuffix(".csv"), kind="point") for r in source.rows]
    if name == RELIABILITY and file == "experiment_table.csv":
        return [r for r in source.rows if r["scope"] == "identified"]
    if name in (MONTH_LABEL_REVIEW, MONTH_DESCRIPTION_REVIEW, MONTH_TRAINING_SNAPSHOT) and file == "metrics.csv":
        return source.rows
    if name in (MONTH_HOUR, MONTH_WORKLOAD) and file == "metrics.csv":
        return [r for r in source.rows if r.get("scope") == "all"]
    return source.rows if name == BASELINE else []


def display_scores(source, rows):
    for row in rows:
        if "macro_f1" in row or row.get("model") == "extended_quantiles":
            continue
        model = pick(row, "candidate", "model", "estimator")
        if row.get("variant"):
            model = f"{row['variant']} · {model}"
        scope = " · ".join(row[key] for key in ("track", "sample", "scope") if row.get(key)) or "общий"
        count = pick(row, "test_n", "n_vacancies", "n")
        score = pick(row, "test_mean_pinball", "mean_pinball", "pinball")
        paired = "—"
        if (reference := pick(row, "baseline_pinball_on_common", "baseline_pinball")) != "":
            paired = " / ".join([number(pick(row, "n_common_vacancies") or count, 0),
                                 number(pick(row, "pinball_on_common") or score), number(reference)])
        yield (
            pick(row, "task", "kind"), scope, model, salary_unit(source, row), number(count, 0),
            number(pick(row, "n_employers"), 0), number(score), paired,
            number(pick(row, "test_mae", "mae", "p50_mae")),
            pct(pick(row, "test_coverage", "coverage", "p25_p75_coverage")),
            pick(row, "status") or ("оценён" if score != "" else "—"),
        )


def render_sections(sources, text_cell):
    count = sum(len(source.rows) for source in sources)
    lines = [
        "## Полный реестр результатов", "",
        f"[Скачать сводную таблицу](results.csv) · {count:,} записей".replace(",", " "),
        "",
        "В реестре собраны метрики, срезы, парные сравнения, охват, аудит и обучающие прогоны, "
        "включая пропущенные и исключённые. Колонки source_file и source_row задают исходный файл "
        "и номер записи в реестре этого источника. Аудит разметки первого почасового запуска сгруппирован "
        "по статусу, периоду, налогам и форме суммы. Индивидуальные прогнозы и состав выборок доступны в паспортах.",
        "",
        "| Серия и паспорт | Записи | Тестовые метрики |",
        "| --- | ---: | --- |",
    ]
    for name, (title, manifest) in SERIES.items():
        items = [source for source in sources if source.experiment == name]
        if not items:
            continue
        passport = manifest if manifest.startswith("../") else f"{name}/{manifest}"
        lines.append(f"| [{title}]({passport}) | {sum(len(s.rows) for s in items)} | [Таблица](#results-{name}) |")
    other_count = sum(len(source.rows) for source in sources if source.experiment not in SERIES)
    if other_count:
        lines.append(f"| Сопоставимые запуски и архивные исследования | {other_count} | [Реестр](results.csv) |")
    lines.extend(["", "## Метрики по экспериментам", "",
                  "Раскройте серию, чтобы посмотреть все варианты на её основных тестовых срезах. "
                  "Pinball усреднён по P25/P50/P75. Единица рядом с метрикой соответствует целевой сумме. "
                  "Дополнительные срезы, интервалы и метрики настройки доступны в полном реестре.", ""])
    for name, (title, _) in SERIES.items():
        items = [source for source in sources if source.experiment == name]
        if not items:
            continue
        shown = [(source, test_rows(source)) for source in items]
        scores = [row for source, rows in shown for row in display_scores(source, rows)]
        classifiers = [
            (row["task"], row["model"], number(row["n"], 0), number(row["macro_f1"], 3), pct(row["accuracy"]))
            for _, rows in shown for row in rows if "macro_f1" in row
        ]
        lines.extend([f'<a name="results-{name}"></a>', "<details>", f"<summary>{title}</summary>", ""])
        if scores:
            lines.extend(table(
                ["Задача", "Срез", "Вариант", "Единица", "Вакансии", "Работодатели", "Pinball ↓",
                 "Общие ID / Pinball модели / ориентир", "MAE ↓", "Покрытие P25–P75", "Статус"], scores, text_cell,
            ))
            lines.append("")
        if classifiers:
            lines.extend(table(["Задача", "Вариант", "Вакансии", "Macro-F1 ↑", "Accuracy ↑"],
                               classifiers, text_cell))
            lines.append("")
        if name == START:
            extra = next(row for _, rows in shown for row in rows if row.get("model") == "extended_quantiles")
            lines.extend([f"P10–P90 покрывает {pct(extra['coverage_p10_p90'])}. Pinball P10 — "
                          f"{number(extra['pinball_p10'])}, P90 — {number(extra['pinball_p90'])} ₽/смену. "
                          "reference_rule_sanity_only проверяет согласованность правил разметки.", ""])
        paths = dict.fromkeys(source.file for source in items)
        lines.extend([" · ".join(f"[{Path(path).name}]({path})" for path in paths), "", "</details>", ""])
    return lines
