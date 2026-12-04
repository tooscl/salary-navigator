"""Render the frozen month/hour experiment in the shared comparable table."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

if __package__:
    from .experiment_results import (
        MONTH_DESCRIPTION_REVIEW, MONTH_HOUR, MONTH_LABEL_REVIEW, MONTH_TRAINING_SNAPSHOT, MONTH_WORKLOAD,
        number, read_json, read_rows,
    )
else:
    from experiment_results import (
        MONTH_DESCRIPTION_REVIEW, MONTH_HOUR, MONTH_LABEL_REVIEW, MONTH_TRAINING_SNAPSHOT, MONTH_WORKLOAD,
        number, read_json, read_rows,
    )


TRACKS = {
    "monthly": "Точечная, ₽/месяц на руки",
    "paired_month": "Общий срез по графику, ₽/месяц",
    "paired_hour": "Общий срез по графику, ₽/ч",
    "hourly": "Прежние часовые и пересчитанные ставки",
    "net_lower": "На руки, нижняя граница",
    "net_upper": "На руки, верхняя граница",
    "gross_point": "До налогов, точечная сумма",
    "gross_lower": "До налогов, нижняя граница",
    "gross_upper": "До налогов, верхняя граница",
    "unknown_point": "База неизвестна, точечная сумма",
    "unknown_lower": "База неизвестна, нижняя граница",
    "unknown_upper": "База неизвестна, верхняя граница",
    "hourly_lower": "Почасовая нижняя граница",
    "hourly_upper": "Почасовая верхняя граница",
}
LABELS = {
    "selected_raw": "Ансамбль или одиночная модель, выбранные на групповой валидации",
    "selected_calibrated": "Тот же выбор с поправкой на группах калибровки",
    "direct_monthly": "Прямой месячный прогноз",
    "direct_monthly_calibrated": "Прямой месячный ансамбль с той же процедурой калибровки, что у гибрида",
    "direct_month_same_train": "Прямой месячный прогноз на общей обучающей выборке",
    "direct_month_full_train": "Месячный прогноз со всей размеченной выборки",
    "direct_hour_same_train": "Прямой почасовой прогноз на общей обучающей выборке",
    "direct_hour_expanded": "Почасовой прогноз после проверки расширения train",
    "direct_hour_historical": "Прямой прогноз по прежним почасовым меткам",
    "hybrid_selected": "Смесь месячного и почасового прогнозов по часам из графика",
    "hybrid_with_month_fallback": "Смесь по графику с месячным прогнозом для остальных карточек",
    "hour_to_month_fallback": "Часовой прогноз × часы, резерв на месячный",
    "fixed176_sensitivity": "Чувствительность к условным 176 часам на том же покрытии",
    "archived_hourly_refit": "Переобучение опубликованного почасового ансамбля на новых группах",
    "refit_monthly_log_m5": "Прежний логарифмический CatBoost M5 на очищенных входах и рабочей месячной цели",
    "train_text_without_amount": "Обучение на текстах без обнаруженной суммы",
    "train_size_matched_random": "Случайная обучающая подвыборка того же размера",
}
UNITS = {"month": "₽/месяц", "hour": "₽/ч", "unknown": "₽ за опубликованную сумму"}


def finite_value(value):
    return value not in (None, "") and isfinite(float(value))


def fit_nodes(node):
    """Follow stored base estimators from the selected prediction policy."""
    params = node.get("parameters", {})
    children = [value for value in params.values() if isinstance(value, dict) and "candidate" in value]
    children.extend(value for value in params.get("components", []) if isinstance(value, dict) and "candidate" in value)
    children.extend(params.get("specialists", {}).values())
    if children:
        for child in children:
            yield from fit_nodes(child)
    else:
        yield node


def timings(folder):
    durations = defaultdict(lambda: {"wall_seconds": 0., "cpu_seconds": 0.})

    def add(track, name, config):
        by_signature = {str(node["candidate"]) + str(node.get("parameters")): node for node in fit_nodes(config)}
        for metric in ("wall_seconds", "cpu_seconds"):
            durations[track, name][metric] += sum(float(node[metric]) for node in by_signature.values()
                                                   if finite_value(node.get(metric)))

    if (path := folder / "selection_lock.json").is_file():
        for fold in read_json(path):
            for track, details in fold["tracks"].items():
                for name, config in details["candidates"].items():
                    add(track, name, config)
                    if name == "fixed_conditions" and track in ("paired_hour", "paired_month"):
                        converted = ("paired_month", "fixed_conditions_hour_to_month") if track == "paired_hour" else (
                            "paired_hour", "fixed_conditions_month_to_hour")
                        add(*converted, config)
                durations[track, "selected_calibrated"] = durations[track, "selected_raw"]
    if (path := folder / "ablation_lock.json").is_file():
        for row in read_json(path):
            add(row["track"], row["alias"], row["fit"])
    if (path := folder / "archived_hourly_refit_time.csv").is_file():
        for row in read_rows(path):
            for metric in ("wall_seconds", "cpu_seconds"):
                if finite_value(row.get(metric)):
                    durations["hourly", "archived_hourly_refit"][metric] += float(row[metric])
    if (folder / "direct_monthly_calibration_fits.csv").is_file():
        durations["monthly", "direct_monthly_calibrated"] = durations["monthly", "direct_monthly"].copy()
    for name in ("shift_control_fits.csv", "monthly_control_fits.csv", "direct_monthly_calibration_fits.csv"):
        if (path := folder / name).is_file():
            for row in read_rows(path):
                for metric in ("wall_seconds", "cpu_seconds"):
                    if finite_value(row.get(metric)):
                        durations[row["track"], row["candidate"]][metric] += float(row[metric])
    return durations


def time_cell(times, track, before, after, unit):
    pair = [times.get((track, name), {}).get(unit) for name in (before, after)]
    return " / ".join(number(value, 1) if value is not None else "—" for value in pair)


def label_review_rows(directory, text_cell):
    lines = []
    for name in (MONTH_TRAINING_SNAPSHOT, MONTH_DESCRIPTION_REVIEW, MONTH_LABEL_REVIEW):
        folder = directory / name
        if not (folder / "experiment.json").is_file():
            continue
        manifest = read_json(folder / "experiment.json")
        change = "Пересчёт отложенных метрик после ручной сверки месячных сумм"
        label = f'<a name="run-{name}"></a>[{name}]({name}/experiment.json)'
        package = f"[Снимок меток]({name}/training_labels.csv) · [Исходные пакеты]({MONTH_HOUR}/training_manifest.json)"
        if name == MONTH_TRAINING_SNAPSHOT:
            confirmation = manifest["confirmation"]
            change = "Повторная оценка месячного снимка после подтверждения суммы"
            note = (f"Подтверждены {number(confirmation['target_value'], 0)} ₽/месяц у вакансии {confirmation['id']}. "
                    "Эта сумма уже использовалась в разметке. Срез без карточек на ручной сверке.")
            package += f" · [Разбиение и признаки]({name}/experiment.json)"
        elif name == MONTH_DESCRIPTION_REVIEW:
            review = manifest["review"]
            change = "Сверка 151 месячной метки по описаниям"
            moved = sum(review.get(key, 0) for key in ("other_target", "monthly_scenarios", "non_wage"))
            note = (f"{moved} карточек исключены из точечной месячной цели. "
                    f"{review.get('pending', 0)} требуют сверки.")
            package += f" · [Разбор карточек]({name}/README.md)"
        else:
            review = manifest["review"]
            note = f"{review['multiply_by_1000']} меток ×1 000, {review['excluded']} исключены."
        for result in read_rows(folder / "paired_comparisons.csv"):
            scope = result["scope"]
            if scope not in {"all", "without_pending"}:
                continue
            mape = " → ".join(f"{number(100 * float(result[key]), 2)}%" for key in ("comparator_mape", "mape"))
            description = (f"{note} Прямой ансамбль → гибрид, MAPE {mape}. "
                           f"95% ДИ разницы pinball от {number(result['ci_low'])} до {number(result['ci_high'])} ₽/месяц.")
            pinball = f"{number(result['comparator_pinball'])} → {number(result['pinball'])} ₽/месяц"
            lines.append("| " + " | ".join([
                label if scope == "all" else f"[Паспорт]({name}/experiment.json)",
                change if scope == "all" else "Тот же пересчёт, карточки на сверке отложены",
                text_cell(description), pinball, "— · нет сопоставимых Gold",
                f"{result['n_vacancies']}/{result['n_eligible_vacancies']}",
                f"{number(manifest['wall_seconds'], 1)} · пересчёт" if scope == "all" else "В составе строки выше",
                f"{number(manifest['cpu_seconds'], 1)} · пересчёт" if scope == "all" else "В составе строки выше",
                package, f"[Замороженные прогнозы]({name}/rescored_oof.csv.gz)",
            ]) + " |")
    return lines


def workload_rows(directory, text_cell):
    folder = directory / MONTH_WORKLOAD
    if not (folder / "experiment.json").is_file():
        return []
    lines = []

    def add(change, note, pinball, n, protocol, path, predictions, stage_start):
        title = f"[Паспорт]({MONTH_WORKLOAD}/{path})"
        if not lines:
            title = f'<a name="run-{MONTH_WORKLOAD}"></a>[{MONTH_WORKLOAD}]({MONTH_WORKLOAD}/{path})'
        lines.append("| " + " | ".join([
            title, text_cell(change), text_cell(note), pinball, "— · нет сопоставимых Gold", f"{n}/{n}",
            *(f"{number(protocol[key], 1)} · этап" if stage_start else "В составе этапа"
              for key in ("wall_seconds", "cpu_seconds")),
            f"[Результаты]({MONTH_WORKLOAD}/README.md) · [Конфигурации]({MONTH_WORKLOAD}/{path})",
            f"[Отложенные прогнозы]({MONTH_WORKLOAD}/{predictions})",
        ]) + " |")

    for subdir, passport, pairs, predictions, stage in (
        ("", "experiment.json", "paired_comparisons.csv", "predictions_oof.csv.gz", "Признаки нагрузки"),
        ("hybrid_calibration/", "protocol.json", "paired.csv", "predictions.csv.gz", "Калибровка гибрида"),
    ):
        if not (folder / (subdir + passport)).is_file():
            continue
        protocol = read_json(folder / (subdir + passport))
        for i, row in enumerate(read_rows(folder / (subdir + pairs))):
            mape, ref_mape = (number(100 * float(row[key])) for key in ("mape", "comparator_mape"))
            low, high = (number(100 * float(row[key])) for key in ("mape_delta_ci_low", "mape_delta_ci_high"))
            add(f"{stage} · {row['comparator']} → {row['candidate']}",
                f"MAPE {ref_mape}% → {mape}%. 95% ДИ разницы MAPE от {low} до {high} п.п.",
                f"{number(row['comparator_pinball'])} → {number(row['pinball'])} ₽/месяц", row["n_vacancies"],
                protocol, subdir + passport, subdir + predictions, i == 0)
    point = folder / "point_objective"
    if (point / "metrics.csv").is_file():
        protocol = read_json(point / "protocol.json")
        rows = [row for row in read_rows(point / "metrics.csv") if row["slice"] == "all"]
        ref = next(row for row in rows if row["model"] == "frozen_hybrid")
        for i, row in enumerate(row for row in rows if row["model"] != "frozen_hybrid"):
            add(f"Точечный прогноз · {row['model']}",
                f"Гибрид → вариант. MAPE {number(ref['mape_pct'])}% → {number(row['mape_pct'])}%. "
                f"MAE {number(ref['mae'], 0)} → {number(row['mae'], 0)} ₽/месяц.",
                "— · только P50", row["n"], protocol, "point_objective/protocol.json", "point_objective/predictions.csv.gz", i == 0)
    return lines


def comparison_rows(directory, text_cell):
    folder = directory / MONTH_HOUR
    table_path = folder / "paired_comparisons.csv"
    if not table_path.is_file() or not (folder / "experiment.json").is_file():
        return []
    times = timings(folder)
    rows = [row for row in read_rows(table_path) if row["scope"] == "all" and row["status"] == "complete"]
    rows.sort(key=lambda row: (list(TRACKS).index(row["track"]) if row["track"] in TRACKS else 99,
                               row["candidate"] != "selected_raw", row["comparator"] != "baseline",
                               row["candidate"], row["comparator"]))
    lines = []
    for index, row in enumerate(rows):
        track, model, base = row["track"], row["candidate"], row["comparator"]
        title = f'<a name="run-{MONTH_HOUR}"></a>' if index == 0 else ""
        title += f"[{MONTH_HOUR if index == 0 else 'Паспорт'}]({MONTH_HOUR}/experiment.json)"
        name = f"{TRACKS.get(track, track)} · {base} → {model}"
        description = LABELS.get(model, f"Проверенный вариант {model}")
        if model == "selected_calibrated" and base == "direct_monthly_calibrated":
            description = "Гибрид против прямого месячного ансамбля с одинаковой процедурой калибровки"
        interval = ""
        if finite_value(row.get("ci_low")) and finite_value(row.get("ci_high")):
            interval = f" ДИ разницы [{number(row['ci_low'], 2)}, {number(row['ci_high'], 2)}]."
        description = f"{description}. {row['n_employers']} работодателей.{interval}"
        score = f"{number(row['comparator_pinball'], 2)} → {number(row['pinball'], 2)} {UNITS[row['metric_unit']]}"
        gold = (f"{number(row['comparator_gold_pinball'], 4)} → {number(row['gold_pinball'], 4)} · {row['n_gold']} ID"
                if finite_value(row.get("gold_pinball")) else "— · нет сопоставимых Gold")
        wall = time_cell(times, track, base, model, "wall_seconds")
        cpu = time_cell(times, track, base, model, "cpu_seconds")
        control = {"refit_monthly_log_m5", "train_text_without_amount", "train_size_matched_random"}
        file, ref = "training_manifest.json", "predictions_oof.csv.gz"
        archive_status = "—"
        if "archived_hourly_refit" in (base, model):
            file, ref = "archived_hourly_refit.json", "archived_hourly_oof.csv.gz"
            archive_status = "Архивный часовой рецепт переобучен"
        elif {base, model} & control:
            file, ref = "monthly_control_protocol.json", "monthly_control_oof.csv.gz"
            if "refit_monthly_log_m5" in (base, model):
                archive_status = "Архивный M5 переобучен"
        elif any(value.startswith("hour_shift_control_") for value in (base, model)):
            file, ref = "shift_control_protocol.json", "shift_control_oof.csv.gz"
        elif "direct_monthly_calibrated" in (base, model):
            file, ref = "direct_monthly_calibration_fits.csv", "direct_monthly_calibration_oof.csv.gz"
        package = f"[Конфигурации и пакеты]({MONTH_HOUR}/{file})"
        lines.append("| " + " | ".join([
            title, text_cell(name), text_cell(description), score, gold,
            f"{row['n_vacancies']}/{row['n_eligible_vacancies']}", wall, cpu, package,
            f"{archive_status} · [Отложенные прогнозы]({MONTH_HOUR}/{ref})",
        ]) + " |")
    skipped = defaultdict(list)
    for path in (folder / "trials.csv", folder / "pilot_trials.csv"):
        if path.is_file():
            for row in read_rows(path):
                if row["status"] != "complete":
                    skipped[row["track"], row["candidate"], row["status"]].append(row)
    for (track, candidate, status), group in sorted(skipped.items()):
        status_name = "Пропущен" if status == "skipped" else "Ошибка"
        sample = group[0]
        note = f"{status_name} в {len(group)} попытках. {sample['reason'][:240]}"
        wall = sum(float(row["wall_seconds"]) for row in group if finite_value(row.get("wall_seconds")))
        cpu = sum(float(row["cpu_seconds"]) for row in group if finite_value(row.get("cpu_seconds")))
        lines.append("| " + " | ".join([
            f"[Попытки]({MONTH_HOUR}/trials.csv)", text_cell(f"{TRACKS.get(track, track)} · {candidate}"),
            text_cell(note), "—", "—", "—", number(wall, 1) if wall else "—", number(cpu, 1) if cpu else "—", "—", "—",
        ]) + " |")
    if (path := folder / "technical_runs.csv").is_file():
        for row in read_rows(path):
            lines.append("| " + " | ".join([
                f"[Проверка воспроизводимости]({MONTH_HOUR}/technical_runs.csv)",
                text_cell(row["run"]), text_cell(f"{row['status']}. {row['reason']}"),
                "— · технический прогон", "—", "—", number(row["wall_seconds"], 1), number(row["cpu_seconds"], 1),
                f"[Технические попытки]({MONTH_HOUR}/technical_trials.csv.gz)", "—",
            ]) + " |")
    return lines
