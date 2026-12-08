"""Generate the journal from the checked-in experiment passports and results."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path, PurePosixPath
import re

if __package__:
    from .experiment_comparisons import render_comparisons
    from .experiment_results import SERIES, collect_sources, render_csv, render_sections
    from .month_hour_journal import comparison_rows as render_month_hour_comparisons
    from .month_hour_journal import label_review_rows, workload_rows
else:
    from experiment_comparisons import render_comparisons
    from experiment_results import SERIES, collect_sources, render_csv, render_sections
    from month_hour_journal import comparison_rows as render_month_hour_comparisons
    from month_hour_journal import label_review_rows, workload_rows


EXPERIMENTS = Path(__file__).resolve().parent / "experiments"


def repository_link(path):
    return (PurePosixPath("..") / PurePosixPath(path).relative_to("ML")).as_posix()


def package_refs(run):
    for fold in run["fit"]:
        for model in fold["models"]:
            if model["weights"]:
                yield model["weights"]


def paired_pinball(record, scope):
    comparison = record["comparison"]
    if comparison is None:
        score = record["runs"]["baseline"]["metrics"][scope]["quality"].get("scaled_pinball")
        return f"{score:.4f}" if score is not None else "—"
    paired = comparison[scope]
    base = paired["baseline"].get("scaled_pinball")
    candidate = paired["candidate"].get("scaled_pinball")
    return f"{base:.4f} → {candidate:.4f}" if base is not None and candidate is not None else "—"


def training_time(runs, metric):
    cells = [f"{run['training_time'][metric]:.1f}" if run.get("training_time") is not None else "—" for run in runs]
    return " / ".join(cells) if any(cell != "—" for cell in cells) else "—"


def text_cell(value):
    text = " ".join(value.split()) if isinstance(value, str) else ""
    return re.sub(r"([\\`*_\[\]~|])", r"\\\1", escape(text, quote=False)) if text else "—"


def row(record):
    name = record["experiment_id"]
    runs = record["runs"]
    measured = [runs[key] for key in ("baseline", "hypothesis") if key in runs]
    change = record["change"]
    summary = record.get("change_summary")
    if isinstance(summary, str) and summary.strip():
        description = text_cell(summary)
    else:
        description = f"`{change['parameter']}` → `{change['after']}`" if change else "База"
    if record["replayed_from"]:
        description = f"Проверка весов · {description}"
    coverage = []
    for run in measured:
        score = run["metrics"]["all"]["quality"]
        coverage.append(f"{score['n']}/{score['available_n']}")

    packages = {str(PurePosixPath(ref["path"]).parent)
                for run in measured for ref in package_refs(run) if ref["storage"] == "repository"}
    if packages:
        weights = " · ".join(f"[Пакеты]({repository_link(path)})" for path in sorted(packages))
    else:
        weights = "Локально" if any(ref for run in measured for ref in package_refs(run)) else "—"
    baseline = record.get("reference_baseline", {}).get("package")
    if not baseline:
        baseline = next(package_refs(runs["archived_global"]))
    anchor = f'<a name="run-{name}"></a>'
    return "| " + " | ".join([
        f"{anchor}[`{name}`]({name}/experiment.json)",
        description, text_cell(record.get("author_comment")),
        paired_pinball(record, "all"), paired_pinball(record, "gold"), " → ".join(coverage),
        training_time(measured, "wall_seconds"), training_time(measured, "process_cpu_seconds"), weights,
        f"[Архивная база]({repository_link(baseline['path'])})",
    ]) + " |"


def render_index(directory, sources=None):
    sources = collect_sources(directory) if sources is None else sources
    rows, expanded, historical, analogs, transfers = [], [], [], [], []
    for path in sorted(directory.glob("*/experiment.json"), reverse=True):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        name = path.parent.name
        if record.get("version") in {2, 3} and "runs" in record:
            if record["experiment_id"] != name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
                raise ValueError(f"Invalid experiment ID in {path}")
            rows.append(row(record))
        elif record.get('experiment_kind') == 'warehouse_analogs':
            analogs.append(f"- [{name}]({name}/REPORT.md): профессия в заголовке против обязанностей; "
                           f"Вакансий: {record['n_eligible']}. [Паспорт]({name}/experiment.json), "
                           f"[ошибка и охват по трём ролям]({name}/role_comparison.csv), "
                           f"[точные и закрытые ставки]({name}/closed_rate_metrics.csv).")
        elif record.get('experiment_kind') == 'packer_transfer':
            transfers.append(f"- [{name}]({name}/README.md): добавление упаковщиков к обучению комплектовщиков. "
                             f"Тест: {record['picking_n']} комплектовщиков. [Паспорт]({name}/experiment.json), "
                             f"[парные метрики]({name}/paired_metrics.csv), [число добавленных строк]({name}/folds.csv).")
        elif name in SERIES:
            continue
        elif record.get("experiment_kind") == "expanded_salary":
            table = PurePosixPath(record["experiment_table"]).name
            expanded.append(f"| [`{name}`]({name}/experiment.json) | {text_cell(record['change_summary'])} "
                            f"| [Таблица экспериментов]({name}/{table}) · [Модели]({name}/model_trials.csv) |")
        elif isinstance(record.get("metrics"), dict) and "validation_ablation" in record["metrics"]:
            expanded.append(f"| [`{name}`]({name}/experiment.json) | Подбор CatBoost и сравнение TF-IDF, RuBERT и E5 "
                            f"| [Метрики]({name}/metrics.csv) · [Варианты]({name}/validation_ablation.csv) "
                            f"· [Конфигурации]({name}/trials.jsonl) |")
        else:
            historical.append(f"- [{name}]({name}/experiment.json)")

    lines = [
        "# Журнал ML-экспериментов", "",
        "У каждого запуска есть паспорт. В таблице сопоставимых прогонов pinball рассчитан на общих размеченных ID. Для новых строк дробь показывает число общих прогнозов и число размеченных вакансий в срезе. Денежная единица указана рядом с pinball. Для запусков маршрутизации приведён нормированный pinball. Время обучения суммировано по фолдам в порядке база / вариант.", "",
        "[Пайплайн экспериментов](../salary_experiment_pipeline.ipynb) · [Инструкция для участников и ИИ-агентов](GUIDE.md) · [Хранение пакетов](../models/README.md)", "",
        "Пересобрать журнал и полный реестр из сохранённых результатов можно из корня проекта командой `python ML/update_experiment_index.py`.", "",
        "У прогонов из пайплайна изменение и комментарий берутся из паспорта. В строках классификации Macro-F1 приведён в комментарии.", "",
        "## Сопоставимые прогоны", "",
        "Gold использует приоритетные вакансии из зафиксированного списка и нормированный pinball. В новых строках показано пересечение с парным тестом. Сумма и единица сверены с Gold, при пересчёте на час сверены часы и масштаб. Размер среза указан рядом с оценкой. [Список Gold](2026-11-18_priority_salary_gold/gold.csv)", "",
        "Времена идут в порядке ориентир / вариант. «Замеры» ведут к протоколам конфигураций с описанием этапа. CPU заполнен по прямым замерам процессорного времени. В колонке архивного бейзлайна доступны веса либо сохранённые прогнозы и оценки ориентира.", "",
        "| ID и паспорт | Изменение или срез | Комментарий автора | Pinball, парный тест ↓ | Pinball, gold ↓ | Прогнозы на размеченном общем тесте | Время по часам, с | Время CPU, с | Пакеты прогона | Архивный бейзлайн |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        *workload_rows(directory, text_cell),
        *label_review_rows(directory, text_cell),
        *render_month_hour_comparisons(directory, text_cell),
        *render_comparisons(directory, sources, text_cell),
        *rows, "",
    ]
    if expanded:
        lines.extend(["## Расширенные задачи опубликованной суммы", "",
                      "| Эксперимент | Что проверили | Таблицы |", "| --- | --- | --- |", *expanded, ""])
    if sources:
        lines.extend(render_sections(sources, text_cell))
    if analogs:
        lines.extend(['## Подбор аналогов на складской вахте','',*analogs,''])
    if transfers:
        lines.extend(['## Перенос между складскими ролями', '', *transfers, ''])
    lines.extend(["## Архивные исследования", "", *historical, ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the Git journal matches the saved results.")
    args = parser.parse_args()
    sources = collect_sources(EXPERIMENTS)
    outputs = {"README.md": render_index(EXPERIMENTS, sources), "results.csv": render_csv(sources)}
    for name, expected in outputs.items():
        path = EXPERIMENTS / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                parser.exit(1, f"{name}: refresh with python ML/update_experiment_index.py\n")
        else:
            path.write_text(expected, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
