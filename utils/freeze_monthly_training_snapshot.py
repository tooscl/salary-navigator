"""Freeze the reviewed training cohort and replay its saved out-of-fold metrics."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_results import (
    MONTH_DESCRIPTION_REVIEW, MONTH_HOUR, MONTH_TRAINING_SNAPSHOT, number, read_json,
)
from utils.review_monthly_salary_labels import DIRECT, EXPERIMENTS, HYBRID, percent, sha
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, ROOT, check_keys, normalized, pair_record, populations,
    read_table, score, validated_models, verify_vacancy_split,
)


SOURCE = EXPERIMENTS / MONTH_DESCRIPTION_REVIEW
STUDY = EXPERIMENTS / MONTH_HOUR
OUTPUT = EXPERIMENTS / MONTH_TRAINING_SNAPSHOT
CACHE = ROOT / "work/salary_month_hour_study"
IDS = KEY[:2]
LABELS, SPLIT, PREDICTIONS = "training_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz"
CONFIRMED_ID, CONFIRMED_AMOUNT = "8488844679", 5000


def confirmed_offer(labels, audit):
    row = labels.loc[labels.source.eq("avito") & labels.id.eq(CONFIRMED_ID)]
    decision = audit.loc[audit.source.eq("avito") & audit.id.eq(CONFIRMED_ID)]
    if len(row) != 1 or len(decision) != 1 or not row.target_value.eq(CONFIRMED_AMOUNT).all():
        raise ValueError("The confirmed amount must match the reviewed training label")
    return {"source": "avito", "id": CONFIRMED_ID, "source_url": decision.iloc[0].source_url,
            "period": "month", "target_value": CONFIRMED_AMOUNT,
            "previous_target_value": float(row.iloc[0].target_value), "basis": "accepted_by_user"}


def render_report(confirmation, metrics, comparison):
    count = comparison["n_vacancies"]
    lines = [
        "# Месячный обучающий снимок после сверки", "",
        f"Пользователь подтвердил {number(confirmation['target_value'], 0)} ₽/месяц у вакансии {confirmation['id']}. "
        "Эта сумма уже использовалась в разметке по описанию.", "",
        f"Оценка на {number(count, 0)} вакансиях и {number(comparison['n_employers'], 0)} работодателях. "
        "Метрики пересчитаны на сохранённых отложенных прогнозах. 77 вакансий ждут ручной сверки. "
        "Срез сформирован после просмотра ошибок. Оценка относится к рабочей месячной задаче с допущением о периоде.", "",
        "| Модель | Pinball, ₽/месяц | MAE P50, ₽/месяц | Медианная абсолютная ошибка, ₽/месяц | MAPE P50 | Покрытие P25–P75 | Ширина, ₽/месяц |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, model in (("Калиброванный гибрид", HYBRID), ("Прямой месячный ансамбль с калибровкой", DIRECT)):
        row = metrics.loc[metrics.model.eq(model)].iloc[0]
        lines.append(f"| {title} | {number(row.pinball)} | {number(row.mae)} | {number(row.medae)} | "
                     f"{percent(row.mape)} | {percent(row.coverage)} | {number(row.width)} |")
    lines.extend(["", f"У обеих моделей есть прогнозы для всех {number(count, 0)} вакансий. "
                  f"Разница pinball гибрида и прямого ансамбля составляет {number(comparison['delta'])} ₽/месяц. "
                  f"Парный 95%-й интервал от {number(comparison['ci_low'])} до {number(comparison['ci_high'])} ₽/месяц.", "",
                  "Для следующего обучения снимок связывает метки и групповые фолды с проверенным кешем карточек, "
                  "очищенного текста и эмбеддингов RuBERT и E5. Хеши кеша и путь к нему записаны в паспорте.", "",
                  "[Метки](training_labels.csv) · [Фолды](split_vacancies.csv.gz) · "
                  "[Метрики по квартилям](metrics.csv) · [Паспорт](experiment.json)", ""])
    return "\n".join(lines)


def run():
    started, cpu_started = time.perf_counter(), time.process_time()
    source_passport = SOURCE / "experiment.json"
    parent = read_json(source_passport)
    study = read_json(STUDY / "experiment.json")
    inputs = {SOURCE / name: parent["artifacts_sha256"][name] for name in (LABELS, SPLIT, PREDICTIONS, "audit.csv")}
    inputs.update({STUDY / name: study["artifacts_sha256"][name] for name in ("protocol.json", "encoder_manifest.json")})
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError(f"Snapshot input changed: {path}")
    cache_hashes = read_json(STUDY / "protocol.json")["frozen_input_cache_sha256"]
    encoders = read_json(STUDY / "encoder_manifest.json")["encoders"]
    cache_hashes.update({f"{name}_by_vacancy.npz": spec["matrix_sha256"] for name, spec in encoders.items()})
    for name, digest in cache_hashes.items():
        if sha(CACHE / name) != digest:
            raise ValueError(f"Feature cache changed: {name}")

    labels = normalized(read_table(SOURCE / LABELS))
    check_keys(labels, IDS, "Monthly training snapshot")
    if (len(labels) != parent["training_support"] or not labels.task.eq("net_point").all()
            or labels.description_review.eq("pending").any() or not labels.target_value.gt(0).all()):
        raise ValueError("Expected the evaluable monthly cohort after description review")
    confirmation = confirmed_offer(labels, read_table(SOURCE / "audit.csv"))
    labels["_vacancy_code"] = np.arange(len(labels))
    ids = labels[IDS]
    roles = normalized(read_table(SOURCE / SPLIT)).merge(ids, on=IDS, validate="many_to_one")
    forecasts = normalized(read_table(SOURCE / PREDICTIONS)).merge(ids, on=IDS, validate="many_to_one")
    models = validated_models(labels, forecasts)
    if set(models) != {HYBRID, DIRECT} or any(not np.isfinite(values).all() for values in models.values()):
        raise ValueError("Both frozen models must cover the entire snapshot")
    if len(roles) != 3 * len(labels) or not roles.groupby(IDS).fold.nunique().eq(3).all():
        raise ValueError("Each vacancy must have a role in each of the three folds")

    counts = populations(labels)
    metadata = {"track": "monthly", "metric_unit": "month", "scope": "all", **counts,
                **{f"n_eligible_{key[2:]}": value for key, value in counts.items()}}
    with threadpool_limits(limits=2):
        metrics = pd.DataFrame([{**metadata, "model": model, "prediction_availability": 1., **score(labels, values)}
                                for model, values in models.items()])
        comparison = {**metadata, "candidate": HYBRID, "comparator": DIRECT,
                      **pair_record(labels, models[HYBRID], models[DIRECT], {}, BOOTSTRAP_REPEATS)}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    copyfile(SOURCE / LABELS, OUTPUT / LABELS)
    tables = {SPLIT: roles, PREDICTIONS: forecasts, "metrics.csv": metrics,
              "paired_comparisons.csv": pd.DataFrame([comparison])}
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(OUTPUT / name, index=False, lineterminator="\n", compression=compression)
    verify_vacancy_split(OUTPUT, forecasts)
    (OUTPUT / "README.md").write_text(render_report(confirmation, metrics, comparison), encoding="utf-8")
    inputs[source_passport] = sha(source_passport)
    passport = {"experiment_id": MONTH_TRAINING_SNAPSHOT, "parent_experiment": MONTH_DESCRIPTION_REVIEW,
                "stage": "replay_frozen_oof_on_training_snapshot", "confirmation": confirmation, **counts,
                "confirmed_periods": int(labels.confirmed.sum()), "source_data_sha256": parent["input_sha256"],
                "training_labels": LABELS, "group_split": SPLIT,
                "feature_cache_directory": CACHE.relative_to(ROOT).as_posix(), "feature_cache_sha256": cache_hashes,
                "input_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in inputs.items()},
                "artifacts_sha256": {name: sha(OUTPUT / name) for name in (LABELS, *tables, "README.md")},
                "implementation_sha256": sha(Path(__file__)), "bootstrap_repeats": BOOTSTRAP_REPEATS,
                "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                "reproduce": "python -m utils.freeze_monthly_training_snapshot"}
    (OUTPUT / "experiment.json").write_text(json.dumps(passport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metrics[["model", "n_vacancies", "pinball", "mae", "mape", "coverage", "width"]].to_string(index=False))


if __name__ == "__main__":
    run()
