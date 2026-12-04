"""Save the reviewed net monthly labels and rescore both frozen ensembles."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_results import MONTH_HOUR, MONTH_LABEL_REVIEW, number
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, QCOLS, ROOT, check_keys, normalized, pair_record, populations,
    read_table, score, validated_models, verify_split, verify_vacancy_split,
)


EXPERIMENTS = ROOT / "ML/experiments"
SOURCE = EXPERIMENTS / MONTH_HOUR
OUTPUT = EXPERIMENTS / MONTH_LABEL_REVIEW
HYBRID = "selected_calibrated"
DIRECT = "direct_monthly_calibrated"
PREDICTIONS = {DIRECT: "direct_monthly_calibration_oof.csv.gz", HYBRID: "predictions_oof.csv.gz"}
BOUNDS = ["published_lower_rub", "published_upper_rub"]
REVIEW_IDS = (
    "8512563425", "8423366662", "8545226329", "7778379066", "7348725499", "7853215352", "8260085450",
    "8419860929", "8312559243", "8398575981", "8480625618", "7541170004", "8450732047", "7688330325",
    "4189408471", "598962053", "4294701470", "4644662664", "8376548584",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value):
    return f"{number(100 * value)}%"


def frozen_inputs():
    manifest_path = SOURCE / "experiment.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest["artifacts_sha256"]
    protocol = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
    names = ("protocol.json", "monthly.csv", "split_ids.csv", "split_vacancies.csv.gz", "training_manifest.json",
             "selection_lock.json", "encoder_manifest.json", *PREDICTIONS.values())
    expected = {SOURCE / name: artifacts[name] for name in names}
    labels = ROOT / protocol["monthly_labels"]
    expected[labels] = protocol["input_sha256"]["monthly_labels"]
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError(f"Source fingerprint mismatch: {path}")
    return labels, {path.relative_to(ROOT).as_posix(): digest for path, digest in expected.items()}, protocol


def review_labels(label_path):
    monthly = normalized(read_table(SOURCE / "monthly.csv"))
    before = monthly.loc[monthly.task.eq("net_point") & monthly.target_value.gt(0)]
    published = read_table(label_path)[[*KEY[:2], *BOUNDS]]
    before = before.merge(published, on=KEY[:2], validate="one_to_one")
    check_keys(before, KEY[:2], "Source net monthly labels")
    if len(before) != 7456 or not before.weight.eq(1).all() or not np.allclose(before[BOUNDS].mean(axis=1), before.target_value):
        raise ValueError("The source net monthly cohort or published bounds changed")
    review = before.loc[before.target_value.lt(1000), [*KEY[:2], *BOUNDS, "target_value", "origin", "confirmed"]]
    review = review.sort_values(["target_value", "id"]).reset_index(drop=True)
    if tuple(review.id) != REVIEW_IDS or review.confirmed.any():
        raise ValueError("The archived list of 19 vacancies no longer matches the review decision")
    review.insert(0, "review_number", np.arange(1, len(review) + 1))
    scale = review.review_number.between(4, 13)
    review["decision"] = np.where(scale, "multiply_by_1000", "exclude_from_net_monthly")
    review["decision_source"] = "user_review"
    for column in [*BOUNDS, "target_value"]:
        review[f"{column}_reviewed"] = (review[column] * 1000).where(scale)

    index = pd.MultiIndex.from_frame(before[KEY[:2]])
    exclude = index.isin(pd.MultiIndex.from_frame(review.loc[~scale, KEY[:2]]))
    multiply = index.isin(pd.MultiIndex.from_frame(review.loc[scale, KEY[:2]]))
    labels = before.loc[~exclude].copy()
    corrected = multiply[~exclude]
    labels[[*BOUNDS, "target_value"]] = labels[[*BOUNDS, "target_value"]].mul(np.where(corrected, 1000, 1), axis=0)
    labels["amount_provenance"] = np.where(corrected, "user_scale_1000", "original")
    before["_vacancy_code"] = np.arange(len(before))
    labels["_vacancy_code"] = before.loc[~exclude, "_vacancy_code"]
    if len(labels) != 7447 or corrected.sum() != 10 or labels.confirmed.sum() != before.confirmed.sum():
        raise ValueError("The review does not match the approved ten corrections and nine exclusions")
    return before, labels, review, ~exclude, corrected


def frozen_forecasts(before):
    columns = ["track", "model", "fold", *KEY, "group", "weight", "target_value", *QCOLS]
    frames = []
    for model, filename in PREDICTIONS.items():
        rows = normalized(pd.read_csv(SOURCE / filename, dtype={key: str for key in [*KEY, "group"]}, usecols=columns))
        frames.append(rows.loc[rows.track.eq("monthly") & rows.model.eq(model) & rows.target_value.gt(0)])
    forecasts = pd.concat(frames, ignore_index=True)
    verify_split(forecasts, SOURCE / "split_ids.csv")
    verify_vacancy_split(SOURCE, forecasts)
    models = validated_models(before, forecasts)
    if set(models) != PREDICTIONS.keys() or any(not np.isfinite(values).all() for values in models.values()):
        raise ValueError("The two frozen forecasts must cover the same original vacancies")
    return forecasts, models


def summarize(before, labels, models, keep, corrected):
    base = {"track": "monthly", "metric_unit": "month"}
    cohorts = (
        ("original", before, models),
        ("exclude_only", before.loc[keep], {model: values[keep] for model, values in models.items()}),
        ("all", labels, {model: values[keep] for model, values in models.items()}),
    )
    final = cohorts[-1][2]
    slices = {"confirmed": labels.confirmed.to_numpy(), "user_scale_1000": corrected,
              "below_10000": labels.target_value.lt(10_000).to_numpy()}
    records, pairs = [], []
    views = list(cohorts)
    for name, mask in slices.items():
        views.append((name, labels.loc[mask], {model: values[mask] for model, values in final.items()}))
    with threadpool_limits(limits=2):
        for scope, rows, estimates in views:
            counts = populations(rows)
            details = {**base, "scope": scope, **{f"n_eligible_{key[2:]}": val for key, val in counts.items()}}
            diagnostics = {}
            for model, values in estimates.items():
                error = np.abs(rows.target_value.to_numpy() - values[:, 1])
                diagnostics[model] = {"median_ape": float(np.median(error / rows.target_value)),
                                      "wape": float(error.sum() / rows.target_value.sum())}
                records.append({**details, "model": model, **counts, "prediction_availability": 1.,
                                **score(rows, values), **diagnostics[model]})
            if scope in {"all", "confirmed"}:
                pairs.append({**details, "candidate": HYBRID, "comparator": DIRECT,
                              **pair_record(rows, estimates[HYBRID], estimates[DIRECT], {}, BOOTSTRAP_REPEATS),
                              **diagnostics[HYBRID], **{f"comparator_{key}": val for key, val in diagnostics[DIRECT].items()}})
    return pd.DataFrame(records), pd.DataFrame(pairs)


def render_report(metrics, pairs):
    values = metrics.set_index(["scope", "model"])
    direct, hybrid = (values.loc[("all", model)] for model in (DIRECT, HYBRID))
    pair = pairs.loc[pairs.scope.eq("all")].iloc[0]
    lines = ["# Ручная сверка малых месячных меток", "",
             "Сохранены два калиброванных прогноза исходного протокола. По решению пользователя обе границы суммы у вакансий № 4–13 умножены на 1 000. Остальные девять меток исключены из месячной точечной цели. Для всех десяти исправлений месяц сохраняет статус допущения. Точечная метка равна середине исправленной вилки.", "",
             "| Шаг | Вакансий | MAPE прямого ансамбля | MAPE гибрида |",
             "| --- | ---: | ---: | ---: |"]
    for scope, title in (("original", "Исходные метки"), ("exclude_only", "После исключения девяти"),
                         ("all", "После исключения и пересчёта десяти")):
        a, b = (values.loc[(scope, model)] for model in (DIRECT, HYBRID))
        lines.append(f"| {title} | {number(a.n_vacancies, 0)} | {percent(a.mape)} | {percent(b.mape)} |")
    lines.extend(["", "| Метрика после сверки | Прямой ансамбль | Гибрид |", "| --- | ---: | ---: |"])
    for name, field in (("Pinball, ₽/месяц", "pinball"), ("Pinball P25, ₽/месяц", "pinball_p25"),
                        ("Pinball P50, ₽/месяц", "pinball_p50"), ("Pinball P75, ₽/месяц", "pinball_p75"),
                        ("MAE P50, ₽/месяц", "mae"), ("Медианная абсолютная ошибка, ₽/месяц", "medae"),
                        ("Медианная относительная ошибка", "median_ape"), ("WAPE", "wape"),
                        ("Покрытие P25–P75", "coverage"), ("Ширина P25–P75, ₽/месяц", "width")):
        fmt = percent if field in {"median_ape", "wape", "coverage"} else number
        lines.append(f"| {name} | {fmt(direct[field])} | {fmt(hybrid[field])} |")
    low = values.loc[("below_10000", HYBRID)]
    share = low.mape * low.n_vacancies / (hybrid.mape * hybrid.n_vacancies)
    lines.extend(["", f"На обоих прогнозах совпадают {number(pair.n_vacancies, 0)} ID от {number(pair.n_employers, 0)} работодателей. Разница pinball гибрида и прямого ансамбля {number(pair.delta)} ₽/месяц. Парный 95%-й интервал по группам лежит от {number(pair.ci_low)} до {number(pair.ci_high)} ₽/месяц.", "",
                  f"У {number(low.n_vacancies, 0)} оставшихся меток ниже 10 000 ₽. На них приходится {percent(share)} суммы относительных ошибок гибрида. Веса моделей и поправки калибровки взяты из исходного обучения. Изменения метрик между шагами отражают решения по меткам. Сравнение моделей использует одни и те же исправленные факты.", "",
                  "## Снимок для обучения", "",
                  "Снимок содержит рабочий набор точечных месячных меток на руки и исходные групповые разбиения. Для фиксированного переобучения можно повторно использовать признаки и эмбеддинги исходного эксперимента. Происхождение меток и ручные поправки используются для аудита целей. Текущая оценка выполнена на уже просмотренных отложенных группах.", "",
                  "[Снимок меток](training_labels.csv) · [Решения по 19 вакансиям](label_review.csv) · [Разбиение](split_vacancies.csv.gz) · [Отложенные прогнозы](rescored_oof.csv.gz) · [Все метрики](metrics.csv) · [Паспорт](experiment.json)", ""])
    return "\n".join(lines)


def run(output):
    started, cpu_started = time.perf_counter(), time.process_time()
    path, input_hashes, protocol = frozen_inputs()
    before, labels, decisions, keep, corrected = review_labels(path)
    forecasts, models = frozen_forecasts(before)
    metrics, pairs = summarize(before, labels, models, keep, corrected)
    roles = read_table(SOURCE / "split_vacancies.csv.gz").merge(labels[KEY[:2]], on=KEY[:2], validate="many_to_one")
    if not roles.groupby(KEY[:2]).fold.nunique().eq(3).all() or len(roles) != 3 * len(labels):
        raise ValueError("The training snapshot lost a frozen fold or vacancy")
    refs = labels[[*KEY, "target_value", "amount_provenance"]]
    rescored = forecasts.rename(columns={"target_value": "target_before_review"}).merge(refs, on=KEY, validate="many_to_one")

    tables = {
        "label_review.csv": decisions, "training_labels.csv": labels.drop(columns="_vacancy_code"),
        "split_vacancies.csv.gz": roles, "rescored_oof.csv.gz": rescored,
        "metrics.csv": metrics, "paired_comparisons.csv": pairs,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(output / name, index=False, lineterminator="\n", compression=compression)
    verify_vacancy_split(output, rescored)
    (output / "README.md").write_text(render_report(metrics, pairs), encoding="utf-8", newline="\n")
    result = pairs.loc[pairs.scope.eq("all")].iloc[0]
    manifest = {
        "experiment_id": MONTH_LABEL_REVIEW, "experiment_kind": "monthly_label_review",
        "parent_experiment": MONTH_HOUR, "stage": "rescore_frozen_predictions_on_user_reviewed_labels",
        "data_snapshot_sha256": protocol["snapshot_sha256"], "input_sha256": input_hashes,
        "training_labels": "training_labels.csv", "group_split": "split_vacancies.csv.gz",
        "feature_cache_directory": "work/salary_month_hour_study",
        "preserved_feature_cache_sha256": protocol["frozen_input_cache_sha256"],
        "review": {"multiply_by_1000": 10, "excluded": 9, "original_support": len(before),
                   "reviewed_support": len(labels), "confirmed_periods": int(labels.confirmed.sum())},
        "primary": {"candidate": HYBRID, "comparator": DIRECT, "n_vacancies": int(result.n_vacancies),
                    "pinball": float(result.pinball), "comparator_pinball": float(result.comparator_pinball),
                    "mape": float(result.mape), "comparator_mape": float(result.comparator_mape),
                    "pinball_ci95": [float(result.ci_low), float(result.ci_high)]},
        "bootstrap_repeats": BOOTSTRAP_REPEATS, "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "artifacts_sha256": {name: sha(output / name) for name in [*tables, "README.md"]},
        "reproduce": "python -m utils.review_monthly_salary_labels", "implementation_sha256": sha(Path(__file__)),
    }
    (output / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["primary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
