"""Measure workload feature ablations on the frozen monthly employer folds."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_results import MONTH_TRAINING_SNAPSHOT, read_json
from ML.text_features.workload import card_days, workload_text
from utils.month_hour_features import component, tfidf_compact
from utils.month_hour_models import FIXED, fit_cat, safe_prediction, weighted_quantiles
from utils.prepare_hourly_salary_study import HOURS, hours_bounds
from utils.prepare_month_hour_hybrid import CYCLE_FIELDS, DAY_FIELD, weekly_schedule
from utils.review_monthly_salary_labels import EXPERIMENTS, HYBRID, sha
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, QCOLS, QUANTILES, ROOT, multiplicities, normalized,
    pair_record, populations, read_table, score, validated_models, verify_vacancy_split,
)


SOURCE = EXPERIMENTS / MONTH_TRAINING_SNAPSHOT
OUTPUT = EXPERIMENTS / "2026-12-04_salary_workload_mape"
IDS = KEY[:2]
CARD_COLUMNS = ["card_day_hours_low", "card_day_hours_high", "card_week_days_low", "card_week_days_high"]
TEXT_COLUMNS = ["text_week_days_low", "text_week_days_high", "text_day_hours_low", "text_day_hours_high", "text_short_day"]
SPECS = {
    "conditions": ("conditions", "raw"), "card_workload": ("card_workload", "raw"),
    "text": ("text", "raw"), "text_card_workload": ("text_card_workload", "raw"),
    "text_workload": ("text_workload", "raw"), "text_log": ("text", "log"),
    "text_workload_log": ("text_workload", "log"),
}
PROBES = {"7649873537": ("450-600", "900-1200"), "4486214179": ("5к", "9к"),
          "8438857409": ("3500", "7200"), "8354289050": ("4.000", "8.000"),
          "8488844679": ("5000", "8000")}


def workload_frame(raw):
    records = []
    for daily, days, shifts, cycle, description in raw[[HOURS, DAY_FIELD, *CYCLE_FIELDS, "description"]].itertuples(
        index=False, name=None,
    ):
        hours = hours_bounds(daily) or (None, None)
        days_range = card_days(days)
        if days_range[0] is None:
            per_week, _ = weekly_schedule(days, shifts, cycle)
            days_range = (float(per_week),) * 2 if per_week is not None else days_range
        records.append([*hours, *days_range, *workload_text(description)])
    return pd.DataFrame(records, index=raw.index, columns=[*CARD_COLUMNS, *TEXT_COLUMNS], dtype=float)


def build_inputs(passport, labels):
    cache = ROOT / passport["feature_cache_directory"]
    snapshot, digest = next((ROOT / path, digest) for path, digest in passport["source_data_sha256"].items()
                            if path.startswith("work/") and path.endswith(".csv"))
    inputs = {snapshot: digest, **{cache / name: passport["feature_cache_sha256"][name]
                                  for name in ("cards.parquet", "conditions.parquet", "text.parquet")}}
    for path, expected in inputs.items():
        if sha(path) != expected:
            raise ValueError(f"Changed input: {path}")
    raw = pd.read_csv(snapshot, dtype=dict.fromkeys(IDS, str), keep_default_na=False,
                      usecols=[*IDS, "description", HOURS, DAY_FIELD, *CYCLE_FIELDS])
    raw = labels[[*IDS, "vacancy"]].merge(raw, on=IDS, validate="one_to_one").set_index("vacancy")
    index = raw.index
    card = pd.read_parquet(cache / "cards.parquet").loc[index]
    conditions = card.join(pd.read_parquet(cache / "conditions.parquet").loc[index])
    text = pd.read_parquet(cache / "text.parquet").loc[index, "text"]
    workload = workload_frame(raw)
    probes = raw.loc[raw.id.isin(PROBES)].copy()
    for vacancy, row in probes.iterrows():
        old, new = PROBES[row.id]
        if old not in row.description:
            raise ValueError(f"Missing probe amount in {row.id}")
        probes.loc[vacancy, "description"] = row.description.replace(old, new)
    replacement = workload_frame(probes)
    if not workload.loc[replacement.index].equals(replacement):
        raise ValueError("Changing a quoted amount changed the workload features")
    return card, conditions, text, workload, replacement, inputs


def fold_model_frames(conditions, text, workload, train):
    compact = [component(text.index, f"compact_{name}", svd.transform(tfidf.transform(text)))
               for name, (tfidf, svd) in tfidf_compact(text, train.vacancy.to_numpy()).items()]
    base = conditions.join(compact)
    return {"conditions": conditions, "card_workload": conditions.join(workload[CARD_COLUMNS]),
            "text": base, "text_card_workload": base.join(workload[CARD_COLUMNS]),
            "text_workload": base.join(workload)}


def fit_fold(fold, roles, labels, conditions, text, workload):
    parts = roles.merge(labels, on=[*IDS, "group"], validate="one_to_one")
    train, tune, calibrate, test = [parts.loc[parts.split.eq(role)] for role in ("train", "tune", "calibration", "test")]
    matrices = fold_model_frames(conditions, text, workload, train)
    predictions, trials, tunes, trained = [], [], {}, {}

    def save(name, values):
        frame = test[[*KEY, "group", "fold", "weight", "target_value"]].assign(model=name)
        frame[QCOLS] = values
        predictions.append(frame)

    for model, (features, scale) in SPECS.items():
        started, cpu_started = time.perf_counter(), time.process_time()
        params = {**FIXED, "target": scale}
        fitted = fit_cat(matrices[features], train, params, threads=3, seed=261204 + fold)
        tunes[model] = score(tune, fitted(tune))
        trained[model] = fitted
        trials.append({"fold": fold, "model": model, "features": features, "parameters": json.dumps(params),
                       "n_train": len(train), "n_tune": len(tune), "n_test": len(test),
                       "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                       "status": "complete", **{f"tune_{k}": v for k, v in tunes[model].items()}})

    winner = min(trained, key=lambda model: (tunes[model]["mape"], tunes[model]["pinball"]))
    residuals = calibrate.target_value.to_numpy()[:, None] - trained[winner](calibrate)
    cap = .15 * float(np.median(calibrate.target_value))
    offsets = np.clip([.5 * weighted_quantiles(residuals[:, i], calibrate.weight.to_numpy(), [q])[0]
                       for i, q in enumerate(QUANTILES)], -cap, cap)
    for model, fitted in trained.items():
        save(model, fitted(test))
    save("selected_on_mape", trained[winner](test))
    save("selected_calibrated", safe_prediction(trained[winner](test) + offsets, len(test)))
    return predictions, trials, {"fold": fold, "selected_by_tune_mape": winner, "n_calibration": len(calibrate),
                                  "calibration_offsets": offsets.tolist()}


def mape_interval(labels, candidate, comparator):
    y = labels.target_value.to_numpy()
    delta = (np.abs(y - candidate[:, 1]) - np.abs(y - comparator[:, 1])) / y
    groups, keys = pd.factorize(labels.group, sort=True)
    counts = multiplicities(len(keys), BOOTSTRAP_REPEATS)
    samples = (counts @ np.bincount(groups, weights=delta)) / (counts @ np.bincount(groups))
    return np.quantile(samples, [.025, .975])


def scores(labels, models, card, workload):
    by_id = workload.loc[labels.vacancy.to_numpy()]
    part = card.loc[labels.vacancy.to_numpy(), "Занятость"].eq("частичная").to_numpy()
    remote = labels["mode"].eq("remote").to_numpy()
    scopes = {"all": np.ones(len(labels), dtype=bool), "confirmed_month": labels.confirmed.to_numpy(),
              "remote": remote, "remote_part_time": remote & part,
              "part_time_card": part, "courier": labels.profession.eq("Курьер").to_numpy(),
              "text_workload": by_id[TEXT_COLUMNS[:-1]].notna().any(axis=1).to_numpy(),
              "low_target_diagnostic": labels.target_value.lt(50000).to_numpy()}
    metrics = [{"track": "monthly", "metric_unit": "month", "scope": scope, "model": name,
                **populations(labels.loc[mask]), **score(labels.loc[mask], predictions[mask]),
                "prediction_availability": 1.0}
               for scope, mask in scopes.items() if mask.any() for name, predictions in models.items()]
    pairs = []
    for candidate, comparator in (("card_workload", "conditions"), ("text_card_workload", "text"),
                                  ("text_workload", "text"), ("text_workload", "text_card_workload"),
                                  ("text_workload_log", "text_log"), ("selected_on_mape", "frozen_hybrid"),
                                  ("selected_calibrated", "frozen_hybrid")):
        result = pair_record(labels, models[candidate], models[comparator], {}, BOOTSTRAP_REPEATS)
        low, high = mape_interval(labels, models[candidate], models[comparator])
        pairs.append({"scope": "all", "candidate": candidate, "comparator": comparator,
                      "mape_delta_ci_low": low, "mape_delta_ci_high": high, **result})
    return pd.DataFrame(metrics), pd.DataFrame(pairs)


def run():
    started, cpu_started = time.perf_counter(), time.process_time()
    passport_path = SOURCE / "experiment.json"
    passport = read_json(passport_path)
    source_files = ("training_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz")
    for name in source_files:
        if sha(SOURCE / name) != passport["artifacts_sha256"][name]:
            raise ValueError(f"Changed frozen data: {name}")
    labels = normalized(read_table(SOURCE / source_files[0]))
    labels["_vacancy_code"] = np.arange(len(labels))
    roles = normalized(read_table(SOURCE / source_files[1]))[[*IDS, "fold", "group", "split"]]
    card, conditions, text, workload, replacement, inputs = build_inputs(passport, labels)
    old = normalized(read_table(SOURCE / source_files[2]))
    frozen = old.loc[old.model.eq(HYBRID), [*KEY, "group", "fold", "weight", "target_value"] + QCOLS]
    forecasts, trials, locks = [frozen.assign(model="frozen_hybrid")], [], []
    with threadpool_limits(limits=3):
        for fold, split in roles.groupby("fold"):
            p, t, lock = fit_fold(fold, split, labels, conditions, text, workload)
            forecasts.extend(p)
            trials.extend(t)
            locks.append(lock)
            print(f"Fold {fold}: validation MAPE selected {lock['selected_by_tune_mape']}", flush=True)
        forecasts = pd.concat(forecasts, ignore_index=True)
        verify_vacancy_split(SOURCE, forecasts)
        models = validated_models(labels, forecasts)
        if any(not np.isfinite(values).all() for values in models.values()):
            raise ValueError("Each candidate must predict every held vacancy")
        metrics, pairs = scores(labels, models, card, workload)

    cases = forecasts.merge(labels.loc[labels.vacancy.isin(replacement.index), [*IDS, "vacancy"]], on=IDS)
    evidence = labels[[*IDS, "vacancy"]].merge(workload, left_on="vacancy", right_index=True, validate="one_to_one")
    tables = {"predictions_oof.csv.gz": forecasts, "workload_features.csv.gz": evidence, "metrics.csv": metrics,
              "paired_comparisons.csv": pairs, "trials.csv": pd.DataFrame(trials), "cases.csv": cases}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(OUTPUT / name, index=False, compression=compression, lineterminator="\n")
    (OUTPUT / "selection_lock.json").write_text(json.dumps(locks, indent=2) + "\n", encoding="utf-8")
    inputs.update({SOURCE / name: passport["artifacts_sha256"][name] for name in source_files})
    inputs[passport_path] = sha(passport_path)
    manifest = {"experiment_id": OUTPUT.name, "parent_experiment": MONTH_TRAINING_SNAPSHOT,
                "stage": "grouped_workload_ablation", "n_vacancies": len(labels),
                "feature_invariance_test_ids": list(PROBES), "train_only_tfidf": True,
                "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                "reproduce": "python -m utils.benchmark_monthly_workload",
                "input_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in inputs.items()},
                "implementation_sha256": {name: sha(ROOT / name) for name in (
                    "utils/benchmark_monthly_workload.py", "ML/text_features/workload.py")},
                "artifacts_sha256": {name: sha(OUTPUT / name) for name in (*tables, "selection_lock.json")}}
    (OUTPUT / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(metrics.loc[metrics.scope.eq("all"), ["model", "mape", "pinball", "mae", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    run()
