"""Compare a weighted absolute-error point predictor on the fixed monthly folds."""

from __future__ import annotations

import json
from pathlib import Path
import time

from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd

from ML.experiment_results import MONTH_TRAINING_SNAPSHOT, MONTH_WORKLOAD
from utils.month_hour_models import FIXED
from utils.review_monthly_salary_labels import EXPERIMENTS, sha
from utils.summarize_month_hour_hybrid import ROOT


OUTPUT = EXPERIMENTS / MONTH_WORKLOAD / "point_objective"
SNAPSHOT = EXPERIMENTS / MONTH_TRAINING_SNAPSHOT
CACHE = ROOT / "work/salary_month_hour_study"
IDS = ["source", "id"]
COURIER = "7649873537"
THREADS = 2
SEED = 261204
CANDIDATES = {
    "cat_mae": (0.0, 0),
    "cat_inverse_035_floor10k": (0.35, 10000),
    "cat_inverse_065_floor10k": (0.65, 10000),
    "cat_inverse_100_floor10k": (1.0, 10000),
    "cat_inverse_100_exact": (1.0, 0),
}
PARAMS = {key: value for key, value in FIXED.items() if key != "target"}


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(name):
    return pd.read_csv(SNAPSHOT / name, dtype={"id": str})


def measure(actual, prediction):
    error = prediction - actual
    return {
        "mae": float(np.abs(error).mean()), "mape_pct": float((np.abs(error) / actual).mean() * 100),
        "signed_error_rub": float(error.mean()), "signed_error_pct": float((error / actual).mean() * 100),
        "overprediction_pct": float((error > 0).mean() * 100), "median_prediction": float(np.median(prediction)),
    }


def best_factor(actual, prediction):
    # MAPE(a * prediction) equals weighted absolute loss in a.
    order = np.argsort(actual / prediction)
    weight = (prediction / actual)[order]
    median = order[np.searchsorted(weight.cumsum(), weight.sum() / 2.)]
    return float(np.clip(actual[median] / prediction[median], .70, 1.15))


def validate_inputs():
    passport = json.loads((SNAPSHOT / "experiment.json").read_text(encoding="utf-8"))
    inputs = {
        **{SNAPSHOT / fn: passport["artifacts_sha256"][fn] for fn in
           ("training_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz")},
        **{CACHE / fn: passport["feature_cache_sha256"][fn] for fn in ("cards.parquet", "conditions.parquet")},
    }
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError(f"Snapshot SHA-256 mismatch for {path.name}")
    expected = {path.relative_to(ROOT).as_posix(): digest for path, digest in inputs.items()}
    write_json("protocol.json", {
        "inputs_sha256": expected,
        "configuration": dict(PARAMS, loss_function="MAE", thread_count=THREADS, random_seed=SEED),
        "branches_power_and_floor": CANDIDATES,
        "selection": "Minimum MAPE on tune for each fold, ties by fixed candidate order.",
        "multiplicative_calibration": "Independent fold calibration groups, MAPE-optimal factor clipped to [0.70, 1.15].",
        "dataset_unit": "RUB/month, one row per vacancy",
    })


def fit_and_predict(train, features, power, floor):
    actual = train.target_value.to_numpy()
    scale = np.median(actual)
    weight = train.weight.to_numpy() * (scale / np.maximum(actual, floor)) ** power
    categoricals = list(features.select_dtypes(include=["object", "string", "category"]).columns)
    params = dict(PARAMS, loss_function="MAE", allow_writing_files=False, verbose=False,
                  thread_count=THREADS, random_seed=SEED)
    pool = Pool(features.loc[train.vacancy], actual / scale, cat_features=categoricals, weight=weight / weight.mean())
    model = CatBoostRegressor(**params).fit(pool)

    def predictor(rows):
        return np.maximum(scale * model.predict(features.loc[rows.vacancy], thread_count=THREADS), 1.)

    return predictor


def train_models(labels, role_map, features):
    validations, locks, plans = [], [], []
    for fold, roles in role_map.groupby("fold", sort=True):
        for field in ("group", "employer"):
            if roles.groupby(field).split.nunique().gt(1).any():
                raise ValueError(f"Overlapping {field} in fold {fold}")
        fold_rows = labels.merge(roles[[*IDS, "split"]], on=IDS, validate="one_to_one")
        parts = {key: part for key, part in fold_rows.groupby("split")}
        train, tune, cal = (parts[name] for name in ("train", "tune", "calibration"))
        models, losses = {}, {}
        for name, (power, floor) in CANDIDATES.items():
            start, cpu = time.perf_counter(), time.process_time()
            predictor = fit_and_predict(train, features, power, floor)
            metrics = measure(tune.target_value.to_numpy(), predictor(tune))
            models[name], losses[name] = predictor, metrics["mape_pct"]
            validations.append({"fold": int(fold), "model": name, "train_vacancies": len(train),
                                "tune_vacancies": len(tune), "wall_seconds": time.perf_counter() - start,
                                "cpu_seconds": time.process_time() - cpu, **metrics})
            print(f"fold={fold}, {name}, tune MAPE={metrics['mape_pct']:.2f}", flush=True)
        chosen = min(losses, key=losses.__getitem__)
        factors = {name: best_factor(cal.target_value.to_numpy(), models[name](cal)) for name in ("cat_mae", chosen)}
        locks.append({"fold": int(fold), "picked": chosen, "calibration_factors": factors})
        plans.append((int(fold), parts["test"], models, chosen, factors))
    pd.DataFrame(validations).to_csv(OUTPUT / "validation.csv", index=False)
    write_json("selection_lock.json", locks)
    return plans


def evaluate(predictions):
    slices = {
        "all": np.ones(len(predictions), dtype=bool),
        "part_time": predictions['mode'].eq("part_time"),
        "remote": predictions['mode'].eq("remote"),
        "courier": predictions.profession.eq("Курьер"),
        "confirmed_month": predictions.confirmed,
        "under_30k": predictions.target_value.lt(30000),
        "at_least_30k": predictions.target_value.ge(30000),
        "at_least_200k": predictions.target_value.ge(200000),
    }
    columns = ["frozen_hybrid", *CANDIDATES, "cat_mae_calibrated", "cat_tune", "cat_tune_calibrated"]
    splits = []
    for slice_name, mask in slices.items():
        rows = predictions.loc[mask]
        for model in columns:
            splits.append({"slice": slice_name, "model": model, "n": len(rows), "n_groups": rows.group.nunique(),
                           **measure(rows.target_value.to_numpy(), rows[model].to_numpy())})
    pd.DataFrame(splits).to_csv(OUTPUT / "metrics.csv", index=False)
    ape = predictions[columns].sub(predictions.target_value, axis=0).abs().div(predictions.target_value, axis=0) * 100.
    delta = ape.drop(columns="frozen_hybrid").sub(ape.frozen_hybrid, axis=0)
    group_delta = delta.groupby(predictions.group).sum()
    sizes = delta.groupby(predictions.group).size().reindex(group_delta.index).to_numpy()
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(sizes), size=(2000, len(sizes)))
    group_weights = np.stack([np.bincount(sample, minlength=len(sizes)) for sample in samples])
    boot = (group_weights @ group_delta.to_numpy()) / (group_weights @ sizes)[:, None]
    intervals = np.quantile(boot, [.025, .975], axis=0)
    paired = pd.DataFrame({"model": delta.columns, "delta_pp_vs_frozen": delta.mean(),
                           "lower_95_pp": intervals[0], "upper_95_pp": intervals[1]})
    paired.to_csv(OUTPUT / "paired.csv", index=False)


def main():
    started, cpu_started = time.perf_counter(), time.process_time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    validate_inputs()
    labels = read("training_labels.csv")
    roles = read("split_vacancies.csv.gz")
    if len(labels) != 7300 or labels.id.duplicated().any() or not labels.target_value.gt(0).all():
        raise ValueError("Training snapshot does not contain 7300 unique positive labels")
    features = pd.read_parquet(CACHE / "cards.parquet").join(pd.read_parquet(CACHE / "conditions.parquet"))
    plans = train_models(labels, roles, features)
    frozen = read("rescored_oof.csv.gz").query("model == 'selected_calibrated'")
    forecasts = []
    for fold, rows, models, chosen, factors in plans:
        test = rows[[*IDS, "group", "target_value", "mode", "profession", "confirmed"]].copy()
        test["fold"] = fold
        for name, predictor in models.items():
            test[name] = predictor(rows)
        test["cat_mae_calibrated"] = test.cat_mae * factors["cat_mae"]
        test["cat_tune"] = test[chosen]
        test["cat_tune_calibrated"] = test.cat_tune * factors[chosen]
        forecasts.append(test)
    predictions = pd.concat(forecasts, ignore_index=True).merge(
        frozen[[*IDS, "group", "fold", "p50"]].rename(columns={"p50": "frozen_hybrid"}),
        on=[*IDS, "group", "fold"], validate="one_to_one")
    if len(predictions) != len(labels) or not np.isfinite(predictions.frozen_hybrid).all():
        raise ValueError("Comparisons do not cover the same held vacancies")
    predictions.to_csv(OUTPUT / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    evaluate(predictions)
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    protocol.update({"reproduce": "python -m utils.benchmark_monthly_ape_point",
                     "implementation_sha256": sha(Path(__file__)),
                     "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                     "artifacts_sha256": {name: sha(OUTPUT / name) for name in (
                         "validation.csv", "selection_lock.json", "predictions.csv.gz", "metrics.csv", "paired.csv")}})
    write_json("protocol.json", protocol)
    print(pd.read_csv(OUTPUT / "metrics.csv").query("slice == 'all'").to_string(index=False), flush=True)
    print(predictions.loc[predictions.id.eq(COURIER)].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
