"""Verify the M4 net-month experiment, or retrain it into a separate directory."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ML.normalized_salary.data import condition_block, prepare_rows, sha256
from ML.normalized_salary.run import CATBOOST_PARAMS, MODELS, QUANTILES, feature_frame, weighted_quantile
from utils.prepare_hourly_salary_study import ROOT, SOURCE, SOURCE_SHA, load_source


EXPERIMENTS = ROOT / "ML/experiments"
SNAPSHOT = EXPERIMENTS / "2026-12-04_salary_month_training_snapshot"
LABELS = SNAPSHOT / "training_labels.csv"
SPLIT = SNAPSHOT / "split_vacancies.csv.gz"
BASELINE = EXPERIMENTS / "2026-12-04_salary_workload_mape/hybrid_calibration/predictions.csv.gz"
REPORT = EXPERIMENTS / "2026-12-04_salary_m4_monthly_net"
KEY = ["source", "id"]
PAIR = [*KEY, "group", "fold", "scenario"]
QCOLS = ["p25", "p50", "p75"]
SCALED = [f"mape_{column}" for column in QCOLS]
MODEL = next(spec for spec in MODELS if spec["name"] == "M4_catboost_card_conditions")
MODELS_TO_SCORE = {"m4_net": QCOLS, "m4_net_mape_scaled": SCALED}


def read_csv(path):
    return pd.read_csv(path, dtype={"id": str}, float_precision="round_trip")


def read_inputs():
    labels = pd.read_csv(LABELS, dtype={"id": str})
    roles = read_csv(SPLIT)
    if len(labels) != 7300 or labels.duplicated(KEY).any() or not labels["tax"].eq("net").all():
        raise ValueError("Expected the frozen 7,300 monthly net vacancy labels")
    if len(roles) != 3 * len(labels) or roles.duplicated(["fold", *KEY]).any():
        raise ValueError("Expected all vacancies once per fold")
    if (roles.groupby(["fold", "group"])["split"].nunique() != 1).any():
        raise ValueError("An employer group crosses roles within a fold")
    return labels, roles


def vacancy_features(labels):
    if not SOURCE.exists():
        load_source()
    if sha256(SOURCE) != SOURCE_SHA:
        raise ValueError("The vacancy CSV differs from the frozen source snapshot")
    cards = labels[KEY].merge(pd.read_csv(SOURCE, dtype=str), on=KEY, how="left", validate="one_to_one")
    if cards.title.isna().any():
        raise ValueError("Missing card in the frozen source snapshot")
    normalized = prepare_rows(cards, print_stats=False)
    if len(normalized) != len(cards) or normalized.duplicated(KEY).any():
        raise ValueError("Expected one native pay-format record per vacancy")
    fields = ["salary_unit", "salary_shape", "salary_tax", "hours_variant"]
    cards = cards.merge(normalized[[*KEY, *fields]], on=KEY, validate="one_to_one")
    cards["vacancy_key"] = cards.source + ":" + cards.id
    return feature_frame(cards, condition_block(cards), MODEL)


def train_fold(labels, roles, matrix, cats, fold, threads):
    from catboost import CatBoostRegressor, Pool

    partition = labels[KEY].merge(roles.loc[roles.fold.eq(fold), [*KEY, "split"]],
                                  on=KEY, how="left", validate="one_to_one")["split"]
    train, tune, cal, test = [partition.eq(role).to_numpy()
                               for role in ("train", "tune", "calibration", "test")]
    y = np.log(labels.target_value.to_numpy())
    w = labels.weight.to_numpy(dtype=float)
    model = CatBoostRegressor(**(CATBOOST_PARAMS | {"thread_count": threads}))

    def pool(mask):
        return Pool(matrix.loc[mask], y[mask], cat_features=cats, weight=w[mask] / w[mask].mean(),
                    thread_count=threads)

    model.fit(pool(train), eval_set=pool(tune), use_best_model=True)
    raw = model.predict(Pool(matrix, cat_features=cats, thread_count=threads), thread_count=threads)
    raw = np.sort(raw, axis=1)
    shifts = [weighted_quantile(y[cal] - raw[cal, i], w[cal], q) for i, q in enumerate(QUANTILES)]
    prediction = np.exp(np.sort(raw + shifts, axis=1))
    true, point = np.exp(y[cal]), prediction[cal, 1]
    ratios = true / point
    weights = w[cal] * point / true
    order = np.argsort(ratios)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    scale = float(np.clip(ratios[order[middle]], .60, 1.15))
    result = labels.loc[test, [*KEY, "group", "scenario", "target_value", "weight", "mode", "confirmed"]].copy()
    result["fold"] = fold
    result[QCOLS] = prediction[test]
    result[SCALED] = prediction[test] * scale
    settings = {"fold": int(fold), "train_vacancies": int(train.sum()), "tune_vacancies": int(tune.sum()),
                "calibration_vacancies": int(cal.sum()), "test_vacancies": int(test.sum()),
                "trees": model.tree_count_, "log_shifts": shifts, "mape_scale": scale}
    return result, settings


def score(frame, cols):
    weights = frame.weight.to_numpy()
    y = frame.target_value.to_numpy()
    values = frame[cols].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values, axis=1) < 0).any():
        raise ValueError("Invalid or crossing quantile predictions")
    error = y[:, None] - values
    ae = abs(error[:, 1])
    ape = ae / y
    tau = np.asarray(QUANTILES)
    return {
        "n_vacancies": len(frame),
        "mape_pct": 100 * np.average(ape, weights=weights),
        "median_ape": weighted_quantile(ape, weights, .5),
        "mae_rub": np.average(ae, weights=weights),
        "pinball_rub": np.average(np.maximum(error * tau, error * (tau - 1)).mean(axis=1), weights=weights),
        "coverage": np.average((y >= values[:, 0]) & (y <= values[:, 2]), weights=weights),
    }


def metrics(prediction, labels, roles):
    expected = roles.loc[roles.split.eq("test"), PAIR].merge(
        labels[[*KEY, "target_value", "weight", "mode", "confirmed"]], on=KEY, validate="one_to_one")
    verified = [*PAIR, "target_value", "weight", "mode", "confirmed"]
    pd.testing.assert_frame_equal(prediction[verified].sort_values(KEY).reset_index(drop=True),
                                  expected[verified].sort_values(KEY).reset_index(drop=True),
                                  check_dtype=False, atol=1e-8, rtol=0)
    archive = read_csv(BASELINE)
    candidates = [(name, prediction, cols) for name, cols in MODELS_TO_SCORE.items()]
    for name in ("frozen_hybrid", "global_mape_scale"):
        old = archive.loc[archive.model.eq(name)]
        part = expected.merge(old[[*PAIR, *QCOLS, "target_value", "weight"]], on=PAIR, validate="one_to_one",
                              suffixes=("", "_archive"))
        if len(part) != len(labels):
            raise ValueError(f"Incomplete archived predictions for {name}")
        for column in ("target_value", "weight"):
            np.testing.assert_allclose(part[column], part[f"{column}_archive"], rtol=0, atol=1e-8)
        candidates.append((name, part, QCOLS))
    records = []
    for model, frame, cols in candidates:
        slices = {"all_7300": frame, "confirmed_month": frame.loc[frame.confirmed]}
        slices.update({f"mode:{mode}": part for mode, part in frame.groupby("mode", sort=True)})
        slices.update({f"fold:{fold + 1}": part for fold, part in frame.groupby("fold", sort=True)})
        for scope, part in slices.items():
            records.append({"task": "point__month", "scope": scope, "model": model, **score(part, cols)})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", type=Path, metavar="OUTPUT_DIR",
                        help="train three folds and write new artifacts into an empty directory")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    labels, roles = read_inputs()
    if args.retrain is None:
        passport = json.loads((REPORT / "experiment.json").read_text(encoding="utf-8"))
        for path, digest in passport["inputs_sha256"].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"Experiment input changed: {path}")
        for path, digest in passport["artifacts_sha256"].items():
            if sha256(REPORT / path) != digest:
                raise ValueError(f"Experiment artifact changed: {path}")
        result = metrics(read_csv(REPORT / "predictions_oof.csv.gz"), labels, roles)
        pd.testing.assert_frame_equal(result, read_csv(REPORT / "metrics.csv"), rtol=1e-10, atol=1e-8)
    else:
        output = args.retrain
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError("Choose an empty output directory for the retraining run")
        matrix, cats, _ = vacancy_features(labels)
        parts, settings = [], []
        for fold in sorted(roles.fold.unique()):
            prediction, fit = train_fold(labels, roles, matrix, cats, fold, args.threads)
            parts.append(prediction)
            settings.append(fit)
            print(f"Fold {fold + 1}: {fit['trees']} trees, scale {fit['mape_scale']:.6f}", flush=True)
        prediction = pd.concat(parts, ignore_index=True)
        (output / "predictions_oof.csv.gz").write_bytes(gzip.compress(
            prediction.to_csv(index=False, lineterminator="\n").encode("utf-8"), mtime=0))
        (output / "folds.json").write_bytes((json.dumps(settings, indent=2) + "\n").encode("utf-8"))
        result = metrics(prediction, labels, roles)
        result.to_csv(output / "metrics.csv", index=False, lineterminator="\n")
    print(result.loc[result.scope.eq("all_7300")].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
