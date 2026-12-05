"""One monthly-net CatBoost for vacancies in the rotation segment."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ML.text_features.redaction import normalize_homoglyphs, strict_redact

from .data import VACANCIES
from .monthly_core import (
    COLUMNS, HASHES, KEY, apply_calibration, build_features, calibrate, fit_model,
    metrics, raw_predictions, read_benchmark, read_cards,
)
from .regular_monthly import card_text, text_features
from .regular_preprocess import index_clusters, offer_clusters, training_representatives, write_audit
from .run import weighted_quantile

ROTATION_FIELDS = ["Длительность вахты"]
ROTATION = "rotation"
PAIR = re.compile(
    r"(?:вахт\w*|график\w*)\s*(?:работы|вахты)?\s*[:—–-]?\s*(\d{1,3})\s*[/хx]\s*(\d{1,3})\b"
    r"|(\d{1,3})\s*(?:дн\w*|суток)\s*работ\w*[^\n.;]{0,18}?"
    r"(\d{1,3})\s*(?:дн\w*|суток)\s*отдых\w*",
)
DAYS = re.compile(r"\bвахт\w*\s*(?:от|на|длительностью)?\s*(\d{1,3})\s*(?:дн\w*|суток|смен\w*)")
PAID_HOURS = re.compile(
    r"(?:оплачиваем\w*|оплачивается)\s*[:—–-]?\s*(\d{1,2})\s*(?:час\w*|ч\b)"
    r"|(\d{1,2})\s*(?:час\w*|ч\b)\s*(?:оплачиваем\w*|оплачиваются)",
)
PACKAGE = re.compile(
    r"\b(?:45|60|75|90|120)\s+смен(?:\b|ы)\s*(?:от|до|[—–:\-])\s*[\d\s\xa0]{4,}",
    flags=re.IGNORECASE,
)
CONDITIONS = {
    "north": re.compile(r"крайн\w* север|северн\w* надбав|(?:янао|хмао)\b|заполяр"),
    "travel": re.compile(r"компенс\w* проезд|оплач\w* проезд|билет\w* за счет|бесплатн\w* проезд"),
    "camp": re.compile(r"вахтов\w* посел\w*|общежити\w*|модульн\w* городок"),
    "rest_pay": re.compile(r"оплач\w* межвахт\w*|межвахт\w* отдых оплач\w*"),
}


def in_rotation(cards):
    if "График" not in cards:
        raise ValueError("The rotation model needs the card schedule field (График)")
    return cards["График"].str.contains("вахт", case=False, na=False)


def number_options(value, low, high):
    if pd.isna(value):
        return []
    values = {int(x) for x in re.findall(r"\b\d{1,3}\b", str(value))}
    return sorted(x for x in values if low <= x <= high)


def range_features(prefix, values):
    if not values:
        return {prefix + "_min": np.nan, prefix + "_max": np.nan, prefix + "_count": 0}
    return {prefix + "_min": min(values), prefix + "_max": max(values),
            prefix + "_count": len(values)}


def workload_row(title, description, card_days, card_hours):
    raw = "\n".join(x for x in (title, description) if isinstance(x, str))
    safe = strict_redact(raw).casefold().replace("ё", "е")
    pairs = set()
    for match in PAIR.finditer(safe):
        work, rest = map(int, (value for value in match.groups() if value is not None))
        if 7 <= work <= 120 and 7 <= rest <= 120:
            pairs.add((work, rest))
    durations = number_options(card_days, 7, 120)
    text_days = {int(m.group(1)) for m in DAYS.finditer(safe) if 7 <= int(m.group(1)) <= 120}
    shift_hours = number_options(card_hours, 3, 24)
    paid_hours = {int(next(value for value in m.groups() if value is not None))
                  for m in PAID_HOURS.finditer(safe)}
    paid_hours = {hours for hours in paid_hours if 3 <= hours <= 24}
    result = {
        **range_features("rotation_card_days", durations),
        **range_features("rotation_text_days", text_days),
        **range_features("rotation_shift_hours", shift_hours),
        **range_features("rotation_paid_hours", paid_hours),
        "rotation_cycle_options": len(pairs),
    }
    if len(pairs) == 1:
        work, rest = next(iter(pairs))
        ratio = work / (work + rest)
    else:
        work = rest = ratio = np.nan
    hours = next(iter(paid_hours)) if len(paid_hours) == 1 else np.nan
    result.update(rotation_cycle_work_days=work, rotation_cycle_rest_days=rest,
                  rotation_work_fraction=ratio, rotation_calendar_paid_hours=ratio*hours*365.25/12)
    result.update({f"rotation_{name}": int(bool(pattern.search(safe)))
                   for name, pattern in CONDITIONS.items()})
    return result


def rotation_features(cards):
    base, cats = build_features(cards)
    fields = ["title", "description", *ROTATION_FIELDS, "Количество рабочих часов в день"]
    workloads = cards.reindex(columns=fields).itertuples(index=False, name=None)
    derived = pd.DataFrame([workload_row(*row) for row in workloads], index=base.index)
    return base.join(derived), cats


def load_rotation(args):
    labels, roles, raw = read_benchmark(args.raw, args.benchmark, args.roles)
    selected = in_rotation(raw)
    if not selected.equals(labels["mode"].eq(ROTATION)):
        raise ValueError("Benchmark routing disagrees with the structured rotation schedule")
    labels = labels.loc[selected].reset_index(drop=True)
    raw = raw.loc[selected].reset_index(drop=True)
    extra = pd.read_csv(args.raw, dtype=str, usecols=[*KEY, *ROTATION_FIELDS])
    raw = raw.merge(extra, on=KEY, how="left", validate="one_to_one")
    roles = roles.merge(labels[KEY], on=KEY, validate="many_to_one")
    if len(labels) != 2031:
        raise ValueError("Expected the pinned December rotation cohort")
    return labels, roles, raw


def evidence_weights(labels, package, fit):
    # The reference salary uses only the fit groups of this fold.
    typical = labels.target_value.loc[fit].median()
    relative = np.sqrt(typical / labels.target_value).clip(.5, 2.)
    reliability = np.where(package & ~labels.confirmed, .45, 1.)
    return labels.weight * relative * reliability


def fit_and_calibrate(x, cats, labels, training_weights, fit, tune, cal, threads, iterations=None):
    y = labels.target_value
    model = fit_model(x, cats, y, training_weights, fit, tune, threads, iterations=iterations)
    raw = raw_predictions(model, x.loc[cal], cats, threads)
    actual = y.loc[cal].to_numpy()
    weights = labels.weight.loc[cal].to_numpy()
    settings = calibrate(raw, actual, weights)
    _, calibrated = apply_calibration(raw, settings)
    residual = np.log(actual)[:, None] - np.log(calibrated[:, [0, 2]])
    settings["interval_shifts"] = [weighted_quantile(residual[:, index], weights, quantile)
                                   for index, quantile in enumerate((.25, .75))]
    return model, settings


def predict_calibrated(raw, settings):
    nominal, adjusted = apply_calibration(raw, settings)
    point = adjusted[:, 1]
    lower, upper = (adjusted[:, [0, 2]] * np.exp(settings["interval_shifts"])).T
    return nominal, np.column_stack([np.minimum(lower, point), point, np.maximum(upper, point)])


def rotation_report(data, nominal, adjusted, packages):
    variants = {
        "rotation_catboost_nominal": nominal,
        "rotation_catboost": adjusted,
        "m4_nominal": data[COLUMNS].to_numpy(),
        "m4_mape": data[["mape_" + name for name in COLUMNS]].to_numpy(),
    }
    scopes = {
        "all": np.ones(len(data), dtype=bool),
        "confirmed_month": data.confirmed.to_numpy(),
        "assumed_month": ~data.confirmed.to_numpy(),
        "package_signal": packages.to_numpy(),
    }
    y, w = data.target_value.to_numpy(), data.weight.to_numpy()
    return pd.DataFrame([
        {"model": name, "scope": scope, **metrics(y[mask], w[mask], prediction[mask])}
        for name, prediction in variants.items() for scope, mask in scopes.items()
    ])


def train(args):
    data, roles, cards = load_rotation(args)
    base, cats = rotation_features(cards)
    text = card_text(cards)
    clusters = offer_clusters(args.raw, data)
    indexed = index_clusters(clusters)
    packages = cards.description.fillna("").map(normalize_homoglyphs).str.contains(PACKAGE)
    nominal = np.full((len(data), 3), np.nan)
    adjusted = np.full_like(nominal, np.nan)
    folds = []
    for fold in sorted(data.fold.unique()):
        assigned = data[KEY].merge(roles.loc[roles.fold.eq(fold), [*KEY, "split"]],
                                   on=KEY, validate="one_to_one").split
        fit, tune, cal, test = [assigned.index[assigned.eq(role)]
                               for role in ("train", "tune", "calibration", "test")]
        assert data.loc[test, "fold"].eq(fold).all()
        before = len(fit)
        fit, overlap = training_representatives(data, indexed, fit, tune.union(cal).union(test))
        x, _ = text_features(base, text, training=fit)
        weights = evidence_weights(data, packages, fit)
        model, settings = fit_and_calibrate(x, cats, data, weights, fit, tune, cal, args.threads)
        raw = raw_predictions(model, x.loc[test], cats, args.threads)
        nominal[test], adjusted[test] = predict_calibrated(raw, settings)
        folds.append({"fold": int(fold), "trees": model.tree_count_, "before_dedup": before,
                      "fit": len(fit), "test": len(test), "held_offer_overlap": overlap, **settings})
        print(f"Fold {fold + 1}: {before} -> {len(fit)} training cards, {len(test)} test cards",
              flush=True)

    for values in (nominal, adjusted):
        if (not np.isfinite(values).all() or (values <= 0).any()
                or (np.diff(values, axis=1) < 0).any()):
            raise ValueError("Invalid or incomplete out-of-fold forecast")
    report = rotation_report(data, nominal, adjusted, packages)
    separation = GroupShuffleSplit(n_splits=1, test_size=.18, random_state=42)
    fit, cal = next(separation.split(base, groups=data.group))
    assert set(data.group.loc[fit]).isdisjoint(data.group.loc[cal])
    fit, _ = training_representatives(data, indexed, fit, cal)
    x, encoder = text_features(base, text, training=fit)
    trees = int(np.median([row["trees"] for row in folds]))
    weights = evidence_weights(data, packages, fit)
    model, settings = fit_and_calibrate(x, cats, data, weights, fit, None, cal,
                                        args.threads, iterations=trees)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out / "model.cbm"))
    joblib.dump(encoder, args.out / "text_features.joblib", compress=3)
    info = {
        "segment": ROTATION, "target": "advertised_monthly_net_rub",
        "benchmark_vacancies": len(data), "benchmark_groups": int(data.group.nunique()),
        "final_fit": len(fit), "final_calibration": len(cal), "trees": trees,
        "features": list(x), "categorical": cats, "calibration": settings,
        "benchmark_folds": folds, "source_sha256": HASHES,
    }
    (args.out / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    results = data[[*KEY, "fold", "group", "confirmed", "target_value", "weight"]].copy()
    results["package_signal"] = packages
    results[COLUMNS] = adjusted
    results[["baseline_" + name for name in COLUMNS]] = data[["mape_" + name for name in COLUMNS]].to_numpy()
    results.to_csv(args.out / "predictions_oof.csv.gz", index=False)
    write_audit(clusters, args.out)
    report.to_csv(args.out / "metrics.csv", index=False)
    print(report.round(3).to_string(index=False))


def predict_cards(path, cards, threads=4):
    if not set(KEY).issubset(cards.columns):
        raise ValueError("Input requires source and id columns")
    if not in_rotation(cards).all():
        raise ValueError("This model accepts only rotation cards")
    result = cards[KEY].reset_index(drop=True).copy()
    if cards.empty:
        return result.reindex(columns=[*KEY, *COLUMNS])
    info = json.loads((path / "model_info.json").read_text(encoding="utf-8"))
    base, cats = rotation_features(cards)
    encoder = joblib.load(path / "text_features.joblib")
    x, _ = text_features(base, card_text(cards), encoder=encoder)
    if list(x) != info["features"] or cats != info["categorical"]:
        raise ValueError("Feature schema differs from the trained model")
    model = CatBoostRegressor()
    model.load_model(str(path / "model.cbm"))
    _, predictions = predict_calibrated(raw_predictions(model, x, cats, threads), info["calibration"])
    result[COLUMNS] = predictions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--raw", type=Path, default=VACANCIES)
    training.add_argument("--benchmark", type=Path, required=True)
    training.add_argument("--roles", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--threads", type=int, default=4)
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict_cards(args.model, read_cards(args.input, ROTATION_FIELDS)).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
