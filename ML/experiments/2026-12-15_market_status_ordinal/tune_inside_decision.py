"""Tune an inside-class probability multiplier and evaluate it on a frozen holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from evaluate_market_twenty_percent import prepare
import market_classifier as market
from market_corpus import TREES
from market_reference import RefinedWorksiteReference
import market_rules
from predict_market_status import boundary_status
from retrain_clean_market import summarize
from retrain_local_market import RUSSIAN_STATUS, cross_fitted_bands
from retrain_refined_market import attach_supported_bands


def adjusted(scores, multiplier):
    probabilities = scores[["prob_below", "prob_inside", "prob_above"]].copy()
    probabilities.columns = market.CLASSES
    probabilities["inside"] *= multiplier
    return probabilities.idxmax(axis=1)


def inside_metrics(rows, prediction):
    precision, recall, f1, _ = precision_recall_fscore_support(
        rows.reference_status, prediction, labels=market.CLASSES, zero_division=0,
    )
    return {
        label: {"precision": float(p), "recall": float(r), "f1": float(f)}
        for label, p, r, f in zip(market.CLASSES, precision, recall, f1)
    }


def choose_multiplier(validation):
    initial = inside_metrics(validation, adjusted(validation, 1.0))
    candidates = [(1.0, initial)]
    for multiplier in np.arange(1.05, 2.51, 0.05):
        metrics = inside_metrics(validation, adjusted(validation, multiplier))
        if all(metrics[label]["f1"] >= initial[label]["f1"] - 0.02 for label in ("below", "above")):
            candidates.append((float(multiplier), metrics))
    best = max(candidates, key=lambda candidate: (candidate[1]["inside"]["f1"], -candidate[0]))
    return best[0], initial, best[1]


def ordinal_predictions(train, test, output):
    train = train.loc[~train["mode"].eq("remote")]
    part = test.loc[~test["mode"].eq("remote")]
    features = market_rules.FEATURES
    weights = 1 / train.groupby("group").group.transform("size")
    boundaries = {}
    for boundary in ("below", "above"):
        model = market.catboost(TREES, market_rules.CAT)
        model.set_params(loss_function="Logloss", eval_metric="Logloss", thread_count=8)
        model.fit(train[features], train.reference_status.eq(boundary).astype(int), sample_weight=weights)
        model.save_model(str(output / f"catboost-{boundary}-boundary.cbm"))
        boundaries[boundary] = model.predict_proba(part[features])[:, 1]
    lower, upper = boundaries["below"], boundaries["above"]
    statuses = boundary_status(lower, upper)
    return test.predicted.where(test["mode"].eq("remote"), pd.Series(statuses, index=part.index))


def run(args):
    corpus, rows = prepare(args)
    frozen = market.read(args.models / "split.csv.gz")
    identity = market.KEY + ["group", "split"]
    if not corpus[identity].reset_index(drop=True).equals(frozen[identity]):
        raise ValueError("The held-out sample differs from the original run")

    calibration = rows.loc[rows.split.eq("calibration") & rows.closed].assign(
        target_value=lambda x: x.clean_salary, monthly_net_rub=lambda x: x.clean_salary,
    )
    reference = RefinedWorksiteReference(calibration)
    validation = calibration.loc[~calibration["mode"].eq("remote")]
    bands = cross_fitted_bands(validation, calibration, reference, RefinedWorksiteReference)
    validation = attach_supported_bands(validation, bands)
    model = args.models / "catboost-rules-non_remote.cbm"
    validation_scores = validation[["reference_status"]].join(
        market.score_model(model, validation[market_rules.FEATURES]),
    )
    multiplier, validation_before, validation_after = choose_multiplier(validation_scores)
    print(f"Validation: {len(validation_scores)} rows, inside multiplier: {multiplier:.2f}", flush=True)

    archived = market.read(args.models / "test_predictions.csv.gz")
    test = rows.loc[rows.split.eq("test")].merge(
        archived[market.KEY + ["predicted", "reference_status", "strict_closed"]],
        on=market.KEY, validate="one_to_one",
    )
    if set(test.group) & set(validation.group):
        raise ValueError("Validation and test groups overlap")
    test["monthly_net_rub"] = test.clean_salary.fillna(test.monthly_net_rub)
    route_scores = []
    for route, part in test.groupby(market_rules.remote_route(test["mode"])):
        path = args.models / f"catboost-rules-{route}.cbm"
        route_scores.append(market.score_model(path, part[market_rules.FEATURES]))
    test = test.join(pd.concat(route_scores))
    if not test.market_status.map(RUSSIAN_STATUS).equals(test.predicted):
        raise ValueError("Saved probabilities do not reproduce the original test predictions")
    multipliers = pd.Series(np.where(test["mode"].eq("remote"), 1.0, multiplier), index=test.index)
    test["adjusted_status"] = adjusted(test, multipliers)
    args.out.mkdir(exist_ok=False)
    if args.ordinal:
        train = rows.loc[rows.split.eq("train")].assign(monthly_net_rub=lambda x: x.clean_salary)
        train = attach_supported_bands(train, reference.bands(train))
        test["adjusted_status"] = ordinal_predictions(train, test, args.out)
    metrics = {}
    for name, selected in (("all", test), ("non_remote", test.loc[~test["mode"].eq("remote")]),
                           ("strict_closed", test.loc[test.strict_closed])):
        metrics[name] = {
            "overall": summarize(selected, ["predicted", "adjusted_status"], "reference_status"),
            "class_metrics": {key: inside_metrics(selected, selected[key]) for key in ("predicted", "adjusted_status")},
        }
    result = dict(method="ordinal" if args.ordinal else "inside_score_multiplier",
                  test_changed=int(test.predicted.ne(test.adjusted_status).sum()), test=metrics)
    if not args.ordinal:
        result.update(multiplier_non_remote=multiplier, multiplier_remote=1.0,
                      validation_cards=len(validation_scores), validation_groups=validation.group.nunique(),
                      validation_before=validation_before, validation_after=validation_after)
    (args.out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = market.KEY + ["mode", "group", "monthly_net_rub", "strict_closed", "reference_status",
                            "predicted", "adjusted_status", "prob_below", "prob_inside", "prob_above"]
    outputs = test[columns].rename(columns={column: f"baseline_{column}" for column in columns if column.startswith("prob_")})
    outputs.to_csv(args.out / "test_predictions.csv.gz", index=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "clean", "models", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--test-percent", type=int, default=22)
    parser.add_argument("--ordinal", action="store_true")
    run(parser.parse_args())
