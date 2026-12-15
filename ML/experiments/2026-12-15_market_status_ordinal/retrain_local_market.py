"""Retrain the routed CatBoost pair to reproduce the expanded local reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_classifier as market
from market_corpus import TREES
from market_reference import (CALIBRATION_COLUMNS, DISTANCE_COLUMNS, Q, CityProfessionReference,
                              reference_keys, salary_distances, status)
import market_rules
from retrain_clean_market import prepare, summarize


FEATURES = market_rules.FEATURES + DISTANCE_COLUMNS
RUSSIAN_STATUS = {value: key for key, value in market.RUS.items()}


def add_market_features(rows, bands):
    with_bands = rows.join(bands)
    return with_bands.join(salary_distances(rows, bands)).assign(reference_status=status(with_bands))


def predict_synthetic(args, reference):
    cards = pd.DataFrame(json.loads(args.local_benchmark.read_text(encoding="utf-8")))
    previous = pd.DataFrame(json.loads(args.previous.read_text(encoding="utf-8")))
    keys = market.KEY + ["expected_status", "monthly_net_rub"]
    cards = cards.merge(previous[keys + ["distance_routed_status"]], on=keys, validate="one_to_one")
    if len(cards) != 108 or len(previous) != 108 or not cards["mode"].eq("regular").all():
        raise ValueError("The benchmark must contain the same 108 regular vacancies")
    prepared = market.prepare(cards).assign(description=cards.description)
    bands = reference.bands(reference_keys(cards, prepared))
    if not np.allclose(bands, cards[[f"local_expanded_{key}" for key in Q]], rtol=0, atol=1e-8):
        raise ValueError("The published expanded city thresholds must remain fixed")
    if not np.array_equal(status(prepared.join(bands)), cards.local_expanded_status):
        raise ValueError("The published direct threshold predictions must remain fixed")
    features = prepared.join(market_rules.rule_features(prepared)).join(salary_distances(prepared, bands))
    scores = market.score_model(args.out / "catboost-rules-non_remote.cbm", features[FEATURES])
    cards["local_routed_status"] = scores.market_status.map(RUSSIAN_STATUS)
    return cards.join(scores.drop(columns="market_status")).join(features[DISTANCE_COLUMNS])


def cross_fitted_bands(train, expanded, reference, reference_type):
    reference_groups = set(expanded.reference_group)
    cross_fitted = []
    for group, rows in train.groupby("group", sort=False):
        fold_reference = reference
        if group in reference_groups:
            fold_reference = reference_type(expanded.loc[expanded.reference_group.ne(group)])
        cross_fitted.append(fold_reference.bands(rows))
    return pd.concat(cross_fitted)


def fit_routed(args, train, holdout, *, weight_groups=False, feature_columns=FEATURES):
    args.out.mkdir(exist_ok=False)
    scored = holdout[market.KEY + ["mode", "group", "monthly_net_rub", "reference_status", *Q]].copy()
    scored["predicted"] = ""
    routes = {}
    for route in ("remote", "non_remote"):
        fit = train.loc[market_rules.remote_route(train["mode"]).eq(route)]
        test = holdout.loc[market_rules.remote_route(holdout["mode"]).eq(route)]
        if set(fit.reference_status) != set(market.CLASSES):
            raise ValueError(f"Missing class in {route} training")
        model = market.catboost(TREES, market_rules.CAT)
        model.set_params(thread_count=args.threads)
        if weight_groups:
            weights = 1 / fit.groupby("group").group.transform("size")
            if not np.allclose(weights.groupby(fit.group).sum(), 1):
                raise ValueError(f"Each training group in {route} must have total weight one")
            model.fit(fit[feature_columns], fit.reference_status, sample_weight=weights)
        else:
            model.fit(fit[feature_columns], fit.reference_status)
        model.save_model(str(args.out / f"catboost-rules-{route}.cbm"))
        scored.loc[test.index, "predicted"] = model.predict(test[feature_columns]).ravel()
        routes[route] = dict(train_rows=len(fit), train_groups=fit.group.nunique(),
                             train_classes=fit.reference_status.value_counts().to_dict(), holdout_rows=len(test),
                             scores=summarize(scored.loc[test.index], ["predicted"], "reference_status"))
        print(f"{route}: {len(fit)} training, {len(test)} holdout", flush=True)
    return scored, routes


def run(args):
    calibration, train, holdout = prepare(args)
    expanded = pd.concat([calibration, train.loc[train.closed].assign(target_value=lambda x: x.monthly_net_rub)],
                         ignore_index=True)
    if len(expanded) != 895 or expanded.duplicated(market.KEY).any() or set(expanded.group) & set(holdout.group):
        raise ValueError("Expected the same 895 independent-of-test reference cards as the local benchmark")
    reference = CityProfessionReference(expanded)
    train = add_market_features(train, cross_fitted_bands(train, expanded, reference, CityProfessionReference))
    holdout = add_market_features(holdout, reference.bands(holdout))
    print(f"Reference: {len(expanded)} cards. Training with employer groups left out: {len(train)} cards.", flush=True)
    scored, routes = fit_routed(args, train, holdout)
    synthetic = predict_synthetic(args, reference)
    synthetic.to_json(args.out / "synthetic_predictions.json", orient="records", force_ascii=False, indent=2)
    scored.to_csv(args.out / "archived_holdout_predictions.csv.gz", index=False)
    export = expanded[CALIBRATION_COLUMNS].copy()
    export["reference_group"] = pd.factorize(export.reference_group)[0]
    export.to_csv(args.out / "market-calibration.csv.gz", index=False)
    variants = ["distance_routed_status", "local_expanded_status", "local_routed_status"]
    summary = dict(calibration_rows=len(expanded), calibration_groups=expanded.reference_group.nunique(),
                   routes=routes, features=FEATURES, trees=TREES,
                   synthetic=summarize(synthetic, variants, "expected_status"),
                   synthetic_vs_local=summarize(synthetic, ["local_routed_status"], "local_expanded_status"),
                   synthetic_predicted_above={column: int(synthetic[column].eq("above").sum()) for column in variants},
                   hashes={key: market.digest(getattr(args, key)) for key in
                           ("raw", "cohort", "roles", "clean", "local_benchmark", "previous")})
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["synthetic"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "roles", "clean", "local-benchmark", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
