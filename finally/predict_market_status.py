"""Batch inference for monthly net salary offers."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

import market_classifier as market
import market_rules
from market_reference import worksite_keys


MODEL_FILES = {
    "remote": "catboost-rules-remote.cbm",
    "below": "catboost-below-boundary.cbm",
    "above": "catboost-above-boundary.cbm",
}
SCORE_COLUMNS = ["score_below", "score_inside", "score_above"]
REQUIRED = {*market.KEY, "mode", "profession", "city_worksite", "monthly_net_rub", "description"}


def boundary_status(below, above):
    return np.select([(below >= 0.5) & (below >= above), above >= 0.5],
                     ["below", "above"], default="inside")


def load_models(directory):
    models = {role: CatBoostClassifier().load_model(str(directory / name)) for role, name in MODEL_FILES.items()}
    for role, model in models.items():
        classes = set(market.CLASSES) if role == "remote" else {0, 1}
        if model.feature_names_ != market_rules.FEATURES or set(model.classes_) != classes:
            raise ValueError(f"Unexpected features or classes for {MODEL_FILES[role]}")
    return models


def predict_features(features, models):
    results = []
    routed = market_rules.remote_route(features["mode"])
    for route, part in features.groupby(routed, sort=False):
        matrix = part[market_rules.FEATURES]
        if route == "remote":
            model = models["remote"]
            scores = pd.DataFrame(model.predict_proba(matrix), index=part.index, columns=model.classes_)
            scores = scores[market.CLASSES]
            status = scores.idxmax(axis=1)
            scores.columns = SCORE_COLUMNS
        else:
            below = models["below"]
            above = models["above"]
            lower_score = below.predict_proba(matrix)[:, list(below.classes_).index(1)]
            upper_score = above.predict_proba(matrix)[:, list(above.classes_).index(1)]
            scores = pd.DataFrame({"score_below": lower_score, "score_inside": np.nan, "score_above": upper_score},
                                  index=part.index)
            status = pd.Series(boundary_status(lower_score, upper_score), index=part.index)
        results.append(scores.assign(status_code=status, market_status=status.map(market.RUS), model_route=route))
    if not results:
        return pd.DataFrame(index=features.index, columns=[*SCORE_COLUMNS, "status_code", "market_status", "model_route"])
    return pd.concat(results).reindex(features.index)


def predict(cards, models):
    missing = REQUIRED - set(cards.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    ids = cards[market.KEY]
    if ids.isna().any().any() or ids.apply(lambda column: column.astype(str).str.strip().eq("").any()).any():
        raise ValueError("source and id must be nonempty")
    if ids.duplicated().any():
        raise ValueError("source and id must be unique together")
    cards = cards.reset_index(drop=True)
    features = market.prepare(cards).assign(description=cards.description)
    keys = worksite_keys(cards, features)
    features["city"] = features["city"].where(features["mode"].eq("remote"),
                                              keys.ref_city.replace("", "__MISSING__"))
    features = features.join(market_rules.rule_features(features))
    return cards[market.KEY].join(predict_features(features, models))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "models")
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error("Input and output must differ")
    if args.out.exists():
        parser.error("The output file already exists")
    predictions = predict(market.read(args.input, keep_default_na=False), load_models(args.models))
    with NamedTemporaryFile(dir=args.out.parent, prefix=".market-status-", suffix=".csv", delete=False) as handle:
        staged = Path(handle.name)
    try:
        predictions.to_csv(staged, index=False, encoding="utf-8-sig")
        # Refuse overwriting a destination created by another batch.
        os.link(staged, args.out)
    finally:
        staged.unlink()


if __name__ == "__main__":
    main()
