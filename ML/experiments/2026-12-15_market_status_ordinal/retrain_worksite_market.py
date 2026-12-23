"""Retrain the routed CatBoost pair on audited worksites and driver routes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_worksite_market import audit
import market_classifier as market
from market_corpus import TREES
from market_reference import (DISTANCE_COLUMNS, Q, WORKSITE_CALIBRATION_COLUMNS, WorksiteRouteReference,
                              salary_distances, status, worksite_keys)
import market_rules
from retrain_clean_market import prepare, summarize
from retrain_local_market import FEATURES, RUSSIAN_STATUS, add_market_features, cross_fitted_bands, fit_routed


def with_worksite(rows, reviewed):
    fields = market.KEY + ["city_worksite", "route"]
    joined = rows.merge(reviewed[fields], on=market.KEY, validate="one_to_one")
    if len(joined) != len(rows):
        raise ValueError("Some cards have no worksite audit entry")
    joined["ref_city"] = joined.city_worksite
    joined["route_kind"] = joined.route
    joined["city"] = joined["city"].where(joined["mode"].eq("remote"), joined.ref_city.replace("", "__MISSING__"))
    return joined


def evaluate_synthetic(args, reference):
    cards = pd.DataFrame(json.loads(args.worksite_benchmark.read_text(encoding="utf-8")))
    old = pd.DataFrame(json.loads(args.previous.read_text(encoding="utf-8")))
    keys = market.KEY + ["expected_status", "monthly_net_rub", "local_expanded_status"]
    cards = cards.merge(old[keys + ["local_routed_status"]], on=keys, validate="one_to_one")
    if len(cards) != len(old) or len(cards) != 108 or not cards["mode"].eq("regular").all():
        raise ValueError("The benchmark must remain the same 108 regular vacancies")
    cards["city_worksite"] = cards.city
    prepared = market.prepare(cards).assign(description=cards.description)
    bands = reference.bands(worksite_keys(cards, prepared))
    if not np.allclose(bands, cards[[f"worksite_route_{key}" for key in Q]], rtol=0, atol=1e-8):
        raise ValueError("The published worksite and route thresholds must remain fixed")
    if not np.array_equal(status(prepared.join(bands)), cards.worksite_route_status):
        raise ValueError("The direct predictions must agree with the prior benchmark")
    features = prepared.join(market_rules.rule_features(prepared)).join(salary_distances(prepared, bands))
    scores = market.score_model(args.out / "catboost-rules-non_remote.cbm", features[FEATURES])
    cards["worksite_routed_status"] = scores.market_status.map(RUSSIAN_STATUS)
    return cards.join(scores.drop(columns="market_status")).join(features[DISTANCE_COLUMNS])


def run(args):
    calibration, train, holdout = prepare(args)
    expanded = pd.concat([calibration, train.loc[train.closed].assign(target_value=lambda x: x.monthly_net_rub)],
                         ignore_index=True)
    if len(expanded) != 895 or expanded.duplicated(market.KEY).any() or set(expanded.group) & set(holdout.group):
        raise ValueError("Expected the previous reference cards with no holdout groups")
    raw = market.read(args.raw, usecols=market.KEY + ["title", "description", "location_observed"], keep_default_na=False)
    combined = pd.concat([calibration, train, holdout], ignore_index=True)
    reviewed = audit(combined, raw, cities=expanded.ref_city.unique())
    prior_review = pd.DataFrame(json.loads(args.worksite_audit.read_text(encoding="utf-8")))
    keys = market.KEY + ["city_worksite", "route", "site_source"]
    agree = reviewed[keys].merge(prior_review[keys], on=keys, validate="one_to_one")
    if len(agree) != len(prior_review) or len(agree) != len(expanded):
        raise ValueError("The worksite and route audits differ from the fixed threshold calculation")
    expanded = with_worksite(expanded, reviewed)
    train = with_worksite(train, reviewed)
    holdout = with_worksite(holdout, reviewed)
    reference = WorksiteRouteReference(expanded)
    train = add_market_features(train, cross_fitted_bands(train, expanded, reference, WorksiteRouteReference))
    holdout = add_market_features(holdout, reference.bands(holdout))
    print(f"Audited {len(reviewed)} cards. Cross-fitted {len(train)} training cards.", flush=True)
    scored, routes = fit_routed(args, train, holdout)
    synthetic = evaluate_synthetic(args, reference)
    synthetic.to_json(args.out / "synthetic_predictions.json", orient="records", force_ascii=False, indent=2)
    scored.to_csv(args.out / "archived_holdout_predictions.csv.gz", index=False)
    export = expanded[WORKSITE_CALIBRATION_COLUMNS].copy()
    export["reference_group"] = pd.factorize(export.reference_group)[0]
    export.to_csv(args.out / "market-calibration.csv.gz", index=False)
    variants = ["local_routed_status", "worksite_route_status", "worksite_routed_status"]
    summary = dict(calibration_rows=len(expanded), calibration_groups=expanded.reference_group.nunique(),
                   routes=routes, features=FEATURES, trees=TREES,
                   synthetic=summarize(synthetic, variants, "expected_status"),
                   synthetic_vs_direct=summarize(synthetic, ["worksite_routed_status"], "worksite_route_status"),
                   synthetic_predicted_above={col: int(synthetic[col].eq("above").sum()) for col in variants},
                   hashes={key: market.digest(getattr(args, key)) for key in
                           ("raw", "cohort", "roles", "clean", "worksite_audit", "worksite_benchmark", "previous")})
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["synthetic"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "roles", "clean", "worksite-audit", "worksite-benchmark", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
