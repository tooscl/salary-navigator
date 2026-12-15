"""Train the two CatBoost classifiers on the refined group-weighted thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_refined_market import vehicle_owner
from compare_worksite_market import audit, job_lines
import market_classifier as market
from market_reference import (DRIVER, DISTANCE_COLUMNS, Q, REFINED_CALIBRATION_COLUMNS,
                              RefinedWorksiteReference, refined_keys, salary_distances, status)
import market_rules
from retrain_clean_market import prepare, summarize
from retrain_local_market import FEATURES, RUSSIAN_STATUS, add_market_features, cross_fitted_bands, fit_routed
from retrain_worksite_market import with_worksite


def evaluate(args, reference):
    cases = pd.DataFrame(json.loads(args.benchmark.read_text(encoding="utf-8")))
    prior = pd.DataFrame(json.loads(args.previous.read_text(encoding="utf-8")))
    keys = market.KEY + ["monthly_net_rub", "expected_status", "worksite_routed_status"]
    if len(cases) != 108 or not cases[keys].equals(prior[keys]) or not cases["mode"].eq("regular").all():
        raise ValueError("The fixture or prior predictions differ from the previous 108 cards")
    prepared = market.prepare(cases).assign(description=cases.description)
    bands = reference.bands(refined_keys(cases, prepared))
    if not np.allclose(bands, cases[[f"refined_{key}" for key in Q]], rtol=0, atol=1e-8):
        raise ValueError("The published refined quartiles must remain fixed")
    if not np.array_equal(status(prepared.join(bands)), cases.refined_status):
        raise ValueError("The direct statuses must agree with the frozen benchmark")
    features = prepared.join(market_rules.rule_features(prepared)).join(salary_distances(prepared, bands))
    preds = market.score_model(args.out / "catboost-rules-non_remote.cbm", features[FEATURES])
    cases["refined_routed_status"] = preds.market_status.map(RUSSIAN_STATUS)
    return cases.drop(columns=[*DISTANCE_COLUMNS, "prob_below", "prob_inside", "prob_above"]).join(
        preds.drop(columns="market_status"),
    ).join(features[DISTANCE_COLUMNS])


def attach_supported_bands(rows, bands):
    supported = bands.ref_p25.notna()
    return add_market_features(rows.loc[supported], bands.loc[supported])


def prepare_refined(args):
    calibration, train, holdout = prepare(args)
    expanded = pd.concat([calibration, train.loc[train.closed]], ignore_index=True)
    prior_audit = pd.DataFrame(json.loads(args.refined_audit.read_text(encoding="utf-8")))
    if len(expanded) != 895 or len(prior_audit) != 895 or set(expanded.group) & set(holdout.group):
        raise ValueError("Expected the previous 895 closed reference cards with no test groups")
    expanded = with_worksite(expanded, prior_audit).merge(
        prior_audit[market.KEY + ["vehicle_owner", "refined_salary"]], on=market.KEY, validate="one_to_one",
    )
    expanded = expanded.loc[expanded.refined_salary.notna()].assign(target_value=lambda x: x.refined_salary)
    raw = market.read(args.raw, usecols=market.KEY + ["title", "description", "location_observed", "Автомобиль"],
                      keep_default_na=False)
    locations = pd.concat([train, holdout], ignore_index=True)
    reviewed = audit(locations, raw, cities=pd.concat([calibration, train.loc[train.closed]]).ref_city.unique())
    driver_keys = reviewed.loc[reviewed.profession.eq(DRIVER), market.KEY + ["title"]]
    drivers = driver_keys.merge(raw[market.KEY + ["description", "Автомобиль"]], on=market.KEY, validate="one_to_one")
    drivers["vehicle_owner"] = [vehicle_owner(title, job_lines(desc), field)[0]
                                for title, desc, field in drivers[["title", "description", "Автомобиль"]].itertuples(index=False, name=None)]
    for_control = prior_audit.loc[prior_audit.profession.eq(DRIVER) & prior_audit["mode"].eq("regular"),
                                   market.KEY + ["vehicle_owner"]]
    compare = drivers.merge(for_control, on=market.KEY, validate="one_to_one", suffixes=("", "_archived"))
    if not compare.vehicle_owner.eq(compare.vehicle_owner_archived).all():
        raise ValueError("Vehicle ownership changed since the threshold experiment")
    reviewed = reviewed.merge(drivers[market.KEY + ["vehicle_owner"]], on=market.KEY, how="left", validate="one_to_one")
    reviewed["vehicle_owner"] = reviewed.vehicle_owner.fillna("")
    train = with_worksite(train, reviewed).merge(reviewed[market.KEY + ["vehicle_owner"]], on=market.KEY, validate="one_to_one")
    holdout = with_worksite(holdout, reviewed).merge(reviewed[market.KEY + ["vehicle_owner"]], on=market.KEY, validate="one_to_one")
    return expanded, train, holdout


def run(args):
    expanded, train, holdout = prepare_refined(args)
    reference = RefinedWorksiteReference(expanded)
    started = len(train), len(holdout)
    train = attach_supported_bands(train, cross_fitted_bands(train, expanded, reference, RefinedWorksiteReference))
    holdout = attach_supported_bands(holdout, reference.bands(holdout))
    print(f"Training cards with matching thresholds: {len(train)}/{started[0]}; holdout: {len(holdout)}/{started[1]}", flush=True)
    scored, routes = fit_routed(args, train, holdout)
    cases = evaluate(args, reference)
    cases.to_json(args.out / "synthetic_predictions.json", orient="records", force_ascii=False, indent=2)
    scored.to_csv(args.out / "archived_holdout_predictions.csv.gz", index=False)
    export = expanded[REFINED_CALIBRATION_COLUMNS].copy()
    export["reference_group"] = pd.factorize(export.reference_group)[0]
    export.to_csv(args.out / "market-calibration.csv.gz", index=False)
    variants = ["worksite_routed_status", "refined_status", "refined_routed_status"]
    info = dict(calibration_rows=len(expanded), searched_train_rows=started[0], searched_holdout_rows=started[1],
                routes=routes, features=FEATURES,
                synthetic=summarize(cases, variants, "expected_status"),
                synthetic_vs_direct=summarize(cases, ["refined_routed_status"], "refined_status"),
                synthetic_predicted_above={field: int(cases[field].eq("above").sum()) for field in variants},
                hashes={field: market.digest(getattr(args, field)) for field in ("raw", "cohort", "roles", "clean", "refined_audit", "benchmark", "previous")})
    (args.out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info["synthetic"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "roles", "clean", "refined-audit", "benchmark", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
