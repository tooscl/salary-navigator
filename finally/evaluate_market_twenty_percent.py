"""Evaluate the classifiers on an employer-group holdout covering at least 20% of the corpus."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from compare_refined_market import vehicle_owner
from compare_worksite_market import audit, job_lines
import market_classifier as market
from market_reference import DRIVER, REFINED_CALIBRATION_COLUMNS, RefinedWorksiteReference
import market_rules
from retrain_clean_market import choose_calibration, summarize
from retrain_local_market import fit_routed
from retrain_refined_market import attach_supported_bands
from retrain_worksite_market import with_worksite


def pick_test_groups(rows, test_percent):
    sizes = rows.groupby("group").size()
    order = sorted(sizes.index, key=lambda group: hashlib.sha256(f"holdout-20-v1:{group}".encode()).digest())
    remaining = (len(rows) * test_percent + 99) // 100
    groups = set()
    for group in order:
        count = sizes[group]
        if count <= remaining:
            groups.add(group)
            remaining -= count
        if remaining == 0:
            break
    if remaining:
        raise ValueError("The group split could not reach the requested test size")
    return groups


def prepare(args):
    candidates = market.read(args.cohort)
    cleaned = market.read(args.clean, usecols=market.KEY + ["clean_salary", "closed", "foreign"])
    raw = market.read(args.raw, usecols=market.KEY + ["title", "description", "location_observed", "Автомобиль",
                                                   "profession_resolved", "city_resolved"], keep_default_na=False)
    working = candidates.merge(cleaned, on=market.KEY, validate="one_to_one")
    working = working.merge(raw[market.KEY + ["profession_resolved", "city_resolved"]], on=market.KEY,
                            validate="one_to_one").rename(columns={"profession_resolved": "ref_profession",
                                                                   "city_resolved": "ref_city"})
    if len(working) != len(candidates) or working.group.isna().any():
        raise ValueError("Candidate groups or normalized salaries are missing")
    test_groups = pick_test_groups(working, args.test_percent)
    working["split"] = working.group.map(
        lambda group: "test" if group in test_groups else "calibration" if choose_calibration(group) else "train"
    )
    working[market_rules.CAT] = working[market_rules.CAT].fillna("__MISSING__").astype(str)
    eligible = working.loc[~working.foreign & (working.clean_salary.notna() | working.split.eq("test"))]
    print("Group split ready, auditing actual worksites", flush=True)
    locations = raw[market.KEY + ["title", "description", "location_observed", "Автомобиль"]]
    reviewed = audit(eligible, locations, cities=working.loc[working.split.ne("test"), "ref_city"].unique())
    drivers = reviewed.loc[reviewed.profession.eq(DRIVER), market.KEY + ["title"]].merge(
        raw[market.KEY + ["description", "Автомобиль"]], on=market.KEY, validate="one_to_one",
    )
    drivers["vehicle_owner"] = [
        vehicle_owner(title, job_lines(body), car)[0]
        for title, body, car in drivers[["title", "description", "Автомобиль"]].itertuples(index=False, name=None)
    ]
    reviewed = reviewed.merge(drivers[market.KEY + ["vehicle_owner"]], on=market.KEY, how="left",
                              validate="one_to_one")
    reviewed["vehicle_owner"] = reviewed.vehicle_owner.fillna("")
    eligible = with_worksite(eligible, reviewed).merge(reviewed[market.KEY + ["vehicle_owner"]], on=market.KEY,
                                                       validate="one_to_one")
    eligible["reference_group"] = eligible.group
    return working, eligible


def run(args):
    all_rows, rows = prepare(args)
    calibration = rows.loc[rows.split.eq("calibration") & rows.closed].assign(target_value=lambda x: x.clean_salary)
    train = rows.loc[rows.split.eq("train")].assign(monthly_net_rub=lambda x: x.clean_salary)
    test = rows.loc[rows.split.eq("test")].copy()
    if set(train.group) & set(test.group) or set(calibration.group) & (set(train.group) | set(test.group)):
        raise ValueError("Employer groups overlap between splits")
    reference = RefinedWorksiteReference(calibration)
    labeled_train = attach_supported_bands(train, reference.bands(train))
    # Keep both the original normalized estimate and the strictly reviewed point.
    test["strict_closed"] = test.closed & test.clean_salary.notna()
    test["monthly_net_rub"] = test.clean_salary.fillna(test.monthly_net_rub)
    labeled_test = attach_supported_bands(test, reference.bands(test))
    if len(labeled_test) * 5 < len(all_rows):
        raise ValueError("Fewer than 20% of the corpus have both a test salary and a reference")
    print(f"Calibration: {len(calibration)}. Train: {len(labeled_train)}. Scorable test: {len(labeled_test)}", flush=True)
    scored, routes = fit_routed(args, labeled_train, labeled_test, weight_groups=True,
                               feature_columns=market_rules.FEATURES)
    scored = scored.join(test[["strict_closed", "basis", "ref_city", "ref_profession"]])
    tested = all_rows.loc[all_rows.split.eq("test")]
    benchmark = {}
    for name, selected in (("all_scorable", scored), ("strict_closed", scored.loc[scored.strict_closed])):
        benchmark[name] = {
            key: summarize(part, ["predicted"], "reference_status")["predicted"]
            for key, part in [("all", selected), *selected.groupby(market_rules.remote_route(selected["mode"]))]
        }
    info = dict(corpus_rows=len(all_rows), test_rows=len(tested), test_groups=tested.group.nunique(),
                test_foreign=int(tested.foreign.sum()), test_without_reference=len(test) - len(scored),
                strict_closed_before_reference=int(test.strict_closed.sum()),
                calibration_rows=len(calibration), calibration_groups=calibration.group.nunique(),
                split_counts=all_rows.split.value_counts().to_dict(), routes=routes, benchmark=benchmark)
    (args.out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    scored.to_csv(args.out / "test_predictions.csv.gz", index=False)
    all_rows[market.KEY + ["group", "split"]].to_csv(args.out / "split.csv.gz", index=False)
    export = calibration[REFINED_CALIBRATION_COLUMNS].copy()
    export["reference_group"] = pd.factorize(export.reference_group)[0]
    export.to_csv(args.out / "market-calibration.csv.gz", index=False)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "clean", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--test-percent", type=int, default=22, choices=range(20, 50), metavar="20–49")
    run(parser.parse_args())
