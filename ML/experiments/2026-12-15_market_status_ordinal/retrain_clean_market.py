"""Fit two models on re-audited wages and score the frozen external fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import market_classifier as market
from market_corpus import TREES
from market_reference import CALIBRATION_COLUMNS, DISTANCE_COLUMNS, Q, LegacyReference, reference_keys, salary_distances, status
import market_rules
from market_reference import FIELDS
from train_legacy_thresholds import FIXED_FOLD


def choose_calibration(group):
    # Preallocate two fifths of remaining employer groups, independently of salary and label.
    bucket = hashlib.sha256(f"market-clean-v1:{group}".encode()).digest()[0]
    return bucket < 102


def prepare(args):
    clean = market.read(args.clean, usecols=market.KEY + ["clean_salary", "clean_basis", "closed", "foreign"])
    groups = market.read(args.cohort, usecols=market.KEY + ["group"])
    roles = market.read(args.roles, usecols=market.KEY + ["fold", "split"])
    registry = roles.loc[roles.fold.eq(FIXED_FOLD)].merge(groups, on=market.KEY, validate="one_to_one")
    archive_test = set(registry.loc[registry.split.eq("test"), "group"])
    archive_tune = set(registry.loc[registry.split.eq("tune"), "group"])
    if len(clean) != len(groups) or len(registry) != 7300 or archive_test & archive_tune:
        raise ValueError("The group split or normalization audit differs from the fixed experiment")
    raw = market.read(args.raw, usecols=market.KEY + ["profession_resolved", "city_resolved"],
                      keep_default_na=False).rename(columns={"profession_resolved": "ref_profession",
                                                             "city_resolved": "ref_city"})
    frame = market.read(args.cohort).merge(raw, on=market.KEY, validate="one_to_one")
    frame = frame.merge(clean, on=market.KEY, validate="one_to_one")
    if len(frame) != len(groups) or frame.loc[frame.foreign, "clean_salary"].notna().any():
        raise ValueError("The normalized cohort contains unexpected or foreign salaries")
    frame = frame.loc[frame.clean_salary.notna()].copy()
    frame[market_rules.CAT] = frame[market_rules.CAT].fillna("__MISSING__").astype(str)
    frame["monthly_net_rub"] = frame.clean_salary
    frame["reference_group"] = frame.group
    reserved = {group for group in frame.group.unique() if choose_calibration(group)} | archive_tune
    non_test = frame.loc[~frame.group.isin(archive_test)].copy()
    reference = non_test.loc[non_test.group.isin(reserved) & non_test.closed].assign(
        target_value=lambda rows: rows.monthly_net_rub,
    )
    train = non_test.loc[~non_test.group.isin(reserved)].copy()
    if set(train.group) & set(reference.group) or set(reference.segment) != set(FIELDS):
        raise ValueError("Calibration must use independent groups from all three segments")
    holdout = frame.merge(registry.loc[registry.split.eq("test"), market.KEY],
                          on=market.KEY, validate="one_to_one")
    return reference, train, holdout


def evaluate_synthetic(args, ref, model_dir):
    fixture = pd.DataFrame(json.loads(args.fixture.read_text(encoding="utf-8")))
    old = pd.DataFrame(json.loads(args.baseline_json.read_text(encoding="utf-8")))
    compared = fixture.merge(old[market.KEY + ["expected_status", "routed_status"]],
                             on=market.KEY + ["expected_status"], validate="one_to_one")
    if len(compared) != 108 or len(fixture) != len(old) or not compared["mode"].eq("regular").all():
        raise ValueError("The external fixture and baseline must be the same 108 regular vacancies")
    fixture_features = market.prepare(compared).assign(description=compared.description)
    fixture_features = fixture_features.join(market_rules.rule_features(fixture_features))[market_rules.FEATURES]
    bands = ref.bands(reference_keys(compared, fixture_features))
    if args.distance_baseline is not None:
        fixture_features = fixture_features.join(salary_distances(fixture_features, bands))
    model_scores = market.score_model(model_dir / "catboost-rules-non_remote.cbm", fixture_features)
    route_column = "distance_routed_status" if args.distance_baseline is not None else "clean_routed_status"
    compared[route_column] = model_scores.market_status.map({ru: code for code, ru in market.RUS.items()})
    compared = compared.join(bands)
    compared["clean_reference_status"] = status(compared)
    compared = compared.join(model_scores.drop(columns="market_status"))
    if args.distance_baseline is not None:
        previous = pd.DataFrame(json.loads(args.distance_baseline.read_text(encoding="utf-8")))
        same = market.KEY + ["expected_status", "monthly_net_rub", "routed_status", "clean_reference_status"]
        compared = compared.merge(previous[same + Q + ["clean_routed_status"]], on=same,
                                   validate="one_to_one", suffixes=("", "_prior"))
        if len(compared) != 108 or len(previous) != 108 or not np.allclose(
            compared[Q], compared[[f"{key}_prior" for key in Q]], rtol=0, atol=1e-8,
        ):
            raise ValueError("The distance experiment must use the previous external fixture and exact thresholds")
        compared = compared.drop(columns=[f"{key}_prior" for key in Q])
    compared.to_json(model_dir / "synthetic_predictions.json", orient="records", force_ascii=False, indent=2)
    return compared


def summarize(rows, predictions, target):
    scores = {}
    for pred in predictions:
        counts = rows[target].eq(rows[pred])
        scores[pred] = dict(total=len(rows), correct=int(counts.sum()),
                            macro_f1=f1_score(rows[target], rows[pred], labels=market.CLASSES,
                                              average="macro", zero_division=0),
                            by_class={label: dict(n=int(rows[target].eq(label).sum()),
                                                 correct=int((counts & rows[target].eq(label)).sum()))
                                      for label in market.CLASSES})
    return scores


def run(args):
    calibration, train, holdout = prepare(args)
    ref = LegacyReference(calibration)
    train = train.join(ref.bands(train))
    train["label"] = status(train)
    holdout = holdout.join(ref.bands(holdout))
    holdout["reference_status"] = status(holdout)
    features = market_rules.FEATURES
    if args.distance_baseline is not None:
        train = train.join(salary_distances(train, train))
        holdout = holdout.join(salary_distances(holdout, holdout))
        features = features + DISTANCE_COLUMNS
    test_fields = market.KEY + ["mode", "segment", "group", "monthly_net_rub", "reference_status"]
    scored = holdout[test_fields].copy()
    scored["predicted"] = ""
    model_dir = args.out or (args.clean.parent / "models")
    model_dir.mkdir(exist_ok=False)
    routes = {}
    for route in ("remote", "non_remote"):
        fit = train.loc[market_rules.remote_route(train["mode"]).eq(route)]
        test = holdout.loc[market_rules.remote_route(holdout["mode"]).eq(route)]
        if set(fit.label) != set(market.CLASSES):
            raise ValueError(f"Missing a market class in {route}")
        model = market.catboost(TREES, market_rules.CAT)
        model.set_params(thread_count=args.threads)
        model.fit(fit[features], fit.label)
        model.save_model(str(model_dir / f"catboost-rules-{route}.cbm"))
        scored.loc[test.index, "predicted"] = model.predict(test[features]).ravel()
        routes[route] = dict(train_rows=len(fit), train_groups=fit.group.nunique(), closed=int(fit.closed.sum()),
                             train_classes=fit.label.value_counts().to_dict(), holdout_rows=len(test))
        print(f"{route}: {len(fit)} train, {len(test)} holdout", flush=True)
    synthetic = evaluate_synthetic(args, ref, model_dir)
    bands = synthetic[["city", "profession", "ref_p25", "ref_p50", "ref_p75", "reference_p75_rub"]].drop_duplicates()
    band_rows = []
    for row in bands.itertuples(index=False):
        local = calibration.loc[calibration["mode"].eq("regular")
                                & calibration.ref_city.eq(row.city) & calibration.ref_profession.eq(row.profession)]
        band_rows.append(row._asdict() | dict(local_rows=len(local), local_groups=local.group.nunique()))
    scored.to_csv(model_dir / "archived_holdout_predictions.csv.gz", index=False)
    calibration[market.KEY + ["mode", "segment", "group", "ref_profession", "ref_city", "monthly_net_rub", "clean_basis"]].to_csv(
        model_dir / "reference_calibration.csv.gz", index=False,
    )
    comparisons = ["routed_status", "clean_routed_status", "clean_reference_status"]
    if args.distance_baseline is not None:
        export = calibration[CALIBRATION_COLUMNS].copy()
        export["reference_group"] = pd.factorize(export["reference_group"])[0]
        export.to_csv(model_dir / "market-calibration.csv.gz", index=False)
        comparisons.append("distance_routed_status")
    info = dict(calibration_rows=len(calibration), calibration_groups=calibration.group.nunique(),
                calibration_by_segment=calibration.groupby("segment").size().to_dict(), routes=routes,
                synthetic=summarize(synthetic, comparisons, "expected_status"),
                holdout=summarize(scored, ["predicted"], "reference_status"), synthetic_profiles=band_rows,
                features=features, trees=TREES, fixed_fold=FIXED_FOLD,
                hashes={key: market.digest(getattr(args, key)) for key in ("raw", "cohort", "roles", "clean", "fixture", "baseline_json")})
    (model_dir / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info["synthetic"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "roles", "clean", "fixture", "baseline-json"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--distance-baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
