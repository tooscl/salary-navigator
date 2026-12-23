"""Train matched classifiers against the original archived December threshold protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_classifier as market
import market_rules
from market_corpus import TREES
from market_reference import FIELDS, Q, LegacyReference, status
from train_bound_ablation import VARIANTS, bootstrap, report


FIXED_FOLD = 0


def prepare(args):
    if market.digest(args.raw) != market.RAW_SHA256:
        raise ValueError("Unexpected data snapshot")
    raw = market.read(args.raw, usecols=market.KEY + ["profession_resolved", "city_resolved"],
                      keep_default_na=False).rename(columns={"profession_resolved": "ref_profession",
                                                              "city_resolved": "ref_city"})
    labels = market.read(args.december, keep_default_na=False, usecols=market.KEY + [
        "group", "mode", "profession", "city", "shape", "target_value", "confirmed",
    ]).rename(columns={"group": "reference_group", "profession": "ref_profession", "city": "ref_city"})
    roles = market.read(args.roles, usecols=market.KEY + ["group", "fold", "split"])
    if (not roles.groupby(["fold", "group"]).split.nunique().eq(1).all()
            or roles.duplicated([*market.KEY, "fold"]).any()):
        raise ValueError("Archived employer groups must have one role per fold")
    labels["segment"] = labels["mode"].replace("part_time", "regular")
    all_rows = market.read(args.cohort).merge(raw, on=market.KEY, validate="one_to_one")
    all_rows[market_rules.CAT] = all_rows[market_rules.CAT].fillna("__MISSING__").astype(str)
    if len(all_rows) != 19070 or len(labels) != 7300:
        raise ValueError("Unexpected full or December cohort")
    if not labels["shape"].isin(["range", "exact"]).all():
        raise ValueError("Archived test includes an open offer")
    labels = labels.merge(all_rows[market.KEY + ["group"]], on=market.KEY, validate="one_to_one")
    if len(labels) != 7300:
        raise ValueError("Archived IDs missing from the prepared cohort")
    checked = labels.merge(raw, on=market.KEY, suffixes=("_archive", "_raw"), validate="one_to_one")
    for key in ("ref_city", "ref_profession"):
        if not checked[f"{key}_archive"].eq(checked[f"{key}_raw"]).all():
            raise ValueError(f"Archived assignment of {key} differs from pinned raw data")
    dates = market.read(args.archived_reference)
    archived = dates.loc[dates.evaluation_scope.eq("december_oof"),
                         market.KEY + ["fold", "reference_status", "actual", *Q]]
    if len(archived) != 7300 or archived.duplicated(market.KEY).any():
        raise ValueError("Unexpected archived out-of-fold references")
    # Check the original formula against the complete archive before using any of its results.
    verified = 0
    for fold in range(3):
        data = roles.loc[roles.fold.eq(fold)].merge(labels, on=market.KEY, suffixes=("_old", ""),
                                                   validate="one_to_one")
        if len(data) != 7300 or not data.group_old.eq(data.reference_group).all():
            raise ValueError(f"Legacy role groups differ in fold {fold}")
        tune, test = (data.loc[data.split.eq(role)].copy() for role in ("tune", "test"))
        if set(tune.group).intersection(test.group):
            raise ValueError(f"The recalculated reference would share employer/template groups in fold {fold}")
        ref = LegacyReference(tune)
        test = test.join(ref.bands(test)).assign(monthly_net_rub=test.target_value)
        test["reference_status"] = status(test)
        old = archived.loc[archived.fold.eq(fold)]
        check = test.merge(old, on=market.KEY + ["fold"], suffixes=("", "_old"), validate="one_to_one")
        if len(check) != len(test) or not np.allclose(check[Q], check[[f"{key}_old" for key in Q]], atol=1e-8, rtol=0):
            raise ValueError(f"Reconstructed P25/P50/P75 differ from the archived values in fold {fold}")
        if not check.reference_status.eq(check.reference_status_old).all() or not check.target_value.eq(check.actual).all():
            raise ValueError(f"Label or salary mismatch for archived fold {fold}")
        verified += len(test)
        if fold == FIXED_FOLD:
            selected = ref, tune, test
    if verified != len(archived):
        raise ValueError("Only part of the archived thresholds reproduced")

    ref, tune, test = selected
    excluded = set(tune.group) | set(test.group)
    development = all_rows.loc[~all_rows.group.isin(excluded)].copy()
    development = development.join(ref.bands(development))
    development["label"] = status(development)
    closed = development.open_salary_shape.isna() | development.basis.isin(
        ["description_range", "matched_template_range"],
    )
    development["closed_only"] = closed
    development["with_upper"] = closed | development.open_salary_shape.eq("to")
    development["with_both"] = True
    test_set = test[market.KEY + ["group", "segment", "mode", "fold", "shape", "confirmed", "monthly_net_rub",
                                  "reference_status", *Q]].merge(
        all_rows[market.KEY + [c for c in market_rules.FEATURES if c not in {"mode", "monthly_net_rub"}]],
        on=market.KEY, validate="one_to_one",
    )
    for key in ("mode", "monthly_net_rub"):
        test_check = test_set[market.KEY + [key]].merge(all_rows[market.KEY + [key]], on=market.KEY,
                                                       suffixes=("", "_prepared"), validate="one_to_one")
        if not test_check[key].eq(test_check[f"{key}_prepared"]).all():
            raise ValueError(f"Prepared feature {key} changes the archived test")
    return development, test_set, tune, verified


def train(args):
    development, test, tune, verified = prepare(args)
    args.out.mkdir(parents=True, exist_ok=False)
    columns = market_rules.FEATURES
    scored = test[market.KEY + ["group", "segment", "fold", "shape", "confirmed",
                               "monthly_net_rub", "reference_status", *Q]].copy()
    counts = {}
    print(f"Reproduced {verified} archived references; fixed fold={FIXED_FOLD}, test={len(test)}, "
          f"reference={len(tune)}", flush=True)
    for variant in VARIANTS:
        rows = development.loc[development[variant]]
        model = market.catboost(TREES, market_rules.CAT)
        model.set_params(thread_count=args.threads)
        model.fit(rows[columns], rows.label)
        scored[variant] = model.predict(test[columns]).ravel()
        model.save_model(str(args.out / f"catboost-legacy-{variant}.cbm"))
        counts[variant] = dict(rows=len(rows), groups=rows.group.nunique(),
                               origins=rows.basis.value_counts().to_dict())
        print(f"{variant}: {len(rows)} train rows in {rows.group.nunique()} groups", flush=True)
    metrics, confusion = report(scored)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    confusion.to_csv(args.out / "confusion.csv", index=False)
    bootstrap(scored).to_csv(args.out / "paired_differences.csv", index=False)
    scored.to_csv(args.out / "predictions.csv.gz", index=False)
    info = dict(fixed_fold=FIXED_FOLD, test_rows=len(test), test_groups=test.group.nunique(),
                reference_rows=len(tune), reference_groups=tune.group.nunique(), verified_archived_rows=verified,
                reference_min_groups=8, reference_shrinkage_prior=30,
                reference_fields=FIELDS, train=counts, features=columns, trees=TREES, threads=args.threads,
                input_sha256={key: market.digest(getattr(args, key))
                              for key in ["cohort", "raw", "december", "roles", "archived_reference"]})
    (args.out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics.loc[metrics.scope.eq("all"), ["segment", "model", "n", "macro_f1", "accuracy"]].to_string(index=False))


def train_routed(args):
    development, test, tune, verified = prepare(args)
    baseline = market.read(args.routed_baseline)
    shared = market.KEY + ["group", "segment", "fold", "shape", "confirmed", "monthly_net_rub",
                           "reference_status", *Q]
    scored = test[shared + ["mode"]].merge(baseline[shared + ["with_both"]], on=shared,
                                           validate="one_to_one").rename(columns={"with_both": "common"})
    if len(scored) != len(test) or len(scored) != len(baseline):
        raise ValueError("The common model and routed models must use the same archived test")
    if not scored.common.isin(market.CLASSES).all():
        raise ValueError("Unexpected labels in the common baseline")
    args.out.mkdir(parents=True, exist_ok=False)
    train_routes = market_rules.remote_route(development["mode"])
    test_routes = market_rules.remote_route(scored["mode"])
    test_features = scored[market.KEY].merge(test[market.KEY + market_rules.FEATURES], on=market.KEY,
                                            validate="one_to_one")[market_rules.FEATURES]
    counts = {}
    scored["routed"] = ""
    for route in ("remote", "non_remote"):
        rows = development.loc[train_routes.eq(route)]
        test_mask = test_routes.eq(route)
        model = market.catboost(TREES, market_rules.CAT)
        model.set_params(thread_count=args.threads)
        model.fit(rows[market_rules.FEATURES], rows.label)
        scored.loc[test_mask, "routed"] = model.predict(test_features.loc[test_mask]).ravel()
        model.save_model(str(args.out / f"catboost-rules-{route}.cbm"))
        counts[route] = dict(train_rows=len(rows), train_groups=rows.group.nunique(), test_rows=int(test_mask.sum()),
                             training_modes=rows["mode"].value_counts().to_dict())
        print(f"{route}: {len(rows)} training, {test_mask.sum()} test", flush=True)
    variants = ("common", "routed")
    metrics, confusion = report(scored, variants, include_non_remote=True)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    confusion.to_csv(args.out / "confusion.csv", index=False)
    bootstrap(scored, variants, (variants,), include_non_remote=True).to_csv(args.out / "paired_differences.csv", index=False)
    scored.to_csv(args.out / "predictions.csv.gz", index=False)
    metadata = dict(fixed_fold=FIXED_FOLD, verified_archived_rows=verified, reference_rows=len(tune),
                    test_groups=scored.group.nunique(), routes=counts, features=market_rules.FEATURES, trees=TREES,
                    baseline_sha256=market.digest(args.routed_baseline))
    (args.out / "model_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics.loc[metrics.scope.eq("all"), ["segment", "model", "n", "macro_f1", "accuracy"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "raw", "december", "roles", "archived-reference", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--routed-baseline", type=Path)
    args = parser.parse_args()
    if args.routed_baseline is None:
        train(args)
    else:
        train_routed(args)


if __name__ == "__main__":
    main()
