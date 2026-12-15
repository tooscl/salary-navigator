"""Market-status classifiers with Kostya's rule-based vacancy features."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import market_classifier as market
from market_reference import (CALIBRATION_COLUMNS, REFINED_CALIBRATION_COLUMNS, WORKSITE_CALIBRATION_COLUMNS,
                              CityProfessionReference, LegacyReference, RefinedWorksiteReference,
                              WorksiteRouteReference, overlay_profile_bands, reference_keys, refined_keys,
                              salary_distances, worksite_keys)
from rules_source import kostya_rules as rules


VALUE_COLS = [f"rule_{name}" for name in rules.ALL_FEATURES]
STATUS_COLS = [f"{name}_status" for name in VALUE_COLS]
NUMERIC = {"rule_common__shift_hours", "rule_loader__max_load_kg", "rule_driver__capacity_tons"}
COMMON = [name for name in rules.ALL_FEATURES if name.startswith("common__")]
PROFESSIONS = {rules.normalize_fragment(name): name for name in rules.FINAL_FEATURES}
FEATURES = market.FEATURES + VALUE_COLS + STATUS_COLS
CAT = market.CAT + [name for name in VALUE_COLS if name not in NUMERIC] + STATUS_COLS
VARIANTS = ["common_structured", "common_bert", "common_rules",
            "segment_structured", "segment_bert", "segment_rules", "archived_reference"]
WEIGHT = re.compile(r"(?<!\d)(\d{1,3}(?: \d{3})+|\d+)([,.]\d+)?\s*(кг\b|килограмм\w*|тонн\w*)", re.I)


def clean_description(text):
    from ML.text_features.redaction import strict_redact

    weights = {}

    def protect(match):
        token = f"\ue000{len(weights)}\ue001"
        whole, decimal, unit = match.groups()
        weights[token] = f"{whole.replace(' ', '')}{decimal or ''} {unit}"
        return token

    # The general salary redactor also detects four-digit numbers as potential pay.
    safe = strict_redact(WEIGHT.sub(protect, rules.clean_description(text)))
    for token, weight in weights.items():
        safe = safe.replace(token, weight)
    return safe


def rule_features(cards):
    @lru_cache(maxsize=4096)
    def extract(text, profession):
        safe = clean_description(text)
        role = PROFESSIONS.get(rules.normalize_fragment(profession))
        if role:
            return rules.extract_from_clean(safe, role)
        parts = rules.fragments_from_clean(safe)
        return {name: rules.extract_feature(parts, name) for name in COMMON}

    values, statuses = [], []
    fields = cards[["description", "profession"]].fillna("").astype(str)
    for description, profession in fields.itertuples(index=False, name=None):
        parsed = extract(description, profession)
        values_row, status_row = [], []
        for name, col in zip(rules.ALL_FEATURES, VALUE_COLS):
            result = parsed.get(name)
            status = result["status"] if result else "not_applicable"
            value = result["value"] if status == "resolved" else None
            values_row.append((float(value) if value is not None else np.nan) if col in NUMERIC
                              else (str(value) if value is not None else "__MISSING__"))
            status_row.append(status)
        values.append(values_row)
        statuses.append(status_row)
    return pd.concat([pd.DataFrame(values, index=cards.index, columns=VALUE_COLS),
                      pd.DataFrame(statuses, index=cards.index, columns=STATUS_COLS)], axis=1)


def train(args):
    frame, roles = market.load_data(args)
    text = market.read(args.raw, usecols=market.KEY + ["description"])
    frame = frame.merge(text, on=market.KEY, validate="one_to_one")
    frame = frame.join(rule_features(frame))
    comparison = market.read(args.baseline_oof)
    keys = market.KEY + ["group", "fold", "segment", "reference_status", "confirmed", "monthly_net_rub"]
    if len(comparison) != len(frame) or len(frame.merge(comparison[keys], on=keys, validate="one_to_one")) != len(frame):
        raise ValueError("Comparison must use exactly the same vacancies, folds and statuses")
    args.out.mkdir(parents=True, exist_ok=False)
    coverage = (frame.melt(id_vars="segment", value_vars=STATUS_COLS, var_name="feature", value_name="status")
                .groupby(["segment", "feature", "status"], as_index=False).size())
    coverage.to_csv(args.out / "feature_coverage.csv", index=False)
    partitions = ["all", *sorted(frame.segment.unique())]
    trees = {segment: [] for segment in partitions}
    held_out = {model: [] for model in ["common_rules", "segment_rules"]}
    for fold, development, test in market.development_folds(frame, roles):
        for segment in partitions:
            fit = development if segment == "all" else development[development.segment.eq(segment)]
            sample = test if segment == "all" else test[test.segment.eq(segment)]
            target = market.derived_labels(fit, market.reference_bands(fit), True)
            model = market.fit_catboost(fit, target, FEATURES, CAT)
            trees[segment].append(model.tree_count_)
            variant = "common_rules" if segment == "all" else "segment_rules"
            scored = sample[market.KEY].copy()
            scored[variant] = model.predict(sample[FEATURES]).ravel()
            held_out[variant].append(scored)
            print(f"Fold {int(fold)} {segment}: {model.tree_count_} trees", flush=True)
    for variant, parts in held_out.items():
        comparison = comparison.merge(pd.concat(parts, ignore_index=True), on=market.KEY, validate="one_to_one")
    if len(comparison) != len(frame):
        raise ValueError("Missing rules predictions")
    market.save_scores(comparison, args.out, VARIANTS)
    for segment in partitions:
        rows = frame if segment == "all" else frame[frame.segment.eq(segment)]
        target = market.derived_labels(rows, market.reference_bands(rows), True)
        model = market.catboost(int(np.median(trees[segment])), CAT).fit(rows[FEATURES], target)
        model.save_model(str(args.out / f"catboost-rules-{segment}.cbm"))
    info = dict(rules=rules.VERSION, rules_sha256=market.digest(Path(rules.__file__)),
                features=FEATURES, categorical_features=CAT, fold_trees=trees,
                features_source="Salary-redacted description; value and status only",
                baseline_oof_sha256=market.digest(args.baseline_oof),
                input_sha256={key: market.digest(getattr(args, key))
                              for key in ["raw", "labels", "splits", "reference", "baseline"]})
    (args.out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def remote_route(mode):
    return mode.where(mode.eq("remote"), "non_remote")


def predict(args):
    frame = market.read(args.input)
    if "description" not in frame:
        raise ValueError("The rules model expects a description column")
    prepared = market.prepare(frame).assign(description=frame.description)
    refined = args.reference_scope == "refined-worksite"
    worksite = refined or args.reference_scope == "worksite-route"
    city_only = args.worksite_city_only
    if city_only and (worksite or args.reference_calibration is not None or args.profile_bands is not None):
        raise ValueError("Worksite-city-only models accept no reference arguments")
    if args.profile_bands is not None and not refined:
        raise ValueError("Fixed profile bands require the refined-worksite reference")
    if worksite or city_only:
        if "city_worksite" not in frame:
            raise ValueError("Worksite models need a city_worksite column")
        if worksite and args.reference_calibration is None:
            raise ValueError("This reference scope requires a reference calibration file")
        keys = refined_keys(frame, prepared) if refined else worksite_keys(frame, prepared)
        prepared["city"] = prepared["city"].where(prepared["mode"].eq("remote"), keys.ref_city.replace("", "__MISSING__"))
    features = prepared.join(rule_features(prepared))[FEATURES]
    if args.reference_calibration is not None:
        columns = {"refined-worksite": REFINED_CALIBRATION_COLUMNS, "worksite-route": WORKSITE_CALIBRATION_COLUMNS}
        calibration = pd.read_csv(args.reference_calibration, usecols=columns.get(args.reference_scope, CALIBRATION_COLUMNS),
                                  keep_default_na=False, float_precision="round_trip")
        references = {"hierarchy": LegacyReference, "city-profession": CityProfessionReference,
                      "worksite-route": WorksiteRouteReference, "refined-worksite": RefinedWorksiteReference}
        reference = references[args.reference_scope](calibration)
        bands = reference.bands(keys if worksite else reference_keys(frame, prepared))
        if args.profile_bands is not None:
            profiles = pd.read_csv(args.profile_bands, keep_default_na=False, float_precision="round_trip")
            bands = overlay_profile_bands(bands, keys, profiles)
        features = features.join(salary_distances(prepared, bands))
        if refined:
            features = features.loc[bands.ref_p25.notna()]
    if features.empty:
        scores = pd.DataFrame(columns=[*(f"prob_{label}" for label in market.CLASSES), "market_status"])
    elif args.model.is_dir():
        mode = features["mode"]
        segments = remote_route(mode) if args.routing == "remote-split" else mode.replace("part_time", "regular")
        scores = pd.concat([market.score_model(args.model / f"catboost-rules-{segment}.cbm", rows)
                            for segment, rows in features.groupby(segments)]).sort_index()
    else:
        scores = market.score_model(args.model, features)
    frame.reindex(columns=market.KEY).join(scores).to_csv(args.out, index=False, encoding="utf-8-sig", mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command, paths, action in [
        ("train", ("raw", "labels", "splits", "reference", "baseline", "baseline-oof", "out"), train),
        ("predict", ("model", "input", "out"), predict),
    ]:
        sub = subs.add_parser(command)
        for arg in paths:
            sub.add_argument(f"--{arg}", type=Path, required=True)
        if command == "predict":
            sub.add_argument("--routing", choices=("by-segment", "remote-split"), default="by-segment")
            sub.add_argument("--reference-calibration", type=Path)
            sub.add_argument("--worksite-city-only", action="store_true",
                             help="Use the audited worksite city without adding salary distances")
            sub.add_argument("--profile-bands", type=Path)
            sub.add_argument("--reference-scope", choices=("hierarchy", "city-profession", "worksite-route", "refined-worksite"),
                             default="hierarchy")
        sub.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
