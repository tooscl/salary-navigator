"""Compare December-only and expanded training on identical held-out employers."""

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

import market_classifier as market
import market_rules
from rules_source import kostya_rules
from utils.prepare_hourly_reliability import balanced_groups, group_offers
from utils.prepare_month_hour_hybrid import independent_workload, merge_group_constraints, weekly_schedule
from utils.salary_normalization import SALARY_RE, TAX_BRACKETS, _clean_text, _parse_salary
import vahta_extensions


AUDIT_SHA = "ab8fe35823f1bc09af22388ae1a873359afbf10af82ad9327f44ea6dd9eb8925"
EXTRA = ["title", "description", "salary_raw", "military", "employer_name_observed", "employer_profile_url",
         "Смены", "Режим работы", "Количество рабочих дней в неделю"]
TREES = 271
WORK_COUNT = re.compile(r"(?<![\d–—-])\b(\d{1,2})\s+(?:рабочих\s+|оплачиваемых\s+)?"
                        r"(?:смен|рабочих дней)\s+(?:в|за)\s+(?:календарный\s+)?месяц\b", re.I)


def net(monthly, tax):
    if tax == "net":
        return monthly
    annual = monthly * 12
    lower = 0
    for upper, rate in TAX_BRACKETS:
        monthly -= max(min(annual, upper) - lower, 0) * rate / 12
        lower = upper
    return monthly


def card_mode(card):
    if "вахт" in card["График"].casefold():
        return "rotation"
    if "удал" in card["Формат работы"].casefold():
        return "remote"
    return "part_time" if card["Занятость"].casefold() == "частичная" else "regular"


def monthly_work_count(description):
    values = set()
    for line in kostya_rules.clean_description(description).splitlines():
        for match in WORK_COUNT.finditer(line):
            left = line[max(0, match.start() - 30):match.start()]
            if re.search(r"(?:от|до|около|примерно|более|менее|или|\d+\s*[-–—/])\s*$", left, re.I):
                continue
            count = int(match[1])
            if 1 <= count <= 31:
                values.add(count)
    return values


def workload(card, unit, rotation_context):
    description = card["description"]
    if unit == "hour":
        low, high, origin = independent_workload(SimpleNamespace(
            description=description, rotation_context=rotation_context,
            mode=card["mode"], daily=card["Количество рабочих часов в день"],
            days=card["Количество рабочих дней в неделю"], shifts=card["Смены"],
            rotation=card["Режим работы"],
        ))
        return (low + high) / 2, origin
    if unit not in {"shift", "day", "week"}:
        return np.nan, "unresolved_period"
    if unit == "week":
        return (np.nan, "rotation_period_unlinked") if rotation_context else (52 / 12, "weekly_equivalent")
    counts = monthly_work_count(description)
    if len(counts) == 1:
        return counts.pop(), "explicit_monthly_workdays"
    if len(counts) > 1:
        return np.nan, "competing_monthly_workdays"
    if rotation_context:
        return np.nan, "rotation_period_unlinked"
    days, origin = weekly_schedule(card["Количество рабочих дней в неделю"], card["Смены"], card["Режим работы"])
    if days is None and origin == "missing_or_ambiguous_weekly_days":
        result = kostya_rules.extract_description(description)["common__schedule_patterns"]
        pattern = result["value"]
        if result["status"] == "resolved" and re.fullmatch(r"[1-7]/[1-7]", pattern):
            days, card_origin = weekly_schedule(card["Количество рабочих дней в неделю"], "", pattern)
            origin = "text_recurring_schedule" if days is not None else card_origin
    return (float(days) * 52 / 12, origin) if days is not None else (np.nan, origin)


def same_bounds(left, right):
    return left["low"] == right["low"] and left["high"] == right["high"]


def new_salary(card, audited):
    if audited.get("amount_or_tax_review") is True or audited.get("period_decision") == "period_conflict":
        return None, False, "previous_conflict"
    if audited.get("working_period") == "month" and audited.get("published_shape") in {"exact", "range"}:
        tax = audited["tax_after_quote_check"]
        if tax == "net":
            return None, False, "net_point_left_out_by_december_review"
        if tax == "gross" and audited.get("period_decision") == "monthly_supported":
            amount = (audited["published_lower_rub"] + audited["published_upper_rub"]) / 2
            return net(amount, tax), True, "audited_monthly_gross"
    raw = _clean_text(card["salary_raw"])
    parsed, _ = _parse_salary(raw)
    if parsed is None or parsed["shape"] not in {"exact", "range"}:
        return None, False, "salary_is_not_a_closed_point"
    tax_marker = SALARY_RE.fullmatch(raw)[5]
    tax = parsed["tax"] if tax_marker else "unknown"
    unit = parsed["unit"]
    related = [item["value"] for item in vahta_extensions.extract(card["description"])["rate_options"]["candidates"]
               if same_bounds(parsed, item["value"])]
    if related and all(q["conditional"] or q["bonus_context"] for q in related):
        return None, False, "conditional_or_supplement_amount"
    main = [q for q in related if not q["conditional"] and not q["bonus_context"]
            and q["shape"] in {"exact", "range"}]
    units = {q["unit"] for q in main}
    taxes = {q["tax"] for q in main if q["tax"] != "unknown"}
    if len(units) > 1 or (units and unit != "unspecified" and unit not in units):
        return None, False, "period_conflict"
    if len(taxes) > 1 or (taxes and tax != "unknown" and tax not in taxes):
        return None, False, "tax_conflict"
    if unit == "unspecified" and units:
        unit = units.pop()
    if tax == "unknown" and taxes:
        tax = taxes.pop()
    if tax == "unknown":
        return None, False, "unknown_tax"
    amount = (parsed["low"] + parsed["high"]) / 2
    if unit == "month":
        return net(amount, tax), True, "explicit_monthly_quote"
    if unit in {"shift", "day", "hour", "week"}:
        rotation = card["mode"] == "rotation" or audited.get("rotation_context") is True
        multiplier, origin = workload(card, unit, rotation)
        if np.isfinite(multiplier):
            return net(amount * multiplier, tax), False, f"{unit}_{origin}"
        return None, False, origin
    return None, False, "no_supported_month_or_recurring_workload"


def prepare(args):
    if market.digest(args.raw) != market.RAW_SHA256 or market.digest(args.audit) != AUDIT_SHA:
        raise ValueError("Unexpected vacancy snapshot or audit")
    raw = market.read(args.raw, usecols=list(dict.fromkeys(market.RAW + EXTRA)), keep_default_na=False)
    month = market.read(args.december, usecols=market.KEY + ["group", "mode", "target_value", "confirmed"])
    old = month.set_index(market.KEY).to_dict("index")
    audit = market.read(args.audit).set_index(market.KEY).to_dict("index")
    records = []
    for card in raw.to_dict("records"):
        key = card["source"], card["id"]
        prior = old.get(key)
        card["mode"] = prior["mode"] if prior else card_mode(card)
        if prior:
            value, confirmed, basis = prior["target_value"], prior["confirmed"], "december_reviewed"
        elif str(card["military"]).casefold() in {"true", "1", "yes", "да"}:
            value, confirmed, basis = None, False, "military"
        else:
            value, confirmed, basis = new_salary(card, audit.get(key, {}))
        if value is not None and not (np.isfinite(value) and value > 0):
            value, confirmed, basis = None, False, "invalid_amount"
        records.append(dict(source=key[0], id=key[1], mode=card["mode"],
                            monthly_net_rub=value, confirmed=confirmed, basis=basis,
                            december=prior is not None, original_group=prior["group"] if prior else ""))
    inventory = pd.DataFrame(records)
    inputs = {key: getattr(args, key) for key in ["raw", "audit", "december"]}
    save_cohort(inventory, raw, month, args.out, inputs)


def save_cohort(inventory, raw, month, out, inputs):
    chosen = inventory[inventory.monthly_net_rub.notna()].merge(raw, on=market.KEY, validate="one_to_one")
    if chosen.december.sum() != len(month) or len(month) != 7300:
        raise ValueError("December labels were lost")
    chosen[market.FEATURES] = market.prepare(chosen)
    chosen["segment"] = chosen["mode"].replace("part_time", "regular")
    print(f"Candidate labels: {len(chosen)} from {len(raw)} vacancies", flush=True)
    print(chosen.groupby(["segment", "basis"]).size().to_string(), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    inventory.drop(columns="original_group").to_csv(out / "eligibility.csv.gz", index=False)
    group_fields, report = group_offers(chosen)
    previous = chosen.loc[chosen.december, ["original_group"]].rename_axis("vacancy").reset_index()
    fields = merge_group_constraints(chosen, previous, group_fields)
    chosen[["group", "employer"]] = fields[["group", "employer"]]
    chosen["kind"] = "point"
    chosen["stratum"] = chosen.segment + "|" + np.select(
        [chosen.december & chosen.confirmed, chosen.december, chosen.confirmed],
        ["december_confirmed", "december_assumed", "added_month"], default="added_equivalent",
    )
    for fold, test in enumerate(balanced_groups(chosen, [1 / 3] * 3, market.SEED)):
        chosen.loc[test.index, "fold"] = fold
    if chosen.fold.isna().any() or not chosen.groupby("group").fold.nunique().eq(1).all():
        raise ValueError("Employer groups cross test folds")
    chosen["fold"] = chosen.fold.astype(int)
    chosen = chosen.join(market_rules.rule_features(chosen))
    columns = market.KEY + ["group", "segment", "fold", "confirmed", "basis", "december", *market_rules.FEATURES]
    columns.extend(name for name in ["open_salary_shape", "open_period_basis", "open_tax"] if name in chosen)
    chosen[columns].to_csv(out / "cohort.csv.gz", index=False)
    (out / "cohort_info.json").write_text(json.dumps(
        dict(raw=len(raw), selected=len(chosen), added=int((~chosen.december).sum()),
             group_construction=report, groups=chosen.group.nunique(),
             input_sha256={key: market.digest(path) for key, path in inputs.items()}),
        ensure_ascii=False, indent=2), encoding="utf-8")


def expand(args):
    if market.digest(args.raw) != market.RAW_SHA256:
        raise ValueError("Unexpected vacancy snapshot")
    raw = market.read(args.raw, usecols=list(dict.fromkeys(market.RAW + EXTRA)), keep_default_na=False)
    month = market.read(args.december, usecols=market.KEY + ["group"])
    inventory = market.read(args.eligibility).merge(
        month.rename(columns={"group": "original_group"}), on=market.KEY, how="left", validate="one_to_one",
    )
    inventory["original_group"] = inventory.original_group.fillna("")
    labels = market.read(args.open_labels, usecols=market.KEY + [
        "mode", "shape", "target_value", "confirmed", "label_origin", "period_basis", "tax",
    ])
    eligible = inventory.loc[inventory.basis.eq("salary_is_not_a_closed_point"), market.KEY + ["mode"]]
    if len(eligible.merge(labels, on=market.KEY + ["mode"], validate="one_to_one")) != len(labels):
        raise ValueError("Open-salary labels must be new eligible cards with the original mode")
    if not (np.isfinite(labels.target_value) & labels.target_value.gt(0)).all():
        raise ValueError("Invalid monthly point label")
    index = inventory.set_index(market.KEY, verify_integrity=True)
    additions = labels.set_index(market.KEY)
    index.loc[additions.index, "monthly_net_rub"] = additions.target_value
    index.loc[additions.index, "basis"] = additions.label_origin
    index.loc[additions.index, "confirmed"] = additions.confirmed
    index.loc[additions.index, "open_salary_shape"] = additions["shape"]
    index.loc[additions.index, "open_period_basis"] = additions.period_basis
    index.loc[additions.index, "open_tax"] = additions.tax
    inputs = {key: getattr(args, key) for key in ["raw", "december", "eligibility", "open_labels"]}
    save_cohort(index.reset_index(), raw, month, args.out, inputs)


def train(args):
    chosen = market.read(args.out / "cohort.csv.gz")
    chosen[market_rules.CAT] = chosen[market_rules.CAT].fillna("__MISSING__").astype(str)
    cols = market_rules.FEATURES
    held_out = []
    for fold, test in chosen.groupby("fold"):
        dev = chosen[chosen.fold.ne(fold)].copy()
        bands = market.reference_bands(dev)
        dev["target"] = market.derived_labels(dev, bands, True)
        scored = test[market.KEY + ["group", "segment", "mode", "fold", "confirmed", "basis",
                                   "december", "monthly_net_rub"]].copy()
        scored["reference_status"] = market.derived_labels(test, bands, False)
        for variant, fit in [("december_only", dev[dev.december]), ("expanded", dev)]:
            model = market.catboost(TREES, market_rules.CAT).fit(fit[cols], fit.target)
            scored[variant] = model.predict(test[cols]).ravel()
            print(f"Fold {fold}: {variant} {len(fit)} train, {len(test)} test", flush=True)
        held_out.append(scored)
    comparison = pd.concat(held_out, ignore_index=True)
    if len(comparison) != len(chosen) or comparison.duplicated(market.KEY).any():
        raise ValueError("Missing or duplicated test predictions")
    report = []
    for scope, rows in [("entire", comparison), ("december", comparison[comparison.december]),
                        ("added", comparison[~comparison.december])]:
        for segment, population in [("all", rows), *list(rows.groupby("segment"))]:
            for confirmed, subset in [("all", population), ("confirmed", population[population.confirmed])]:
                if not len(subset):
                    continue
                for variant in ["december_only", "expanded"]:
                    _, recall, f1, support = market.precision_recall_fscore_support(
                        subset.reference_status, subset[variant], labels=market.CLASSES, zero_division=0,
                    )
                    report.append(dict(scope=scope, segment=segment, period=confirmed, model=variant,
                                       n=len(subset), groups=subset.group.nunique(), macro_f1=f1.mean(),
                                       accuracy=market.accuracy_score(subset.reference_status, subset[variant]),
                                       **{f"f1_{label}": f1[i] for i, label in enumerate(market.CLASSES)},
                                       **{f"support_{label}": support[i] for i, label in enumerate(market.CLASSES)}))
    result = pd.DataFrame(report)
    result.to_csv(args.out / "metrics.csv", index=False)
    comparison.to_csv(args.out / "predictions_oof.csv.gz", index=False)
    target = market.derived_labels(chosen, market.reference_bands(chosen), True)
    model = market.catboost(TREES, market_rules.CAT).fit(chosen[cols], target)
    model.save_model(str(args.out / "catboost-rules-expanded.cbm"))
    print(result.loc[result.segment.eq("all"), ["scope", "period", "model", "n", "macro_f1"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, paths, action in [
        ("prepare", ("raw", "audit", "december", "out"), prepare),
        ("expand", ("raw", "december", "eligibility", "open-labels", "out"), expand),
        ("train", ("out",), train),
    ]:
        sub = commands.add_parser(command)
        for arg in paths:
            sub.add_argument(f"--{arg}", required=True, type=Path)
        sub.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
