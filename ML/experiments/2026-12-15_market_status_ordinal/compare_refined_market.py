"""Test explicit monthly picker ranges and vehicle ownership on fixed market cases."""

import argparse
import json
from pathlib import Path
import re

import pandas as pd

import market_classifier as market
from compare_worksite_market import job_lines
from market_corpus import net
from market_reference import DRIVER, Q, legacy_quantiles, status
from recover_salary_bounds import one, parse_ranges
from retrain_clean_market import summarize
from rules_source.kostya_rules import normalize_fragment
from utils.salary_normalization import SALARY_RE, UNITS, _clean_text


PICKER = "Комплектовщик"
OWN = re.compile(r"\b(?:со?\s+(?:своим|личным|собственным)|на\s+(?:сво[её]м|личном|собственном))\s+"
                 r"(?:грузов\w+\s+)?(?:авто\w*|машин\w*|газел\w*|фургон\w*)\b", re.I)
COMPANY = re.compile(r"\b(?:корпоративн\w*\s+(?:грузов\w*\s+)?(?:авто\w*|машин\w*|фургон\w*|газел\w*)|"
                     r"(?:авто\w*|машин\w*|фургон\w*)\s+(?:компании|работодателя)|"
                     r"(?:компания\s+)?(?:предоставля\w*|выда[её]м)\s+(?:грузов\w*\s+)?(?:машин\w*|авто\w*))\b", re.I)
MONTH_PREFIX = re.compile(r"^\W*(?:зарплата|доход|оклад|з\s*/\s*п)?\s*(?:за\s+|в\s+)?месяц\s*[:–—-]?\s*(?=от\s+|\d)", re.I)
NON_RECURRING = re.compile(r"\b(?:приведи\s+друга|перв\w*\s+месяц|стажиров\w*|премия\s+за|бонус\s+за|компенсация\s+за)\b", re.I)


def vehicle_owner(title, lines, field):
    texts = [normalize_fragment(title), normalize_fragment(field), *lines]
    own = [text for text in texts if OWN.search(text)]
    provided = [text for text in texts if COMPANY.search(text)]
    if own and provided:
        return "unknown", "conflicting_vehicle_evidence", " / ".join([own[0], provided[0]])
    if own:
        return "own", "explicit", own[0]
    if provided:
        return "company", "explicit", provided[0]
    full = " ".join(texts)
    # A specific assigned vehicle with fleet support is contextual evidence.
    if (re.search(r"работа на самосвалах|\bна тягач\w*\b|\bавтопарк\b", full)
            and re.search(r"ремонт|топливн\w+\s+карт\w*|топливо за счет компании", full)):
        return "company", "fleet_context", "Назначенная техника и обслуживание в описании"
    if (re.search(r"^водитель\s+на\s+[а-яa-z\d-]+(?:\s+[а-яa-z\d-]+){1,3}$", texts[0])
            and re.search(r"\b(?:со\s+склада|с\s+централизованного\s+склада)\s+компании\b", full)):
        return "company", "assigned_vehicle_context", "Конкретная машина и выезд со склада компании"
    return "unknown", "unsupported_vehicle_ownership", ""


def explicit_monthly_range(raw_salary, lines, prior_basis, prior_salary):
    header = SALARY_RE.fullmatch(_clean_text(raw_salary))
    card_tax = ""
    if header and header[5]:
        card_tax = "net" if header[5] in {"на руки", "net"} else "gross"
    offers = {}
    for line in lines:
        if NON_RECURRING.search(line):
            continue
        normalized = re.sub(r"(?<=\d)\s*[рp]\b\.?", " ₽", line)
        monthly = MONTH_PREFIX.sub("", normalized)
        text = f"зарплата {monthly} в месяц" if monthly != normalized else normalized
        for quote in parse_ranges(text):
            if quote.unit == "month":
                tax = one([card_tax, quote.tax])
                if tax in {"net", "gross"}:
                    offers[quote.low, quote.high, tax] = line
    if len(offers) == 1:
        (low, high, tax), evidence = next(iter(offers.items()))
        return round(net((low + high) / 2, tax), 2), "explicit_monthly_range_in_text", evidence
    if len(offers) > 1:
        return None, "multiple_monthly_ranges", " / ".join(dict.fromkeys(offers.values()))
    if prior_basis == "linked_range_explicit_month":
        return prior_salary, "previously_verified_explicit_monthly_range", raw_salary
    if header and not header[1] and header[3] and UNITS.get(header[4]) == "month" and card_tax:
        bounds = [float(header[i].replace(" ", "").replace(",", ".")) for i in (2, 3)]
        if bounds[0] < bounds[1]:
            return round(net(sum(bounds) / 2, card_tax), 2), "explicit_monthly_range_in_card", raw_salary
    return None, "no_verified_monthly_range", ""


def refine(args):
    audited = pd.DataFrame(json.loads(args.worksite_audit.read_text(encoding="utf-8")))
    raw = market.read(args.raw, usecols=market.KEY + ["description", "salary_raw", "Автомобиль"], keep_default_na=False)
    wages = market.read(args.normalization_audit, usecols=market.KEY + ["clean_basis", "closed"])
    cards = audited.merge(raw, on=market.KEY, validate="one_to_one").merge(wages, on=market.KEY, validate="one_to_one")
    if len(cards) != len(audited) or len(cards) != 895 or not cards.closed.all():
        raise ValueError("Expected the fixed reference of 895 closed salaries")
    decisions = []
    for row in cards.to_dict("records"):
        salary, basis, wage_evidence = row["monthly_net_rub"], row["clean_basis"], ""
        owner, ownership_basis, ownership_evidence = "", "", ""
        if row["profession"] in {DRIVER, PICKER} and row["mode"] == "regular":
            lines = job_lines(row["description"])
            if row["profession"] == DRIVER:
                owner, ownership_basis, ownership_evidence = vehicle_owner(row["title"], lines, row["Автомобиль"])
            else:
                salary, basis, wage_evidence = explicit_monthly_range(row["salary_raw"], lines, basis, salary)
        record = {key: row[key] for key in [*market.KEY, "group", "title", "mode", "city_worksite", "profession",
                                                 "route", "site_source", "monthly_net_rub"]}
        decisions.append(record | dict(refined_salary=salary, refined_basis=basis, wage_evidence=wage_evidence,
                                       vehicle_owner=owner, ownership_basis=ownership_basis,
                                       ownership_evidence=ownership_evidence))
    return pd.DataFrame(decisions)


def lookup(cases, audited):
    eligible = audited.loc[audited["mode"].eq("regular") & audited.city_worksite.ne("") & audited.refined_salary.notna()]
    bands = []
    pools = []
    for (city, profession, route, owner), sub in cases.groupby(["city", "profession", "route_kind", "vehicle_owner"], sort=False):
        comparison = eligible.loc[eligible.profession.eq(profession)]
        if profession == DRIVER:
            comparison = comparison.loc[comparison.route.eq(route) & comparison.vehicle_owner.eq(owner)]
        local = comparison.loc[comparison.city_worksite.eq(city)]
        local_groups = local.group.nunique()
        use_local = local_groups >= 3
        selected = local if use_local else comparison
        if selected.empty:
            raise ValueError(f"No comparable closed references for {city}, {profession}, {route}, {owner}")
        weights = 1 / selected.groupby("group").group.transform("size").to_numpy()
        weights /= weights.sum()
        quantiles = legacy_quantiles([(selected.refined_salary.to_numpy(), weights)])
        info = dict(zip(Q, quantiles)) | dict(local_groups=local_groups, groups=selected.group.nunique(),
                                              n=len(selected), scope="city" if use_local else "all_cities_same_group")
        bands.append(pd.DataFrame([info] * len(sub), index=sub.index))
        pools.append(dict(city=city, profession=profession, route=route, owner=owner, **info,
                          contributors=selected.assign(weight=weights).to_dict(orient="records")))
    return pd.concat(bands).reindex(cases.index), pools


def run(args):
    audited = refine(args)
    out = args.out
    out.mkdir(exist_ok=True)
    audited.to_json(out / "calibration_audit.json", orient="records", force_ascii=False, indent=2)
    if args.audit_only:
        return
    cases = pd.DataFrame(json.loads(args.benchmark.read_text(encoding="utf-8")))
    if len(cases) != 108 or not cases.worksite_route_status.eq(cases.worksite_routed_status).all():
        raise ValueError("Expected the same benchmark used to score the latest models")
    cases["vehicle_owner"] = [vehicle_owner("", job_lines(text), "")[0] if job == DRIVER else ""
                              for job, text in zip(cases.profession, cases.description)]
    if not cases.loc[cases.profession.eq(DRIVER), "vehicle_owner"].eq("company").all():
        raise ValueError("The frozen driver cases specify a company vehicle")
    bands, pools = lookup(cases, audited)
    cases["refined_status"] = status(cases[["monthly_net_rub"]].join(bands))
    cases = cases.join(bands.add_prefix("refined_"))
    cases.to_json(out / "synthetic_comparison.json", orient="records", force_ascii=False, indent=2)
    methods = ["worksite_routed_status", "refined_status"]
    summary = dict(synthetic=summarize(cases, methods, "expected_status"),
                   predicted_above={col: int(cases[col].eq("above").sum()) for col in methods},
                   benchmark_sha256=market.digest(args.benchmark), profiles=pools)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "profiles"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "worksite-audit", "normalization-audit", "benchmark", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
