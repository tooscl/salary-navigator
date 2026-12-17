"""Re-audit the salary and actual work location of the fixed market cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import market_classifier as market
from market_corpus import AUDIT_SHA, net, workload
from recover_salary_bounds import FIELDS, UNIT_FROM_AUDIT, one, open_offer, parse_ranges
from rules_source import kostya_rules
from utils.salary_normalization import SALARY_RE, UNITS, _clean_text, _parse_salary
import vahta_extensions


COUNTRY = (r"израил\w*|(?:южн\w+\s+)?коре(?:я|ю|е|и)|оаэ|дуба[йеяи]|турци\w*|"
           r"польш\w*|германи\w*|финлянди\w*|норвеги\w*|литв\w*|латви\w*|эстони\w*|"
           r"казахстан\w*|беларус\w*|белорусси\w*|армен\w*|грузи(?:я|ю|и|ей)|абхази\w*|"
           r"серби\w*|чехи\w*|словаки\w*|франци\w*|великобритани\w*|англи(?:я|и|ю|ей)|сша|"
           r"канад\w*|япони\w*|кита[йеяи]|монголи\w*|таиланд\w*|вьетнам\w*|кипр\w*|"
           r"узбекистан\w*|кыргызстан\w*|киргизи\w*|таджикистан\w*|азербайджан\w*|"
           r"нидерланд\w*|швеци\w*|испани\w*|итали\w*|модиин\w*|тель\s*[-–]?\s*авив\w*|"
           r"сеул\w*|минск\w*|астан\w*|алмат\w*|ереван\w*|тбилиси|баку|ташкент\w*")
ABROAD = rf"(?:{COUNTRY}|за\s+(?:границ\w*|рубеж\w*))\b"
TITLE_SITE = re.compile(rf"(?:^\s*(?:{COUNTRY})\s*[.,:–—-]|\b(?:в|на)\s+(?:ю\.\s*)?{ABROAD}|"
                        r"\bза\s+(?:границ\w*|рубеж\w*)|\bвылет\s+из\s+(?:рф|россии)\b)", re.I)
BODY_SITE = re.compile(rf"\b(?:работа(?:ть)?\s+(?:предстоит\s+)?|место\s+работы\s*[:–—-]?\s*|"
                       rf"переезд\s+|трудоустройство\s+)(?:(?:в|на)\s+)?{ABROAD}", re.I)
FOREIGN_CURRENCY = re.compile(r"\b(?:зарплат\w*|выплат\w*|получ(?:ите|ать))[^.\n]{0,45}"
                              r"\bв\s+(?:шекел\w*|вонах|дирхам\w*|злотых)\b", re.I)
DESCRIPTION_REPLACEMENTS = {"day", "shift", "hour", "week"}
VALID_PERIODS = {"month", *DESCRIPTION_REPLACEMENTS}
# Rounding and calendar conversion magnify errors in the card's unit. Require
# independent confirmation for extraordinary unlinked short-period quotes.
REVIEW_LIMITS = {"hour": (75, 5000), "day": (400, 25000), "shift": (400, 25000), "week": (1500, 180000)}


def foreign_reason(card):
    title = kostya_rules.normalize_fragment(card["title"])
    body = kostya_rules.normalize_fragment(kostya_rules.clean_description(card["description"]))
    workplace = kostya_rules.normalize_fragment(card["Где предстоит работать"])
    if TITLE_SITE.search(title) and not re.search(r"\b(?:вэд|закупщик|по\s+закупкам)\b", title):
        return "foreign_work_location_in_title"
    if BODY_SITE.search(body) or re.fullmatch(ABROAD, workplace):
        return "foreign_work_location_in_description_or_site"
    if FOREIGN_CURRENCY.search(body):
        return "foreign_salary_currency_in_description"
    return ""


def rate_quotes(description):
    extracted = vahta_extensions.extract(description)["rate_options"]["candidates"]
    for item in extracted:
        rate = item["value"]
        yield (rate["low"], rate["high"], rate["shape"], rate["unit"],
               rate["tax"] if rate["tax"] != "unknown" else "",
               rate["conditional"] or rate["bonus_context"])
    for quote in parse_ranges(description):
        yield quote.low, quote.high, "range", quote.unit, quote.tax, quote.weak


def amount_bounds(parsed):
    if parsed["shape"] == "from":
        return parsed["low"], parsed["low"]
    if parsed["shape"] == "to":
        return parsed["high"], parsed["high"]
    return parsed["low"], parsed["high"]


def fits(card_shape, lhs, rhs, quote_shape, low, high):
    def close(first, second):
        return abs(first - second) <= .05 * first

    if card_shape == "to":
        return quote_shape in {"range", "to"} and close(rhs, high)
    if card_shape == "from":
        return quote_shape in {"range", "from"} and close(lhs, low)
    return quote_shape in {"range", "exact"} and close(lhs, low) and close(rhs, high)


def normalize(card, prior, audit):
    if prior.get("amount_provenance") in {"description_review", "user_confirmed"} and prior.get("confirmed") is True:
        return prior["target_value"], "reviewed_explicit_month", True
    raw = _clean_text(card["salary_raw"])
    match = SALARY_RE.fullmatch(raw)
    if not match:
        return np.nan, "unparsed_card_salary", False
    boundary = open_offer(card["salary_raw"])
    if boundary:
        shape, left, unit, card_tax = boundary
        right = left
    else:
        parsed, _ = _parse_salary(raw)
        if not parsed:
            return np.nan, "unparsed_card_salary", False
        shape = parsed["shape"]
        left, right = amount_bounds(parsed)
        unit = UNITS.get(match[4], "")
        card_tax = parsed["tax"] if match[5] else ""
    if not (0 < left <= right):
        return np.nan, "invalid_card_amount", False
    if audit.get("amount_or_tax_review") is True or audit.get("period_decision") == "period_conflict":
        return np.nan, "archived_amount_tax_or_period_conflict", False
    audited_unit = UNIT_FROM_AUDIT.get(audit.get("published_period"), "")
    if audit.get("period_decision") == "monthly_supported" or prior.get("confirmed") is True:
        audited_unit = one([audited_unit, "month"])
    if audit.get("period_decision") == "explicit_non_month":
        audited_unit = one([audited_unit, UNIT_FROM_AUDIT.get(audit.get("quote_period"), "")])
    known_unit = one([unit, audited_unit])
    audited_tax = audit.get("tax_after_quote_check", "")
    tax = one([card_tax, audited_tax if audited_tax in {"net", "gross"} else ""])
    if known_unit == "conflict" or tax == "conflict":
        return np.nan, "conflicting_card_tax_or_period", False

    quotes = set(rate_quotes(card["description"]))
    linked = {(low, high, quote_shape, quote_unit, quote_tax) for low, high, quote_shape, quote_unit, quote_tax, weak in quotes
              if not weak and quote_unit in VALID_PERIODS and fits(shape, left, right, quote_shape, low, high)}
    evidence_unit = one(quote[3] for quote in linked)
    if evidence_unit == "conflict" or one([known_unit, evidence_unit]) == "conflict":
        return np.nan, "competing_linked_periods", False
    resolved_unit = known_unit or evidence_unit
    tax = one([tax, *(q[4] for q in linked)])
    if tax == "conflict":
        return np.nan, "competing_linked_tax", False

    rotation = card["mode"] == "rotation" or audit.get("rotation_context") is True
    if not resolved_unit and shape == "range" and not rotation:
        recurring = {(low, quote_unit, quote_tax) for low, high, quote_shape, quote_unit, quote_tax, weak in quotes
                     if not weak and quote_shape == "exact" and low == high and quote_unit in DESCRIPTION_REPLACEMENTS}
        if len(recurring) == 1 and not any(q[3] == "month" for q in quotes):
            rate, rate_unit, rate_tax = next(iter(recurring))
            factor, origin = workload(card, rate_unit, False)
            recurring_tax = one([tax, rate_tax])
            if np.isfinite(factor) and left <= rate * factor <= right and recurring_tax in {"net", "gross"}:
                return round(net(rate * factor, recurring_tax), 2), f"description_{rate_unit}_{origin}", True
    if resolved_unit not in VALID_PERIODS:
        return np.nan, "period_not_supported", False
    if tax not in {"net", "gross"}:
        return np.nan, "tax_not_supported", False
    if resolved_unit == "month":
        factor, basis = 1, "explicit_month"
    else:
        factor, origin = workload(card, resolved_unit, rotation)
        if not np.isfinite(factor) or factor <= 0:
            return np.nan, "workload_not_supported", False
        basis = f"{resolved_unit}_{origin}"
    ranges = {(low, high) for low, high, quote_shape, _, _ in linked if quote_shape == "range"}
    if resolved_unit in REVIEW_LIMITS and not linked:
        floor, ceiling = REVIEW_LIMITS[resolved_unit]
        if left < floor or right > ceiling or right / left > 5:
            return np.nan, "short_period_amount_needs_corroboration", False
    if len(ranges) == 1:
        low, high = next(iter(ranges))
        return round(net((low + high) * factor / 2, tax), 2), f"linked_range_{basis}", True
    if len(ranges) > 1:
        return np.nan, "competing_linked_amounts", False
    closed = shape in {"exact", "range"}
    return round(net((left + right) * factor / 2, tax), 2), basis if closed else f"open_bound_{basis}", closed


def review(args):
    if market.digest(args.raw) != market.RAW_SHA256 or market.digest(args.audit) != AUDIT_SHA:
        raise ValueError("Unexpected source snapshot")
    raw_columns = list(dict.fromkeys(market.KEY + FIELDS + ["salary_raw", "Где предстоит работать"]))
    raw = market.read(args.raw, usecols=raw_columns, keep_default_na=False)
    cohort = market.read(args.cohort, usecols=market.KEY + ["mode", "monthly_net_rub", "basis"])
    if len(cohort) != 19070:
        raise ValueError("Expected the same 19,070 candidate cards as the previous run")
    data = cohort.merge(raw, on=market.KEY, validate="one_to_one")
    if len(data) != len(cohort):
        raise ValueError("Missing original cards")
    aprior = market.read(args.december).set_index(market.KEY).to_dict("index")
    audits = market.read(args.audit).set_index(market.KEY).to_dict("index")
    rows = []
    foreign_bodies = set()
    for card in data.to_dict("records"):
        reason = foreign_reason(card)
        if reason and len(card["description"]) >= 100:
            foreign_bodies.add(kostya_rules.normalize_fragment(kostya_rules.clean_description(card["description"])))
        rows.append((card, reason))
    decisions = []
    for card, abroad in rows:
        key = tuple(card[field] for field in market.KEY)
        if not abroad and len(card["description"]) >= 100:
            body = kostya_rules.normalize_fragment(kostya_rules.clean_description(card["description"]))
            abroad = "matching_foreign_description" if body in foreign_bodies else ""
        value, basis, closed = (np.nan, abroad, False) if abroad else normalize(card, aprior.get(key, {}), audits.get(key, {}))
        if np.isfinite(value) and value <= 0:
            raise ValueError(f"Non-positive normalized salary for {key}")
        decisions.append(dict(source=key[0], id=key[1], mode=card["mode"], title=card["title"],
                              old_salary=card["monthly_net_rub"], old_basis=card["basis"],
                              published_salary=" ".join(card["salary_raw"].split()), clean_salary=value,
                              clean_basis=basis, closed=closed, foreign=bool(abroad)))
    audited = pd.DataFrame(decisions)
    args.out.mkdir(parents=True, exist_ok=True)
    temporary = args.out / "normalization-audit.tmp.csv.gz"
    audited.to_csv(temporary, index=False)
    temporary.replace(args.out / "normalization-audit.csv.gz")
    print(json.dumps(dict(rows=len(audited), foreign=int(audited.foreign.sum()),
                          supported=Counter(audited.loc[audited.clean_salary.notna(), "mode"]),
                          reasons=Counter(audited.clean_basis)), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "cohort", "december", "audit", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    review(parser.parse_args())


if __name__ == "__main__":
    main()
