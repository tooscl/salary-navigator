"""Build a monthly-assumption scenario and retain conflicting same-offer quotes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from recover_salary_periods import (
    CLAUSE, MARKUP, MONEY, PAY, PAY_WORD, POINT_SHAPES, Quote, ROOT, SOURCE,
    SOURCE_SHA, SUPPLEMENT, SUPPLEMENT_SUFFIX, TAX, TAX_GROSS, TAX_NET,
    agrees_with_header, amounts, eligible, load_source, normalize, quoted_rates,
    same_amount, unit,
)


PRIOR = ROOT / "Analytics/salary_period_recovery_20261203/period_labels.csv"
ORDINAL = r"(?:(?:один|одну|одни|каждый|каждую|каждые)\s+)?"
WORKING = r"(?:(?:рабоч\w*|оплачиваем\w*|дневн\w*|ночн\w*)\s+)?"
UNIT_WORDS = (r"ч(?:ас)?|смен[ау]|день|сутки|выход|выезд|недел[юя]|мес(?:яц)?|"
              r"вахт[ау]|межвахт[ау]|заезд|рейс|заказ|проект|объект|доставку|штук[уа]|единиц[уа]|км|"
              r"квартал|полгода|год")
UNIT = rf"{ORDINAL}{WORKING}(?P<period>{UNIT_WORDS})\b"
SPAN = (r"(?P<count>\d{1,3}(?:[.,]\d{1,2})?(?:\s*[-–—]\s*\d{1,3})?|"
        r"один|одну|одни|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтор[аы])\s+"
        rf"{WORKING}(?P<span_unit>час(?:а|ов)?|смен(?:а|у|ы)?|дн(?:я|ей)|день|сут(?:ки|ок)|"
        r"недел(?:ю|и|ь)|мес(?:яц(?:а|ев)?)?)\b")
PAY_PREFIX = rf"(?:\b{PAY}\s*[:=–—-]?\s*)?"
# A period before the amount can end with ordinary sentence punctuation.
CLAUSE_MONEY = MONEY.removesuffix(r"(?![\d.,])") + r"(?!\d|[.,]\d)"
PATTERNS = (
    (re.compile(rf"{CLAUSE_MONEY}\s*(?:{TAX}\s*)?(?:\(\s*)?(?:/\s*|(?:за|в)\s+){UNIT}", re.I),
     "explicit_unit_suffix"),
    (re.compile(rf"^\s*[-–—*]*\s*{PAY_PREFIX}(?:(?:в|за)\s+)?{UNIT}\s*[:=–—-]\s*{CLAUSE_MONEY}", re.I),
     "explicit_unit_heading"),
    (re.compile(rf"\b{PAY}\s*[:=–—-]?\s*(?:в|за)\s+{UNIT}\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "explicit_unit_prefix"),
    (re.compile(rf",\s+(?:в|за)\s+{UNIT}\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "explicit_unit_after_comma"),
    (re.compile(rf"{CLAUSE_MONEY}\s*(?:{TAX}\s*)?(?:\(\s*)?за\s+{SPAN}", re.I),
     "explicit_span_suffix"),
    (re.compile(rf"^\s*[-–—*]*\s*{PAY_PREFIX}за\s+{SPAN}\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "explicit_span_heading"),
    (re.compile(rf"\b{PAY}\s*[:=–—-]?\s*за\s+{SPAN}\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "explicit_span_prefix"),
    (re.compile(rf",\s+за\s+{SPAN}\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "explicit_span_after_comma"),
    (re.compile(rf"\b(?P<rate_type>часов\w*|дневн\w*|суточн\w*|сменн\w*|недельн\w*)\s+"
                rf"(?:ставк\w*|оплат\w*)\s*[:=–—-]?\s*{CLAUSE_MONEY}", re.I),
     "dated_rate_heading"),
    (re.compile(rf"\b(?:смена|сутки|выход)\s+{CLAUSE_MONEY}\s*(?:{TAX}\s*)?\.?$", re.I),
     "amount_after_standalone_shift_heading"),
)
HEADING = re.compile(r"\b(?:за|в)\s+[^:]{1,36}:\s*$|\b(?:смена|сутки|день|выход)\s*:\s*$", re.I)
NEGATED = re.compile(r"(?:^|\W)не\s*$", re.I)
HAS_AMOUNT = re.compile(r"\d")
FOLLOWING_PERIOD = re.compile(rf"^\s*(?:{TAX}\s*)?(?:\(\s*)?(?:/\s*|(?:за|в)\s+)(?:{UNIT}|{SPAN})", re.I)
SPAN_REFERENCE = re.compile(rf"\bза\s+{SPAN}", re.I)
MONTH_PKG = re.compile(
    rf"{CLAUSE_MONEY}\s*(?:{TAX}\s*)?(?:в|за)\s+месяц\b\s*(?:{TAX}\s*)?"
    rf"\(\s*за\s+{SPAN}\s*\)", re.I,
)
AMOUNT_REVIEW = {"amount_scale_conflict", "tax_conflict"}


def period_name(match):
    """Keep a price for a package of shifts/days apart from a calendar month."""
    fields = match.groupdict()
    if "span_unit" in fields:
        name = fields["span_unit"].casefold()
        stem = next(prefix for prefix in ("час", "смен", "дн", "ден", "сут", "нед", "мес")
                    if name.startswith(prefix))
        base = {"час": "hour", "смен": "shift", "дн": "day", "ден": "day", "сут": "day",
                "нед": "week", "мес": "month"}[stem]
        count = fields["count"].casefold().replace(",", ".")
        return base if count in {"1", "1.0", "1.00", "один", "одну", "одни"} else f"fixed_{base}_span"
    if "rate_type" in fields:
        name = fields["rate_type"].casefold()
        prefixes = {"часов": "hour", "дневн": "day", "суточн": "day", "сменн": "shift", "недельн": "week"}
        return next(value for prefix, value in prefixes.items() if name.startswith(prefix))
    if "period" in fields:
        name = fields["period"].casefold()
    else:
        name = match.group().casefold().split()[0]
    if name in {"выход", "выезд"}:
        return "shift" if name == "выход" else "piecework"
    if name in {"объект", "доставку", "штука", "штуку", "единица", "единицу", "км"}:
        return "piecework"
    if name in {"квартал", "полгода", "год"}:
        return "fixed_month_span"
    if name in {"межвахта", "межвахту"}:
        return "rotation"
    return unit(name)


def salary_clauses(text):
    lines = [line.strip() for line in CLAUSE.split(MARKUP.sub("", normalize(text))) if line.strip()]
    for offset, line in enumerate(lines):
        yield line
        if offset + 1 < len(lines) and HEADING.search(line):
            yield f"{line} {lines[offset + 1]}"


def explicit_extra_quotes(line):
    for pattern, rule in PATTERNS:
        for match in pattern.finditer(line):
            before = line[max(0, match.start() - 42):match.start()]
            if rule.endswith("after_comma"):
                before = ""
            suffix = line[match.end():]
            supplement = max((flag.end() for flag in SUPPLEMENT.finditer(before)), default=0)
            pay_anchor = max((flag.end() for flag in PAY_WORD.finditer(before)), default=0)
            if NEGATED.search(before) or SUPPLEMENT_SUFFIX.match(suffix) or supplement > pay_anchor:
                continue
            if not rule.endswith("suffix") and FOLLOWING_PERIOD.match(suffix):
                # In a line like «День — 103 000 ₽/мес», the denominator is attached to the sum.
                continue
            paid = any(match[name] for name in ("currency", "low_currency", "low_scale", "high_scale"))
            if not (paid or PAY_WORD.search(match.group()) or PAY_WORD.search(before)):
                continue
            lower, upper = amounts(match)
            if any(not 0 < value <= 10_000_000 for value in (lower, upper) if value is not None):
                continue
            if lower is not None and upper is not None and lower > upper:
                continue
            tax_suffix = re.match(rf"\s*[,(:–—-]?\s*{TAX}", suffix, re.I)
            evidence = match.group() + (tax_suffix.group() if tax_suffix else "")
            tax = "gross" if TAX_GROSS.search(evidence) else "net" if TAX_NET.search(evidence) else "unknown"
            yield Quote(period_name(match), lower, upper, rule, tax, " ".join(evidence.split())[:150])


def direct_quotes(title, description):
    quotes = {}
    for text in (title, description):
        for line in salary_clauses(text):
            if not HAS_AMOUNT.search(line):
                continue
            for quote in (*quoted_rates(line), *explicit_extra_quotes(line)):
                if quote.rule == "one_payout_per_month":
                    continue
                left, found, right = " ".join(line.split()).partition(quote.evidence)
                if found and NEGATED.search(left):
                    continue
                if (found and quote.rule in {"period_before_amount", "period_at_start_of_line"} and
                        FOLLOWING_PERIOD.match(right)):
                    continue
                quotes.setdefault((quote_scope(quote), quote.lower, quote.upper, quote.tax), quote)
    return list(quotes.values())


def shares_bound(quote, row):
    return same_amount(quote.lower, row.lower) or same_amount(quote.upper, row.upper)


def separate_non_month_bounds(row, alternatives):
    if row.shape != "range":
        return []
    lower = [quote for quote in alternatives if same_amount(quote.lower, row.lower)]
    upper = [quote for quote in alternatives if same_amount(quote.upper, row.upper)]
    return [lower[0], upper[0]] if lower and upper else []


def span_signature(match):
    return period_name(match), re.sub(r"\s+", "", match["count"].casefold().replace(",", "."))


def quote_scope(quote):
    reference = SPAN_REFERENCE.search(quote.evidence) if quote.period.startswith("fixed_") else None
    return span_signature(reference) if reference else (quote.period, "")


def distinct_non_month_quotes(row, quotes):
    """Keep a different duration when a text explicitly equates another package with one month."""
    if not any(quote.period.startswith("fixed_") for quote in quotes):
        return quotes
    packages = set()
    for text in (row.title, row.description):
        for line in salary_clauses(text):
            for match in MONTH_PKG.finditer(line):
                lower, upper = amounts(match)
                monthly = Quote("month", lower, upper, "", "unknown", "")
                if agrees_with_header(monthly, row):
                    packages.add(span_signature(match))
    distinct = []
    for quote in quotes:
        reference = SPAN_REFERENCE.search(quote.evidence) if quote.period.startswith("fixed_") else None
        if not reference or span_signature(reference) not in packages:
            distinct.append(quote)
    return distinct


def audit(row):
    quotes = direct_quotes(row.title, row.description)
    matched = [quote for quote in quotes if agrees_with_header(quote, row)]
    non_month = [quote for quote in matched if quote.period != "month"]
    monthly = [quote for quote in matched if quote.period == "month"]
    supported_month = bool(monthly or row.recovered_period == "month" or row.user_confirmed_month)
    equivalent_packages = set()
    if non_month and supported_month:
        distinct = distinct_non_month_quotes(row, non_month)
        equivalent_packages = set(non_month) - set(distinct)
        non_month = distinct
    if non_month:
        durations = {quote_scope(quote) for quote in non_month}
        if len(durations) > 1 or supported_month:
            return "period_conflict", "", non_month[0], found_periods(matched), "same_amount"
        return "explicit_non_month", non_month[0].period, non_month[0], found_periods(matched), "same_amount"
    # Carry forward recovered non-month labels if an older quote did not survive re-tokenization.
    if row.recovered_period and row.recovered_period != "month" and not equivalent_packages:
        status = "period_conflict" if supported_month else "explicit_non_month"
        return status, "" if supported_month else row.recovered_period, None, row.recovered_period, "prior_review"

    alternatives = [quote for quote in quotes if quote.period != "month" and quote not in equivalent_packages]
    separate = separate_non_month_bounds(row, alternatives)
    if separate:
        evidence = " | ".join(quote.evidence for quote in separate)
        pair = Quote("", row.lower, row.upper, "two_explicit_non_month_bounds", "unknown", evidence)
        return "period_conflict", "", pair, found_periods(separate + monthly), "both_bounds_in_separate_quotes"
    partial = [quote for quote in alternatives if shares_bound(quote, row)]
    status = "monthly_supported" if supported_month else "monthly_assumed"
    if partial:
        return status, "month", partial[0], found_periods(partial), "one_matching_bound"
    if alternatives:
        return status, "month", alternatives[0], found_periods(alternatives), "different_amount"
    return status, "month", next(iter(monthly), None), found_periods(monthly), ""


def found_periods(quotes):
    return "|".join(sorted({quote.period for quote in quotes}))


def classify(rows):
    records = []
    for row in rows.itertuples(index=False):
        status, period, quote, units, link = audit(row)
        amount_review = row.period_status in AMOUNT_REVIEW
        target = None
        if (period == "month" and row.tax_after_quote_check == "net" and
                row.shape in POINT_SHAPES and not amount_review):
            target = (row.lower + row.upper) / 2
        records.append({
            "source": row.source, "id": row.id, "published_period": row.unit,
            "published_tax": row.tax, "tax_after_quote_check": row.tax_after_quote_check,
            "published_shape": row.shape, "published_lower_rub": row.lower, "published_upper_rub": row.upper,
            "prior_period_status": row.period_status, "prior_recovered_period": row.recovered_period,
            "rotation_context": row.rotation_context, "working_period": period, "period_decision": status,
            "amount_or_tax_review": amount_review, "monthly_net_point_rub": target,
            "quote_link": link, "quote_periods": units, "quote_period": quote.period if quote else "",
            "quote_lower_rub": quote.lower if quote else None, "quote_upper_rub": quote.upper if quote else None,
            "quote_excerpt": quote.evidence if quote else row.evidence_excerpt,
            "quote_rule": quote.rule if quote else row.evidence_rule,
        })
    return pd.DataFrame.from_records(records)


def summary_for(result):
    monthly = result.loc[result.working_period.eq("month")]
    point = monthly.loc[monthly.monthly_net_point_rub.notna()]
    contrary = result.loc[result.period_decision.isin(["explicit_non_month", "period_conflict"])]
    return {
        "snapshot_path": SOURCE.relative_to(ROOT).as_posix(), "snapshot_sha256": SOURCE_SHA,
        "prior_labels_sha256": hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
        "vacancies_audited": len(result),
        "by_decision": result.period_decision.value_counts().sort_index().to_dict(),
        "by_non_month_period": contrary.loc[contrary.working_period.ne(""),
                                             "working_period"].value_counts().sort_index().to_dict(),
        "by_month_tax_basis": monthly.tax_after_quote_check.value_counts().sort_index().to_dict(),
        "monthly_working_total": len(monthly), "monthly_net_point": len(point),
        "monthly_net_point_by_decision": point.period_decision.value_counts().sort_index().to_dict(),
        "monthly_net_point_outside_rotation": int((~point.rotation_context).sum()),
        "monthly_amount_or_tax_review": int(monthly.amount_or_tax_review.sum()),
        "alternative_non_month_evidence": monthly.quote_link.value_counts().sort_index().to_dict(),
        "new_contrary_excluding_prior_non_month": int((contrary.prior_recovered_period.eq("") |
                                                      contrary.prior_recovered_period.eq("month")).sum()),
        "previously_unresolved": result.loc[result.prior_period_status.eq("unresolved"),
                                            "period_decision"].value_counts().sort_index().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = load_source()
    current = eligible(raw)
    missing = current.loc[current.unit.eq("unspecified")]
    prior_fields = ["source", "id", "period_status", "recovered_period", "user_confirmed_month",
                    "tax_after_quote_check", "evidence_excerpt", "evidence_rule"]
    prior = pd.read_csv(PRIOR, usecols=prior_fields, dtype={"source": str, "id": str}, keep_default_na=False)
    prior["user_confirmed_month"] = prior.user_confirmed_month.astype(str).str.lower().eq("true")
    rows = missing.merge(prior, on=["source", "id"], validate="one_to_one")
    if len(rows) != len(prior) or len(rows) != len(missing):
        raise ValueError("The cohort differs from the frozen period-recovery audit")
    result = classify(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "working_monthly_labels.csv", index=False, lineterminator="\n", float_format="%.2f")
    contrary = result.loc[result.period_decision.isin(["explicit_non_month", "period_conflict"])]
    details = rows[["source", "id", "source_url", "title", "salary_raw"]].copy()
    details["source_url"] = details.source_url.str.split("?", n=1).str[0]
    contrary.merge(details, on=["source", "id"], validate="one_to_one").to_csv(
        args.output / "contradictions.csv", index=False, lineterminator="\n", float_format="%.2f",
    )
    summary = summary_for(result)
    summary["artifacts_sha256"] = {
        name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
        for name in ("working_monthly_labels.csv", "contradictions.csv")
    }
    payload = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (args.output / "summary.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
