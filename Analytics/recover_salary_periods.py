"""Recover documented pay periods from a frozen snapshot without rewriting its quotes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyze_priority_salary_formats import salary_frame
from ML.text_features.salary_leakage import normalize
from utils.audit_hourly_quote_units import AMOUNT, number, standard_unit
from utils.prepare_hourly_salary_study import REVISION, SOURCE, SOURCE_SHA, load_source


USER_CONFIRMED_MONTH = {
    "8346260522", "8589585841", "8469253551", "3103320818", "7799720791",
}
CONFIRMED = {"text_matched", "user_confirmed"}
POINT_SHAPES = {"exact", "range"}
CONTROL_PERIODS = {"hour", "shift", "day", "week", "month"}
SCALE = r"(?:тыс(?:яч\w*)?\.?|[кk])(?!\w)"
RUBLES = r"(?:₽|руб(?:л\w*)?\.?|[рp]\.?|rub)(?!\w)"
NET = r"(?:на\s+руки|чистыми|net\b)"
GROSS = r"(?:до\s+вычета(?:\s+налог\w*|\s+ндфл)?|до\s+налог\w*|gross\b)"
TAX = rf"(?:{NET}|{GROSS})"
MONEY = (
    rf"(?<![\d.,/])(?:(?P<bound>от|до|не\s+менее|не\s+более)\s+)?"
    rf"(?P<low>{AMOUNT})(?:[ \t]*(?P<low_scale>{SCALE}))?"
    rf"(?:[ \t]*(?P<low_currency>{RUBLES}))?"
    rf"(?:[ \t]*(?:[-–—−]|\bдо\b)[ \t]*(?P<high>{AMOUNT})"
    rf"(?:[ \t]*(?P<high_scale>{SCALE}))?)?"
    rf"(?:[ \t]*(?P<currency>{RUBLES}))?(?![\d.,])"
)
PERIOD_WORD = r"ч(?:ас)?|смен[ау]|день|сутки|недел[юя]|мес(?:яц)?|вахт[ау]|заезд|рейс|заказ|проект"
PERIOD = rf"(?P<period>{PERIOD_WORD})\b"
PAY = (r"(?:зарплат\w*|заработн\w*\s+плат\w*|заработ\w*|оклад\w*|оплат\w*|доход\w*|"
       r"ставк\w*|вознагражден\w*|з\s*[/.-]?\s*п)")
CLAUSE = re.compile(r"[\r\n;!?•]+|(?<=\.)\s+(?=[А-ЯЁA-Z])")
AFTER = re.compile(
    rf"{MONEY}\s*(?:{TAX}\s*)?(?:/\s*|(?:в|за)\s+(?:одн[уо]\s+|один\s+)?){PERIOD}", re.I,
)
BEFORE = re.compile(
    rf"\b{PAY}\s*(?:в|за)\s+(?:одн[уо]\s+|один\s+)?{PERIOD}\s*[:=–—-]?\s*{MONEY}", re.I,
)
LEADING_PERIOD = re.compile(
    rf"^\s*[-–—*]*\s*(?:в|за)\s+{PERIOD}\s*[:=–—-]?\s*{MONEY}", re.I,
)
MONTHLY = re.compile(
    rf"\b(?:ежемесячн\w*|месячн\w*)\s+{PAY}\s*[:=–—-]?\s*{MONEY}", re.I,
)
MONTHLY_AFTER = re.compile(rf"{MONEY}\s*(?:{TAX}\s*)?ежемесячно\b", re.I)
CADENCE = re.compile(
    rf"\b{PAY}\s*[:–—-]?\s*(?:(?:1|один)\s+)?раз\s+в\s+месяц\b\s*[:=–—-]?\s*{MONEY}", re.I,
)
PAY_ANCHOR = re.compile(rf"\b{PAY}\s*[:=–—-]?\s*$", re.I)
PAY_WORD = re.compile(rf"\b{PAY}\b", re.I)
SUPPLEMENT = re.compile(
    r"\b(?:бонус\w*|преми\w*|надбав\w*|доплат\w*|компенсац\w*|аванс\w*|"
    r"штраф\w*|аренд\w*|стоимост\w*|расход\w*|суточн\w*|под[ъь]емн\w*)\b", re.I,
)
SUPPLEMENT_SUFFIX = re.compile(r"\s*[,–—-]?\s*на\s+(?:питание|проживание|проезд)\b", re.I)
TAX_NET = re.compile(NET, re.I)
TAX_GROSS = re.compile(GROSS, re.I)
MARKUP = re.compile(r"\*{2,3}|(?<=\d)\*(?=\s+|$)")


@dataclass(frozen=True)
class Quote:
    period: str
    lower: float | None
    upper: float | None
    rule: str
    tax: str
    evidence: str


def unit(period):
    if period in {"день", "сутки"}:
        return "day"
    if period in {"вахта", "вахту", "заезд"}:
        return "rotation"
    if period in {"рейс", "заказ", "проект"}:
        return "piecework"
    return standard_unit(period)


def amounts(match):
    """Keep the advertised bound type and expand only written scale markers."""
    low, high = number(match["low"]), number(match["high"]) if match["high"] else None
    if match["low_scale"] or (match["high_scale"] and low < 1000):
        low *= 1000
    if high is not None:
        if match["high_scale"] or (match["low_scale"] and high < 1000):
            high *= 1000
        return low, high
    bound = (match["bound"] or "").casefold()
    if bound in {"от", "не менее"}:
        return low, None
    if bound in {"до", "не более"}:
        return None, low
    return low, low


def quoted_rates(text):
    patterns = [(AFTER, "amount_before_period"), (BEFORE, "period_before_amount"),
                (LEADING_PERIOD, "period_at_start_of_line"),
                (MONTHLY, "monthly_pay"), (MONTHLY_AFTER, "monthly_pay"),
                (CADENCE, "one_payout_per_month")]
    for line in CLAUSE.split(MARKUP.sub("", normalize(text))):
        for expression, rule in patterns:
            for match in expression.finditer(line):
                before = line[max(0, match.start() - 42):match.start()]
                suffix = line[match.end():]
                # A later pay anchor can introduce a different quote after a bonus.
                supplemental = [flag.end() for flag in SUPPLEMENT.finditer(before)]
                pay_anchor = max((flag.end() for flag in PAY_WORD.finditer(before)), default=0)
                if (supplemental and max(supplemental) > pay_anchor and
                        not re.search(r"[,.\-–—]", before[max(supplemental):])):
                    continue
                if SUPPLEMENT_SUFFIX.match(suffix):
                    continue
                has_money = match["currency"] or match["low_currency"] or match["low_scale"] or match["high_scale"]
                if not has_money and expression in {AFTER, MONTHLY_AFTER} and not PAY_ANCHOR.search(before):
                    continue
                if not has_money and expression is LEADING_PERIOD:
                    continue
                lower, upper = amounts(match)
                if any(not 0 < value <= 10_000_000 for value in (lower, upper) if value is not None):
                    continue
                if lower is not None and upper is not None and lower > upper:
                    continue
                period = unit(match["period"].casefold()) if "period" in match.groupdict() else "month"
                # Only an adjacent tax phrase belongs to this quote.
                tax_suffix = re.match(rf"\s*[,(:–—-]?\s*{TAX}", suffix, re.I)
                evidence = match.group() + (tax_suffix.group() if tax_suffix else "")
                tax = "gross" if TAX_GROSS.search(evidence) else "net" if TAX_NET.search(evidence) else "unknown"
                yield Quote(period, lower, upper, rule, tax, " ".join(evidence.split())[:150])


def same_amount(value, headline, multiplier=1):
    return value is not None and pd.notna(headline) and abs(value - headline * multiplier) <= .01


def same_bounds(quote, lower, upper, multiplier=1):
    return all(
        (value is None and pd.isna(headline)) or same_amount(value, headline, multiplier)
        for value, headline in [(quote.lower, lower), (quote.upper, upper)]
    )


def agrees_with_header(quote, row):
    # A closed offer must agree at both ends. A one-sided header keeps its
    # original bound type even if the body supplies the other end.
    if row.shape == "from":
        return same_amount(quote.lower, row.lower)
    if row.shape == "to":
        return same_amount(quote.upper, row.upper)
    return same_bounds(quote, row.lower, row.upper)


def decision(row, allow_user_labels):
    # Neither the headline period nor the payout frequency is read by this rule.
    explicit, cadence = [], []
    for text in (row.title, row.description):
        for quote in quoted_rates(text):
            (cadence if quote.rule == "one_payout_per_month" else explicit).append(quote)
    matched = [quote for quote in explicit if agrees_with_header(quote, row)]
    periods = sorted({quote.period for quote in matched})
    user_month = allow_user_labels and row.source == "avito" and row.id in USER_CONFIRMED_MONTH
    if len(periods) > 1 or (user_month and periods and periods != ["month"]):
        return "period_conflict", "", matched[0], periods
    if matched:
        tax_quotes = [quote for quote in matched if quote.tax != "unknown"]
        tax_bases = {quote.tax for quote in tax_quotes}
        if row.tax != "unknown":
            tax_bases.add(row.tax)
        if len(tax_bases) > 1:
            return "tax_conflict", "", tax_quotes[0], periods
        preferred = tax_quotes[0] if tax_quotes else matched[0]
        return "text_matched", periods[0], preferred, periods

    scaled = [quote for quote in explicit if same_bounds(quote, row.lower, row.upper, multiplier=1000)]
    if scaled:
        return "amount_scale_conflict", "", scaled[0], sorted({quote.period for quote in scaled})
    verified_cadence = [quote for quote in cadence if same_bounds(quote, row.lower, row.upper)]
    if user_month and not explicit:
        return "user_confirmed", "month", next(iter(verified_cadence), None), ["month"]

    monthly = [quote for quote in explicit if quote.period == "month"]
    if monthly and all(quote.period == "month" for quote in explicit):
        partial = [quote for quote in monthly if same_amount(quote.lower, row.lower) or
                   same_amount(quote.upper, row.upper)]
        if partial:
            return "monthly_partial_evidence", "", partial[0], ["month"]
    if monthly:
        return "monthly_quote_amount_review", "", monthly[0], sorted({quote.period for quote in explicit})
    if verified_cadence and not explicit:
        return "monthly_partial_evidence", "", verified_cadence[0], ["month"]
    return "unresolved", "", None, []


def classify(rows, allow_user_labels):
    records = []
    for row in rows.itertuples(index=False):
        status, recovered, quote, candidates = decision(row, allow_user_labels)
        target = None
        tax = row.tax
        if tax == "unknown" and status == "text_matched" and quote:
            tax = quote.tax
        if recovered == "month" and status in CONFIRMED and tax == "net" and row.shape in POINT_SHAPES:
            target = (row.lower + row.upper) / 2
        records.append({
            "source": row.source, "id": row.id, "published_period": row.unit,
            "published_tax": row.tax, "published_shape": row.shape,
            "rotation_context": row.rotation_context,
            "published_lower_rub": row.lower, "published_upper_rub": row.upper,
            "recovered_period": recovered, "period_status": status,
            "candidate_periods": "|".join(candidates),
            "tax_after_quote_check": tax,
            "evidence_rule": quote.rule if quote else "user_review" if status == "user_confirmed" else "",
            "evidence_tax": quote.tax if quote else "",
            "evidence_lower_rub": quote.lower if quote else None,
            "evidence_upper_rub": quote.upper if quote else None,
            "evidence_excerpt": quote.evidence if quote else "",
            "user_confirmed_month": allow_user_labels and row.id in USER_CONFIRMED_MONTH,
            "monthly_net_point_rub": target,
        })
    return pd.DataFrame.from_records(records)


def eligible(raw):
    data = raw.join(salary_frame(raw.salary_raw))
    approved = (data.source.eq("avito") & data.analysis_status.eq("validated") &
                data.export_eligibility.eq("included") &
                ~data.military.str.lower().isin(["true", "1", "yes", "да"]))
    numeric = (data["shape"].isin(["exact", "range", "from", "to"]) &
               (data.lower.isna() | data.lower.gt(0)) & (data.upper.isna() | data.upper.gt(0)))
    rotation = (data["График"].str.contains("вахт", case=False) | data.title.str.contains("вахт", case=False))
    return data.loc[approved & numeric].assign(rotation_context=rotation)


def count_summary(result, control):
    matched = control.loc[control.period_status.eq("text_matched")]
    agrees = matched.published_period.eq(matched.recovered_period)
    monthly = result.loc[result.recovered_period.eq("month")]
    return {
        "snapshot_revision": REVISION, "snapshot_path": SOURCE.relative_to(ROOT).as_posix(),
        "snapshot_sha256": SOURCE_SHA,
        "unknown_period_vacancies": len(result),
        "unknown_period_net": int(result.published_tax.eq("net").sum()),
        "by_status": result.period_status.value_counts().sort_index().to_dict(),
        "by_recovered_period": result.recovered_period.replace("", "unresolved").value_counts().sort_index().to_dict(),
        "month_by_tax_after_quote_check": monthly.tax_after_quote_check.value_counts().sort_index().to_dict(),
        "month_shape_by_tax": {
            basis: rows.published_shape.value_counts().sort_index().to_dict()
            for basis, rows in monthly.groupby("tax_after_quote_check")
        },
        "month_net_tax_recovered_from_quote": int((monthly.published_tax.eq("unknown") &
                                                   monthly.tax_after_quote_check.eq("net")).sum()),
        "month_net_point": int(result.monthly_net_point_rub.notna().sum()),
        "month_net_point_with_rotation_context": int((result.monthly_net_point_rub.notna() &
                                                     result.rotation_context).sum()),
        "month_net_point_without_user_labels": int(result.loc[
            result.period_status.ne("user_confirmed"), "monthly_net_point_rub"].notna().sum()),
        "control": {"eligible": len(control), "text_matched": len(matched),
                    "agrees_with_header": int(agrees.sum()), "disagrees_with_header": int((~agrees).sum()),
                    "recovered_month": int(matched.recovered_period.eq("month").sum()),
                    "disagreement_periods": {
                        name: rows.recovered_period.value_counts().sort_index().to_dict()
                        for name, rows in matched.loc[~agrees].groupby("published_period")
                    }},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = eligible(load_source())
    result = classify(data.loc[data.unit.eq("unspecified")], allow_user_labels=True)
    control = classify(data.loc[data.unit.isin(CONTROL_PERIODS)], allow_user_labels=False)
    summary = count_summary(result, control)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "period_labels.csv", index=False, lineterminator="\n", float_format="%.2f")
    disagreement = control.loc[control.period_status.eq("text_matched") &
                               control.published_period.ne(control.recovered_period)]
    disagreement.to_csv(args.output / "control_disagreements.csv", index=False, lineterminator="\n", float_format="%.2f")
    summary["artifacts_sha256"] = {
        name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
        for name in ("period_labels.csv", "control_disagreements.csv")
    }
    payload = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (args.output / "summary.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
