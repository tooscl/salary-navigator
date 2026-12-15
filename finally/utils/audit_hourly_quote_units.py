"""Verify that hourly normalization uses an amount and period from the same offer."""

import re

import numpy as np
import pandas as pd

from ML.text_features.salary_leakage import normalize
from utils.prepare_hourly_salary_study import clauses

AMOUNT = r"(?:\d{1,3}(?:[ .]\d{3})+|\d+)(?:[.,]\d{1,2})?"
CURRENCY = r"(?:₽|р\.|руб(?:\.|л\w*)?|rub\b)"
VALUES = rf"(?P<low>{AMOUNT})(?:\s*(?:[-–—]|до)\s*(?P<high>{AMOUNT}))?"
TIME = r"(?P<period>ч(?:ас)?|смен[ау]|день|недел[юя]|мес(?:яц)?|вахт[ау]|заказ)"
PERIOD = rf"(?:[/]|\bв\s+|\bза\s+)\s*(?:одну\s+)?{TIME}\b"
AFTER = re.compile(rf"(?<![\d.,]){VALUES}\s*{CURRENCY}?\s*{PERIOD}", re.I)
BEFORE = re.compile(rf"{PERIOD}\s*[:=—–-]?\s*(?:от\s+|до\s+)?{VALUES}(?![\d.,])\s*{CURRENCY}?", re.I)
SHIFT_AS_SUBJECT = re.compile(rf"\b(?P<period>смена)\s*[:=—–-]\s*(?:от\s+|до\s+)?{VALUES}\s*{CURRENCY}", re.I)
TOTAL_SHIFTS = re.compile(rf"(?<![\d.,])(?P<amount>{AMOUNT})\s*{CURRENCY}\s+за\s+"
                          r"(?P<shifts>\d{1,2})\s+смен(?:ы|у)?\b", re.I)
MONTH_QUOTE = re.compile(rf"\b(?:месячн\w*\s+(?:оклад\w*|ставк\w*)|помесячно)\s*[:=—–-]?\s*"
                         rf"(?:от\s+|до\s+)?{VALUES}\s*{CURRENCY}", re.I)


def number(text):
    cleaned = text.strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        return float(cleaned.replace(".", ""))
    return float(cleaned.replace(",", "."))


def standard_unit(value):
    value = value.casefold()
    if value.startswith("смен"):
        return "shift"
    if value in ("ч", "час"):
        return "hour"
    if value.startswith("мес"):
        return "month"
    if value.startswith("нед"):
        return "week"
    return value


def quoted_amounts(title, description):
    """Find explicit quoted amounts around pay periods, independent of the model inputs."""
    for line in clauses(f"{title}\n{description}"):
        for expression in (AFTER, BEFORE, SHIFT_AS_SUBJECT, MONTH_QUOTE):
            for match in expression.finditer(line):
                group = match.groupdict()
                low = number(group["low"])
                high = number(group["high"]) if group["high"] else low
                unit = standard_unit(group["period"]) if "period" in group else "month"
                if 0 < low <= high:
                    yield unit, low, high
        for match in TOTAL_SHIFTS.finditer(line):
            shifts = int(match["shifts"])
            if 1 < shifts <= 31:
                equivalent = number(match["amount"]) / shifts
                yield "shift", equivalent, equivalent


def corroborates(signal, lower, upper):
    low, high = signal
    return abs(low - lower) <= .15 * lower and abs(high - upper) <= .15 * upper


def label_decision(row, unit, statements):
    if row.origin == "linked_shift_scenario":
        return ""
    expected = "hour" if row.origin in ("native_hour", "hour_recovered_from_text") else unit
    low = row.hourly_low * row.hours_high
    high = row.hourly_high * row.hours_low
    same = [(a, b) for label, a, b in statements if label == expected]
    verified = any(corroborates(amount, low, high) for amount in same)
    if row.origin == "hour_recovered_from_text" and not verified:
        return "period_unknown_after_quote_recheck"
    if same and all(b < .80 * low or a > 1.25 * high for a, b in same):
        return "contradictory_amount_for_same_period"
    if not verified and any(label != expected and corroborates((a, b), low, high) for label, a, b in statements):
        return "headline_amount_corroborated_for_different_period"
    # Require explicit corroboration when a putative single shift could be the monthly total,
    # or the published interval might combine pay from materially different offers.
    if not verified and expected == "shift" and high >= 20_000:
        return "high_shift_amount_without_textual_confirmation"
    if not verified and high / low >= 10:
        return "wide_range_without_textual_confirmation"
    return ""


def enforce_quote_units(raw, offers, audit):
    decisions = []
    for vacancy, scenarios in offers.groupby("vacancy", sort=False):
        row = raw.loc[vacancy]
        statements = tuple(set(quoted_amounts(row.title, row.description)))
        unit = audit.at[vacancy, "unit"]
        reasons = {label_decision(scenario, unit, statements) for scenario in scenarios.itertuples(index=False)} - {""}
        if reasons:
            decisions.append({"vacancy": vacancy, "id": row.id, "source": row.source,
                              "reason": sorted(reasons)[0], "headline_unit": unit,
                              "documented_text_units": "|".join(sorted({item[0] for item in statements}))})
    checked = pd.DataFrame(decisions, columns=["vacancy", "id", "source", "reason", "headline_unit",
                                               "documented_text_units"])
    revised = audit.copy()
    if not checked.empty:
        revised.loc[checked.vacancy, "status"] = checked.reason.to_numpy()
        revised.loc[checked.vacancy, "n_scenarios"] = 0
    remaining = offers.loc[~offers.vacancy.isin(checked.vacancy)].reset_index(drop=True)
    if not np.allclose(remaining.groupby("vacancy").weight.sum(), 1):
        raise ValueError("A quote recheck cannot drop only part of a vacancy's scenarios")
    return remaining, revised, checked
