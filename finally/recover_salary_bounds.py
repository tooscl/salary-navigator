"""Recover the missing side of an advertised salary from a linked description quote."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import market_classifier as market
from market_corpus import AUDIT_SHA, net, workload
from rules_source import kostya_rules
from ML.text_features.salary_leakage import PAY, _quantity, normalize
from utils.salary_normalization import SALARY_RE, UNITS, _clean_text


NUMBER = r"(?:\d{1,3}(?:[ .,'’]\d{3})+|\d+)(?:[.,]\d{1,2})?"
SCALE = r"(?:тыс(?:яч\w*)?\.?|млн\.?|миллион\w*|[кk](?!\w))"
CURRENCY = r"(?:₽|руб(?:\.|л\w*)?|rub\b|р\.(?!\w))"
RANGE = re.compile(
    rf"(?<![\d.,])(?:\bот\s+)?(?P<low>{NUMBER})\s*(?P<scale1>{SCALE})?\s*"
    rf"(?P<currency1>{CURRENCY})?\s*(?:[-–—]|\bдо\s+)\s*"
    rf"(?P<high>{NUMBER})(?!\d)\s*(?P<scale2>{SCALE})?\s*(?P<currency2>{CURRENCY})?",
    re.I,
)
SPLIT = re.compile(r"[\r\n;!?•●▪■◆◇★]+|(?<=[.])\s+(?=[А-ЯЁA-Z])")
DIMENSION = re.compile(r"^\s*(?:%|кг\b|тонн\w*|км\b|лет\b|год\w*|минут\w*|"
                       r"смен\w*|час\w*|дн(?:ей|я)\b|дней\b|месяц\w*|\$|€|usd\b|eur\b)", re.I)
WEAK_OR_EXTRA = re.compile(
    r"сдельн|\bсделк\w*|\bбонус\w*|\bпреми\w*|\bдоплат\w*|\bкомпенсац\w*|"
    r"\bнадбавк\w*|\bаванс\w*|\bсуточн\w*|\bстажир\w*|\bподработ\w*|"
    r"при\s+(?:выполнени\w*|услови\w*)|по\s+выработ\w*|\bесли\b|"
    r"\bвыходн\w+\s+пособи\w*|\bштраф\w*|\bвычет\s+за\b|перв\w+\s+\d+\s+смен|"
    r"испытательн\w*\s+срок|испытательн\w*\s+период|\bв\s+зависимости\s+от\s+нагрузки|"
    r"\bпри\s+занятости\b|\bпри\s+дополнительн\w*\s+смен|\bсверхурочн\w*|"
    r"без\s+потолка|средн\w*\s+чек|зависит\s+от\s+наката",
    re.I,
)
PERIODS = {
    "month": r"месяц\w*|мес\.?(?!\w)",
    "week": r"недел\w*",
    "shift": r"смен[ауые]\b",
    "hour": r"час\b|ч\.?(?!\w)",
    "day": r"день\b|сутки\b",
    "rotation": r"вахт[ауые]\b",
    "piece": r"заказ\w*|рейс\w*|единиц\w*|выработ\w*",
}
PERIOD_PATTERNS = {unit: re.compile(rf"(?:\b(?:в|за)\s+(?:одн[уио]\s+)?|/\s*)(?:{value})", re.I)
                   for unit, value in PERIODS.items()}
MONTH_CONTEXT = re.compile(r"\b(?:месячн\w*\s+(?:оклад\w*|зарплат\w*|ставк\w*)|"
                           r"(?:оклад\w*|зарплат\w*)\s+за\s+месяц\w*|помесячно|ежемесячн\w*)\b", re.I)
MULTI_PERIOD = re.compile(r"\bза\s+(?:\d+(?:\s*[-–—]\s*\d+)?\s+(?:(?:рабочих|отработанных)\s+)?"
                          r"(?:смен\w*|сут\w*|дн\w*|месяц\w*|вахт\w*)|(?:всю|весь|полную|полный)\s+"
                          r"(?:вахт\w*|цикл\w*|период\w*))", re.I)
PAYOUT_FREQUENCY = re.compile(
    r"\b(?:(?:\d+|один|два|три|четыре)\s+)?раз(?:а)?\s+(?:в|за)\s+"
    r"(?:день|недел\w*|мес(?:яц)?\b)|"
    r"\b(?:выплат\w*|выплачиваем|перечисляем|платим)\s*[:—-]?\s*"
    r"(?:ежедневно|еженедельно|ежемесячно)\b",
    re.I,
)
MILITARY = re.compile(r"\bстрелок\s+мог\b|\bконтракт\s+с\s+(?:м[ои]нобороны|мо\s+рф)\b|"
                      r"\bвоенн\w+\s+служб\w*\s+по\s+контракту\b", re.I)
CYCLE = r"[1-7]\s*/\s*[1-7]"
CONDITIONAL_CYCLE = re.compile(rf"\bпри\s+графике\s+({CYCLE})", re.I)
NET = re.compile(r"\b(?:на\s+руки|чистыми|net|после\s+(?:вычета|удержания)\s+(?:налог\w*|ндфл))\b", re.I)
GROSS = re.compile(r"\b(?:gross|(?:до\s+(?:вычета|удержания)\s+|без\s+вычета\s+)(?:налог\w*|ндфл)|до\s+ндфл)\b", re.I)
CONTACT = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.\w+|"
                     r"(?<!\d)(?:\+7|8)[\s(.-]*\d{3}[\s). -]*\d{3}[ .-]*\d{2}[ .-]*\d{2}(?!\d)", re.I)
UNIT_FROM_AUDIT = {"month": "month", "week": "week", "day": "day", "shift": "shift", "hour": "hour",
                   "rotation": "rotation", "fixed_day_span": "bundled", "fixed_shift_span": "bundled",
                   "fixed_month_span": "bundled", "fixed_hour_span": "bundled", "piecework": "piece"}
FIELDS = ["title", "description", "Количество рабочих часов в день", "Количество рабочих дней в неделю",
          "Смены", "Режим работы"]


@dataclass(frozen=True)
class Quote:
    low: float
    high: float
    unit: str
    tax: str
    weak: bool
    evidence: str


def one(values):
    values = set(filter(None, values))
    return next(iter(values)) if len(values) == 1 else "conflict" if values else ""


def rate_unit(fragment):
    fragment = PAYOUT_FREQUENCY.sub(" ", fragment)
    candidates = [unit for unit, regex in PERIOD_PATTERNS.items() if regex.search(fragment)]
    if MONTH_CONTEXT.search(fragment):
        candidates.append("month")
    if MULTI_PERIOD.search(fragment):
        candidates.append("bundled")
    return one(candidates)


def tax_basis(fragment):
    return one([tax for tax, regex in [("net", NET), ("gross", GROSS)] if regex.search(fragment)])


def quantity(value, scale):
    grouping = re.fullmatch(r"(\d{1,3}(?:[ .,'’]\d{3})+)([.,]\d{1,2})?", value)
    if grouping:
        value = re.sub(r"\D", "", grouping[1]) + (grouping[2] or "")
    return _quantity({"number": value, "scale": scale or ""})


def parse_ranges(description):
    desc = CONTACT.sub(" ", normalize(kostya_rules.clean_description(description)))
    for text in SPLIT.split(desc):
        if not PAY.search(text) and not re.search(SCALE, text, re.I):
            continue
        matches = list(RANGE.finditer(text))
        for index, match in enumerate(matches):
            left = max(match.start() - 85, matches[index - 1].end() if index else 0)
            right = min(match.end() + 85, matches[index + 1].start() if index + 1 < len(matches) else len(text))
            fragment = text[left:right].strip()
            low, high = [match[key] for key in ["low", "high"]]
            s1, s2 = match["scale1"], match["scale2"]
            # In "80–105 тыс." the suffix applies to both short numbers.
            if not s1 and s2 and not match["currency1"] and quantity(low, "") < 1000:
                s1 = s2
            lhs, rhs = [quantity(value, scale)
                        for value, scale in [(low, s1), (high, s2)]]
            money = any([s1, s2, match["currency1"], match["currency2"]])
            if not money and (not PAY.search(fragment) or DIMENSION.match(text[match.end():])):
                continue
            if re.search(r"^\s*(?:\$|€|usd\b|eur\b)", text[match.end():], re.I):
                continue
            if not 0 < lhs < rhs <= 10_000_000:
                continue
            yield Quote(lhs, rhs, rate_unit(fragment), tax_basis(fragment),
                        bool(WEAK_OR_EXTRA.search(fragment)), fragment)


def open_offer(value):
    match = SALARY_RE.fullmatch(_clean_text(value))
    if not match:
        return None
    side, amount, second, unit_text, tax_text = match.groups()
    if side not in {"от", "до"} or second is not None:
        return None
    amount = float(amount.replace(" ", "").replace(",", "."))
    if amount <= 0:
        return None
    tax = "net" if tax_text in {"net", "на руки"} else "gross" if tax_text else ""
    unit = UNITS.get(unit_text, "")
    if unit == "piecework":
        return None
    return "from" if side == "от" else "to", amount, unit, tax


def monthly_quote(card, audited):
    side, anchor, card_unit, card_tax = open_offer(card["salary_raw"])
    result = dict(shape=side, anchor_rub=anchor)
    parsed = list(parse_ranges(card["description"]))
    linked = [q for q in parsed if (q.low if side == "from" else q.high) == anchor]
    result.update(ranges_found=len(parsed), linked_ranges=len(linked))
    if not linked:
        return result | dict(reason="no_matching_bound" if parsed else "no_salary_range")
    if MILITARY.search(kostya_rules.normalize_fragment(card["title"])):
        return result | dict(reason="military_context_in_title")
    real = [q for q in linked if not q.weak]
    if not real:
        return result | dict(reason="conditional_or_supplement")
    if audited.get("amount_or_tax_review") is True or audited.get("period_decision") == "period_conflict":
        return result | dict(reason="prior_amount_or_period_conflict")
    audit_unit = UNIT_FROM_AUDIT.get(audited.get("published_period"), "")
    if audited.get("period_decision") == "monthly_supported":
        audit_unit = one([audit_unit, "month"])
    audit_tax = audited.get("published_tax", "")
    audit_tax = audit_tax if audit_tax in {"net", "gross"} else ""
    matches = {}
    failures = set()
    for q in real:
        unit = one([card_unit, audit_unit, q.unit])
        tax = one([card_tax, audit_tax, q.tax])
        if unit == "conflict" or tax == "conflict":
            failures.add("inconsistent_period_or_tax")
            continue
        if not tax:
            failures.add("unknown_tax")
            continue
        if not unit:
            failures.add("month_only_assumed" if audited.get("period_decision") == "monthly_assumed" else "unknown_period")
            continue
        if unit in {"bundled", "rotation", "piece"}:
            failures.add("not_recurring_monthly_salary")
            continue
        matches.setdefault((q.low, q.high, unit, tax), q)
    if not matches:
        if len(failures) == 1:
            return result | dict(reason=next(iter(failures)))
        return result | dict(reason="multiple_unresolved_candidates")
    if any(reason == "inconsistent_period_or_tax" for reason in failures):
        return result | dict(reason="competing_period_or_tax_quote")
    if len({(q.low, q.high) for q in real}) > 1 or len(matches) != 1:
        return result | dict(reason="competing_ranges")
    (low, high, unit, tax), quote = next(iter(matches.items()))
    if any(q.weak and q.low == low and q.high == high for q in linked):
        return result | dict(reason="linked_range_has_conditional_version")
    conditional_cycle = CONDITIONAL_CYCLE.search(quote.evidence)
    if conditional_cycle:
        expected = re.sub(r"\s+", "", conditional_cycle[1])
        cycles = {re.sub(r"\s+", "", value) for field in ("Смены", "Режим работы")
                  for value in re.findall(CYCLE, card[field])}
        if cycles != {expected}:
            return result | dict(reason="ambiguous_workload_for_linked_quote")
    if high / low > 5:
        return result | dict(reason="wide_quote_needs_review")
    if unit == "month":
        multiplier, basis = 1, "explicit_month"
    else:
        rotation = card["mode"] == "rotation" or audited.get("rotation_context") is True
        multiplier, basis = workload(card, unit, rotation)
    if not np.isfinite(multiplier) or multiplier <= 0:
        return result | dict(reason="no_consistent_monthly_workload", quote_unit=unit)
    low_net, high_net = net(low * multiplier, tax), net(high * multiplier, tax)
    # Match the original point-label convention: convert the midpoint, then grade.
    return result | dict(reason="accepted", quote_low_rub=low, quote_high_rub=high, quote_unit=unit,
                         quote_tax=tax, workload_basis=basis, monthly_net_low=round(low_net, 2),
                         monthly_net_high=round(high_net, 2),
                         target_value=round(net((low + high) * multiplier / 2, tax), 2),
                         confirmed=unit == "month", evidence=quote.evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "audit", "eligibility", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    if market.digest(args.raw) != market.RAW_SHA256 or market.digest(args.audit) != AUDIT_SHA:
        raise ValueError("Unexpected input data snapshot or salary audit")
    audit = market.read(args.audit).set_index(market.KEY).to_dict("index")
    eligibility = market.read(args.eligibility)
    raw = market.read(args.raw, usecols=market.KEY + ["salary_raw", *FIELDS], keep_default_na=False)
    base = eligibility.merge(raw, on=market.KEY, validate="one_to_one")
    if len(base) != len(eligibility) or len(base) != len(raw):
        raise ValueError("Eligibility does not cover the fixed raw snapshot")
    eligible = base.loc[base.basis.eq("salary_is_not_a_closed_point")]
    rows = []
    for row in eligible.to_dict("records"):
        if open_offer(row["salary_raw"]) is None:
            continue
        key = row["source"], row["id"]
        rows.append(dict(source=key[0], id=key[1], mode=row["mode"],
                         **monthly_quote(row, audit.get(key, {}))))
    review = pd.DataFrame(rows)
    if len(review) != 14_045 or review.duplicated(market.KEY).any():
        raise ValueError("Unexpected count of open offers in this snapshot")
    accepted = review.loc[review.reason.eq("accepted")].copy()
    existing = base.loc[base.monthly_net_rub.notna(), market.KEY]
    if not accepted[market.KEY].merge(existing, on=market.KEY, validate="one_to_one").empty:
        raise ValueError("Recovered IDs overlap the eligible cohort")
    args.out.mkdir(parents=True, exist_ok=False)
    review.to_csv(args.out / "audit.csv.gz", index=False)
    accepted.to_csv(args.out / "accepted.csv", index=False, encoding="utf-8-sig")
    cohort = int(base.monthly_net_rub.notna().sum())
    summary = dict(source_rows=len(base), prior_cohort=cohort, open_checked=len(review),
                   any_range=int(review.ranges_found.gt(0).sum()), exact_anchor_match=int(review.linked_ranges.gt(0).sum()),
                   accepted=len(accepted), new_cohort=cohort + len(accepted),
                   reasons=review.reason.value_counts().to_dict(),
                   by_shape=accepted["shape"].value_counts().to_dict(),
                   by_mode=accepted["mode"].value_counts().to_dict(),
                   by_quote_unit=accepted["quote_unit"].value_counts().to_dict(),
                   by_workload=accepted["workload_basis"].value_counts().to_dict(),
                   input_sha256={name: market.digest(getattr(args, name)) for name in ["raw", "audit", "eligibility"]})
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
