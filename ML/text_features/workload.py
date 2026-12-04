"""Parse bounded workload quantities from inputs independent of the pay offer."""

from __future__ import annotations

import re

from .salary_leakage import CLAUSE, PAY, normalize


WORDS = {"один": 1, "одной": 1, "одна": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3,
         "четыре": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7,
         "семи": 7, "восемь": 8, "восьми": 8, "полтора": 1.5}
VALUE = rf"(?:\d{{1,2}}(?:[,.]\d)?|{'|'.join(WORDS)})"
BOUNDS = rf"\b(?P<low>{VALUE})(?:\s*(?:[-–—/]|до|или)\s*(?P<high>{VALUE}))?(?![\w.,])"
WEEK = re.compile(rf"{BOUNDS}\s*(?:раз(?:а)?|дн(?:я|ей)|день|смен[аыу]?|визит(?:а|ов)?)\s+в\s+недел[юе]\b")
DAY = re.compile(rf"{BOUNDS}\s*(?:час(?:а|ов)?|ч\.?)[ \t]*(?:в|за)\s+(?:рабочий\s+)?(?:день|смену|сутки)\b")
VISIT = re.compile(rf"\bпо\s+{BOUNDS}\s*(?:час(?:а|ов)?|ч\.?)\b")
DAY_FIELDS = re.compile(BOUNDS)
CYCLE = re.compile(r"\bграфик\s*[:–—-]?\s*(?:работы\s*)?([1-7])\s*/\s*([1-7])(?!\d)")
NOT_WORK = re.compile(r"\b(?:плат\w*|выда[её]м|выдач\w*|аванс\w*|компенсац\w*|стоимост\w*|"
                      r"начислен\w*|на руки|gross|net|ндфл|налог\w*|собеседован\w*|"
                      r"созвон\w*|перерыв\w*|выходн\w*\s+в\s+недел\w*)\b")
MONEY_SUFFIX = re.compile(r"\d\s*(?:[рp]|[кk]|т\.?\s*р\.?)\b", re.I)


def numeric(value):
    return WORDS[value] if value in WORDS else float(value.replace(",", "."))


def one_range(matches, limit):
    bounds = {(numeric(m["low"]), numeric(m["high"] or m["low"])) for m in matches}
    if len(bounds) == 1:
        low, high = next(iter(bounds))
        if 0 < low <= high <= limit:
            return low, high
    return None, None


def workload_text(description):
    """Use explicit counts of days or hours from clauses without monetary language."""
    weekly, daily, hours_per_visit, cycles = [], [], [], set()
    short_day, payment_heading = False, False
    for fragment in CLAUSE.split(normalize(description).casefold().replace("ё", "е")):
        clause = fragment.strip()
        if not clause:
            continue
        has_pay = bool(PAY.search(clause) or MONEY_SUFFIX.search(clause) or NOT_WORK.search(clause))
        if not (has_pay or payment_heading):
            mentions_week = list(WEEK.finditer(clause))
            weekly.extend(mentions_week)
            daily.extend(DAY.finditer(clause))
            if mentions_week:
                hours_per_visit.extend(VISIT.finditer(clause))
            cycles.update(CYCLE.findall(clause))
            short_day |= bool(re.search(r"\bполдня\b", clause))
        payment_heading = has_pay and (clause.endswith(":") or len(clause.split()) == 1)

    days = one_range(weekly, 7)
    if not weekly and len(cycles) == 1:
        work, rest = map(int, next(iter(cycles)))
        days = (7 * work / (work + rest),) * 2
    hours = one_range(daily, 24)
    if not daily:
        hours = one_range(hours_per_visit, 24)
    return (*days, *hours, int(short_day))


def card_days(value):
    m = DAY_FIELDS.fullmatch(normalize(value).casefold().strip().replace("ё", "е"))
    return one_range([m], 7) if m else (None, None)
