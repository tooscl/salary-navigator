"""Amount and duplicate-template diagnostics for the frozen salary experiments."""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd

from .conditions import condition_features
from .redaction import normalize_homoglyphs

CLAUSE = re.compile(r"[\n\r;!?•]+|(?<=[.])\s+(?=[А-ЯЁA-Z\d])")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
PAY = re.compile(
    r"₽|€|\$|\b(?:зарплат\w*|заработ\w*|оклад\w*|оплат\w*|доход\w*|вознагражден\w*|"
    r"выплат\w*|зарабатыва\w*|ставк\w*|расценк\w*|преми\w*|бонус\w*|"
    r"денег|деньги|руб[а-яё]*|rub|тыс(?:яч\w*)?|миллион\w*|млн)\b|з\s*[/.-]\s*п",
    re.IGNORECASE,
)
NUMBER = re.compile(
    r"(?<![\d.,])(?P<number>\d{1,3}(?:[ .,'’]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:[ \t]*(?P<scale>тыс(?:яч\w*)?\.?|млн\.?|миллион\w*|[кk](?!\w)|т\.?\s*р\b))?",
    re.IGNORECASE,
)
CURRENCY = re.compile(r"^\s*(?:₽|€|\$|руб[а-яё]*\b|rub\b|р\.(?!\w)|р\b)", re.IGNORECASE)
CONTEXT = re.compile(r"\b(?:за\s+(?:час|смену|день|месяц|вахту|рейс|заказ)|в\s+(?:час|день|неделю|месяц)|на руки)\b", re.I)
DIMENSION = re.compile(r"^\s*(?:час(?:а|ов)?|дн(?:ей|я)|день|кг|тонн\w*|смен\w*|лет|год\w*|км|%)\b", re.I)
SPELLED = re.compile(
    r"\b(?:од(?:ин|на|но|ну)|дв(?:а|е)|тр[иё]|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|(?:два|три|четыре)дцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|двести|триста|четыреста|[а-яё]+сот|полтор[аы])"
    r"(?:\s+[а-яё-]+){0,4}\s+(?:рубл\w*|тысяч\w*|миллион\w*)\b", re.I,
)


def normalize(value):
    value = unicodedata.normalize("NFKC", value)
    return normalize_homoglyphs("".join(c for c in value if unicodedata.category(c) != "Cf"))


def _quantity(match):
    number = match["number"]
    if re.fullmatch(r"\d{1,3}(?:[ .,'’]\d{3})+", number):
        value = float(re.sub(r"\D", "", number))
    else:
        value = float(number.replace(",", "."))
    suffix = (match["scale"] or "").casefold()
    if suffix:
        value *= 1_000_000 if suffix.startswith(("млн", "миллион")) else 1000
    return value


def amount_signals(text, bounds=()):
    """Detect contextual amounts and measure label matches as a separate audit."""
    marked, match_target = False, False
    for line in CLAUSE.split(normalize(text)):
        if SPELLED.search(line):
            marked = True
        for token in NUMBER.finditer(line):
            value = _quantity(token)
            before, after = line[max(0, token.start() - 34):token.start()], line[token.end():token.end() + 24]
            payment = bool(
                token["scale"] or CURRENCY.match(after) or
                (value >= 50 and not DIMENSION.match(after) and
                 (PAY.search(before + " " + after) or CONTEXT.search(after)))
            )
            marked |= payment
            if (payment or value >= 1000) and any(abs(value - b) <= b * .01 for b in bounds):
                match_target = True
    return marked, match_target


def strict_condition_text(previous_clean):
    """Remove payment clauses, words that spell amounts, and decimal digits."""
    lines = [line for line in CLAUSE.split(normalize(previous_clean))
             if not (PAY.search(line) or SPELLED.search(line) or amount_signals(line)[0])]
    return re.sub(r"\s+", " ", re.sub(r"\d+", " ", " ".join(lines))).strip()


def template_key(title, description):
    body = " ".join(WORD.findall(description.casefold()))
    if len(body) < 100:
        return ""
    head = " ".join(WORD.findall(title.casefold()))
    return hashlib.sha256(f"{head}\n{body}".encode()).hexdigest()


def audit_text(offers, source):
    from .salary_tuning import redact_offer_text, source_texts
    raw = source_texts(offers, source)
    bounds = offers[["salary_lower", "salary_upper", "target_value"]].apply(pd.to_numeric, errors="coerce")
    audit_rows, titles, descriptions = [], [], []
    for row, bound in zip(raw.itertuples(index=False), bounds.itertuples(index=False, name=None)):
        amounts = tuple(value for value in bound if pd.notna(value) and value > 0)
        previous_title = redact_offer_text(row.title, row.employer_name_observed, mask_digits=False)
        previous_description = redact_offer_text(row.description, row.employer_name_observed, mask_digits=False)
        marked, label_match = amount_signals(row.title + "\n" + row.description, amounts)
        prior_marked, prior_match = amount_signals(previous_title + "\n" + previous_description, amounts)
        titles.append(strict_condition_text(previous_title))
        descriptions.append(strict_condition_text(previous_description))
        audit_rows.append({
            "raw_amount_detected": marked,
            "raw_offer_match": label_match,
            "previous_conditions_amount_detected": prior_marked,
            "previous_conditions_offer_match": prior_match,
            "template_key": template_key(previous_title, previous_description),
        })
    audit = pd.DataFrame(audit_rows, index=offers.index)
    for split in ("train", "validation", "test"):
        keys = set(audit.loc[offers.split.eq(split) & audit.template_key.ne(""), "template_key"])
        audit[f"template_seen_in_{split}"] = audit.template_key.isin(keys)
    conditions = condition_features(pd.Series(titles, index=offers.index),
                                    pd.Series(descriptions, index=offers.index),
                                    pd.Series("", index=offers.index))
    allowed = [key for key in conditions if key.startswith("cond_") and not key.startswith("cond_pay_")
               and key != "cond_perk_list_count"]
    return audit, conditions[allowed]
