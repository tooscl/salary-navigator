"""Reconstruct hourly quote labels with explicit numerator and workload semantics."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ML.text_features.conditions import condition_features
from ML.text_features.salary_leakage import (
    PAY, amount_signals, normalize, strict_condition_text, template_key,
)
from ML.text_features.salary_tuning import redact_offer_text
from utils.build_dataset import assemble

ROOT = Path(__file__).resolve().parents[1]
REVISION = "2d9a65561f61f892dc6e5b05ece290d71bb95671"
SOURCE_SHA = "a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e"
SOURCE = ROOT / "work/salary_hourly_source_2d9a6556.csv"
KEYS = ["source", "id"]
HOURS = "Количество рабочих часов в день"
CARDS = [
    "profession_resolved", "city_resolved", "График", "Занятость", "Опыт работы",
    "Формат работы", "Сфера деятельности компании", "Тип предприятия", "Тип работ",
    "Ассортимент", "Способ доставки", "Автомобиль", "work_mode",
]
KINDS = {"exact": "point", "range": "point", "from": "lower", "to": "upper"}
DIVIDER = r"[-–—]"
NUMBER = r"\d+(?:[.,]\d+)?"
AMOUNT = r"(?:\d{1,3}(?:[ ]\d{3})+|\d{2,7})(?:[.,]\d{1,2})?"
CURRENCY = r"(?:₽|руб(?:\.|л\w*)?|р\.)"
HOURS_RE = re.compile(rf"({NUMBER})(?:\s*(?:{DIVIDER}|до)\s*({NUMBER}))?\s*(?:час(?:а|ов)?|ч\.?)?", re.I)
LINK = re.compile(rf"\b(?P<hours>\d{{1,2}}(?:[.,]\d+)?)\s*(?:час(?:ов|а)?|ч\.?)\s*"
                  rf"(?:{DIVIDER}|=|:)\s*(?P<amount>{AMOUNT})\s*{CURRENCY}", re.I)
TEXT_RATE = re.compile(rf"(?P<low>{AMOUNT})(?:\s*(?:{DIVIDER}|до)\s*(?P<high>{AMOUNT}))?\s*{CURRENCY}\s*"
                       r"(?P<period>/\s*ч\b|(?:в|за)\s+час\b|(?:в|за)\s+смену\b)", re.I)
PAID_TOTAL = re.compile(rf"({NUMBER})\s+оплачиваем\w*\s+час\w*\s+(?:в|за)\s+(неделю|месяц)\b", re.I)
NONBASE = re.compile(r"\b(?:бонус\w*|надбавк\w*|преми\w*|доплат\w*|компенсац\w*|штраф\w*)\b", re.I)
CONTACT = re.compile(r"(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}\b", re.I)


def load_source(path=SOURCE):
    path = Path(path)
    if not path.exists() and path == SOURCE:
        def part(name):
            return subprocess.check_output(["git", "show", f"{REVISION}:Data/dataset/{name}"], cwd=ROOT)

        payload = assemble(json.loads(part("manifest.json")), part)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA:
        raise ValueError(f"Expected hourly source with SHA-256 {SOURCE_SHA}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.duplicated(KEYS).any():
        raise ValueError("Duplicate vacancy keys in hourly source")
    return raw


def number(text):
    return float(text.replace(" ", "").replace(",", "."))


def hours_bounds(text):
    match = HOURS_RE.fullmatch(normalize(text).strip())
    if match is None:
        return None
    low, high = number(match[1]), number(match[2] or match[1])
    return (low, high) if 1 <= low <= high <= 24 else None


def clauses(text):
    return [line for line in re.split(r"[\n\r;!?•]|\.\s+(?=[А-ЯЁA-Z])", normalize(text))
            if not NONBASE.search(line)]


def linked_scenarios(text, known_bounds):
    pairs = {(number(m["hours"]), number(m["amount"]))
             for line in clauses(text) for m in LINK.finditer(line)
             if 1 <= number(m["hours"]) <= 24 and number(m["amount"]) > 0}
    if len({h for h, _ in pairs}) < 2 or len({amount for _, amount in pairs}) < 2:
        return []
    if len({h for h, _ in pairs}) != len(pairs) or len(pairs) > 5:
        return []
    prices = sorted(amount for _, amount in pairs)
    if min(prices) / max(prices) < .20 or not all(any(close(bound, value) for value in prices) for bound in known_bounds):
        return []
    return sorted(pairs)


def close(a, b):
    return abs(a - b) <= max(1., abs(a) * .01)


def supported_rates(text, unit):
    return [(number(m["low"]), number(m["high"] or m["low"]))
            for line in clauses(text) for m in TEXT_RATE.finditer(line)
            if ("смену" in m["period"]) == (unit == "shift")]


def quote(kind, lower, upper, hours, origin, nominal_shift):
    hlo, hhi = hours
    midpoint_hours = (hlo + hhi) / 2
    amount = (lower + upper) / 2 if kind == "point" else lower if kind == "lower" else upper
    bounds = [value for value in (lower, upper) if np.isfinite(value)]
    return {
        "kind": kind, "origin": origin, "hours_low": hlo, "hours_high": hhi,
        "hours": midpoint_hours, "amount_original": amount, "is_shift": nominal_shift,
        "hourly_low": min(bounds) / hhi, "hourly_high": max(bounds) / hlo,
        "target_value": amount / midpoint_hours,
    }


def convert(unit, tax, shape, lower, upper, hours_card, text, rotation):
    if shape not in KINDS:
        return [], "salary_not_parsed"
    if tax != "net":
        return [], "net_basis_not_confirmed"
    bounds = [value for value in (lower, upper) if np.isfinite(value) and value > 0]
    if not bounds or min(bounds) <= 0 or any(np.isfinite(v) and v <= 0 for v in (lower, upper)):
        return [], "invalid_salary"
    kind = KINDS[shape]
    if unit == "hour":
        return [quote(kind, lower, upper, (1., 1.), "native_hour", False)], "accepted"
    if unit == "unspecified":
        explicitly_hourly = supported_rates(text, "hour")
        # Both endpoints of a closed range must be corroborated by the same quote.
        if any(all(any(close(v, candidate) for candidate in rate) for v in bounds) for rate in explicitly_hourly):
            return [quote(kind, lower, upper, (1., 1.), "hour_recovered_from_text", False)], "accepted"
        return [], "period_unknown"
    if unit == "shift":
        pairs = linked_scenarios(text, bounds)
        if pairs:
            return [quote("point", price, price, (h, h), "linked_shift_scenario", True) for h, price in pairs], "accepted"
        if rotation:
            return [], "rotation_shift_period_requires_review"
        shift_rates = supported_rates(text, "shift")
        if shift_rates and all(a > max(bounds) * 1.15 or b < min(bounds) * .85 for a, b in shift_rates):
            return [], "conflicting_shift_quote_in_text"
        hours = hours_bounds(hours_card)
        if hours is None:
            return [], "shift_hours_ambiguous_or_missing"
        origin = "card_shift_exact" if hours[0] == hours[1] else "card_shift_range"
        return [quote(kind, lower, upper, hours, origin, True)], "accepted"
    if unit in ("month", "week"):
        word = "месяц" if unit == "month" else "неделю"
        declared = {number(m[1]) for m in PAID_TOTAL.finditer(normalize(text)) if m[2] == word}
        if len(declared) == 1:
            hours = declared.pop()
            if 1 <= hours <= (744 if unit == "month" else 168):
                return [quote(kind, lower, upper, (hours, hours), "stated_paid_period_hours", False)], "accepted"
        return [], "paid_hours_in_same_period_missing"
    return [], "period_not_time_based_or_unavailable"


def text_for_model(value, employer):
    return strict_condition_text(redact_offer_text(CONTACT.sub(" ", value), employer, mask_digits=False))


def merge_groups(groups, fingerprints):
    parents = {item: item for item in groups}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    owners = {}
    for group, keys in zip(groups, fingerprints):
        for key in keys:
            if key:
                first, second = sorted((root(group), root(owners.setdefault(key, group))))
                parents[second] = first
    return [root(group) for group in groups]


def prepare(raw):
    from ML import salary_gold

    groups = salary_gold.make_groups(raw)
    parsed = salary_gold.salary_frame(raw.salary_raw)
    data = raw.join(parsed).assign(original_group=groups)
    approved = (data.source.eq("avito") & data.analysis_status.eq("validated") &
                data.export_eligibility.eq("included") & ~data.military.str.lower().isin(["true", "1", "yes", "да"]))
    scenarios, audit = [], []
    for idx, row in data.iterrows():
        if not approved.at[idx]:
            proposals, disposition = [], "not_in_reviewed_civilian_pool"
        else:
            text = row.title + "\n" + row.description
            lower, upper = [float(v) if pd.notna(v) else np.nan for v in (row.lower, row.upper)]
            rotation = bool(re.search("вахт", row["График"] + " " + row.title, re.I))
            proposals, disposition = convert(row.unit, row.tax, row["shape"], lower, upper, row[HOURS], text, rotation)
        audit.append({"source": row.source, "id": row.id, "unit": row.unit, "tax": row.tax, "shape": row["shape"],
                      "profession": row.profession_resolved, "city": row.city_resolved, "status": disposition,
                      "n_scenarios": len(proposals)})
        for offset, rate in enumerate(proposals):
            scenarios.append({"vacancy": idx, "source": row.source, "id": row.id, "scenario": offset + 1,
                              "weight": 1 / len(proposals), **rate})
    offers = pd.DataFrame(scenarios)
    ids = pd.Index(offers.vacancy.unique())
    rows = data.loc[ids].copy()
    rows["work_mode"] = np.select([
        rows["График"].str.contains("вахт", case=False),
        rows["Формат работы"].str.contains("удал", case=False),
        rows["Занятость"].eq("Частичная"),
    ], ["rotation", "remote", "part_time"], default="other")
    titles = pd.Series([text_for_model(r.title, r.employer_name_observed) for r in rows.itertuples()], index=ids)
    descriptions = pd.Series([text_for_model(r.description, r.employer_name_observed) for r in rows.itertuples()], index=ids)
    fingerprints = [
        (template_key(normalize(r.title), normalize(r.description)), template_key(titles.at[idx], descriptions.at[idx]))
        for idx, r in zip(ids, rows.itertuples())
    ]
    rows["group"] = merge_groups(rows.original_group, fingerprints)
    rows["raw_amount_detected"] = [amount_signals(r.title + "\n" + r.description)[0] for r in rows.itertuples()]
    cards = rows[CARDS].copy()
    for col in CARDS:
        blacklist = {value for value in cards[col].unique() if amount_signals(value)[0] or PAY.search(value)}
        cards[col] = cards[col].mask(cards[col].isin(blacklist), "__REDACTED__").replace("", "__MISSING__")
    conditions = condition_features(titles, descriptions, pd.Series("", index=ids))
    conditions = conditions[[key for key in conditions if key.startswith("cond_")
                             and not key.startswith("cond_pay_") and key != "cond_perk_list_count"]]
    text = (titles + " " + descriptions).str.strip()
    if text.str.contains(r"\d", regex=True).any():
        raise ValueError("Text features may not carry digit sequences")
    offers = offers.merge(rows[["original_group", "group", "profession_resolved", "city_resolved",
                                "work_mode", "raw_amount_detected"]], left_on="vacancy", right_index=True)
    offers = offers.reset_index(drop=True)
    return offers, pd.DataFrame(audit), cards, conditions, text


def make_folds(offers, n_splits=3):
    docs = offers[["vacancy", "group"]].drop_duplicates().reset_index(drop=True)
    for fold, (rest, test) in enumerate(GroupKFold(n_splits=n_splits).split(docs, groups=docs.group)):
        development = docs.iloc[rest]
        split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42 + fold)
        train, validation = next(split.split(development, groups=development.group))
        parts = [
            offers.loc[offers.vacancy.isin(pool.vacancy)]
            for pool in (development.iloc[train], development.iloc[validation], docs.iloc[test])
        ]
        group_sets = [set(frame.group) for frame in parts]
        if any(a & b for i, a in enumerate(group_sets) for b in group_sets[i + 1:]):
            raise ValueError("Employer or template group crosses a split boundary")
        yield fold, parts
