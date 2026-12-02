"""Gold subsets with the frozen per-vacancy scale of the routing study."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
import re

if __package__:
    from .experiment_results import read_rows
else:
    from experiment_results import read_rows


GOLD_FILE = "2026-11-18_priority_salary_gold/gold.csv"
SCALES_FILE = "2026-11-18_salary_routing/predictions_oof.csv"
HOURS_FILE = "2026-11-18_salary_hourly/shift_hour_inputs.csv"


def vacancy(row):
    return row["source"], row["id"]


def scenario(row):
    return (*vacancy(row), row.get("scenario"))


def same_amount(first, second):
    return bool(first and second) and isclose(float(first), float(second), rel_tol=0, abs_tol=1e-6)


@dataclass(frozen=True)
class GoldOffer:
    row: dict
    scale: float


class Gold:
    def __init__(self, directory):
        labels, scales = directory / GOLD_FILE, directory / SCALES_FILE
        self.offers = {}
        self.hour_inputs = {}
        if not labels.is_file() or not scales.is_file():
            return
        published = {vacancy(row): row for row in read_rows(labels)}
        for row in read_rows(scales):
            key = vacancy(row)
            if row["scheme"] != "global" or key not in published:
                continue
            known = published[key]
            if known["tax"] != row["tax"] or known["unit"] != row["unit"] or not same_amount(known["y"], row["y"]):
                raise ValueError(f"Different Gold labels in the frozen archives for {key}")
            scale = float(row["scale"])
            if key in self.offers or not isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid Gold scale for {key}")
            self.offers[key] = GoldOffer(known, scale)
        if set(self.offers) != set(published):
            raise ValueError("The archived Gold scale does not cover the published Gold IDs")
        hours = directory / HOURS_FILE
        if hours.is_file():
            self.hour_inputs = {vacancy(row): row for row in read_rows(hours) if vacancy(row) in self.offers}

    def published(self, rows, task, target):
        kind, unit = task.split("__", 1)
        if kind != "point":
            return {}
        result = {}
        for row in rows:
            offer = self.offers.get(vacancy(row))
            if (offer is not None and offer.row["unit"] == unit and row.get("tax_basis", offer.row["tax"]) == "net"
                    and same_amount(offer.row["y"], row[target])):
                result[scenario(row)] = offer.scale
        return result

    def hourly(self, rows):
        result = {}
        for row in rows:
            key = vacancy(row)
            offer = self.offers.get(key)
            if offer is None or row["kind"] != "point" or not same_amount(offer.row["y"], row["amount_original"]):
                continue
            origin, unit = row["origin"], offer.row["unit"]
            if origin == "native_hour" and unit == "hour" and same_amount(offer.row["y"], row["target_value"]):
                result[scenario(row)] = offer.scale
            if origin not in ("card_shift_exact", "card_shift_range") or unit != "shift":
                continue
            known = self.hour_inputs.get(key)
            if (known is not None and same_amount(known["y"], row["amount_original"])
                    and same_amount(known["hours"], row["hours"])
                    and same_amount(known["y_hour"], row["target_value"])):
                result[scenario(row)] = offer.scale / float(row["hours"])
        return result

    def scope(self, rows, scales, scope):
        if scope == "identified":
            return scales
        result = {}
        for row in rows:
            key = scenario(row)
            if key not in scales:
                continue
            gold = self.offers[vacancy(row)].row
            cashier = bool(re.search(r"\bкассир", gold["profession_resolved"], re.I))
            exact = row["origin"] == "card_shift_exact"
            supported = {
                "native_hour": row["origin"] == "native_hour",
                "no_detected_amount": row["raw_amount_detected"] == "False",
                "cashier": cashier,
                "cashier_spb": cashier and gold["city_resolved"] == "Санкт-Петербург",
                "unambiguous_schedule": exact,
                "independent_exact_shift": exact,
                "card_range_midpoint": row["origin"] == "card_shift_range",
                "published_exact": row["quote_shape"] == "exact",
                "published_closed_range": row["quote_shape"] == "range",
            }[scope]
            if supported:
                result[key] = scales[key]
        return result
