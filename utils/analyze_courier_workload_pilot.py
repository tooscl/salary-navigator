"""Replay short-schedule courier forecasts using the archived M4 test folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.salary_normalization import NOTEBOOK_CONFIG, _parse_hours


ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "ML/experiments/2026-11-18_normalized_v1/M4_catboost_card_conditions/oof.csv"
PILOT_INPUTS = ROOT / "ML/experiments/2026-12-04_best_quantile_model_review/pilot_inputs.json"
HOURS = "Количество рабочих часов в день"
QUANTILES = ("p25", "p50", "p75")
WEEKS_PER_MONTH = NOTEBOOK_CONFIG.weeks_per_year / 12
FULL_TIME_HOURS = NOTEBOOK_CONFIG.hours_per_month
OWN_CAR_TITLE = r"(?:личн\w*|сво[её]\w*)\s+(?:легков\w*\s+)?(?:авто|машин)"

# Hours and frequency come from the schedule. Neither uses the quoted salary.
# The first monthly amount is the midpoint of a card range, supported by the
# workload and per-address quote. The second is explicit in the description.
REVIEWED_MONTHLY = {
    "avito:7649873537": (1, 2, 4, 5, True),
    "avito:2531149944": (2, 2, 9, 9, False),
}


def market_rates(oof: pd.DataFrame, cards: pd.DataFrame) -> pd.DataFrame:
    durations = cards[HOURS].map(lambda value: _parse_hours(value)[0])
    one_duration = durations.map(lambda values: len(values) == 1 and np.isfinite(values[0]))
    candidates = oof.loc[
        oof["profession"].eq("Курьер")
        & oof["salary_shape"].isin(["exact", "range"])
        & (oof["salary_unit"].eq("hour")
           | (oof["salary_unit"].eq("shift") & oof["vacancy_key"].isin(cards.index[one_duration])))
    ].copy()
    candidates["own_car"] = candidates["vacancy_key"].map(
        cards["title"].str.contains(OWN_CAR_TITLE, case=False, regex=True, na=False)
    )
    candidates["hourly"] = candidates["actual"] / FULL_TIME_HOURS
    return candidates


def market_inputs(rates: pd.DataFrame, city: str, fold: int, own_car: bool) -> dict:
    pool = rates.loc[rates["city"].eq(city) & rates["fold"].ne(fold)]
    if own_car:
        pool = pool.loc[pool["own_car"]]
    by_employer = pool.groupby("group")["hourly"].median()
    return {"vacancies": pool["vacancy_key"].nunique(),
            "employer_hourly_medians": sorted(by_employer.tolist())}


def market_for_row(reference: dict, hours: float) -> dict:
    employer_medians = reference["employer_hourly_medians"]
    result = {"vacancies": reference["vacancies"], "employer_groups": len(employer_medians)}
    if employer_medians:
        hourly = np.quantile(employer_medians, [0.25, 0.50, 0.75])
        result["hourly"] = dict(zip(QUANTILES, hourly))
        result["monthly"] = dict(zip(QUANTILES, hourly * hours))
    return result


def evaluate(rows: list[dict], prediction: str) -> dict:
    actual = np.array([row["actual"] for row in rows])
    quantiles = np.array([[row[prediction][key] for key in QUANTILES] for row in rows])
    p25, p50, p75 = quantiles.T
    errors = np.abs(actual - p50)
    ape = errors / actual
    residual = actual[:, None] - quantiles
    levels = np.array([0.25, 0.50, 0.75])
    return {
        "vacancies": len(rows),
        "mape_pct": 100 * ape.mean(),
        "median_ape_pct": 100 * np.median(ape),
        "mae_rub": errors.mean(),
        "over_twice": int((p50 >= 2 * actual).sum()),
        "inside": int(((p25 <= actual) & (actual <= p75)).sum()),
        "pinball_rub": np.maximum(levels * residual, (levels - 1) * residual).mean(),
    }


def archive_inputs() -> list[dict]:
    cards = pd.read_csv(ROOT / "Data/dataset/vacancies.csv", dtype=str,
                        usecols=["source", "id", "title", HOURS])
    cards["vacancy_key"] = cards["source"] + ":" + cards["id"]
    cards = cards.set_index("vacancy_key", verify_integrity=True)
    oof = pd.read_csv(OOF)
    if oof.groupby("group")["fold"].nunique().gt(1).any():
        raise ValueError("An employer group appears in more than one test fold")

    rates = market_rates(oof, cards)
    rows = []
    for key, (*_, own_car) in REVIEWED_MONTHLY.items():
        row, = oof.loc[oof["vacancy_key"].eq(key),
                       ["vacancy_key", "fold", "city", "actual", *QUANTILES]].to_dict("records")
        row["market_reference"] = market_inputs(rates, row["city"], row["fold"], own_car)
        rows.append(row)
    return rows


def replay(inputs: list[dict]) -> dict:
    rows = []
    for row in inputs:
        key = row["vacancy_key"]
        days_lo, days_hi, hours_lo, hours_hi, _ = REVIEWED_MONTHLY[key]
        hours = ((days_lo + days_hi) / 2) * ((hours_lo + hours_hi) / 2) * WEEKS_PER_MONTH
        baseline = {quantile: row[quantile] for quantile in QUANTILES}
        rows.append({
            "vacancy_key": key,
            "fold": row["fold"],
            "city": row["city"],
            "hours_month": hours,
            "hours_month_range": [days_lo * hours_lo * WEEKS_PER_MONTH,
                                  days_hi * hours_hi * WEEKS_PER_MONTH],
            "actual": row["actual"],
            "baseline": baseline,
            "scaled_oof": {quantile: value * hours / FULL_TIME_HOURS
                           for quantile, value in baseline.items()},
            "market": market_for_row(row["market_reference"], hours),
        })

    market_rows = [dict(row, market_monthly=row["market"]["monthly"])
                   for row in rows if "monthly" in row["market"]]
    metrics = {key: evaluate(rows, key) for key in ("baseline", "scaled_oof")}
    if market_rows:
        metrics["market_monthly"] = evaluate(market_rows, "market_monthly")
    return {"rows": rows, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="rebuild inputs from the original local CSVs")
    args = parser.parse_args()
    inputs = archive_inputs() if args.archive else json.loads(PILOT_INPUTS.read_text(encoding="utf-8"))
    print(json.dumps(replay(inputs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
