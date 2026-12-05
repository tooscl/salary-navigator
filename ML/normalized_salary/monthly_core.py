"""Shared training and inference utilities for monthly salary segments."""
from __future__ import annotations


from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd

from utils.salary_normalization import TAX_BRACKETS

from .data import BENEFITS, CARD_COLUMNS, VACANCIES, condition_block, sha256
from .run import CATBOOST_PARAMS, QUANTILES, feature_frame, weighted_quantile

KEY = ["source", "id"]
COLUMNS = ["p25", "p50", "p75"]
SPEC = {"card": True, "meta": False, "conditions": True}
HASHES = {
    "raw": "a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e",
    "benchmark": "20971054838b2168423ca57236efae5fca4a4a0cf40b0b14442d00acede89e4c",
    "roles": "ac47995d2b82f5a9159b2f133ebb909d6945535e918c73ac44279dfb576a629e",
}


def net_amount(monthly_gross):
    gross = np.asarray(monthly_gross) * 12
    tax = np.zeros_like(gross, dtype=float)
    lower = 0
    for upper, rate in TAX_BRACKETS:
        tax += np.maximum(np.minimum(gross, upper) - lower, 0) * rate
        lower = upper
    return (gross - tax) / 12


def read_cards(path, extra_columns=()):
    fields = {*KEY, *CARD_COLUMNS, "title", "description", BENEFITS, *extra_columns}
    return pd.read_csv(path, dtype=str, usecols=lambda name: name in fields)


def build_features(cards):
    prepared = cards.reindex(columns=[*KEY, *CARD_COLUMNS, "title", "description", BENEFITS]).copy()
    prepared = prepared.reset_index(drop=True)
    prepared["vacancy_key"] = prepared.index.astype(str)
    conditions = condition_block(prepared)
    conditions = conditions.loc[:, ~conditions.columns.str.startswith("cond_pay_")]
    return feature_frame(prepared, conditions, SPEC)[:2]


def read_benchmark(raw_path, benchmark_path, roles_path):
    for name, path in (("raw", raw_path), ("benchmark", benchmark_path), ("roles", roles_path)):
        if sha256(path) != HASHES[name]:
            raise ValueError(f"Unexpected {name} snapshot: {path}")
    dtype = {"id": str, "weight": float}
    benchmark = pd.read_csv(benchmark_path, dtype=dtype)
    roles = pd.read_csv(roles_path, dtype=dtype)
    keys = [*KEY, "group", "fold", "scenario", "weight"]
    pd.testing.assert_frame_equal(
        benchmark[keys].sort_values(KEY).reset_index(drop=True),
        roles.loc[roles.split.eq("test"), keys].sort_values(KEY).reset_index(drop=True),
    )
    if len(benchmark) != 7300 or benchmark.duplicated(KEY).any():
        raise ValueError("Expected 7,300 distinct December monthly targets")
    if len(roles) != 3 * len(benchmark) or roles.duplicated([*KEY, "fold"]).any():
        raise ValueError("Expected each vacancy once per fold")
    if roles.groupby(["fold", "group"]).split.nunique().max() != 1:
        raise ValueError("Group crosses roles in a fold")
    cards = benchmark[KEY].merge(read_cards(raw_path), on=KEY, how="left",
                                 validate="one_to_one", indicator=True)
    if not cards["_merge"].eq("both").all():
        raise ValueError("Missing source cards")
    return benchmark, roles, cards


def fit_model(features, cats, actual, weights, train, tune, threads, iterations=None):
    def pool(index):
        return Pool(features.loc[index], np.log(actual.loc[index]), cat_features=cats,
                    weight=weights.loc[index] / weights.loc[index].mean(), thread_count=threads)

    params = CATBOOST_PARAMS | {"depth": 6, "iterations": iterations or 650,
                                 "od_wait": 70, "thread_count": threads, "max_ctr_complexity": 1}
    model = CatBoostRegressor(**params)
    model.fit(pool(train), eval_set=pool(tune) if tune is not None else None,
              use_best_model=tune is not None)
    return model


def raw_predictions(model, features, cats, threads):
    values = model.predict(Pool(features, cat_features=cats, thread_count=threads),
                           thread_count=threads)
    return np.sort(np.asarray(values).reshape(len(features), 3), axis=1)


def calibrate(raw, actual, weights):
    residual = np.log(actual)[:, None] - raw
    shifts = np.array([
        weighted_quantile(residual[:, index], weights, level)
        for index, level in enumerate(QUANTILES)
    ])
    nominal = np.exp(np.sort(raw + shifts, axis=1))
    point = nominal[:, 1]
    order = np.argsort(actual / point)
    effective_weights = (weights * point / actual)[order]
    midpoint = np.searchsorted(np.cumsum(effective_weights), effective_weights.sum() / 2)
    scale = float(np.clip((actual / point)[order[midpoint]], .60, 1.15))
    return {"log_shifts": shifts.tolist(), "mape_scale": scale}


def apply_calibration(raw, settings):
    bands = np.exp(np.sort(raw + settings["log_shifts"], axis=1))
    return bands, bands * settings["mape_scale"]


def metrics(actual, weights, values):
    residual = actual[:, None] - values
    absolute = abs(residual[:, 1])
    q = np.array(QUANTILES)
    return {
        "n": len(actual),
        "mape_pct": 100 * np.average(absolute / actual, weights=weights),
        "mae_rub": np.average(absolute, weights=weights),
        "pinball_rub": np.average(np.maximum(residual * q, residual * (q - 1)).mean(axis=1),
                                  weights=weights),
        "coverage_pct": 100 * np.average((actual >= values[:, 0]) & (actual <= values[:, 2]),
                                         weights=weights),
    }
