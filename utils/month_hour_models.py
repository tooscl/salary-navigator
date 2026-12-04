"""Quantile candidates, grouped validation, and an append-only trial journal."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import combinations
import json
import math
import time

from catboost import CatBoostRegressor, Pool
import numpy as np
import optuna
import pandas as pd

from utils.benchmark_hourly_reliability import safe_prediction, sample_count, support, weighted_quantiles
from utils.month_hour_features import SEED
from utils.tune_salary_expanded import ALPHAS, LOSS, suggestion


FIXED = {"target": "raw", "grow_policy": "SymmetricTree", "depth": 4, "learning_rate": .075,
         "l2_leaf_reg": 3., "random_strength": .5, "rsm": .85, "border_count": 64,
         "one_hot_max_size": 8, "bootstrap_type": "No", "iterations": 150}
ITERATIONS = [90, 150, 260, 420, 650]


def pinball(rows, values):
    residual = rows.target_value.to_numpy()[:, None] - values
    alpha = np.asarray(ALPHAS)
    return float(np.average(np.maximum(residual * alpha, residual * (alpha - 1)).mean(axis=1), weights=rows.weight))


def validation_metrics(rows, values):
    actual = rows.target_value.to_numpy()
    error = np.abs(actual - values[:, 1])
    weight = rows.weight.to_numpy()
    return {
        "pinball": pinball(rows, values), "mae": float(np.average(error, weights=weight)),
        "mape": float(100 * np.average(error / actual, weights=weight)),
        "medae": float(weighted_quantiles(error, weight, [.5])[0]),
        "coverage": float(np.average((actual >= values[:, 0]) & (actual <= values[:, 2]), weights=weight)),
        "width": float(np.average(values[:, 2] - values[:, 0], weights=weight)),
    }


@dataclass
class Fit:
    name: str
    family: str
    params: dict
    predict: object
    val_prediction: np.ndarray
    val_loss: float
    wall_seconds: float
    cpu_seconds: float

    def lock(self):
        return {"candidate": self.name, "family": self.family, "parameters": self.params,
                "tune_pinball": self.val_loss, "wall_seconds": self.wall_seconds, "cpu_seconds": self.cpu_seconds}


class Book:
    fields = ["fold", "track", "candidate", "family", "stage", "trial", "status", "reason", "parameters",
              "wall_seconds", "cpu_seconds", "train_vacancies", "train_groups", "train_employers", "train_scenarios",
              "tune_vacancies", "tune_groups", "tune_employers", "tune_scenarios", "tune_pinball", "tune_mae",
              "tune_mape", "tune_medae", "tune_coverage", "tune_width", "package"]

    def __init__(self, path, fold, prior_path=None):
        self.path, self.fold, self.track = path, fold, ""
        self.previous_trials = []
        if prior_path is not None and prior_path.is_file():
            with prior_path.open(encoding="utf-8", newline="") as file:
                self.previous_trials = list(csv.DictReader(file))
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, self.fields)
            writer.writeheader()
            writer.writerows(self.previous_trials)

    def record(self, name, family, stage, train, tune, params, *, status="complete", reason="", trial=None,
               prediction=None, wall=None, cpu=None, package=""):
        row = dict(fold=self.fold, track=self.track, candidate=name, family=family, stage=stage, trial=trial,
                   status=status, reason=reason, parameters=json.dumps(params, default=str, sort_keys=True),
                   wall_seconds=wall, cpu_seconds=cpu, package=package)
        row.update({f"train_{key}": val for key, val in sample_count(train).items()})
        row.update({f"tune_{key}": val for key, val in sample_count(tune).items()})
        if prediction is not None and len(tune):
            row.update({f"tune_{key}": val for key, val in validation_metrics(tune, prediction).items()})
        with self.path.open("a", encoding="utf-8", newline="") as file:
            csv.DictWriter(file, self.fields).writerow(row)
        return row.get("tune_pinball", math.inf)

    def fit(self, name, family, stage, train, tune, params, fitter, trial=None):
        start, process = time.perf_counter(), time.process_time()
        try:
            predict = fitter()
            wall, cpu = time.perf_counter() - start, time.process_time() - process
            values = safe_prediction(predict(tune), len(tune)) if len(tune) else np.empty((0, 3))
        except Exception as error:
            self.record(name, family, stage, train, tune, params, trial=trial, status="failed",
                        reason=f"{type(error).__name__}: {error}", wall=time.perf_counter() - start,
                        cpu=time.process_time() - process)
            return None
        score = self.record(name, family, stage, train, tune, params, trial=trial, prediction=values, wall=wall, cpu=cpu)
        return Fit(name, family, params, predict, values, score, wall, cpu)

    def derived(self, name, family, stage, train, tune, params, predictor, values=None):
        start, process = time.perf_counter(), time.process_time()
        values = safe_prediction(predictor(tune) if values is None else values, len(tune))
        wall, cpu = time.perf_counter() - start, time.process_time() - process
        score = self.record(name, family, stage, train, tune, params, prediction=values, wall=wall, cpu=cpu)
        return Fit(name, family, params, predictor, values, score, wall, cpu)


def best(candidates):
    return min((candidate for candidate in candidates if candidate is not None),
               key=lambda candidate: candidate.val_loss)


@dataclass
class CatPredictor:
    x: pd.DataFrame
    model: CatBoostRegressor
    cats: list
    scale: float
    log_target: bool
    threads: int

    def __call__(self, rows):
        if not len(rows):
            return np.empty((0, 3))
        matrix = self.x.loc[rows.vacancy.to_numpy()]
        values = self.model.predict(Pool(matrix, cat_features=self.cats, thread_count=self.threads),
                                    thread_count=self.threads)
        if self.log_target:
            values = np.exp(values)
        return safe_prediction(values * self.scale, len(rows))


def fit_cat(x, train, params, threads, seed):
    matrix = x.loc[train.vacancy.to_numpy()]
    categoricals = list(matrix.select_dtypes(include=["object", "string", "category"]).columns)
    options = dict(params)
    log_target = options.pop("target") == "log"
    label = train.target_value.to_numpy()
    weight = train.weight.to_numpy()
    scale = float(weighted_quantiles(label, weight, [.5])[0])
    standardized = np.log(label / scale) if log_target else label / scale
    pool = Pool(matrix, standardized, weight=weight / weight.mean(), cat_features=categoricals, thread_count=threads)
    model = CatBoostRegressor(loss_function=LOSS, allow_writing_files=False, verbose=False,
                              thread_count=threads, random_seed=seed, **options)
    return CatPredictor(x, model.fit(pool), categoricals, scale, log_target, threads)


def cat(book, name, stage, bank, block, train, tune, params, threads, *, trial=None, seed=SEED, extra=None):
    details = {"block": block, "catboost": params, "seed": seed, **(extra or {})}
    return book.fit(name, "CatBoost", stage, train, tune, details,
                    lambda: fit_cat(bank[block], train, params, threads, seed), trial=trial)


def empirical_predictor(train, scoped):
    global_quantiles = weighted_quantiles(train.target_value.to_numpy(), train.weight.to_numpy(), ALPHAS)
    scopes = [("profession",), ("profession", "city")] if scoped else []
    tables = []
    for columns in scopes:
        groups = train.groupby(list(columns) if len(columns) > 1 else columns[0], dropna=False)
        tables.append({key: weighted_quantiles(rows.target_value.to_numpy(), rows.weight.to_numpy(), ALPHAS)
                       for key, rows in groups if support(rows, 20, 8) and all(key)})

    def predict(rows):
        values = np.tile(global_quantiles, (len(rows), 1))
        for columns, lookup in zip(scopes, tables):
            keys = zip(*(rows[col] for col in columns)) if len(columns) > 1 else rows[columns[0]]
            for position, key in enumerate(keys):
                if key in lookup:
                    values[position] = lookup[key]
        return values

    return predict


def simple_candidates(book, bank, train, tune, threads, bounds=False):
    candidates = [book.fit(f"empirical_{name}", "Empirical quantiles", "baseline", train, tune,
                           {"scope": name}, lambda scoped=scoped: empirical_predictor(train, scoped))
                  for name, scoped in (("global", False), ("scoped", True))]
    for block in ("structured", "conditions"):
        name = f"fixed_{block}"
        if support(train, 20 if bounds else 16, 8):
            candidates.append(cat(book, name, "baseline", bank, block, train, tune, FIXED, threads))
        else:
            book.record(name, "CatBoost", "baseline", train, tune, {"block": block}, status="skipped",
                        reason="Insufficient train support for tree baseline")
    return [candidate for candidate in candidates if candidate is not None]


class Search:
    def __init__(self, book, bank, block, train, tune, threads, name=None):
        self.book, self.bank, self.block = book, bank, block
        self.train, self.tune, self.threads = train, tune, threads
        self.name = name or f"optuna_{block}"
        self.result = None
        self.study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED + book.fold, n_startup_trials=8))
        for target in ("raw", "log"):
            self.study.enqueue_trial({**FIXED, "target": target})

    def run(self, budget, stage):
        def objective(trial):
            params = suggestion(trial, allow_bounded=False, small=len(self.train) < 1_000)
            params["iterations"] = trial.suggest_categorical("iterations", ITERATIONS)
            fitted = cat(self.book, self.name, stage, self.bank, self.block, self.train, self.tune, params,
                         self.threads, trial=trial.number)
            if fitted is None:
                raise optuna.TrialPruned("See trial journal for fit failure")
            if self.result is None or fitted.val_loss < self.result.val_loss:
                self.result = fitted
            return fitted.val_loss

        self.study.optimize(objective, n_trials=budget, gc_after_trial=False)
        return self.result


def portfolio(book, bank, train, tune, threads, blocks, screen, deepen, leaders):
    locked = [row for row in book.previous_trials if row["track"] == book.track and
              row["stage"] == "optuna_best" and row["status"] == "complete"]
    if locked:
        results = []
        for row in locked:
            config = json.loads(row["parameters"])
            if config["block"] not in blocks:
                raise ValueError(f"Unexpected feature block in recorded search: {config['block']}")
            fitted = cat(book, row["candidate"], "locked_optuna_refit", bank, config["block"], train, tune,
                         config["catboost"], threads, seed=int(config["seed"]))
            if fitted is None or not np.isclose(fitted.val_loss, float(row["tune_pinball"]), atol=1e-6, rtol=1e-9):
                raise ValueError(f"Locked search score did not reproduce: {book.fold}/{book.track}/{row['candidate']}")
            results.append(fitted)
        return results
    searches = [Search(book, bank, block, train, tune, threads) for block in blocks]
    for search in searches:
        search.run(screen, "optuna_screen")
    live = [search for search in searches if search.result is not None]
    ranked = sorted(live, key=lambda search: search.result.val_loss)
    for search in ranked[:leaders]:
        search.run(deepen, "optuna_deepen")
    for search in ranked:
        fitted = search.result
        book.record(fitted.name, fitted.family, "optuna_best", train, tune, fitted.params,
                    prediction=fitted.val_prediction, wall=fitted.wall_seconds, cpu=fitted.cpu_seconds)
    return [search.result for search in ranked]


def mixture(members, weights):
    return lambda rows: sum(weight * member.predict(rows) for member, weight in zip(members, weights))


def blend_search(book, candidates, train, tune):
    ordered = sorted(candidates, key=lambda candidate: candidate.val_loss)
    leaders = list({candidate.family: candidate for candidate in reversed(ordered)}.values())
    leaders = sorted(leaders, key=lambda candidate: candidate.val_loss)[:5]
    if len(leaders) < 2:
        leaders = ordered[:3]
    choices = []
    for pair_index, pair in enumerate(combinations(leaders, 2)):
        trials = []
        for amount in [.1, .2, .3, .4, .5, .6, .7, .8, .9]:
            weights = [amount, 1 - amount]
            values = sum(weight * fit.val_prediction for weight, fit in zip(weights, pair))
            params = {"components": [fit.lock() for fit in pair], "weights": weights}
            trials.append(book.derived(f"blend_{pair_index}_{amount:.2f}", "Ensemble", "blend_grid", train, tune,
                                       params, mixture(pair, weights), values))
        center = best(trials).params["weights"][0]
        for amount in [round(center - .05, 2), round(center + .05, 2)]:
            weights = [amount, 1 - amount]
            values = sum(weight * fit.val_prediction for weight, fit in zip(weights, pair))
            params = {"components": [fit.lock() for fit in pair], "weights": weights}
            trials.append(book.derived(f"blend_{pair_index}_{amount:.2f}", "Ensemble", "blend_refine", train, tune,
                                       params, mixture(pair, weights), values))
        choices.extend([best(trials), next(fit for fit in trials if fit.params["weights"][0] == .5)])
    for n in (3, 5):
        if len(ordered) >= n:
            weights = [1 / n] * n
            members = ordered[:n]
            params = {"components": [fit.lock() for fit in members], "weights": weights}
            choices.append(book.derived(f"blend_equal_{n}", "Ensemble", "blend_equal", train, tune, params,
                                        mixture(members, weights), np.mean([fit.val_prediction for fit in members], axis=0)))
    return list({fit.name: fit for fit in choices}.values())


def calibration(fit, rows):
    if not support(rows, 12, 8):
        return [0.] * 3, "insufficient calibration groups"
    y = rows.target_value.to_numpy()
    w = rows.weight.to_numpy()
    predicted = fit.predict(rows)
    cap = .15 * weighted_quantiles(y, w, [.5])[0]
    offsets = [.5 * weighted_quantiles(y - predicted[:, i], w, [q])[0] for i, q in enumerate(ALPHAS)]
    return np.clip(offsets, -cap, cap).tolist(), "fit on reserved groups"
