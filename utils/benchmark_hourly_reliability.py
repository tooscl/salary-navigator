"""Fit hourly quantiles on grouped splits with a locked evaluation protocol."""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.text_features.embeddings import e5_embeddings
from ML.text_features.salary_tuning import ENCODERS
from utils.benchmark_hourly_salary import (
    AG_MODELS, BLOCKS, QCOLS, cat_predict, category_frames, empirical, fit_cat, loss, make_features, metrics, row_losses,
)
from utils.evaluate_salary_leakage import atomic_pickle
from utils.prepare_hourly_reliability import CACHE, OUTPUT, ROLES, SHIFT_ORIGINS
from utils.prepare_hourly_salary_study import CARDS, REVISION, ROOT, SOURCE_SHA
from utils.tune_salary_expanded import ALPHAS, sha256, suggestion

SEED = 261202
DEFAULT = {
    "target": "raw", "grow_policy": "SymmetricTree", "depth": 4, "learning_rate": .075, "l2_leaf_reg": 3.0,
    "random_strength": .5, "rsm": .85, "border_count": 64, "one_hot_max_size": 8, "bootstrap_type": "No",
    "iterations": 150,
}
RELIABILITY = [(1., .65), (.85, .55), (.70, .35), (1., .25), (.55, .15), (1., .05)]
AG_FAMILIES = ("LightGBM", "RandomForest", "ExtraTrees", "WeightedEnsemble")
HISTORICAL = {"n_vacancies": 770, "cat_shift": 103.08, "cat_direct": 114.76,
              "table": "../2026-12-02_salary_hourly_benchmark/paired_comparison.csv"}
FEATURE_KEYS = ["work_mode", "city_resolved", "profession_resolved"]
SORTED_ROLES = ("baseline", "selected_raw", "selected", "cat_selected", "auto_selected",
                "reliability_selected", "segment_selected", "shift_selected")


def stored_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def json_params(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)


def sample_count(frame):
    return {
        "vacancies": int(frame.vacancy.nunique()),
        "groups": int(frame.group.nunique()),
        "employers": int(frame.loc[frame.employer.ne(""), "employer"].nunique()),
        "scenarios": len(frame),
    }


def support(frame, n, groups):
    return frame.vacancy.nunique() >= n and frame.group.nunique() >= groups


def weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values)
    positions = np.searchsorted(np.cumsum(weights[order]), weights.sum() * np.asarray(quantiles), side="left")
    return values[order][positions]


def safe_prediction(values, size):
    values = np.asarray(values, dtype=float)
    if values.shape != (size, 3) or not np.isfinite(values).all():
        raise ValueError(f"Invalid forecast shape or values: {values.shape}")
    return np.sort(np.maximum(values, 0), axis=1)


@dataclass
class Candidate:
    name: str
    family: str
    params: dict
    predict: object
    val_loss: float
    val_prediction: np.ndarray

    def frozen(self):
        return {"name": self.name, "family": self.family, "parameters": self.params,
                "validation_pinball": self.val_loss}


class Journal:
    fields = [
        "fold", "track", "kind", "candidate", "family", "stage", "trial", "status", "reason",
        "parameters", "fit_seconds", "n_train_vacancies", "n_train_groups", "n_train_employers",
        "n_train_scenarios", "n_tune_vacancies", "n_tune_groups", "n_tune_employers",
        "n_tune_scenarios", "validation_pinball", "validation_mae", "validation_medae",
        "validation_coverage", "validation_width",
    ]

    def __init__(self, path, fold):
        self.path = path
        self.fold = fold
        self.track = self.kind = ""
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, self.fields).writeheader()

    def record(self, name, family, stage, train, tune, params=None, *, trial=None, pred=None, elapsed=None,
               reason="", status="complete"):
        details = {"fold": self.fold, "track": self.track, "kind": self.kind, "candidate": name,
                   "family": family, "stage": stage, "trial": trial, "status": status, "reason": reason,
                   "parameters": json_params(params or {}), "fit_seconds": elapsed}
        details.update({f"n_train_{key}": count for key, count in sample_count(train).items()})
        details.update({f"n_tune_{key}": count for key, count in sample_count(tune).items()})
        if pred is not None:
            result = metrics(tune, pred)
            details.update({f"validation_{key}": result[key] for key in ("pinball", "mae", "medae", "coverage", "width")})
        with self.path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, self.fields).writerow(details)
        return details.get("validation_pinball")

    def candidate(self, name, family, stage, train, tune, params, fit, *, trial=None):
        start = time.monotonic()
        try:
            predict = fit()
            pred = safe_prediction(predict(tune), len(tune))
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            self.record(name, family, stage, train, tune, params, trial=trial,
                        elapsed=time.monotonic() - start, status="failed", reason=f"{type(exc).__name__}: {exc}")
            return None
        value = self.record(name, family, stage, train, tune, params, trial=trial, pred=pred,
                            elapsed=time.monotonic() - start)
        return Candidate(name, family, params, predict, value, pred)


def cat_fit(x, train, params, threads, mode):
    bundle = fit_cat(x, train, params, threads, mode)
    return lambda frame: cat_predict(bundle, x, frame, mode)


def cat_candidate(journal, name, stage, x, train, tune, block, params, threads, mode="direct", fit_rows=None,
                  extra=None):
    fit_rows = train if fit_rows is None else fit_rows
    options = dict(mode=mode, block=block, catboost=params, **(extra or {}))
    return journal.candidate(name, "CatBoost", stage, fit_rows, tune, options,
                             lambda: cat_fit(x, fit_rows, params, threads, mode))


class CatSearch:
    def __init__(self, journal, block, mode, x, train, tune, threads):
        self.journal, self.block, self.mode = journal, block, mode
        self.x, self.train, self.tune, self.threads = x, train, tune, threads
        self.name = f"cat_{mode}_{block}"
        self.study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=6))
        for target in ("raw", "log"):
            if target == "raw" or mode != "shift_weighted":
                self.study.enqueue_trial({**DEFAULT, "target": target, "iterations": 120})
        self.best = None

    def run(self, budget, stage):
        def objective(trial):
            params = suggestion(trial, allow_bounded=False, small=True)
            params["iterations"] = trial.suggest_categorical("iterations", [65, 120, 200])
            if self.mode == "shift_weighted":
                params["target"] = "raw"
            options = {"mode": self.mode, "block": self.block, "catboost": params}
            result = self.journal.candidate(self.name, "CatBoost", stage, self.train, self.tune, options,
                                            lambda: cat_fit(self.x, self.train, params, self.threads, self.mode),
                                            trial=trial.number)
            if result is None:
                raise optuna.TrialPruned("Fit failed, see journal")
            if self.best is None or result.val_loss < self.best.val_loss:
                self.best = result
            return result.val_loss
        self.study.optimize(objective, n_trials=budget)
        return self.best


def cat_portfolio(journal, features, train, tune, threads, plan, matched):
    modes = ("direct", "shift", "shift_weighted") if matched else ("direct",)
    blocks = ("conditions", "tfidf") if matched else BLOCKS
    searches = [CatSearch(journal, block, mode, features[block], train, tune, threads)
                for block in blocks for mode in modes]
    for search in searches:
        search.run(plan["screen"], "optuna_screen")
    ranked = sorted((search for search in searches if search.best is not None), key=lambda obj: obj.best.val_loss)
    if matched:
        leaders = [next((item for item in ranked if item.mode == mode), None) for mode in modes]
        leaders = [item for item in leaders if item is not None]
    else:
        leaders = ranked[:plan["leaders"]]
    for search in leaders:
        search.run(plan["deep"], "optuna_deepen")
    candidates = [search.best for search in ranked]
    for candidate in candidates:
        journal.record(candidate.name, candidate.family, "optuna_best", train, tune, candidate.params,
                       pred=candidate.val_prediction)
    return candidates


def auto_portfolio(journal, x, train, tune, path, threads, mode, scale_type, block, suffix=""):
    params = {"block": block, "mode": mode, "target": scale_type, "validation": "external_employer_groups",
              "models": AG_MODELS, "time_limit": 55, "bag_folds": 0}
    start = time.monotonic()
    try:
        from autogluon.features.generators import IdentityFeatureGenerator
        from autogluon.tabular import TabularPredictor

        column = "target_value" if mode == "direct" else "amount_original"
        training = train.assign(label=train.groupby("vacancy")[column].transform("mean")).drop_duplicates("vacancy")
        validation = tune.assign(label=tune.groupby("vacancy")[column].transform("mean")).drop_duplicates("vacancy")
        train_x, val_x = category_frames(x, training, validation)
        scale = training.label.median()
        train_y, val_y = training.label / scale, validation.label / scale
        if scale_type == "log":
            train_y, val_y = np.log(train_y), np.log(val_y)
        predictor = TabularPredictor(label="hourly_quote", problem_type="quantile", eval_metric="pinball_loss",
                                    quantile_levels=ALPHAS, path=str(path), verbosity=0)
        predictor.fit(train_x.assign(hourly_quote=train_y), tuning_data=val_x.assign(hourly_quote=val_y),
                      presets="medium", hyperparameters=AG_MODELS, feature_generator=IdentityFeatureGenerator(),
                      num_cpus=threads, num_gpus=0, num_bag_folds=0, num_stack_levels=0, calibrate=False, time_limit=55)
    except Exception as exc:
        for family in AG_FAMILIES:
            journal.record(f"auto_{mode}_{scale_type}_{family}{suffix}", "AutoGluon", "portfolio", train, tune,
                           params, elapsed=time.monotonic() - start, status="failed", reason=f"{type(exc).__name__}: {exc}")
        return []

    candidates = []
    model_names = predictor.model_names()
    for family in AG_FAMILIES:
        name = f"auto_{mode}_{scale_type}_{family}{suffix}"
        model = next((model for model in model_names if model.startswith(family)), None)
        if model is None:
            journal.record(name, "AutoGluon", "portfolio", training, tune, params, status="skipped",
                           reason="Model missing from AutoGluon portfolio")
            continue

        def forecast(frame, model=model):
            _, eval_x = category_frames(x, training, frame)
            values = predictor.predict(eval_x, model=model).loc[:, ALPHAS].to_numpy(dtype=float)
            if scale_type == "log":
                values = np.exp(values)
            if mode != "direct":
                values /= frame.hours.to_numpy()[:, None]
            return safe_prediction(values * scale, len(frame))

        pred = forecast(tune)
        configured = dict(params, autogluon_model=model, collapse_scenarios=True)
        if family == "WeightedEnsemble":
            ag_model = predictor._trainer.load_model(model)
            configured["ensemble_weights"] = ag_model._get_model_weights()
        value = journal.record(name, "AutoGluon", "portfolio", training, tune, configured, pred=pred,
                               elapsed=time.monotonic() - start)
        candidates.append(Candidate(name, "AutoGluon", configured, forecast, value, pred))
    return candidates


def xgboost_fit(x, train, threads):
    from xgboost import XGBRegressor

    train_x, _ = category_frames(x, train, train)
    scale = train.target_value.median()
    model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(ALPHAS),
                         tree_method="hist", enable_categorical=True, max_bin=128, n_estimators=160,
                         max_depth=3, learning_rate=.055, n_jobs=threads, random_state=SEED)
    model.fit(train_x, train.target_value / scale, sample_weight=train.weight)

    def predict(frame):
        _, selected = category_frames(x, train, frame)
        return safe_prediction(model.predict(selected) * scale, len(frame))

    return predict


def best(candidates):
    return min((item for item in candidates if item is not None), key=lambda item: item.val_loss, default=None)


def reliability_candidates(journal, x, train, tune, cat, threads):
    results = []
    for exact, ranged in RELIABILITY:
        weights = {"native_hour": 1., "hour_recovered_from_text": .95, "linked_shift_scenario": .95,
                   "stated_paid_period_hours": .85, "card_shift_exact": exact, "card_shift_range": ranged}
        weighted = train.assign(weight=train.weight * train.origin.map(weights))
        if weighted.weight.isna().any():
            raise ValueError("A label origin has no prescribed reliability weight")
        results.append(cat_candidate(journal, f"reliability_exact_{exact:g}_range_{ranged:g}", "reliability_weights",
                                     x, train, tune, cat.params["block"], cat.params["catboost"], threads,
                                     fit_rows=weighted, extra={"origin_weights": weights, "control": cat.name}))
    return [result for result in results if result is not None]


def ablations(journal, features, train, tune, threads):
    clean = train.loc[~train.raw_amount_detected]
    size = int(clean.vacancy.nunique())
    variants = [("exclude_detected_salary", clean, {"mask": "amount_detector"})]
    for seed in range(SEED, SEED + 3):
        ids = train.drop_duplicates("vacancy").vacancy.sample(n=size, random_state=seed)
        variants.append((f"random_size_match_{seed}", train.loc[train.vacancy.isin(ids)], {"sample_seed": seed}))
    native = train.loc[train.origin.eq("native_hour")]
    variants.append(("train_native_only", native, {"origin": "native_hour"}))
    results = []
    for name, rows, info in variants:
        if not support(rows, 20, 6):
            journal.record(name, "CatBoost", "train_ablation", rows, tune, info, status="skipped",
                           reason="Requires 20 vacancies and six independent groups")
            continue
        results.append(cat_candidate(journal, name, "train_ablation", features["conditions"], train, tune,
                                     "conditions", DEFAULT, threads, fit_rows=rows, extra=info))
    return [result for result in results if result is not None]


def routed_candidates(journal, features, train, tune, cat, threads):
    results = []
    block, params = cat.params["block"], cat.params["catboost"]
    # Local estimators share globally train-fitted text features, with fallback on sparse segments.
    for axis in ("work_mode", "profession_resolved"):
        segments = {}
        values = sorted(set(train[axis]) | set(tune[axis]))
        for value in values:
            train_rows, tune_rows = train.loc[train[axis].eq(value)], tune.loc[tune[axis].eq(value)]
            tag = f"specialist:{axis}:{value}"
            if not support(train_rows, 24, 6) or not support(tune_rows, 5, 2):
                journal.record(tag, "CatBoost", "specialist", train_rows, tune_rows, {"segment": value},
                               status="skipped", reason="Requires 24 train / 5 validation vacancies and 6 / 2 groups")
                continue
            fitted = cat_candidate(journal, tag, "specialist", features[block], train, tune_rows,
                                   block, params, threads, fit_rows=train_rows, extra={"axis": axis, "segment": value})
            if fitted:
                segments[value] = fitted
        if not segments:
            continue
        for weight in (.25, .50, .75, 1.):
            def forecast(frame, weight=weight, axis=axis, segments=segments):
                output = cat.predict(frame).copy()
                for segment, special in segments.items():
                    mask = frame[axis].eq(segment).to_numpy()
                    if mask.any():
                        output[mask] = (1 - weight) * output[mask] + weight * special.predict(frame.iloc[mask])
                return output
            results.append(journal.candidate(f"route_{axis}_{weight:g}", "Segment", "routing", train, tune,
                                             {"axis": axis, "local_weight": weight, "fallback": cat.frozen(),
                                              "segments": {value: item.frozen() for value, item in segments.items()}},
                                             lambda: forecast))
    return [result for result in results if result is not None]


def blends(journal, candidates, train, tune):
    ranked = sorted((result for result in candidates if result is not None), key=lambda item: item.val_loss)
    leading = list({item.family: item for item in reversed(ranked)}.values())
    leaders = sorted(leading, key=lambda item: item.val_loss)[:4]
    results = []
    for i, (left, right) in enumerate(combinations(leaders, 2)):
        for weight in (.25, .50, .75):
            def forecast(frame, first=left, second=right, weight=weight):
                return weight * first.predict(frame) + (1 - weight) * second.predict(frame)
            result = journal.candidate(f"blend_{i}_{weight:g}", "Blend", "ensemble", train, tune,
                                       {"members": [left.frozen(), right.frozen()], "weights": [weight, 1 - weight]},
                                       lambda: forecast)
            if result:
                results.append(result)
    return results


def shift_routes(journal, direct, shift, train, tune):
    results = []
    for weight in (.25, .50, .75, 1.):
        def forecast(frame, weight=weight):
            output = direct.predict(frame).copy()
            mask = frame.independent_hours.notna().to_numpy()
            if mask.any():
                supported = frame.iloc[mask].copy()
                supported["hours"] = supported.independent_hours
                output[mask] = (1 - weight) * output[mask] + weight * shift.predict(supported)
            return output
        result = journal.candidate(f"independent_hours_route_{weight:g}", "Shift route", "routing", train, tune,
                                   {"shift_weight": weight, "shift": shift.frozen(), "fallback": direct.frozen(),
                                    "routing_field": "independent_hours"}, lambda: forecast)
        if result:
            results.append(result)
    return results


def calibration(candidate, rows):
    if not support(rows, 8, 6):
        return {"n_vacancies": int(rows.vacancy.nunique()), "n_groups": int(rows.group.nunique()),
                "status": "insufficient_support", "offsets": [0., 0., 0.]}
    pred = candidate.predict(rows)
    y = rows.target_value.to_numpy()
    weights = rows.weight.to_numpy()
    maximum = .15 * weighted_quantiles(y, weights, [.5])[0]
    offsets = [.5 * weighted_quantiles(y - pred[:, i], weights, [q])[0] for i, q in enumerate(ALPHAS)]
    return {"n_vacancies": int(rows.vacancy.nunique()), "n_groups": int(rows.group.nunique()),
            "status": "fit_on_separate_groups", "offsets": np.clip(offsets, -maximum, maximum).tolist()}


@dataclass
class Track:
    track: str
    kind: str
    candidates: list
    chosen: dict
    calibration: dict
    test: pd.DataFrame
    probes: pd.DataFrame


def fit_track(journal, kind, track, train, tune, cal, test, probe, inputs, embeddings, plan, threads, path, shift=None):
    journal.track, journal.kind = track, kind
    matched = track == "paired_shift"
    print(f"fold {journal.fold}: {track} {kind}, train {train.vacancy.nunique()}, "
          f"tune {tune.vacancy.nunique()}, calibration {cal.vacancy.nunique()}", flush=True)
    cards, conditions, text = inputs
    # Feature construction gets only row pointers and the development train membership.
    pointers = pd.concat([train[["vacancy"]], tune[["vacancy"]], cal[["vacancy"]],
                          test[["vacancy"]], probe[["vacancy"]]])
    if not pointers.index.is_unique:
        raise ValueError("Duplicated scenario indices in a track")
    # Some main-track rows outside the matched cohort may need a shift forecast at inference.
    additional = plan.get("features_extra")
    if additional is not None:
        pointers = pd.concat([pointers, additional.loc[~additional.index.isin(pointers.index), ["vacancy"]]])
    features = make_features(cards, conditions, text, embeddings, train[["vacancy"]], pointers)
    baseline = [
        journal.candidate("empirical_global", "Empirical", "baseline", train, tune, {}, lambda: (
            lambda frame: empirical(train, frame, scoped=False)
        )),
        journal.candidate("empirical_segments", "Empirical", "baseline", train, tune, {}, lambda: (
            lambda frame: empirical(train, frame, scoped=True)
        )),
    ]
    for block in ("structured", "conditions"):
        baseline.append(cat_candidate(journal, f"fixed_direct_{block}", "baseline", features[block], train, tune,
                                      block, DEFAULT, threads))
    if matched:
        for mode in ("shift", "shift_weighted"):
            baseline.append(cat_candidate(journal, f"fixed_{mode}_conditions", "baseline", features["conditions"],
                                          train, tune, "conditions", DEFAULT, threads, mode=mode))
    base = best(baseline)
    if base is None:
        raise RuntimeError("No baseline fit")
    candidates = [item for item in baseline if item is not None]
    cat_models = cat_portfolio(journal, features, train, tune, threads, plan, matched)
    cat = best(cat_models)
    candidates += cat_models

    autos = []
    if plan["run_auto"]:
        scales = ("raw", "log") if kind == "point" else ("raw",)
        modes = ("direct", "shift") if matched else ("direct",)
        for mode in modes:
            for scale in scales:
                # The portfolio fit uses the externally grouped tuning data, only.
                block = "conditions"
                autos += auto_portfolio(journal, features[block], train, tune, path / f"ag_{mode}_{scale}",
                                        threads, mode, scale, block)
        if kind == "point" and not matched and cat and cat.params["block"] != "conditions":
            block = cat.params["block"]
            autos += auto_portfolio(journal, features[block], train, tune, path / "ag_cat_block",
                                    threads, "direct", "raw", block, suffix=f"_{block}")
    else:
        journal.record("AutoGluon", "AutoGluon", "portfolio", train, tune, status="skipped",
                       reason="Disabled in smoke run")
    candidates += autos

    extra, weighted, segments, shifted = [], [], [], []
    if not matched:
        xgb = journal.candidate("xgboost_quantile", "XGBoost", "alternative", train, tune,
                                {"max_depth": 3, "n_estimators": 160, "block": "conditions", "target": "raw"},
                                lambda: xgboost_fit(features["conditions"], train, threads))
        if xgb:
            extra.append(xgb)
        if cat and kind == "point":
            weighted = reliability_candidates(journal, features[cat.params["block"]], train, tune, cat, threads)
            segments = routed_candidates(journal, features, train, tune, cat, threads)
            extra += weighted + segments
            if shift:
                shifted = shift_routes(journal, cat, shift, train, tune)
                extra += shifted
    else:
        shifted = [item for item in candidates if item.params.get("mode") in ("shift", "shift_weighted")]
    candidates += extra
    candidates += blends(journal, candidates, train, tune)
    selected = best(candidates)
    if not matched and kind == "point":
        candidates += ablations(journal, features, train, tune, threads)
    aliases = {"baseline": base, "selected_raw": selected, "selected": selected, "cat_selected": cat,
               "auto_selected": best(autos), "reliability_selected": best(weighted),
               "segment_selected": best(segments), "shift_selected": best(shifted)}
    chosen = {alias: item for alias, item in aliases.items() if item is not None}
    postprocess = calibration(selected, cal)
    journal.record("selected", selected.family, "locked_choice", train, tune,
                   {"model": selected.frozen(), "calibration": postprocess}, pred=selected.val_prediction)
    print(f"fold {journal.fold}: {track} {kind} selects {selected.name} ({selected.val_loss:.3f})", flush=True)
    return Track(track, kind, candidates, chosen, postprocess, test, probe)


def inference_view(labels, cards):
    frame = labels[["vacancy", "independent_hours"]].copy()
    frame["hours"] = frame.independent_hours
    return frame.join(cards[FEATURE_KEYS], on="vacancy")


def write_predictions(tracks, fold, probe_meta, directory):
    results, invariance = [], []
    for track in tracks:
        fitted = {item.name: item for item in track.candidates}
        fitted.update(track.chosen)
        for name, candidate in fitted.items():
            values = safe_prediction(candidate.predict(track.test), len(track.test))
            if name == "selected":
                values = safe_prediction(values + np.array(track.calibration["offsets"]), len(track.test))
            block = pd.DataFrame(values, index=track.test.index, columns=QCOLS).rename_axis("row").reset_index()
            results.append(block.assign(fold=fold, track=track.track, kind=track.kind, candidate=name,
                                        selected_model=candidate.name, family=candidate.family))
            if name in track.chosen or name.startswith("cat_direct_"):
                forecast = safe_prediction(candidate.predict(track.probes), len(track.probes))
                if name == "selected":
                    forecast = safe_prediction(forecast + np.array(track.calibration["offsets"]), len(track.probes))
                for position, probe in enumerate(probe_meta.itertuples(index=False)):
                    delta = float(np.max(np.abs(forecast[2 * position] - forecast[2 * position + 1])))
                    invariance.append({"fold": fold, "track": track.track, "kind": track.kind, "candidate": name,
                                       "probe": probe.probe, "input_equal": True, "max_forecast_difference": delta,
                                       "passed": delta <= 1e-8})
    audit = pd.DataFrame(invariance)
    audit.to_csv(directory / "invariance.csv", index=False, lineterminator="\n")
    if not audit.passed.all():
        raise ValueError("Frozen forecast changes when only the salary is changed")
    pd.concat(results, ignore_index=True).to_csv(directory / "predictions_blind.csv", index=False, lineterminator="\n")


def run_fold(fold, payload, data, embeddings, config, directory, threads):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    cards, conditions, text, probe, probe_meta = data
    development, blind = payload
    path = directory / f"fold_{fold}"
    path.mkdir(parents=True, exist_ok=True)
    journal = Journal(path / "trials.csv", fold)
    tracks = []
    with threadpool_limits(limits=threads):
        for kind in ("point", "lower", "upper"):
            train, tune, cal = [
                data.loc[data.kind.eq(kind) & data.employer.ne("")].assign(**{
                    key: data.vacancy.map(cards[key]) for key in FEATURE_KEYS
                })
                for data in development
            ]
            test = blind[kind]["all"]
            setup = dict(config["point"] if kind == "point" else config["endpoint"], run_auto=config["run_auto"])
            paired_winner = None
            if kind == "point":
                matched = [frame.loc[frame.origin.isin(SHIFT_ORIGINS)] for frame in (train, tune, cal)]
                if support(matched[0], 24, 6) and support(matched[1], 8, 4):
                    pair_setup = dict(config["pair"], run_auto=config["run_auto"],
                                      features_extra=pd.concat([train, tune, cal, test]))
                    realized = probe.assign(hours=probe.hours.fillna(8), independent_hours=probe.independent_hours.fillna(8))
                    paired = fit_track(journal, kind, "paired_shift", *matched, blind[kind]["paired_shift"], realized,
                                       (cards, conditions, text), embeddings, pair_setup, threads, path / "paired")
                    tracks.append(paired)
                    paired_winner = paired.chosen.get("shift_selected")
                else:
                    journal.track, journal.kind = "paired_shift", kind
                    journal.record("paired_track", "CatBoost", "support", *matched[:2], status="skipped",
                                   reason="Too few training or validation groups with independent hours")
            full = fit_track(journal, kind, "hourly", train, tune, cal, test, probe,
                             (cards, conditions, text), embeddings, setup, threads, path / kind, shift=paired_winner)
            tracks.append(full)
        locked = [{"track": track.track, "kind": track.kind,
                   "choices": {name: model.frozen() for name, model in track.chosen.items()},
                   "scored_candidates": {item.name: item.frozen() for item in track.candidates},
                   "calibration": track.calibration} for track in tracks]
        stored_json(path / "selection_lock.json", {"fold": fold, "locks": locked})
        write_predictions(tracks, fold, probe_meta, path)
    return fold


def deployment_payload(labels, splits, cards, fold):
    memberships = splits.loc[splits.fold.eq(fold)].set_index("vacancy").split
    roles = labels.vacancy.map(memberships)
    train, tune, cal, held = [labels.loc[roles.eq(role)] for role in ROLES]
    blind = {}
    for kind in ("point", "lower", "upper"):
        test = held.loc[held.kind.eq(kind)]
        matched = test.loc[test.origin.isin(SHIFT_ORIGINS)]
        blind[kind] = {"all": inference_view(test, cards), "paired_shift": inference_view(matched, cards)}
    return (train, tune, cal), blind


def environment_versions():
    packages = ("catboost", "optuna", "autogluon.tabular", "lightgbm", "xgboost", "scikit-learn",
                "torch", "transformers", "numpy", "pandas")
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def protocol(config, output):
    paths = [Path(__file__), ROOT / "utils/prepare_hourly_reliability.py", ROOT / "utils/prepare_hourly_salary_study.py",
             ROOT / "utils/audit_hourly_quote_units.py",
             ROOT / "utils/benchmark_hourly_salary.py", ROOT / "utils/tune_salary_expanded.py",
             ROOT / "ML/text_features/embeddings.py", ROOT / "ML/text_features/conditions.py",
             ROOT / "ML/text_features/redaction.py", ROOT / "ML/text_features/salary_leakage.py"]
    return {
        "snapshot_revision": REVISION, "snapshot_sha256": SOURCE_SHA,
        "split_sha256": sha256(output / "split_ids.csv"), "scenario_sha256": sha256(output / "hourly_scenarios.csv"),
        "input_sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
        "validation_design": "Three outer folds with disjoint employer/template components. Development groups: "
        "62% fit, 19% tune, 19% calibration, balanced on counts and label origin. The primary metric uses identified "
        "employers throughout. Outcomes from the known historical snapshot are exploratory for future time periods.",
        "fresh_snapshot": {
            "status": "unavailable", "last_canonical_observation": "2026-11-17T01:00:29.638Z",
            "data_manifest_git_blob": "fc79ee90139b97a193553fc2dc9f73a9a88828c0",
            "later_archived_new_ids": 234, "later_archived_with_hours": 7,
            "later_archived_published_after_snapshot": 0,
            "remaining_point_employers_after_name_deduplication": 2,
            "historical_cohort_already_seen_oof": True,
        },
        "target": "Published net RUB per hour. Native only when explicit. Shift or period amount divided by "
        "compatible documented hours. Point = exact amount or explicit closed offer midpoint with both endpoints "
        "preserved. One-sided quoted lower and upper amounts modeled as separate labels. Unknown period stays "
        "in the existing published-sum task. Each vacancy contributes total weight one over its scenarios.",
        "quote_recheck": {
            "rule": "Reject explicit inconsistent amounts or conflicting periods. One shift >= 20000 RUB or "
            "a headline endpoint ratio >= 10 requires independent textual confirmation for that period.",
            "label_audit_sha256": sha256(output / "label_recheck.csv"),
            "decision_time": "After raw label inspection and before any outer test score",
            "replaces": "Draft study with case-sensitive text period interpretation and conflicting quotes",
        },
        "criteria": "Equal-weight mean pinball for P25/P50/P75 in RUB/h, scenario-weighted. "
        "Compare matching vacancy/scenario keys with availability separately. Report weighted P50 MAE and MedAE, "
        "interval coverage, width, employer support and optional card workload endpoints.",
        "baseline": "Pick strongest validation member of empirical global, empirical segmented and fixed direct "
        "CatBoost on structured/card+conditions features. Paired track also includes fixed shift/divide "
        "and inverse-hours shift CatBoost.",
        "selection": "Minimize validation pinball within each fold and track. Broaden feature/model families, "
        "continue Optuna for leading CatBoost branches, tune mixture weights, then lock every scored candidate, "
        "routing and calibration before generating blind test forecasts. Training ablations are exploratory "
        "and excluded from the winning selection. No choice from test.",
        "calibration": "Conservative per-quantile offset on the separate calibration part, half weighted residual "
        "quantile clipped to 15% of calibration median. Zero offset if fewer than 8 vacancies or 6 groups.",
        "inference": "Salary, period, taxes and workload excluded from model features. Independently stated "
        "card hours used only to divide a shift forecast or decide whether that calculation is available. "
        "Pay-fragment-only hours never used for inference. Exact hours and range midpoint are assessed separately.",
        "auto_validation": "Fixed external grouped tuning data, no random split, bags or stacking. Mean label per "
        "vacancy for this family because the quantile tree variants do not all support scenario weights. "
        "Selection and evaluation use all scenarios with explicit vacancy weights.",
        "paired_ci": "3,000 paired bootstrap repeats by held employer/template component, seed 261202; pinball "
        "difference reported as candidate minus comparator on common keys. No cross-fold re-training.",
        "feature_blocks": list(BLOCKS), "encoders": ENCODERS, "historical_reference": HISTORICAL,
        "reliability_grid_exact_range": RELIABILITY, "default_catboost": DEFAULT,
        "models_autogluon": AG_MODELS, "experiment": config, "versions": environment_versions(),
    }


def run(output, cache, workers, threads, smoke):
    labels, splits, cards, conditions, text, rows, meta, _ = pd.read_pickle(cache / "prepared.pkl")
    config = {
        "point": {"screen": 9, "deep": 12, "leaders": 2},
        "endpoint": {"screen": 5, "deep": 6, "leaders": 1},
        "pair": {"screen": 7, "deep": 8, "leaders": 1}, "run_auto": True, "seed": SEED,
    }
    if smoke:
        for key in ("point", "endpoint", "pair"):
            config[key] = {"screen": 2, "deep": 1, "leaders": 1}
        config["run_auto"] = False
    pre_commit = protocol(config, output)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != json.loads(json.dumps(pre_commit)):
        raise ValueError("Frozen experiment protocol has changed. Use a new experiment output.")
    if not protocol_file.exists():
        stored_json(protocol_file, pre_commit)
    print(f"Protocol and split frozen: {sha256(protocol_file)}", flush=True)

    embed_path = cache / "embeddings"
    embeddings = {}
    for encoder, (checkpoint, revision, prefix, pooling) in ENCODERS.items():
        if encoder == "e5":
            local = ROOT / "work/e5-small-fd1525a"
            if local.is_dir():
                checkpoint = str(local)
        embeddings[encoder] = e5_embeddings(text.tolist(), checkpoint, embed_path, print, batch_size=48,
                                            max_length=160, prefix=prefix, pooling=pooling, revision=revision,
                                            local_only=True)
    folds = [0] if smoke else sorted(splits.fold.unique().tolist())
    directory = cache / ("smoke" if smoke else "fits")
    directory.mkdir(parents=True, exist_ok=True)
    remaining = [fold for fold in folds if not (directory / f"fold_{fold}/predictions_blind.csv").is_file()]
    probe_frame = pd.DataFrame({"vacancy": rows.index, "independent_hours": rows.iloc[:, 0].map(lambda _: np.nan)})
    from utils.prepare_hourly_salary_study import HOURS, hours_bounds

    probe_frame["independent_hours"] = rows[HOURS].map(hours_bounds).map(lambda value: np.mean(value) if value else np.nan)
    probe_frame = probe_frame.set_axis(np.arange(len(labels), len(labels) + len(rows)))
    probe = inference_view(probe_frame, cards)
    data = cards, conditions, text, probe, meta
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(run_fold, fold, deployment_payload(labels, splits, cards, fold), data,
                             embeddings, config, directory, threads) for fold in remaining]
        for task in tasks:
            print(f"Fold {task.result()} locked and scored blind", flush=True)
    fit_folders = [directory / f"fold_{fold}" for fold in folds]
    locks = [json.loads((folder / "selection_lock.json").read_text(encoding="utf-8")) for folder in fit_folders]
    stored_json(output / "selection_lock.json", {"protocol_sha256": sha256(protocol_file), "folds": locks})
    for name in ("trials", "invariance", "predictions_blind"):
        parts = [pd.read_csv(folder / f"{name}.csv", keep_default_na=False) for folder in fit_folders]
        target = output / "invariance.csv" if name == "invariance" else cache / f"{name}.csv"
        pd.concat(parts, ignore_index=True).to_csv(target, index=False, lineterminator="\n")
    print("All frozen predictions saved. Held labels can now be joined.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=lambda path: ROOT / path, default=OUTPUT)
    parser.add_argument("--cache", type=lambda path: ROOT / path, default=CACHE)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        run(args.output, args.cache, args.workers, args.threads, args.smoke)
    except Exception as exc:
        error_file = args.cache / "run_error.json"
        if error_file.parent.exists():
            stored_json(error_file, {"message": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
