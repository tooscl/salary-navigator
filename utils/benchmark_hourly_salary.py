"""Grouped comparison of hourly pay targets, CatBoost text blocks and AutoGluon."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from ML.text_features.embeddings import e5_embeddings
from ML.text_features.salary_tuning import ENCODERS
from utils.evaluate_salary_leakage import atomic_pickle
from utils.prepare_hourly_salary_study import CARDS, KEYS, ROOT, SOURCE_SHA, REVISION, load_source, make_folds, prepare
from utils.tune_salary_expanded import ALPHAS, LOSS, sha256, suggestion

OUTPUT = ROOT / "ML/experiments/2026-12-02_salary_hourly_benchmark"
CACHE = ROOT / "ML/.cache/salary_hourly_benchmark"
PREP = ROOT / "utils/prepare_hourly_salary_study.py"
LOCAL_COHORT = ROOT / "work/hourly_cohort.pkl"
POINT_ORIGINS = {"native_hour", "hour_recovered_from_text", "linked_shift_scenario", "card_shift_exact",
                 "stated_paid_period_hours"}
BLOCKS = ("structured", "conditions", "tfidf", "rubert", "e5", "hybrid")
QCOLS = ["p25", "p50", "p75"]
AG_MODELS = {
    "GBM": {"num_leaves": 15, "min_data_in_leaf": 15, "learning_rate": .05, "num_boost_round": 320},
    "RF": {"n_estimators": 250, "min_samples_leaf": 5},
    "XT": {"n_estimators": 250, "min_samples_leaf": 5},
}


def frozen_cohort(cache):
    fingerprint = sha256(PREP)
    path = cache / f"cohort_{fingerprint[:16]}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    prior = pd.read_pickle(LOCAL_COHORT) if LOCAL_COHORT.exists() else None
    result = prior[1:] if prior is not None and prior[0] == fingerprint else prepare(load_source())
    atomic_pickle(result, path)
    return result


def row_losses(frame, predictions):
    residual = frame.target_value.to_numpy()[:, None] - predictions
    alpha = np.asarray(ALPHAS)
    return np.maximum(residual * alpha, residual * (alpha - 1)).mean(axis=1)


def loss(frame, predictions):
    return float(np.average(row_losses(frame, predictions), weights=frame.weight))


def metrics(frame, predictions):
    y = frame.target_value.to_numpy()
    errors = abs(y - predictions[:, 1])
    weights = frame.weight.to_numpy()
    order = np.argsort(errors)
    index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return {
        "n_vacancies": frame.vacancy.nunique(), "n_scenarios": len(frame),
        "n_groups": frame.group.nunique(), "pinball": loss(frame, predictions),
        "mae": float(np.average(errors, weights=weights)), "medae": float(errors[order[index]]),
        "coverage": float(np.average((y >= predictions[:, 0]) & (y <= predictions[:, 2]), weights=weights)),
        "width": float(np.average(predictions[:, 2] - predictions[:, 0], weights=weights)),
        "quote_interval_intersection": float(np.average(
            (predictions[:, 2] >= frame.hourly_low) & (predictions[:, 0] <= frame.hourly_high), weights=weights,
        )),
    }


def make_features(cards, conditions, text, embeddings, train, offers):
    train_docs = pd.Index(train.vacancy.unique())
    joined = {"structured": cards, "conditions": cards.join(conditions)}
    for analyzer, grams, dimension in (("char", (3, 5), 28), ("word", (1, 2), 20)):
        encode = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=2, max_features=14_000,
                                 dtype=np.float32, sublinear_tf=True)
        fitted = encode.fit_transform(text.loc[train_docs])
        dimension = min(dimension, fitted.shape[0] - 1, fitted.shape[1] - 1)
        reduce = TruncatedSVD(n_components=dimension, random_state=42).fit(fitted)
        vectors = reduce.transform(encode.transform(text))
        joined["tfidf"] = joined.get("tfidf", joined["conditions"]).join(pd.DataFrame(
            vectors, index=text.index, columns=[f"{analyzer}_{i}" for i in range(dimension)],
        ))
    vectors = []
    for name in ("rubert", "e5"):
        embedding = pd.DataFrame(embeddings[name], index=text.index)
        dimension = min(32, len(train_docs), embedding.shape[1])
        reduce = PCA(n_components=dimension, svd_solver="randomized", random_state=42).fit(embedding.loc[train_docs])
        block = pd.DataFrame(reduce.transform(embedding), index=text.index,
                             columns=[f"{name}_{i}" for i in range(dimension)])
        vectors.append(block)
        joined[name] = joined["conditions"].join(block)
    joined["hybrid"] = joined["tfidf"].join(vectors)
    return {name: x.loc[offers.vacancy].set_axis(offers.index) for name, x in joined.items()}


def fit_cat(x, train, params, threads, mode):
    options = dict(params)
    log_target = options.pop("target", "raw") == "log"
    y = train.target_value.to_numpy() if mode == "direct" else train.amount_original.to_numpy()
    scale = np.median(y)
    labels = np.log(y / scale) if log_target else y / scale
    weights = train.weight.to_numpy()
    if mode == "shift_weighted":
        weights = weights / train.hours.to_numpy()
    pool = Pool(x.loc[train.index], labels, weight=weights / weights.mean(), cat_features=CARDS)
    model = CatBoostRegressor(loss_function=LOSS, allow_writing_files=False, verbose=False,
                              thread_count=threads, random_seed=42, **options)
    return model.fit(pool), log_target, scale


def cat_predict(bundle, x, frame, mode):
    model, log_target, scale = bundle
    values = model.predict(Pool(x.loc[frame.index], cat_features=CARDS), thread_count=2)
    if log_target:
        values = np.exp(values)
    if mode != "direct":
        values = values / frame.hours.to_numpy()[:, None]
    return np.sort(np.maximum(values * scale, 0), axis=1)


def tune_cat(name, x, train, tune, evaluate, budget, threads, mode, trials):
    start = time.monotonic()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=min(8, budget)))
    primary = {"target": "raw", "grow_policy": "SymmetricTree", "depth": 4, "learning_rate": .075,
               "l2_leaf_reg": 3.0, "random_strength": .5, "rsm": .85, "border_count": 64,
               "one_hot_max_size": 8, "bootstrap_type": "No", "iterations": 150}
    study.enqueue_trial(primary)

    def objective(trial):
        trial_start = time.monotonic()
        params = suggestion(trial, allow_bounded=False, small=len(train) < 150)
        params["iterations"] = trial.suggest_categorical("iterations", [80, 150, 260])
        bundle = fit_cat(x, train, params, threads, mode)
        value = loss(tune, cat_predict(bundle, x, tune, mode))
        trials.append({"candidate": name, "trial": trial.number, "parameters": json.dumps(params),
                       "validation_pinball": value, "n_train": train.vacancy.nunique(),
                       "fit_seconds": time.monotonic() - trial_start})
        return value

    study.optimize(objective, n_trials=budget)
    params = study.best_params
    result = cat_predict(fit_cat(x, train, params, threads, mode), x, evaluate, mode)
    return result, params, time.monotonic() - start


def category_frames(x, train, target):
    a, b = x.loc[train.index].copy(), x.loc[target.index].copy()
    for name in CARDS:
        a[name] = a[name].astype("category")
        b[name] = pd.Categorical(b[name], categories=a[name].cat.categories)
    return a, b


def auto_models(x, train, tune, evaluate, mode, target_transform, path, threads):
    from autogluon.features.generators import IdentityFeatureGenerator
    from autogluon.tabular import TabularPredictor

    # AutoGluon's quantile forests ignore sample_weight. Aggregate linked scenarios
    # to one training observation per vacancy for this family.
    column = "target_value" if mode == "direct" else "amount_original"
    collapse = lambda frame: frame.assign(fit_label=frame.groupby("vacancy")[column].transform("mean")).drop_duplicates("vacancy")
    training, validation = collapse(train), collapse(tune)
    train_x, evaluation_x = category_frames(x, training, evaluate)
    scale = training.fit_label.median()
    y_train, y_val = training.fit_label / scale, validation.fit_label / scale
    if target_transform == "log":
        y_train, y_val = np.log(y_train), np.log(y_val)
    predictor = TabularPredictor(label="hourly_quote", problem_type="quantile", eval_metric="pinball_loss",
                                quantile_levels=ALPHAS, path=str(path), verbosity=1)
    predictor.fit(train_x.assign(hourly_quote=y_train),
                  tuning_data=evaluation_x.loc[validation.index].assign(hourly_quote=y_val),
                  presets="medium", hyperparameters=AG_MODELS, feature_generator=IdentityFeatureGenerator(),
                  num_cpus=threads, num_gpus=0, num_bag_folds=0, num_stack_levels=0,
                  calibrate=False, time_limit=45)
    out = {}
    for name in predictor.model_names():
        pred = predictor.predict(evaluation_x, model=name).loc[:, ALPHAS].to_numpy(dtype=float)
        if target_transform == "log":
            pred = np.exp(pred)
        if mode != "direct":
            pred /= evaluate.hours.to_numpy()[:, None]
        out[name] = np.sort(np.maximum(pred * scale, 0), axis=1)
    return out


def fit_xgboost(x, train, evaluate, threads):
    train_x, evaluation_x = category_frames(x, train, evaluate)
    scale = train.target_value.median()
    model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(ALPHAS),
                             tree_method="hist", enable_categorical=True, max_bin=128, n_estimators=260,
                             max_depth=4, learning_rate=.055, n_jobs=threads, random_state=42)
    model.fit(train_x, train.target_value / scale, sample_weight=train.weight)
    return np.sort(np.maximum(model.predict(evaluation_x) * scale, 0), axis=1)


def fit_gradient(x, train, evaluate):
    result = []
    for alpha in ALPHAS:
        model = make_pipeline(ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore"), CARDS)]),
                              GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=100,
                                                       max_depth=2, min_samples_leaf=15, random_state=42))
        model.fit(x.loc[train.index], train.target_value, gradientboostingregressor__sample_weight=train.weight)
        result.append(model.predict(x.loc[evaluate.index]))
    return np.sort(np.column_stack(result), axis=1)


def empirical(train, frame, scoped=True):
    def quantiles(rows):
        y = rows.target_value.to_numpy()
        ix = np.argsort(y)
        return y[ix][np.searchsorted(np.cumsum(rows.weight.to_numpy()[ix]), np.asarray(ALPHAS) * rows.weight.sum())]

    keys = [("work_mode", "city_resolved", "profession_resolved"), ("work_mode", "profession_resolved"),
            ("profession_resolved",), ("work_mode",)] if scoped else []
    lookup = [{key if isinstance(key, tuple) else (key,): quantiles(rows)
               for key, rows in train.groupby(list(cols), sort=False)
               if rows.vacancy.nunique() >= 15 and rows.group.nunique() >= 6} for cols in keys]
    default = quantiles(train)
    return np.stack([next((table[key] for cols, table in zip(keys, lookup)
                           if (key := tuple(row[col] for col in cols)) in table), default)
                     for row in frame.to_dict("records")])


def eval_parts(valid):
    if valid.vacancy.nunique() < 55 or valid.group.nunique() < 24:
        return valid, valid.iloc[:0]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.34, random_state=91).split(valid, groups=valid.group))
    return valid.iloc[a], valid.iloc[b]


def fit_routing(x, train, tune, evaluate, base, axis, params, threads, journal):
    hard, adaptive = base.copy(), base.copy()
    for group in train[axis].unique():
        condition = tune[axis].eq(group).to_numpy()
        tr, tv = train[train[axis].eq(group)], tune.loc[condition]
        result = {"axis": axis, "segment": group, "n_train": tr.vacancy.nunique(),
                  "n_validation": tv.vacancy.nunique(), "n_evaluation": int(evaluate[axis].eq(group).sum()),
                  "weight": 0.}
        if tr.vacancy.nunique() < 48 or tr.group.nunique() < 12 or tv.vacancy.nunique() < 14 or tv.group.nunique() < 6:
            journal.append({**result, "status": "fallback_support"})
            continue
        mask = evaluate[axis].eq(group).to_numpy()
        local = cat_predict(fit_cat(x, tr, params, threads, "direct"), x, evaluate.loc[mask], "direct")
        original = base[mask]
        prediction_tune = local[evaluate.loc[mask].index.isin(tv.index)]
        baseline_tune = base[:len(tune)][condition]
        weights = (0., .25, .5, .75, 1.)
        score = {w: loss(tv, (1 - w) * baseline_tune + w * prediction_tune) for w in weights}
        weight = min(score, key=score.get)
        if score[weight] > .99 * score[0.]:
            weight = 0.
        hard[mask], adaptive[mask] = local, (1 - weight) * original + weight * local
        journal.append({**result, "weight": weight, "validation_pinball": score[weight],
                        "status": "adapted" if weight else "fallback_validation"})
    return hard, adaptive


def has_support(train, valid, test, min_train=24):
    return (train.vacancy.nunique() >= min_train and train.group.nunique() >= 8 and
            valid.vacancy.nunique() >= 6 and valid.group.nunique() >= 3 and test.vacancy.nunique() >= 5)


def run_kind(fold, kind, train, valid, test, x, cache, budget, pair_budget, threads):
    trials, runs, routing, predictions = [], [], [], []
    tune, cal = eval_parts(valid)
    if not has_support(train, tune, test):
        return [{"candidate": "all", "status": "insufficient_support", "n_train": train.vacancy.nunique(),
                 "n_validation": tune.vacancy.nunique(), "n_test": test.vacancy.nunique()}], trials, routing, predictions
    evaluate = pd.concat([tune, cal, test])
    n_pretest = len(tune) + len(cal)
    fitted = {}

    def record(name, vals, params=None, seconds=0., training=train, validation=tune, holdout=test, mode="full"):
        n_pre = n_pretest if mode == "full" else len(validation)
        runs.append({"candidate": name, "status": "evaluated", "sample": mode, "n_train": training.vacancy.nunique(),
                     "n_validation": validation.vacancy.nunique(), "n_test": holdout.vacancy.nunique(),
                     "validation_pinball": loss(validation, vals[:len(validation)]),
                     "fit_seconds": seconds, "parameters": json.dumps(params) if params is not None else ""})
        if not np.isfinite(vals).all() or len(vals) != n_pre + len(holdout):
            raise ValueError(f"{name} returned invalid or misaligned predictions")
        out = holdout[["vacancy", *KEYS, "scenario", "group", "weight", "origin", "hours", "is_shift",
                       "profession_resolved", "city_resolved", "work_mode", "raw_amount_detected",
                       "target_value", "hourly_low", "hourly_high"]].copy()
        out[QCOLS] = vals[n_pre:]
        predictions.append(out.assign(candidate=name, sample=mode, fold=fold, kind=kind))
        if mode == "full":
            fitted[name] = vals

    def auto(name, block, training=train, validation=tune, evaluation=evaluate, holdout=test,
             mode="direct", transform="raw", sample="full"):
        tick = time.monotonic()
        path = cache / f"ag{fold}_{kind}_{name}_{time.time_ns():x}"
        values = auto_models(x[block], training, validation, evaluation, mode, transform, path, threads)
        best = min(values, key=lambda estimator: loss(validation, values[estimator][:len(validation)]))
        for estimator, model in values.items():
            record(f"{name}_{estimator}", model, {"transform": transform, "base": block}, time.monotonic() - tick,
                   training, validation, holdout, sample)
        record(name, values[best], {"selected_model": best, "transform": transform, "base": block}, 0.,
               training, validation, holdout, sample)

    record("empirical_global", empirical(train, evaluate, scoped=False))
    record("empirical_segments", empirical(train, evaluate))
    tick = time.monotonic()
    record("sklearn_gradient_boosting", fit_gradient(x["structured"], train, evaluate), seconds=time.monotonic() - tick)
    tick = time.monotonic()
    record("xgboost_quantile", fit_xgboost(x["conditions"], train, evaluate, threads), seconds=time.monotonic() - tick)
    cat_options = {}
    for block in BLOCKS:
        name = f"cat_{block}"
        predicted, params, elapsed = tune_cat(name, x[block], train, tune, evaluate, budget, threads, "direct", trials)
        cat_options[block] = params
        record(name, predicted, params, elapsed)
    best_block = min(BLOCKS, key=lambda block: loss(tune, fitted[f"cat_{block}"][:len(tune)]))
    auto("autogluon_conditions", "conditions")
    if kind == "point":
        auto("autogluon_card", "structured")
        auto("autogluon_text", "tfidf")
        auto("autogluon_log", "conditions", transform="log")
    auto_names = [name for name in ("autogluon_conditions", "autogluon_card", "autogluon_text", "autogluon_log")
                  if name in fitted]
    best_auto = min(auto_names, key=lambda name: loss(tune, fitted[name][:len(tune)]))
    record("cat_automl_blend", (fitted[f"cat_{best_block}"] + fitted[best_auto]) / 2,
           {"cat": best_block, "autogluon": best_auto})

    chosen_global = min(fitted, key=lambda name: loss(tune, fitted[name][:len(tune)]))
    base = fitted[chosen_global]
    for axis, key in (("work_mode", "mode"), ("profession_resolved", "role")):
        hard, blend = fit_routing(x["conditions"], train, tune, evaluate, base, axis,
                                 cat_options["conditions"], threads, routing)
        record(f"routing_hard_{key}", hard, {"global": chosen_global})
        record(f"routing_blend_{key}", blend, {"global": chosen_global})
    record("routing_blend_joint", (fitted["routing_blend_mode"] + fitted["routing_blend_role"]) / 2)

    if kind == "point":
        no_amount = train.loc[~train.raw_amount_detected]
        strict_train = train.loc[train.origin.isin(POINT_ORIGINS)]
        for name, training in [
            ("strict_geometry_train", strict_train),
            ("exclude_salary_mentions", no_amount),
            ("matched_train_count", train[train.vacancy.isin(
                train.vacancy.drop_duplicates().sample(n=no_amount.vacancy.nunique(), random_state=42))]),
        ]:
            if has_support(training, tune, test):
                pred = cat_predict(fit_cat(x["conditions"], training, cat_options["conditions"], threads, "direct"),
                                   x["conditions"], evaluate, "direct")
                record(name, pred, cat_options["conditions"], training=training)
            else:
                runs.append({"candidate": name, "status": "insufficient_support", "n_train": training.vacancy.nunique()})

        h_train, h_tune, h_test = [frame[frame.origin.eq("native_hour")] for frame in (train, tune, test)]
        if has_support(h_train, h_tune, h_test, min_train=20):
            h_eval = pd.concat([h_tune, h_test])
            auto("autogluon_native_only", "conditions", h_train, h_tune, h_eval, h_test, sample="native")
        else:
            runs.append({"candidate": "autogluon_native_only", "status": "insufficient_support",
                         "n_train": h_train.vacancy.nunique(), "n_validation": h_tune.vacancy.nunique(),
                         "n_test": h_test.vacancy.nunique()})

    winner = min(fitted, key=lambda name: loss(tune, fitted[name][:len(tune)]))
    record("selected_by_validation", fitted[winner], {"selected_model": winner})
    if len(cal):
        base_cal = fitted[winner][len(tune):n_pretest]
        residual = cal.target_value.to_numpy()[:, None] - base_cal
        delta = np.quantile(residual, ALPHAS, axis=0).diagonal()
        scores = np.maximum(-residual[:, 0], residual[:, 2])
        rank = min(len(scores), math.ceil((len(scores) + 1) * .5))
        radius = max(0., float(np.partition(scores, rank - 1)[rank - 1]))
        for name, offset in [("calibration_residual", delta), ("calibration_symmetric", [-radius, 0., radius])]:
            record(name, np.sort(np.maximum(fitted[winner] + offset, 0), axis=1),
                   {"original": winner, "offset": np.asarray(offset).tolist()})

    pair_train, pair_tune, pair_test = (frame[frame.is_shift] for frame in (train, tune, test))
    if has_support(pair_train, pair_tune, pair_test):
        pair_eval = pd.concat([pair_tune, pair_test])
        for mode, name in (("direct", "paired_cat_hour"), ("shift", "paired_cat_shift_divide"),
                           ("shift_weighted", "paired_cat_shift_inverse_hours")):
            values, params, elapsed = tune_cat(
                name, x["conditions"], pair_train, pair_tune, pair_eval, pair_budget, threads, mode, trials,
            )
            record(name, values, params, elapsed, pair_train, pair_tune, pair_test, "paired_shift")
        if kind == "point":
            auto("paired_auto_hour", "conditions", pair_train, pair_tune, pair_eval, pair_test, sample="paired_shift")
            auto("paired_auto_shift_divide", "conditions", pair_train, pair_tune, pair_eval, pair_test,
                 mode="shift", sample="paired_shift")
    else:
        runs.append({"candidate": "paired_shift", "status": "insufficient_support",
                     "n_train": pair_train.vacancy.nunique(), "n_validation": pair_tune.vacancy.nunique(),
                     "n_test": pair_test.vacancy.nunique()})
    return runs, trials, routing, predictions


def run_fold(fold, parts, offers, cards, conditions, text, embeddings, cache, point_budget, endpoint_budget,
             pair_budget, threads):
    saved = cache / f"fold_{fold}.pkl"
    if saved.is_file():
        return pd.read_pickle(saved)
    runs, trials, routing, predictions = [], [], [], []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=threads):
        x = make_features(cards, conditions, text, embeddings, parts[0], offers)
        for kind in ("point", "lower", "upper"):
            train, val, test = [frame.loc[frame.kind.eq(kind)] for frame in parts]
            collected = run_kind(fold, kind, train, val, test, x, cache,
                                 point_budget if kind == "point" else endpoint_budget, pair_budget, threads)
            for dest, source in zip((runs, trials, routing), collected[:3]):
                dest.extend({"fold": fold, "kind": kind, **row} for row in source)
            predictions.extend(collected[3])
            print(f"fold={fold}, kind={kind}: {len(collected[1])} CatBoost trials, {len(collected[0])} runs", flush=True)
    result = runs, trials, routing, predictions
    atomic_pickle(result, saved)
    return result


def benchmark_metrics(predictions):
    results = []
    for (kind, candidate, sample), frame in predictions.groupby(["kind", "candidate", "sample"], sort=True):
        subsets = {
            "all": frame,
            "shift_only": frame[frame.is_shift],
            "native_hour": frame[frame.origin.eq("native_hour")],
            "exact_or_explicit_duration": frame[frame.origin.isin(POINT_ORIGINS)],
            "linked_shift_scenarios": frame[frame.origin.eq("linked_shift_scenario")],
            "no_amount_detected_in_text": frame[~frame.raw_amount_detected],
            "cashier": frame[frame.profession_resolved.eq("Кассир")],
            "cashier_spb": frame[frame.profession_resolved.eq("Кассир") & frame.city_resolved.eq("Санкт-Петербург")],
        }
        subsets.update({f"mode_{mode}": rows for mode, rows in frame.groupby("work_mode")})
        for name, pool in subsets.items():
            if len(pool):
                results.append({"kind": kind, "candidate": candidate, "sample": sample, "scope": name,
                                "folds": pool.fold.nunique(), **metrics(pool, pool[QCOLS].to_numpy())})
    return pd.DataFrame(results)


def paired_comparison(predictions):
    chosen = predictions[(predictions.kind == "point") & (predictions["sample"] == "paired_shift")]
    indices = ["source", "id", "scenario", "group"]
    losses = {}
    for candidate, rows in chosen.groupby("candidate"):
        loss_frame = rows[indices].copy()
        loss_frame["loss"] = row_losses(rows, rows[QCOLS].to_numpy()) * rows.weight.to_numpy()
        losses[candidate] = loss_frame.set_index(indices).loss
    pairs = [("paired_cat_hour", "paired_cat_shift_divide"), ("paired_cat_hour", "paired_cat_shift_inverse_hours"),
             ("paired_auto_hour", "paired_auto_shift_divide")]
    stats = []
    for reference, alternative in pairs:
        if reference not in losses or alternative not in losses:
            continue
        common = pd.concat([losses[reference], losses[alternative]], axis=1, join="inner")
        sums = common.groupby(level="group").sum().to_numpy()
        rng = np.random.default_rng(42)
        draws = sums[rng.integers(len(sums), size=(1200, len(sums)))].sum(axis=1)
        ratios = 1 - draws[:, 1] / draws[:, 0]
        stats.append({"reference": reference, "alternative": alternative,
                      "n_vacancies": common.index.droplevel(["scenario", "group"]).nunique(),
                      "n_groups": len(sums), "relative_gain": 1 - sums[:, 1].sum() / sums[:, 0].sum(),
                      "ci_low": np.quantile(ratios, .025), "ci_high": np.quantile(ratios, .975)})
    return pd.DataFrame(stats)


def run_experiment(output, cache, point_trials, endpoint_trials, pair_trials, workers, threads, e5_path):
    from importlib.metadata import version

    if output.exists():
        raise FileExistsError(f"Experiment already exists: {output}")
    cache.mkdir(parents=True, exist_ok=True)
    offers, audit, cards, conditions, text = frozen_cohort(cache)
    embeddings = {}
    for name in ("rubert", "e5"):
        checkpoint, revision, prefix, pooling = ENCODERS[name]
        embeddings[name] = e5_embeddings(
            text.tolist(), str(e5_path) if name == "e5" and e5_path else checkpoint,
            cache / "embeddings", print, max_length=160, batch_size=48, prefix=prefix,
            pooling=pooling, revision=revision, local_only=True,
        )
    configuration = {"point_trials": point_trials, "endpoint_trials": endpoint_trials, "paired_trials": pair_trials}
    checksums = {path.name: sha256(path) for path in (PREP, Path(__file__),
                                                      ROOT / "ML/text_features/salary_leakage.py",
                                                      ROOT / "ML/text_features/embeddings.py")}
    versions = {library: version(library) for library in ("catboost", "optuna", "autogluon.tabular", "xgboost", "pandas")}
    cache_key = hashlib.sha256(json.dumps([configuration, checksums, versions], sort_keys=True).encode()).hexdigest()[:16]
    results_cache = cache / cache_key
    results_cache.mkdir(exist_ok=True)
    folds = list(make_folds(offers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run_fold, fold, parts, offers, cards, conditions, text, embeddings, results_cache,
                            point_trials, endpoint_trials, pair_trials, threads) for fold, parts in folds]
        results = [job.result() for job in jobs]
    runs, trials, routing, predictions = ([item for result in results for item in result[i]] for i in range(4))
    predictions = pd.concat(predictions, ignore_index=True)
    output.mkdir(parents=True)
    metrics_table = benchmark_metrics(predictions)
    metrics_table.to_csv(output / "experiment_table.csv", index=False)
    pd.DataFrame(runs).to_csv(output / "model_trials.csv", index=False)
    pd.DataFrame(trials).to_csv(output / "catboost_search.csv", index=False)
    pd.DataFrame(routing).to_csv(output / "routing_decisions.csv", index=False)
    predictions.to_csv(output / "predictions_oof.csv", index=False)
    offers.drop(columns="vacancy").to_csv(output / "hourly_scenarios.csv", index=False)
    audit.to_csv(output / "normalization_audit.csv", index=False)
    paired_comparison(predictions).to_csv(output / "paired_comparison.csv", index=False)
    splits = []
    for fold, parts in folds:
        for part, frame in zip(("train", "tuning_and_calibration", "test"), parts):
            splits.append(frame[[*KEYS, "group"]].drop_duplicates().assign(fold=fold, part=part))
    pd.concat(splits).to_csv(output / "split_ids.csv", index=False)
    manifest = {
        "experiment_id": output.name,
        "experiment_kind": "expanded_salary",
        "experiment_table": "experiment_table.csv",
        "change_summary": "Почасовые сценарии, CatBoost с текстом, AutoGluon и парное сравнение с пересчётом",
        "dataset_revision": REVISION, "dataset_sha256": SOURCE_SHA, "input_sha256": checksums,
        "code_git_commit": None, "uncommitted_changes": True,
        "code_features": {"categorical": CARDS, "text": "No raw salaries, numeric workload or pay flags"},
        "selection": "Minimum weighted hourly pinball on employer-isolated tuning groups",
        "group_split": "Three outer folds with merged historic employer and exact raw/sanitized digitless templates",
        "amount_unit": "RUB per working hour, quoted net basis",
        "scenario_policy": "Explicit native/linked evidence and single known card duration or range. Range midpoint is conditional.",
        "portfolio": AG_MODELS, "encoders": ENCODERS, "config": configuration, "versions": versions,
        "totals": {"vacancies": offers.vacancy.nunique(), "scenarios": len(offers), "catboost_trials": len(trials),
                   "table_rows": len(metrics_table), "model_runs": len(runs)},
    }
    (output / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--point-trials", type=int, default=22)
    parser.add_argument("--endpoint-trials", type=int, default=10)
    parser.add_argument("--pair-trials", type=int, default=12)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--e5-path", type=Path)
    args = parser.parse_args()
    run_experiment(args.output.resolve(), args.cache.resolve(), args.point_trials, args.endpoint_trials,
                   args.pair_trials, args.workers, args.threads, args.e5_path)


if __name__ == "__main__":
    main()
