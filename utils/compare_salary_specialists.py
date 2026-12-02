"""Compare separate salary experts and AutoGluon on the frozen employer holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import Pool
from threadpoolctl import threadpool_limits

from ML.text_features.salary_tuning import build_text_blocks
from utils.salary_expanded import ALPHAS, FEATURES, reference_predictions
from utils.tune_salary_expanded import (
    CACHE as TUNING_CACHE,
    EXPERIMENT as TUNED_BASELINE,
    KEYS,
    MIN_HOLDOUT,
    MIN_TRAIN,
    OFFERS,
    PREVIOUS,
    ROOT,
    SOURCE,
    group_gain,
    load_inputs,
    loss,
    metrics,
    prediction,
    previous_predictions,
    sha256,
    train_model,
)

OUTPUT = ROOT / "ML/experiments/2026-12-02_salary_specialists_automl"
CACHE = ROOT / "ML/.cache/salary_specialists"
MODES = ["rotation", "remote", "part_time", "other"]
PROFESSIONS = {
    "Водитель грузового транспорта": "truck_driver",
    "Курьер": "courier",
    "Продавец": "retail",
    "Кассир": "retail",
    "Продавец; Кассир": "retail",
    "Комплектовщик": "warehouse",
    "Грузчик": "warehouse",
}
CATEGORIES = [*FEATURES, "work_mode", "profession_group"]
CONFIGS = {
    "lightgbm_shallow": {"num_leaves": 9, "min_child_samples": 22, "n_estimators": 220, "log": False},
    "lightgbm_deep": {"num_leaves": 23, "min_child_samples": 15, "n_estimators": 340, "log": False},
    "lightgbm_log": {"num_leaves": 15, "min_child_samples": 14, "n_estimators": 280, "log": True},
}
XGBOOST_CONFIG = {"max_depth": 5, "min_child_weight": 4, "n_estimators": 320, "learning_rate": .05}
SEGMENT_MINIMUM = (90, 24, 18, 8)
SEGMENT_WEIGHT_GRID = (0., .25, .5, .75, 1.)
MIN_RELATIVE_GAIN = .01
PREFIXES = ["P25", "P50", "P75"]


def segments(offers):
    rotation = offers["График"].str.contains("вахт", case=False)
    remote = offers["Формат работы"].str.contains(r"удал[её]н", case=False)
    part_time = offers["Занятость"].eq("Частичная")
    return pd.DataFrame({
        "work_mode": np.select([rotation, remote, part_time], MODES[:3], default=MODES[3]),
        "profession_group": offers.profession.map(PROFESSIONS).fillna("other"),
        "mode_conflict": rotation & remote,
    }, index=offers.index)


def build_features(offers, source, cache):
    feature_files = (OFFERS, SOURCE, Path(__file__), ROOT / "ML/text_features/salary_tuning.py",
                     ROOT / "ML/text_features/redaction.py", ROOT / "ML/text_features/conditions.py")
    key = hashlib.sha256("".join(sha256(path) for path in feature_files).encode()).hexdigest()[:16]
    cached = cache / f"features_{key}.pkl"
    if cached.is_file():
        return pd.read_pickle(cached)
    blocks, _ = build_text_blocks(offers, source, {"conditions"}, cache)
    x = pd.concat([offers[FEATURES], segments(offers)[CATEGORIES[-2:]], blocks["conditions"]], axis=1)
    with NamedTemporaryFile(dir=cache, suffix=".pkl", delete=False) as handle:
        x.to_pickle(handle)
    Path(handle.name).replace(cached)
    return x


def old_validation_and_test(offers, source, previous, cache, model_paths):
    """Recreate the validated strong benchmark from its selected trial recipes."""
    manifest = json.loads((TUNED_BASELINE / "experiment.json").read_text(encoding="utf-8"))
    inputs = manifest["input_sha256"]
    settings = {key: manifest["parameters"][key] for key in ("structured_trials", "text_trials", "split_seed")}
    key = hashlib.sha256(json.dumps([inputs, settings], sort_keys=True).encode()).hexdigest()[:16]
    trial_cache = TUNING_CACHE / key
    expected_test = pd.read_csv(TUNED_BASELINE / "test_predictions.csv", dtype={k: str for k in KEYS})
    expected_test = expected_test.set_index(KEYS)
    fitted_features = None
    required = {trial_cache / f"{task}__{model['block']}.npz"
                for task, details in manifest["tasks"].items() for model in details["models"]}
    if not all(path.is_file() for path in required):
        needed = {m["block"] for task in manifest["tasks"].values() for m in task["models"]}
        fitted_features = {"structured": offers[FEATURES]}
        if needed - fitted_features.keys():
            blocks, _ = build_text_blocks(offers, source, needed - fitted_features.keys(),
                                           cache / "embeddings", model_paths=model_paths)
            fitted_features.update({name: pd.concat([offers[FEATURES], x], axis=1) for name, x in blocks.items()})

    baseline = {}
    for task, details in manifest["tasks"].items():
        current = offers.loc[offers.task.eq(task)]
        train, val, test = split_rows(current)
        val_pred = details["v2_weight"] * previous_predictions(previous, val)["recommended"]
        for recipe in details["models"]:
            block, trial = recipe["block"], recipe["trial"]
            if fitted_features is None:
                with np.load(trial_cache / f"{task}__{block}.npz") as saved:
                    trial_record = json.loads(saved["trials"].item())[trial]
                    if any(trial_record[k] != recipe[k] for k in ("trial", "params", "iterations")):
                        raise ValueError(f"Cached recipe mismatch for {task} / {block} / {trial}")
                    pred = saved["predictions"][trial]
            else:
                x = fitted_features[block]
                fitted = train_model(x, train, recipe["params"], recipe["iterations"], 2)
                pred = prediction(fitted, Pool(x.loc[val.index], cat_features=FEATURES), 2)
            val_pred += recipe["weight"] * pred
        test_rows = expected_test.loc[pd.MultiIndex.from_frame(test[KEYS])]
        if not (test_rows.split_group.eq(test.split_group.to_numpy()).all() and
                test_rows.task.eq(task).all() and test_rows.split.eq("test").all() and
                np.allclose(test_rows.target_value, test.target_value)):
            raise ValueError(f"Test rows do not match previous winner for {task}")
        baseline[task] = val_pred, test_rows[["selected_p25", "selected_p50", "selected_p75"]].to_numpy()
    return baseline


def split_rows(frame):
    return tuple(frame.loc[frame.split.eq(split)] for split in ("train", "validation", "test"))


def categorical_frames(x, train, holdout):
    train_x = x.loc[train.index].copy()
    eval_x = x.loc[holdout].copy()
    for feature in CATEGORIES:
        train_x[feature] = train_x[feature].astype("category")
        eval_x[feature] = pd.Categorical(eval_x[feature], categories=train_x[feature].cat.categories)
    return train_x, eval_x


def fit_lightgbm(x, train, holdout, params, threads):
    params = params.copy()
    log_target = params.pop("log")
    target_scale = float(train.target_value.median())
    target = train.target_value.to_numpy() / target_scale
    if log_target:
        target = np.log(target)
    train_x, eval_x = categorical_frames(x, train, holdout)
    quantiles = []
    for alpha in ALPHAS:
        model = lgb.LGBMRegressor(
            objective="quantile", alpha=alpha, learning_rate=.055, reg_lambda=1.,
            colsample_bytree=.85, subsample=.86, subsample_freq=1, random_state=42,
            n_jobs=threads, verbosity=-1, force_col_wise=True, **params,
        )
        model.fit(train_x, target, categorical_feature=CATEGORIES)
        quantiles.append(model.predict(eval_x, num_threads=threads))
    values = np.column_stack(quantiles)
    if log_target:
        values = np.exp(values)
    return np.sort(np.maximum(target_scale * values, 0), axis=1)


def fit_xgboost(x, train, holdout, threads):
    train_x, eval_x = categorical_frames(x, train, holdout)
    scale = float(train.target_value.median())
    model = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=np.asarray(ALPHAS), tree_method="hist",
        enable_categorical=True, subsample=.86, colsample_bytree=.85, max_bin=128,
        random_state=42, n_jobs=threads, **XGBOOST_CONFIG,
    )
    model.fit(train_x, train.target_value.to_numpy() / scale)
    return np.sort(np.maximum(model.predict(eval_x) * scale, 0), axis=1)


def native_predictions(train, holdout):
    predictions, _ = reference_predictions(train, holdout)
    return np.column_stack([predictions[q] for q in ALPHAS])


def fit_record(task, axis, segment, name, train, val, test, predicted, elapsed, **extra):
    record = {"task": task, "axis": axis, "segment": segment, "model": name, "status": "evaluated",
              "n_train": len(train), "train_groups": train.split_group.nunique(),
              "n_validation": len(val), "validation_groups": val.split_group.nunique(), "n_test": len(test),
              "wall_seconds": elapsed, **extra}
    for holdout, pred, name in [(val, predicted[0], "validation"), (test, predicted[1], "test")]:
        if len(holdout):
            record.update({f"{name}_{key}": value for key, value in metrics(holdout.target_value, pred).items()
                           if key in {"mae", "mean_pinball", "coverage"}})
    return record


def blend(base, specialized, weight):
    return tuple((1 - weight) * x + weight * y for x, y in zip(base, specialized))


def pick(predictions, validation):
    return min(predictions, key=lambda key: loss(validation.target_value, predictions[key][0]))


def fit_global(task, x, train, val, test, old, automl, threads):
    alternatives = {"previous_tuned_catboost": old,
                    "train_quantiles": tuple(native_predictions(train, rows) for rows in (val, test))}
    records = [fit_record(task, "global", "all", name, train, val, test, predictions, 0)
               for name, predictions in alternatives.items()]
    for name, definition in CONFIGS.items():
        started = time.monotonic()
        predictions = fit_lightgbm(x, train, val.index.append(test.index), definition, threads)
        alternatives[name] = predictions[:len(val)], predictions[len(val):]
        records.append(fit_record(task, "global", "all", name, train, val, test, alternatives[name],
                                  time.monotonic() - started, parameters=json.dumps(definition)))
    started = time.monotonic()
    values = fit_xgboost(x, train, val.index.append(test.index), threads)
    alternatives["xgboost_quantile"] = values[:len(val)], values[len(val):]
    records.append(fit_record(task, "global", "all", "xgboost_quantile", train, val, test,
                              alternatives["xgboost_quantile"], time.monotonic() - started,
                              parameters=json.dumps(XGBOOST_CONFIG)))
    for name, item in automl.items():
        if item.get("status") == "failed":
            records.append({"task": task, "axis": "global", "segment": "all", "model": name, **item})
            continue
        alternatives[name] = item["predictions"]
        records.append(fit_record(task, "global", "all", name, train, val, test, alternatives[name],
                                  item["seconds"], parameters=item["parameters"]))

    successful_auto = {name: alternatives[name] for name in automl if name in alternatives}
    if successful_auto:
        best_auto = pick(successful_auto, val)
        alternatives["autogluon_selected"] = alternatives[best_auto]
    best_fresh = pick({name: pred for name, pred in alternatives.items() if name != "previous_tuned_catboost"}, val)
    alternatives["blend_previous_and_new"] = blend(old, alternatives[best_fresh], .5)
    global_winner = pick(alternatives, val)
    alternatives["global_selected"] = alternatives[global_winner]
    return alternatives, global_winner, records


def route_axis(task, x, train, val, test, base, axis, threads):
    hard = tuple(values.copy() for values in base)
    weighted = tuple(values.copy() for values in base)
    empirical = tuple(values.copy() for values in base)
    logs, fit_logs = [], []
    for segment in sorted(train[axis].unique()):
        train_s, val_s, test_s = (data.loc[data[axis].eq(segment)] for data in (train, val, test))
        support = (len(train_s), train_s.split_group.nunique(), len(val_s), val_s.split_group.nunique())
        masks = tuple(data[axis].eq(segment).to_numpy() for data in (val, test))
        report = {"task": task, "axis": axis, "segment": segment, "n_train": support[0], "train_groups": support[1],
                  "n_validation": support[2], "validation_groups": support[3], "n_test": len(test_s)}
        if any(value < minimum for value, minimum in zip(support, SEGMENT_MINIMUM)):
            logs.append({**report, "status": "global_fallback_insufficient_support", "weight": 0.})
            continue
        base_slice = tuple(values[mask] for values, mask in zip(base, masks))
        candidates = {"segment_quantiles": (
            native_predictions(train_s, val_s),
            native_predictions(train_s, test_s) if len(test_s) else np.empty((0, 3)),
        )}
        fit_logs.append(fit_record(task, axis, segment, "segment_quantiles", train_s, val_s, test_s,
                                   candidates["segment_quantiles"], 0))
        for name in ("lightgbm_shallow", "lightgbm_log"):
            started = time.monotonic()
            preds = fit_lightgbm(x, train_s, val_s.index.append(test_s.index), CONFIGS[name], threads)
            candidates[name] = preds[:len(val_s)], preds[len(val_s):]
            fit_logs.append(fit_record(task, axis, segment, name, train_s, val_s, test_s, candidates[name],
                                       time.monotonic() - started, parameters=json.dumps(CONFIGS[name])))
        chosen = pick(candidates, val_s)
        alternatives = {weight: blend(base_slice, candidates[chosen], weight) for weight in SEGMENT_WEIGHT_GRID}
        weight = pick(alternatives, val_s)
        original_loss = loss(val_s.target_value, base_slice[0])
        selected_loss = loss(val_s.target_value, alternatives[weight][0])
        gain = (original_loss - selected_loss) / original_loss if original_loss else 0.
        if gain < MIN_RELATIVE_GAIN:
            weight, selected_loss = 0., original_loss
        for i, mask in enumerate(masks):
            hard[i][mask] = candidates[chosen][i]
            weighted[i][mask] = alternatives[weight][i]
            empirical[i][mask] = candidates["segment_quantiles"][i]
        logs.append({**report, "status": "local_blend" if weight else "global_fallback_validation",
                     "expert": chosen, "weight": weight, "validation_global_pinball": original_loss,
                     "validation_blend_pinball": selected_loss})
    return {"hard": hard, "blend": weighted, "empirical": empirical}, logs, fit_logs


def combine_routes(val, test, base, mode, role, logs):
    weights = {(row["axis"], row["segment"]): row["weight"] for row in logs}
    result = []
    for i, data in enumerate((val, test)):
        mode_active = data.work_mode.map(lambda s: weights.get(("work_mode", s), 0.) > 0).to_numpy()
        role_active = data.profession_group.map(lambda s: weights.get(("profession_group", s), 0.) > 0).to_numpy()
        estimates = base[i].copy()
        estimates[mode_active] = mode[i][mode_active]
        estimates[role_active] = role[i][role_active]
        both = mode_active & role_active
        estimates[both] = .5 * (mode[i][both] + role[i][both])
        result.append(estimates)
    return tuple(result)


def aggregate_results(task, predictions, winner, train, val, test):
    rows = []
    scores = []
    for name, estimates in predictions.items():
        score_row = {"task": task, "candidate": name, "selected": name == winner, "train_median": train.target_value.median()}
        for split, data, pred in [("validation", val, estimates[0]), ("test", test, estimates[1])]:
            all_metrics = metrics(data.target_value, pred)
            score_row.update({f"{split}_{key}": all_metrics[key] for key in ("n", "mean_pinball", "mae", "coverage")})
            if split != "test":
                continue
            for axis in ("work_mode", "profession_group"):
                for segment, sliced in data.groupby(axis, sort=True):
                    mask = data.index.isin(sliced.index)
                    rows.append({"task": task, "candidate": name, "axis": axis, "segment": segment,
                                 **metrics(sliced.target_value, pred[mask])})
        scores.append(score_row)
    return scores, rows


def run_task(task, frame, x, old, automl, threads):
    train, val, test = split_rows(frame)
    alternatives, global_winner, records = fit_global(task, x, train, val, test, old, automl, threads)
    base = alternatives["global_selected"]
    route_logs = []
    for axis, label in [("work_mode", "mode"), ("profession_group", "profession")]:
        forecasts, route_log, fit_log = route_axis(task, x, train, val, test, base, axis, threads)
        alternatives.update({f"{label}_{name}": pred for name, pred in forecasts.items()})
        route_logs.extend(route_log)
        records.extend(fit_log)
    alternatives["combined_routes"] = combine_routes(
        val, test, base, alternatives["mode_blend"], alternatives["profession_blend"], route_logs,
    )
    selected = pick({name: alternatives[name] for name in
                     ["global_selected", "mode_blend", "profession_blend", "combined_routes"]}, val)
    scores, by_segment = aggregate_results(task, alternatives, selected, train, val, test)
    saved = test[[*KEYS, "task", "split", "split_group", "target_value", "work_mode", "profession_group"]].copy()
    for name in ("previous_tuned_catboost", "global_selected", "mode_blend", "profession_blend", "combined_routes", selected):
        prediction_matrix = alternatives[name][1]
        for i, q in enumerate(PREFIXES):
            saved[f"{name}_{q}"] = prediction_matrix[:, i]
    selection = {"global": global_winner, "selected": selected,
                 "paired_group_pinball_gain_95pct": group_gain(test.target_value, old[1],
                                                              alternatives[selected][1], test.split_group)}
    print(f"{task}: global={global_winner}, final={selected}, models={len(records)}", flush=True)
    return scores, by_segment, records, route_logs, saved, selection


AUTOML_MODELS = {
    "GBM": [
        {"num_leaves": 12, "min_data_in_leaf": 15, "learning_rate": .05, "num_boost_round": 450},
        {"num_leaves": 32, "min_data_in_leaf": 20, "learning_rate": .04, "num_boost_round": 600},
    ],
    "CAT": {"depth": 5, "iterations": 400, "learning_rate": .055},
    "RF": {"n_estimators": 250, "min_samples_leaf": 5},
    "XT": {"n_estimators": 250, "min_samples_leaf": 5},
}


def fit_autogluon(task, frame, x, cache, time_limit, threads):
    from autogluon.features.generators import IdentityFeatureGenerator
    from autogluon.tabular import TabularPredictor

    train, val, test = split_rows(frame)
    artifact = cache / f"{task}.joblib"
    if artifact.is_file():
        return pd.read_pickle(artifact)
    train_x, evaluation_x = categorical_frames(x, train, val.index.append(test.index))
    val_x = evaluation_x.loc[val.index].assign(target=val.target_value)
    path = cache / f"ag_{hashlib.sha256(task.encode()).hexdigest()[:8]}_{time.time_ns():x}"
    predictor = TabularPredictor(
        label="target", problem_type="quantile", eval_metric="pinball_loss", quantile_levels=ALPHAS,
        path=str(path), verbosity=2,
    )
    predictor.fit(
        train_data=train_x.assign(target=train.target_value), tuning_data=val_x, time_limit=time_limit,
        hyperparameters=AUTOML_MODELS, presets="medium", feature_generator=IdentityFeatureGenerator(),
        num_cpus=threads, num_gpus=0, num_bag_folds=0, num_stack_levels=0, dynamic_stacking=False,
        fit_weighted_ensemble=True, calibrate=False,
    )
    leaderboard = predictor.leaderboard(silent=True).set_index("model")
    models = {}
    for model in predictor.model_names():
        values = predictor.predict(evaluation_x, model=model)
        values = np.sort(np.maximum(values.loc[:, ALPHAS].to_numpy(), 0), axis=1)
        if not np.isfinite(values).all():
            raise ValueError(f"{task} / {model}: Nonfinite AutoGluon output")
        info = predictor.model_info(model)
        models[f"autogluon_{model}"] = {
            "predictions": (values[:len(val)], values[len(val):]),
            "seconds": float(leaderboard.loc[model, "fit_time_marginal"]),
            "parameters": json.dumps(info.get("hyperparameters", {}), default=str),
        }
    if not models:
        raise RuntimeError(f"No AutoGluon models finished for {task}")
    for failed in predictor.model_failures().to_dict("records"):
        models[f"autogluon_{failed['model']}"] = {"status": "failed", "parameters": json.dumps(failed, default=str)}
    with NamedTemporaryFile(dir=cache, suffix=".joblib", delete=False) as handle:
        pd.to_pickle(models, handle)
    Path(handle.name).replace(artifact)
    print(f"{task}: AutoGluon completed {', '.join(models)}", flush=True)
    return models


def run_experiment(output=OUTPUT, cache=CACHE, *, use_autogluon=True, time_limit=110,
                   workers=4, threads=2, model_paths=None):
    output, cache = Path(output).resolve(), Path(cache).resolve()
    if output.exists():
        raise FileExistsError(f"Experiment already exists: {output}")
    cache.mkdir(parents=True, exist_ok=True)
    offers, source, previous = load_inputs(SOURCE)
    offers = offers.join(segments(offers))
    inputs = {path.name: sha256(path) for path in (SOURCE, OFFERS, PREVIOUS, Path(__file__),
                                                   TUNED_BASELINE / "test_predictions.csv")}
    timings = {"autogluon_seconds_per_task": time_limit, "threads": threads}
    versions = {"python": platform.python_version(), "lightgbm": lgb.__version__, "xgboost": xgb.__version__,
                "pandas": pd.__version__, "numpy": np.__version__}
    if use_autogluon:
        from importlib.metadata import version
        versions["autogluon.tabular"] = version("autogluon.tabular")
    key = hashlib.sha256(json.dumps([inputs, timings, versions], sort_keys=True).encode()).hexdigest()[:16]
    auto_cache = cache / key
    auto_cache.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=threads):
        x = build_features(offers, source, cache)
        old = old_validation_and_test(offers, source, previous, cache, model_paths)
        grouped = {task: frame for task, frame in offers.groupby("task", sort=True)}
        ordered = sorted(grouped, key=lambda task: -len(grouped[task]))
        supported, skipped = {}, []
        for task in ordered:
            frame = grouped[task]
            train, val, test = split_rows(frame)
            if len(train) < MIN_TRAIN or train.split_group.nunique() < 3 or min(len(val), len(test)) < MIN_HOLDOUT:
                skipped.append({"task": task, "n_train": len(train), "n_validation": len(val), "n_test": len(test)})
            else:
                supported[task] = frame
        if set(supported) != set(old):
            raise ValueError("Frozen experiment must retain all tasks in the strong baseline")
        automl = {}
        if use_autogluon:
            for task, frame in supported.items():
                automl[task] = fit_autogluon(task, frame, x, auto_cache, time_limit, threads)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {task: pool.submit(run_task, task, frame, x, old[task], automl.get(task, {}), threads)
                       for task, frame in supported.items()}
            results = {task: future.result() for task, future in pending.items()}

    output.mkdir(parents=True)
    columns = ["experiment_table.csv", "metrics_by_segment.csv", "model_trials.csv", "routing_decisions.csv"]
    for column, filename in enumerate(columns):
        rows = [row for result in results.values() for row in result[column]]
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    pd.concat([result[4] for result in results.values()], ignore_index=True).to_csv(
        output / "test_predictions.csv", index=False,
    )
    card = {
        "experiment_id": output.name,
        "experiment_kind": "expanded_salary",
        "experiment_table": "experiment_table.csv",
        "change_summary": "Модели по режиму и профессии, LightGBM, XGBoost" + (" и AutoGluon" if use_autogluon else ""),
        "dataset": {"file_path": SOURCE.relative_to(ROOT).as_posix(), "file_sha256": inputs[SOURCE.name]},
        "input_sha256": inputs,
        "code_git_commit": None,
        "uncommitted_changes": True,
        "baseline": TUNED_BASELINE.relative_to(ROOT).as_posix(),
        "split": {"ids_file": OFFERS.relative_to(ROOT).as_posix(), "seed": 42,
                  "rule": "Frozen v2 employer groups and exact duplicate clusters"},
        "selection_metric": "Unscaled mean pinball over P25/P50/P75 on validation within each task",
        "routing_minimum": dict(zip(("n_train", "train_groups", "n_validation", "validation_groups"), SEGMENT_MINIMUM)),
        "routing_weight_grid": SEGMENT_WEIGHT_GRID,
        "routing_min_relative_validation_gain": MIN_RELATIVE_GAIN,
        "mode_priority": MODES,
        "profession_groups": PROFESSIONS,
        "features": list(x.columns),
        "mode_conflicts": int(offers.mode_conflict.sum()),
        "lightgbm_configs": CONFIGS,
        "xgboost_config": XGBOOST_CONFIG,
        "autogluon": {"enabled": use_autogluon, "hyperparameters": AUTOML_MODELS, "num_bag_folds": 0, "stack_levels": 0},
        "compute": timings,
        "versions": versions,
        "skipped": skipped,
        "tasks": {task: result[5] for task, result in results.items()},
    }
    (output / "experiment.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--skip-autogluon", action="store_true")
    parser.add_argument("--time-limit", type=int, default=110)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--e5-path")
    args = parser.parse_args()
    run_experiment(args.output, args.cache, use_autogluon=not args.skip_autogluon, time_limit=args.time_limit,
                   workers=args.workers, threads=args.threads, model_paths={"e5": args.e5_path} if args.e5_path else None)


if __name__ == "__main__":
    main()
