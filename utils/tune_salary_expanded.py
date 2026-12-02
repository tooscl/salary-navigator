"""Tune CatBoost offer quantiles on the frozen expanded v2 employer split."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import catboost
import numpy as np
import optuna
import pandas as pd
import sklearn
from catboost import CatBoostRegressor, Pool
from threadpoolctl import threadpool_limits

from ML.text_features.salary_tuning import BLOCKS, ENCODERS, build_text_blocks
from utils.salary_expanded import ALPHAS, FEATURES, MIN_HOLDOUT, MIN_TRAIN, score

ROOT = Path(__file__).resolve().parents[1]
OFFERS = ROOT / "Data/derived/salary_expanded_v2/numeric_offers.csv"
PREVIOUS = ROOT / "ML/experiments/salary_expanded_v2/predictions.csv"
SOURCE = ROOT / "work/salary_tuning_source.csv"
SOURCE_REVISION = "a84131cba"
SOURCE_SHA256 = "3c4da5e2aa2fdb7848e5eb6168df4217a1536db78381b7312b94e8554bc36f23"
CACHE = ROOT / "ML/.cache/salary_tuning"
EXPERIMENT = ROOT / "ML/experiments/2026-12-02_salary_catboost_text"
KEYS = ["source", "id"]
QUANTILES = [25, 50, 75]
LOSS = "MultiQuantile:alpha=0.25,0.5,0.75"
SEED = 42


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def load_inputs(source_path):
    if not source_path.exists() and source_path == SOURCE:
        content = subprocess.check_output(
            ["git", "show", f"{SOURCE_REVISION}:Data/dataset/vacancies.csv"], cwd=ROOT,
        )
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(content)
    if sha256(source_path) != SOURCE_SHA256:
        raise ValueError(f"Expected the exact CSV from {SOURCE_REVISION} (SHA-256 {SOURCE_SHA256})")
    offers = pd.read_csv(OFFERS, dtype={key: str for key in KEYS}, keep_default_na=False, low_memory=False)
    source = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    previous = pd.read_csv(PREVIOUS, dtype={key: str for key in KEYS}).set_index(KEYS)
    if offers.duplicated(KEYS).any() or offers.groupby("split_group").split.nunique().max() != 1:
        raise ValueError("Frozen offers must have unique IDs and disjoint employer groups")
    return offers, source, previous


def loss(y, predictions):
    residual = np.asarray(y)[:, None] - predictions
    alpha = np.asarray(ALPHAS)
    return float(np.maximum(residual * alpha, residual * (alpha - 1)).mean())


def metrics(y, predictions):
    return score(y, dict(zip(ALPHAS, predictions.T)))


def suggestion(trial, allow_bounded, small):
    grow_policy = trial.suggest_categorical("grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"])
    params = {
        "target": trial.suggest_categorical("target", ["raw", "log"]),
        "grow_policy": grow_policy,
        "depth": trial.suggest_int("depth", 2 if small else 3, 8 if not small and grow_policy == "SymmetricTree" else 5),
        "learning_rate": trial.suggest_float("learning_rate", .025, .24, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", .1, 25, log=True),
        "random_strength": trial.suggest_float("random_strength", .03, 6, log=True),
        "rsm": trial.suggest_float("rsm", .55, 1),
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128]),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 8, 24]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "No"]),
    }
    if allow_bounded:
        params["train_policy"] = trial.suggest_categorical("train_policy", ["all", "bounded"])
    if params["grow_policy"] != "SymmetricTree":
        params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 3, 30, log=True)
    if params["grow_policy"] == "Lossguide":
        params["max_leaves"] = trial.suggest_categorical("max_leaves", [15, 31])
    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 3)
    if params["bootstrap_type"] == "Bernoulli":
        params["subsample"] = trial.suggest_float("subsample", .55, .95)
    return params


def train_model(x, train, params, iterations, threads):
    model_params = params.copy()
    target = model_params.pop("target")
    if model_params.pop("train_policy", "all") == "bounded":
        train = train[~train.wide_range]
    scale = float(train.target_value.median())
    normalized = train.target_value.to_numpy() / scale
    labels = np.log(normalized) if target == "log" else normalized
    model = CatBoostRegressor(
        loss_function=LOSS, iterations=iterations, random_seed=SEED, thread_count=threads,
        verbose=False, allow_writing_files=False, **model_params,
    )
    model.fit(Pool(x.loc[train.index], labels, cat_features=FEATURES))
    return model, target, scale


def prediction(model, holdout, threads, trees=0):
    estimator, target, scale = model
    preds = estimator.predict(holdout, ntree_end=trees, thread_count=threads)
    if target == "log":
        preds = np.exp(preds)
    return np.sort(np.maximum(preds * scale, 0), axis=1)


def search_block(x, train, validation, name, budget, threads, cache):
    filename = cache / f"{train.task.iloc[0]}__{name}.npz"
    if filename.exists():
        with np.load(filename) as saved:
            trials = json.loads(saved["trials"].item())
            predictions = saved["predictions"]
        if len(trials) == budget and predictions.shape == (budget, len(validation), len(ALPHAS)):
            return trials, predictions

    allow_bounded = train.target_kind.iloc[0] == "point" and (~train.wide_range).sum() >= MIN_TRAIN
    screening = (24, 55, 96) if len(train) < 150 else (32, 72, 128)
    promotion = (140, 220) if len(train) < 150 else (200, 320, 520)
    holdout = Pool(x.loc[validation.index], cat_features=FEATURES)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10))
    study.enqueue_trial(dict(
        target="raw", grow_policy="SymmetricTree", depth=4, learning_rate=.10, l2_leaf_reg=3.0,
        random_strength=.7, rsm=.85, border_count=64, one_hot_max_size=8, bootstrap_type="No",
    ))
    trials, estimates = [], []

    def evaluate(params, checkpoints):
        started = time.monotonic()
        fitted = train_model(x, train, params, checkpoints[-1], threads)
        scores = []
        for trees in checkpoints:
            pred = prediction(fitted, holdout, threads, trees=trees)
            scores.append((loss(validation.target_value, pred), trees, pred))
        value, iterations, pred = min(scores, key=lambda row: row[0])
        return value, iterations, pred, time.monotonic() - started

    def objective(trial):
        params = suggestion(trial, allow_bounded, len(train) < 150)
        value, iterations, pred, seconds = evaluate(params, screening)
        trials.append({"block": name, "trial": trial.number, "params": params, "iterations": iterations,
                       "validation_pinball": value, "seconds": seconds})
        estimates.append(pred)
        if (trial.number + 1) % 10 == 0:
            print(f"{train.task.iloc[0]} {name} {trial.number + 1}/{budget}", flush=True)
        return value

    study.optimize(objective, n_trials=budget)
    for index in sorted(range(len(trials)), key=lambda index: trials[index]["validation_pinball"])[:3]:
        record = trials[index]
        value, iterations, pred, seconds = evaluate(record["params"], promotion)
        record["seconds"] += seconds
        if value < record["validation_pinball"]:
            record.update(iterations=iterations, validation_pinball=value)
            estimates[index] = pred
    estimates = np.asarray(estimates)
    with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, trials=json.dumps(trials), predictions=estimates)
    Path(temporary.name).replace(filename)
    return trials, estimates


def previous_predictions(previous, frame):
    index = pd.MultiIndex.from_frame(frame[KEYS])
    matched = previous.loc[index]
    if (not np.allclose(matched.target_value, frame.target_value) or
            not matched.split.eq(frame.split.to_numpy()).all() or
            not matched.task.eq(frame.task.to_numpy()).all() or
            not matched.split_group.eq(frame.split_group.to_numpy()).all()):
        raise ValueError("Baseline predictions do not match frozen holdout")
    return {name: matched[[f"{name}_p{q}" for q in QUANTILES]].to_numpy()
            for name in ("pred", "baseline", "recommended")}


def group_gain(y, old, new, groups):
    def row_loss(pred):
        error = np.asarray(y)[:, None] - pred
        alpha = np.asarray(ALPHAS)
        return np.maximum(error * alpha, error * (alpha - 1)).mean(axis=1)

    paired = pd.DataFrame({"old": row_loss(old), "new": row_loss(new), "group": groups.to_numpy()})
    sums = paired.groupby("group")[["old", "new"]].sum().to_numpy()
    rng = np.random.default_rng(SEED)
    samples = sums[rng.integers(len(sums), size=(1200, len(sums)))].sum(axis=1)
    samples = samples[samples[:, 0] > 0]
    return np.quantile(1 - samples[:, 1] / samples[:, 0], [.025, .975]).tolist()


def run_task(frame, features, previous, cache, structured_trials, text_trials, threads):
    task = frame.task.iloc[0]
    train, val, test = (frame[frame.split.eq(split)] for split in ("train", "validation", "test"))
    if len(train) < MIN_TRAIN or train.split_group.nunique() < 3 or min(len(val), len(test)) < MIN_HOLDOUT:
        return None

    old_val, old_test = (previous_predictions(previous, holdout) for holdout in (val, test))
    recipes = {"v2_recommended": (old_val["recommended"], {})}
    ranked_blocks, all_trials = [], []
    model_specs = {}
    for name, x in features.items():
        requested = structured_trials if name == "structured" else text_trials
        budget = requested if task in ("point__shift", "point__unknown") else max(6, int(requested * .62))
        if len(train) < 150:
            budget = min(budget, 12 if name == "structured" else 6)
        trials, predictions = search_block(x, train, val, name, budget, threads, cache)
        all_trials.extend(trials)
        top = sorted(range(len(trials)), key=lambda index: trials[index]["validation_pinball"])[:4]
        for index in top:
            model_specs[(name, index)] = trials[index]
        best = top[0]
        recipes[name] = predictions[best], {(name, best): 1.0}
        recipes[name + "_ensemble"] = predictions[top].mean(axis=0), {
            (name, index): 1.0 / len(top) for index in top
        }
        ranked_blocks.append(min((name, name + "_ensemble"), key=lambda key: loss(val.target_value, recipes[key][0])))

    ranked_blocks.sort(key=lambda key: loss(val.target_value, recipes[key][0]))
    if len(ranked_blocks) > 1:
        first, second = (recipes[key] for key in ranked_blocks[:2])
        weights = {model_id: weight / 2 for _, members in (first, second) for model_id, weight in members.items()}
        recipes["across_blocks"] = (first[0] + second[0]) / 2, weights
    best_model = min((name for name in recipes if name != "v2_recommended"),
                     key=lambda key: loss(val.target_value, recipes[key][0]))
    best_val, best_weights = recipes[best_model]
    recipes["blend_with_v2"] = (.75 * best_val + .25 * old_val["recommended"],
                                {model_id: .75 * weight for model_id, weight in best_weights.items()})
    chosen = min(recipes, key=lambda key: loss(val.target_value, recipes[key][0]))
    val_prediction, chosen_weights = recipes[chosen]
    test_prediction = (1 - sum(chosen_weights.values())) * old_test["recommended"]
    for model_id, weight in chosen_weights.items():
        block, _ = model_id
        trial = model_specs[model_id]
        fitted = train_model(features[block], train, trial["params"], trial["iterations"], threads)
        test_prediction += weight * prediction(fitted, Pool(features[block].loc[test.index], cat_features=FEATURES), threads)

    rows = []
    for split, holdout, selected, old in [("validation", val, val_prediction, old_val),
                                            ("test", test, test_prediction, old_test)]:
        strict = (holdout.tax_basis.eq("net") & holdout.known_segment & ~holdout.wide_range &
                  ~holdout["График"].isin(["Вахта", "__MISSING__"])).to_numpy()
        estimators = {"selected": selected, **{f"v2_{key}": values for key, values in old.items()}}
        for estimator, estimates in estimators.items():
            for scope, mask in [("all", np.ones(len(holdout), dtype=bool)), ("common_strict", strict)]:
                if mask.any():
                    rows.append({"task": task, "split": split, "scope": scope, "estimator": estimator,
                                 **metrics(holdout.target_value.to_numpy()[mask], estimates[mask])})

    ablation = [{"task": task, "candidate": name, "selected": name == chosen, **metrics(val.target_value, pred)}
                for name, (pred, _) in recipes.items()]
    saved = test[[*KEYS, "task", "split", "split_group", "target_value"]].copy()
    for index, q in enumerate(QUANTILES):
        saved[f"selected_p{q}"] = test_prediction[:, index]
        saved[f"v2_p{q}"] = old_test["recommended"][:, index]
    details = {
        "selected": chosen,
        "models": [{**model_specs[model_id], "weight": weight} for model_id, weight in chosen_weights.items()],
        "v2_weight": 1 - sum(chosen_weights.values()),
        "test_group_bootstrap_relative_pinball_gain_95pct": group_gain(
            test.target_value, old_test["recommended"], test_prediction, test.split_group),
    }
    print(f"{task}: {len(all_trials)} trials, selected {chosen}", flush=True)
    return rows, ablation, saved, details, [{"task": task, **trial} for trial in all_trials]


def run_experiment(source_path=SOURCE, output=EXPERIMENT, cache=CACHE, *, blocks=BLOCKS,
                   structured_trials=60, text_trials=20, workers=4, threads=2, model_paths=None):
    source_path, output, cache = (Path(path).resolve() for path in (source_path, output, cache))
    if output.exists():
        raise FileExistsError(f"Experiment output already exists: {output}")
    offers, source, previous = load_inputs(source_path)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    model_paths = model_paths or {}
    inputs = {path.name: sha256(path) for path in (source_path, OFFERS, PREVIOUS)}
    settings = {"structured_trials": structured_trials, "text_trials": text_trials,
                "model_paths": model_paths, "split_seed": SEED}
    for module in (Path(__file__), ROOT / "ML/text_features/salary_tuning.py",
                   ROOT / "ML/text_features/embeddings.py", ROOT / "ML/text_features/conditions.py",
                   ROOT / "ML/text_features/redaction.py"):
        inputs[module.name] = sha256(module)
    search_settings = {key: value for key, value in settings.items() if key != "model_paths"}
    fingerprint = hashlib.sha256(json.dumps([inputs, search_settings], sort_keys=True).encode()).hexdigest()[:16]
    trials_cache = cache / fingerprint
    trials_cache.mkdir(parents=True, exist_ok=True)
    features = {"structured": offers[FEATURES]}
    requested_text = set(blocks) - {"structured"}
    with threadpool_limits(limits=2):
        if requested_text:
            extra, _ = build_text_blocks(offers, source, requested_text, cache / "embeddings", model_paths=model_paths)
            features.update({name: pd.concat([offers[FEATURES], extra[name]], axis=1)
                             for name in BLOCKS if name in extra})
        grouped = {task: frame for task, frame in offers.groupby("task", sort=True)}
        ordered_tasks = sorted(grouped, key=lambda task: -len(grouped[task]))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {task: pool.submit(run_task, grouped[task], features, previous, trials_cache,
                                         structured_trials, text_trials, threads) for task in ordered_tasks}
            results = {task: future.result() for task, future in futures.items()}

    summary = {
        "experiment_id": output.name,
        "status": "executed",
        "dataset": {"file_path": (source_path.relative_to(ROOT) if source_path.is_relative_to(ROOT)
                                  else source_path).as_posix(), "file_sha256": inputs[source_path.name],
                    "git_blob": f"{SOURCE_REVISION}:Data/dataset/vacancies.csv"},
        "code_git_commit": None,
        "uncommitted_changes": True,
        "features": {name: list(frame.columns) for name, frame in features.items()},
        "input_sha256": inputs,
        "preprocessing_version": "expanded_v2_frozen_groups_salary_redaction_v1",
        "split": {"rule": "Frozen v2 employer/duplicate groups", "seed": SEED,
                  "ids_file": "Data/derived/salary_expanded_v2/numeric_offers.csv"},
        "parameters": {**settings, "loss": LOSS, "encoders": {name: ENCODERS[name] for name in ENCODERS
                                                              if name in features or "hybrid" in features}},
        "versions": {"catboost": catboost.__version__, "sklearn": sklearn.__version__, "optuna": optuna.__version__,
                     "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "model_path": None,
        "unsupported_tasks": [],
        "tasks": {},
    }
    metric_rows, ablation_rows, predictions, trial_rows = [], [], [], []
    for task, result in results.items():
        if result is None:
            summary["unsupported_tasks"].append(task)
            continue
        task_metrics, ablations, prediction_table, details, trials = result
        summary["tasks"][task] = details
        metric_rows.extend(task_metrics)
        ablation_rows.extend(ablations)
        predictions.append(prediction_table)
        trial_rows.extend(trials)

    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metric_rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(output / "validation_ablation.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    with (output / "trials.jsonl").open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(trial) + "\n" for trial in trial_rows)
    summary["metrics"] = {"scores": "metrics.csv", "validation_ablation": "validation_ablation.csv",
                          "test_predictions": "test_predictions.csv", "trials": "trials.jsonl"}
    (output / "experiment.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=EXPERIMENT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=BLOCKS)
    parser.add_argument("--structured-trials", type=int, default=60)
    parser.add_argument("--text-trials", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--e5-path")
    args = parser.parse_args()
    run_experiment(args.source, args.output, args.cache, blocks=args.blocks,
                   structured_trials=args.structured_trials, text_trials=args.text_trials,
                   workers=args.workers, threads=args.threads, model_paths={"e5": args.e5_path} if args.e5_path else None)


if __name__ == "__main__":
    main()
