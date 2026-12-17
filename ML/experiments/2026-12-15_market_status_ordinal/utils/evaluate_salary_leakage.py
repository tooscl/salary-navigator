"""Audit salary leakage and compare AutoGluon designs on the frozen offer holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits

from ML.text_features.salary_leakage import amount_signals, audit_text
from utils.compare_salary_specialists import CATEGORIES, OUTPUT as PREVIOUS, segments, split_rows
from utils.tune_salary_expanded import ALPHAS, OFFERS, ROOT, SOURCE, group_gain, load_inputs, loss, metrics, sha256

OUTPUT = ROOT / "ML/experiments/2026-12-02_salary_leakage_automl"
CACHE = ROOT / "ML/.cache/salary_leakage"
AUDIT = ROOT / "ML/text_features/salary_leakage.py"
PRIOR_TEXT = ROOT / "ML/text_features/salary_tuning.py"
PREPARED = ROOT / "work/salary_leakage_input.pkl"
CORE = ("point__unknown", "point__shift")
KEYS = ["source", "id", "task", "split", "split_group"]
CARDS = [key for key in CATEGORIES if key != "tax_basis"]
QCOLS = ["p25", "p50", "p75"]
LIGHTGBM = {"num_leaves": 16, "min_data_in_leaf": 15, "learning_rate": .05, "num_boost_round": 400}
PORTFOLIO = {"GBM": LIGHTGBM, "RF": {"n_estimators": 250, "min_samples_leaf": 5},
             "XT": {"n_estimators": 250, "min_samples_leaf": 5}}
STUDIES = {
    "card_only": {"features": "card", "train": "all", "target": "raw", "bags": 0},
    "strict_conditions": {"features": "strict", "train": "all", "target": "raw", "bags": 0},
    "exclude_amounts": {"features": "strict", "train": "no_amounts", "target": "raw", "bags": 0},
    "matched_train_size": {"features": "strict", "train": "matched_size", "target": "raw", "bags": 0},
    "weight_no_amounts": {"features": "strict", "train": "weight_no_amounts", "target": "raw", "bags": 0},
    "replicate_no_amounts": {"features": "strict", "train": "replicate_no_amounts", "target": "raw", "bags": 0},
    "block_templates": {"features": "strict", "train": "unique_templates", "target": "raw", "bags": 0},
    "strict_log_target": {"features": "strict", "train": "all", "target": "log", "bags": 0},
    "employer_group_bagging": {"features": "strict", "train": "all", "target": "raw", "bags": 3},
}


def atomic_pickle(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pd.to_pickle(value, handle)
    Path(handle.name).replace(path)


def inputs(cache):
    offers, source, _ = load_inputs(SOURCE)
    keys = [sha256(path) for path in (SOURCE, OFFERS, AUDIT, PRIOR_TEXT)]
    key = hashlib.sha256("".join(keys).encode()).hexdigest()[:16]
    ready = cache / f"audit_{key}.pkl"
    if ready.is_file():
        audit, conditions = pd.read_pickle(ready)
    else:
        prepared = pd.read_pickle(PREPARED) if PREPARED.is_file() else None
        if prepared is not None and prepared[0] == keys[:3]:
            _, audit, conditions = prepared
        else:
            audit, conditions = audit_text(offers, source)
        atomic_pickle((audit, conditions), ready)

    x = offers.join(segments(offers))[CARDS].copy()
    marked = pd.DataFrame(index=x.index)
    for column in CARDS:
        flagged = {value for value in x[column].unique() if amount_signals(value)[0]}
        marked[column] = x[column].isin(flagged)
        x.loc[marked[column], column] = "__REDACTED__"
    audit = audit.assign(structured_amount_marked=marked.any(axis=1))
    return offers, audit, {"card": x, "strict": pd.concat([x, conditions], axis=1)}


def validation_parts(validation):
    if len(validation) < 70 or validation.split_group.nunique() < 30:
        return validation, validation.iloc[:0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=.36, random_state=91)
    tune, calibration = next(splitter.split(validation, groups=validation.split_group))
    return validation.iloc[tune], validation.iloc[calibration]


def reserve_train(train, audit, policy):
    info = audit.loc[train.index]
    if policy in ("all", "weight_no_amounts", "replicate_no_amounts"):
        return train
    no_amounts = ~info.raw_amount_detected
    if policy == "no_amounts":
        return train.loc[no_amounts]
    if policy == "matched_size":
        return train.sample(n=int(no_amounts.sum()), random_state=37).sort_index()
    if policy == "unique_templates":
        shared = info.template_seen_in_validation | info.template_seen_in_test
        return train.loc[~shared]
    raise ValueError(policy)


def fit_auto(x, train, tune, evaluation, settings, cache, key, time_limit, threads, sample_weight=None):
    from autogluon.features.generators import IdentityFeatureGenerator
    from autogluon.tabular import TabularPredictor

    saved = cache / f"{key}.pkl"
    if saved.is_file():
        return pd.read_pickle(saved)
    train_x = x.loc[train.index].copy()
    eval_x = x.loc[evaluation].copy()
    for col in CARDS:
        train_x[col] = train_x[col].astype("category")
        eval_x[col] = pd.Categorical(eval_x[col], categories=train_x[col].cat.categories)

    scale = float(train.target_value.median())
    train_y = train.target_value / scale
    tune_y = tune.target_value / scale
    if settings["target"] == "log":
        train_y, tune_y = np.log(train_y), np.log(tune_y)
    if settings["train"] == "replicate_no_amounts":
        repeat = np.repeat(np.arange(len(train)), sample_weight.astype(int))
        replicated_index = pd.RangeIndex(-len(repeat), 0)
        train_x = train_x.iloc[repeat].set_axis(replicated_index)
        train_y = train_y.iloc[repeat].set_axis(replicated_index)
        sample_weight = None

    groups_col = None
    hyperparameters = PORTFOLIO
    n_bags = settings["bags"]
    if n_bags:
        groups_col = "internal_employer_fold"
        groups = np.full(len(train), -1)
        for fold, (_, indices) in enumerate(GroupKFold(n_bags).split(train, groups=train.split_group)):
            groups[indices] = fold
        if (groups < 0).any() or pd.Series(groups).groupby(train.split_group.to_numpy()).nunique().gt(1).any():
            raise RuntimeError("Employer groups must stay intact within AutoGluon folds")
        train_x[groups_col] = groups
        hyperparameters = {"GBM": {**LIGHTGBM, "ag_args_ensemble": {"fold_fitting_strategy": "sequential_local"}}}

    path = cache / f"ag_{hashlib.sha256(key.encode()).hexdigest()[:8]}_{time.time_ns():x}"
    tuning_x = eval_x.loc[tune.index].assign(salary_target=tune_y)
    weight_col = None
    if sample_weight is not None:
        weight_col = "training_weight"
        train_x[weight_col] = sample_weight
        tuning_x[weight_col] = 1.
    predictor = TabularPredictor(
        label="salary_target", problem_type="quantile", eval_metric="pinball_loss", quantile_levels=ALPHAS,
        path=str(path), groups=groups_col, sample_weight=weight_col, weight_evaluation=False, verbosity=1,
    )
    started = time.monotonic()
    predictor.fit(
        train_x.assign(salary_target=train_y), tuning_data=tuning_x,
        presets="medium", hyperparameters=hyperparameters, feature_generator=IdentityFeatureGenerator(),
        num_cpus=threads, num_gpus=0, num_bag_folds=n_bags, num_bag_sets=1, num_stack_levels=0,
        use_bag_holdout=bool(n_bags), dynamic_stacking=False, calibrate=False, time_limit=time_limit,
    )
    fit_seconds = time.monotonic() - started
    leaderboard = predictor.leaderboard(silent=True).set_index("model")
    models = {}
    for name in predictor.model_names():
        values = predictor.predict(eval_x, model=name).loc[:, ALPHAS].to_numpy(dtype=float)
        if settings["target"] == "log":
            values = np.exp(values)
        predictions = np.sort(np.maximum(values * scale, 0), axis=1)
        if not np.isfinite(predictions).all():
            raise ValueError(f"{key} / {name}: Nonfinite prediction")
        models[name] = predictions, float(leaderboard.loc[name, "fit_time_marginal"])
    if not models:
        raise RuntimeError(f"No AutoGluon models fitted for {key}")
    result = models, fit_seconds
    atomic_pickle(result, saved)
    return result


def add_fit_metrics(values, tune, calibration, test):
    names = [("validation", tune, values[:len(tune)]),
             ("calibration", calibration, values[len(tune):len(tune) + len(calibration)]),
             ("test", test, values[len(tune) + len(calibration):])]
    row = {}
    for name, frame, pred in names:
        if len(frame):
            scores = metrics(frame.target_value, pred)
            row.update({f"{name}_{key}": scores[key]
                        for key in ("n", "mean_pinball", "mae", "median_absolute_error", "coverage", "mean_signed_width")})
    return row


def store_predictions(test, audit, task, candidates):
    row_tables, sliced = [], []
    signals = audit.loc[test.index]
    scopes = {
        "all": np.ones(len(test), dtype=bool),
        "no_amount_detected": ~signals.raw_amount_detected.to_numpy(),
        "amount_detected": signals.raw_amount_detected.to_numpy(),
        "unseen_template": ~(signals.template_seen_in_train | signals.template_seen_in_validation).to_numpy(),
        "template_seen_train_or_validation": (signals.template_seen_in_train | signals.template_seen_in_validation).to_numpy(),
    }
    for name, estimates in candidates.items():
        scores = test[[*KEYS, "target_value"]].copy()
        scores["candidate"] = name
        scores[QCOLS] = estimates
        row_tables.append(scores)
        for scope, mask in scopes.items():
            if mask.any():
                sliced.append({"task": task, "candidate": name, "scope": scope,
                               **metrics(test.target_value.to_numpy()[mask], estimates[mask])})
    return pd.concat(row_tables, ignore_index=True), sliced


def run_task(task, frame, audit, features, history, cache, time_limit, threads):
    train, validation, test = split_rows(frame)
    prior = history.loc[pd.MultiIndex.from_frame(test[KEYS])]
    if not np.allclose(prior.target_value, test.target_value):
        raise ValueError(f"Different historical test targets for {task}")
    old = prior[QCOLS].to_numpy()
    tune, calibration = validation_parts(validation)
    evaluation = tune.index.append(calibration.index).append(test.index)
    n_before_test = len(tune) + len(calibration)

    rows, fits = [], []
    candidates = {"previous_selected": old}
    selections = {}
    best_settings = {}
    with threadpool_limits(limits=threads):
        for study, settings in STUDIES.items():
            if task not in CORE and study not in ("card_only", "strict_conditions", "exclude_amounts"):
                continue
            training = reserve_train(train, audit, settings["train"])
            recipe = {"task": task, "candidate": study, "n_train": len(training),
                      "train_groups": training.split_group.nunique(), "original_train_n": len(train),
                      "n_train_with_amount": int(audit.loc[training.index, "raw_amount_detected"].sum()),
                      "settings": json.dumps(settings)}
            if len(training) < 25 or training.split_group.nunique() < 8:
                rows.append({**recipe, "status": "insufficient_train_support"})
                continue
            sample_weight = None
            if settings["train"] in ("weight_no_amounts", "replicate_no_amounts"):
                sample_weight = np.where(audit.loc[training.index, "raw_amount_detected"], 1., 3.)
                recipe["weight_when_no_amount_detected"] = 3.
                if settings["train"] == "replicate_no_amounts":
                    recipe["n_fit_rows_including_replications"] = int(sample_weight.sum())
            models, seconds = fit_auto(features[settings["features"]], training, tune, evaluation, settings,
                                       cache, f"{task}__{study}", time_limit, threads, sample_weight)
            winner = min(models, key=lambda key: loss(tune.target_value, models[key][0][:len(tune)]))
            for name, (values, elapsed) in models.items():
                scores = add_fit_metrics(values, tune, calibration, test)
                fits.append({**recipe, "model": name, "selected_in_run": name == winner,
                             "fit_seconds": elapsed, **scores})
                if name == winner:
                    rows.append({**recipe, "status": "evaluated", "model": name, "fit_seconds": seconds, **scores})
            selected = models[winner][0]
            selections[study] = selected
            best_settings[study] = recipe
            candidates[study] = selected[n_before_test:]
            print(f"{task}: {study} -> {winner}, train={len(training)}", flush=True)

    selected_study = min(selections, key=lambda study: loss(tune.target_value, selections[study][:len(tune)]))
    winner = selections[selected_study]
    for row in rows:
        row["selected"] = row["candidate"] == selected_study
    clean_tune = ~audit.loc[tune.index, "raw_amount_detected"].to_numpy()
    if task in CORE and clean_tune.sum() >= 20 and tune.loc[clean_tune, "split_group"].nunique() >= 12:
        clean_winner = min(selections, key=lambda method: loss(
            tune.target_value.to_numpy()[clean_tune], selections[method][:len(tune)][clean_tune],
        ))
        clean_selected = selections[clean_winner]
        candidates["selected_for_no_amounts"] = clean_selected[n_before_test:]
        rows.append({**best_settings[clean_winner], "candidate": "selected_for_no_amounts", "status": "evaluated",
                     "model": clean_winner, "fit_seconds": 0., "selected": False,
                     "n_validation_without_amount": int(clean_tune.sum()),
                     **add_fit_metrics(clean_selected, tune, calibration, test)})
    if len(calibration):
        holdout = winner[len(tune):n_before_test]
        y = calibration.target_value.to_numpy()
        cqr_scores = np.maximum(holdout[:, 0] - y, y - holdout[:, 2])
        rank = min(len(y), math.ceil((len(y) + 1) * .5))
        radius = max(0., float(np.partition(cqr_scores, rank - 1)[rank - 1]))
        for name, offset in {
            "calibrated_residual_quantiles": np.quantile(y[:, None] - holdout, ALPHAS, axis=0).diagonal(),
            "calibrated_symmetric_interval": np.array([-radius, 0, radius]),
        }.items():
            calibrated = np.sort(np.maximum(winner + offset, 0), axis=1)
            candidates[name] = calibrated[n_before_test:]
            rows.append({**best_settings[selected_study], "candidate": name, "status": "evaluated",
                         "model": selected_study, "fit_seconds": 0., "selected": False,
                         "calibration_offset": json.dumps(offset.tolist()),
                         **add_fit_metrics(calibrated, tune, calibration, test)})

    old_scores = metrics(test.target_value, old)
    rows.append({"task": task, "candidate": "previous_selected", "status": "historical_test",
                 "selected": False, **{f"test_{key}": old_scores[key] for key in
                                       ("n", "mean_pinball", "mae", "median_absolute_error", "coverage", "mean_signed_width")}})
    test_table, slices = store_predictions(test, audit, task, candidates)
    details = {
        "selected_autogluon": selected_study,
        "n_tuning": len(tune),
        "n_calibration": len(calibration),
        "calibration_group_count": calibration.split_group.nunique(),
        "paired_relative_test_pinball_gain_95pct": group_gain(
            test.target_value, old, winner[n_before_test:], test.split_group,
        ),
    }
    return rows, fits, test_table, slices, details


def historical_test(offers):
    results = pd.read_csv(PREVIOUS / "test_predictions.csv", dtype={col: str for col in ("source", "id")})
    manifest = json.loads((PREVIOUS / "experiment.json").read_text(encoding="utf-8"))
    for task, details in manifest["tasks"].items():
        mask = results.task.eq(task)
        name = details["selected"]
        results.loc[mask, QCOLS] = results.loc[mask, [f"{name}_{q.upper()}" for q in QCOLS]].to_numpy()
    expected = offers.loc[offers.split.eq("test") & offers.task.isin(manifest["tasks"])]
    if len(results) != len(expected) or results.duplicated(KEYS).any() or results[QCOLS].isna().any().any():
        raise ValueError("Invalid historical benchmark coverage")
    return results.set_index(KEYS), manifest


def summarize_audit(offers, audit):
    columns = ["raw_amount_detected", "raw_offer_match", "previous_conditions_amount_detected",
               "previous_conditions_offer_match", "structured_amount_marked"]
    table = offers[KEYS].join(audit)
    duplicates = []
    for split in ("train", "validation", "test"):
        row_mask = table.split.eq(split)
        matching = [f"template_seen_in_{target}" for target in ("train", "validation", "test") if target != split]
        duplicates.append(table.loc[row_mask, matching].any(axis=1))
    table["template_seen_in_other_split"] = pd.concat(duplicates).reindex(table.index)
    aggregates = table.groupby(["task", "split"], sort=True)[[*columns, "template_seen_in_other_split"]].sum()
    aggregates["n"] = table.groupby(["task", "split"]).size()
    return table.drop(columns="template_key"), aggregates.reset_index()


def run_experiment(output=OUTPUT, cache=CACHE, *, workers=3, threads=2, time_limit=65):
    from importlib.metadata import version

    output, cache = Path(output).resolve(), Path(cache).resolve()
    if output.exists():
        raise FileExistsError(f"Experiment already exists: {output}")
    cache.mkdir(parents=True, exist_ok=True)
    offers, audit, features = inputs(cache)
    if offers.groupby("split_group").split.nunique().gt(1).any():
        raise ValueError("Frozen employer groups cross split boundaries")
    history, previous_manifest = historical_test(offers)
    tasks = previous_manifest["tasks"]
    verified = [SOURCE, OFFERS, AUDIT, PRIOR_TEXT, Path(__file__), PREVIOUS / "test_predictions.csv",
                PREVIOUS / "experiment_table.csv"]
    file_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in verified}
    computing = {"threads_per_fit": threads, "time_limit_per_fit": time_limit, "autogluon": version("autogluon.tabular")}
    key = hashlib.sha256(json.dumps([file_hashes, computing], sort_keys=True).encode()).hexdigest()[:16]
    model_cache = cache / key
    model_cache.mkdir(parents=True, exist_ok=True)

    old_auto = pd.read_csv(PREVIOUS / "experiment_table.csv").query("candidate == 'autogluon_selected'")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {task: pool.submit(run_task, task, offers.loc[offers.task.eq(task)], audit, features, history,
                                  model_cache, time_limit, threads) for task in tasks}
        results = {task: job.result() for task, job in jobs.items()}
    experiment_rows = [row for result in results.values() for row in result[0]]
    for _, row in old_auto.iterrows():
        experiment_rows.append({"task": row.task, "candidate": "previous_autogluon", "status": "historical_test",
                                "selected": False, **{key: row[key] for key in ("test_n", "test_mean_pinball",
                                                                               "test_mae", "test_coverage")}})
    audit_rows, audit_table = summarize_audit(offers, audit)
    output.mkdir(parents=True)
    pd.DataFrame(experiment_rows).to_csv(output / "experiment_table.csv", index=False)
    pd.DataFrame([row for result in results.values() for row in result[1]]).to_csv(output / "model_trials.csv", index=False)
    pd.concat([result[2] for result in results.values()], ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame([row for result in results.values() for row in result[3]]).to_csv(output / "holdout_slices.csv", index=False)
    audit_table.to_csv(output / "leakage_audit.csv", index=False)
    audit_rows.to_csv(output / "audit_flags.csv", index=False)
    manifest = {
        "experiment_id": output.name,
        "experiment_kind": "expanded_salary",
        "experiment_table": "experiment_table.csv",
        "change_summary": "Аудит утечки, AutoGluon без зарплатных полей, групповой бэггинг и калибровка",
        "input_sha256": file_hashes,
        "code_git_commit": None,
        "uncommitted_changes": True,
        "data": {"input": SOURCE.relative_to(ROOT).as_posix(), "frozen_split": OFFERS.relative_to(ROOT).as_posix(),
                 "previous_test": PREVIOUS.relative_to(ROOT).as_posix()},
        "prior_risks": ["Raw jobs with detectable salary amounts were not excluded from train",
                        "tax_basis was parsed from the structured salary field",
                        "Post-redaction exact templates are shared across original splits"],
        "new_features": {name: list(frame.columns) for name, frame in features.items()},
        "filter": "Raw title and description detector using local currency/amount context without targets",
        "audit_match": "1% match to observed target or bound, with monetary context or amount >= 1000",
        "template": "SHA-256 of casefolded word sequence of old-redacted title/body, with all digits discarded",
        "studies": STUDIES,
        "portfolio": PORTFOLIO,
        "calibration": {"group_parts_from": "frozen validation", "test_fraction": .36, "seed": 91,
                        "methods": ["per-quantile residual shift", "split conformalized quantile expansion"]},
        "compute": computing,
        "tasks": {task: result[4] for task, result in results.items()},
    }
    (output / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--time-limit", type=int, default=65)
    args = parser.parse_args()
    run_experiment(args.output, args.cache, workers=args.workers, threads=args.threads, time_limit=args.time_limit)


if __name__ == "__main__":
    main()
