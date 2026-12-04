"""Refit the archived hourly recipe and replay the recorded hours endpoints."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import time
from types import SimpleNamespace

import cloudpickle
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from utils.benchmark_hourly_reliability import Journal, auto_portfolio, safe_prediction
from utils.benchmark_hourly_salary import cat_predict, fit_cat, make_features
from utils.benchmark_month_hour_hybrid import QCOLS, blind, dump, load_rows, parts, read, sha
from utils.month_hour_features import OUTPUT, ROOT, SEED, WORK, load_embeddings
from utils.month_hour_models import FIXED, calibration
from utils.month_hour_models import fit_cat as fit_monthly_cat
from utils.prepare_hourly_reliability import SHIFT_ORIGINS
from utils.summarize_month_hour_hybrid import KEY, populations, score


ARCHIVE = ROOT / "ML/experiments/2026-12-02_salary_hourly_reliability/portfolio_lock.json"


def archived_fit(choice, features, train, tune, threads, path, journal):
    settings, family = choice["parameters"], choice["family"]
    if family == "Blend":
        members = [archived_fit(child, features, train, tune, threads, path, journal)
                   for child in settings["members"]]
        return lambda rows: sum(weight * pred(rows) for weight, pred in zip(settings["weights"], members))
    if family == "Shift route":
        shift = archived_fit(settings["shift"], features, train.loc[train.origin.isin(SHIFT_ORIGINS)],
                             tune.loc[tune.origin.isin(SHIFT_ORIGINS)], threads, path, journal)
        direct = archived_fit(settings["fallback"], features, train, tune, threads, path, journal)

        def predict(rows):
            output = direct(rows).copy()
            mask = rows.independent_hours.gt(0).to_numpy()
            subset = rows.iloc[mask].assign(hours=rows.iloc[mask].independent_hours)
            mix = settings["shift_weight"]
            if mask.any():
                output[mask] = (1 - mix) * output[mask] + mix * shift(subset)
            return output

        return predict
    block, mode = settings["block"], settings["mode"]
    x = features[block]
    if family == "CatBoost":
        bundle = fit_cat(x, train, settings["catboost"], threads, mode)
        return lambda rows: cat_predict(bundle, x, rows, mode)
    if family != "AutoGluon":
        raise ValueError(f"Unsupported archival component {family}")
    alternatives = auto_portfolio(journal, x, train, tune, path / f"ag_{settings['target']}", threads,
                                  mode, settings["target"], block)
    predictors = {fit.params["autogluon_model"]: fit.predict for fit in alternatives}
    weights = settings.get("ensemble_weights") or {settings["autogluon_model"]: 1.}
    if not set(weights) <= set(predictors):
        raise ValueError(f"Archived AutoGluon members missing: {set(weights) - set(predictors)}")
    return lambda rows: sum(weight * predictors[name](rows) for name, weight in weights.items())


def refit_archive(output, cache, work, threads):
    config = json.loads(ARCHIVE.read_text(encoding="utf-8"))["decisions"]
    hourly = load_rows(output / "hourly.csv")
    hourly = hourly.loc[hourly.kind.eq("point")].copy()
    split = read(output / "split_ids.csv")
    ids = pd.Index(hourly.vacancy.unique())
    text = pd.read_parquet(cache / "text.parquet").loc[ids, "text"]
    cards = pd.read_parquet(cache / "cards.parquet").loc[ids]
    conditions = pd.read_parquet(cache / "conditions.parquet").loc[ids]
    embeddings = load_embeddings(text, cache)
    frames, timings = [], []
    with threadpool_limits(limits=threads):
        for item in config:
            fold = item["fold"]
            roles = split.loc[split.fold.eq(fold)].set_index("group").split
            train, tune, _, test = parts(hourly, roles)
            train, tune = train.loc[train.employer.ne("")], tune.loc[tune.employer.ne("")]
            path = work / f"archive_refit_{fold}"
            path.mkdir(parents=True, exist_ok=True)
            journal = Journal(path / "autogluon_trials.csv", fold)
            journal.track, journal.kind = "hourly", "point"
            start, cpu = time.perf_counter(), time.process_time()
            features = make_features(cards, conditions, text, embeddings, train, hourly)
            predictor = archived_fit(item["choice"], features, train, tune, threads, path, journal)
            timings.append({"fold": fold, "model": item["choice"]["name"],
                            "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu,
                            "train_vacancies": int(train.vacancy.nunique()), "tune_vacancies": int(tune.vacancy.nunique())})
            blind = test.drop(columns=["target_value", "amount_original", "hourly_low", "hourly_high"])
            values = safe_prediction(predictor(blind), len(test))
            rows = test.assign(track="hourly", model="archived_hourly_refit", fold=fold,
                               route=np.where(test.independent_hours.gt(0), "shift_divide", "direct_hour_fallback"))
            rows[list(QCOLS)] = values
            frames.append(rows)
            print(f"Archived hourly recipe refit for fold {fold}", flush=True)
    name = output / "archived_hourly_oof.csv.gz"
    pd.concat(frames, ignore_index=True).to_csv(name, compression={"method": "gzip", "mtime": 0},
                                               index=False, lineterminator="\n")
    pd.DataFrame(timings).to_csv(output / "archived_hourly_refit_time.csv", index=False, lineterminator="\n")
    dump(output / "archived_hourly_refit.json", {"archive_lock_sha256": sha(ARCHIVE), "forecast_sha256": sha(name),
         "old_weights_frozen": True, "new_training_groups": True,
         "scope": "historical architecture diagnostic, with models refit on the new grouped development split",
         "folds": timings})


def hours_endpoints(output, work):
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    work = work or ROOT / manifest["local_packages"]
    pair = load_rows(output / "paired.csv").set_index(KEY)
    frames = []
    for item in manifest["folds"]:
        fold = item["fold"]
        path = work / f"fold_{fold}/frozen_models.pkl"
        if sha(path) != item["files"]["frozen_models.pkl"]:
            raise ValueError(f"Invalid package for endpoint replay at fold {fold}")
        with path.open("rb") as file:
            bundle = cloudpickle.load(file)
        for track in ("paired_hour", "paired_month"):
            view = bundle["tracks"][track]
            observed = view["blind"]
            ranged = observed.loc[observed.hours_low.lt(observed.hours_high)]
            actual = pair.loc[pd.MultiIndex.from_frame(ranged[KEY])].target_value.to_numpy()
            for name, column in (("minimum_hours", "hours_low"), ("midpoint", "hours"), ("maximum_hours", "hours_high")):
                scenarios = ranged.assign(hours=ranged[column])
                target = actual / scenarios.hours.to_numpy() if track == "paired_hour" else actual
                for model, predict in view["members"].items():
                    result = scenarios.assign(track=track, model=model, fold=fold, hours_scenario=name, target_value=target)
                    result[list(QCOLS)] = safe_prediction(predict(scenarios), len(scenarios))
                    frames.append(result)
    forecasts = pd.concat(frames, ignore_index=True)
    forecasts.to_csv(output / "range_endpoint_oof.csv.gz", compression={"method": "gzip", "mtime": 0},
                     index=False, lineterminator="\n")
    metrics = []
    for (track, model, hours), features in forecasts.groupby(["track", "model", "hours_scenario"]):
        rows = features.copy()
        rows["_vacancy_code"] = pd.factorize(pd.MultiIndex.from_frame(rows[KEY[:2]]))[0]
        metrics.append({"track": track, "model": model, "hours_scenario": hours,
                        "forecast_policy": "rerun locked conversions at each bound", **populations(rows),
                        **score(rows, rows[list(QCOLS)].to_numpy())})
    pd.DataFrame(metrics).to_csv(output / "range_endpoint_metrics.csv", index=False, lineterminator="\n")
    print(f"Replayed {len(forecasts)} range-endpoint forecasts", flush=True)


def shift_controls(output, cache, threads):
    """Change only the unit or the inverse-hours weight on matched shift data."""
    hourly = load_rows(output / "hourly.csv")
    matched = hourly.loc[hourly.kind.eq("point") & hourly.origin.isin(SHIFT_ORIGINS)
                         & hourly.independent_hours.gt(0)].copy()
    matched["hours"] = matched.independent_hours
    split = read(output / "split_ids.csv")
    features = pd.read_parquet(cache / "cards.parquet").join(pd.read_parquet(cache / "conditions.parquet"))
    x = features.loc[matched.vacancy].set_axis(matched.index)
    plans = {"hour_shift_control_direct": "direct", "hour_shift_control_amount": "shift",
             "hour_shift_control_inverse_hours": "shift_weighted"}
    dump(output / "shift_control_protocol.json", {"params": FIXED, "equal_train_and_test_keys": True,
         "mode": plans, "hours": "independent_hours", "scale": "unweighted median training amount"})
    predictions, timings = [], []
    for fold in sorted(split.fold.unique()):
        train, tune, _, test = parts(matched, split.loc[split.fold.eq(fold)].set_index("group").split)
        for name, mode in plans.items():
            start, cpu = time.perf_counter(), time.process_time()
            fitted = fit_cat(x, train, FIXED, threads, mode)
            times = {"wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu}
            estimate = cat_predict(fitted, x, test.drop(columns=["target_value", "amount_original"]), mode)
            rows = test.assign(track="hourly", model=name, fold=fold, route=mode)
            rows[list(QCOLS)] = estimate
            predictions.append(rows)
            timings.append({"fold": fold, "track": "hourly", "candidate": name, "mode": mode, "stage": "control_refit",
                            "train_vacancies": int(train.vacancy.nunique()), "tune_vacancies": int(tune.vacancy.nunique()),
                            "status": "complete", **times})
    pd.concat(predictions, ignore_index=True).to_csv(output / "shift_control_oof.csv.gz", index=False,
                                                     compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    pd.DataFrame(timings).to_csv(output / "shift_control_fits.csv", index=False, lineterminator="\n")
    print(f"Controlled shift comparison on {matched.vacancy.nunique()} vacancies", flush=True)


def monthly_controls(output, cache, threads):
    """Replay the earlier log CatBoost recipe and control for salary-text filtering."""
    from ML.normalized_salary.run import CATBOOST_PARAMS, MODELS, fit_predict

    monthly = load_rows(output / "monthly.csv").query("task == 'net_point'")
    split = read(output / "split_ids.csv")
    features = pd.read_parquet(cache / "cards.parquet").join(pd.read_parquet(cache / "conditions.parquet"))
    archive = ROOT / "ML/normalized_salary/run.py"
    spec = next(model for model in MODELS if model["name"] == "M5_catboost_no_format")
    names = ("refit_monthly_log_m5", "train_text_without_amount", "train_size_matched_random")
    dump(output / "monthly_control_protocol.json", {
        "historical_recipe": spec["name"], "implementation_sha256": sha(archive),
        "historical_parameters": CATBOOST_PARAMS, "feature_block": "frozen cleaned card and conditions",
        "target": "working net-month point, original log training and Math.exp at inference",
        "early_stopping": "same held-away tuning groups", "filter_control": "one random draw of equal size per fold",
        "filter_fixed_parameters": FIXED, "filter_seed": SEED, "model_selection": "diagnostics only",
    })
    forecasts, timings = [], []
    with threadpool_limits(limits=threads):
        for fold in sorted(split.fold.unique()):
            train, tune, _, test = parts(monthly, split.loc[split.fold.eq(fold)].set_index("group").split)
            without = train.loc[~train.raw_amount_detected]
            random = train.sample(n=len(without), random_state=SEED + fold).sort_index()
            for name, examples in zip(names, (train, without, random)):
                start, cpu = time.perf_counter(), time.process_time()
                details = {}
                if name == names[0]:
                    pool = pd.concat([train, tune, test.assign(target_value=np.nan)], ignore_index=True)
                    roles = np.repeat(["train", "validation", "test"], [len(train), len(tune), len(test)])
                    matrix = features.loc[pool.vacancy].reset_index(drop=True)
                    categorical = list(matrix.select_dtypes(include=["object", "string", "category"]).columns)
                    history = {**spec, "catboost": {"thread_count": threads}}
                    log_values, info = fit_predict(history, matrix, categorical, [], np.log(pool.target_value.to_numpy()),
                                                   pool.weight.to_numpy(), roles, pool, print)
                    values = safe_prediction(np.exp(log_values[roles == "test"]), len(test))
                    details["best_tree_count"] = info["trees"]
                else:
                    predictor = fit_monthly_cat(features, examples, FIXED, threads, SEED)
                    values = safe_prediction(predictor(blind(test)), len(test))
                timings.append({"fold": int(fold), "track": "monthly", "candidate": name, "stage": "control_refit",
                                "train_vacancies": len(examples), "train_employers": examples.loc[
                                    examples.employer.ne(""), "employer"].nunique(),
                                "tune_vacancies": len(tune), "status": "complete", **details,
                                "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu})
                rows = test.assign(track="monthly", model=name, fold=fold, route="direct")
                rows[list(QCOLS)] = values
                forecasts.append(rows)
                print(f"Monthly control {fold}/{name}: {len(examples)} fit rows", flush=True)
    pd.concat(forecasts, ignore_index=True).to_csv(output / "monthly_control_oof.csv.gz", index=False,
                                                   compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    pd.DataFrame(timings).to_csv(output / "monthly_control_fits.csv", index=False, lineterminator="\n")


def direct_monthly_calibration(output, work):
    """Apply the frozen hybrid's calibration recipe to the direct comparator."""
    import torch

    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    work = work or ROOT / manifest["local_packages"]
    threads = manifest["configuration"]["threads"]
    expected_hashes = {name: protocol["frozen_artifact_sha256"][name] for name in ("monthly.csv", "split_ids.csv")}
    expected_hashes["predictions_oof.csv.gz"] = manifest["predictions_sha256"]
    for name, fingerprint in expected_hashes.items():
        if sha(output / name) != fingerprint:
            raise ValueError(f"Changed calibration input: {name}")
    monthly = load_rows(output / "monthly.csv").query("task == 'net_point'")
    split = read(output / "split_ids.csv")
    saved = pd.read_csv(output / "predictions_oof.csv.gz", dtype={"source": str, "id": str},
                        usecols=["track", "model", "fold", *KEY, *QCOLS], low_memory=False)
    saved = saved.query("track == 'monthly' and model == 'direct_monthly'").set_index(["fold", *KEY])
    torch.set_num_threads(threads)
    frames, timings = [], []
    with threadpool_limits(limits=threads):
        for item in manifest["folds"]:
            fold = item["fold"]
            roles = split.loc[split.fold.eq(fold)].set_index("group").split
            _, _, cal, test = parts(monthly, roles)
            path = work / f"fold_{fold}/frozen_models.pkl"
            if sha(path) != item["files"]["frozen_models.pkl"]:
                raise ValueError(f"Changed fold package: {path}")
            with path.open("rb") as file:
                predict = cloudpickle.load(file)["tracks"]["monthly"]["members"]["direct_monthly"]

            def forecast(rows):
                return safe_prediction(predict(blind(rows)), len(rows))

            start, cpu = time.perf_counter(), time.process_time()
            offsets, status = calibration(SimpleNamespace(predict=forecast), cal)
            if status != "fit on reserved groups":
                raise ValueError(f"Missing calibration support for fold {fold}")
            times = {"wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu}
            raw = forecast(test)
            keys = pd.MultiIndex.from_frame(test[KEY])
            expected = saved.xs(fold).loc[keys, list(QCOLS)].to_numpy()
            if not np.allclose(raw, expected, rtol=0, atol=1e-6):
                raise ValueError(f"Replay of the direct comparator differs in fold {fold}")
            data = test.assign(track="monthly", model="direct_monthly_calibrated", fold=fold, route="direct")
            data[list(QCOLS)] = safe_prediction(raw + np.asarray(offsets), len(test))
            frames.append(data)
            timings.append({"fold": fold, "track": "monthly", "candidate": "direct_monthly_calibrated",
                            "stage": "paired_calibration_diagnostic_after_original_evaluation", "status": "complete",
                            "calibration_vacancies": cal.vacancy.nunique(), "calibration_groups": cal.group.nunique(),
                            "threads": threads, **dict(zip(("offset_p25", "offset_p50", "offset_p75"), offsets)), **times})
    pd.concat(frames, ignore_index=True).to_csv(output / "direct_monthly_calibration_oof.csv.gz", index=False,
                                               compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    pd.DataFrame(timings).to_csv(output / "direct_monthly_calibration_fits.csv", index=False, lineterminator="\n")
    print(f"Replayed the direct monthly ensemble with matching calibration on {len(frames)} folds", flush=True)


def validation_aliases(output):
    """Use recorded tuning scores to construct common-ID ablation comparators."""
    lock_path = output / "selection_lock.json"
    locks = json.loads(lock_path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    # A track without validation has no numeric score. Keep the published
    # lock portable while retaining the original fold-level file and hash.
    dump(lock_path, locks)
    aliases = []
    for fold in locks:
        for track in ("monthly", "hourly", "paired_month", "paired_hour"):
            stored = fold["tracks"][track]["candidates"]
            catboost = {name: cfg for name, cfg in stored.items()
                        if name.startswith(("fixed_", "optuna_")) and cfg["family"] == "CatBoost"}
            tabular = {name: cfg for name, cfg in catboost.items()
                       if cfg["parameters"]["block"] in {"structured", "conditions"}}
            text = {name: cfg for name, cfg in catboost.items() if name not in tabular}
            configurations = {
                "catboost_selected": catboost, "catboost_card_conditions": tabular,
                "catboost_text_selected": text,
                "autogluon_selected": {name: cfg for name, cfg in stored.items() if name.startswith("autogluon_")},
            }
            if track == "monthly":
                for alias, prefix in (("best_assumed_weight", "month_assumed_weight_"),
                                      ("best_interval_constraint", "month_interval_constraints_"),
                                      ("best_mode_experts", "specialist_route_mode_"),
                                      ("best_profession_experts", "specialist_route_profession_"),
                                      ("best_same_target_blend", "blend_")):
                    configurations[alias] = {name: cfg for name, cfg in stored.items() if name.startswith(prefix)}
            if track == "paired_hour":
                configurations["hour_expansion_only_selected"] = {
                    name: cfg for name, cfg in stored.items() if name.startswith("paired_hour_aux_")
                }
            for name, candidates in configurations.items():
                scored = {member: fit for member, fit in candidates.items()
                          if fit["tune_pinball"] is not None and isfinite(fit["tune_pinball"])}
                if scored:
                    source = min(scored, key=lambda member: scored[member]["tune_pinball"])
                    aliases.append({"fold": fold["fold"], "track": track, "alias": name, "source_model": source,
                                    "fit": candidates[source]})
    dump(output / "ablation_lock.json", aliases)
    forecast = pd.read_csv(output / "predictions_oof.csv.gz", dtype={"source": str, "id": str}, low_memory=False)
    frames = []
    for alias in aliases:
        mask = (forecast.fold.eq(alias["fold"]) & forecast.track.eq(alias["track"]) &
                forecast.model.eq(alias["source_model"]))
        part = forecast.loc[mask].assign(model=alias["alias"])
        if part.empty:
            raise ValueError(f"Missing frozen source forecasts for {alias['alias']}")
        frames.append(part)
    for source, destination, model, multiply in (
        ("paired_month", "paired_hour", "fixed_conditions_month_to_hour", False),
        ("paired_hour", "paired_month", "fixed_conditions_hour_to_month", True),
    ):
        mask = forecast.track.eq(source) & forecast.model.eq("fixed_conditions")
        control = forecast.loc[mask].assign(track=destination, model=model).copy()
        columns = ["target_value", *QCOLS]
        hours = control.hours.to_numpy()[:, None]
        control[columns] = control[columns].to_numpy() * hours if multiply else control[columns].to_numpy() / hours
        frames.append(control)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(output / "ablation_oof.csv.gz",
                                                    compression={"method": "gzip", "mtime": 0},
                                                    index=False, lineterminator="\n")
    requests = pd.read_csv(output / "comparison_requests.csv", dtype=str)
    comparisons = []
    for track in ("monthly", "hourly", "paired_month", "paired_hour"):
        comparisons.extend((track, candidate, base) for candidate, base in (
            ("catboost_text_selected", "catboost_card_conditions"),
            ("catboost_selected", "baseline"),
            ("optuna_structured", "fixed_structured"),
            ("optuna_conditions", "fixed_conditions"),
            ("autogluon_selected", "catboost_selected"),
            ("lightgbm_quantile", "catboost_selected"),
            ("torch_lognormal", "catboost_selected"),
        ))
    comparisons.extend(("monthly", candidate, "catboost_selected") for candidate in (
        "best_assumed_weight", "month_confirmed_only", "best_interval_constraint", "best_mode_experts",
        "best_profession_experts", "best_same_target_blend", "month_seed_average",
    ))
    comparisons.extend(("hourly", candidate, reference) for candidate, reference in (
        ("selected_raw", "archived_hourly_refit"), ("hour_shift_divide_inverse_hours", "hour_shift_divide"),
        ("hour_native_only", "catboost_selected"), ("hour_quality_weights_1", "catboost_selected"),
    ))
    comparisons.append(("paired_hour", "hour_expansion_only_selected", "catboost_selected"))
    comparisons.extend([
        ("paired_hour", "fixed_conditions_month_to_hour", "fixed_conditions"),
        ("paired_month", "fixed_conditions_hour_to_month", "fixed_conditions"),
        ("hourly", "hour_shift_control_amount", "hour_shift_control_direct"),
        ("hourly", "hour_shift_control_inverse_hours", "hour_shift_control_amount"),
        ("monthly", "selected_calibrated", "direct_monthly"),
        ("paired_hour", "hybrid_equal", "direct_month_full_train"),
        ("paired_month", "hybrid_equal", "direct_month_full_train"),
        ("paired_hour", "selected_raw", "direct_month_full_train"),
        ("paired_month", "selected_raw", "direct_month_full_train"),
    ])
    if (output / "monthly_control_oof.csv.gz").is_file():
        comparisons.extend([
            ("monthly", "selected_raw", "refit_monthly_log_m5"),
            ("monthly", "selected_calibrated", "refit_monthly_log_m5"),
            ("monthly", "train_text_without_amount", "train_size_matched_random"),
            ("monthly", "train_text_without_amount", "fixed_conditions"),
            ("monthly", "train_size_matched_random", "fixed_conditions"),
        ])
    if (output / "direct_monthly_calibration_oof.csv.gz").is_file():
        comparisons.extend([
            ("monthly", "selected_calibrated", "direct_monthly_calibrated"),
            ("monthly", "direct_monthly_calibrated", "direct_monthly"),
        ])
    requests = pd.concat([requests, pd.DataFrame(comparisons, columns=requests.columns)], ignore_index=True)
    requests.drop_duplicates().to_csv(output / "comparison_requests.csv", index=False, lineterminator="\n")
    print(f"Frozen {len(aliases)} fold-level validation choices for ablation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("archive", "hours", "components", "shift_controls", "monthly_controls",
                                           "direct_monthly_calibration"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=WORK)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.action == "archive":
        refit_archive(args.output, args.cache, args.work or (WORK / "full"), args.threads)
    elif args.action == "hours":
        hours_endpoints(args.output, args.work)
    elif args.action == "shift_controls":
        shift_controls(args.output, args.cache, args.threads)
    elif args.action == "monthly_controls":
        monthly_controls(args.output, args.cache, args.threads)
    elif args.action == "direct_monthly_calibration":
        direct_monthly_calibration(args.output, args.work)
    else:
        validation_aliases(args.output)


if __name__ == "__main__":
    main()
