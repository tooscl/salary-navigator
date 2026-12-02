"""Export and replay the validated hourly baseline from the frozen study."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.hourly_baseline import (
    PACKAGE, VERSION, HourlyBaseline, checksum, embeddings_for, feature_frames, fit_projections, input_blocks,
)
from utils.benchmark_hourly_reliability import Journal, auto_portfolio, environment_versions
from utils.benchmark_hourly_salary import cat_predict, fit_cat, loss
from utils.prepare_hourly_reliability import CACHE, OUTPUT, SHIFT_ORIGINS, make_probes
from utils.prepare_hourly_salary_study import CARDS, ROOT, load_source


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scenario_frames(frozen):
    source = load_source()
    scenarios = pd.read_csv(frozen / "hourly_scenarios.csv", dtype=str, keep_default_na=False)
    numbers = ["scenario", "weight", "hours_low", "hours_high", "hours", "independent_hours",
               "amount_original", "hourly_low", "hourly_high", "target_value"]
    for column in numbers:
        # Preserve the frozen float values exactly when refitting tree split thresholds.
        scenarios[column] = scenarios[column].map(lambda value: float(value) if value else np.nan)
    scenarios["scenario"] = scenarios.scenario.astype(int)
    keys = source[["source", "id"]].assign(vacancy=source.index)
    scenarios = scenarios.merge(keys, on=["source", "id"], validate="many_to_one", sort=False)
    all_vacancies = source.loc[scenarios.vacancy.unique()]
    probes, *_ = make_probes(source, scenarios)
    inputs = pd.concat([all_vacancies, probes], axis=0)
    conditions, text = input_blocks(inputs)
    splits = pd.read_csv(frozen / "split_ids.csv", dtype={"source": str, "id": str}, keep_default_na=False)
    if not splits.vacancy.map(source.id).eq(splits.id).all() or not splits.vacancy.map(source.source).eq(splits.source).all():
        raise ValueError("Frozen membership does not map to the source snapshot")
    return scenarios.loc[scenarios.kind.eq("point")], splits, conditions, text


def contains_hybrid(choice):
    params = choice["parameters"]
    if choice["family"] == "Blend":
        return any(contains_hybrid(child) for child in params["members"])
    if choice["family"] == "Shift route":
        return any(contains_hybrid(params[name]) for name in ("fallback", "shift"))
    return params["block"] == "hybrid"


@contextmanager
def measure(times):
    if times is None:
        yield
        return
    wall, cpu = perf_counter(), process_time()
    yield
    times["wall_seconds"] += perf_counter() - wall
    times["process_cpu_seconds"] += process_time() - cpu


def fold_model(choice, features, train, tune, threads, workspace, target, fold, auto_paths, times=None):
    params = choice["parameters"]
    family = choice["family"]
    if family == "Blend":
        members = [fold_model(child, features, train, tune, threads, workspace, target, fold, auto_paths, times)
                   for child in params["members"]]
        return {"type": "blend", "members": members, "weights": params["weights"]}
    if family == "Shift route":
        shift_train = train.loc[train.origin.isin(SHIFT_ORIGINS)]
        shift_tune = tune.loc[tune.origin.isin(SHIFT_ORIGINS)]
        direct = fold_model(params["fallback"], features, train, tune, threads, workspace, target, fold, auto_paths, times)
        shift = fold_model(params["shift"], features, shift_train, shift_tune, threads, workspace, target, fold, auto_paths, times)
        return {"type": "route", "direct": direct, "shift": shift, "shift_weight": params["shift_weight"]}
    block, mode = params["block"], params["mode"]
    x = features[block]
    if family == "CatBoost":
        with measure(times):
            bundle = fit_cat(x, train, params["catboost"], threads, mode)
        return {"type": "catboost", "block": block, "mode": mode, "fit": bundle}
    if family != "AutoGluon" or block != "conditions" or mode != "direct":
        raise ValueError(f"No export implementation for frozen component {choice['name']}")

    from autogluon.tabular import TabularPredictor

    name = params["autogluon_model"]
    transform = params["target"]
    existing = CACHE / f"fits/fold_{fold}/point/ag_direct_{transform}"
    if times is not None or not (existing / "predictor.pkl").is_file():
        existing = workspace / f"fit_autogluon_{fold}_{transform}"
        journal = Journal(workspace / f"autogluon_trials_{fold}.csv", fold)
        journal.track, journal.kind = "hourly", "point"
        with measure(times):
            auto_portfolio(journal, x, train, tune, existing, threads, mode, transform, block)
    predictor = TabularPredictor.load(str(existing), verbosity=0)
    weights = predictor._trainer.load_model(name)._get_model_weights()
    if weights != params["ensemble_weights"]:
        raise ValueError("The reconstructed AutoGluon ensemble differs from the frozen weights")
    path = f"autogluon_fold_{fold}"
    predictor.clone_for_deployment(str(target / path), model=name)
    auto_paths.append(path)
    training = train.assign(label=train.groupby("vacancy").target_value.transform("mean")).drop_duplicates("vacancy")
    return {"type": "autogluon", "block": block, "mode": mode, "path": path, "model": name,
            "categories": {field: x.loc[training.index, field].astype("category").cat.categories.tolist() for field in CARDS},
            "log_target": transform == "log", "scale": float(training.label.median())}


def role_rows(labels, splits, fold, role):
    vacancies = splits.loc[splits.fold.eq(fold) & splits.split.eq(role), "vacancy"]
    return labels.loc[labels.vacancy.isin(vacancies)]


def time_reference(frozen, labels, splits, conditions, train, fold, threads, forecasts):
    selected = pd.read_csv(frozen / "selection.csv")
    row = selected.loc[selected.fold.eq(fold) & selected.track.eq("hourly") & selected.kind.eq("point")
                       & selected.candidate.eq("baseline")].iloc[0]
    params = json.loads(row.parameters)
    if row.family != "CatBoost" or params["mode"] != "direct":
        raise ValueError(f"Unknown published comparator {row.selected_model}")
    times = {"wall_seconds": 0., "process_cpu_seconds": 0.}
    with measure(times):
        x = conditions[CARDS] if params["block"] == "structured" else conditions
        x = x.loc[labels.vacancy].set_axis(labels.index)
        model = fit_cat(x, train, params["catboost"], threads, params["mode"])
    held = role_rows(labels, splits, fold, "test")
    keys, values = ["source", "id", "scenario"], ["p25", "p50", "p75"]
    expected = held[keys].merge(forecasts.loc[forecasts.fold.eq(fold) & forecasts.candidate.eq("baseline"),
                                             keys + values], on=keys, validate="one_to_one", how="left")
    original = expected[values].to_numpy(dtype=float)
    predicted = cat_predict(model, x, held, "direct")
    np.testing.assert_allclose(predicted, original, rtol=1e-6, atol=1e-4)
    return {"model": row.selected_model, **times, "max_replay_delta": float(np.max(np.abs(predicted - original)))}


def export(frozen, folder, encoder_paths, threads, timings_path=None):
    if folder.exists():
        raise FileExistsError(f"Choose a new package directory: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    evidence = read_json(frozen / "experiment.json")
    required = ("portfolio_lock.json", "protocol.json", "hourly_scenarios.csv", "split_ids.csv",
                "predictions_oof.csv.gz", "paired_comparison.csv")
    if timings_path is not None:
        required += ("selection.csv",)
    for name in required:
        if checksum(frozen / name) != evidence["artifacts_sha256"][name]:
            raise ValueError(f"Frozen study hash mismatch for {name}")
    labels, splits, conditions, text = scenario_frames(frozen)
    # Use the same input batches and encoder cache as the original run for the replay.
    embeddings = embeddings_for(text, CACHE / "embeddings", encoder_paths)
    decisions = read_json(frozen / "portfolio_lock.json")["decisions"]
    forecasts = pd.read_csv(frozen / "predictions_oof.csv.gz", dtype={"source": str, "id": str}, float_precision="round_trip")
    forecasts = forecasts.loc[forecasts.track.eq("hourly") & forecasts.kind.eq("point")]
    reference = forecasts.loc[forecasts.candidate.eq("selected_raw")]
    pairs = pd.read_csv(frozen / "paired_comparison.csv")
    comparison = pairs.loc[pairs.track.eq("hourly") & pairs.kind.eq("point") & pairs.scope.eq("identified")
                           & pairs.candidate.eq("selected_raw") & pairs.comparator.eq("baseline")].iloc[0]
    with TemporaryDirectory(dir=folder.parent, prefix=".hourly-build-") as directory, threadpool_limits(limits=threads):
        workspace = Path(directory)
        target = workspace / folder.name
        target.mkdir()
        folds, counts, timing_rows = {}, {}, {}
        for decision in decisions:
            fold = decision["fold"]
            train = role_rows(labels, splits, fold, "train").loc[lambda rows: rows.employer.ne("")]
            tune = role_rows(labels, splits, fold, "tune").loc[lambda rows: rows.employer.ne("")]
            if set(train.group) & set(tune.group):
                raise ValueError("Training and tuning employer groups intersect")
            choice = decision["choice"]
            times = {"wall_seconds": 0., "process_cpu_seconds": 0.} if timings_path is not None else None
            with measure(times):
                projections = fit_projections(text, embeddings, train.vacancy.unique()) if contains_hybrid(choice) else None
                blocks = feature_frames(conditions, text, embeddings, projections)
                features = {key: block.loc[labels.vacancy].set_axis(labels.index) for key, block in blocks.items()}
            paths = []
            model = fold_model(choice, features, train, tune, threads, workspace, target, fold, paths, times)
            if times is not None:
                incumbent = time_reference(frozen, labels, splits, conditions, train, fold, threads, forecasts)
                timing_rows[fold] = {"reference": incumbent, "candidate": {"model": choice["name"], **times}}
            path = f"fold_{fold}.joblib"
            joblib.dump({"model": model, "projectors": projections, "autogluon_paths": paths}, target / path, compress=3)
            folds[str(fold)] = path
            counts[str(fold)] = {"vacancies": int(train.vacancy.nunique()), "employer_groups": int(train.group.nunique())}
            print(f"Exported fold {fold} ({choice['name']})", flush=True)
        manifest = {
            "version": 1, "model_id": VERSION, "target": "Published point salary, net RUB per hour",
            "calibration": "none", "inference": "Equal average of the three validation-selected folds",
            "shift_denominator": "Independent card working hours or the midpoint of a single closed card range",
            "dataset_revision": evidence["dataset_revision"], "dataset_sha256": evidence["dataset_sha256"],
            "frozen_study": frozen.name, "study_sha256": {name: checksum(frozen / name) for name in required},
            "folds": folds, "training_support": counts, "versions": environment_versions(),
            "artifacts_sha256": {file.relative_to(target).as_posix(): checksum(file)
                                 for file in sorted(target.rglob("*")) if file.is_file()},
        }
        manifest_path = target / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        model = HourlyBaseline(target, encoder_paths=encoder_paths)
        replay, actual = [], []
        index = pd.Index(text.index)
        for fold in sorted(model.folds):
            held = role_rows(labels, splits, fold, "test")
            ids = held.vacancy.to_numpy()
            keys = ["source", "id", "scenario"]
            expected = held[keys].merge(reference.loc[reference.fold.eq(fold), [*keys, "p25", "p50", "p75"]],
                                        on=keys, validate="one_to_one", how="left")
            projected = {name: vectors[index.get_indexer(ids)] for name, vectors in embeddings.items()}
            values = model.forecast(conditions.loc[ids].set_axis(held.index), text.loc[ids].set_axis(held.index),
                                    held.independent_hours, fold=fold, embeddings=projected)
            original = expected[["p25", "p50", "p75"]].to_numpy(dtype=float)
            delta = float(np.max(np.abs(values - original)))
            print(f"Fold {fold}: {len(held)} held scenarios, maximum replay delta {delta:.7g}", flush=True)
            np.testing.assert_allclose(values, original, rtol=1e-6, atol=1e-4)
            if fold in timing_rows:
                timing_rows[fold]["candidate"]["max_replay_delta"] = delta
            mask = held.employer.ne("").to_numpy()
            replay.append(held.iloc[mask])
            actual.append(values[mask])
        manifest["held_fold_replay"] = {
            "pinball": loss(pd.concat(replay), np.concatenate(actual)), "baseline_pinball": float(comparison.comparator_pinball),
            "vacancies": int(comparison.n_vacancies), "employers": int(comparison.n_employers),
            "groups": int(comparison.n_groups), "difference_ci_95": [float(comparison.ci_low), float(comparison.ci_high)],
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        target.rename(folder)
    if timings_path is not None:
        totals = {side: {key: sum(row[side][key] for row in timing_rows.values())
                         for key in ("wall_seconds", "process_cpu_seconds")} for side in ("reference", "candidate")}
        report = {
            "experiment_id": VERSION, "kind": "frozen_refit", "dataset_sha256": evidence["dataset_sha256"],
            "study_sha256": manifest["study_sha256"], "threads": threads, "processor": platform.processor(),
            "versions": environment_versions(), "folds": timing_rows, "totals": totals,
            "scope": "Sequential sum of fitting and learned feature transforms over the three frozen folds. "
                     "AutoGluon was refit. Frozen encoder extraction, input loading, test replay and export are excluded.",
        }
        timings_path.parent.mkdir(parents=True, exist_ok=True)
        timings_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {folder.name} and verified frozen held predictions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=lambda path: ROOT / path, default=OUTPUT)
    parser.add_argument("--output", type=lambda path: ROOT / path, default=PACKAGE)
    parser.add_argument("--rubert")
    parser.add_argument("--e5")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timings", type=lambda path: ROOT / path, help="Refit both frozen sides and record wall and CPU time")
    args = parser.parse_args()
    export(args.study, args.output, {"rubert": args.rubert, "e5": args.e5}, args.threads, args.timings)


if __name__ == "__main__":
    main()
