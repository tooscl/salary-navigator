"""Train and lock the monthly, hourly and routed research portfolios."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
import time

import cloudpickle
import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from utils.benchmark_hourly_reliability import safe_prediction, support
from utils.month_hour_features import OUTPUT, ROOT, SEED, WORK, feature_bank, load_embeddings
from utils.month_hour_models import (
    Book, FIXED, Fit, best, blend_search, calibration, cat, fit_cat, mixture, portfolio,
    simple_candidates,
)


ALTERNATIVES = ("autogluon", "lightgbm", "torch", "ngboost")
QCOLS = ("p25", "p50", "p75")
KEYS = ["track", "model", "fold", "source", "id", "scenario"]
MONTH_BLOCKS = (
    "structured", "conditions", "tfidf_word", "tfidf_char", "tfidf", "tfidf_compact", "rubert", "e5",
    "rubert_compact", "e5_compact", "tfidf_rubert", "tfidf_e5", "rubert_e5", "hybrid",
)
SMALL_BLOCKS = ("structured", "conditions", "tfidf", "rubert", "e5", "hybrid")
WEIGHT_GRID = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]
FULL = {"month": [16, 36, 3], "paired": [10, 22, 2], "hour": [12, 24, 2], "endpoint": [5, 6, 1],
        "alt_families": list(ALTERNATIVES), "seed_repeats": [261211, 261229]}
SMOKE = {"month": [2, 0, 0], "paired": [2, 0, 0], "hour": [2, 0, 0], "endpoint": [2, 0, 0],
         "alt_families": [], "seed_repeats": []}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def read(path):
    return pd.read_csv(path, dtype={"id": str, "source": str, "group": str, "employer": str},
                       keep_default_na=False, low_memory=False)


def load_rows(path):
    rows = read(path)
    if "scenario" not in rows:
        rows["scenario"] = 1
    rows["scenario"] = pd.to_numeric(rows.scenario, errors="raise").astype(int)
    for column in ("target_value", "hours", "hours_low", "hours_high", "independent_hours", "amount_original"):
        if column in rows:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
    for column in ("confirmed", "raw_amount_detected", "rotation_context"):
        if column in rows:
            rows[column] = rows[column].astype(str).str.lower().eq("true")
    if rows.duplicated(["source", "id", "scenario"]).any():
        raise ValueError(f"Duplicated scenario in {path}")
    if not np.allclose(rows.groupby(["source", "id"]).weight.sum(), 1):
        raise ValueError(f"Scenario weights do not sum to one in {path}")
    return rows


def verify_inputs(output, cache):
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for names, directory in (("frozen_artifact_sha256", output), ("frozen_input_cache_sha256", cache)):
        for name, expected in protocol[names].items():
            if sha(directory / name) != expected:
                raise ValueError(f"Frozen input mismatch: {directory / name}")
    return protocol


def parts(rows, roles):
    assigned = rows.group.map(roles)
    if assigned.isna().any():
        raise ValueError("Missing fold assignment")
    return [rows.loc[assigned.eq(role) & (rows.target_value.gt(0) if role != "test" else True)].copy()
            for role in ("train", "tune", "calibration", "test")]


def alternative_models(book, bank, block, train, tune, path, threads, families):
    if not families or not support(train, 35, 10) or not support(tune, 10, 5):
        return []
    from utils.month_hour_alternatives import fit_alternatives

    path.mkdir(parents=True, exist_ok=True)
    results = fit_alternatives(bank[block], train, tune, path, threads=threads, track=book.track,
                               seed=SEED + book.fold, families=families)
    candidates = []
    for alt in results:
        params = {"block": block, **alt.params}
        if alt.status == "complete":
            values = safe_prediction(alt.predict(tune), len(tune))
            score = book.record(alt.name, alt.family, "alternatives", train, tune, params, prediction=values,
                                wall=alt.wall_seconds, cpu=alt.cpu_seconds, package=getattr(alt, "package", ""))
            candidates.append(Fit(alt.name, alt.family, params, alt.predict, values, score,
                                  alt.wall_seconds, alt.cpu_seconds))
        else:
            book.record(alt.name, alt.family, "alternatives", train, tune, params, status=alt.status,
                        reason=alt.reason, wall=alt.wall_seconds, cpu=alt.cpu_seconds)
    return candidates


@dataclass
class Track:
    name: str
    train: pd.DataFrame
    tune: pd.DataFrame
    cal: pd.DataFrame
    test: pd.DataFrame
    candidates: list
    baseline: Fit


def basic_track(book, name, data, roles, bank, threads, plan, family, path, blocks, alternatives=()):
    book.track = name
    train, tune, cal, test = parts(data, roles)
    if not len(test):
        book.record(name, "task", "support", train, tune, {}, status="skipped", reason="No test vacancies this fold")
        return None
    if not len(train):
        book.record(name, "task", "support", train, tune, {}, status="skipped", reason="No independent train group")
        return None
    print(f"fold {book.fold} {name}: {train.vacancy.nunique()} train, {tune.vacancy.nunique()} tune", flush=True)
    simple = simple_candidates(book, bank, train, tune, threads, bounds=family == "endpoint")
    if support(train, 24, 8) and support(tune, 8, 5):
        tuned = portfolio(book, bank, train, tune, threads, blocks, *plan[family])
        extra = alternative_models(book, bank, "conditions", train, tune, path, threads, alternatives)
    else:
        book.record("optuna", "CatBoost", "support", train, tune, {}, status="skipped",
                    reason="Fewer than 24 train IDs / 8 groups or 8 tune IDs / 5 groups")
        tuned, extra = [], []
    return Track(name, train, tune, cal, test, simple + tuned + extra, best(simple))


def cat_reference(track):
    group = [fit for fit in track.candidates if fit.family == "CatBoost"]
    return best(group) if group else None


def retrain(book, track, bank, fitted, rows, threads, name, stage, extra=None, seed=SEED):
    return cat(book, name, stage, bank, fitted.params["block"], rows, track.tune,
               fitted.params["catboost"], threads, extra=extra, seed=seed)


def month_ablations(book, track, all_month, roles, bank, threads, plan):
    book.track = track.name
    reference = cat_reference(track)
    if reference is None or not len(track.tune):
        return
    train = track.train
    confirmed = train.loc[train.confirmed]
    if support(confirmed, 16, 8):
        fitted = retrain(book, track, bank, reference, confirmed, threads, "month_confirmed_only", "label_ablation",
                         {"training_policy": "confirmed only"})
        if fitted:
            track.candidates.append(fitted)
    for value in (.15, .35, .60, .85):
        mixed = train.assign(weight=train.weight * np.where(train.confirmed, 1., value))
        fitted = retrain(book, track, bank, reference, mixed, threads, f"month_assumed_weight_{value:g}",
                         "label_ablation", {"assumed_weight": value})
        if fitted:
            track.candidates.append(fitted)
    bounds = all_month.loc[all_month.task.isin(["net_lower", "net_upper"])]
    open_train = parts(bounds, roles)[0]
    if len(open_train):
        median = reference.predict(open_train)[:, 1]
        # A soft constraint only creates a training update if a fitted median violates its bound.
        projected = np.where(open_train.kind.eq("lower"), np.maximum(median, open_train.target_value),
                             np.minimum(median, open_train.target_value))
        violated = projected != median
        for value in (.15, .40):
            auxiliary = open_train.loc[violated].assign(target_value=projected[violated],
                                                        weight=open_train.loc[violated].weight * value)
            fitted = retrain(book, track, bank, reference, pd.concat([train, auxiliary]), threads,
                             f"month_interval_constraints_{value:g}", "interval_ablation",
                             {"bound_weight": value, "violations": len(auxiliary), "point_model": reference.name})
            if fitted:
                track.candidates.append(fitted)
    repeated = [reference]
    for seed in plan["seed_repeats"]:
        fitted = retrain(book, track, bank, reference, train, threads, f"month_seed_{seed}", "seed_replication", seed=seed)
        if fitted:
            repeated.append(fitted)
            track.candidates.append(fitted)
    if len(repeated) > 1:
        weights = [1 / len(repeated)] * len(repeated)
        params = {"components": [fit.lock() for fit in repeated], "weights": weights}
        track.candidates.append(book.derived("month_seed_average", "Ensemble", "seed_replication", train,
                                             track.tune, params, mixture(repeated, weights)))


def specialists(book, track, bank, threads):
    book.track = track.name
    reference = cat_reference(track)
    if reference is None or not len(track.tune):
        return
    train, tune = track.train, track.tune
    largest = train.profession.value_counts().drop(labels="", errors="ignore").head(12).index
    for axis, segments in (("mode", ("remote", "rotation", "part_time")), ("profession", largest)):
        fitted_segments = {}
        for segment in segments:
            local = train.loc[train[axis].eq(segment)]
            valid = tune.loc[tune[axis].eq(segment)]
            name = f"specialist_{axis}_{segment}"
            settings = {"axis": axis, "segment": segment, "fallback": reference.name}
            if not (support(local, 40, 12) and support(valid, 12, 6)):
                book.record(name, "CatBoost", "specialist", local, valid, settings, status="skipped",
                            reason="Insufficient independent segment train/validation groups")
                continue
            child = Track(track.name, local, valid, track.cal, track.test, [], reference)
            result = retrain(book, child, bank, reference, local, threads, name, "specialist", settings)
            if result:
                fitted_segments[segment] = result
        if not fitted_segments:
            continue
        for fraction in (.25, .5, .75, 1.):
            def forecast(rows, models=fitted_segments, key=axis, weight=fraction, fallback=reference):
                out = fallback.predict(rows).copy()
                for label, expert in models.items():
                    mask = rows[key].eq(label).to_numpy()
                    if mask.any():
                        out[mask] = (1 - weight) * out[mask] + weight * expert.predict(rows.iloc[mask])
                return out
            config = {"axis": axis, "specialist_weight": fraction, "fallback": reference.lock(),
                      "specialists": {name: fit.lock() for name, fit in fitted_segments.items()}}
            track.candidates.append(book.derived(f"specialist_route_{axis}_{fraction:g}", "Specialist route",
                                                 "specialist_blend", train, tune, config, forecast))


def hourly_ablations(book, track, bank, threads):
    book.track = track.name
    reference = cat_reference(track)
    if reference is None or not len(track.tune):
        return
    train = track.train
    native = train.origin.eq("native_hour")
    if support(train.loc[native], 12, 8):
        fit = retrain(book, track, bank, reference, train.loc[native], threads, "hour_native_only", "label_ablation",
                      {"training_policy": "observed native hourly"})
        if fit:
            track.candidates.append(fit)
    quality = np.select([native, train.origin.eq("card_shift_exact"), train.origin.eq("linked_shift_scenario")],
                        [1., .85, .75], default=.55)
    for factor in (.45, .75, 1.):
        weight = np.where(native, 1., factor * quality)
        fitted = retrain(book, track, bank, reference, train.assign(weight=train.weight * weight), threads,
                         f"hour_quality_weights_{factor:g}", "label_ablation",
                         {"conversion_factor": factor, "origin_quality": "native=1, exact=.85, linked=.75, other=.55"})
        if fitted:
            track.candidates.append(fitted)
    shift = train.loc[train.origin.isin(["card_shift_exact", "card_shift_range"]) & train.hours.gt(0)]
    for weighted in (False, True):
        rows = shift.assign(target_value=shift.amount_original)
        if weighted:
            rows["weight"] = rows.weight / rows.hours
        options = dict(reference.params["catboost"], target="raw" if weighted else reference.params["catboost"]["target"])

        def fitter(training=rows, params=options, fallback=reference):
            model = fit_cat(bank[reference.params["block"]], training, params, threads, SEED)

            def predict(frame):
                result = fallback.predict(frame).copy()
                mask = frame.independent_hours.gt(0).to_numpy()
                if mask.any():
                    actual = frame.iloc[mask]
                    result[mask] = model(actual) / actual.independent_hours.to_numpy()[:, None]
                return result

            return predict

        name = "hour_shift_divide_inverse_hours" if weighted else "hour_shift_divide"
        params = {"block": reference.params["block"], "catboost": options, "inverse_hours": weighted,
                  "fallback": reference.name, "serving_hours": "independent_hours"}
        if support(rows, 20, 8):
            fit = book.fit(name, "Shift CatBoost", "shift_ablation", rows, track.tune, params, fitter)
            if fit:
                track.candidates.append(fit)
        else:
            book.record(name, "Shift CatBoost", "shift_ablation", rows, track.tune, params,
                        status="skipped", reason="Insufficient train shifts")


def convert_fit(book, track, name, fit, multiply, family="Conversion", hour_field="hours"):
    def predictor(rows):
        hours = rows[hour_field].to_numpy()[:, None]
        return fit.predict(rows) * hours if multiply else fit.predict(rows) / hours
    return book.derived(name, family, "conversion", track.train, track.tune,
                        {"model": fit.lock(), "multiply": multiply, "hours_field": hour_field}, predictor)


def pair_candidates(book, month_pair, hour_pair, monthly, hourly, month_fit, hour_fit, bank, threads):
    book.track = hour_pair.name
    same = best(hour_pair.candidates)
    reference = cat_reference(hour_pair)
    if reference:
        # Only the historical hourly labels in this fold's train groups are available as extra examples.
        added = hourly.train.loc[~hourly.train.vacancy.isin(hour_pair.train.vacancy)]
        for name, examples in (("native", added.loc[added.origin.eq("native_hour")]), ("all", added)):
            for weight in (.35, .75, 1.):
                union = pd.concat([hour_pair.train, examples.assign(weight=examples.weight * weight)])
                fit = retrain(book, hour_pair, bank, reference, union, threads, f"paired_hour_aux_{name}_{weight:g}",
                              "expanded_training", {"extra_source": name, "extra_weight": weight})
                if fit:
                    hour_pair.candidates.append(fit)
    direct_hour = best(hour_pair.candidates)
    direct_month = best(month_pair.candidates)
    views = {"paired_hour": (hour_pair, direct_hour, same, hour_fit, direct_month, month_fit),
             "paired_month": (month_pair, direct_hour, same, hour_fit, direct_month, month_fit)}
    extras = {}
    for name, (track, expanded, same, historical, matched_month, full_month) in views.items():
        book.track = name
        if name == "paired_hour":
            comparison = {
                "direct_hour_same_train": same,
                "direct_hour_expanded": expanded,
                "direct_hour_historical": historical,
                "direct_month_same_train": convert_fit(book, track, "direct_month_same_train", matched_month, False),
                "direct_month_full_train": convert_fit(book, track, "direct_month_full_train", full_month, False),
            }
        else:
            comparison = {
                "direct_hour_same_train": convert_fit(book, track, "direct_hour_same_train", same, True),
                "direct_hour_expanded": convert_fit(book, track, "direct_hour_expanded", expanded, True),
                "direct_hour_historical": convert_fit(book, track, "direct_hour_historical", historical, True),
                "direct_month_same_train": matched_month,
                "direct_month_full_train": full_month,
            }
        # Re-evaluate the direct candidates in the current units and on the same validation IDs.
        for alias, candidate in list(comparison.items()):
            if candidate.name != alias:
                comparison[alias] = book.derived(alias, candidate.family, "matched_policy", track.train, track.tune,
                                                 {"original": candidate.lock()}, candidate.predict)
        routes = []
        left, right = comparison["direct_hour_expanded"], comparison["direct_month_full_train"]
        best_grid = expanded_grid(book, track, "paired_hybrid", left, right, WEIGHT_GRID[:-1])
        routes.extend(best_grid)
        middle = best(best_grid).params["hour_weight"]
        refined = [round(middle + addition, 3) for addition in (-.05, -.025, .025, .05)]
        routes.extend(expanded_grid(book, track, "paired_hybrid", left, right, refined))
        comparison["hybrid_selected"] = best(routes)
        comparison["hybrid_equal"] = next(item for item in best_grid if item.params["hour_weight"] == .5)
        track.candidates.extend(list(comparison.values()))
        extras[name] = comparison
    return extras, direct_hour


def expanded_grid(book, track, prefix, hour, month, grid):
    return [book.derived(f"{prefix}_{weight:g}", "Month-hour hybrid", "route_search", track.train, track.tune,
                         {"hour_weight": weight, "hour": hour.lock(), "month": month.lock()},
                         mixture([hour, month], [weight, 1 - weight]),
                         weight * hour.val_prediction + (1 - weight) * month.val_prediction)
            for weight in grid]


def monthly_routes(book, track, direct, hour, pair):
    book.track = track.name
    by_vacancy = pair.set_index("vacancy", drop=False)

    def predictor(rows, weight, fixed=False):
        values = direct.predict(rows).copy()
        mask = rows.vacancy.isin(by_vacancy.index).to_numpy()
        if mask.any():
            known = rows.iloc[mask].vacancy.to_numpy()
            scenarios = by_vacancy.loc[known]
            if fixed:
                predicted = hour.predict(scenarios) * 176.
            else:
                predicted = hour.predict(scenarios) * scenarios.hours.to_numpy()[:, None]
            summed = pd.DataFrame(predicted * scenarios.weight.to_numpy()[:, None], index=scenarios.index)
            converted = summed.groupby(level=0).sum().loc[known].to_numpy()
            values[mask] = (1 - weight) * values[mask] + weight * converted
        return values

    def route(weight, name, fixed=False):
        config = {"month": direct.lock(), "hour": hour.lock(), "hour_weight": weight,
                  "hours": "fixed176 sensitivity" if fixed else "independent schedule", "fallback": "direct monthly"}
        return book.derived(name, "Month-hour route", "route_sensitivity" if fixed else "route_search", track.train,
                            track.tune, config, lambda rows: predictor(rows, weight, fixed))

    coarse = [route(w, f"month_route_{w:g}") for w in WEIGHT_GRID]
    middle = best(coarse).params["hour_weight"]
    fine = [route(value, f"month_route_{value:g}") for value in (round(middle - .05, 2), round(middle + .05, 2))
            if 0 < value < 1]
    selected = best(coarse + fine)
    return {"direct_monthly": direct, "hour_to_month_fallback": coarse[-1],
            "hybrid_with_month_fallback": selected, "fixed176_sensitivity": route(1., "month_route_fixed176", True)}


DROP_FOR_INFERENCE = ["target_value", "confirmed", "tax", "kind", "shape", "task", "amount_original",
                     "raw_amount_detected", "eligible", "origin"]


def blind(rows):
    return rows.drop(columns=DROP_FOR_INFERENCE, errors="ignore")


def predict_scope(track, models, payload, fold, pair_ids):
    rows = track.test
    offsets = np.asarray(payload["calibration"]["offsets"])
    raw = None
    frames = []
    for name, fit in models.items():
        values = safe_prediction(fit.predict(blind(rows)), len(rows))
        raw = values if name == "selected_raw" else raw
        current = rows.assign(track=track.name, model=name, fold=fold)
        current["route"] = "direct"
        if track.name == "monthly" and name in ("hour_to_month_fallback", "hybrid_with_month_fallback",
                                                "fixed176_sensitivity"):
            current["route"] = np.where(rows.vacancy.isin(pair_ids), "converted", "monthly_fallback")
        if track.name.startswith("paired_"):
            current["route"] = "paired"
        if track.name == "hourly" and name.startswith("hour_shift_divide"):
            current["route"] = np.where(rows.independent_hours.gt(0), "shift_divide", "direct_hour_fallback")
        current[list(QCOLS)] = values
        frames.append(current)
    if raw is not None:
        calibrated = rows.assign(track=track.name, model="selected_calibrated", fold=fold)
        calibrated[list(QCOLS)] = safe_prediction(raw + offsets, len(rows))
        calibrated["route"] = frames[[frame.model.iat[0] for frame in frames].index("selected_raw")].route.to_numpy()
        frames.append(calibrated)
    return frames


def build_tracks(book, monthly_rows, hourly_rows, paired_rows, roles, bank, threads, plan, path):
    monthly = basic_track(book, "monthly", monthly_rows.loc[monthly_rows.task.eq("net_point")], roles,
                          bank, threads, plan, "month", path / "monthly_alt", MONTH_BLOCKS, plan["alt_families"])
    month_ablations(book, monthly, monthly_rows, roles, bank, threads, plan)
    specialists(book, monthly, bank, threads)
    monthly.candidates.extend(blend_search(book, monthly.candidates, monthly.train, monthly.tune))
    month_direct = best(monthly.candidates)

    hourly = basic_track(book, "hourly", hourly_rows.loc[hourly_rows.kind.eq("point")], roles, bank, threads,
                         plan, "hour", path / "hourly_alt", SMALL_BLOCKS, plan["alt_families"])
    hourly_ablations(book, hourly, bank, threads)
    hourly.candidates.extend(blend_search(book, hourly.candidates, hourly.train, hourly.tune))
    # A shift route is defined only for the historical hourly task, not for monthly hours.
    historical_hour = best([candidate for candidate in hourly.candidates
                            if candidate.family not in {"Shift CatBoost", "Ensemble"}])

    hours = paired_rows.assign(target_value=paired_rows.target_value / paired_rows.hours)
    pair_month = basic_track(book, "paired_month", paired_rows, roles, bank, threads, plan,
                             "paired", path / "paired_month_alt", SMALL_BLOCKS, plan["alt_families"])
    pair_hour = basic_track(book, "paired_hour", hours, roles, bank, threads, plan,
                            "paired", path / "paired_hour_alt", SMALL_BLOCKS, plan["alt_families"])
    views = {"hourly": {"direct_hour_selected": historical_hour}}
    views_paired, direct_hour = pair_candidates(book, pair_month, pair_hour, monthly, hourly, month_direct,
                                               historical_hour, bank, threads)
    views.update(views_paired)
    views["monthly"] = monthly_routes(book, monthly, month_direct, direct_hour, blind(paired_rows))
    # The sensitivity scenario has a separate role and cannot be selected as the winner.
    monthly.candidates.extend([views["monthly"][name] for name in ("hour_to_month_fallback", "hybrid_with_month_fallback")])

    rest = []
    for name in sorted(set(monthly_rows.task) - {"net_point"}):
        rest.append(basic_track(book, name, monthly_rows.loc[monthly_rows.task.eq(name)], roles, bank, threads,
                                plan, "endpoint", path / f"{name}_alt", ("conditions", "tfidf", "hybrid")))
    for kind in ("lower", "upper"):
        name = f"hourly_{kind}"
        rest.append(basic_track(book, name, hourly_rows.loc[hourly_rows.kind.eq(kind)], roles, bank, threads,
                                plan, "endpoint", path / f"{name}_alt", ("conditions", "tfidf", "hybrid")))
    return [track for track in [monthly, hourly, pair_month, pair_hour, *rest] if track], views


def frozen_models(track, aliases):
    leader = best(track.candidates)
    ordered = {fit.name: fit for fit in track.candidates}
    ordered.update(aliases)
    ordered.update(baseline=track.baseline, selected_raw=leader)
    offsets, status = calibration(leader, track.cal)
    closed = {"track": track.name, "winner": leader.name, "baseline": track.baseline.name,
              "candidates": {name: fit.lock() for name, fit in ordered.items()},
              "calibration": {"status": status, "offsets": offsets,
                              "vacancies": int(track.cal.vacancy.nunique()), "groups": int(track.cal.group.nunique())}}
    return ordered, closed


def probe_rows(probes, left=True):
    values = probes.original if left else probes.counterfactual
    rows = pd.DataFrame({"vacancy": values.to_numpy(), "profession": "", "city": "", "mode": "regular",
                         "hours": 160., "hours_low": 160., "hours_high": 160., "independent_hours": np.nan})
    return rows


def check_probes(book, probes, bank, models, cards, conditions, text, embeddings, path):
    a, b = probe_rows(probes), probe_rows(probes, False)
    result = []
    preprocessed = {"card_before_projection": cards, "conditions_before_projection": conditions,
                    "cleaned_text": text.to_frame()}
    preprocessed.update({f"{name}_before_projection": pd.DataFrame(matrix, index=text.index)
                         for name, matrix in embeddings.items()})
    for name, block in preprocessed.items():
        left, right = block.loc[a.vacancy].reset_index(drop=True), block.loc[b.vacancy].reset_index(drop=True)
        identical = left.eq(right).all(axis=1)
        result.extend({"fold": book.fold, "check": "before_projection", "track": "", "candidate": name,
                       "probe": probe, "equal": bool(match), "max_delta": 0. if match else np.nan,
                       "tolerance": 0.} for probe, match in zip(probes.probe, identical))
    feature_tolerance = 8 * np.finfo(np.float32).eps
    prediction_tolerance = 1e-6
    for name, x in bank.items():
        first = x.loc[a.vacancy.to_numpy()].reset_index(drop=True)
        second = x.loc[b.vacancy.to_numpy()].reset_index(drop=True)
        numeric = first.select_dtypes(include=np.number).columns
        categorical = first.columns.difference(numeric)
        delta = np.abs(first[numeric].to_numpy(dtype=float) - second[numeric].to_numpy(dtype=float))
        maximum = delta.max(axis=1) if len(numeric) else np.zeros(len(first))
        equal = first[categorical].eq(second[categorical]).all(axis=1).to_numpy() & (maximum <= feature_tolerance)
        result.extend({"fold": book.fold, "check": "features", "track": "", "candidate": name,
                       "probe": probe, "equal": bool(match), "max_delta": diff, "tolerance": feature_tolerance}
                      for probe, match, diff in zip(probes.probe, equal, maximum))
    for track_name, portfolios in models.items():
        for name, fit in portfolios.items():
            delta = np.abs(fit.predict(a) - fit.predict(b)).max(axis=1)
            result.extend({"fold": book.fold, "check": "prediction", "track": track_name, "candidate": name,
                           "probe": probe, "equal": diff <= prediction_tolerance, "max_delta": diff,
                           "tolerance": prediction_tolerance}
                          for probe, diff in zip(probes.probe, delta))
    checks = pd.DataFrame(result)
    checks.to_csv(path, index=False, lineterminator="\n")
    if not checks.equal.all():
        raise ValueError(f"Salary substitution changed {int((~checks.equal).sum())} checks in fold {book.fold}")
    return checks


def verify_refit(book, track, bank, threads):
    book.track = track.name
    results = []
    for fitted in (track.baseline, cat_reference(track)):
        if (fitted is None or fitted.family != "CatBoost" or "block" not in fitted.params or
                not fitted.name.startswith(("fixed_", "optuna_"))):
            continue
        start, process = time.perf_counter(), time.process_time()
        params = fitted.params
        fixed = fit_cat(bank[params["block"]], track.train, params["catboost"], threads, params["seed"])
        wall, cpu = time.perf_counter() - start, time.process_time() - process
        pred = safe_prediction(fixed(blind(track.tune)), len(track.tune))
        delta = float(np.max(np.abs(fitted.val_prediction - pred))) if len(pred) else 0.
        book.record(fitted.name, "CatBoost", "fixed_refit", track.train, track.tune, params,
                    prediction=pred, wall=wall, cpu=cpu)
        results.append({"fold": book.fold, "track": track.name, "candidate": fitted.name,
                        "wall_seconds": wall, "cpu_seconds": cpu, "max_tune_delta": delta})
        if delta > 1e-6:
            raise ValueError(f"Fixed refit differs in fold {book.fold}/{track.name}/{fitted.name}: {delta}")
    return results


def run_fold(fold, output, cache, work, plan, threads, reuse_search):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=threads):
        return fold_study(fold, output, cache, work, plan, threads, reuse_search)


def fold_study(fold, output, cache, work, plan, threads, reuse_search):
    path = work / f"fold_{fold}"
    path.mkdir(parents=True, exist_ok=True)
    frozen_path = path / "fold_complete.json"
    if frozen_path.exists():
        return json.loads(frozen_path.read_text(encoding="utf-8"))
    prior = reuse_search / f"fold_{fold}/trials.csv" if reuse_search else None
    book = Book(path / "trials.csv", fold, prior)
    start, process = time.perf_counter(), time.process_time()
    monthly = load_rows(output / "monthly.csv")
    hourly = load_rows(output / "hourly.csv")
    paired = load_rows(output / "paired.csv")
    split = read(output / "split_ids.csv")
    roles = split.loc[split.fold.eq(fold)].set_index("group").split
    if not roles.index.is_unique or set(roles) != {"train", "tune", "calibration", "test"}:
        raise ValueError(f"Invalid split in fold {fold}")
    text = pd.read_parquet(cache / "text.parquet")["text"]
    cards = pd.read_parquet(cache / "cards.parquet")
    conditions = pd.read_parquet(cache / "conditions.parquet")
    embeddings = load_embeddings(text, cache)
    union = pd.concat([monthly[["group", "vacancy"]], hourly[["group", "vacancy"]]]).drop_duplicates()
    vocab_ids = np.sort(union.loc[union.group.map(roles).eq("train"), "vacancy"].unique())
    vocab_start, vocab_cpu = time.perf_counter(), time.process_time()
    bank, projectors = feature_bank(cards, conditions, text, embeddings, vocab_ids)
    transform = {"wall_seconds": time.perf_counter() - vocab_start, "cpu_seconds": time.process_time() - vocab_cpu,
                 "train_vacancies": len(vocab_ids)}
    tracks, views = build_tracks(book, monthly, hourly, paired, roles, bank, threads, plan, path)
    models, locks = {}, {}
    for track in tracks:
        bundle, lock = frozen_models(track, views.get(track.name, {}))
        models[track.name], locks[track.name] = bundle, lock
    dump(path / "selection_lock.json", {"fold": fold, "transforms": transform, "tracks": locks})
    print(f"fold {fold}: all models and calibration locked", flush=True)
    probes = read(output / "probe_pairs.csv")
    check_probes(book, probes, bank, models, cards, conditions, text, embeddings, path / "invariance.csv")

    refits = []
    for track in tracks[:4]:
        refits.extend(verify_refit(book, track, bank, threads))
    pd.DataFrame(refits).to_csv(path / "refit.csv", index=False, lineterminator="\n")
    forecasts = []
    replay = {"fold": fold, "projectors": projectors, "vocabulary_train_vacancies": vocab_ids, "tracks": {}}
    for track in tracks:
        name = track.name
        forecasts.extend(predict_scope(track, models[name], locks[name], fold, paired.vacancy.unique()))
        members = {member: fit.predict for member, fit in models[name].items()
                   if member in {"baseline", "selected_raw", "direct_monthly", "hybrid_with_month_fallback",
                                 "direct_hour_same_train", "direct_month_same_train", "hybrid_selected"}}
        replay["tracks"][name] = {"members": members, "blind": blind(track.test),
                                  "calibration": locks[name]["calibration"]["offsets"]}
    predictions = pd.concat(forecasts, ignore_index=True)
    predictions.to_csv(path / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False,
                       lineterminator="\n")
    with (path / "frozen_models.pkl").open("wb") as file:
        cloudpickle.dump(replay, file)
    result = {"fold": fold, "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - process,
              "files": {name: sha(path / name) for name in ("selection_lock.json", "trials.csv", "invariance.csv",
                                                            "refit.csv", "predictions.csv.gz", "frozen_models.pkl")}}
    dump(frozen_path, result)
    print(f"fold {fold} complete in {result['wall_seconds']:.1f} s", flush=True)
    return result


def versions():
    found = {"python": sys.version, "platform": platform.platform()}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "catboost", "optuna", "lightgbm", "xgboost",
                    "autogluon.tabular", "torch", "transformers", "pyarrow", "cloudpickle", "nbformat", "nbclient"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def join_results(output, work, summaries, config):
    paths = [work / f"fold_{fold}" for fold in sorted(item["fold"] for item in summaries)]
    frames = [read(path / "predictions.csv.gz") for path in paths]
    forecasts = pd.concat(frames, ignore_index=True)
    if forecasts.duplicated(KEYS).any():
        raise ValueError("Duplicated predictions")
    forecasts.to_csv(output / "predictions_oof.csv.gz", compression={"method": "gzip", "mtime": 0},
                     lineterminator="\n", index=False)
    for name in ("trials.csv", "invariance.csv", "refit.csv"):
        frame = pd.concat([read(path / name) for path in paths], ignore_index=True)
        frame.to_csv(output / name, index=False, lineterminator="\n")
    dump(output / "selection_lock.json", [json.loads((path / "selection_lock.json").read_text(encoding="utf-8"))
                                           for path in paths])
    dump(output / "training_manifest.json", {"folds": summaries, "configuration": config, "environment": versions(),
         "local_packages": str(work.relative_to(ROOT)), "predictions_sha256": sha(output / "predictions_oof.csv.gz")})
    requests = []
    for track in ("paired_hour", "paired_month"):
        for model in ("direct_hour_same_train", "direct_hour_expanded", "direct_month_full_train", "hybrid_selected",
                      "direct_hour_historical", "hybrid_equal"):
            requests.append((track, model, "direct_month_same_train"))
        requests.append((track, "direct_hour_expanded", "direct_hour_same_train"))
        requests.append((track, "hybrid_selected", "direct_month_full_train"))
    for model in ("hybrid_with_month_fallback", "hour_to_month_fallback", "fixed176_sensitivity", "selected_raw"):
        requests.append(("monthly", model, "direct_monthly"))
    for model in ("hour_shift_divide", "hour_shift_divide_inverse_hours", "hour_native_only"):
        requests.append(("hourly", model, "direct_hour_selected"))
    for track in forecasts.track.unique():
        requests.append((track, "selected_calibrated", "selected_raw"))
    pd.DataFrame(requests, columns=["track", "model", "comparator"]).to_csv(output / "comparison_requests.csv",
                                                                            lineterminator="\n", index=False)


def run(output, cache, work, workers, threads, smoke, folds, reuse_search=None):
    verify_inputs(output, cache)
    work.mkdir(parents=True, exist_ok=True)
    plan = SMOKE if smoke else FULL
    config = {"seed": SEED, "threads": threads, "workers": workers, "budgets": plan, "month_blocks": MONTH_BLOCKS,
              "paired_and_hourly_blocks": SMALL_BLOCKS, "criterion": "validation mean raw-unit pinball",
              "primary_release": "selected_raw with calibration reported separately", "fixed_176": "sensitivity only",
              "model_code_sha256": {name: sha(ROOT / name) for name in (
                  "utils/benchmark_month_hour_hybrid.py", "utils/month_hour_models.py", "utils/month_hour_features.py",
                  "utils/month_hour_alternatives.py") if (ROOT / name).is_file()}}
    if reuse_search:
        config["reused_search"] = {"directory": reuse_search.relative_to(ROOT).as_posix(),
                                   "fold_trial_sha256": {str(fold): sha(reuse_search / f"fold_{fold}/trials.csv")
                                                         for fold in folds}}
    lock = work / "run_config.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != json.loads(json.dumps(config)):
        raise ValueError("This staging directory belongs to a different experiment configuration")
    dump(lock, config)
    if not smoke:
        dump(output / "search_protocol.json", config)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        processes = [pool.submit(run_fold, fold, output, cache, work, plan, threads, reuse_search) for fold in folds]
        results = [job.result() for job in as_completed(processes)]
    join_results(output if not smoke else work, work, sorted(results, key=lambda row: row["fold"]), config)


def replay(output, work):
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    threads = manifest["configuration"]["threads"]
    if "torch" in manifest["configuration"]["budgets"]["alt_families"] and manifest["environment"]["torch"]:
        import torch

        torch.set_num_threads(threads)
    path = output / "predictions_oof.csv.gz"
    if sha(path) != manifest["predictions_sha256"]:
        raise ValueError("Replay forecast hash differs from the training manifest")
    with threadpool_limits(limits=threads):
        details = replay_packages(manifest, read(path), work, threads)
    pd.DataFrame(details).to_csv(output / "fixed_replay.csv", index=False, lineterminator="\n")
    print(f"Replayed {len(details)} frozen fold/track/model combinations with {threads} threads", flush=True)


def replay_packages(manifest, expected, work, threads):
    for name in QCOLS:
        expected[name] = pd.to_numeric(expected[name], errors="raise")
    details = []
    for item in manifest["folds"]:
        fold = item["fold"]
        package = work / f"fold_{fold}/frozen_models.pkl"
        if sha(package) != item["files"]["frozen_models.pkl"]:
            raise ValueError(f"Replay package hash mismatch in fold {fold}")
        with package.open("rb") as file:
            fitted = cloudpickle.load(file)
        for track, data in fitted["tracks"].items():
            for name, predict in data["members"].items():
                names = [name, "selected_calibrated"] if name == "selected_raw" else [name]
                start = time.perf_counter()
                before = safe_prediction(predict(data["blind"]), len(data["blind"]))
                for alias in names:
                    saved = expected.loc[expected.fold.eq(fold) & expected.track.eq(track) & expected.model.eq(alias)]
                    row_keys = ["source", "id", "scenario"]
                    if not saved[row_keys].reset_index(drop=True).equals(data["blind"][row_keys].reset_index(drop=True)):
                        raise ValueError(f"Replay keys differ for {fold}/{track}/{alias}")
                    values = safe_prediction(before + data["calibration"], len(before)) if alias.endswith("calibrated") else before
                    delta = float(np.max(np.abs(values - saved[list(QCOLS)].to_numpy())))
                    if delta > 1e-6:
                        raise ValueError(f"Replay differs for {fold}/{track}/{alias}: {delta}")
                    details.append({"fold": fold, "track": track, "model": alias, "scenarios": len(saved),
                                    "threads": threads, "max_absolute_delta": delta,
                                    "wall_seconds": time.perf_counter() - start})
    return details


def pilot(output, cache, threads):
    verify_inputs(output, cache)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    labels = load_rows(output / "monthly.csv")
    split = read(output / "split_ids.csv")
    roles = split.loc[split.fold.eq(0)].set_index("group").split
    train, tune, _, _ = parts(labels.loc[labels.task.eq("net_point")], roles)
    bank = {"conditions": pd.read_parquet(cache / "cards.parquet").join(pd.read_parquet(cache / "conditions.parquet"))}
    book = Book(output / "pilot_trials.csv", 0)
    book.track = "monthly"
    with threadpool_limits(limits=threads):
        portfolio(book, bank, train, tune, threads, ("conditions",), 10, 0, 0)
    trial = read(output / "pilot_trials.csv")
    values = pd.to_numeric(trial.loc[trial.stage.eq("optuna_screen"), "wall_seconds"])
    dump(output / "pilot_timing.json", {"held_scored": False, "threads": threads, "n_trials": len(values),
                                       "median_wall_seconds": values.median(), "p90_wall_seconds": values.quantile(.9),
                                       "sum_wall_seconds": values.sum()})
    print(f"Pilot: {len(values)} group-validation fits; median {values.median():.2f}s, p90 {values.quantile(.9):.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "run", "replay"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=WORK)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--reuse-search", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    output, cache = args.output.resolve(), args.cache.resolve()
    if args.action == "replay" and args.work is None:
        metadata = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
        work = ROOT / metadata["local_packages"]
    else:
        work = (args.work or (WORK / "full")).resolve()
    if args.action == "pilot":
        pilot(output, cache, args.threads)
    elif args.action == "replay":
        replay(output, work)
    else:
        reuse = args.reuse_search.resolve() if args.reuse_search else None
        run(output, cache, work, args.workers, args.threads, args.smoke, args.folds, reuse)


if __name__ == "__main__":
    main()
