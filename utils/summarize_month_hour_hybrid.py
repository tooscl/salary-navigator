"""Score the frozen monthly/hourly experiment on common held-out scenarios."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_gold import Gold, scenario


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ML/experiments/2026-12-03_salary_month_hour_hybrid"
KEY = ["source", "id", "scenario"]
QCOLS = ["p25", "p50", "p75"]
QUANTILES = np.array([0.25, 0.50, 0.75])
SEED = 261203
BOOTSTRAP_REPEATS = 3000
COUNT_COLUMNS = ["n_vacancies", "n_employers", "n_groups", "n_scenarios"]
METRIC_COLUMNS = [
    "pinball_p25", "pinball_p50", "pinball_p75", "pinball", "mae", "mape",
    "mape_n_vacancies", "medae", "coverage", "coverage_deviation", "width",
]


def read_table(path):
    return pd.read_csv(path, dtype={key: str for key in [*KEY, "group", "employer"]}, low_memory=False)


def normalized(rows):
    rows = rows.copy()
    if "scenario" not in rows:
        rows["scenario"] = "1"
    rows["scenario"] = rows.scenario.fillna("1").astype(str)
    if "weight" not in rows:
        rows["weight"] = 1.0
    for column in ("source", "id", "group", "employer"):
        if column in rows:
            rows[column] = rows[column].fillna("").astype(str)
    return rows


def check_keys(rows, columns, label):
    if rows.duplicated(columns).any():
        raise ValueError(f"{label} contains repeated keys {columns}")


def verify_split(forecasts, split_path):
    if not split_path.is_file():
        return "missing_split_artifact"
    split = read_table(split_path)
    check_keys(split, ["fold", "group"], "Split")
    held = split.loc[split.split.eq("test"), ["fold", "group"]]
    check_keys(held, ["group"], "Held split")
    expected_fold = forecasts.group.map(held.set_index("group").fold)
    if expected_fold.isna().any() or not np.array_equal(expected_fold, forecasts.fold):
        raise ValueError("A forecast group is not held out in its declared fold")
    if not pd.MultiIndex.from_frame(split[["fold", "group"]]).is_unique:
        raise ValueError("Groups cross data roles")
    return "verified"


def verify_vacancy_split(output, forecasts):
    path = output / "split_vacancies.csv.gz"
    if not path.is_file():
        return "missing_vacancy_split_artifact"
    vacancies = normalized(read_table(path))
    check_keys(vacancies, ["fold", *KEY[:2]], "Vacancy split")
    for fold, part in vacancies.groupby("fold"):
        for column in ("group", "employer"):
            identified = part.loc[part[column].ne("")]
            if identified.groupby(column).split.nunique().gt(1).any():
                raise ValueError(f"{column} overlaps data roles in fold {fold}")
    held = vacancies.loc[vacancies.split.eq("test"), [*KEY[:2], "fold", "group"]]
    check_keys(held, KEY[:2], "Held vacancies")
    if len(held) != len(vacancies[KEY[:2]].drop_duplicates()):
        raise ValueError("Every vacancy must be held out once")
    predicted = forecasts[[*KEY[:2], "fold", "group"]].drop_duplicates()
    membership = predicted.merge(held, how="left", on=[*KEY[:2], "fold", "group"], validate="one_to_one", indicator=True)
    if membership._merge.ne("both").any():
        raise ValueError("A prediction does not match the held-out vacancy, group, and fold")
    return "verified"


def cohorts(directory, forecasts):
    """Use frozen labels as the denominator, even when a model declined to score."""
    override = directory / "eligible_test.csv"
    if override.is_file():
        return {key: (normalized(part), override.name) for key, part in read_table(override).groupby("track")}
    available = {}
    monthly_path = directory / "monthly.csv"
    if monthly_path.is_file():
        rows = normalized(read_table(monthly_path))
        for task, part in rows.groupby("task"):
            available["monthly" if task == "net_point" else task] = part, monthly_path.name
    pair_path = directory / "paired.csv"
    if pair_path.is_file():
        rows = normalized(read_table(pair_path))
        if (rows.hours <= 0).any() or rows.hours.isna().any():
            raise ValueError("The paired denominator contains invalid paid hours")
        available["paired_month"] = rows, pair_path.name
        available["paired_hour"] = rows.assign(target_value=rows.target_value / rows.hours), pair_path.name
    hourly_path = directory / "hourly.csv"
    if hourly_path.is_file():
        rows = normalized(read_table(hourly_path))
        for kind, part in rows.groupby("kind"):
            available["hourly" if kind == "point" else f"hourly_{kind}"] = part, hourly_path.name
    for track, part in forecasts.groupby("track"):
        if track not in available:
            available[track] = part.drop_duplicates(KEY), "union_of_observed_forecast_rows"
    return available


def population(track, part):
    if track in ("monthly", "paired_month", "net_lower", "net_upper"):
        return "month"
    if track.startswith("hourly") or track.startswith("paired_hour"):
        return "hour"
    if track.startswith(("gross_", "unknown_")):
        return "unknown"
    return str(part.unit.dropna().iat[0]) if "unit" in part and part.unit.notna().any() else "unknown"


def validated_models(truth, forecasts):
    check_keys(truth, KEY, "Frozen eligible scenarios")
    check_keys(forecasts, ["model", *KEY], "Predictions")
    idx = pd.MultiIndex.from_frame(truth[KEY])
    models = {}
    for model, result in forecasts.groupby("model", sort=True):
        rows = idx.get_indexer(pd.MultiIndex.from_frame(result[KEY]))
        if (rows < 0).any():
            raise ValueError(f"{model} forecasted rows outside the declared evaluation cohort")
        linked = truth.iloc[rows]
        if not np.allclose(linked.target_value, result.target_value, rtol=0, atol=1e-6, equal_nan=True):
            raise ValueError(f"{model} forecasts and frozen targets disagree")
        if not np.allclose(linked.weight, result.weight, rtol=0, atol=1e-8):
            raise ValueError(f"{model} forecasts and frozen scenario weights disagree")
        if not np.array_equal(linked.group, result.group):
            raise ValueError(f"{model} forecasts and frozen groups disagree")
        values = result[QCOLS].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if np.isinf(values).any() or (finite.any(axis=1) & ~finite.all(axis=1)).any():
            raise ValueError(f"{model} needs all three quantiles or three missing values")
        if (np.diff(values[finite.all(axis=1)], axis=1) < -1e-8).any():
            raise ValueError(f"{model} contains crossing quantiles")
        predictions = np.full((len(truth), 3), np.nan)
        predictions[rows] = values
        models[model] = predictions
    return models


def text_values(rows, column):
    return rows[column].fillna("").astype(str).str.strip() if column in rows else pd.Series("", index=rows.index)


def bool_values(rows, column, value=True):
    wanted = {"true", "1", "yes"} if value else {"false", "0", "no"}
    return text_values(rows, column).str.lower().isin(wanted)


def eligible_slices(rows):
    profession = text_values(rows, "profession")
    origin = text_values(rows, "origin")
    mode = text_values(rows, "mode").str.lower()
    hour_origin = text_values(rows, "hour_origin")
    masks = {
        "all": pd.Series(True, index=rows.index),
        "identified": text_values(rows, "employer").ne(""),
        "cashier": profession.str.contains(r"кассир", case=False, regex=True),
        "confirmed": bool_values(rows, "confirmed"),
        "assumed": bool_values(rows, "confirmed", False),
        "native_hour": origin.eq("native_hour"),
        "remote": mode.eq("remote"),
        "rotation": mode.isin(["rotation", "watch", "vahta"]) | bool_values(rows, "rotation_context"),
        "part_time": mode.isin(["part_time", "part-time"]),
        "no_salary_text": bool_values(rows, "raw_amount_detected", False),
        "exact_quote": text_values(rows, "shape").eq("exact"),
        "closed_range_quote": text_values(rows, "shape").eq("range"),
        "different_pay_quote": text_values(rows, "quote_link").eq("different_amount"),
        "one_matching_salary_bound": text_values(rows, "quote_link").eq("one_matching_bound"),
    }
    if "hours_low" in rows and "hours_high" in rows:
        lower = pd.to_numeric(rows.hours_low, errors="coerce")
        upper = pd.to_numeric(rows.hours_high, errors="coerce")
        masks["hours_range"] = (upper > lower) & (lower > 0)
        masks["hours_exact"] = (upper == lower) & (lower > 0)
    independent = pd.to_numeric(rows.get("independent_hours", np.nan), errors="coerce")
    masks["independent_hours"] = hour_origin.ne("") | (independent > 0)
    for value in sorted(set(hour_origin) - {""}):
        masks[f"hour_origin:{value}"] = hour_origin.eq(value)
    for value, count in profession.value_counts().items():
        if value and count >= 10:
            masks[f"profession:{value}"] = profession.eq(value)
    return {key: value.to_numpy(dtype=bool) for key, value in masks.items() if value.any()}


def populations(rows):
    return {
        "n_vacancies": int(rows[KEY[:2]].drop_duplicates().shape[0]),
        "n_scenarios": int(len(rows)),
        "n_employers": int(rows.loc[rows.employer.ne(""), "employer"].nunique()),
        "n_groups": int(rows.group.nunique()),
    }


def full_scenarios(rows, mask):
    """A vacancy enters a metric only if all its eligible scenarios are present."""
    codes = rows["_vacancy_code"].to_numpy()
    missing = np.bincount(codes[~mask], minlength=int(codes.max()) + 1)
    return mask & (missing[codes] == 0)


def scenario_weights(rows):
    codes = rows["_vacancy_code"].to_numpy()
    weights = rows.weight.to_numpy(dtype=float)
    return weights / np.bincount(codes, weights=weights, minlength=int(codes.max()) + 1)[codes]


def losses(target, prediction):
    residual = target[:, None] - prediction
    return np.maximum(QUANTILES * residual, (QUANTILES - 1) * residual)


def score(rows, prediction):
    if not len(rows):
        return {name: np.nan for name in METRIC_COLUMNS}
    target = rows.target_value.to_numpy(dtype=float)
    weights = scenario_weights(rows)
    pinball = np.average(losses(target, prediction), weights=weights, axis=0)
    error = np.abs(target - prediction[:, 1])
    pos = target > 0
    median = error.argsort()
    median_position = np.searchsorted(np.cumsum(weights[median]), weights.sum() / 2)
    coverage = np.average((prediction[:, 0] <= target) & (target <= prediction[:, 2]), weights=weights)
    return dict(zip(METRIC_COLUMNS[:3], pinball)) | {
        "pinball": pinball.mean(), "mae": np.average(error, weights=weights),
        "mape": np.average(error[pos] / target[pos], weights=weights[pos]) if pos.any() else np.nan,
        "mape_n_vacancies": int(rows.loc[pos, "_vacancy_code"].nunique()),
        "medae": error[median[median_position]], "coverage": coverage,
        "coverage_deviation": abs(coverage - .50),
        "width": np.average(prediction[:, 2] - prediction[:, 0], weights=weights),
    }


@lru_cache(maxsize=2)
def multiplicities(n_groups, repeats):
    """Each draw is compressed to one multiplicity per employer component."""
    rng = np.random.default_rng(SEED)
    counts = np.empty((repeats, n_groups), dtype=float)
    for row in counts:
        row[:] = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
    return counts


def paired_bootstrap(rows, candidate, baseline, repeats):
    weight = scenario_weights(rows)
    target = rows.target_value.to_numpy(dtype=float)
    delta = (losses(target, candidate) - losses(target, baseline)).mean(axis=1)
    groups, keys = pd.factorize(rows.group, sort=True)
    if len(keys) < 2:
        return np.nan, np.nan
    numerator = np.bincount(groups, weights=delta * weight)
    denominator = np.bincount(groups, weights=weight)
    samples = multiplicities(len(keys), repeats) @ np.column_stack([numerator, denominator])
    return np.quantile(samples[:, 0] / samples[:, 1], [.025, .975])


def gold_scale(rows, unit, gold):
    if not gold.offers:
        return {}, "gold_archive_unavailable"
    if unit == "hour" and {"kind", "origin", "hours", "amount_original"} <= set(rows):
        scales = gold.hourly(rows.to_dict("records"))
    elif unit == "month" and ("kind" not in rows or rows.kind.eq("point").all()):
        supported = rows.loc[rows.tax.eq("net")] if "tax" in rows else rows
        scales = gold.published(supported.to_dict("records"), "point__month", "target_value")
    else:
        return {}, "no_compatible_gold_target_and_unit"
    return scales, "" if scales else "no_equal_gold_id_target_unit_and_hours"


def normalized_gold(rows, predictions, scales):
    if not scales or not len(rows):
        return np.nan, 0
    scale = np.array([scales.get(scenario(row), np.nan) for row in rows.to_dict("records")])
    matched = full_scenarios(rows, np.isfinite(scale))
    if not matched.any():
        return np.nan, 0
    gold_rows = rows.loc[matched]
    target = gold_rows.target_value.to_numpy(dtype=float)
    pinball = losses(target, predictions[matched]).mean(axis=1) / scale[matched]
    return np.average(pinball, weights=scenario_weights(gold_rows)), int(gold_rows["_vacancy_code"].nunique())


def compare_requests(directory, track, models):
    pairs = {(model, "baseline"): None for model in models if model != "baseline" and "baseline" in models}
    if {"selected_raw", "selected_calibrated"} <= set(models):
        pairs[("selected_calibrated", "selected_raw")] = None
    if (path := directory / "comparison_requests.csv").is_file():
        requests = read_table(path)
        for row in requests.loc[requests.track.isin([track, "*"])].itertuples():
            if {row.model, row.comparator} <= set(models) and row.model != row.comparator:
                scope = getattr(row, "scope", "")
                pairs[(row.model, row.comparator)] = scope if pd.notna(scope) and scope else None
    return pairs


def pair_record(rows, forecast, baseline, scales, repeats):
    if not len(rows):
        return {"status": "no_common_complete_vacancies", **populations(rows)}
    est, ref = score(rows, forecast), score(rows, baseline)
    low, high = paired_bootstrap(rows, forecast, baseline, repeats)
    gold, n_gold = normalized_gold(rows, forecast, scales)
    gold_ref, _ = normalized_gold(rows, baseline, scales)
    return {
        "status": "complete", **populations(rows), **est,
        **{f"comparator_{key}": val for key, val in ref.items()},
        "delta": est["pinball"] - ref["pinball"],
        "relative_gain": 1 - est["pinball"] / ref["pinball"] if ref["pinball"] else np.nan,
        "ci_low": low, "ci_high": high, "n_gold": n_gold,
        "gold_pinball": gold, "comparator_gold_pinball": gold_ref,
    }


def analyze_track(directory, track, forecasts, eligible, denominator, gold, repeats, working_population):
    evaluable = np.isfinite(eligible.target_value) & (eligible.weight > 0)
    labels = eligible.loc[evaluable].copy()
    if labels.empty:
        raise ValueError(f"{track} has predictions but no eligible labels")
    if labels[KEY[:2] + ["group"]].eq("").any().any():
        raise ValueError(f"{track} has missing evaluation keys or groups")
    labels["_vacancy_code"] = pd.factorize(pd.MultiIndex.from_frame(labels[KEY[:2]]))[0]
    if not np.allclose(labels.groupby("_vacancy_code").weight.sum(), 1, atol=1e-6):
        raise ValueError(f"{track} frozen scenarios must have total weight 1 per vacancy")
    models = {name: values[evaluable.to_numpy()] for name, values in validated_models(eligible, forecasts).items()}
    pairs = compare_requests(directory, track, models)
    unit = population(track, labels)
    scales, gold_reason = gold_scale(labels, unit, gold)
    base = {"track": track, "metric_unit": unit, "denominator_source": denominator,
            "n_monthly_working_vacancies": working_population}
    records, paired, gold_records, sensitivity = [], [], [], []
    for scope, mask in eligible_slices(labels).items():
        rows = labels.loc[mask]
        totals = {f"n_eligible_{key[2:]}": val for key, val in populations(rows).items()}
        meta = {**base, "scope": scope, **totals}
        complete = {}
        predictions = {model: values[mask] for model, values in models.items()}
        for model, values in predictions.items():
            seen = np.isfinite(values).all(axis=1)
            valid = full_scenarios(rows, seen)
            complete[model] = valid
            case = rows.loc[valid]
            coverage = populations(case)
            record = {"model": model, **meta, **coverage}
            records.append({
                **record, "n_predicted_scenarios": int(seen.sum()),
                "n_partial_vacancies": int(rows.loc[seen & ~valid, "_vacancy_code"].nunique()),
                "prediction_availability": coverage["n_vacancies"] / totals["n_eligible_vacancies"],
                "share_of_monthly_working_population": (
                    coverage["n_vacancies"] / working_population
                    if working_population and unit != "hour" and scope == "all" else np.nan
                ),
                **score(case, values[valid]),
            })
            if scope == "all" or scales:
                gold_score, n_gold = normalized_gold(case, values[valid], scales)
                gold_records.append({**record, "n_gold_vacancies": n_gold, "scaled_pinball": gold_score,
                                     "reason": "" if n_gold else gold_reason or "no_complete_gold_predictions"})
            if track == "paired_hour" and scope == "hours_range" and len(case):
                for endpoint, hours in (("minimum_hours", case.hours_low), ("maximum_hours", case.hours_high)):
                    alternative = case.assign(target_value=case.target_value * case.hours / hours)
                    sensitivity.append({
                        **record, "hours_scenario": endpoint, "forecast_policy": "frozen_midpoint_forecasts",
                        **score(alternative, values[valid]),
                    })
        for (model, comparator), requested_scope in pairs.items():
            if requested_scope and requested_scope != scope:
                continue
            if not requested_scope and scope != "all" and not {model, comparator} & {
                "selected_raw", "selected_calibrated", "selected", "hybrid", "routed_hybrid",
                "hybrid_selected", "hybrid_equal", "hybrid_with_month_fallback", "direct_hour_same_train", "direct_monthly",
                "train_text_without_amount", "month_confirmed_only", "best_assumed_weight",
                "best_mode_experts", "best_profession_experts",
            }:
                continue
            both = complete[model] & complete[comparator]
            paired.append({
                **meta, "candidate": model, "comparator": comparator,
                **pair_record(rows.loc[both], predictions[model][both], predictions[comparator][both], scales, repeats),
            })
    return records, paired, gold_records, sensitivity


def uses_shift(fit):
    if fit.get("family") == "Shift CatBoost":
        return True
    params = fit.get("parameters", {})
    children = params.get("components", [])
    if "original" in params:
        children = [*children, params["original"]]
    return any(uses_shift(child) for child in children if isinstance(child, dict))


def resolve_routes(output, forecasts, frozen):
    lock_path = output / "selection_lock.json"
    if not lock_path.is_file():
        return forecasts
    labels = frozen.get("paired_month", (pd.DataFrame(), ""))[0]
    supported = set(zip(labels.source, labels.id)) if len(labels) else set()
    locks = {(entry["fold"], name): row["candidates"]
             for entry in json.loads(lock_path.read_text(encoding="utf-8")) for name, row in entry["tracks"].items()}
    result = forecasts.copy()
    for (fold, track, model), part in forecasts.groupby(["fold", "track", "model"], sort=False):
        names = locks.get((int(fold), track), {})
        fit = names.get("selected_raw" if model == "selected_calibrated" else model, {})
        if track == "monthly" and fit.get("family") == "Month-hour route":
            weight = float(fit["parameters"]["hour_weight"])
            routes = [(("hybrid" if weight < 1 else "converted") if key in supported else "monthly_fallback")
                      for key in zip(part.source, part.id)]
            result.loc[part.index, "route"] = routes
        if track == "hourly" and uses_shift(fit):
            result.loc[part.index, "route"] = np.where(part.independent_hours.gt(0), "shift_used", "direct_hour_fallback")
    return result


def route_coverage(forecasts, metrics, frozen):
    if "route" not in forecasts:
        return pd.DataFrame()
    totals = metrics.loc[metrics.scope.eq("all")].set_index(["track", "model"]).n_eligible_vacancies
    rows = []
    scored = forecasts.loc[forecasts.route.notna() & np.isfinite(forecasts[QCOLS]).all(axis=1)]
    for (track, model, route), part in scored.groupby(["track", "model", "route"]):
        support = populations(part)
        rows.append({"track": track, "model": model, "route": route, **support,
                     "n_eligible_vacancies": int(totals.loc[(track, model)]),
                     "n_prediction_population": populations(frozen[track][0])["n_vacancies"]})
    return pd.DataFrame(rows)


def whole_policy_coverage(routes, task_coverage, working_population):
    records = []
    monthly_auxiliary = task_coverage.loc[~task_coverage.track.isin(["monthly", "paired_month", "paired_hour"])
                                         & ~task_coverage.track.str.startswith("hourly")]
    auxiliary = int(monthly_auxiliary.n_forecast_vacancies.sum())
    for policy in ("direct_monthly", "hour_to_month_fallback", "hybrid_with_month_fallback", "selected_raw"):
        point = routes.loc[routes.track.eq("monthly") & routes.model.eq(policy)]
        if point.empty:
            continue
        converted = int(point.loc[point.route.isin(["converted", "hybrid"]), "n_vacancies"].sum())
        fallback = int(point.loc[point.route.eq("monthly_fallback"), "n_vacancies"].sum())
        direct = int(point.n_vacancies.sum()) - converted
        records.append({"policy": policy, "n_monthly_working_vacancies": working_population,
                        "net_point_converted_or_hybrid": converted, "net_point_direct_or_fallback": direct,
                        "net_point_direct": direct - fallback, "net_point_fallback": fallback,
                        "other_monthly_tasks_direct": auxiliary, "n_forecast_vacancies": direct + converted + auxiliary})
    return pd.DataFrame(records)


def monthly_eligibility(monthly, paired, forecasts, split_path):
    columns = ["source", "id", "group", "employer", "task", "tax", "kind", "shape", "confirmed", "origin",
               "rotation_context", "hour_origin", "hours_low", "hours", "hours_high"]
    table = monthly[columns].copy()
    check_keys(table, KEY[:2], "Working monthly IDs")
    table["train_and_evaluation_label"] = monthly.target_value.gt(0)
    table["forecast_track"] = monthly.task.replace({"net_point": "monthly"})
    pair_ids = pd.MultiIndex.from_frame(paired[KEY[:2]])
    table["paired_schedule_benchmark"] = pd.MultiIndex.from_frame(table[KEY[:2]]).isin(pair_ids)
    table["explicit_paid_month_hours"] = text_values(table, "hour_origin").str.startswith("explicit_paid_month")
    chosen = forecasts.loc[forecasts.model.eq("selected_raw") & ~forecasts.track.str.startswith(("paired_", "hourly"))
                           & np.isfinite(forecasts[QCOLS]).all(axis=1), [*KEY[:2], "track", "route"]]
    check_keys(chosen, KEY[:2], "Selected forecasts on working monthly IDs")
    held = read_table(split_path).query("split == 'test'").set_index("group").fold
    table["held_fold"] = table.group.map(held)
    if table.held_fold.isna().any():
        raise ValueError("An ID in the working cohort has no held-out fold")
    table = table.merge(chosen, left_on=[*KEY[:2], "forecast_track"], right_on=[*KEY[:2], "track"],
                        how="left", validate="one_to_one").drop(columns="track")
    table["selected_forecast_available"] = table.route.notna()
    table["route"] = table.route.fillna("unavailable")
    return table


def summarize(output, repeats=BOOTSTRAP_REPEATS, threads=2):
    forecasts = normalized(read_table(output / "predictions_oof.csv.gz"))
    for extra in ("archived_hourly_oof.csv.gz", "ablation_oof.csv.gz", "shift_control_oof.csv.gz",
                  "monthly_control_oof.csv.gz", "direct_monthly_calibration_oof.csv.gz"):
        if (path := output / extra).exists():
            forecasts = pd.concat([forecasts, normalized(read_table(path))], ignore_index=True)
    split_status = verify_split(forecasts, output / "split_ids.csv")
    vacancy_split_status = verify_vacancy_split(output, forecasts)
    gold = Gold(ROOT / "ML/experiments")
    frozen = cohorts(output, forecasts)
    monthly_path = output / "monthly.csv"
    monthly = normalized(read_table(monthly_path)) if monthly_path.is_file() else None
    working_population = populations(monthly)["n_vacancies"] if monthly is not None else 0
    all_parts = [[], [], [], []]
    with threadpool_limits(limits=threads):
        for track, part in forecasts.groupby("track"):
            eligible, denominator = frozen[track]
            for result, tables in zip(
                all_parts, analyze_track(output, track, part, eligible, denominator, gold, repeats, working_population),
            ):
                result.extend(tables)
    filenames = ["metrics.csv", "paired_comparisons.csv", "metrics_gold.csv", "range_hours_sensitivity.csv"]
    tables = [pd.DataFrame(part) for part in all_parts]
    # Keep header-only CSVs useful to callers when there are no eligible matches.
    empty_headers = [None, ["track", "candidate", "comparator"], None, ["track", "model", "hours_scenario"]]
    for name, table, columns in zip(filenames, tables, empty_headers):
        (table if len(table.columns) else pd.DataFrame(columns=columns)).to_csv(
            output / name, index=False, lineterminator="\n", float_format="%.10g",
        )
    coverage_columns = ["track", "model", "metric_unit", "scope", "denominator_source",
                        "n_monthly_working_vacancies", "share_of_monthly_working_population",
                        "prediction_availability", "n_predicted_scenarios", "n_partial_vacancies",
                        *COUNT_COLUMNS, *(f"n_eligible_{key[2:]}" for key in COUNT_COLUMNS)]
    tables[0][coverage_columns].to_csv(output / "coverage.csv", index=False, lineterminator="\n")
    routed_forecasts = resolve_routes(output, forecasts, frozen)
    routes = route_coverage(routed_forecasts, tables[0], frozen)
    if not routes.empty:
        routes.to_csv(output / "route_coverage.csv", index=False, lineterminator="\n")
    task_coverage = []
    for track, (eligible, source) in frozen.items():
        ready = eligible.loc[np.isfinite(eligible.target_value) & eligible.weight.gt(0)]
        actual = forecasts.loc[forecasts.track.eq(track) & forecasts.model.eq("selected_raw")
                               & np.isfinite(forecasts[QCOLS]).all(axis=1)]
        task_coverage.append({"track": track, "source": source, "metric_unit": population(track, eligible),
                              "n_vacancies": populations(eligible)["n_vacancies"],
                              "n_eligible_vacancies": populations(ready)["n_vacancies"],
                              "n_forecast_vacancies": populations(actual)["n_vacancies"],
                              "n_forecast_labelled_vacancies": populations(actual.loc[actual.target_value.notna()])["n_vacancies"]})
    task_coverage = pd.DataFrame(task_coverage)
    task_coverage.to_csv(output / "task_coverage.csv", index=False, lineterminator="\n")
    whole_policy_coverage(routes, task_coverage, working_population).to_csv(output / "policy_coverage.csv", index=False,
                                                                           lineterminator="\n")
    if monthly is not None and "paired_month" in frozen and split_status == "verified":
        eligibility = monthly_eligibility(monthly, frozen["paired_month"][0], routed_forecasts, output / "split_ids.csv")
        eligibility.to_csv(output / "vacancy_eligibility.csv.gz", index=False, lineterminator="\n",
                           compression={"method": "gzip", "mtime": 0})
    summary = {"split_verification": split_status, "vacancy_split_verification": vacancy_split_status,
               "n_predicted_rows": len(forecasts),
               "n_monthly_working_vacancies": working_population, "bootstrap_repeats": repeats,
               "n_metric_rows": len(tables[0]), "n_paired_rows": len(tables[1])}
    (output / "evaluation_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap-repeats", type=int, default=BOOTSTRAP_REPEATS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(summarize(args.output, args.bootstrap_repeats, args.threads), indent=2))
