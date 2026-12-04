"""Recalculate M5 versus the frozen monthly hybrid on the same held vacancies."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_gold import GOLD_FILE, HOURS_FILE, SCALES_FILE, Gold
from ML.experiment_results import MONTH_DESCRIPTION_REVIEW, MONTH_HOUR, MONTH_LABEL_REVIEW, MONTH_TRAINING_SNAPSHOT, number, read_json
from utils.review_monthly_salary_labels import EXPERIMENTS, HYBRID, sha
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, QCOLS, ROOT, SEED, check_keys, gold_scale, losses, multiplicities,
    normalized, normalized_gold, populations, read_table, scenario_weights, score, verify_vacancy_split,
)


OUTPUT = EXPERIMENTS / "2026-12-04_salary_m5_final_report"
IDS = KEY[:2]
COLUMNS = {"m5": [f"{q}_m5" for q in QCOLS], "hybrid": [f"{q}_hybrid" for q in QCOLS]}
MONTHLY_BASE = "refit_monthly_log_m5"
META = ["group", "weight", "fold"]
PERCENT = {"mape", "medape", "coverage", "coverage_deviation", "availability"}


def load_experiment(name, files, inputs):
    folder = EXPERIMENTS / name
    path = folder / "experiment.json"
    manifest = read_json(path)
    inputs[path] = sha(path)
    for file in files:
        artifact = folder / file
        expected = manifest["artifacts_sha256"][file]
        if sha(artifact) != expected:
            raise ValueError(f"Artifact SHA-256 mismatch: {artifact}")
        inputs[artifact] = expected
    return manifest


def rows_at(folder, name):
    return normalized(read_table(folder / name))


def compare_fields(left, right, fields):
    for field in fields:
        a, b = left[field], right[field]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.allclose(a, b, atol=1e-6, rtol=0, equal_nan=True)
        else:
            same = a.fillna("").to_numpy().tolist() == b.fillna("").to_numpy().tolist()
        if not same:
            raise ValueError(f"Mismatched paired field: {field}")


def paired_predictions(labels, m5, hybrid, routes):
    selection = [*KEY, *META, "target_value", *QCOLS]
    matched = []
    for frame in (m5, hybrid):
        check_keys(frame, KEY, "Monthly forecasts")
        part = labels[KEY].merge(frame[selection], on=KEY, how="left", validate="one_to_one")
        compare_fields(labels, part, ["group", "weight", "target_value"])
        if not np.isfinite(part[QCOLS]).all().all() or (np.diff(part[QCOLS], axis=1) < 0).any():
            raise ValueError("Missing or crossing quantiles on the primary cohort")
        matched.append(part)
    compare_fields(*matched, META)
    combined = labels.copy()
    combined["fold"] = matched[0].fold.to_numpy()
    combined["target_original"] = combined.target_value
    for (model, fields), part in zip(COLUMNS.items(), matched):
        combined[fields] = part[QCOLS].to_numpy()
    return combined.merge(routes, on=KEY, how="left", validate="one_to_one")


def revised_targets(original, labels, split_folder, forecasts=None):
    reference = original.drop(columns=["target_value", "confirmed", "origin"])
    columns = [*KEY, "group", "weight", "target_value", "confirmed", "origin", "shape"]
    changes = labels[columns].merge(reference, on=KEY, how="left", suffixes=("", "_original"), validate="one_to_one")
    compare_fields(changes, changes.rename(columns={"group": "group_label", "weight": "weight_label",
                                                   "group_original": "group", "weight_original": "weight"}),
                   ["group", "weight"])
    if not changes.target_value.gt(0).all() or not np.isfinite(changes[COLUMNS["m5"] + COLUMNS["hybrid"]]).all().all():
        raise ValueError("Revised monthly labels must be positive and have both historical forecasts")
    verify_vacancy_split(split_folder, changes)
    if forecasts is not None:
        replica = changes[KEY].merge(forecasts.query("model == @HYBRID"), on=KEY, validate="one_to_one")
        if len(replica) != len(changes):
            raise ValueError("Revised labels and saved forecasts do not cover the same scenarios")
        compare_fields(replica, changes.rename(columns=dict(zip(COLUMNS["hybrid"], QCOLS))),
                       [*META, "target_value", *QCOLS])
    return changes.drop(columns=["group_original", "weight_original", "shape_original"])


def codes(rows):
    return rows.assign(_vacancy_code=pd.factorize(pd.MultiIndex.from_frame(rows[IDS]))[0])


def weighted_median(values, weight):
    order = np.argsort(values)
    return values[order[np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]]


def model_measures(rows, values):
    y = rows.target_value.to_numpy(dtype=float)
    abs_error = np.abs(y - values[:, 1])
    weights = scenario_weights(rows)
    positive = y > 0
    result = score(rows, values)
    result["medape"] = weighted_median(abs_error[positive] / y[positive], weights[positive])
    result["availability"] = 1.
    quantile_losses = losses(y, values)
    per_row = dict(zip(("pinball_p25", "pinball_p50", "pinball_p75"), quantile_losses.T)) | {
        "pinball": quantile_losses.mean(axis=1), "mae": abs_error, "mape": abs_error / y,
        "coverage": ((values[:, 0] <= y) & (y <= values[:, 2])).astype(float), "width": values[:, 2] - values[:, 0],
    }
    return result, per_row


def group_intervals(rows, new, old):
    weight = scenario_weights(rows)
    groups, keys = pd.factorize(rows.group, sort=True)
    counts = multiplicities(len(keys), BOOTSTRAP_REPEATS)
    group_weight = np.bincount(groups, weights=weight)
    columns = [np.bincount(groups, weights=(new[k] - old[k]) * weight) for k in new]
    samples = (counts @ np.column_stack(columns)) / (counts @ group_weight)[:, None]
    return dict(zip(new, np.quantile(samples, [.025, .975], axis=0).T))


def comparison(rows, cohort, unit, gold):
    rows = codes(rows)
    predictions = {model: rows[cols].to_numpy() for model, cols in COLUMNS.items()}
    m5, old = model_measures(rows, predictions["m5"])
    hybrid, new = model_measures(rows, predictions["hybrid"])
    intervals = group_intervals(rows, new, old)
    counts = populations(rows)
    archive_path = EXPERIMENTS / MONTH_HOUR / "metrics_gold.csv"
    if unit == "month":
        scales, status = gold_scale(rows, unit, gold)
        if not scales and not gold.offers:
            status = "gold_sources_unavailable_locally; see archived metrics_gold.csv"
    else:
        scales, status = {}, "monthly_equivalent_not_native_gold_hour"
    gold_old, n_gold = normalized_gold(rows, predictions["m5"], scales)
    gold_new, _ = normalized_gold(rows, predictions["hybrid"], scales)
    raw_gold_ids = set(rows[IDS].itertuples(index=False, name=None)).intersection(gold.offers)
    gold_status = {"cohort": cohort, "unit": unit, "n_gold_ids_overlap": len(raw_gold_ids) if gold.offers else None,
                   "n_gold": n_gold if gold.offers or unit == "hour" else None,
                   "m5_normalized_pinball": gold_old, "hybrid_normalized_pinball": gold_new,
                   "status": status or "matched", "historical_gold_table": archive_path.relative_to(ROOT).as_posix()}

    results = []
    for metric in ("pinball_p25", "pinball_p50", "pinball_p75", "pinball", "mae", "medae", "mape", "medape",
                   "coverage", "coverage_deviation", "width", "availability"):
        factor = 100 if metric in PERCENT else 1
        lo, hi = intervals.get(metric, (np.nan, np.nan))
        old_value, new_value = m5[metric], hybrid[metric]
        results.append({"cohort": cohort, "metric": metric, **counts, "metric_unit": "%" if factor == 100 else f"RUB/{unit}",
                        "delta_unit": "pp" if factor == 100 else f"RUB/{unit}", "m5": factor * old_value,
                        "hybrid": factor * new_value, "delta_hybrid_minus_m5": factor * (new_value - old_value),
                        "relative_change_pct": 100 * (new_value / old_value - 1) if old_value else np.nan,
                        "ci95_delta_low": factor * lo, "ci95_delta_high": factor * hi,
                        "mape_denominator": m5["mape_n_vacancies"], "n_common_forecasts": counts["n_vacancies"]})
    return results, gold_status


def keep(rows, ids):
    return rows.merge(ids[KEY], on=KEY, validate="one_to_one")


def substitute_forecast(rows, forecasts, candidate):
    forecast = rows[KEY].merge(forecasts.query("model == @candidate"), on=KEY, validate="one_to_one")
    if len(forecast) != len(rows):
        raise ValueError(f"Incomplete revised-cohort forecast for {candidate}")
    compare_fields(rows, forecast, [*META, "target_value"])
    if not np.isfinite(forecast[QCOLS]).all().all() or (np.diff(forecast[QCOLS], axis=1) < 0).any():
        raise ValueError(f"Invalid quantiles for {candidate}")
    return rows.assign(**dict(zip(COLUMNS["hybrid"], forecast[QCOLS].to_numpy().T)))


def audit_mape(stages):
    results = []
    previous = {}
    for name, effect, rows in stages:
        result = {"stage": name, "effect": effect, **populations(rows)}
        for model, cols in COLUMNS.items():
            mape = 100 * score(codes(rows), rows[cols].to_numpy())["mape"]
            result[f"{model}_mape_pct"] = mape
            result[f"{model}_step_delta_pp"] = mape - previous.get(model, np.nan)
            previous[model] = mape
        result["cross_model_delta_pp"] = result["hybrid_mape_pct"] - result["m5_mape_pct"]
        results.append(result)
    return pd.DataFrame(results)


def tail_contributions(original, final):
    masks = [("original_below_1000", original, original.target_value.lt(1000)),
             ("final_below_30000", final, final.target_value.lt(30000)),
             ("final_below_50000", final, final.target_value.lt(50000)),
             ("final_at_least_300000", final, final.target_value.ge(300000)),
             ("final_remote", final, final["mode"].eq("remote")),
             ("final_remote_partial", final, final["mode"].eq("remote") & final.employment.eq("Частичная")),
             ("final_without_hours", final, final.hours.isna()),
             ("final_partner_templates", final, final.partner_examples),
             ("final_top50_hybrid", final, final.id.isin(final.nlargest(50, "ape_hybrid").id))]
    results = []
    for scope, all_rows, flag in masks:
        for model in COLUMNS:
            values = np.abs(all_rows[f"p50_{model}"] - all_rows.target_value) / all_rows.target_value
            subset = all_rows.loc[flag]
            results.append({"scope": scope, "model": model, **populations(subset), "n_reference": len(all_rows),
                            "mape_pct": 100 * values[flag].mean(), "overall_mape_contribution_pp": 100 * values[flag].sum() / len(all_rows),
                            "share_of_total_ape_pct": 100 * values[flag].sum() / values.sum(),
                            "overestimated_pct": 100 * subset[f"p50_{model}"].gt(subset.target_value).mean()})
    return pd.DataFrame(results)


def top50_table(top):
    lines = ["# Приложение. 50 вакансий с наибольшей APE гибрида", "",
             "Срез состоит из 7 300 вакансий. Все суммы и прогнозы приведены в ₽/месяц на руки. ✓ отмечает подтверждённый месячный период. Ранжирование выполнено по APE гибрида до округления.", "",
             "| № | Вакансия | Метка | P50 M5 | P50 гибрида | APE гибрида |", "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in top.itertuples(index=False):
        title = ", ".join(filter(None, (row.title, row.city_resolved)))
        title = " ".join(title.split()).replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
        label = f"{number(row.target_value, int(row.target_value % 1 != 0) * 2)}{' ✓' if row.confirmed else ''}"
        lines.append(f"| {row.rank} | [{title}]({row.source_url}) | {label} | {number(row.p50_m5, 0)} | "
                     f"{number(row.p50_hybrid, 0)} | {number(100 * row.ape_hybrid, 2)}% |")
    return "\n".join([*lines, "", "[Точный рейтинг в CSV](top50_ape.csv) · [Основной отчёт](README.md)", ""])


def run():
    started, cpu_started = time.perf_counter(), time.process_time()
    study = EXPERIMENTS / MONTH_HOUR
    review = EXPERIMENTS / MONTH_LABEL_REVIEW
    descriptions = EXPERIMENTS / MONTH_DESCRIPTION_REVIEW
    snapshot = EXPERIMENTS / MONTH_TRAINING_SNAPSHOT
    inputs = {}
    load_experiment(MONTH_HOUR, ("monthly.csv", "paired.csv", "predictions_oof.csv.gz", "monthly_control_oof.csv.gz",
                                "paired_comparisons.csv", "split_vacancies.csv.gz", "metrics_gold.csv", "monthly_control_protocol.json"), inputs)
    load_experiment(MONTH_LABEL_REVIEW, ("label_review.csv", "training_labels.csv", "split_vacancies.csv.gz"), inputs)
    load_experiment(MONTH_DESCRIPTION_REVIEW, ("pending_monthly_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz"), inputs)
    manifest = load_experiment(MONTH_TRAINING_SNAPSHOT, ("training_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz"), inputs)

    original_labels = rows_at(study, "monthly.csv").query("task == 'net_point' and eligible and target_value > 0")
    predictions = rows_at(study, "predictions_oof.csv.gz").query("track == 'monthly'")
    m5 = rows_at(study, "monthly_control_oof.csv.gz").query("track == 'monthly' and model == @MONTHLY_BASE")
    hybrid = predictions.query("model == @HYBRID")
    raw = predictions.query("model == 'selected_raw'")
    routed = predictions.query("model == 'hybrid_with_month_fallback'")
    compare_fields(raw[KEY].merge(routed, on=KEY, validate="one_to_one"), raw, [*META, *QCOLS])
    for frame in (m5, hybrid):
        verify_vacancy_split(study, frame)
    original = paired_predictions(original_labels, m5, hybrid, routed[[*KEY, "route"]])
    labels = rows_at(snapshot, "training_labels.csv")
    pending = rows_at(descriptions, "pending_monthly_labels.csv")
    after_low = revised_targets(original, rows_at(review, "training_labels.csv"), review)
    after_description = revised_targets(original, pd.concat([labels, pending], ignore_index=True), descriptions,
                                        rows_at(descriptions, "rescored_oof.csv.gz"))
    final = revised_targets(original, labels, snapshot, rows_at(snapshot, "rescored_oof.csv.gz"))
    if tuple(map(len, [original, after_low, after_description, final])) != (7456, 7447, 7377, 7300):
        raise ValueError("Monthly evidence cohorts do not have the documented sizes")

    raw_name, raw_sha = next((name, digest) for name, digest in manifest["source_data_sha256"].items()
                             if name.startswith("work/") and name.endswith(".csv"))
    if sha(ROOT / raw_name) != raw_sha:
        raise ValueError("Changed source vacancy snapshot")
    inputs[ROOT / raw_name] = raw_sha
    listing = pd.read_csv(ROOT / raw_name, usecols=[*IDS, "title", "city_resolved", "source_url", "Занятость"],
                          dtype=dict.fromkeys(IDS, str), keep_default_na=False)
    final = final.merge(listing.rename(columns={"Занятость": "employment"}), on=IDS, validate="one_to_one")
    final["ape_hybrid"] = np.abs(final.p50_hybrid - final.target_value) / final.target_value
    final["ape_m5"] = np.abs(final.p50_m5 - final.target_value) / final.target_value
    example_groups = final.loc[final.id.isin(["8448796595", "8376148890"]), "group"]
    final["partner_examples"] = final.group.isin(example_groups) & final.target_value.eq(525000)
    top = final.sort_values(["ape_hybrid", *KEY], ascending=[False, True, True, True]).head(50).copy()
    top.insert(0, "rank", range(1, len(top) + 1))
    if len(final) != 7300 or len(top) != 50 or top.source_url.nunique() != 50:
        raise ValueError("Missing vacancy descriptions or duplicate URLs in the ranking")

    scenarios = rows_at(study, "paired.csv")
    scenarios = scenarios[KEY + ["hours"]].rename(columns={"hours": "paired_hours"})
    paired_original = original.merge(scenarios, on=KEY, validate="one_to_one")
    paired_final = final.merge(scenarios, on=KEY, validate="one_to_one")
    if not (len(paired_original) == 1309 and len(paired_final) == 1278):
        raise ValueError("The matched working-hours cohorts changed")
    for rows in (paired_original, paired_final):
        if not rows.paired_hours.gt(0).all() or not np.allclose(rows.paired_hours, rows.hours):
            raise ValueError("Predictions must use the same positive hours as the evaluation label")

    gold = Gold(EXPERIMENTS)
    for name in (GOLD_FILE, SCALES_FILE, HOURS_FILE):
        path = EXPERIMENTS / name
        if path.is_file():
            inputs[path] = sha(path)
    for file in (GOLD_FILE, SCALES_FILE, HOURS_FILE):
        if (path := EXPERIMENTS / file).is_file():
            inputs[path] = sha(path)
    results, gold_results, alt_results = [], [], []
    workload = EXPERIMENTS / "2026-12-04_salary_workload_mape"
    load_experiment(workload.name, ("predictions_oof.csv.gz",), inputs)
    calibration = workload / "hybrid_calibration"
    cal_manifest = read_json(calibration / "protocol.json")
    cal_path = calibration / "predictions.csv.gz"
    if sha(cal_path) != cal_manifest["artifacts_sha256"][cal_path.name]:
        raise ValueError("Changed MAPE calibration predictions")
    inputs[calibration / "protocol.json"] = sha(calibration / "protocol.json")
    inputs[cal_path] = cal_manifest["artifacts_sha256"][cal_path.name]
    cal_forecasts = rows_at(calibration, cal_path.name)
    workload_forecasts = rows_at(workload, "predictions_oof.csv.gz")
    scopes = [
        ("original_7456", original, "month"), ("original_confirmed_month", original.loc[original.confirmed], "month"),
        ("after_19_audit_7447", after_low, "month"), ("after_description_7377", after_description, "month"),
        ("final_7300", final, "month"), ("final_confirmed_month", final.loc[final.confirmed], "month"),
        ("final_assumed_month", final.loc[~final.confirmed], "month"),
        ("final_remote", final.loc[final["mode"].eq("remote")], "month"),
        ("final_rotation", final.loc[final["mode"].eq("rotation")], "month"),
        ("final_part_time", final.loc[final["mode"].eq("part_time")], "month"),
        ("final_cashiers", final.loc[final.profession.str.contains("кассир", case=False, na=False)], "month"),
        ("final_without_detected_amount", final.loc[~final.raw_amount_detected], "month"),
        ("paired_original_month", paired_original, "month"), ("paired_final_month", paired_final, "month"),
    ]
    monetary = ["target_value", *COLUMNS["m5"], *COLUMNS["hybrid"]]
    for name, rows in (("paired_original_hour", paired_original), ("paired_final_hour", paired_final)):
        hourly = rows.copy()
        hourly[monetary] = rows[monetary].div(rows.paired_hours, axis=0)
        scopes.append((name, hourly, "hour"))
    with threadpool_limits(limits=2):
        for name, rows, unit in scopes:
            metrics, gold_status = comparison(rows, name, unit, gold)
            results.extend(metrics)
            gold_results.append(gold_status)
        for forecasts, candidate, stage in (
            (cal_forecasts, "global_mape_scale", "recalibration"),
            (cal_forecasts, "workload_mape_half_scale", "recalibration"),
            (workload_forecasts, "text_workload_log", "trained_on_revised_snapshot"),
        ):
            candidate_rows = substitute_forecast(final, forecasts, candidate)
            result, _ = comparison(candidate_rows, "final_7300", "month", gold)
            alt_results.extend({"candidate": candidate, "fit_stage": stage,
                                **{key if key != "hybrid" else "candidate_value": value for key, value in row.items()}}
                               for row in result)
    metrics = pd.DataFrame(results)
    control = rows_at(study, "paired_comparisons.csv").query(
        "track == 'monthly' and scope == 'all' and comparator == @MONTHLY_BASE and candidate == @HYBRID").iloc[0]
    for metric, columns in (("pinball", ("comparator_pinball", "pinball")), ("coverage", ("comparator_coverage", "coverage"))):
        row = metrics.query("cohort == 'original_7456' and metric == @metric").iloc[0]
        expected = control[list(columns)].to_numpy(dtype=float) * (100 if metric in PERCENT else 1)
        # The archived comparison CSV rounds pinball to five decimals.
        if not np.allclose(row[["m5", "hybrid"]].to_numpy(dtype=float), expected, atol=1e-5, rtol=0):
            raise ValueError(f"Failed to reproduce archived monthly {metric}")

    stages = [("original_7456", "original_targets", original),
              ("same_7447_original_targets", "exclude_9", keep(original, after_low)),
              ("after_scaling_7447", "scale_10_targets", after_low),
              ("same_7377_before_description", "remove_70_from_month_point", keep(after_low, after_description)),
              ("after_description_7377", "apply_description_amount", after_description),
              ("final_7300", "defer_77_pending_reviews", final)]
    tables = {
        "comparison.csv": metrics, "alternatives_vs_m5.csv": pd.DataFrame(alt_results),
        "gold_coverage.csv": pd.DataFrame(gold_results), "mape_decomposition.csv": audit_mape(stages),
        "mape_slices.csv": tail_contributions(original, final),
        "route_coverage.csv": pd.DataFrame([{"scope": name, "n_eligible": len(rows), **Counter(rows.route)}
                                            for name, rows in (("original_7456", original), ("final_7300", final))]),
        "matched_predictions.csv.gz": pd.concat([rows.assign(cohort=name)[["cohort", *KEY, "group", "employer", "fold", "weight",
                                                                              "target_value", "target_original", "confirmed", "route",
                                                                              *COLUMNS["m5"], *COLUMNS["hybrid"]]]
                                                  for name, rows in [("original_7456", original), ("final_7300", final)]], ignore_index=True),
        "top50_ape.csv": top[["rank", *KEY, "title", "city_resolved", "source_url", "group", "fold", "confirmed", "target_value",
                              "p50_m5", "p50_hybrid", "ape_m5", "ape_hybrid"]],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        table.to_csv(OUTPUT / name, index=False, lineterminator="\n", compression=compression)
    (OUTPUT / "top50_ape.md").write_text(top50_table(top), encoding="utf-8")
    record = {"experiment_id": OUTPUT.name, "stage": "paired_replay_saved_oof_with_reviewed_labels", "models_retrained": False,
              "comparator": MONTHLY_BASE, "candidate": HYBRID, "bootstrap_seed": SEED, "bootstrap_repeats": BOOTSTRAP_REPEATS,
              "reproduce": "python -m utils.report_salary_m5_comparison", "implementation_sha256": sha(Path(__file__)),
              "input_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in inputs.items()},
              "artifacts_sha256": {name: sha(OUTPUT / name) for name in (*tables, "top50_ape.md")},
              "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started}
    (OUTPUT / "experiment.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metrics.query("metric in ('pinball','mape','coverage')")[["cohort", "metric", "n_vacancies", "m5", "hybrid",
                                                                        "ci95_delta_low", "ci95_delta_high"]].to_string(index=False))


if __name__ == "__main__":
    run()
