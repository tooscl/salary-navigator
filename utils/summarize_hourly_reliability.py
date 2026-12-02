"""Verify the frozen forecasts, then score common hourly vacancy scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.benchmark_hourly_reliability import HISTORICAL, QCOLS, SEED, metrics, row_losses, sample_count, stored_json
from utils.prepare_hourly_reliability import CACHE, OUTPUT, SHIFT_ORIGINS
from utils.prepare_hourly_salary_study import ROOT
from utils.tune_salary_expanded import sha256

COMPARISONS = [
    ("hourly", "selected", "baseline"), ("hourly", "selected_raw", "baseline"),
    ("hourly", "selected", "main_selected"), ("hourly", "combinations_selected", "cat_selected"),
    ("hourly", "selected", "selected_raw"), ("hourly", "cat_selected", "baseline"),
    ("hourly", "auto_selected", "cat_selected"), ("hourly", "segment_selected", "cat_selected"),
    ("hourly", "reliability_selected", "cat_selected"),
    ("hourly", "train_native_only", "fixed_direct_conditions"),
    ("paired_shift", "selected", "baseline"), ("paired_shift", "selected_raw", "baseline"),
    ("paired_shift", "fixed_shift_conditions", "fixed_direct_conditions"),
    ("paired_shift", "fixed_shift_weighted_conditions", "fixed_direct_conditions"),
    ("paired_shift", "cat_shift_conditions", "cat_direct_conditions"),
    ("paired_shift", "cat_shift_weighted_conditions", "cat_direct_conditions"),
    ("paired_shift", "cat_shift_weighted_conditions", "cat_shift_conditions"),
    ("paired_shift", "auto_shift_raw_WeightedEnsemble", "auto_direct_raw_WeightedEnsemble"),
    ("paired_shift", "auto_shift_log_WeightedEnsemble", "auto_direct_log_WeightedEnsemble"),
    *[("hourly", "exclude_detected_salary", f"random_size_match_{seed}") for seed in range(SEED, SEED + 3)],
]
PRIMARY_SCOPES = (
    "identified", "native_hour", "no_detected_amount", "cashier", "cashier_spb",
    "unambiguous_schedule", "independent_exact_shift", "card_range_midpoint", "published_exact", "published_closed_range",
)
FOLD_MODELS = (
    "baseline", "selected", "selected_raw", "cat_selected", "auto_selected", "reliability_selected",
    "segment_selected", "shift_selected", "fixed_direct_conditions", "fixed_shift_conditions",
    "fixed_shift_weighted_conditions", "main_selected", "combinations_selected",
)


def slices(labels):
    identified = labels.employer.ne("")
    cashier = labels.profession_resolved.str.contains(r"\bкассир", case=False, regex=True)
    return {
        "all": pd.Series(True, index=labels.index),
        "identified": identified,
        "unknown_employer": ~identified,
        "native_hour": identified & labels.origin.eq("native_hour"),
        "no_detected_amount": identified & ~labels.raw_amount_detected,
        "detected_amount": identified & labels.raw_amount_detected,
        "cashier": identified & cashier,
        "cashier_spb": identified & cashier & labels.city_resolved.eq("Санкт-Петербург"),
        "unambiguous_schedule": identified & labels.origin.isin(
            ["card_shift_exact", "linked_shift_scenario", "stated_paid_period_hours"]
        ),
        "independent_exact_shift": identified & labels.origin.eq("card_shift_exact"),
        "card_range_midpoint": identified & labels.origin.eq("card_shift_range"),
        "published_exact": identified & labels.quote_shape.eq("exact"),
        "published_closed_range": identified & labels.quote_shape.eq("range"),
        "remote": identified & labels.work_mode.eq("remote"),
        "rotation": identified & labels.work_mode.eq("rotation"),
        "part_time": identified & labels.work_mode.eq("part_time"),
    }


def verify(output, labels, splits, forecasts, frozen, protocol):
    if protocol["scenario_sha256"] != sha256(output / "hourly_scenarios.csv"):
        raise ValueError("Frozen scenario ledger has changed")
    if protocol["split_sha256"] != sha256(output / "split_ids.csv"):
        raise ValueError("Frozen split ledger has changed")
    if sha256(output / "protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Selection lock references a different protocol")
    for location, checksum in protocol["input_sha256"].items():
        if sha256(ROOT / location) != checksum:
            raise ValueError(f"Frozen source changed during model selection: {location}")
    expected = splits.loc[splits.split.eq("test")].set_index("vacancy").fold
    expected_folds = forecasts.row.map(labels.vacancy).map(expected)
    if not expected_folds.equals(forecasts.fold):
        raise ValueError("A held prediction is associated with a different fold")
    if forecasts.duplicated(["track", "kind", "candidate", "row"]).any():
        raise ValueError("Repeated held scenario prediction")
    if not forecasts.kind.equals(forecasts.row.map(labels.kind)):
        raise ValueError("Held predictions include a different label kind")
    paired = forecasts.loc[forecasts.track.eq("paired_shift")]
    if not paired.row.map(labels.origin).isin(SHIFT_ORIGINS).all():
        raise ValueError("A shift forecast was evaluated with hours from the pay statement")
    if not np.isfinite(forecasts[QCOLS]).all().all() or (np.diff(forecasts[QCOLS], axis=1) < 0).any():
        raise ValueError("Held predictions must be finite and ordered")
    for fold in frozen["folds"]:
        for lock in fold["locks"]:
            part = forecasts.loc[forecasts.fold.eq(fold["fold"]) & forecasts.track.eq(lock["track"])
                                 & forecasts.kind.eq(lock["kind"])]
            expected_names = set(lock["choices"]) | set(lock["scored_candidates"])
            if expected_names != set(part.candidate):
                raise ValueError("Held predictions and locked candidate names differ")
            for candidate, actual in part.groupby("candidate"):
                size = actual.row.map(labels.weight).groupby(actual.row.map(labels.vacancy)).sum()
                if not np.allclose(size, 1):
                    raise ValueError(f"Some scenario predictions are missing for {candidate}")
            held_ids = expected.index[expected.eq(fold["fold"])]
            eligible = labels.loc[labels.vacancy.isin(held_ids) & labels.kind.eq(lock["kind"])]
            if lock["track"] == "paired_shift":
                eligible = eligible.loc[eligible.origin.isin(SHIFT_ORIGINS)]
            chosen = part.loc[part.candidate.eq("selected")]
            if set(chosen.row) != set(eligible.index):
                raise ValueError("The chosen model missed an eligible held scenario")


def locked_names(frozen):
    return pd.DataFrame([
        {"fold": fold["fold"], "track": block["track"], "kind": block["kind"], "candidate": name,
         "selected_model": model["name"], "family": model["family"], "validation_pinball": model["validation_pinball"],
         "parameters": json.dumps(model["parameters"], ensure_ascii=False),
         "calibration": json.dumps(block["calibration"], ensure_ascii=False) if name == "selected" else ""}
        for fold in frozen["folds"] for block in fold["locks"] for name, model in block["choices"].items()
    ])


def join_portfolios(output, cache, labels, splits, forecasts, frozen, protocol, selection):
    pairwise_plan = output / "combinations_protocol.json"
    if not pairwise_plan.is_file():
        return forecasts, selection, []
    pairwise_lock = output / "combinations_lock.json"
    plan = json.loads(pairwise_plan.read_text(encoding="utf-8"))
    lock = json.loads(pairwise_lock.read_text(encoding="utf-8"))
    if (sha256(pairwise_plan) != lock["protocol_sha256"]
            or plan["parent_protocol_sha256"] != frozen["protocol_sha256"]
            or plan["split_sha256"] != protocol["split_sha256"]
            or plan["source_sha256"] != sha256(ROOT / "utils/benchmark_hourly_combinations.py")):
        raise ValueError("The pairwise text branches reference a different frozen study")
    nested = {
        "protocol_sha256": frozen["protocol_sha256"],
        "folds": [{"fold": fold["fold"], "locks": [{
            "track": "hourly", "kind": "point", "choices": fold["choices"], "calibration": fold["calibration"],
            "scored_candidates": fold["candidates"],
        }]} for fold in lock["folds"]],
    }
    new = pd.read_csv(cache / "combinations_predictions_blind.csv")
    verify(output, labels, splits, new, nested, protocol)
    if sorted(fold["fold"] for fold in frozen["folds"]) != sorted(fold["fold"] for fold in lock["folds"]):
        raise ValueError("The pairwise branch did not cover all frozen folds")
    decisions = []
    for main in frozen["folds"]:
        primary = next(item for item in main["locks"] if item["track"] == "hourly" and item["kind"] == "point")
        additional = next(item for item in lock["folds"] if item["fold"] == main["fold"])
        main_score = primary["choices"]["selected"]["validation_pinball"]
        added_score = additional["choices"]["selected"]["validation_pinball"]
        winner = "combinations" if added_score < main_score else "main"
        chosen = additional if winner == "combinations" else primary
        decisions.append({"fold": main["fold"], "selected_portfolio": winner, "main_validation_pinball": main_score,
                          "pairwise_validation_pinball": added_score, "choice": chosen["choices"]["selected"],
                          "calibration": chosen["calibration"]})
    # This operation sees only candidate metadata and blind forecasts. No held salary has been attached.
    final_lock = output / "portfolio_lock.json"
    stored_json(final_lock, {"main_lock_sha256": sha256(output / "selection_lock.json"),
                            "pairwise_lock_sha256": sha256(pairwise_lock), "decisions": decisions})
    aliases = ("selected", "selected_raw")

    def primary_rows(table):
        return table.track.eq("hourly") & table.kind.eq("point") & table.candidate.isin(aliases)

    def keep_all(table, added):
        main_rows = table.loc[primary_rows(table)]
        added_rows = added.loc[primary_rows(added)]
        results = [table.loc[~primary_rows(table)], added.loc[~primary_rows(added)]]
        results.append(main_rows.assign(candidate="main_" + main_rows.candidate))
        results.append(added_rows.assign(candidate="combinations_" + added_rows.candidate))
        for decision in decisions:
            frame = added_rows if decision["selected_portfolio"] == "combinations" else main_rows
            results.append(frame.loc[frame.fold.eq(decision["fold"])])
        return pd.concat(results, ignore_index=True)

    checks = pd.read_csv(cache / "combinations_invariance.csv")
    if not checks.passed.all():
        raise ValueError("Counterfactual salary in pairwise model changed its forecast")
    checks.to_csv(output / "combinations_invariance.csv", index=False, lineterminator="\n")
    artifacts = [pairwise_plan.name, pairwise_lock.name, final_lock.name, "combinations_invariance.csv"]
    return keep_all(forecasts, new), keep_all(selection, locked_names(nested)), artifacts


def compare(frame, comparator):
    left = frame.set_index("row")
    right = comparator.set_index("row")
    common = left.index.intersection(right.index)
    if common.empty:
        return None, None
    return left.loc[common], right.loc[common, QCOLS].to_numpy(dtype=float)


def scope_metrics(forecasts, labels):
    records, sensitivity = [], []
    for (track, kind), portfolio in forecasts.groupby(["track", "kind"]):
        possible = labels.loc[labels.kind.eq(kind)]
        if track == "paired_shift":
            possible = possible.loc[possible.origin.isin(SHIFT_ORIGINS)]
        for scope, mask in slices(possible).items():
            subset = possible.loc[mask]
            if subset.empty:
                continue
            population = sample_count(subset)
            present = portfolio.loc[portfolio.row.isin(subset.index)]
            comparator = present.loc[present.candidate.eq("baseline")]
            for name, frame in present.groupby("candidate", sort=False):
                predictions = frame[QCOLS].to_numpy(dtype=float)
                estimate = metrics(frame, predictions)
                left, right = compare(frame, comparator)
                common = {} if left is None else {
                    "n_common_vacancies": int(left.vacancy.nunique()),
                    "n_common_employers": int(left.loc[left.employer.ne(""), "employer"].nunique()),
                    "pinball_on_common": metrics(left, left[QCOLS].to_numpy())["pinball"],
                    "baseline_pinball_on_common": metrics(left, right)["pinball"],
                }
                records.append({
                    "track": track, "kind": kind, "scope": scope, "candidate": name,
                    "n_employers": sample_count(frame)["employers"], "n_folds": frame.fold.nunique(),
                    "n_eligible_vacancies": population["vacancies"],
                    "n_eligible_employers": population["employers"],
                    "prediction_availability": estimate["n_vacancies"] / population["vacancies"],
                    **estimate, **common,
                })
                if scope == "card_range_midpoint" and name in {
                    "baseline", "selected", "selected_raw", "fixed_direct_conditions",
                    "fixed_shift_conditions", "fixed_shift_weighted_conditions", "cat_selected", "shift_selected",
                }:
                    for scenario, hours in (("minimum_hours", frame.hours_low),
                                            ("midpoint", frame.hours), ("maximum_hours", frame.hours_high)):
                        alt = frame.assign(target_value=frame.amount_original / hours)
                        sensitivity.append({"track": track, "kind": kind, "candidate": name, "scenario": scenario,
                                            "n_employers": sample_count(frame)["employers"], **metrics(alt, predictions)})
    return pd.DataFrame(records), pd.DataFrame(sensitivity)


def paired_ci(frame, comparator):
    left, right = compare(frame, comparator)
    if left is None:
        return {}
    chosen_loss = row_losses(left, left[QCOLS].to_numpy())
    base_loss = row_losses(left, right)
    weights = left.weight.to_numpy(dtype=float)
    score = np.average(chosen_loss, weights=weights)
    base = np.average(base_loss, weights=weights)
    sums = pd.DataFrame({
        "group": left.group, "numerator": weights * (chosen_loss - base_loss), "weight": weights,
    }).groupby("group").sum().to_numpy(dtype=float)
    low, high = np.nan, np.nan
    if len(sums) >= 2:
        rng = np.random.default_rng(SEED)
        picked = rng.integers(len(sums), size=(3_000, len(sums)))
        draws = sums[picked].sum(axis=1)
        low, high = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
    return {"n_vacancies": int(left.vacancy.nunique()), "n_employers": sample_count(left)["employers"],
            "n_groups": len(sums), "n_folds": left.fold.nunique(), "pinball": score, "comparator_pinball": base,
            "delta": score - base, "relative_gain": 1 - score / base if base else np.nan,
            "ci_low": low, "ci_high": high}


def pair_table(forecasts, labels):
    records = []
    filters = slices(labels)
    for (track, kind), portfolio in forecasts.groupby(["track", "kind"]):
        for selection_track, left, right in COMPARISONS:
            if selection_track != track:
                continue
            a, b = [portfolio.loc[portfolio.candidate.eq(model)] for model in (left, right)]
            if a.empty or b.empty:
                continue
            scopes = PRIMARY_SCOPES if kind == "point" else ("identified",)
            for scope in scopes:
                subset = filters[scope]
                result = paired_ci(a.loc[a.row.map(subset)], b.loc[b.row.map(subset)])
                if result:
                    records.append({"track": track, "kind": kind, "scope": scope, "candidate": left,
                                    "comparator": right, **result})
    return pd.DataFrame(records)


def fold_metrics(forecasts):
    eligible = forecasts.loc[forecasts.candidate.isin(FOLD_MODELS) & forecasts.employer.ne("")]
    records = []
    for (fold, track, kind, candidate), part in eligible.groupby(["fold", "track", "kind", "candidate"]):
        records.append({"fold": fold, "track": track, "kind": kind, "candidate": candidate,
                        "selected_model": part.selected_model.iat[0], "n_employers": sample_count(part)["employers"],
                        **metrics(part, part[QCOLS].to_numpy(dtype=float))})
    return pd.DataFrame(records)


def availability(output, labels):
    normalization = pd.read_csv(output / "normalization_audit.csv")
    total = int(normalization.n_vacancies.sum())
    reviewed = int(normalization.loc[normalization.status.ne("not_in_reviewed_civilian_pool"), "n_vacancies"].sum())
    recognized_or_unknown = int(normalization.loc[~normalization.status.isin(
        ["not_in_reviewed_civilian_pool", "salary_not_parsed", "invalid_salary"]
    ), "n_vacancies"].sum())
    known_basis = int(normalization.loc[~normalization.status.isin(
        ["not_in_reviewed_civilian_pool", "salary_not_parsed", "invalid_salary", "net_basis_not_confirmed"]
    ), "n_vacancies"].sum())
    counts = [
        ("snapshot", total), ("reviewed_civilian", reviewed), ("reviewed_numeric_quote", recognized_or_unknown),
        ("reviewed_numeric_net_quote", known_basis),
        ("strict_hourly_any_kind", labels.vacancy.nunique()), ("strict_hourly_point", labels.loc[
            labels.kind.eq("point"), "vacancy"].nunique()),
        ("strict_hourly_identified", labels.loc[labels.employer.ne(""), "vacancy"].nunique()),
        ("native_hour_any_kind", labels.loc[labels.origin.eq("native_hour"), "vacancy"].nunique()),
        ("independent_shift_point", labels.loc[labels.kind.eq("point") & labels.origin.isin(SHIFT_ORIGINS),
                                               "vacancy"].nunique()),
        ("unknown_period_net_published_sum", int(normalization.loc[
            normalization.status.str.startswith("period_unknown"), "n_vacancies",
        ].sum())),
    ]
    return pd.DataFrame([{"cohort": cohort, "n_vacancies": int(size), "share_of_snapshot": size / total,
                          "share_of_reviewed_civilian": size / reviewed if cohort != "snapshot" else np.nan}
                         for cohort, size in counts])


def journal_rows(output, cache, protocol):
    final = pd.read_csv(cache / "trials.csv", keep_default_na=False).assign(cohort_version="strict")
    archive = ROOT / "work/hourly_reliability_preliminary"
    original = output / "preliminary_protocol.json"
    prior = output / "preliminary_trials.csv"
    if not prior.is_file() and (archive / "output/protocol.json").is_file():
        original.write_bytes((archive / "output/protocol.json").read_bytes())
        logs = sorted((archive / "cache/fits").glob("fold_*/trials.csv"))
        parts = [pd.read_csv(path, keep_default_na=False) for path in logs]
        if parts:
            interrupted = pd.concat(parts, ignore_index=True).assign(cohort_version="draft")
            interrupted["original_status"] = interrupted.status
            completed = interrupted.status.eq("complete")
            interrupted.loc[completed, "status"] = "excluded"
            interrupted.loc[completed, "reason"] = "Pilot stopped after source-period contradictions before outer test"
            markers = [
                {"fold": part.fold.iat[0], "track": "hourly", "kind": "point", "candidate": "pilot_incomplete",
                 "family": "study", "stage": "interrupt", "status": "skipped", "cohort_version": "draft",
                 "reason": "Remaining fits cancelled after strict quote audit"}
                for part in parts if not part.empty
            ]
            pd.concat([interrupted, pd.DataFrame(markers)], ignore_index=True).to_csv(prior, index=False,
                                                                                   lineterminator="\n")
    skipped = {"track": "future_snapshot", "stage": "external_test", "candidate": "future_employers",
               "family": "study", "status": "skipped", "cohort_version": "strict",
               "reason": "No eligible snapshot after " + protocol["fresh_snapshot"]["last_canonical_observation"]}
    parts = [final, pd.DataFrame([skipped])]
    more = cache / "combinations_trials.csv"
    if more.is_file() and (output / "combinations_lock.json").is_file():
        parts.insert(1, pd.read_csv(more, keep_default_na=False).assign(cohort_version="strict"))
    if prior.is_file():
        parts.insert(0, pd.read_csv(prior, keep_default_na=False))
    return pd.concat(parts, ignore_index=True)


def summarize(output, cache):
    labels, splits, *_ = pd.read_pickle(cache / "prepared.pkl")
    lock = json.loads((output / "selection_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    forecasts = pd.read_csv(cache / "predictions_blind.csv")
    verify(output, labels, splits, forecasts, lock, protocol)
    selection = locked_names(lock)
    forecasts, selection, extra_artifacts = join_portfolios(output, cache, labels, splits, forecasts, lock, protocol,
                                                           selection)
    keys = labels.drop(columns="kind").rename_axis("row").reset_index()
    forecasts = forecasts.merge(keys, on="row", validate="many_to_one")
    forecast_table, sensitivity = scope_metrics(forecasts, labels)
    pairs = pair_table(forecasts, labels)
    reach = availability(output, labels)
    trials = journal_rows(output, cache, protocol)
    invariance = pd.read_csv(output / "invariance.csv")
    if extra_artifacts:
        invariance = pd.concat([invariance, pd.read_csv(output / "combinations_invariance.csv")], ignore_index=True)
    if not invariance.passed.all():
        raise ValueError("Leakage guard failed")
    output_tables = {
        "experiment_table.csv": forecast_table, "paired_comparison.csv": pairs, "selection.csv": selection,
        "availability.csv": reach, "range_hours_sensitivity.csv": sensitivity, "model_trials.csv": trials,
        "held_fold_metrics.csv": fold_metrics(forecasts),
    }
    for name, data in output_tables.items():
        data.to_csv(output / name, index=False, lineterminator="\n", float_format="%.8g")
    prediction_fields = ["fold", "track", "kind", "candidate", "selected_model", "family", "source", "id",
                         "scenario", "group", "employer", "weight", "origin", "quote_shape", "target_value",
                         "hourly_low", "hourly_high", "hours_low", "hours_high", *QCOLS]
    forecasts[prediction_fields].to_csv(output / "predictions_oof.csv.gz", index=False, lineterminator="\n",
                                        compression={"method": "gzip", "mtime": 0})

    point = pairs.loc[pairs.track.eq("hourly") & pairs.kind.eq("point") & pairs.scope.eq("identified")
                      & pairs.candidate.eq("selected") & pairs.comparator.eq("baseline")].iloc[0]
    n_search = int((trials.cohort_version.eq("strict") & trials.stage.str.startswith("optuna_")
                    & trials.stage.ne("optuna_best")).sum())
    artifacts = [*output_tables, "predictions_oof.csv.gz", "invariance.csv", "selection_lock.json", "protocol.json",
                 "split_ids.csv", "hourly_scenarios.csv", "normalization_audit.csv", "group_audit.json",
                 "label_recheck.csv"]
    artifacts += [name for name in ("preliminary_protocol.json", "preliminary_trials.csv") if (output / name).is_file()]
    artifacts += extra_artifacts
    result = {
        "experiment_id": output.name, "experiment_kind": "expanded_salary",
        "experiment_table": "experiment_table.csv",
        "change_summary": "Почасовые квантили на удержанных группах работодателей, "
                          f"взвешивание по качеству часов и проверка инвариантности. Pinball {point.pinball:.2f} ₽/ч",
        "dataset_revision": protocol["snapshot_revision"], "dataset_sha256": protocol["snapshot_sha256"],
        "code_git_commit": None, "uncommitted_changes": True,
        "primary": {
            "track": "hourly", "kind": "point", "scope": "identified", "candidate": "selected",
            "pinball": float(point.pinball), "comparator_pinball": float(point.comparator_pinball),
            "delta_ci": [float(point.ci_low), float(point.ci_high)],
            "vacancies": int(point.n_vacancies), "employers": int(point.n_employers),
            "groups": int(point.n_groups),
        },
        "historical_reference": HISTORICAL, "fresh_snapshot": protocol["fresh_snapshot"],
        "optuna_trials": n_search, "run_status_counts": {name: int(n) for name, n in trials.status.value_counts().items()},
        "invariance_checks": int(len(invariance)), "invariance_max_delta": float(invariance.max_forecast_difference.max()),
        "artifacts_sha256": {name: sha256(output / name) for name in artifacts},
    }
    stored_json(output / "experiment.json", result)
    print(json.dumps(result["primary"], ensure_ascii=True), flush=True)
    print(f"{n_search} Optuna trials; {len(trials)} journal rows; {len(forecasts)} held forecasts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=lambda path: ROOT / path, default=OUTPUT)
    parser.add_argument("--cache", type=lambda path: ROOT / path, default=CACHE)
    args = parser.parse_args()
    summarize(args.output, args.cache)


if __name__ == "__main__":
    main()
