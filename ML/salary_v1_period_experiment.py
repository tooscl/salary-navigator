"""Compare V1 training with and without salaries treated as monthly by default."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import run_salary_routing as routing
import salary_gold as gold
from ML.normalized_salary import run as m4
from ML.normalized_salary.data import TARGET, condition_block, prepare_rows, scope
from utils.salary_normalization import NOTEBOOK_CONFIG, RULES_VERSION


KEY = ["source", "id"]
QUANTILES = ["p25", "p50", "p75"]
CHANGE = {"exclude_assumed_month_from_training": True}
V1_CODE = (
    "ML/salary_v1_period_experiment.py",
    "ML/normalized_salary/data.py",
    "ML/normalized_salary/run.py",
    "ML/text_features/conditions.py",
    "ML/text_features/redaction.py",
    "utils/salary_normalization.py",
)


def prepare(raw):
    """Keep the original period, even when V1 assigns a monthly target."""
    data, scope_counts = scope(raw.replace("", np.nan))
    data = prepare_rows(data)
    rows = data.loc[data.in_model_range].reset_index(drop=True).copy()
    rows["assumed_month"] = rows.salary_unit.eq("unspecified")
    # Each vacancy contributes one unit of weight across its retained scenarios.
    rows["row_weight"] = 1 / rows.groupby("vacancy_key")["vacancy_key"].transform("size")
    keys = pd.MultiIndex.from_frame(raw[KEY])
    raw_groups = pd.Series(gold.make_groups(raw).to_numpy(), index=keys)
    rows["group"] = raw_groups.reindex(pd.MultiIndex.from_frame(rows[KEY])).to_numpy()
    rows["priority"] = pd.MultiIndex.from_frame(rows[KEY]).isin(
        pd.MultiIndex.from_frame(gold.priority_vacancies(raw)[KEY])
    )
    if not NOTEBOOK_CONFIG.unspecified_as_month or NOTEBOOK_CONFIG.impute_missing_hours:
        raise ValueError("This protocol requires V1 monthly default and no imputation of working hours.")
    if rows.group.isna().any() or not rows.assumed_month.any():
        raise ValueError("V1 vacancy grouping or assumed-period sample is empty/incomplete.")

    # Build the split once on the same V1 dataset for both training variants.
    vacancies = rows.drop_duplicates("vacancy_key").sort_values(KEY)
    groups = {}
    for fold, (_, test) in enumerate(GroupKFold(n_splits=3).split(vacancies, groups=vacancies.group)):
        groups.update(dict.fromkeys(vacancies.iloc[test].group, fold))
    rows["evaluation_fold"] = rows.group.map(groups)
    return rows, scope_counts


def loss_columns(frame):
    values = frame[QUANTILES].to_numpy(dtype=float)
    actual = frame.y.to_numpy(dtype=float)
    return {
        "pinball": gold.losses(actual, values).mean(axis=1),
        "mae": np.abs(actual - values[:, 1]),
        "coverage": (actual >= values[:, 0]) & (actual <= values[:, 2]),
    }


def quality(frame):
    errors = loss_columns(frame)
    weight = frame.row_weight
    scaled = {f"scaled_{name}": np.average(errors[key] / frame.scale, weights=weight)
              for name, key in (("pinball", "pinball"), ("p50_mae", "mae"))}
    n = frame.vacancy_key.nunique()
    return {"n": n, "available_n": n, "groups": frame.group.nunique(),
            **{name: np.average(value, weights=weight) for name, value in errors.items()}, **scaled}


def evaluate(cases):
    baseline, candidate = cases["baseline"], cases["hypothesis"]
    keys = [*KEY, "fold", "group", "priority", "y", "scale", "row_weight", "hours_variant_index"]
    pd.testing.assert_frame_equal(baseline[keys], candidate[keys])
    metrics = {name: {} for name in cases}
    comparison = {}
    for subset, select in (("all", np.ones(len(baseline), dtype=bool)), ("gold", baseline.priority)):
        base, cand = baseline.loc[select], candidate.loc[select]
        if base.empty:
            raise ValueError(f"No test vacancies in {subset}.")
        a, b = quality(base), quality(cand)
        for name, q in (("baseline", a), ("hypothesis", b)):
            metrics[name][subset] = {
                "quality": q,
                "coverage": {"total": q["n"], "eligible": q["n"], "scored": q["n"],
                             "scored_eligible": q["n"], "prediction_share": 1.0, "test_prediction_share": 1.0},
            }
        delta = (loss_columns(cand)["pinball"] - loss_columns(base)["pinball"]) / base.scale
        # Sum scenario-weighted losses per vacancy before grouping the bootstrap.
        by_job = (base.assign(delta=delta * base.row_weight)
                  .groupby(["group", "vacancy_key"], as_index=False).delta.sum())
        fields = ("pinball", "mae", "scaled_pinball", "scaled_p50_mae", "coverage")
        comparison[subset] = {
            "n": a["n"], "groups": a["groups"],
            "baseline": {key: a[key] for key in fields},
            "candidate": {key: b[key] for key in fields},
            "candidate_minus_baseline": {key: b[key] - a[key] for key in fields},
            "scaled_pinball_delta_group_bootstrap_95pct": routing.paired_group_interval(by_job.delta, by_job.group),
            "prediction_share_delta": 0.0, "test_prediction_share_delta": 0.0,
        }
    return metrics, comparison


def run(name, raw, baseline, *, destination, code, libraries, machine, notes, table_row_url):
    rows, scope_counts = prepare(raw)
    conditions = condition_block(rows)
    base_spec = next(item for item in m4.MODELS if item["name"] == "M4_catboost_card_conditions")
    # Use the notebook's global tree limit and depth for this paired V1 check.
    params = {"iterations": baseline["global_iterations"], "depth": baseline["depth"],
              "od_wait": 40, "thread_count": 5, "max_ctr_complexity": 1}
    spec = {**base_spec, "catboost": params}
    x, cats, nums = m4.feature_frame(rows, conditions, spec)
    y = np.log(rows[TARGET].to_numpy(dtype=float))
    w = rows.row_weight.to_numpy(dtype=float)
    predictions = {"baseline": [], "hypothesis": []}
    fit = {case: [] for case in predictions}
    splits, excluded = {}, []
    assumed = rows.assumed_month.to_numpy()
    for fold in range(3):
        train, val, test = gold.split(rows, fold)
        val, test = (part.loc[~part.assumed_month] for part in (val, test))
        removed = train.loc[train.assumed_month, KEY].drop_duplicates()
        excluded.append(removed.assign(fold=fold))
        splits[str(fold)] = {part: row.vacancy_key.drop_duplicates().tolist()
                             for part, row in (("train", train), ("validation", val), ("test", test))}
        if not len(removed) or val.empty or test.empty:
            raise ValueError(f"Fold {fold}: missing assumption cases, validation or test.")
        if any(set(a.group) & set(b.group) for a, b in ((train, val), (train, test), (val, test))):
            raise ValueError(f"Fold {fold}: overlapping employer or duplicate groups.")
        split = np.full(len(rows), "unused", dtype=object)
        split[train.index], split[val.index], split[test.index] = "train", "validation", "test"
        scale = m4.weighted_quantile(train[TARGET], train.row_weight, 0.5)
        for case in predictions:
            model_split = split.copy()
            if case == "hypothesis":
                model_split[(split == "train") & assumed] = "unused"
            model_train = rows.loc[model_split == "train"]
            if model_train.empty:
                raise ValueError(f"Fold {fold}: no training rows for {case}.")
            print(f"{case}, fold {fold}: {model_train.vacancy_key.nunique()} train, "
                  f"{val.vacancy_key.nunique()} validation, {test.vacancy_key.nunique()} test", flush=True)
            wall, cpu = perf_counter(), process_time()
            raw_prediction, info = m4.fit_predict(spec, x, cats, nums, y, w, model_split, rows, print)
            wall, cpu = perf_counter() - wall, process_time() - cpu
            shifts = [m4.weighted_quantile(y[val.index] - raw_prediction[val.index, j], w[val.index], q)
                      for j, q in enumerate(m4.QUANTILES)]
            values = np.exp(np.sort(raw_prediction[test.index] + shifts, axis=1))
            if not np.isfinite(values).all():
                raise ValueError(f"Fold {fold}: invalid monthly predictions for {case}.")
            pred = test[[*KEY, "group", "priority", "vacancy_key", "row_weight", "hours_variant_index"]].copy()
            pred[QUANTILES] = values
            predictions[case].append(pred.assign(y=test[TARGET], scale=scale, fold=fold))
            fit[case].append({
                "fold": fold, "training_time": {"wall_seconds": wall, "process_cpu_seconds": cpu},
                "models": [{"name": "global", "weights": None, "training_rows": len(model_train),
                            "training_vacancies": model_train.vacancy_key.nunique(),
                            "validation_rows": len(val), "validation_vacancies": val.vacancy_key.nunique(),
                            "tree_count": info["trees"], "shifts_log": shifts}],
            })

    metrics, comparison = evaluate({key: pd.concat(parts, ignore_index=True) for key, parts in predictions.items()})
    excluded = pd.concat(excluded, ignore_index=True).sort_values(["fold", *KEY])
    runs = {
        case: {
            "config": {"catboost": {**m4.CATBOOST_PARAMS, **params}, "features": cats + nums,
                       "exclude_assumed_month_from_training": case == "hypothesis"},
            "fit": fit[case], "metrics": metrics[case],
            "training_time": {key: sum(record["training_time"][key] for record in fit[case])
                              for key in ("wall_seconds", "process_cpu_seconds")},
        } for case in predictions
    }
    report = {
        "version": 3, "experiment_id": name, "experiment_kind": "v1_assumed_month_ablation",
        "change": {"parameter": next(iter(CHANGE)), "before": False, "after": True}, **notes,
        "code": code, "libraries": libraries, "machine": machine,
        "experiment_table": {"experiment_id": name, "row_url": table_row_url},
        "replayed_from": None, "reference_baseline": {},
        "data": {"path": "Data/dataset/vacancies.csv", "revision": baseline["snapshot_revision"],
                 "sha256": baseline["dataset_sha256"], "rows": len(raw), "scope": scope_counts,
                 "v1_eligible_vacancies": rows.vacancy_key.nunique(),
                 "assumed_month_vacancies": rows.loc[rows.assumed_month, "vacancy_key"].nunique(),
                 "splits": splits, "excluded_training_ids": "excluded_training_ids.csv"},
        "rules": {"normalization": RULES_VERSION, "config": NOTEBOOK_CONFIG.__dict__,
                  "target": TARGET, "target_transform": "log",
                  "assumed_month": "V1-normalized vacancy with original salary_unit == unspecified"},
        "evaluation": {
            "test_and_validation": "Same V1-normalized vacancies with an explicit pay period in both variants.",
            "gold": "Priority vacancies within the same test and M4 scope.",
            "normalization": "One shared baseline training median monthly gross per fold.",
            "grouping": "Three fixed employer/duplicate group folds.",
            "weight": "One per vacancy across its retained shift-length scenarios.",
        },
        "runs": runs, "comparison": comparison,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as temp:
        folder = Path(temp)
        excluded.to_csv(folder / "excluded_training_ids.csv", index=False, lineterminator="\n")
        (folder / "experiment.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, default=lambda value: value.item()) + "\n",
            encoding="utf-8",
        )
        folder.rename(destination)
    return destination / "experiment.json"
