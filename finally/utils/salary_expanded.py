"""Broad numeric-offer experiments, with unknown units kept unknown.

python -m utils.salary_expanded --data-output Data/derived/salary_expanded_v2 \
    --experiment-output ML/experiments/salary_expanded_v2
Both output directories must be new. No network or source mutations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_pinball_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.prepare_salary_experiments import FEATURES as BASE_FEATURES
from utils.prepare_salary_experiments import assign_groups, clean, parse_salary
from utils.run_salary_experiments import class_metrics

VERSION = "salary_expanded_v2"
FEATURES = BASE_FEATURES + ["tax_basis", "Сфера деятельности компании", "Тип предприятия",
    "Тип работ", "Ассортимент", "Способ доставки", "Автомобиль"]
ALPHAS = [.25, .5, .75]
LABELS = ["below_reference", "within_reference", "above_reference"]
VARIANTS = ["narrow_raw", "bounded_raw", "all_raw", "all_log"]
MIN_TRAIN, MIN_HOLDOUT = 30, 5


def parse_offer(value):
    """Extend v1 conservatively; keep old module and outputs reproducible."""
    text = clean(value)
    extras = [(unit, pattern) for unit, pattern in [
        ("week", r"\b(?:в|за) неделю\b"), ("day", r"\b(?:в|за) день\b")]
        if re.search(pattern, text, flags=re.I)]
    if not extras:
        return parse_salary(value)
    stripped = text
    for _, pattern in extras:
        stripped = re.sub(pattern, " ", stripped, flags=re.I)
    parsed = parse_salary(stripped)
    if len(extras) != 1 or parsed["pay_unit"] != "unknown":
        parsed.update(salary_parse_status="unparsed", pay_unit="conflict")
    else:
        parsed["pay_unit"] = extras[0][0]
    return parsed


def set_seed(frame, seed):
    result = frame.copy()
    def split(group):
        bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) % 100
        return "train" if bucket < 70 else "validation" if bucket < 85 else "test"
    result["split"] = result.split_group.map(split)
    return result


def prepare(frame, seed=42):
    required = {"source", "id", "salary_raw", "analysis_status", "export_eligibility"}
    if missing := required - set(frame):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame.fillna("").copy().reset_index(drop=True)
    if data[["source", "id"]].eq("").any().any() or data.duplicated(["source", "id"]).any():
        raise ValueError("Nonempty unique source/id required")
    for col in set(FEATURES + ["employer_name_observed", "employer_profile_url", "title", "description"])-{"tax_basis"}:
        if col not in data:
            data[col] = ""
        data[col] = data[col].map(clean)
    # Do not equate all anonymous users with one employer. Other name-based
    # groups remain conservative approximations (e.g. common personal names).
    grouped = data.copy()
    generic = grouped.employer_name_observed.str.casefold().isin(
        ["пользователь", "работодатель", "не указано", "неизвестно"])
    grouped.loc[generic, "employer_name_observed"] = ""
    grouped = assign_groups(grouped, seed)
    data[["split_group", "split"]] = grouped[["split_group", "split"]]
    parsed = pd.DataFrame(data.salary_raw.map(parse_offer).tolist())
    data = pd.concat([data, parsed], axis=1)
    data["disposition"] = "included_numeric"
    data.loc[~data.analysis_status.eq("validated") | ~data.export_eligibility.eq("included"), "disposition"] = "review_required"
    bad = ~data.salary_parse_status.eq("parsed") & data.disposition.eq("included_numeric")
    data.loc[bad, "disposition"] = "salary_" + data.loc[bad, "salary_parse_status"]
    data["target_kind"] = data.salary_form.map({"exact": "point", "closed_range": "point",
        "lower_only": "lower_endpoint", "upper_only": "upper_endpoint"}).fillna("")
    data["target_value"] = data.salary_target
    data.loc[data.target_kind.eq("lower_endpoint"), "target_value"] = data.salary_lower
    data.loc[data.target_kind.eq("upper_endpoint"), "target_value"] = data.salary_upper
    data["task"] = data.target_kind + "__" + data.pay_unit
    data["known_segment"] = data.city.ne("") & data.profession.ne("") & ~data.profession.str.contains(";", regex=False)
    data["wide_range"] = data.range_ratio.gt(2)
    # Freeze all source rows BEFORE any policy or target filtering.
    offers = data[data.disposition.eq("included_numeric")].copy()
    if not np.isfinite(offers.target_value).all() or not offers.target_value.gt(0).all():
        raise ValueError("Positive finite observed numeric targets required")
    # Strict whitelist. Raw text, employer identities, salary form/bounds/ratio,
    # and the structured amount field 'Оклад' are never model features.
    for col in FEATURES:
        offers[col] = offers[col].map(clean).replace("", "__MISSING__")
        unsafe = offers[col].str.contains(r"₽|\bруб\w*|зарплат|оклад|\d{4,}", case=False, regex=True)
        offers.loc[unsafe, col] = "__REDACTED_AMOUNT__"
    audit_cols = ["source", "id", "salary_raw", "salary_parse_status", "pay_unit", "tax_basis",
        "salary_form", "salary_lower", "salary_upper", "target_kind", "target_value", "range_ratio",
        "city", "profession", "known_segment", "split_group", "split", "task", "disposition"]
    audit = data[audit_cols]
    keep = list(dict.fromkeys(["source", "id", "source_url", "observed_at", "split_group", "split",
        *FEATURES, "salary_raw", "salary_form", "salary_lower", "salary_upper", "range_ratio",
        "known_segment", "wide_range", "target_kind", "target_value", "task", "pay_unit"]))
    offers = offers[[c for c in keep if c in offers]].sort_values(["task", "source", "id"]).reset_index(drop=True)
    return offers, audit


def training_mask(frame, variant):
    mask = frame.split.eq("train")
    if variant == "narrow_raw":
        mask &= frame.tax_basis.eq("net") & frame.known_segment & frame["График"].ne("Вахта") & frame["График"].ne("__MISSING__") & ~frame.wide_range
    elif variant == "bounded_raw":
        mask &= ~frame.wide_range
    elif variant not in ["all_raw", "all_log"]:
        raise ValueError(f"Unknown variant {variant}")
    return mask


def fit_quantiles(train, log_target=False):
    if len(train) < MIN_TRAIN or train.split_group.nunique() < 3:
        raise ValueError("Insufficient independent training support")
    target = np.log(train.target_value) if log_target else train.target_value
    models = {}
    for alpha in ALPHAS:
        model = make_pipeline(ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), FEATURES)]),
            GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=80,
                max_depth=2, min_samples_leaf=20, random_state=42))
        model.fit(train[FEATURES], target)
        models[alpha] = model
    return models


def predict_quantiles(models, holdout, log_target=False):
    result = {q: model.predict(holdout[FEATURES]) for q, model in models.items()}
    if log_target:
        result = {q: np.exp(values) for q, values in result.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite predictions")
    return result


def score(y, predictions):
    y = np.asarray(y)
    return {"n": len(y), "mae": mean_absolute_error(y, predictions[.5]),
        "median_absolute_error": float(np.median(np.abs(y - predictions[.5]))),
        "wape": float(np.abs(y-predictions[.5]).sum()/np.abs(y).sum()),
        "mean_pinball": float(np.mean([mean_pinball_loss(y, predictions[q], alpha=q) for q in ALPHAS])),
        **{f"pinball_p{int(q*100)}": mean_pinball_loss(y, predictions[q], alpha=q) for q in ALPHAS},
        "coverage": float(np.mean((y >= predictions[.25]) & (y <= predictions[.75]))),
        "mean_signed_width": float(np.mean(predictions[.75]-predictions[.25])),
        "crossing_rate": float(np.mean((predictions[.25] > predictions[.5]) | (predictions[.5] > predictions[.75])))}


def reference_predictions(train, holdout):
    """Train-only baseline: city+profession+tax, profession+tax, tax, task.

    Never cross unit/target tasks. Broad fallback is explicitly recorded.
    """
    levels = [["city", "profession", "tax_basis"], ["profession", "tax_basis"], ["tax_basis"]]
    tables = []
    for cols in levels:
        table = {}
        for key, group in train.groupby(cols, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            if len(group) >= 20 and group.split_group.nunique() >= 3:
                table[key] = group.target_value.quantile(ALPHAS).to_numpy()
        tables.append((cols, table))
    global_q = train.target_value.quantile(ALPHAS).to_numpy()
    values, used = [], []
    for row in holdout.to_dict("records"):
        value, name = global_q, "task_only"
        for cols, table in tables:
            if any(row[c] == "__MISSING__" for c in cols):
                continue
            key = tuple(row[c] for c in cols)
            if key in table:
                value, name = table[key], "+".join(cols)
                break
        values.append(value)
        used.append(name)
    array = np.array(values)
    return {q: array[:, i] for i, q in enumerate(ALPHAS)}, used


def run_task(frame, variants=None):
    task = frame.task.iloc[0]
    variants = variants or (VARIANTS if frame.target_kind.iloc[0] == "point" else ["all_raw", "all_log"])
    records, prediction_tables, status = [], {}, []
    val, test = (frame[frame.split.eq(s)] for s in ["validation", "test"])
    for variant in variants:
        train = frame[training_mask(frame, variant)]
        base = {"task": task, "variant": variant, "n_train": len(train), "train_groups": train.split_group.nunique()}
        if len(train) < MIN_TRAIN or train.split_group.nunique() < 3 or len(val) < MIN_HOLDOUT or len(test) < MIN_HOLDOUT:
            status.append({**base, "status": "insufficient_support", "n_validation": len(val), "n_test": len(test)})
            continue
        log = variant == "all_log"
        models = fit_quantiles(train, log)
        status.append({**base, "status": "fitted", "n_validation": len(val), "n_test": len(test)})
        for split, holdout in [("validation", val), ("test", test)]:
            pred = predict_quantiles(models, holdout, log)
            baseline, levels = reference_predictions(train, holdout)
            for model_name, estimates in [("model", pred), ("baseline", baseline)]:
                records.append({**base, "split": split, "scope": "all", "estimator": model_name,
                    **score(holdout.target_value, estimates)})
                strict = (holdout.tax_basis.eq("net") & holdout.known_segment & ~holdout.wide_range &
                    holdout["График"].ne("Вахта") & holdout["График"].ne("__MISSING__")).to_numpy()
                if strict.any():
                    records.append({**base, "split": split, "scope": "common_strict", "estimator": model_name,
                        **score(holdout.target_value.to_numpy()[strict], {q: v[strict] for q,v in estimates.items()})})
            saved = holdout[["source", "id", "task", "split", "split_group", "target_value", "city", "profession",
                "tax_basis", "salary_form", "wide_range", "known_segment"]].copy()
            for q in ALPHAS:
                saved[f"pred_p{int(q*100)}"] = pred[q]
                saved[f"baseline_p{int(q*100)}"] = baseline[q]
            saved["baseline_level"] = levels
            prediction_tables[(variant, split)] = saved
    return records, prediction_tables, status


def make_labels(frame):
    """Point offers only, with tax-specific train references and group exclusion.

    Fallback hierarchy is explicit. Unsupported reference != unusable regression.
    """
    rows = []
    point = frame[frame.target_kind.eq("point")]
    for task, group in point.groupby("task", sort=True):
        train = group[group.split.eq("train")]
        cache = {}
        for row in group.to_dict("records"):
            own = row["split_group"] if row["split"] == "train" else None
            city, profession, tax = (row[k] for k in ["city", "profession", "tax_basis"])
            cache_key = (own, city, profession, tax)
            if cache_key not in cache:
                ref = train[train.tax_basis.eq(tax)]
                if own:
                    ref = ref[ref.split_group.ne(own)]
                options = []
                if row["known_segment"]:
                    options.append(("city+profession+tax", ref[ref.city.eq(city) & ref.profession.eq(profession)]))
                if profession != "__MISSING__" and ";" not in profession:
                    options.append(("profession+tax", ref[ref.profession.eq(profession)]))
                options.append(("unit+tax", ref))
                answer = None
                for name, reference in options:
                    if len(reference) >= 30 and reference.split_group.nunique() >= 3:
                        q = reference.target_value.quantile(ALPHAS).to_numpy()
                        if q[0] < q[2]:
                            answer = (name, len(reference), *q)
                            break
                cache[cache_key] = answer
            answer = cache[cache_key]
            record = {"source": row["source"], "id": row["id"], "task": task, "split": row["split"],
                "split_group": row["split_group"], "reference_status": "supported" if answer else "insufficient_support"}
            if answer:
                name, n, low, median, high = answer
                label = LABELS[0] if row["target_value"] < low else LABELS[2] if row["target_value"] > high else LABELS[1]
                record.update(reference_level=name, reference_n=n, reference_p25=low, reference_p50=median,
                    reference_p75=high, reference_class=label)
            rows.append(record)
    return pd.DataFrame(rows)


def fit_classification(offers, labels, predictions, selected):
    records = []
    all_classes = offers.merge(labels, on=["source", "id", "task", "split", "split_group"], validate="one_to_one")
    for task, group in all_classes[all_classes.reference_status.eq("supported")].groupby("task", sort=True):
        train = group[group.split.eq("train")]
        if len(train) < MIN_TRAIN or train.reference_class.nunique() < 3 or task not in selected:
            continue
        group = group.copy()
        group["offer_value"] = group.target_value
        train = group[group.split.eq("train")]
        model = make_pipeline(ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), FEATURES),
            ("amount", "passthrough", ["offer_value"])]),
            RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=1))
        model.fit(train[FEATURES+["offer_value"]], train.reference_class)
        majority = train.reference_class.mode().iloc[0]
        for split in ["validation", "test"]:
            holdout = group[group.split.eq(split)]
            if holdout.empty:
                continue
            for name, pred in [("random_forest", model.predict(holdout[FEATURES+["offer_value"]])),
                               ("majority", np.repeat(majority, len(holdout)))]:
                records.append({"task": task, "split": split, "model": name,
                    **class_metrics(holdout.reference_class, pred, LABELS)})
            pred = predictions[(task, selected[task], split)]
            joined = holdout.merge(pred[["source", "id", "pred_p25", "pred_p75"]], on=["source", "id"], validate="one_to_one")
            valid = joined.pred_p25.le(joined.pred_p75)
            if valid.any():
                j = joined[valid]
                rule = np.where(j.target_value < j.pred_p25, LABELS[0],
                    np.where(j.target_value > j.pred_p75, LABELS[2], LABELS[1]))
                records.append({"task": task, "split": split, "model": "predicted_quantile_rule",
                    "n_abstained": int((~valid).sum()), **class_metrics(j.reference_class, rule, LABELS)})
    return all_classes, records


def select_variants(metrics):
    candidates = metrics[(metrics.split == "validation") & (metrics.scope == "all") & (metrics.estimator == "model")]
    return {task: rows.sort_values(["mean_pinball", "variant"]).iloc[0].variant
            for task, rows in candidates.groupby("task", sort=True)}


def recommend_estimators(metrics, selected):
    """Keep a matched train-only baseline when it beats the fitted model on validation."""
    result = {}
    for task, variant in selected.items():
        rows = metrics[(metrics.task == task) & (metrics.variant == variant) &
            (metrics.split == "validation") & (metrics.scope == "all")]
        # Prefer the simpler reference for numerical ties.
        best = rows.sort_values(["mean_pinball", "estimator"]).iloc[0]
        result[task] = best.estimator
    return result


def run(offers, *, robustness_seeds=(17, 73)):
    all_records, statuses, predictions = [], [], {}
    for task, group in offers.groupby("task", sort=True):
        print(f"Fitting {task}: {len(group)} rows", flush=True)
        records, pred, status = run_task(group)
        all_records.extend(records)
        statuses.extend(status)
        predictions.update({(task, variant, split): value for (variant, split), value in pred.items()})
    if not all_records:
        raise ValueError("No supported model tasks: require >=30 train rows, >=3 train groups, >=5 rows in both holdouts")
    metrics = pd.DataFrame(all_records)
    selected = select_variants(metrics)
    recommended = recommend_estimators(metrics, selected)
    labels = make_labels(offers)
    classes, classification = fit_classification(offers, labels, predictions, selected)
    robustness = []
    for seed in robustness_seeds:
        tagged = set_seed(offers, seed)
        for task in ["point__shift", "point__unknown"]:
            if task not in selected:
                continue
            records, _, _ = run_task(tagged[tagged.task.eq(task)], [selected[task]])
            robustness.extend({**r, "seed": seed} for r in records)
    robustness.extend({**r, "seed": 42} for r in all_records
        if r["task"] in ["point__shift", "point__unknown"] and r["variant"] == selected.get(r["task"]))
    saved_predictions = []
    for (task, variant, split), data in predictions.items():
        if selected.get(task) == variant:
            data = data.copy()
            data["variant"] = variant
            data["recommended_estimator"] = recommended[task]
            for q in ALPHAS:
                source = f"{'pred' if recommended[task] == 'model' else 'baseline'}_p{int(q*100)}"
                data[f"recommended_p{int(q*100)}"] = data[source]
            saved_predictions.append(data)
    return {"metrics": metrics, "task_status": pd.DataFrame(statuses), "selected": selected,
        "predictions": pd.concat(saved_predictions, ignore_index=True), "classes": classes,
        "classification": classification, "robustness": pd.DataFrame(robustness),
        "recommended": recommended}


def save(offers, audit, result, data_output, experiment_output, *, input_path="Data/dataset/vacancies.csv"):
    if data_output.exists() or experiment_output.exists():
        raise FileExistsError("Use new output directories; completed artifacts are immutable")
    data_output.mkdir(parents=True)
    experiment_output.mkdir(parents=True)
    offers.to_csv(data_output / "numeric_offers.csv", index=False)
    audit.to_csv(data_output / "audit.csv", index=False)
    result["classes"].to_csv(data_output / "point_reference_labels.csv", index=False)
    support = offers.groupby(["task", "pay_unit", "target_kind", "split"]).agg(
        n=("id", "size"), groups=("split_group", "nunique")).reset_index()
    support.to_csv(data_output / "support.csv", index=False)
    for name in ["metrics", "task_status", "predictions", "robustness"]:
        result[name].to_csv(experiment_output / f"{name}.csv", index=False)
    manifest = {"version": VERSION, "input": str(input_path), "input_rows": len(audit),
        "numeric_offers": len(offers), "numeric_coverage": len(offers)/len(audit),
        "dispositions": audit.disposition.value_counts().to_dict(),
        "target_kinds": offers.target_kind.value_counts().to_dict(),
        "point_units": offers[offers.target_kind.eq("point")].pay_unit.value_counts().to_dict(),
        "features": FEATURES, "selected_by_validation_mean_pinball": result["selected"],
        "recommended_estimator_by_validation": result["recommended"],
        "primary_seed": 42, "robustness_seeds": sorted(set(result["robustness"].seed)-{42}) if not result["robustness"].empty else [],
        "fitted_task_rows": int(offers.task.isin(result["selected"]).sum()),
        "split_policy": "full-source employer/duplicate groups before target/policy filters; generic anonymous names ignored",
        "selection": "validation mean of pinball@.25,.5,.75 on the SAME broad holdout within each task",
        "support": {"min_train": MIN_TRAIN, "min_holdout_each": MIN_HOLDOUT, "min_train_groups": 3},
        "model": {"regressor": "GradientBoostingRegressor quantile", "n_estimators": 80,
            "max_depth": 2, "min_samples_leaf": 20, "seed": 42},
        "classifier_results": result["classification"],
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__},
        "warnings": ["Unknown period is NOT month; targets are published numeric offers, not actual pay.",
            "Lower/upper endpoints are distinct tasks, never imputed exact salaries.",
            "Wide midpoints, unknown tax/geography, and rotation remain flagged.",
            "Reference classes are experimental and may use broad fallback; not external market truth.",
            "Groups approximate employers; common names can merge unrelated employers.",
            "Three group seeds are sensitivity checks, not independent temporal validation."]}
    (experiment_output / "summary.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    (data_output / "summary.json").write_text(json.dumps({k:v for k,v in manifest.items() if k != "classifier_results"},ensure_ascii=False,indent=2),encoding="utf8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Data/dataset/vacancies.csv"))
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--experiment-output", type=Path, required=True)
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args()
    if args.data_output.exists() or args.experiment_output.exists():
        parser.error("Output directory exists. Select a new name.")
    offers, audit = prepare(pd.read_csv(args.input, dtype=str, keep_default_na=False))
    result = run(offers, robustness_seeds=() if args.skip_robustness else (17,73))
    summary = save(offers, audit, result, args.data_output, args.experiment_output, input_path=args.input)
    print(json.dumps({"numeric_offers": summary["numeric_offers"], "point_units": summary["point_units"],
        "selected": result["selected"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
