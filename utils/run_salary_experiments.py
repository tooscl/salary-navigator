"""Small reproducible baselines for the three mandatory salary tasks."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_pinball_loss, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.prepare_salary_experiments import CLASS_NAMES, FEATURES, label_class


def train_model(frame, *, alpha=None, binary=False):
    columns = list(FEATURES)
    transformers = [("categorical", OneHotEncoder(handle_unknown="ignore"), list(FEATURES))]
    if alpha is None:
        columns += ["offer_salary"]
        transformers.append(("offer", "passthrough", ["offer_salary"]))
        estimator = RandomForestClassifier(n_estimators=100, max_depth=6,
                                          min_samples_leaf=5, class_weight="balanced",
                                          random_state=42, n_jobs=1)
        target = "below_p25_binary" if binary else "market_class"
    else:
        estimator = GradientBoostingRegressor(loss="quantile", alpha=alpha,
                                             n_estimators=60, max_depth=2,
                                             min_samples_leaf=10, random_state=42)
        target = "salary_target"
    model = make_pipeline(ColumnTransformer(transformers), estimator)
    train = frame[frame.split.eq("train")]
    if train.empty:
        raise ValueError("Empty training data")
    model.fit(train[columns], train[target])
    return model, columns


def class_metrics(y, pred, labels):
    counts = pd.Series(y).value_counts()
    return {"n": len(y), "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            # Fixed-label macro recall; equals balanced accuracy if all classes occur.
            "balanced_accuracy_fixed_labels": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
            "all_classes_present": all(counts.get(c, 0) > 0 for c in labels),
            "labels": list(labels), "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist()}


def run_experiments(regression, classes, *, optional=False):
    """Fit on train only. Hyperparameters are fixed before any holdout scoring."""
    for frame in [regression, classes]:
        if frame.empty or set(frame.split.unique()) != {"train", "validation", "test"}:
            raise ValueError("All three nonempty splits are required for the smoke experiments")
        if frame.groupby("split_group").split.nunique().gt(1).any():
            raise ValueError("Employer/duplicate group crosses splits")
    quantiles = [.25, .5, .75] + ([.1, .9] if optional else [])
    models = {q: train_model(regression, alpha=q) for q in quantiles}
    classifier, class_features = train_model(classes)
    majority = classes[classes.split.eq("train")].market_class.mode().iloc[0]
    train = regression[regression.split.eq("train")]
    reference = train.groupby("cohort").salary_target.quantile(quantiles).unstack()
    metrics = {"mandatory": {}, "optional": {}, "parameters": {
        "seed": 42, "regressor": "GradientBoostingRegressor(quantile, 60 trees, depth 2, leaf 10)",
        "classifier": "RandomForestClassifier(100 trees, depth 6, leaf 5, balanced)",
        "quantile_intervals": "raw predictions; no silent crossing correction",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__}}}
    predictions = []
    for split in ["validation", "test"]:
        holdout = regression[regression.split.eq(split)].copy()
        y = holdout.salary_target
        raw = {q: model.predict(holdout[features]) for q, (model, features) in models.items()}
        base = {q: holdout.cohort.map(reference[q]).to_numpy() for q in quantiles}
        split_result = {}
        for name, estimates in [("quantile_model", raw), ("train_segment_quantiles", base)]:
            split_result[name] = {
                "n": len(holdout), "p50_mae": mean_absolute_error(y, estimates[.5]),
                "pinball": {str(q): mean_pinball_loss(y, estimates[q], alpha=q) for q in [.25, .5, .75]},
                "p25_p75_coverage": float(np.mean((y >= estimates[.25]) & (y <= estimates[.75]))),
                "p25_p75_mean_signed_width": float(np.mean(estimates[.75] - estimates[.25])),
                "quantile_crossing_rate": float(np.mean((estimates[.25] > estimates[.5]) | (estimates[.5] > estimates[.75]))),
            }
        # Report segment sample size and model errors, not just a pooled score.
        by_segment = holdout[["cohort"]].copy()
        by_segment["abs_error"] = np.abs(y.to_numpy() - raw[.5])
        by_segment["covered"] = ((y >= raw[.25]) & (y <= raw[.75])).astype(float).to_numpy()
        segment_scores = by_segment.groupby("cohort").agg(n=("abs_error", "size"), mae=("abs_error", "mean"), coverage=("covered", "mean")).reset_index()
        segment_scores["insufficient_holdout_support"] = segment_scores.n.lt(5)
        split_result["by_segment"] = segment_scores.to_dict("records")
        ch = classes[classes.split.eq(split)]
        cp = classifier.predict(ch[class_features])
        split_result["three_class"] = {
            "learned_model": class_metrics(ch.market_class, cp, CLASS_NAMES),
            "train_majority": class_metrics(ch.market_class, np.repeat(majority, len(ch)), CLASS_NAMES)}
        rule_low = ch.cohort.map(reference[.25]).to_numpy()
        rule_high = ch.cohort.map(reference[.75]).to_numpy()
        split_result["three_class"]["reference_rule_sanity_only"] = class_metrics(
            ch.market_class, label_class(ch.offer_salary, rule_low, rule_high), CLASS_NAMES)
        split_result["three_class"]["reference_rule_note"] = (
            "Perfect by construction: validates pseudo-label reproduction, not real market accuracy.")
        quantile_prediction = holdout[["source", "id"]].copy()
        quantile_prediction["model_p25"] = raw[.25]
        quantile_prediction["model_p75"] = raw[.75]
        comparable = ch.merge(quantile_prediction, on=["source", "id"], validate="one_to_one")
        valid = comparable.model_p25.le(comparable.model_p75)
        if valid.any():
            rule_metrics = class_metrics(comparable.loc[valid, "market_class"],
                label_class(comparable.loc[valid, "offer_salary"], comparable.loc[valid, "model_p25"],
                            comparable.loc[valid, "model_p75"]), CLASS_NAMES)
            rule_metrics["n_abstained_crossing"] = int((~valid).sum())
            split_result["three_class"]["predicted_quantile_rule"] = rule_metrics
        metrics["mandatory"][split] = split_result
        prediction = holdout[["source", "id", "split", "cohort", "salary_target"]].copy()
        for q in [.25, .5, .75]:
            prediction[f"pred_p{int(q*100)}"] = raw[q]
            prediction[f"baseline_p{int(q*100)}"] = base[q]
        prediction = prediction.merge(pd.DataFrame({"source": ch.source, "id": ch.id,
                                                      "true_class": ch.market_class, "pred_class": cp}),
                                       on=["source", "id"], how="left", validate="one_to_one")
        predictions.append(prediction)
        if optional:
            metrics["optional"][split] = {
                "extended_quantiles": {str(q): mean_pinball_loss(y, raw[q], alpha=q) for q in [.1, .9]},
                "p10_p90_coverage": float(np.mean((y >= raw[.1]) & (y <= raw[.9]))),
                "p10_p90_crossing_rate": float(np.mean(raw[.1] > raw[.9]))}
    if optional:
        binary_model, binary_features = train_model(classes, binary=True)
        for split in ["validation", "test"]:
            ch = classes[classes.split.eq(split)]
            metrics["optional"][split]["below_p25_binary"] = class_metrics(
                ch.below_p25_binary, binary_model.predict(ch[binary_features]), [0, 1])
    return metrics, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optional", action="store_true")
    args = parser.parse_args()
    regression = pd.read_csv(args.data / "regression.csv", dtype={"source": str, "id": str}, keep_default_na=False)
    classes = pd.read_csv(args.data / "three_class.csv", dtype={"source": str, "id": str}, keep_default_na=False)
    metrics, predictions = run_experiments(regression, classes, optional=args.optional)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions.to_csv(args.output / "predictions.csv", index=False)
    print(json.dumps({s: {"p50_mae": m["quantile_model"]["p50_mae"],
                               "class_macro_f1": m["three_class"]["learned_model"]["macro_f1"]}
                      for s, m in metrics["mandatory"].items()}, indent=2))


if __name__ == "__main__":
    main()
