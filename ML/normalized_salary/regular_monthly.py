"""A single monthly net salary predictor for vacancies outside rotation and remote work."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from ML.text_features.redaction import clean_text

from .data import VACANCIES
from .monthly_core import (
    COLUMNS, HASHES, KEY, apply_calibration, build_features, calibrate, fit_model,
    metrics, net_amount, raw_predictions, read_benchmark, read_cards,
)
from .regular_preprocess import index_clusters, offer_clusters, training_representatives, write_audit

SEGMENT = "non_rotation_non_remote"
INCLUDED_MODES = {"regular", "part_time"}
ROUTING_FIELDS = ["График", "Формат работы"]
WORDS = re.compile(r"[^a-zа-яё ]+", flags=re.IGNORECASE)
CONTACTS = re.compile(r"(?:https?://|www\.)\S+|\b\S+@\S+")
SPACE = re.compile(r"\s+")


def in_segment(cards):
    missing = [column for column in ROUTING_FIELDS if column not in cards]
    if missing:
        raise ValueError(f"Segment routing needs card fields: {', '.join(missing)}")
    rotation = cards["График"].str.contains("вахт", case=False, na=False)
    remote = cards["Формат работы"].str.contains("удал", case=False, na=False)
    return ~(rotation | remote)


def clean_for_vectorizer(value):
    without_contacts = CONTACTS.sub(" ", clean_text(value))
    return SPACE.sub(" ", WORDS.sub(" ", without_contacts.lower())).strip()


def card_text(cards):
    text = cards.reindex(columns=["title", "description"]).fillna("")
    title = text.title.map(clean_for_vectorizer)
    descriptions = text.description.map(clean_for_vectorizer)
    return (title + " " + title + " " + descriptions).reset_index(drop=True)


def text_features(base, text, training=None, encoder=None):
    with threadpool_limits(limits=3):
        if encoder is None:
            encoder = make_pipeline(
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                max_features=30_000, sublinear_tf=True, dtype=np.float32),
                TruncatedSVD(n_components=32, n_iter=5, random_state=42),
            )
            encoder.fit(text.loc[training])
        vectors = encoder.transform(text)
    columns = [f"text_svd_{i:02d}" for i in range(vectors.shape[1])]
    return base.join(pd.DataFrame(vectors, columns=columns)), encoder


def freeze_segment(args):
    data, roles, cards = read_benchmark(args.raw, args.benchmark, args.roles)
    selected = in_segment(cards)
    if not selected.equals(data["mode"].isin(INCLUDED_MODES)):
        raise ValueError("Source routing and all December test modes must agree")
    data = data.loc[selected].reset_index(drop=True)
    cards = cards.loc[selected].reset_index(drop=True)
    roles = roles.merge(data[KEY], on=KEY, validate="many_to_one")
    return data, roles, cards


def fit_one(x, cats, labels, fit, tune, cal, threads, iterations=None):
    y, weights = labels.target_value, labels.weight
    model = fit_model(x, cats, y, weights, fit, tune, threads, iterations=iterations)
    state = calibrate(raw_predictions(model, x.loc[cal], cats, threads),
                      y.loc[cal].to_numpy(), weights.loc[cal].to_numpy())
    return model, state


def score_test(data, raw, scaled):
    benchmarks = {
        "segment_catboost": raw, "segment_catboost_mape": scaled,
        "december_M4": data[COLUMNS].to_numpy(),
        "december_M4_mape": data[["mape_" + name for name in COLUMNS]].to_numpy(),
    }
    scopes = {
        "all": np.ones(len(data), dtype=bool),
        "confirmed_month": data.confirmed.to_numpy(),
        "assumed_month": ~data.confirmed.to_numpy(),
        **{mode: data["mode"].eq(mode).to_numpy() for mode in sorted(INCLUDED_MODES)},
    }
    y, weights = data.target_value.to_numpy(), data.weight.to_numpy()
    return pd.DataFrame([
        {"model": name, "scope": scope, **metrics(y[mask], weights[mask], values[mask])}
        for name, values in benchmarks.items() for scope, mask in scopes.items()
    ])


def train(args):
    data, roles, cards = freeze_segment(args)
    clusters = offer_clusters(args.raw, data) if args.deduplicate else None
    cluster_map = index_clusters(clusters) if clusters is not None else None
    base, cats = build_features(cards)
    text = card_text(cards)
    nominal = np.full((len(data), 3), np.nan)
    adjusted = np.full_like(nominal, np.nan)
    audits = []
    for fold in sorted(data.fold.unique()):
        fold_roles = roles.loc[roles.fold.eq(fold), [*KEY, "split"]]
        split = data[KEY].merge(fold_roles, on=KEY, validate="one_to_one").split
        fit, tune, cal, test = [split.index[split.eq(role)]
                               for role in ("train", "tune", "calibration", "test")]
        assert data.loc[test, "fold"].eq(fold).all()
        original_fit = len(fit)
        holdout_overlap = 0
        if cluster_map is not None:
            fit, holdout_overlap = training_representatives(data, cluster_map, fit,
                                                            tune.union(cal).union(test))
        x, _ = text_features(base, text, training=fit)
        model, state = fit_one(x, cats, data, fit, tune, cal, args.threads)
        nominal[test], adjusted[test] = apply_calibration(
            raw_predictions(model, x.loc[test], cats, args.threads), state)
        audits.append({"fold": int(fold), "trees": model.tree_count_,
                       "original_fit": original_fit, "fit": len(fit), "held_offer_overlap": holdout_overlap,
                       **state})
        print(f"Fold {fold + 1}: {len(test)} test rows, {original_fit} -> {len(fit)} training rows",
              flush=True)

    for values in (nominal, adjusted):
        if (not np.isfinite(values).all() or (values <= 0).any()
                or (np.diff(values, axis=1) < 0).any()):
            raise ValueError("Invalid or incomplete out-of-fold predictions")
    report = score_test(data, nominal, adjusted)
    separation = GroupShuffleSplit(n_splits=1, test_size=.18, random_state=42)
    fit, cal = next(separation.split(base, groups=data.group))
    assert set(data.group.loc[fit]).isdisjoint(data.group.loc[cal])
    original_fit = len(fit)
    if cluster_map is not None:
        fit, _ = training_representatives(data, cluster_map, fit, cal)
    x, encoder = text_features(base, text, training=fit)
    trees = int(np.median([audit["trees"] for audit in audits]))
    model, state = fit_one(x, cats, data, fit, None, cal, args.threads, iterations=trees)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out / "model.cbm"))
    joblib.dump(encoder, args.out / "text_features.joblib", compress=3)
    info = {
        "target": "advertised_monthly_net_rub",
        "segment": SEGMENT,
        "benchmark_vacancies": len(data),
        "benchmark_groups": int(data.group.nunique()),
        "final_training_rows": len(fit), "final_training_rows_before_dedup": original_fit,
        "deduplicated": args.deduplicate,
        "final_calibration_rows": len(cal),
        "trees": trees, "categorical": cats, "columns": list(x),
        "calibration": state, "benchmark_folds": audits, "source_sha256": HASHES,
    }
    (args.out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    predictions = data[[*KEY, "fold", "group", "mode", "confirmed", "target_value", "weight"]].copy()
    predictions[COLUMNS] = adjusted
    predictions[["baseline_" + name for name in COLUMNS]] = data[["mape_" + name for name in COLUMNS]].to_numpy()
    predictions.to_csv(args.out / "predictions_oof.csv.gz", index=False)
    report.to_csv(args.out / "metrics.csv", index=False)
    if clusters is not None:
        write_audit(clusters, args.out)
    print(report.round(3).to_string(index=False))


def predict_cards(model_dir, cards, threads=4):
    if not set(KEY).issubset(cards.columns):
        raise ValueError("Input requires source and id columns")
    if not in_segment(cards).all():
        raise ValueError("This model accepts only cards outside rotation and remote work")
    result = cards[KEY].reset_index(drop=True).copy()
    if cards.empty:
        return result.reindex(columns=[*KEY, *COLUMNS])
    info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
    x, cats = build_features(cards)
    if info.get("text_features", True):
        encoder = joblib.load(model_dir / "text_features.joblib")
        x, _ = text_features(x, card_text(cards), encoder=encoder)
    if list(x) != info["columns"] or cats != info["categorical"]:
        raise ValueError("Inference features differ from the saved model schema")
    model = CatBoostRegressor()
    model.load_model(str(model_dir / "model.cbm"))
    _, values = apply_calibration(raw_predictions(model, x, cats, threads), info["calibration"])
    if info.get("output") == "v1_normalized_monthly_net_rub":
        values = net_amount(values)
    result[COLUMNS] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--raw", type=Path, default=VACANCIES)
    training.add_argument("--benchmark", type=Path, required=True)
    training.add_argument("--roles", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--threads", type=int, default=4)
    training.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict_cards(args.model, read_cards(args.input)).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
