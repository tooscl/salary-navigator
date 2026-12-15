"""Train and apply monthly net Avito market status classifiers."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


SEED = 42
KEY = ["source", "id"]
CLASSES = ["below", "inside", "above"]
MODES = {"regular", "part_time", "rotation", "remote"}
CAT = [
    "mode", "profession", "city", "region", "График", "Занятость",
    "Формат работы", "Опыт работы", "Способ оформления",
    "Количество рабочих часов в день", "Сфера деятельности компании",
]
RAW = [*KEY, "profession", "profession_resolved", "city", "city_resolved", *CAT[3:]]
FEATURES = ["monthly_net_rub", *CAT]
RUS = dict(zip(CLASSES, ("ниже рынка", "в рынке", "выше рынка")))
RAW_SHA256 = "a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path, **kwargs):
    return pd.read_csv(path, dtype={c: str for c in KEY}, **kwargs)


def prepare(frame):
    missing = {"mode", "monthly_net_rub"} - set(frame.columns)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    features = frame.reindex(columns=FEATURES).copy()
    for col in ("profession", "city"):
        resolved = f"{col}_resolved"
        if resolved in frame:
            features[col] = frame[resolved].replace("", np.nan).combine_first(features[col])
    features["monthly_net_rub"] = pd.to_numeric(features["monthly_net_rub"], errors="coerce")
    if not (np.isfinite(features.monthly_net_rub) & (features.monthly_net_rub > 0)).all():
        raise ValueError("monthly_net_rub must contain positive finite amounts")
    for col in CAT:
        features[col] = features[col].fillna("").astype(str).str.strip().replace("", "__MISSING__")
    features["mode"] = features["mode"].str.lower()
    if not features["mode"].isin(MODES).all():
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    return features


def load_data(args):
    raw_hash = digest(args.raw)
    if raw_hash != RAW_SHA256:
        raise ValueError(f"Unexpected historical snapshot SHA-256: {raw_hash}")
    labels = read(args.labels, usecols=KEY + ["group", "mode", "target_value", "confirmed"])
    labels = labels.rename(columns={"target_value": "monthly_net_rub"})
    cards = read(args.raw, usecols=RAW)
    frame = labels.merge(cards, on=KEY, validate="one_to_one")
    frame[FEATURES] = prepare(frame)
    frame["segment"] = frame["mode"].replace("part_time", "regular")
    reference = read(args.reference)
    reference = reference.loc[reference.evaluation_scope.eq("december_oof"),
                              KEY + ["fold", "segment", "actual", "reference_status"]]
    archived = read(args.baseline)
    archived = archived.loc[archived.evaluation_scope.eq("december_oof"),
                            KEY + ["fold", "market_status"]]
    archived["archived_reference"] = archived.market_status.map({v: k for k, v in RUS.items()})
    frame = frame.merge(reference, on=KEY + ["segment"], validate="one_to_one")
    frame = frame.merge(archived[KEY + ["fold", "archived_reference"]],
                        on=KEY + ["fold"], validate="one_to_one")
    if len(frame) != len(labels) or not frame.monthly_net_rub.eq(frame.actual).all():
        raise ValueError("Monthly labels and archived evaluation rows do not match")
    if not frame.reference_status.isin(CLASSES).all() or not frame.archived_reference.isin(CLASSES).all():
        raise ValueError("Unrecognized status in the archived evaluation")
    if not frame.groupby("group").fold.nunique().eq(1).all():
        raise ValueError("An employer group appears in multiple outer test folds")
    roles = read(args.splits, usecols=KEY + ["group", "fold", "split"])
    for fold, role in roles.groupby("fold"):
        if not role.groupby("group").split.nunique().eq(1).all():
            raise ValueError(f"An employer group appears in multiple roles in fold {fold}")
        recorded = role.loc[role.split.eq("test"), KEY + ["group"]]
        expected = frame.loc[frame.fold.eq(fold), KEY + ["group"]]
        if len(recorded.merge(expected, validate="one_to_one")) != len(recorded) or len(recorded) != len(expected):
            raise ValueError(f"Archived test rows do not match split file for fold {fold}")
    return frame, roles


def reference_bands(history):
    keys = [("mode",), ("mode", "profession"), ("segment", "profession"), ("segment",)]
    bands = {}
    for cols in keys:
        grouped = history.groupby([*cols, "group"]).monthly_net_rub.median()
        levels = 0 if len(cols) == 1 else list(range(len(cols)))
        for key, salaries in grouped.groupby(level=levels):
            key = key if isinstance(key, tuple) else (key,)
            bands[cols, key] = salaries.droplevel(list(range(len(cols)))).sort_values()
    return bands


def derived_labels(rows, bands, leave_group_out):
    labels = []
    for row in rows[["mode", "segment", "profession", "group", "monthly_net_rub"]].itertuples(index=False):
        paths = [(("segment",), (row.segment,))]
        if row.segment == "regular":
            paths = [(("mode", "profession"), (row.mode, row.profession)),
                     (("mode",), (row.mode,)), *paths]
        elif row.segment == "rotation":
            paths = [(("segment", "profession"), (row.segment, row.profession)), *paths]
        for fields, values in paths:
            salaries = bands.get((fields, values))
            if salaries is None:
                continue
            if leave_group_out:
                salaries = salaries.drop(row.group, errors="ignore")
            if len(salaries) < 12:
                continue
            lower, upper = np.quantile(salaries, [.25, .75])
            if lower < upper:
                labels.append("below" if row.monthly_net_rub < lower
                              else "above" if row.monthly_net_rub > upper else "inside")
                break
        else:
            raise ValueError(f"No training reference for {row.segment}")
    return np.array(labels)


def catboost(iterations, categorical=CAT):
    return CatBoostClassifier(
        iterations=iterations, depth=5, learning_rate=.07, l2_leaf_reg=5,
        loss_function="MultiClass", eval_metric="TotalF1:average=Macro",
        cat_features=categorical, random_seed=SEED, thread_count=4,
        allow_writing_files=False, verbose=False,
    )


def random_forest():
    encoded = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), CAT)],
        remainder="passthrough",
    )
    return make_pipeline(encoded, RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, max_features=.8, random_state=SEED, n_jobs=1,
    ))


def predict_classes(model, frame):
    return np.asarray(model.predict(frame[FEATURES])).ravel()


def metrics(predictions, models):
    rows, matrices = [], []
    partitions = [("all", predictions), *list(predictions.groupby("segment"))]
    for segment, part in partitions:
        for scope, subset in [("all", part), ("confirmed", part[part.confirmed])]:
            actual = subset.reference_status
            for model in models:
                pred = subset[model]
                precision, recall, f1, support = precision_recall_fscore_support(
                    actual, pred, labels=CLASSES, zero_division=0,
                )
                result = dict(segment=segment, scope=scope, model=model, n=len(subset),
                              groups=subset.group.nunique(), accuracy=accuracy_score(actual, pred),
                              macro_f1=f1.mean())
                for name, values in [("precision", precision), ("recall", recall),
                                     ("f1", f1), ("support", support)]:
                    result.update({f"{name}_{label}": value for label, value in zip(CLASSES, values)})
                rows.append(result)
                matrix = confusion_matrix(actual, pred, labels=CLASSES)
                for i, label in enumerate(CLASSES):
                    for j, predicted in enumerate(CLASSES):
                        matrices.append(dict(segment=segment, scope=scope, model=model,
                                             actual=label, predicted=predicted, n=matrix[i, j]))
    return pd.DataFrame(rows), pd.DataFrame(matrices)


def development_folds(frame, roles):
    for fold, test in frame.groupby("fold"):
        other = frame[frame.fold.ne(fold)]
        fold_roles = roles.loc[roles.fold.eq(fold), KEY + ["split"]]
        development = other.merge(fold_roles, on=KEY, validate="one_to_one")
        if len(development) != len(other) or development.split.eq("test").any():
            raise ValueError(f"Invalid development rows for fold {fold}")
        yield fold, development, test


def fit_catboost(development, final_target, features=FEATURES, categorical=CAT):
    fit = development[development.split.eq("train")]
    tune = development[development.split.eq("tune")]
    fit_bands = reference_bands(fit)
    tuning_model = catboost(900, categorical)
    tuning_model.fit(fit[features], derived_labels(fit, fit_bands, True),
                     eval_set=(tune[features], derived_labels(tune, fit_bands, False)),
                     early_stopping_rounds=100)
    return catboost(tuning_model.tree_count_, categorical).fit(development[features], final_target)


def save_scores(oof, out, models):
    summary, confusion = metrics(oof, models)
    summary.to_csv(out / "metrics.csv", index=False)
    confusion.to_csv(out / "confusion.csv", index=False)
    oof.to_csv(out / "predictions_oof.csv.gz", index=False)
    print(summary.loc[summary.scope.eq("all"), ["segment", "model", "accuracy", "macro_f1"]].to_string(index=False))


def train(args):
    frame, roles = load_data(args)
    args.out.mkdir(parents=True, exist_ok=False)
    held_out, trees = [], []
    for fold, development, test in development_folds(frame, roles):
        final_bands = reference_bands(development)
        target = derived_labels(development, final_bands, True)
        cb = fit_catboost(development, target)
        trees.append(cb.tree_count_)
        rf = random_forest().fit(development[FEATURES], target)
        scored = test[KEY + ["group", "fold", "segment", "confirmed", "monthly_net_rub",
                             "reference_status", "archived_reference"]].copy()
        scored["fold_reference"] = derived_labels(test, final_bands, False)
        scored["catboost"] = predict_classes(cb, test)
        scored["random_forest"] = predict_classes(rf, test)
        held_out.append(scored)
        print(f"Fold {int(fold)}: {len(development)} training, {len(test)} test, {trees[-1]} trees", flush=True)
    oof = pd.concat(held_out, ignore_index=True)
    if len(oof) != len(frame) or oof.duplicated(KEY).any():
        raise ValueError("Each evaluated vacancy must have exactly one held-out result")
    save_scores(oof, args.out, ["catboost", "random_forest", "archived_reference", "fold_reference"])
    target = derived_labels(frame, reference_bands(frame), True)
    cb = catboost(int(np.median(trees))).fit(frame[FEATURES], target)
    cb.save_model(str(args.out / "catboost.cbm"))
    joblib.dump(random_forest().fit(frame[FEATURES], target), args.out / "random_forest.joblib")
    manifest = dict(seed=SEED, rows=len(frame), groups=frame.group.nunique(), target="market_status",
                    features=FEATURES, classes=CLASSES, fold_trees=trees, final_trees=cb.tree_count_,
                    fit_label_rule="Group medians; 12 groups per band; own group excluded.",
                    evaluation_target="Archived reference_status, used for evaluation only.",
                    input_sha256={key: digest(getattr(args, key))
                                  for key in ["raw", "labels", "splits", "reference", "baseline"]})
    (args.out / "model_info.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def train_segments(args):
    frame, roles = load_data(args)
    common = read(args.common_oof).rename(columns={"catboost": "common_catboost"})
    comparison_key = KEY + ["group", "fold", "segment", "reference_status", "confirmed", "monthly_net_rub"]
    checked = frame.merge(common[comparison_key], on=comparison_key, validate="one_to_one")
    if len(checked) != len(frame) or len(common) != len(frame):
        raise ValueError("Common model predictions must match the same test vacancies, folds and labels")
    args.out.mkdir(parents=True, exist_ok=False)
    held_out, tree_counts = [], {segment: [] for segment in frame.segment.unique()}
    for fold, development, test in development_folds(frame, roles):
        for segment, rows in development.groupby("segment"):
            target = derived_labels(rows, reference_bands(rows), True)
            model = fit_catboost(rows, target)
            tree_counts[segment].append(model.tree_count_)
            sample = test.loc[test.segment.eq(segment)]
            scored = sample[KEY].copy()
            scored["segment_catboost"] = predict_classes(model, sample)
            held_out.append(scored)
            print(f"Fold {int(fold)} {segment}: {len(rows)} training, {len(sample)} test, "
                  f"{model.tree_count_} trees", flush=True)
    oof = common.merge(pd.concat(held_out, ignore_index=True), on=KEY, validate="one_to_one")
    if len(oof) != len(frame):
        raise ValueError("Missing segmented prediction for a test vacancy")
    save_scores(oof, args.out, ["common_catboost", "segment_catboost", "archived_reference"])
    models = {}
    for segment, rows in frame.groupby("segment"):
        folder_trees = tree_counts[segment]
        model = catboost(int(np.median(folder_trees)))
        model.fit(rows[FEATURES], derived_labels(rows, reference_bands(rows), True))
        name = f"catboost-{segment}.cbm"
        model.save_model(str(args.out / name))
        models[segment] = dict(file=name, rows=len(rows), fold_trees=folder_trees,
                               final_trees=model.tree_count_)
    manifest = dict(seed=SEED, features=FEATURES, classes=CLASSES, models=models,
                    common_oof_sha256=digest(args.common_oof),
                    input_sha256={key: digest(getattr(args, key))
                                  for key in ["raw", "labels", "splits", "reference", "baseline"]})
    (args.out / "model_info.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def score_model(path, features):
    if path.suffix == ".joblib":
        model = joblib.load(path)
    else:
        model = CatBoostClassifier().load_model(str(path))
    scores = pd.DataFrame(model.predict_proba(features), index=features.index, columns=model.classes_)
    scores = scores.reindex(columns=CLASSES)
    return scores.rename(columns=lambda label: f"prob_{label}").assign(
        market_status=scores.idxmax(axis=1).map(RUS),
    )


def predict(args):
    if args.out.resolve() in {args.input.resolve(), args.model.resolve()}:
        raise ValueError("Output must differ from the input and model")
    frame = read(args.input)
    features = prepare(frame)
    if features.empty:
        scores = pd.DataFrame(columns=[*(f"prob_{label}" for label in CLASSES), "market_status"])
    elif args.model.is_dir():
        segments = features["mode"].replace("part_time", "regular")
        scores = pd.concat([score_model(args.model / f"catboost-{segment}.cbm", part)
                            for segment, part in features.groupby(segments)]).sort_index()
    else:
        scores = score_model(args.model, features)
    out = frame.reindex(columns=KEY).join(scores)
    out.to_csv(args.out, index=False, encoding="utf-8-sig", mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["train", "train-segments"]:
        train_parser = sub.add_parser(command)
        for key in ["raw", "labels", "splits", "reference", "baseline", "out"]:
            train_parser.add_argument(f"--{key}", type=Path, required=True)
        if command == "train-segments":
            train_parser.add_argument("--common-oof", type=Path, required=True)
    pred_parser = sub.add_parser("predict")
    for key in ["model", "input", "out"]:
        pred_parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "train-segments": train_segments, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
