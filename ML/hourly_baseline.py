"""Published net hourly quantiles from the frozen employer-group ensemble."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ML.text_features.embeddings import e5_embeddings
from ML.text_features.salary_tuning import ENCODERS
from utils.prepare_hourly_reliability import build_inputs
from utils.prepare_hourly_salary_study import CARDS, HOURS, ROOT, hours_bounds

VERSION = "2026-12-02_salary_hourly_baseline"
PACKAGE = ROOT / "ML/models" / VERSION
CACHE = ROOT / "ML/.cache" / VERSION
QUANTILES = [.25, .50, .75]
COLUMNS = ["p25_hour", "p50_hour", "p75_hour"]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_blocks(frame):
    columns = ["title", "description", "employer_name_observed", *[col for col in CARDS if col != "work_mode"]]
    raw = frame.reindex(columns=columns).fillna("").astype(str)
    for resolved, legacy in (("profession_resolved", "profession"), ("city_resolved", "city")):
        if resolved not in frame and legacy in frame:
            raw[resolved] = frame[legacy].fillna("").astype(str)
    if "mode" in frame:
        raw.loc[raw["График"].eq("") & frame["mode"].eq("watch"), "График"] = "Вахтовый"
        raw.loc[raw["Формат работы"].eq("") & frame["mode"].eq("remote"), "Формат работы"] = "Удалённо"
    cards, conditions, text = build_inputs(raw)
    return cards.join(conditions), text


def workload(frame, policy):
    if policy not in ("exact", "single_range"):
        raise ValueError(f"Unsupported hours policy: {policy}")
    stated = frame[HOURS] if HOURS in frame else pd.Series("", index=frame.index)
    evidence = stated.fillna("").astype(str).map(hours_bounds)
    limits = pd.DataFrame([bounds or (np.nan, np.nan) for bounds in evidence], index=frame.index,
                          columns=["hours_low", "hours_high"])
    fixed = limits.hours_low.eq(limits.hours_high)
    midpoint = limits.mean(axis=1).where(fixed if policy == "exact" else limits.hours_low.notna())
    status = np.select([fixed, limits.hours_low.notna(), stated.fillna("").astype(str).str.strip().eq("")],
                       ["exact", "closed_range", "missing"], default="ambiguous")
    return limits.assign(hours=midpoint, hours_status=status)


def embeddings_for(text, cache, paths=None):
    paths = {} if paths is None else paths
    result = {}
    for name, (identifier, revision, prefix, pooling) in ENCODERS.items():
        checkpoint = paths.get(name) or os.getenv(f"SALARY_BASELINE_{name.upper()}") or identifier
        result[name] = e5_embeddings(text.tolist(), str(checkpoint), cache, lambda _: None, batch_size=48,
                                     max_length=160, prefix=prefix, pooling=pooling, revision=revision, local_only=True)
    return result


def fit_projections(text, embeddings, train_vacancies):
    """Fit the same TF-IDF/SVD and PCA transforms used in the frozen study."""
    projectors = {"tfidf": {}, "embeddings": {}}
    for analyzer, grams, dimension in (("char", (3, 5), 28), ("word", (1, 2), 20)):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=2, max_features=14_000,
                                    dtype=np.float32, sublinear_tf=True)
        fitted = vectorizer.fit_transform(text.loc[train_vacancies])
        dimension = min(dimension, fitted.shape[0] - 1, fitted.shape[1] - 1)
        projectors["tfidf"][analyzer] = (vectorizer, TruncatedSVD(n_components=dimension, random_state=42).fit(fitted))
    for name, matrix in embeddings.items():
        vectors = pd.DataFrame(matrix, index=text.index).loc[train_vacancies]
        dimension = min(32, len(vectors), vectors.shape[1])
        projectors["embeddings"][name] = PCA(n_components=dimension, svd_solver="randomized", random_state=42).fit(vectors)
    return projectors


def feature_frames(conditions, text, embeddings, projectors):
    frames = {"conditions": conditions}
    if projectors is None:
        return frames
    parts = []
    for name, (vectorizer, svd) in projectors["tfidf"].items():
        parts.append((name, svd.transform(vectorizer.transform(text))))
    for name, pca in projectors["embeddings"].items():
        parts.append((name, pca.transform(pd.DataFrame(embeddings[name], index=text.index))))
    frames["hybrid"] = conditions.join([
        pd.DataFrame(values, index=text.index, columns=[f"{name}_{i}" for i in range(values.shape[1])])
        for name, values in parts
    ])
    return frames


def sorted_quantiles(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(QUANTILES) or not np.isfinite(values).all():
        raise ValueError("Invalid hourly quantile forecast")
    return np.sort(np.maximum(values, 0), axis=1)


def forecast_node(node, blocks, hours, predictors):
    if node["type"] == "blend":
        return sum(weight * forecast_node(child, blocks, hours, predictors)
                   for weight, child in zip(node["weights"], node["members"]))
    if node["type"] == "route":
        output = forecast_node(node["direct"], blocks, hours, predictors)
        supported = hours.notna().to_numpy()
        if supported.any():
            shift = forecast_node(node["shift"], {name: x.iloc[supported] for name, x in blocks.items()},
                                  hours.iloc[supported], predictors)
            weight = node["shift_weight"]
            output[supported] = (1 - weight) * output[supported] + weight * shift
        return output
    x = blocks[node["block"]]
    if node["type"] == "catboost":
        model, log_target, scale = node["fit"]
        values = model.predict(Pool(x, cat_features=CARDS), thread_count=2)
    elif node["type"] == "autogluon":
        x = x.copy()
        for col, categories in node["categories"].items():
            x[col] = pd.Categorical(x[col], categories=categories)
        values = predictors[node["path"]].predict(x, model=node["model"]).loc[:, QUANTILES].to_numpy(dtype=float)
        log_target, scale = node["log_target"], node["scale"]
    else:
        raise ValueError(f"Unknown model component: {node['type']}")
    if log_target:
        values = np.exp(values)
    if node["mode"] != "direct":
        values = values / hours.to_numpy()[:, None]
    return sorted_quantiles(values * scale)


class HourlyBaseline:
    """Load verified fitted folds and average them for a new vacancy."""

    def __init__(self, folder=PACKAGE, *, cache=CACHE, encoder_paths=None):
        self.folder, self.cache = Path(folder), Path(cache)
        self.encoder_paths = encoder_paths
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["version"] != 1:
            raise ValueError("Unsupported hourly model bundle version")
        for name, digest in self.manifest["artifacts_sha256"].items():
            if checksum(self.folder / name) != digest:
                raise ValueError(f"Hourly model artifact failed SHA-256 verification: {name}")
        self.folds = {int(fold): joblib.load(self.folder / path) for fold, path in self.manifest["folds"].items()}
        self.predictors = {}

    def _auto_models(self, bundle):
        from autogluon.tabular import TabularPredictor

        for name in bundle["autogluon_paths"]:
            if name not in self.predictors:
                self.predictors[name] = TabularPredictor.load(str(self.folder / name), verbosity=0)

    def forecast(self, conditions, text, hours, *, fold=None, embeddings=None):
        """Select a single held fold for replay or average all fitted folds for serving."""
        selected = self.folds.values() if fold is None else [self.folds[fold]]
        if not len(conditions):
            return np.empty((0, len(QUANTILES)))
        if embeddings is None and any(bundle["projectors"] is not None for bundle in selected):
            embeddings = embeddings_for(text, self.cache / "embeddings", self.encoder_paths)
        values = []
        for bundle in selected:
            blocks = feature_frames(conditions, text, embeddings, bundle["projectors"])
            if bundle["autogluon_paths"]:
                self._auto_models(bundle)
            values.append(forecast_node(bundle["model"], blocks, hours, self.predictors))
        return sorted_quantiles(np.mean(values, axis=0))

    def predict(self, frame, *, hours_policy="single_range", fold=None):
        frame = frame.reset_index(drop=True)
        conditions, text = input_blocks(frame)
        duration = workload(frame, hours_policy)
        quantiles = self.forecast(conditions, text, duration.hours, fold=fold)
        return duration.join(pd.DataFrame(quantiles, index=frame.index, columns=COLUMNS))
