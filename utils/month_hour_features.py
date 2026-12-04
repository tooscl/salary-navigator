"""Frozen encoders and train-only projections for the salary comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ML.hourly_baseline import fit_projections
from ML.text_features.embeddings import e5_embeddings
from ML.text_features.salary_tuning import ENCODERS
from utils.prepare_hourly_reliability import clean_text
from utils.prepare_hourly_salary_study import ROOT, load_source


OUTPUT = ROOT / "ML/experiments/2026-12-03_salary_month_hour_hybrid"
WORK = ROOT / "work/salary_month_hour_study"
MONTH_LABELS = ROOT / "Analytics/salary_month_assumption_20261203/working_monthly_labels.csv"
HOUR_LABELS = ROOT / "ML/experiments/2026-12-02_salary_hourly_reliability/hourly_scenarios.csv"
SEED = 261203


def text_hashes(text):
    return np.asarray([hashlib.sha256(value.encode("utf-8")).hexdigest() for value in text])


def frozen_text():
    month = pd.read_csv(MONTH_LABELS, usecols=["source", "id", "working_period"], dtype=str)
    hour = pd.read_csv(HOUR_LABELS, usecols=["source", "id"], dtype=str)
    keys = pd.concat([month.loc[month.working_period.eq("month"), ["source", "id"]], hour]).drop_duplicates()
    raw = load_source()
    corpus = raw.loc[pd.MultiIndex.from_frame(raw[["source", "id"]]).isin(pd.MultiIndex.from_frame(keys))]
    values = [f"{clean_text(title, employer)} {clean_text(description, employer)}".strip()
              for title, description, employer in zip(corpus.title, corpus.description, corpus.employer_name_observed)]
    return pd.Series(values, index=corpus.index, name="text")


def encode(cache):
    """Only fixed pretrained weights are used here, with no salary labels or fold fitting."""
    import torch

    prepared = cache / "text.parquet"
    text = pd.read_parquet(prepared)["text"] if prepared.exists() else frozen_text()
    hashes = text_hashes(text)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"device": "cuda" if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
                "max_length": 160, "records": len(text), "encoders": {}}
    print(f"Frozen text ready for {len(text)} vacancies on {manifest['device']}", flush=True)
    for name, (identifier, revision, prefix, pooling) in ENCODERS.items():
        if name == "e5":
            path = ROOT / "work/e5-small-fd1525a"
        else:
            # The pinned RuBERT snapshot may be in the default hub cache even
            # when HF_HOME points at a different drive in the current shell.
            path = (Path.home() / ".cache/huggingface/hub" / f"models--{identifier.replace('/', '--')}"
                    / "snapshots" / revision)
        checkpoint = str(path) if path.is_dir() else identifier
        start, cpu = time.perf_counter(), time.process_time()
        values = e5_embeddings(text.tolist(), checkpoint, cache / "embedding_cache",
                               lambda message: print(message, flush=True), batch_size=96,
                               max_length=160, prefix=prefix, pooling=pooling, revision=revision, local_only=True)
        file = cache / f"{name}_by_vacancy.npz"
        np.savez(file, vacancy=text.index.to_numpy(), text_sha256=hashes, embedding=values)
        manifest["encoders"][name] = {"checkpoint": identifier, "revision": revision, "prefix": prefix,
                                      "pooling": pooling, "matrix_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                                      "wall_seconds": time.perf_counter() - start,
                                      "cpu_seconds": time.process_time() - cpu}
    (cache / "encoders.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_embeddings(text, cache):
    result = {}
    hashes = text_hashes(text)
    for name in ENCODERS:
        with np.load(cache / f"{name}_by_vacancy.npz") as local:
            positions = pd.Index(local["vacancy"]).get_indexer(text.index)
            if (positions < 0).any() or not np.array_equal(local["text_sha256"][positions], hashes):
                raise ValueError(f"{name} embedding alignment or text hash mismatch")
            result[name] = local["embedding"][positions]
    return result


def tfidf_compact(text, train):
    projectors = {}
    for analyzer, grams, dimension in (("char", (2, 4), 16), ("word", (1, 1), 12)):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=3,
                                    max_features=8_000, dtype=np.float32, sublinear_tf=True)
        fit = vectorizer.fit_transform(text.loc[train])
        svd = TruncatedSVD(n_components=min(dimension, fit.shape[0] - 1, fit.shape[1] - 1), random_state=SEED)
        projectors[analyzer] = (vectorizer, svd.fit(fit))
    return projectors


def component(index, name, matrix):
    return pd.DataFrame(matrix, index=index, columns=[f"{name}_{i}" for i in range(matrix.shape[1])])


def feature_bank(cards, conditions, text, embeddings, train_vacancies):
    """Fit projections using only train employers. Held texts are transform-only."""
    train = pd.Index(train_vacancies).unique()
    projectors = fit_projections(text, embeddings, train)
    projectors["compact"] = tfidf_compact(text, train)
    return apply_bank(cards, conditions, text, embeddings, projectors), projectors


def apply_bank(cards, conditions, text, embeddings, projectors):
    base = cards.join(conditions)
    parts = {}
    for name, (tfidf, svd) in projectors["tfidf"].items():
        parts[name] = component(text.index, name, svd.transform(tfidf.transform(text)))
    for name, pca in projectors["embeddings"].items():
        parts[name] = component(text.index, name, pca.transform(pd.DataFrame(embeddings[name], index=text.index)))
    compact = [component(text.index, f"compact_{name}", svd.transform(tfidf.transform(text)))
               for name, (tfidf, svd) in projectors["compact"].items()]
    tfidf = parts["char"].join(parts["word"])
    return {
        "structured": cards, "conditions": base,
        "tfidf_char": base.join(parts["char"]), "tfidf_word": base.join(parts["word"]),
        "tfidf": base.join(tfidf), "tfidf_compact": base.join(compact),
        "rubert": base.join(parts["rubert"]), "e5": base.join(parts["e5"]),
        "rubert_compact": base.join(parts["rubert"].iloc[:, :16]),
        "e5_compact": base.join(parts["e5"].iloc[:, :16]),
        "tfidf_rubert": base.join([tfidf, parts["rubert"]]),
        "tfidf_e5": base.join([tfidf, parts["e5"]]),
        "rubert_e5": base.join([parts["rubert"], parts["e5"]]),
        "hybrid": base.join([tfidf, parts["rubert"], parts["e5"]]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=WORK)
    args = parser.parse_args()
    encode(args.cache)


if __name__ == "__main__":
    main()
