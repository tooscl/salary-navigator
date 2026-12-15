"""Text representations for the expanded salary-offer experiments."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.prepare_salary_experiments import clean

from .conditions import condition_features
from .embeddings import e5_embeddings
from .redaction import MONEY_LIKE, normalize_homoglyphs, remove_names, strict_redact, strip_decoration

ENCODERS = {
    "rubert": ("cointegrated/rubert-tiny2", "dad72b8f77c5eef6995dd3e4691b758ba56b90c3", "", "cls"),
    "e5": ("intfloat/multilingual-e5-small", "fd1525a9fd15316a2d503bf26ab031a61d056e98", "passage: ", "mean"),
}
BLOCKS = ("structured", "conditions", "tfidf", "rubert", "e5", "hybrid")
_BOUNDARY = re.compile(r"[\r\n;!?]+|(?<=[.])\s+")
_PAY = re.compile(
    r"₽|\b(?:руб\w*|rub|rur|р|зарплат\w*|заработ\w*|оклад\w*|оплат\w*|"
    r"доход\w*|выплат\w*|расценк\w*|ставк\w*|преми\w*|бонус\w*|тысяч\w*|тыс)\b"
    r"|з\s*[/.-]\s*п",
    re.IGNORECASE,
)


def redact_offer_text(value: str, employer: str, *, mask_digits: bool = True) -> str:
    value = normalize_homoglyphs(unicodedata.normalize("NFKC", value))
    lines = [line for line in _BOUNDARY.split(value) if not _PAY.search(line) and not MONEY_LIKE.search(line)]
    value = remove_names(strict_redact("\n".join(lines)), employer)
    if mask_digits:
        value = re.sub(r"\d+", " ", value)
    return strip_decoration(value)


def source_texts(offers: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    columns = ["source", "id", "salary_raw", "title", "description", "employer_name_observed"]
    text = offers[["source", "id", "salary_raw"]].merge(
        source[columns], on=["source", "id"], how="left", validate="one_to_one",
        suffixes=("_offer", "_source"),
    ).fillna("")
    if not text.salary_raw_offer.map(clean).eq(text.salary_raw_source.map(clean)).all():
        raise ValueError("Text source must match the frozen offers' source, ID and salary_raw")
    return text


def _named(array: np.ndarray, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(array.astype(np.float32), columns=[f"{prefix}_{i:03d}" for i in range(array.shape[1])])


def build_text_blocks(offers, source, requested, cache: Path, *, model_paths=None, log=print):
    rows = source_texts(offers, source)
    clean = {}
    for field in ("title", "description"):
        clean[field] = pd.Series(
            [redact_offer_text(value, employer, mask_digits=False)
             for value, employer in zip(rows[field], rows.employer_name_observed)],
            dtype=str,
        )
    conditions = condition_features(clean["title"], clean["description"], pd.Series("", index=rows.index))
    title = clean["title"].str.replace(r"\d+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    description = clean["description"].str.replace(r"\d+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    text = (title + " " + description).str.strip()
    train = offers.split.eq("train")
    blocks = {"conditions": conditions}
    if "tfidf" in requested or "hybrid" in requested:
        tfidf = []
        for analyzer, grams, dims in [("char", (3, 5), 48), ("word", (1, 2), 32)]:
            vectorizer = TfidfVectorizer(
                analyzer=analyzer, ngram_range=grams, min_df=4, max_features=24_000, dtype=np.float32,
                sublinear_tf=True,
            )
            train_matrix = vectorizer.fit_transform(text[train])
            reducer = TruncatedSVD(n_components=dims, n_iter=5, random_state=42).fit(train_matrix)
            tfidf.append(_named(reducer.transform(vectorizer.transform(text)), f"tfidf_{analyzer}"))
        blocks["tfidf"] = pd.concat([conditions, *tfidf], axis=1)
        log("TF-IDF prepared")

    encoded = []
    for name in ENCODERS:
        if name not in requested and "hybrid" not in requested:
            continue
        checkpoint, revision, prefix, pooling = ENCODERS[name]
        vectors = e5_embeddings(
            text.tolist(), (model_paths or {}).get(name, checkpoint), cache, log, max_length=160,
            batch_size=48, prefix=prefix, pooling=pooling, revision=revision, local_only=True,
        )
        reducer = PCA(n_components=40, svd_solver="randomized", random_state=42).fit(vectors[train])
        block = _named(reducer.transform(vectors), name)
        blocks[name] = pd.concat([conditions, block], axis=1)
        encoded.append(block)
    if "hybrid" in requested:
        blocks["hybrid"] = pd.concat([blocks["tfidf"], *encoded], axis=1)
    return {name: blocks[name] for name in requested}, text
