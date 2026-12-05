"""Deduplicate repeated salary offers inside a training cohort."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from ML.text_features.redaction import normalize_homoglyphs
from .data import normalize_employer
from .monthly_core import KEY

OFFER_FIELDS = [
    "region", "profession_resolved", "title", "salary_raw", "График", "Занятость",
    "Формат работы", "Режим работы", "Способ оформления", "Количество рабочих часов в день",
    "Количество рабочих дней в неделю", "Частота выплат", "Смены", "Опыт работы", "Объект",
]
SOURCE_FIELDS = [*KEY, *OFFER_FIELDS, "city_resolved", "city", "description",
                 "employer_name_observed", "employer_profile_url", "observed_at"]
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
CONTACT = re.compile(r"https?://\S+|\b\S+@\S+|(?:\+7|8)\s*\(?\d{3}\)?(?:[\s-]*\d){7}")
GENERIC_EMPLOYERS = {"", "пользователь", "работодатель", "частное лицо", "физическое лицо", "без имени"}
THRESHOLD = .90


def clean(value):
    # Normalize Avito's mixed Cyrillic/Latin lettering, punctuation and spacing.
    text = unicodedata.normalize("NFKC", str(value))
    text = normalize_homoglyphs(CONTACT.sub(" ", text)).casefold().replace("ё", "е")
    return " ".join(TOKEN.findall(text))


def description_tokens(value):
    text = clean(value)
    if len(text) < 100:
        return text, set(), ()
    words = text.split()
    return text, set(zip(words, words[1:], words[2:])), tuple(word for word in words if word.isdecimal())


def same_template(left, right):
    text1, first, numbers1 = left
    text2, second, numbers2 = right
    if not text1 or not text2:
        return False
    if text1 == text2:
        return True
    # For approximate matches, pay and workload numerals in the text must also agree.
    if not first or not second or numbers1 != numbers2:
        return False
    return len(first & second) / len(first | second) >= THRESHOLD


def offer_clusters(raw_path, labels):
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False, usecols=SOURCE_FIELDS)
    if "actual" in labels:
        # A single card may have several legitimate November work-duration scenarios.
        scenarios = labels.assign(
            signature=list(zip(labels.salary_unit, labels.salary_shape,
                               labels.actual.round(2), labels.weight.round(8))),
        )
        signatures = scenarios.groupby(KEY, sort=False).signature.agg(lambda x: tuple(sorted(x)))
    else:
        signatures = labels.set_index(KEY).target_value.round(2).map(lambda y: (y,))
    cards = labels[KEY].drop_duplicates().merge(raw, on=KEY, how="left", validate="one_to_one")
    if cards.observed_at.isna().any():
        raise ValueError("Missing source card during deduplication")
    cards = cards.join(signatures.rename("salary_signature"), on=KEY)
    confirmed = labels.set_index(KEY).confirmed if "confirmed" in labels else pd.Series(False, index=signatures.index)
    cards = cards.join(confirmed.rename("confirmed"), on=KEY)
    cards["company"] = cards.employer_name_observed.map(normalize_employer)
    profile = cards.employer_profile_url.str.split("?", n=1).str[0].str.rstrip("/").str.casefold()
    cards["identity"] = ("profile:" + profile).where(profile.ne(""), "company:" + cards.company)
    cards["city"] = cards.city_resolved.where(cards.city_resolved.ne(""), cards.city).map(clean)
    indexed = cards.sort_values(["confirmed", "observed_at", *KEY], ascending=[False, False, True, True])
    indexed = indexed.reset_index(drop=True)
    normalized = indexed[OFFER_FIELDS].apply(lambda column: column.map(clean))
    blocks = normalized.assign(identity=indexed.identity, source=indexed.source, city=indexed.city,
                               salary_signature=indexed.salary_signature)
    good = (indexed.city.ne("") & normalized.salary_raw.ne("")
            & (~indexed.company.isin(GENERIC_EMPLOYERS) | indexed.identity.str.startswith("profile:")))
    offer_ids = indexed.source + ":" + indexed.id
    descriptions = indexed.description.map(description_tokens)
    for _, positions in blocks.loc[good].groupby(list(blocks), sort=False).indices.items():
        indices = blocks.index[good][positions]
        representatives = []
        for row in indices:
            match = next((other for other in representatives
                          if same_template(descriptions[row], descriptions[other])), None)
            if match is None:
                representatives.append(row)
            else:
                offer_ids.loc[row] = offer_ids.loc[match]
    indexed["offer_id"] = offer_ids
    indexed["preference"] = indexed.index
    return indexed[[*KEY, "company", "city", "offer_id", "preference", "observed_at", "confirmed"]]


def training_representatives(labeled_rows, cluster_map, fit, held_out):
    """Pick one card per offer, preserving all scenarios of the selected card."""
    eligible = labeled_rows.loc[fit, KEY].join(cluster_map, on=KEY)
    held_clusters = labeled_rows.loc[held_out, KEY].join(cluster_map, on=KEY).offer_id
    eligible = eligible.loc[~eligible.offer_id.isin(held_clusters)]
    keep = eligible.sort_values("preference").drop_duplicates("offer_id")[KEY]
    keep_keys = pd.MultiIndex.from_frame(keep)
    chosen = pd.MultiIndex.from_frame(eligible[KEY]).isin(keep_keys)
    return eligible.index[chosen], int(len(fit) - len(eligible))


def index_clusters(clusters):
    return clusters.set_index(KEY)[["offer_id", "preference"]]


def write_audit(clusters, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    clusters.to_csv(output / "offer_clusters.csv.gz", index=False)
    report = (clusters.groupby("company", dropna=False)
              .agg(cards=("id", "size"), offers=("offer_id", "nunique")).reset_index())
    report["duplicate_cards"] = report.cards - report.offers
    report.sort_values(["duplicate_cards", "cards"], ascending=False).to_csv(
        output / "employer_duplicates.csv", index=False)
