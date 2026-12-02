"""Pay-independent inputs and employer components for the hourly study."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zlib
from collections import defaultdict
from itertools import combinations
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

from ML.text_features.conditions import condition_features
from ML.text_features.redaction import MONEY_LIKE, remove_names
from ML.text_features.salary_leakage import CONTEXT, PAY, WORD, normalize
from utils.prepare_hourly_salary_study import CARDS, CONTACT, HOURS, REVISION, ROOT, SOURCE_SHA, hours_bounds, load_source

BOUNDARY = re.compile(r"[\r\n;!?•●▪■◆◇★☆✓✔➤▶]+|(?<=\.)\s+(?=[А-ЯЁA-Z])")
NUMERAL = re.compile(
    r"\b(?:нол[ьяю]|нул\w*|од(?:ин|на|но|ну|ного|ной)|дв(?:а|е|ух)|тр[иё]|тр[её]х|"
    r"четыре|пять|шесть|семь|восемь|девять|десят[ьи]|[а-яё]+надцать|"
    r"(?:два|три|четыре)дцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|сот\w*|двести|триста|четыреста|[а-яё]+сот|полтор[аы])\b", re.I,
)
CURRENCY = re.compile(r"\d[ \t]*(?:[рp]|[кk]|т\.?\s*р\.?)\b(?![-–—])", re.I)
PERIOD = re.compile(r"/\s*(?:ч(?:ас)?|смен\w*|д(?:ень)?|мес\w*|нед\w*)\b", re.I)
TAX = re.compile(r"\b(?:ндфл|gross|net|до вычета|после вычета|на руки|налог\w*|чистыми)\b", re.I)
RATE_PAIR = re.compile(r"\b(?:ч|час\w*)\.?\s*[-–—=:]\s*\d", re.I)
NUMERIC = re.compile(r"\d")
SPELL_SCALE = re.compile(r"\b(?:тыс(?:яч\w*)?|миллион\w*|млн)\b", re.I)
CHEVRONS = re.compile(r"<[^>]*>")
UNKNOWN = {
    "", "работодатель", "частное лицо", "пользователь", "не указано", "неизвестно",
    "не видно", "без имени", "нет данных",
}
SHIFT_ORIGINS = ("card_shift_exact", "card_shift_range")
ROLES = ("train", "tune", "calibration", "test")
OUTPUT = ROOT / "ML/experiments/2026-12-02_salary_hourly_reliability"
CACHE = ROOT / "ML/.cache/salary_hourly_reliability"


def payment_clause(fragment):
    number = NUMERIC.search(fragment) or NUMERAL.search(fragment)
    return (PAY.search(fragment) or TAX.search(fragment) or PERIOD.search(fragment)
            or CURRENCY.search(fragment) or RATE_PAIR.search(fragment)
            or (number and CONTEXT.search(fragment)))


def canonical_words(value):
    return " ".join(WORD.findall(NUMERAL.sub(" ", value).casefold().replace("ё", "е")))


def clean_text(value, employer=""):
    value = CHEVRONS.sub(" ", CONTACT.sub(" ", normalize(value)))
    fragments = (fragment for fragment in BOUNDARY.split(value) if not payment_clause(fragment))
    return canonical_words(remove_names(" ".join(fragments), employer))


def detected_amount(title, description):
    for fragment in BOUNDARY.split(normalize(f"{title}\n{description}")):
        has_number = NUMERIC.search(fragment) or NUMERAL.search(fragment)
        if has_number and (payment_clause(fragment) or MONEY_LIKE.search(fragment)):
            return True
    return False


def build_inputs(raw):
    """Build model inputs from the same raw fields at training and inference."""
    titles = pd.Series([clean_text(t, e) for t, e in zip(raw.title, raw.employer_name_observed)], index=raw.index)
    bodies = pd.Series([clean_text(t, e) for t, e in zip(raw.description, raw.employer_name_observed)], index=raw.index)
    cards = raw[[col for col in CARDS if col != "work_mode"]].copy()
    for col in cards:
        lookup = {value: clean_text(value) or "__missing__" for value in cards[col].unique()}
        cards[col] = cards[col].map(lookup)
    cards["work_mode"] = np.select([
        cards["График"].str.contains("вахт"), cards["Формат работы"].str.contains("удал"),
        cards["Занятость"].eq("частичная"),
    ], ["rotation", "remote", "part_time"], default="other")
    conditions = condition_features(titles, bodies, pd.Series("", index=raw.index))
    conditions = conditions[[col for col in conditions if col.startswith("cond_")
                             and not col.startswith("cond_pay_") and col != "cond_perk_list_count"]]
    return cards, conditions, (titles + " " + bodies).str.strip()


def stable_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class Components:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def link(self, first, second):
        low, high = sorted((self.root(first), self.root(second)))
        self.parents[high] = low
        return high != low


def employer_tokens(name, url):
    name = " ".join(re.findall(r"[^\W_]+", normalize(name).casefold().replace("ё", "е")))
    parsed = urlsplit(url if "://" in url else f"//{url}")
    path = unquote(parsed.path).rstrip("/").casefold()
    domain = parsed.netloc.casefold().rsplit("@", 1)[-1].removeprefix("www.").removeprefix("m.")
    if domain and path:
        yield f"url:{domain}{path}"
    if name not in UNKNOWN:
        yield f"name:{name}"


def near_edges(bodies, context, groups):
    """Conservative candidates from matching hashed shingles, verified by Jaccard."""
    buckets = defaultdict(list)
    cache = {}
    seen_bodies = set()
    for index, (body, scope) in enumerate(zip(bodies, context)):
        if not body or body in seen_bodies:
            continue
        seen_bodies.add(body)
        words = body.split()
        if len(words) < 35:
            continue
        shingles = {zlib.crc32(" ".join(words[start:start + 5]).encode()) for start in range(len(words) - 4)}
        if len(shingles) < 30:
            continue
        minima = sorted(shingles)[:8]
        keys = [(scope, minima[i], minima[i + 1]) for i in range(len(minima) - 1)]
        candidates = set.union(set(), *(set(buckets[key]) for key in keys))
        for other in sorted(candidates):
            if groups.root(index) == groups.root(other):
                continue
            previous = cache[other]
            if min(len(previous), len(shingles)) / max(len(previous), len(shingles)) < .88:
                continue
            if len(previous & shingles) / len(previous | shingles) >= .88:
                yield index, other
        cache[index] = shingles
        for key in keys:
            buckets[key].append(index)


def group_offers(raw):
    employers, groups = Components(len(raw)), Components(len(raw))
    identity_owners, template_owners = {}, {}
    known, bodies, exact, cleaned, raw_keys = [], [], [], [], []
    merges = defaultdict(int)
    fields = ["employer_name_observed", "employer_profile_url", "title", "description", "city_resolved",
              "profession_resolved", "source", "id"]
    for index, (name, url, title, body, city, job, source, vacancy) in enumerate(
        raw[fields].itertuples(index=False, name=None)
    ):
        identities = list(employer_tokens(name, url))
        known.append(bool(identities))
        raw_keys.append(f"{source}:{vacancy}")
        for key in identities:
            owner = identity_owners.setdefault(key, index)
            employers.link(index, owner)
            merges["employer"] += groups.link(index, owner)
        raw_signature = stable_hash("\n".join(normalize(s).casefold() for s in (city, job, title, body))) if body else ""
        clean_body = clean_text(body, name)
        body_signature = stable_hash(clean_body) if len(clean_body) >= 100 and len(clean_body.split()) >= 16 else ""
        for field, key in (("saved_offer", raw_signature), ("cleaned_body", body_signature)):
            if key:
                merges[field] += groups.link(index, template_owners.setdefault((field, key), index))
        exact.append(raw_signature)
        cleaned.append(body_signature)
        bodies.append(clean_body)
    context = list(zip(raw.city_resolved, raw.profession_resolved))
    for first, second in near_edges(bodies, context, groups):
        merges["near_body"] += groups.link(first, second)
    rows = pd.DataFrame({
        "group": [stable_hash(raw_keys[groups.root(i)])[:20] for i in range(len(raw))],
        "employer": [stable_hash(raw_keys[employers.root(i)])[:20] if found else ""
                     for i, found in enumerate(known)],
        "saved_offer": exact, "cleaned_body": cleaned,
    }, index=raw.index)
    return rows, {
        "raw_vacancies": len(raw), "identified_vacancies": sum(known),
        "employer_groups": rows.group.nunique(), "merges": dict(merges),
        "largest_raw_group": int(rows.group.value_counts().max()),
        "near_template": "5-word shingle Jaccard >= .88, matching city/profession, candidate hashes",
    }


def stratify(offers):
    category = offers.origin.replace({
        "card_shift_range": "range", "card_shift_exact": "exact",
        "hour_recovered_from_text": "native", "native_hour": "native", "linked_shift_scenario": "linked",
    })
    strata = offers.kind + ":" + category
    return strata.where(strata.map(strata.value_counts()).ge(8), offers.kind + ":other")


def balanced_groups(docs, fractions, seed):
    """Balance counts of vacancy kinds and label sources without using amounts."""
    known = docs.employer.ne("")
    counts = pd.concat([pd.get_dummies(docs.kind, dtype=int).mul(known, axis=0),
                        pd.get_dummies(docs.stratum, dtype=int), known.rename("known")], axis=1)
    counts = counts.groupby(docs.group, sort=True).sum()
    values = counts.to_numpy(dtype=float)
    totals = values.sum(axis=0)
    expected = np.outer(fractions, totals)
    inverse = 1 / np.maximum(expected, 3) ** 2
    importance = (values / np.maximum(totals, 1)).max(axis=1)
    rng = np.random.default_rng(seed)
    winner, best_score = None, float("inf")
    for _ in range(24):
        order = np.argsort(-importance * rng.uniform(.72, 1.28, len(values)), kind="stable")
        observed = np.zeros_like(expected)
        assignments = np.zeros(len(values), dtype=np.int8)
        for index in order:
            row = values[index]
            changes = row * (2 * (observed - expected) + row)
            part = int(np.argmin((changes * inverse).sum(axis=1)))
            observed[part] += row
            assignments[index] = part
        score = (((observed - expected) ** 2) * inverse).sum()
        if score < best_score and len(set(assignments)) == len(fractions):
            winner, best_score = assignments, score
    if winner is None:
        raise ValueError("Too few independent groups for the requested split")
    split = docs.group.map(pd.Series(winner, index=counts.index))
    return [docs.loc[split.eq(i)] for i in range(len(fractions))]


def freeze_folds(offers, seed=261202):
    docs = offers.drop_duplicates("vacancy").copy()
    docs["stratum"] = stratify(docs)
    assigned = []
    for fold, test in enumerate(balanced_groups(docs, [1 / 3] * 3, seed)):
        development = docs.loc[~docs.group.isin(test.group)]
        parts = [*balanced_groups(development, [.62, .19, .19], seed + fold + 1), test]
        for field in ("vacancy", "group", "original_group", "employer", "saved_offer", "cleaned_body"):
            keys = [set(values[field]) - {""} for values in parts]
            if any(first & second for first, second in combinations(keys, 2)):
                raise ValueError(f"{field} overlaps split boundaries in fold {fold}")
        for role, part in zip(ROLES, parts):
            assigned.append(part[["source", "id", "vacancy", "group", "employer", "original_group"]]
                            .assign(fold=fold, split=role))
    splits = pd.concat(assigned, ignore_index=True)
    if splits.duplicated(["fold", "source", "id"]).any():
        raise ValueError("A vacancy occurs more than once in an outer fold")
    if set(splits.loc[splits.split.eq("test"), "vacancy"]) != set(docs.vacancy):
        raise ValueError("Outer folds do not partition the cohort")
    return splits


def prepare_inputs(raw, offers):
    group_fields, audit = group_offers(raw)
    # Keep the older employer grouping as an additional independent constraint.
    combined = Components(len(raw))
    for indices in group_fields.groupby("group").groups.values():
        for idx in indices[1:]:
            combined.link(int(indices[0]), int(idx))
    for _, rows in offers.groupby("original_group"):
        ids = rows.vacancy.unique()
        for idx in ids[1:]:
            combined.link(int(ids[0]), int(idx))
    group_fields["group"] = [stable_hash(f"{raw.source.iat[combined.root(i)]}:{raw.id.iat[combined.root(i)]}")[:20]
                             for i in range(len(raw))]
    selected = raw.loc[offers.vacancy.unique()]
    cards, conditions, text = build_inputs(selected)
    labels = offers.drop(columns=group_fields.columns.intersection(offers.columns)).join(group_fields, on="vacancy")
    labels["raw_amount_detected"] = labels.vacancy.map(pd.Series(
        [detected_amount(t, d) for t, d in zip(selected.title, selected.description)], index=selected.index,
    ))
    labels["work_mode"] = labels.vacancy.map(cards.work_mode)
    workload = selected[HOURS].map(hours_bounds).map(lambda value: np.mean(value) if value else np.nan)
    labels["independent_hours"] = labels.vacancy.map(workload)
    shifts = labels.origin.isin(SHIFT_ORIGINS)
    if not np.allclose(labels.loc[shifts, "independent_hours"], labels.loc[shifts, "hours"]):
        raise ValueError("Shift conversion requires availability of the matching independent workload")
    if not np.allclose(labels.groupby("vacancy").weight.sum(), 1):
        raise ValueError("Every vacancy must retain weight one across scenarios")
    if text.str.contains(r"\d", regex=True).any():
        raise ValueError("Digits survived the text sanitizer")
    return labels, cards, conditions, text, audit


def make_probes(raw, offers):
    """Counterfactual raw records used by both the feature and prediction audit."""
    vacancies = offers.drop_duplicates("vacancy").vacancy
    selected = raw.loc[vacancies]
    pairs = []
    start = int(raw.index.max()) + 1
    edits = [
        ("night_threshold", "Ночная работа, за смену 999.", "Ночная работа, за смену 1000."),
        ("hour_slash", "Гибкий график, 49/час.", "Гибкий график, 1400/час."),
        ("amount_words", "Восемьсот за смену.", "Одна тысяча двести за смену."),
        ("unicode_range", "Ставка 990–1\u202f000 ₽/час.", "Ставка 1 800–2 000 ₽/час."),
        ("bound", "Оплата от 1.500 ₽ за смену.", "Оплата от 990 ₽ за смену."),
        ("bare_amount", "Гибкий график, 999.", "Гибкий график, 1000."),
        ("paired_amount", "Восьмичасовой график: 8 часов — 999.", "Восьмичасовой график: 8 часов — 1200."),
        ("tax", "450 после вычета налогов.", "950 после вычета налогов."),
    ]
    for index, (name, original, alternate) in enumerate(edits):
        pair = selected.iloc[[index, index]].copy().set_axis([start, start + 1])
        pair["description"] = [f"{value}\n{line}" for value, line in zip(pair.description, (original, alternate))]
        pair["title"] += [" от 999 ₽", " от 1200 ₽"]
        pair["salary_raw"] = ["999 ₽ за смену", "1200 ₽ в месяц до вычета налогов"]
        pair["График"] += [" 499", " 1500"]
        pairs.append((name, pair))
        start += 2
    # Replace an existing quoted number in real ads as well as appended probes.
    for row_id, row in selected.iterrows():
        match = re.search(r"\d+(?:[ \u00a0\u202f]\d{3})*(?=\s*(?:₽|рубл\w*|руб\.|/час))", row.description, re.I)
        if not match:
            continue
        pair = selected.loc[[row_id, row_id]].copy().set_axis([start, start + 1])
        pair.at[start + 1, "description"] = row.description[:match.start()] + "137" + row.description[match.end():]
        pair.at[start + 1, "salary_raw"] = "90000 ₽ в месяц"
        pairs.append((f"observed_{len(pairs) - len(edits) + 1}", pair))
        start += 2
        if len(pairs) >= len(edits) + 8:
            break
    probe_rows = pd.concat([frame for _, frame in pairs])
    meta = pd.DataFrame([{"probe": name, "original": frame.index[0], "counterfactual": frame.index[1]}
                         for name, frame in pairs])
    cards, conditions, text = build_inputs(probe_rows)
    for entry in meta.itertuples(index=False):
        left, right = entry.original, entry.counterfactual
        if not (cards.loc[left].equals(cards.loc[right]) and conditions.loc[left].equals(conditions.loc[right])
                and text.at[left] == text.at[right]):
            raise ValueError(f"Input changes under salary substitution: {entry.probe}")
    return probe_rows, meta, cards, conditions, text


def prepare_study(output, cache):
    from utils.audit_hourly_quote_units import enforce_quote_units
    from utils.benchmark_hourly_salary import frozen_cohort
    from utils.evaluate_salary_leakage import atomic_pickle
    from utils.tune_salary_expanded import sha256

    cache.mkdir(parents=True, exist_ok=True)
    raw = load_source()
    existing, audit, *_ = frozen_cohort(cache)
    existing, audit, label_recheck = enforce_quote_units(raw, existing, audit)
    labels, cards, conditions, text, group_audit = prepare_inputs(raw, existing)
    labels["quote_shape"] = labels.vacancy.map(audit["shape"]).mask(labels.origin.eq("linked_shift_scenario"), "exact")
    splits = freeze_folds(labels)
    probes, probe_meta, probe_cards, probe_conditions, probe_text = make_probes(raw, labels)
    output.mkdir(parents=True, exist_ok=True)
    splits.to_csv(output / "split_ids.csv", index=False, lineterminator="\n")
    group_audit["largest_labeled_group"] = int(labels.drop_duplicates("vacancy").group.value_counts().max())
    group_audit["last_observed_at"] = raw.observed_at.max()
    group_audit["last_seen_at"] = raw.last_seen_at.max()
    group_audit["checks"] = ["source and vacancy ID", "component", "known employer", "original component",
                             "saved-offer fingerprint", "cleaned-body fingerprint"]
    group_audit["cross_split_intersections"] = 0
    group_audit["snapshot_revision"] = REVISION
    group_audit["snapshot_sha256"] = SOURCE_SHA
    group_audit["split_sha256"] = sha256(output / "split_ids.csv")
    (output / "group_audit.json").write_text(json.dumps(group_audit, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    scenario_fields = ["source", "id", "scenario", "weight", "kind", "quote_shape", "origin", "hours_low", "hours_high",
                       "hours", "independent_hours", "amount_original", "hourly_low", "hourly_high",
                       "target_value", "raw_amount_detected", "group", "employer"]
    labels[scenario_fields].to_csv(output / "hourly_scenarios.csv", index=False, lineterminator="\n")
    public = audit.assign(confirmed=audit.status.eq("accepted"))
    public.groupby(["unit", "shape", "status"], dropna=False).size().rename("n_vacancies").reset_index().to_csv(
        output / "normalization_audit.csv", index=False, lineterminator="\n",
    )
    label_recheck.to_csv(output / "label_recheck.csv", index=False, lineterminator="\n")
    fields = [*CARDS, *conditions.columns]
    packed = (labels, splits, pd.concat([cards, probe_cards]), pd.concat([conditions, probe_conditions]),
              pd.concat([text, probe_text]), probes, probe_meta, fields)
    atomic_pickle(packed, cache / "prepared.pkl")
    by_fold = splits.merge(labels.drop_duplicates("vacancy")[["vacancy", "kind"]], on="vacancy")
    print(by_fold.groupby(["fold", "split", "kind"]).size().unstack().to_string(), flush=True)
    print(json.dumps(group_audit, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=lambda path: ROOT / path, default=OUTPUT)
    parser.add_argument("--cache", type=lambda path: ROOT / path, default=CACHE)
    args = parser.parse_args()
    prepare_study(args.output, args.cache)


if __name__ == "__main__":
    main()
