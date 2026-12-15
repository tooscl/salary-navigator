"""Conservative, offline preparation of published salary targets.

Run: python -m utils.prepare_salary_experiments --output Data/derived/salary_start_v1
No source data are modified. Output directories must be new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "salary_start_v1"
FEATURES = ["city", "profession", "График", "Занятость", "Опыт работы",
            "Количество рабочих часов в день", "Количество рабочих дней в неделю",
            "Формат работы"]
CLASS_NAMES = ["below_market", "in_market", "above_market"]


@dataclass(frozen=True)
class Policy:
    min_train: int = 20
    min_reference: int = 15
    max_range_ratio: float = 2.0
    seed: int = 42

    def __post_init__(self):
        if self.min_train < 4 or self.min_reference < 4 or self.max_range_ratio < 1:
            raise ValueError("Invalid support or range policy")


def clean(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\\r\\n", " ")
                  .replace("\\n", " ").replace("\\r", " ")).strip()


def parse_salary(value) -> dict:
    """Parse only complete, evidenced RUB expressions; never infer a period."""
    text = clean(value).lower().replace("ё", "е")
    result = dict(salary_parse_status="unparsed", salary_lower=np.nan,
                  salary_upper=np.nan, salary_form="unknown", pay_unit="unknown",
                  tax_basis="unknown", salary_target=np.nan, range_ratio=np.nan)
    if not text or "не указана" in text:
        result["salary_parse_status"] = "missing"
        return result
    unit_patterns = {"shift": r"за смену", "hour": r"(?:в|за) час",
                     "month": r"(?:в|за) месяц", "piece": r"сдельно"}
    units = [u for u, pattern in unit_patterns.items() if re.search(pattern, text)]
    result["pay_unit"] = units[0] if len(units) == 1 else "unknown"
    net = "на руки" in text
    gross = bool(re.search(r"до (?:вычета|уплаты) налогов|до ндфл", text))
    result["tax_basis"] = "conflict" if net and gross else "net" if net else "gross" if gross else "unknown"
    rest = text
    for pattern in unit_patterns.values():
        rest = re.sub(pattern, " ", rest)
    rest = re.sub(r"на руки|до (?:вычета|уплаты) налогов|до ндфл", " ", rest)
    # Require a currency, full match and conventional thousands separators.
    number = r"(?:\d{1,3}(?: \d{3})+|\d+)(?:[.,]\d{1,2})?"
    match = re.fullmatch(rf"\s*(?:(от|до)\s+)?({number})(?:\s*[—–-]\s*({number}))?\s*(?:₽|руб\.?|р\.)\s*", rest)
    if not match or len(units) > 1 or result["tax_basis"] == "conflict":
        return result
    prefix, a, b = match.groups()
    if prefix and b:
        return result
    a = float(a.replace(" ", "").replace(",", "."))
    b = float(b.replace(" ", "").replace(",", ".")) if b else None
    if not np.isfinite(a) or a <= 0 or (b is not None and (not np.isfinite(b) or b < a)):
        result["salary_parse_status"] = "invalid_bounds"
        return result
    result["salary_parse_status"] = "parsed"
    if prefix == "от":
        result.update(salary_form="lower_only", salary_lower=a)
    elif prefix == "до":
        result.update(salary_form="upper_only", salary_upper=a)
    else:
        b = a if b is None else b
        result.update(salary_form="exact" if a == b else "closed_range",
                      salary_lower=a, salary_upper=b, salary_target=a + (b - a) / 2,
                      range_ratio=b / a)
    return result


def assign_groups(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Keep employer identities and identical saved offers in one split.

    Union-find handles an employer with multiple profile URLs/names and offers
    duplicated under other IDs. Names are an imperfect employer proxy.
    """
    parents = list(range(len(frame)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(frame.to_dict("records")):
        tokens = []
        for field in ["employer_name_observed", "employer_profile_url"]:
            value = clean(row.get(field, "")).casefold()
            if value:
                tokens.append(field + ":" + value.split("?")[0])
        # Ignore salary when identifying identical offer text.
        signature = [clean(row.get(k, "")).casefold()
                     for k in ["city", "profession", "title", "description"]]
        if signature[-1]:
            tokens.append("offer:" + hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest())
        for token in tokens:
            if token in seen:
                parents[find(i)] = find(seen[token])
            seen[token] = i
    keys = frame["source"] + ":" + frame["id"]
    members = {}
    for i, key in enumerate(keys):
        members.setdefault(find(i), []).append(key)
    group_names = {k: min(v) for k, v in members.items()}
    result = frame.copy()
    result["split_group"] = [hashlib.sha256(group_names[find(i)].encode()).hexdigest()[:20]
                             for i in range(len(frame))]
    def split(group):
        bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) % 100
        return "train" if bucket < 70 else "validation" if bucket < 85 else "test"
    result["split"] = result["split_group"].map(split)
    return result


def label_class(values, low, high):
    return np.where(values < low, CLASS_NAMES[0],
                    np.where(values > high, CLASS_NAMES[2], CLASS_NAMES[1]))


def prepare(frame: pd.DataFrame, policy: Policy = Policy()) -> dict:
    required = {"source", "id", "salary_raw", "city", "profession", "График",
                "analysis_status", "export_eligibility"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame.fillna("").copy().reset_index(drop=True)
    if data[["source", "id"]].eq("").any().any() or data.duplicated(["source", "id"]).any():
        raise ValueError("Source + id must be nonempty and unique")
    for col in FEATURES + ["employer_name_observed", "employer_profile_url", "title", "description"]:
        if col not in data:
            data[col] = ""
        data[col] = data[col].map(clean)
    parsed = pd.DataFrame(data.salary_raw.map(parse_salary).tolist())
    data = pd.concat([data, parsed], axis=1)
    data["exclusion_reason"] = ""
    # First reason is a mutually exclusive waterfall, not a list of all defects.
    checks = [
        (~data.analysis_status.eq("validated"), "not_validated"),
        (~data.export_eligibility.eq("included"), "eligibility_review"),
        (~data.salary_parse_status.eq("parsed"), "salary_" + data.salary_parse_status),
        (~data.pay_unit.eq("shift"), "not_explicit_shift"),
        (~data.tax_basis.eq("net"), "not_explicit_net"),
        (~data.salary_form.isin(["exact", "closed_range"]), "one_sided_offer"),
        (data.range_ratio.gt(policy.max_range_ratio), "wide_range"),
        (data.city.eq(""), "missing_city"),
        (data.profession.eq(""), "missing_profession"),
        (data.profession.str.contains(";", regex=False), "multiple_professions"),
        (data["График"].eq("Вахта"), "rotation_schedule"),
        (data["График"].eq(""), "missing_schedule"),
    ]
    for mask, reason in checks:
        take = mask & data.exclusion_reason.eq("")
        data.loc[take, "exclusion_reason"] = reason.loc[take] if isinstance(reason, pd.Series) else reason
    data["hours_stratum"] = data["Количество рабочих часов в день"].replace("", "unknown")
    # Start with the agreed broad city x profession segment. Workload and
    # schedule stay features; narrower cohorts would discard almost all data.
    data["segment"] = [json.dumps(v, ensure_ascii=False) for v in data[["city", "profession"]].values.tolist()]
    strata = ["city", "profession"]
    data["cohort"] = [json.dumps(v, ensure_ascii=False) for v in data[strata].values.tolist()]
    candidate = assign_groups(data[data.exclusion_reason.eq("")].copy(), policy.seed)
    support = []
    references = []
    for cohort, group in candidate.groupby("cohort", sort=True):
        train = group[group.split.eq("train")]
        record = {"cohort": cohort, "segment": group.segment.iloc[0],
                  **{f"n_{s}": int(group.split.eq(s).sum()) for s in ["train", "validation", "test"]},
                  "n_train_groups": train.split_group.nunique()}
        quantiles = train.salary_target.quantile([.1, .25, .5, .75, .9])
        for q, value in quantiles.items():
            record[f"p{int(q * 100)}"] = value
        record["regression_ready"] = len(train) >= policy.min_train and train.split_group.nunique() >= 3
        record["holdout_ready"] = record["regression_ready"] and record["n_validation"] >= 5 and record["n_test"] >= 5
        record["train_row_deficit"] = max(0, policy.min_train - len(train))
        record["train_group_deficit"] = max(0, 3 - train.split_group.nunique())
        record["validation_row_deficit"] = max(0, 5 - record["n_validation"])
        record["test_row_deficit"] = max(0, 5 - record["n_test"])
        support.append(record)
        if not record["regression_ready"]:
            continue
        # Holdout labels see all training employers. Training labels exclude
        # the whole current employer/duplicate component from their reference.
        for (split, own_group), rows in group.groupby(["split", "split_group"]):
            ref = train[train.split_group.ne(own_group)] if split == "train" else train
            if len(ref) < policy.min_reference or ref.split_group.nunique() < 2:
                continue
            q = ref.salary_target.quantile([.25, .5, .75])
            if q.loc[.25] >= q.loc[.75]:
                continue  # Degenerate central interval cannot support 3 classes.
            for index in rows.index:
                references.append({"row_index": index, "reference_n": len(ref),
                                   "reference_p25": q.loc[.25], "reference_p50": q.loc[.5],
                                   "reference_p75": q.loc[.75]})
    support = pd.DataFrame(support)
    if support.empty:
        raise ValueError("No comparable candidates; inspect salary formats and filters")
    ready = set(support.loc[support.regression_ready, "cohort"])
    regression = candidate[candidate.cohort.isin(ready)].copy()
    if regression.empty:
        raise ValueError("No supported training cohorts; lower thresholds only with justification or collect more data")
    ref_frame = pd.DataFrame(references).set_index("row_index") if references else pd.DataFrame()
    classes = regression.join(ref_frame, how="inner") if not ref_frame.empty else regression.iloc[:0].copy()
    if classes.empty:
        raise ValueError("No nondegenerate class references; collect more comparable observations")
    classes["market_class"] = label_class(classes.salary_target, classes.reference_p25, classes.reference_p75)
    classes["offer_salary"] = classes.salary_target
    classes["below_p25_binary"] = classes.market_class.eq("below_market").astype(int)
    unsupported = candidate[~candidate.cohort.isin(ready)].index
    data.loc[unsupported, "exclusion_reason"] = "insufficient_training_support"
    data.loc[regression.index, "exclusion_reason"] = "included"
    count_index = pd.MultiIndex.from_product([sorted(classes.cohort.unique()),
        ["train", "validation", "test"], CLASS_NAMES], names=["cohort", "split", "market_class"])
    class_counts = classes.groupby(["cohort", "split", "market_class"]).size().reindex(count_index, fill_value=0).rename("n").reset_index()
    # Compact audit: preserve original salary, bounds and every disposition.
    audit_cols = ["source", "id", "salary_raw", "city", "profession", "График",
                  "hours_stratum", *parsed.columns, "exclusion_reason"]
    audit = data[audit_cols].copy()
    common = ["source", "id", "source_url", "observed_at", "split", "split_group", "segment", "cohort",
              *FEATURES, "salary_raw", "salary_form", "salary_lower", "salary_upper", "salary_target",
              "pay_unit", "tax_basis", "range_ratio"]
    common = list(dict.fromkeys(c for c in common if c in regression.columns))
    regression = regression[common].sort_values(["split", "source", "id"]).reset_index(drop=True)
    classes = classes[common + ["offer_salary", "reference_n", "reference_p25", "reference_p50",
                               "reference_p75", "market_class", "below_p25_binary"]].sort_values(["split", "source", "id"]).reset_index(drop=True)
    summary = {"version": VERSION, "policy": asdict(policy), "input_rows": len(frame),
               "regression_rows": len(regression), "three_class_rows": len(classes),
               "regression_splits": regression.split.value_counts().to_dict(),
               "classification_splits": classes.split.value_counts().to_dict(),
               "class_counts": pd.crosstab(classes.split, classes.market_class).to_dict(),
               "exclusions": audit.exclusion_reason.value_counts().to_dict(),
               "features_regression": FEATURES, "features_classification": FEATURES + ["offer_salary"],
               "quantiles_required": [.25, .5, .75], "quantiles_optional": [.1, .9],
               "warning": "Published shift/net offers; midpoint proxy; experimental market definition; employer holdout, not temporal validation."}
    return dict(regression=regression, three_class=classes, audit=audit,
                segment_support=support, class_support=class_counts, summary=summary)


def write_outputs(result: dict, output: Path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in result.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Data/dataset/vacancies.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-train", type=int, default=20)
    parser.add_argument("--min-reference", type=int, default=15)
    parser.add_argument("--max-range-ratio", type=float, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    policy = Policy(args.min_train, args.min_reference, args.max_range_ratio, args.seed)
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    result = prepare(frame, policy)
    result["summary"]["input_path"] = args.input.as_posix()
    write_outputs(result, args.output)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
