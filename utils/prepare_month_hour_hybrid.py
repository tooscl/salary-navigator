"""Freeze the matched cohorts and group splits for monthly and hourly wage forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ML.text_features.salary_leakage import normalize
from utils.prepare_hourly_reliability import (
    BOUNDARY, ROLES, Components, balanced_groups, build_inputs, detected_amount, group_offers,
    make_probes, payment_clause, stable_hash,
)
from utils.prepare_hourly_salary_study import HOURS, ROOT, SOURCE_SHA, hours_bounds, load_source, number


EXPERIMENT = "2026-12-03_salary_month_hour_hybrid"
OUT = ROOT / "ML/experiments" / EXPERIMENT
CACHE = ROOT / "work/salary_month_hour_study"
MONTHLY = ROOT / "Analytics/salary_month_assumption_20261203"
HOURLY = ROOT / "ML/experiments/2026-12-02_salary_hourly_reliability"
SEED = 261203
KEYS = ["source", "id"]
DAY_FIELD = "Количество рабочих дней в неделю"
CYCLE_FIELDS = ("Смены", "Режим работы")
DAYPARTS = {"дневные", "ночные", "утренние", "вечерние"}
COUNT = r"\d{1,3}(?:[.,]\d+)?"
QUANTITY = rf"(?P<lower>{COUNT})(?:\s*[-–—]\s*(?P<upper>{COUNT}))?"
PAID_PHRASE = re.compile(
    rf"\b{QUANTITY}\s+оплачиваем\w*\s+(?:рабоч\w*\s+)?час\w*\s+(?:в|за)\s+месяц\b",
    re.I,
)
HOURS_PHRASE = re.compile(
    rf"\b(?:оплачивается|оплачиваются)\s+{QUANTITY}\s+час\w*\s+(?:в|за)\s+месяц\b",
    re.I,
)
KIND = {"exact": "point", "range": "point", "from": "lower", "to": "upper"}


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_labels(raw):
    summary = json.loads((MONTHLY / "summary.json").read_text(encoding="utf-8"))
    monthly_path = MONTHLY / "working_monthly_labels.csv"
    snapshot = ROOT / summary["snapshot_path"]
    if digest(snapshot) != summary["snapshot_sha256"] or summary["snapshot_sha256"] != SOURCE_SHA:
        raise ValueError("The monthly and hourly studies must use the same verified snapshot")
    if digest(monthly_path) != summary["artifacts_sha256"][monthly_path.name]:
        raise ValueError("The monthly label file does not match its passport")
    hourly_path = HOURLY / "hourly_scenarios.csv"
    previous = json.loads((HOURLY / "protocol.json").read_text(encoding="utf-8"))
    if previous["snapshot_sha256"] != SOURCE_SHA or previous["scenario_sha256"] != digest(hourly_path):
        raise ValueError("The auxiliary hourly inputs do not match their passport")
    ids = raw[KEYS].rename_axis("vacancy").reset_index()
    m = pd.read_csv(monthly_path, dtype={"id": str}).query("working_period == 'month'").copy()
    h = pd.read_csv(hourly_path, dtype={"id": str})
    m = m.merge(ids, on=KEYS, how="left", validate="one_to_one")
    h = h.merge(ids, on=KEYS, how="left", validate="many_to_one")
    if len(m) != 21_244 or m.vacancy.isna().any() or h.vacancy.isna().any():
        raise ValueError("Cohort IDs are missing or misaligned")
    m["confirmed"] = m.period_decision.eq("monthly_supported")
    m["tax"] = m.tax_after_quote_check
    m["kind"] = m.published_shape.map(KIND)
    m["task"] = m.tax + "_" + m.kind
    m["target_value"] = np.select(
        [m.kind.eq("lower"), m.kind.eq("upper")],
        [m.published_lower_rub, m.published_upper_rub],
        default=m[["published_lower_rub", "published_upper_rub"]].mean(axis=1),
    )
    m.loc[m.amount_or_tax_review, "target_value"] = np.nan
    m["eligible"] = m.target_value.notna()
    m["weight"] = 1.0
    m["shape"] = m.published_shape
    m["scenario"] = 1
    m["origin"] = np.where(m.confirmed, "monthly_confirmed", "monthly_assumed")
    m["period_evidence"] = m.prior_period_status.fillna("")
    point = m.loc[m.task.eq("net_point") & m.eligible]
    if (m.confirmed.sum(), len(point), point.confirmed.sum(), (~m.eligible).sum()) != (1832, 7456, 338, 3):
        raise ValueError("Monthly cohort counts do not match the fixed contract")
    if not np.allclose(point.target_value, point.monthly_net_point_rub):
        raise ValueError("Point labels differ from the audited values")
    if not np.allclose(h.groupby("vacancy").weight.sum(), 1):
        raise ValueError("Auxiliary hourly scenarios must have vacancy weight one")
    h["tax"] = "net"
    h["confirmed"] = True
    h["task"] = "hour_" + h.kind
    h["shape"] = h.quote_shape
    h["eligible"] = True
    return m, h, {"monthly_labels": digest(monthly_path), "hourly_scenarios": digest(hourly_path)}


def paid_month_hours(text):
    """Return one independent paid-hours statement, or flag competing durations."""
    bounds = set()
    pay_linked = False
    for line in BOUNDARY.split(normalize(text)):
        for pattern in (PAID_PHRASE, HOURS_PHRASE):
            for match in pattern.finditer(line):
                rest = line[:match.start()] + " " + line[match.end():]
                if payment_clause(rest):
                    pay_linked = True
                    continue
                lower = number(match["lower"])
                upper = number(match["upper"] or match["lower"])
                if 1 <= lower <= upper <= 744:
                    bounds.add((lower, upper))
    if len(bounds) > 1:
        return None, "competing_paid_month_hours"
    if bounds:
        return next(iter(bounds)), "explicit_paid_month"
    return None, "salary_clause_hours_only" if pay_linked else ""


def weekly_schedule(days_text, shift_text, mode_text):
    """Use one recurring card schedule, rejecting options that could apply to different offers."""
    cycles = set()
    for field in (shift_text, mode_text):
        for token in re.split(r"\s*[,;]\s*", normalize(field).strip().casefold()):
            if not token or token in DAYPARTS:
                continue
            match = re.fullmatch(r"([1-7])\s*/\s*([1-7])", token)
            if not match:
                return None, "unresolved_cycle"
            cycles.add(tuple(map(int, match.groups())))
    if len(cycles) > 1:
        return None, "competing_card_cycles"
    exact_days = re.fullmatch(r"[1-7]", days_text.strip())
    range_days = re.fullmatch(r"([1-7])\s*[-–—]\s*([1-7])", days_text.strip())
    if cycles:
        work, rest = next(iter(cycles))
        per_week = Fraction(7 * work, work + rest)
        if exact_days and per_week != int(exact_days[0]):
            return None, "inconsistent_card_days"
        if range_days and not int(range_days[1]) <= per_week <= int(range_days[2]):
            return None, "inconsistent_card_days"
        if days_text.strip() and not (exact_days or range_days):
            return None, "competing_card_days"
        return per_week, "card_cycle"
    if exact_days:
        return Fraction(int(exact_days[0])), "card_weekly_days"
    return None, "missing_or_ambiguous_weekly_days"


def independent_workload(row):
    """Extract workload from fields available at inference, independent of salary text."""
    paid, paid_status = paid_month_hours(row.description)
    if paid:
        return *paid, paid_status + ("_exact" if paid[0] == paid[1] else "_range")
    if paid_status == "competing_paid_month_hours":
        return np.nan, np.nan, paid_status
    # Rotation duration says nothing about whether the monthly quote includes rest pay.
    if row.rotation_context or row.mode == "rotation":
        return np.nan, np.nan, "rotation_period_unlinked"
    daily = hours_bounds(row.daily)
    if daily is None:
        return np.nan, np.nan, paid_status or "missing_or_ambiguous_daily_hours"
    days, origin = weekly_schedule(row.days, row.shifts, row.rotation)
    if days is None:
        return np.nan, np.nan, origin
    factor = float(days * Fraction(52, 12))
    return daily[0] * factor, daily[1] * factor, origin + ("_exact" if daily[0] == daily[1] else "_range")


def add_workload(monthly, raw):
    fields = {HOURS: "daily", DAY_FIELD: "days", CYCLE_FIELDS[0]: "shifts", CYCLE_FIELDS[1]: "rotation"}
    evidence = raw[["description", *fields]].rename(columns=fields)
    inputs = monthly[["vacancy", "mode", "rotation_context"]].join(evidence, on="vacancy")
    bounds = [independent_workload(row) for row in inputs.itertuples(index=False)]
    labels = monthly.join(pd.DataFrame(bounds, columns=["hours_low", "hours_high", "hour_origin"],
                                       index=monthly.index))
    labels["hours"] = labels[["hours_low", "hours_high"]].mean(axis=1)
    eligible = labels.task.eq("net_point") & labels.eligible & labels.hours.notna()
    # Range endpoints are sensitivity estimates for the same offer, not duplicate outcomes.
    paired = labels.loc[eligible].copy()
    if not np.allclose(paired.groupby("vacancy").weight.sum(), 1):
        raise ValueError("Paired comparisons must keep total scenario weight one")
    return labels, paired


def merge_group_constraints(raw, previous, fields):
    components = Components(len(raw))
    for frame, key in [(fields, "group"), (previous.set_index("vacancy"), "original_group")]:
        for indices in frame.groupby(key).groups.values():
            for idx in indices[1:]:
                components.link(int(indices[0]), int(idx))
    fields["group"] = [
        stable_hash(f"{raw.source.iat[components.root(i)]}:{raw.id.iat[components.root(i)]}")[:20]
        for i in range(len(raw))
    ]
    return fields


def add_input_metadata(monthly, hourly, raw, cards, groups):
    selected = raw.loc[cards.index]
    detected = pd.Series(
        [detected_amount(t, d) for t, d in zip(selected.title, selected.description)], index=selected.index,
    )
    def attach(frame, use_hourly=False):
        frame = frame.drop(columns=[key for key in ["group", "employer", "raw_amount_detected"] if key in frame])
        frame = frame.join(groups, on="vacancy")
        frame["raw_amount_detected"] = frame.vacancy.map(detected)
        frame["mode"] = frame.vacancy.map(cards.work_mode).replace("other", "regular")
        frame["profession"] = frame.vacancy.map(raw.profession_resolved)
        frame["city"] = frame.vacancy.map(raw.city_resolved)
        if use_hourly:
            frame["rotation_context"] = frame["mode"].eq("rotation")
        return frame
    return attach(monthly), attach(hourly, use_hourly=True)


def freeze(monthly, hourly, paired, old_splits):
    docs = pd.concat([monthly, hourly], ignore_index=True).drop_duplicates("vacancy").copy()
    positive = docs.vacancy.isin(paired.vacancy) & docs.task.eq("net_point")
    docs["split_task"] = docs.task
    docs["kind"] = docs.task
    strata = docs.task + ":" + docs.origin + np.where(positive, ":paired", "")
    docs["stratum"] = strata.where(strata.map(strata.value_counts()).ge(8), docs.task)
    old_groups = old_splits.drop_duplicates("vacancy").set_index("vacancy").original_group
    docs["original_group"] = docs.vacancy.map(old_groups).fillna("")
    maps, assignments, counts = [], [], []
    for fold, held in enumerate(balanced_groups(docs, [1 / 3] * 3, SEED)):
        development = docs.loc[~docs.group.isin(held.group)]
        parts = [*balanced_groups(development, [.62, .19, .19], SEED + fold + 1), held]
        for field in ("vacancy", "group", "employer", "original_group", "saved_offer", "cleaned_body"):
            seen = [set(part[field]) - {""} for part in parts]
            if any(left & right for left, right in combinations(seen, 2)):
                raise ValueError(f"{field} overlaps split boundaries in fold {fold}")
        for role, part in zip(ROLES, parts):
            columns = ["source", "id", "vacancy", "group", "employer"]
            assignments.append(part[columns].assign(fold=fold, split=role))
            maps.append(part[["group"]].drop_duplicates().assign(fold=fold, split=role))
            counts.append({"fold": fold, "split": role, "vacancies": len(part), "groups": part.group.nunique(),
                           "employers": part.loc[part.employer.ne(""), "employer"].nunique(),
                           "tasks": part.split_task.value_counts().to_dict(),
                           "paired_vacancies": int(part.vacancy.isin(paired.vacancy).sum())})
    split = pd.concat(maps, ignore_index=True)
    id_split = pd.concat(assignments, ignore_index=True)
    held = id_split.loc[id_split.split.eq("test")]
    if split.duplicated(["fold", "group"]).any() or id_split.duplicated(["fold", "source", "id"]).any():
        raise ValueError("Split keys are not unique")
    if set(held.vacancy) != set(docs.vacancy) or held.vacancy.duplicated().any():
        raise ValueError("Each vacancy must be held out exactly once")
    return split, id_split, counts


def prepare(output=OUT, cache=CACHE):
    raw = load_source()
    monthly, hourly, hashes = load_labels(raw)
    print(f"Verified {len(monthly):,} monthly vacancies and {hourly.vacancy.nunique():,} hourly vacancies", flush=True)
    fields, group_audit = group_offers(raw)
    old_splits = pd.read_csv(HOURLY / "split_ids.csv", dtype={"id": str})
    fields = merge_group_constraints(raw, old_splits, fields)
    print(f"Assigned {fields.group.nunique():,} global components before splitting", flush=True)
    selection = pd.Index(sorted(set(monthly.vacancy) | set(hourly.vacancy)))
    cards, conditions, text = build_inputs(raw.loc[selection])
    monthly, hourly = add_input_metadata(monthly, hourly, raw, cards, fields)
    monthly, paired = add_workload(monthly, raw)
    print(f"Paired scope: {len(paired):,} vacancies {paired.hour_origin.value_counts().to_dict()}", flush=True)
    split, id_split, counts = freeze(monthly, hourly, paired, old_splits)
    _, probes, probe_cards, probe_conditions, probe_text = make_probes(raw, hourly.sort_values("vacancy"))
    text = pd.concat([text, probe_text]).rename("text")
    if text.str.contains(r"\d").any():
        raise ValueError("Digits survived input redaction")
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    fields_to_remove = ["saved_offer", "cleaned_body", "monthly_net_point_rub"]
    keep_month = ["vacancy", "source", "id", "group", "employer", "task", "kind", "tax", "weight", "scenario",
                  "target_value", "confirmed", "mode", "profession", "city", "shape", "raw_amount_detected",
                  "eligible", "origin", "period_evidence", "rotation_context", "quote_link", "amount_or_tax_review",
                  "hours", "hours_low", "hours_high", "hour_origin"]
    for name, frame in {
        "monthly.csv": monthly[keep_month], "paired.csv": paired[keep_month],
        "hourly.csv": hourly.drop(columns=fields_to_remove, errors="ignore"),
        "split_ids.csv": split, "probe_pairs.csv": probes,
    }.items():
        frame.to_csv(output / name, index=False, lineterminator="\n", float_format="%.12g")
    (output / "split_vacancies.csv.gz").write_bytes(
        gzip.compress(id_split.to_csv(index=False, lineterminator="\n").encode("utf-8"), mtime=0),
    )
    pd.concat([cards, probe_cards]).to_parquet(cache / "cards.parquet")
    pd.concat([conditions, probe_conditions]).to_parquet(cache / "conditions.parquet")
    text.to_frame().to_parquet(cache / "text.parquet")
    group_audit.update({"after_prior_constraints": fields.group.nunique(), "split_checks": counts,
                        "cross_track_id_overlap": len(set(monthly.vacancy) & set(hourly.vacancy)),
                        "overlap_policy": "All tracks inherit the same group role, including overlapping IDs",
                        "input_invariance_probes": len(probes)})
    dump(output / "group_audit.json", group_audit)
    manifest = json.loads((ROOT / "Data/dataset/manifest.json").read_text(encoding="utf-8"))
    prior_fresh = json.loads((HOURLY / "protocol.json").read_text(encoding="utf-8"))["fresh_snapshot"]
    if manifest["sha256"] != SOURCE_SHA:
        raise ValueError("Canonical data changed: audit a potentially fresh holdout before running search")
    payload = {
        "status": "frozen_before_model_search",
        "criterion": "Primary: weighted mean P25/P50/P75 pinball in RUB/month on all 7456 net-point IDs; paired comparisons on identical scenarios and groups",
        "monthly_labels": (MONTHLY / "working_monthly_labels.csv").relative_to(ROOT).as_posix(),
        "snapshot_sha256": SOURCE_SHA, "input_sha256": hashes,
        "source_code_sha256": {file: digest(ROOT / file) for file in (
            "utils/prepare_month_hour_hybrid.py", "utils/prepare_hourly_reliability.py",
            "utils/prepare_hourly_salary_study.py", "ML/text_features/salary_leakage.py",
            "ML/text_features/conditions.py", "Analytics/salary_month_assumption_20261203/summary.json",
        )},
        "group_split": {"seed": SEED, "outer_folds": 3, "inner_fractions": [.62, .19, .19],
                        "inner_roles": ["train", "tune", "calibration"], "balance_uses_salary_values": False,
                        "unnamed_employer_policy": "Include grouped/template-isolated IDs, report identified-employer slice separately"},
        "fresh_snapshot": {**prior_fresh, "current_manifest_sha256": digest(ROOT / "Data/dataset/manifest.json"),
                           "current_snapshot_matches_study": True},
        "monthly_tasks": {
            task: {"vacancies": len(rows), "targets": int(rows.eligible.sum()),
                   "confirmed": int((rows.confirmed & rows.eligible).sum())}
            for task, rows in monthly.groupby("task")
        },
        "paid_hours_policy": {
            "explicit_paid_month": "One range or fixed paid-hours statement in a clause clean of independent pay cues",
            "card_monthly_equivalence": "Single daily-hour value or closed range times one consistent exact weekday frequency or literal shift/rest cycle times 52/12. Scheduled load proxy, not observed paid time.",
            "no_default_hours": True,
            "rotation": "No extrapolation of rotation active days into monthly paid time without an independent explicit paid-month schedule",
            "multiple_offers": "Use distinct historically linked shift-label scenarios at total weight one; reject unresolved card alternatives for monthly conversion",
            "endpoints": "Hours bounds retain one vacancy with one midpoint evaluation and separate endpoint sensitivity",
        },
        "pair_support": {
            "vacancies": len(paired), "origin": dict(Counter(paired.hour_origin)),
            "confirmed": int(paired.confirmed.sum()), "identified_employers": paired.loc[paired.employer.ne(""), "employer"].nunique(),
            "groups": paired.group.nunique(),
            "native_hour_corroboration": int(len(set(paired.vacancy) & set(hourly.loc[hourly.origin.eq("native_hour"), "vacancy"]))),
        },
        "amount_label_semantics": "A point is exactly quoted or a closed-range midpoint, never an open boundary. Retain all monthly IDs; three previously flagged salary/tax contradictions have no evaluable target.",
        "workload_support_all_monthly": monthly.hour_origin.value_counts().to_dict(),
        "frozen_artifact_sha256": {name: digest(output / name) for name in (
            "monthly.csv", "paired.csv", "hourly.csv", "split_ids.csv", "split_vacancies.csv.gz",
            "group_audit.json", "probe_pairs.csv",
        )},
        "frozen_input_cache_sha256": {name: digest(cache / name) for name in (
            "cards.parquet", "conditions.parquet", "text.parquet",
        )},
    }
    dump(output / "protocol.json", payload)
    print(f"Frozen {output} and {cache}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    prepare(args.output, args.cache)


if __name__ == "__main__":
    main()
