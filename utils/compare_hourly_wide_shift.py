"""Paired hourly evaluation of shift models with and without extra unconvertible rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from ML import salary_gold
from ML.text_features.salary_leakage import PAY, amount_signals, normalize, template_key
from utils.prepare_hourly_salary_study import (
    CARDS, ROOT, SOURCE_SHA, load_source, make_folds, merge_groups, prepare, text_for_model,
)


PARAMS = {"depth": 4, "iterations": 180, "learning_rate": .075, "random_seed": 42, "thread_count": 2,
          "verbose": False, "allow_writing_files": False, "loss_function": "MultiQuantile:alpha=0.25,0.5,0.75"}
LOCAL = ROOT / "work/hourly_cohort.pkl"


def extra_cards(rows):
    p = rows.assign(work_mode=np.select([
        rows["График"].str.contains("вахт", case=False),
        rows["Формат работы"].str.contains("удал", case=False),
        rows["Занятость"].eq("Частичная"),
    ], ["rotation", "remote", "part_time"], default="other"))[CARDS].copy()
    for column in CARDS:
        bad = {value for value in p[column].unique() if amount_signals(value)[0] or PAY.search(value)}
        p[column] = p[column].mask(p[column].isin(bad), "__REDACTED__").replace("", "__MISSING__")
    return p


def run(output):
    from catboost import __version__

    raw = load_source()
    if LOCAL.exists():
        _, offers, audit, cards, _, _ = pd.read_pickle(LOCAL)
    else:
        offers, audit, cards, _, _ = prepare(raw)
    originals = salary_gold.make_groups(raw)
    pos = audit.status.eq("shift_hours_ambiguous_or_missing") & audit["shape"].isin(["exact", "range"])
    extra = raw.loc[pos].copy()
    bounds = salary_gold.salary_frame(extra.salary_raw)
    extra = extra.join(bounds[["lower", "upper"]])
    expanded = pd.DataFrame({"vacancy": extra.index, "amount_original": extra[["lower", "upper"]].mean(axis=1),
                             "weight": 1.}, index=extra.index)
    expanded = expanded.loc[expanded.amount_original.gt(0)]
    known = offers[["vacancy", "original_group", "group"]].drop_duplicates().set_index("vacancy")
    group_map = known.drop_duplicates("original_group").set_index("original_group").group
    pool_ids = known.index.append(expanded.index)
    original_labels = originals.loc[pool_ids]
    packed = original_labels.map(group_map).fillna(original_labels)
    fingerprints = []
    for row in raw.loc[pool_ids].itertuples():
        fingerprints.append((
            template_key(normalize(row.title), normalize(row.description)),
            template_key(text_for_model(row.title, row.employer_name_observed),
                         text_for_model(row.description, row.employer_name_observed)),
        ))
    groups = pd.Series(merge_groups(packed, fingerprints), index=pool_ids)
    x = pd.concat([cards, extra_cards(extra.loc[expanded.index])])
    result, evidence = [], []
    for fold, (train, validation, test) in make_folds(offers):
        forbidden = set(groups.loc[pd.concat([validation, test]).vacancy.unique()])
        narrow = train.loc[train.kind.eq("point") & train.is_shift &
                           ~train.vacancy.map(groups).isin(forbidden)]
        add = expanded.loc[~expanded.index.map(groups).isin(forbidden)]
        holdout = test.loc[test.kind.eq("point") & test.is_shift]
        for name, part in (
            ("matched_shift_card_fixed", narrow),
            ("expanded_shift_card_fixed", pd.concat([narrow, add])),
        ):
            if groups.loc[part.vacancy.unique()].isin(forbidden).any():
                raise ValueError("An employer or exact template overlaps the held-out sample")
            model = CatBoostRegressor(**PARAMS)
            scale = part.amount_original.median()
            model.fit(Pool(x.loc[part.vacancy], part.amount_original.to_numpy() / scale,
                           weight=part.weight.to_numpy(), cat_features=CARDS))
            prediction = model.predict(Pool(x.loc[holdout.vacancy], cat_features=CARDS)) * scale
            prediction = np.sort(np.maximum(prediction / holdout.hours.to_numpy()[:, None], 0), axis=1)
            saved = holdout[["source", "id", "scenario", "vacancy", "group", "weight", "target_value"]].copy()
            saved[["p25", "p50", "p75"]] = prediction
            result.append(saved.assign(fold=fold, candidate=name))
            evidence.append({"fold": fold, "candidate": name, "n_train": part.vacancy.nunique(),
                             "n_original_train": narrow.vacancy.nunique(), "n_test": holdout.vacancy.nunique()})
            print(f"wide shift: fold={fold}, {name}, train={part.vacancy.nunique()}", flush=True)
    result = pd.concat(result, ignore_index=True)
    rows = []
    alphas = np.array([.25, .5, .75])
    for name, predicted in result.groupby("candidate"):
        residual = predicted.target_value.to_numpy()[:, None] - predicted[["p25", "p50", "p75"]].to_numpy()
        row_loss = np.maximum(residual * alphas, residual * (alphas - 1)).mean(axis=1)
        rows.append({"candidate": name, "n_vacancies": predicted.vacancy.nunique(),
                     "n_groups": predicted.group.nunique(), "pinball": np.average(row_loss, weights=predicted.weight),
                     "mae": np.average(abs(residual[:, 1]), weights=predicted.weight),
                     "coverage": np.average((residual[:, 0] >= 0) & (residual[:, 2] <= 0), weights=predicted.weight)})
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output / "wide_shift_comparison.csv", index=False)
    pd.DataFrame(evidence).to_csv(output / "wide_shift_training.csv", index=False)
    result.drop(columns="vacancy").to_csv(output / "wide_shift_predictions.csv", index=False)
    (output / "wide_shift_manifest.json").write_text(json.dumps({
        "dataset_sha256": SOURCE_SHA, "catboost": __version__, "parameters": PARAMS,
        "extra_source": "Known net shift amount without a convertible schedule, excluding evaluated groups",
        "n_extra_candidates": len(expanded),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/salary_hourly_wide_shift")
    run(parser.parse_args().output)
