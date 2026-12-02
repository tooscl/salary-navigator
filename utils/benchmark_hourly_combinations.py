"""Screen the remaining pairwise text feature blocks before opening held labels."""

import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from utils.benchmark_hourly_reliability import (
    FEATURE_KEYS, CatSearch, Journal, Track, best, calibration, deployment_payload, inference_view, make_features,
    stored_json, write_predictions,
)
from utils.prepare_hourly_reliability import CACHE, OUTPUT
from utils.prepare_hourly_salary_study import HOURS, ROOT, hours_bounds
from utils.tune_salary_expanded import sha256

COMBINATIONS = {
    "tfidf_rubert": ("e5_",),
    "tfidf_e5": ("rubert_",),
    "rubert_e5": ("char_", "word_"),
}
SCREEN, DEEPEN = 7, 10


def load_embeddings(cache):
    matrices = {}
    for name in ("rubert", "e5"):
        matching = sorted((cache / "embeddings").glob(f"*{name}*.npy"))
        if len(matching) != 1:
            raise ValueError(f"Expected one frozen embedding matrix for {name}, found {len(matching)}")
        matrices[name] = np.load(matching[0])
    return matrices


def fit_combinations(fold, payload, cards, conditions, text, probe, meta, embeddings, directory):
    directory.mkdir(parents=True, exist_ok=True)
    journal = Journal(directory / "trials.csv", fold)
    journal.track, journal.kind = "hourly", "point"
    parts, blind = payload
    train, tune, cal = [
        rows.loc[rows.kind.eq("point") & rows.employer.ne("")].assign(**{
            key: rows.vacancy.map(cards[key]) for key in FEATURE_KEYS
        })
        for rows in parts
    ]
    test = blind["point"]["all"]
    keys = pd.concat([frame[["vacancy"]] for frame in (train, tune, cal, test, probe)])
    representation = make_features(cards, conditions, text, embeddings, train[["vacancy"]], keys)["hybrid"]
    searches = {
        name: CatSearch(journal, name, "direct", representation.loc[:, ~representation.columns.str.startswith(prefixes)],
                        train, tune, 2)
        for name, prefixes in COMBINATIONS.items()
    }
    screened = {name: search.run(SCREEN, "optuna_screen") for name, search in searches.items()}
    leader = best(screened.values())
    if leader is None:
        raise RuntimeError("The pairwise text combinations could not be fit")
    key = leader.params["block"]
    screened[key] = searches[key].run(DEEPEN, "optuna_deepen")
    candidates = [candidate for candidate in screened.values() if candidate is not None]
    chosen = best(candidates)
    adjustments = calibration(chosen, cal)
    choices = {"selected_raw": chosen, "selected": chosen}
    for candidate in candidates:
        journal.record(candidate.name, candidate.family, "optuna_best", train, tune, candidate.params,
                       pred=candidate.val_prediction)
    journal.record("selected", chosen.family, "locked_choice", train, tune,
                   {"model": chosen.frozen(), "calibration": adjustments}, pred=chosen.val_prediction)
    lock = {
        "fold": fold, "choices": {name: candidate.frozen() for name, candidate in choices.items()},
        "candidates": {candidate.name: candidate.frozen() for candidate in candidates}, "calibration": adjustments,
    }
    stored_json(directory / "selection_lock.json", lock)
    write_predictions([Track("hourly", "point", candidates, choices, adjustments, test, probe)], fold, meta, directory)
    print(f"fold {fold}: pairwise blocks select {chosen.name} ({chosen.val_loss:.3f})", flush=True)
    return lock


def run(output=OUTPUT, cache=CACHE):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    original = output / "protocol.json"
    study = json.loads(original.read_text(encoding="utf-8"))
    spec = {
        "parent_protocol_sha256": sha256(original), "split_sha256": study["split_sha256"],
        "source_sha256": sha256(Path(__file__)), "combinations": {k: list(v) for k, v in COMBINATIONS.items()},
        "screen_trials_per_block": SCREEN, "leader_extra_trials": DEEPEN,
        "selection": "For each fold, minimum validation hourly pinball among the main portfolio and pairwise text "
        "combinations. Fit calibration on the same separately reserved groups. Resolve ties in favor of main. "
        "Join choices before attaching any held salary labels.",
    }
    path = output / "combinations_protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != spec:
        raise ValueError("Frozen plan for pairwise text combinations changed")
    if not path.exists():
        stored_json(path, spec)
    labels, splits, cards, conditions, text, raw_probes, meta, _ = pd.read_pickle(cache / "prepared.pkl")
    embeddings = load_embeddings(cache)
    raw_hours = raw_probes[HOURS].map(hours_bounds).map(lambda value: np.mean(value) if value else np.nan)
    probe_frame = pd.DataFrame({"vacancy": raw_probes.index, "independent_hours": raw_hours})
    probe = inference_view(probe_frame.set_axis(np.arange(len(labels), len(labels) + len(raw_probes))), cards)
    paths = [cache / f"combinations/fold_{fold}" for fold in sorted(splits.fold.unique())]
    locks = []
    with threadpool_limits(limits=2):
        for fold, directory in enumerate(paths):
            payload = deployment_payload(labels, splits, cards, fold)
            if (directory / "predictions_blind.csv").is_file():
                lock = json.loads((directory / "selection_lock.json").read_text(encoding="utf-8"))
            else:
                lock = fit_combinations(fold, payload, cards, conditions, text, probe, meta, embeddings, directory)
            locks.append(lock)
    stored_json(output / "combinations_lock.json", {"protocol_sha256": sha256(path), "folds": locks})
    for name in ("trials", "invariance", "predictions_blind"):
        pieces = [pd.read_csv(directory / f"{name}.csv", keep_default_na=False) for directory in paths]
        pd.concat(pieces, ignore_index=True).to_csv(cache / f"combinations_{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    run()
