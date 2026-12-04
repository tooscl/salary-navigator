"""Test MAPE scale corrections on the same frozen hybrid with separate calibration groups."""

from __future__ import annotations

import json
import time

import cloudpickle
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_results import MONTH_HOUR, MONTH_TRAINING_SNAPSHOT, read_json
from utils.benchmark_month_hour_hybrid import blind, load_rows
from utils.benchmark_monthly_workload import OUTPUT, build_inputs, mape_interval
from utils.month_hour_models import safe_prediction, weighted_quantiles
from utils.review_monthly_salary_labels import EXPERIMENTS, HYBRID, sha
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, QCOLS, ROOT, normalized, pair_record, populations,
    read_table, score, validated_models, verify_vacancy_split,
)


SOURCE = EXPERIMENTS / MONTH_TRAINING_SNAPSHOT
STUDY = EXPERIMENTS / MONTH_HOUR
PACKAGES = ROOT / "work/salary_month_hour_study/verified"
RESULT = OUTPUT / "hybrid_calibration"
IDS = KEY[:2]


def workload_segments(card, workload):
    days = workload.text_week_days_high.combine_first(workload.card_week_days_high)
    hours = workload.text_day_hours_high.combine_first(workload.card_day_hours_high)
    short = days.le(2) | (days * hours).le(24)
    partial = card["Занятость"].eq("частичная") & card.work_mode.eq("remote")
    return pd.Series(np.select([short & card.work_mode.ne("rotation"), partial],
                               ["short_load", "remote_part_time"], default="other"), index=card.index)


def scale_for(rows, values):
    y = rows.target_value.to_numpy()
    p = values[:, 1]
    return float(np.clip(weighted_quantiles(y / p, p / y, [.5])[0], .60, 1.15))


def run():
    started, cpu_started = time.perf_counter(), time.process_time()
    passport = read_json(SOURCE / "experiment.json")
    snapshot_inputs = ("training_labels.csv", "split_vacancies.csv.gz", "rescored_oof.csv.gz")
    inputs = {SOURCE / name: passport["artifacts_sha256"][name] for name in snapshot_inputs}
    protocol = read_json(STUDY / "protocol.json")
    training = read_json(STUDY / "training_manifest.json")
    inputs[STUDY / "monthly.csv"] = protocol["frozen_artifact_sha256"]["monthly.csv"]
    inputs.update({PACKAGES / f"fold_{entry['fold']}/frozen_models.pkl": entry["files"]["frozen_models.pkl"]
                   for entry in training["folds"]})
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError(f"Input does not match the saved run: {path}")
    labels = normalized(read_table(SOURCE / snapshot_inputs[0]))
    labels["_vacancy_code"] = np.arange(len(labels))
    roles = normalized(read_table(SOURCE / snapshot_inputs[1]))
    original_rows = load_rows(STUDY / "monthly.csv").set_index("vacancy", drop=False)
    saved = normalized(read_table(SOURCE / snapshot_inputs[2])).query("model == @HYBRID")
    card, _, _, workload, _, feature_inputs = build_inputs(passport, labels)
    inputs.update(feature_inputs)
    segments = workload_segments(card, workload)
    rows_by_fold = []
    locked = []
    with threadpool_limits(limits=3):
        for fold, part in roles.groupby("fold"):
            with (PACKAGES / f"fold_{fold}/frozen_models.pkl").open("rb") as file:
                fitted = cloudpickle.load(file)["tracks"]["monthly"]

            def prediction(matrices):
                raw = safe_prediction(fitted["members"]["selected_raw"](matrices), len(matrices))
                return safe_prediction(raw + fitted["calibration"], len(matrices))

            assigned = part[[*IDS, "group", "split"]].merge(labels, on=[*IDS, "group"], validate="one_to_one")
            calibration = assigned.loc[assigned.split.eq("calibration")]
            test = assigned.loc[assigned.split.eq("test")]
            cal_values = prediction(blind(original_rows.loc[calibration.vacancy.to_numpy()]))
            historical_test = fitted["blind"]
            replay = normalized(historical_test[KEY])
            replay[QCOLS] = prediction(historical_test)
            test_values = test[KEY].merge(replay, on=KEY, validate="one_to_one")[QCOLS].to_numpy()
            saved_values = test[KEY].merge(saved[[*KEY, *QCOLS]], on=KEY, validate="one_to_one")[QCOLS].to_numpy()
            if not np.allclose(test_values, saved_values, rtol=0, atol=1e-6):
                raise ValueError(f"Frozen hybrid replay error in fold {fold}: {np.max(np.abs(test_values-saved_values))}")

            factor = scale_for(calibration, cal_values)
            cal_segments = segments.loc[calibration.vacancy].to_numpy()
            test_segments = segments.loc[test.vacancy]
            local = {}
            for name in ("short_load", "remote_part_time"):
                index = cal_segments == name
                sub = calibration.loc[index]
                local[name] = scale_for(sub, cal_values[index]) if sub.group.nunique() >= 25 else 1.
            factors = test_segments.map(local).fillna(1.).to_numpy()[:, None]
            for name, values in (("frozen_hybrid", test_values), ("global_mape_scale", test_values * factor),
                                 ("workload_mape_scale", test_values * factors),
                                 ("workload_mape_half_scale", test_values * (1. + factors) / 2)):
                frame = test[[*KEY, "group", "target_value", "weight"]].assign(fold=fold, model=name,
                                                                                 segment=test_segments.to_numpy())
                frame[QCOLS] = values
                rows_by_fold.append(frame)
            locked.append({"fold": int(fold), "n_calibration": len(calibration), "global_factor": factor,
                           "segment_factors": local,
                           "calibration_groups": calibration.groupby(calibration.vacancy.map(segments)).group.nunique().to_dict()})
            print(f"Fold {fold}: global scale {factor:.3f}, workload scales {local}", flush=True)

        forecasts = pd.concat(rows_by_fold, ignore_index=True)
        verify_vacancy_split(SOURCE, forecasts)
        models = validated_models(labels, forecasts)
        scopes = {"all": np.ones(len(labels), dtype=bool), "short_load": labels.vacancy.map(segments).eq("short_load").to_numpy(),
                  "remote_part_time": labels.vacancy.map(segments).eq("remote_part_time").to_numpy()}
        metrics = [{"scope": scope, "model": name, **populations(labels.loc[mask]), **score(labels.loc[mask], values[mask])}
                   for scope, mask in scopes.items() if mask.any() for name, values in models.items()]
        base = models["frozen_hybrid"]
        pairs = []
        for name, values in models.items():
            if name != "frozen_hybrid":
                low, high = mape_interval(labels, values, base)
                pairs.append({"candidate": name, "comparator": "frozen_hybrid", "scope": "all",
                              "mape_delta_ci_low": low, "mape_delta_ci_high": high,
                              **pair_record(labels, values, base, {}, BOOTSTRAP_REPEATS)})

    RESULT.mkdir(parents=True, exist_ok=True)
    tables = {"predictions.csv.gz": forecasts, "metrics.csv": pd.DataFrame(metrics), "paired.csv": pd.DataFrame(pairs)}
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(RESULT / name, index=False, lineterminator="\n", compression=compression)
    protocol = {"reproduce": "python -m utils.recalibrate_monthly_workload", "folds": locked,
                "minimum_calibration_groups": 25, "scale_bounds": [.60, 1.15],
                "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                "input_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in inputs.items()},
                "artifacts_sha256": {name: sha(RESULT / name) for name in tables}}
    (RESULT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(tables["metrics.csv"].query("scope == 'all'")[["model", "mape", "pinball", "mae", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    run()
