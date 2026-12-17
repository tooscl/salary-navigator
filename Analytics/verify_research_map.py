"""Recompute the monthly comparison using only archived predictions."""
import csv
import gzip
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "ML/experiments"
M4 = EXP / "2026-12-04_salary_m4_monthly_net/predictions_oof.csv.gz"
M5 = EXP / "2026-12-04_salary_m5_final_report/matched_predictions.csv.gz"


def key(row):
    return row["source"], row["id"]


def load(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r.get("cohort", "final_7300") == "final_7300"]
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows) or len(rows) != 7300:
        raise ValueError(f"Unexpected cohort or duplicate IDs in {path}")
    return indexed


def metrics(rows, template):
    scores = []
    for row in rows:
        y = float(row["target_value"])
        low, mid, high = [float(row[template.format(i)]) for i in (25, 50, 75)]
        if not low <= mid <= high or y <= 0 or float(row["weight"]) != 1:
            raise ValueError(f"Unexpected prediction or weight for {key(row)}")
        loss = mean((y - p) * (q - (y < p))
                    for q, p in zip((0.25, 0.5, 0.75), (low, mid, high)))
        scores.append((100 * abs(mid - y) / y, abs(mid - y), loss,
                       100 * (low <= y <= high), high - low))
    return tuple(round(mean(col), 2) for col in zip(*scores))


def main():
    ids = []
    for path in (ROOT / "Data/dataset/parts").glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            ids.extend(map(key, csv.DictReader(stream)))
    if len(ids) != 32097 or len(set(ids)) != len(ids):
        raise ValueError("Dataset differs from the December snapshot")
    m4, m5 = load(M4), load(M5)
    if m4.keys() != m5.keys() or not m4.keys() <= set(ids):
        raise ValueError("Mismatched vacancy IDs")
    groups = {}
    for uid, row in m4.items():
        if any(row[k] != m5[uid][k] for k in ("group", "fold", "target_value")):
            raise ValueError(f"Unmatched test row {uid}")
        if groups.setdefault(row["group"], row["fold"]) != row["fold"]:
            raise ValueError("Employer group appears in multiple test folds")
    if len(groups) != 3565 or len(set(groups.values())) != 3:
        raise ValueError("Unexpected group split")
    print("model,MAPE_pct,MAE,pinball,coverage_pct,width")
    for name, data, pattern, expected in [
        ("M5", m5, "p{}_m5", (38.15, 73415.31, 33973.80, 40.70, 55131.87)),
        ("Hybrid", m5, "p{}_hybrid", (38.64, 67234.02, 30923.95, 47.10, 70842.82)),
        ("M4", m4, "p{}", (37.24, 70501.89, 32887.20, 56.23, 102554.29)),
        ("M4_scaled", m4, "mape_p{}", (33.69, 73345.62, 33154.00, 61.30, 86357.10)),
    ]:
        result = metrics(data.values(), pattern)
        print(name, *result, sep=",")
        if result != expected:
            raise ValueError(f"Metrics changed for {name}")


if __name__ == "__main__":
    main()
