"""Apply the description review to the 151 small labels and score frozen forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ML.experiment_results import MONTH_DESCRIPTION_REVIEW, MONTH_LABEL_REVIEW, number
from ML.text_features.salary_leakage import normalize
from utils.review_monthly_salary_labels import DIRECT, EXPERIMENTS, HYBRID, percent, sha
from utils.summarize_month_hour_hybrid import (
    BOOTSTRAP_REPEATS, KEY, QCOLS, ROOT, check_keys, normalized, pair_record, populations,
    read_table, score, validated_models, verify_vacancy_split,
)


PARENT = EXPERIMENTS / MONTH_LABEL_REVIEW
OUTPUT = EXPERIMENTS / MONTH_DESCRIPTION_REVIEW
DECISIONS = "review_decisions.json"
IDS = KEY[:2]
PERIODS = {"month", "hour", "day", "shift", "week", "rotation", "piece", "fixed_span", "unknown"}
KINDS = {"point", "range", "lower", "upper"}
MONTHLY_OUTCOMES = {"untouched", "monthly_updated", "monthly_confirmed", "pending"}


def read_frozen_inputs():
    passport_path = PARENT / "experiment.json"
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    sources = {passport_path: sha(passport_path)}
    for name in ("training_labels.csv", "rescored_oof.csv.gz", "split_vacancies.csv.gz"):
        path = PARENT / name
        if sha(path) != passport["artifacts_sha256"][name]:
            raise ValueError(f"Changed input: {path}")
        sources[path] = passport["artifacts_sha256"][name]
    summary = json.loads((ROOT / "Analytics/salary_month_assumption_20261203/summary.json").read_text(encoding="utf-8-sig"))
    snapshot = ROOT / summary["snapshot_path"]
    if sha(snapshot) != passport["data_snapshot_sha256"]:
        raise ValueError("The source descriptions do not match the saved experiment snapshot")
    sources[snapshot] = passport["data_snapshot_sha256"]

    labels = normalized(read_table(PARENT / "training_labels.csv"))
    labels["_vacancy_code"] = pd.factorize(pd.MultiIndex.from_frame(labels[IDS]))[0]
    frozen = normalized(read_table(PARENT / "rescored_oof.csv.gz"))
    verify_vacancy_split(PARENT, frozen)
    models = validated_models(labels, frozen)
    if len(labels) != 7447 or set(models) != {HYBRID, DIRECT} or any(not np.isfinite(v).all() for v in models.values()):
        raise ValueError("Both original predictors must cover all 7,447 original labels")
    ranking = labels.loc[labels.target_value.lt(10000), [*IDS, "vacancy", "group", "target_value", "confirmed"]].copy()
    ranking["ape"] = np.abs(models[HYBRID][ranking.index, 1] / ranking.target_value - 1)
    ranking = ranking.sort_values(["ape", *IDS], ascending=[False, True, True])
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    cards = pd.read_csv(snapshot, dtype=dict.fromkeys(IDS, str), keep_default_na=False,
                        usecols=[*IDS, "title", "city_resolved", "description", "salary_raw", "source_url"])
    ranking = ranking.merge(cards, on=IDS, validate="one_to_one")
    if len(ranking) != 151 or ranking.description.str.strip().eq("").any():
        raise ValueError("The review requires exactly 151 original descriptions")
    return labels, frozen, models, ranking, sources


def comparable_text(value):
    return "".join(re.findall(r"[\w₽%]+", normalize(value).casefold()))


def checked_rates(item, card):
    status, rates = item["status"], item["rates"]
    if status not in {"linked", "amount_only", "unresolved", "non_wage"} or bool(rates) != (status in {"linked", "amount_only"}):
        raise ValueError(f"Invalid review status at rank {card.rank}")
    description = comparable_text(card.description)
    quotes = [rate["evidence"] for rate in rates] or [item.get("unresolved_quote", "")]
    for quote in filter(None, quotes):
        snippets = [comparable_text(s) for s in re.split(r"\.{3}|…|\s+\|\s+", quote) if s.strip()]
        if not snippets or not all(snippet and snippet in description for snippet in snippets):
            raise ValueError(f"Evidence is not in the frozen description at rank {card.rank}: {quote!r}")
    for rate in rates:
        period, kind, low, high, tax = (rate[k] for k in ("period", "kind", "lower", "upper", "tax"))
        if period not in PERIODS or kind not in KINDS or tax not in {"net", "gross", "card_net", "unknown"}:
            raise ValueError(f"Invalid offer fields at rank {card.rank}: {rate}")
        if (period == "unknown") != (status == "amount_only"):
            raise ValueError(f"Period confidence and offer disagree at rank {card.rank}")
        amounts = [value for value in (low, high) if value is not None]
        has_bounds = {"point": len(amounts) == 2 and low == high,
                      "range": len(amounts) == 2 and low < high,
                      "lower": low is not None and high is None,
                      "upper": low is None and high is not None}
        if not has_bounds[kind] or any(not isinstance(value, (int, float)) or not 0 < value <= 10_000_000 for value in amounts):
            raise ValueError(f"Invalid offer amounts at rank {card.rank}: {rate}")
        if not rate["evidence"].strip():
            raise ValueError(f"Missing evidence at rank {card.rank}")
    return rates


def apply_decisions(labels, ranking, decisions):
    index = {row.rank: row for row in ranking.itertuples(index=False)}
    if sorted(item["rank"] for item in decisions) != sorted(index):
        raise ValueError("The review must cover all 151 ranks exactly once")
    revised = labels.set_index(IDS, drop=False).copy()
    revised["description_review"] = "untouched"
    audits, offers = [], []
    for item in sorted(decisions, key=lambda x: x["rank"]):
        card = index[item["rank"]]
        if not item["reason"].strip() or item["id"] != card.id:
            raise ValueError(f"The decision does not match rank {card.rank}")
        rates = checked_rates(item, card)
        key = (card.source, card.id)
        month = [rate for rate in rates if rate["period"] == "month" and rate["tax"] in {"net", "card_net"}
                 and rate["kind"] in {"point", "range"}]
        outcome, new_value, reason = "pending", card.target_value, item["reason"]
        if len(month) == 1:
            rate = month[0]
            new_value = (rate["lower"] + rate["upper"]) / 2
            old_bounds = revised.loc[key, ["published_lower_rub", "published_upper_rub"]].to_numpy(dtype=float)
            outcome = "monthly_confirmed" if np.array_equal(old_bounds, [rate["lower"], rate["upper"]]) else "monthly_updated"
            revised.loc[key, ["published_lower_rub", "published_upper_rub", "target_value"]] = (
                rate["lower"], rate["upper"], new_value)
            revised.loc[key, "confirmed"] = True
            revised.loc[key, "origin"] = "monthly_confirmed"
            revised.loc[key, "period_evidence"] = "description_review"
            revised.loc[key, "amount_provenance"] = "description_review"
            revised.loc[key, "quote_link"] = "description_review"
            revised.loc[key, "amount_or_tax_review"] = False
            revised.loc[key, "shape"] = "range" if rate["kind"] == "range" else "exact"
            revised.loc[key, "tax"] = "net"
        elif len(month) > 1:
            outcome, new_value = "monthly_scenarios", np.nan
        elif item["status"] == "linked":
            outcome, new_value = "other_target", np.nan
        elif item["status"] == "non_wage":
            outcome, new_value = "non_wage", np.nan
        revised.loc[key, "description_review"] = outcome

        parsed = urlparse(card.source_url)
        if parsed.scheme != "https" or parsed.hostname not in {"avito.ru", "www.avito.ru", "m.avito.ru"} or not parsed.path.endswith("_" + card.id):
            raise ValueError(f"Unexpected source link at rank {card.rank}")
        quotes = [rate["evidence"] for rate in rates] or [item.get("unresolved_quote", "")]
        audits.append({"rank": card.rank, "source": card.source, "id": card.id, "title": card.title,
                       "city": card.city_resolved, "source_url": card.source_url,
                       "original_card_salary": " ".join(card.salary_raw.split()), "old_label_rub": card.target_value,
                       "monthly_label_rub": new_value, "review_status": item["status"], "outcome": outcome,
                       "periods": ", ".join(dict.fromkeys(rate["period"] for rate in rates)),
                       "evidence": " / ".join(quote for quote in quotes if quote), "reason": reason})
        for scenario, rate in enumerate(rates, 1):
            period = "piecework" if rate["period"] == "piece" else rate["period"]
            tax = "net" if rate["tax"] == "card_net" else rate["tax"]
            offers.append({"source": card.source, "id": card.id, "rank": card.rank, "vacancy": card.vacancy,
                           "group": card.group, "scenario": scenario, "weight": 1 / len(rates), "period": period,
                           "kind": rate["kind"], "tax": tax, "tax_source": "card" if rate["tax"] == "card_net" else (
                               "unknown" if tax == "unknown" else "description"),
                           "lower_rub": rate["lower"], "upper_rub": rate["upper"],
                           "schedule": rate.get("schedule", ""), "basis": rate.get("basis", ""),
                           "description_quote": rate["evidence"]})
    return revised.reset_index(drop=True), pd.DataFrame(audits), pd.DataFrame(offers)


def comparison(labels, revised, models):
    keep = revised.description_review.isin(MONTHLY_OUTCOMES).to_numpy()
    ready = keep & revised.description_review.ne("pending").to_numpy()
    views = [("original", labels, np.ones(len(labels), dtype=bool)), ("same_ids_before", labels.loc[keep], keep),
             ("all", revised.loc[keep], keep), ("without_pending", revised.loc[ready], ready)]
    records, pairs = [], []
    with threadpool_limits(limits=2):
        for scope, rows, selected in views:
            counts = populations(rows)
            meta = {"track": "monthly", "metric_unit": "month", "scope": scope,
                    **{f"n_eligible_{key[2:]}": value for key, value in counts.items()}}
            for model, predictions in models.items():
                records.append({**meta, "model": model, **counts, "prediction_availability": 1.,
                                **score(rows, predictions[selected])})
            if scope in {"all", "without_pending"}:
                pairs.append({**meta, "candidate": HYBRID, "comparator": DIRECT,
                              **pair_record(rows, models[HYBRID][selected], models[DIRECT][selected], {}, BOOTSTRAP_REPEATS)})
    return revised.loc[keep], revised.loc[ready], pd.DataFrame(records), pd.DataFrame(pairs)


def text_cell(value):
    return " ".join(str(value).split()).replace("|", "\\|").replace("<", "&lt;")


def manual_report(audit):
    pending = audit.loc[audit.outcome.eq("pending")]
    lines = ["# Вакансии для ручной сверки", "",
             f"Осталось {len(pending)} вакансий. Номера взяты из рейтинга 151 карточки. Суммы и фрагменты описаний относятся к исходному снимку.", "",
             "Для каждой карточки достаточно уточнить сумму, единицу оплаты и, если указано, налоговую базу. При нескольких графиках укажите сумму для каждого. Если на сайте изменилась сумма, полезна короткая цитата с новым условием.", "",
             "| № | Вакансия | В поле зарплаты | Описание и вопрос для сверки |", "| ---: | --- | --- | --- |"]
    for row in pending.itertuples(index=False):
        title = text_cell(f"{row.title}, {row.city}").replace("[", "\\[").replace("]", "\\]")
        evidence = f"«{text_cell(row.evidence)}». " if row.evidence else ""
        lines.append(f"| {row.rank} | [{title}]({row.source_url}) | {text_cell(row.original_card_salary)} | "
                     f"{evidence}{text_cell(row.reason)} |")
    return "\n".join([*lines, ""])


def report(audit, offers, metrics, pairs):
    counts = Counter(audit.outcome)
    units = offers.loc[offers.period.ne("unknown")].groupby("period").id.nunique().sort_index()
    month = counts["monthly_updated"] + counts["monthly_confirmed"]
    head = pairs.loc[pairs.scope.eq("all")].iloc[0]
    cases = {"shift": "Смена", "day": "День", "hour": "Час", "week": "Неделя", "month": "Месяц",
             "rotation": "Вахта", "piecework": "Объём работ", "fixed_span": "Оговорённое число смен"}
    lines = ["# Проверка месячных меток по описаниям", "",
             f"Проверили все {len(audit)} карточки из рейтинга малых месячных меток по сохранённым описаниям. "
             f"У {month} вакансий подтверждена точечная месячная метка на руки. У {counts['monthly_updated']} из них уточнена сумма. "
             f"{counts['other_target']} карточек относятся к другим периодам, видам границ или налоговым базам. "
             f"У {counts['monthly_scenarios']} вакансии сумма за месяц зависит от выбора торговых точек. "
             f"{counts['non_wage']} карточка предлагает неденежное вознаграждение. {counts['pending']} требуют ручной сверки. "
             "Суммы и условия графика сохранены в сценариях с общим весом 1 на вакансию.", "",
             "Вакансия бетонщика 7948574835 обещает 313 000 ₽ за вахту и предлагает графики 60/30 и 90/30. "
             "Сумма сохранена за вахту с неизвестной налоговой базой.", "",
             "| Период из описания | Вакансий |", "| --- | ---: |"]
    lines.extend(f"| {cases[period]} | {count} |" for period, count in units.items())
    lines.extend(["", "У карточек с несколькими единицами одна вакансия может попасть в несколько строк таблицы.", "",
                  "| Разметка | Вакансий | Pinball гибрида, ₽/месяц | MAPE гибрида | MAPE прямого ансамбля |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    values = metrics.set_index(["scope", "model"])
    for scope, title in (("original", "До чтения описаний"), ("same_ids_before", "Те же оставшиеся ID до поправок"),
                         ("all", "Рабочая разметка после правок"), ("without_pending", "Срез без ожидающих сверки")):
        direct, hybrid = (values.loc[(scope, model)] for model in (DIRECT, HYBRID))
        lines.append(f"| {title} | {number(hybrid.n_vacancies, 0)} | {number(hybrid.pinball)} | "
                     f"{percent(hybrid.mape)} | {percent(direct.mape)} |")
    lines.extend(["", f"На рабочей разметке прямой ансамбль дал {number(head.comparator_pinball)} ₽/месяц pinball, гибрид — {number(head.pinball)}. Парный 95%-й интервал разницы лежит от {number(head.ci_low)} до {number(head.ci_high)} ₽/месяц.", "",
                  "Результаты рассчитаны на сохранённых отложенных прогнозах. Рабочий срез для сравнения сохраняет прежнюю сумму у спорных случаев. Метки таких вакансий вынесены из обучающего снимка в отдельный файл до ручной сверки.", "",
                  "[Ручная сверка](manual_review.md) · [Решения по всем 151 карточкам](audit.csv) · [Суммы и периоды из описаний](typed_offers.csv) · [Месячный обучающий снимок](training_labels.csv) · [Метки до ручной сверки](pending_monthly_labels.csv) · [Все метрики](metrics.csv)", ""])
    return "\n".join(lines)


def run(output, decisions_path):
    started, cpu_started = time.perf_counter(), time.process_time()
    original, frozen, models, ranking, sources = read_frozen_inputs()
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    revised, audit, offers = apply_decisions(original, ranking, decisions)
    labels, ready, metrics, pairs = comparison(original, revised, models)
    if not np.allclose(offers.groupby(IDS).weight.sum(), 1):
        raise ValueError("Payment scenarios must have total weight 1 per vacancy")
    rescored = frozen.rename(columns={"target_value": "target_before_description_review"}).merge(
        labels[[*KEY, "target_value", "description_review"]], on=KEY, validate="many_to_one")
    roles = read_table(PARENT / "split_vacancies.csv.gz").merge(labels[[*IDS, "description_review"]], on=IDS,
                                                               validate="many_to_one")
    if not rescored.columns.is_unique or len(roles) != 3 * len(labels) or len(rescored) != 2 * len(labels):
        raise ValueError("A corrected monthly label lost a fold or forecast")
    pending = labels.loc[labels.description_review.eq("pending")]
    tables = {"audit.csv": audit, "typed_offers.csv": offers, "training_labels.csv": ready.drop(columns="_vacancy_code"),
              "pending_monthly_labels.csv": pending.drop(columns="_vacancy_code"),
              "split_vacancies.csv.gz": roles, "rescored_oof.csv.gz": rescored,
              "metrics.csv": metrics, "paired_comparisons.csv": pairs}
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(output / name, index=False, lineterminator="\n", compression=compression)
    verify_vacancy_split(output, rescored)
    (output / DECISIONS).write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(report(audit, offers, metrics, pairs), encoding="utf-8")
    (output / "manual_review.md").write_text(manual_report(audit), encoding="utf-8")
    manifest = {"experiment_id": MONTH_DESCRIPTION_REVIEW, "experiment_kind": "description_label_review",
                "parent_experiment": MONTH_LABEL_REVIEW, "stage": "rescore_frozen_predictions_after_description_review",
                "review": dict(Counter(audit.outcome)), "monthly_support": len(labels), "training_support": len(ready),
                "input_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in sources.items()},
                "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started,
                "artifacts_sha256": {name: sha(output / name) for name in [*tables, DECISIONS, "README.md", "manual_review.md"]},
                "reproduce": "python -m utils.review_monthly_descriptions", "implementation_sha256": sha(Path(__file__))}
    (output / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"review": manifest["review"], "working_labels": len(labels), "training_labels": len(ready),
                      "typed_offers": len(offers)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--decisions", type=Path, default=OUTPUT / DECISIONS)
    args = parser.parse_args()
    run(args.output, args.decisions)
