"""Compare open-bound training variants on the same held-out exact and closed quotes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import market_classifier as market
from market_corpus import TREES
import market_rules
from utils.salary_normalization import _parse_salary


VARIANTS = ("closed_only", "with_upper", "with_both")
PAIRS = (("closed_only", "with_upper"), ("with_upper", "with_both"), ("closed_only", "with_both"))
SIZES = dict(zip(VARIANTS, (7997, 10085, 19070)))


def salary_shapes(raw, december, closed):
    fields = market.KEY + ["salary_raw"]
    cards = market.read(raw, usecols=fields).merge(closed[market.KEY], on=market.KEY, validate="one_to_one")
    frozen = market.read(december, usecols=market.KEY + ["shape"])
    cards = cards.merge(frozen, on=market.KEY, how="left", validate="one_to_one")
    unknown = cards["shape"].isna()
    parsed = cards.loc[unknown, "salary_raw"].map(lambda value: _parse_salary(value)[0])
    cards.loc[unknown, "shape"] = parsed.map(lambda salary: salary["shape"] if salary else "")
    if len(cards) != len(closed) or not cards["shape"].isin(["exact", "range"]).all():
        raise ValueError("Test cards must have an audited exact sum or closed range")
    return cards[market.KEY + ["shape"]]


def load(args):
    inputs = {variant: market.read(getattr(args, variant)).set_index(market.KEY, verify_integrity=True)
              for variant in VARIANTS}
    frame = inputs["with_both"].copy()
    for variant, data in inputs.items():
        if len(data) != SIZES[variant] or not data.index.isin(frame.index).all():
            raise ValueError(f"Unexpected rows or counts for {variant}")
        fields = ["segment", "confirmed", *market_rules.FEATURES]
        pd.testing.assert_frame_equal(data[fields], frame.loc[data.index, fields], check_dtype=False)
        frame[variant] = frame.index.isin(data.index)
    if (frame.closed_only & ~frame.with_upper).any():
        raise ValueError("Training cohorts must be nested")
    if not frame.groupby("group").fold.nunique().eq(1).all():
        raise ValueError("An employer/template group spans held-out folds")
    frame[market_rules.CAT] = frame[market_rules.CAT].fillna("__MISSING__").astype(str)
    frame = frame.reset_index()
    shapes = salary_shapes(args.raw, args.december, frame[frame.closed_only])
    frame = frame.merge(shapes, on=market.KEY, how="left", validate="one_to_one")
    if frame.loc[frame.closed_only, "open_salary_shape"].notna().any():
        raise ValueError("An open offer leaked into the closed-only test cohort")
    return frame


def model(args):
    cb = market.catboost(TREES, market_rules.CAT)
    cb.set_params(thread_count=args.threads)
    return cb


def scopes(predictions, include_non_remote=False):
    yield "all", "all", predictions
    yield "confirmed_month", "all", predictions[predictions.confirmed]
    for shape, rows in predictions.groupby("shape"):
        yield f"shape_{shape}", "all", rows
    for segment, rows in predictions.groupby("segment"):
        yield "all", segment, rows
    if include_non_remote:
        yield "all", "non_remote", predictions.loc[predictions.segment.ne("remote")]
    for fold, rows in predictions.groupby("fold"):
        yield f"fold_{fold}", "all", rows


def report(predictions, variants=VARIANTS, include_non_remote=False):
    measures, matrices = [], []
    for scope, segment, sample in scopes(predictions, include_non_remote):
        for variant in variants:
            actual = sample.reference_status
            predicted = sample[variant]
            precision, recall, f1, support = precision_recall_fscore_support(
                actual, predicted, labels=market.CLASSES, zero_division=0,
            )
            key = dict(scope=scope, segment=segment, model=variant)
            measures.append(key | dict(n=len(sample), groups=sample.group.nunique(), macro_f1=float(f1.mean()),
                                       accuracy=accuracy_score(actual, predicted)) |
                            {f"{name}_{label}": values[i] for i, label in enumerate(market.CLASSES)
                             for name, values in [("precision", precision), ("recall", recall),
                                                  ("f1", f1), ("support", support)]})
            table = confusion_matrix(actual, predicted, labels=market.CLASSES)
            matrices.extend(key | dict(actual=label, predicted=predicted_label, n=table[i, j])
                            for i, label in enumerate(market.CLASSES)
                            for j, predicted_label in enumerate(market.CLASSES))
    return pd.DataFrame(measures), pd.DataFrame(matrices)


def bootstrap(predictions, variants=VARIANTS, pairs=PAIRS, include_non_remote=False):
    def macro(confusions):
        denominator = confusions.sum(axis=-2) + confusions.sum(axis=-1)
        correct = confusions.diagonal(axis1=-2, axis2=-1)
        each = np.divide(2 * correct, denominator, out=np.zeros_like(denominator, dtype=float),
                         where=denominator > 0)
        return each.mean(axis=-1)

    seed = np.random.default_rng(market.SEED)
    codes = {label: i for i, label in enumerate(market.CLASSES)}
    output = []
    for scope, segment, sample in scopes(predictions, include_non_remote):
        if scope.startswith("fold_"):
            continue
        indices, groups = pd.factorize(sample.group)
        actual = sample.reference_status.map(codes).to_numpy()
        blocks = np.zeros((len(groups), len(variants) * 9), dtype=np.int64)
        for i, variant in enumerate(variants):
            pred = sample[variant].map(codes).to_numpy()
            np.add.at(blocks, (indices, i * 9 + 3 * actual + pred), 1)
        observed = macro(blocks.sum(axis=0).reshape(len(variants), 3, 3))
        samples = []
        for _ in range(20):
            draw = seed.integers(0, len(groups), size=(100, len(groups)))
            samples.append(macro(blocks[draw].sum(axis=1).reshape(100, len(variants), 3, 3)))
        scores = np.concatenate(samples)
        for control, treatment in pairs:
            left, right = variants.index(control), variants.index(treatment)
            low, high = np.quantile(scores[:, right] - scores[:, left], [.025, .975])
            output.append(dict(scope=scope, segment=segment, n=len(sample), groups=len(groups),
                               control=control, variant=treatment, delta_pp=100 * (observed[right] - observed[left]),
                               ci_low_pp=100 * low, ci_high_pp=100 * high))
    return pd.DataFrame(output)


def train(args):
    frame = load(args)
    args.out.mkdir(parents=True, exist_ok=False)
    predictions, folds = [], []
    cols = market_rules.FEATURES
    for fold, held in frame.groupby("fold"):
        test = held[held.closed_only]
        dev = frame[frame.fold.ne(fold)].copy()
        if set(held.group).intersection(dev.group):
            raise ValueError(f"Employer leakage in fold {fold}")
        closed = dev[dev.closed_only]
        bands = market.reference_bands(closed)
        dev["target"] = market.derived_labels(dev, bands, True)
        scored = test[market.KEY + ["group", "segment", "fold", "shape", "confirmed", "monthly_net_rub"]].copy()
        scored["reference_status"] = market.derived_labels(test, bands, False)
        for variant in VARIANTS:
            sample = dev[dev[variant]]
            cb = model(args).fit(sample[cols], sample.target)
            scored[variant] = cb.predict(test[cols]).ravel()
            folds.append(dict(fold=int(fold), model=variant, train=len(sample), test=len(test)))
            print(f"Fold {fold}: {variant} {len(sample)} train, {len(test)} test", flush=True)
        predictions.append(scored)
    oof = pd.concat(predictions, ignore_index=True)
    if len(oof) != SIZES["closed_only"] or oof.duplicated(market.KEY).any():
        raise ValueError("Each exact/closed test quote must have one matched prediction set")
    metrics, confusion = report(oof)
    differences = bootstrap(oof)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    confusion.to_csv(args.out / "confusion.csv", index=False)
    differences.to_csv(args.out / "paired_differences.csv", index=False)
    oof.to_csv(args.out / "predictions_oof.csv.gz", index=False)
    pd.DataFrame(folds).to_csv(args.out / "folds.csv", index=False)
    print(metrics.loc[metrics.scope.eq("all"), ["segment", "model", "n", "macro_f1", "accuracy"]].to_string(index=False),
          flush=True)
    final_bands = market.reference_bands(frame[frame.closed_only])
    final_target = market.derived_labels(frame, final_bands, True)
    model(args).fit(frame[cols], final_target).save_model(str(args.out / "catboost-rules-open-bounds.cbm"))
    info = dict(rows=SIZES, reference="Closed/point development offers only; exclude own group for fitting labels.",
                open_shapes_used_as_features=False, seed=market.SEED, trees=TREES, threads=args.threads,
                features=cols, input_sha256={key: market.digest(getattr(args, key))
                                             for key in [*VARIANTS, "raw", "december"]})
    (args.out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*VARIANTS, "raw", "december", "out"):
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
