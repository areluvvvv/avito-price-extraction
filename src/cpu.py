"""Reproduce the two CatBoost components without PyTorch, MLX or pretrained weights."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from data import index_data, rows
from evaluate import decide, load_scores, thresholds
from pool import Pool
from score import metric
from trees import feature_matrix, train_trees, tree_logits
from validate import write_checked


def train(out):
    records, fold, candidates, owner, names, digest = train_trees(out)
    pool = Pool(records, candidates, owner, names)
    vertical = np.array([r[1] for r in records])
    target = np.array([r[3] for r in records], object)
    scores = [
        load_scores(mode, fold, owner, pool, digest, directory=out)
        for mode in ("point", "rank")
    ]
    top, prob = pool.choose((scores[0] + scores[1]) / 2)
    cut, _ = thresholds(target, top, prob, vertical, fold >= 0)
    pred = decide(top, prob, vertical, cut)
    stats = {
        "thresholds": cut,
        "train_oof": metric(target, pred, vertical, fold >= 0),
        "val": metric(target, pred, vertical, fold == -1),
    }
    for part, split, filename in [
        ("val", -1, "validation.csv"),
        ("test", -2, "answer.csv"),
    ]:
        split_rows = [r for r, k in zip(records, fold, strict=True) if k == split]
        write_checked(
            out / filename, split_rows, pred[fold == split], test=part + ".csv"
        )
    (out / "metrics.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CatBoost · val Macro-F1 {stats['val']['macro']:.5f}")


def predict(out):
    """Read only test.csv, saved trees and thresholds. Include I/O in batch timing."""
    start = perf_counter()
    cut = json.loads((out / "metrics.json").read_text())["thresholds"]
    records = [
        (cid, v, [m for m, _ in itertools.groupby(ms)], None)
        for cid, v, ms, _ in rows("test")
    ]
    candidates, owner, names = index_data(records)
    prices = np.full(len(records), "NONE", dtype=object)
    if len(names):
        pool = Pool(records, candidates, owner, names)
        X = feature_matrix(records, candidates)
        scores = np.zeros(len(pool.labels))
        for mode in ("point", "rank"):
            for k in range(5):
                logits = tree_logits(mode, k, X, owner, out)
                scores += pool.project(logits.astype("f"), mode) / 10
        prices = decide(*pool.choose(scores), [r[1] for r in records], cut)
    write_checked(out / "predictions.csv", records, prices)
    return perf_counter() - start, len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predict", action="store_true", help="use saved trees on test.csv"
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="time repeated prediction batches"
    )
    args = parser.parse_args()
    out = Path("outputs/cpu")
    if args.repeats < 1 or (not args.predict and args.repeats != 1):
        parser.error("--repeats requires --predict and a positive count")
    if not args.predict:
        train(out)
        return
    times = []
    for _ in range(args.repeats):
        elapsed, count = predict(out)
        times.append(elapsed)
    print(
        json.dumps(
            {"chats": count, "batch_seconds": times, "median_seconds": median(times)}
        )
    )


if __name__ == "__main__":
    main()
