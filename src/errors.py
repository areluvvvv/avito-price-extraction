"""Reproduce the validation error breakdown without exporting any text or IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from candidates import generate
from data import rows
from evaluate import paired_intervals
from score import score_file
from validate import read_predictions


def error_kind(messages, target, prediction):
    if target == prediction:
        return None
    if target == "NONE":
        return "extra"
    if not any(not m["side"] and target in m["text"] for m in messages):
        return "target_absent_from_buyer"
    if target not in {c[-1] for c in generate(messages)}:
        return "missing_candidate"
    if prediction == "NONE":
        return "abstained"
    # String containment is only a proxy. "15" and "150" can be separate offers.
    if target in prediction or prediction in target:
        return "nested_strings"
    return "different_strings"


def compare(records, predictions, baseline):
    target = np.array([r[3] for r in records], dtype=object)
    vertical = np.array([r[1] for r in records])
    best = np.array([predictions[r[0]] for r in records], dtype=object)
    ref = np.array([baseline[r[0]] for r in records], dtype=object)
    intervals = paired_intervals(
        target, best, ref, vertical, np.ones(len(target), bool)
    )
    return {
        "changed": int((ref != best).sum()),
        "corrected": int(((best == target) & (ref != target)).sum()),
        "lost": int(((best != target) & (ref == target)).sum()),
        **intervals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("outputs/offers/validation.csv")
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path("outputs/joint/validation.csv")
    )
    args = parser.parse_args()
    records = list(rows("val"))
    ids = [row[0] for row in records]
    predictions = read_predictions(args.predictions, ids)
    baseline = read_predictions(args.baseline, ids)
    counts = Counter()
    for cid, _, messages, target in records:
        reason = error_kind(messages, target, predictions[cid])
        if reason is not None:
            counts[reason] += 1
    result = {
        "scores": score_file("val.csv", args.predictions),
        "error_sources": counts,
        "baseline_macro": score_file("val.csv", args.baseline)["macro"],
        "paired": compare(records, predictions, baseline),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
