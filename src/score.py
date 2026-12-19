"""Stepik exact-price Macro-F1. Only the Python standard library is needed."""

import argparse
import csv
import json

from data import VS
from validate import read_predictions


def section(y, pred):
    correct = extra = missed = wrong = 0
    for target, price in zip(y, pred, strict=True):
        if target == "NONE":
            if price != "NONE":
                extra += 1
        elif price == "NONE":
            missed += 1
        elif target == price:
            correct += 1
        else:
            wrong += 1
    # A wrong price contributes to both P and T, a true NONE to neither.
    p = correct + extra + wrong
    t = correct + missed + wrong
    return {
        "C": correct,
        "P": p,
        "T": t,
        "F1": 2 * correct / (p + t) if p + t else 0.0,
        "false_price": extra,
        "miss": missed,
        "wrong_price": wrong,
    }


def metric(y, pred, vertical, sel):
    groups = {v: ([], []) for v in VS}
    for target, price, v, use in zip(y, pred, vertical, sel, strict=True):
        if use:
            groups[v][0].append(target)
            groups[v][1].append(price)
    report = {v: section(*pair) for v, pair in groups.items()}
    report["macro"] = sum(report[v]["F1"] for v in VS) / len(VS)
    return report


def score_file(reference, predictions):
    with open(reference, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if not {"chat_id", "vertical", "target"}.issubset(reader.fieldnames or []):
            raise ValueError("reference requires chat_id, vertical and target")
        rows = list(reader)
    ids = [row["chat_id"] for row in rows]
    vertical = [row["vertical"] for row in rows]
    targets = [row["target"] for row in rows]
    if not all(ids) or not all(targets) or set(vertical) != set(VS):
        raise ValueError("expected non-empty IDs, labels and all four categories")
    answers = read_predictions(predictions, ids)
    report = metric(targets, (answers[i] for i in ids), vertical, [True] * len(ids))
    if any(report[v]["T"] == 0 for v in VS):
        raise ValueError("each category must have at least one labelled price")
    return report


def display(report):
    print("Category      C    P    T    extra  missed   wrong        F1")
    for v in VS:
        r = report[v]
        print(
            f"{v:10} {r['C']:4} {r['P']:4} {r['T']:4}"
            f" {r['false_price']:8} {r['miss']:7} {r['wrong_price']:7} {r['F1']:9.5f}"
        )
    print(f"Macro-F1 {report['macro']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="labelled val.csv")
    parser.add_argument("predictions", help="CSV with chat_id,target_price")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        report = score_file(args.reference, args.predictions)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        display(report)
