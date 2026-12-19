"""Validate the submission and the stronger, local exact-buyer-span invariant."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_predictions(path, ids):
    """Align predictions by string IDs. Do not normalize price text before scoring."""
    expected = set(ids)
    if len(expected) != len(ids):
        raise ValueError("duplicate reference chat_id")
    answers = {}
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("expected chat_id,target_price")
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"line {reader.line_num}: expected two columns")
            cid, price = row
            if not cid or cid in answers:
                raise ValueError(f"line {reader.line_num}: empty or duplicate chat_id")
            if not price.strip():
                raise ValueError(f"line {reader.line_num}: empty target_price")
            answers[cid] = price
    if answers.keys() != expected:
        raise ValueError("missing or extra chat_id")
    return answers


def check(answer=Path("answer.csv"), test=Path("test.csv")):
    with open(test, encoding="utf-8", newline="") as file:
        source = list(csv.DictReader(file, strict=True))
    answers = read_predictions(answer, [r["chat_id"] for r in source])
    counts = Counter()
    for row in source:
        cid = row["chat_id"]
        price = answers[cid]
        if price == "NONE":
            continue
        if price != price.strip() or price.endswith("?") or price.upper() == "NONE":
            raise ValueError(f"bad output for {cid}")
        if not any(
            m["side"] is False and price in m["text"]
            for m in json.loads(row["payload"])
        ):
            raise ValueError(f"not an exact buyer span for {cid}")
        counts[row["vertical"]] += 1
    return {
        "rows": len(answers),
        "prices": sum(counts.values()),
        "NONE": len(answers) - sum(counts.values()),
        "by_vertical": dict(counts),
        "with_comma": sum("," in price for price in answers.values()),
    }


def write_checked(path, records, answers, *, test=Path("test.csv")):
    path = Path(path)
    tmp = path.with_suffix(".csv.tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["chat_id", "target_price"])
            writer.writerows((r[0], s) for r, s in zip(records, answers, strict=True))
        stats = check(tmp, test)
        tmp.replace(path)
        return stats
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path, nargs="?", default=Path("answer.csv"))
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.answer, args.test), ensure_ascii=False))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
