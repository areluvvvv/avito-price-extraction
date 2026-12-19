"""Validate the public Stepik CSV contract independently of model training."""

import csv
import json
from collections import Counter
from pathlib import Path


def check(answer=Path("answer.csv"), test=Path("test.csv")):
    with open(test, encoding="utf-8", newline="") as f:
        source = list(csv.DictReader(f))
    lookup = {r["chat_id"]: r for r in source}
    if len(lookup) != len(source):
        raise ValueError("duplicate test id")
    with open(answer, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("bad header")
        rows = list(reader)
    if any(len(r) != 2 for r in rows):
        raise ValueError("bad column count")
    if Counter(r[0] for r in rows) != Counter(lookup.keys()):
        raise ValueError("missing, extra or duplicate chat_id")
    counts = Counter()
    for cid, price in rows:
        if price == "NONE":
            continue
        if (
            not price.strip()
            or price != price.strip()
            or price.endswith("?")
            or price.upper() == "NONE"
        ):
            raise ValueError(f"bad output for {cid}")
        # A stronger invariant of this pipeline than the CSV format itself.
        if not any(
            not m["side"] and price in m["text"]
            for m in json.loads(lookup[cid]["payload"])
        ):
            raise ValueError(f"not an exact buyer span for {cid}")
        counts[lookup[cid]["vertical"]] += 1
    return {
        "rows": len(rows),
        "prices": sum(counts.values()),
        "NONE": len(rows) - sum(counts.values()),
        "by_vertical": dict(counts),
        "with_comma": sum("," in r[1] for r in rows),
    }


def write_checked(path, records, answers):
    path = Path(path)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["chat_id", "target_price"])
        w.writerows((r[0], s) for r, s in zip(records, answers, strict=True))
    stats = check(tmp)
    tmp.replace(path)
    return stats


if __name__ == "__main__":
    print(check())
