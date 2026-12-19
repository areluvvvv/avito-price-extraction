"""Aggregate split, coverage and text diagnostics. Never export messages or IDs."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from candidates import clean, generate
from data import VS, check_folds, key, load, rows

ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
TAG = re.compile(r"<[^>]+>")
CYRILLIC = re.compile("[а-яё]", re.I)
LATIN = re.compile("[a-z]", re.I)


def exact(messages):
    return tuple((m["side"], m["text"]) for m in messages)


def counts(records):
    targets = defaultdict(set)
    by_vertical = {v: Counter() for v in VS}
    flags = Counter()
    for cid, v, messages, target in records:
        targets[cid].add(target)
        group = by_vertical[v]
        group["rows"] += 1
        text = " ".join(m["text"] for m in messages)
        visible = clean(text)
        flags["empty_message"] += any(not m["text"].strip() for m in messages)
        flags["escape"] += bool(ESCAPE.search(text))
        flags["markup"] += bool(TAG.search(text))
        flags["replacement_character"] += "�" in text
        flags["latin_without_cyrillic"] += bool(
            LATIN.search(visible) and not CYRILLIC.search(visible)
        )
        flags["no_letters"] += not (LATIN.search(visible) or CYRILLIC.search(visible))
        flags["no_buyer"] += not any(m["side"] is False for m in messages)
        candidates = generate(messages)
        group["with_candidates"] += bool(candidates)
        if target is not None and target != "NONE":
            group["prices"] += 1
            group["in_pool"] += any(c[-1] == target for c in candidates)
            group["in_buyer_text"] += any(
                not m["side"] and target in m["text"] for m in messages
            )
    return {
        "rows": len(records),
        "repeated_ids": len(records) - len(targets),
        "conflicting_ids": sum(len(ys) > 1 for ys in targets.values()),
        "repeated_dialogues": len(records) - len({exact(r[2]) for r in records}),
        "repeated_normalized": len(records) - len({key(r[2]) for r in records}),
        "flags": flags,
        "categories": by_vertical,
    }


def similar_rows(train, held_out):
    """High cosine on character 5-grams, a diagnostic independent of the model."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    def render(record):
        return "\n".join(
            ("S " if seller else "B ") + text for seller, text in key(record[2])
        )

    texts = [render(row) for row in train]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), dtype=np.float32)
    matrix = vectorizer.fit_transform(t for t in texts if len(t) >= 40)
    queries = [render(row) for row in held_out]
    above = []
    for offset in range(0, len(queries), 128):
        part = queries[offset : offset + 128]
        features = vectorizer.transform(part)
        best = (features @ matrix.T).max(axis=1).toarray().ravel()
        above.extend(len(text) >= 40 and sim >= 0.90 for text, sim in zip(part, best))
    return np.array(above, dtype=bool)


def overlap(train, other):
    stats = {}
    for name, transform in [
        ("id", lambda r: r[0]),
        ("exact", lambda r: exact(r[2])),
        ("normalized", lambda r: key(r[2])),
    ]:
        seen = {transform(r) for r in train}
        stats[name] = sum(transform(r) in seen for r in other)
    return stats


def token_lengths(records):
    # Reuse the encoder input before slicing into windows, including markers and roles.
    from neural import MAXLEN, Markup

    tokenizer = Markup()
    lengths = []
    for r in records:
        candidates = generate(r[2])
        if candidates:
            prefix, ids, _ = tokenizer.encode_dialogue(r, candidates)
            lengths.append(len(prefix) + len(ids) + 1)
    return {
        "candidate_chats": len(lengths),
        "quantiles": dict(
            zip(
                ["p50", "p90", "p95", "p99", "max"],
                np.percentile(lengths, [50, 90, 95, 99, 100], method="higher").tolist(),
            )
        ),
        "above_tiny_window": sum(x > MAXLEN for x in lengths),
    }


def count_candidate_overlap(records, test):
    keys = {key(r[2]) for r in records}
    return sum(bool(generate(r[2])) for r in test if key(r[2]) in keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", action="store_true", help="measure RuBERT-tiny2 input lengths"
    )
    parser.add_argument(
        "--predictions", type=Path, help="optionally rescore val without close matches"
    )
    args = parser.parse_args()
    raw = {s: list(rows(s)) for s in ("train", "val", "test")}
    records, folds = load()
    train = [r for r, f in zip(records, folds) if f >= 0]
    val = [r for r, f in zip(records, folds) if f == -1]
    near = similar_rows(train, val)
    report = {
        "raw": {part: counts(data) for part, data in raw.items()},
        "train_val": overlap(raw["train"], raw["val"]),
        "train_test": overlap(raw["train"], raw["test"]),
        "val_test": overlap(raw["val"], raw["test"]),
        "train_after_filter": len(train),
        "test_overlap_after_filter": overlap(train, raw["test"]),
        "overlap_with_candidates": {
            name: count_candidate_overlap(left, raw["test"])
            for name, left in [("train", train), ("val", val)]
        },
        "fold_sizes": check_folds(records, folds),
        "near_train_val_after_filter": int(near.sum()),
    }
    if args.tokens:
        report["tiny_tokens"] = {
            name: token_lengths([r for r, keep in zip(records, mask) if keep])
            for name, mask in [
                ("train", folds >= 0),
                ("val", folds == -1),
                ("test", folds == -2),
            ]
        }
    if args.predictions:
        from score import metric
        from validate import read_predictions

        ids, vertical, _, target = zip(*val)
        answers = read_predictions(args.predictions, ids)
        report["val_without_near"] = metric(
            target, [answers[cid] for cid in ids], vertical, ~near
        )
    out = Path("outputs/audit.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
