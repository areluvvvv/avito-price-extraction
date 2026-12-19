"""Read the three original files without converting IDs or targets to numbers."""

import csv
import itertools
import json
import re
from pathlib import Path

EMOJI = re.compile(r"\\uD[89AB][\da-f]{2}\\uD[C-F][\da-f]{2}", re.I)
MASK = re.compile(r"\\u[\da-f]{4}|<[A-Z_0-9-]+(?:#\d+)?>", re.I)


def rows(part):
    with open(part + ".csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        required = {"chat_id", "vertical", "payload"}
        if part != "test":
            required.add("target")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{part}.csv: missing columns {sorted(missing)}")
        for n, r in enumerate(reader, 2):
            if None in r or any(not r[k] for k in required) or r["vertical"] not in VS:
                raise ValueError(f"{part}.csv: invalid row {n}")
            messages = json.loads(r["payload"])
            if not isinstance(messages, list) or not all(
                isinstance(m, dict)
                and isinstance(m.get("text"), str)
                and isinstance(m.get("side"), bool)
                for m in messages
            ):
                raise ValueError(f"{part}.csv: invalid payload at row {n}")
            yield (
                r["chat_id"],
                r["vertical"],
                messages,
                r.get("target") if part != "test" else None,
            )


def key(ms):
    """Collapse consecutive duplicate messages, lowercase and normalize whitespace."""
    return tuple(
        (m["side"], " ".join(m["text"].lower().split()))
        for m, _ in itertools.groupby(ms)
    )


VS = ("Goods", "Realty", "Services", "Transport")
OUT = Path("runs")
SEED = 42


def check_folds(records, folds):
    by_key, by_id = {}, {}
    for row, fold in zip(records, folds, strict=True):
        if fold == -2:
            continue
        for groups, value in [(by_key, key(row[2])), (by_id, row[0])]:
            if groups.setdefault(value, fold) != fold:
                raise ValueError("the same dialogue or ID crosses folds or validation")
    return {str(k): int((folds == k).sum()) for k in range(5)}


def load():
    """Split by normalized chat, dropping train overlaps with val. Val is -1, test is -2."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    val = list(rows("val"))
    banned = {key(x[2]) for x in val}
    train = [x for x in rows("train") if key(x[2]) not in banned]
    test = list(rows("test"))
    records = train + val + test
    group = {}
    keys = [group.setdefault(key(ms), len(group)) for _, _, ms, _ in records]
    n = len(train)
    fold = np.full(len(records), -2, dtype=int)
    fold[n : n + len(val)] = -1
    strat = [v + ("-" if y == "NONE" else "+") for _, v, _, y in train]
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, j) in enumerate(sg.split(np.zeros(n), strat, keys[:n])):
        fold[j] = k
    if not (fold[:n] >= 0).all():
        raise ValueError("Unassigned training rows")
    check_folds(records, fold)
    return [
        (cid, v, [m for m, _ in itertools.groupby(ms)], y) for cid, v, ms, y in records
    ], fold


def index_data(records):
    import numpy as np

    from candidates import generate

    candidates = [generate(r[2]) for r in records]
    owner = np.repeat(np.arange(len(records)), list(map(len, candidates)))
    names = np.array([c[-1] for spans in candidates for c in spans], object)
    return candidates, owner, names


def fingerprint(records, owner, names):
    import hashlib

    h = hashlib.sha256()
    for cid, v, _, _ in records:
        h.update((cid + ":" + v + "\n").encode())
    h.update(owner.astype("<i8").tobytes())
    for s in names:
        h.update((s + "\0").encode())
    return h.hexdigest()
