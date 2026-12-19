"""Read the three original files without converting IDs or targets to numbers."""

import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

EMOJI = re.compile(r"\\uD[89AB][\da-f]{2}\\uD[C-F][\da-f]{2}", re.I)
MASK = re.compile(r"\\u[\da-f]{4}|<[A-Z_0-9-]+(?:#\d+)?>", re.I)


def rows(part):
    with open(part + ".csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            yield r["chat_id"], r["vertical"], json.loads(r["payload"]), r.get("target")


def key(ms):
    """Collapse consecutive duplicate messages, lowercase and normalize whitespace."""
    return tuple(
        (m["side"], " ".join(m["text"].lower().split()))
        for m, _ in itertools.groupby(ms)
    )


VS = ("Goods", "Realty", "Services", "Transport")
OUT = Path("runs")
OUT.mkdir(exist_ok=True)
SEED = 42


def load():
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
    assert (fold[:n] >= 0).all()
    assert len({(g, f) for g, f in zip(keys[: n + len(val)], fold)}) == len(
        set(keys[: n + len(val)])
    )
    return [
        (cid, v, [m for m, _ in itertools.groupby(ms)], y) for cid, v, ms, y in records
    ], fold


def index_data(records):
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
