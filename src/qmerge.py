"""Combine Qwen choices in the original and reversed order."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from common import read


def distribution(pairs):
    # Compare each option with NONE inside the same prompt before pooling views.
    obs = {}
    if not pairs:
        raise ValueError("Qwen returned no logits")
    for order, z in pairs:
        if (
            "NONE" not in order
            or len(order) != len(z)
            or len(set(order)) != len(order)
            or not np.isfinite(z).all()
        ):
            raise ValueError("Invalid Qwen choices or logits")
        zero = z[order.index("NONE")]
        for s, h in zip(order, z):
            if s != "NONE":
                obs.setdefault(s, []).append(h - zero)
    prob = softmax([0.0] + [np.mean(h) for h in obs.values()])
    return dict(zip(["NONE"] + list(obs), prob, strict=True))


def read_scores(data, path=Path("outputs/qscore.json")):
    digest, scores = json.loads(path.read_text())
    key, docs = read()
    if digest != key or len(docs) != len(data.records):
        raise ValueError("Qwen scores and candidate sets are from different runs")
    by_row = {}
    forward_only = {}
    used_ids = set()
    for i, (doc, record) in enumerate(zip(docs, data.records, strict=True)):
        cid, category, messages, _ = record
        if (
            doc["id"] != cid
            or doc["v"] != category
            or doc["f"] != data.fold[i]
            or doc["ms"] != messages
        ):
            raise ValueError("Qwen documents do not match the current split")
        if category != "Services" or data.fold[i] > 0 or not doc["cs"]:
            continue
        if cid not in scores:
            raise ValueError(
                "Missing Qwen predictions. Finish the evaluation before merging."
            )
        dist = distribution(scores[cid])
        if set(dist) != {"NONE"} | {c[-1] for c in doc["cs"]}:
            raise ValueError("Incomplete Qwen options")
        used_ids.add(cid)
        by_row[i] = dist
        forward_only[i] = distribution(
            [pair for pair in scores[cid] if pair[0][0] == "NONE"]
        )
    if used_ids != scores.keys():
        raise ValueError("Unexpected Qwen predictions outside the evaluation split")
    return by_row, forward_only


def variants(data, rubert_scores):
    """Treat Qwen as a selector, never as a free-text price generator."""
    distributions, forward_only = read_scores(data)
    pool = data.pool
    base = data.scores.copy()
    joint = rubert_scores.copy()
    confident = rubert_scores.copy()
    single_order = rubert_scores.copy()
    extra = {}
    for i, start, stop in zip(pool.present, pool.starts, pool.last, strict=True):
        if i not in distributions:
            continue
        dist = distributions[i]
        options = pool.labels[start:stop]
        first = forward_only[i]
        if max(first.values()) >= 0.8:
            raw = np.array([first.get(s, 0.0) for s in options])
            single_order[start:stop] = 0.7 * single_order[start:stop] + 0.3 * raw
        values = np.array([dist.get(s, 0.0) for s in options])
        base[start:stop] = 0.7 * base[start:stop] + 0.3 * values
        joint[start:stop] = 0.7 * joint[start:stop] + 0.3 * values
        alt = max(dist, key=dist.get)
        if dist[alt] >= 0.8:
            confident[start:stop] = joint[start:stop]
        if alt not in options and alt != "NONE" and dist[alt] > 0.90:
            extra[i] = alt
    predictions = {
        "qwen": data.choose(base),
        "joint_models": data.choose(joint),
        "confident": data.choose(confident),
    }
    expanded = predictions["joint_models"].copy()
    for i, alt in extra.items():
        if expanded[i] == "NONE" and any(
            not m["side"] and alt in m["text"] for m in data.records[i][2]
        ):
            expanded[i] = alt
    predictions["expanded"] = expanded
    return predictions, data.choose(single_order)
