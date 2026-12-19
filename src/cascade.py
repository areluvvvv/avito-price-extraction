"""Cross-fit a price detector, amount selector and exact-text resolver on OOF predictions."""

import json
import math
import re
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from amounts import comparable, numeric_features
from base_scores import BaseScores, load_base
from data import VS
from evaluate import decide, thresholds
from role_filter import intent, reason
from score import metric
from validate import write_checked


def build_features(inputs: BaseScores):
    """Build one row per distinct answer and one row per chat with candidates."""
    pool, rec, cs = inputs.pool, inputs.records, inputs.candidates
    v, x, base = inputs.vertical, inputs.components, inputs.scores
    labels = pool.labels
    sources = np.column_stack(list(x.values()))
    features = []
    doc_features = []
    groups = []
    cluster_ids = {}
    for i, a, b in zip(pool.present, pool.starts, pool.last):
        ms = rec[i][2]
        items = cs[i]
        vertical = v[i]
        data = sources[a:b]
        z = base[a:b]
        nums = list(numeric_features(items, ms))
        idx = {}
        for j, item in enumerate(items):
            idx.setdefault(item[-1], []).append(j)
        prices = [comparable(s, "") for s in labels[a:b]]
        anchors = [n for n, p in zip(prices, z) if p > 0.04 and n >= 1000]

        def normalize(n):
            if not n or n >= 1000:
                return n
            scales = [
                (abs(math.log(n * scale / m)), scale)
                for m in anchors
                for scale in (1000, 1000000)
            ]
            if scales and min(scales)[0] < 0.46:
                return n * min(scales)[1]
            return n

        values = np.array([normalize(n) for n in prices])
        top = int(z.argmax())
        maximum = data.max(0)
        common = (
            [vertical == s for s in VS]
            + [
                len(ms),
                b - a,
                z.max(),
                z.sum(),
                np.sum(z > 0.07),
                len(set(data.argmax(0))),
            ]
            + list(maximum)
            + list(data.sum(0))
        )
        block = []
        for j, s in enumerate(labels[a:b]):
            h = idx[s][-1]
            m, left, right, *_ = items[h]
            text = ms[m]["text"]
            prev = next((msg["text"] for msg in reversed(ms[:m]) if msg["side"]), "")
            tag = reason(text[:left], text[right:], s, prev, vertical)
            flags = [
                tag == k
                for k in (
                    "refusal",
                    "history",
                    "fee",
                    "unit",
                    "other",
                    "clarify",
                    "echo",
                )
            ]
            key = re.sub(r"\D", "", s) or s
            groups.append(cluster_ids.setdefault((i, key), len(cluster_ids)))
            same = np.array([(re.sub(r"\D", "", p) or p) == key for p in labels[a:b]])
            feats = (
                common
                + list(data[j])
                + list(maximum - data[j])
                + list(data[same].sum(0))
                + [
                    z[j],
                    z[j] - z.max(),
                    sum(data[j] == maximum),
                    z[same].sum(),
                    same.sum(),
                    len(idx[s]),
                    j == top,
                    values[j] != prices[j],
                    values[j] > values[top],
                    values[j] == values[top],
                    max(z[values > values[j]], default=0),
                    max(z[values < values[j]], default=0),
                    s in prev,
                    "?" in text[right : right + 8],
                    intent(ms, items, s),
                    bool(tag),
                ]
                + flags
                + nums[h]
            )
            block.append(feats)
        features.extend(block)
        doc_features.append(
            block[top] + list(np.max(np.asarray(block)[:, -42:], axis=0))
        )
    X = np.asarray(features, "f")
    D = np.asarray(doc_features, "f")
    g = np.asarray(groups)
    if not np.isfinite(X).all() or not np.isfinite(D).all():
        raise ValueError("Non-finite cascade features")
    return X, D, g


def fit(out, f, name, Z, parents, target, cantrain, hard):
    pred = np.full(len(Z), np.nan)
    for k in range(5):
        tr = (f[parents] >= 0) & (f[parents] != k) & cantrain
        ev = f[parents] == k
        # Test/validation predictions are averaged over all outer folds below.
        ev |= f[parents] < 0
        model = CatBoostClassifier(
            iterations=210,
            learning_rate=0.07,
            depth=5,
            l2_leaf_reg=6,
            random_seed=902 + k,
            allow_writing_files=False,
            verbose=False,
            thread_count=2,
        )
        weights = np.where(hard[tr], 1.6, 1.0)
        model.fit(Z[tr], target[tr].astype(int), sample_weight=weights)
        p = model.predict_proba(Z[ev])[:, 1]
        pred[ev] = np.where(f[parents[ev]] < 0, np.nan_to_num(pred[ev]) + p / 5, p)
        model.save_model(str(out / f"{name}_{k}.cbm"))
        print(name, k, int(tr.sum()), int((hard & tr).sum()), flush=True)
    assert np.isfinite(pred).all()
    return pred


def merge_scores(pool, g, det, sel, bound):
    """Split mass between competing boundaries, then scale by P(price present)."""
    score = np.zeros(len(sel))
    for j, (a, b) in enumerate(zip(pool.starts, pool.last)):
        weights = sel[a:b].copy()
        for gid in np.unique(g[a:b]):
            ix = g[a:b] == gid
            if ix.sum() < 2:
                continue
            w = bound[a:b][ix]
            weights[ix] = 0.5 * weights[ix] + 0.5 * weights[ix].sum() * w / max(
                1e-8, w.sum()
            )
        score[a:b] = det[j] * weights / max(1e-8, weights.sum())
    return score


def main():
    inputs = load_base()
    pool, rec, f = inputs.pool, inputs.records, inputs.fold
    y, v, base = inputs.target, inputs.vertical, inputs.scores
    cut, ref = inputs.thresholds, inputs.prediction
    owner, labels = pool.chats, pool.labels
    out = Path("outputs/cascade")
    out.mkdir(parents=True, exist_ok=True)
    X, D, g = build_features(inputs)
    gold = labels == y[owner]
    hits = np.bincount(owner, weights=gold, minlength=len(rec)) > 0
    inside = np.bincount(g, weights=gold)[g] > 0
    multiple = np.bincount(g)[g] > 1
    print("features", X.shape, D.shape)

    present = pool.present
    det = fit(
        out,
        f,
        "detect",
        D,
        present,
        y[present] != "NONE",
        np.ones(len(D), bool),
        (ref[present] != "NONE") & (y[present] == "NONE"),
    )
    sel = fit(out, f, "select", X, owner, gold, hits[owner], (~gold) & (base > 0.15))
    bound = fit(
        out, f, "boundary", X, owner, gold, inside & multiple, (~gold) & (base > 0.15)
    )
    score = merge_scores(pool, g, det, sel, bound)
    np.savez_compressed(
        out / "scores.npz",
        score=score,
        det=det,
        sel=sel,
        bound=bound,
        digest=inputs.digest,
    )
    report = {}
    for name, prob in [
        ("reference", base),
        ("cascade", score),
        ("blend", 0.65 * base + 0.35 * score),
        (
            "boundary",
            np.where(
                multiple,
                0.7 * base + 0.3 * bound * np.bincount(g, weights=base)[g],
                base,
            ),
        ),
    ]:
        top, conf = pool.choose(prob)
        cuts = cut if name == "reference" else thresholds(y, top, conf, v, f >= 0)[0]
        pred = decide(top, conf, v, cuts)
        report[name] = {
            "thresholds": cuts,
            "oof": metric(y, pred, v, f >= 0),
            "val": metric(y, pred, v, f == -1),
        }
        print(
            name,
            [
                (
                    k,
                    round(report[name][k]["macro"], 5),
                    round(report[name][k]["Services"]["F1"], 5),
                )
                for k in ("oof", "val")
            ],
        )
        write_checked(
            out / (name + ".csv"),
            [right for right, q in zip(rec, f) if q == -2],
            pred[f == -2],
        )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
