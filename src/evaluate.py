"""Measure exact match, choose a blend on train OOF, validate and export Stepik CSV."""

import csv
import json

import numpy as np

import calibrate
from data import OUT, VS, fingerprint, index_data, load
from decision import Pool
from validate import write_checked

MODES = ("point", "rank", "neural")


def section(y, pred):
    y = np.asarray(y, object)
    pred = np.asarray(pred, object)
    tp = int(((pred == y) & (y != "NONE")).sum())
    p = int((pred != "NONE").sum())
    t = int((y != "NONE").sum())
    return {
        "C": tp,
        "P": p,
        "T": t,
        "F1": 2 * tp / (p + t) if p + t else 0.0,
        "false_price": int(((y == "NONE") & (pred != "NONE")).sum()),
        "miss": int(((y != "NONE") & (pred == "NONE")).sum()),
        "wrong_price": int(((y != "NONE") & (pred != "NONE") & (y != pred)).sum()),
    }


def metric(y, pred, vertical, sel):
    report = {}
    for v in VS:
        a = (vertical == v) & sel
        report[v] = section(y[a], pred[a])
    report["macro"] = float(np.mean([r["F1"] for r in report.values()]))
    return report


def thresholds(y, top, prob, vertical, train):
    """Average over neighbouring cutoffs to avoid selecting isolated spikes."""
    grid = np.arange(0.15, 0.71, 0.01)
    hit = (y == top) & (y != "NONE")
    out = {}
    curves = []
    for v in VS:
        select = (vertical == v) & train
        positive = prob[select, None] >= grid
        pr = positive.sum(axis=0)
        t = (y[select] != "NONE").sum()
        c = (positive & hit[select, None]).sum(axis=0)
        curves.append(2 * c / (t + pr))
    curves = np.array(curves)
    smoothed = np.array(
        [np.convolve(row, np.ones(9) / 9, mode="valid") for row in curves]
    )
    for v, row in zip(VS, smoothed):
        obj = 0.88 * row + 0.12 * smoothed.mean(0)
        out[v] = round(float(grid[4 + np.argmax(obj)]), 2)
    return out, float(smoothed.max(1).mean())


def decide(top, prob, vertical, cut):
    return np.where(prob >= np.array([cut[v] for v in vertical]), top, "NONE")


def load_scores(mode, fold, owner, pool, digest, ks=range(5), use_rules=True):
    # A training row is scored by just the fold that held it out. Validation
    # and test are scored by every fold, and probabilities are averaged.
    scores = np.zeros(len(pool.labels))
    for k in ks:
        with np.load(OUT / f"{mode}_{k}.npz") as data:
            assert data["digest"].item() == digest, "candidate ordering changed"
            z = data["scores"]
        ok = (fold[owner] == k) | (fold[owner] < 0)
        assert np.array_equal(np.isfinite(z), ok)
        scores += pool.project(np.where(ok, z, -np.inf), mode, apply_rules=use_rules)
    scores[fold[pool.chats] < 0] /= len(ks)
    return scores


def blend(outputs, alpha):
    return alpha * outputs["neural"] + (1 - alpha) * 0.5 * (
        outputs["rank"] + outputs["point"]
    )


def fit_blend(outputs, pool, gold, vert, train):
    # Neural share is chosen by OOF scores. Average neighbouring contenders
    # within 0.002 of the optimum to avoid selecting a single noisy endpoint.
    results = {}
    for w in [0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        top, conf = pool.choose(blend(outputs, w))
        _, results[w] = thresholds(gold, top, conf, vert, train)
    best = max(results.values())
    alpha = round(
        float(np.mean([w for w, s in results.items() if s >= best - 0.002])), 3
    )
    return alpha, results


def bootstrap(y, a, b, vert, select):
    rng = np.random.default_rng(42)
    dist = np.zeros((2, 5000))
    for v in VS:
        sub = np.flatnonzero(select & (vert == v))
        ix = rng.integers(len(sub), size=(5000, len(sub)), dtype=np.int16)
        t = (y[sub] != "NONE")[ix].sum(1)
        for k, p in enumerate([a, b]):
            pos = p[sub] != "NONE"
            c = (pos & (y[sub] == p[sub]))[ix].sum(1)
            dist[k] += 0.5 * c / (pos[ix].sum(1) + t)
    return {
        "hybrid_95": np.quantile(dist[0], [0.025, 0.975]).tolist(),
        "delta_vs_trees_95": np.quantile(dist[0] - dist[1], [0.025, 0.975]).tolist(),
    }


def run(ks=range(5), save=True):
    records, fold = load()
    gold = np.array([r[3] for r in records], object)
    vert = np.array([r[1] for r in records])
    candidates, owner, names = index_data(records)
    digest = fingerprint(records, owner, names)
    pool = Pool(records, candidates, owner, names)
    train = np.isin(fold, ks)
    val = fold == -1
    test = fold == -2
    coverage = np.array(
        [r[3] in {x[-1] for x in cs} for r, cs in zip(records, candidates)]
    )
    out = {m: load_scores(m, fold, owner, pool, digest, ks) for m in MODES}
    alpha, curve = fit_blend(out, pool, gold, vert, train)
    print("OOF blend curve", curve, "chosen neural share", alpha, flush=True)
    stats = {
        "folds": list(ks),
        "neural_weight": alpha,
        "oof_smoothed_curve": curve,
        "sizes": {
            "train": int(train.sum()),
            "val": int(val.sum()),
            "test": int(test.sum()),
        },
        "coverage": {
            name: {
                "found": int((sel & coverage).sum()),
                "total": int((sel & (gold != "NONE")).sum()),
            }
            for name, sel in [("train", train), ("val", val)]
        },
    }
    out["trees"] = blend(out, 0.0)
    out["global"] = blend(out, alpha)
    out["calibrated"], stats["calibration"] = calibrate.fit(out, pool, gold, vert, fold)
    options = {}
    for share in [0.0, 0.25, 0.5, 0.75, 1.0]:
        s = (1 - share) * out["global"] + share * out["calibrated"]
        a, b = pool.choose(s)
        _, options[share] = thresholds(gold, a, b, vert, train)
    share = max(options, key=options.get)
    stats["calibrated_share"] = share
    stats["calibration_curve"] = options
    out["hybrid"] = (1 - share) * out["global"] + share * out["calibrated"]
    print("calibration", options, share)
    pred = {}
    for m in (*MODES, "trees", "global", "calibrated", "hybrid"):
        top, conf = pool.choose(out[m])
        cut, _ = thresholds(gold, top, conf, vert, train)
        preds = decide(top, conf, vert, cut)
        pred[m] = preds
        stats[m] = {
            "thresholds": cut,
            "train_oof": metric(gold, preds, vert, train),
            "val": metric(gold, preds, vert, val),
        }
        print(
            m,
            cut,
            "OOF %.5f, val %.5f"
            % (stats[m]["train_oof"]["macro"], stats[m]["val"]["macro"]),
            [round(stats[m]["val"][v]["F1"], 5) for v in VS],
            flush=True,
        )
    raw = {
        m: load_scores(m, fold, owner, pool, digest, ks, use_rules=False) for m in MODES
    }
    raw_top, raw_conf = pool.choose(
        (1 - share) * blend(raw, alpha)
        + share * calibrate.fit(raw, pool, gold, vert, fold)[0],
        apply_rules=False,
    )
    base = decide(raw_top, raw_conf, vert, stats["hybrid"]["thresholds"])
    stats["no_rules"] = {
        "train_oof": metric(gold, base, vert, train),
        "val": metric(gold, base, vert, val),
    }
    print(
        "without explicit offer/fee rules",
        stats["no_rules"]["train_oof"]["macro"],
        stats["no_rules"]["val"]["macro"],
    )
    stats["rule_changes"] = {
        label: int((sel & (base != pred["hybrid"])).sum())
        for sel, label in [(train, "oof"), (val, "val"), (test, "test")]
    }
    print("rule changes", stats["rule_changes"])
    if not save:
        return stats
    assert len(ks) == 5
    stats["uncertainty"] = bootstrap(gold, pred["hybrid"], pred["trees"], vert, val)
    stats["output"] = write_checked(
        "answer.csv",
        [r for r, f in zip(records, fold) if f == -2],
        pred["hybrid"][test],
    )
    print("saved answer.csv", stats["output"])
    with (OUT / "validation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "chat_id",
                "vertical",
                "target",
                "prediction",
                "best_candidate",
                "score",
                "covered",
                "before_rules",
            ]
        )
        for i in np.flatnonzero(val):
            writer.writerow(
                [
                    records[i][0],
                    vert[i],
                    gold[i],
                    pred["hybrid"][i],
                    top[i],
                    f"{conf[i]:.6f}",
                    int(coverage[i]),
                    base[i],
                ]
            )
    (OUT / "metrics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    run()
