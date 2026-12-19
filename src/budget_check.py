"""Measure cheap alternatives without tuning on validation or changing answer.csv."""

import json
from pathlib import Path

import numpy as np

from base_scores import load_base
from evaluate import decide
from score import metric
from validate import read_predictions, write_checked


def main():
    data = load_base()
    rec, f, cs = data.records, data.fold, data.candidates
    pool, v, y = data.pool, data.vertical, data.target
    cut, base = data.thresholds, data.scores

    def run(z):
        t, c = pool.choose(z)
        return decide(t, c, v, cut), c

    ref, conf = run(base)
    ans = read_predictions("answer.csv", [r[0] for r, k in zip(rec, f) if k == -2])
    assert all(ans[rec[i][0]] == ref[i] for i in np.where(f == -2)[0])
    with np.load("context12/fold0.npz") as fold0:
        assert fold0["digest"].item() == data.digest
        full = pool.project(np.nan_to_num(fold0["scores"], nan=-np.inf), "rank")
    new, _ = run(0.7 * base + 0.3 * full)

    cheap = np.where(v == "Services", ref, new)
    print(
        write_checked(
            "answer_budget.csv", [r for r, g in zip(rec, f) if g == -2], cheap[f == -2]
        )
    )
    votes = np.array(
        [run(p)[0] for p in data.components.values()] + [ref, run(full)[0]]
    )
    eligible = np.array([bool(c) for c in cs]) & (v == "Services")
    disagreement = (votes != ref).any(axis=0)
    near = np.abs(conf - cut["Services"]) <= 0.15
    focus = eligible & (disagreement | near)
    out = {}
    for k, label in [(0, "fold0"), (-1, "val"), (-2, "test")]:
        m = f == k
        r = {
            "candidates": int((eligible & m).sum()),
            "disagree": int((eligible & m & disagreement).sum()),
            "focus": int((focus & m).sum()),
            "changes": int(((new != ref) & m).sum()),
        }
        r["budget_changes"] = int(((cheap != ref) & m).sum())
        if k != -2:
            r["budget"] = metric(y, cheap, v, m)
            r["ref"] = metric(y, ref, v, m)
            r["mix"] = metric(y, new, v, m)
            err = (ref != y) & (v == "Services") & m
            r["errors"] = int(err.sum())
            r["caught"] = int((err & focus).sum())
            r["fixable"] = sum(
                y[i] == "NONE" or any(c[-1] == y[i] for c in cs[i])
                for i in np.where(err & focus)[0]
            )
        out[label] = r
        print(label, r)
    Path("budget_metrics.json").write_text(json.dumps(out, indent=2))
    Path("budget_queue.json").write_text(
        json.dumps(
            {
                label: [rec[i][0] for i in np.where(focus & (f == k))[0]]
                for k, label in [(0, "fold0"), (-1, "val"), (-2, "test")]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
