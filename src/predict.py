"""Rescore dialogues using trained models, without reading either labelled split."""

import os

# Load torch before the tree runtime on macOS and avoid competing OpenMP pools.
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import itertools
import json

import numpy as np
import torch
from catboost import CatBoostClassifier, CatBoostRanker

from data import OUT, index_data, rows
from decision import Pool
from evaluate import MODES, blend, decide
from trees import features, none_rows
from validate import write_checked

torch.set_num_threads(1)


def tree_logits(mode, k, X, owner):
    if mode == "point":
        m = CatBoostClassifier()
        m.load_model(str(OUT / f"point_{k}.cbm"))
        return m.predict(X, prediction_type="RawFormulaVal")
    m = CatBoostRanker()
    m.load_model(str(OUT / f"rank_{k}.cbm"))
    starts = np.unique(owner, return_index=True)[1]
    empty = none_rows(X, starts)
    z = m.predict(
        np.c_[np.vstack([X, empty]), np.r_[np.zeros(len(X)), np.ones(len(empty))]]
    )
    return z[: len(X)] - np.repeat(z[len(X) :], np.diff(np.r_[starts, len(X)]))


def scores(records, ks=range(5), device=None):
    """Output top candidate and its score for each component and the tuned blend."""
    from neural import Markup, PriceModel, infer

    device = device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    candidates, owner, names = index_data(records)
    if not len(names):
        return None
    pool = Pool(records, candidates, owner, names)
    X = np.asarray(
        [f for r, c in zip(records, candidates) for f in features(r[1], r[2], c)],
        dtype="f",
    )
    tok = Markup()
    offset = 0
    docs = {}
    for i, cs in enumerate(candidates):
        if cs:
            docs[i] = tok.pack(records[i], cs, offset)
        offset += len(cs)
    model = PriceModel(len(next(iter(docs.values()))[1][0][5]))
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    model.to(device)
    out = {m: np.zeros(len(pool.labels)) for m in MODES}
    for k in ks:
        state = torch.load(
            OUT / f"weights_{k}.pt", map_location="cpu", weights_only=True
        )
        if set(state) != expected:
            raise ValueError("incompatible encoder checkpoint")
        model.load_state_dict(state, strict=False)
        z = infer(model, docs, list(docs), device, len(owner))
        out["neural"] += pool.project(z, "neural") / len(ks)
        for m in ("point", "rank"):
            out[m] += pool.project(tree_logits(m, k, X, owner), m) / len(ks)
    return pool, out


def predict(records, params, ks=range(5), device=None):
    records = [
        (cid, v, [m for m, _ in itertools.groupby(ms)], None)
        for cid, v, ms, _ in records
    ]
    result = scores(records, ks, device)
    if result is None:
        return np.full(len(records), "NONE", dtype=object)
    pool, out = result
    import calibrate

    v = np.array([r[1] for r in records])
    share = params["calibrated_share"]
    top, conf = pool.choose(
        (1 - share) * blend(out, params["neural_weight"])
        + share * calibrate.apply(out, pool, v, params["calibration"])
    )
    return decide(
        top, conf, np.array([r[1] for r in records]), params["hybrid"]["thresholds"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="answer.csv")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    records = list(rows("test"))
    params = json.loads((OUT / "metrics.json").read_text())
    answers = predict(records, params, device=args.device)
    print(write_checked(args.output, records, answers))
