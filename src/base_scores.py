"""Reconstruct the calibrated base scores from the five out-of-fold runs."""

import json
from dataclasses import dataclass

import numpy as np

import calibrate
from data import OUT, fingerprint, index_data, load
from evaluate import MODES, blend, decide, load_scores
from pool import Pool


@dataclass
class BaseScores:
    records: list
    fold: np.ndarray
    candidates: list
    digest: str
    pool: Pool
    vertical: np.ndarray
    target: np.ndarray
    components: dict[str, np.ndarray]
    thresholds: dict[str, float]
    scores: np.ndarray
    prediction: np.ndarray

    def choose(self, scores):
        return decide(*self.pool.choose(scores), self.vertical, self.thresholds)


def load_base():
    records, fold = load()
    candidates, owner, names = index_data(records)
    digest = fingerprint(records, owner, names)
    pool = Pool(records, candidates, owner, names)
    vertical = np.array([r[1] for r in records])
    target = np.array([r[3] for r in records], object)
    components = {m: load_scores(m, fold, owner, pool, digest) for m in MODES}
    params = json.loads((OUT / "metrics.json").read_text())
    weight = params["calibrated_share"]
    thresholds = params["hybrid"]["thresholds"]
    calibrated, _ = calibrate.fit(components, pool, target, vertical, fold)
    scores = (1 - weight) * blend(
        components, params["neural_weight"]
    ) + weight * calibrated
    prediction = decide(*pool.choose(scores), vertical, thresholds)
    return BaseScores(
        records,
        fold,
        candidates,
        digest,
        pool,
        vertical,
        target,
        components,
        thresholds,
        scores,
        prediction,
    )
