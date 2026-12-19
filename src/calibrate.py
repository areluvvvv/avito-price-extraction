"""Logistic calibration of the three exact-string scores within each vertical."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def matrix(outputs):
    return logit(
        np.clip(
            np.column_stack([outputs[k] for k in ("point", "rank", "neural")]),
            1e-5,
            1 - 1e-5,
        )
    )


def fit(outputs, pool, gold, vert, fold):
    x = matrix(outputs)
    groups = vert[pool.chats]
    y = pool.labels == gold[pool.chats]
    f = fold[pool.chats]
    scores = np.zeros(len(y))
    params = {}
    for v in np.unique(groups):
        sub = groups == v
        for k in [-1, 0, 1, 2, 3, 4]:
            tr = sub & (f >= 0) & (f != k)
            te = sub & ((f < 0) if k == -1 else (f == k))
            if not np.isfinite(x).all():
                raise ValueError("Non-finite logit")
            # Apple Accelerate may raise floating-point flags in BLAS matmul.
            # Verify its probabilities against independent elementwise evaluation.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                model = LogisticRegression(C=0.2, max_iter=300).fit(x[tr], y[tr])
                reference = model.predict_proba(x[te])[:, 1]
            scores[te] = expit((x[te] * model.coef_[0]).sum(1) + model.intercept_[0])
            if not np.isfinite(scores[te]).all() or not np.allclose(
                reference, scores[te], rtol=1e-10, atol=1e-12
            ):
                raise ArithmeticError("Calibration mismatch")
            if k == -1:
                params[v] = [float(model.intercept_[0]), *model.coef_[0].tolist()]
    scores[np.max(x, axis=1) < -11] = 0.0
    return scores, params


def apply(outputs, pool, vert, params):
    x = matrix(outputs)
    co = np.array([params[v] for v in vert[pool.chats]])
    result = expit((co[:, 1:] * x).sum(1) + co[:, 0])
    result[np.max(x, axis=1) < -11] = 0.0
    return result
