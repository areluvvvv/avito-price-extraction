import numpy as np
from scipy.special import softmax


def distribution(pairs):
    # Compare each option with NONE inside the same prompt before pooling views.
    obs = {}
    for order, z in pairs:
        assert (
            len(order) == len(z)
            and len(set(order)) == len(order)
            and np.isfinite(z).all()
        )
        zero = z[order.index("NONE")]
        for s, h in zip(order, z):
            if s != "NONE":
                obs.setdefault(s, []).append(h - zero)
    prob = softmax([0.0] + [np.mean(h) for h in obs.values()])
    return dict(zip(["NONE"] + list(obs), prob))
