"""Project model logits onto unique answer strings within each dialogue."""

import re

import numpy as np
from scipy.special import expit

from decision import rules


class Pool:
    def __init__(self, records, candidates, owner, names):
        self.n = len(records)
        self.owner = owner
        self.names = names
        self.uid = np.zeros(len(owner), dtype=np.int64)
        self.legal = np.ones(len(owner), dtype=bool)
        self.changes = []
        self.budgets = []
        self.extensions = {}
        keys = {}
        offset = 0
        for i, (_, v, ms, _) in enumerate(records):
            cs = candidates[i]
            if not cs:
                continue
            legal, changes, budgets = rules(ms, cs, v)
            self.legal[offset : offset + len(cs)] = legal
            for j, c in enumerate(cs):
                if re.fullmatch(r"\d{4}", c[-1]):
                    m = ms[c[0]]["text"]
                    suffix = re.match(
                        r"[ \xa0]000(?!\d)(?:\s*(?:₽|рублей|руб|р)(?![а-я]))?",
                        m[c[2] :],
                        re.I,
                    )
                    if suffix:
                        self.extensions[i, c[-1]] = m[c[1] : c[2] + suffix.end()]
                self.uid[offset + j] = keys.setdefault((i, c[-1]), len(keys))
            for j, ks in changes:
                src = self.uid[offset + j]
                dest = sorted(set(self.uid[offset + k] for k in ks) - {src})
                if dest:
                    self.changes.append((src, dest))
            for winners in budgets:
                self.budgets.append((i, [self.uid[offset + j] for j in winners]))
            offset += len(cs)
        self.labels = np.array([k[1] for k in keys], object)
        self.chats = np.array([k[0] for k in keys], dtype=np.int64)
        if not len(self.chats):
            self.starts = self.last = self.present = self.chats
            return
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.chats)) + 1]
        self.last = np.r_[self.starts[1:], len(self.labels)]
        self.present = self.chats[self.starts]

    def project(self, z, mode, apply_rules=True):
        if mode == "point":
            prob = expit(z)
        else:
            exp = np.exp(np.clip(z.astype(float), -40, 40))
            denom = 1 + np.bincount(self.owner, weights=exp, minlength=self.n)
            prob = exp / denom[self.owner]
        if apply_rules:
            prob = np.where(self.legal, prob, 0.0)
        scores = np.zeros(len(self.labels))
        if mode == "point":
            np.maximum.at(scores, self.uid, prob)
        else:
            np.add.at(scores, self.uid, prob)
        return scores

    def choose(self, scores, apply_rules=True):
        scores = scores.copy()
        if apply_rules:
            for src, dest in self.changes:
                dst = dest[np.argmax(scores[dest])]
                # Demand a non-trivial signal for the second offer before moving
                # confidence from the lower amount. Alternative spellings compete.
                if scores[src] > scores[dst] and scores[dst] >= 0.055:
                    scores[src], scores[dst] = scores[dst], scores[src]
        top = np.full(self.n, "NONE", object)
        prob = np.zeros(self.n)
        if not len(self.starts):
            return top, prob
        best = np.maximum.reduceat(scores, self.starts)
        choices = np.where(
            scores
            == best[
                np.searchsorted(self.starts, np.arange(len(scores)), side="right") - 1
            ],
            np.arange(len(scores)),
            len(scores),
        )
        ix = np.minimum.reduceat(choices, self.starts)
        top[self.present] = self.labels[ix]
        prob[self.present] = best
        # Recover an explicit monetary budget if model scores are too diffuse.
        # Do not displace a strong separate bid.
        for i, options in self.budgets if apply_rules else []:
            if prob[i] < 0.5:
                top[i] = self.labels[options[np.argmax(scores[options])]]
                prob[i] = 1.0
        if apply_rules:
            for (i, key), expanded in self.extensions.items():
                if top[i] == key:
                    top[i] = expanded
        return top, prob
