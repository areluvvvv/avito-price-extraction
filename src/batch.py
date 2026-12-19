import random

import numpy as np
import torch

BINS = (48, 80, 128, 192, 256, 384, 512)


def make_batches(items, docs, seed=None, budget=1536):
    rng = random.Random(seed)
    buckets = {b: [] for b in BINS}
    for i in items:
        ws = docs[i][0]
        size = max(map(len, ws))
        buckets[next(b for b in BINS if size <= b)].append(i)
    batches = []
    for b, indices in buckets.items():
        limit = min(32, max(1, budget // b))
        if seed is not None:
            rng.shuffle(indices)
        pack = []
        n = 0
        for i in indices:
            w = len(docs[i][0])
            if n + w > limit and pack:
                batches.append((b, pack))
                pack = []
                n = 0
            pack.append(i)
            n += w
        if pack:
            batches.append((b, pack))
    if seed is not None:
        rng.shuffle(batches)
    return batches


def collate(batch, docs, device):
    length, items = batch
    n_windows = sum(len(docs[i][0]) for i in items)
    ids = np.zeros((n_windows, length), np.int64)
    width = max(len(docs[i][1]) for i in items) + 1
    gather = np.zeros((len(items), width), np.int64)
    gold = np.zeros_like(gather, dtype=bool)
    valid = np.zeros_like(gold)
    valid[:, 0] = True
    positions = []
    indices = []
    features = []
    win = 0
    for row, i in enumerate(items):
        ws, entries, no = docs[i]
        gold[row, 0] = no
        for k, w in enumerate(ws):
            ids[win + k, : len(w)] = w
        for j, (k, start, end, index, correct, feat) in enumerate(entries, 1):
            base = (win + k) * length
            positions.append([base + start, base + end, base])
            indices.append(index)
            features.append(feat)
            gather[row, j] = len(positions)
            gold[row, j] = correct
            valid[row, j] = True
        win += len(ws)
    return [
        torch.as_tensor(arr, device=device)
        for arr in (
            ids,
            np.array(positions, np.int64),
            np.array(features, np.float32),
            gather,
            gold,
            valid,
        )
    ], indices
