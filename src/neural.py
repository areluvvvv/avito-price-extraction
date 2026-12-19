"""RuBERT joint dialogue / candidate cross-encoder with exact-string marginal loss."""

import argparse
import math
import random
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, logging

from amounts import numeric_features
from candidates import clean
from data import OUT, VS, fingerprint, index_data, load

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
CATEGORIES = dict(zip(VS, ["товары", "недвижимость", "услуги", "транспорт"]))
MAXLEN = 192
BINS = (32, 64, 96, 128, 160, 192)
logging.set_verbosity_error()
logging.disable_progress_bar()


class Markup:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.cls = self.tokenizer.cls_token_id
        self.sep = self.tokenizer.sep_token_id
        self.mark = self.tokens("«")
        self.end = self.tokens("»")
        self.roles = [self.tokens("Покупатель:"), self.tokens("Продавец:")]

    @lru_cache(maxsize=32000)
    def tokens(self, part):
        return (
            self.tokenizer.encode(part, add_special_tokens=False)
            if part.strip()
            else []
        )

    def encode_dialogue(self, record, cs):
        _, v, ms, _ = record
        prefix = [self.cls] + self.tokens(CATEGORIES[v]) + [self.sep]
        ids = []
        bounds = {}
        for i, m in enumerate(ms):
            s = clean(m["text"])
            spans = [(a, b) for k, a, b, *_ in cs if k == i]
            if not s.strip():
                continue
            ids.extend(self.roles[int(m["side"])])
            if not spans:
                ids.extend(self.tokens(s))
            else:
                # A single pair of marks per overlapping cluster. Alternative spans
                # retain individual token boundaries even in forms such as 12,5к.
                edges = sorted({n for ab in spans for n in ab})
                cur = 0
                for pos in edges:
                    ids.extend(self.tokens(s[cur:pos]))
                    crossing = any(a < pos < b for a, b in spans)
                    if any(pos == b for a, b in spans):
                        bounds[i, pos, "end"] = len(ids) - 1
                        if not crossing:
                            ids.extend(self.end)
                    if any(pos == a for a, b in spans):
                        if not crossing:
                            ids.extend(self.mark)
                        bounds[i, pos, "begin"] = len(ids)
                    cur = pos
                ids.extend(self.tokens(s[cur:]))
            ids.append(self.sep)
        return prefix, ids, bounds

    def pack(self, record, cs, offset):
        _, _, ms, y = record
        prefix, ids, bounds = self.encode_dialogue(record, cs)
        capacity = MAXLEN - len(prefix) - 1
        windows = []
        win_start = -1
        entries = []
        for j, ((i, a, b, _, _, raw), feat) in enumerate(
            zip(cs, numeric_features(cs, ms))
        ):
            start = bounds[i, a, "begin"]
            end = bounds[i, b, "end"]
            assert 0 <= start <= end < len(ids) and end - start < capacity
            if (
                win_start < 0
                or end >= win_start + capacity - 12
                and win_start + capacity < len(ids)
            ):
                win_start = max(0, min(start - capacity // 2, len(ids) - capacity))
                windows.append(
                    prefix + ids[win_start : win_start + capacity] + [self.sep]
                )
            entries.append(
                (
                    len(windows) - 1,
                    start - win_start + len(prefix),
                    end - win_start + len(prefix),
                    offset + j,
                    raw == y,
                    feat,
                )
            )
        return windows, entries, y == "NONE"


def make_batches(items, docs, seed=None):
    rng = random.Random(seed)
    buckets = {b: [] for b in BINS}
    for i in items:
        ws = docs[i][0]
        size = max(map(len, ws))
        buckets[next(b for b in BINS if size <= b)].append(i)
    batches = []
    for b, indices in buckets.items():
        limit = min(112, 5376 // b)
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


class PriceModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            MODEL, revision=REVISION, add_pooling_layer=False
        )
        self.bert.embeddings.requires_grad_(False)
        d = self.bert.config.hidden_size
        self.numeric = nn.Sequential(
            nn.Linear(n_features, 64), nn.GELU(), nn.LayerNorm(64)
        )
        self.scorer = nn.Sequential(
            nn.Dropout(0.12),
            nn.Linear(d * 3 + 64, 128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 1),
        )
        self.none = nn.Parameter(torch.zeros(1))

    def forward(self, ids, positions, features, gather, gold, valid):
        h = self.bert(input_ids=ids, attention_mask=ids.ne(0).long()).last_hidden_state
        pooled = (
            h.flatten(0, 1)
            .index_select(0, positions.flatten())
            .reshape(len(positions), -1)
        )
        z = self.scorer(torch.cat((pooled, self.numeric(features)), dim=1)).squeeze(1)
        scores = (
            torch.cat((self.none, z)).index_select(0, gather.flatten()).view_as(gather)
        )
        scores = scores.masked_fill(~valid, -1.0e4)
        loss = (
            scores.logsumexp(1) - scores.masked_fill(~gold, -1.0e4).logsumexp(1)
        ).mean()
        return loss, z - self.none


@torch.no_grad()
def infer(model, docs, indices, device, count):
    model.eval()
    out = np.full(count, np.nan, np.float32)
    outputs = []
    keys = []
    for batch in make_batches(indices, docs):
        tensors, ix = collate(batch, docs, device)
        _, z = model(*tensors)
        keys.extend(ix)
        outputs.append(z)
    out[keys] = torch.cat(outputs).cpu().numpy()
    assert np.isfinite(out[keys]).all()
    return out


def train_fold(k, args, docs, fold, device, n_features, count, digest):
    seed = 127 + k
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    train = [
        i
        for i, (ws, cs, no) in docs.items()
        if fold[i] >= 0 and fold[i] != k and (no or any(c[4] for c in cs))
    ]
    evaluate = [i for i in docs if fold[i] == k or fold[i] < 0]
    batches = [make_batches(train, docs, seed + epoch) for epoch in range(args.epochs)]
    total = sum(map(len, batches))
    warm = max(1, int(total * 0.08))
    model = PriceModel(n_features).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.bert.parameters() if p.requires_grad],
                "lr": 6e-5,
            },
            {"params": head, "lr": 8e-4},
        ],
        weight_decay=0.01,
    )

    def lr(step):
        return min(1.0, (step + 1) / warm) * (
            0.12 + 0.88 * min(1.0, (total - step) / max(1, total - warm))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    print(
        f"fold {k}, train {len(train)}, evaluation {len(evaluate)}, {total} steps",
        flush=True,
    )
    for epoch, bs in enumerate(batches):
        start = time.time()
        model.train()
        ls = []
        for step, batch in enumerate(bs):
            tensors, _ = collate(batch, docs, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = model(*tensors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            scheduler.step()
            ls.append(loss.detach())
            if step == 19 and epoch == 0:
                print(
                    f"20 batches in {time.time() - start:.1f}s, loss {torch.stack(ls).mean().item():.4f}",
                    flush=True,
                )
        loss = torch.stack(ls).mean().item()
        assert math.isfinite(loss)
        print(
            f"fold {k} epoch {epoch + 1}/{args.epochs} loss {loss:.5f} time {time.time() - start:.1f}s",
            flush=True,
        )
    z = infer(model, docs, evaluate, device, count)
    output = OUT / f"neural_{k}.npz"
    np.savez_compressed(output, scores=z, digest=digest)
    if args.save:
        state = {
            n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
        }
        torch.save(state, OUT / f"weights_{k}.pt")
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print("device", device, flush=True)
    records, fold = load()
    candidates, owner, names = index_data(records)
    digest = fingerprint(records, owner, names)
    tok = Markup()
    offset = 0
    docs = {}
    for i, cs in enumerate(candidates):
        if cs:
            docs[i] = tok.pack(records[i], cs, offset)
        offset += len(cs)
    print(
        "windows",
        sum(len(v[0]) for v in docs.values()),
        "candidates",
        offset,
        flush=True,
    )
    nfeat = len(next(iter(docs.values()))[1][0][5])
    for k in args.folds:
        train_fold(k, args, docs, fold, device, nfeat, len(names), digest)
