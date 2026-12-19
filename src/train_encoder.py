"""MPS training with complete token sequences."""

import argparse
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel

from batch import collate, make_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error(
            "RuBERT-base training requires Apple MPS. The CPU baseline is available via make cpu."
        )
    if args.epochs < 1 or args.budget < 512:
        parser.error("Use positive epochs and a token budget of at least 512.")
    torch.set_num_threads(4)
    dev = "mps"
    with open("docs.pkl", "rb") as f:
        rec, fold, docs, owner, digest = pickle.load(f)
    out = Path("context12")
    out.mkdir(exist_ok=True)

    class Full(nn.Module):
        def __init__(self):
            nn.Module.__init__(self)
            m = AutoModel.from_pretrained("./model", add_pooling_layer=False)
            self.base = m.encoder.layer
            self.emb = m.embeddings
            n = len(next(iter(docs.values()))[1][0][5])
            self.num = nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.LayerNorm(64))
            self.score = nn.Sequential(
                nn.Dropout(0.12),
                nn.Linear(3136, 192),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(192, 1),
            )
            self.none = nn.Linear(1536, 1)

        def forward(self, b):
            (ids, pos, num, gather, gold, valid), ix = collate(b, docs, "cpu")
            items = b[1]
            end = np.cumsum([len(docs[i][0]) for i in items])
            first = torch.tensor(np.r_[0, end[:-1]], device=dev)
            last = torch.tensor(end - 1, device=dev)
            rows = torch.tensor(
                np.repeat(np.arange(len(items)), [len(docs[i][1]) for i in items]),
                device=dev,
            )
            h = self.emb(input_ids=ids.to(dev))
            mask = ids.ne(0).to(dev)
            attn = torch.zeros((len(ids), 1, 1, ids.size(1)), device=dev).masked_fill(
                ~mask[:, None, None, :], -10000.0
            )
            for layer in self.base:
                if self.training and ids.numel() > 1536:
                    h = checkpoint(
                        lambda x, block=layer: block(x, attention_mask=attn),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = layer(h, attention_mask=attn)
            tail = h[last]
            mean = (tail * mask[last, :, None]).sum(1) / mask[last].sum(1, keepdim=True)
            glob = torch.cat([h[first, 0], mean], 1)
            local = (
                h.flatten(0, 1)
                .index_select(0, pos[:, :2].flatten().to(dev))
                .reshape(len(ix), -1)
            )
            feats = torch.cat([local, glob[rows], self.num(num.to(dev))], 1)
            z = (
                self.score(feats).flatten().float()
                - self.none(glob).flatten().float()[rows]
            )
            logits = torch.cat([z.new_zeros(1), z])[gather.to(dev)].masked_fill(
                ~valid.to(dev), -1e4
            )
            loss = logits.logsumexp(1) - logits.masked_fill(
                ~gold.to(dev), -1e4
            ).logsumexp(1)
            weights = torch.tensor(
                [2.0 if rec[i][1] == "Services" else 1.0 for i in items], device=dev
            )
            return (loss * weights).mean(), z, ix

    for k in args.folds:
        torch.manual_seed(42 + k)
        tr = [
            i
            for i, (_, cs, no) in docs.items()
            if fold[i] >= 0 and fold[i] != k and (no or any(c[4] for c in cs))
        ]
        ev = [i for i in docs if fold[i] in (k, -1, -2)]
        model = Full().to(dev)
        print("fold", k, len(tr), "params", sum(p.numel() for p in model.parameters()))
        groups = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if n.startswith(("base.", "emb."))
                ],
                "lr": 2e-5,
            },
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if not n.startswith(("base.", "emb."))
                ],
                "lr": 1.2e-4,
            },
        ]
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        batches = [
            make_batches(tr, docs, 991 + k * 10 + e, args.budget)
            for e in range(args.epochs)
        ]
        acc = math.ceil(4096 / args.budget)
        total = sum(math.ceil(len(bs) / acc) for bs in batches)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min(1, (s + 1) / (0.08 * total))
            * max(0.1, (total - s) / (0.92 * total)),
        )
        t = time.time()
        for e, bs in enumerate(batches):
            model.train()
            losses = []
            for j, b in enumerate(bs):
                with torch.autocast("mps", dtype=torch.bfloat16, enabled=not args.fp32):
                    loss, _, _ = model(b)
                (loss / min(acc, len(bs) - (j // acc) * acc)).backward()
                losses.append(loss.detach())
                if (j + 1) % acc == 0 or j + 1 == len(bs):
                    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if (j + 1) % 100 == 0 or j + 1 in (acc, 10, len(bs)):
                    torch.mps.empty_cache()
                    avg = torch.stack(losses).mean().item()
                    print(
                        e + 1,
                        j + 1,
                        len(bs),
                        round(avg, 5),
                        round(norm.item(), 3),
                        round(time.time() - t, 1),
                    )
                    assert math.isfinite(avg) and torch.isfinite(norm).item()
            tmp = out / f"fold{k}.tmp"
            torch.save(
                dict(
                    model=model.state_dict(),
                    epoch=e + 1,
                    digest=digest,
                    args=vars(args),
                ),
                tmp,
            )
            tmp.replace(out / f"fold{k}.pt")
        model.eval()
        z = np.full(len(owner), np.nan, "f")
        with torch.no_grad():
            for b in make_batches(ev, docs, budget=args.budget):
                with torch.autocast("mps", dtype=torch.bfloat16, enabled=not args.fp32):
                    _, scores, ix = model(b)
                z[ix] = scores.cpu().numpy()
        assert np.array_equal(np.isfinite(z), (fold[owner] < 0) | (fold[owner] == k))
        np.savez_compressed(out / f"fold{k}.npz", scores=z, digest=digest)
        print("done", k, time.time() - t)


if __name__ == "__main__":
    main()
