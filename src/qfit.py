"""Train the Services adapter, evaluate the choices or benchmark saved weights."""

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.models.qwen2 import Model, ModelArgs
from mlx_lm.tuner.utils import linear_to_lora_layers

cfg = {
    "rank": 8,
    "scale": 4.0,
    "dropout": 0.05,
    "keys": ["self_attn.q_proj", "self_attn.v_proj"],
}


def build_model(smoke=False):
    if smoke:
        m = Model(
            ModelArgs(
                model_type="qwen2",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=128,
                num_attention_heads=4,
                rms_norm_eps=1e-6,
                vocab_size=256,
                num_key_value_heads=2,
                tie_word_embeddings=False,
            )
        )
        nn.quantize(m, group_size=64, bits=4)
    else:
        m, _ = load("./qwen")
    m.freeze()
    linear_to_lora_layers(m, 4, cfg)
    m.train()
    params = dict(tree_flatten(m.trainable_parameters()))
    print("trainable", sum(x.size for x in params.values()), flush=True)
    assert len(params) == 16

    return m


def logits(model, ids, n, abc):
    h = model.model(mx.array([ids]))[:, -1:, :]
    return model.lm_head(h)[0, 0, mx.array(abc[:n])].astype(mx.float32)


def train_adapter(m, train, abc, smoke):
    def loss(model, ids, n, y):
        z = logits(model, ids, n, abc)
        return mx.logsumexp(z) - z[y]

    grad = nn.value_and_grad(m, loss)
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.01)
    acc = None
    t = time.time()
    total = 0
    tokens = 0

    def save():
        if smoke:
            return
        mx.save_safetensors(
            "qadapter.tmp.safetensors", dict(tree_flatten(m.trainable_parameters()))
        )
        os.replace("qadapter.tmp.safetensors", "qadapter.safetensors")

    for j, (ids, n, y) in enumerate(train, 1):
        # The original run resumed from adapter weights after example 640.
        if j == 641:
            opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.01)
            mx.random.seed(42)
        val, g = grad(m, ids, n, y)
        acc = g if acc is None else tree_map(lambda a, b: a + b, acc, g)
        mx.eval(val, acc)
        total += val.item()
        tokens += len(ids)
        if j % 8 == 0 or j == len(train):
            count = (j - 1) % 8 + 1
            g, norm = optim.clip_grad_norm(tree_map(lambda a: a / count, acc), 1.0)
            opt.update(m, g)
            mx.eval(m.trainable_parameters(), opt.state)
            acc = None
            assert math.isfinite(total) and math.isfinite(norm.item())
            if j % 80 == 0 or j in (8, 16, len(train)):
                print(
                    "trained",
                    j,
                    "loss",
                    round(total / j, 4),
                    "tok/s",
                    round(tokens / (time.time() - t), 1),
                    "peak GiB",
                    round(mx.get_peak_memory() / 2**30, 2),
                    flush=True,
                )
                save()

    save()


def evaluation_views(ev):
    groups = json.loads(Path("budget_queue.json").read_text())
    focus = {cid for ids in groups.values() for cid in ids}
    reverse = json.loads(Path("reverse.json").read_text())
    return (
        [x for x in ev if x[0] in focus]
        + [x for x in reverse if x[0] in focus]
        + [x for x in ev if x[0] not in focus]
    )


def evaluate(model, abc, views, digest, smoke):
    model.eval()
    scores = {}
    for j, (cid, ids, options) in enumerate(views, 1):
        z = logits(model, ids, len(options), abc).tolist()
        scores.setdefault(cid, []).append([options, z])
        if j % 50 == 0:
            print("inference", j, len(views), flush=True)
    if not smoke:
        # A partial run must never be treated as a finished Qwen evaluation.
        path = Path("outputs/qscore.json")
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([digest, scores], ensure_ascii=False, allow_nan=False)
        )
        tmp.replace(path)
    print("finished", len(scores), flush=True)


def benchmark(model, abc, views, count):
    """Time complete groups of pre-tokenized test views, including reverse order."""
    weights = mx.load("qadapter.safetensors")
    params = dict(tree_flatten(model.trainable_parameters()))
    if params.keys() != weights.keys() or any(
        p.shape != weights[name].shape for name, p in params.items()
    ):
        raise ValueError("Incompatible LoRA adapter")
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    with open("test.csv", encoding="utf-8", newline="") as file:
        ids = {
            r["chat_id"] for r in csv.DictReader(file) if r["vertical"] == "Services"
        }
    grouped = defaultdict(list)
    for cid, tokens, options in views:
        if cid in ids:
            grouped[cid].append((tokens, len(options)))
    if not 2 <= count <= len(grouped):
        raise ValueError(f"Expected 2 to {len(grouped)} dialogues")
    sample = random.Random(42).sample(sorted(grouped), count)

    def forward(cid):
        for tokens, n in grouped[cid]:
            # Force evaluation of MLX's lazy operations before reading the clock.
            values = logits(model, tokens, n, abc).tolist()
            if not all(map(math.isfinite, values)):
                raise ArithmeticError("Non-finite Qwen logits")

    forward(sample[0])
    elapsed = []
    for cid in sample:
        start = time.perf_counter()
        forward(cid)
        elapsed.append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "chats": count,
                "passes": sum(len(grouped[k]) for k in sample),
                "seconds": sum(elapsed),
                "p50_ms": 1000 * statistics.median(elapsed),
                "p95_ms": 1000 * sorted(elapsed)[math.ceil(0.95 * count) - 1],
                "mlx_peak_gib": mx.get_peak_memory() / 2**30,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="use a miniature random encoder"
    )
    mode.add_argument(
        "--benchmark", type=int, metavar="CHATS", help="time the saved adapter on test"
    )
    args = parser.parse_args()
    mx.random.seed(42)
    mx.set_cache_limit(384 * 1024**2)
    digest, abc, train, ev = json.loads(Path("qdata.json").read_text())
    model = build_model(args.smoke)
    if args.benchmark is not None:
        benchmark(model, abc, evaluation_views(ev), args.benchmark)
        return
    if args.smoke:
        train = [[[x % 256 for x in ids[:48]], n, y] for ids, n, y in train[:16]]
        ev = [[cid, [x % 256 for x in ids[:48]], opt] for cid, ids, opt in ev[:12]]
    train_adapter(model, train, abc, args.smoke)
    evaluate(model, abc, ev if args.smoke else evaluation_views(ev), digest, args.smoke)


if __name__ == "__main__":
    main()
