import json
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.models.qwen2 import Model, ModelArgs
from mlx_lm.tuner.utils import linear_to_lora_layers

smoke = "--smoke" in sys.argv
mx.random.seed(42)
mx.set_cache_limit(384 * 1024**2)
digest, abc, train, ev = json.loads(Path("qdata.json").read_text())
cfg = {
    "rank": 8,
    "scale": 4.0,
    "dropout": 0.05,
    "keys": ["self_attn.q_proj", "self_attn.v_proj"],
}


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
    train = [[[x % 256 for x in ids[:48]], n, y] for ids, n, y in train[:16]]
    ev = [[cid, [x % 256 for x in ids[:48]], opt] for cid, ids, opt in ev[:12]]
else:
    m, _ = load("./qwen")
m.freeze()
linear_to_lora_layers(m, 4, cfg)
m.train()
params = dict(tree_flatten(m.trainable_parameters()))
print("trainable", sum(x.size for x in params.values()), flush=True)
assert len(params) == 16


def logits(model, ids, n):
    h = model.model(mx.array([ids]))[:, -1:, :]
    return model.lm_head(h)[0, 0, mx.array(abc[:n])].astype(mx.float32)


def loss(model, ids, n, y):
    z = logits(model, ids, n)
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
        g, norm = optim.clip_grad_norm(tree_map(lambda a: a / 8, acc), 1.0)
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
m.eval()
focus = set(sum(json.load(open("budget_queue.json")).values(), []))
ev.sort(key=lambda r: r[0] not in focus)
if not smoke:
    reverse = json.loads(Path("reverse.json").read_text())
    # Prioritise both orders for uncertain cases. Avoid delaying the main pass too long.
    ev = (
        [x for x in ev if x[0] in focus]
        + [x for x in reverse if x[0] in focus]
        + [x for x in ev if x[0] not in focus]
    )
    print("priority reverse views", sum(x[0] in focus for x in reverse), flush=True)
scores = {}


def export():
    if smoke:
        return
    Path("qscore.tmp").write_text(
        json.dumps([digest, scores], ensure_ascii=False, allow_nan=False)
    )
    Path("outputs").mkdir(exist_ok=True)
    os.replace("qscore.tmp", "outputs/qscore.json")


for j, (cid, ids, opts) in enumerate(ev, 1):
    z = logits(m, ids, len(opts)).tolist()
    scores.setdefault(cid, []).append([opts, z])
    if j % 50 == 0:
        export()
        print("inference", j, len(ev), flush=True)

export()
print("finished", len(scores), flush=True)
