"""Joint price selection over all buyer spans in a dialogue."""

import os

import numpy as np
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from amounts import numeric_features
from data import EMOJI, MASK, fingerprint, index_data, load, rows

MODEL = os.getenv("ENCODER", "DeepPavlov/rubert-base-cased")
REV = (
    "4036cab694767a299f2b9e6492909664d9414229"
    if MODEL == "DeepPavlov/rubert-base-cased"
    else None
)
VERT = dict(
    Goods="Товары", Realty="Недвижимость", Services="Услуги", Transport="Транспорт"
)
TAGS = {
    "IMAGE": "IMG",
    "VOICE": "VOICE",
    "ADDRESS": "ADDR",
    "PHONE": "PHONE",
    "PERSON": "NAME",
    "URL": "LINK",
}


def render(s):
    s = EMOJI.sub(" [EMOJI] ", s)
    return MASK.sub(
        lambda m: " ["
        + TAGS.get(m[0][1:].split("_")[0].split("-")[0].strip(">"), "MASK")
        + "] ",
        s,
    )


def prepare():
    rec, fold = load()
    cs, owner, names = index_data(rec)
    digest = fingerprint(rec, owner, names)
    for k in range(5):
        for mode in ("point", "rank", "neural"):
            with np.load(f"runs/{mode}_{k}.npz") as d:
                assert d["digest"].item() == digest
                assert np.array_equal(
                    np.isfinite(d["scores"]), (fold[owner] < 0) | (fold[owner] == k)
                )
    # Restore consecutive media counts without changing the original candidate ordering.
    from itertools import groupby

    counts = {}
    for part in ("train", "val", "test"):
        for cid, _, ms, _ in rows(part):
            counts[cid] = [len(list(g)) for m, g in groupby(ms)]
    tok = AutoTokenizer.from_pretrained(
        MODEL, revision=REV, use_fast=True, do_lower_case=False
    )
    assert tok.is_fast

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    prefix = {
        v: [tok.cls_token_id] + enc(t) + [tok.sep_token_id] for v, t in VERT.items()
    }
    roles = [enc("Покупатель:"), enc("Продавец:")]
    docs = {}
    off = 0
    for i, (cid, v, ms, y) in enumerate(tqdm(rec, desc="Tokenization")):
        if not cs[i]:
            continue
        ids = []
        bounds = {}
        for j, m in enumerate(ms):
            text = m["text"]
            if not text.strip():
                continue
            if counts[cid][j] > 1 and text.strip() in ("<IMAGE>", "<VOICE>"):
                text = render(text).strip()[:-1] + "x" + str(counts[cid][j]) + "]"
            ids.extend(roles[int(m["side"])])
            group = [(a, b) for h, a, b, *_ in cs[i] if h == j]
            merged = []
            for a, b in sorted(group):
                if merged and a < merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            # Tokenize the whole message once. Only outer cluster edges are marked.
            cursor = 0
            phrase = ""
            spans = {}
            for a, b in merged:
                phrase += render(text[cursor:a]) + " «"
                for u, w in group:
                    if a <= u < w <= b:
                        spans[u, w] = (len(phrase) + u - a, len(phrase) + w - a)
                phrase += text[a:b] + "» "
                cursor = b
            phrase += render(text[cursor:])
            encoded = tok(
                phrase,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )
            offsets = encoded["offset_mapping"]
            for (a, b), (u, w) in spans.items():
                ix = [k for k, (lo, hi) in enumerate(offsets) if lo < w and u < hi]
                if not ix:
                    raise ValueError((cid, j, a, b))
                bounds[j, a, b] = (
                    len(ids) + ix[0],
                    len(ids) + ix[-1],
                    u - offsets[ix[0]][0],
                    offsets[ix[-1]][1] - w,
                )
            ids.extend(encoded["input_ids"])
            ids.append(tok.sep_token_id)
        pre = prefix[v]
        cap = 511 - len(pre)
        # Keep first and last contexts as well as every candidate's local context.
        starts = {0, max(0, len(ids) - cap)}
        for a, b, *_ in sorted(bounds.values()):
            if not any(s <= a and b < s + cap for s in starts):
                starts.add(max(0, min(a - cap // 2, len(ids) - cap)))
        starts = sorted(starts)
        windows = [pre + ids[s : s + cap] + [tok.sep_token_id] for s in starts]
        entries = []
        for k, ((j, a, b, _, _, raw_price), feat) in enumerate(
            zip(cs[i], numeric_features(cs[i], ms))
        ):
            x, z, left, right = bounds[j, a, b]
            h = max(
                range(len(starts)),
                key=lambda n: min(x - starts[n], starts[n] + cap - 1 - z),
            )
            x += len(pre) - starts[h]
            z += len(pre) - starts[h]
            assert 0 <= x <= z < len(windows[h]) <= 512
            entries.append(
                (h, x, z, off + k, raw_price == y, feat + [left / 8, right / 8])
            )
        docs[i] = windows, entries, y == "NONE"
        off += len(entries)
    assert off == len(owner)
    return rec, fold, docs, owner, digest


if __name__ == "__main__":
    import pickle

    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REV,
        local_dir="model",
        allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"],
    )
    MODEL, REV = "./model", None
    with open("docs.pkl", "wb") as target:
        pickle.dump(prepare(), target)
