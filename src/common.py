import hashlib
import itertools
import json
import os
from pathlib import Path

from data import EMOJI, MASK, load, rows

ROOT = Path(os.environ.get("RESULTS", "results"))
NONE = "NONE"


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def labels(d):
    return list(dict.fromkeys(c[-1] for c in d["cs"]))


def render(t):
    return MASK.sub(
        lambda m: "["
        + {"ADDRESS": "ADDR", "PERSON": "NAME", "URL": "LINK", "IMAGE": "IMG"}.get(
            m[0][1:].split("_")[0].strip(">"), m[0][1:].split("_")[0].strip(">")
        )
        + "]",
        EMOJI.sub(" [EMOJI] ", t),
    )


def build():
    rec, f = load()
    from candidates import extended, generate

    cs = [generate(r[2], extended) for r in rec]
    counts = {
        cid: [len(list(g)) for _, g in itertools.groupby(ms)]
        for part in ("train", "val", "test")
        for cid, _, ms, _ in rows(part)
    }
    docs = []
    for i, (cid, v, ms, y) in enumerate(rec):
        text = []
        for m, num in zip(ms, counts[cid], strict=True):
            t = render(m["text"])
            if num > 1 and t.strip() in ("[IMG]", "[VOICE]"):
                t = t.strip()[:-1] + "×" + str(num) + "]"
            text.append(t)
        docs.append(dict(id=cid, v=v, ms=ms, text=text, y=y, f=int(f[i]), cs=cs[i]))
    digest = hashlib.sha256(json.dumps(docs, ensure_ascii=False).encode()).hexdigest()
    dump(ROOT / "docs.json", [digest, docs])
    return digest, docs


def read():
    return json.loads((ROOT / "docs.json").read_text())


if __name__ == "__main__":
    build()
