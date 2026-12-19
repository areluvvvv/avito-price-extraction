import json
import random
from pathlib import Path

from common import NONE, labels, read
from prompts import letters, prompts, tokenizer

here = Path.cwd()
digest, docs = read()
tok = tokenizer(str(here / "qwen"))
abc = letters(tok)
rng = random.Random(42)
training = []
evaluation = []
skipped = 0
for d in docs:
    if d["v"] != "Services" or not d["cs"]:
        continue
    tr = d["f"] > 0
    if tr and d["y"] not in labels(d) + [NONE]:
        skipped += 1
        continue
    for ids, opts, cut in prompts(tok, d, limit=1536, chunk=25, tta=False):
        if tr:
            if cut:
                skipped += 1
                continue
            if rng.random() < 0.5:
                import string

                from prompts import encode

                opts = opts[::-1]
                suf = "Верни одну букву.\n" + "\n".join(
                    a
                    + ") "
                    + (
                        NONE
                        if s == NONE
                        else json.dumps(s, ensure_ascii=False)
                        + " "
                        + str(sorted(set(c[0] for c in d["cs"] if c[-1] == s))[:8])
                    )
                    for a, s in zip(string.ascii_uppercase, opts)
                )
                ids, _ = encode(tok, d, suf, 1535)
            training.append(
                [ids, len(opts), opts.index(d["y"] if d["y"] in opts else NONE)]
            )
        else:
            evaluation.append([d["id"], ids, opts])
rng.shuffle(training)
print(
    "train",
    len(training),
    sum(len(x[0]) for x in training),
    "eval",
    len(evaluation),
    sum(len(x[1]) for x in evaluation),
    "skip",
    skipped,
)
(here / "qdata.json").write_text(
    json.dumps([digest, abc, training, evaluation], ensure_ascii=False)
)
