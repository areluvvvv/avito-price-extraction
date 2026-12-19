import json
from pathlib import Path

from common import NONE, read
from prompts import letters, prompts, tokenizer

here = Path.cwd()
digest, docs = read()
tok = tokenizer(str(here / "qwen"))
abc = letters(tok)
ev = []
for d in docs:
    if d["v"] != "Services" or d["f"] > 0 or not d["cs"]:
        continue
    for ids, opts, cut in prompts(tok, d, limit=1536, chunk=25, tta=True):
        if opts[-1] == NONE:
            ev.append([d["id"], ids, opts])
print("reverse", len(ev))
(here / "reverse.json").write_text(json.dumps(ev, ensure_ascii=False))
