import json
from pathlib import Path

import numpy as np

import calibrate
from data import fingerprint, index_data, load
from decision import Pool
from evaluate import MODES, blend, decide, load_scores

rec, f = load()
cs, owner, names = index_data(rec)
digest = fingerprint(rec, owner, names)
pool = Pool(rec, cs, owner, names)
v = np.array([r[1] for r in rec])
y = np.array([r[3] for r in rec], object)
x = {m: load_scores(m, f, owner, pool, digest) for m in MODES}
old = json.loads(Path("runs/metrics.json").read_text())
a = old["calibrated_share"]
cut = old["hybrid"]["thresholds"]
base = (1 - a) * blend(x, old["neural_weight"]) + a * calibrate.fit(x, pool, y, v, f)[0]
ref = decide(*pool.choose(base), v, cut)
